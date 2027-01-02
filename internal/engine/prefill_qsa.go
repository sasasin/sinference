package engine

import (
	"math"
	"os"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
)

const (
	qsaCoarseMaxTiles  = 288
	qsaCoarseCandCount = 12288
	qsaCoarseSubQ      = 32
)

type prefillQSAJob struct {
	l               int
	gl              *gpuLayer
	hc              prefillHCReadArgs
	useQ16FFN       bool
	shortCtx        bool
	gpuIdxAligned   bool
	kCurBDA         uint64
	vCurBDA         uint64
	selInBuf6K      bool
	selBDA          uint64
	widthsBDA       uint64
	sealStage2BDA   uint64
	sealStage2Bytes uint64
	firstB          int
	totalB          int
	newB            int
	useDiffIdxS8    bool
	diffIdxWrote    bool
	idxKBDA         uint64
	idxQBDA         uint64
	idxQF16BDA      uint64
	pStart          int
	nWriteP         int
	pcGath          isa.KVPageTransferPushConst
	deferPCIeUplink bool
	pendingSealJob  sealDeferredJob
}

func (r *prefillChunkRun) computeQSAScratchLayout(q *prefillQSAJob) {
	ws := r.ps.ws
	cfg := &r.e.Cfg
	T := r.T
	q.kCurBDA = ws.Buf10K.Addr
	q.vCurBDA = q.kCurBDA + align64(uint64(T)*512*4)
	q.selBDA = ws.Buf10K.Addr
	q.widthsBDA = q.selBDA + align64(uint64(T)*prefill.QSASelStride*4)
	if r.e.optInFast && ws.Buf6K != nil {
		r.bindQSABuf6KSelection(q, ws)
	}
	if r.e.kvQuant.IsSealKV() && r.e.optInFast && ws.Buf12K != nil {
		qFullEnd := align64(uint64(T) * uint64(cfg.NHead*2*cfg.HeadDim) * 4)
		if ws.Buf12K.Size > qFullEnd+256 {
			if b12Bytes := ws.Buf12K.Size - qFullEnd; b12Bytes > q.sealStage2Bytes {
				q.sealStage2BDA = ws.Buf12K.Addr + qFullEnd
				q.sealStage2Bytes = b12Bytes
			}
		}
	}
}

func (r *prefillChunkRun) bindQSABuf6KSelection(q *prefillQSAJob, ws *prefill.Workspace) {
	cfg := &r.e.Cfg
	T := r.T
	selOff6K := align64(uint64(T) * uint64(cfg.NHead*cfg.HeadDim) * 2)
	if r.e.kvQuant.IsSealKV() {
		if T <= 64 && r.e.pipeSealDecSplitS1 != nil && r.e.pipeSealDecSplitS2 != nil && r.e.scQSASplitPart != nil {
			selOff6K = align64(uint64(T) * uint64(cfg.NHead*cfg.HeadDim) * 4)
		} else if q.gl.attnOutput.typ == gguf.TypeQ8_0 || q.gl.attnOutput.typ == gguf.TypeQ6_K {
			selOff6K = align64(uint64(T)*uint64(cfg.NHead*cfg.HeadDim)) + align64(uint64(T)*uint64(cfg.NHead)*4)
		}
	}
	selNeed := align64(uint64(T)*prefill.QSASelStride*4) + align64(uint64(T)*4)
	if ws.Buf6K.Size < selOff6K+selNeed {
		return
	}
	q.selInBuf6K = true
	q.selBDA = ws.Buf6K.Addr + selOff6K
	q.widthsBDA = q.selBDA + align64(uint64(T)*prefill.QSASelStride*4)
	tailOff := selOff6K + selNeed
	if ws.Buf6K.Size > tailOff+256 {
		q.sealStage2BDA = ws.Buf6K.Addr + tailOff
		q.sealStage2Bytes = ws.Buf6K.Size - tailOff
	}
}

func (r *prefillChunkRun) shouldDeferSealToQ2(q *prefillQSAJob) bool {
	e := r.e
	ws := r.ps.ws
	if !e.optInFast || !q.gpuIdxAligned || r.T <= 240 || e.kvQueue == 0 || e.kvCB == nil || !e.sealUseINT8Rot() || ws.Buf10K == nil || e.kvSelPageToStage == nil || e.kvPfStageDesc == nil {
		return false
	}
	totalPagesQ2 := (r.basePos + r.T + 3) / 4
	lay8 := KVQuantINT8.pageLayout()
	pb8 := lay8.kBytes + lay8.vBytes + lay8.kScBytes + lay8.vScBytes
	stageOff := uint64(0)
	if !q.selInBuf6K {
		stageOff = align64(uint64(r.T)*prefill.QSASelStride*4) + align64(uint64(r.T)*4)
	}
	cap1Q2 := 0
	if ws.Buf10K.Size > stageOff+256 {
		cap1Q2 = int((ws.Buf10K.Size - stageOff - 256) / pb8)
	}
	s2BytesQ2 := q.sealStage2Bytes
	if ws.QSAScores != nil && ws.QSAScores.Size > s2BytesQ2 {
		s2BytesQ2 = ws.QSAScores.Size
	}
	cap2Q2 := 0
	if s2BytesQ2 > 256 {
		cap2Q2 = int((s2BytesQ2 - 256) / pb8)
	}
	return totalPagesQ2 <= cap1Q2+cap2Q2 && (totalPagesQ2 <= 16384 || (q.pStart > 0 && e.kvSelUsedBits != nil))
}

func (r *prefillChunkRun) recordPrefillQSAProjAndKV(q *prefillQSAJob) error {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	T := r.T
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Prefill/QSA_HC", q.l)
	}
	e.cmdPrefillHCRead(e.cbA, ps, q.hc)
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_Proj", q.l)
	}
	q.idxKBDA, q.idxQBDA = ws.HostIdxK.Addr, ws.HostIdxQ.Addr
	if q.gpuIdxAligned {
		q.idxKBDA = ws.Buf6K.Addr
		q.idxQBDA = q.idxKBDA + align64(uint64(T)*uint64(cfg.IdxKeyDim)*4)
		q.idxQF16BDA = q.idxQBDA + align64(uint64(T)*uint64(cfg.IdxHeads*cfg.IdxKeyDim)*4)
	}
	x256S8BDA := ws.XFP16.Addr
	x256ScBDA := x256S8BDA + align64(uint64(T)*uint64(cfg.D))
	e.cmdPrefillDenseFP16F16X(e.cbA, ps, prefillDenseArgs{gt: q.gl.idxKProj, xBDA: ws.X.Addr, yBDA: q.idxKBDA, T: T})
	if !q.shortCtx {
		e.cmdPrefillDenseFP16F16X(e.cbA, ps, prefillDenseArgs{gt: q.gl.idxQProj, xBDA: ws.X.Addr, yBDA: q.idxQBDA, T: T})
	}
	e.cmdPrefillDenseS8(e.cbA, ps, prefillDenseArgs{gt: q.gl.attnQ, xBDA: ws.X.Addr, xS8BDA: x256S8BDA, xScBDA: x256ScBDA, yBDA: ws.Buf12K.Addr, T: T, kBlock: 256})
	e.cmdPrefillDenseS8(e.cbA, ps, prefillDenseArgs{gt: q.gl.attnK, xBDA: ws.X.Addr, xS8BDA: x256S8BDA, xScBDA: x256ScBDA, yBDA: q.kCurBDA, T: T, kBlock: 256})
	e.cmdPrefillDenseS8(e.cbA, ps, prefillDenseArgs{gt: q.gl.attnV, xBDA: ws.X.Addr, xS8BDA: x256S8BDA, xScBDA: x256ScBDA, yBDA: q.vCurBDA, T: T, kBlock: 256})

	ks := r.st.kvLayers[q.l]
	q.pStart = r.basePos / 4
	if e.kvQuant.IsSealKV() {
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		deferSeal := r.shouldDeferSealToQ2(q)
		var err error
		q.pendingSealJob, err = e.cmdSealKVPrepAndSealEx(e.cbA, sealPrepArgs{st: r.st, layer: q.l, gl: q.gl, basePos: r.basePos, T: T, qFullAddr: ws.Buf12K.Addr, kInAddr: q.kCurBDA, vInAddr: q.vCurBDA, pos3DAddr: r.chunkPos3DAddr, deferSealToQ2: deferSeal})
		return err
	}
	var pEnd int
	var err error
	q.pStart, pEnd, err = e.ensureKVWritePages(r.st, q.l, r.basePos, T)
	if err != nil {
		return err
	}
	q.nWriteP = pEnd - q.pStart + 1
	if err := e.ensureKVIndexMaps(q.nWriteP); err != nil {
		return err
	}
	for pi := 0; pi < q.nWriteP; pi++ {
		e.hKVSlotMap[pi] = uint32(ks.pageToSlot[q.pStart+pi])
	}
	if (r.basePos + T) <= r.st.residentCells {
		if err := e.ensureShortCtxResident(r.st, q.l, q.pStart); err != nil {
			return err
		}
	}
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: ws.Buf12K.Addr, KInAddr: q.kCurBDA, VInAddr: q.vCurBDA,
		QNormWAddr: q.gl.attnQNorm, KNormWAddr: q.gl.attnKNorm,
		KCacheAddr: r.st.qsaKCache[q.l].Addr, VCacheAddr: r.st.qsaVCache[q.l].Addr,
		KScaleAddr: r.st.qsaKScale[q.l].Addr, VScaleAddr: r.st.qsaVScale[q.l].Addr,
		BasePos: uint32(r.basePos), ResidentCells: uint32(r.st.residentCells),
		PageToSlotAddr: ks.pageToSlotBuf.Addr, RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		RoPEMScale: e.ropeMScale, KVFlags: e.kvFlags, Pos3DAddr: r.chunkPos3DAddr,
	}
	pNorm := e.pipeQSANormQuant
	if e.kvQuant == KVQuantINT8 {
		pNorm = ps.pPrefillQSANorm
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, pNorm, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(T), 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	q.pcGath = e.kvDirectTransferPC(r.st, q.l, e.kvSlotMapBuf.Addr, 0, q.pStart, q.nWriteP)
	q.deferPCIeUplink = q.gpuIdxAligned && !q.shortCtx
	if !q.deferPCIeUplink {
		_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeKVGather, unsafe.Pointer(&q.pcGath), uint64(uint32(unsafe.Sizeof(q.pcGath))), hsa.D3(uint32(q.nWriteP), 1, 1))
	}
	if q.pStart+q.nWriteP > ks.touchedPages {
		ks.touchedPages = q.pStart + q.nWriteP
	}
	return nil
}

type qsaScoreCtx struct {
	q             *prefillQSAJob
	pooledS8BDA   uint64
	usedBitsBDA   uint64
	refCntBDA     uint64
	useCoarse     bool
	oneShotCoarse bool
	nSG           int
	nGroupsFull   int
	candBaseBDA   uint64
	coarseQBDA    uint64
	coarseSGBDA   uint64
	coarseBatchT  int
	batchT        int
	useSealLinStg bool
	useSealSelStg bool
	useSelStg     bool
	minRefsKV     uint32
	totalPagesAll int
	pEndAll       int
}

func (r *prefillChunkRun) prepareQSAPooledS8(q *prefillQSAJob) uint64 {
	e := r.e
	ps := r.ps
	ws := ps.ws
	pooledS8BDA := ws.QSAPooledKS8.Addr
	if q.useDiffIdxS8 {
		if q.diffIdxWrote {
			e.hsaCtx.RecordBarrierHostToCompute(e.cbA)
		}
		if q.newB > 0 {
			pcQKNew := isa.QSAIdxPoolPushConst{
				SrcAddr: ws.QSAPooledKDev.Addr, DstAddr: r.st.idxPoolS8Buf[q.l].Addr + uint64(q.firstB)*36*4, Count: uint32(q.newB),
			}
			_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAQuantPoolK, unsafe.Pointer(&pcQKNew), uint64(uint32(unsafe.Sizeof(pcQKNew))), hsa.D3(uint32(q.newB), 1, 1))
			e.hsaCtx.RecordBarrierCompute(e.cbA)
		}
		if r.st.idxPoolS8VRAM[q.l] {
			return r.st.idxPoolS8Buf[q.l].Addr
		}
		e.cmdCopyBytes(e.cbA, r.st.idxPoolS8Buf[q.l].Addr, ws.QSAPooledKS8.Addr, uint64(q.totalB)*36*4)
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		return pooledS8BDA
	}
	if q.firstB > 0 {
		pcQKPre := isa.QSAIdxPoolPushConst{SrcAddr: ws.QSAPooledK.Addr, DstAddr: ws.QSAPooledKS8.Addr, Count: uint32(q.firstB)}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAQuantPoolK, unsafe.Pointer(&pcQKPre), uint64(uint32(unsafe.Sizeof(pcQKPre))), hsa.D3(uint32(q.firstB), 1, 1))
	}
	if q.newB > 0 {
		pcQKNew := isa.QSAIdxPoolPushConst{SrcAddr: ws.QSAPooledKDev.Addr, DstAddr: ws.QSAPooledKS8.Addr + uint64(q.firstB)*36*4, Count: uint32(q.newB)}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAQuantPoolK, unsafe.Pointer(&pcQKNew), uint64(uint32(unsafe.Sizeof(pcQKNew))), hsa.D3(uint32(q.newB), 1, 1))
	}
	if q.totalB > 0 {
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
	return pooledS8BDA
}

func (r *prefillChunkRun) evalQSAStageFlags(q *prefillQSAJob, totalPagesAll, pEndAll int) (lin, sel, anySel bool) {
	e := r.e
	ws := r.ps.ws
	ks := r.st.kvLayers[q.l]
	canSeal := e.kvQuant.IsSealKV() && e.optInFast && r.T > 64 && e.pipeSealAttnF16Rot != nil && e.pipeSealStageFP16 != nil
	lin = canSeal && totalPagesAll <= 16384 && e.bindKVPrefillStage(ws, r.T, totalPagesAll, q.selInBuf6K) && e.kvPfStageActiveCapP >= totalPagesAll
	if canSeal && !lin && e.kvSelUsedBits != nil && q.pStart > 0 && e.bindKVPrefillStage(ws, r.T, totalPagesAll, q.selInBuf6K) {
		nChunkPAll := pEndAll - q.pStart + 1
		sel = e.kvPfStageActiveCapP >= nChunkPAll+4096 || e.kvPfStageActiveCapP >= totalPagesAll
	}
	int8Sel := !e.kvQuant.IsSealKV() && e.optInFast && (r.basePos+r.T) > r.st.residentCells && q.pStart > 0 && ks.sysSegCount > 0 && q.pStart <= ks.touchedPages && e.kvSelUsedBits != nil && e.bindKVPrefillStage(ws, r.T, q.pStart, q.selInBuf6K)
	return lin, sel, int8Sel || sel
}

func (r *prefillChunkRun) canUseQSACoarse(totalB int) bool {
	e := r.e
	ps := r.ps
	ws := ps.ws
	return e.optInFast && os.Getenv("SINFERENCE_QSA_EXACT") != "1" &&
		totalB > 24576 && r.basePos >= 65536 && r.T >= 256 &&
		ps.pQSAIdxPoolCoarseQ != nil && ps.pQSACoarseScorer != nil &&
		ps.pQSACoarseTopC != nil && ps.pQSAScorerS8IndV4 != nil &&
		ws.QSAGroupMax != nil && ws.QSAGroupMax.Size >= (32<<20)
}

func (r *prefillChunkRun) recordQSAZeroStageBufs(nBlocks int, needRefCnt bool) (usedBitsBDA, refCntBDA uint64) {
	e := r.e
	usedBitsBDA = e.kvSelUsedBits.Addr
	nUsedW := max(uint32((nBlocks+32)/32), 1)
	pcZ := isa.ElemPushConst{AAddr: usedBitsBDA, Count: nUsedW}
	_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZ), uint64(uint32(unsafe.Sizeof(pcZ))), hsa.D3((nUsedW+255)/256, 1, 1))
	pcZI := isa.ElemPushConst{AAddr: e.kvSelIndirect.Addr, Count: 8}
	_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZI), uint64(uint32(unsafe.Sizeof(pcZI))), hsa.D3(1, 1, 1))
	if needRefCnt {
		refCntBDA = e.kvSelLogPages2.Addr
		pcZR := isa.ElemPushConst{AAddr: refCntBDA, Count: uint32(nBlocks + 1)}
		_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZR), uint64(uint32(unsafe.Sizeof(pcZR))), hsa.D3((uint32(nBlocks+1)+255)/256, 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	return usedBitsBDA, refCntBDA
}

func (r *prefillChunkRun) initQSAScoreCtx(q *prefillQSAJob, pooledS8BDA uint64) *qsaScoreCtx {
	ws := r.ps.ws
	sc := &qsaScoreCtx{
		q: q, pooledS8BDA: pooledS8BDA, coarseBatchT: 3072,
		nSG: (q.totalB + 127) / 128, nGroupsFull: (q.totalB + 7) / 8,
		totalPagesAll: (r.basePos + r.T + 3) / 4,
	}
	sc.pEndAll = sc.totalPagesAll - 1
	if ws.QSAScores != nil {
		if maxBySc := int(ws.QSAScores.Size/(uint64(qsaCoarseCandCount)*2)) &^ 63; maxBySc >= 64 && sc.coarseBatchT > maxBySc {
			sc.coarseBatchT = maxBySc
		}
	}
	sc.useCoarse = r.canUseQSACoarse(q.totalB)
	sc.useSealLinStg, sc.useSealSelStg, sc.useSelStg = r.evalQSAStageFlags(q, sc.totalPagesAll, sc.pEndAll)
	sc.batchT = ws.QSAScoreBatchTokens()
	if sc.useCoarse {
		sc.batchT = sc.coarseBatchT
		sc.candBaseBDA = ws.QSAGroupMax.Addr + (12 << 20)
		sc.coarseQBDA = ws.QSAGroupMax.Addr + (30 << 20)
		sc.coarseSGBDA = ws.QSAGroupMax.Addr
	}
	if sc.useSelStg && r.e.kvQuant == KVQuantINT8 && r.e.kvSelLogPages2 != nil {
		sc.minRefsKV = 8
	}
	if sc.useSelStg {
		sc.usedBitsBDA, sc.refCntBDA = r.recordQSAZeroStageBufs(q.totalB, sc.minRefsKV > 0)
	}
	return sc
}

func (r *prefillChunkRun) recordQSACoarsePass(sc *qsaScoreCtx, segStart, segT int) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	segTiles := (segT + 63) / 64
	coarsePerTile := 64 / qsaCoarseSubQ
	tilesPerCoarseWG := 64 / coarsePerTile
	segCoarseQ := segTiles * coarsePerTile
	pcPool := isa.QSAIdxPoolCoarseQPushConst{
		SrcQS8Addr: sc.q.idxQF16BDA + uint64(segStart)*132*4, DstQS8Addr: sc.coarseQBDA,
		T: uint32(segT), NCoarseQ: uint32(segCoarseQ), SubQ: uint32(qsaCoarseSubQ),
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAIdxPoolCoarseQ, unsafe.Pointer(&pcPool), uint64(uint32(unsafe.Sizeof(pcPool))), hsa.D3(uint32(segCoarseQ), 1, 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	pcCSc := isa.QSACoarseScorerPushConst{
		CoarseQAddr: sc.coarseQBDA, PooledKAddr: sc.pooledS8BDA, CoarseScoresAddr: ws.QSAScores.Addr, CoarseSGMaxAddr: sc.coarseSGBDA,
		BasePos: uint32(r.basePos + segStart), T: uint32(segT), NTiles: uint32(segTiles), NBlocks: uint32(sc.q.totalB),
		SinkBlocks: 64, RecentBlocks: 512, SubQ: uint32(qsaCoarseSubQ),
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSACoarseScorer, unsafe.Pointer(&pcCSc), uint64(uint32(unsafe.Sizeof(pcCSc))), hsa.D3(uint32(sc.nSG), uint32((segTiles+tilesPerCoarseWG-1)/tilesPerCoarseWG), 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	pcTopC := isa.QSACoarseTopCPushConst{
		CoarseScoresAddr: ws.QSAScores.Addr, CoarseSGMaxAddr: sc.coarseSGBDA, CandBlocksAddr: sc.candBaseBDA,
		BasePos: uint32(r.basePos + segStart), T: uint32(segT), NTiles: uint32(segTiles), NBlocks: uint32(sc.q.totalB), CandCount: uint32(qsaCoarseCandCount),
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSACoarseTopC, unsafe.Pointer(&pcTopC), uint64(uint32(unsafe.Sizeof(pcTopC))), hsa.D3(uint32(segTiles), 1, 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
}

func (r *prefillChunkRun) recordQSAFineBatch(sc *qsaScoreCtx, segStart, segEnd int) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	candSG := qsaCoarseCandCount / 128
	for tOff := segStart; tOff < segEnd; tOff += sc.coarseBatchT {
		bt := min(segEnd-tOff, sc.coarseBatchT)
		sgAddr := ws.QSAGroupMax.Addr + align64(uint64(bt)*uint64(candSG*8)*4)
		topFlags := uint32(2 | 4)
		if sc.refCntBDA != 0 {
			topFlags |= 8
		}
		pcSc := isa.QSAScorerPushConst{
			IdxQAddr: sc.q.idxQF16BDA + uint64(tOff)*132*4, PooledKAddr: sc.pooledS8BDA,
			ScoresAddr: ws.QSAScores.Addr, GroupMaxAddr: ws.QSAGroupMax.Addr,
			SelAddr: sc.q.selBDA + uint64(tOff)*prefill.QSASelStride*4, WidthsAddr: sc.q.widthsBDA + uint64(tOff)*4,
			BasePos: uint32(r.basePos + tOff), T: uint32(bt), NBlocks: uint32(sc.q.totalB),
			SelStride: prefill.QSASelStride, TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio),
			UsedBitsAddr: sc.usedBitsBDA, ChosenBlocksAddr: sc.refCntBDA, Flags: topFlags,
			SuperGroupMaxAddr: sgAddr, CandBlocksAddr: sc.candBaseBDA, CandCount: uint32(qsaCoarseCandCount),
			TileBase: uint32((tOff - segStart) / 64),
		}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAScorerS8IndV4, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32(candSG), uint32((bt+63)/64), 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopKV3, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32(bt), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
}

func (r *prefillChunkRun) recordQSACoarseAndFine(sc *qsaScoreCtx) {
	ws := r.ps.ws
	totalTiles := (r.T + 63) / 64
	if totalTiles <= qsaCoarseMaxTiles && uint64(totalTiles)*uint64(sc.nGroupsFull)*16 <= ws.QSAScores.Size {
		sc.oneShotCoarse = true
		r.recordQSACoarsePass(sc, 0, r.T)
		r.recordQSAFineBatch(sc, 0, r.T)
		return
	}
	maxTiles := max(min(int(ws.QSAScores.Size/(uint64(sc.nGroupsFull)*16)), qsaCoarseMaxTiles), 1)
	segStep := maxTiles * 64
	for segStart := 0; segStart < r.T; segStart += segStep {
		segEnd := min(segStart+segStep, r.T)
		r.recordQSACoarsePass(sc, segStart, segEnd-segStart)
		r.recordQSAFineBatch(sc, segStart, segEnd)
	}
}

func (r *prefillChunkRun) recordQSADirectBatch(sc *qsaScoreCtx) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	for tOff := 0; tOff < r.T; tOff += sc.batchT {
		bt := min(r.T-tOff, sc.batchT)
		sgAddr := ws.QSAGroupMax.Addr + align64(uint64(bt)*uint64(sc.nSG*8)*4)
		topFlags := uint32(2 | 4)
		if sc.refCntBDA != 0 {
			topFlags |= 8
		}
		pcSc := isa.QSAScorerPushConst{
			IdxQAddr: sc.q.idxQF16BDA + uint64(tOff)*132*4, PooledKAddr: sc.pooledS8BDA,
			ScoresAddr: ws.QSAScores.Addr, GroupMaxAddr: ws.QSAGroupMax.Addr,
			SelAddr: sc.q.selBDA + uint64(tOff)*prefill.QSASelStride*4, WidthsAddr: sc.q.widthsBDA + uint64(tOff)*4,
			BasePos: uint32(r.basePos + tOff), T: uint32(bt), NBlocks: uint32(sc.q.totalB),
			SelStride: prefill.QSASelStride, TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio),
			UsedBitsAddr: sc.usedBitsBDA, ChosenBlocksAddr: sc.refCntBDA, Flags: topFlags, SuperGroupMaxAddr: sgAddr,
		}
		if r.basePos+tOff+bt > cfg.IdxTopK+cfg.CompressRatio-1 && sc.q.totalB > 0 {
			_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAScorerS8V4, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32(sc.nSG), uint32((bt+63)/64), 1))
			e.hsaCtx.RecordBarrierCompute(e.cbA)
		}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopKV3, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32(bt), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
}

func (r *prefillChunkRun) recordQSAScoreAndStage(sc *qsaScoreCtx) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	if sc.useCoarse {
		r.recordQSACoarseAndFine(sc)
	} else {
		r.recordQSADirectBatch(sc)
	}
	if sc.useCoarse && r.computeLastLogits && r.T > 0 {
		tailT := min(r.T, 128)
		if maxBT := ws.QSAScoreBatchTokens(); maxBT > 0 && tailT > maxBT {
			tailT = maxBT
		}
		tailOff := r.T - tailT
		topFlags := uint32(2 | 4)
		if sc.refCntBDA != 0 {
			topFlags |= 8
		}
		pcTail := isa.QSAScorerPushConst{
			IdxQAddr: sc.q.idxQF16BDA + uint64(tailOff)*132*4, PooledKAddr: sc.pooledS8BDA,
			ScoresAddr: ws.QSAScores.Addr, GroupMaxAddr: ws.QSAGroupMax.Addr,
			SelAddr: sc.q.selBDA + uint64(tailOff)*prefill.QSASelStride*4, WidthsAddr: sc.q.widthsBDA + uint64(tailOff)*4,
			BasePos: uint32(r.basePos + tailOff), T: uint32(tailT), NBlocks: uint32(sc.q.totalB),
			SelStride: prefill.QSASelStride, TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio),
			UsedBitsAddr: sc.usedBitsBDA, ChosenBlocksAddr: sc.refCntBDA, Flags: topFlags,
			SuperGroupMaxAddr: ws.QSAGroupMax.Addr + align64(uint64(tailT)*uint64(sc.nSG*8)*4),
		}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAScorerS8V4, unsafe.Pointer(&pcTail), uint64(uint32(unsafe.Sizeof(pcTail))), hsa.D3(uint32(sc.nSG), uint32((tailT+63)/64), 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopKV3, unsafe.Pointer(&pcTail), uint64(uint32(unsafe.Sizeof(pcTail))), hsa.D3(uint32(tailT), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
	r.recordQSAStageSelect(sc)
}

func (r *prefillChunkRun) recordQSAStageSelect(sc *qsaScoreCtx) {
	e := r.e
	switch {
	case sc.useSealLinStg:
		e.cmdSealStageFP16Linear(e.cbA, r.st, sc.q.l, sc.totalPagesAll)
	case sc.useSealSelStg:
		s2BDA, s2Bytes := sc.q.sealStage2BDA, sc.q.sealStage2Bytes
		if r.ps.ws.QSAScores != nil && r.ps.ws.QSAScores.Size > s2Bytes {
			s2BDA, s2Bytes = r.ps.ws.QSAScores.Addr, r.ps.ws.QSAScores.Size
		}
		e.cmdSealStageFP16Selective(e.cbA, sealStageSelectiveArgs{st: r.st, layer: sc.q.l, pStart: sc.q.pStart, pEnd: sc.pEndAll, stage2BDA: s2BDA, stage2Bytes: s2Bytes})
	case sc.useSelStg:
		if sc.minRefsKV > 0 && sc.refCntBDA != 0 {
			e.cmdSelectiveStageEvictedKVRef(e.cbA, r.st, sc.q.l, sc.q.pStart, sc.minRefsKV, sc.refCntBDA)
		} else {
			e.cmdSelectiveStageEvictedKV(e.cbA, r.st, sc.q.l, sc.q.pStart)
		}
	default:
		e.kvPfStageLayer = -1
		e.kvPfStageReadyP = 0
		e.sealPfStageMode = 0
	}
}

func (r *prefillChunkRun) launchAsyncQSAIdxSync(q *prefillQSAJob) {
	e := r.e
	ws := r.ps.ws
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	r.idxSyncWG.Add(1)
	go func(layerIdx, fB, tB, nB, bPos, tokLen int, normW []float32) {
		defer r.idxSyncWG.Done()
		var tIdxSync time.Time
		if e.GPUProf != nil {
			tIdxSync = time.Now()
		}
		if bPos == 0 && tokLen > 0 {
			rmsNormCPU(r.st.idxDead[layerIdx], ws.HHostIdxK[:kd], normW, cfg.RMSNormEps)
			if e.ropeMScale != 1.0 {
				for d := 0; d < cfg.RoPEDim; d++ {
					r.st.idxDead[layerIdx][d] *= e.ropeMScale
				}
			}
		}
		if nB > 0 {
			r.st.idxPooled[layerIdx] = append(r.st.idxPooled[layerIdx], ws.HQSAPooledK[fB*kd:tB*kd]...)
			if e.optInFast && !e.gpuDecodeIdxEnabled() {
				r.st.syncIdxPooledS8(layerIdx, kd)
			}
		}
		remStart := tB * cfg.CompressRatio
		r.st.idxKRaw[layerIdx].ResetAt(remStart)
		for pos := remStart; pos < bPos+tokLen; pos++ {
			t := pos - bPos
			row := make([]float32, kd)
			copy(row, ws.HHostIdxK[t*kd:(t+1)*kd])
			r.st.idxKRaw[layerIdx].Append(row)
		}
		if e.GPUProf != nil {
			e.GPUProf.RecordCPU("Prefill/QSA", "IndexerSyncCPU", float64(time.Since(tIdxSync).Microseconds()))
		}
	}(q.l, q.firstB, q.totalB, q.newB, r.basePos, r.T, q.gl.idxKNorm)
}

func (r *prefillChunkRun) runPrefillQSAGPUIdx(q *prefillQSAJob) (chan preStreamRes, uint64, *hsa.PM4Recorder, error) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	neg2LnFB := float32(-2.0 * math.Log(float64(cfg.RoPEFreqBase)) / float64(cfg.RoPEDim))
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_Score", q.l)
	}
	if q.newB > 0 {
		pcPK := isa.QSAIdxPoolPushConst{
			SrcAddr: q.idxKBDA, DstAddr: ws.QSAPooledKDev.Addr, NormWAddr: q.gl.idxKNormGPU,
			BasePos: uint32(q.firstB * cfg.CompressRatio), Count: uint32(q.newB),
			Eps: float32(cfg.RMSNormEps), NegTwoLnFB: neg2LnFB,
			RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale, Pos3DAddr: r.chunkPos3DAddr,
		}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAIdxPoolK, unsafe.Pointer(&pcPK), uint64(uint32(unsafe.Sizeof(pcPK))), hsa.D3(uint32(q.newB), 1, 1))
	}
	if r.basePos == 0 && r.T > 0 {
		e.cmdCopyBytes(e.cbA, q.idxKBDA, ws.HostIdxK.Addr, uint64(cfg.IdxKeyDim)*4)
	}
	if remIdxStart := q.totalB * cfg.CompressRatio; remIdxStart < r.basePos+r.T {
		tRem := remIdxStart - r.basePos
		byteOff := uint64(tRem) * uint64(cfg.IdxKeyDim) * 4
		e.cmdCopyBytes(e.cbA, q.idxKBDA+byteOff, ws.HostIdxK.Addr+byteOff, uint64(r.basePos+r.T-remIdxStart)*uint64(cfg.IdxKeyDim)*4)
	}
	if q.shortCtx {
		r.recordQSAShortCtx(q)
	} else {
		r.recordQSALongCtx(q, neg2LnFB)
	}
	return r.submitQSAGPUIdxAttn(q)
}

func (r *prefillChunkRun) recordQSALongCtx(q *prefillQSAJob, neg2LnFB float32) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	pcNQ := isa.QSAIdxPoolPushConst{
		SrcAddr: q.idxQBDA, DstAddr: q.idxQF16BDA, NormWAddr: q.gl.idxQNormGPU,
		BasePos: uint32(r.basePos), Count: uint32(r.T),
		Eps: float32(cfg.RMSNormEps), NegTwoLnFB: neg2LnFB,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale, Pos3DAddr: r.chunkPos3DAddr,
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAIdxNormQ, unsafe.Pointer(&pcNQ), uint64(uint32(unsafe.Sizeof(pcNQ))), hsa.D3(1, uint32(r.T), 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	if q.newB > 0 && !q.deferPCIeUplink {
		offB := uint64(q.firstB) * uint64(cfg.IdxKeyDim) * 4
		e.cmdCopyBytes(e.cbA, ws.QSAPooledKDev.Addr, ws.QSAPooledK.Addr+offB, uint64(q.newB)*uint64(cfg.IdxKeyDim)*4)
	}
	pooledS8BDA := r.prepareQSAPooledS8(q)
	sc := r.initQSAScoreCtx(q, pooledS8BDA)
	r.recordQSAScoreAndStage(sc)
}

func (r *prefillChunkRun) recordQSAShortCtx(q *prefillQSAJob) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	e.kvPfStageLayer, e.kvPfStageReadyP, e.sealPfStageMode = -1, 0, 0
	if e.kvQuant.IsSealKV() && e.optInFast && r.T > 64 && e.pipeSealAttnF16Rot != nil && e.pipeSealStageFP16 != nil {
		totalPagesShort := (r.basePos + r.T + 3) / 4
		if e.bindKVPrefillStage(ws, r.T, totalPagesShort, q.selInBuf6K) && e.kvPfStageActiveCapP >= totalPagesShort {
			e.cmdSealStageFP16Linear(e.cbA, r.st, q.l, totalPagesShort)
		}
	}
	if q.newB > 0 {
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		offB := uint64(q.firstB) * uint64(cfg.IdxKeyDim) * 4
		e.cmdCopyBytes(e.cbA, ws.QSAPooledKDev.Addr, ws.QSAPooledK.Addr+offB, uint64(q.newB)*uint64(cfg.IdxKeyDim)*4)
	}
	pcSel := isa.QSAScorerPushConst{SelAddr: q.selBDA, WidthsAddr: q.widthsBDA, BasePos: uint32(r.basePos), T: uint32(r.T), SelStride: prefill.QSASelStride, TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio)}
	_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSel), uint64(uint32(unsafe.Sizeof(pcSel))), hsa.D3(uint32(r.T), 1, 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
}

func (r *prefillChunkRun) recordAsyncKVGatherCB(q *prefillQSAJob) (*hsa.PM4Recorder, error) {
	e := r.e
	if err := e.waitKVPrefetch(); err != nil {
		return nil, err
	}
	const gathWGs = uint32(4)
	gridWGs := uint32(q.nWriteP)
	pcGathAsync := q.pcGath
	if gridWGs > gathWGs {
		gridWGs = gathWGs
		pcGathAsync.Flags |= gathWGs << 16
	}
	e.hsaCtx.BeginCmd(e.kvCB)
	_ = e.hsaCtx.RecordDispatch(e.kvCB, e.pipeKVGather, unsafe.Pointer(&pcGathAsync), uint64(uint32(unsafe.Sizeof(pcGathAsync))), hsa.D3(gridWGs, 1, 1))
	if err := e.hsaCtx.EndCmd(e.kvCB); err != nil {
		return nil, err
	}
	return e.kvCB, nil
}

func (r *prefillChunkRun) submitQSAGPUIdxAttn(q *prefillQSAJob) (chan preStreamRes, uint64, *hsa.PM4Recorder, error) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_Attn", q.l)
	}
	asyncKVGather := q.deferPCIeUplink && e.kvQueue != 0 && e.kvCB != nil
	if q.deferPCIeUplink {
		if !asyncKVGather {
			_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeKVGather, unsafe.Pointer(&q.pcGath), uint64(uint32(unsafe.Sizeof(q.pcGath))), hsa.D3(uint32(q.nWriteP), 1, 1))
		}
		if q.newB > 0 {
			offB := uint64(q.firstB) * uint64(cfg.IdxKeyDim) * 4
			e.cmdCopyBytes(e.cbA, ws.QSAPooledKDev.Addr, ws.QSAPooledK.Addr+offB, uint64(q.newB)*uint64(cfg.IdxKeyDim)*4)
		}
	}
	e.recordPrefillQSAPart2Router(e.cbA, ps, prefillQSAAttnArgs{st: r.st, l: q.l, gl: q.gl, T: r.T, selBDA: q.selBDA, widthsBDA: q.widthsBDA, useQ16FFN: q.useQ16FFN})
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return nil, 0, nil, err
	}
	shCB := ps.cbShExp[q.l&1]
	e.hsaCtx.BeginCmd(shCB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(shCB, "Prefill/FFNPrep", q.l)
	}
	e.recordPrefillFFNPrepShExp(shCB, ps, q.gl, r.T, false)
	if e.GPUProf != nil {
		e.GPUProf.EndCB(shCB)
	}
	if err := e.hsaCtx.EndCmd(shCB); err != nil {
		return nil, 0, nil, err
	}
	var kvAsyncCB *hsa.PM4Recorder
	var err error
	if !q.pendingSealJob.active && asyncKVGather {
		if kvAsyncCB, err = r.recordAsyncKVGatherCB(q); err != nil {
			return nil, 0, nil, err
		}
	}
	preCh, shExpSig, err := r.submitWaitCBAWithPre(q.l, shCB, kvAsyncCB)
	if err != nil {
		return nil, 0, nil, err
	}
	var deferredSealQ2CB *hsa.PM4Recorder
	if q.pendingSealJob.active {
		if deferredSealQ2CB, err = e.recordSealDeferredQ2(r.st, q.pendingSealJob); err != nil {
			return nil, 0, nil, err
		}
	}
	if q.useDiffIdxS8 {
		r.st.idxPoolS8Synced[q.l] = q.totalB
	}
	r.launchAsyncQSAIdxSync(q)
	if r.prof != nil {
		r.prof.QSAMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
	}
	return preCh, shExpSig, deferredSealQ2CB, nil
}

func (r *prefillChunkRun) runPrefillQSACPUIdx(q *prefillQSAJob) error {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	if q.shortCtx {
		if e.GPUProf != nil {
			e.GPUProf.SetScope("Prefill/QSA_Attn", q.l)
		}
		pcSel := isa.QSAScorerPushConst{SelAddr: q.selBDA, WidthsAddr: q.widthsBDA, BasePos: uint32(r.basePos), T: uint32(r.T), SelStride: prefill.QSASelStride, TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio)}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSel), uint64(uint32(unsafe.Sizeof(pcSel))), hsa.D3(uint32(r.T), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		e.recordPrefillQSAPart2(e.cbA, ps, prefillQSAAttnArgs{st: r.st, l: q.l, gl: q.gl, T: r.T, selBDA: q.selBDA, widthsBDA: q.widthsBDA, useQ16FFN: q.useQ16FFN})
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
	if r.prof != nil {
		r.prof.QSAMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
		r.t0 = time.Now()
	}
	var tIdxCPU time.Time
	if e.GPUProf != nil {
		tIdxCPU = time.Now()
	}
	e.updateQSAIndexerChunk(r.st, qsaIndexerChunkArgs{l: q.l, gl: q.gl, ws: ws, basePos: r.basePos, T: r.T, normIdxQ: !q.shortCtx})
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Prefill/QSA", "IndexerCPU", float64(time.Since(tIdxCPU).Microseconds()))
	}
	if r.prof != nil {
		r.prof.QSAIdxMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
	}
	if q.shortCtx {
		return nil
	}
	return r.runPrefillQSACPUScoreAndAttn(q)
}

func (r *prefillChunkRun) runPrefillQSACPUScoreAndAttn(q *prefillQSAJob) error {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	if r.prof != nil {
		r.t0 = time.Now()
	}
	nBlocks := len(r.st.idxPooled[q.l]) / cfg.IdxKeyDim
	if err := e.ensureQSAScoreBuffersWithBudget(r.st, ws, nBlocks); err != nil {
		return err
	}
	if nBlocks > 0 {
		copy(ws.HQSAPooledK[:nBlocks*cfg.IdxKeyDim], r.st.idxPooled[q.l][:nBlocks*cfg.IdxKeyDim])
	}
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Prefill/QSA_Score", q.l)
	}
	pooledF32BDA := ws.QSAPooledK.Addr
	if nBlocks > 0 && ws.QSAPooledKDev != nil {
		if needF32Bytes := uint64(nBlocks) * uint64(cfg.IdxKeyDim) * 4; needF32Bytes <= ws.QSAPooledKDev.Size {
			e.cmdCopyBytes(e.cbA, ws.QSAPooledK.Addr, ws.QSAPooledKDev.Addr, needF32Bytes)
			e.hsaCtx.RecordBarrierCompute(e.cbA)
			pooledF32BDA = ws.QSAPooledKDev.Addr
		}
	}
	totalPagesAll := (r.basePos + r.T + 3) / 4
	pEndAll := totalPagesAll - 1
	useSealLin, useSealSel, useSel := r.evalQSAStageFlags(q, totalPagesAll, pEndAll)
	var usedBitsBDA uint64
	if useSel {
		usedBitsBDA, _ = r.recordQSAZeroStageBufs(nBlocks, false)
	}
	batchT := ws.QSAScoreBatchTokens()
	for tOff := 0; tOff < r.T; tOff += batchT {
		bt := min(r.T-tOff, batchT)
		pcSc := isa.QSAScorerPushConst{
			IdxQAddr: ws.HostIdxQ.Addr + uint64(tOff)*uint64(cfg.IdxHeads*cfg.IdxKeyDim)*4, PooledKAddr: pooledF32BDA,
			ScoresAddr: ws.QSAScores.Addr, GroupMaxAddr: ws.QSAGroupMax.Addr,
			SelAddr: q.selBDA + uint64(tOff)*prefill.QSASelStride*4, WidthsAddr: q.widthsBDA + uint64(tOff)*4,
			BasePos: uint32(r.basePos + tOff), T: uint32(bt), NBlocks: uint32(nBlocks),
			SelStride: prefill.QSASelStride, TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio), UsedBitsAddr: usedBitsBDA,
		}
		if r.basePos+tOff+bt > cfg.IdxTopK+cfg.CompressRatio-1 && nBlocks > 0 {
			_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAScorer, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32((nBlocks+63)/64), uint32((bt+127)/128), 1))
			e.hsaCtx.RecordBarrierCompute(e.cbA)
		}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32(bt), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
	r.recordQSAStageSelect(&qsaScoreCtx{q: q, useSealLinStg: useSealLin, useSealSelStg: useSealSel, useSelStg: useSel, totalPagesAll: totalPagesAll, pEndAll: pEndAll})
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_Attn", q.l)
	}
	e.recordPrefillQSAPart2(e.cbA, ps, prefillQSAAttnArgs{st: r.st, l: q.l, gl: q.gl, T: r.T, selBDA: q.selBDA, widthsBDA: q.widthsBDA, useQ16FFN: q.useQ16FFN})
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return err
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	if r.prof != nil {
		r.prof.QSAMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
	}
	return nil
}

func (r *prefillChunkRun) runPrefillQSALayer(l int, gl *gpuLayer, hc prefillHCReadArgs, useQ16FFN bool) (chan preStreamRes, uint64, *hsa.PM4Recorder, error) {
	e := r.e
	cfg := &e.Cfg
	if r.prof != nil {
		r.t0 = time.Now()
	}
	r.idxSyncWG.Wait()
	q := &prefillQSAJob{
		l: l, gl: gl, hc: hc, useQ16FFN: useQ16FFN,
		shortCtx:      (r.basePos + r.T) <= (cfg.IdxTopK + cfg.CompressRatio - 1),
		gpuIdxAligned: (r.basePos%cfg.CompressRatio == 0) && gl.idxKNormGPU != 0 && gl.idxQNormGPU != 0,
	}
	r.computeQSAScratchLayout(q)
	if err := e.waitKVPrefetch(); err != nil {
		return nil, 0, nil, err
	}
	q.firstB = len(r.st.idxPooled[l]) / cfg.IdxKeyDim
	q.totalB = (r.basePos + r.T) / cfg.CompressRatio
	q.newB = q.totalB - q.firstB
	if l < len(r.idxPrePackedWrote) && r.idxPrePackedWrote[l] {
		q.diffIdxWrote = true
		r.idxPrePackedWrote[l] = false
	}
	if err := r.prepareQSAGPUIdxPool(q); err != nil {
		return nil, 0, nil, err
	}
	if err := r.recordPrefillQSAProjAndKV(q); err != nil {
		return nil, 0, nil, err
	}
	if q.gpuIdxAligned {
		return r.runPrefillQSAGPUIdx(q)
	}
	return nil, 0, nil, r.runPrefillQSACPUIdx(q)
}

func (r *prefillChunkRun) prepareQSAGPUIdxPool(q *prefillQSAJob) error {
	if !q.gpuIdxAligned || q.totalB <= 0 {
		return nil
	}
	e := r.e
	cfg := &e.Cfg
	if err := e.ensureQSAScoreBuffersWithBudget(r.st, r.ps.ws, q.totalB); err != nil {
		return err
	}
	if e.optInFast && !q.shortCtx && len(r.st.idxPoolS8Buf) > q.l {
		prevSynced := r.st.idxPoolS8Synced[q.l]
		if err := e.syncSessionIdxPoolS8(r.st, q.l, q.totalB); err == nil {
			q.useDiffIdxS8 = true
			if r.st.idxPoolS8Synced[q.l] != prevSynced {
				q.diffIdxWrote = true
			}
		}
	}
	if !q.useDiffIdxS8 && q.firstB > 0 {
		copy(r.ps.ws.HQSAPooledK[:q.firstB*cfg.IdxKeyDim], r.st.idxPooled[q.l][:q.firstB*cfg.IdxKeyDim])
	}
	return nil
}
