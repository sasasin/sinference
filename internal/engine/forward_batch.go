package engine

import (
	"fmt"
	"math"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/iouring"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/quant"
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

// cmdMatVecBatch dispatches Y[0..T-1] = scale * W @ X[0..T-1] using Phase 4 optimized batched shaders.
// For T >= 2 (T=2..16), large Q8_0 SoA & Q6_K matrices automatically route to Wave32 16x16x16 CoopMatrix MMVQ (ONE pass over W!).
func (e *Engine) cmdMatVecBatch(cb *hsa.PM4Recorder, gt gpuTensor, xBDA, yBDA uint64, batchT int, scale float32, accum uint32) {
	if batchT <= 8 && (gt.typ == gguf.TypeQ6_K || gt.typ == gguf.TypeQ8_0) {
		cb.SetResourceLimits(hsa.MakeResourceLimits(224, 0))
		defer cb.SetResourceLimits(0)
	}
	l1, l2 := e.lutFor(gt.typ)
	if batchT == 1 && gt.typ == gguf.TypeQ6_K && gt.cols%512 == 0 {
		pc := isa.MatVecPushConst{
			WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
			LutAddr: l1, Lut2Addr: l2,
			Rows: gt.rows, Cols: gt.cols, Scale: scale, Accum: accum,
		}
		if gt.rows >= 16384 && e.pipeQ6T1_32R != nil {
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6T1_32R, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+31)/32, 1, 1))
			return
		}
		if gt.rows >= 1024 && gt.rows <= 3072 && e.pipeQ6T1_8R != nil {
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6T1_8R, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+7)/8, 1, 1))
			return
		}
		if gt.rows >= 1024 && e.pipeQ6T1_16R != nil {
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6T1_16R, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+15)/16, 1, 1))
			return
		}
	}
	if batchT >= 2 && batchT <= 16 {
		if gt.typ == gguf.TypeQ8_0 && gt.rows >= 1024 && gt.cols%128 == 0 {
			pc := isa.MatVecCoopPushConst{
				WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
				LutAddr: l1, Lut2Addr: l2,
				Rows: gt.rows, Cols: gt.cols, Scale: scale, Accum: accum, BatchT: uint32(batchT),
			}
			if batchT >= 16 && gt.rows < 10240 && gt.cols%256 == 0 && e.pipeQ8CoopV4 != nil {
				_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ8CoopV4, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+15)/16, 1, 1))
				return
			}
			if e.pipeQ8Coop != nil {
				_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ8Coop, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+15)/16, 1, 1))
				return
			}
		}
		if gt.typ == gguf.TypeQ6_K && gt.rows >= 1024 && gt.cols%256 == 0 {
			pc := isa.MatVecCoopPushConst{
				WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
				LutAddr: l1, Lut2Addr: l2,
				Rows: gt.rows, Cols: gt.cols, Scale: scale, Accum: accum, BatchT: uint32(batchT),
			}
			if batchT >= 9 {
				if gt.rows <= 32768 && e.pipeQ6CoopWMMA16 != nil {
					_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6CoopWMMA16, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+15)/16, 1, 1))
					return
				}
				if e.pipeQ6CoopWMMA != nil {
					_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6CoopWMMA, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+63)/64, 1, 1))
					return
				}
			}
			if gt.rows <= 32768 && e.pipeQ6Coop32 != nil {
				_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6Coop32, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+7)/8, 1, 1))
				return
			}
			if e.pipeQ6Coop != nil {
				_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6Coop, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+15)/16, 1, 1))
				return
			}
		}
	}
	for t0 := 0; t0 < batchT; t0 += 6 {
		bt := min(batchT-t0, 6)
		if gt.typ == gguf.TypeBF16 && gt.rows <= 320 && e.matVecBF16SmallPipes[bt-1] != nil {
			pc := isa.MatVecPushConst{
				WAddr:   gt.bda,
				XAddr:   xBDA + uint64(t0)*uint64(gt.cols)*4,
				YAddr:   yBDA + uint64(t0)*uint64(gt.rows)*4,
				LutAddr: l1, Lut2Addr: l2,
				Rows: gt.rows, Cols: gt.cols,
				Scale: scale, Accum: accum,
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.matVecBF16SmallPipes[bt-1], unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(gt.rows, 1, 1))
			continue
		}
		if gt.typ == gguf.TypeQ8_0 && gt.rows <= 320 && e.matVecQ8SmallPipes[bt-1] != nil {
			pc := isa.MatVecPushConst{
				WAddr:   gt.bda,
				XAddr:   xBDA + uint64(t0)*uint64(gt.cols)*4,
				YAddr:   yBDA + uint64(t0)*uint64(gt.rows)*4,
				LutAddr: l1, Lut2Addr: l2,
				Rows: gt.rows, Cols: gt.cols,
				Scale: scale, Accum: accum,
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.matVecQ8SmallPipes[bt-1], unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(gt.rows, 1, 1))
			continue
		}
		pipe := e.matVecBatchPipes[bt-1][gt.typ]
		if pipe != nil {
			pc := isa.MatVecPushConst{
				WAddr:   gt.bda,
				XAddr:   xBDA + uint64(t0)*uint64(gt.cols)*4,
				YAddr:   yBDA + uint64(t0)*uint64(gt.rows)*4,
				LutAddr: l1, Lut2Addr: l2,
				Rows: gt.rows, Cols: gt.cols,
				Scale: scale, Accum: accum,
			}
			gx := (gt.rows + 3) / 4
			if gt.typ == gguf.TypeQ8_0 {
				gx = (gt.rows + 7) / 8
			}
			_ = e.hsaCtx.RecordDispatch(cb, pipe, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(gx, 1, 1))
		} else {
			// Fallback to T=1 shader per token
			for k := 0; k < bt; k++ {
				t := t0 + k
				pc := isa.MatVecPushConst{
					WAddr:   gt.bda,
					XAddr:   xBDA + uint64(t)*uint64(gt.cols)*4,
					YAddr:   yBDA + uint64(t)*uint64(gt.rows)*4,
					LutAddr: l1, Lut2Addr: l2,
					Rows: gt.rows, Cols: gt.cols,
					Scale: scale, Accum: accum,
				}
				_ = e.hsaCtx.RecordDispatch(cb, e.matVecPipes[gt.typ], unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+3)/4, 1, 1))
			}
		}
	}
}

func (e *Engine) recordHCReadBatch(cb *hsa.PM4Recorder, T int, normBDA uint64, down, up, inj gpuTensor, withInj bool, hasPrev uint32, addCPUMiss bool, espLayer int) {
	cfg := &e.Cfg
	if addCPUMiss {
		pcAdd := isa.ElemPushConst{AAddr: e.cpuMissLayerBDA(espLayer), BAddr: e.scPrevOut.Addr, Count: uint32(T * cfg.D), Scale: 1.0}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint64(uint32(unsafe.Sizeof(pcAdd))), hsa.D3(uint32((T*cfg.D+127)/128), 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
	}
	var espAddr uint64
	var espSc float32
	if e.espLoaded && espLayer >= 0 && espLayer < cfg.BlockCount && e.espDirs[espLayer] != 0 {
		espAddr = e.espDirs[espLayer]
		espSc = e.espScales[espLayer]
	}
	pcHC := isa.HCWriteNormBatchPushConst{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: normBDA,
		PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		ESPDirAddr: espAddr, ESPFlagAddr: e.scESPFlag.Addr,
		D: uint32(cfg.D), HasPrev: hasPrev, DoNorm: 1, ESPScale: espSc,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), hsa.D3(4, uint32(T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	e.cmdMatVecBatch(cb, down, e.scXN.Addr, e.scLo.Addr, T, 1.0, 0)
	if withInj {
		e.cmdMatVecBatch(cb, inj, e.scXN.Addr, e.scPrevInj.Addr, T, 1.0, 0)
	}
	e.hsaCtx.RecordBarrierCompute(cb)

	pcSiLU := isa.ElemPushConst{AAddr: e.scLo.Addr, Count: uint32(T * cfg.HCLR)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSiLUDiv4, unsafe.Pointer(&pcSiLU), uint64(uint32(unsafe.Sizeof(pcSiLU))), hsa.D3(uint32((T*cfg.HCLR+63)/64), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	e.cmdMatVecBatch(cb, up, e.scLo.Addr, e.scUp.Addr, T, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)

	pcMix := isa.ElemPushConst{AAddr: e.scXN.Addr, BAddr: e.scUp.Addr, CAddr: e.scX.Addr, Count: uint32(cfg.D)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCMixUpBatch, unsafe.Pointer(&pcMix), uint64(uint32(unsafe.Sizeof(pcMix))), hsa.D3(uint32((cfg.D+127)/128), uint32(T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) cmdCopyF32(cb *hsa.PM4Recorder, srcBDA, dstBDA uint64, numFloats int) {
	nVec4 := uint32(numFloats / 4)
	wgs := min((nVec4+255)/256, 64)
	if wgs < 1 {
		wgs = 1
	}
	pc := isa.CopyVec4PushConst{
		SrcAddr: srcBDA,
		DstAddr: dstBDA,
		Count:   nVec4,
		Stride:  wgs * 256,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeCopyVec4, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(wgs, 1, 1))
}

func (e *Engine) recordGDNLayerPartA(cb *hsa.PM4Recorder, st *SessionState, l int, T int, commit bool, addCPUMiss bool) {
	cfg := &e.Cfg
	gl := &e.layers[l]
	gIdx := e.gdnLayerIdx[l]

	hasPrev := uint32(1)
	espLayer := l - 1
	switch l {
	case 0:
		// Copy CPU-prepared scRHost (initial embeddings) into pure DEVICE_LOCAL scR!
		e.cmdCopyF32(cb, e.scRHost.Addr, e.scR.Addr, T*cfg.HCD)
		e.hsaCtx.RecordBarrierCompute(cb)
		hasPrev = 0
		addCPUMiss = false
		espLayer = -1
	case cfg.PLELayer:
		// PLE GPU shader already flushed Layer 0 prevOut and updated pure DEVICE_LOCAL scR directly!
		hasPrev = 0
		addCPUMiss = false
		espLayer = -1
	}
	e.recordHCReadBatch(cb, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, hasPrev, addCPUMiss, espLayer)

	qkvDst := e.scQKVIn.Addr
	updHist := uint32(1)
	commitMode := uint32(1)
	workStateBDA := st.gdnStateBufs[l].Addr
	if !commit {
		qkvDst = e.scGDNQKV[gIdx].Addr
		updHist = 0
		commitMode = 0
		workStateBDA = e.scGDNWork.Addr
	}

	e.cmdMatVecBatch(cb, gl.attnQKV, e.scX.Addr, qkvDst, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.attnGate, e.scX.Addr, e.scZ.Addr, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.ssmAlpha, e.scX.Addr, e.scAlpha.Addr, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.ssmBeta, e.scX.Addr, e.scBeta.Addr, T, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)

	pcConv := isa.GDNConvBatchPushConst{
		QKVInAddr: qkvDst, QKVOutAddr: e.scQKVOut.Addr,
		HistAddr: st.gdnHistBufs[l].Addr, WeightAddr: gl.ssmConv1D,
		Channels: uint32(cfg.HCD), BatchT: uint32(T), UpdateHist: updHist,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeGDNConvBatch, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	var pcL2 struct {
		Addr uint64
		Pad0 uint32
		Pad1 uint32
	}
	pcL2.Addr = e.scQKVOut.Addr
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeGDNL2Batch, unsafe.Pointer(&pcL2), uint64(16), hsa.D3(32, uint32(T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	pcRec := isa.GDNRecurrenceBatchPushConst{
		QKVAddr: e.scQKVOut.Addr, ZAddr: e.scZ.Addr,
		AlphaAddr: e.scAlpha.Addr, BetaAddr: e.scBeta.Addr,
		DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA,
		NormWAddr: gl.ssmNorm, StateAddr: st.gdnStateBufs[l].Addr,
		WorkStateAddr: workStateBDA, LogAddr: e.scGDNLog[gIdx].Addr,
		OutAddr: e.scGDNOut.Addr, BatchT: uint32(T), CommitMode: commitMode,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeGDNRecBatch, unsafe.Pointer(&pcRec), uint64(uint32(unsafe.Sizeof(pcRec))), hsa.D3(uint32(cfg.SSMTimeRank), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	e.cmdMatVecBatch(cb, gl.ssmOut, e.scGDNOut.Addr, e.scPrevOut.Addr, T, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)

	// HC_FFN Read + Router + Shared Gate/Up/SwiGLU + SharedGateDot + Copy scX -> scXHost (for CPU miss)
	e.recordHCReadBatch(cb, T, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject, true, 1, false, -1)
	e.cmdMatVecBatch(cb, gl.ffnGateInp, e.scX.Addr, e.scRouter.Addr, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.ffnGateInpShexpGPU, e.scX.Addr, e.scShGateDot.Addr, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.ffnGateShexp, e.scX.Addr, e.scShGate.Addr, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.ffnUpShexp, e.scX.Addr, e.scShUp.Addr, T, 1.0, 0)
	e.cmdCopyF32(cb, e.scX.Addr, e.scXHost.Addr, T*cfg.D)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcShSwi := isa.ElemPushConst{AAddr: e.scShGate.Addr, BAddr: e.scShUp.Addr, CAddr: e.scShHid.Addr, Count: uint32(T * cfg.SharedFFNDim)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSwiGLU, unsafe.Pointer(&pcShSwi), uint64(uint32(unsafe.Sizeof(pcShSwi))), hsa.D3(uint32((T*cfg.SharedFFNDim+63)/64), 1, 1))
}

// preRecordGDNBuffers pre-records PM4_IB command buffers for all 36 GDN layers across T=1..4 & withMiss=0..1.
// Eliminates per-step recording overhead while still supporting dynamic ESP toggle via scESPFlag.
func (e *Engine) preRecordGDNBuffers(st *SessionState) error {
	for bt := 1; bt <= 5; bt++ {
		commit := (bt == 1)
		for wm := range 2 {
			for l := 0; l < e.Cfg.BlockCount; l++ {
				gIdx := e.gdnLayerIdx[l]
				if gIdx < 0 {
					continue
				}
				cb, err := e.cmdPool.Alloc()
				if err != nil {
					return err
				}
				e.hsaCtx.BeginCmd(cb)
				e.recordGDNLayerPartA(cb, st, l, bt, commit, wm == 1)
				if err := e.hsaCtx.EndCmd(cb); err != nil {
					return err
				}
				e.preRecGDN[bt-1][wm][gIdx] = cb
			}
		}
	}
	return nil
}

// ForwardBatch executes T tokens (1 <= T <= MaxBatchT) through all 48 layers in ONE Phase-4 optimized batched pass!
// If commit == true, recurrent/conv/KV/PLE states are committed immediately (used for T=1 decode and prompt prefill).
// If commit == false (speculative verify window), states are held tentatively until CommitBatch(st, acceptedK) is called.
// Returns flat logits [T * VocabSize] if computeLogits == true, and populates st.LastR[:T*HCD] with layer-47 final R!
func (e *Engine) ForwardBatch(st *SessionState, tokens []int32, computeLogits bool, espOn bool, commit bool) ([]float32, error) {
	return e.forwardBatchCore(st, tokens, computeLogits, espOn, commit, false, false, false, nil)
}

func (e *Engine) forwardBatchCore(
	st *SessionState,
	tokens []int32,
	computeLogits bool,
	espOn bool,
	commit bool,
	greedyArgmax bool,
	gpuSample bool,
	borrowLogits bool,
	outTopIDs []int32,
) ([]float32, error) {
	T := len(tokens)
	if T < 1 || T > MaxBatchT {
		return nil, fmt.Errorf("ForwardBatch: invalid batch size T=%d (must be 1..%d)", T, MaxBatchT)
	}
	if err := e.waitKVPrefetch(); err != nil {
		return nil, err
	}
	if e.pfAutoSpilledSegs > 0 || e.kvPfStageK != nil {
		e.reclaimAutoSpilledPrefillVRAMForSession(st, st.Pos)
	}
	cfg := &e.Cfg
	basePos := st.Pos
	oldTokLen := len(st.Tokens)
	st.Tokens = append(st.Tokens, tokens...)

	// Update dynamic ESP flag in ReBAR (zero CB re-recording!: 0=off, 1=project, 2=add)
	if espOn && e.espLoaded {
		if e.espModeAdd {
			e.hESPFlag[0] = 2
		} else {
			e.hESPFlag[0] = 1
		}
	} else {
		e.hESPFlag[0] = 0
	}

	if !commit {
		st.pendingT = T
		st.pendingOldPos = basePos
		st.pendingOldTokLen = oldTokLen
		for l := 0; l < cfg.BlockCount; l++ {
			if e.layers[l].isQSA {
				st.pendingIdxKLen[l] = st.idxKRaw[l].Len()
				st.pendingIdxPoolLen[l] = len(st.idxPooled[l])
			}
		}
	}

	prof := e.ProfileDecode
	var t0 time.Time
	if prof != nil {
		prof.Steps++
		prof.Tokens += T
		t0 = time.Now()
	}

	// Synchronously probe the 128 MiB PLE slab cache FIRST (zero goroutine, zero channel, zero copy!).
	// On 100% cache hit, slab sets are deduplicated & dequantized directly into e.hPLEEmb inline (~1-15 us),
	// completely eliminating goroutine spawn, heap allocs, and Layer-0 VkEvent wait overhead.
	// Only cache-missed unique sets launch an asynchronous O_DIRECT io_uring read overlapped with emb & Layer 0.
	var pleMisses iouring.PLESetMisses
	var pleDone chan struct{}
	var pleErr error
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
		var tPLESync time.Time
		if prof != nil {
			tPLESync = time.Now()
		}
		var keys2Buf, keys3Buf [MaxBatchT]uint64
		for t := range T {
			keys2Buf[t], keys3Buf[t] = e.pleHashKeys(st.Tokens, oldTokLen+t)
		}
		var allHit bool
		var errPLE error
		pleMisses, allHit, errPLE = e.pleReader.TryReadSetsDirect(keys2Buf[:T], keys3Buf[:T], e.dequantPLESetToEmb)
		if errPLE != nil {
			return nil, errPLE
		}
		if !allHit {
			needBytes := (pleMisses.NMiss2 + pleMisses.NMiss3) * 8 * int(e.pleRowBytes)
			if len(e.pleMissScratch) < needBytes {
				e.pleMissScratch = make([]byte, MaxBatchT*16*int(e.pleRowBytes))
			}
			missArg := pleMisses
			pleDone = make(chan struct{})
			go func() {
				pleErr = e.pleReader.ReadMissedSets(&missArg, cfg.PLEHeadSizes, cfg.PLEHeadOffsets, e.pleMissScratch)
				close(pleDone)
			}()
			defer func() {
				if pleDone != nil {
					<-pleDone
				}
			}()
		}
		if prof != nil {
			prof.PLEMS += float64(time.Since(tPLESync).Microseconds()) / 1000.0
		}
	}
	finishPLEMisses := func() error {
		if pleDone == nil {
			return nil
		}
		var tJoin time.Time
		if prof != nil {
			tJoin = time.Now()
		}
		<-pleDone
		pleDone = nil
		if pleErr != nil {
			return pleErr
		}
		errDQ := e.dequantPLEMissedSets(&pleMisses, e.pleMissScratch)
		if prof != nil {
			prof.PLEMS += float64(time.Since(tJoin).Microseconds()) / 1000.0
		}
		return errDQ
	}

	// 1. Decode token embeddings (IQ4_XS) — or inject multimodal visual embeddings at <|image_pad|> — and replicate across 4 HC streams in ReBAR scR[0..T-1]
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	var emb [2560]float32
	for t := range T {
		if imgVec := st.activeImgEmbeds[basePos+t]; imgVec != nil {
			copy(emb[:], imgVec)
		} else {
			embOff := uint64(tokens[t]) * embRB
			if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
				return nil, err
			}
		}
		tBase := t * cfg.HCD
		for c := 0; c < cfg.HC; c++ {
			copy(e.hR[tBase+c*cfg.D:tBase+(c+1)*cfg.D], emb[:])
		}
	}
	var batchPos3DAddr uint64
	if len(st.activePos3D) > 0 || st.MRoPEDelta != 0 {
		for t := range T {
			p3 := st.ropePos3D(basePos + t)
			e.hPos3D[t*3+0] = p3[0]
			e.hPos3D[t*3+1] = p3[1]
			e.hPos3D[t*3+2] = p3[2]
		}
		batchPos3DAddr = e.scPos3D.Addr
	}
	if prof != nil {
		prof.EmbMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}

	hasPrev := uint32(0)
	pendingCPUMiss := false
	skipNextPartA := false
	var megaInFlightSig uint64 // Layer l already chain-submitted on e.semGPU (0 = not yet submitted)
	var megaChainWait uint64   // Previous layer sigVal to chain-wait on (eliminates GDN->QSA bubble too!)
	cbPair := [2]*hsa.PM4Recorder{e.cbA, e.cbB}
	var cbSig [2]uint64
	cbSlot := 0
	acquireCB := func() (*hsa.PM4Recorder, int, error) {
		slot := cbSlot
		if cbSig[slot] != 0 {
			if err := e.hsaCtx.WaitTimeline(e.semGPU, cbSig[slot], math.MaxUint64); err != nil {
				return nil, 0, err
			}
			cbSig[slot] = 0
		}
		cbSlot = 1 - slot
		return cbPair[slot], slot, nil
	}
	useMega := (e.mega != nil && !e.disableMegakernel && st == e.activeSession && T <= MaxBatchT)
	e.flushExpTableDirty()
	usePreRec := (st == e.activeSession && ((T == 1) == commit) && e.GPUProf == nil && (T <= 5 || useMega))
	if usePreRec && useMega && !e.mega.preRecRecorded[T-1] {
		if err := e.ensurePreRecGDN(st, T); err != nil {
			usePreRec = false
		}
	}

	// Chain any in-flight async CommitBatch directly into Layer 0 on e.semGPU (zero CPU stall!)
	if e.pendingCommitSig != 0 {
		if useMega {
			megaChainWait = e.pendingCommitSig
			e.pendingCommitSig = 0
		} else {
			if err := e.waitPendingCommit(); err != nil {
				return nil, err
			}
		}
	}

	// Phase 20 / Issue #18 Fast Path: Unified Zero-Sync Pre-Recorded 48-Layer + PLE + LMHead Timeline Chain!
	// Zero dynamic CB recordings, zero QSA WaitTimeline stalls, zero VecAddScaled dispatches, zero GPU spin-waits!
	// Handles BOTH shortCtx (<= 2,051) via preRecChain47 AND longCtx (> 2,051..1M) via GPU-indexed preRecChain47Long!
	if prof != nil && T >= 9 {
		prof.WideT9PlusCalls++
	}
	shortCtxAll := (basePos + T) <= (cfg.IdxTopK + cfg.CompressRatio - 1)
	longCtxGPU1CB := !shortCtxAll && e.gpuDecodeIdxEnabled() && len(e.ramSegs) > 0 && T <= MaxBatchT
	useSingleCB := len(e.ramSegs) > 0 && T <= MaxBatchT
	if useMega && usePreRec && (shortCtxAll || longCtxGPU1CB) && batchPos3DAddr == 0 && (e.kvQuant == KVQuantINT8 || (e.kvQuant.IsSealKV() && useSingleCB)) && computeLogits {
		mode := 1
		if greedyArgmax && e.scLogitsDev != nil && e.pipeArgmaxTop1S1 != nil && e.pipeArgmaxTop1S2 != nil {
			mode = 0
		} else if gpuSample && e.scLogitsDev != nil && e.pipeSamplePenalty != nil && e.pipeSampleTopKS1 != nil && e.pipeSampleVerifyS2 != nil {
			mode = 2
		}
		var tChain time.Time
		if prof != nil {
			tChain = time.Now()
		}
		// 1. Ensure all 12 QSA layers have SysRAM backing & write pages [pStart..pEnd] resident in VRAM!
		if e.kvQuant.IsSealKV() {
			if errPre := e.preSealPendingDecodeBlocks(st, basePos, T); errPre != nil {
				return nil, errPre
			}
		} else {
			for l := 0; l < cfg.BlockCount; l++ {
				if !e.layers[l].isQSA {
					continue
				}
				pStart, pEnd, errKVW := e.ensureKVWritePages(st, l, basePos, T)
				if errKVW != nil {
					return nil, errKVW
				}
				ks := st.kvLayers[l]
				if shortCtxAll {
					var shortMiss []int32
					for p := range pStart {
						if ks.pageToSlot[p] < 0 {
							shortMiss = append(shortMiss, int32(p))
						}
					}
					if len(shortMiss) > 0 {
						var mSlots []uint32
						for _, lp := range shortMiss {
							vs, _ := ks.PinOrAlloc(lp)
							mSlots = append(mSlots, uint32(vs))
						}
						if err := e.stageMissPagesToVRAM(st, l, shortMiss, mSlots, false); err != nil {
							return nil, err
						}
					}
				}
				if pEnd+1 > ks.touchedPages {
					ks.touchedPages = pEnd + 1
				}
			}
		}
		var errChain error
		switch {
		case !shortCtxAll:
			if errPrep := e.prepareGPUDecodeIdxStep(st, basePos, T); errPrep != nil {
				errChain = errPrep
			} else {
				errChain = e.ensurePreRecChain47Long(st, T, mode)
			}

		case useSingleCB:
			errChain = e.ensurePreRecChain47(st, T, mode)

		default:
			errChain = e.ensurePreRecFullChain(st, T, mode)

		}
		if errChain == nil {
			// 2. Write live ReBAR scalars ONCE for all 12 QSA layers!
			e.hLiveBasePos[0] = uint32(basePos)
			if shortCtxAll {
				for t := range T {
					e.hWidths[t] = uint32(basePos + t + 1)
				}
			}
			ms := e.mega

			// 3. Submit ALL 48 layers + PLE + LMHead in ONE SINGLE vkQueueSubmit2 (useSingleCB), or Layer 0 + per-layer CBs!
			var wSem *hsa.Timeline
			wVal := megaChainWait
			if wVal != 0 {
				wSem = e.semGPU
			}
			var curSig uint64
			deferredPostWaitMode := -1
			if useSingleCB {
				syncMode := e.currentSyncMode()
				var curWinSeq uint32
				if syncMode == syncModeEvent || syncMode == syncModeFast {
					for l := 0; l < cfg.BlockCount; l++ {
						ms.layerEv[l].Reset()
					}
					if syncMode == syncModeFast {
						ms.winSeq++
						curWinSeq = ms.winSeq
						ms.hWinSeq[0] = curWinSeq
					}
				} else {
					ms.layerEv[0].Reset() // Only Layer 0 uses host event (PLE + L0 miss barrier)!
					ms.winSeq++
					curWinSeq = ms.winSeq
					ms.hWinSeq[0] = curWinSeq
				}
				e.semSeq++
				curSig = e.semSeq
				chainCB := ms.preRecChain47[T-1][0][mode]
				if !shortCtxAll {
					chainCB = ms.preRecChain47Long[T-1][mode]
					if prof != nil {
						prof.Long1CBHits++
					}
				}
				if err := e.hsaCtx.SubmitTimeline(0, chainCB, wSem, wVal, e.semGPU, curSig); err != nil {
					return nil, err
				}
				// TDR / hang safety valve: if PLE read or anything panics/returns early, unblock all waiting GPU layers immediately!
				chainCompleted := false
				defer func() {
					if !chainCompleted {
						e.signalLayerDone(0)
						if syncMode == syncModeEvent || syncMode == syncModeFast {
							for dl := 1; dl < cfg.BlockCount; dl++ {
								e.signalLayerDone(dl)
							}
						} else {
							for dl := 0; dl < cfg.BlockCount; dl++ {
								atomic.StoreUint32(&ms.hCPUDoneSeq[dl*32], 0xFFFFFFFF)
							}
						}
					}
				}()
				_, _ = e.waitDoorbellAndRunCPUMissesFull(0, T, prof, true, syncMode != syncModeEvent)
				// Join any cache-missed async io_uring PLE read & dequantize into e.hPLEEmb, then release Layer-0 VkEvent!
				if err := finishPLEMisses(); err != nil {
					return nil, err
				}
				e.signalLayerDone(0)
				if prof != nil {
					prof.GDNPartAMS += float64(time.Since(tChain).Microseconds()) / 1000.0
				}
				switch syncMode {
				case syncModeFast:
					for l := 1; l < cfg.BlockCount; l++ {
						var tL time.Time
						if prof != nil {
							tL = time.Now()
						}
						e.waitDoorbellAndRunCPUMissesFast(l, T, curWinSeq, prof)
						if prof != nil {
							dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
							if e.layers[l].isQSA {
								prof.QSAPart1MS += dtMS
							} else {
								prof.GDNPartAMS += dtMS
							}
						}
					}
					deferredPostWaitMode = syncModeFast
				case syncModeEvent:
					for l := 1; l < cfg.BlockCount; l++ {
						var tL time.Time
						if prof != nil {
							tL = time.Now()
						}
						_ = e.waitDoorbellAndRunCPUMisses(l, T, prof)
						if prof != nil {
							dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
							if e.layers[l].isQSA {
								prof.QSAPart1MS += dtMS
							} else {
								prof.GDNPartAMS += dtMS
							}
						}
					}
				case syncModeIndirect:
					for l := 1; l < cfg.BlockCount; l++ {
						var tL time.Time
						if prof != nil {
							tL = time.Now()
						}
						e.waitDoorbellAndRunCPUMissesIndirect(l, T, curWinSeq, prof)
						if prof != nil {
							dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
							if e.layers[l].isQSA {
								prof.QSAPart1MS += dtMS
							} else {
								prof.GDNPartAMS += dtMS
							}
						}
					}
					// All 48 layers' ChosenEID lines are already fenced: overlap RecordAccess with GPU LMHead!
					e.recordDeferredAdaptAndMetrics(T, false)
				default: // syncModeSparse
					e.runSparseCPUMissLoop(T, curWinSeq, prof)
					deferredPostWaitMode = syncModeSparse
				}
				chainCompleted = true
			} else {
				if err := e.hsaCtx.SubmitTimeline(0, ms.preRecFullGDN[T-1][0][0], wSem, wVal, nil, 0); err != nil {
					return nil, err
				}
				hasMiss := e.waitDoorbellAndRunCPUMisses(0, T, prof)
				if err := finishPLEMisses(); err != nil {
					return nil, err
				}
				wmPLE := 0
				if hasMiss {
					wmPLE = 1
					hasMiss = false
				}
				if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
					if err := e.hsaCtx.SubmitTimeline(0, ms.preRecPLE[T-1][wmPLE], nil, 0, nil, 0); err != nil {
						return nil, err
					}
				}
				wm1 := 0
				if hasMiss {
					wm1 = 1
				}
				if err := e.hsaCtx.SubmitTimeline(0, ms.preRecFullGDN[T-1][wm1][e.gdnLayerIdx[1]], nil, 0, nil, 0); err != nil {
					return nil, err
				}
				if prof != nil {
					prof.GDNPartAMS += float64(time.Since(tChain).Microseconds()) / 1000.0
				}
				for l := 1; l < cfg.BlockCount; l++ {
					var tL time.Time
					if prof != nil {
						tL = time.Now()
					}
					miss := e.waitDoorbellAndRunCPUMisses(l, T, prof)
					wm := 0
					if miss {
						wm = 1
					}
					if l+1 < cfg.BlockCount {
						var nextCB *hsa.PM4Recorder
						if e.layers[l+1].isQSA {
							nextCB = ms.preRecFullQSA[T-1][wm][e.qsaLayerIdx[l+1]]
						} else {
							nextCB = ms.preRecFullGDN[T-1][wm][e.gdnLayerIdx[l+1]]
						}
						if err := e.hsaCtx.SubmitTimeline(0, nextCB, nil, 0, nil, 0); err != nil {
							return nil, err
						}
					} else {
						e.semSeq++
						lmSig := e.semSeq
						if err := e.hsaCtx.SubmitTimeline(0, ms.preRecLMHead[T-1][wm][mode], nil, 0, e.semGPU, lmSig); err != nil {
							return nil, err
						}
						curSig = lmSig
					}
					if prof != nil {
						dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
						if e.layers[l].isQSA {
							prof.QSAPart1MS += dtMS
						} else {
							prof.GDNPartAMS += dtMS
						}
					}
				}
			}

			// 5. ONE single WaitTimeline at the very end for LMHead + Argmax + all 12 QSA idxKRaw!
			var tLM time.Time
			if prof != nil {
				tLM = time.Now()
			}
			if err := e.hsaCtx.WaitTimeline(e.semGPU, curSig, math.MaxUint64); err != nil {
				return nil, err
			}
			if deferredPostWaitMode == syncModeSparse || deferredPostWaitMode == syncModeFast {
				// WaitTimeline guarantees visibility of all 48 layers' posted ChosenEID / TotalHits / MissCount writes!
				e.recordDeferredAdaptAndMetrics(T, true)
			}
			if prof != nil {
				prof.LMHeadMS += float64(time.Since(tLM).Microseconds()) / 1000.0
				_ = tChain
			}

			// 5. Update host Block Indexer state for all 12 QSA layers in one clean pass (~15 us total!)
			for l := 0; l < cfg.BlockCount; l++ {
				if !e.layers[l].isQSA {
					continue
				}
				gl := &e.layers[l]
				qIdx := e.qsaLayerIdx[l]
				qBase := qIdx * MaxBatchT * cfg.IdxKeyDim
				for t := range T {
					pos := basePos + t
					rawK := make([]float32, cfg.IdxKeyDim)
					copy(rawK, e.hIdxKRaw[qBase+t*cfg.IdxKeyDim:qBase+(t+1)*cfg.IdxKeyDim])
					st.idxKRaw[l].Append(rawK)
					if pos == 0 {
						rmsNormCPU(st.idxDead[l], rawK, gl.idxKNorm, cfg.RMSNormEps)
						if e.ropeMScale != 1.0 {
							for d := 0; d < cfg.RoPEDim; d++ {
								st.idxDead[l][d] *= e.ropeMScale
							}
						}
					}
					nKV := pos + 1
					if nKV%cfg.CompressRatio == 0 {
						b := nKV/cfg.CompressRatio - 1
						meanK := make([]float32, cfg.IdxKeyDim)
						for j := 0; j < cfg.CompressRatio; j++ {
							src := st.idxKRaw[l].Get(b*cfg.CompressRatio + j)
							for d := 0; d < cfg.IdxKeyDim; d++ {
								meanK[d] += src[d]
							}
						}
						invR := float32(1.0 / float64(cfg.CompressRatio))
						for d := 0; d < cfg.IdxKeyDim; d++ {
							meanK[d] *= invR
						}
						var pooled [128]float32
						rmsNormCPU(pooled[:cfg.IdxKeyDim], meanK, gl.idxKNorm, cfg.RMSNormEps)
						applyPartialMRoPEYaRNCPU(pooled[:cfg.IdxKeyDim], st.ropePos3D(b*cfg.CompressRatio), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
						st.idxPooled[l] = append(st.idxPooled[l], pooled[:cfg.IdxKeyDim]...)
					}
				}
				if commit {
					st.idxKRaw[l].PrunePooled(basePos+T, cfg.CompressRatio, false)
				}
				if !shortCtxAll {
					// QSADecodePoolTailS8 already wrote the newly completed S8 blocks directly into st.idxPoolS8Buf[l]!
					st.idxPoolS8Synced[l] = len(st.idxPooled[l]) / cfg.IdxKeyDim
				}
			}
			if !shortCtxAll {
				// Launch async Queue-2 VRAM promotion of any >32K KV miss pages overlapped with MTP & host work!
				e.scheduleAsyncKVPromote(st, basePos, T, prof)
			}

			if commit {
				st.Pos += T
				if e.adapt != nil {
					e.adapt.StepWindow(e)
					e.Metrics.AdaptSwaps.Store(e.adapt.TotalSwaps())
				}
			}

			tCopy := time.Now()
			if e.mtp != nil {
				copy(st.LastR[:T*cfg.HCD], e.hR[:T*cfg.HCD])
			}
			if mode == 0 {
				for t := range T {
					outTopIDs[t] = int32(e.hTop1Out[t*4])
				}
				if prof != nil {
					prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
				}
				return nil, nil
			}
			if mode == 2 {
				if prof != nil {
					prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
				}
				return nil, nil
			}
			if borrowLogits {
				return e.hLogits[:T*cfg.VocabSize], nil
			}
			out := make([]float32, T*cfg.VocabSize)
			copy(out, e.hLogits[:T*cfg.VocabSize])
			if prof != nil {
				prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
			}
			return out, nil
		}
	}

	layerGPUIdxPrepared := false
	for l := 0; l < cfg.BlockCount; l++ {
		gl := &e.layers[l]

		if skipNextPartA {
			skipNextPartA = false
		} else {
			// --- Layer 1 PLE (100% GPU PLEApplyBatch + Layer-0 overlapped io_uring O_DIRECT!) ---
			if gl.hasPLE {
				if prof != nil {
					t0 = time.Now()
				}
				if err := finishPLEMisses(); err != nil {
					return nil, err
				}

				// ONE SINGLE GPU submit: Flush Layer 0 prevOut into scR + pleKey + pleValue + PLEApplyBatch (+ PLECommit if commit==true)!
				pleCB, pleSlot, err := acquireCB()
				if err != nil {
					return nil, err
				}
				e.hsaCtx.BeginCmd(pleCB)
				if e.GPUProf != nil {
					e.GPUProf.BeginCB(pleCB, "Decode/PLE", l)
				}
				if pendingCPUMiss {
					pcAdd := isa.ElemPushConst{AAddr: e.scCPUMiss.Addr, BAddr: e.scPrevOut.Addr, Count: uint32(T * cfg.D), Scale: 1.0}
					_ = e.hsaCtx.RecordDispatch(pleCB, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint64(uint32(unsafe.Sizeof(pcAdd))), hsa.D3(uint32((T*cfg.D+127)/128), 1, 1))
					e.hsaCtx.RecordBarrierCompute(pleCB)
					pendingCPUMiss = false
				}
				pcFlush := isa.HCWriteNormBatchPushConst{
					RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: gl.hcAttnNorm,
					PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
					ESPFlagAddr: e.scESPFlag.Addr,
					D:           uint32(cfg.D), HasPrev: hasPrev, DoNorm: 0,
				}
				_ = e.hsaCtx.RecordDispatch(pleCB, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), hsa.D3(4, uint32(T), 1))
				e.cmdMatVecBatch(pleCB, gl.pleKey, e.scPLEEmb.Addr, e.scPLEKey.Addr, T, 1.0, 0)
				e.cmdMatVecBatch(pleCB, gl.pleValue, e.scPLEEmb.Addr, e.scPLEVal.Addr, T, 1.0, 0)
				e.hsaCtx.RecordBarrierCompute(pleCB)

				pcPLE := isa.PLEBatchPushConst{
					RAddr: e.scR.Addr, KeyAddr: e.scPLEKey.Addr, ValAddr: e.scPLEVal.Addr,
					NormKeyAddr: gl.pleNormKeyGPU, NormQAddr: gl.pleNormQueryGPU, NormConvAddr: gl.pleNormConvGPU,
					ConvWAddr: gl.pleConv1DGPU, HistAddr: st.pleConvHistBuf.Addr, PendingAddr: st.plePendingBuf.Addr,
					BatchT: uint32(T),
				}
				_ = e.hsaCtx.RecordDispatch(pleCB, e.pipePLEApply, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(4, 1, 1))
				if commit {
					e.hsaCtx.RecordBarrierCompute(pleCB)
					_ = e.hsaCtx.RecordDispatch(pleCB, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
				}
				if e.GPUProf != nil {
					e.GPUProf.EndCB(pleCB)
				}
				if err := e.hsaCtx.EndCmd(pleCB); err != nil {
					return nil, err
				}
				if useMega && e.GPUProf == nil {
					e.semSeq++
					pleSig := e.semSeq
					var wSem *hsa.Timeline
					wVal := megaChainWait
					if wVal != 0 {
						wSem = e.semGPU
					}
					if err := e.hsaCtx.SubmitTimeline(0, pleCB, wSem, wVal, e.semGPU, pleSig); err != nil {
						return nil, err
					}
					cbSig[pleSlot] = pleSig
					megaChainWait = pleSig
				} else {
					if err := e.hsaCtx.SubmitAndWait(0, pleCB); err != nil {
						return nil, err
					}
					if e.GPUProf != nil {
						_ = e.GPUProf.Flush()
					}
				}
				hasPrev = 0
				if prof != nil {
					prof.PLEMS += float64(time.Since(t0).Microseconds()) / 1000.0
				}
			}

			// --- Mixer + HC_FFN + Router + Shared Gate/Up/SwiGLU (+ GPU-Driven Doorbell MoE when useMega!) ---
			if !gl.isQSA {
				if prof != nil {
					t0 = time.Now()
				}
				if useMega {
					// Phase 7 Full-Layer GPU-Driven Doorbell Megakernel with Zero-Bubble Timeline Chaining:
					// ONE submit executes Part A -> GPURouterPlan (rings CPU Doorbell!) -> SharedDown + Indirect MoE!
					// While Layer l finishes MoE on GPU, CPU runs any AVX2 misses and IMMEDIATELY chain-submits Layer l+1
					// on e.semGPU -> ZERO inter-layer CPU-GPU bubbles across consecutive layers!
					var sigVal uint64
					if megaInFlightSig != 0 {
						sigVal = megaInFlightSig
						megaInFlightSig = 0
					} else {
						wm := 0
						if pendingCPUMiss {
							wm = 1
						}
						var targetCB *hsa.PM4Recorder
						dynSlot := -1
						if usePreRec {
							targetCB = e.mega.preRecFullGDN[T-1][wm][e.gdnLayerIdx[l]]
						} else {
							var err error
							targetCB, dynSlot, err = acquireCB()
							if err != nil {
								return nil, err
							}
							e.hsaCtx.BeginCmd(targetCB)
							if e.GPUProf != nil {
								e.GPUProf.BeginCB(targetCB, "Decode/GDN_PartA", l)
							}
							e.cmdMegaGDNPartA(targetCB, st, l, T, commit, wm == 1)
							e.hsaCtx.RecordBarrierCompute(targetCB)
							if e.GPUProf != nil {
								e.GPUProf.SetScope("Decode/GDN_MoE", l)
							}
							e.cmdGPURouterAndIndirectMoE(targetCB, l, T)
							if e.GPUProf != nil {
								e.GPUProf.EndCB(targetCB)
							}
							if err := e.hsaCtx.EndCmd(targetCB); err != nil {
								return nil, err
							}
						}
						e.semSeq++
						sigVal = e.semSeq
						var wSem *hsa.Timeline
						wVal := megaChainWait
						megaChainWait = 0
						if wVal != 0 {
							wSem = e.semGPU
						}
						if err := e.hsaCtx.SubmitTimeline(0, targetCB, wSem, wVal, e.semGPU, sigVal); err != nil {
							return nil, err
						}
						if dynSlot >= 0 {
							cbSig[dynSlot] = sigVal
						}
					}
					pendingCPUMiss = e.waitDoorbellAndRunCPUMisses(l, T, prof)
					switch {
					case usePreRec && l+1 < cfg.BlockCount && !e.layers[l+1].isQSA && l+1 != cfg.PLELayer:
						// Zero-bubble chain-submit Layer l+1 (GDN) while Layer l's MoE is still finishing on GPU!
						nextWM := 0
						if pendingCPUMiss {
							nextWM = 1
							pendingCPUMiss = false
						}
						nextCB := e.mega.preRecFullGDN[T-1][nextWM][e.gdnLayerIdx[l+1]]
						e.semSeq++
						nextSig := e.semSeq
						if err := e.hsaCtx.SubmitTimeline(0, nextCB, e.semGPU, sigVal, e.semGPU, nextSig); err != nil {
							return nil, err
						}
						megaInFlightSig = nextSig

					case e.GPUProf == nil && l+1 < cfg.BlockCount:
						// Zero-bubble handoff to next layer (PLE, dynamic T=5..16 GDN, or QSA): next layer chains on sigVal via double-buffered cbA/cbB!
						megaChainWait = sigVal

					default:
						var tWait time.Time
						if e.GPUProf != nil {
							tWait = time.Now()
						}
						if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
							return nil, err
						}
						if e.GPUProf != nil {
							e.GPUProf.RecordCPU("Decode/GDN", "WaitGPU_AfterDoorbell", float64(time.Since(tWait).Microseconds()))
							_ = e.GPUProf.Flush()
						}

					}
					if prof != nil {
						prof.GDNPartAMS += float64(time.Since(t0).Microseconds()) / 1000.0
					}
					hasPrev = 1
					continue
				}
				if usePreRec {
					wm := 0
					if pendingCPUMiss {
						wm = 1
						pendingCPUMiss = false
					}
					cb := e.preRecGDN[T-1][wm][e.gdnLayerIdx[l]]
					if err := e.hsaCtx.SubmitAndWait(0, cb); err != nil {
						return nil, err
					}
				} else {
					e.hsaCtx.BeginCmd(e.cbA)
					if e.GPUProf != nil {
						e.GPUProf.BeginCB(e.cbA, "Decode/GDN_PartA", l)
					}
					e.recordGDNLayerPartA(e.cbA, st, l, T, commit, pendingCPUMiss)
					pendingCPUMiss = false
					if e.GPUProf != nil {
						e.GPUProf.EndCB(e.cbA)
					}
					if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
						return nil, err
					}
					if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
						return nil, err
					}
					if e.GPUProf != nil {
						_ = e.GPUProf.Flush()
					}
				}
				if prof != nil {
					prof.GDNPartAMS += float64(time.Since(t0).Microseconds()) / 1000.0
				}
			} else {
				if prof != nil {
					t0 = time.Now()
				}
				// Fast-path Fused QSA (Part 1 + Part 2 in ONE SINGLE VkCommandBuffer!) when nKV <= 2051 (no sparse top-K needed!)
				qIdx := e.qsaLayerIdx[l]
				ks := st.kvLayers[l]
				pStart := basePos / 4
				pEnd := (basePos + T - 1) / 4
				var nWriteP int
				if !e.kvQuant.IsSealKV() {
					var errKVW error
					pStart, pEnd, errKVW = e.ensureKVWritePages(st, l, basePos, T)
					if errKVW != nil {
						return nil, errKVW
					}
					nWriteP = pEnd - pStart + 1
				}
				shortCtx := (basePos + T) <= (cfg.IdxTopK + cfg.CompressRatio - 1)
				useLayerGPUIdx := !shortCtx && e.gpuDecodeIdxEnabled() && batchPos3DAddr == 0
				if useLayerGPUIdx && !layerGPUIdxPrepared {
					if errPrep := e.prepareGPUDecodeIdxStep(st, basePos, T); errPrep != nil {
						useLayerGPUIdx = false
					} else {
						layerGPUIdxPrepared = true
					}
				}
				if shortCtx {
					if !e.kvQuant.IsSealKV() {
						// Ensure all prefix pages [0..pEnd] are resident (100% hit in normal flow = 0.00 ms!)
						var shortMiss []int32
						for p := 0; p < pStart; p++ {
							if ks.pageToSlot[p] < 0 {
								shortMiss = append(shortMiss, int32(p))
							}
						}
						if len(shortMiss) > 0 {
							var mSlots []uint32
							for _, lp := range shortMiss {
								vs, _ := ks.PinOrAlloc(lp)
								mSlots = append(mSlots, uint32(vs))
							}
							if err := e.stageMissPagesToVRAM(st, l, shortMiss, mSlots, false); err != nil {
								return nil, err
							}
						}
					}
					for t := range T {
						e.hWidths[t] = uint32(basePos + t + 1)
					}
				}

				decSlotBuf := e.kvDecSlotBuf[qIdx]
				decSlots := e.hKVDecSlot[qIdx]
				if !e.kvQuant.IsSealKV() {
					for pi := 0; pi < nWriteP; pi++ {
						decSlots[pi] = uint32(ks.pageToSlot[pStart+pi])
					}
				}

				qsaCB, qsaSlot, err := acquireCB()
				if err != nil {
					return nil, err
				}
				e.hsaCtx.BeginCmd(qsaCB)
				if e.GPUProf != nil {
					e.GPUProf.BeginCB(qsaCB, "Decode/QSA_Part1", l)
				}
				if useMega {
					e.cmdMegaQSAHC(qsaCB, e.mega.qsaLayerIdx[l], T, pendingCPUMiss)
				} else {
					e.recordHCReadBatch(qsaCB, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, hasPrev, pendingCPUMiss, l-1)
				}
				pendingCPUMiss = false

				e.cmdMatVecBatch(qsaCB, gl.attnQ, e.scX.Addr, e.scQFull.Addr, T, 1.0, 0)
				e.cmdMatVecBatch(qsaCB, gl.attnK, e.scX.Addr, e.scKCur.Addr, T, 1.0, 0)
				e.cmdMatVecBatch(qsaCB, gl.attnV, e.scX.Addr, e.scVCur.Addr, T, 1.0, 0)
				if !shortCtx {
					if useLayerGPUIdx {
						e.cmdMatVecBatch(qsaCB, gl.idxQProj, e.scX.Addr, e.scDecIdxQDev.Addr, T, 1.0, 0)
					} else {
						e.cmdMatVecBatch(qsaCB, gl.idxQProj, e.scX.Addr, e.scIdxQ.Addr, T, 1.0, 0)
					}
				}
				e.cmdMatVecBatch(qsaCB, gl.idxKProj, e.scX.Addr, e.scIdxKRaw.Addr, T, 1.0, 0)
				e.hsaCtx.RecordBarrierCompute(qsaCB)

				if e.kvQuant.IsSealKV() {
					if errSeal := e.cmdSealKVPrepAndSeal(qsaCB, sealPrepArgs{st: st, layer: l, gl: gl, basePos: basePos, T: T, qFullAddr: e.scQFull.Addr, kInAddr: e.scKCur.Addr, vInAddr: e.scVCur.Addr, pos3DAddr: batchPos3DAddr, isDecode: true}); errSeal != nil {
						return nil, errSeal
					}
				} else {
					pcQNorm := isa.QSANormRoPEKVBatchPushConst{
						QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
						QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
						KCacheAddr: st.qsaKCache[l].Addr, VCacheAddr: st.qsaVCache[l].Addr,
						KScaleAddr: st.qsaKScale[l].Addr, VScaleAddr: st.qsaVScale[l].Addr,
						BasePos: uint32(basePos), ResidentCells: uint32(st.residentCells),
						PageToSlotAddr:  ks.pageToSlotBuf.Addr,
						RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
						RoPEMScale:      e.ropeMScale,
						KVFlags:         e.kvFlags,
						Pos3DAddr:       batchPos3DAddr,
					}
					if e.kvQuant == KVQuantINT8 {
						_ = e.hsaCtx.RecordDispatch(qsaCB, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(T), 1))
					} else {
						_ = e.hsaCtx.RecordDispatch(qsaCB, e.pipeQSANormQuant, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(T), 1))
					}
					e.hsaCtx.RecordBarrierCompute(qsaCB)
					// Direct GPU Write-Through of newly written KV pages straight into SysRAM GTT (1..5 pages <= 20 KB -> < 1 us, 0 CPU copy!)
					pcGath := e.kvDirectTransferPC(st, l, decSlotBuf.Addr, 0, pStart, nWriteP)
					_ = e.hsaCtx.RecordDispatch(qsaCB, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), hsa.D3(uint32(nWriteP), 1, 1))
					if pStart+nWriteP > ks.touchedPages {
						ks.touchedPages = pStart + nWriteP
					}
				}

				if shortCtx || useLayerGPUIdx {
					selBDA := e.scSelIdent.Addr
					if useLayerGPUIdx {
						if e.GPUProf != nil {
							e.GPUProf.SetScope("Decode/QSA_GPUIdx", l)
						}
						e.cmdGPUDecodeIdx(qsaCB, gpuDecodeIdxArgs{st: st, layer: l, T: T, idxKCurBDA: e.scIdxKRaw.Addr, basePos: basePos, pos3DAddr: batchPos3DAddr})
						selBDA = e.scSel.Addr
					}
					if e.GPUProf != nil {
						e.GPUProf.SetScope("Decode/QSA_Attn", l)
					}
					// Fuse QSA Part 2 directly into the SAME command buffer (saves 12 kernel SubmitAndWaits/step!)
					sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
					pcAttn := isa.QSAAttentionBatchPushConst{
						QFullAddr:  e.scQFull.Addr,
						KCacheAddr: st.qsaKCache[l].Addr, VCacheAddr: st.qsaVCache[l].Addr,
						KScaleAddr: st.qsaKScale[l].Addr, VScaleAddr: st.qsaVScale[l].Addr,
						SelAddr: selBDA, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
						SelStride:      QSASelStride,
						PageToSlotAddr: ks.pageToSlotBuf.Addr,
						KVFlags:        attnKVFlags,
						SysKCacheAddr:  sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
					}
					if e.kvQuant.IsSealKV() {
						e.cmdSealKVAttention(qsaCB, sealAttnArgs{st: st, layer: l, qFullAddr: e.scQFull.Addr, selAddr: selBDA, widthsAddr: e.scWidths.Addr, outAddr: e.scQSAOut.Addr, selStride: QSASelStride, T: uint32(T)})
					} else {
						e.cmdQSAAttentionDecode(qsaCB, &pcAttn, T)
					}
					e.hsaCtx.RecordBarrierCompute(qsaCB)
					e.cmdMatVecBatch(qsaCB, gl.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr, T, 1.0, 0)
					e.hsaCtx.RecordBarrierCompute(qsaCB)

					if useMega {
						if e.GPUProf != nil {
							e.GPUProf.SetScope("Decode/QSA_MoE", l)
						}
						e.cmdMegaQSAFFNPrep(qsaCB, e.mega.qsaLayerIdx[l], T)
						e.hsaCtx.RecordBarrierCompute(qsaCB)
						e.cmdGPURouterAndIndirectMoE(qsaCB, l, T)
					} else {
						e.recordHCReadBatch(qsaCB, T, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject, true, 1, false, -1)
						e.cmdMatVecBatch(qsaCB, gl.ffnGateInp, e.scX.Addr, e.scRouter.Addr, T, 1.0, 0)
						e.cmdMatVecBatch(qsaCB, gl.ffnGateInpShexpGPU, e.scX.Addr, e.scShGateDot.Addr, T, 1.0, 0)
						e.cmdMatVecBatch(qsaCB, gl.ffnGateShexp, e.scX.Addr, e.scShGate.Addr, T, 1.0, 0)
						e.cmdMatVecBatch(qsaCB, gl.ffnUpShexp, e.scX.Addr, e.scShUp.Addr, T, 1.0, 0)
						e.cmdCopyF32(qsaCB, e.scX.Addr, e.scXHost.Addr, T*cfg.D)
						e.hsaCtx.RecordBarrierCompute(qsaCB)
						pcShSwi := isa.ElemPushConst{AAddr: e.scShGate.Addr, BAddr: e.scShUp.Addr, CAddr: e.scShHid.Addr, Count: uint32(T * cfg.SharedFFNDim)}
						_ = e.hsaCtx.RecordDispatch(qsaCB, e.pipeSwiGLU, unsafe.Pointer(&pcShSwi), uint64(uint32(unsafe.Sizeof(pcShSwi))), hsa.D3(uint32((T*cfg.SharedFFNDim+63)/64), 1, 1))
					}
				}

				if e.GPUProf != nil {
					e.GPUProf.EndCB(qsaCB)
				}
				if err := e.hsaCtx.EndCmd(qsaCB); err != nil {
					return nil, err
				}
				var qsaSigVal uint64
				qsaDoorbellDone := (shortCtx || useLayerGPUIdx) && useMega
				if qsaDoorbellDone {
					e.semSeq++
					qsaSigVal = e.semSeq
					var wSem *hsa.Timeline
					wVal := megaChainWait
					megaChainWait = 0
					if wVal != 0 {
						wSem = e.semGPU
					}
					if err := e.hsaCtx.SubmitTimeline(0, qsaCB, wSem, wVal, e.semGPU, qsaSigVal); err != nil {
						return nil, err
					}
					cbSig[qsaSlot] = qsaSigVal
					pendingCPUMiss = e.waitDoorbellAndRunCPUMisses(l, T, prof)
					// Zero-bubble chain-submit GDN Layer l+1 while QSA Layer l finishes MoE on GPU!
					if usePreRec && l+1 < cfg.BlockCount && !e.layers[l+1].isQSA && l+1 != cfg.PLELayer {
						nextWM := 0
						if pendingCPUMiss {
							nextWM = 1
							pendingCPUMiss = false
						}
						nextCB := e.mega.preRecFullGDN[T-1][nextWM][e.gdnLayerIdx[l+1]]
						e.semSeq++
						nextSig := e.semSeq
						if err := e.hsaCtx.SubmitTimeline(0, nextCB, e.semGPU, qsaSigVal, e.semGPU, nextSig); err != nil {
							return nil, err
						}
						megaInFlightSig = nextSig
					}
					// Wait for QSA Layer l completion before reading e.hIdxKRaw (overlapped with GDN l+1!)
					var tWait time.Time
					if e.GPUProf != nil {
						tWait = time.Now()
					}
					if err := e.hsaCtx.WaitTimeline(e.semGPU, qsaSigVal, math.MaxUint64); err != nil {
						return nil, err
					}
					cbSig[qsaSlot] = 0
					if e.GPUProf != nil {
						e.GPUProf.RecordCPU("Decode/QSA", "WaitGPU_AfterDoorbell", float64(time.Since(tWait).Microseconds()))
						_ = e.GPUProf.Flush()
					}
				} else {
					if megaChainWait != 0 {
						e.semSeq++
						qsaSigVal = e.semSeq
						wVal := megaChainWait
						megaChainWait = 0
						if err := e.hsaCtx.SubmitTimeline(0, qsaCB, e.semGPU, wVal, e.semGPU, qsaSigVal); err != nil {
							return nil, err
						}
						if err := e.hsaCtx.WaitTimeline(e.semGPU, qsaSigVal, math.MaxUint64); err != nil {
							return nil, err
						}
						if e.GPUProf != nil {
							_ = e.GPUProf.Flush()
						}
					} else {
						if err := e.hsaCtx.SubmitAndWait(0, qsaCB); err != nil {
							return nil, err
						}
						if e.GPUProf != nil {
							_ = e.GPUProf.Flush()
						}
					}
				}
				if prof != nil {
					prof.QSAPart1MS += float64(time.Since(t0).Microseconds()) / 1000.0
					t0 = time.Now()
				}

				// Maintain host Block Indexer state seamlessly so transitioning past 2051 tokens is bit-exact!
				kd := cfg.IdxKeyDim
				var meanK [128]float32
				var pooled [128]float32
				for t := range T {
					pos := basePos + t
					rawK := make([]float32, kd)
					copy(rawK, e.hIdxKRaw[t*kd:(t+1)*kd])
					st.idxKRaw[l].Append(rawK)
					if pos == 0 {
						rmsNormCPU(st.idxDead[l], rawK, gl.idxKNorm, cfg.RMSNormEps)
						if e.ropeMScale != 1.0 {
							for d := 0; d < cfg.RoPEDim; d++ {
								st.idxDead[l][d] *= e.ropeMScale
							}
						}
					}
					nKV := pos + 1
					if nKV%cfg.CompressRatio == 0 {
						b := nKV/cfg.CompressRatio - 1
						clear(meanK[:kd])
						for j := 0; j < cfg.CompressRatio; j++ {
							src := st.idxKRaw[l].Get(b*cfg.CompressRatio + j)
							for d := range kd {
								meanK[d] += src[d]
							}
						}
						invR := float32(1.0 / float64(cfg.CompressRatio))
						for d := range kd {
							meanK[d] *= invR
						}
						rmsNormCPU(pooled[:kd], meanK[:kd], gl.idxKNorm, cfg.RMSNormEps)
						applyPartialMRoPEYaRNCPU(pooled[:kd], st.ropePos3D(b*cfg.CompressRatio), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
						st.idxPooled[l] = append(st.idxPooled[l], pooled[:kd]...)
					}
				}
				if commit {
					st.idxKRaw[l].PrunePooled(basePos+T, cfg.CompressRatio, false)
				}
				if useLayerGPUIdx {
					st.idxPoolS8Synced[l] = len(st.idxPooled[l]) / kd
				}

				var needPages []int32
				sealMinP := 0
				sealMaxP := pEnd + 1
				if e.kvQuant.IsSealKV() {
					sealMinP = isa.SealKVSinkTokens / 4
					sealMaxP = st.sealLayers[l].sealedEnd / 4
				}
				// Fast path: when all pages up to pEnd fit in VRAM resident window and are already mapped,
				// skip page deduplication completely; otherwise use O(1) generation-stamped array (0 map allocs!).
				allResidentFast := !e.kvQuant.IsSealKV() && pEnd < ks.resPages
				if allResidentFast {
					for p := 0; p <= pEnd; p++ {
						if ks.pageToSlot[p] < 0 {
							allResidentFast = false
							break
						}
					}
				}
				var needGen uint32
				if !allResidentFast {
					if len(e.qsaNeedGen) <= pEnd {
						newSz := max(pEnd+1024, len(e.qsaNeedGen)*2)
						e.qsaNeedGen = make([]uint32, newSz)
					}
					e.qsaNeedCur++
					if e.qsaNeedCur == 0 {
						clear(e.qsaNeedGen)
						e.qsaNeedCur = 1
					}
					needGen = e.qsaNeedCur
					needPages = e.qsaNeedPages[:0]
					if !e.kvQuant.IsSealKV() {
						for p := pStart; p <= pEnd; p++ {
							e.qsaNeedGen[p] = needGen
							needPages = append(needPages, int32(p))
						}
					}
				}
				addNeedPage := func(lp int32) {
					if allResidentFast {
						return
					}
					p := int(lp)
					if e.kvQuant.IsSealKV() && (p < sealMinP || p >= sealMaxP) {
						return
					}
					if p >= len(e.qsaNeedGen) {
						grown := make([]uint32, p+1024)
						copy(grown, e.qsaNeedGen)
						e.qsaNeedGen = grown
					}
					if e.qsaNeedGen[p] != needGen {
						e.qsaNeedGen[p] = needGen
						needPages = append(needPages, lp)
					}
				}

				if !shortCtx && !useLayerGPUIdx {
					qDim := cfg.IdxHeads * kd
					totalBlocks := len(st.idxPooled[l]) / kd
					// Prepare normalized + Partial MRoPE YaRN queries for all T tokens in one flat buffer
					var qBuf [MaxBatchT * 8 * 128]float32
					qSlice := qBuf[:T*qDim]
					for t := range T {
						pos := basePos + t
						qOff := t * qDim
						copy(qSlice[qOff:qOff+qDim], e.hIdxQ[qOff:qOff+qDim])
						for ih := 0; ih < cfg.IdxHeads; ih++ {
							iq := qSlice[qOff+ih*kd : qOff+(ih+1)*kd]
							rmsNormCPU(iq, iq, gl.idxQNorm, cfg.RMSNormEps)
							applyPartialMRoPEYaRNCPU(iq, st.ropePos3D(pos), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
						}
					}
					// Score ALL T tokens x totalBlocks in ONE 12-core AVX2+FMA parallel dispatch (~0.11 ms at 32K!)
					var tSub time.Time
					if prof != nil {
						tSub = time.Now()
						prof.QSAIdxPrepMS += float64(tSub.Sub(t0).Microseconds()) / 1000.0
					}
					needScores := T * totalBlocks
					if cap(e.qsaScoreScratch) < needScores {
						e.qsaScoreScratch = make([]float32, needScores)
					}
					scoreBuf := e.qsaScoreScratch[:needScores]
					if totalBlocks > 0 {
						if e.optInFast {
							st.syncIdxPooledS8(l, kd)
							e.cpuPool.ScoreQSABlocksS8(qSlice, st.idxPooledS8[l][:totalBlocks*kd], st.idxPooledSc[l][:totalBlocks], scoreBuf, cpuexec.QSAIndexDims{BatchT: T, NHeads: cfg.IdxHeads, KeyDim: kd, NBlocks: totalBlocks})
						} else {
							e.cpuPool.ScoreQSABlocks(qSlice, st.idxPooled[l][:totalBlocks*kd], scoreBuf, cpuexec.QSAIndexDims{BatchT: T, NHeads: cfg.IdxHeads, KeyDim: kd, NBlocks: totalBlocks})
						}
					}
					if prof != nil {
						nowSub := time.Now()
						prof.QSAIdxScoMS += float64(nowSub.Sub(tSub).Microseconds()) / 1000.0
						tSub = nowSub
					}

					topBMax := cfg.IdxTopK / cfg.CompressRatio
					var nBlocksTok [MaxBatchT]int32
					var chosenFlat [MaxBatchT * 512]int32
					var chosenCnt [MaxBatchT]int32
					needParallelTopK := false
					for t := range T {
						nKV := basePos + t + 1
						if nKV > cfg.IdxTopK+cfg.CompressRatio-1 {
							nb := min(nKV/cfg.CompressRatio, totalBlocks)
							nBlocksTok[t] = int32(nb)
							needParallelTopK = true
						}
					}
					if needParallelTopK && topBMax <= 512 && totalBlocks > 0 {
						var tTK time.Time
						if prof != nil {
							tTK = time.Now()
						}
						e.cpuPool.SelectTopKBatch(scoreBuf, nBlocksTok[:T], chosenFlat[:T*topBMax], chosenCnt[:T], cpuexec.TopKBatchArgs{ScoreStride: totalBlocks, TopK: topBMax, BatchT: T})
						if prof != nil {
							prof.QSAIdxTopKMS += float64(time.Since(tTK).Microseconds()) / 1000.0
						}
					}

					var chosenBuf [512]int
					for t := range T {
						pos := basePos + t
						nKV := pos + 1
						selBase := t * QSASelStride
						if nKV <= cfg.IdxTopK+cfg.CompressRatio-1 {
							e.hWidths[t] = uint32(nKV)
							for p := range nKV {
								e.hSel[selBase+p] = uint32(p)
							}
							for pg := 0; pg <= (nKV-1)/4; pg++ {
								addNeedPage(int32(pg))
							}
						} else {
							nBlocksT := int(nBlocksTok[t])
							var tSel time.Time
							if prof != nil {
								tSel = time.Now()
							}
							idx := 0
							if topBMax <= 512 && totalBlocks > 0 {
								cnt := int(chosenCnt[t])
								cSlice := chosenFlat[t*topBMax : t*topBMax+cnt]
								for _, b32 := range cSlice {
									addNeedPage(b32)
									baseCell := uint32(b32) * uint32(cfg.CompressRatio)
									for j := 0; j < cfg.CompressRatio; j++ {
										e.hSel[selBase+idx] = baseCell + uint32(j) // raw logical cell ID!
										idx++
									}
								}
							} else {
								topB := min(topBMax, nBlocksT)
								chosen := selectTopKBlocks(scoreBuf[t*totalBlocks:t*totalBlocks+nBlocksT], 0, topB, chosenBuf[:0])
								for _, b := range chosen {
									addNeedPage(int32(b))
									baseCell := uint32(b * cfg.CompressRatio)
									for j := 0; j < cfg.CompressRatio; j++ {
										e.hSel[selBase+idx] = baseCell + uint32(j)
										idx++
									}
								}
							}
							if nBlocksT*cfg.CompressRatio < nKV {
								addNeedPage(int32(nBlocksT))
								for p := nBlocksT * cfg.CompressRatio; p < nKV; p++ {
									e.hSel[selBase+idx] = uint32(p)
									idx++
								}
							}
							e.hWidths[t] = uint32(idx)
							if prof != nil {
								prof.QSAIdxSelMS += float64(time.Since(tSel).Microseconds()) / 1000.0
							}
						}
					}
				}

				if prof != nil {
					prof.QSAIdxMS += float64(time.Since(t0).Microseconds()) / 1000.0
					t0 = time.Now()
				}
				if qsaDoorbellDone {
					if prof != nil {
						prof.QSAPart2MS += float64(time.Since(t0).Microseconds()) / 1000.0
					}
					hasPrev = 1
					continue
				}
				if !allResidentFast {
					e.qsaNeedPages = needPages
				}
				if !shortCtx && !useLayerGPUIdx {
					// Stage any missing selected KV pages from SysRAM into VRAM window directly fused into QSA_Part2 CB!
					// (Eliminates up to 12 synchronous GPU submit+wait roundtrips/step when Pos > KVResidentCells!)
					// If extreme small residentPages cannot hold all T tokens' union at once, run attention per token safely.
					attnPerTok := len(needPages) > ks.resPages
					sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
					kvMissCnt := 0
					if !attnPerTok {
						if len(needPages) > 0 {
							var tKVP time.Time
							if prof != nil {
								tKVP = time.Now()
							}
							var errKV error
							kvMissCnt, errKV = e.prepareMissPagesForAttn(st, l, needPages)
							if errKV != nil {
								return nil, errKV
							}
							if prof != nil {
								prof.KVPrepMS += float64(time.Since(tKVP).Microseconds()) / 1000.0
								prof.KVPageMisses += int64(kvMissCnt)
								prof.KVPageHits += int64(len(needPages) - kvMissCnt)
							}
						}
					} else {
						for ti := range T {
							w := int(e.hWidths[ti])
							selBase := ti * QSASelStride
							seen := make(map[int32]struct{}, 520)
							var tokPages []int32
							for j := range w {
								pg := int32(e.hSel[selBase+j] >> 2)
								if e.kvQuant.IsSealKV() && (int(pg) < sealMinP || int(pg) >= sealMaxP) {
									continue
								}
								if _, ok := seen[pg]; !ok {
									seen[pg] = struct{}{}
									tokPages = append(tokPages, pg)
								}
							}
							if err := e.ensurePagesResidentForAttn(st, l, tokPages); err != nil {
								return nil, err
							}
							e.hsaCtx.BeginCmd(e.cbA)
							pcA := isa.QSAAttentionBatchPushConst{
								QFullAddr:      e.scQFull.Addr + uint64(ti)*uint64(cfg.NHead*2*cfg.HeadDim)*4,
								KCacheAddr:     st.qsaKCache[l].Addr,
								VCacheAddr:     st.qsaVCache[l].Addr,
								KScaleAddr:     st.qsaKScale[l].Addr,
								VScaleAddr:     st.qsaVScale[l].Addr,
								SelAddr:        e.scSel.Addr + uint64(ti)*QSASelStride*4,
								WidthsAddr:     e.scWidths.Addr + uint64(ti)*4,
								OutAddr:        e.scQSAOut.Addr + uint64(ti)*uint64(cfg.NHead*cfg.HeadDim)*4,
								SelStride:      QSASelStride,
								PageToSlotAddr: ks.pageToSlotBuf.Addr,
								KVFlags:        attnKVFlags,
								SysKCacheAddr:  sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
							}
							if e.kvQuant.IsSealKV() {
								e.cmdSealKVAttention(e.cbA, sealAttnArgs{st: st, layer: l, qFullAddr: pcA.QFullAddr, selAddr: pcA.SelAddr, widthsAddr: pcA.WidthsAddr, outAddr: pcA.OutAddr, selStride: QSASelStride, T: 1})
							} else {
								e.cmdQSAAttentionDecode(e.cbA, &pcA, 1)
							}
							if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
								return nil, err
							}
							if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
								return nil, err
							}
						}
					}
					e.hsaCtx.BeginCmd(e.cbA)
					if e.GPUProf != nil {
						e.GPUProf.BeginCB(e.cbA, "Decode/QSA_Part2", l)
					}
					if !attnPerTok {
						if kvMissCnt > 0 {
							pcSc := e.kvDirectTransferPC(st, l, e.kvSlotMapBuf.Addr, e.kvLogMapBuf.Addr, 0, kvMissCnt)
							_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeKVScatter, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.D3(uint32(kvMissCnt), 1, 1))
							e.hsaCtx.RecordBarrierCompute(e.cbA)
						}
						pcAttn := isa.QSAAttentionBatchPushConst{
							QFullAddr:  e.scQFull.Addr,
							KCacheAddr: st.qsaKCache[l].Addr, VCacheAddr: st.qsaVCache[l].Addr,
							KScaleAddr: st.qsaKScale[l].Addr, VScaleAddr: st.qsaVScale[l].Addr,
							SelAddr: e.scSel.Addr, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
							SelStride:      QSASelStride,
							PageToSlotAddr: ks.pageToSlotBuf.Addr,
							KVFlags:        attnKVFlags,
							SysKCacheAddr:  sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
						}
						if e.kvQuant.IsSealKV() {
							e.cmdSealKVAttention(e.cbA, sealAttnArgs{st: st, layer: l, qFullAddr: e.scQFull.Addr, selAddr: e.scSel.Addr, widthsAddr: e.scWidths.Addr, outAddr: e.scQSAOut.Addr, selStride: QSASelStride, T: uint32(T)})
						} else {
							e.cmdQSAAttentionDecode(e.cbA, &pcAttn, T)
						}
						e.hsaCtx.RecordBarrierCompute(e.cbA)
					}
					e.cmdMatVecBatch(e.cbA, gl.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr, T, 1.0, 0)
					e.hsaCtx.RecordBarrierCompute(e.cbA)

					if useMega {
						e.cmdMegaQSAFFNPrep(e.cbA, e.mega.qsaLayerIdx[l], T)
						e.hsaCtx.RecordBarrierCompute(e.cbA)
						e.cmdGPURouterAndIndirectMoE(e.cbA, l, T)
					} else {
						e.recordHCReadBatch(e.cbA, T, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject, true, 1, false, -1)
						e.cmdMatVecBatch(e.cbA, gl.ffnGateInp, e.scX.Addr, e.scRouter.Addr, T, 1.0, 0)
						e.cmdMatVecBatch(e.cbA, gl.ffnGateInpShexpGPU, e.scX.Addr, e.scShGateDot.Addr, T, 1.0, 0)
						e.cmdMatVecBatch(e.cbA, gl.ffnGateShexp, e.scX.Addr, e.scShGate.Addr, T, 1.0, 0)
						e.cmdMatVecBatch(e.cbA, gl.ffnUpShexp, e.scX.Addr, e.scShUp.Addr, T, 1.0, 0)
						e.cmdCopyF32(e.cbA, e.scX.Addr, e.scXHost.Addr, T*cfg.D)
						e.hsaCtx.RecordBarrierCompute(e.cbA)
						pcShSwi := isa.ElemPushConst{AAddr: e.scShGate.Addr, BAddr: e.scShUp.Addr, CAddr: e.scShHid.Addr, Count: uint32(T * cfg.SharedFFNDim)}
						_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeSwiGLU, unsafe.Pointer(&pcShSwi), uint64(uint32(unsafe.Sizeof(pcShSwi))), hsa.D3(uint32((T*cfg.SharedFFNDim+63)/64), 1, 1))
					}

					if e.GPUProf != nil {
						e.GPUProf.EndCB(e.cbA)
					}
					if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
						return nil, err
					}
					if useMega {
						e.semSeq++
						sigVal := e.semSeq
						if err := e.hsaCtx.SubmitTimeline(0, e.cbA, nil, 0, e.semGPU, sigVal); err != nil {
							return nil, err
						}
						pendingCPUMiss = e.waitDoorbellAndRunCPUMisses(l, T, prof)
						if usePreRec && l+1 < cfg.BlockCount && !e.layers[l+1].isQSA && l+1 != cfg.PLELayer {
							nextWM := 0
							if pendingCPUMiss {
								nextWM = 1
								pendingCPUMiss = false
							}
							nextCB := e.mega.preRecFullGDN[T-1][nextWM][e.gdnLayerIdx[l+1]]
							e.semSeq++
							nextSig := e.semSeq
							if err := e.hsaCtx.SubmitTimeline(0, nextCB, e.semGPU, sigVal, e.semGPU, nextSig); err != nil {
								return nil, err
							}
							megaInFlightSig = nextSig
						}
						if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
							return nil, err
						}
						if e.GPUProf != nil {
							_ = e.GPUProf.Flush()
						}
						if prof != nil {
							prof.QSAPart2MS += float64(time.Since(t0).Microseconds()) / 1000.0
						}
						hasPrev = 1
						continue
					}
					if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
						return nil, err
					}
					if e.GPUProf != nil {
						_ = e.GPUProf.Flush()
					}
				}
				if prof != nil {
					prof.QSAPart2MS += float64(time.Since(t0).Microseconds()) / 1000.0
				}
			}
		} // end !skipNextPartA

		// --- Router Top-10 across all T tokens (sumExp cancels algebraically -> ONLY 10 math.Exp instead of 512!) ---
		if prof != nil {
			t0 = time.Now()
		}
		var misses []cpuexec.MissExpert
		totalHits := 0
		numUnique := 0
		useUniq := (T >= 2)
		var eidSlot [512]int16
		var localUniq [MaxBatchT * 10]isa.UniqueExpertPlanEntry
		var localRed [MaxBatchT * 10]isa.HitReduceEntry
		var localRange [MaxBatchT]isa.BatchTokenRange
		if useUniq {
			for i := range eidSlot {
				eidSlot[i] = -1
			}
		}
		var layerGateType, layerDownType gguf.TensorType

		e.locMu.RLock()
		layerGateType = e.expertLocs[l*cfg.ExpertCount].GateType
		layerDownType = e.expertLocs[l*cfg.ExpertCount].DownType

		for t := range T {
			rRow := e.hRouter[t*cfg.ExpertCount : (t+1)*cfg.ExpertCount]
			// Single-pass top-10 selection directly on raw logits (exp is strictly monotonic, tie-break lower id!)
			type topItem struct {
				id int
				v  float32
			}
			var top10 [10]topItem
			for k := range 10 {
				top10[k] = topItem{id: k, v: rRow[k]}
			}
			// Find current min in top10
			minIdx := 0
			for k := 1; k < 10; k++ {
				if top10[k].v < top10[minIdx].v || (top10[k].v == top10[minIdx].v && top10[k].id > top10[minIdx].id) {
					minIdx = k
				}
			}
			for i := 10; i < cfg.ExpertCount; i++ {
				vi := rRow[i]
				if vi > top10[minIdx].v {
					top10[minIdx] = topItem{id: i, v: vi}
					minIdx = 0
					for k := 1; k < 10; k++ {
						if top10[k].v < top10[minIdx].v || (top10[k].v == top10[minIdx].v && top10[k].id > top10[minIdx].id) {
							minIdx = k
						}
					}
				}
			}
			// Sort the 10 winners descending (for deterministic accumulation order!)
			for k := range 9 {
				best := k
				for j := k + 1; j < 10; j++ {
					if top10[j].v > top10[best].v || (top10[j].v == top10[best].v && top10[j].id < top10[best].id) {
						best = j
					}
				}
				top10[k], top10[best] = top10[best], top10[k]
			}
			maxR := top10[0].v
			var topP [10]float64
			var sumTop float64
			for k := range 10 {
				ev := math.Exp(float64(top10[k].v - maxR))
				topP[k] = ev
				sumTop += ev
			}
			denom := sumTop

			// Shared gate dot product already computed on GPU in cbA (eliminates 491,520 CPU float64 ops/step!)
			sg := float32(1.0 / (1.0 + math.Exp(-float64(e.hShGateDot[t]))))

			startHit := totalHits
			for k := range 10 {
				w := float32(topP[k] / denom)
				eid := top10[k].id
				flat := l*cfg.ExpertCount + eid
				if e.adapt != nil {
					e.adapt.RecordAccess(flat)
				}
				loc := &e.expertLocs[flat]
				if loc.Tier == TierVRAM {
					if useUniq {
						u := int(eidSlot[eid])
						if u < 0 || localUniq[u].Count >= 4 {
							u = numUnique
							numUnique++
							eidSlot[eid] = int16(u)
							localUniq[u] = isa.UniqueExpertPlanEntry{
								BDAGate: loc.BDAGate,
								BDAUp:   loc.BDAUp,
								BDADown: loc.BDADown,
								Count:   1,
								TokIdx:  [4]uint32{uint32(t), uint32(t), uint32(t), uint32(t)},
								HidSlot: [4]uint32{uint32(totalHits), uint32(totalHits), uint32(totalHits), uint32(totalHits)},
							}
						} else {
							c := localUniq[u].Count
							localUniq[u].TokIdx[c] = uint32(t)
							localUniq[u].HidSlot[c] = uint32(totalHits)
							localUniq[u].Count = c + 1
						}
						localRed[totalHits] = isa.HitReduceEntry{
							HidSlot: uint32(totalHits),
							Weight:  w,
						}
					} else {
						e.hHitPlan[totalHits] = isa.BatchHitPlanEntry{
							BDAGate:  loc.BDAGate,
							BDAUp:    loc.BDAUp,
							BDADown:  loc.BDADown,
							Weight:   w,
							TokenIdx: uint32(t),
						}
					}
					totalHits++
				} else {
					misses = append(misses, cpuexec.MissExpert{
						GatePtr:  loc.PtrGate,
						UpPtr:    loc.PtrUp,
						DownPtr:  loc.PtrDown,
						GateType: loc.GateType,
						DownType: loc.DownType,
						Weight:   w,
						TokenIdx: uint32(t),
					})
				}
			}
			localRange[t] = isa.BatchTokenRange{
				StartHit:    uint32(startHit),
				EndHit:      uint32(totalHits),
				SharedScale: sg,
			}
		}
		e.locMu.RUnlock()

		// Write-only burst into ReBAR WC VRAM (ZERO CPU reads from WC memory!)
		if useUniq {
			if numUnique > 0 {
				copy(e.hUniqPlan[:numUnique], localUniq[:numUnique])
			}
			if totalHits > 0 {
				copy(e.hHitReduce[:totalHits], localRed[:totalHits])
			}
		}
		copy(e.hHitRange[:T], localRange[:T])

		e.Metrics.ExpertVRAMHits.Add(int64(totalHits))
		e.Metrics.ExpertRAMMisses.Add(int64(len(misses)))
		if prof != nil {
			prof.RouterMS += float64(time.Since(t0).Microseconds()) / 1000.0
			t0 = time.Now()
		}

		// Record CB B: Deduplicated Unique-Expert GateUp+Down+Reduce for T>=2 (loads each shared expert ONCE!),
		// or 2-dispatch BatchGateUp+BatchDown for T=1!
		e.hsaCtx.BeginCmd(e.cbB)
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbB, "Decode/MoE_NonMega", l)
		}
		e.cmdMatVecBatch(e.cbB, gl.ffnDownShexp, e.scShHid.Addr, e.scPrevOut.Addr, T, 1.0, 0)
		if useUniq {
			if numUnique > 0 {
				gL1, gL2 := e.lutForUniqGateUp(layerGateType)
				pcGU := isa.BatchMultiExpertPushConst{
					PlanAddr: e.scUniqPlan.Addr, RangesAddr: e.scHitRange.Addr,
					XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr,
					LutAddr: gL1, Lut2Addr: gL2,
					TotalHits: uint32(numUnique), Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
				}
				if layerGateType == gguf.TypeIQ2_S && cfg.ExpertFFNDim%16 == 0 && e.pipeUniqGateUpIQ2S16R != nil {
					_ = e.hsaCtx.RecordDispatch(e.cbB, e.pipeUniqGateUpIQ2S16R, unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.D3(uint32(cfg.ExpertFFNDim/16), uint32(numUnique), 1))
				} else {
					_ = e.hsaCtx.RecordDispatch(e.cbB, e.uniqGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.D3(uint32(cfg.ExpertFFNDim/4), uint32(numUnique), 1))
				}
				e.hsaCtx.RecordBarrierCompute(e.cbB)
				dL1, dL2 := e.lutFor(layerDownType)
				pcDn := isa.BatchMultiExpertPushConst{
					PlanAddr: e.scUniqPlan.Addr, RangesAddr: e.scHitRange.Addr,
					XAddr: e.scExpHid.Addr, OutAddr: e.scExpDownTmp.Addr,
					LutAddr: dL1, Lut2Addr: dL2,
					TotalHits: uint32(numUnique), Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
				}
				switch {
				case layerDownType == gguf.TypeIQ4_NL && cfg.D%64 == 0 && e.pipeUniqDownIQ4NL64R != nil:
					_ = e.hsaCtx.RecordDispatch(e.cbB, e.pipeUniqDownIQ4NL64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/64), uint32(numUnique), 1))

				case layerDownType == gguf.TypeQ2_0 && cfg.D%64 == 0 && e.pipeUniqDownQ20_64R != nil:
					_ = e.hsaCtx.RecordDispatch(e.cbB, e.pipeUniqDownQ20_64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/64), uint32(numUnique), 1))

				default:
					_ = e.hsaCtx.RecordDispatch(e.cbB, e.uniqDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/16), uint32(numUnique), 1))

				}
			}
			e.hsaCtx.RecordBarrierCompute(e.cbB)
			pcRed := isa.BatchMultiExpertPushConst{
				PlanAddr: e.scHitReduce.Addr, RangesAddr: e.scHitRange.Addr,
				XAddr: e.scExpDownTmp.Addr, OutAddr: e.scPrevOut.Addr,
				TotalHits: uint32(T), Rows: uint32(cfg.D),
			}
			_ = e.hsaCtx.RecordDispatch(e.cbB, e.pipeReduceDown, unsafe.Pointer(&pcRed), uint64(uint32(unsafe.Sizeof(pcRed))), hsa.D3(uint32(cfg.D/128), uint32(T), 1))
		} else {
			if totalHits > 0 {
				gL1, gL2 := e.lutForUniqGateUp(layerGateType)
				pcGU := isa.BatchMultiExpertPushConst{
					PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
					XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr,
					LutAddr: gL1, Lut2Addr: gL2,
					TotalHits: uint32(totalHits), Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
				}
				_ = e.hsaCtx.RecordDispatch(e.cbB, e.batchGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.D3(uint32(cfg.ExpertFFNDim/4), uint32(totalHits), 1))
			}
			e.hsaCtx.RecordBarrierCompute(e.cbB)
			dL1, dL2 := e.lutFor(layerDownType)
			pcDn := isa.BatchMultiExpertPushConst{
				PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
				XAddr: e.scExpHid.Addr, OutAddr: e.scPrevOut.Addr,
				LutAddr: dL1, Lut2Addr: dL2,
				TotalHits: uint32(T), Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
			}
			_ = e.hsaCtx.RecordDispatch(e.cbB, e.batchDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/16), uint32(T), 1))
		}
		chainNext := len(misses) == 0 && l+1 < cfg.BlockCount && !e.layers[l+1].isQSA && l+1 != cfg.PLELayer && usePreRec
		if chainNext {
			e.hsaCtx.RecordBarrierCompute(e.cbB)
		}
		if e.GPUProf != nil {
			e.GPUProf.EndCB(e.cbB)
		}
		if err := e.hsaCtx.EndCmd(e.cbB); err != nil {
			return nil, err
		}

		switch {
		case chainNext:
			// ZERO-WAIT PAIR-SUBMIT: Layer l MoE + Layer l+1 GDN PartA execute back-to-back in ONE vkQueueSubmit2!
			nextCB := e.preRecGDN[T-1][0][e.gdnLayerIdx[l+1]]
			if err := e.hsaCtx.SubmitPairAndWait(0, e.cbB, nextCB); err != nil {
				return nil, err
			}
			skipNextPartA = true

		case len(misses) == 0:
			if err := e.hsaCtx.SubmitAndWait(0, e.cbB); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				_ = e.GPUProf.Flush()
			}

		default:
			// OVERLAP: Submit GPU Hits asynchronously while 11 spin-wait AVX2 cores execute all CPU misses!
			e.semSeq++
			sigVal := e.semSeq
			if err := e.hsaCtx.SubmitTimeline(0, e.cbB, nil, 0, e.semGPU, sigVal); err != nil {
				return nil, err
			}
			var tCPU time.Time
			if prof != nil || e.GPUProf != nil {
				tCPU = time.Now()
			}
			e.cpuPool.RunExpertsBatch(misses, e.hX[:T*cfg.D], e.cpuMissLayerSlice(l, T), T, cfg.D, cfg.ExpertFFNDim)
			if prof != nil {
				prof.CPUMissMS += float64(time.Since(tCPU).Microseconds()) / 1000.0
			}
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Decode/MoE", "CPUMiss_AVX2", float64(time.Since(tCPU).Microseconds()))
				tCPU = time.Now()
			}
			pendingCPUMiss = true
			if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Decode/MoE", "WaitGPU_AfterCPUMiss", float64(time.Since(tCPU).Microseconds()))
				_ = e.GPUProf.Flush()
			}

		}
		if prof != nil {
			prof.MoEWallMS += float64(time.Since(t0).Microseconds()) / 1000.0
		}
		hasPrev = 1
	}

	// Drain any remaining double-buffered CB timeline signals before LMHead / exit
	for s := range 2 {
		if cbSig[s] != 0 {
			if err := e.hsaCtx.WaitTimeline(e.semGPU, cbSig[s], math.MaxUint64); err != nil {
				return nil, err
			}
			cbSig[s] = 0
		}
	}
	if layerGPUIdxPrepared {
		e.scheduleAsyncKVPromote(st, basePos, T, prof)
	}

	if commit {
		st.Pos += T
		if e.adapt != nil {
			e.adapt.StepWindow(e)
			e.Metrics.AdaptSwaps.Store(e.adapt.TotalSwaps())
		}
	}

	if !computeLogits {
		// If MTP is active, flush Layer 47 residual into scR -> st.LastR so MTP can populate its KV cache!
		if e.mtp != nil {
			e.hsaCtx.BeginCmd(e.cbA)
			if pendingCPUMiss {
				pcAdd := isa.ElemPushConst{AAddr: e.cpuMissLayerBDA(cfg.BlockCount - 1), BAddr: e.scPrevOut.Addr, Count: uint32(T * cfg.D), Scale: 1.0}
				_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint64(uint32(unsafe.Sizeof(pcAdd))), hsa.D3(uint32((T*cfg.D+127)/128), 1, 1))
				e.hsaCtx.RecordBarrierCompute(e.cbA)
			}
			pcFlush := isa.HCWriteNormBatchPushConst{
				RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: e.outputHCNorm,
				PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
				ESPFlagAddr: e.scESPFlag.Addr,
				D:           uint32(cfg.D), HasPrev: hasPrev, DoNorm: 0,
			}
			_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), hsa.D3(4, uint32(T), 1))
			e.hsaCtx.RecordBarrierCompute(e.cbA)
			e.cmdCopyF32(e.cbA, e.scR.Addr, e.scRHost.Addr, T*cfg.HCD)
			if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
				return nil, err
			}
			copy(st.LastR[:T*cfg.HCD], e.hR[:T*cfg.HCD])
		}
		return nil, nil
	}

	// Final Layer 47 residual flush + output_hc collapse + output.weight (600 GB/s Q6_K Batch!)
	if prof != nil {
		t0 = time.Now()
	}
	e.hsaCtx.BeginCmd(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Decode/LMHead", -1)
	}
	if useMega {
		e.cmdMegaQSAHC(e.cbA, 12, T, pendingCPUMiss)
	} else {
		e.recordHCReadBatch(e.cbA, T, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, hasPrev, pendingCPUMiss, cfg.BlockCount-1)
	}
	if e.mtp != nil {
		e.cmdCopyF32(e.cbA, e.scR.Addr, e.scRHost.Addr, T*cfg.HCD)
	}
	useGPUSample := gpuSample && !greedyArgmax && e.scLogitsDev != nil && e.pipeSamplePenalty != nil && e.pipeSampleTopKS1 != nil && e.pipeSampleVerifyS2 != nil
	logitsBDA := e.scLogits.Addr
	if greedyArgmax && e.scLogitsDev != nil && e.pipeArgmaxTop1S1 != nil && e.pipeArgmaxTop1S2 != nil {
		// Pure-VRAM LMHead + 2-Stage 64-WG GPU Argmax: ZERO PCIe logit write & ZERO CPU scan!
		logitsBDA = e.scLogitsDev.Addr
	} else if useGPUSample {
		// Pure-VRAM LMHead + GPU Penalty/TopK/Verify: ZERO PCIe logit write & ZERO CPU scan!
		logitsBDA = e.scLogitsDev.Addr
	}
	if useGPUSample {
		e.cmdGPUSampleVerify(e.cbA, T)
	} else {
		e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.Addr, logitsBDA, T, 1.0, 0)
	}
	if greedyArgmax && logitsBDA == e.scLogitsDev.Addr {
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		vBytes := uint64(cfg.VocabSize) * 4
		for t := range T {
			pcArg1 := isa.ArgmaxTop1ProbPushConst{
				LogitsAddr: logitsBDA + uint64(t)*vBytes,
				OutAddr:    e.scArgmaxPart.Addr + uint64(t)*64*16,
				Count:      uint32(cfg.VocabSize),
			}
			_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeArgmaxTop1S1, unsafe.Pointer(&pcArg1), uint64(uint32(unsafe.Sizeof(pcArg1))), hsa.D3(64, 1, 1))
		}
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		for t := range T {
			pcArg2 := isa.ArgmaxTop1ProbPushConst{
				LogitsAddr: e.scArgmaxPart.Addr + uint64(t)*64*16,
				OutAddr:    e.scTop1Out.Addr + uint64(t)*16,
				Count:      64,
			}
			_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeArgmaxTop1S2, unsafe.Pointer(&pcArg2), uint64(uint32(unsafe.Sizeof(pcArg2))), hsa.D3(1, 1, 1))
		}
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return nil, err
	}
	if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
		return nil, err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}
	if prof != nil {
		prof.LMHeadMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}

	// Capture Layer-47 post-MoE 4-stream residual R for MTP drafter!
	tCopy := time.Now()
	if e.mtp != nil {
		copy(st.LastR[:T*cfg.HCD], e.hR[:T*cfg.HCD])
	}
	if greedyArgmax && logitsBDA == e.scLogitsDev.Addr {
		for t := range T {
			outTopIDs[t] = int32(e.hTop1Out[t*4])
		}
		if prof != nil {
			prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return nil, nil
	}
	if useGPUSample {
		if prof != nil {
			prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return nil, nil
	}
	if borrowLogits {
		if prof != nil {
			prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
		}
		return e.hLogits[:T*cfg.VocabSize], nil
	}
	out := make([]float32, T*cfg.VocabSize)
	copy(out, e.hLogits[:T*cfg.VocabSize])
	if prof != nil {
		prof.LogitsCopyMS += float64(time.Since(tCopy).Microseconds()) / 1000.0
	}
	return out, nil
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

func (e *Engine) dequantPLEMissedSets(m *iouring.PLESetMisses, missRaw []byte) error {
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
	cfg := &e.Cfg

	// 1. Advance Pos & truncate Tokens to acceptedK
	st.Pos = st.pendingOldPos + acceptedK
	st.Tokens = st.Tokens[:st.pendingOldTokLen+acceptedK]

	// 2. Truncate QSA Indexer host lists to exact acceptedK (KV write-through already persisted on GPU!)
	newNKV := st.Pos
	newPools := newNKV / cfg.CompressRatio
	for l := 0; l < cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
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

	// 3. Commit PLE conv history + GDN Conv history + GDN recurrent state across all 36 GDN layers in ONE async CB on Queue 1!
	// Overlaps 100% with MTP drafting, AdaptiveCache, and host work; chained via e.semGPU into Layer 0 of the next ForwardBatch!
	if e.commitCBSig != 0 {
		if err := e.hsaCtx.WaitTimeline(e.semGPU, e.commitCBSig, math.MaxUint64); err != nil {
			return err
		}
		e.commitCBSig = 0
		e.pendingCommitSig = 0
	}
	var commitCB *hsa.PM4Recorder
	if e.useDGCCommit() {
		e.ensureDGCCommitSession(st)
		e.dgcCommit.patchCommitK(uint32(acceptedK))
		commitCB = e.dgcCommit.cbCommitDGC
	} else {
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
				QKVInAddr: e.scGDNQKV[gIdx].Addr,
				HistAddr:  st.gdnHistBufs[l].Addr,
				Channels:  uint32(cfg.HCD),
				BatchT:    uint32(acceptedK),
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
			return err
		}
		commitCB = e.cbCommit
	}
	e.semSeq++
	commitSig := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(e.commitQueue, commitCB, nil, 0, e.semGPU, commitSig); err != nil {
		return err
	}
	e.pendingCommitSig = commitSig
	e.commitCBSig = commitSig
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
func (e *Engine) ForwardToken(st *SessionState, tokenID int32, computeLogits bool, espOn bool) ([]float32, error) {
	return e.ForwardBatch(st, []int32{tokenID}, computeLogits, espOn, true)
}
