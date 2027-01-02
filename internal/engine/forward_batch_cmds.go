package engine

import (
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type hcReadBatchArgs struct {
	T          int
	normBDA    uint64
	down       gpuTensor
	up         gpuTensor
	inj        gpuTensor
	withInj    bool
	hasPrev    uint32
	addCPUMiss bool
	espLayer   int
}

func (e *Engine) dispatchMatVecQ6T1(cb *hsa.PM4Recorder, gt gpuTensor, xBDA, yBDA, l1, l2 uint64) bool {
	pc := isa.MatVecPushConst{
		WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
		LutAddr: l1, Lut2Addr: l2,
		Rows: gt.rows, Cols: gt.cols, Scale: 1.0, Accum: 0,
	}
	if gt.rows >= 16384 && e.pipeQ6T1_32R != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6T1_32R, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+31)/32, 1, 1))
		return true
	}
	if gt.rows >= 1024 && gt.rows <= 3072 && e.pipeQ6T1_8R != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6T1_8R, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+7)/8, 1, 1))
		return true
	}
	if gt.rows >= 1024 && e.pipeQ6T1_16R != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6T1_16R, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+15)/16, 1, 1))
		return true
	}
	return false
}

func (e *Engine) dispatchMatVecCoopQ8(cb *hsa.PM4Recorder, gt gpuTensor, pc *isa.MatVecCoopPushConst, batchT int) bool {
	if batchT >= 16 && gt.rows < 10240 && gt.cols%256 == 0 && e.pipeQ8CoopV4 != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ8CoopV4, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3((gt.rows+15)/16, 1, 1))
		return true
	}
	if e.pipeQ8Coop != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ8Coop, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3((gt.rows+15)/16, 1, 1))
		return true
	}
	return false
}

func (e *Engine) dispatchMatVecCoopQ6(cb *hsa.PM4Recorder, gt gpuTensor, pc *isa.MatVecCoopPushConst, batchT int) bool {
	if batchT >= 9 {
		if gt.rows <= 32768 && e.pipeQ6CoopWMMA16 != nil {
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6CoopWMMA16, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3((gt.rows+15)/16, 1, 1))
			return true
		}
		if e.pipeQ6CoopWMMA != nil {
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6CoopWMMA, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3((gt.rows+63)/64, 1, 1))
			return true
		}
	}
	if gt.rows <= 32768 && e.pipeQ6Coop32 != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6Coop32, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3((gt.rows+7)/8, 1, 1))
		return true
	}
	if e.pipeQ6Coop != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQ6Coop, unsafe.Pointer(pc), uint64(uint32(unsafe.Sizeof(*pc))), hsa.D3((gt.rows+15)/16, 1, 1))
		return true
	}
	return false
}

func (e *Engine) dispatchMatVecCoop(cb *hsa.PM4Recorder, gt gpuTensor, xBDA, yBDA uint64, batchT int) bool {
	l1, l2 := e.lutFor(gt.typ)
	pc := isa.MatVecCoopPushConst{
		WAddr: gt.bda, XAddr: xBDA, YAddr: yBDA,
		LutAddr: l1, Lut2Addr: l2,
		Rows: gt.rows, Cols: gt.cols, Scale: 1.0, Accum: 0, BatchT: uint32(batchT),
	}
	if gt.typ == gguf.TypeQ8_0 && gt.rows >= 1024 && gt.cols%128 == 0 {
		return e.dispatchMatVecCoopQ8(cb, gt, &pc, batchT)
	}
	if gt.typ == gguf.TypeQ6_K && gt.rows >= 1024 && gt.cols%256 == 0 {
		return e.dispatchMatVecCoopQ6(cb, gt, &pc, batchT)
	}
	return false
}

func (e *Engine) dispatchMatVecChunk(cb *hsa.PM4Recorder, gt gpuTensor, xBDA, yBDA uint64, t0, bt int) {
	l1, l2 := e.lutFor(gt.typ)
	pc := isa.MatVecPushConst{
		WAddr:   gt.bda,
		XAddr:   xBDA + uint64(t0)*uint64(gt.cols)*4,
		YAddr:   yBDA + uint64(t0)*uint64(gt.rows)*4,
		LutAddr: l1, Lut2Addr: l2,
		Rows: gt.rows, Cols: gt.cols,
		Scale: 1.0, Accum: 0,
	}
	if gt.typ == gguf.TypeBF16 && gt.rows <= 320 && e.matVecBF16SmallPipes[bt-1] != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.matVecBF16SmallPipes[bt-1], unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(gt.rows, 1, 1))
		return
	}
	if gt.typ == gguf.TypeQ8_0 && gt.rows <= 320 && e.matVecQ8SmallPipes[bt-1] != nil {
		_ = e.hsaCtx.RecordDispatch(cb, e.matVecQ8SmallPipes[bt-1], unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(gt.rows, 1, 1))
		return
	}
	pipe := e.matVecBatchPipes[bt-1][gt.typ]
	if pipe != nil {
		gx := (gt.rows + 3) / 4
		if gt.typ == gguf.TypeQ8_0 {
			gx = (gt.rows + 7) / 8
		}
		_ = e.hsaCtx.RecordDispatch(cb, pipe, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(gx, 1, 1))
		return
	}
	// Fallback to T=1 shader per token
	for k := 0; k < bt; k++ {
		t := t0 + k
		pc.XAddr = xBDA + uint64(t)*uint64(gt.cols)*4
		pc.YAddr = yBDA + uint64(t)*uint64(gt.rows)*4
		_ = e.hsaCtx.RecordDispatch(cb, e.matVecPipes[gt.typ], unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3((gt.rows+3)/4, 1, 1))
	}
}

// cmdMatVecBatch dispatches Y[0..T-1] = W @ X[0..T-1] using Phase 4 optimized batched shaders.
// For T >= 2 (T=2..16), large Q8_0 SoA & Q6_K matrices automatically route to Wave32 16x16x16 CoopMatrix MMVQ (ONE pass over W!).
func (e *Engine) cmdMatVecBatch(cb *hsa.PM4Recorder, gt gpuTensor, xBDA, yBDA uint64, batchT int) {
	if batchT <= 8 && (gt.typ == gguf.TypeQ6_K || gt.typ == gguf.TypeQ8_0) {
		cb.SetResourceLimits(hsa.MakeResourceLimits(224, 0))
		defer cb.SetResourceLimits(0)
	}
	l1, l2 := e.lutFor(gt.typ)
	if batchT == 1 && gt.typ == gguf.TypeQ6_K && gt.cols%512 == 0 {
		if e.dispatchMatVecQ6T1(cb, gt, xBDA, yBDA, l1, l2) {
			return
		}
	}
	if batchT >= 2 && batchT <= 16 {
		if e.dispatchMatVecCoop(cb, gt, xBDA, yBDA, batchT) {
			return
		}
	}
	for t0 := 0; t0 < batchT; t0 += 6 {
		e.dispatchMatVecChunk(cb, gt, xBDA, yBDA, t0, min(batchT-t0, 6))
	}
}

func (e *Engine) recordHCReadBatch(cb *hsa.PM4Recorder, a hcReadBatchArgs) {
	cfg := &e.Cfg
	if a.addCPUMiss {
		pcAdd := isa.ElemPushConst{AAddr: e.cpuMissLayerBDA(a.espLayer), BAddr: e.scPrevOut.Addr, Count: uint32(a.T * cfg.D), Scale: 1.0}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeVecAdd, unsafe.Pointer(&pcAdd), uint64(uint32(unsafe.Sizeof(pcAdd))), hsa.D3(uint32((a.T*cfg.D+127)/128), 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
	}
	var espAddr uint64
	var espSc float32
	if e.espLoaded && a.espLayer >= 0 && a.espLayer < cfg.BlockCount && e.espDirs[a.espLayer] != 0 {
		espAddr = e.espDirs[a.espLayer]
		espSc = e.espScales[a.espLayer]
	}
	pcHC := isa.HCWriteNormBatchPushConst{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: a.normBDA,
		PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		ESPDirAddr: espAddr, ESPFlagAddr: e.scESPFlag.Addr,
		D: uint32(cfg.D), HasPrev: a.hasPrev, DoNorm: 1, ESPScale: espSc,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), hsa.D3(4, uint32(a.T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	e.cmdMatVecBatch(cb, a.down, e.scXN.Addr, e.scLo.Addr, a.T)
	if a.withInj {
		e.cmdMatVecBatch(cb, a.inj, e.scXN.Addr, e.scPrevInj.Addr, a.T)
	}
	e.hsaCtx.RecordBarrierCompute(cb)

	pcSiLU := isa.ElemPushConst{AAddr: e.scLo.Addr, Count: uint32(a.T * cfg.HCLR)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeSiLUDiv4, unsafe.Pointer(&pcSiLU), uint64(uint32(unsafe.Sizeof(pcSiLU))), hsa.D3(uint32((a.T*cfg.HCLR+63)/64), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	e.cmdMatVecBatch(cb, a.up, e.scLo.Addr, e.scUp.Addr, a.T)
	e.hsaCtx.RecordBarrierCompute(cb)

	pcMix := isa.ElemPushConst{AAddr: e.scXN.Addr, BAddr: e.scUp.Addr, CAddr: e.scX.Addr, Count: uint32(cfg.D)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCMixUpBatch, unsafe.Pointer(&pcMix), uint64(uint32(unsafe.Sizeof(pcMix))), hsa.D3(uint32((cfg.D+127)/128), uint32(a.T), 1))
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

func (e *Engine) recordGDNLayerPartA(cb *hsa.PM4Recorder, st *SessionState, l, T int, commit, addCPUMiss bool) {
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
	e.recordHCReadBatch(cb, hcReadBatchArgs{T: T, normBDA: gl.hcAttnNorm, down: gl.hcAttnDown, up: gl.hcAttnUp, inj: gl.hcAttnInject, withInj: true, hasPrev: hasPrev, addCPUMiss: addCPUMiss, espLayer: espLayer})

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

	e.cmdMatVecBatch(cb, gl.attnQKV, e.scX.Addr, qkvDst, T)
	e.cmdMatVecBatch(cb, gl.attnGate, e.scX.Addr, e.scZ.Addr, T)
	e.cmdMatVecBatch(cb, gl.ssmAlpha, e.scX.Addr, e.scAlpha.Addr, T)
	e.cmdMatVecBatch(cb, gl.ssmBeta, e.scX.Addr, e.scBeta.Addr, T)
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

	e.cmdMatVecBatch(cb, gl.ssmOut, e.scGDNOut.Addr, e.scPrevOut.Addr, T)
	e.hsaCtx.RecordBarrierCompute(cb)

	// HC_FFN Read + Router + Shared Gate/Up/SwiGLU + SharedGateDot + Copy scX -> scXHost (for CPU miss)
	e.recordHCReadBatch(cb, hcReadBatchArgs{T: T, normBDA: gl.hcFFNNorm, down: gl.hcFFNDown, up: gl.hcFFNUp, inj: gl.hcFFNInject, withInj: true, hasPrev: 1, espLayer: -1})
	e.cmdMatVecBatch(cb, gl.ffnGateInp, e.scX.Addr, e.scRouter.Addr, T)
	e.cmdMatVecBatch(cb, gl.ffnGateInpShexpGPU, e.scX.Addr, e.scShGateDot.Addr, T)
	e.cmdMatVecBatch(cb, gl.ffnGateShexp, e.scX.Addr, e.scShGate.Addr, T)
	e.cmdMatVecBatch(cb, gl.ffnUpShexp, e.scX.Addr, e.scShUp.Addr, T)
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
