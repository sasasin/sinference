package engine

import (
	"fmt"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/cpuexec"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type fusedHCReadArgs struct {
	T          int
	normBDA    uint64
	down       gpuTensor
	up         gpuTensor
	inj        gpuTensor
	withInj    bool
	hasPrev    uint32
	addCPUMiss bool
	copyRHost  bool
	writeHostX bool
	espLayer   int
}

func resolveFusedHCInj(a fusedHCReadArgs, prevInjAddr uint64) (wInjBDA, yInjBDA uint64, fallbackInj bool) {
	if !a.withInj {
		return 0, 0, false
	}
	if a.inj.typ == gguf.TypeBF16 {
		return a.inj.bda, prevInjAddr, false
	}
	return 0, 0, true
}

func (e *Engine) recordFusedHCDown(cb *hsa.PM4Recorder, a fusedHCReadArgs, hp uint32, espAddr, cpuMissBDA uint64, espSc float32) {
	ms := e.mega
	cfg := &e.Cfg
	if a.T >= 2 && a.T <= 16 && ms.pipeHCWriteNormDown != nil && ms.barBuf != nil && a.down.typ == gguf.TypeQ8_0 && cfg.D == 2560 && cfg.HCLR == 320 {
		wInjBDA, yInjBDA, fallbackInj := resolveFusedHCInj(a, e.scPrevInj.Addr)
		pcF := isa.DecodeHCWriteNormDownDynPushConst{
			RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: a.normBDA,
			PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
			ESPDirAddr: espAddr, ESPFlagAddr: e.scESPFlag.Addr, CPUMissAddr: cpuMissBDA,
			MoEHdrAddr: ms.moeHdrBuf.Addr, WDownAddr: a.down.bda, YDownAddr: e.scLo.Addr,
			WInjAddr: wInjBDA, YInjAddr: yInjBDA, BarAddr: ms.barBuf.Addr,
			BatchT: uint32(a.T), HasPrev: hp, ESPScale: espSc,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeHCWriteNormDown, unsafe.Pointer(&pcF), uint64(uint32(unsafe.Sizeof(pcF))), hsa.D3(64, 1, 1))
		if fallbackInj {
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdMatVecBatch(cb, a.inj, e.scXN.Addr, e.scPrevInj.Addr, a.T)
		}
		e.hsaCtx.RecordBarrierCompute(cb)
		return
	}
	pcHC := isa.HCWriteNormBatchPushConst{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: a.normBDA,
		PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		ESPDirAddr: espAddr, ESPFlagAddr: e.scESPFlag.Addr, D: uint32(cfg.D),
		HasPrev: hp, DoNorm: 1, ESPScale: espSc, CPUMissAddr: cpuMissBDA, MoEHdrAddr: ms.moeHdrBuf.Addr,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), hsa.D3(4, uint32(a.T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	for t0 := 0; t0 < a.T; t0 += 6 {
		bt := min(a.T-t0, 6)
		pcDn := isa.DecodeHCDownSiLUPushConst{
			WAddr: a.down.bda,
			XAddr: e.scXN.Addr + uint64(t0)*uint64(cfg.HCD)*4,
			YAddr: e.scLo.Addr + uint64(t0)*uint64(cfg.HCLR)*4,
			Rows:  uint32(cfg.HCLR), Cols: uint32(cfg.HCD),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeHCDownSiLU[bt-1], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.HCLR), 1, 1))
	}
	if a.withInj {
		e.cmdMatVecBatch(cb, a.inj, e.scXN.Addr, e.scPrevInj.Addr, a.T)
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) recordFusedHCUp(cb *hsa.PM4Recorder, a fusedHCReadArgs) {
	ms := e.mega
	cfg := &e.Cfg
	if a.T == 1 || ms.pipeHCUpMixDyn == nil {
		for t0 := 0; t0 < a.T; t0 += 8 {
			bt := min(a.T-t0, 8)
			pcUp := isa.DecodeHCUpMixPushConst{
				WUpAddr:   a.up.bda,
				LoAddr:    e.scLo.Addr + uint64(t0)*uint64(cfg.HCLR)*4,
				XNAddr:    e.scXN.Addr + uint64(t0)*uint64(cfg.HCD)*4,
				XAddr:     e.scX.Addr + uint64(t0)*uint64(cfg.D)*4,
				XHostAddr: e.scXHost.Addr + uint64(t0)*uint64(cfg.D)*4,
			}
			pipe := ms.pipeHCUpMix[bt-1]
			if a.writeHostX {
				pipe = ms.pipeHCUpMixHost[bt-1]
			}
			_ = e.hsaCtx.RecordDispatch(cb, pipe, unsafe.Pointer(&pcUp), uint64(uint32(unsafe.Sizeof(pcUp))), hsa.D3(uint32(cfg.D/16), 1, 1))
		}
	} else {
		pcUp := isa.DecodeHCUpMixDynPushConst{
			WUpAddr: a.up.bda, LoAddr: e.scLo.Addr, XNAddr: e.scXN.Addr,
			XAddr: e.scX.Addr, XHostAddr: e.scXHost.Addr, BatchT: uint32(a.T),
		}
		pipe := ms.pipeHCUpMixDyn
		if a.writeHostX {
			pipe = ms.pipeHCUpMixHostDyn
		}
		_ = e.hsaCtx.RecordDispatch(cb, pipe, unsafe.Pointer(&pcUp), uint64(uint32(unsafe.Sizeof(pcUp))), hsa.D3(uint32(cfg.D/16), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

// cmdFusedHCRead runs full-grid zero-global-barrier HC Read for ANY T in 1..16.
func (e *Engine) cmdFusedHCRead(cb *hsa.PM4Recorder, a fusedHCReadArgs) {
	cfg := &e.Cfg
	if a.copyRHost {
		e.cmdCopyF32(cb, e.scRHost.Addr, e.scR.Addr, a.T*cfg.HCD)
		e.hsaCtx.RecordBarrierCompute(cb)
	}
	var espAddr uint64
	var espSc float32
	if e.espLoaded && a.espLayer >= 0 && a.espLayer < cfg.BlockCount && e.espDirs[a.espLayer] != 0 {
		espAddr, espSc = e.espDirs[a.espLayer], e.espScales[a.espLayer]
	}
	hp := a.hasPrev
	if a.addCPUMiss && a.hasPrev != 0 {
		hp |= 2
	}
	e.recordFusedHCDown(cb, a, hp, espAddr, e.cpuMissLayerBDA(a.espLayer), espSc)
	e.recordFusedHCUp(cb, a)
}

// cmdFusedFFNPrep runs HC_FFN Read + concurrent Router+ShDot || SharedGateUpSwiGLU.
func (e *Engine) cmdFusedFFNPrep(cb *hsa.PM4Recorder, l int, T int) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	e.cmdFusedHCRead(cb, fusedHCReadArgs{T: T, normBDA: gl.hcFFNNorm, down: gl.hcFFNDown, up: gl.hcFFNUp, inj: gl.hcFFNInject, withInj: true, hasPrev: 1, writeHostX: true, espLayer: -1})

	if ms.pipeRouterShDotDyn != nil && T >= 4 && T <= 16 {
		pcRtr := isa.DecodeRouterShDotDynPushConst{
			XAddr: e.scX.Addr, WRouterAddr: gl.ffnGateInp.bda, RouterOutAddr: e.scRouter.Addr,
			WShDotAddr: gl.ffnGateInpShexpGPU.bda, ShDotOutAddr: e.scShGateDot.Addr, BatchT: uint32(T),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeRouterShDotDyn, unsafe.Pointer(&pcRtr), uint64(uint32(unsafe.Sizeof(pcRtr))), hsa.D3(uint32(cfg.ExpertCount/4), 1, 1))
	} else {
		for t0 := 0; t0 < T; t0 += 8 {
			bt := min(T-t0, 8)
			pcRtr := isa.DecodeRouterShDotPushConst{
				XAddr:         e.scX.Addr + uint64(t0)*uint64(cfg.D)*4,
				WRouterAddr:   gl.ffnGateInp.bda,
				RouterOutAddr: e.scRouter.Addr + uint64(t0)*uint64(cfg.ExpertCount)*4,
				WShDotAddr:    gl.ffnGateInpShexpGPU.bda,
				ShDotOutAddr:  e.scShGateDot.Addr + uint64(t0)*4,
			}
			_ = e.hsaCtx.RecordDispatch(cb, ms.pipeRouterShDot[bt-1], unsafe.Pointer(&pcRtr), uint64(uint32(unsafe.Sizeof(pcRtr))), hsa.D3(uint32(cfg.ExpertCount/4), 1, 1))
		}
	}
	if ms.pipeShGateUpDyn != nil && T >= 1 && T <= 16 && cfg.D == 2560 {
		pcSh := isa.DecodeSharedGateUpDynPushConst{
			XAddr: e.scX.Addr, WShGateAddr: gl.ffnGateShexp.bda, WShUpAddr: gl.ffnUpShexp.bda,
			ShHidOutAddr: e.scShHid.Addr, BatchT: uint32(T),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeShGateUpDyn, unsafe.Pointer(&pcSh), uint64(uint32(unsafe.Sizeof(pcSh))), hsa.D3(uint32(cfg.SharedFFNDim/4), 1, 1))
	} else {
		for t0 := 0; t0 < T; t0 += 6 {
			bt := min(T-t0, 6)
			pcSh := isa.DecodeSharedGateUpPushConst{
				XAddr:        e.scX.Addr + uint64(t0)*uint64(cfg.D)*4,
				WShGateAddr:  gl.ffnGateShexp.bda,
				WShUpAddr:    gl.ffnUpShexp.bda,
				ShHidOutAddr: e.scShHid.Addr + uint64(t0)*uint64(cfg.SharedFFNDim)*4,
			}
			_ = e.hsaCtx.RecordDispatch(cb, ms.pipeShGateUp[bt-1], unsafe.Pointer(&pcSh), uint64(uint32(unsafe.Sizeof(pcSh))), hsa.D3(uint32(cfg.SharedFFNDim/4), 1, 1))
		}
	}
}

type megaGDNPartAArgs struct {
	st         *SessionState
	layer      int
	T          int
	commit     bool
	addCPUMiss bool
	dynCPUMiss bool
}

func (e *Engine) cmdMegaGDNPartA(cb *hsa.PM4Recorder, st *SessionState, l int, T int, commit bool, addCPUMiss bool) {
	e.cmdMegaGDNPartAEx(cb, megaGDNPartAArgs{st: st, layer: l, T: T, commit: commit, addCPUMiss: addCPUMiss})
}

func (e *Engine) cmdMegaGDNPartADyn(cb *hsa.PM4Recorder, st *SessionState, l int, T int, commit bool, dynCPUMiss bool) {
	e.cmdMegaGDNPartAEx(cb, megaGDNPartAArgs{st: st, layer: l, T: T, commit: commit, dynCPUMiss: dynCPUMiss})
}

func (e *Engine) cmdMegaGDNPartAEx(cb *hsa.PM4Recorder, a megaGDNPartAArgs) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[a.layer]
	gIdx := e.gdnLayerIdx[a.layer]
	hasPrev := uint32(1)
	if a.dynCPUMiss {
		hasPrev = 5
	}
	copyR := false
	addCPUMiss := a.addCPUMiss
	espLayer := a.layer - 1
	switch a.layer {
	case 0:
		hasPrev, copyR, addCPUMiss, espLayer = 0, true, false, -1
	case cfg.PLELayer:
		hasPrev, addCPUMiss, espLayer = 0, false, -1
	}
	e.cmdFusedHCRead(cb, fusedHCReadArgs{T: a.T, normBDA: gl.hcAttnNorm, down: gl.hcAttnDown, up: gl.hcAttnUp, inj: gl.hcAttnInject, withInj: true, hasPrev: hasPrev, addCPUMiss: addCPUMiss, copyRHost: copyR, espLayer: espLayer})

	qkvDst := e.scQKVIn.Addr
	updHist, commitMode := uint32(1), uint32(1)
	workStateBDA := a.st.gdnStateBufs[a.layer].Addr
	if !a.commit {
		qkvDst = e.scGDNQKV[gIdx].Addr
		updHist, commitMode = 0, 0
		workStateBDA = e.scGDNWork.Addr
	}
	e.cmdMatVecBatch(cb, gl.attnQKV, e.scX.Addr, qkvDst, a.T)
	e.cmdMatVecBatch(cb, gl.attnGate, e.scX.Addr, e.scZ.Addr, a.T)
	e.cmdMatVecBatch(cb, gl.ssmAlpha, e.scX.Addr, e.scAlpha.Addr, a.T)
	e.cmdMatVecBatch(cb, gl.ssmBeta, e.scX.Addr, e.scBeta.Addr, a.T)
	e.hsaCtx.RecordBarrierCompute(cb)

	if ms.pipeGDNConvRec != nil {
		pcRec := isa.GDNConvRecurrenceBatchPushConst{
			QKVInAddr: qkvDst, ZAddr: e.scZ.Addr, AlphaAddr: e.scAlpha.Addr, BetaAddr: e.scBeta.Addr,
			DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA, NormWAddr: gl.ssmNorm,
			StateAddr: a.st.gdnStateBufs[a.layer].Addr, HistAddr: a.st.gdnHistBufs[a.layer].Addr,
			ConvWAddr: gl.ssmConv1D, LogAddr: e.scGDNLog[gIdx].Addr, OutAddr: e.scGDNOut.Addr,
			BatchT: uint32(a.T), CommitMode: commitMode,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeGDNConvRec, unsafe.Pointer(&pcRec), uint64(uint32(unsafe.Sizeof(pcRec))), hsa.D3(uint32(cfg.SSMTimeRank), 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdMatVecBatch(cb, gl.ssmOut, e.scGDNOut.Addr, e.scPrevOut.Addr, a.T)
		if a.commit {
			pcConvCom := isa.GDNConvBatchPushConst{
				QKVInAddr: qkvDst, HistAddr: a.st.gdnHistBufs[a.layer].Addr,
				Channels: uint32(cfg.HCD), BatchT: uint32(a.T), UpdateHist: 1,
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeGDNConvCom, unsafe.Pointer(&pcConvCom), uint64(uint32(unsafe.Sizeof(pcConvCom))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
		}
		e.hsaCtx.RecordBarrierCompute(cb)
	} else {
		pcConv := isa.GDNConvBatchPushConst{
			QKVInAddr: qkvDst, QKVOutAddr: e.scQKVOut.Addr, HistAddr: a.st.gdnHistBufs[a.layer].Addr,
			WeightAddr: gl.ssmConv1D, Channels: uint32(cfg.HCD), BatchT: uint32(a.T), UpdateHist: updHist,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeConvL2, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		pcRec := isa.GDNRecurrenceBatchPushConst{
			QKVAddr: e.scQKVOut.Addr, ZAddr: e.scZ.Addr, AlphaAddr: e.scAlpha.Addr, BetaAddr: e.scBeta.Addr,
			DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA, NormWAddr: gl.ssmNorm,
			StateAddr: a.st.gdnStateBufs[a.layer].Addr, WorkStateAddr: workStateBDA,
			LogAddr: e.scGDNLog[gIdx].Addr, OutAddr: e.scGDNOut.Addr, BatchT: uint32(a.T), CommitMode: commitMode,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeGDNRecBatch, unsafe.Pointer(&pcRec), uint64(uint32(unsafe.Sizeof(pcRec))), hsa.D3(uint32(cfg.SSMTimeRank), 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdMatVecBatch(cb, gl.ssmOut, e.scGDNOut.Addr, e.scPrevOut.Addr, a.T)
		e.hsaCtx.RecordBarrierCompute(cb)
	}
	e.cmdFusedFFNPrep(cb, a.layer, a.T)
}

func (e *Engine) cmdGPURouterAndIndirectMoE(cb *hsa.PM4Recorder, l int, T int) {
	e.cmdGPURouterAndIndirectMoEEx(cb, l, T, 0, 0)
}

func (e *Engine) cmdGPURouterAndIndirectMoEEx(cb *hsa.PM4Recorder, l int, T int, routerFlags uint32, winSeqBDA uint64) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	layerGateType := e.expertLocs[l*cfg.ExpertCount].GateType
	layerDownType := e.expertLocs[l*cfg.ExpertCount].DownType

	planAddr := e.scHitPlan.Addr
	if T >= 2 {
		planAddr = e.scUniqPlan.Addr
	}
	expLayerAddr := ms.expTableBuf.Addr + uint64(l*cfg.ExpertCount)*uint64(unsafe.Sizeof(isa.ExpertTableEntry{}))
	pcRtr := isa.GPURouterPushConst{
		RouterAddr: e.scRouter.Addr, ShGateDotAddr: e.scShGateDot.Addr, ExpTableAddr: expLayerAddr,
		HitPlanAddr: planAddr, HitReduceAddr: e.scHitReduce.Addr, HitRangeAddr: e.scHitRange.Addr,
		MoEHeaderAddr: ms.moeHdrBuf.Addr, RouteOutAddr: ms.routeOutBuf.Addr + uint64(l)*routeOutStride,
		BatchT: uint32(T), Flags: routerFlags, XHostAddr: e.scXHost.Addr, WinSeqAddr: winSeqBDA,
	}
	rtrPipe := ms.pipeGPURouteDyn
	if T <= 8 {
		rtrPipe = ms.pipeGPURoute[T-1]
	}
	_ = e.hsaCtx.RecordDispatch(cb, rtrPipe, unsafe.Pointer(&pcRtr), uint64(uint32(unsafe.Sizeof(pcRtr))), hsa.D3(1, 1, 1))
	e.hsaCtx.RecordBarrierIndirect(cb)

	e.cmdMatVecBatch(cb, gl.ffnDownShexp, e.scShHid.Addr, e.scPrevOut.Addr, T)
	gU1, gU2 := e.lutForUniqGateUp(layerGateType)
	dL1, dL2 := e.lutFor(layerDownType)
	maxSlots := uint32(T * 10)
	if T >= 2 {
		e.cmdIndirectMoEBatch(cb, indirectMoEBatchArgs{gateType: layerGateType, downType: layerDownType, T: T, maxSlots: maxSlots, gU1: gU1, gU2: gU2, dL1: dL1, dL2: dL2})
		return
	}
	pcGU := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scHitPlan.Addr, RangesAddr: ms.moeHdrBuf.Addr,
		XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr, LutAddr: gU1, Lut2Addr: gU2,
		TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
	}
	_ = e.hsaCtx.RecordDispatchIndirect(cb, e.batchGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 16}, hsa.D3(uint32(cfg.ExpertFFNDim/4), maxSlots, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	pcDn := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
		XAddr: e.scExpHid.Addr, OutAddr: e.scPrevOut.Addr, LutAddr: dL1, Lut2Addr: dL2,
		TotalHits: uint32(T), Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.batchDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/16), uint32(T), 1))
}

type indirectMoEBatchArgs struct {
	gateType gguf.TensorType
	downType gguf.TensorType
	T        int
	maxSlots uint32
	gU1, gU2 uint64
	dL1, dL2 uint64
}

func (e *Engine) cmdIndirectMoEBatch(cb *hsa.PM4Recorder, a indirectMoEBatchArgs) {
	ms := e.mega
	cfg := &e.Cfg
	pcGU := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scUniqPlan.Addr, RangesAddr: ms.moeHdrBuf.Addr,
		XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr, LutAddr: a.gU1, Lut2Addr: a.gU2,
		TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
	}
	if a.gateType == gguf.TypeIQ2_S && cfg.ExpertFFNDim%16 == 0 && e.pipeUniqGateUpIQ2S16R != nil {
		_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeUniqGateUpIQ2S16R, unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 64}, hsa.D3(uint32(cfg.ExpertFFNDim/16), a.maxSlots, 1))
	} else {
		_ = e.hsaCtx.RecordDispatchIndirect(cb, e.uniqGateUpPipes[a.gateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 16}, hsa.D3(uint32(cfg.ExpertFFNDim/4), a.maxSlots, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	pcDn := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scUniqPlan.Addr, RangesAddr: ms.moeHdrBuf.Addr,
		XAddr: e.scExpHid.Addr, OutAddr: e.scExpDownTmp.Addr, LutAddr: a.dL1, Lut2Addr: a.dL2,
		TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
	}
	switch {
	case a.downType == gguf.TypeIQ4_NL && cfg.D%64 == 0 && e.pipeUniqDownIQ4NL64R != nil && cfg.D/64 == 40:
		_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeUniqDownIQ4NL64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 64}, hsa.D3(uint32(cfg.D/64), a.maxSlots, 1))
	case a.downType == gguf.TypeQ2_0 && cfg.D%64 == 0 && e.pipeUniqDownQ20_64R != nil && cfg.D/64 == 40:
		_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeUniqDownQ20_64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 64}, hsa.D3(uint32(cfg.D/64), a.maxSlots, 1))
	default:
		_ = e.hsaCtx.RecordDispatchIndirect(cb, e.uniqDownPipes[a.downType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 28}, hsa.D3(uint32(cfg.D/16), a.maxSlots, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	pcRed := isa.BatchMultiExpertPushConst{
		PlanAddr: e.scHitReduce.Addr, RangesAddr: e.scHitRange.Addr,
		XAddr: e.scExpDownTmp.Addr, OutAddr: e.scPrevOut.Addr, TotalHits: uint32(a.T), Rows: uint32(cfg.D),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeReduceDown, unsafe.Pointer(&pcRed), uint64(uint32(unsafe.Sizeof(pcRed))), hsa.D3(uint32(cfg.D/128), uint32(a.T), 1))
}

func (e *Engine) cpuMissLayerBDA(l int) uint64 {
	if l < 0 || l >= e.Cfg.BlockCount {
		return e.scCPUMiss.Addr
	}
	return e.scCPUMiss.Addr + uint64(l)*uint64(MaxBatchT*e.Cfg.D*4)
}

func (e *Engine) cpuMissLayerSlice(l, T int) []float32 {
	if l < 0 || l >= e.Cfg.BlockCount {
		l = 0
	}
	off := l * MaxBatchT * e.Cfg.D
	return e.hCPUMiss[off : off+T*e.Cfg.D]
}

func (e *Engine) signalLayerDone(l int) {
	if e.mega != nil && l < len(e.mega.layerEv) && e.mega.layerEv[l] != nil {
		e.mega.layerEv[l].Set()
	}
}

func (e *Engine) publishCPUDoneAndAck(l int, winSeq uint32) {
	ms := e.mega
	dIdx, aIdx := l*32, l*32+16
	atomic.StoreUint32(&ms.hCPUDoneSeq[dIdx], winSeq)
	for atomic.LoadUint32(&ms.hCPUDoneSeq[aIdx]) < winSeq {
		if atomic.LoadUint32(&ms.hCPUDoneSeq[dIdx]) < winSeq {
			atomic.StoreUint32(&ms.hCPUDoneSeq[dIdx], winSeq)
		}
	}
}

func (e *Engine) runCPUMissesCore(l int, T int, missCnt int, wantPadSeq uint32, prof *DecodeProfile) {
	ms := e.mega
	ro := ms.hRouteOut[l]
	var tCPU time.Time
	if prof != nil || e.GPUProf != nil {
		tCPU = time.Now()
	}
	var missBuf [MaxBatchT * 10]cpuexec.MissExpert
	misses := missBuf[:missCnt]
	for i := range missCnt {
		for atomic.LoadUint32(&ro.Misses[i].Pad) < wantPadSeq {
			continue
		}
	}
	baseFlat := l * e.Cfg.ExpertCount
	e.locMu.RLock()
	for i := range missCnt {
		m := ro.Misses[i]
		flat := baseFlat + int(m.ExpertID)
		loc := &e.expertLocs[flat]
		if loc.PtrGate == nil {
			var tabG uint64
			if e.mega != nil && flat < len(e.mega.hExpTable) {
				tabG = e.mega.hExpTable[flat].BDAGate
			}
			e.locMu.RUnlock()
			panic(fmt.Sprintf("BUG: CPU miss[%d/%d] on expert flat=%d (layer=%d eid=%d T=%d tok=%d wantPadSeq=%d) with nil PtrGate: Tier=%d SegIdx=%d BDAGate=%#x hExpTable.BDAGate=%#x",
				i, missCnt, flat, l, m.ExpertID, T, m.TokenIdx, wantPadSeq, loc.Tier, loc.SegIdx, loc.BDAGate, tabG))
		}
		misses[i] = cpuexec.MissExpert{
			GatePtr: loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
			GateType: loc.GateType, DownType: loc.DownType, Weight: m.Weight, TokenIdx: m.TokenIdx,
		}
	}
	e.locMu.RUnlock()
	e.cpuPool.RunExpertsBatch(misses, e.hX[:T*e.Cfg.D], e.cpuMissLayerSlice(l, T), T, e.Cfg.D, e.Cfg.ExpertFFNDim)
	if prof != nil {
		prof.CPUMissMS += float64(time.Since(tCPU).Microseconds()) / 1000.0
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/MoE", "CPUMiss_AVX2", float64(time.Since(tCPU).Microseconds()))
	}
}

func (e *Engine) waitDoorbellAndRunCPUMissesFast(l int, T int, winSeq uint32, prof *DecodeProfile) {
	ms := e.mega
	fastSlot := &ms.hWinSeq[(2+l)*16]
	var tSpin time.Time
	if e.GPUProf != nil {
		tSpin = time.Now()
	}
	var v uint32
	for {
		if v = atomic.LoadUint32(fastSlot); (v >> 8) >= winSeq {
			break
		}
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
	}
	missCnt := int(v & 0xFF)
	if missCnt > 0 {
		e.runCPUMissesCore(l, T, missCnt, winSeq, prof)
	}
	ms.layerEv[l].Set()
}

func (e *Engine) waitDoorbellAndRunCPUMissesIndirect(l int, T int, winSeq uint32, prof *DecodeProfile) {
	ms := e.mega
	ms.layerDoorbellSeq[l]++
	wantSeq := ms.layerDoorbellSeq[l]
	ro := ms.hRouteOut[l]
	var tSpin time.Time
	if e.GPUProf != nil {
		tSpin = time.Now()
	}
	for atomic.LoadUint32(&ro.ReadySeq) < wantSeq {
		continue
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
	}
	missCnt := int(ro.MissCount)
	if e.hasAnyGTTEnabled(T) {
		vH, nV := e.countChosenTierStats(l, T)
		e.Metrics.ExpertVRAMHits.Add(vH)
		e.Metrics.ExpertRAMMisses.Add(nV)
	} else {
		e.Metrics.ExpertVRAMHits.Add(int64(ro.TotalHits))
		e.Metrics.ExpertRAMMisses.Add(int64(missCnt))
	}
	if missCnt == 0 {
		return
	}
	e.runCPUMissesCore(l, T, missCnt, wantSeq, prof)
	e.publishCPUDoneAndAck(l, winSeq)
}

func (e *Engine) waitNextSparseLayer(winSeq uint32, lastLayer int) int {
	ms := e.mega
	var tSpin time.Time
	if e.GPUProf != nil {
		tSpin = time.Now()
	}
	for {
		v := atomic.LoadUint32(&ms.hWinSeq[16])
		if (v >> 8) < winSeq {
			continue
		}
		if l := int(v & 0xFF); l != lastLayer {
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
			}
			return l
		}
	}
}

func (e *Engine) runSparseCPUMissLoop(T int, winSeq uint32, prof *DecodeProfile) {
	ms := e.mega
	lastLayer := 0
	for {
		l := e.waitNextSparseLayer(winSeq, lastLayer)
		if l >= e.Cfg.BlockCount {
			return
		}
		lastLayer = l
		if missCnt := int(atomic.LoadUint32(&ms.hWinSeq[17])); missCnt > 0 {
			e.handleSparseLayerMisses(l, T, missCnt, winSeq, prof)
		}
		if l == e.Cfg.BlockCount-1 {
			return
		}
	}
}

func (e *Engine) handleSparseLayerMisses(l, T, missCnt int, winSeq uint32, prof *DecodeProfile) {
	var tL time.Time
	if prof != nil {
		tL = time.Now()
	}
	e.runCPUMissesCore(l, T, missCnt, winSeq, prof)
	e.publishCPUDoneAndAck(l, winSeq)
	if prof == nil {
		return
	}
	dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
	if e.layers[l].isQSA {
		prof.QSAPart1MS += dtMS
		return
	}
	prof.GDNPartAMS += dtMS
}

func (e *Engine) countChosenTierStats(l, T int) (vramHits, nonVRAM int64) {
	ro := e.mega.hRouteOut[l]
	baseFlat := l * e.Cfg.ExpertCount
	nCh := T * 10
	e.locMu.RLock()
	for i := range nCh {
		if e.expertLocs[baseFlat+int(ro.ChosenEID[i])].Tier == TierVRAM {
			vramHits++
		} else {
			nonVRAM++
		}
	}
	e.locMu.RUnlock()
	return vramHits, nonVRAM
}

func (e *Engine) addDeferredTierMetrics(T int) {
	ms := e.mega
	cfg := &e.Cfg
	nCh := T * 10
	var hits, misses int64
	if e.hasAnyGTTEnabled(T) {
		e.locMu.RLock()
		for l := 1; l < cfg.BlockCount; l++ {
			ro := ms.hRouteOut[l]
			baseFlat := l * cfg.ExpertCount
			for i := range nCh {
				if e.expertLocs[baseFlat+int(ro.ChosenEID[i])].Tier == TierVRAM {
					hits++
				} else {
					misses++
				}
			}
		}
		e.locMu.RUnlock()
	} else {
		for l := 1; l < cfg.BlockCount; l++ {
			ro := ms.hRouteOut[l]
			hits += int64(ro.TotalHits)
			misses += int64(ro.MissCount)
		}
	}
	e.Metrics.ExpertVRAMHits.Add(hits)
	e.Metrics.ExpertRAMMisses.Add(misses)
}

func (e *Engine) recordDeferredAdaptAndMetrics(T int, recordMetricsLayers1to47 bool) {
	if recordMetricsLayers1to47 {
		e.addDeferredTierMetrics(T)
	}
	if e.adapt == nil {
		return
	}
	ms := e.mega
	nCh := T * 10
	for l := 0; l < e.Cfg.BlockCount; l++ {
		ro := ms.hRouteOut[l]
		baseFlat := l * e.Cfg.ExpertCount
		for i := range nCh {
			e.adapt.RecordAccess(baseFlat + int(ro.ChosenEID[i]))
		}
	}
}

func (e *Engine) waitDoorbellAndRunCPUMisses(l int, T int, prof *DecodeProfile) (hasMiss bool) {
	hasMiss, _ = e.waitDoorbellAndRunCPUMissesEx(l, T, prof, false)
	return hasMiss
}

func (e *Engine) waitDoorbellAndRunCPUMissesEx(l int, T int, prof *DecodeProfile, deferSignal bool) (hasMiss bool, wantSeq uint32) {
	return e.waitDoorbellAndRunCPUMissesFull(l, T, prof, deferSignal, false)
}

func (e *Engine) waitDoorbellAndRunCPUMissesFull(l int, T int, prof *DecodeProfile, deferSignal, deferAdapt bool) (hasMiss bool, wantSeq uint32) {
	ms := e.mega
	ms.layerDoorbellSeq[l]++
	wantSeq = ms.layerDoorbellSeq[l]
	ro := ms.hRouteOut[l]
	var tSpin time.Time
	if e.GPUProf != nil {
		tSpin = time.Now()
	}
	for atomic.LoadUint32(&ro.ReadySeq) < wantSeq {
		continue
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
	}
	missCnt := int(ro.MissCount)
	if e.hasAnyGTTEnabled(T) {
		vH, nV := e.countChosenTierStats(l, T)
		e.Metrics.ExpertVRAMHits.Add(vH)
		e.Metrics.ExpertRAMMisses.Add(nV)
	} else {
		e.Metrics.ExpertVRAMHits.Add(int64(ro.TotalHits))
		e.Metrics.ExpertRAMMisses.Add(int64(missCnt))
	}
	if !deferSignal && missCnt == 0 && l < len(ms.layerEv) && ms.layerEv[l] != nil {
		ms.layerEv[l].Set()
	}
	if !deferAdapt && e.adapt != nil {
		baseFlat := l * e.Cfg.ExpertCount
		for i := range T * 10 {
			e.adapt.RecordAccess(baseFlat + int(ro.ChosenEID[i]))
		}
	}
	if missCnt == 0 {
		return false, wantSeq
	}
	e.runCPUMissesCore(l, T, missCnt, wantSeq, prof)
	if !deferSignal && l < len(ms.layerEv) && ms.layerEv[l] != nil {
		ms.layerEv[l].Set()
	}
	return true, wantSeq
}

func (e *Engine) cmdMegaQSAHC(cb *hsa.PM4Recorder, slot int, T int, addCPUMiss bool) {
	if slot == 12 {
		e.cmdFusedHCRead(cb, fusedHCReadArgs{T: T, normBDA: e.outputHCNorm, down: e.outputHCDown, up: e.outputHCUp, hasPrev: 1, addCPUMiss: addCPUMiss, espLayer: e.Cfg.BlockCount - 1})
		return
	}
	l := (slot+1)*e.Cfg.FullAttnIntv - 1
	gl := &e.layers[l]
	e.cmdFusedHCRead(cb, fusedHCReadArgs{T: T, normBDA: gl.hcAttnNorm, down: gl.hcAttnDown, up: gl.hcAttnUp, inj: gl.hcAttnInject, withInj: true, hasPrev: 1, addCPUMiss: addCPUMiss, espLayer: l - 1})
}

func (e *Engine) cmdMegaQSAFFNPrep(cb *hsa.PM4Recorder, qIdx int, T int) {
	l := (qIdx+1)*e.Cfg.FullAttnIntv - 1
	e.cmdFusedFFNPrep(cb, l, T)
}
