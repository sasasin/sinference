package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
)

func (e *Engine) sessSysBDASig(sess *SessionState) uint64 {
	var sig uint64 = 1
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if !e.layers[l].isQSA {
			continue
		}
		ks := sess.kvLayers[l]
		if ks == nil || ks.sysSegCount == 0 || ks.sysDirBuf == nil {
			return 0
		}
		sig ^= ks.sysDirBuf.Addr ^ (uint64(l+1) << 40)
		if e.kvQuant.IsSealKV() {
			if l >= len(sess.sealLayers) || sess.sealLayers[l] == nil || sess.sealLayers[l].meanBuf == nil {
				return 0
			}
			sl := sess.sealLayers[l]
			sig ^= sl.sinkBuf.Addr ^ (sl.winBuf.Addr << 1) ^ (sl.meanBuf.Addr << 2)
		}
	}
	return sig
}

// ensurePreRecChain47 lazily pre-records one PM4_IB containing PLE + Layers 1..47 + LMHead.
func (e *Engine) ensurePreRecChain47(sess *SessionState, bt int, mode int) error {
	return e.ensurePreRecChain47Impl(sess, bt, mode, false)
}

// ensurePreRecChain47Long lazily pre-records the GPU-indexed long-context 1-CB 48-layer chain.
func (e *Engine) ensurePreRecChain47Long(sess *SessionState, bt int, mode int) error {
	return e.ensurePreRecChain47Impl(sess, bt, mode, true)
}

type chain47Key struct {
	bt         int
	mode       int
	longCtxGPU bool
	sysSig     uint64
	idxSig     uint64
	syncMode   int
	gttKey     string
}

func (e *Engine) chain47UpToDate(k chain47Key) bool {
	ms := e.mega
	if !k.longCtxGPU {
		return ms.preRecChain47Rec[k.bt-1][k.mode] && ms.preRecChain47SysID[k.bt-1][k.mode] == k.sysSig &&
			ms.preRecChain47SyncMode[k.bt-1][k.mode] == k.syncMode && ms.preRecChain47GTTKey[k.bt-1][k.mode] == k.gttKey
	}
	return ms.preRecChain47LongRec[k.bt-1][k.mode] && ms.preRecChain47LongSysID[k.bt-1][k.mode] == k.sysSig &&
		ms.preRecChain47LongIdxID[k.bt-1][k.mode] == k.idxSig && ms.preRecChain47LongSyncMode[k.bt-1][k.mode] == k.syncMode &&
		ms.preRecChain47LongGTTKey[k.bt-1][k.mode] == k.gttKey
}

func (e *Engine) recordChain47PLE(cb *hsa.PM4Recorder, sess *SessionState, bt int, commit bool) {
	cfg := &e.Cfg
	if cfg.PLELayer >= cfg.BlockCount || !e.layers[cfg.PLELayer].hasPLE {
		return
	}
	pl := &e.layers[cfg.PLELayer]
	pcFlush := isa.HCWriteNormBatchPushConst{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: pl.hcAttnNorm,
		PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr, ESPFlagAddr: e.scESPFlag.Addr,
		D: uint32(cfg.D), HasPrev: 5, DoNorm: 0, CPUMissAddr: e.scCPUMiss.Addr, MoEHdrAddr: e.mega.moeHdrBuf.Addr,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), hsa.D3(4, uint32(bt), 1))
	e.cmdMatVecBatch(cb, pl.pleKey, e.scPLEEmb.Addr, e.scPLEKey.Addr, bt, 1.0, 0)
	e.cmdMatVecBatch(cb, pl.pleValue, e.scPLEEmb.Addr, e.scPLEVal.Addr, bt, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)

	pcPLE := isa.PLEBatchPushConst{
		RAddr: e.scR.Addr, KeyAddr: e.scPLEKey.Addr, ValAddr: e.scPLEVal.Addr,
		NormKeyAddr: pl.pleNormKeyGPU, NormQAddr: pl.pleNormQueryGPU, NormConvAddr: pl.pleNormConvGPU,
		ConvWAddr: pl.pleConv1DGPU, HistAddr: sess.pleConvHistBuf.Addr, PendingAddr: sess.plePendingBuf.Addr,
		BatchT: uint32(bt),
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipePLEApply, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(4, 1, 1))
	if commit {
		e.hsaCtx.RecordBarrierCompute(cb)
		_ = e.hsaCtx.RecordDispatch(cb, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) chain47RouterFlags(l, bt, syncMode int) (uint32, uint64) {
	ms := e.mega
	var rtrFlags uint32
	var winSeqBDA uint64
	switch syncMode {
	case syncModeFast:
		rtrFlags, winSeqBDA = isa.GPURouterFlagFastPacked|uint32(l), ms.winSeqBuf.Addr
	case syncModeSparse:
		rtrFlags, winSeqBDA = isa.GPURouterFlagSparse|uint32(l), ms.winSeqBuf.Addr
		if l == e.Cfg.BlockCount-1 {
			rtrFlags |= isa.GPURouterFlagLastLayer
		}
	case syncModeIndirect:
		rtrFlags, winSeqBDA = isa.GPURouterFlagIndirect, ms.winSeqBuf.Addr
	}
	rtrFlags |= e.gttMaxExpertsForLayer(l, bt) << isa.GPURouterMaxGTTShift
	return rtrFlags, winSeqBDA
}

func (e *Engine) recordChain47LayerWait(cb *hsa.PM4Recorder, l, syncMode int) {
	ms := e.mega
	switch syncMode {
	case syncModeFast:
		pIdx := cb.CondExecBegin(ms.moeHdrBuf.Addr + 12)
		_ = e.hsaCtx.RecordWaitEventHost(cb, ms.layerEv[l])
		cb.CondExecEnd(pIdx)
		cb.CSPartialFlush()
	case syncModeEvent:
		_ = e.hsaCtx.RecordWaitEventHost(cb, ms.layerEv[l])
	default:
		pcWait := isa.WaitCPUMissPushConst{
			DoneSeqAddr: ms.cpuDoneSeqBuf.Addr + uint64(l)*128,
			MoEHdrAddr:  ms.moeHdrBuf.Addr,
		}
		_ = e.hsaCtx.RecordDispatchIndirect(cb, ms.pipeWaitCPUMiss, unsafe.Pointer(&pcWait), uint64(uint32(unsafe.Sizeof(pcWait))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 48}, hsa.D3(1, 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
	}
}

func (e *Engine) recordChain47QSALayer(cb *hsa.PM4Recorder, sess *SessionState, l, bt int, longCtxGPU bool) {
	cfg := &e.Cfg
	gl := &e.layers[l]
	qIdx := e.qsaLayerIdx[l]
	ks := sess.kvLayers[l]
	e.cmdFusedHCRead(cb, fusedHCReadArgs{T: bt, normBDA: gl.hcAttnNorm, down: gl.hcAttnDown, up: gl.hcAttnUp, inj: gl.hcAttnInject, withInj: true, hasPrev: 5, espLayer: l - 1})
	idxKDst := e.scIdxKRaw.Addr + uint64(qIdx)*uint64(MaxBatchT*cfg.IdxKeyDim*4)
	e.cmdMatVecBatch(cb, gl.attnQ, e.scX.Addr, e.scQFull.Addr, bt, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.attnK, e.scX.Addr, e.scKCur.Addr, bt, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.attnV, e.scX.Addr, e.scVCur.Addr, bt, 1.0, 0)
	if longCtxGPU {
		e.cmdMatVecBatch(cb, gl.idxQProj, e.scX.Addr, e.scDecIdxQDev.Addr, bt, 1.0, 0)
	}
	e.cmdMatVecBatch(cb, gl.idxKProj, e.scX.Addr, idxKDst, bt, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)

	if e.kvQuant.IsSealKV() {
		sl := sess.sealLayers[l]
		pcPrep := isa.SealKVPrepPushConst{
			QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
			QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
			SinkKVAddr: sl.sinkBuf.Addr, WinKVAddr: sl.winBuf.Addr,
			RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, BasePos: 0xFFFFFFFF, T: uint32(bt),
			RoPEMScale: e.ropeMScale, Flags: 1, BasePosPtr: e.scLiveBasePos.Addr,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealPrep, unsafe.Pointer(&pcPrep), uint64(uint32(unsafe.Sizeof(pcPrep))), hsa.D3(uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(bt), 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		selBDA := e.scSelIdent.Addr
		if longCtxGPU {
			e.cmdGPUDecodeIdx(cb, gpuDecodeIdxArgs{st: sess, layer: l, T: bt, idxKCurBDA: idxKDst, liveBasePosBDA: e.scLiveBasePos.Addr})
			selBDA = e.scSel.Addr
		}
		e.cmdSealKVAttentionDecode(cb, sealAttnArgs{st: sess, layer: l, qFullAddr: e.scQFull.Addr, selAddr: selBDA, widthsAddr: e.scWidths.Addr, outAddr: e.scQSAOut.Addr, selStride: QSASelStride, T: uint32(bt), liveSealEndBDA: e.scLiveSealEnd.Addr + uint64(qIdx)*4})
		e.hsaCtx.RecordBarrierCompute(cb)
	} else {
		pcQNorm := isa.QSANormRoPEKVBatchPushConst{
			QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
			QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
			KCacheAddr: sess.qsaKCache[l].Addr, VCacheAddr: sess.qsaVCache[l].Addr,
			KScaleAddr: sess.qsaKScale[l].Addr, VScaleAddr: sess.qsaVScale[l].Addr,
			BasePos: 0xFFFFFFFF, ResidentCells: uint32(sess.residentCells),
			BasePosPtr: e.scLiveBasePos.Addr, PageToSlotAddr: ks.pageToSlotBuf.Addr,
			RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale, KVFlags: e.kvFlags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
		pcGath := e.kvDirectTransferPC(sess, l, ks.pageToSlotBuf.Addr, 0, 0, bt)
		pcGath.BasePosPtr = e.scLiveBasePos.Addr
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), hsa.D3(5, 1, 1))
		selBDA := e.scSelIdent.Addr
		if longCtxGPU {
			e.cmdGPUDecodeIdx(cb, gpuDecodeIdxArgs{st: sess, layer: l, T: bt, idxKCurBDA: idxKDst, liveBasePosBDA: e.scLiveBasePos.Addr})
			selBDA = e.scSel.Addr
		}
		pcAttn := isa.QSAAttentionBatchPushConst{
			QFullAddr: e.scQFull.Addr, KCacheAddr: sess.qsaKCache[l].Addr, VCacheAddr: sess.qsaVCache[l].Addr,
			KScaleAddr: sess.qsaKScale[l].Addr, VScaleAddr: sess.qsaVScale[l].Addr,
			SelAddr: selBDA, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
			SelStride: QSASelStride, PageToSlotAddr: ks.pageToSlotBuf.Addr, KVFlags: attnKVFlags,
			SysKCacheAddr: sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
		}
		e.cmdQSAAttentionDecode(cb, &pcAttn, bt)
		e.hsaCtx.RecordBarrierCompute(cb)
	}
	e.cmdMatVecBatch(cb, gl.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr, bt, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdFusedFFNPrep(cb, l, bt)
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) recordLMHeadOutput(cb *hsa.PM4Recorder, bt, mode int) {
	cfg := &e.Cfg
	if e.mtp != nil {
		e.cmdCopyF32(cb, e.scR.Addr, e.scRHost.Addr, bt*cfg.HCD)
	}
	switch {
	case mode == 0 && e.scLogitsDev != nil && e.pipeArgmaxTop1S1 != nil && e.pipeArgmaxTop1S2 != nil:
		e.cmdMatVecBatch(cb, e.outputWeight, e.scX.Addr, e.scLogitsDev.Addr, bt, 1.0, 0)
		e.hsaCtx.RecordBarrierCompute(cb)
		vBytes := uint64(cfg.VocabSize) * 4
		for t := range bt {
			pcArg1 := isa.ArgmaxTop1ProbPushConst{
				LogitsAddr: e.scLogitsDev.Addr + uint64(t)*vBytes,
				OutAddr:    e.scArgmaxPart.Addr + uint64(t)*64*16,
				Count:      uint32(cfg.VocabSize),
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeArgmaxTop1S1, unsafe.Pointer(&pcArg1), uint64(uint32(unsafe.Sizeof(pcArg1))), hsa.D3(64, 1, 1))
		}
		e.hsaCtx.RecordBarrierCompute(cb)
		for t := range bt {
			pcArg2 := isa.ArgmaxTop1ProbPushConst{
				LogitsAddr: e.scArgmaxPart.Addr + uint64(t)*64*16,
				OutAddr:    e.scTop1Out.Addr + uint64(t)*16,
				Count:      64,
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeArgmaxTop1S2, unsafe.Pointer(&pcArg2), uint64(uint32(unsafe.Sizeof(pcArg2))), hsa.D3(1, 1, 1))
		}
	case mode == 2 && e.scLogitsDev != nil && e.pipeSamplePenalty != nil && e.pipeSampleTopKS1 != nil && e.pipeSampleVerifyS2 != nil:
		e.cmdGPUSampleVerify(cb, bt)
	default:
		e.cmdMatVecBatch(cb, e.outputWeight, e.scX.Addr, e.scLogits.Addr, bt, 1.0, 0)
	}
}

func (e *Engine) ensurePreRecChain47Impl(sess *SessionState, bt int, mode int, longCtxGPU bool) error {
	ms := e.mega
	if ms == nil || bt < 1 || bt > MaxBatchT || mode < 0 || mode > 2 {
		return fmt.Errorf("invalid preRecChain47 T=%d mode=%d", bt, mode)
	}
	if !ms.preRecRecorded[bt-1] {
		if err := e.recordPreRecGDNForT(sess, bt); err != nil {
			return err
		}
	}
	sysSig := e.sessSysBDASig(sess)
	if sysSig == 0 {
		return fmt.Errorf("sys KV backing not allocated")
	}
	var idxSig uint64
	if longCtxGPU {
		if idxSig = e.sessGPUIdxBDASig(sess); idxSig == 0 {
			return fmt.Errorf("GPU decode indexer buffers not allocated")
		}
	}
	syncMode, gttKey := e.currentSyncMode(), e.gttConfigKey()
	if e.chain47UpToDate(chain47Key{bt: bt, mode: mode, longCtxGPU: longCtxGPU, sysSig: sysSig, idxSig: idxSig, syncMode: syncMode, gttKey: gttKey}) {
		return nil
	}
	cb := ms.preRecChain47[bt-1][0][mode]
	if longCtxGPU {
		cb = ms.preRecChain47Long[bt-1][mode]
	}
	if cb == nil {
		var err error
		if cb, err = e.cmdPool.Alloc(); err != nil {
			return err
		}
	}
	commit := (bt == 1)
	e.hsaCtx.BeginCmd(cb)
	e.hsaCtx.RecordBarrierHostToCompute(cb)
	e.cmdMegaGDNPartADyn(cb, sess, 0, bt, commit, false)
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdGPURouterAndIndirectMoEEx(cb, 0, bt, e.gttMaxExpertsForLayer(0, bt)<<isa.GPURouterMaxGTTShift, 0)
	_ = e.hsaCtx.RecordWaitEventHost(cb, ms.layerEv[0])
	e.recordChain47PLE(cb, sess, bt, commit)
	for l := 1; l < e.Cfg.BlockCount; l++ {
		rtrFlags, winSeqBDA := e.chain47RouterFlags(l, bt, syncMode)
		if !e.layers[l].isQSA {
			e.cmdMegaGDNPartADyn(cb, sess, l, bt, commit, l != e.Cfg.PLELayer)
			e.hsaCtx.RecordBarrierCompute(cb)
		} else {
			e.recordChain47QSALayer(cb, sess, l, bt, longCtxGPU)
		}
		e.cmdGPURouterAndIndirectMoEEx(cb, l, bt, rtrFlags, winSeqBDA)
		e.recordChain47LayerWait(cb, l, syncMode)
	}
	e.cmdFusedHCRead(cb, fusedHCReadArgs{T: bt, normBDA: e.outputHCNorm, down: e.outputHCDown, up: e.outputHCUp, hasPrev: 5, espLayer: e.Cfg.BlockCount - 1})
	e.recordLMHeadOutput(cb, bt, mode)
	if err := e.hsaCtx.EndCmd(cb); err != nil {
		return err
	}
	if !longCtxGPU {
		ms.preRecChain47[bt-1][0][mode], ms.preRecChain47Rec[bt-1][mode] = cb, true
		ms.preRecChain47SysID[bt-1][mode], ms.preRecChain47SyncMode[bt-1][mode], ms.preRecChain47GTTKey[bt-1][mode] = sysSig, syncMode, gttKey
	} else {
		ms.preRecChain47Long[bt-1][mode], ms.preRecChain47LongRec[bt-1][mode] = cb, true
		ms.preRecChain47LongSysID[bt-1][mode], ms.preRecChain47LongIdxID[bt-1][mode] = sysSig, idxSig
		ms.preRecChain47LongSyncMode[bt-1][mode], ms.preRecChain47LongGTTKey[bt-1][mode] = syncMode, gttKey
	}
	return nil
}

// ensurePreRecFullChain lazily pre-records PLE + 12 QSA Full-Layer CBs + LMHead CBs for (bt, mode).
func (e *Engine) ensurePreRecFullChain(sess *SessionState, bt int, mode int) error {
	ms := e.mega
	if ms == nil || bt < 1 || bt > MaxBatchT || mode < 0 || mode > 2 {
		return fmt.Errorf("invalid preRecFullChain T=%d mode=%d", bt, mode)
	}
	if !ms.preRecRecorded[bt-1] {
		if err := e.recordPreRecGDNForT(sess, bt); err != nil {
			return err
		}
	}
	sysSig := e.sessSysBDASig(sess)
	if sysSig == 0 {
		return fmt.Errorf("sys KV backing not allocated")
	}
	if !ms.preRecQSARec[bt-1] || ms.preRecQSASysID[bt-1] != sysSig {
		if err := e.recordPreRecPLEAndQSA(sess, bt, sysSig); err != nil {
			return err
		}
	}
	if !ms.preRecLMHeadRec[bt-1][mode] {
		if err := e.recordPreRecLMHead(bt, mode); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) recordPreRecPLE(sess *SessionState, bt int, commit bool) error {
	ms := e.mega
	cfg := &e.Cfg
	if cfg.PLELayer >= cfg.BlockCount || !e.layers[cfg.PLELayer].hasPLE {
		return nil
	}
	pl := &e.layers[cfg.PLELayer]
	for wm := range 2 {
		cb := ms.preRecPLE[bt-1][wm]
		if cb == nil {
			var err error
			if cb, err = e.cmdPool.Alloc(); err != nil {
				return err
			}
		}
		e.hsaCtx.BeginCmd(cb)
		e.hsaCtx.RecordBarrierCompute(cb)
		hp := uint32(1)
		if wm == 1 {
			hp |= 2
		}
		pcFlush := isa.HCWriteNormBatchPushConst{
			RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: pl.hcAttnNorm,
			PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
			ESPFlagAddr: e.scESPFlag.Addr, D: uint32(cfg.D), HasPrev: hp, DoNorm: 0, CPUMissAddr: e.scCPUMiss.Addr,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), hsa.D3(4, uint32(bt), 1))
		e.cmdMatVecBatch(cb, pl.pleKey, e.scPLEEmb.Addr, e.scPLEKey.Addr, bt, 1.0, 0)
		e.cmdMatVecBatch(cb, pl.pleValue, e.scPLEEmb.Addr, e.scPLEVal.Addr, bt, 1.0, 0)
		e.hsaCtx.RecordBarrierCompute(cb)
		pcPLE := isa.PLEBatchPushConst{
			RAddr: e.scR.Addr, KeyAddr: e.scPLEKey.Addr, ValAddr: e.scPLEVal.Addr,
			NormKeyAddr: pl.pleNormKeyGPU, NormQAddr: pl.pleNormQueryGPU, NormConvAddr: pl.pleNormConvGPU,
			ConvWAddr: pl.pleConv1DGPU, HistAddr: sess.pleConvHistBuf.Addr, PendingAddr: sess.plePendingBuf.Addr,
			BatchT: uint32(bt),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipePLEApply, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(4, 1, 1))
		if commit {
			e.hsaCtx.RecordBarrierCompute(cb)
			_ = e.hsaCtx.RecordDispatch(cb, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
		}
		if err := e.hsaCtx.EndCmd(cb); err != nil {
			return err
		}
		ms.preRecPLE[bt-1][wm] = cb
	}
	return nil
}

func (e *Engine) recordPreRecQSALayer(sess *SessionState, l, bt, wm int) error {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	qIdx := e.qsaLayerIdx[l]
	ks := sess.kvLayers[l]
	cb := ms.preRecFullQSA[bt-1][wm][qIdx]
	if cb == nil {
		var err error
		if cb, err = e.cmdPool.Alloc(); err != nil {
			return err
		}
	}
	e.hsaCtx.BeginCmd(cb)
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdFusedHCRead(cb, fusedHCReadArgs{T: bt, normBDA: gl.hcAttnNorm, down: gl.hcAttnDown, up: gl.hcAttnUp, inj: gl.hcAttnInject, withInj: true, hasPrev: 1, addCPUMiss: wm == 1, espLayer: l - 1})
	idxKDst := e.scIdxKRaw.Addr + uint64(qIdx)*uint64(MaxBatchT*cfg.IdxKeyDim*4)
	e.cmdMatVecBatch(cb, gl.attnQ, e.scX.Addr, e.scQFull.Addr, bt, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.attnK, e.scX.Addr, e.scKCur.Addr, bt, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.attnV, e.scX.Addr, e.scVCur.Addr, bt, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.idxKProj, e.scX.Addr, idxKDst, bt, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: e.scQFull.Addr, KInAddr: e.scKCur.Addr, VInAddr: e.scVCur.Addr,
		QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
		KCacheAddr: sess.qsaKCache[l].Addr, VCacheAddr: sess.qsaVCache[l].Addr,
		KScaleAddr: sess.qsaKScale[l].Addr, VScaleAddr: sess.qsaVScale[l].Addr,
		BasePos: 0xFFFFFFFF, ResidentCells: uint32(sess.residentCells),
		BasePosPtr: e.scLiveBasePos.Addr, PageToSlotAddr: ks.pageToSlotBuf.Addr,
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale, KVFlags: e.kvFlags,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
	pcGath := e.kvDirectTransferPC(sess, l, ks.pageToSlotBuf.Addr, 0, 0, bt)
	pcGath.BasePosPtr = e.scLiveBasePos.Addr
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), hsa.D3(5, 1, 1))
	pcAttn := isa.QSAAttentionBatchPushConst{
		QFullAddr: e.scQFull.Addr, KCacheAddr: sess.qsaKCache[l].Addr, VCacheAddr: sess.qsaVCache[l].Addr,
		KScaleAddr: sess.qsaKScale[l].Addr, VScaleAddr: sess.qsaVScale[l].Addr,
		SelAddr: e.scSelIdent.Addr, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
		SelStride: QSASelStride, PageToSlotAddr: ks.pageToSlotBuf.Addr, KVFlags: attnKVFlags,
		SysKCacheAddr: sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
	}
	e.cmdQSAAttentionDecode(cb, &pcAttn, bt)
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdMatVecBatch(cb, gl.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr, bt, 1.0, 0)
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdFusedFFNPrep(cb, l, bt)
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdGPURouterAndIndirectMoE(cb, l, bt)
	if err := e.hsaCtx.EndCmd(cb); err != nil {
		return err
	}
	ms.preRecFullQSA[bt-1][wm][qIdx] = cb
	return nil
}

func (e *Engine) recordPreRecPLEAndQSA(sess *SessionState, bt int, sysSig uint64) error {
	if err := e.recordPreRecPLE(sess, bt, bt == 1); err != nil {
		return err
	}
	for wm := range 2 {
		for l := 0; l < e.Cfg.BlockCount; l++ {
			if !e.layers[l].isQSA {
				continue
			}
			if err := e.recordPreRecQSALayer(sess, l, bt, wm); err != nil {
				return err
			}
		}
	}
	e.mega.preRecQSARec[bt-1] = true
	e.mega.preRecQSASysID[bt-1] = sysSig
	return nil
}

func (e *Engine) recordPreRecLMHead(bt int, mode int) error {
	ms := e.mega
	for wm := range 2 {
		cb := ms.preRecLMHead[bt-1][wm][mode]
		if cb == nil {
			var err error
			if cb, err = e.cmdPool.Alloc(); err != nil {
				return err
			}
		}
		e.hsaCtx.BeginCmd(cb)
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdFusedHCRead(cb, fusedHCReadArgs{T: bt, normBDA: e.outputHCNorm, down: e.outputHCDown, up: e.outputHCUp, hasPrev: 1, addCPUMiss: wm == 1, espLayer: e.Cfg.BlockCount - 1})
		e.recordLMHeadOutput(cb, bt, mode)
		if err := e.hsaCtx.EndCmd(cb); err != nil {
			return err
		}
		ms.preRecLMHead[bt-1][wm][mode] = cb
	}
	ms.preRecLMHeadRec[bt-1][mode] = true
	return nil
}

// ensurePreRecGDN lazily pre-records SIMULTANEOUS_USE GDN command buffers for Wide Suffix T=6..16.
func (e *Engine) ensurePreRecGDN(sess *SessionState, bt int) error {
	if e.mega == nil || bt < 1 || bt > MaxBatchT {
		return fmt.Errorf("invalid pre-record batch T=%d", bt)
	}
	if e.mega.preRecRecorded[bt-1] {
		return nil
	}
	return e.recordPreRecGDNForT(sess, bt)
}

func (e *Engine) recordPreRecGDNForT(sess *SessionState, bt int) error {
	ms := e.mega
	commit := (bt == 1)
	for wm := range 2 {
		for l := 0; l < e.Cfg.BlockCount; l++ {
			if e.layers[l].isQSA {
				continue
			}
			gIdx := e.gdnLayerIdx[l]
			cb, err := e.cmdPool.Alloc()
			if err != nil {
				return err
			}
			e.hsaCtx.BeginCmd(cb)
			if l == 0 {
				e.hsaCtx.RecordBarrierHostToCompute(cb)
			} else {
				e.hsaCtx.RecordBarrierCompute(cb)
			}
			e.cmdMegaGDNPartA(cb, sess, l, bt, commit, wm == 1)
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdGPURouterAndIndirectMoE(cb, l, bt)
			if err := e.hsaCtx.EndCmd(cb); err != nil {
				return err
			}
			ms.preRecFullGDN[bt-1][wm][gIdx] = cb
		}
	}
	ms.preRecRecorded[bt-1] = true
	return nil
}
