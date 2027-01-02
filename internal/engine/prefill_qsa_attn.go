package engine

import (
	"sync"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type prefillQSAAttnArgs struct {
	st        *SessionState
	l         int
	gl        *gpuLayer
	T         int
	tOff      int
	subT      int
	selBDA    uint64
	widthsBDA uint64
	useQ16FFN bool
}

func (e *Engine) recordPrefillQSAPart2(cb *hsa.PM4Recorder, ps *prefillState, a prefillQSAAttnArgs) {
	e.recordPrefillQSAPart2Router(cb, ps, a)
	e.recordPrefillFFNPrepShExp(cb, ps, a.gl, a.T, false)
}

func (e *Engine) resolvePrefillQSAAttnStage(st *SessionState, l int, useExactFP32Attn bool) (uint64, uint64, uint64, uint64, uint32) {
	ks := st.kvLayers[l]
	sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
	if !useExactFP32Attn && e.kvPfStageLayer == l && e.kvPfStageReadyP > 0 && e.kvPfStageKBDA != 0 {
		if e.kvQuant == KVQuantINT8 && e.kvPfStageDesc != nil && e.kvSelPageToStage != nil {
			e.hKVPfStageDesc[0] = e.kvPfStageKBDA
			e.hKVPfStageDesc[1] = e.kvPfStageVBDA
			e.hKVPfStageDesc[2] = e.kvPfStageKScBDA
			e.hKVPfStageDesc[3] = e.kvPfStageVScBDA
			e.hKVPfStageDesc[4] = e.kvSelPageToStage.Addr
			e.hKVPfStageDesc[5] = ks.sysDirBuf.Addr
			return e.kvPfStageDesc.Addr, 0, 0, 0, e.kvFlags | isa.KVFlagSysCompactStage
		}
		return e.kvPfStageKBDA, e.kvPfStageVBDA, e.kvPfStageKScBDA, e.kvPfStageVScBDA, e.kvFlags
	}
	return sysK, sysV, sysKSc, sysVSc, attnKVFlags
}

func (e *Engine) recordPrefillSealKVAttn(cb *hsa.PM4Recorder, ps *prefillState, a prefillQSAAttnArgs, pcAttn *isa.QSAAttentionBatchPushConst, useExactShortSeal bool) {
	ws := ps.ws
	cfg := &e.Cfg
	ks := a.st.kvLayers[a.l]
	outStrideElem := uint64(cfg.NHead * cfg.HeadDim)
	switch {
	case useExactShortSeal:
		for off := 0; off < a.subT; off += MaxBatchT {
			bt := min(a.subT-off, MaxBatchT)
			qA := ws.Buf12K.Addr + uint64(a.tOff+off)*uint64(cfg.NHead*2*cfg.HeadDim)*4
			sA := a.selBDA + uint64(a.tOff+off)*prefill.QSASelStride*4
			wA := a.widthsBDA + uint64(a.tOff+off)*4
			oA := pcAttn.OutAddr + uint64(off)*outStrideElem*4
			e.cmdSealKVAttentionDecode(cb, sealAttnArgs{st: a.st, layer: a.l, qFullAddr: qA, selAddr: sA, widthsAddr: wA, outAddr: oA, selStride: prefill.QSASelStride, T: uint32(bt)})
			if off+bt < a.subT {
				e.hsaCtx.RecordBarrierCompute(cb)
			}
		}
	case e.sealUseINT8Rot() && e.kvPfStageLayer == a.l && (e.sealPfStageMode == 1 || e.sealPfStageMode == 2) && e.pipeSealAttnV5Rot != nil:
		pcAttn.KCacheAddr, pcAttn.VCacheAddr = e.kvPfStageKBDA, e.kvPfStageVBDA
		pcAttn.KScaleAddr, pcAttn.VScaleAddr = e.kvPfStageKScBDA, e.kvPfStageVScBDA
		pcAttn.PageToSlotAddr = e.kvSelPageToStage.Addr
		if e.sealPfStageMode == 1 {
			pcAttn.PageToSlotAddr = 0
		}
		pcAttn.KVFlags = 1
		pcAttn.SysKCacheAddr, pcAttn.SysVCacheAddr = e.kvPfStage2KBDA, e.kvPfStage2VBDA
		pcAttn.SysKScaleAddr, pcAttn.SysVScaleAddr = e.kvPfStage2KScBDA, e.kvPfStage2VScBDA
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealAttnV5Rot, unsafe.Pointer(pcAttn), uint64(uint32(unsafe.Sizeof(*pcAttn))), hsa.D3(uint32(cfg.NHeadKV), uint32(a.subT), 1))
	case e.sealUseINT8Rot() && e.kvPfStageLayer == a.l && (e.sealPfStageMode == 1 || e.sealPfStageMode == 2) && e.pipeSealAttnF16Rot != nil:
		p2StageAddr := uint64(0)
		if e.sealPfStageMode == 2 {
			p2StageAddr = e.kvSelPageToStage.Addr
		}
		pcF16 := isa.SealAttnF16RotPushConst{
			QFullAddr: pcAttn.QFullAddr, StageKAddr: e.kvPfStageKBDA, StageVAddr: e.kvPfStageVBDA,
			SelAddr: pcAttn.SelAddr, WidthsAddr: pcAttn.WidthsAddr, OutAddr: pcAttn.OutAddr,
			OutScaleAddr: pcAttn.OutScaleAddr, PageToStageAddr: p2StageAddr,
			SelStrideAndFlags: isa.PackSealV5StrideFlags(prefill.QSASelStride, pcAttn.Pad, false),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealAttnF16Rot, unsafe.Pointer(&pcF16), uint64(uint32(unsafe.Sizeof(pcF16))), hsa.D3(uint32(cfg.NHeadKV), uint32(a.subT), 1))
	case e.pipeSealAttnV5 != nil:
		sl := a.st.sealLayers[a.l]
		var meanAddr, sysOrDescAddr uint64
		if sl.meanBuf != nil {
			meanAddr = sl.meanBuf.Addr
		}
		compactStage := e.kvPfStageLayer == a.l && e.sealPfStageMode == 3 && e.kvPfStageDesc != nil
		if compactStage {
			sysOrDescAddr = e.kvPfStageDesc.Addr
		} else if ks.sysSegCount > 0 && ks.sysDirBuf != nil {
			sysOrDescAddr = ks.sysDirBuf.Addr
		}
		strideFlagsV5 := isa.PackSealV5StrideFlags(prefill.QSASelStride, pcAttn.Pad, compactStage)
		if e.sealPreRotQEnabled() {
			strideFlagsV5 |= 1 << 21
		}
		pcV5 := isa.SealKVAttnV5PushConst{
			QFullAddr: pcAttn.QFullAddr, KCacheAddr: pcAttn.KCacheAddr, VCacheAddr: pcAttn.VCacheAddr,
			KScaleAddr: pcAttn.KScaleAddr, VScaleAddr: pcAttn.VScaleAddr,
			SelAddr: pcAttn.SelAddr, WidthsAddr: pcAttn.WidthsAddr, OutAddr: pcAttn.OutAddr,
			OutScaleAddr: pcAttn.OutScaleAddr, PageToSlotAddr: ks.pageToSlotBuf.Addr,
			SysOrDescAddr: sysOrDescAddr, SinkKVAddr: sl.sinkBuf.Addr, WinKVAddr: sl.winBuf.Addr,
			MeanAddr: meanAddr, CodebookAddr: e.sealCodebookBuf.Addr,
			SelStrideAndFlags: strideFlagsV5, SealedEnd: uint32(sl.sealedEnd),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealAttnV5, unsafe.Pointer(&pcV5), uint64(uint32(unsafe.Sizeof(pcV5))), hsa.D3(uint32(cfg.NHeadKV), uint32(a.subT), 1))
	default:
		e.cmdSealKVAttention(cb, sealAttnArgs{st: a.st, layer: a.l, qFullAddr: pcAttn.QFullAddr, selAddr: pcAttn.SelAddr, widthsAddr: pcAttn.WidthsAddr, outAddr: pcAttn.OutAddr, selStride: prefill.QSASelStride, T: uint32(a.subT), padOutF16: pcAttn.Pad})
	}
}

func (e *Engine) recordPrefillQSAAttnOnly(cb *hsa.PM4Recorder, ps *prefillState, a prefillQSAAttnArgs) {
	cfg := &e.Cfg
	ws := ps.ws
	ks := a.st.kvLayers[a.l]
	useExactFP32Attn := !e.optInFast && e.kvQuant == KVQuantINT8
	sysK, sysV, sysKSc, sysVSc, attnKVFlags := e.resolvePrefillQSAAttnStage(a.st, a.l, useExactFP32Attn)

	useExactShortSeal := e.kvQuant.IsSealKV() && e.optInFast && a.T <= 64 && e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil
	useFusedS8 := e.optInFast && !useExactShortSeal && (e.kvQuant == KVQuantINT8 || e.kvQuant.IsSealKV()) && (a.gl.attnOutput.typ == gguf.TypeQ8_0 || a.gl.attnOutput.typ == gguf.TypeQ6_K)
	outStrideElem := uint64(cfg.NHead * cfg.HeadDim)
	outAddr := ws.Buf6K.Addr + uint64(a.tOff)*outStrideElem*2
	var outScAddr uint64
	padFlag := uint32(1)
	if useExactFP32Attn || useExactShortSeal {
		outAddr = ws.Buf6K.Addr + uint64(a.tOff)*outStrideElem*4
		padFlag = 0
	} else if useFusedS8 {
		outAddr = ws.Buf6K.Addr + uint64(a.tOff)*outStrideElem
		outScAddr = ws.Buf6K.Addr + align64(uint64(a.T)*outStrideElem) + uint64(a.tOff)*uint64(cfg.NHead)*4
		padFlag = 2
	}
	pcAttn := isa.QSAAttentionBatchPushConst{
		QFullAddr:  ws.Buf12K.Addr + uint64(a.tOff)*uint64(cfg.NHead*2*cfg.HeadDim)*4,
		KCacheAddr: a.st.qsaKCache[a.l].Addr, VCacheAddr: a.st.qsaVCache[a.l].Addr,
		KScaleAddr: a.st.qsaKScale[a.l].Addr, VScaleAddr: a.st.qsaVScale[a.l].Addr,
		SelAddr: a.selBDA + uint64(a.tOff)*prefill.QSASelStride*4, WidthsAddr: a.widthsBDA + uint64(a.tOff)*4,
		OutAddr: outAddr, SelStride: prefill.QSASelStride, Pad: padFlag,
		PageToSlotAddr: ks.pageToSlotBuf.Addr, KVFlags: attnKVFlags,
		SysKCacheAddr: sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
		OutScaleAddr: outScAddr,
	}
	switch {
	case e.kvQuant.IsSealKV():
		e.recordPrefillSealKVAttn(cb, ps, a, &pcAttn, useExactShortSeal)
	case useExactFP32Attn:
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnBatch, unsafe.Pointer(&pcAttn), uint64(uint32(unsafe.Sizeof(pcAttn))), hsa.D3(uint32(cfg.NHead), uint32(a.subT), 1))
	case e.kvQuant == KVQuantINT8:
		_ = e.hsaCtx.RecordDispatch(cb, ps.pQSAAttn, unsafe.Pointer(&pcAttn), uint64(uint32(unsafe.Sizeof(pcAttn))), hsa.D3(uint32(cfg.NHeadKV), uint32(a.subT), 1))
	default:
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnQuant, unsafe.Pointer(&pcAttn), uint64(uint32(unsafe.Sizeof(pcAttn))), hsa.D3(uint32(cfg.NHead), uint32(a.subT), 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) recordPrefillQSAPostAttn(cb *hsa.PM4Recorder, ps *prefillState, gl *gpuLayer, T int, useQ16FFN bool) {
	ws := ps.ws
	switch {
	case !e.optInFast && e.kvQuant == KVQuantINT8:
		e.cmdPrefillDenseFP16(cb, ps, prefillDenseArgs{gt: gl.attnOutput, xBDA: ws.Buf6K.Addr, yBDA: ws.PrevOut.Addr, T: T})
	case gl.attnOutput.typ == gguf.TypeQ8_0 || gl.attnOutput.typ == gguf.TypeQ6_K:
		useExactShortSeal := e.kvQuant.IsSealKV() && e.optInFast && T <= 64 && e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil
		switch {
		case useExactShortSeal:
			outS8BDA := ws.Buf10K.Addr
			outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.attnOutput.cols))
			e.cmdQuantBlk256S8(cb, ps, prefillQuantArgs{srcBDA: ws.Buf6K.Addr, dstS8BDA: outS8BDA, dstScBDA: outScBDA, rows: T, cols: int(gl.attnOutput.cols)})
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdPrefillDenseS8(cb, ps, prefillDenseArgs{gt: gl.attnOutput, xS8BDA: outS8BDA, xScBDA: outScBDA, yBDA: ws.PrevOut.Addr, T: T, kBlock: 256})
		case e.optInFast && (e.kvQuant == KVQuantINT8 || e.kvQuant.IsSealKV()):
			outS8BDA := ws.Buf6K.Addr
			outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.attnOutput.cols))
			e.cmdPrefillDenseS8(cb, ps, prefillDenseArgs{gt: gl.attnOutput, xS8BDA: outS8BDA, xScBDA: outScBDA, yBDA: ws.PrevOut.Addr, T: T, kBlock: 256})
		default:
			outS8BDA := ws.Buf10K.Addr
			outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.attnOutput.cols))
			e.cmdQuantBlk256F16ToS8(cb, ps, prefillQuantArgs{srcBDA: ws.Buf6K.Addr, dstS8BDA: outS8BDA, dstScBDA: outScBDA, rows: T, cols: int(gl.attnOutput.cols)})
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdPrefillDenseS8(cb, ps, prefillDenseArgs{gt: gl.attnOutput, xS8BDA: outS8BDA, xScBDA: outScBDA, yBDA: ws.PrevOut.Addr, T: T, kBlock: 256})
		}
	default:
		e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: gl.attnOutput, xBDA: ws.Buf6K.Addr, yBDA: ws.PrevOut.Addr, T: T})
	}
	e.recordPrefillFFNPrepRouter(cb, ps, gl, T, useQ16FFN, false)
}

func (e *Engine) recordPrefillQSAPart2Router(cb *hsa.PM4Recorder, ps *prefillState, a prefillQSAAttnArgs) {
	a.tOff, a.subT = 0, a.T
	e.recordPrefillQSAAttnOnly(cb, ps, a)
	e.recordPrefillQSAPostAttn(cb, ps, a.gl, a.T, a.useQ16FFN)
}

func (e *Engine) recordPrefillFFNPrepRouter(cb *hsa.PM4Recorder, ps *prefillState, gl *gpuLayer, T int, useQ16, prevIsF16 bool) {
	cfg := &e.Cfg
	ws := ps.ws
	e.cmdPrefillHCRead(cb, ps, prefillHCReadArgs{
		T: T, normBDA: gl.hcFFNNorm, down: gl.hcFFNDown, up: gl.hcFFNUp, inj: gl.hcFFNInject,
		hasPrev: true, useQ16In: useQ16, useQ16Out: useQ16, prevIsF16: prevIsF16, espLayer: -1, s8Block: 256,
	})
	pcDot := isa.MoEBucketOpPushConst{
		SrcAddr: ws.X.Addr, Src2Addr: gl.ffnGateInpShexpGPU.bda, DstAddr: ws.ShDot.Addr,
		Count: uint32(T), Cols: uint32(cfg.D),
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pDotRowF32, unsafe.Pointer(&pcDot), uint64(uint32(unsafe.Sizeof(pcDot))), hsa.D3(uint32(T), 1, 1))
	e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: gl.ffnGateInp, xBDA: ws.X.Addr, yBDA: ws.Buf10K.Addr, T: T})
	pcTop10 := isa.PrefillRouterTop10PushConst{
		LogitsAddr: ws.Buf10K.Addr, OutEIDAddr: ws.Router.Addr,
		OutWtAddr: ws.Router.Addr + align64(uint64(T)*10*4), T: uint32(T),
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pRouterTop10, unsafe.Pointer(&pcTop10), uint64(uint32(unsafe.Sizeof(pcTop10))), hsa.D3(uint32(T), 1, 1))
}

func (e *Engine) recordPrefillFFNPrepShExp(cb *hsa.PM4Recorder, ps *prefillState, gl *gpuLayer, T int, outF16 bool) {
	cfg := &e.Cfg
	ws := ps.ws
	x256S8BDA := ws.XFP16.Addr
	x256ScBDA := x256S8BDA + align64(uint64(T)*uint64(cfg.D))
	shGateBDA := ws.Buf12K.Addr
	shUpBDA := shGateBDA + align64(uint64(T)*uint64(cfg.SharedFFNDim)*4)
	shF16BDA := shUpBDA + align64(uint64(T)*uint64(cfg.SharedFFNDim)*4)
	e.cmdPrefillDenseS8(cb, ps, prefillDenseArgs{gt: gl.ffnGateShexp, xBDA: ws.X.Addr, xS8BDA: x256S8BDA, xScBDA: x256ScBDA, yBDA: shGateBDA, T: T, kBlock: 256})
	e.cmdPrefillDenseS8(cb, ps, prefillDenseArgs{gt: gl.ffnUpShexp, xBDA: ws.X.Addr, xS8BDA: x256S8BDA, xScBDA: x256ScBDA, yBDA: shUpBDA, T: T, kBlock: 256})
	totSh := T * cfg.SharedFFNDim
	const maxSwiElems = 1 << 22
	for off := 0; off < totSh; off += maxSwiElems {
		n := min(totSh-off, maxSwiElems)
		pcSw := isa.ElemPushConst{
			AAddr: shGateBDA + uint64(off)*4, BAddr: shUpBDA + uint64(off)*4,
			CAddr: shF16BDA + uint64(off)*2, Count: uint32(n),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pSwiGLUF16, unsafe.Pointer(&pcSw), uint64(uint32(unsafe.Sizeof(pcSw))), hsa.D3(uint32((n/4+127)/128), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	shOutFlags := uint32(16)
	if outF16 {
		shOutFlags = 20
	}
	e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: gl.ffnDownShexp, xBDA: shF16BDA, yBDA: ws.PrevOut.Addr, y2BDA: ws.ShDot.Addr, T: T, flags: shOutFlags})
}

type qsaIndexerChunkArgs struct {
	l        int
	gl       *gpuLayer
	ws       *prefill.Workspace
	basePos  int
	T        int
	normIdxQ bool
}

func (e *Engine) poolQSAIndexerRange(st *SessionState, a qsaIndexerChunkArgs, startB, endB int) {
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	invR := float32(1.0 / float64(cfg.CompressRatio))
	var meanK [128]float32
	for b := startB; b < endB; b++ {
		clear(meanK[:kd])
		for j := 0; j < cfg.CompressRatio; j++ {
			src := st.idxKRaw[a.l].Get(b*cfg.CompressRatio + j)
			for d := range kd {
				meanK[d] += src[d]
			}
		}
		for d := range kd {
			meanK[d] *= invR
		}
		dst := st.idxPooled[a.l][b*kd : (b+1)*kd]
		rmsNormCPU(dst, meanK[:kd], a.gl.idxKNorm, cfg.RMSNormEps)
		applyPartialMRoPEYaRNCPU(dst, st.ropePos3D(b*cfg.CompressRatio), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
	}
}

func (e *Engine) poolQSAIndexerBlocks(st *SessionState, a qsaIndexerChunkArgs, firstB, newB int) {
	const nW = 12
	bChunk := (newB + nW - 1) / nW
	var bwg sync.WaitGroup
	for w := range nW {
		s := w * bChunk
		if s >= newB {
			break
		}
		en := min(s+bChunk, newB)
		bwg.Add(1)
		go func(start, end int) {
			defer bwg.Done()
			e.poolQSAIndexerRange(st, a, firstB+start, firstB+end)
		}(s, en)
	}
	bwg.Wait()
}

func (e *Engine) normQSAIndexerQueries(st *SessionState, a qsaIndexerChunkArgs) {
	cfg := &e.Cfg
	const nW = 12
	chunk := (a.T + nW - 1) / nW
	var wg sync.WaitGroup
	for w := range nW {
		s := w * chunk
		if s >= a.T {
			break
		}
		en := min(s+chunk, a.T)
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for t := start; t < end; t++ {
				pos := a.basePos + t
				qBase := t * cfg.IdxHeads * cfg.IdxKeyDim
				for ih := 0; ih < cfg.IdxHeads; ih++ {
					iq := a.ws.HHostIdxQ[qBase+ih*cfg.IdxKeyDim : qBase+(ih+1)*cfg.IdxKeyDim]
					rmsNormCPU(iq, iq, a.gl.idxQNorm, cfg.RMSNormEps)
					applyPartialMRoPEYaRNCPU(iq, st.ropePos3D(pos), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
				}
			}
		}(s, en)
	}
	wg.Wait()
}

func (e *Engine) updateQSAIndexerChunk(st *SessionState, a qsaIndexerChunkArgs) {
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	rawSlab := make([]float32, a.T*kd)
	copy(rawSlab, a.ws.HHostIdxK[:a.T*kd])
	for t := range a.T {
		st.idxKRaw[a.l].Append(rawSlab[t*kd : (t+1)*kd])
	}
	if a.basePos == 0 && a.T > 0 {
		rmsNormCPU(st.idxDead[a.l], rawSlab[:kd], a.gl.idxKNorm, cfg.RMSNormEps)
		if e.ropeMScale != 1.0 {
			for d := 0; d < cfg.RoPEDim; d++ {
				st.idxDead[a.l][d] *= e.ropeMScale
			}
		}
	}
	firstB := len(st.idxPooled[a.l]) / kd
	totalB := (a.basePos + a.T) / cfg.CompressRatio
	newB := totalB - firstB
	if newB > 0 {
		needLen := totalB * kd
		if cap(st.idxPooled[a.l]) < needLen {
			grown := make([]float32, needLen, max(cap(st.idxPooled[a.l])*2, needLen))
			copy(grown, st.idxPooled[a.l])
			st.idxPooled[a.l] = grown
		} else {
			st.idxPooled[a.l] = st.idxPooled[a.l][:needLen]
		}
		e.poolQSAIndexerBlocks(st, a, firstB, newB)
		if e.optInFast {
			st.syncIdxPooledS8(a.l, kd)
		}
	}
	st.idxKRaw[a.l].PrunePooled(a.basePos+a.T, cfg.CompressRatio, true)
	if a.normIdxQ {
		e.normQSAIndexerQueries(st, a)
	}
}

func (e *Engine) sealStageCapPages(ws *prefill.Workspace, cap1 int, qFullStride, pb8 uint64, chunkT int) int {
	s2Bytes := uint64(0)
	qEnd := align64(uint64(chunkT) * qFullStride)
	if ws.Buf12K.Size > qEnd+256 {
		s2Bytes = ws.Buf12K.Size - qEnd
	}
	if ws.Buf6K != nil {
		selOff := align64(uint64(chunkT)*uint64(e.Cfg.NHead*e.Cfg.HeadDim)) + align64(uint64(chunkT)*uint64(e.Cfg.NHead)*4)
		selNeed := align64(uint64(chunkT)*prefill.QSASelStride*4) + align64(uint64(chunkT)*4)
		if ws.Buf6K.Size > selOff+selNeed+256 {
			s2Bytes = max(s2Bytes, ws.Buf6K.Size-(selOff+selNeed))
		}
	}
	if ws.QSAScores != nil && ws.QSAScores.Size > s2Bytes {
		s2Bytes = ws.QSAScores.Size
	}
	if s2Bytes <= 256 {
		return cap1
	}
	return cap1 + int((s2Bytes-256)/pb8)
}

func splitSingleSealSpan(sp prefill.ChunkSpan, maxSub int) []prefill.ChunkSpan {
	spLen := sp.End - sp.Start
	nSub := (spLen + maxSub - 1) / maxSub
	out := make([]prefill.ChunkSpan, 0, nSub)
	base := sp.Start
	for k := range nSub {
		rem := sp.End - base
		sub := (rem + (nSub - k) - 1) / (nSub - k)
		if k < nSub-1 {
			sub = (sub + 3) &^ 3
		}
		sub = min(sub, rem)
		out = append(out, prefill.ChunkSpan{Start: base, End: base + sub})
		base += sub
	}
	return out
}

func (e *Engine) resplitSealKVSpans(st *SessionState, ws *prefill.Workspace, spans []prefill.ChunkSpan) []prefill.ChunkSpan {
	if !e.kvQuant.IsSealKV() || !e.optInFast || !e.sealUseINT8Rot() || ws.Buf10K == nil || ws.Buf12K == nil {
		return spans
	}
	lay8 := KVQuantINT8.pageLayout()
	pb8 := lay8.kBytes + lay8.vBytes + lay8.kScBytes + lay8.vScBytes
	cap1 := int((ws.Buf10K.Size - 256) / pb8)
	qFullStride := uint64(e.Cfg.NHead*2*e.Cfg.HeadDim) * 4
	needResplit := false
	for _, sp := range spans {
		if (st.Pos+sp.End+3)/4 > e.sealStageCapPages(ws, cap1, qFullStride, pb8, sp.End-sp.Start) {
			needResplit = true
			break
		}
	}
	if !needResplit {
		return spans
	}
	var splitSpans []prefill.ChunkSpan
	for _, sp := range spans {
		spLen := sp.End - sp.Start
		endPages := (st.Pos + sp.End + 3) / 4
		if endPages <= e.sealStageCapPages(ws, cap1, qFullStride, pb8, spLen) || spLen <= 2048 || endPages > e.sealStageCapPages(ws, cap1, qFullStride, pb8, 2048) {
			splitSpans = append(splitSpans, sp)
			continue
		}
		maxSub := spLen
		for maxSub > 2048 && endPages > e.sealStageCapPages(ws, cap1, qFullStride, pb8, maxSub) {
			maxSub -= 256
		}
		splitSpans = append(splitSpans, splitSingleSealSpan(sp, max(maxSub, 2048))...)
	}
	return splitSpans
}
