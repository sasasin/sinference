package engine

import (
	"fmt"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/plecache"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type pleCompactRes struct {
	staged *plecache.CompactPLESetResult
	err    error
}

func (r *pleCompactRes) release() {
	if r != nil && r.staged != nil {
		r.staged.Release()
		r.staged = nil
	}
}

func (e *Engine) shouldAllowPLEHeadStart(pleToks []int32, baseOff, totalTokens, predMax int) bool {
	hasPLE := e.Cfg.PLELayer < e.Cfg.BlockCount && e.layers[e.Cfg.PLELayer].hasPLE && e.pleReader != nil
	if !hasPLE || e.pleType != gguf.TypeBF16 || totalTokens <= predMax {
		return false
	}
	if e.pf != nil && e.pf.ws != nil && e.pf.ws.MaxTokens() >= totalTokens {
		return false
	}
	if sc := e.pleReader.SlabCache(); sc != nil {
		probeLen := min(totalTokens, predMax)
		if probeLen > 0 && baseOff+probeLen <= len(pleToks) {
			step := max(probeLen/512, 1)
			var k2Buf, k3Buf [512]uint64
			n := 0
			for i := 0; i < probeLen && n < len(k2Buf); i += step {
				k2Buf[n], k3Buf[n] = e.pleHashKeys(pleToks, baseOff+i)
				n++
			}
			if n > 0 && sc.EstimateHitRate(k2Buf[:n], k3Buf[:n]) >= 0.70 {
				return false
			}
		}
	}
	return true
}

func (e *Engine) startPLECompactRead(pleToks []int32, baseOff, T int) chan pleCompactRes {
	ch := make(chan pleCompactRes, 1)
	go func() {
		keys2 := make([]uint64, T)
		keys3 := make([]uint64, T)
		for t := range T {
			keys2[t], keys3[t] = e.pleHashKeys(pleToks, baseOff+t)
		}
		staged, err := e.pleReader.ReadSetsCompactStaged(keys2, keys3, e.Cfg.PLEHeadSizes, e.Cfg.PLEHeadOffsets)
		ch <- pleCompactRes{staged: staged, err: err}
	}()
	return ch
}

func planPrefillSpans(totalTokens, maxChunk int, allowHeadStart bool) []prefill.ChunkSpan {
	if !allowHeadStart || totalTokens < 6144 || maxChunk < 4096 {
		return prefill.PlanChunks(totalTokens, maxChunk)
	}
	var head0 int
	switch {
	case totalTokens < 12288:
		head0 = 2048
	case totalTokens < 24576:
		head0 = 6144
	default:
		head0 = 4096
		if maxChunk >= 8192 {
			head0 = 8192
		}
	}
	if head0 >= totalTokens || totalTokens-head0 < 2048 {
		return prefill.PlanChunks(totalTokens, maxChunk)
	}
	out := make([]prefill.ChunkSpan, 0, 1+(totalTokens-head0+maxChunk-1)/maxChunk)
	out = append(out, prefill.ChunkSpan{Start: 0, End: head0})
	for _, sp := range prefill.PlanChunks(totalTokens-head0, maxChunk) {
		out = append(out, prefill.ChunkSpan{Start: head0 + sp.Start, End: head0 + sp.End})
	}
	return out
}

func (r *prefillChunkRun) stageLayerPLE() (uint64, error) {
	e := r.e
	ws := r.ps.ws
	var tPLECPU time.Time
	if e.GPUProf != nil || r.prof != nil {
		tPLECPU = time.Now()
	}
	res := <-r.pleCh
	r.pleCh = nil
	if res.err != nil {
		res.release()
		return 0, fmt.Errorf("PLE compact read: %w", res.err)
	}
	pleRawBytes := align64(uint64(len(res.staged.UniqRaw)))
	parallelCopyBytes(ws.HHostRBytes[:len(res.staged.UniqRaw)], res.staged.UniqRaw)
	mapDst := unsafe.Slice((*uint32)(unsafe.Pointer(&ws.HHostRBytes[pleRawBytes])), len(res.staged.SetMap))
	copy(mapDst, res.staged.SetMap)
	res.release()
	if r.onPLEConsumed != nil {
		r.onPLEConsumed()
		r.onPLEConsumed = nil
	}
	if e.GPUProf != nil || r.prof != nil {
		dtUS := float64(time.Since(tPLECPU).Microseconds())
		if e.GPUProf != nil {
			e.GPUProf.RecordCPU("Prefill/PLE", "IORingWait+Stage", dtUS)
		}
		if r.prof != nil {
			r.prof.PLEMS += dtUS / 1000.0
		}
	}
	return pleRawBytes, nil
}

func (r *prefillChunkRun) recordLayerPLE(cb *hsa.PM4Recorder, gl *gpuLayer, pleRawBytes uint64) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	T := r.T
	pcFlush := isa.PrefillHCWriteNormPushConst{
		RFullAddr: ws.RFull.Addr, PrevOutAddr: ws.PrevOut.Addr, PrevInjAddr: ws.PrevInj.Addr,
		T: uint32(T), Flags: 1,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pHCWriteNormQ16, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), hsa.D3(uint32(T), 1, 1))
	pcDec := isa.PLEDecodePushConst{
		UniqRawAddr: ws.HostR.Addr, MapIdxAddr: ws.HostR.Addr + pleRawBytes,
		LutAddr: e.lutIQ4BDA, OutAddr: ws.X.Addr, T: uint32(T), Flags: 1,
	}
	plePipe := ps.pPLEDecodeBF16
	switch e.pleType {
	case gguf.TypeIQ4_NL:
		plePipe = ps.pPLEDecodeIQ4NL
	case gguf.TypeQ8_0:
		plePipe = ps.pPLEDecodeQ8_0
	}
	_ = e.hsaCtx.RecordDispatch(cb, plePipe, unsafe.Pointer(&pcDec), uint64(uint32(unsafe.Sizeof(pcDec))), hsa.D3(uint32(T), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	if gl.pleKey.typ == gguf.TypeBF16 && gl.pleValue.typ == gguf.TypeBF16 {
		totalV4 := uint32(T * cfg.D / 4)
		pcC := isa.QuantPushConst{SrcAddr: ws.X.Addr, DstAddr: ws.XFP16.Addr, Rows: uint32(T), Cols: uint32(cfg.D)}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pConvF16, unsafe.Pointer(&pcC), uint64(uint32(unsafe.Sizeof(pcC))), hsa.D3((totalV4+127)/128, 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: gl.pleKey, xBDA: ws.XFP16.Addr, yBDA: ws.Buf12K.Addr, T: T})
		e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: gl.pleValue, xBDA: ws.XFP16.Addr, yBDA: ws.PrevOut.Addr, T: T})
	} else {
		pleXS8BDA := ws.XFP16.Addr
		pleXScBDA := pleXS8BDA + align64(uint64(T)*uint64(cfg.D))
		e.cmdQuantBlk256S8(cb, ps, prefillQuantArgs{srcBDA: ws.X.Addr, dstS8BDA: pleXS8BDA, dstScBDA: pleXScBDA, rows: T, cols: cfg.D})
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdPrefillDenseS8(cb, ps, prefillDenseArgs{gt: gl.pleKey, xBDA: ws.X.Addr, xS8BDA: pleXS8BDA, xScBDA: pleXScBDA, yBDA: ws.Buf12K.Addr, T: T, kBlock: 256})
		e.cmdPrefillDenseS8(cb, ps, prefillDenseArgs{gt: gl.pleValue, xBDA: ws.X.Addr, xS8BDA: pleXS8BDA, xScBDA: pleXScBDA, yBDA: ws.PrevOut.Addr, T: T, kBlock: 256})
	}
	pcPLE := isa.PLEBatchPushConst{
		RAddr: ws.RFull.Addr, KeyAddr: ws.Buf12K.Addr, ValAddr: ws.PrevOut.Addr,
		NormKeyAddr: gl.pleNormKeyGPU, NormQAddr: gl.pleNormQueryGPU, NormConvAddr: gl.pleNormConvGPU,
		ConvWAddr: gl.pleConv1DGPU, HistAddr: r.st.pleConvHistBuf.Addr, PendingAddr: ws.Buf10K.Addr,
		BatchT: uint32(T),
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pPLEPrep, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(4, uint32(T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, ps.pPLEConvAdd, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(uint32(cfg.HCD/128), uint32(T), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	_ = e.hsaCtx.RecordDispatch(cb, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (r *prefillChunkRun) recordPrefillGDNChunkScan(gl *gpuLayer, l int) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	T := r.T
	qkvInF16 := e.optInFast && (gl.attnQKV.typ == gguf.TypeQ8_0 || gl.attnQKV.typ == gguf.TypeQ6_K)
	var convPad uint32
	chkPad := uint32(1)
	pPrep, pState, pOut := ps.pGDNChunkPrep, ps.pGDNChunkState, ps.pGDNChunkOut
	if qkvInF16 {
		convPad, chkPad = 3, 3
		pPrep, pState, pOut = ps.pGDNChunkPrepF16, ps.pGDNChunkStateF16, ps.pGDNChunkOutF16
	}
	fuseConvV := convPad == 3 && ps.pGDNConvF16 != nil && pPrep == ps.pGDNChunkPrepF16
	pcConv := isa.PrefillGDNConvPushConst{
		QKVInAddr: ws.Buf12K.Addr, QKVOutAddr: ws.Buf10K.Addr,
		HistAddr: r.st.gdnHistBufs[l].Addr, WeightAddr: gl.ssmConv1D, T: uint32(T), Pad: convPad,
	}
	switch {
	case fuseConvV:
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvF16, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(32, uint32((T+63)/64), 1))
	case convPad == 3 && ps.pGDNConvF16 != nil:
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvF16, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), uint32((T+63)/64), 1))
	default:
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConv, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), uint32((T+15)/16), 1))
	}
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	if !fuseConvV {
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvHist, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
	nChunks := (T + 63) / 64
	sHistBytes := align64(uint64(nChunks) * 48 * 128 * 128 * 2)
	wuBytes := align64(uint64(nChunks) * 48 * 64 * 128 * 2)
	sHistBDA := ws.Buf12K.Addr
	wChunkBDA := sHistBDA + sHistBytes
	uChunkBDA := wChunkBDA + wuBytes
	pcChk := isa.GDNChunkPushConst{
		QKVAddr: ws.Buf10K.Addr, AlphaAddr: ws.Alpha.Addr, BetaAddr: ws.Beta.Addr,
		DtBiasAddr: gl.ssmDtBias, SSMAAddr: gl.ssmA, WAddr: wChunkBDA, UAddr: uChunkBDA,
		StateAddr: r.st.gdnStateBufs[l].Addr, StateHistAddr: sHistBDA,
		ZOutAddr: ws.Buf6K.Addr, NormWAddr: gl.ssmNorm,
		T: uint32(T), NChunks: uint32(nChunks), Pad0: chkPad,
	}
	if fuseConvV {
		pcChkPrep := pcChk
		pcChkPrep.Pad0 = chkPad | 4
		pcChkPrep.StateAddr, pcChkPrep.StateHistAddr, pcChkPrep.ZOutAddr = ws.Buf12K.Addr, r.st.gdnHistBufs[l].Addr, gl.ssmConv1D
		_ = e.hsaCtx.RecordDispatch(e.cbA, pPrep, unsafe.Pointer(&pcChkPrep), uint64(uint32(unsafe.Sizeof(pcChkPrep))), hsa.D3(uint32(cfg.SSMTimeRank), uint32(nChunks), 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvHist, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	} else {
		_ = e.hsaCtx.RecordDispatch(e.cbA, pPrep, unsafe.Pointer(&pcChk), uint64(uint32(unsafe.Sizeof(pcChk))), hsa.D3(uint32(cfg.SSMTimeRank), uint32(nChunks), 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	}
	gx, gy := uint32(cfg.SSMTimeRank), uint32(4)
	if pState == ps.pGDNChunkStateF16 {
		gx, gy = 4, uint32(cfg.SSMTimeRank)
	}
	_ = e.hsaCtx.RecordDispatch(e.cbA, pState, unsafe.Pointer(&pcChk), uint64(uint32(unsafe.Sizeof(pcChk))), hsa.D3(gx, gy, 1))
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	useFusedGDNS8 := e.optInFast && chkPad == 3 && (gl.ssmOut.typ == gguf.TypeQ8_0 || gl.ssmOut.typ == gguf.TypeQ6_K)
	outS8BDA := wChunkBDA
	outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.ssmOut.cols))
	if useFusedGDNS8 {
		pcChkS8 := pcChk
		pcChkS8.WAddr, pcChkS8.BetaAddr = outS8BDA, outScBDA
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNChunkOutS8, unsafe.Pointer(&pcChkS8), uint64(uint32(unsafe.Sizeof(pcChkS8))), hsa.D3(uint32(cfg.SSMTimeRank/2), uint32(nChunks), 1))
	} else {
		_ = e.hsaCtx.RecordDispatch(e.cbA, pOut, unsafe.Pointer(&pcChk), uint64(uint32(unsafe.Sizeof(pcChk))), hsa.D3(uint32(cfg.SSMTimeRank), uint32(nChunks), 1))
	}
	e.hsaCtx.RecordBarrierCompute(e.cbA)
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/GDN_SSMOut", l)
	}
	switch {
	case useFusedGDNS8:
		e.cmdPrefillDenseS8(e.cbA, ps, prefillDenseArgs{gt: gl.ssmOut, xS8BDA: outS8BDA, xScBDA: outScBDA, yBDA: ws.PrevOut.Addr, T: T, kBlock: 256})
	case e.optInFast && (gl.ssmOut.typ == gguf.TypeQ8_0 || gl.ssmOut.typ == gguf.TypeQ6_K):
		qS8BDA := ws.Buf10K.Addr
		qScBDA := qS8BDA + align64(uint64(T)*uint64(gl.ssmOut.cols))
		e.cmdQuantBlk256F16ToS8(e.cbA, ps, prefillQuantArgs{srcBDA: wChunkBDA, dstS8BDA: qS8BDA, dstScBDA: qScBDA, rows: T, cols: int(gl.ssmOut.cols)})
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		e.cmdPrefillDenseS8(e.cbA, ps, prefillDenseArgs{gt: gl.ssmOut, xS8BDA: qS8BDA, xScBDA: qScBDA, yBDA: ws.PrevOut.Addr, T: T, kBlock: 256})
	default:
		e.cmdPrefillDenseFP16F16X(e.cbA, ps, prefillDenseArgs{gt: gl.ssmOut, xBDA: wChunkBDA, yBDA: ws.PrevOut.Addr, T: T})
	}
}

func (r *prefillChunkRun) runPrefillGDNLayer(l int, gl *gpuLayer, pleRawBytes uint64, hc prefillHCReadArgs) (chan preStreamRes, uint64, error) {
	e := r.e
	ps := r.ps
	ws := ps.ws
	cfg := &e.Cfg
	T := r.T
	if r.prof != nil {
		r.t0 = time.Now()
	}
	e.hsaCtx.BeginCmd(e.cbA)
	if gl.hasPLE {
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbA, "Prefill/PLE", l)
		}
		r.recordLayerPLE(e.cbA, gl, pleRawBytes)
		if e.GPUProf != nil {
			e.GPUProf.SetScope("Prefill/GDN_HC", l)
		}
	} else if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Prefill/GDN_HC", l)
	}
	e.cmdPrefillHCRead(e.cbA, ps, hc)
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/GDN_Proj", l)
	}
	x256S8BDA := ws.XFP16.Addr
	x256ScBDA := x256S8BDA + align64(uint64(T)*uint64(cfg.D))
	if gl.ssmAlpha.typ == gguf.TypeBF16 && gl.ssmBeta.typ == gguf.TypeBF16 && gl.ssmAlpha.rows == 48 && gl.ssmBeta.rows == 48 {
		e.cmdDequantBF16F16Safe(e.cbA, ps, gl.ssmAlpha.bda, ws.WFP16.Addr, 48, int(gl.ssmAlpha.cols))
		e.cmdDequantBF16F16Safe(e.cbA, ps, gl.ssmBeta.bda, ws.WFP16.Addr+uint64(48)*uint64(gl.ssmAlpha.cols)*2, 48, int(gl.ssmBeta.cols))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
		pcAB := isa.PrefillGemmF16XPushConst{
			XAddr: ws.X.Addr, WAddr: ws.WFP16.Addr, YAddr: ws.Alpha.Addr, Y2Addr: ws.Beta.Addr,
			M: uint32(T), N: 96, K: gl.ssmAlpha.cols, GScale: 1.0, Flags: 32,
		}
		_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGemmFP16F16XFast, unsafe.Pointer(&pcAB), uint64(uint32(unsafe.Sizeof(pcAB))), hsa.D3(1, uint32((T+127)/128), 1))
		e.hsaCtx.RecordBarrierCompute(e.cbA)
	} else {
		e.cmdPrefillDenseFP16F16X(e.cbA, ps, prefillDenseArgs{gt: gl.ssmAlpha, xBDA: ws.X.Addr, yBDA: ws.Alpha.Addr, T: T})
		e.cmdPrefillDenseFP16F16X(e.cbA, ps, prefillDenseArgs{gt: gl.ssmBeta, xBDA: ws.X.Addr, yBDA: ws.Beta.Addr, T: T})
	}
	var qkvOutFlags uint32
	if e.optInFast && (gl.attnQKV.typ == gguf.TypeQ8_0 || gl.attnQKV.typ == gguf.TypeQ6_K) {
		qkvOutFlags = 4
	}
	e.cmdPrefillDenseS8(e.cbA, ps, prefillDenseArgs{gt: gl.attnQKV, xBDA: ws.X.Addr, xS8BDA: x256S8BDA, xScBDA: x256ScBDA, yBDA: ws.Buf12K.Addr, T: T, flags: qkvOutFlags, kBlock: 256})
	e.cmdPrefillDenseS8(e.cbA, ps, prefillDenseArgs{gt: gl.attnGate, xBDA: ws.X.Addr, xS8BDA: x256S8BDA, xScBDA: x256ScBDA, yBDA: ws.Buf6K.Addr, T: T, kBlock: 256})
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/GDN_Scan", l)
	}
	r.recordPrefillGDNChunkScan(gl, l)
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/FFNPrep", l)
	}
	e.recordPrefillFFNPrepRouter(e.cbA, ps, gl, T, hc.useQ16Out, false)
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
		return nil, 0, err
	}
	shCB := ps.cbShExp[l&1]
	e.hsaCtx.BeginCmd(shCB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(shCB, "Prefill/FFNPrep", l)
	}
	e.recordPrefillFFNPrepShExp(shCB, ps, gl, T, false)
	if e.GPUProf != nil {
		e.GPUProf.EndCB(shCB)
	}
	if err := e.hsaCtx.EndCmd(shCB); err != nil {
		return nil, 0, err
	}
	preCh, shExpSig, err := r.submitWaitCBAWithPre(l, shCB, nil)
	if err != nil {
		return nil, 0, err
	}
	if r.prof != nil {
		r.prof.GDNMS += float64(time.Since(r.t0).Microseconds()) / 1000.0
	}
	return preCh, shExpSig, nil
}
