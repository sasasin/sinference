package engine

import (
	"sync"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type mtpPrefillBodyArgs struct {
	subN             int
	rOff             int
	startPos         int
	useGPUIQ4XS      bool
	hidAlreadyNormed bool
}

func (e *Engine) stageMTPPrefillEmbRange(ws *prefill.Workspace, subToks []int32, useGPUIQ4XS bool, embRB uint64) error {
	if useGPUIQ4XS {
		rb := int(embRB)
		for t, tok := range subToks {
			embOff := uint64(tok) * embRB
			copy(ws.HHostRBytes[t*rb:(t+1)*rb], e.tokenEmbdData[embOff:embOff+embRB])
		}
		return nil
	}
	cfg := &e.Cfg
	m := e.mtp
	var emb [2560]float32
	for t, tok := range subToks {
		embOff := uint64(tok) * embRB
		if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
			return err
		}
		rmsNormCPU(ws.HHostR[t*cfg.D:(t+1)*cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
	}
	return nil
}

func (e *Engine) stageMTPPrefillEmbeddings(ws *prefill.Workspace, subToks []int32, useGPUIQ4XS bool, embRB uint64) error {
	subN := len(subToks)
	nW := min(subN, 16)
	var wg sync.WaitGroup
	var firstErr error
	var errMu sync.Mutex
	chunk := (subN + nW - 1) / nW
	for w := 0; w < nW; w++ {
		s := w * chunk
		if s >= subN {
			break
		}
		en := min(s+chunk, subN)
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			subWS := *ws
			if !useGPUIQ4XS {
				subWS.HHostR = ws.HHostR[start*e.Cfg.D : end*e.Cfg.D]
			} else {
				rb := int(embRB)
				subWS.HHostRBytes = ws.HHostRBytes[start*rb : end*rb]
			}
			if err := e.stageMTPPrefillEmbRange(&subWS, subToks[start:end], useGPUIQ4XS, embRB); err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				errMu.Unlock()
			}
		}(s, en)
	}
	wg.Wait()
	return firstErr
}

// populateMTPKVPrefill populates MTP's 1-layer QSA KV cache and Block Indexer for N tokens
// (nextTokens[0..N-1] paired with Layer-47 R_48[0..N-1] already resident in ws.RFull) using
// 198-TFLOPS FP16 CoopMatrix GEMMs directly in VRAM (~30-45 ms for 32K tokens vs ~2,060 ms!).
func (e *Engine) populateMTPKVPrefill(ps *prefillState, nextTokens []int32, startPos int) error {
	m := e.mtp
	if m == nil || len(nextTokens) == 0 {
		return nil
	}
	ws := ps.ws
	cfg := &e.Cfg
	N := len(nextTokens)
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	useGPUIQ4XS := e.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && cfg.D%256 == 0 && m.preFcNormEmbGPU != 0 && ps.pMTPEmbNormF16 != nil
	maxSub := 8192
	if useGPUIQ4XS && ws.MaxTokens() > maxSub {
		maxSub = ws.MaxTokens()
	}
	for off := 0; off < N; off += maxSub {
		subN := min(N-off, maxSub)
		if err := e.stageMTPPrefillEmbeddings(ws, nextTokens[off:off+subN], useGPUIQ4XS, embRB); err != nil {
			return err
		}
		e.hsaCtx.BeginCmd(e.cbA)
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbA, "Prefill/MTPKV", -1)
		}
		e.recordMTPKVPrefillBody(e.cbA, ps, mtpPrefillBodyArgs{subN: subN, rOff: off, startPos: startPos + off, useGPUIQ4XS: useGPUIQ4XS})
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
		if m.idxQKProj.bda != 0 {
			m.recordIdxKFlat(startPos+off, ws.HHostIdxK[:subN*cfg.IdxKeyDim], subN)
		}
		m.kvPos = startPos + off + subN
	}
	return nil
}

func (e *Engine) recordMTPPrefillFCS8(cb *hsa.PM4Recorder, ps *prefillState, subN int) {
	m := e.mtp
	ws := ps.ws
	cfg := &e.Cfg
	hidRows := subN * cfg.HC
	embS8BDA := ws.Buf12K.Addr
	embScBDA := embS8BDA + align64(uint64(subN)*uint64(cfg.D))
	hidS8BDA := embScBDA + align64(uint64(subN)*4)
	hidScBDA := hidS8BDA + align64(uint64(hidRows)*uint64(cfg.D))

	wEmbS8BDA := ws.WFP16.Addr
	wEmbScBDA := wEmbS8BDA + align64(uint64(m.fcEmb.rows)*uint64(m.fcEmb.cols))
	wHidS8BDA := wEmbScBDA + align64(uint64(m.fcEmb.rows)*4)
	wHidScBDA := wHidS8BDA + align64(uint64(m.fcHid.rows)*uint64(m.fcHid.cols))

	qRow := func(srcBDA, dstBDA, scBDA uint64, rows, cols int) {
		pc := isa.QuantPushConst{SrcAddr: srcBDA, DstAddr: dstBDA, ScaleAddr: scBDA, Rows: uint32(rows), Cols: uint32(cols)}
		gx, gy := uint32(rows), uint32(1)
		if rows > 32768 {
			gx, gy = 32768, uint32((rows+32767)/32768)
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pQuantRowF16S8, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(gx, gy, 1))
	}
	qRow(ws.XFP16.Addr, embS8BDA, embScBDA, subN, cfg.D)
	qRow(ws.Buf10K.Addr, hidS8BDA, hidScBDA, hidRows, cfg.D)
	pDq := ps.pDequantBF16S8
	if m.fcEmb.typ == gguf.TypeQ8_0 {
		pDq = ps.pDequantQ8S8Row
	}
	pcWE := isa.QuantPushConst{SrcAddr: m.fcEmb.bda, DstAddr: wEmbS8BDA, ScaleAddr: wEmbScBDA, Rows: m.fcEmb.rows, Cols: m.fcEmb.cols}
	_ = e.hsaCtx.RecordDispatch(cb, pDq, unsafe.Pointer(&pcWE), uint64(uint32(unsafe.Sizeof(pcWE))), hsa.D3(m.fcEmb.rows, 1, 1))
	pcWH := isa.QuantPushConst{SrcAddr: m.fcHid.bda, DstAddr: wHidS8BDA, ScaleAddr: wHidScBDA, Rows: m.fcHid.rows, Cols: m.fcHid.cols}
	_ = e.hsaCtx.RecordDispatch(cb, pDq, unsafe.Pointer(&pcWH), uint64(uint32(unsafe.Sizeof(pcWH))), hsa.D3(m.fcHid.rows, 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	pcGE := isa.PrefillGemmPushConst{
		XAddr: embS8BDA, WAddr: wEmbS8BDA, XScaleAddr: embScBDA, WScaleAddr: wEmbScBDA, YAddr: ws.X.Addr,
		M: uint32(subN), N: m.fcEmb.rows, K: m.fcEmb.cols, Scale: 1.0,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmS8Row, unsafe.Pointer(&pcGE), uint64(uint32(unsafe.Sizeof(pcGE))), hsa.D3((m.fcEmb.rows+127)/128, uint32((subN+127)/128), 1))
	pcGH := isa.PrefillGemmPushConst{
		XAddr: hidS8BDA, WAddr: wHidS8BDA, XScaleAddr: hidScBDA, WScaleAddr: wHidScBDA, YAddr: ws.RFull.Addr,
		M: uint32(hidRows), N: m.fcHid.rows, K: m.fcHid.cols, Scale: 1.0,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmS8Row, unsafe.Pointer(&pcGH), uint64(uint32(unsafe.Sizeof(pcGH))), hsa.D3((m.fcHid.rows+127)/128, uint32((hidRows+127)/128), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) recordMTPPrefillIdxK(cb *hsa.PM4Recorder, ps *prefillState, idxKBDA uint64, subN int) {
	m := e.mtp
	if m.idxQKProj.bda == 0 {
		return
	}
	ws := ps.ws
	cfg := &e.Cfg
	gt := m.idxQKProj
	e.cmdPrefillDequantToF16(cb, ps, gt, ws.WFP16.Addr)
	e.hsaCtx.RecordBarrierCompute(cb)
	wIdxKBDA := ws.WFP16.Addr + uint64(cfg.IdxHeads*cfg.IdxKeyDim)*uint64(gt.cols)*2
	pcG := isa.PrefillGemmF16XPushConst{
		XAddr: ws.X.Addr, WAddr: wIdxKBDA, YAddr: idxKBDA,
		M: uint32(subN), N: uint32(cfg.IdxKeyDim), K: gt.cols, GScale: 1.0, Flags: 0,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F16XFast, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), hsa.D3((uint32(cfg.IdxKeyDim)+127)/128, uint32((subN+127)/128), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdCopyBytes(cb, idxKBDA, ws.HostIdxK.Addr, uint64(subN*cfg.IdxKeyDim*4))
}

// recordMTPKVPrefillBody records the GPU-batched MTP KV + Block Indexer projection into cb.
// When hidAlreadyNormed is true, ws.Buf10K already contains preFcNormHidGPU(R_48[0..subN-1]) in FP16
// (fused into Layer 47's final pHCWriteNormQ16 flush!).
func (e *Engine) recordMTPKVPrefillBody(cb *hsa.PM4Recorder, ps *prefillState, a mtpPrefillBodyArgs) {
	m := e.mtp
	ws := ps.ws
	cfg := &e.Cfg
	if a.useGPUIQ4XS {
		pcME := isa.PrefillMTPEmbNormPushConst{
			RawAddr: ws.HostR.Addr, LutAddr: e.lutIQ4BDA, NormWAddr: m.preFcNormEmbGPU,
			OutF16Addr: ws.XFP16.Addr, T: uint32(a.subN), D: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pMTPEmbNormF16, unsafe.Pointer(&pcME), uint64(uint32(unsafe.Sizeof(pcME))), hsa.D3(uint32(a.subN), 1, 1))
	} else {
		totalEmbV4 := uint32((a.subN * cfg.D) / 4)
		pcConvEmb := isa.QuantPushConst{SrcAddr: ws.HostR.Addr, DstAddr: ws.XFP16.Addr, Rows: uint32(a.subN), Cols: uint32(cfg.D)}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pConvF16, unsafe.Pointer(&pcConvEmb), uint64(uint32(unsafe.Sizeof(pcConvEmb))), hsa.D3((totalEmbV4+127)/128, 1, 1))
	}
	if !a.hidAlreadyNormed {
		rSrcBDA := ws.RFull.Addr + uint64(a.rOff)*uint64(cfg.HCD)*4
		pcNormH := isa.PrefillHCWriteNormPushConst{
			RFullAddr: rSrcBDA, PrevOutAddr: ws.PrevOut.Addr, PrevInjAddr: ws.PrevInj.Addr,
			NormWAddr: m.preFcNormHidGPU, XNOutAddr: ws.Buf10K.Addr, T: uint32(a.subN), Flags: 2 | 64,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pHCWriteNormQ16, unsafe.Pointer(&pcNormH), uint64(uint32(unsafe.Sizeof(pcNormH))), hsa.D3(uint32(a.subN), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)

	useFCS8 := e.optInFast && a.subN >= 256 &&
		((m.fcEmb.typ == gguf.TypeQ8_0 && m.fcHid.typ == gguf.TypeQ8_0 && ps.pDequantQ8S8Row != nil) ||
			(m.fcEmb.typ == gguf.TypeBF16 && m.fcHid.typ == gguf.TypeBF16 && ps.pDequantBF16S8 != nil)) &&
		ps.pGemmS8Row != nil && ps.pQuantRowF16S8 != nil
	if useFCS8 {
		e.recordMTPPrefillFCS8(cb, ps, a.subN)
	} else {
		e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: m.fcEmb, xBDA: ws.XFP16.Addr, yBDA: ws.X.Addr, T: a.subN})
		e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: m.fcHid, xBDA: ws.Buf10K.Addr, yBDA: ws.RFull.Addr, T: a.subN * cfg.HC})
	}
	pcFuse := isa.ElemPushConst{AAddr: ws.X.Addr, BAddr: ws.RFull.Addr, CAddr: ws.RFull.Addr, Count: uint32(cfg.D)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint64(uint32(unsafe.Sizeof(pcFuse))), hsa.D3(uint32((cfg.HCD+127)/128), uint32(a.subN), 1))
	e.hsaCtx.RecordBarrierCompute(cb)

	e.cmdPrefillHCRead(cb, ps, prefillHCReadArgs{T: a.subN, normBDA: m.hcAttnNorm, down: m.hcAttnDown, up: m.hcAttnUp, espLayer: -1})
	kvBytes := align64(uint64(a.subN) * uint64(cfg.NHeadKV*cfg.HeadDim) * 4)
	kBDA := ws.Buf6K.Addr
	vBDA := kBDA + kvBytes
	idxKBDA := vBDA + kvBytes
	e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: m.attnK, xBDA: ws.X.Addr, yBDA: kBDA, T: a.subN})
	e.cmdPrefillDenseFP16F16X(cb, ps, prefillDenseArgs{gt: m.attnV, xBDA: ws.X.Addr, yBDA: vBDA, T: a.subN})
	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr: ws.Buf12K.Addr, KInAddr: kBDA, VInAddr: vBDA,
		QNormWAddr: m.attnQNorm, KNormWAddr: m.attnKNorm,
		KCacheAddr: m.kCache.Addr, VCacheAddr: m.vCache.Addr,
		KScaleAddr: m.kScale.Addr, VScaleAddr: m.vScale.Addr,
		BasePos: uint32(a.startPos), ResidentCells: uint32(m.resCells),
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale, KVFlags: 2,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pPrefillQSANorm, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(1, uint32(a.subN), 1))
	e.recordMTPPrefillIdxK(cb, ps, idxKBDA, a.subN)
}
