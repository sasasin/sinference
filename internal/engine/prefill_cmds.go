package engine

import (
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
)

type prefillQuantArgs struct {
	srcBDA   uint64
	dstS8BDA uint64
	dstScBDA uint64
	rows     int
	cols     int
}

type prefillDenseArgs struct {
	gt     gpuTensor
	xBDA   uint64
	yBDA   uint64
	y2BDA  uint64
	T      int
	flags  uint32
	xS8BDA uint64
	xScBDA uint64
	kBlock uint32
}

type prefillHCReadArgs struct {
	T               int
	normBDA         uint64
	down            gpuTensor
	up              gpuTensor
	inj             gpuTensor
	hasPrev         bool
	useQ16In        bool
	useQ16Out       bool
	prevIsQ16       bool
	prevIsF16       bool
	skipHCWriteNorm bool
	espLayer        int
	espOn           bool
	s8Block         uint32
}

type moeFusedHCParams struct {
	normBDA   uint64
	espAddr   uint64
	espSc     float32
	espAdd    bool
	useQ16In  bool
	useQ16Out bool
}

func (e *Engine) cmdQuantBlk256S8(cb *hsa.PM4Recorder, ps *prefillState, a prefillQuantArgs) {
	pc := isa.QuantPushConst{
		SrcAddr: a.srcBDA, DstAddr: a.dstS8BDA, ScaleAddr: a.dstScBDA,
		Rows: uint32(a.rows), Cols: uint32(a.cols),
	}
	gy := uint32(a.rows)
	gz := uint32(1)
	if gy > 32768 {
		gy = 32768
		gz = uint32((a.rows + 32767) / 32768)
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pQuantBlk256S8, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32(a.cols/256), gy, gz))
}

func (e *Engine) cmdQuantBlk256F16ToS8(cb *hsa.PM4Recorder, ps *prefillState, a prefillQuantArgs) {
	pc := isa.QuantPushConst{
		SrcAddr: a.srcBDA, DstAddr: a.dstS8BDA, ScaleAddr: a.dstScBDA,
		Rows: uint32(a.rows), Cols: uint32(a.cols),
	}
	gy := uint32(a.rows)
	gz := uint32(1)
	if gy > 32768 {
		gy = 32768
		gz = uint32((a.rows + 32767) / 32768)
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pQuantBlk256F16S8, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32(a.cols/256), gy, gz))
}

func (e *Engine) cmdDequantBF16F16Safe(cb *hsa.PM4Recorder, ps *prefillState, srcBF16BDA, dstF16BDA uint64, rows, cols int) {
	total := rows * cols
	const maxElems = 8 << 20
	for off := 0; off < total; off += maxElems {
		n := min(total-off, maxElems)
		pc := isa.QuantPushConst{
			SrcAddr: srcBF16BDA + uint64(off)*2,
			DstAddr: dstF16BDA + uint64(off)*2,
			Rows:    1,
			Cols:    uint32(n),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantBF16F16, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32((n+255)/256), 1, 1))
	}
}

func (e *Engine) cmdPrefillDequantToF16(cb *hsa.PM4Recorder, ps *prefillState, gt gpuTensor, dstBDA uint64) {
	switch gt.typ {
	case gguf.TypeF32:
		totalV4 := (gt.rows * gt.cols) / 4
		pcC := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: dstBDA, Rows: gt.rows, Cols: gt.cols}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pConvF16, unsafe.Pointer(&pcC), uint64(uint32(unsafe.Sizeof(pcC))), hsa.D3((totalV4+127)/128, 1, 1))
	case gguf.TypeBF16:
		e.cmdDequantBF16F16Safe(cb, ps, gt.bda, dstBDA, int(gt.rows), int(gt.cols))
	case gguf.TypeQ8_0:
		pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: dstBDA, Rows: gt.rows, Cols: gt.cols}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ8FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), hsa.D3(gt.rows, 1, 1))
	default:
		pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: dstBDA, Rows: gt.rows, Cols: gt.cols}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ6FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), hsa.D3(gt.cols/256, gt.rows, 1))
	}
}

// cmdPrefillDenseFP16F16X dispatches Y[T, N] = W_FP16[N, K] @ X_FP16[T, K] using software-pipelined 128x128x32 FP16 CoopMatrix!
func (e *Engine) cmdPrefillDenseFP16F16X(cb *hsa.PM4Recorder, ps *prefillState, a prefillDenseArgs) {
	ws := ps.ws
	e.cmdPrefillDequantToF16(cb, ps, a.gt, ws.WFP16.Addr)
	e.hsaCtx.RecordBarrierCompute(cb)
	pcG := isa.PrefillGemmF16XPushConst{
		XAddr: a.xBDA, WAddr: ws.WFP16.Addr, YAddr: a.yBDA, Y2Addr: a.y2BDA,
		M: uint32(a.T), N: a.gt.rows, K: a.gt.cols, GScale: 1.0, Flags: a.flags,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F16XFast, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), hsa.D3((a.gt.rows+127)/128, uint32((a.T+127)/128), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

// cmdPrefillDenseFP16 dispatches Y[T, N] = W[N, K] @ X[T, K] in exact 10-bit FP16 CoopMatrix (used for F32-X small gates/ffnDownShexp).
func (e *Engine) cmdPrefillDenseFP16(cb *hsa.PM4Recorder, ps *prefillState, a prefillDenseArgs) {
	ws := ps.ws
	switch a.gt.typ {
	case gguf.TypeQ8_0, gguf.TypeQ6_K, gguf.TypeBF16:
		e.cmdPrefillDequantToF16(cb, ps, a.gt, ws.WFP16.Addr)
		e.hsaCtx.RecordBarrierCompute(cb)
		pcG := isa.PrefillGemmPushConst{
			XAddr: a.xBDA, WAddr: ws.WFP16.Addr, YAddr: a.yBDA,
			M: uint32(a.T), N: a.gt.rows, K: a.gt.cols, Scale: 1.0, Flags: a.flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F16X, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), hsa.D3((a.gt.rows+127)/128, uint32((a.T+127)/128), 1))
		e.hsaCtx.RecordBarrierCompute(cb)
	case gguf.TypeF32:
		pcG := isa.PrefillGemmPushConst{
			XAddr: a.xBDA, WAddr: a.gt.bda, YAddr: a.yBDA,
			M: uint32(a.T), N: a.gt.rows, K: a.gt.cols, Scale: 1.0, Flags: a.flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F32W, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), hsa.D3((a.gt.rows+127)/128, uint32((a.T+127)/128), 1))
		e.hsaCtx.RecordBarrierCompute(cb)
	}
}

// cmdPrefillDenseS8 dispatches Y[T, N] = W[N, K] @ X[T, K] using 396-TOPS 128x128 S8xS8->S32 CoopMatrix (Q8_0/Q6_K)
// or exact FP16 CoopMatrix (for BF16/F32 tensors). kBlock: 0 (per-row), 256 (per-256), or 512 (per-512).
func (e *Engine) cmdPrefillDenseS8(cb *hsa.PM4Recorder, ps *prefillState, a prefillDenseArgs) {
	if !e.optInFast && a.xBDA != 0 {
		e.cmdPrefillDenseFP16F16X(cb, ps, a)
		return
	}
	ws := ps.ws
	switch a.gt.typ {
	case gguf.TypeQ8_0, gguf.TypeQ6_K:
		wS8BDA := ws.WFP16.Addr
		wScBDA := wS8BDA + align64(uint64(a.gt.rows)*uint64(a.gt.cols))
		pcDQ := isa.QuantPushConst{
			SrcAddr: a.gt.bda, DstAddr: wS8BDA, ScaleAddr: wScBDA,
			Rows: a.gt.rows, Cols: a.gt.cols,
		}
		pDQ := ps.pDequantQ6S8256
		if a.gt.typ == gguf.TypeQ8_0 {
			pDQ = ps.pDequantQ8S8256
		}
		_ = e.hsaCtx.RecordDispatch(cb, pDQ, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), hsa.D3(a.gt.cols/256, a.gt.rows, 1))
		e.hsaCtx.RecordBarrierCompute(cb)
		pcG := isa.PrefillGemmPushConst{
			XAddr: a.xS8BDA, WAddr: wS8BDA, YAddr: a.yBDA,
			XScaleAddr: a.xScBDA, WScaleAddr: wScBDA,
			M: uint32(a.T), N: a.gt.rows, K: a.gt.cols, Scale: 1.0, Flags: a.flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmS8256, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), hsa.D3((a.gt.rows+127)/128, uint32((a.T+127)/128), 1))
		e.hsaCtx.RecordBarrierCompute(cb)
	case gguf.TypeBF16, gguf.TypeF32:
		e.cmdPrefillDenseFP16(cb, ps, a)
	}
}

func (e *Engine) prefillCanSingleFlush(ws *prefill.Workspace, T int) bool {
	if !e.optInFast || T <= 0 || ws == nil || ws.Buf12K == nil || ws.Buf10K == nil {
		return false
	}
	cfg := &e.Cfg
	need := T * 10
	cap12 := int(ws.Buf12K.Size / uint64(cfg.D*2))
	row10K := uint64(cfg.ExpertFFNDim) + uint64(cfg.ExpertFFNDim/32)*4
	cap10 := int((ws.Buf10K.Size - 256) / row10K)
	capRed := len(ws.HMoERedRow)
	return cap12 >= need && cap10 >= need && capRed >= need
}

func (e *Engine) recordPrefillHCWriteNorm(cb *hsa.PM4Recorder, ps *prefillState, a prefillHCReadArgs) {
	cfg := &e.Cfg
	ws := ps.ws
	var flags uint32 = 2 | 64
	if a.hasPrev {
		flags |= 1
	}
	if a.useQ16In {
		flags |= 4
	}
	if a.useQ16Out {
		flags |= 8
	}
	if a.prevIsQ16 {
		flags |= 16
	}
	if a.prevIsF16 {
		flags |= 256
	}
	var espAddr uint64
	var espSc float32
	if a.espOn && e.espLoaded && a.espLayer >= 0 && a.espLayer < cfg.BlockCount && e.espDirs[a.espLayer] != 0 {
		espAddr = e.espDirs[a.espLayer]
		espSc = e.espScales[a.espLayer]
		flags |= 32
		if e.espModeAdd {
			flags |= 128
		}
	}
	prevAddr := ws.PrevOut.Addr
	if a.prevIsQ16 {
		prevAddr = ws.DmQ16.Addr
	}
	rFullAddr, rq16Addr, rq16ScAddr := ws.RFull.Addr, ws.RQ16BDA, ws.RQ16ScaleBDA
	f32ToQ16 := !a.useQ16In && a.useQ16Out
	q16ToF32 := a.useQ16In && !a.useQ16Out
	if f32ToQ16 {
		rq16Addr = ws.Buf6K.Addr
		rq16ScAddr = ws.Buf6K.Addr + align64(uint64(a.T)*uint64(cfg.HCD)*2)
	} else if q16ToF32 {
		rFullAddr = ws.Buf12K.Addr
	}
	pcHC := isa.PrefillHCWriteNormPushConst{
		RFullAddr: rFullAddr, RQ16Addr: rq16Addr, RQ16ScaleAddr: rq16ScAddr,
		PrevOutAddr: prevAddr, PrevScAddr: ws.DmQ16Scale.Addr, PrevInjAddr: ws.PrevInj.Addr,
		NormWAddr: a.normBDA, XNOutAddr: ws.Buf10K.Addr,
		ESPDirAddr: espAddr, ESPScale: espSc, T: uint32(a.T), Flags: flags,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pHCWriteNormQ16, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), hsa.D3(uint32(a.T), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
	if f32ToQ16 {
		e.cmdCopyBytes(cb, rq16Addr, ws.RQ16BDA, uint64(a.T)*uint64(cfg.HCD)*2)
		e.cmdCopyBytes(cb, rq16ScAddr, ws.RQ16ScaleBDA, uint64(a.T)*uint64(cfg.HCD/32)*4)
		e.hsaCtx.RecordBarrierCompute(cb)
	} else if q16ToF32 {
		e.cmdCopyBytes(cb, rFullAddr, ws.RFull.Addr, uint64(a.T)*uint64(cfg.HCD)*4)
		e.hsaCtx.RecordBarrierCompute(cb)
	}
}

func (e *Engine) recordPrefillHCDownInj(cb *hsa.PM4Recorder, ps *prefillState, a prefillHCReadArgs) {
	ws := ps.ws
	e.cmdPrefillDequantToF16(cb, ps, a.down, ws.WFP16.Addr)
	pcG := isa.PrefillGemmF16XPushConst{
		XAddr: ws.Buf10K.Addr, WAddr: ws.WFP16.Addr, YAddr: ws.Lo.Addr,
		M: uint32(a.T), N: a.down.rows, K: a.down.cols, GScale: 1.0,
	}
	if a.inj.bda != 0 {
		e.cmdPrefillDequantToF16(cb, ps, a.inj, ws.WFP16.Addr+uint64(a.down.rows)*uint64(a.down.cols)*2)
		pcG.Y2Addr = ws.PrevInj.Addr
		pcG.N = a.down.rows + a.inj.rows
		pcG.Flags = 8
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	if a.T <= 1280 && ps.pHCDownInjSmall != nil {
		_ = e.hsaCtx.RecordDispatch(cb, ps.pHCDownInjSmall, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), hsa.D3(uint32((a.T+15)/16), (pcG.N+15)/16, 1))
	} else {
		_ = e.hsaCtx.RecordDispatch(cb, ps.pHCDownInj, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), hsa.D3(uint32((a.T+63)/64), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) cmdPrefillHCRead(cb *hsa.PM4Recorder, ps *prefillState, a prefillHCReadArgs) {
	cfg := &e.Cfg
	ws := ps.ws
	if !a.skipHCWriteNorm {
		e.recordPrefillHCWriteNorm(cb, ps, a)
	}
	e.recordPrefillHCDownInj(cb, ps, a)
	e.cmdPrefillDequantToF16(cb, ps, a.up, ws.WFP16.Addr)
	e.hsaCtx.RecordBarrierCompute(cb)
	xS8BDA := ws.XFP16.Addr
	xScBDA := xS8BDA + align64(uint64(a.T)*uint64(cfg.D))
	pcUpMix := isa.FusedHCUpMixQuant256PushConst{
		LoAddr: ws.Lo.Addr, WUpAddr: ws.WFP16.Addr, XNF16Addr: ws.Buf10K.Addr,
		XOutAddr: ws.X.Addr, XS8Addr: xS8BDA, XScaleAddr: xScBDA, T: uint32(a.T),
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pHCUpMixQ256, unsafe.Pointer(&pcUpMix), uint64(uint32(unsafe.Sizeof(pcUpMix))), hsa.D3(uint32(cfg.D/256), uint32((a.T+127)/128), 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) cmdCopyBytes(cb *hsa.PM4Recorder, srcBDA, dstBDA, numBytes uint64) {
	e.cmdCopyBytesMaxWGs(cb, srcBDA, dstBDA, numBytes, 512)
}

func (e *Engine) cmdCopyBytesMaxWGs(cb *hsa.PM4Recorder, srcBDA, dstBDA, numBytes uint64, maxWGs uint32) {
	nVec4 := uint32((numBytes + 15) / 16)
	if nVec4 == 0 {
		return
	}
	wgs := min((nVec4+255)/256, maxWGs)
	pc := isa.CopyVec4PushConst{SrcAddr: srcBDA, DstAddr: dstBDA, Count: nVec4, Stride: wgs * 256}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeCopyVec4, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(wgs, 1, 1))
}
