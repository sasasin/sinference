package engine

import (
	"fmt"
	"math"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/prefill"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

// PrefillProfile accumulates per-stage wall milliseconds when attached to Engine.ProfilePrefill.
type PrefillProfile struct {
	Chunks    int
	Tokens    int
	EmbMS     float64
	PLEMS     float64
	GDNMS     float64
	QSAMS     float64
	QSAIdxMS  float64
	RouterMS  float64
	MoEMS     float64
	LMHeadMS  float64
}

type prefillState struct {
	ws    *prefill.Workspace
	ring  *prefill.ReBARExpertRing
	cbMoE *vk.CommandBuffer

	// Phase 5/9 CoopMatrix & Prefill pipelines (FP16 F16X Dense + Phase 9 Grouped Fused S8xS8->S32 396-TOPS MoE + WaveReduce!)
	pConvF16        *vk.ComputePipeline
	pQuantBlk256S8  *vk.ComputePipeline
	pQuantBlk32S8   *vk.ComputePipeline
	pQuantBlk64S8   *vk.ComputePipeline
	pDequantBF16F16 *vk.ComputePipeline
	pDequantQ8FP16  *vk.ComputePipeline
	pDequantQ6FP16  *vk.ComputePipeline
	pFusedMoEGu     map[gguf.TensorType]*vk.ComputePipeline
	pFusedMoEDn     map[gguf.TensorType]*vk.ComputePipeline

	pGemmFP16F16X *vk.ComputePipeline
	pGemmFP16F32W *vk.ComputePipeline

	pSwiGLUFP16      *vk.ComputePipeline
	pWaveReduce      *vk.ComputePipeline
	pScaleSh         *vk.ComputePipeline
	pDotRowF32       *vk.ComputePipeline

	pPLEDecode      *vk.ComputePipeline
	pCompressQ16    *vk.ComputePipeline
	pHCWriteNormQ16 *vk.ComputePipeline
	pGDNConv        *vk.ComputePipeline
	pGDNConvHist    *vk.ComputePipeline
	pGDNScan        *vk.ComputePipeline
	pGDNOutNorm     *vk.ComputePipeline
	pQSAScorer      *vk.ComputePipeline
	pQSATopK        *vk.ComputePipeline
	pQSAAttn        *vk.ComputePipeline

	// Reusable CPU router/bucket/wave-reduce scratch slices (0 per-layer heap allocs!)
	topEID    []uint16
	topWt     []float32
	flatIdx   []uint32
	flatWt    []float32
	redMark   []int32
	redSlot   []int32
	redGen    int32
	redTokOff []uint32
	redRow    []uint32
	redWt     []float32
	redUStart []int32
	redUCnt   []int32
	redUCur   []int32
}

func (e *Engine) closePrefill() {
	ps := e.pf
	if ps == nil {
		return
	}
	if ps.ws != nil {
		ps.ws.Close()
		ps.ws = nil
	}
	if ps.ring != nil {
		ps.ring.Close()
		ps.ring = nil
	}
	if e.vkCtx != nil {
		for _, p := range []*vk.ComputePipeline{
			ps.pConvF16, ps.pQuantBlk256S8, ps.pQuantBlk32S8, ps.pQuantBlk64S8, ps.pDequantBF16F16, ps.pDequantQ8FP16, ps.pDequantQ6FP16,
			ps.pGemmFP16F16X, ps.pGemmFP16F32W,
			ps.pSwiGLUFP16, ps.pWaveReduce, ps.pScaleSh, ps.pDotRowF32,
			ps.pPLEDecode, ps.pCompressQ16, ps.pHCWriteNormQ16,
			ps.pGDNConv, ps.pGDNConvHist, ps.pGDNScan, ps.pGDNOutNorm,
			ps.pQSAScorer, ps.pQSATopK, ps.pQSAAttn,
		} {
			if p != nil {
				e.vkCtx.DestroyComputePipeline(p)
			}
		}
		for _, p := range ps.pFusedMoEGu {
			if p != nil {
				e.vkCtx.DestroyComputePipeline(p)
			}
		}
		for _, p := range ps.pFusedMoEDn {
			if p != nil {
				e.vkCtx.DestroyComputePipeline(p)
			}
		}
	}
	e.pf = nil
}

// ensurePrefillReady lazily compiles Phase 5 pipelines and allocates/grows a VRAM-safe Workspace & ReBARExpertRing.
func (e *Engine) ensurePrefillReady(needTokens int) (*prefillState, error) {
	desiredT := needTokens
	if desiredT < 2048 {
		desiredT = 2048
	}
	if desiredT > prefill.DefaultChunkTokens {
		desiredT = prefill.DefaultChunkTokens
	}
	desiredT = ((desiredT + 255) / 256) * 256
	if desiredT > prefill.DefaultChunkTokens {
		desiredT = prefill.DefaultChunkTokens
	}

	totalExps := e.Cfg.BlockCount * e.Cfg.ExpertCount
	needRing := e.Metrics.VRAMExpertCount < totalExps
	if e.pf != nil && e.pf.ws != nil && e.pf.ws.MaxTokens() >= desiredT && (!needRing || e.pf.ring != nil) {
		return e.pf, nil
	}
	ps := e.pf
	if ps == nil {
		ps = &prefillState{
			pFusedMoEGu: make(map[gguf.TensorType]*vk.ComputePipeline),
			pFusedMoEDn: make(map[gguf.TensorType]*vk.ComputePipeline),
		}
		var err error
		if ps.cbMoE, err = e.vkCtx.AllocCommandBuffer(e.cmdPool); err != nil {
			return nil, err
		}
		mk := func(spv []uint32, pcSz uint32, name string) (*vk.ComputePipeline, error) {
			p, err := e.vkCtx.CreateComputePipeline(spv, pcSz, 32)
			if err != nil {
				return nil, fmt.Errorf("prefill compile %s: %w", name, err)
			}
			e.registerPipeline(p, "Prefill_"+name)
			return p, nil
		}
		qSz := uint32(unsafe.Sizeof(spirv.QuantPushConst{}))
		gSz := uint32(unsafe.Sizeof(spirv.PrefillGemmPushConst{}))
		mSz := uint32(unsafe.Sizeof(spirv.MoEBucketOpPushConst{}))
		fmSz := uint32(unsafe.Sizeof(spirv.GroupedFusedMoEPushConst{}))

		if ps.pConvF16, err = mk(spirv.ConvertF32ToFP16Shader(), qSz, "ConvertF32ToFP16"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pQuantBlk256S8, err = mk(spirv.QuantizePerBlock256S8Shader(), qSz, "QuantBlk256S8"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pQuantBlk32S8, err = mk(spirv.QuantizePerBlock32S8Shader(), qSz, "QuantBlk32S8"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pQuantBlk64S8, err = mk(spirv.QuantizePerBlock64S8Shader(), qSz, "QuantBlk64S8"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pDequantBF16F16, err = mk(spirv.DequantBF16ToFP16Shader(), qSz, "DequantBF16ToFP16"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pDequantQ8FP16, err = mk(spirv.DequantQ8_0SoAToFP16Shader(), qSz, "DequantQ8FP16"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pDequantQ6FP16, err = mk(spirv.DequantQ6_KToFP16Shader(), qSz, "DequantQ6FP16"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		for _, typ := range []gguf.TensorType{gguf.TypeIQ2_S, gguf.TypeIQ2_XXS, gguf.TypeQ2_0} {
			p, err := mk(spirv.GroupedFusedMoEGateUpS8Shader(typ), fmSz, "FusedMoEGuS8_"+typ.String())
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEGu[typ] = p
		}
		for _, typ := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
			p, err := mk(spirv.GroupedFusedMoEDownS8Shader(typ), fmSz, "FusedMoEDnS8_"+typ.String())
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEDn[typ] = p
		}
		if ps.pGemmFP16F16X, err = mk(spirv.GemmFP16F16XCoopShader(), gSz, "GemmFP16F16X"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pGemmFP16F32W, err = mk(spirv.GemmFP16CoopF32WShader(), gSz, "GemmFP16F32W"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }

		if ps.pSwiGLUFP16, err = mk(spirv.SwiGLUF32ToFP16Shader(), mSz, "SwiGLUFP16"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pWaveReduce, err = mk(spirv.MoEWaveReduceShader(), uint32(unsafe.Sizeof(spirv.MoEWaveReducePushConst{})), "MoEWaveReduce"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pScaleSh, err = mk(spirv.ScaleBySigmoidDotShader(), mSz, "ScaleSh"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pDotRowF32, err = mk(spirv.DotRowF32BatchShader(), mSz, "DotRowF32"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }

		if ps.pPLEDecode, err = mk(spirv.PLEDecodeIQ4NLShader(), uint32(unsafe.Sizeof(spirv.PLEDecodePushConst{})), "PLEDecode"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pCompressQ16, err = mk(spirv.CompressQ16Shader(), uint32(unsafe.Sizeof(spirv.Q16PushConst{})), "CompressQ16"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pHCWriteNormQ16, err = mk(spirv.PrefillHCWriteNormQ16Shader(), uint32(unsafe.Sizeof(spirv.PrefillHCWriteNormPushConst{})), "HCWriteNormQ16"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pGDNConv, err = mk(spirv.PrefillGDNConvShader(), uint32(unsafe.Sizeof(spirv.PrefillGDNConvPushConst{})), "GDNConv"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pGDNConvHist, err = mk(spirv.PrefillGDNConvHistUpdateShader(), uint32(unsafe.Sizeof(spirv.PrefillGDNConvPushConst{})), "GDNConvHist"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pGDNScan, err = mk(spirv.PrefillGDNScanShader(), uint32(unsafe.Sizeof(spirv.GDNRecurrenceBatchPushConst{})), "GDNScan"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pGDNOutNorm, err = mk(spirv.PrefillGDNOutNormShader(), uint32(unsafe.Sizeof(spirv.GDNRecurrenceBatchPushConst{})), "GDNOutNorm"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pQSAScorer, err = mk(spirv.QSABlockScorerShader(), uint32(unsafe.Sizeof(spirv.QSAScorerPushConst{})), "QSAScorer"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pQSATopK, err = mk(spirv.QSATopKSelectShader(), uint32(unsafe.Sizeof(spirv.QSAScorerPushConst{})), "QSATopK"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		if ps.pQSAAttn, err = mk(spirv.QSAPrefillAttnCoopShader(), uint32(unsafe.Sizeof(spirv.QSAAttentionBatchPushConst{})), "QSAAttn"); err != nil { e.pf = ps; e.closePrefill(); return nil, err }
		e.pf = ps
	}

	// If resizing an existing smaller workspace, free it first and track its bytes (AMDGPU budget updates can lag one frame).
	var freedWSBytes uint64
	if ps.ws != nil {
		freedWSBytes = ps.ws.TotalVRAMBytes
		ps.ws.Close()
		ps.ws = nil
	}

	// Size Workspace + ReBARExpertRing safely from live Vulkan memory budget!
	budgets, _ := e.vkCtx.QueryMemoryBudget()
	availVRAM := uint64(0)
	if len(budgets) > 1 && budgets[1].Budget > budgets[1].Usage {
		availVRAM = budgets[1].Budget - budgets[1].Usage
	}
	if freedWSBytes > 0 {
		// Use sysfs VRAM free if it already reflects the freed workspace, otherwise add freedWSBytes safely (capped by total VRAM).
		_, _, sysFree, hasSys := ReadSysfsVRAM()
		if hasSys && sysFree > availVRAM {
			availVRAM = sysFree
		}
	}
	// Allocate 128-slot (64+64 double-buffered, 384 MiB) or 64-slot (192 MiB) ReBAR ring while prioritizing 1-chunk 20K Workspace!
	if ps.ring == nil && e.Metrics.VRAMExpertCount < totalExps {
		ringSlots := 128 // 384 MiB (64+64 double buffer -> half the ring submissions!)
		if e.ownRegionShed || availVRAM < prefill.EstimateWorkspaceBytes(desiredT)+(768<<20) {
			ringSlots = 64 // 192 MiB
		}
		if e.ownRegionShed || availVRAM < (1024<<20) {
			ringSlots = 32 // 96 MiB minimal ring
		}
		ring, err := prefill.NewReBARExpertRing(e.vkCtx, ringSlots)
		if err != nil && ringSlots > 32 {
			ring, err = prefill.NewReBARExpertRing(e.vkCtx, 32)
		}
		if err != nil {
			return nil, fmt.Errorf("alloc prefill ReBAR ring: %w", err)
		}
		ps.ring = ring
		if availVRAM > uint64(ring.NumSlots())*prefill.RingSlotBytes {
			availVRAM -= uint64(ring.NumSlots()) * prefill.RingSlotBytes
		}
	}

	targetT := desiredT
	// While own_region is shed under VRAM pressure (Spec 7.2), cap Prefill workspace to minimal 256-token chunk
	// until Tier 1 VRAM Expert Cache has fully recovered!
	if e.ownRegionShed && targetT > 256 {
		targetT = 256
	}
	safeBudget := uint64(512 << 20)
	if availVRAM > (512 << 20) {
		safeBudget = availVRAM - (256 << 20)
	}
	for targetT > 256 && prefill.EstimateWorkspaceBytes(targetT) > safeBudget {
		targetT -= 256
	}
	if targetT < 256 {
		targetT = 256
	}
	ws, err := prefill.NewWorkspace(e.vkCtx, targetT)
	if err != nil {
		ws, err = prefill.NewWorkspace(e.vkCtx, 256)
		if err != nil {
			return nil, fmt.Errorf("alloc prefill workspace: %w", err)
		}
	}
	ps.ws = ws
	return ps, nil
}

func (e *Engine) cmdConvertF16Safe(cb *vk.CommandBuffer, ps *prefillState, srcF32BDA, dstF16BDA uint64, rows, cols int) {
	// Each WG converts 512 F32 -> 512 FP16; cap at 16M elems (32K WGs < 65535) per dispatch!
	total := rows * cols
	const maxElems = 16 << 20
	for off := 0; off < total; off += maxElems {
		n := total - off
		if n > maxElems {
			n = maxElems
		}
		pc := spirv.QuantPushConst{
			SrcAddr: srcF32BDA + uint64(off)*4,
			DstAddr: dstF16BDA + uint64(off)*2,
			Rows:    1,
			Cols:    uint32(n),
		}
		e.vkCtx.CmdBindDispatch(cb, ps.pConvF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((n+511)/512), 1, 1)
	}
}

func (e *Engine) cmdSwiGLUFP16Safe(cb *vk.CommandBuffer, ps *prefillState, gateBDA, upBDA, dstF16BDA uint64, count, cols int) {
	// Each WG computes 256 elements (2 elems/thread x 128 threads); cap at 8M elems (32K WGs < 65535)!
	total := count * cols
	const maxElems = 8 << 20
	for off := 0; off < total; off += maxElems {
		n := total - off
		if n > maxElems {
			n = maxElems
		}
		pc := spirv.MoEBucketOpPushConst{
			SrcAddr:  gateBDA + uint64(off)*4,
			Src2Addr: upBDA + uint64(off)*4,
			DstAddr:  dstF16BDA + uint64(off)*2,
			Count:    1,
			Cols:     uint32(n),
		}
		e.vkCtx.CmdBindDispatch(cb, ps.pSwiGLUFP16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((n+255)/256), 1, 1)
	}
}

func (e *Engine) cmdDequantBF16F16Safe(cb *vk.CommandBuffer, ps *prefillState, srcBF16BDA, dstF16BDA uint64, rows, cols int) {
	total := rows * cols
	const maxElems = 8 << 20
	for off := 0; off < total; off += maxElems {
		n := total - off
		if n > maxElems {
			n = maxElems
		}
		pc := spirv.QuantPushConst{
			SrcAddr: srcBF16BDA + uint64(off)*2,
			DstAddr: dstF16BDA + uint64(off)*2,
			Rows:    1,
			Cols:    uint32(n),
		}
		e.vkCtx.CmdBindDispatch(cb, ps.pDequantBF16F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((n+255)/256), 1, 1)
	}
}

// cmdPrefillDense dispatches Y[T, N] = W[N, K] @ X[T, K] using 10-bit lossless FP16 F16X CoopMatrix (Q8_0/Q6_K/BF16) or F32W FP16.
// For Q8_0/Q6_K/BF16, xF16BDA must already contain pre-packed FP16 X[T, K].
// Emits a trailing Compute barrier so shared ws.WFP16 is immediately reusable.
func (e *Engine) cmdPrefillDense(cb *vk.CommandBuffer, ps *prefillState, gt gpuTensor, xF32BDA, xF16BDA, yBDA uint64, T int, flags uint32) {
	ws := ps.ws
	switch gt.typ {
	case gguf.TypeQ8_0, gguf.TypeQ6_K, gguf.TypeBF16:
		if gt.typ == gguf.TypeBF16 {
			e.cmdDequantBF16F16Safe(cb, ps, gt.bda, ws.WFP16.BDA, int(gt.rows), int(gt.cols))
		} else {
			pcDQ := spirv.QuantPushConst{
				SrcAddr: gt.bda,
				DstAddr: ws.WFP16.BDA,
				Rows:    gt.rows,
				Cols:    gt.cols,
			}
			if gt.typ == gguf.TypeQ8_0 {
				e.vkCtx.CmdBindDispatch(cb, ps.pDequantQ8FP16, unsafe.Pointer(&pcDQ), uint32(unsafe.Sizeof(pcDQ)), gt.rows, 1, 1)
			} else {
				e.vkCtx.CmdBindDispatch(cb, ps.pDequantQ6FP16, unsafe.Pointer(&pcDQ), uint32(unsafe.Sizeof(pcDQ)), gt.cols/256, gt.rows, 1)
			}
		}
		e.vkCtx.CmdBarrierCompute(cb)
		pcG := spirv.PrefillGemmPushConst{
			XAddr: xF16BDA,
			WAddr: ws.WFP16.BDA,
			YAddr: yBDA,
			M:     uint32(T),
			N:     gt.rows,
			K:     gt.cols,
			Scale: 1.0,
			Flags: flags,
		}
		e.vkCtx.CmdBindDispatch(cb, ps.pGemmFP16F16X, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (gt.rows+63)/64, uint32((T+63)/64), 1)
		e.vkCtx.CmdBarrierCompute(cb)

	case gguf.TypeF32:
		pcG := spirv.PrefillGemmPushConst{
			XAddr: xF32BDA,
			WAddr: gt.bda,
			YAddr: yBDA,
			M:     uint32(T),
			N:     gt.rows,
			K:     gt.cols,
			Scale: 1.0,
			Flags: flags,
		}
		e.vkCtx.CmdBindDispatch(cb, ps.pGemmFP16F32W, unsafe.Pointer(&pcG), uint32(unsafe.Sizeof(pcG)), (gt.rows+63)/64, uint32((T+63)/64), 1)
		e.vkCtx.CmdBarrierCompute(cb)
	}
}

func (e *Engine) cmdPrefillHCRead(cb *vk.CommandBuffer, ps *prefillState, T int, normBDA uint64, down, up, inj gpuTensor, hasPrev, useQ16In, useQ16Out, prevIsQ16 bool, espLayer int, espOn bool) {
	cfg := &e.Cfg
	ws := ps.ws

	var flags uint32 = 2 // bit 1: DoNorm=1
	if hasPrev {
		flags |= 1
	}
	if useQ16In {
		flags |= 4
	}
	if useQ16Out {
		flags |= 8
	}
	if prevIsQ16 {
		flags |= 16
	}
	var espAddr uint64
	var espSc float32
	if espOn && e.espLoaded && espLayer >= 0 && espLayer < cfg.BlockCount && e.espDirs[espLayer] != 0 {
		espAddr = e.espDirs[espLayer]
		espSc = e.espScales[espLayer]
		flags |= 32
	}
	prevAddr := ws.PrevOut.BDA
	if prevIsQ16 {
		prevAddr = ws.DmQ16.BDA
	}

	// 1. Fused HC Write + In-Register ESP + Q16/F32 writeback + RMSNorm -> Buf10K (XN [T, 10240])
	// Because RQ16 + RQ16Scale are aliased in-place inside RFull (saves 425 MiB at 20K!),
	// the two format transition layers (Layer 1 F32->Q16 and Layer 40 Q16->F32) stage output to a free scratch buffer
	// (Buf6K for F32->Q16, Buf12K for Q16->F32) and copy back to RFull with zero race hazard!
	rFullAddr := ws.RFull.BDA
	rq16Addr := ws.RQ16BDA
	rq16ScAddr := ws.RQ16ScaleBDA
	f32ToQ16 := (!useQ16In && useQ16Out)
	q16ToF32 := (useQ16In && !useQ16Out)
	if f32ToQ16 {
		rq16Addr = ws.Buf6K.BDA
		rq16ScAddr = ws.Buf6K.BDA + align64(uint64(T)*uint64(cfg.HCD)*2)
	} else if q16ToF32 {
		rFullAddr = ws.Buf12K.BDA
	}
	pcHC := spirv.PrefillHCWriteNormPushConst{
		RFullAddr:     rFullAddr,
		RQ16Addr:      rq16Addr,
		RQ16ScaleAddr: rq16ScAddr,
		PrevOutAddr:   prevAddr,
		PrevScAddr:    ws.DmQ16Scale.BDA,
		PrevInjAddr:   ws.PrevInj.BDA,
		NormWAddr:     normBDA,
		XNOutAddr:     ws.Buf10K.BDA,
		ESPDirAddr:    espAddr,
		ESPScale:      espSc,
		T:             uint32(T),
		Flags:         flags,
	}
	e.vkCtx.CmdBindDispatch(cb, ps.pHCWriteNormQ16, unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), 4, uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)
	if f32ToQ16 {
		e.cmdCopyBytes(cb, rq16Addr, ws.RQ16BDA, uint64(T)*uint64(cfg.HCD)*2)
		e.cmdCopyBytes(cb, rq16ScAddr, ws.RQ16ScaleBDA, uint64(T)*uint64(cfg.HCD/32)*4)
		e.vkCtx.CmdBarrierCompute(cb)
	} else if q16ToF32 {
		e.cmdCopyBytes(cb, rFullAddr, ws.RFull.BDA, uint64(T)*uint64(cfg.HCD)*4)
		e.vkCtx.CmdBarrierCompute(cb)
	}

	// 2. 1-pass FP16 convert of XN into aliased Buf12K -> hc_*_inject (10-bit FP16!) + hc_*_down [320, 10240] with FUSED SiLU(val/4)!
	e.cmdConvertF16Safe(cb, ps, ws.Buf10K.BDA, ws.Buf12K.BDA, T, cfg.HCD)
	e.vkCtx.CmdBarrierCompute(cb)
	if inj.bda != 0 {
		e.cmdPrefillDense(cb, ps, inj, ws.Buf10K.BDA, ws.Buf12K.BDA, ws.PrevInj.BDA, T, 0)
	}
	e.cmdPrefillDense(cb, ps, down, ws.Buf10K.BDA, ws.Buf12K.BDA, ws.Lo.BDA, T, 2)

	// 3. Convert Lo [T, 320] -> FP16 (into Buf6K scratch) + hc_*_up [10240, 320] FP16 F16X -> Buf12K [T, 10240]
	e.cmdConvertF16Safe(cb, ps, ws.Lo.BDA, ws.Buf6K.BDA, T, cfg.HCLR)
	e.vkCtx.CmdBarrierCompute(cb)
	e.cmdPrefillDense(cb, ps, up, ws.Lo.BDA, ws.Buf6K.BDA, ws.Buf12K.BDA, T, 0)

	// 4. HCMixUpBatch: X[t, d] = sum_c XN[t, c, d] * Up[t, c, d] -> ws.X [T, 2560]
	pcMix := spirv.ElemPushConst{AAddr: ws.Buf10K.BDA, BAddr: ws.Buf12K.BDA, CAddr: ws.X.BDA, Count: uint32(cfg.D)}
	e.vkCtx.CmdBindDispatch(cb, e.pipeHCMixUpBatch, unsafe.Pointer(&pcMix), uint32(unsafe.Sizeof(pcMix)), uint32((cfg.D+127)/128), uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)

	// 5. XCACHE: convert ws.X [T, 2560] ONCE -> ws.XFP16 (10-bit lossless! Reused across all K=2560 Dense + all 512 MoE!)
	e.cmdConvertF16Safe(cb, ps, ws.X.BDA, ws.XFP16.BDA, T, cfg.D)
	e.vkCtx.CmdBarrierCompute(cb)
}

func (e *Engine) cmdCopyBytes(cb *vk.CommandBuffer, srcBDA, dstBDA uint64, numBytes uint64) {
	nVec4 := uint32((numBytes + 15) / 16)
	if nVec4 == 0 {
		return
	}
	wgs := (nVec4 + 255) / 256
	if wgs > 512 {
		wgs = 512
	}
	pc := spirv.CopyVec4PushConst{SrcAddr: srcBDA, DstAddr: dstBDA, Count: nVec4, Stride: wgs * 256}
	e.vkCtx.CmdBindDispatch(cb, e.pipeCopyVec4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), wgs, 1, 1)
}

func (e *Engine) cmdSwiGLUSafe(cb *vk.CommandBuffer, gateBDA, upBDA, outBDA uint64, totalElems int) {
	// Dispatch in chunks of <= 1M elems (16K WGs) so workgroupCountX always stays strictly <= 65535.
	const maxChunkElems = 1 << 20
	for off := 0; off < totalElems; off += maxChunkElems {
		n := totalElems - off
		if n > maxChunkElems {
			n = maxChunkElems
		}
		byteOff := uint64(off) * 4
		pc := spirv.ElemPushConst{
			AAddr: gateBDA + byteOff,
			BAddr: upBDA + byteOff,
			CAddr: outBDA + byteOff,
			Count: uint32(n),
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeSwiGLU, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((n+63)/64), 1, 1)
	}
}

// PrefillChunk executes an arbitrary-length prompt token slice through the Phase 5 CoopMatrix Prefill pipeline:
//   - Balanced chunking (up to 20,480 tokens/chunk when VRAM permits),
//   - INT8 Per-Row (XCACHE) + Per-256-Block (K=6144) Dense CoopMatrix GEMM + BF16 Router protection,
//   - FP8 E4M3 MoE Bucket CoopMatrix GEMM with 12-thread CPU->ReBAR streaming ring overlap,
//   - Per-32-col 15-bit Q16 residual/MoE compression (layers 1..39) + In-Register ESP steering (layers 4..44),
//   - Compact deduplicated 4-ring O_DIRECT io_uring PLE -> GPU IQ4_NL decode,
//   - Register-resident 512-thread GDN Chunk Scan,
//   - GPU QSA Block Scorer + 2-Pass Top-K (0-ULP short-circuit <= 2051) + 12:1 GQA INT8/UINT8 CoopMatrix Attention.
// Returns final token logits [VocabSize] when computeLastLogits == true, and populates st.LastR[:HCD] (plus MTP KV when enabled).
func (e *Engine) PrefillChunk(st *SessionState, tokens []int32, computeLastLogits bool, espOn bool) ([]float32, error) {
	if len(tokens) == 0 {
		return nil, fmt.Errorf("PrefillChunk: empty tokens")
	}
	ps, err := e.ensurePrefillReady(len(tokens))
	if err != nil {
		return nil, err
	}
	spans := prefill.PlanChunks(len(tokens), ps.ws.MaxTokens())
	var lastLogits []float32
	for ci, sp := range spans {
		isLast := (ci == len(spans)-1)
		lg, err := e.prefillSingleChunk(ps, st, tokens[sp.Start:sp.End], computeLastLogits && isLast, espOn)
		if err != nil {
			return nil, fmt.Errorf("PrefillChunk[%d:%d]: %w", sp.Start, sp.End, err)
		}
		if isLast {
			lastLogits = lg
		}
	}
	return lastLogits, nil
}

func (e *Engine) prefillSingleChunk(ps *prefillState, st *SessionState, tokens []int32, computeLastLogits bool, espOn bool) ([]float32, error) {
	cfg := &e.Cfg
	ws := ps.ws
	T := len(tokens)
	basePos := st.Pos
	oldTokLen := len(st.Tokens)
	st.Tokens = append(st.Tokens, tokens...)

	prof := e.ProfilePrefill
	var t0 time.Time
	if prof != nil {
		prof.Chunks++
		prof.Tokens += T
		t0 = time.Now()
	}

	// 1. Parallel 12-thread IQ4_XS embedding decode -> ws.HHostR [T, 4, 2560]
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	const embWorkers = 12
	var embWG sync.WaitGroup
	embChunk := (T + embWorkers - 1) / embWorkers
	var embErr error
	var embErrOnce sync.Once
	for w := 0; w < embWorkers; w++ {
		s := w * embChunk
		if s >= T {
			break
		}
		en := s + embChunk
		if en > T {
			en = T
		}
		embWG.Add(1)
		go func(start, end int) {
			defer embWG.Done()
			var emb [2560]float32
			for t := start; t < end; t++ {
				embOff := uint64(tokens[t]) * embRB
				if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
					embErrOnce.Do(func() { embErr = err })
					return
				}
				tBase := t * cfg.HCD
				for c := 0; c < cfg.HC; c++ {
					copy(ws.HHostR[tBase+c*cfg.D:tBase+(c+1)*cfg.D], emb[:])
				}
			}
		}(s, en)
	}

	// 2. Launch async deduplicated 4-ring O_DIRECT io_uring PLE Shard 3 read IMMEDIATELY (overlapped with Emb + Layer 0!)
	type pleCompactRes struct {
		uniqRaw   []byte
		mapIdx    []uint32
		uniqCount int
		err       error
	}
	var pleCh chan pleCompactRes
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
		allRows := make([]uint64, T*16)
		for t := 0; t < T; t++ {
			r16 := e.pleHashRows(st.Tokens, oldTokLen+t)
			copy(allRows[t*16:(t+1)*16], r16[:])
		}
		pleCh = make(chan pleCompactRes, 1)
		go func() {
			uRaw, mIdx, uCnt, err := e.pleReader.ReadRowsCompact(allRows)
			pleCh <- pleCompactRes{uniqRaw: uRaw, mapIdx: mIdx, uniqCount: uCnt, err: err}
		}()
		defer func() {
			if pleCh != nil {
				<-pleCh
			}
		}()
	}

	embWG.Wait()
	if embErr != nil {
		return nil, embErr
	}
	if prof != nil {
		prof.EmbMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}

	// Upload initial embeddings HostR -> pure DEVICE_LOCAL ws.RFull via BDA CopyVec4 (28 GB/s)
	if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(e.cbA, "Prefill/EmbUpload", -1)
	}
	e.cmdCopyBytes(e.cbA, ws.HostR.BDA, ws.RFull.BDA, uint64(T*cfg.HCD*4))
	if e.GPUProf != nil {
		e.GPUProf.EndCB(e.cbA)
	}
	if err := e.vkCtx.EndCmd(e.cbA); err != nil {
		return nil, err
	}
	if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
		return nil, err
	}
	if e.GPUProf != nil {
		_ = e.GPUProf.Flush()
	}

	// 3. Process all 48 layers!
	// Precision policy (Section 5.2):
	//   - Layer 0: FP32 RFull (PLE runs at start of Layer 1 on FP32 RFull)
	//   - Layers 1..39: per-32-col 15-bit Q16 RQ16 & DmQ16 (in-register ESP compatible!)
	//   - Layers 40..47: FP32 RFull (Layer 40 Attn reads RQ16/DmQ16 and converts back to FP32 RFull!)
	for l := 0; l < cfg.BlockCount; l++ {
		gl := &e.layers[l]

		// --- Layer 1 PLE (compact PCIe transfer -> GPU IQ4_NL decode -> BF16 key/val -> GPU PLEApply+Commit) ---
		if gl.hasPLE {
			if prof != nil {
				t0 = time.Now()
			}
			var tPLECPU time.Time
			if e.GPUProf != nil {
				tPLECPU = time.Now()
			}
			res := <-pleCh
			pleCh = nil
			if res.err != nil {
				return nil, fmt.Errorf("PLE compact read: %w", res.err)
			}
			// Stage compact raw IQ4_NL + mapIdx into ws.HostR (40 KB/tok >> 1.5 KB/tok -> 0 extra VRAM!)
			rawBytes := align64(uint64(len(res.uniqRaw)))
			copy(ws.HHostRBytes[:len(res.uniqRaw)], res.uniqRaw)
			mapDst := unsafe.Slice((*uint32)(unsafe.Pointer(&ws.HHostRBytes[rawBytes])), len(res.mapIdx))
			copy(mapDst, res.mapIdx)
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Prefill/PLE", "IORingWait+Stage", float64(time.Since(tPLECPU).Microseconds()))
			}

			if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				e.GPUProf.BeginCB(e.cbA, "Prefill/PLE", l)
			}
			// Flush Layer 0 MoE PrevOut into RFull (FP32, DoNorm=0, HasPrev=1)
			pcFlush := spirv.PrefillHCWriteNormPushConst{
				RFullAddr: ws.RFull.BDA, PrevOutAddr: ws.PrevOut.BDA, PrevInjAddr: ws.PrevInj.BDA,
				T: uint32(T), Flags: 1, // HasPrev=1, DoNorm=0, F32
			}
			e.vkCtx.CmdBindDispatch(e.cbA, ps.pHCWriteNormQ16, unsafe.Pointer(&pcFlush), uint32(unsafe.Sizeof(pcFlush)), 4, uint32(T), 1)
			// Decode compact IQ4_NL -> ws.X [T, 2560] directly on GPU!
			pcDec := spirv.PLEDecodePushConst{
				UniqRawAddr: ws.HostR.BDA,
				MapIdxAddr:  ws.HostR.BDA + rawBytes,
				LutAddr:     e.lutIQ4BDA,
				OutAddr:     ws.X.BDA,
				T:           uint32(T),
			}
			e.vkCtx.CmdBindDispatch(e.cbA, ps.pPLEDecode, unsafe.Pointer(&pcDec), uint32(unsafe.Sizeof(pcDec)), uint32(T), 1, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			// Convert PLE decoded embedding ws.X [T, 2560] -> ws.XFP16 -> 10-bit FP16 pleKey & pleValue!
			e.cmdConvertF16Safe(e.cbA, ps, ws.X.BDA, ws.XFP16.BDA, T, cfg.D)
			e.vkCtx.CmdBarrierCompute(e.cbA)
			e.cmdPrefillDense(e.cbA, ps, gl.pleKey, ws.X.BDA, ws.XFP16.BDA, ws.Buf12K.BDA, T, 0)
			e.cmdPrefillDense(e.cbA, ps, gl.pleValue, ws.X.BDA, ws.XFP16.BDA, ws.PrevOut.BDA, T, 0)

			// Apply GPU PLEApplyBatch + PLECommit in 16-token slices (zero extra VRAM; uses existing st.plePendingBuf!)
			for tOff := 0; tOff < T; tOff += MaxBatchT {
				bt := T - tOff
				if bt > MaxBatchT {
					bt = MaxBatchT
				}
				pcPLE := spirv.PLEBatchPushConst{
					RAddr:        ws.RFull.BDA + uint64(tOff)*uint64(cfg.HCD)*4,
					KeyAddr:      ws.Buf12K.BDA + uint64(tOff)*uint64(cfg.HCD)*4,
					ValAddr:      ws.PrevOut.BDA + uint64(tOff)*uint64(cfg.D)*4,
					NormKeyAddr:  gl.pleNormKeyGPU,
					NormQAddr:    gl.pleNormQueryGPU,
					NormConvAddr: gl.pleNormConvGPU,
					ConvWAddr:    gl.pleConv1DGPU,
					HistAddr:     st.pleConvHistBuf.BDA,
					PendingAddr:  st.plePendingBuf.BDA,
					BatchT:       uint32(bt),
				}
				e.vkCtx.CmdBindDispatch(e.cbA, e.pipePLEApply, unsafe.Pointer(&pcPLE), uint32(unsafe.Sizeof(pcPLE)), 4, 1, 1)
				e.vkCtx.CmdBarrierCompute(e.cbA)
				e.vkCtx.CmdBindDispatch(e.cbA, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint32(unsafe.Sizeof(pcPLE)), uint32(cfg.HCD/128), 1, 1)
				e.vkCtx.CmdBarrierCompute(e.cbA)
			}
			if e.GPUProf != nil {
				e.GPUProf.EndCB(e.cbA)
			}
			if err := e.vkCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				_ = e.GPUProf.Flush()
			}
			if prof != nil {
				prof.PLEMS += float64(time.Since(t0).Microseconds()) / 1000.0
			}
		}

		// Determine Q16 flags for this layer's Attn & FFN HC passes
		hasPrevAttn := (l > 0 && !gl.hasPLE)
		useQ16InAttn := (l >= 2 && l <= 40)
		useQ16OutAttn := (l >= 1 && l <= 39)
		prevIsQ16Attn := (l >= 2 && l <= 40)
		espLayerAttn := l - 1
		if !hasPrevAttn {
			espLayerAttn = -1
		}
		useQ16FFN := (l >= 1 && l <= 39)

		// --- Mixer (GDN or QSA) + HC_FFN + Router + Shared Expert ---
		if !gl.isQSA {
			if prof != nil {
				t0 = time.Now()
			}
			if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				e.GPUProf.BeginCB(e.cbA, "Prefill/GDN_HC", l)
			}
			// 1. HC_Attn Read (with in-register ESP for layer l-1!) -> ws.X [T, 2560]
			e.cmdPrefillHCRead(e.cbA, ps, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject,
				hasPrevAttn, useQ16InAttn, useQ16OutAttn, prevIsQ16Attn, espLayerAttn, espOn)

			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/GDN_Proj", l)
			}
			// 2. ssmAlpha + ssmBeta (10-bit FP16!) + attnQKV (Q8_0 XCACHE FP16 -> Buf12K) + attnGate (Q6_K XCACHE FP16 -> Buf6K)!
			e.cmdPrefillDense(e.cbA, ps, gl.ssmAlpha, ws.X.BDA, ws.XFP16.BDA, ws.Alpha.BDA, T, 0)
			e.cmdPrefillDense(e.cbA, ps, gl.ssmBeta, ws.X.BDA, ws.XFP16.BDA, ws.Beta.BDA, T, 0)
			e.cmdPrefillDense(e.cbA, ps, gl.attnQKV, ws.X.BDA, ws.XFP16.BDA, ws.Buf12K.BDA, T, 0)
			e.cmdPrefillDense(e.cbA, ps, gl.attnGate, ws.X.BDA, ws.XFP16.BDA, ws.Buf6K.BDA, T, 0)

			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/GDN_Scan", l)
			}
			// 4. Parallel GDN Conv1D (Buf12K -> Buf10K) + HistUpdate + L2Norm + 192-WG Zero-Barrier GDN Scan + Parallel OutNorm -> Buf12K!
			pcConv := spirv.PrefillGDNConvPushConst{
				QKVInAddr: ws.Buf12K.BDA, QKVOutAddr: ws.Buf10K.BDA,
				HistAddr: st.gdnHistBufs[l].BDA, WeightAddr: gl.ssmConv1D, T: uint32(T),
			}
			e.vkCtx.CmdBindDispatch(e.cbA, ps.pGDNConv, unsafe.Pointer(&pcConv), uint32(unsafe.Sizeof(pcConv)), uint32(cfg.HCD/128), uint32(T), 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)
			e.vkCtx.CmdBindDispatch(e.cbA, ps.pGDNConvHist, unsafe.Pointer(&pcConv), uint32(unsafe.Sizeof(pcConv)), uint32(cfg.HCD/128), 1, 1)
			var pcL2 struct {
				Addr uint64
				Pad0 uint32
				Pad1 uint32
			}
			pcL2.Addr = ws.Buf10K.BDA
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeGDNL2Batch, unsafe.Pointer(&pcL2), 16, 32, uint32(T), 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			pcScan := spirv.GDNRecurrenceBatchPushConst{
				QKVAddr: ws.Buf10K.BDA, ZAddr: ws.Buf6K.BDA,
				AlphaAddr: ws.Alpha.BDA, BetaAddr: ws.Beta.BDA,
				DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA, NormWAddr: gl.ssmNorm,
				StateAddr: st.gdnStateBufs[l].BDA, OutAddr: ws.Buf12K.BDA,
				BatchT: uint32(T), CommitMode: 1,
			}
			e.vkCtx.CmdBindDispatch(e.cbA, ps.pGDNScan, unsafe.Pointer(&pcScan), uint32(unsafe.Sizeof(pcScan)), uint32(cfg.SSMTimeRank), 4, 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)
			e.vkCtx.CmdBindDispatch(e.cbA, ps.pGDNOutNorm, unsafe.Pointer(&pcScan), uint32(unsafe.Sizeof(pcScan)), uint32(cfg.SSMTimeRank), uint32(T), 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			// 5. ssmOut (K=6144 10-bit FP16 F16X -> PrevOut [T, 2560]; convert GDNOut into aliased Buf10K!)
			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/GDN_SSMOut", l)
			}
			e.cmdConvertF16Safe(e.cbA, ps, ws.Buf12K.BDA, ws.Buf10K.BDA, T, int(gl.ssmOut.cols))
			e.vkCtx.CmdBarrierCompute(e.cbA)
			e.cmdPrefillDense(e.cbA, ps, gl.ssmOut, ws.Buf12K.BDA, ws.Buf10K.BDA, ws.PrevOut.BDA, T, 0)

			// 6. HC_FFN Read + Router (BF16-protected!) + XFP8 + Shared Expert in the SAME CommandBuffer!
			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/FFNPrep", l)
			}
			e.recordPrefillFFNPrep(e.cbA, ps, gl, T, useQ16FFN)

			if e.GPUProf != nil {
				e.GPUProf.EndCB(e.cbA)
			}
			if err := e.vkCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				_ = e.GPUProf.Flush()
			}
			if prof != nil {
				prof.GDNMS += float64(time.Since(t0).Microseconds()) / 1000.0
			}
		} else {
			if prof != nil {
				t0 = time.Now()
			}
			shortCtx := (basePos + T) <= (cfg.IdxTopK + cfg.CompressRatio - 1)
			// Offsets inside ws.Buf10K for QSA small projections (freed after QSANormRoPEKVBatch, then aliased for Sel & Widths!):
			kCurBDA := ws.Buf10K.BDA
			vCurBDA := kCurBDA + align64(uint64(T)*512*4)
			selBDA := ws.Buf10K.BDA
			widthsBDA := selBDA + align64(uint64(T)*prefill.QSASelStride*4)

			if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				e.GPUProf.BeginCB(e.cbA, "Prefill/QSA_HC", l)
			}
			e.cmdPrefillHCRead(e.cbA, ps, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject,
				hasPrevAttn, useQ16InAttn, useQ16OutAttn, prevIsQ16Attn, espLayerAttn, espOn)

			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/QSA_Proj", l)
			}
			// idxQ/idxK (10-bit FP16!) + attnQ/K/V (Q6_K XCACHE FP16!)
			e.cmdPrefillDense(e.cbA, ps, gl.idxKProj, ws.X.BDA, ws.XFP16.BDA, ws.HostIdxK.BDA, T, 0)
			if !shortCtx {
				e.cmdPrefillDense(e.cbA, ps, gl.idxQProj, ws.X.BDA, ws.XFP16.BDA, ws.HostIdxQ.BDA, T, 0)
			}
			e.cmdPrefillDense(e.cbA, ps, gl.attnQ, ws.X.BDA, ws.XFP16.BDA, ws.Buf12K.BDA, T, 0)
			e.cmdPrefillDense(e.cbA, ps, gl.attnK, ws.X.BDA, ws.XFP16.BDA, kCurBDA, T, 0)
			e.cmdPrefillDense(e.cbA, ps, gl.attnV, ws.X.BDA, ws.XFP16.BDA, vCurBDA, T, 0)

			// QSANormRoPEKVBatch: Q/K RMSNorm + partial RoPE + INT8 KV Cache write!
			pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
				QFullAddr: ws.Buf12K.BDA, KInAddr: kCurBDA, VInAddr: vCurBDA,
				QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
				KCacheAddr: st.qsaKCache[l].BDA, VCacheAddr: st.qsaVCache[l].BDA,
				KScaleAddr: st.qsaKScale[l].BDA, VScaleAddr: st.qsaVScale[l].BDA,
				BasePos: uint32(basePos), ResidentCells: uint32(st.residentCells),
			}
			e.vkCtx.CmdBindDispatch(e.cbA, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), uint32(T), 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)

			if shortCtx {
				if e.GPUProf != nil {
					e.GPUProf.SetScope("Prefill/QSA_Attn", l)
				}
				// 0-ULP Short-Circuit: fuse QSATopKSelect + 12:1 GQA CoopMatrix QSA + attnOutput + HC_FFN + Router into ONE submit!
				pcSel := spirv.QSAScorerPushConst{
					SelAddr: selBDA, WidthsAddr: widthsBDA,
					BasePos: uint32(basePos), T: uint32(T),
					ResidentCells: uint32(st.residentCells), SelStride: prefill.QSASelStride,
					TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio),
				}
				e.vkCtx.CmdBindDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSel), uint32(unsafe.Sizeof(pcSel)), uint32(T), 1, 1)
				e.vkCtx.CmdBarrierCompute(e.cbA)
				e.recordPrefillQSAPart2(e.cbA, ps, st, l, gl, T, selBDA, widthsBDA, useQ16FFN)
			}

			if e.GPUProf != nil {
				e.GPUProf.EndCB(e.cbA)
			}
			if err := e.vkCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
				return nil, err
			}
			if e.GPUProf != nil {
				_ = e.GPUProf.Flush()
			}
			if prof != nil {
				prof.QSAMS += float64(time.Since(t0).Microseconds()) / 1000.0
				t0 = time.Now()
			}

			// Update host Block Indexer state seamlessly so Decode after Prefill is 100% continuous!
			var tIdxCPU time.Time
			if e.GPUProf != nil {
				tIdxCPU = time.Now()
			}
			e.updateQSAIndexerChunk(st, l, gl, ws, basePos, T, !shortCtx)
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Prefill/QSA", "IndexerCPU", float64(time.Since(tIdxCPU).Microseconds()))
			}
			if prof != nil {
				prof.QSAIdxMS += float64(time.Since(t0).Microseconds()) / 1000.0
			}

			if !shortCtx {
				if prof != nil {
					t0 = time.Now()
				}
				nBlocks := len(st.idxPooled[l])
				if err := ws.EnsureQSAScoreBuffers(nBlocks); err != nil {
					return nil, err
				}
				// Copy pooled K blocks into HOST_CACHED QSAPooledK BDA buffer
				for b := 0; b < nBlocks; b++ {
					copy(ws.HQSAPooledK[b*cfg.IdxKeyDim:(b+1)*cfg.IdxKeyDim], st.idxPooled[l][b])
				}

				if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
					return nil, err
				}
				if e.GPUProf != nil {
					e.GPUProf.BeginCB(e.cbA, "Prefill/QSA_Score", l)
				}
				// Score & Top-K in QSAScoreBatch (256) token slices so QSAScores VRAM stays <= 32 MiB even at 128K!
				for tOff := 0; tOff < T; tOff += prefill.QSAScoreBatch {
					bt := T - tOff
					if bt > prefill.QSAScoreBatch {
						bt = prefill.QSAScoreBatch
					}
					pcSc := spirv.QSAScorerPushConst{
						IdxQAddr:      ws.HostIdxQ.BDA + uint64(tOff)*uint64(cfg.IdxHeads*cfg.IdxKeyDim)*4,
						PooledKAddr:   ws.QSAPooledK.BDA,
						ScoresAddr:    ws.QSAScores.BDA,
						GroupMaxAddr:  ws.QSAGroupMax.BDA,
						SelAddr:       selBDA + uint64(tOff)*prefill.QSASelStride*4,
						WidthsAddr:    widthsBDA + uint64(tOff)*4,
						BasePos:       uint32(basePos + tOff),
						T:             uint32(bt),
						NBlocks:       uint32(nBlocks),
						ResidentCells: uint32(st.residentCells),
						SelStride:     prefill.QSASelStride,
						TopKBlocks:    uint32(cfg.IdxTopK / cfg.CompressRatio),
					}
					if basePos+tOff+bt > cfg.IdxTopK+cfg.CompressRatio-1 && nBlocks > 0 {
						e.vkCtx.CmdBindDispatch(e.cbA, ps.pQSAScorer, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), uint32((nBlocks+7)/8), uint32(bt), 1)
						e.vkCtx.CmdBarrierCompute(e.cbA)
					}
					e.vkCtx.CmdBindDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSc), uint32(unsafe.Sizeof(pcSc)), uint32(bt), 1, 1)
					e.vkCtx.CmdBarrierCompute(e.cbA)
				}
				if e.GPUProf != nil {
					e.GPUProf.SetScope("Prefill/QSA_Attn", l)
				}
				e.recordPrefillQSAPart2(e.cbA, ps, st, l, gl, T, selBDA, widthsBDA, useQ16FFN)
				if e.GPUProf != nil {
					e.GPUProf.EndCB(e.cbA)
				}
				if err := e.vkCtx.EndCmd(e.cbA); err != nil {
					return nil, err
				}
				if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
					return nil, err
				}
				if e.GPUProf != nil {
					_ = e.GPUProf.Flush()
				}
				if prof != nil {
					prof.QSAMS += float64(time.Since(t0).Microseconds()) / 1000.0
				}
			}
		}

		// --- Routed MoE: Parallel Router Top-10 -> 8-Way Concurrent FP16 CoopMatrix + 12t ReBAR Stream Overlap ---
		if err := e.runPrefillMoELayer(ps, l, T, l >= 1 && l <= 39); err != nil {
			return nil, fmt.Errorf("layer %d MoE: %w", l, err)
		}
	}

	st.Pos += T

	// 4. Final Layer-47 flush -> RFull + MTP KV population + Last-token Logits (600 GB/s Q6_K!)
	if prof != nil {
		t0 = time.Now()
	}
	needMTP := (e.mtp != nil && !e.disableSpeculative)
	if computeLastLogits || needMTP {
		if err := e.vkCtx.BeginCmd(e.cbA, vk.CmdUsageOneTime); err != nil {
			return nil, err
		}
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbA, "Prefill/LMHead", -1)
		}
		if needMTP {
			// Flush all T tokens' Layer 47 PrevOut + ESP(47) into ws.RFull -> copy to HostR for MTP KV population!
			var fl uint32 = 1 // HasPrev=1, DoNorm=0, F32
			var espAddr uint64
			var espSc float32
			if espOn && e.espLoaded && e.espDirs[cfg.BlockCount-1] != 0 {
				espAddr = e.espDirs[cfg.BlockCount-1]
				espSc = e.espScales[cfg.BlockCount-1]
				fl |= 32
			}
			pcFl := spirv.PrefillHCWriteNormPushConst{
				RFullAddr: ws.RFull.BDA, PrevOutAddr: ws.PrevOut.BDA, PrevInjAddr: ws.PrevInj.BDA,
				ESPDirAddr: espAddr, ESPScale: espSc, T: uint32(T), Flags: fl,
			}
			e.vkCtx.CmdBindDispatch(e.cbA, ps.pHCWriteNormQ16, unsafe.Pointer(&pcFl), uint32(unsafe.Sizeof(pcFl)), 4, uint32(T), 1)
			e.vkCtx.CmdBarrierCompute(e.cbA)
			e.cmdCopyBytes(e.cbA, ws.RFull.BDA, ws.HostR.BDA, uint64(T*cfg.HCD*4))
			if computeLastLogits {
				// Copy last token's already-flushed R into e.scR -> run T=1 output_hc collapse + output.weight!
				lastRByteOff := uint64(T-1) * uint64(cfg.HCD) * 4
				e.cmdCopyBytes(e.cbA, ws.RFull.BDA+lastRByteOff, e.scR.BDA, uint64(cfg.HCD*4))
				e.vkCtx.CmdBarrierCompute(e.cbA)
				e.recordHCReadBatch(e.cbA, 1, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 0, false, -1)
				e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.BDA, e.scLogits.BDA, 1, 1.0, 0)
			}
		} else {
			// Fast path (no MTP): copy ONLY last token's (RFull, PrevOut, PrevInj) -> e.scR/scPrevOut/scPrevInj + T=1 output!
			if espOn && e.espLoaded {
				e.hESPFlag[0] = 1
			} else {
				e.hESPFlag[0] = 0
			}
			e.cmdCopyBytes(e.cbA, ws.RFull.BDA+uint64(T-1)*uint64(cfg.HCD)*4, e.scR.BDA, uint64(cfg.HCD*4))
			e.cmdCopyBytes(e.cbA, ws.PrevOut.BDA+uint64(T-1)*uint64(cfg.D)*4, e.scPrevOut.BDA, uint64(cfg.D*4))
			e.cmdCopyBytes(e.cbA, ws.PrevInj.BDA+uint64(T-1)*4*4, e.scPrevInj.BDA, 16)
			e.vkCtx.CmdBarrierCompute(e.cbA)
			e.recordHCReadBatch(e.cbA, 1, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 1, false, cfg.BlockCount-1)
			e.cmdCopyF32(e.cbA, e.scR.BDA, e.scRHost.BDA, cfg.HCD)
			e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.BDA, e.scLogits.BDA, 1, 1.0, 0)
		}
		if e.GPUProf != nil {
			e.GPUProf.EndCB(e.cbA)
		}
		if err := e.vkCtx.EndCmd(e.cbA); err != nil {
			return nil, err
		}
		if err := e.vkCtx.SubmitAndWait(0, e.cbA); err != nil {
			return nil, err
		}
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}

		if needMTP {
			// Populate MTP KV cache for (tokens[t+1], R_48[t]) across this chunk (batched in MaxBatchT slices)
			if basePos > 0 && len(st.LastR) >= cfg.HCD {
				_ = e.mtp.PopulateKV(tokens[0], st.LastR[:cfg.HCD], basePos-1)
			}
			for tOff := 0; tOff < T-1; tOff += MaxBatchT {
				bt := (T - 1) - tOff
				if bt > MaxBatchT {
					bt = MaxBatchT
				}
				_ = e.mtp.PopulateKVBatch(tokens[tOff+1:tOff+1+bt], ws.HHostR[tOff*cfg.HCD:(tOff+bt)*cfg.HCD], basePos+tOff)
			}
			copy(st.LastR[:cfg.HCD], ws.HHostR[(T-1)*cfg.HCD:T*cfg.HCD])
		} else {
			copy(st.LastR[:cfg.HCD], e.hR[:cfg.HCD])
		}
	}
	if prof != nil {
		prof.LMHeadMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}

	if !computeLastLogits {
		return nil, nil
	}
	out := make([]float32, cfg.VocabSize)
	copy(out, e.hLogits[:cfg.VocabSize])
	return out, nil
}

func (e *Engine) recordPrefillQSAPart2(cb *vk.CommandBuffer, ps *prefillState, st *SessionState, l int, gl *gpuLayer, T int, selBDA, widthsBDA uint64, useQ16FFN bool) {
	cfg := &e.Cfg
	ws := ps.ws

	// 12:1 GQA INT8/UINT8 CoopMatrix QSA Attention (Buf12K QFull -> Buf6K QSAOut)
	pcAttn := spirv.QSAAttentionBatchPushConst{
		QFullAddr: ws.Buf12K.BDA,
		KCacheAddr: st.qsaKCache[l].BDA, VCacheAddr: st.qsaVCache[l].BDA,
		KScaleAddr: st.qsaKScale[l].BDA, VScaleAddr: st.qsaVScale[l].BDA,
		SelAddr: selBDA, WidthsAddr: widthsBDA, OutAddr: ws.Buf6K.BDA,
		SelStride: prefill.QSASelStride,
	}
	e.vkCtx.CmdBindDispatch(cb, ps.pQSAAttn, unsafe.Pointer(&pcAttn), uint32(unsafe.Sizeof(pcAttn)), uint32(cfg.NHeadKV), uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)

	// attnOutput (K=6144 10-bit FP16 F16X -> PrevOut [T, 2560]; convert Buf6K into aliased Buf10K!)
	e.cmdConvertF16Safe(cb, ps, ws.Buf6K.BDA, ws.Buf10K.BDA, T, int(gl.attnOutput.cols))
	e.vkCtx.CmdBarrierCompute(cb)
	e.cmdPrefillDense(cb, ps, gl.attnOutput, ws.Buf6K.BDA, ws.Buf10K.BDA, ws.PrevOut.BDA, T, 0)

	// HC_FFN + Router + XCACHE + Shared Expert!
	e.recordPrefillFFNPrep(cb, ps, gl, T, useQ16FFN)
}

func (e *Engine) recordPrefillFFNPrep(cb *vk.CommandBuffer, ps *prefillState, gl *gpuLayer, T int, useQ16 bool) {
	cfg := &e.Cfg
	ws := ps.ws

	// 1. HC_FFN Read (PrevOut is F32 mixer output; no ESP at FFN!) -> ws.X [T, 2560] + XCACHE ws.XFP16!
	e.cmdPrefillHCRead(cb, ps, T, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject,
		true, useQ16, useQ16, false, -1, false)

	// 2. Parallel: Router (10-bit FP16-protected!) + Shared Gate Dot + Shared Expert (10-bit FP16 F16X, aliased inside Buf12K)!
	pcRtr := spirv.PrefillGemmPushConst{
		XAddr: ws.X.BDA, WAddr: gl.ffnGateInp.bda, YAddr: ws.Router.BDA,
		M: uint32(T), N: gl.ffnGateInp.rows, K: gl.ffnGateInp.cols, Scale: 1.0,
	}
	e.vkCtx.CmdBindDispatch(cb, ps.pGemmFP16F32W, unsafe.Pointer(&pcRtr), uint32(unsafe.Sizeof(pcRtr)), (gl.ffnGateInp.rows+63)/64, uint32((T+63)/64), 1)

	pcDot := spirv.MoEBucketOpPushConst{
		SrcAddr: ws.X.BDA, Src2Addr: gl.ffnGateInpShexpGPU.bda, DstAddr: ws.ShDot.BDA,
		Count: uint32(T), Cols: uint32(cfg.D),
	}
	e.vkCtx.CmdBindDispatch(cb, ps.pDotRowF32, unsafe.Pointer(&pcDot), uint32(unsafe.Sizeof(pcDot)), uint32(T), 1, 1)

	// 3. Shared Expert: aliased in Buf12K (ShGate + ShUp + ShFP16) -> 10-bit FP16 F16X -> PrevOut *= sigmoid(ShDot)!
	shGateBDA := ws.Buf12K.BDA
	shUpBDA := shGateBDA + align64(uint64(T)*uint64(cfg.SharedFFNDim)*4)
	shF16BDA := shUpBDA + align64(uint64(T)*uint64(cfg.SharedFFNDim)*4)
	e.cmdPrefillDense(cb, ps, gl.ffnGateShexp, ws.X.BDA, ws.XFP16.BDA, shGateBDA, T, 0)
	e.cmdPrefillDense(cb, ps, gl.ffnUpShexp, ws.X.BDA, ws.XFP16.BDA, shUpBDA, T, 0)
	e.cmdSwiGLUFP16Safe(cb, ps, shGateBDA, shUpBDA, shF16BDA, T, cfg.SharedFFNDim)
	e.vkCtx.CmdBarrierCompute(cb)
	e.cmdPrefillDense(cb, ps, gl.ffnDownShexp, shGateBDA, shF16BDA, ws.PrevOut.BDA, T, 0)

	pcScSh := spirv.MoEBucketOpPushConst{SrcAddr: ws.PrevOut.BDA, Src2Addr: ws.ShDot.BDA, Count: uint32(T), Cols: uint32(cfg.D)}
	e.vkCtx.CmdBindDispatch(cb, ps.pScaleSh, unsafe.Pointer(&pcScSh), uint32(unsafe.Sizeof(pcScSh)), uint32((cfg.D+127)/128), uint32(T), 1)

	// 4. Per-256-block dynamic INT8 quantization of X [T, 2560] -> aliased Buf6K (45 MiB -> fits in 64 MiB L3 Infinity Cache!)
	xS8BDA := ws.Buf6K.BDA
	xS8ScBDA := xS8BDA + align64(uint64(T)*uint64(cfg.D))
	pcQS8 := spirv.QuantPushConst{
		SrcAddr: ws.X.BDA, DstAddr: xS8BDA, ScaleAddr: xS8ScBDA,
		Rows: uint32(T), Cols: uint32(cfg.D),
	}
	gy := uint32(T)
	gz := uint32(1)
	if gy > 32768 {
		gy = 32768
		gz = uint32((T + 32767) / 32768)
	}
	e.vkCtx.CmdBindDispatch(cb, ps.pQuantBlk256S8, unsafe.Pointer(&pcQS8), uint32(unsafe.Sizeof(pcQS8)), uint32(cfg.D/256), gy, gz)
}

func (e *Engine) updateQSAIndexerChunk(st *SessionState, l int, gl *gpuLayer, ws *prefill.Workspace, basePos, T int, normIdxQ bool) {
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	// Flat-allocate raw K slab for this chunk (1 alloc instead of T=18,432 tiny heap allocs -> 0 GC pressure!)
	rawSlab := make([]float32, T*kd)
	copy(rawSlab, ws.HHostIdxK[:T*kd])
	if cap(st.idxKRaw[l]) < len(st.idxKRaw[l])+T {
		grown := make([][]float32, len(st.idxKRaw[l]), len(st.idxKRaw[l])+T)
		copy(grown, st.idxKRaw[l])
		st.idxKRaw[l] = grown
	}
	for t := 0; t < T; t++ {
		st.idxKRaw[l] = append(st.idxKRaw[l], rawSlab[t*kd:(t+1)*kd])
	}
	if basePos == 0 && T > 0 {
		rmsNormCPU(st.idxDead[l], rawSlab[:kd], gl.idxKNorm, cfg.RMSNormEps)
	}
	firstB := len(st.idxPooled[l])
	totalB := (basePos + T) / cfg.CompressRatio
	newB := totalB - firstB
	if newB > 0 {
		poolSlab := make([]float32, newB*kd)
		for i := 0; i < newB; i++ {
			st.idxPooled[l] = append(st.idxPooled[l], poolSlab[i*kd:(i+1)*kd])
		}
		// Parallel 12-thread mean-pool + RMSNorm + partial RoPE across all new 4-token blocks!
		const nW = 12
		bChunk := (newB + nW - 1) / nW
		var bwg sync.WaitGroup
		invR := float32(1.0 / float64(cfg.CompressRatio))
		for w := 0; w < nW; w++ {
			s := w * bChunk
			if s >= newB {
				break
			}
			en := s + bChunk
			if en > newB {
				en = newB
			}
			bwg.Add(1)
			go func(start, end int) {
				defer bwg.Done()
				var meanK [128]float32
				for bi := start; bi < end; bi++ {
					b := firstB + bi
					for d := 0; d < kd; d++ {
						meanK[d] = 0
					}
					for j := 0; j < cfg.CompressRatio; j++ {
						src := st.idxKRaw[l][b*cfg.CompressRatio+j]
						for d := 0; d < kd; d++ {
							meanK[d] += src[d]
						}
					}
					for d := 0; d < kd; d++ {
						meanK[d] *= invR
					}
					dst := st.idxPooled[l][b]
					rmsNormCPU(dst, meanK[:kd], gl.idxKNorm, cfg.RMSNormEps)
					applyPartialRoPECPU(dst, b*cfg.CompressRatio, cfg.RoPEDim, cfg.RoPEFreqBase)
				}
			}(s, en)
		}
		bwg.Wait()
	}

	if !normIdxQ {
		return
	}
	// Parallel 12-thread RMSNorm + partial RoPE on HostIdxQ[0..T-1] in-place!
	const nW = 12
	chunk := (T + nW - 1) / nW
	var wg sync.WaitGroup
	for w := 0; w < nW; w++ {
		s := w * chunk
		if s >= T {
			break
		}
		en := s + chunk
		if en > T {
			en = T
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			for t := start; t < end; t++ {
				pos := basePos + t
				qBase := t * cfg.IdxHeads * cfg.IdxKeyDim
				for ih := 0; ih < cfg.IdxHeads; ih++ {
					iq := ws.HHostIdxQ[qBase+ih*cfg.IdxKeyDim : qBase+(ih+1)*cfg.IdxKeyDim]
					rmsNormCPU(iq, iq, gl.idxQNorm, cfg.RMSNormEps)
					applyPartialRoPECPU(iq, pos, cfg.RoPEDim, cfg.RoPEFreqBase)
				}
			}
		}(s, en)
	}
	wg.Wait()
}

func (e *Engine) runPrefillMoELayer(ps *prefillState, l int, T int, compressDmQ16 bool) error {
	cfg := &e.Cfg
	ws := ps.ws
	prof := e.ProfilePrefill
	var t0 time.Time
	if prof != nil || e.GPUProf != nil {
		t0 = time.Now()
	}

	// 1. Parallel 12-thread Router Top-10 selection across T tokens (reusable scratch buffers, 0 GC allocs!)
	need10 := T * 10
	if cap(ps.topEID) < need10 {
		ps.topEID = make([]uint16, need10)
		ps.topWt = make([]float32, need10)
		ps.flatIdx = make([]uint32, need10)
		ps.flatWt = make([]float32, need10)
	}
	topEID := ps.topEID[:need10]
	topWt := ps.topWt[:need10]
	const nW = 12
	chunk := (T + nW - 1) / nW
	var wg sync.WaitGroup
	for w := 0; w < nW; w++ {
		s := w * chunk
		if s >= T {
			break
		}
		en := s + chunk
		if en > T {
			en = T
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			type topItem struct {
				id int
				v  float32
			}
			for t := start; t < end; t++ {
				rRow := ws.HRouter[t*cfg.ExpertCount : (t+1)*cfg.ExpertCount]
				var top10 [10]topItem
				for k := 0; k < 10; k++ {
					top10[k] = topItem{id: k, v: rRow[k]}
				}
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
				for k := 0; k < 9; k++ {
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
				for k := 0; k < 10; k++ {
					ev := math.Exp(float64(top10[k].v - maxR))
					topP[k] = ev
					sumTop += ev
				}
				base := t * 10
				for k := 0; k < 10; k++ {
					topEID[base+k] = uint16(top10[k].id)
					topWt[base+k] = float32(topP[k] / sumTop)
				}
			}
		}(s, en)
	}
	wg.Wait()

	// 2. Pack into 512 contiguous expert buckets + write-only burst to ReBAR!
	var bCnt [512]int
	for _, eid := range topEID {
		bCnt[eid]++
	}
	var bOff [512]int
	var bCur [512]int
	tot := 0
	for eid := 0; eid < 512; eid++ {
		bOff[eid] = tot
		bCur[eid] = tot
		tot += bCnt[eid]
	}
	flatIdx := ps.flatIdx[:tot]
	flatWt := ps.flatWt[:tot]
	for t := 0; t < T; t++ {
		base := t * 10
		for k := 0; k < 10; k++ {
			eid := topEID[base+k]
			pos := bCur[eid]
			bCur[eid] = pos + 1
			flatIdx[pos] = uint32(t)
			flatWt[pos] = topWt[base+k]
		}
	}
	copy(ws.HMoEBucketI[:tot], flatIdx)
	copy(ws.HMoEBucketW[:tot], flatWt)

	// 3. Classify active experts into VRAM-resident vs off-VRAM streaming list
	type vramJob struct {
		eid             int
		bdaG, bdaU, bdaD uint64
		gType, dType    gguf.TensorType
		off, cnt        int
	}
	vramJobs := make([]vramJob, 0, 512)
	offSrcs := make([]prefill.ExpertSource, 0, 512)
	offMeta := make([]struct {
		gType, dType gguf.TensorType
		off, cnt     int
	}, 0, 512)

	var vramHits, offHits int64
	e.locMu.RLock()
	for eid := 0; eid < cfg.ExpertCount; eid++ {
		cnt := bCnt[eid]
		if cnt == 0 {
			continue
		}
		loc := &e.expertLocs[l*cfg.ExpertCount+eid]
		if loc.Tier == TierVRAM {
			vramJobs = append(vramJobs, vramJob{
				eid: eid, bdaG: loc.BDAGate, bdaU: loc.BDAUp, bdaD: loc.BDADown,
				gType: loc.GateType, dType: loc.DownType, off: bOff[eid], cnt: cnt,
			})
			vramHits += int64(cnt)
		} else {
			offSrcs = append(offSrcs, prefill.ExpertSource{
				ExpertID: eid,
				GatePtr:  loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
				GateSize: loc.GateSize, UpSize: loc.UpSize, DownSize: loc.DownSize,
			})
			offMeta = append(offMeta, struct {
				gType, dType gguf.TensorType
				off, cnt     int
			}{gType: loc.GateType, dType: loc.DownType, off: bOff[eid], cnt: cnt})
			offHits += int64(cnt)
		}
	}
	e.locMu.RUnlock()
	e.Metrics.ExpertVRAMHits.Add(vramHits)
	e.Metrics.ExpertRAMMisses.Add(offHits)

	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Prefill/MoE", "Router+BucketCPU", float64(time.Since(t0).Microseconds()))
	}
	if prof != nil {
		prof.RouterMS += float64(time.Since(t0).Microseconds()) / 1000.0
		t0 = time.Now()
	}

	// Helper: Phase 9 Single-Dispatch Grouped On-The-Fly Fused S8xS8->S32 (396 TOPS) CoopMatrix MoE!
	// Eliminates separate Gather, DequantExpF16, Gate GEMM, Up GEMM, SwiGLU (~350K dispatches -> ~1,200/prefill!).
	// Zero extra VRAM: aliases Buf6K (XS8 + XSc + HidS8 + HidSc), Buf10K (HidF32), and Buf12K (MoEOutF32) while dead!
	type moeExecItem struct {
		bdaG, bdaU, bdaD uint64
		gType, dType     gguf.TensorType
		off, cnt         int
	}

	xS8BDA := ws.Buf6K.BDA
	xS8ScBDA := xS8BDA + align64(uint64(T)*uint64(cfg.D))
	hidS8Base := xS8ScBDA + align64(uint64(T)*uint64(cfg.D/256)*4)
	// Sub-batch capacity guaranteed safe inside Buf12K (MoEOutF32: 10240 B/row), Buf10K (HidF32: 2560 B/row), Buf6K (HidS8+Sc: 720 B/row):
	subBatchMaxTok := ws.MaxTokens() * 4
	if subBatchMaxTok < 4096 {
		subBatchMaxTok = 4096
	}
	if buf12Cap := int(ws.Buf12K.Size / uint64(cfg.D*4)); subBatchMaxTok > buf12Cap {
		subBatchMaxTok = buf12Cap
	}
	if buf10Cap := int(ws.Buf10K.Size / uint64(cfg.ExpertFFNDim*4)); subBatchMaxTok > buf10Cap {
		subBatchMaxTok = buf10Cap
	}
	if rem6K := ws.Buf6K.Size - (hidS8Base - ws.Buf6K.BDA); rem6K > 1024 {
		row6K := uint64(cfg.ExpertFFNDim) + uint64(cfg.ExpertFFNDim/32)*4
		if buf6Cap := int((rem6K - 256) / row6K); subBatchMaxTok > buf6Cap {
			subBatchMaxTok = buf6Cap
		}
	}
	hidS8BDA := hidS8Base
	hidScBDA := hidS8BDA + align64(uint64(subBatchMaxTok)*uint64(cfg.ExpertFFNDim))
	hidF32BDA := ws.Buf10K.BDA
	moeOutF32BDA := ws.Buf12K.BDA

	if len(ps.redMark) < T {
		ps.redMark = make([]int32, T)
		ps.redSlot = make([]int32, T)
	}
	if len(ps.redTokOff) < T*2 {
		ps.redTokOff = make([]uint32, T*2)
		ps.redUStart = make([]int32, T)
		ps.redUCnt = make([]int32, T)
		ps.redUCur = make([]int32, T)
	}
	if len(ps.redRow) < subBatchMaxTok {
		ps.redRow = make([]uint32, subBatchMaxTok)
		ps.redWt = make([]float32, subBatchMaxTok)
	}
	redTokBase := 0
	redEntBase := 0
	jobBase := 0
	tileBase := 0

	jobsReBAR := unsafe.Slice((*spirv.MoEGroupJob)(unsafe.Pointer(&ws.HMoEJobsBytes[0])), prefill.MoEGroupMaxJobs)

	recordExpertWave := func(cb *vk.CommandBuffer, items []moeExecItem) {
		if len(items) == 0 {
			return
		}
		type subJob struct {
			item   moeExecItem
			subOff int
			sc     int
			outOff int
		}
		var batch []subJob
		flushGroup := func(gType, dType gguf.TensorType, totTok int) {
			if len(batch) == 0 || totTok == 0 {
				return
			}
			nJobs := len(batch)
			// Build MoEGroupJob[] and MoETileMapEntry[] into dedicated non-overlapping ReBAR slices
			jStart := jobBase
			tStart := tileBase
			nTiles := 0
			for i, sj := range batch {
				jobsReBAR[jStart+i] = spirv.MoEGroupJob{
					BDAGate: sj.item.bdaG,
					BDAUp:   sj.item.bdaU,
					BDADown: sj.item.bdaD,
					TokOff:  uint32(sj.item.off + sj.subOff),
					TokCnt:  uint32(sj.sc),
					OutOff:  uint32(sj.outOff),
				}
				for m := 0; m < sj.sc; m += 128 {
					ws.HMoETilesU32[(tStart+nTiles)*2] = uint32(i)
					ws.HMoETilesU32[(tStart+nTiles)*2+1] = uint32(m)
					nTiles++
				}
			}
			jobBase += nJobs
			tileBase += nTiles

			jobsBDA := ws.MoEJobsBuf.BDA + uint64(jStart)*48
			tilesBDA := ws.MoETilesBuf.BDA + uint64(tStart)*8
			gL1, gL2 := e.lutFor(gType)
			dL1, _ := e.lutFor(dType)

			// 1. ONE dispatch: Grouped On-The-Fly Fused S8xS8->S32 Gate+Up+SwiGLU -> hidF32 (aliased Buf10K)!
			pcGU := spirv.GroupedFusedMoEPushConst{
				JobsAddr: jobsBDA, TileMapAddr: tilesBDA,
				XFP8Addr: xS8BDA, XScaleAddr: xS8ScBDA,
				BucketIdxAddr: ws.MoEBucketIdx.BDA, OutAddr: hidF32BDA,
				LutAddr: gL1, Lut2Addr: gL2,
				N: uint32(cfg.ExpertFFNDim), K: uint32(cfg.D),
				TotalMTiles: uint32(nTiles),
			}
			e.vkCtx.CmdBindDispatch(cb, ps.pFusedMoEGu[gType], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), uint32(cfg.ExpertFFNDim/32), uint32(nTiles), 1)
			e.vkCtx.CmdBarrierCompute(cb)

			// 2. ONE dispatch: Per-block (32 for IQ4_NL/Q5_0, 64 for Q2_0) S8 quantization of MoEHiddenF32 -> hidS8 + hidSc!
			pcQH := spirv.QuantPushConst{
				SrcAddr: hidF32BDA, DstAddr: hidS8BDA, ScaleAddr: hidScBDA,
				Rows: uint32(totTok), Cols: uint32(cfg.ExpertFFNDim),
			}
			qGY := uint32(totTok)
			qGZ := uint32(1)
			if qGY > 32768 {
				qGY = 32768
				qGZ = uint32((totTok + 32767) / 32768)
			}
			pQH := ps.pQuantBlk32S8
			qBlks := uint32(cfg.ExpertFFNDim / 32)
			if dType == gguf.TypeQ2_0 {
				pQH = ps.pQuantBlk64S8
				qBlks = uint32(cfg.ExpertFFNDim / 64)
			}
			e.vkCtx.CmdBindDispatch(cb, pQH, unsafe.Pointer(&pcQH), uint32(unsafe.Sizeof(pcQH)), qBlks, qGY, qGZ)
			e.vkCtx.CmdBarrierCompute(cb)

			// 3. ONE dispatch: Grouped On-The-Fly Fused S8xS8->S32 Down (0-ULP weight lossless!) -> moeOutF32 (aliased Buf12K)!
			pcDn := spirv.GroupedFusedMoEPushConst{
				JobsAddr: jobsBDA, TileMapAddr: tilesBDA,
				XFP8Addr: hidS8BDA, XScaleAddr: hidScBDA,
				OutAddr: moeOutF32BDA, LutAddr: dL1,
				N: uint32(cfg.D), K: uint32(cfg.ExpertFFNDim),
				TotalMTiles: uint32(nTiles),
			}
			e.vkCtx.CmdBindDispatch(cb, ps.pFusedMoEDn[dType], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), uint32(cfg.D/64), uint32(nTiles), 1)
			e.vkCtx.CmdBarrierCompute(cb)

			// 4. Build unique-token reduce table for this entire group -> ONE race-free MoEWaveReduce dispatch!
			var tRedCPU time.Time
			if e.GPUProf != nil {
				tRedCPU = time.Now()
			}
			ps.redGen++
			gen := ps.redGen
			if gen == 0 {
				clear(ps.redMark)
				ps.redGen = 1
				gen = 1
			}
			uCount := 0
			for _, sj := range batch {
				bStart := sj.item.off + sj.subOff
				for i := 0; i < sj.sc; i++ {
					tok := flatIdx[bStart+i]
					if ps.redMark[tok] != gen {
						ps.redMark[tok] = gen
						ps.redSlot[tok] = int32(uCount)
						ps.redTokOff[uCount*2] = tok
						ps.redUCnt[uCount] = 1
						uCount++
					} else {
						ps.redUCnt[ps.redSlot[tok]]++
					}
				}
			}
			acc := int32(0)
			for u := 0; u < uCount; u++ {
				cnt := ps.redUCnt[u]
				ps.redUStart[u] = acc
				ps.redUCur[u] = acc
				ps.redTokOff[u*2+1] = (uint32(acc) << 5) | uint32(cnt)
				acc += cnt
			}
			for _, sj := range batch {
				bStart := sj.item.off + sj.subOff
				for i := 0; i < sj.sc; i++ {
					tok := flatIdx[bStart+i]
					u := ps.redSlot[tok]
					pos := ps.redUCur[u]
					ps.redUCur[u] = pos + 1
					ps.redRow[pos] = uint32(sj.outOff + i)
					ps.redWt[pos] = flatWt[bStart+i]
				}
			}
			copy(ws.HMoERedTokOff[redTokBase*2:(redTokBase+uCount)*2], ps.redTokOff[:uCount*2])
			copy(ws.HMoERedRow[redEntBase:redEntBase+totTok], ps.redRow[:totTok])
			copy(ws.HMoERedWt[redEntBase:redEntBase+totTok], ps.redWt[:totTok])
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Prefill/MoE", "WaveRedTableCPU", float64(time.Since(tRedCPU).Microseconds()))
			}

			pcRed := spirv.MoEWaveReducePushConst{
				SrcAddr:    moeOutF32BDA,
				DstAddr:    ws.PrevOut.BDA,
				TokOffAddr: ws.MoERedTokOff.BDA + uint64(redTokBase)*8,
				RowAddr:    ws.MoERedRow.BDA + uint64(redEntBase)*4,
				WtAddr:     ws.MoERedWt.BDA + uint64(redEntBase)*4,
				UCount:     uint32(uCount),
				Cols:       uint32(cfg.D),
			}
			e.vkCtx.CmdBindDispatch(cb, ps.pWaveReduce, unsafe.Pointer(&pcRed), uint32(unsafe.Sizeof(pcRed)), uint32(((cfg.D/4)+127)/128), uint32(uCount), 1)
			e.vkCtx.CmdBarrierCompute(cb)
			redTokBase += uCount
			redEntBase += totTok
		}

		curG := items[0].gType
		curD := items[0].dType
		totTok := 0
		curTiles := 0
		for _, it := range items {
			for sub := 0; sub < it.cnt; sub += subBatchMaxTok {
				sc := it.cnt - sub
				if sc > subBatchMaxTok {
					sc = subBatchMaxTok
				}
				addTiles := (sc + 63) / 64
				if len(batch) > 0 && (it.gType != curG || it.dType != curD ||
					totTok+sc > subBatchMaxTok ||
					jobBase+len(batch)+1 > prefill.MoEGroupMaxJobs ||
					tileBase+curTiles+addTiles > prefill.MoEGroupMaxTiles) {
					flushGroup(curG, curD, totTok)
					batch = batch[:0]
					totTok = 0
					curTiles = 0
					curG = it.gType
					curD = it.dType
				}
				batch = append(batch, subJob{item: it, subOff: sub, sc: sc, outOff: totTok})
				totTok += sc
				curTiles += addTiles
			}
		}
		flushGroup(curG, curD, totTok)
	}

	appendQ16 := func(cb *vk.CommandBuffer) {
		if !compressDmQ16 {
			return
		}
		pcQ16 := spirv.Q16PushConst{
			F32Addr: ws.PrevOut.BDA, Q16Addr: ws.DmQ16.BDA, ScaleAddr: ws.DmQ16Scale.BDA,
			Rows: uint32(T), Cols: uint32(cfg.D),
		}
		e.vkCtx.CmdBindDispatch(cb, ps.pCompressQ16, unsafe.Pointer(&pcQ16), uint32(unsafe.Sizeof(pcQ16)), uint32(cfg.D/32), uint32(T), 1)
	}

	// 4. Execute VRAM-resident experts while OVERLAPPING 12-thread CPU->ReBAR streaming of off-VRAM experts!
	hasOff := len(offSrcs) > 0
	var firstRingSlots []prefill.RingSlotInfo
	halfRing := 0
	if hasOff && ps.ring != nil {
		halfRing = ps.ring.NumSlots() / 2
		if halfRing < 1 {
			halfRing = 1
		}
	}

	if len(vramJobs) > 0 {
		vItems := make([]moeExecItem, len(vramJobs))
		for i, j := range vramJobs {
			vItems[i] = moeExecItem{bdaG: j.bdaG, bdaU: j.bdaU, bdaD: j.bdaD, gType: j.gType, dType: j.dType, off: j.off, cnt: j.cnt}
		}
		if err := e.vkCtx.BeginCmd(e.cbB, vk.CmdUsageOneTime); err != nil {
			return err
		}
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbB, "Prefill/MoE_VRAM", l)
		}
		recordExpertWave(e.cbB, vItems)
		if !hasOff {
			appendQ16(e.cbB)
		}
		if e.GPUProf != nil {
			e.GPUProf.EndCB(e.cbB)
		}
		if err := e.vkCtx.EndCmd(e.cbB); err != nil {
			return err
		}
		if hasOff && ps.ring != nil {
			e.semSeq++
			sigVal := e.semSeq
			if err := e.vkCtx.SubmitTimeline(0, e.cbB, nil, 0, 0, e.semGPU, sigVal, vk.StageAllCommands); err != nil {
				return err
			}
			firstCnt := len(offSrcs)
			if firstCnt > halfRing {
				firstCnt = halfRing
			}
			var tStr time.Time
			if e.GPUProf != nil {
				tStr = time.Now()
			}
			firstRingSlots = ps.ring.StreamBatchParallel(offSrcs[:firstCnt], 0, 12)
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Prefill/MoE", "ReBAR_Stream12t", float64(time.Since(tStr).Microseconds()))
				tStr = time.Now()
			}
			if err := e.vkCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
				return err
			}
			if e.GPUProf != nil {
				e.GPUProf.RecordCPU("Prefill/MoE", "WaitGPU_AfterStream", float64(time.Since(tStr).Microseconds()))
				_ = e.GPUProf.Flush()
			}
		} else {
			if err := e.vkCtx.SubmitAndWait(0, e.cbB); err != nil {
				return err
			}
			if e.GPUProf != nil {
				_ = e.GPUProf.Flush()
			}
		}
	}

	// 5. Double-buffered half-ring execution of all off-VRAM experts (100% compute/transfer overlapped!)
	if hasOff {
		if ps.ring == nil {
			return fmt.Errorf("off-VRAM experts present (%d) but ReBARExpertRing is nil", len(offSrcs))
		}
		curStart := 0
		curSlots := firstRingSlots
		curHalf := 0
		if len(curSlots) == 0 {
			firstCnt := len(offSrcs)
			if firstCnt > halfRing {
				firstCnt = halfRing
			}
			curSlots = ps.ring.StreamBatchParallel(offSrcs[:firstCnt], 0, 12)
		}

		for curStart < len(offSrcs) {
			curCnt := len(curSlots)
			nextStart := curStart + curCnt
			isLastBatch := (nextStart >= len(offSrcs))

			cb := e.cbB
			if curHalf == 1 {
				cb = ps.cbMoE
			}
			bItems := make([]moeExecItem, curCnt)
			for i := 0; i < curCnt; i++ {
				m := offMeta[curStart+i]
				sl := curSlots[i]
				bItems[i] = moeExecItem{bdaG: sl.BDAGate, bdaU: sl.BDAUp, bdaD: sl.BDADown, gType: m.gType, dType: m.dType, off: m.off, cnt: m.cnt}
			}
			if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
				return err
			}
			if e.GPUProf != nil {
				e.GPUProf.BeginCB(cb, "Prefill/MoE_OffVRAM", l)
			}
			recordExpertWave(cb, bItems)
			if isLastBatch {
				appendQ16(cb)
			}
			if e.GPUProf != nil {
				e.GPUProf.EndCB(cb)
			}
			if err := e.vkCtx.EndCmd(cb); err != nil {
				return err
			}

			if !isLastBatch {
				// Submit batch curHalf asynchronously while 12 CPU threads populate the opposite ring half!
				e.semSeq++
				sigVal := e.semSeq
				if err := e.vkCtx.SubmitTimeline(0, cb, nil, 0, 0, e.semGPU, sigVal, vk.StageAllCommands); err != nil {
					return err
				}
				nextHalf := 1 - curHalf
				nextCnt := len(offSrcs) - nextStart
				if nextCnt > halfRing {
					nextCnt = halfRing
				}
				var tStr time.Time
				if e.GPUProf != nil {
					tStr = time.Now()
				}
				nextSlots := ps.ring.StreamBatchParallel(offSrcs[nextStart:nextStart+nextCnt], nextHalf*halfRing, 12)
				if e.GPUProf != nil {
					e.GPUProf.RecordCPU("Prefill/MoE", "ReBAR_Stream12t", float64(time.Since(tStr).Microseconds()))
					tStr = time.Now()
				}
				if err := e.vkCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
					return err
				}
				if e.GPUProf != nil {
					e.GPUProf.RecordCPU("Prefill/MoE", "WaitGPU_AfterStream", float64(time.Since(tStr).Microseconds()))
					_ = e.GPUProf.Flush()
				}
				curStart = nextStart
				curSlots = nextSlots
				curHalf = nextHalf
			} else {
				if err := e.vkCtx.SubmitAndWait(0, cb); err != nil {
					return err
				}
				if e.GPUProf != nil {
					_ = e.GPUProf.Flush()
				}
				break
			}
		}
	} else if len(vramJobs) == 0 && compressDmQ16 {
		if err := e.vkCtx.BeginCmd(e.cbB, vk.CmdUsageOneTime); err != nil {
			return err
		}
		appendQ16(e.cbB)
		if err := e.vkCtx.EndCmd(e.cbB); err != nil {
			return err
		}
		if err := e.vkCtx.SubmitAndWait(0, e.cbB); err != nil {
			return err
		}
	}

	if prof != nil {
		prof.MoEMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}
	return nil
}
