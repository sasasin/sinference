package engine

import (
	"fmt"
	"math"
	"os"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
)

const (
	megaNumWGs     uint32 = 192  // 192 resident WGs x 128 threads = 3 WGs/CU on R9700 (64 CUs, 100% deadlock-free!)
	routeOutStride uint64 = 3072 // per-layer MegaRouteOut stride (256B aligned, > sizeof(MegaRouteOut)=2832B)

	syncModeFast     = 0 // Default: 0-miss skips all GPURouter PCIe fences & pre-reads + packed 1-atomic doorbell + CP WAIT_REG_MEM + deferred adapt!
	syncModeIndirect = 1 // Experimental Plan A: GPU WaitCPUMiss CAS+Ack (SINFERENCE_SYNC_MODE=indirect)
	syncModeSparse   = 2 // Experimental Plan B: GPU WaitCPUMiss + sparse notify (SINFERENCE_SYNC_MODE=sparse)
	syncModeEvent    = 3 // Legacy Before: all 48 layers full PCIe fence + ReadySeq++ + per-layer RecordAccess (SINFERENCE_SYNC_MODE=event)
)

func (e *Engine) currentSyncMode() int {
	switch os.Getenv("SINFERENCE_SYNC_MODE") {
	case "event":
		return syncModeEvent
	case "indirect":
		return syncModeIndirect
	case "sparse":
		return syncModeSparse
	case "fast", "":
		return syncModeFast
	default:
		return syncModeFast
	}
}

// gttMaxExpertsForLayer returns the max unique GTT-pinned TierRAM experts promoted to GPU for layer l.
func (e *Engine) gttMaxExpertsForLayer(l, T int) uint32 {
	return 0
}

func (e *Engine) gttConfigKey() string {
	return ""
}

func (e *Engine) hasAnyGTTEnabled(T int) bool {
	return e.gttMaxExpertsForLayer(0, T) > 0
}

type megaState struct {
	pipeQSAHC           [4]*hsa.Kernel // T = 1..4 (legacy resident MegaHCRead)
	pipeQSAFFN          [4]*hsa.Kernel // T = 1..4 (legacy resident MegaFFNPrep)
	pipeHCDownSiLU      [6]*hsa.Kernel // T = 1..6 full-grid 320-WG (5 WGs/CU) pure-FP32 hc_down + SiLU!
	pipeHCUpMix         [8]*hsa.Kernel // T = 1..8 full-grid 640-WG (10 WGs/CU) LDS hc_up + HCMixUp!
	pipeHCUpMixHost     [8]*hsa.Kernel // T = 1..8 full-grid 640-WG LDS hc_up + HCMixUp + scXHost!
	pipeHCUpMixDyn      *hsa.Kernel    // T = 2..16 single-dispatch WMMA hc_up + HCMixUp!
	pipeHCUpMixHostDyn  *hsa.Kernel    // T = 2..16 single-dispatch WMMA hc_up + HCMixUp + scXHost!
	pipeRouterShDot     [8]*hsa.Kernel // T = 1..8 full-grid 512-WG Router + ShDot!
	pipeRouterShDotDyn  *hsa.Kernel    // T = 1..16 single-dispatch Router + ShDot!
	pipeShGateUp        [6]*hsa.Kernel // T = 1..6 full-grid 160-WG pure-FP32 LDS-tiled SharedGate+Up+SwiGLU!
	pipeShGateUpDyn     *hsa.Kernel    // T = 1..16 single-dispatch raw RDNA4 VOPD SharedGate+Up+SwiGLU!
	pipeHCWriteNormDown *hsa.Kernel    // T = 1..16 single-dispatch 64-WG fused HCWriteNorm+HCDownSiLU+HCInject!
	pipeConvL2          *hsa.Kernel    // zero-global-barrier fused GDNConv + GDNL2Norm!
	pipeGDNConvRec      *hsa.Kernel    // T = 1..16 fused GDNConvL2 + GDNRecurrenceBatch (3 barriers/tok)!
	pipeGPURoute        [8]*hsa.Kernel // T = 1..8 GPU Top-10 Router + VRAM Hit/Uniq Plan + Doorbell!
	pipeGPURouteDyn     *hsa.Kernel    // Dynamic T = 9..16 GPU Top-10 Router + Doorbell (WideSuffix!)
	pipeWaitCPUMiss     *hsa.Kernel    // Conditional indirect WaitCPUMiss (0-WG skip on 0-miss, CAS+Ack on >0-miss!)

	barBuf        *hsa.Buffer // 64 B pure DEVICE_LOCAL zero-initialized once
	gdnHCDescBuf  *hsa.Buffer // 36 GDN layers HC_attn descriptors
	gdnFFNDescBuf *hsa.Buffer // 36 GDN layers FFNPrep descriptors
	qsaHCDescBuf  *hsa.Buffer // 12 QSA layers + slot 12 = output_hc
	qsaFFNDescBuf *hsa.Buffer // 12 QSA layers FFNPrep descriptors

	// GPU-driven Router + Per-Layer Doorbell buffers (48 disjoint slots -> zero inter-layer overwrite in 1-CB chain!)
	expTableBuf      *hsa.Buffer            // 24,576 x 32 B ReBAR write-only mirror of expertLocs
	hExpTable        []isa.ExpertTableEntry // mapped ReBAR slice
	moeHdrBuf        *hsa.Buffer            // 64 B pure DEVICE_LOCAL MegaMoEHeader + VkDispatchIndirectCommands
	routeOutBuf      *hsa.Buffer            // 48 x 3072 B HOST_CACHED SysRAM MegaRouteOut (GPU->CPU Doorbell!)
	hRouteOut        [48]*isa.MegaRouteOut
	layerDoorbellSeq [48]uint32
	layerEv          [48]*hsa.Event // Per-layer host-to-GPU Event (layerEv[0] = PLE+L0 sync; layerEv[1..47] = fast/legacy miss sync)
	winSeqBuf        *hsa.Buffer    // 128 B HOST_CACHED: u32[0]=winSeq, u32[16]=sparseNotify, u32[17]=sparseMissCnt
	hWinSeq          []uint32
	cpuDoneSeqBuf    *hsa.Buffer // 48 x 128 B HOST_CACHED: [l*32]=CPU->GPU doneSeq, [l*32+16]=GPU->CPU ackSeq
	hCPUDoneSeq      []uint32
	winSeq           uint32 // Monotonic window sequence for WaitCPUMiss & sparse notify

	qsaLayerIdx []int // layer -> 0..11 for QSA (-1 for GDN)

	// Pre-recorded SIMULTANEOUS_USE full-layer command buffers (zero dynamic CB recording across ALL 48 layers + PLE + LMHead!):
	//   - preRecFullGDN[T-1][wm][gIdx]: 36 GDN layers (T=1..5 at startup, T=6..16 lazily on first hit)
	//   - preRecPLE[T-1][wm]: Layer 1 PLE (lazily recorded with QSA/LMHead)
	//   - preRecFullQSA[T-1][wm][qIdx]: 12 shortCtx QSA layers (uses live scLiveBasePos + scSelIdent + scIdxKRaw[qIdx]!)
	//   - preRecLMHead[T-1][wm][mode]: output_hc + CopyRHost + LMHead [+ ArgmaxS1/S2 | GPUSampleVerify] (mode 0=greedy, 1=full logits, 2=gpu sample/verify)
	preRecFullGDN             [MaxBatchT][2][36]*hsa.PM4Recorder
	preRecRecorded            [MaxBatchT]bool
	preRecPLE                 [MaxBatchT][2]*hsa.PM4Recorder
	preRecFullQSA             [MaxBatchT][2][12]*hsa.PM4Recorder
	preRecLMHead              [MaxBatchT][2][3]*hsa.PM4Recorder
	preRecQSARec              [MaxBatchT]bool
	preRecQSASysID            [MaxBatchT]uint64
	preRecLMHeadRec           [MaxBatchT][3]bool
	preRecChain47             [MaxBatchT][2][3]*hsa.PM4Recorder
	preRecChain47Rec          [MaxBatchT][3]bool
	preRecChain47SysID        [MaxBatchT][3]uint64
	preRecChain47SyncMode     [MaxBatchT][3]int
	preRecChain47GTTKey       [MaxBatchT][3]string
	preRecChain47Long         [MaxBatchT][3]*hsa.PM4Recorder
	preRecChain47LongRec      [MaxBatchT][3]bool
	preRecChain47LongSysID    [MaxBatchT][3]uint64
	preRecChain47LongIdxID    [MaxBatchT][3]uint64
	preRecChain47LongSyncMode [MaxBatchT][3]int
	preRecChain47LongGTTKey   [MaxBatchT][3]string
}

func (e *Engine) initMegakernel(sess *SessionState, uploader *StagingUploader) error {
	ms := &megaState{
		qsaLayerIdx: make([]int, e.Cfg.BlockCount),
	}
	qIdx := 0
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			ms.qsaLayerIdx[l] = qIdx
			qIdx++
		} else {
			ms.qsaLayerIdx[l] = -1
		}
	}

	var err error
	if ms.pipeConvL2, err = e.hsaCtx.LoadSpec(isa.GDNConvL2BatchSpec()); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("GDNConvL2Batch: %w", err)
	}
	e.registerPipeline(ms.pipeConvL2, "Mega_GDNConvL2")
	if ms.pipeGDNConvRec, err = e.hsaCtx.LoadSpec(isa.GDNConvRecurrenceBatchSpec()); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("GDNConvRecurrenceBatch: %w", err)
	}
	e.registerPipeline(ms.pipeGDNConvRec, "Mega_GDNConvRec")
	if ms.pipeHCWriteNormDown, err = e.hsaCtx.LoadSpec(isa.DecodeHCWriteNormDownInjDynSpec()); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("DecodeHCWriteNormDownInjDyn: %w", err)
	}
	e.registerPipeline(ms.pipeHCWriteNormDown, "Decode_HCWriteNormDownInj_Dyn")
	if ms.pipeShGateUpDyn, err = e.hsaCtx.LoadSpec(isa.DecodeSharedGateUpSwiGLUDynSpec()); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("DecodeSharedGateUpSwiGLUDyn: %w", err)
	}
	e.registerPipeline(ms.pipeShGateUpDyn, "Decode_ShGateUpSwi_Dyn")
	if ms.pipeGPURouteDyn, err = e.hsaCtx.LoadSpec(isa.GPURouterPlanSpec(0)); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("GPURouterPlan(dyn): %w", err)
	}
	e.registerPipeline(ms.pipeGPURouteDyn, "Mega_GPURouter_Dyn")
	if ms.pipeWaitCPUMiss, err = e.hsaCtx.LoadSpec(isa.WaitCPUMissSpec()); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("WaitCPUMiss: %w", err)
	}
	e.registerPipeline(ms.pipeWaitCPUMiss, "Mega_WaitCPUMiss")
	if ms.pipeHCUpMixDyn, err = e.hsaCtx.LoadSpec(isa.DecodeHCUpMixWMMADynSpec(false)); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("DecodeHCUpMixWMMADyn: %w", err)
	}
	e.registerPipeline(ms.pipeHCUpMixDyn, "Decode_HCUpMixWMMA_Dyn")
	if ms.pipeHCUpMixHostDyn, err = e.hsaCtx.LoadSpec(isa.DecodeHCUpMixWMMADynSpec(true)); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("DecodeHCUpMixWMMAHostDyn: %w", err)
	}
	e.registerPipeline(ms.pipeHCUpMixHostDyn, "Decode_HCUpMixWMMAHost_Dyn")
	if ms.pipeRouterShDotDyn, err = e.hsaCtx.LoadSpec(isa.DecodeRouterShDotDynSpec()); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("DecodeRouterShDotDyn: %w", err)
	}
	e.registerPipeline(ms.pipeRouterShDotDyn, "Decode_RouterShDot_Dyn")

	for bt := 1; bt <= 4; bt++ {
		if ms.pipeHCDownSiLU[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeHCDownSiLUSpec(bt)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCDownSiLU(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCDownSiLU[bt-1], fmt.Sprintf("Decode_HCDownSiLU_T%d", bt))
		if ms.pipeHCUpMix[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeHCUpMixSpec(bt, false)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMix(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMix[bt-1], fmt.Sprintf("Decode_HCUpMix_T%d", bt))
		if ms.pipeHCUpMixHost[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeHCUpMixSpec(bt, true)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMixHost(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMixHost[bt-1], fmt.Sprintf("Decode_HCUpMixHost_T%d", bt))
		if ms.pipeRouterShDot[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeRouterShDotSpec(bt)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeRouterShDot(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeRouterShDot[bt-1], fmt.Sprintf("Decode_RouterShDot_T%d", bt))
		if ms.pipeShGateUp[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeSharedGateUpSwiGLUSpec(bt)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeSharedGateUpSwiGLU(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeShGateUp[bt-1], fmt.Sprintf("Decode_ShGateUpSwi_T%d", bt))
		if ms.pipeQSAHC[bt-1], err = e.hsaCtx.LoadSpec(isa.MegaQSAHCSpec(bt, false)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("MegaHCRead(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeQSAHC[bt-1], fmt.Sprintf("Mega_HCRead_T%d", bt))
		if ms.pipeQSAFFN[bt-1], err = e.hsaCtx.LoadSpec(isa.MegaQSAHCSpec(bt, true)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("MegaFFNPrep(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeQSAFFN[bt-1], fmt.Sprintf("Mega_FFNPrep_T%d", bt))
		if ms.pipeGPURoute[bt-1], err = e.hsaCtx.LoadSpec(isa.GPURouterPlanSpec(bt)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("GPURouterPlan(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeGPURoute[bt-1], fmt.Sprintf("Mega_GPURouter_T%d", bt))
	}
	for bt := 5; bt <= 8; bt++ {
		if bt <= 6 {
			if ms.pipeHCDownSiLU[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeHCDownSiLUSpec(bt)); err != nil {
				e.mega = ms
				e.closeMegakernel()
				return fmt.Errorf("DecodeHCDownSiLU(T=%d): %w", bt, err)
			}
			e.registerPipeline(ms.pipeHCDownSiLU[bt-1], fmt.Sprintf("Decode_HCDownSiLU_T%d", bt))
			if ms.pipeShGateUp[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeSharedGateUpSwiGLUSpec(bt)); err != nil {
				e.mega = ms
				e.closeMegakernel()
				return fmt.Errorf("DecodeSharedGateUpSwiGLU(T=%d): %w", bt, err)
			}
			e.registerPipeline(ms.pipeShGateUp[bt-1], fmt.Sprintf("Decode_ShGateUpSwi_T%d", bt))
		}
		if ms.pipeGPURoute[bt-1], err = e.hsaCtx.LoadSpec(isa.GPURouterPlanSpec(bt)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("GPURouterPlan(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeGPURoute[bt-1], fmt.Sprintf("Mega_GPURouter_T%d", bt))
		if ms.pipeHCUpMix[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeHCUpMixSpec(bt, false)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMix(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMix[bt-1], fmt.Sprintf("Decode_HCUpMix_T%d", bt))
		if ms.pipeHCUpMixHost[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeHCUpMixSpec(bt, true)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMixHost(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMixHost[bt-1], fmt.Sprintf("Decode_HCUpMixHost_T%d", bt))
		if ms.pipeRouterShDot[bt-1], err = e.hsaCtx.LoadSpec(isa.DecodeRouterShDotSpec(bt)); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeRouterShDot(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeRouterShDot[bt-1], fmt.Sprintf("Decode_RouterShDot_T%d", bt))
	}

	zeros := make([]byte, 64)
	if ms.barBuf, err = uploader.UploadNewBuffer(zeros); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc mega barrier buf: %w", err)
	}
	zeros80 := make([]byte, 80)
	if ms.moeHdrBuf, err = e.hsaCtx.AllocVRAM(80); err != nil {
		if ms.moeHdrBuf, err = e.hsaCtx.AllocVRAM(80); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("alloc mega MoE header buf: %w", err)
		}
	}
	if err = uploader.Upload(ms.moeHdrBuf, 0, zeros80); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("init mega MoE header buf: %w", err)
	}

	// ReBAR write-only expert BDA table (24,576 x 32 B = 768 KB)
	totalExps := e.Cfg.BlockCount * e.Cfg.ExpertCount
	expBytes := uint64(totalExps) * uint64(unsafe.Sizeof(isa.ExpertTableEntry{}))
	// Allocate in HOST_CACHED PCIe-snoop-coherent WB SysRAM (not ReBAR VRAM!) so CPU updates from
	// AdaptiveCache / ElasticOps never hit stale RDNA4 GL2 cache lines in pre-recorded GPURouterPlan CBs!
	if ms.expTableBuf, err = e.hsaCtx.AllocHostFine(expBytes); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc expert table: %w", err)
	}
	expPtr := ms.expTableBuf.Ptr
	ms.hExpTable = unsafe.Slice((*isa.ExpertTableEntry)(expPtr), totalExps)

	// HOST_COHERENT SysRAM Per-Layer Doorbell & RouteOut buffer (48 x 3072 B = 144 KiB)
	outBytes := uint64(e.Cfg.BlockCount) * routeOutStride
	if ms.routeOutBuf, err = e.hsaCtx.AllocHostFine(outBytes); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc routeOut doorbell: %w", err)
	}
	outPtr := ms.routeOutBuf.Ptr
	for l := 0; l < e.Cfg.BlockCount && l < 48; l++ {
		ms.hRouteOut[l] = (*isa.MegaRouteOut)(unsafe.Add(outPtr, uintptr(l)*uintptr(routeOutStride)))
		*ms.hRouteOut[l] = isa.MegaRouteOut{}
		if ms.layerEv[l], err = e.hsaCtx.NewEvent(); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("create layer event %d: %w", l, err)
		}
	}
	winSeqBytes := uint64(2+e.Cfg.BlockCount) * 64
	if ms.winSeqBuf, err = e.hsaCtx.AllocHostFine(winSeqBytes); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc winSeqBuf: %w", err)
	}
	winSeqPtr := ms.winSeqBuf.Ptr
	clear(unsafe.Slice((*byte)(winSeqPtr), int(winSeqBytes)))
	ms.hWinSeq = unsafe.Slice((*uint32)(winSeqPtr), int(winSeqBytes/4))

	doneBytes := uint64(e.Cfg.BlockCount) * 128
	if ms.cpuDoneSeqBuf, err = e.hsaCtx.AllocHostFine(doneBytes); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc cpuDoneSeqBuf: %w", err)
	}
	donePtr := ms.cpuDoneSeqBuf.Ptr
	clear(unsafe.Slice((*byte)(donePtr), doneBytes))
	ms.hCPUDoneSeq = unsafe.Slice((*uint32)(donePtr), e.Cfg.BlockCount*32)

	// Build compact MegaQSAHCDesc tables for all 36 GDN layers (HC_attn & FFNPrep), 12 QSA layers, and output_hc!
	gdnHCDescs := make([]isa.MegaQSAHCDesc, 36)
	gdnFFNDescs := make([]isa.MegaQSAHCDesc, 36)
	qsaHCDescs := make([]isa.MegaQSAHCDesc, 13)
	qsaFFNDescs := make([]isa.MegaQSAHCDesc, 12)

	for l := 0; l < e.Cfg.BlockCount; l++ {
		gl := &e.layers[l]
		var espAddr uint64
		var espSc float32
		if l != 0 && l != e.Cfg.PLELayer && e.espLoaded && l-1 >= 0 && l-1 < e.Cfg.BlockCount && e.espDirs[l-1] != 0 {
			espAddr = e.espDirs[l-1]
			espSc = e.espScales[l-1]
		}
		hcFlags := isa.MegaFlagHasPrev | isa.MegaFlagWithInj
		xHostOrRHost := e.scXHost.Addr
		switch l {
		case 0:
			hcFlags &^= isa.MegaFlagHasPrev
			hcFlags |= isa.MegaFlagCopyR
			xHostOrRHost = e.scRHost.Addr // reused by MegaFlagCopyR!
		case e.Cfg.PLELayer:
			hcFlags &^= isa.MegaFlagHasPrev
		}
		hcDesc := isa.MegaQSAHCDesc{
			RAddr:        e.scR.Addr,
			XNAddr:       e.scXN.Addr,
			LoAddr:       e.scLo.Addr,
			XAddr:        e.scX.Addr,
			XHostAddr:    xHostOrRHost,
			PrevOutAddr:  e.scPrevOut.Addr,
			PrevInjAddr:  e.scPrevInj.Addr,
			CPUMissAddr:  e.scCPUMiss.Addr,
			ESPFlagAddr:  e.scESPFlag.Addr,
			ESPDirAddr:   espAddr,
			HCNorm:       gl.hcAttnNorm,
			HCDown:       gl.hcAttnDown.bda,
			HCUp:         gl.hcAttnUp.bda,
			HCInj:        gl.hcAttnInject.bda,
			ESPScaleBits: math.Float32bits(espSc),
			LayerFlags:   hcFlags,
		}
		ffnDesc := isa.MegaQSAHCDesc{
			RAddr:           e.scR.Addr,
			XNAddr:          e.scXN.Addr,
			LoAddr:          e.scLo.Addr,
			XAddr:           e.scX.Addr,
			XHostAddr:       e.scXHost.Addr,
			PrevOutAddr:     e.scPrevOut.Addr,
			PrevInjAddr:     e.scPrevInj.Addr,
			CPUMissAddr:     e.scCPUMiss.Addr,
			ESPFlagAddr:     e.scESPFlag.Addr,
			HCNorm:          gl.hcFFNNorm,
			HCDown:          gl.hcFFNDown.bda,
			HCUp:            gl.hcFFNUp.bda,
			HCInj:           gl.hcFFNInject.bda,
			RouterAddr:      e.scRouter.Addr,
			ShGateDotAddr:   e.scShGateDot.Addr,
			ShHidAddr:       e.scShHid.Addr,
			FFNGateInp:      gl.ffnGateInp.bda,
			FFNGateInpShexp: gl.ffnGateInpShexpGPU.bda,
			FFNGateShexp:    gl.ffnGateShexp.bda,
			FFNUpShexp:      gl.ffnUpShexp.bda,
			LayerFlags:      isa.MegaFlagHasPrev | isa.MegaFlagWithInj | isa.MegaFlagWriteHostX,
		}
		if gl.isQSA {
			qi := ms.qsaLayerIdx[l]
			qsaHCDescs[qi] = hcDesc
			qsaFFNDescs[qi] = ffnDesc
		} else {
			gi := e.gdnLayerIdx[l]
			gdnHCDescs[gi] = hcDesc
			gdnFFNDescs[gi] = ffnDesc
		}
	}

	// Slot 12 of qsaHCDescs: final output_hc collapse
	var outESPAddr uint64
	var outESPSc float32
	lastL := e.Cfg.BlockCount - 1
	if e.espLoaded && lastL >= 0 && e.espDirs[lastL] != 0 {
		outESPAddr = e.espDirs[lastL]
		outESPSc = e.espScales[lastL]
	}
	qsaHCDescs[12] = isa.MegaQSAHCDesc{
		RAddr:        e.scR.Addr,
		XNAddr:       e.scXN.Addr,
		LoAddr:       e.scLo.Addr,
		XAddr:        e.scX.Addr,
		XHostAddr:    e.scXHost.Addr,
		PrevOutAddr:  e.scPrevOut.Addr,
		PrevInjAddr:  e.scPrevInj.Addr,
		CPUMissAddr:  e.scCPUMiss.Addr,
		ESPFlagAddr:  e.scESPFlag.Addr,
		ESPDirAddr:   outESPAddr,
		HCNorm:       e.outputHCNorm,
		HCDown:       e.outputHCDown.bda,
		HCUp:         e.outputHCUp.bda,
		ESPScaleBits: math.Float32bits(outESPSc),
		LayerFlags:   isa.MegaFlagHasPrev,
	}

	descSz := int(unsafe.Sizeof(isa.MegaQSAHCDesc{}))
	if ms.gdnHCDescBuf, err = uploader.UploadNewBuffer(unsafe.Slice((*byte)(unsafe.Pointer(&gdnHCDescs[0])), len(gdnHCDescs)*descSz)); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return err
	}
	if ms.gdnFFNDescBuf, err = uploader.UploadNewBuffer(unsafe.Slice((*byte)(unsafe.Pointer(&gdnFFNDescs[0])), len(gdnFFNDescs)*descSz)); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return err
	}
	if ms.qsaHCDescBuf, err = uploader.UploadNewBuffer(unsafe.Slice((*byte)(unsafe.Pointer(&qsaHCDescs[0])), len(qsaHCDescs)*descSz)); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return err
	}
	if ms.qsaFFNDescBuf, err = uploader.UploadNewBuffer(unsafe.Slice((*byte)(unsafe.Pointer(&qsaFFNDescs[0])), len(qsaFFNDescs)*descSz)); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return err
	}

	e.mega = ms
	e.syncAllExpertTable()

	// Pre-record T=1..5 fallback GDN CBs at startup; Super47 & T=6..16 Wide Suffix CBs are lazily recorded on first hit (0 startup cost!).
	for bt := 1; bt <= 5; bt++ {
		if err := e.recordPreRecGDNForT(sess, bt); err != nil {
			e.closeMegakernel()
			return err
		}
	}
	return nil
}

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

// ensurePreRecChain47 lazily pre-records ONE SINGLE PM4_IB command buffer containing
// PLE + ALL 47 layers (Layers 1..47: 35 GDN + 12 QSA, using hardware CP WAIT_REG_MEM) + LMHead [+ Argmax]!
func (e *Engine) ensurePreRecChain47(sess *SessionState, bt int, mode int) error {
	return e.ensurePreRecChain47Impl(sess, bt, mode, false)
}

// ensurePreRecChain47Long lazily pre-records the GPU-indexed long-context (>2051..1M) 1-CB 48-layer chain!
func (e *Engine) ensurePreRecChain47Long(sess *SessionState, bt int, mode int) error {
	return e.ensurePreRecChain47Impl(sess, bt, mode, true)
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
		idxSig = e.sessGPUIdxBDASig(sess)
		if idxSig == 0 {
			return fmt.Errorf("GPU decode indexer buffers not allocated")
		}
	}
	syncMode := e.currentSyncMode()
	gttKey := e.gttConfigKey()
	if !longCtxGPU {
		if ms.preRecChain47Rec[bt-1][mode] && ms.preRecChain47SysID[bt-1][mode] == sysSig && ms.preRecChain47SyncMode[bt-1][mode] == syncMode && ms.preRecChain47GTTKey[bt-1][mode] == gttKey {
			return nil
		}
	} else {
		if ms.preRecChain47LongRec[bt-1][mode] && ms.preRecChain47LongSysID[bt-1][mode] == sysSig && ms.preRecChain47LongIdxID[bt-1][mode] == idxSig && ms.preRecChain47LongSyncMode[bt-1][mode] == syncMode && ms.preRecChain47LongGTTKey[bt-1][mode] == gttKey {
			return nil
		}
	}
	cfg := &e.Cfg
	commit := (bt == 1)
	var cb *hsa.PM4Recorder
	if !longCtxGPU {
		cb = ms.preRecChain47[bt-1][0][mode]
	} else {
		cb = ms.preRecChain47Long[bt-1][mode]
	}
	if cb == nil {
		var err error
		if cb, err = e.cmdPool.Alloc(); err != nil {
			return err
		}
	}
	e.hsaCtx.BeginCmd(cb)
	// Single-Submit ALL 48 layers: Layer 0 -> VkEvent[0] (PLE+miss) -> PLE -> Layers 1..47 (VkEvent[l]) -> LMHead!
	// Invalidate GL2$ ONCE at Layer 0 start for expTableBuf, scLiveBasePos, scWidths, scPLEEmb, and all 48 disjoint scCPUMiss[l] slots.
	e.hsaCtx.RecordBarrierHostToCompute(cb)
	e.cmdMegaGDNPartADyn(cb, sess, 0, bt, commit, false)
	e.hsaCtx.RecordBarrierCompute(cb)
	e.cmdGPURouterAndIndirectMoEEx(cb, 0, bt, e.gttMaxExpertsForLayer(0, bt)<<isa.GPURouterMaxGTTShift, 0)
	_ = e.hsaCtx.RecordWaitEventHost(cb, ms.layerEv[0])
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
		pl := &e.layers[cfg.PLELayer]
		pcFlush := isa.HCWriteNormBatchPushConst{
			RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: pl.hcAttnNorm,
			PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
			ESPFlagAddr: e.scESPFlag.Addr,
			D:           uint32(cfg.D), HasPrev: 5, DoNorm: 0,
			CPUMissAddr: e.scCPUMiss.Addr,
			MoEHdrAddr:  ms.moeHdrBuf.Addr,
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
	for l := 1; l < cfg.BlockCount; l++ {
		gl := &e.layers[l]
		var rtrFlags uint32
		var winSeqBDA uint64
		switch syncMode {
		case syncModeFast:
			rtrFlags = isa.GPURouterFlagFastPacked | uint32(l)
			winSeqBDA = ms.winSeqBuf.Addr
		case syncModeSparse:
			rtrFlags = isa.GPURouterFlagSparse | uint32(l)
			if l == cfg.BlockCount-1 {
				rtrFlags |= isa.GPURouterFlagLastLayer
			}
			winSeqBDA = ms.winSeqBuf.Addr
		case syncModeIndirect:
			rtrFlags = isa.GPURouterFlagIndirect
			winSeqBDA = ms.winSeqBuf.Addr
		}
		rtrFlags |= e.gttMaxExpertsForLayer(l, bt) << isa.GPURouterMaxGTTShift
		recordLayerWait := func() {
			if syncMode == syncModeFast {
				pIdx := cb.CondExecBegin(ms.moeHdrBuf.Addr + 12) // skip CP WAIT_REG_MEM on 0-miss layers (~0.26 us)
				_ = e.hsaCtx.RecordWaitEventHost(cb, ms.layerEv[l])
				cb.CondExecEnd(pIdx)
				cb.CSPartialFlush()
				return
			}
			if syncMode == syncModeEvent {
				_ = e.hsaCtx.RecordWaitEventHost(cb, ms.layerEv[l])
				return
			}
			pcWait := isa.WaitCPUMissPushConst{
				DoneSeqAddr: ms.cpuDoneSeqBuf.Addr + uint64(l)*128,
				MoEHdrAddr:  ms.moeHdrBuf.Addr,
			}
			_ = e.hsaCtx.RecordDispatchIndirect(cb, ms.pipeWaitCPUMiss, unsafe.Pointer(&pcWait), uint64(uint32(unsafe.Sizeof(pcWait))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 48}, hsa.D3(1, 1, 1))
			e.hsaCtx.RecordBarrierCompute(cb)
		}
		if !gl.isQSA {
			e.cmdMegaGDNPartADyn(cb, sess, l, bt, commit, l != cfg.PLELayer)
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdGPURouterAndIndirectMoEEx(cb, l, bt, rtrFlags, winSeqBDA)
			recordLayerWait()
		} else {
			qIdx := e.qsaLayerIdx[l]
			ks := sess.kvLayers[l]
			e.cmdFusedHCRead(cb, bt, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, 5, false, false, false, l-1)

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
					QFullAddr:       e.scQFull.Addr,
					KInAddr:         e.scKCur.Addr,
					VInAddr:         e.scVCur.Addr,
					QNormWAddr:      gl.attnQNorm,
					KNormWAddr:      gl.attnKNorm,
					SinkKVAddr:      sl.sinkBuf.Addr,
					WinKVAddr:       sl.winBuf.Addr,
					StageKVAddr:     0,
					RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
					Pos3DAddr:       0,
					BasePos:         0xFFFFFFFF,
					T:               uint32(bt),
					RoPEMScale:      e.ropeMScale,
					Flags:           1, // pre-rotate Q once for 12:1 GQA SplitKV!
					BasePosPtr:      e.scLiveBasePos.Addr,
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
					BasePosPtr:      e.scLiveBasePos.Addr,
					PageToSlotAddr:  ks.pageToSlotBuf.Addr,
					RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
					RoPEMScale:      e.ropeMScale,
					KVFlags:         e.kvFlags,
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
					QFullAddr:  e.scQFull.Addr,
					KCacheAddr: sess.qsaKCache[l].Addr, VCacheAddr: sess.qsaVCache[l].Addr,
					KScaleAddr: sess.qsaKScale[l].Addr, VScaleAddr: sess.qsaVScale[l].Addr,
					SelAddr: selBDA, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
					SelStride:      QSASelStride,
					PageToSlotAddr: ks.pageToSlotBuf.Addr,
					KVFlags:        attnKVFlags,
					SysKCacheAddr:  sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
				}
				e.cmdQSAAttentionDecode(cb, &pcAttn, bt)
				e.hsaCtx.RecordBarrierCompute(cb)
			}

			e.cmdMatVecBatch(cb, gl.attnOutput, e.scQSAOut.Addr, e.scPrevOut.Addr, bt, 1.0, 0)
			e.hsaCtx.RecordBarrierCompute(cb)

			e.cmdFusedFFNPrep(cb, l, bt)
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdGPURouterAndIndirectMoEEx(cb, l, bt, rtrFlags, winSeqBDA)
			recordLayerWait()
		}
	}
	e.cmdFusedHCRead(cb, bt, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 5, false, false, false, cfg.BlockCount-1)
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
	if err := e.hsaCtx.EndCmd(cb); err != nil {
		return err
	}
	if !longCtxGPU {
		ms.preRecChain47[bt-1][0][mode] = cb
		ms.preRecChain47Rec[bt-1][mode] = true
		ms.preRecChain47SysID[bt-1][mode] = sysSig
		ms.preRecChain47SyncMode[bt-1][mode] = syncMode
		ms.preRecChain47GTTKey[bt-1][mode] = gttKey
	} else {
		ms.preRecChain47Long[bt-1][mode] = cb
		ms.preRecChain47LongRec[bt-1][mode] = true
		ms.preRecChain47LongSysID[bt-1][mode] = sysSig
		ms.preRecChain47LongIdxID[bt-1][mode] = idxSig
		ms.preRecChain47LongSyncMode[bt-1][mode] = syncMode
		ms.preRecChain47LongGTTKey[bt-1][mode] = gttKey
	}
	return nil
}

// ensurePreRecFullChain lazily pre-records PLE + 12 QSA Full-Layer CBs + LMHead CBs for (bt, mode),
// auto-refreshing QSA CBs if SysRAM KV backing buffers reallocated after a long-context Reset.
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

func (e *Engine) recordPreRecPLEAndQSA(sess *SessionState, bt int, sysSig uint64) error {
	ms := e.mega
	cfg := &e.Cfg
	commit := (bt == 1)

	// 1. Pre-record PLE CBs (wm=0..1)
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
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
			// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
			e.hsaCtx.RecordBarrierCompute(cb)
			hp := uint32(1)
			if wm == 1 {
				hp |= 2
			}
			pcFlush := isa.HCWriteNormBatchPushConst{
				RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: pl.hcAttnNorm,
				PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
				ESPFlagAddr: e.scESPFlag.Addr,
				D:           uint32(cfg.D), HasPrev: hp, DoNorm: 0,
				CPUMissAddr: e.scCPUMiss.Addr,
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
	}

	// 2. Pre-record ALL 12 QSA Full-Layer CBs (wm=0..1, qIdx=0..11) for zero-sync shortCtx execution!
	for wm := range 2 {
		for l := 0; l < cfg.BlockCount; l++ {
			if !e.layers[l].isQSA {
				continue
			}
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
			// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdFusedHCRead(cb, bt, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, 1, wm == 1, false, false, l-1)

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
				BasePosPtr:      e.scLiveBasePos.Addr,
				PageToSlotAddr:  ks.pageToSlotBuf.Addr,
				RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
				RoPEMScale:      e.ropeMScale,
				KVFlags:         e.kvFlags,
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), hsa.D3(uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1))
			e.hsaCtx.RecordBarrierCompute(cb)

			sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
			pcGath := e.kvDirectTransferPC(sess, l, ks.pageToSlotBuf.Addr, 0, 0, bt)
			pcGath.BasePosPtr = e.scLiveBasePos.Addr
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), hsa.D3(5, 1, 1))

			pcAttn := isa.QSAAttentionBatchPushConst{
				QFullAddr:  e.scQFull.Addr,
				KCacheAddr: sess.qsaKCache[l].Addr, VCacheAddr: sess.qsaVCache[l].Addr,
				KScaleAddr: sess.qsaKScale[l].Addr, VScaleAddr: sess.qsaVScale[l].Addr,
				SelAddr: e.scSelIdent.Addr, WidthsAddr: e.scWidths.Addr, OutAddr: e.scQSAOut.Addr,
				SelStride:      QSASelStride,
				PageToSlotAddr: ks.pageToSlotBuf.Addr,
				KVFlags:        attnKVFlags,
				SysKCacheAddr:  sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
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
		}
	}
	ms.preRecQSARec[bt-1] = true
	ms.preRecQSASysID[bt-1] = sysSig
	return nil
}

func (e *Engine) recordPreRecLMHead(bt int, mode int) error {
	ms := e.mega
	cfg := &e.Cfg
	for wm := range 2 {
		cb := ms.preRecLMHead[bt-1][wm][mode]
		if cb == nil {
			var err error
			if cb, err = e.cmdPool.Alloc(); err != nil {
				return err
			}
		}
		e.hsaCtx.BeginCmd(cb)
		// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdFusedHCRead(cb, bt, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 1, wm == 1, false, false, cfg.BlockCount-1)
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
		if err := e.hsaCtx.EndCmd(cb); err != nil {
			return err
		}
		ms.preRecLMHead[bt-1][wm][mode] = cb
	}
	ms.preRecLMHeadRec[bt-1][mode] = true
	return nil
}

// ensurePreRecGDN lazily pre-records SIMULTANEOUS_USE GDN command buffers for Wide Suffix T=6..16 on first hit (Spec §6.2 #5).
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
				// Ensure CPU-written HOST_CACHED tables (expTableBuf, scLiveBasePos, scWidths) are visible to pre-recorded CBs.
				e.hsaCtx.RecordBarrierHostToCompute(cb)
			} else {
				// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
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

func (e *Engine) closeMegakernel() {
	ms := e.mega
	if ms == nil || e.hsaCtx == nil {
		return
	}
	if ms.pipeConvL2 != nil {
		ms.pipeConvL2.Destroy()
	}
	if ms.pipeGPURouteDyn != nil {
		ms.pipeGPURouteDyn.Destroy()
	}
	if ms.pipeWaitCPUMiss != nil {
		ms.pipeWaitCPUMiss.Destroy()
	}
	for _, p := range []*hsa.Kernel{ms.pipeHCUpMixDyn, ms.pipeHCUpMixHostDyn, ms.pipeRouterShDotDyn, ms.pipeGDNConvRec, ms.pipeHCWriteNormDown, ms.pipeShGateUpDyn} {
		if p != nil {
			p.Destroy()
		}
	}
	for bt := range 8 {
		for _, p := range []*hsa.Kernel{
			ms.pipeHCUpMix[bt], ms.pipeHCUpMixHost[bt], ms.pipeRouterShDot[bt], ms.pipeGPURoute[bt],
		} {
			if p != nil {
				p.Destroy()
			}
		}
	}
	for bt := range 6 {
		for _, p := range []*hsa.Kernel{
			ms.pipeHCDownSiLU[bt], ms.pipeShGateUp[bt],
		} {
			if p != nil {
				p.Destroy()
			}
		}
	}
	for bt := range 4 {
		for _, p := range []*hsa.Kernel{
			ms.pipeQSAHC[bt], ms.pipeQSAFFN[bt],
		} {
			if p != nil {
				p.Destroy()
			}
		}
	}
	for l := range ms.layerEv {
		if ms.layerEv[l] != nil {
			ms.layerEv[l].Destroy()
		}
	}
	for _, b := range []*hsa.Buffer{ms.barBuf, ms.gdnHCDescBuf, ms.gdnFFNDescBuf, ms.qsaHCDescBuf, ms.qsaFFNDescBuf, ms.expTableBuf, ms.moeHdrBuf, ms.routeOutBuf, ms.winSeqBuf, ms.cpuDoneSeqBuf} {
		if b != nil {
			b.Free()
		}
	}
	e.mega = nil
}

// syncExpertTableEntry updates a single 32-byte slot in the GPU expert BDA mirror (called under locMu or idle).
func (e *Engine) syncExpertTableEntry(flat int) {
	if e.mega == nil || flat < 0 || flat >= len(e.mega.hExpTable) {
		return
	}
	loc := &e.expertLocs[flat]
	switch {
	case loc.Tier == TierVRAM && loc.BDAGate != 0:
		e.mega.hExpTable[flat] = isa.ExpertTableEntry{
			BDAGate: loc.BDAGate,
			BDAUp:   loc.BDAUp,
			BDADown: loc.BDADown,
		}

	case loc.Tier == TierRAM && loc.GTTBDAGate != 0:
		// Tag GTT-pinned TierRAM experts in bit 0 of BDAGate (BDAs are >=64B aligned).
		e.mega.hExpTable[flat] = isa.ExpertTableEntry{
			BDAGate: loc.GTTBDAGate | 1,
			BDAUp:   loc.GTTBDAUp,
			BDADown: loc.GTTBDADown,
		}

	default:
		e.mega.hExpTable[flat] = isa.ExpertTableEntry{}

	}
}

// syncAllExpertTable refreshes the entire 768 KB GPU expert BDA table (called on load and after Elastic shrink/grow).
func (e *Engine) syncAllExpertTable() {
	if e.mega == nil {
		return
	}
	e.locMu.RLock()
	for flat := range e.expertLocs {
		e.syncExpertTableEntry(flat)
	}
	e.locMu.RUnlock()
}

// flushExpTableDirty publishes deferred background GTT/tier updates into hExpTable at GPU-idle window boundaries.
func (e *Engine) flushExpTableDirty() {
	if e.mega == nil {
		return
	}
	if e.expTableDirty.Swap(false) {
		e.locMu.Lock()
		e.pendingExpSync = e.pendingExpSync[:0]
		e.hasPendingExpSync.Store(false)
		for flat := range e.expertLocs {
			e.syncExpertTableEntry(flat)
		}
		e.locMu.Unlock()
		return
	}
	if !e.hasPendingExpSync.Swap(false) {
		return
	}
	e.locMu.Lock()
	for _, flat := range e.pendingExpSync {
		e.syncExpertTableEntry(flat)
	}
	e.pendingExpSync = e.pendingExpSync[:0]
	e.locMu.Unlock()
}

// cmdFusedHCRead runs full-grid zero-global-barrier HC Read for ANY T in 1..16:
//
//	[opt CopyR] -> [opt CPUMiss+=PrevOut] -> HCWriteNormBatch -> (DecodeHCDownSiLU [320 WGs] || hcInj [4 WGs])
//	-> DecodeHCUpMix [640 WGs, LDS lo, lane0-only xnBuf/Sigmoid, opt XHost write]!
func (e *Engine) cmdFusedHCRead(cb *hsa.PM4Recorder, T int, normBDA uint64, down, up, inj gpuTensor, withInj bool, hasPrev uint32, addCPUMiss, copyRHost, writeHostX bool, espLayer int) {
	ms := e.mega
	cfg := &e.Cfg
	if copyRHost {
		e.cmdCopyF32(cb, e.scRHost.Addr, e.scR.Addr, T*cfg.HCD)
		e.hsaCtx.RecordBarrierCompute(cb)
	}
	var espAddr uint64
	var espSc float32
	if e.espLoaded && espLayer >= 0 && espLayer < cfg.BlockCount && e.espDirs[espLayer] != 0 {
		espAddr = e.espDirs[espLayer]
		espSc = e.espScales[espLayer]
	}
	hp := hasPrev
	if addCPUMiss && hasPrev != 0 {
		hp |= 2 // fused PrevOut + CPUMiss inside HCWriteNormBatch (eliminates VecAddScaled + barrier!)
	}
	cpuMissBDA := e.cpuMissLayerBDA(espLayer)
	// Single-dispatch fused HCWriteNorm + HCDownSiLU + optional BF16 HCInject (64 WGs x 320, 1.00 WG/CU exact!)
	// Gate to T=2..16 (matching DecodeHCUpMixWMMADyn below): at T==1, DecodeHCDownSiLUSpec(1) is faster in
	// compute (12.02 vs 12.43 us) and 0-ULP bit-exact with the Gate B T=1 reference; at T=2..16, fusion
	// delivers 1.48x-1.74x speedup and eliminates 1 PM4 barrier + HCInject launch per HC read.
	if T >= 2 && T <= 16 && ms.pipeHCWriteNormDown != nil && ms.barBuf != nil && down.typ == gguf.TypeQ8_0 && cfg.D == 2560 && cfg.HCLR == 320 {
		var wInjBDA, yInjBDA uint64
		fallbackInj := false
		if withInj {
			if inj.typ == gguf.TypeBF16 {
				wInjBDA = inj.bda
				yInjBDA = e.scPrevInj.Addr
			} else {
				fallbackInj = true
			}
		}
		pcF := isa.DecodeHCWriteNormDownDynPushConst{
			RAddr:       e.scR.Addr,
			XNAddr:      e.scXN.Addr,
			NormWAddr:   normBDA,
			PrevOutAddr: e.scPrevOut.Addr,
			PrevInjAddr: e.scPrevInj.Addr,
			ESPDirAddr:  espAddr,
			ESPFlagAddr: e.scESPFlag.Addr,
			CPUMissAddr: cpuMissBDA,
			MoEHdrAddr:  ms.moeHdrBuf.Addr,
			WDownAddr:   down.bda,
			YDownAddr:   e.scLo.Addr,
			WInjAddr:    wInjBDA,
			YInjAddr:    yInjBDA,
			BarAddr:     ms.barBuf.Addr,
			BatchT:      uint32(T),
			HasPrev:     hp,
			ESPScale:    espSc,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeHCWriteNormDown, unsafe.Pointer(&pcF), uint64(uint32(unsafe.Sizeof(pcF))), hsa.D3(64, 1, 1))
		if fallbackInj {
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdMatVecBatch(cb, inj, e.scXN.Addr, e.scPrevInj.Addr, T, 1.0, 0)
		}
		e.hsaCtx.RecordBarrierCompute(cb)
	} else {
		pcHC := isa.HCWriteNormBatchPushConst{
			RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, NormWAddr: normBDA,
			PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
			ESPDirAddr: espAddr, ESPFlagAddr: e.scESPFlag.Addr,
			D: uint32(cfg.D), HasPrev: hp, DoNorm: 1, ESPScale: espSc,
			CPUMissAddr: cpuMissBDA,
			MoEHdrAddr:  ms.moeHdrBuf.Addr,
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), hsa.D3(4, uint32(T), 1))
		e.hsaCtx.RecordBarrierCompute(cb)

		// Parallel: DecodeHCDownSiLU (pure FP32, 320 WGs = 5 WGs/CU) || hcInject (4 WGs)
		for t0 := 0; t0 < T; t0 += 6 {
			bt := min(T-t0, 6)
			pcDn := isa.DecodeHCDownSiLUPushConst{
				WAddr: down.bda,
				XAddr: e.scXN.Addr + uint64(t0)*uint64(cfg.HCD)*4,
				YAddr: e.scLo.Addr + uint64(t0)*uint64(cfg.HCLR)*4,
				Rows:  uint32(cfg.HCLR),
				Cols:  uint32(cfg.HCD),
			}
			_ = e.hsaCtx.RecordDispatch(cb, ms.pipeHCDownSiLU[bt-1], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.HCLR), 1, 1))
		}
		if withInj {
			e.cmdMatVecBatch(cb, inj, e.scXN.Addr, e.scPrevInj.Addr, T, 1.0, 0)
		}
		e.hsaCtx.RecordBarrierCompute(cb)
	}

	// Full-grid 160-WG: T=1 uses fast 8.5us LDS kernel; T=2..16 uses single-dispatch flat ~14.6us WMMA kernel!
	if T == 1 || ms.pipeHCUpMixDyn == nil {
		for t0 := 0; t0 < T; t0 += 8 {
			bt := min(T-t0, 8)
			pcUp := isa.DecodeHCUpMixPushConst{
				WUpAddr:   up.bda,
				LoAddr:    e.scLo.Addr + uint64(t0)*uint64(cfg.HCLR)*4,
				XNAddr:    e.scXN.Addr + uint64(t0)*uint64(cfg.HCD)*4,
				XAddr:     e.scX.Addr + uint64(t0)*uint64(cfg.D)*4,
				XHostAddr: e.scXHost.Addr + uint64(t0)*uint64(cfg.D)*4,
			}
			pipe := ms.pipeHCUpMix[bt-1]
			if writeHostX {
				pipe = ms.pipeHCUpMixHost[bt-1]
			}
			_ = e.hsaCtx.RecordDispatch(cb, pipe, unsafe.Pointer(&pcUp), uint64(uint32(unsafe.Sizeof(pcUp))), hsa.D3(uint32(cfg.D/16), 1, 1))
		}
	} else {
		pcUp := isa.DecodeHCUpMixDynPushConst{
			WUpAddr:   up.bda,
			LoAddr:    e.scLo.Addr,
			XNAddr:    e.scXN.Addr,
			XAddr:     e.scX.Addr,
			XHostAddr: e.scXHost.Addr,
			BatchT:    uint32(T),
		}
		pipe := ms.pipeHCUpMixDyn
		if writeHostX {
			pipe = ms.pipeHCUpMixHostDyn
		}
		_ = e.hsaCtx.RecordDispatch(cb, pipe, unsafe.Pointer(&pcUp), uint64(uint32(unsafe.Sizeof(pcUp))), hsa.D3(uint32(cfg.D/16), 1, 1))
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

// cmdFusedFFNPrep runs HC_FFN Read (ROUTE_V4=2: skips unconditional XHost write; GPURouterPlan copies only miss tokens!)
// + concurrent LDS-tiled Router+ShDot (128 WGs) || SharedGateUpSwiGLU (160 WGs)!
func (e *Engine) cmdFusedFFNPrep(cb *hsa.PM4Recorder, l int, T int) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	// Write scXHost during Decode_HCUpMixHost (2 full CmdBarrierComputes before GPURouterPlan Doorbell ->
	// 100% eliminates RDNA4 same-dispatch PCIe ordering race on 40 KB XHost while saving ~3 us/layer in GPURouterPlan!).
	e.cmdFusedHCRead(cb, T, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject, true, 1, false, false, true, -1)

	// Concurrent: T<=3 uses zero-LDS zero-barrier 2-wave RouterShDot;
	// T=4..16 uses single-dispatch RouterShDot_Dyn (1.07x-1.98x faster with ShGateUpSwi_Dyn!).
	if ms.pipeRouterShDotDyn != nil && T >= 4 && T <= 16 {
		pcRtr := isa.DecodeRouterShDotDynPushConst{
			XAddr:         e.scX.Addr,
			WRouterAddr:   gl.ffnGateInp.bda,
			RouterOutAddr: e.scRouter.Addr,
			WShDotAddr:    gl.ffnGateInpShexpGPU.bda,
			ShDotOutAddr:  e.scShGateDot.Addr,
			BatchT:        uint32(T),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeRouterShDotDyn, unsafe.Pointer(&pcRtr), uint64(uint32(unsafe.Sizeof(pcRtr))), hsa.D3(uint32(cfg.ExpertCount/4), 1, 1))
	} else {
		for t0 := 0; t0 < T; t0 += 8 {
			bt := min(T-t0, 8)
			xOff := e.scX.Addr + uint64(t0)*uint64(cfg.D)*4
			pcRtr := isa.DecodeRouterShDotPushConst{
				XAddr:         xOff,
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
			XAddr:        e.scX.Addr,
			WShGateAddr:  gl.ffnGateShexp.bda,
			WShUpAddr:    gl.ffnUpShexp.bda,
			ShHidOutAddr: e.scShHid.Addr,
			BatchT:       uint32(T),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeShGateUpDyn, unsafe.Pointer(&pcSh), uint64(uint32(unsafe.Sizeof(pcSh))), hsa.D3(uint32(cfg.SharedFFNDim/4), 1, 1))
	} else {
		for t0 := 0; t0 < T; t0 += 6 {
			bt := min(T-t0, 6)
			xOff := e.scX.Addr + uint64(t0)*uint64(cfg.D)*4
			pcSh := isa.DecodeSharedGateUpPushConst{
				XAddr:        xOff,
				WShGateAddr:  gl.ffnGateShexp.bda,
				WShUpAddr:    gl.ffnUpShexp.bda,
				ShHidOutAddr: e.scShHid.Addr + uint64(t0)*uint64(cfg.SharedFFNDim)*4,
			}
			_ = e.hsaCtx.RecordDispatch(cb, ms.pipeShGateUp[bt-1], unsafe.Pointer(&pcSh), uint64(uint32(unsafe.Sizeof(pcSh))), hsa.D3(uint32(cfg.SharedFFNDim/4), 1, 1))
		}
	}
}

// cmdMegaGDNPartA records the full-grid zero-global-barrier GDN Part-A pipeline for ANY T in 1..16:
//  1. Fused HC_attn Read (HCWriteNorm + 320-WG HCDownSiLU||Inj + 640-WG LDS HCUpMix)
//  2. Parallel full-grid attnQKV || attnGate || ssmAlpha || ssmBeta (Q8_V2/CoopV3 + Q6K/CoopV2!)
//  3. GDNConvL2 (zero global barriers!)
//  4. GDNRecurrenceBatch
//  5. ssmOut
//  6. Fused FFNPrep (HC_FFN Read + concurrent 128-WG RouterShDot || 160-WG SharedGateUpSwiGLU!)
func (e *Engine) cmdMegaGDNPartA(cb *hsa.PM4Recorder, st *SessionState, l int, T int, commit bool, addCPUMiss bool) {
	e.cmdMegaGDNPartAEx(cb, st, l, T, commit, addCPUMiss, false)
}

func (e *Engine) cmdMegaGDNPartADyn(cb *hsa.PM4Recorder, st *SessionState, l int, T int, commit bool, dynCPUMiss bool) {
	e.cmdMegaGDNPartAEx(cb, st, l, T, commit, false, dynCPUMiss)
}

func (e *Engine) cmdMegaGDNPartAEx(cb *hsa.PM4Recorder, st *SessionState, l int, T int, commit bool, addCPUMiss bool, dynCPUMiss bool) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	gIdx := e.gdnLayerIdx[l]

	hasPrev := uint32(1)
	if dynCPUMiss {
		hasPrev = 5
	}
	copyR := false
	espLayer := l - 1
	switch l {
	case 0:
		hasPrev = 0
		copyR = true
		addCPUMiss = false
		espLayer = -1
	case cfg.PLELayer:
		hasPrev = 0
		addCPUMiss = false
		espLayer = -1
	}
	e.cmdFusedHCRead(cb, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, hasPrev, addCPUMiss, copyR, false, espLayer)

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

	if ms.pipeGDNConvRec != nil {
		pcRec := isa.GDNConvRecurrenceBatchPushConst{
			QKVInAddr: qkvDst, ZAddr: e.scZ.Addr,
			AlphaAddr: e.scAlpha.Addr, BetaAddr: e.scBeta.Addr,
			DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA,
			NormWAddr: gl.ssmNorm, StateAddr: st.gdnStateBufs[l].Addr,
			HistAddr: st.gdnHistBufs[l].Addr, ConvWAddr: gl.ssmConv1D,
			LogAddr: e.scGDNLog[gIdx].Addr, OutAddr: e.scGDNOut.Addr,
			BatchT: uint32(T), CommitMode: commitMode,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeGDNConvRec, unsafe.Pointer(&pcRec), uint64(uint32(unsafe.Sizeof(pcRec))), hsa.D3(uint32(cfg.SSMTimeRank), 1, 1))
		e.hsaCtx.RecordBarrierCompute(cb)

		e.cmdMatVecBatch(cb, gl.ssmOut, e.scGDNOut.Addr, e.scPrevOut.Addr, T, 1.0, 0)
		if commit {
			// Overlap read-only Hist update with ssmOut (zero extra barrier, zero cross-WG race!).
			pcConvCom := isa.GDNConvBatchPushConst{
				QKVInAddr: qkvDst, HistAddr: st.gdnHistBufs[l].Addr,
				Channels: uint32(cfg.HCD), BatchT: uint32(T), UpdateHist: 1,
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeGDNConvCom, unsafe.Pointer(&pcConvCom), uint64(uint32(unsafe.Sizeof(pcConvCom))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
		}
		e.hsaCtx.RecordBarrierCompute(cb)
	} else {
		pcConv := isa.GDNConvBatchPushConst{
			QKVInAddr: qkvDst, QKVOutAddr: e.scQKVOut.Addr,
			HistAddr: st.gdnHistBufs[l].Addr, WeightAddr: gl.ssmConv1D,
			Channels: uint32(cfg.HCD), BatchT: uint32(T), UpdateHist: updHist,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ms.pipeConvL2, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), hsa.D3(uint32(cfg.HCD/128), 1, 1))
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
	}

	e.cmdFusedFFNPrep(cb, l, T)
}

// cmdGPURouterAndIndirectMoE records GPURouterPlan (fires CPU Doorbell!) + SharedDown + Indirect GateUp/Down/Reduce
// directly inside the SAME command buffer — 0 CPU stall, 0 dynamic CB recording, 0 PartA->MoE GPU bubble!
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
		RouterAddr:    e.scRouter.Addr,
		ShGateDotAddr: e.scShGateDot.Addr,
		ExpTableAddr:  expLayerAddr,
		HitPlanAddr:   planAddr,
		HitReduceAddr: e.scHitReduce.Addr,
		HitRangeAddr:  e.scHitRange.Addr,
		MoEHeaderAddr: ms.moeHdrBuf.Addr,
		RouteOutAddr:  ms.routeOutBuf.Addr + uint64(l)*routeOutStride,
		BatchT:        uint32(T),
		Flags:         routerFlags,
		XAddr:         0,              // XHost already written 2 barriers earlier by Decode_HCUpMixHost (StoreF32MakeAvail)!
		XHostAddr:     e.scXHost.Addr, // Keep non-posted PCIe fence atomics on XHost across all 16 EA channels before Doorbell!
		WinSeqAddr:    winSeqBDA,
	}
	rtrPipe := ms.pipeGPURouteDyn
	if T <= 8 {
		rtrPipe = ms.pipeGPURoute[T-1]
	}
	_ = e.hsaCtx.RecordDispatch(cb, rtrPipe, unsafe.Pointer(&pcRtr), uint64(uint32(unsafe.Sizeof(pcRtr))), hsa.D3(1, 1, 1))
	e.hsaCtx.RecordBarrierIndirect(cb)

	// Shared Expert Down + hardware indirect dispatch VRAM Routed Experts (zero wasted empty WGs!)
	e.cmdMatVecBatch(cb, gl.ffnDownShexp, e.scShHid.Addr, e.scPrevOut.Addr, T, 1.0, 0)
	gU1, gU2 := e.lutForUniqGateUp(layerGateType)
	dL1, dL2 := e.lutFor(layerDownType)
	maxSlots := uint32(T * 10)

	if T >= 2 {
		pcGU := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scUniqPlan.Addr, RangesAddr: ms.moeHdrBuf.Addr,
			XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr,
			LutAddr: gU1, Lut2Addr: gU2,
			TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
		}
		if layerGateType == gguf.TypeIQ2_S && cfg.ExpertFFNDim%16 == 0 && e.pipeUniqGateUpIQ2S16R != nil {
			_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeUniqGateUpIQ2S16R, unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 64}, hsa.D3(uint32(cfg.ExpertFFNDim/16), maxSlots, 1))
		} else {
			_ = e.hsaCtx.RecordDispatchIndirect(cb, e.uniqGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 16}, hsa.D3(uint32(cfg.ExpertFFNDim/4), maxSlots, 1))
		}
		e.hsaCtx.RecordBarrierCompute(cb)

		pcDn := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scUniqPlan.Addr, RangesAddr: ms.moeHdrBuf.Addr,
			XAddr: e.scExpHid.Addr, OutAddr: e.scExpDownTmp.Addr,
			LutAddr: dL1, Lut2Addr: dL2,
			TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
		}
		switch {
		case layerDownType == gguf.TypeIQ4_NL && cfg.D%64 == 0 && e.pipeUniqDownIQ4NL64R != nil && cfg.D/64 == 40:
			_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeUniqDownIQ4NL64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 64}, hsa.D3(uint32(cfg.D/64), maxSlots, 1))

		case layerDownType == gguf.TypeQ2_0 && cfg.D%64 == 0 && e.pipeUniqDownQ20_64R != nil && cfg.D/64 == 40:
			_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeUniqDownQ20_64R, unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 64}, hsa.D3(uint32(cfg.D/64), maxSlots, 1))

		default:
			_ = e.hsaCtx.RecordDispatchIndirect(cb, e.uniqDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 28}, hsa.D3(uint32(cfg.D/16), maxSlots, 1))

		}
		e.hsaCtx.RecordBarrierCompute(cb)

		pcRed := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scHitReduce.Addr, RangesAddr: e.scHitRange.Addr,
			XAddr: e.scExpDownTmp.Addr, OutAddr: e.scPrevOut.Addr,
			TotalHits: uint32(T), Rows: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeReduceDown, unsafe.Pointer(&pcRed), uint64(uint32(unsafe.Sizeof(pcRed))), hsa.D3(uint32(cfg.D/128), uint32(T), 1))
	} else {
		pcGU := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scHitPlan.Addr, RangesAddr: ms.moeHdrBuf.Addr,
			XAddr: e.scX.Addr, OutAddr: e.scExpHid.Addr,
			LutAddr: gU1, Lut2Addr: gU2,
			TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatchIndirect(cb, e.batchGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), hsa.IndirectTarget{Buf: ms.moeHdrBuf, Off: 16}, hsa.D3(uint32(cfg.ExpertFFNDim/4), maxSlots, 1))
		e.hsaCtx.RecordBarrierCompute(cb)

		pcDn := isa.BatchMultiExpertPushConst{
			PlanAddr: e.scHitPlan.Addr, RangesAddr: e.scHitRange.Addr,
			XAddr: e.scExpHid.Addr, OutAddr: e.scPrevOut.Addr,
			LutAddr: dL1, Lut2Addr: dL2,
			TotalHits: uint32(T), Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.batchDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), hsa.D3(uint32(cfg.D/16), uint32(T), 1))
	}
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
	dIdx := l * 32
	aIdx := l*32 + 16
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
			GatePtr:  loc.PtrGate,
			UpPtr:    loc.PtrUp,
			DownPtr:  loc.PtrDown,
			GateType: loc.GateType,
			DownType: loc.DownType,
			Weight:   m.Weight,
			TokenIdx: m.TokenIdx,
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
		v = atomic.LoadUint32(fastSlot)
		if (v >> 8) >= winSeq {
			break
		}
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
	}
	missCnt := int(v & 0xFF)
	if missCnt == 0 {
		// Unblock GPU CP WAIT_REG_MEM ~180 us BEFORE MoE finishes -> 0 GPU stall, 0 PCIe fences, deferred adapt!
		ms.layerEv[l].Set()
		return
	}
	e.runCPUMissesCore(l, T, missCnt, winSeq, prof)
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
		return // GPU bypassed WaitCPUMiss via IndirectWait={0,1,1}; zero vkSetEvent, deferred adapt.RecordAccess!
	}
	e.runCPUMissesCore(l, T, missCnt, wantSeq, prof)
	e.publishCPUDoneAndAck(l, winSeq)
}

func (e *Engine) runSparseCPUMissLoop(T int, winSeq uint32, prof *DecodeProfile) {
	ms := e.mega
	lastLayer := 0
	for {
		var tSpin time.Time
		if e.GPUProf != nil {
			tSpin = time.Now()
		}
		var v uint32
		var l int
		for {
			v = atomic.LoadUint32(&ms.hWinSeq[16])
			if (v >> 8) < winSeq {
				continue
			}
			l = int(v & 0xFF)
			if l != lastLayer {
				break
			}
		}
		if e.GPUProf != nil {
			e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
		}
		if l >= e.Cfg.BlockCount {
			return // Layer 47 completed with 0 misses (DONE sentinel = 48)!
		}
		lastLayer = l
		missCnt := int(atomic.LoadUint32(&ms.hWinSeq[17]))
		if missCnt > 0 {
			var tL time.Time
			if prof != nil {
				tL = time.Now()
			}
			e.runCPUMissesCore(l, T, missCnt, winSeq, prof)
			e.publishCPUDoneAndAck(l, winSeq)
			if prof != nil {
				dtMS := float64(time.Since(tL).Microseconds()) / 1000.0
				if e.layers[l].isQSA {
					prof.QSAPart1MS += dtMS
				} else {
					prof.GDNPartAMS += dtMS
				}
			}
		}
		if l == e.Cfg.BlockCount-1 {
			return
		}
	}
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

func (e *Engine) recordDeferredAdaptAndMetrics(T int, recordMetricsLayers1to47 bool) {
	ms := e.mega
	cfg := &e.Cfg
	nCh := T * 10
	if recordMetricsLayers1to47 {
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
	if e.adapt != nil {
		for l := 0; l < cfg.BlockCount; l++ {
			ro := ms.hRouteOut[l]
			baseFlat := l * cfg.ExpertCount
			for i := range nCh {
				e.adapt.RecordAccess(baseFlat + int(ro.ChosenEID[i]))
			}
		}
	}
}

func (e *Engine) waitDoorbellAndRunCPUMisses(l int, T int, prof *DecodeProfile) (hasMiss bool) {
	hasMiss, _ = e.waitDoorbellAndRunCPUMissesEx(l, T, prof, false)
	return hasMiss
}

// waitDoorbellAndRunCPUMissesEx spins on the HOST_COHERENT GPU->CPU Doorbell (~1 us wakeup!), records adaptive accesses,
// and executes any CPU miss experts 100% OVERLAPPED with the GPU's Indirect MoE execution, writing directly into e.hCPUMiss!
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

	// Unblock GPU VkEvent IMMEDIATELY when missCnt == 0 (before CPU-side RecordAccess!) so next layer starts with ~0 stall!
	if !deferSignal && missCnt == 0 && l < len(ms.layerEv) && ms.layerEv[l] != nil {
		ms.layerEv[l].Set()
	}
	if !deferAdapt && e.adapt != nil {
		baseFlat := l * e.Cfg.ExpertCount
		nCh := T * 10
		for i := range nCh {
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
		e.cmdFusedHCRead(cb, T, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 1, addCPUMiss, false, false, e.Cfg.BlockCount-1)
		return
	}
	// QSA layer index: l = (slot+1)*4 - 1
	l := (slot+1)*e.Cfg.FullAttnIntv - 1
	gl := &e.layers[l]
	e.cmdFusedHCRead(cb, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, 1, addCPUMiss, false, false, l-1)
}

func (e *Engine) cmdMegaQSAFFNPrep(cb *hsa.PM4Recorder, qIdx int, T int) {
	l := (qIdx+1)*e.Cfg.FullAttnIntv - 1
	e.cmdFusedFFNPrep(cb, l, T)
}
