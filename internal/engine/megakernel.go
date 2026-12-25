package engine

import (
	"fmt"
	"math"
	"os"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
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

type megaState struct {
	pipeQSAHC       [4]*vk.ComputePipeline // T = 1..4 (legacy resident MegaHCRead)
	pipeQSAFFN      [4]*vk.ComputePipeline // T = 1..4 (legacy resident MegaFFNPrep)
	pipeHCDownSiLU  [6]*vk.ComputePipeline // T = 1..6 full-grid 320-WG (5 WGs/CU) pure-FP32 hc_down + SiLU!
	pipeHCUpMix     [8]*vk.ComputePipeline // T = 1..8 full-grid 640-WG (10 WGs/CU) LDS hc_up + HCMixUp!
	pipeHCUpMixHost [8]*vk.ComputePipeline // T = 1..8 full-grid 640-WG LDS hc_up + HCMixUp + scXHost!
	pipeRouterShDot [8]*vk.ComputePipeline // T = 1..8 full-grid 512-WG Router + ShDot!
	pipeShGateUp    [6]*vk.ComputePipeline // T = 1..6 full-grid 160-WG pure-FP32 LDS-tiled SharedGate+Up+SwiGLU!
	pipeConvL2      *vk.ComputePipeline    // zero-global-barrier fused GDNConv + GDNL2Norm!
	pipeGPURoute    [6]*vk.ComputePipeline // T = 1..6 GPU Top-10 Router + VRAM Hit/Uniq Plan + Doorbell!
	pipeGPURouteDyn *vk.ComputePipeline    // Dynamic T = 7..16 GPU Top-10 Router + Doorbell (WideSuffix!)
	pipeWaitCPUMiss *vk.ComputePipeline    // Conditional indirect WaitCPUMiss (0-WG skip on 0-miss, CAS+Ack on >0-miss!)

	barBuf        *vk.Buffer // 64 B pure DEVICE_LOCAL zero-initialized once
	gdnHCDescBuf  *vk.Buffer // 36 GDN layers HC_attn descriptors
	gdnFFNDescBuf *vk.Buffer // 36 GDN layers FFNPrep descriptors
	qsaHCDescBuf  *vk.Buffer // 12 QSA layers + slot 12 = output_hc
	qsaFFNDescBuf *vk.Buffer // 12 QSA layers FFNPrep descriptors

	// GPU-driven Router + Per-Layer Doorbell buffers (48 disjoint slots -> zero inter-layer overwrite in 1-CB chain!)
	expTableBuf      *vk.Buffer               // 24,576 x 32 B ReBAR write-only mirror of expertLocs
	hExpTable        []spirv.ExpertTableEntry // mapped ReBAR slice
	moeHdrBuf        *vk.Buffer               // 64 B pure DEVICE_LOCAL MegaMoEHeader + VkDispatchIndirectCommands
	routeOutBuf      *vk.Buffer               // 48 x 3072 B HOST_CACHED SysRAM MegaRouteOut (GPU->CPU Doorbell!)
	hRouteOut        [48]*spirv.MegaRouteOut
	layerDoorbellSeq [48]uint32
	layerEv          [48]*vk.Event // Per-layer Vulkan 1.4 VkEvent (layerEv[0] = PLE+L0 sync; layerEv[1..47] = legacy event fallback)
	winSeqBuf        *vk.Buffer    // 128 B HOST_CACHED: u32[0]=winSeq, u32[16]=sparseNotify, u32[17]=sparseMissCnt
	hWinSeq          []uint32
	cpuDoneSeqBuf    *vk.Buffer    // 48 x 128 B HOST_CACHED: [l*32]=CPU->GPU doneSeq, [l*32+16]=GPU->CPU ackSeq
	hCPUDoneSeq      []uint32
	winSeq           uint32        // Monotonic window sequence for WaitCPUMiss & sparse notify

	qsaLayerIdx []int // layer -> 0..11 for QSA (-1 for GDN)

	// Pre-recorded SIMULTANEOUS_USE full-layer command buffers (zero dynamic CB recording across ALL 48 layers + PLE + LMHead!):
	//   - preRecFullGDN[T-1][wm][gIdx]: 36 GDN layers (T=1..5 at startup, T=6..16 lazily on first hit)
	//   - preRecPLE[T-1][wm]: Layer 1 PLE (lazily recorded with QSA/LMHead)
	//   - preRecFullQSA[T-1][wm][qIdx]: 12 shortCtx QSA layers (uses live scLiveBasePos + scSelIdent + scIdxKRaw[qIdx]!)
	//   - preRecLMHead[T-1][wm][mode]: output_hc + CopyRHost + LMHead [+ ArgmaxS1/S2 | GPUSampleVerify] (mode 0=greedy, 1=full logits, 2=gpu sample/verify)
	preRecFullGDN    [MaxBatchT][2][36]*vk.CommandBuffer
	preRecRecorded   [MaxBatchT]bool
	preRecPLE        [MaxBatchT][2]*vk.CommandBuffer
	preRecFullQSA    [MaxBatchT][2][12]*vk.CommandBuffer
	preRecLMHead     [MaxBatchT][2][3]*vk.CommandBuffer
	preRecQSARec     [MaxBatchT]bool
	preRecQSASysID     [MaxBatchT]uint64
	preRecLMHeadRec       [MaxBatchT][3]bool
	preRecChain47             [MaxBatchT][2][3]*vk.CommandBuffer
	preRecChain47Rec          [MaxBatchT][3]bool
	preRecChain47SysID        [MaxBatchT][3]uint64
	preRecChain47SyncMode     [MaxBatchT][3]int
	preRecChain47Long         [MaxBatchT][3]*vk.CommandBuffer
	preRecChain47LongRec      [MaxBatchT][3]bool
	preRecChain47LongSysID    [MaxBatchT][3]uint64
	preRecChain47LongIdxID    [MaxBatchT][3]uint64
	preRecChain47LongSyncMode [MaxBatchT][3]int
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

	pcSz := uint32(unsafe.Sizeof(spirv.MegaLayerPushConst{}))
	rtrPcSz := uint32(unsafe.Sizeof(spirv.GPURouterPushConst{}))
	var err error
	if ms.pipeConvL2, err = e.vkCtx.CreateComputePipeline(spirv.GDNConvL2BatchShader(), uint32(unsafe.Sizeof(spirv.GDNConvBatchPushConst{})), 32); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("GDNConvL2Batch: %w", err)
	}
	e.registerPipeline(ms.pipeConvL2, "Mega_GDNConvL2")
	if ms.pipeGPURouteDyn, err = e.vkCtx.CreateComputePipeline(spirv.GPURouterPlanShader(0), rtrPcSz, 32); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("GPURouterPlan(dyn): %w", err)
	}
	e.registerPipeline(ms.pipeGPURouteDyn, "Mega_GPURouter_Dyn")
	if ms.pipeWaitCPUMiss, err = e.vkCtx.CreateComputePipeline(spirv.WaitCPUMissShader(), uint32(unsafe.Sizeof(spirv.WaitCPUMissPushConst{})), 32); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("WaitCPUMiss: %w", err)
	}
	e.registerPipeline(ms.pipeWaitCPUMiss, "Mega_WaitCPUMiss")

	hcDnPcSz := uint32(unsafe.Sizeof(spirv.DecodeHCDownSiLUPushConst{}))
	hcUpPcSz := uint32(unsafe.Sizeof(spirv.DecodeHCUpMixPushConst{}))
	rtrShPcSz := uint32(unsafe.Sizeof(spirv.DecodeRouterShDotPushConst{}))
	shGuPcSz := uint32(unsafe.Sizeof(spirv.DecodeSharedGateUpPushConst{}))
	for bt := 1; bt <= 4; bt++ {
		if ms.pipeHCDownSiLU[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeHCDownSiLUShader(bt), hcDnPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCDownSiLU(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCDownSiLU[bt-1], fmt.Sprintf("Decode_HCDownSiLU_T%d", bt))
		if ms.pipeHCUpMix[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeHCUpMixShader(bt, false), hcUpPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMix(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMix[bt-1], fmt.Sprintf("Decode_HCUpMix_T%d", bt))
		if ms.pipeHCUpMixHost[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeHCUpMixShader(bt, true), hcUpPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMixHost(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMixHost[bt-1], fmt.Sprintf("Decode_HCUpMixHost_T%d", bt))
		if ms.pipeRouterShDot[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeRouterShDotShader(bt), rtrShPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeRouterShDot(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeRouterShDot[bt-1], fmt.Sprintf("Decode_RouterShDot_T%d", bt))
		if ms.pipeShGateUp[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeSharedGateUpSwiGLUShader(bt), shGuPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeSharedGateUpSwiGLU(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeShGateUp[bt-1], fmt.Sprintf("Decode_ShGateUpSwi_T%d", bt))
		if ms.pipeQSAHC[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.MegaQSAHCShader(bt, false), pcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("MegaHCRead(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeQSAHC[bt-1], fmt.Sprintf("Mega_HCRead_T%d", bt))
		if ms.pipeQSAFFN[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.MegaQSAHCShader(bt, true), pcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("MegaFFNPrep(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeQSAFFN[bt-1], fmt.Sprintf("Mega_FFNPrep_T%d", bt))
		if ms.pipeGPURoute[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.GPURouterPlanShader(bt), rtrPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("GPURouterPlan(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeGPURoute[bt-1], fmt.Sprintf("Mega_GPURouter_T%d", bt))
	}
	for bt := 5; bt <= 8; bt++ {
		if bt <= 6 {
			if ms.pipeHCDownSiLU[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeHCDownSiLUShader(bt), hcDnPcSz, 32); err != nil {
				e.mega = ms
				e.closeMegakernel()
				return fmt.Errorf("DecodeHCDownSiLU(T=%d): %w", bt, err)
			}
			e.registerPipeline(ms.pipeHCDownSiLU[bt-1], fmt.Sprintf("Decode_HCDownSiLU_T%d", bt))
			if ms.pipeShGateUp[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeSharedGateUpSwiGLUShader(bt), shGuPcSz, 32); err != nil {
				e.mega = ms
				e.closeMegakernel()
				return fmt.Errorf("DecodeSharedGateUpSwiGLU(T=%d): %w", bt, err)
			}
			e.registerPipeline(ms.pipeShGateUp[bt-1], fmt.Sprintf("Decode_ShGateUpSwi_T%d", bt))
			if ms.pipeGPURoute[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.GPURouterPlanShader(bt), rtrPcSz, 32); err != nil {
				e.mega = ms
				e.closeMegakernel()
				return fmt.Errorf("GPURouterPlan(T=%d): %w", bt, err)
			}
			e.registerPipeline(ms.pipeGPURoute[bt-1], fmt.Sprintf("Mega_GPURouter_T%d", bt))
		}
		if ms.pipeHCUpMix[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeHCUpMixShader(bt, false), hcUpPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMix(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMix[bt-1], fmt.Sprintf("Decode_HCUpMix_T%d", bt))
		if ms.pipeHCUpMixHost[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeHCUpMixShader(bt, true), hcUpPcSz, 32); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("DecodeHCUpMixHost(T=%d): %w", bt, err)
		}
		e.registerPipeline(ms.pipeHCUpMixHost[bt-1], fmt.Sprintf("Decode_HCUpMixHost_T%d", bt))
		if ms.pipeRouterShDot[bt-1], err = e.vkCtx.CreateComputePipeline(spirv.DecodeRouterShDotShader(bt), rtrShPcSz, 32); err != nil {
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
	if ms.moeHdrBuf, err = e.vkCtx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible); err != nil {
		if ms.moeHdrBuf, err = e.vkCtx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("alloc mega MoE header buf: %w", err)
		}
	}
	if err = uploader.Upload(ms.moeHdrBuf, 0, zeros); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("init mega MoE header buf: %w", err)
	}

	// ReBAR write-only expert BDA table (24,576 x 32 B = 768 KB)
	totalExps := e.Cfg.BlockCount * e.Cfg.ExpertCount
	expBytes := uint64(totalExps) * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{}))
	// Allocate in HOST_CACHED PCIe-snoop-coherent WB SysRAM (not ReBAR VRAM!) so CPU updates from
	// AdaptiveCache / ElasticOps never hit stale RDNA4 GL2 cache lines in pre-recorded GPURouterPlan CBs!
	if ms.expTableBuf, err = e.vkCtx.CreateBuffer(expBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc expert table: %w", err)
	}
	expPtr, err := e.vkCtx.MapBuffer(ms.expTableBuf)
	if err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("map expert table: %w", err)
	}
	ms.hExpTable = unsafe.Slice((*spirv.ExpertTableEntry)(expPtr), totalExps)

	// HOST_COHERENT SysRAM Per-Layer Doorbell & RouteOut buffer (48 x 3072 B = 144 KiB)
	outBytes := uint64(e.Cfg.BlockCount) * routeOutStride
	if ms.routeOutBuf, err = e.vkCtx.CreateBuffer(outBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc routeOut doorbell: %w", err)
	}
	outPtr, err := e.vkCtx.MapBuffer(ms.routeOutBuf)
	if err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("map routeOut doorbell: %w", err)
	}
	for l := 0; l < e.Cfg.BlockCount && l < 48; l++ {
		ms.hRouteOut[l] = (*spirv.MegaRouteOut)(unsafe.Add(outPtr, uintptr(l)*uintptr(routeOutStride)))
		*ms.hRouteOut[l] = spirv.MegaRouteOut{}
		if ms.layerEv[l], err = e.vkCtx.CreateEvent(); err != nil {
			e.mega = ms
			e.closeMegakernel()
			return fmt.Errorf("create layer event %d: %w", l, err)
		}
	}
	winSeqBytes := uint64(2+e.Cfg.BlockCount) * 64
	if ms.winSeqBuf, err = e.vkCtx.CreateBuffer(winSeqBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc winSeqBuf: %w", err)
	}
	winSeqPtr, err := e.vkCtx.MapBuffer(ms.winSeqBuf)
	if err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("map winSeqBuf: %w", err)
	}
	clear(unsafe.Slice((*byte)(winSeqPtr), int(winSeqBytes)))
	ms.hWinSeq = unsafe.Slice((*uint32)(winSeqPtr), int(winSeqBytes/4))

	doneBytes := uint64(e.Cfg.BlockCount) * 128
	if ms.cpuDoneSeqBuf, err = e.vkCtx.CreateBuffer(doneBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc cpuDoneSeqBuf: %w", err)
	}
	donePtr, err := e.vkCtx.MapBuffer(ms.cpuDoneSeqBuf)
	if err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("map cpuDoneSeqBuf: %w", err)
	}
	clear(unsafe.Slice((*byte)(donePtr), doneBytes))
	ms.hCPUDoneSeq = unsafe.Slice((*uint32)(donePtr), e.Cfg.BlockCount*32)

	// Build compact MegaQSAHCDesc tables for all 36 GDN layers (HC_attn & FFNPrep), 12 QSA layers, and output_hc!
	gdnHCDescs := make([]spirv.MegaQSAHCDesc, 36)
	gdnFFNDescs := make([]spirv.MegaQSAHCDesc, 36)
	qsaHCDescs := make([]spirv.MegaQSAHCDesc, 13)
	qsaFFNDescs := make([]spirv.MegaQSAHCDesc, 12)

	for l := 0; l < e.Cfg.BlockCount; l++ {
		gl := &e.layers[l]
		var espAddr uint64
		var espSc float32
		if l != 0 && l != e.Cfg.PLELayer && e.espLoaded && l-1 >= 0 && l-1 < e.Cfg.BlockCount && e.espDirs[l-1] != 0 {
			espAddr = e.espDirs[l-1]
			espSc = e.espScales[l-1]
		}
		hcFlags := spirv.MegaFlagHasPrev | spirv.MegaFlagWithInj
		xHostOrRHost := e.scXHost.BDA
		if l == 0 {
			hcFlags &^= spirv.MegaFlagHasPrev
			hcFlags |= spirv.MegaFlagCopyR
			xHostOrRHost = e.scRHost.BDA // reused by MegaFlagCopyR!
		} else if l == e.Cfg.PLELayer {
			hcFlags &^= spirv.MegaFlagHasPrev
		}
		hcDesc := spirv.MegaQSAHCDesc{
			RAddr:        e.scR.BDA,
			XNAddr:       e.scXN.BDA,
			LoAddr:       e.scLo.BDA,
			XAddr:        e.scX.BDA,
			XHostAddr:    xHostOrRHost,
			PrevOutAddr:  e.scPrevOut.BDA,
			PrevInjAddr:  e.scPrevInj.BDA,
			CPUMissAddr:  e.scCPUMiss.BDA,
			ESPFlagAddr:  e.scESPFlag.BDA,
			ESPDirAddr:   espAddr,
			HCNorm:       gl.hcAttnNorm,
			HCDown:       gl.hcAttnDown.bda,
			HCUp:         gl.hcAttnUp.bda,
			HCInj:        gl.hcAttnInject.bda,
			ESPScaleBits: math.Float32bits(espSc),
			LayerFlags:   hcFlags,
		}
		ffnDesc := spirv.MegaQSAHCDesc{
			RAddr:           e.scR.BDA,
			XNAddr:          e.scXN.BDA,
			LoAddr:          e.scLo.BDA,
			XAddr:           e.scX.BDA,
			XHostAddr:       e.scXHost.BDA,
			PrevOutAddr:     e.scPrevOut.BDA,
			PrevInjAddr:     e.scPrevInj.BDA,
			CPUMissAddr:     e.scCPUMiss.BDA,
			ESPFlagAddr:     e.scESPFlag.BDA,
			HCNorm:          gl.hcFFNNorm,
			HCDown:          gl.hcFFNDown.bda,
			HCUp:            gl.hcFFNUp.bda,
			HCInj:           gl.hcFFNInject.bda,
			RouterAddr:      e.scRouter.BDA,
			ShGateDotAddr:   e.scShGateDot.BDA,
			ShHidAddr:       e.scShHid.BDA,
			FFNGateInp:      gl.ffnGateInp.bda,
			FFNGateInpShexp: gl.ffnGateInpShexpGPU.bda,
			FFNGateShexp:    gl.ffnGateShexp.bda,
			FFNUpShexp:      gl.ffnUpShexp.bda,
			LayerFlags:      spirv.MegaFlagHasPrev | spirv.MegaFlagWithInj | spirv.MegaFlagWriteHostX,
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
	qsaHCDescs[12] = spirv.MegaQSAHCDesc{
		RAddr:        e.scR.BDA,
		XNAddr:       e.scXN.BDA,
		LoAddr:       e.scLo.BDA,
		XAddr:        e.scX.BDA,
		XHostAddr:    e.scXHost.BDA,
		PrevOutAddr:  e.scPrevOut.BDA,
		PrevInjAddr:  e.scPrevInj.BDA,
		CPUMissAddr:  e.scCPUMiss.BDA,
		ESPFlagAddr:  e.scESPFlag.BDA,
		ESPDirAddr:   outESPAddr,
		HCNorm:       e.outputHCNorm,
		HCDown:       e.outputHCDown.bda,
		HCUp:         e.outputHCUp.bda,
		ESPScaleBits: math.Float32bits(outESPSc),
		LayerFlags:   spirv.MegaFlagHasPrev,
	}

	descSz := int(unsafe.Sizeof(spirv.MegaQSAHCDesc{}))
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
		sig ^= ks.sysDirBuf.BDA ^ (uint64(l+1) << 40)
		if e.kvQuant.IsSealKV() {
			if l >= len(sess.sealLayers) || sess.sealLayers[l] == nil || sess.sealLayers[l].meanBuf == nil {
				return 0
			}
			sl := sess.sealLayers[l]
			sig ^= sl.sinkBuf.BDA ^ (sl.winBuf.BDA << 1) ^ (sl.meanBuf.BDA << 2)
		}
	}
	return sig
}

// ensurePreRecChain47 lazily pre-records ONE SINGLE SIMULTANEOUS_USE command buffer containing
// PLE + ALL 47 layers (Layers 1..47: 35 GDN + 12 QSA, using Vulkan 1.4 VkEvent hardware CP WAIT_REG_MEM) + LMHead [+ Argmax]!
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
	if !longCtxGPU {
		if ms.preRecChain47Rec[bt-1][mode] && ms.preRecChain47SysID[bt-1][mode] == sysSig && ms.preRecChain47SyncMode[bt-1][mode] == syncMode {
			return nil
		}
	} else {
		if ms.preRecChain47LongRec[bt-1][mode] && ms.preRecChain47LongSysID[bt-1][mode] == sysSig && ms.preRecChain47LongIdxID[bt-1][mode] == idxSig && ms.preRecChain47LongSyncMode[bt-1][mode] == syncMode {
			return nil
		}
	}
	cfg := &e.Cfg
	commit := (bt == 1)
	var cb *vk.CommandBuffer
	if !longCtxGPU {
		cb = ms.preRecChain47[bt-1][0][mode]
	} else {
		cb = ms.preRecChain47Long[bt-1][mode]
	}
	if cb == nil {
		var err error
		if cb, err = e.vkCtx.AllocCommandBuffer(e.cmdPool); err != nil {
			return err
		}
	}
	if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	// Single-Submit ALL 48 layers: Layer 0 -> VkEvent[0] (PLE+miss) -> PLE -> Layers 1..47 (VkEvent[l]) -> LMHead!
	// Invalidate GL2$ ONCE at Layer 0 start for expTableBuf, scLiveBasePos, scWidths, scPLEEmb, and all 48 disjoint scCPUMiss[l] slots.
	e.vkCtx.CmdBarrierHostToCompute(cb)
	e.cmdMegaGDNPartADyn(cb, sess, 0, bt, commit, false)
	e.vkCtx.CmdBarrierCompute(cb)
	e.cmdGPURouterAndIndirectMoE(cb, 0, bt)
	e.vkCtx.CmdWaitEventHostNoFlush(cb, ms.layerEv[0])
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
		pl := &e.layers[cfg.PLELayer]
		pcFlush := spirv.HCWriteNormBatchPushConst{
			RAddr: e.scR.BDA, XNAddr: e.scXN.BDA, NormWAddr: pl.hcAttnNorm,
			PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
			ESPFlagAddr: e.scESPFlag.BDA,
			D: uint32(cfg.D), HasPrev: 5, DoNorm: 0,
			CPUMissAddr: e.scCPUMiss.BDA,
			MoEHdrAddr:  ms.moeHdrBuf.BDA,
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint32(unsafe.Sizeof(pcFlush)), 4, uint32(bt), 1)
		e.cmdMatVecBatch(cb, pl.pleKey, e.scPLEEmb.BDA, e.scPLEKey.BDA, bt, 1.0, 0)
		e.cmdMatVecBatch(cb, pl.pleValue, e.scPLEEmb.BDA, e.scPLEVal.BDA, bt, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(cb)

		pcPLE := spirv.PLEBatchPushConst{
			RAddr: e.scR.BDA, KeyAddr: e.scPLEKey.BDA, ValAddr: e.scPLEVal.BDA,
			NormKeyAddr: pl.pleNormKeyGPU, NormQAddr: pl.pleNormQueryGPU, NormConvAddr: pl.pleNormConvGPU,
			ConvWAddr: pl.pleConv1DGPU, HistAddr: sess.pleConvHistBuf.BDA, PendingAddr: sess.plePendingBuf.BDA,
			BatchT: uint32(bt),
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipePLEApply, unsafe.Pointer(&pcPLE), uint32(unsafe.Sizeof(pcPLE)), 4, 1, 1)
		if commit {
			e.vkCtx.CmdBarrierCompute(cb)
			e.vkCtx.CmdBindDispatch(cb, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint32(unsafe.Sizeof(pcPLE)), uint32(cfg.HCD/128), 1, 1)
		}
		e.vkCtx.CmdBarrierCompute(cb)
	}
	for l := 1; l < cfg.BlockCount; l++ {
		gl := &e.layers[l]
		var rtrFlags uint32
		var winSeqBDA uint64
		switch syncMode {
		case syncModeFast:
			rtrFlags = spirv.GPURouterFlagFastPacked | uint32(l)
			winSeqBDA = ms.winSeqBuf.BDA
		case syncModeSparse:
			rtrFlags = spirv.GPURouterFlagSparse | uint32(l)
			if l == cfg.BlockCount-1 {
				rtrFlags |= spirv.GPURouterFlagLastLayer
			}
			winSeqBDA = ms.winSeqBuf.BDA
		case syncModeIndirect:
			rtrFlags = spirv.GPURouterFlagIndirect
			winSeqBDA = ms.winSeqBuf.BDA
		}
		recordLayerWait := func() {
			if syncMode == syncModeEvent || syncMode == syncModeFast {
				e.vkCtx.CmdWaitEventHostNoFlush(cb, ms.layerEv[l])
				return
			}
			pcWait := spirv.WaitCPUMissPushConst{
				DoneSeqAddr: ms.cpuDoneSeqBuf.BDA + uint64(l)*128,
				MoEHdrAddr:  ms.moeHdrBuf.BDA,
			}
			e.vkCtx.CmdBindDispatchIndirect(cb, ms.pipeWaitCPUMiss, unsafe.Pointer(&pcWait), uint32(unsafe.Sizeof(pcWait)), ms.moeHdrBuf, 48, 1, 1, 1)
			e.vkCtx.CmdBarrierCompute(cb)
		}
		if !gl.isQSA {
			e.cmdMegaGDNPartADyn(cb, sess, l, bt, commit, l != cfg.PLELayer)
			e.vkCtx.CmdBarrierCompute(cb)
			e.cmdGPURouterAndIndirectMoEEx(cb, l, bt, rtrFlags, winSeqBDA)
			recordLayerWait()
		} else {
			qIdx := e.qsaLayerIdx[l]
			ks := sess.kvLayers[l]
			e.cmdFusedHCRead(cb, bt, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, 5, false, false, false, l-1)

			idxKDst := e.scIdxKRaw.BDA + uint64(qIdx)*uint64(MaxBatchT*cfg.IdxKeyDim*4)
			e.cmdMatVecBatch(cb, gl.attnQ, e.scX.BDA, e.scQFull.BDA, bt, 1.0, 0)
			e.cmdMatVecBatch(cb, gl.attnK, e.scX.BDA, e.scKCur.BDA, bt, 1.0, 0)
			e.cmdMatVecBatch(cb, gl.attnV, e.scX.BDA, e.scVCur.BDA, bt, 1.0, 0)
			if longCtxGPU {
				e.cmdMatVecBatch(cb, gl.idxQProj, e.scX.BDA, e.scDecIdxQDev.BDA, bt, 1.0, 0)
			}
			e.cmdMatVecBatch(cb, gl.idxKProj, e.scX.BDA, idxKDst, bt, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(cb)

			if e.kvQuant.IsSealKV() {
				sl := sess.sealLayers[l]
				pcPrep := spirv.SealKVPrepPushConst{
					QFullAddr:       e.scQFull.BDA,
					KInAddr:         e.scKCur.BDA,
					VInAddr:         e.scVCur.BDA,
					QNormWAddr:      gl.attnQNorm,
					KNormWAddr:      gl.attnKNorm,
					SinkKVAddr:      sl.sinkBuf.BDA,
					WinKVAddr:       sl.winBuf.BDA,
					StageKVAddr:     0,
					RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
					Pos3DAddr:       0,
					BasePos:         0xFFFFFFFF,
					T:               uint32(bt),
					RoPEMScale:      e.ropeMScale,
					Flags:           1, // pre-rotate Q once for 12:1 GQA SplitKV!
					BasePosPtr:      e.scLiveBasePos.BDA,
				}
				e.vkCtx.CmdBindDispatch(cb, e.pipeSealPrep, unsafe.Pointer(&pcPrep), uint32(unsafe.Sizeof(pcPrep)), uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(bt), 1)
				e.vkCtx.CmdBarrierCompute(cb)

				selBDA := e.scSelIdent.BDA
				if longCtxGPU {
					e.cmdGPUDecodeIdx(cb, sess, l, bt, idxKDst, e.scLiveBasePos.BDA, 0, 0)
					selBDA = e.scSel.BDA
				}
				e.cmdSealKVAttentionDecode(cb, sess, l, e.scQFull.BDA, selBDA, e.scWidths.BDA, e.scQSAOut.BDA, QSASelStride, bt, e.scLiveSealEnd.BDA+uint64(qIdx)*4)
				e.vkCtx.CmdBarrierCompute(cb)
			} else {
				pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
					QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
					QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
					KCacheAddr: sess.qsaKCache[l].BDA, VCacheAddr: sess.qsaVCache[l].BDA,
					KScaleAddr: sess.qsaKScale[l].BDA, VScaleAddr: sess.qsaVScale[l].BDA,
					BasePos: 0xFFFFFFFF, ResidentCells: uint32(sess.residentCells),
					BasePosPtr:      e.scLiveBasePos.BDA,
					PageToSlotAddr:  ks.pageToSlotBuf.BDA,
					RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
					RoPEMScale:      e.ropeMScale,
					KVFlags:         e.kvFlags,
				}
				e.vkCtx.CmdBindDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1)
				e.vkCtx.CmdBarrierCompute(cb)

				sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
				pcGath := e.kvDirectTransferPC(sess, l, ks.pageToSlotBuf.BDA, 0, 0, bt)
				pcGath.BasePosPtr = e.scLiveBasePos.BDA
				e.vkCtx.CmdBindDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint32(unsafe.Sizeof(pcGath)), 5, 1, 1)

				selBDA := e.scSelIdent.BDA
				if longCtxGPU {
					e.cmdGPUDecodeIdx(cb, sess, l, bt, idxKDst, e.scLiveBasePos.BDA, 0, 0)
					selBDA = e.scSel.BDA
				}

				pcAttn := spirv.QSAAttentionBatchPushConst{
					QFullAddr: e.scQFull.BDA,
					KCacheAddr: sess.qsaKCache[l].BDA, VCacheAddr: sess.qsaVCache[l].BDA,
					KScaleAddr: sess.qsaKScale[l].BDA, VScaleAddr: sess.qsaVScale[l].BDA,
					SelAddr: selBDA, WidthsAddr: e.scWidths.BDA, OutAddr: e.scQSAOut.BDA,
					SelStride:      QSASelStride,
					PageToSlotAddr: ks.pageToSlotBuf.BDA,
					KVFlags:        attnKVFlags,
					SysKCacheAddr:  sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
				}
				e.cmdQSAAttentionDecode(cb, &pcAttn, bt)
				e.vkCtx.CmdBarrierCompute(cb)
			}

			e.cmdMatVecBatch(cb, gl.attnOutput, e.scQSAOut.BDA, e.scPrevOut.BDA, bt, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(cb)

			e.cmdFusedFFNPrep(cb, l, bt)
			e.vkCtx.CmdBarrierCompute(cb)
			e.cmdGPURouterAndIndirectMoEEx(cb, l, bt, rtrFlags, winSeqBDA)
			recordLayerWait()
		}
	}
	e.cmdFusedHCRead(cb, bt, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 5, false, false, false, cfg.BlockCount-1)
	if e.mtp != nil {
		e.cmdCopyF32(cb, e.scR.BDA, e.scRHost.BDA, bt*cfg.HCD)
	}
	if mode == 0 && e.scLogitsDev != nil && e.pipeArgmaxTop1S1 != nil && e.pipeArgmaxTop1S2 != nil {
		e.cmdMatVecBatch(cb, e.outputWeight, e.scX.BDA, e.scLogitsDev.BDA, bt, 1.0, 0)
		e.vkCtx.CmdBarrierCompute(cb)
		vBytes := uint64(cfg.VocabSize) * 4
		for t := 0; t < bt; t++ {
			pcArg1 := spirv.ArgmaxTop1ProbPushConst{
				LogitsAddr: e.scLogitsDev.BDA + uint64(t)*vBytes,
				OutAddr:    e.scArgmaxPart.BDA + uint64(t)*64*16,
				Count:      uint32(cfg.VocabSize),
			}
			e.vkCtx.CmdBindDispatch(cb, e.pipeArgmaxTop1S1, unsafe.Pointer(&pcArg1), uint32(unsafe.Sizeof(pcArg1)), 64, 1, 1)
		}
		e.vkCtx.CmdBarrierCompute(cb)
		for t := 0; t < bt; t++ {
			pcArg2 := spirv.ArgmaxTop1ProbPushConst{
				LogitsAddr: e.scArgmaxPart.BDA + uint64(t)*64*16,
				OutAddr:    e.scTop1Out.BDA + uint64(t)*16,
				Count:      64,
			}
			e.vkCtx.CmdBindDispatch(cb, e.pipeArgmaxTop1S2, unsafe.Pointer(&pcArg2), uint32(unsafe.Sizeof(pcArg2)), 1, 1, 1)
		}
	} else if mode == 2 && e.scLogitsDev != nil && e.pipeSamplePenalty != nil && e.pipeSampleTopKS1 != nil && e.pipeSampleVerifyS2 != nil {
		e.cmdGPUSampleVerify(cb, bt)
	} else {
		e.cmdMatVecBatch(cb, e.outputWeight, e.scX.BDA, e.scLogits.BDA, bt, 1.0, 0)
	}
	if err := e.vkCtx.EndCmd(cb); err != nil {
		return err
	}
	if !longCtxGPU {
		ms.preRecChain47[bt-1][0][mode] = cb
		ms.preRecChain47Rec[bt-1][mode] = true
		ms.preRecChain47SysID[bt-1][mode] = sysSig
		ms.preRecChain47SyncMode[bt-1][mode] = syncMode
	} else {
		ms.preRecChain47Long[bt-1][mode] = cb
		ms.preRecChain47LongRec[bt-1][mode] = true
		ms.preRecChain47LongSysID[bt-1][mode] = sysSig
		ms.preRecChain47LongIdxID[bt-1][mode] = idxSig
		ms.preRecChain47LongSyncMode[bt-1][mode] = syncMode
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
		for wm := 0; wm < 2; wm++ {
			cb := ms.preRecPLE[bt-1][wm]
			if cb == nil {
				var err error
				if cb, err = e.vkCtx.AllocCommandBuffer(e.cmdPool); err != nil {
					return err
				}
			}
			if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
				return err
			}
			// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
			e.vkCtx.CmdBarrierCompute(cb)
			hp := uint32(1)
			if wm == 1 {
				hp |= 2
			}
			pcFlush := spirv.HCWriteNormBatchPushConst{
				RAddr: e.scR.BDA, XNAddr: e.scXN.BDA, NormWAddr: pl.hcAttnNorm,
				PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
				ESPFlagAddr: e.scESPFlag.BDA,
				D: uint32(cfg.D), HasPrev: hp, DoNorm: 0,
				CPUMissAddr: e.scCPUMiss.BDA,
			}
			e.vkCtx.CmdBindDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcFlush), uint32(unsafe.Sizeof(pcFlush)), 4, uint32(bt), 1)
			e.cmdMatVecBatch(cb, pl.pleKey, e.scPLEEmb.BDA, e.scPLEKey.BDA, bt, 1.0, 0)
			e.cmdMatVecBatch(cb, pl.pleValue, e.scPLEEmb.BDA, e.scPLEVal.BDA, bt, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(cb)

			pcPLE := spirv.PLEBatchPushConst{
				RAddr: e.scR.BDA, KeyAddr: e.scPLEKey.BDA, ValAddr: e.scPLEVal.BDA,
				NormKeyAddr: pl.pleNormKeyGPU, NormQAddr: pl.pleNormQueryGPU, NormConvAddr: pl.pleNormConvGPU,
				ConvWAddr: pl.pleConv1DGPU, HistAddr: sess.pleConvHistBuf.BDA, PendingAddr: sess.plePendingBuf.BDA,
				BatchT: uint32(bt),
			}
			e.vkCtx.CmdBindDispatch(cb, e.pipePLEApply, unsafe.Pointer(&pcPLE), uint32(unsafe.Sizeof(pcPLE)), 4, 1, 1)
			if commit {
				e.vkCtx.CmdBarrierCompute(cb)
				e.vkCtx.CmdBindDispatch(cb, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint32(unsafe.Sizeof(pcPLE)), uint32(cfg.HCD/128), 1, 1)
			}
			if err := e.vkCtx.EndCmd(cb); err != nil {
				return err
			}
			ms.preRecPLE[bt-1][wm] = cb
		}
	}

	// 2. Pre-record ALL 12 QSA Full-Layer CBs (wm=0..1, qIdx=0..11) for zero-sync shortCtx execution!
	for wm := 0; wm < 2; wm++ {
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
				if cb, err = e.vkCtx.AllocCommandBuffer(e.cmdPool); err != nil {
					return err
				}
			}
			if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
				return err
			}
			// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
			e.vkCtx.CmdBarrierCompute(cb)
			e.cmdFusedHCRead(cb, bt, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, 1, wm == 1, false, false, l-1)

			idxKDst := e.scIdxKRaw.BDA + uint64(qIdx)*uint64(MaxBatchT*cfg.IdxKeyDim*4)
			e.cmdMatVecBatch(cb, gl.attnQ, e.scX.BDA, e.scQFull.BDA, bt, 1.0, 0)
			e.cmdMatVecBatch(cb, gl.attnK, e.scX.BDA, e.scKCur.BDA, bt, 1.0, 0)
			e.cmdMatVecBatch(cb, gl.attnV, e.scX.BDA, e.scVCur.BDA, bt, 1.0, 0)
			e.cmdMatVecBatch(cb, gl.idxKProj, e.scX.BDA, idxKDst, bt, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(cb)

			pcQNorm := spirv.QSANormRoPEKVBatchPushConst{
				QFullAddr: e.scQFull.BDA, KInAddr: e.scKCur.BDA, VInAddr: e.scVCur.BDA,
				QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
				KCacheAddr: sess.qsaKCache[l].BDA, VCacheAddr: sess.qsaVCache[l].BDA,
				KScaleAddr: sess.qsaKScale[l].BDA, VScaleAddr: sess.qsaVScale[l].BDA,
				BasePos: 0xFFFFFFFF, ResidentCells: uint32(sess.residentCells),
				BasePosPtr:      e.scLiveBasePos.BDA,
				PageToSlotAddr:  ks.pageToSlotBuf.BDA,
				RoPEInvFreqAddr: e.ropeInvFreqBuf.BDA,
				RoPEMScale:      e.ropeMScale,
				KVFlags:         e.kvFlags,
			}
			e.vkCtx.CmdBindDispatch(cb, e.pipeQSANormBatch, unsafe.Pointer(&pcQNorm), uint32(unsafe.Sizeof(pcQNorm)), uint32(cfg.NHead+cfg.NHeadKV), uint32(bt), 1)
			e.vkCtx.CmdBarrierCompute(cb)

			sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
			pcGath := e.kvDirectTransferPC(sess, l, ks.pageToSlotBuf.BDA, 0, 0, bt)
			pcGath.BasePosPtr = e.scLiveBasePos.BDA
			e.vkCtx.CmdBindDispatch(cb, e.pipeKVGather, unsafe.Pointer(&pcGath), uint32(unsafe.Sizeof(pcGath)), 5, 1, 1)

			pcAttn := spirv.QSAAttentionBatchPushConst{
				QFullAddr: e.scQFull.BDA,
				KCacheAddr: sess.qsaKCache[l].BDA, VCacheAddr: sess.qsaVCache[l].BDA,
				KScaleAddr: sess.qsaKScale[l].BDA, VScaleAddr: sess.qsaVScale[l].BDA,
				SelAddr: e.scSelIdent.BDA, WidthsAddr: e.scWidths.BDA, OutAddr: e.scQSAOut.BDA,
				SelStride:      QSASelStride,
				PageToSlotAddr: ks.pageToSlotBuf.BDA,
				KVFlags:        attnKVFlags,
				SysKCacheAddr:  sysK, SysVCacheAddr: sysV, SysKScaleAddr: sysKSc, SysVScaleAddr: sysVSc,
			}
			e.cmdQSAAttentionDecode(cb, &pcAttn, bt)
			e.vkCtx.CmdBarrierCompute(cb)

			e.cmdMatVecBatch(cb, gl.attnOutput, e.scQSAOut.BDA, e.scPrevOut.BDA, bt, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(cb)

			e.cmdFusedFFNPrep(cb, l, bt)
			e.vkCtx.CmdBarrierCompute(cb)
			e.cmdGPURouterAndIndirectMoE(cb, l, bt)
			if err := e.vkCtx.EndCmd(cb); err != nil {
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
	for wm := 0; wm < 2; wm++ {
		cb := ms.preRecLMHead[bt-1][wm][mode]
		if cb == nil {
			var err error
			if cb, err = e.vkCtx.AllocCommandBuffer(e.cmdPool); err != nil {
				return err
			}
		}
		if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
			return err
		}
		// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
		e.vkCtx.CmdBarrierCompute(cb)
		e.cmdFusedHCRead(cb, bt, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 1, wm == 1, false, false, cfg.BlockCount-1)
		if e.mtp != nil {
			e.cmdCopyF32(cb, e.scR.BDA, e.scRHost.BDA, bt*cfg.HCD)
		}
		if mode == 0 && e.scLogitsDev != nil && e.pipeArgmaxTop1S1 != nil && e.pipeArgmaxTop1S2 != nil {
			e.cmdMatVecBatch(cb, e.outputWeight, e.scX.BDA, e.scLogitsDev.BDA, bt, 1.0, 0)
			e.vkCtx.CmdBarrierCompute(cb)
			vBytes := uint64(cfg.VocabSize) * 4
			for t := 0; t < bt; t++ {
				pcArg1 := spirv.ArgmaxTop1ProbPushConst{
					LogitsAddr: e.scLogitsDev.BDA + uint64(t)*vBytes,
					OutAddr:    e.scArgmaxPart.BDA + uint64(t)*64*16,
					Count:      uint32(cfg.VocabSize),
				}
				e.vkCtx.CmdBindDispatch(cb, e.pipeArgmaxTop1S1, unsafe.Pointer(&pcArg1), uint32(unsafe.Sizeof(pcArg1)), 64, 1, 1)
			}
			e.vkCtx.CmdBarrierCompute(cb)
			for t := 0; t < bt; t++ {
				pcArg2 := spirv.ArgmaxTop1ProbPushConst{
					LogitsAddr: e.scArgmaxPart.BDA + uint64(t)*64*16,
					OutAddr:    e.scTop1Out.BDA + uint64(t)*16,
					Count:      64,
				}
				e.vkCtx.CmdBindDispatch(cb, e.pipeArgmaxTop1S2, unsafe.Pointer(&pcArg2), uint32(unsafe.Sizeof(pcArg2)), 1, 1, 1)
			}
		} else if mode == 2 && e.scLogitsDev != nil && e.pipeSamplePenalty != nil && e.pipeSampleTopKS1 != nil && e.pipeSampleVerifyS2 != nil {
			e.cmdGPUSampleVerify(cb, bt)
		} else {
			e.cmdMatVecBatch(cb, e.outputWeight, e.scX.BDA, e.scLogits.BDA, bt, 1.0, 0)
		}
		if err := e.vkCtx.EndCmd(cb); err != nil {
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
	for wm := 0; wm < 2; wm++ {
		for l := 0; l < e.Cfg.BlockCount; l++ {
			if e.layers[l].isQSA {
				continue
			}
			gIdx := e.gdnLayerIdx[l]
			cb, err := e.vkCtx.AllocCommandBuffer(e.cmdPool)
			if err != nil {
				return err
			}
			if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
				return err
			}
			if l == 0 {
				// Ensure CPU-written HOST_CACHED tables (expTableBuf, scLiveBasePos, scWidths) are visible to pre-recorded CBs.
				e.vkCtx.CmdBarrierHostToCompute(cb)
			} else {
				// Cross-CB compute barrier for zero-syncobj Queue-0 FIFO chaining!
				e.vkCtx.CmdBarrierCompute(cb)
			}
			e.cmdMegaGDNPartA(cb, sess, l, bt, commit, wm == 1)
			e.vkCtx.CmdBarrierCompute(cb)
			e.cmdGPURouterAndIndirectMoE(cb, l, bt)
			if err := e.vkCtx.EndCmd(cb); err != nil {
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
	if ms == nil || e.vkCtx == nil {
		return
	}
	if ms.pipeConvL2 != nil {
		e.vkCtx.DestroyComputePipeline(ms.pipeConvL2)
	}
	if ms.pipeGPURouteDyn != nil {
		e.vkCtx.DestroyComputePipeline(ms.pipeGPURouteDyn)
	}
	if ms.pipeWaitCPUMiss != nil {
		e.vkCtx.DestroyComputePipeline(ms.pipeWaitCPUMiss)
	}
	for bt := 0; bt < 8; bt++ {
		for _, p := range []*vk.ComputePipeline{
			ms.pipeHCUpMix[bt], ms.pipeHCUpMixHost[bt], ms.pipeRouterShDot[bt],
		} {
			if p != nil {
				e.vkCtx.DestroyComputePipeline(p)
			}
		}
	}
	for bt := 0; bt < 6; bt++ {
		for _, p := range []*vk.ComputePipeline{
			ms.pipeHCDownSiLU[bt], ms.pipeShGateUp[bt], ms.pipeGPURoute[bt],
		} {
			if p != nil {
				e.vkCtx.DestroyComputePipeline(p)
			}
		}
	}
	for bt := 0; bt < 4; bt++ {
		for _, p := range []*vk.ComputePipeline{
			ms.pipeQSAHC[bt], ms.pipeQSAFFN[bt],
		} {
			if p != nil {
				e.vkCtx.DestroyComputePipeline(p)
			}
		}
	}
	for l := range ms.layerEv {
		if ms.layerEv[l] != nil {
			e.vkCtx.DestroyEvent(ms.layerEv[l])
		}
	}
	for _, b := range []*vk.Buffer{ms.barBuf, ms.gdnHCDescBuf, ms.gdnFFNDescBuf, ms.qsaHCDescBuf, ms.qsaFFNDescBuf, ms.expTableBuf, ms.moeHdrBuf, ms.routeOutBuf, ms.winSeqBuf, ms.cpuDoneSeqBuf} {
		if b != nil {
			e.vkCtx.DestroyBuffer(b)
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
	if loc.Tier == TierVRAM {
		e.mega.hExpTable[flat] = spirv.ExpertTableEntry{
			BDAGate: loc.BDAGate,
			BDAUp:   loc.BDAUp,
			BDADown: loc.BDADown,
		}
	} else {
		e.mega.hExpTable[flat] = spirv.ExpertTableEntry{}
	}
}

// syncAllExpertTable refreshes the entire 768 KB GPU expert BDA table (called on load and after Elastic shrink/grow).
func (e *Engine) syncAllExpertTable() {
	if e.mega == nil {
		return
	}
	e.locMu.RLock()
	for flat := range e.expertLocs {
		loc := &e.expertLocs[flat]
		if loc.Tier == TierVRAM {
			e.mega.hExpTable[flat] = spirv.ExpertTableEntry{
				BDAGate: loc.BDAGate,
				BDAUp:   loc.BDAUp,
				BDADown: loc.BDADown,
			}
		} else {
			e.mega.hExpTable[flat] = spirv.ExpertTableEntry{}
		}
	}
	e.locMu.RUnlock()
}

// cmdFusedHCRead runs full-grid zero-global-barrier HC Read for ANY T in 1..16:
//   [opt CopyR] -> [opt CPUMiss+=PrevOut] -> HCWriteNormBatch -> (DecodeHCDownSiLU [320 WGs] || hcInj [4 WGs])
//   -> DecodeHCUpMix [640 WGs, LDS lo, lane0-only xnBuf/Sigmoid, opt XHost write]!
func (e *Engine) cmdFusedHCRead(cb *vk.CommandBuffer, T int, normBDA uint64, down, up, inj gpuTensor, withInj bool, hasPrev uint32, addCPUMiss, copyRHost, writeHostX bool, espLayer int) {
	ms := e.mega
	cfg := &e.Cfg
	if copyRHost {
		e.cmdCopyF32(cb, e.scRHost.BDA, e.scR.BDA, T*cfg.HCD)
		e.vkCtx.CmdBarrierCompute(cb)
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
	pcHC := spirv.HCWriteNormBatchPushConst{
		RAddr: e.scR.BDA, XNAddr: e.scXN.BDA, NormWAddr: normBDA,
		PrevOutAddr: e.scPrevOut.BDA, PrevInjAddr: e.scPrevInj.BDA,
		ESPDirAddr: espAddr, ESPFlagAddr: e.scESPFlag.BDA,
		D: uint32(cfg.D), HasPrev: hp, DoNorm: 1, ESPScale: espSc,
		CPUMissAddr: cpuMissBDA,
		MoEHdrAddr:  ms.moeHdrBuf.BDA,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeHCNormBatch, unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), 4, uint32(T), 1)
	e.vkCtx.CmdBarrierCompute(cb)

	// Parallel: DecodeHCDownSiLU (pure FP32, 320 WGs = 5 WGs/CU) || hcInject (4 WGs)
	for t0 := 0; t0 < T; t0 += 6 {
		bt := T - t0
		if bt > 6 {
			bt = 6
		}
		pcDn := spirv.DecodeHCDownSiLUPushConst{
			WAddr: down.bda,
			XAddr: e.scXN.BDA + uint64(t0)*uint64(cfg.HCD)*4,
			YAddr: e.scLo.BDA + uint64(t0)*uint64(cfg.HCLR)*4,
			Rows:  uint32(cfg.HCLR),
			Cols:  uint32(cfg.HCD),
		}
		e.vkCtx.CmdBindDispatch(cb, ms.pipeHCDownSiLU[bt-1], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), uint32(cfg.HCLR), 1, 1)
	}
	if withInj {
		e.cmdMatVecBatch(cb, inj, e.scXN.BDA, e.scPrevInj.BDA, T, 1.0, 0)
	}
	e.vkCtx.CmdBarrierCompute(cb)

	// Full-grid 640-WG (10 WGs/CU) LDS-staged hcUp + HCMixUp (+ optional scXHost): 1-pass for T=1..8, 2-pass for T=9..16!
	for t0 := 0; t0 < T; t0 += 8 {
		bt := T - t0
		if bt > 8 {
			bt = 8
		}
		pcUp := spirv.DecodeHCUpMixPushConst{
			WUpAddr:   up.bda,
			LoAddr:    e.scLo.BDA + uint64(t0)*uint64(cfg.HCLR)*4,
			XNAddr:    e.scXN.BDA + uint64(t0)*uint64(cfg.HCD)*4,
			XAddr:     e.scX.BDA + uint64(t0)*uint64(cfg.D)*4,
			XHostAddr: e.scXHost.BDA + uint64(t0)*uint64(cfg.D)*4,
		}
		pipe := ms.pipeHCUpMix[bt-1]
		if writeHostX {
			pipe = ms.pipeHCUpMixHost[bt-1]
		}
		e.vkCtx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pcUp), uint32(unsafe.Sizeof(pcUp)), uint32(cfg.D/4), 1, 1)
	}
	e.vkCtx.CmdBarrierCompute(cb)
}

// cmdFusedFFNPrep runs HC_FFN Read (ROUTE_V4=2: skips unconditional XHost write; GPURouterPlan copies only miss tokens!)
// + concurrent LDS-tiled Router+ShDot (128 WGs) || SharedGateUpSwiGLU (160 WGs)!
func (e *Engine) cmdFusedFFNPrep(cb *vk.CommandBuffer, l int, T int) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	// Write scXHost during Decode_HCUpMixHost (2 full CmdBarrierComputes before GPURouterPlan Doorbell ->
	// 100% eliminates RDNA4 same-dispatch PCIe ordering race on 40 KB XHost while saving ~3 us/layer in GPURouterPlan!).
	e.cmdFusedHCRead(cb, T, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject, true, 1, false, false, true, -1)

	// Concurrent: 1..2-pass LDS-tiled Router+ShDot (T=1..8 in 1 pass!) || pure-FP32 LDS-tiled SharedGateUpSwiGLU!
	for t0 := 0; t0 < T; t0 += 8 {
		bt := T - t0
		if bt > 8 {
			bt = 8
		}
		xOff := e.scX.BDA + uint64(t0)*uint64(cfg.D)*4
		pcRtr := spirv.DecodeRouterShDotPushConst{
			XAddr:         xOff,
			WRouterAddr:   gl.ffnGateInp.bda,
			RouterOutAddr: e.scRouter.BDA + uint64(t0)*uint64(cfg.ExpertCount)*4,
			WShDotAddr:    gl.ffnGateInpShexpGPU.bda,
			ShDotOutAddr:  e.scShGateDot.BDA + uint64(t0)*4,
		}
		e.vkCtx.CmdBindDispatch(cb, ms.pipeRouterShDot[bt-1], unsafe.Pointer(&pcRtr), uint32(unsafe.Sizeof(pcRtr)), uint32(cfg.ExpertCount), 1, 1)
	}
	for t0 := 0; t0 < T; t0 += 6 {
		bt := T - t0
		if bt > 6 {
			bt = 6
		}
		xOff := e.scX.BDA + uint64(t0)*uint64(cfg.D)*4
		pcSh := spirv.DecodeSharedGateUpPushConst{
			XAddr:        xOff,
			WShGateAddr:  gl.ffnGateShexp.bda,
			WShUpAddr:    gl.ffnUpShexp.bda,
			ShHidOutAddr: e.scShHid.BDA + uint64(t0)*uint64(cfg.SharedFFNDim)*4,
		}
		e.vkCtx.CmdBindDispatch(cb, ms.pipeShGateUp[bt-1], unsafe.Pointer(&pcSh), uint32(unsafe.Sizeof(pcSh)), uint32(cfg.SharedFFNDim/4), 1, 1)
	}
}

// cmdMegaGDNPartA records the full-grid zero-global-barrier GDN Part-A pipeline for ANY T in 1..16:
//   1. Fused HC_attn Read (HCWriteNorm + 320-WG HCDownSiLU||Inj + 640-WG LDS HCUpMix)
//   2. Parallel full-grid attnQKV || attnGate || ssmAlpha || ssmBeta (Q8_V2/CoopV3 + Q6K/CoopV2!)
//   3. GDNConvL2 (zero global barriers!)
//   4. GDNRecurrenceBatch
//   5. ssmOut
//   6. Fused FFNPrep (HC_FFN Read + concurrent 128-WG RouterShDot || 160-WG SharedGateUpSwiGLU!)
func (e *Engine) cmdMegaGDNPartA(cb *vk.CommandBuffer, st *SessionState, l int, T int, commit bool, addCPUMiss bool) {
	e.cmdMegaGDNPartAEx(cb, st, l, T, commit, addCPUMiss, false)
}

func (e *Engine) cmdMegaGDNPartADyn(cb *vk.CommandBuffer, st *SessionState, l int, T int, commit bool, dynCPUMiss bool) {
	e.cmdMegaGDNPartAEx(cb, st, l, T, commit, false, dynCPUMiss)
}

func (e *Engine) cmdMegaGDNPartAEx(cb *vk.CommandBuffer, st *SessionState, l int, T int, commit bool, addCPUMiss bool, dynCPUMiss bool) {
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
	if l == 0 {
		hasPrev = 0
		copyR = true
		addCPUMiss = false
		espLayer = -1
	} else if l == cfg.PLELayer {
		hasPrev = 0
		addCPUMiss = false
		espLayer = -1
	}
	e.cmdFusedHCRead(cb, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, hasPrev, addCPUMiss, copyR, false, espLayer)

	qkvDst := e.scQKVIn.BDA
	updHist := uint32(1)
	commitMode := uint32(1)
	workStateBDA := st.gdnStateBufs[l].BDA
	if !commit {
		qkvDst = e.scGDNQKV[gIdx].BDA
		updHist = 0
		commitMode = 0
		workStateBDA = e.scGDNWork.BDA
	}

	e.cmdMatVecBatch(cb, gl.attnQKV, e.scX.BDA, qkvDst, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.attnGate, e.scX.BDA, e.scZ.BDA, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.ssmAlpha, e.scX.BDA, e.scAlpha.BDA, T, 1.0, 0)
	e.cmdMatVecBatch(cb, gl.ssmBeta, e.scX.BDA, e.scBeta.BDA, T, 1.0, 0)
	e.vkCtx.CmdBarrierCompute(cb)

	pcConv := spirv.GDNConvBatchPushConst{
		QKVInAddr: qkvDst, QKVOutAddr: e.scQKVOut.BDA,
		HistAddr: st.gdnHistBufs[l].BDA, WeightAddr: gl.ssmConv1D,
		Channels: uint32(cfg.HCD), BatchT: uint32(T), UpdateHist: updHist,
	}
	e.vkCtx.CmdBindDispatch(cb, ms.pipeConvL2, unsafe.Pointer(&pcConv), uint32(unsafe.Sizeof(pcConv)), uint32(cfg.HCD/128), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	pcRec := spirv.GDNRecurrenceBatchPushConst{
		QKVAddr: e.scQKVOut.BDA, ZAddr: e.scZ.BDA,
		AlphaAddr: e.scAlpha.BDA, BetaAddr: e.scBeta.BDA,
		DtBiasAddr: gl.ssmDtBias, SSMAAdr: gl.ssmA,
		NormWAddr: gl.ssmNorm, StateAddr: st.gdnStateBufs[l].BDA,
		WorkStateAddr: workStateBDA, LogAddr: e.scGDNLog[gIdx].BDA,
		OutAddr: e.scGDNOut.BDA, BatchT: uint32(T), CommitMode: commitMode,
	}
	e.vkCtx.CmdBindDispatch(cb, e.pipeGDNRecBatch, unsafe.Pointer(&pcRec), uint32(unsafe.Sizeof(pcRec)), uint32(cfg.SSMTimeRank), 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	e.cmdMatVecBatch(cb, gl.ssmOut, e.scGDNOut.BDA, e.scPrevOut.BDA, T, 1.0, 0)
	e.vkCtx.CmdBarrierCompute(cb)

	e.cmdFusedFFNPrep(cb, l, T)
}

// cmdGPURouterAndIndirectMoE records GPURouterPlan (fires CPU Doorbell!) + SharedDown + Indirect GateUp/Down/Reduce
// directly inside the SAME command buffer — 0 CPU stall, 0 dynamic CB recording, 0 PartA->MoE GPU bubble!
func (e *Engine) cmdGPURouterAndIndirectMoE(cb *vk.CommandBuffer, l int, T int) {
	e.cmdGPURouterAndIndirectMoEEx(cb, l, T, 0, 0)
}

func (e *Engine) cmdGPURouterAndIndirectMoEEx(cb *vk.CommandBuffer, l int, T int, routerFlags uint32, winSeqBDA uint64) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	layerGateType := e.expertLocs[l*cfg.ExpertCount].GateType
	layerDownType := e.expertLocs[l*cfg.ExpertCount].DownType

	planAddr := e.scHitPlan.BDA
	if T >= 2 {
		planAddr = e.scUniqPlan.BDA
	}
	expLayerAddr := ms.expTableBuf.BDA + uint64(l*cfg.ExpertCount)*uint64(unsafe.Sizeof(spirv.ExpertTableEntry{}))
	pcRtr := spirv.GPURouterPushConst{
		RouterAddr:    e.scRouter.BDA,
		ShGateDotAddr: e.scShGateDot.BDA,
		ExpTableAddr:  expLayerAddr,
		HitPlanAddr:   planAddr,
		HitReduceAddr: e.scHitReduce.BDA,
		HitRangeAddr:  e.scHitRange.BDA,
		MoEHeaderAddr: ms.moeHdrBuf.BDA,
		RouteOutAddr:  ms.routeOutBuf.BDA + uint64(l)*routeOutStride,
		BatchT:        uint32(T),
		Flags:         routerFlags,
		XAddr:         0,             // XHost already written 2 barriers earlier by Decode_HCUpMixHost (StoreF32MakeAvail)!
		XHostAddr:     e.scXHost.BDA, // Keep non-posted PCIe fence atomics on XHost across all 16 EA channels before Doorbell!
		WinSeqAddr:    winSeqBDA,
	}
	rtrPipe := ms.pipeGPURouteDyn
	if T <= 6 {
		rtrPipe = ms.pipeGPURoute[T-1]
	}
	e.vkCtx.CmdBindDispatch(cb, rtrPipe, unsafe.Pointer(&pcRtr), uint32(unsafe.Sizeof(pcRtr)), 1, 1, 1)
	e.vkCtx.CmdBarrierComputeIndirect(cb)

	// Shared Expert Down + True Hardware vkCmdDispatchIndirect VRAM Routed Experts (ZERO wasted empty WGs!)
	e.cmdMatVecBatch(cb, gl.ffnDownShexp, e.scShHid.BDA, e.scPrevOut.BDA, T, 1.0, 0)
	gU1, gU2 := e.lutForUniqGateUp(layerGateType)
	dL1, dL2 := e.lutFor(layerDownType)
	maxSlots := uint32(T * 10)

	if T >= 2 {
		pcGU := spirv.BatchMultiExpertPushConst{
			PlanAddr: e.scUniqPlan.BDA, RangesAddr: ms.moeHdrBuf.BDA,
			XAddr: e.scX.BDA, OutAddr: e.scExpHid.BDA,
			LutAddr: gU1, Lut2Addr: gU2,
			TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
		}
		e.vkCtx.CmdBindDispatchIndirect(cb, e.uniqGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), ms.moeHdrBuf, 16, uint32(cfg.ExpertFFNDim/4), maxSlots, 1)
		e.vkCtx.CmdBarrierCompute(cb)

		pcDn := spirv.BatchMultiExpertPushConst{
			PlanAddr: e.scUniqPlan.BDA, RangesAddr: ms.moeHdrBuf.BDA,
			XAddr: e.scExpHid.BDA, OutAddr: e.scExpDownTmp.BDA,
			LutAddr: dL1, Lut2Addr: dL2,
			TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
		}
		e.vkCtx.CmdBindDispatchIndirect(cb, e.uniqDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), ms.moeHdrBuf, 28, uint32(cfg.D/16), maxSlots, 1)
		e.vkCtx.CmdBarrierCompute(cb)

		pcRed := spirv.BatchMultiExpertPushConst{
			PlanAddr: e.scHitReduce.BDA, RangesAddr: e.scHitRange.BDA,
			XAddr: e.scExpDownTmp.BDA, OutAddr: e.scPrevOut.BDA,
			TotalHits: uint32(T), Rows: uint32(cfg.D),
		}
		e.vkCtx.CmdBindDispatch(cb, e.pipeReduceDown, unsafe.Pointer(&pcRed), uint32(unsafe.Sizeof(pcRed)), uint32(cfg.D/128), uint32(T), 1)
	} else {
		pcGU := spirv.BatchMultiExpertPushConst{
			PlanAddr: e.scHitPlan.BDA, RangesAddr: ms.moeHdrBuf.BDA,
			XAddr: e.scX.BDA, OutAddr: e.scExpHid.BDA,
			LutAddr: gU1, Lut2Addr: gU2,
			TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.ExpertFFNDim), Cols: uint32(cfg.D),
		}
		e.vkCtx.CmdBindDispatchIndirect(cb, e.batchGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), ms.moeHdrBuf, 16, uint32(cfg.ExpertFFNDim/4), maxSlots, 1)
		e.vkCtx.CmdBarrierCompute(cb)

		pcDn := spirv.BatchMultiExpertPushConst{
			PlanAddr: e.scHitPlan.BDA, RangesAddr: e.scHitRange.BDA,
			XAddr: e.scExpHid.BDA, OutAddr: e.scPrevOut.BDA,
			LutAddr: dL1, Lut2Addr: dL2,
			TotalHits: uint32(T), Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
		}
		e.vkCtx.CmdBindDispatch(cb, e.batchDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), uint32(cfg.D/16), uint32(T), 1)
	}
}

func (e *Engine) cpuMissLayerBDA(l int) uint64 {
	if l < 0 || l >= e.Cfg.BlockCount {
		return e.scCPUMiss.BDA
	}
	return e.scCPUMiss.BDA + uint64(l)*uint64(MaxBatchT*e.Cfg.D*4)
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
		_ = e.vkCtx.SetEvent(e.mega.layerEv[l])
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
	for i := 0; i < missCnt; i++ {
		for atomic.LoadUint32(&ro.Misses[i].Pad) < wantPadSeq {
		}
	}
	baseFlat := l * e.Cfg.ExpertCount
	e.locMu.RLock()
	for i := 0; i < missCnt; i++ {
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
		_ = e.vkCtx.SetEvent(ms.layerEv[l])
		return
	}
	e.runCPUMissesCore(l, T, missCnt, winSeq, prof)
	_ = e.vkCtx.SetEvent(ms.layerEv[l])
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
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
	}
	missCnt := int(ro.MissCount)
	e.Metrics.ExpertVRAMHits.Add(int64(ro.TotalHits))
	e.Metrics.ExpertRAMMisses.Add(int64(missCnt))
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

func (e *Engine) recordDeferredAdaptAndMetrics(T int, recordMetricsLayers1to47 bool) {
	ms := e.mega
	cfg := &e.Cfg
	nCh := T * 10
	if recordMetricsLayers1to47 {
		var hits, misses int64
		for l := 1; l < cfg.BlockCount; l++ {
			ro := ms.hRouteOut[l]
			hits += int64(ro.TotalHits)
			misses += int64(ro.MissCount)
		}
		e.Metrics.ExpertVRAMHits.Add(hits)
		e.Metrics.ExpertRAMMisses.Add(misses)
	}
	if e.adapt != nil {
		for l := 0; l < cfg.BlockCount; l++ {
			ro := ms.hRouteOut[l]
			baseFlat := l * cfg.ExpertCount
			for i := 0; i < nCh; i++ {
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
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
	}

	missCnt := int(ro.MissCount)
	totHits := int64(ro.TotalHits)
	e.Metrics.ExpertVRAMHits.Add(totHits)
	e.Metrics.ExpertRAMMisses.Add(int64(missCnt))

	// Unblock GPU VkEvent IMMEDIATELY when missCnt == 0 (before CPU-side RecordAccess!) so next layer starts with ~0 stall!
	if !deferSignal && missCnt == 0 && l < len(ms.layerEv) && ms.layerEv[l] != nil {
		_ = e.vkCtx.SetEvent(ms.layerEv[l])
	}
	if !deferAdapt && e.adapt != nil {
		baseFlat := l * e.Cfg.ExpertCount
		nCh := T * 10
		for i := 0; i < nCh; i++ {
			e.adapt.RecordAccess(baseFlat + int(ro.ChosenEID[i]))
		}
	}
	if missCnt == 0 {
		return false, wantSeq
	}
	e.runCPUMissesCore(l, T, missCnt, wantSeq, prof)
	if !deferSignal && l < len(ms.layerEv) && ms.layerEv[l] != nil {
		_ = e.vkCtx.SetEvent(ms.layerEv[l])
	}
	return true, wantSeq
}

func (e *Engine) cmdMegaQSAHC(cb *vk.CommandBuffer, slot int, T int, addCPUMiss bool) {
	if slot == 12 {
		e.cmdFusedHCRead(cb, T, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 1, addCPUMiss, false, false, e.Cfg.BlockCount-1)
		return
	}
	// QSA layer index: l = (slot+1)*4 - 1
	l := (slot+1)*e.Cfg.FullAttnIntv - 1
	gl := &e.layers[l]
	e.cmdFusedHCRead(cb, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject, true, 1, addCPUMiss, false, false, l-1)
}

func (e *Engine) cmdMegaQSAFFNPrep(cb *vk.CommandBuffer, qIdx int, T int) {
	l := (qIdx+1)*e.Cfg.FullAttnIntv - 1
	e.cmdFusedFFNPrep(cb, l, T)
}
