package engine

import (
	"fmt"
	"math"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/cpuexec"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

const megaNumWGs uint32 = 192 // 192 resident WGs x 128 threads = 3 WGs/CU on R9700 (64 CUs, 100% deadlock-free!)

type megaState struct {
	pipeQSAHC    [4]*vk.ComputePipeline // T = 1..4 (compact <16 KB MegaHCRead for GDN, QSA, and output_hc!)
	pipeQSAFFN   [4]*vk.ComputePipeline // T = 1..4 (compact <22 KB MegaFFNPrep: HC_FFN + Router + ShDot + SharedGateUpSwiGLU!)
	pipeConvL2   *vk.ComputePipeline    // zero-global-barrier fused GDNConv + GDNL2Norm!
	pipeGPURoute [4]*vk.ComputePipeline // T = 1..4 GPU Top-10 Router + VRAM Hit/Uniq Plan + Doorbell!

	barBuf        *vk.Buffer // 64 B pure DEVICE_LOCAL zero-initialized once
	gdnHCDescBuf  *vk.Buffer // 36 GDN layers HC_attn descriptors
	gdnFFNDescBuf *vk.Buffer // 36 GDN layers FFNPrep descriptors
	qsaHCDescBuf  *vk.Buffer // 12 QSA layers + slot 12 = output_hc
	qsaFFNDescBuf *vk.Buffer // 12 QSA layers FFNPrep descriptors

	// GPU-driven Router + Doorbell buffers
	expTableBuf *vk.Buffer               // 24,576 x 32 B ReBAR write-only mirror of expertLocs
	hExpTable   []spirv.ExpertTableEntry // mapped ReBAR slice
	moeHdrBuf   *vk.Buffer               // 16 B pure DEVICE_LOCAL MegaMoEHeader
	routeOutBuf *vk.Buffer               // HOST_COHERENT SysRAM MegaRouteOut (GPU->CPU Doorbell!)
	hRouteOut   *spirv.MegaRouteOut
	doorbellSeq uint32

	qsaLayerIdx []int // layer -> 0..11 for QSA (-1 for GDN)

	// Pre-recorded SIMULTANEOUS_USE full-layer command buffers for all 36 GDN layers (T=1..4, withMiss=0..1):
	// Each CB runs COMPLETE Part A -> GPURouterPlan (rings Doorbell!) -> SharedDown + Indirect GateUp/Down/Reduce
	// in ONE single vkQueueSubmit2 with ZERO dynamic recording and ZERO PartA->MoE GPU bubble!
	preRecFullGDN [4][2][36]*vk.CommandBuffer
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
	for bt := 1; bt <= 4; bt++ {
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

	zeros := make([]byte, 64)
	if ms.barBuf, err = uploader.UploadNewBuffer(zeros); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc mega barrier buf: %w", err)
	}
	if ms.moeHdrBuf, err = uploader.UploadNewBuffer(zeros[:16]); err != nil {
		e.mega = ms
		e.closeMegakernel()
		return fmt.Errorf("alloc mega MoE header buf: %w", err)
	}

	// ReBAR write-only expert BDA table (24,576 x 32 B = 768 KB)
	totalExps := e.Cfg.BlockCount * e.Cfg.ExpertCount
	expBytes := uint64(totalExps) * uint64(unsafe.Sizeof(spirv.ExpertTableEntry{}))
	if ms.expTableBuf, err = e.vkCtx.CreateBuffer(expBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0); err != nil {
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

	// HOST_COHERENT SysRAM Doorbell & RouteOut buffer
	outBytes := uint64((int(unsafe.Sizeof(spirv.MegaRouteOut{})) + 63) &^ 63)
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
	ms.hRouteOut = (*spirv.MegaRouteOut)(outPtr)
	*ms.hRouteOut = spirv.MegaRouteOut{}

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

	// Pre-record COMPLETE Full-Layer SIMULTANEOUS_USE command buffers for all 36 GDN layers (T=1..4, withMiss=0..1):
	//   Part A (MegaHCRead + Parallel QKV/Gate/AB + GDNConvL2 + GDNRec + ssmOut + MegaFFNPrep)
	//   -> GPURouterPlan (rings CPU Doorbell!)
	//   -> SharedDown + Indirect GateUp/Down/Reduce!
	for bt := 1; bt <= 4; bt++ {
		commit := (bt == 1)
		for wm := 0; wm < 2; wm++ {
			for l := 0; l < e.Cfg.BlockCount; l++ {
				gIdx := e.gdnLayerIdx[l]
				if gIdx < 0 {
					continue
				}
				cb, err := e.vkCtx.AllocCommandBuffer(e.cmdPool)
				if err != nil {
					e.closeMegakernel()
					return err
				}
				if err := e.vkCtx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
					e.closeMegakernel()
					return err
				}
				e.cmdMegaGDNPartA(cb, sess, l, bt, commit, wm == 1)
				e.vkCtx.CmdBarrierCompute(cb)
				e.cmdGPURouterAndIndirectMoE(cb, l, bt)
				if err := e.vkCtx.EndCmd(cb); err != nil {
					e.closeMegakernel()
					return err
				}
				ms.preRecFullGDN[bt-1][wm][gIdx] = cb
			}
		}
	}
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
	for bt := 0; bt < 4; bt++ {
		if ms.pipeQSAHC[bt] != nil {
			e.vkCtx.DestroyComputePipeline(ms.pipeQSAHC[bt])
		}
		if ms.pipeQSAFFN[bt] != nil {
			e.vkCtx.DestroyComputePipeline(ms.pipeQSAFFN[bt])
		}
		if ms.pipeGPURoute[bt] != nil {
			e.vkCtx.DestroyComputePipeline(ms.pipeGPURoute[bt])
		}
	}
	for _, b := range []*vk.Buffer{ms.barBuf, ms.gdnHCDescBuf, ms.gdnFFNDescBuf, ms.qsaHCDescBuf, ms.qsaFFNDescBuf, ms.expTableBuf, ms.moeHdrBuf, ms.routeOutBuf} {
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

// cmdMegaGDNPartA records the compact L0-I$-resident GDN Part-A pipeline (27 dispatches -> 6 dispatches!):
//   1. MegaHCRead (6 dispatches -> 1, <16 KB)
//   2. Parallel full-grid attnQKV || attnGate || ssmAlpha || ssmBeta (256-WG peak bandwidth!)
//   3. GDNConvL2 (2 dispatches -> 1, zero global barriers!)
//   4. GDNRecurrenceBatch (5.8 us register-resident!)
//   5. ssmOut (256-WG peak bandwidth!)
//   6. MegaFFNPrep (12 dispatches -> 1, <22 KB: HC_FFN + Router + ShDot + SharedGateUpSwiGLU!)
func (e *Engine) cmdMegaGDNPartA(cb *vk.CommandBuffer, st *SessionState, l int, T int, commit bool, addCPUMiss bool) {
	ms := e.mega
	cfg := &e.Cfg
	gl := &e.layers[l]
	gIdx := e.gdnLayerIdx[l]

	var extra uint32
	if addCPUMiss && l != 0 && l != cfg.PLELayer {
		extra = spirv.MegaFlagAddCPUMiss
	}
	descStride := uint64(unsafe.Sizeof(spirv.MegaQSAHCDesc{}))
	pcHC := spirv.MegaLayerPushConst{
		DescAddr: ms.gdnHCDescBuf.BDA + uint64(gIdx)*descStride,
		BarAddr:  ms.barBuf.BDA,
		NumWGs:   megaNumWGs,
		Flags:    extra,
	}
	e.vkCtx.CmdBindDispatch(cb, ms.pipeQSAHC[T-1], unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), megaNumWGs, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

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

	pcFFN := spirv.MegaLayerPushConst{
		DescAddr: ms.gdnFFNDescBuf.BDA + uint64(gIdx)*descStride,
		BarAddr:  ms.barBuf.BDA,
		NumWGs:   megaNumWGs,
		Flags:    0,
	}
	e.vkCtx.CmdBindDispatch(cb, ms.pipeQSAFFN[T-1], unsafe.Pointer(&pcFFN), uint32(unsafe.Sizeof(pcFFN)), megaNumWGs, 1, 1)
}

// cmdGPURouterAndIndirectMoE records GPURouterPlan (fires CPU Doorbell!) + SharedDown + Indirect GateUp/Down/Reduce
// directly inside the SAME command buffer — 0 CPU stall, 0 dynamic CB recording, 0 PartA->MoE GPU bubble!
func (e *Engine) cmdGPURouterAndIndirectMoE(cb *vk.CommandBuffer, l int, T int) {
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
		RouteOutAddr:  ms.routeOutBuf.BDA,
		BatchT:        uint32(T),
	}
	e.vkCtx.CmdBindDispatch(cb, ms.pipeGPURoute[T-1], unsafe.Pointer(&pcRtr), uint32(unsafe.Sizeof(pcRtr)), 1, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)

	// Shared Expert Down + Indirect VRAM Routed Experts (reading live TotalHits/NumUnique from ms.moeHdrBuf!)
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
		e.vkCtx.CmdBindDispatch(cb, e.uniqGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), uint32(cfg.ExpertFFNDim/4), maxSlots, 1)
		e.vkCtx.CmdBarrierCompute(cb)

		pcDn := spirv.BatchMultiExpertPushConst{
			PlanAddr: e.scUniqPlan.BDA, RangesAddr: ms.moeHdrBuf.BDA,
			XAddr: e.scExpHid.BDA, OutAddr: e.scExpDownTmp.BDA,
			LutAddr: dL1, Lut2Addr: dL2,
			TotalHits: 0xFFFFFFFF, Rows: uint32(cfg.D), Cols: uint32(cfg.ExpertFFNDim),
		}
		e.vkCtx.CmdBindDispatch(cb, e.uniqDownPipes[layerDownType], unsafe.Pointer(&pcDn), uint32(unsafe.Sizeof(pcDn)), uint32(cfg.D/16), maxSlots, 1)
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
		e.vkCtx.CmdBindDispatch(cb, e.batchGateUpPipes[layerGateType], unsafe.Pointer(&pcGU), uint32(unsafe.Sizeof(pcGU)), uint32(cfg.ExpertFFNDim/4), maxSlots, 1)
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

// waitDoorbellAndRunCPUMisses spins on the HOST_COHERENT GPU->CPU Doorbell (~1 us wakeup!), records adaptive accesses,
// and executes any CPU miss experts 100% OVERLAPPED with the GPU's Indirect MoE execution!
func (e *Engine) waitDoorbellAndRunCPUMisses(l int, T int, cpuMissOut []float32, prof *DecodeProfile) (hasMiss bool) {
	ms := e.mega
	ms.doorbellSeq++
	wantSeq := ms.doorbellSeq
	var tSpin time.Time
	if e.GPUProf != nil {
		tSpin = time.Now()
	}
	for atomic.LoadUint32(&ms.hRouteOut.ReadySeq) < wantSeq {
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/Doorbell", "DoorbellSpinWait", float64(time.Since(tSpin).Microseconds()))
	}

	missCnt := int(ms.hRouteOut.MissCount)
	totHits := int64(ms.hRouteOut.TotalHits)
	e.Metrics.ExpertVRAMHits.Add(totHits)
	e.Metrics.ExpertRAMMisses.Add(int64(missCnt))

	baseFlat := l * e.Cfg.ExpertCount
	if e.adapt != nil {
		nCh := T * 10
		for i := 0; i < nCh; i++ {
			e.adapt.RecordAccess(baseFlat + int(ms.hRouteOut.ChosenEID[i]))
		}
	}
	if missCnt == 0 {
		return false
	}

	var tCPU time.Time
	if prof != nil || e.GPUProf != nil {
		tCPU = time.Now()
	}
	var missBuf [MaxBatchT * 10]cpuexec.MissExpert
	misses := missBuf[:missCnt]
	e.locMu.RLock()
	for i := 0; i < missCnt; i++ {
		m := ms.hRouteOut.Misses[i]
		loc := &e.expertLocs[baseFlat+int(m.ExpertID)]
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

	e.cpuPool.RunExpertsBatch(misses, e.hX[:T*e.Cfg.D], cpuMissOut, T, e.Cfg.D, e.Cfg.ExpertFFNDim)
	copy(e.hCPUMiss[:T*e.Cfg.D], cpuMissOut)
	if prof != nil {
		prof.CPUMissMS += float64(time.Since(tCPU).Microseconds()) / 1000.0
	}
	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Decode/MoE", "CPUMiss_AVX2", float64(time.Since(tCPU).Microseconds()))
	}
	return true
}

func (e *Engine) cmdMegaQSAHC(cb *vk.CommandBuffer, slot int, T int, addCPUMiss bool) {
	ms := e.mega
	var extra uint32
	if addCPUMiss {
		extra = spirv.MegaFlagAddCPUMiss
	}
	pc := spirv.MegaLayerPushConst{
		DescAddr: ms.qsaHCDescBuf.BDA + uint64(slot)*uint64(unsafe.Sizeof(spirv.MegaQSAHCDesc{})),
		BarAddr:  ms.barBuf.BDA,
		NumWGs:   megaNumWGs,
		Flags:    extra,
	}
	e.vkCtx.CmdBindDispatch(cb, ms.pipeQSAHC[T-1], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), megaNumWGs, 1, 1)
	e.vkCtx.CmdBarrierCompute(cb)
}

func (e *Engine) cmdMegaQSAFFNPrep(cb *vk.CommandBuffer, qIdx int, T int) {
	ms := e.mega
	pc := spirv.MegaLayerPushConst{
		DescAddr: ms.qsaFFNDescBuf.BDA + uint64(qIdx)*uint64(unsafe.Sizeof(spirv.MegaQSAHCDesc{})),
		BarAddr:  ms.barBuf.BDA,
		NumWGs:   megaNumWGs,
		Flags:    0,
	}
	e.vkCtx.CmdBindDispatch(cb, ms.pipeQSAFFN[T-1], unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), megaNumWGs, 1, 1)
}
