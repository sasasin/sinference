package engine

import (
	"fmt"
	"math"
	"os"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

const (
	megaNumWGs     uint32 = 192
	routeOutStride uint64 = 3072

	syncModeFast     = 0
	syncModeIndirect = 1
	syncModeSparse   = 2
	syncModeEvent    = 3
)

func (e *Engine) currentSyncMode() int {
	switch os.Getenv("SINFERENCE_SYNC_MODE") {
	case "event":
		return syncModeEvent
	case "indirect":
		return syncModeIndirect
	case "sparse":
		return syncModeSparse
	default:
		return syncModeFast
	}
}

func (e *Engine) gttMaxExpertsForLayer(_, _ int) uint32 {
	return 0
}

func (e *Engine) gttConfigKey() string {
	return ""
}

func (e *Engine) hasAnyGTTEnabled(T int) bool {
	return e.gttMaxExpertsForLayer(0, T) > 0
}

type megaState struct {
	pipeQSAHC           [4]*hsa.Kernel
	pipeQSAFFN          [4]*hsa.Kernel
	pipeHCDownSiLU      [6]*hsa.Kernel
	pipeHCUpMix         [8]*hsa.Kernel
	pipeHCUpMixHost     [8]*hsa.Kernel
	pipeHCUpMixDyn      *hsa.Kernel
	pipeHCUpMixHostDyn  *hsa.Kernel
	pipeRouterShDot     [8]*hsa.Kernel
	pipeRouterShDotDyn  *hsa.Kernel
	pipeShGateUp        [6]*hsa.Kernel
	pipeShGateUpDyn     *hsa.Kernel
	pipeHCWriteNormDown *hsa.Kernel
	pipeConvL2          *hsa.Kernel
	pipeGDNConvRec      *hsa.Kernel
	pipeGPURoute        [8]*hsa.Kernel
	pipeGPURouteDyn     *hsa.Kernel
	pipeWaitCPUMiss     *hsa.Kernel

	barBuf        *hsa.Buffer
	gdnHCDescBuf  *hsa.Buffer
	gdnFFNDescBuf *hsa.Buffer
	qsaHCDescBuf  *hsa.Buffer
	qsaFFNDescBuf *hsa.Buffer

	expTableBuf      *hsa.Buffer
	hExpTable        []isa.ExpertTableEntry
	moeHdrBuf        *hsa.Buffer
	routeOutBuf      *hsa.Buffer
	hRouteOut        [48]*isa.MegaRouteOut
	layerDoorbellSeq [48]uint32
	layerEv          [48]*hsa.Event
	winSeqBuf        *hsa.Buffer
	hWinSeq          []uint32
	cpuDoneSeqBuf    *hsa.Buffer
	hCPUDoneSeq      []uint32
	winSeq           uint32

	qsaLayerIdx []int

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

func (e *Engine) loadMegaPipe(spec rdna4.KernelSpec, label string) (*hsa.Kernel, error) {
	p, err := e.hsaCtx.LoadSpec(spec)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	e.registerPipeline(p, label)
	return p, nil
}

func (e *Engine) loadMegaCorePipelines(ms *megaState) error {
	var err error
	if ms.pipeConvL2, err = e.loadMegaPipe(isa.GDNConvL2BatchSpec(), "Mega_GDNConvL2"); err != nil {
		return err
	}
	if ms.pipeGDNConvRec, err = e.loadMegaPipe(isa.GDNConvRecurrenceBatchSpec(), "Mega_GDNConvRec"); err != nil {
		return err
	}
	if ms.pipeHCWriteNormDown, err = e.loadMegaPipe(isa.DecodeHCWriteNormDownInjDynSpec(), "Decode_HCWriteNormDownInj_Dyn"); err != nil {
		return err
	}
	if ms.pipeShGateUpDyn, err = e.loadMegaPipe(isa.DecodeSharedGateUpSwiGLUDynSpec(), "Decode_ShGateUpSwi_Dyn"); err != nil {
		return err
	}
	if ms.pipeGPURouteDyn, err = e.loadMegaPipe(isa.GPURouterPlanSpec(0), "Mega_GPURouter_Dyn"); err != nil {
		return err
	}
	if ms.pipeWaitCPUMiss, err = e.loadMegaPipe(isa.WaitCPUMissSpec(), "Mega_WaitCPUMiss"); err != nil {
		return err
	}
	if ms.pipeHCUpMixDyn, err = e.loadMegaPipe(isa.DecodeHCUpMixWMMADynSpec(false), "Decode_HCUpMixWMMA_Dyn"); err != nil {
		return err
	}
	if ms.pipeHCUpMixHostDyn, err = e.loadMegaPipe(isa.DecodeHCUpMixWMMADynSpec(true), "Decode_HCUpMixWMMAHost_Dyn"); err != nil {
		return err
	}
	ms.pipeRouterShDotDyn, err = e.loadMegaPipe(isa.DecodeRouterShDotDynSpec(), "Decode_RouterShDot_Dyn")
	return err
}

func (e *Engine) loadMegaBatchPipelinesForT(ms *megaState, bt int) error {
	var err error
	if bt <= 6 {
		if ms.pipeHCDownSiLU[bt-1], err = e.loadMegaPipe(isa.DecodeHCDownSiLUSpec(bt), fmt.Sprintf("Decode_HCDownSiLU_T%d", bt)); err != nil {
			return err
		}
		if ms.pipeShGateUp[bt-1], err = e.loadMegaPipe(isa.DecodeSharedGateUpSwiGLUSpec(bt), fmt.Sprintf("Decode_ShGateUpSwi_T%d", bt)); err != nil {
			return err
		}
	}
	if ms.pipeHCUpMix[bt-1], err = e.loadMegaPipe(isa.DecodeHCUpMixSpec(bt, false), fmt.Sprintf("Decode_HCUpMix_T%d", bt)); err != nil {
		return err
	}
	if ms.pipeHCUpMixHost[bt-1], err = e.loadMegaPipe(isa.DecodeHCUpMixSpec(bt, true), fmt.Sprintf("Decode_HCUpMixHost_T%d", bt)); err != nil {
		return err
	}
	if ms.pipeRouterShDot[bt-1], err = e.loadMegaPipe(isa.DecodeRouterShDotSpec(bt), fmt.Sprintf("Decode_RouterShDot_T%d", bt)); err != nil {
		return err
	}
	if ms.pipeGPURoute[bt-1], err = e.loadMegaPipe(isa.GPURouterPlanSpec(bt), fmt.Sprintf("Mega_GPURouter_T%d", bt)); err != nil {
		return err
	}
	if bt <= 4 {
		if ms.pipeQSAHC[bt-1], err = e.loadMegaPipe(isa.MegaQSAHCSpec(bt, false), fmt.Sprintf("Mega_HCRead_T%d", bt)); err != nil {
			return err
		}
		if ms.pipeQSAFFN[bt-1], err = e.loadMegaPipe(isa.MegaQSAHCSpec(bt, true), fmt.Sprintf("Mega_FFNPrep_T%d", bt)); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) allocMegaDoorbellBufs(ms *megaState, uploader *StagingUploader) error {
	var err error
	if ms.barBuf, err = uploader.UploadNewBuffer(make([]byte, 64)); err != nil {
		return fmt.Errorf("alloc mega barrier buf: %w", err)
	}
	if ms.moeHdrBuf, err = e.hsaCtx.AllocVRAM(80); err != nil {
		if ms.moeHdrBuf, err = e.hsaCtx.AllocVRAM(80); err != nil {
			return fmt.Errorf("alloc mega MoE header buf: %w", err)
		}
	}
	if err = uploader.Upload(ms.moeHdrBuf, 0, make([]byte, 80)); err != nil {
		return fmt.Errorf("init mega MoE header buf: %w", err)
	}
	totalExps := e.Cfg.BlockCount * e.Cfg.ExpertCount
	expBytes := uint64(totalExps) * uint64(unsafe.Sizeof(isa.ExpertTableEntry{}))
	if ms.expTableBuf, err = e.hsaCtx.AllocHostFine(expBytes); err != nil {
		return fmt.Errorf("alloc expert table: %w", err)
	}
	ms.hExpTable = unsafe.Slice((*isa.ExpertTableEntry)(ms.expTableBuf.Ptr), totalExps)
	outBytes := uint64(e.Cfg.BlockCount) * routeOutStride
	if ms.routeOutBuf, err = e.hsaCtx.AllocHostFine(outBytes); err != nil {
		return fmt.Errorf("alloc routeOut doorbell: %w", err)
	}
	outPtr := ms.routeOutBuf.Ptr
	for l := 0; l < e.Cfg.BlockCount && l < 48; l++ {
		ms.hRouteOut[l] = (*isa.MegaRouteOut)(unsafe.Add(outPtr, uintptr(l)*uintptr(routeOutStride)))
		*ms.hRouteOut[l] = isa.MegaRouteOut{}
		if ms.layerEv[l], err = e.hsaCtx.NewEvent(); err != nil {
			return fmt.Errorf("create layer event %d: %w", l, err)
		}
	}
	winSeqBytes := uint64(2+e.Cfg.BlockCount) * 64
	if ms.winSeqBuf, err = e.hsaCtx.AllocHostFine(winSeqBytes); err != nil {
		return fmt.Errorf("alloc winSeqBuf: %w", err)
	}
	clear(unsafe.Slice((*byte)(ms.winSeqBuf.Ptr), int(winSeqBytes)))
	ms.hWinSeq = unsafe.Slice((*uint32)(ms.winSeqBuf.Ptr), int(winSeqBytes/4))
	doneBytes := uint64(e.Cfg.BlockCount) * 128
	if ms.cpuDoneSeqBuf, err = e.hsaCtx.AllocHostFine(doneBytes); err != nil {
		return fmt.Errorf("alloc cpuDoneSeqBuf: %w", err)
	}
	clear(unsafe.Slice((*byte)(ms.cpuDoneSeqBuf.Ptr), doneBytes))
	ms.hCPUDoneSeq = unsafe.Slice((*uint32)(ms.cpuDoneSeqBuf.Ptr), e.Cfg.BlockCount*32)
	return nil
}

func (e *Engine) buildMegaLayerDescs(l int) (isa.MegaQSAHCDesc, isa.MegaQSAHCDesc) {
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
		xHostOrRHost = e.scRHost.Addr
	case e.Cfg.PLELayer:
		hcFlags &^= isa.MegaFlagHasPrev
	}
	hcDesc := isa.MegaQSAHCDesc{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, LoAddr: e.scLo.Addr, XAddr: e.scX.Addr,
		XHostAddr: xHostOrRHost, PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		CPUMissAddr: e.scCPUMiss.Addr, ESPFlagAddr: e.scESPFlag.Addr, ESPDirAddr: espAddr,
		HCNorm: gl.hcAttnNorm, HCDown: gl.hcAttnDown.bda, HCUp: gl.hcAttnUp.bda, HCInj: gl.hcAttnInject.bda,
		ESPScaleBits: math.Float32bits(espSc), LayerFlags: hcFlags,
	}
	ffnDesc := isa.MegaQSAHCDesc{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, LoAddr: e.scLo.Addr, XAddr: e.scX.Addr,
		XHostAddr: e.scXHost.Addr, PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		CPUMissAddr: e.scCPUMiss.Addr, ESPFlagAddr: e.scESPFlag.Addr,
		HCNorm: gl.hcFFNNorm, HCDown: gl.hcFFNDown.bda, HCUp: gl.hcFFNUp.bda, HCInj: gl.hcFFNInject.bda,
		RouterAddr: e.scRouter.Addr, ShGateDotAddr: e.scShGateDot.Addr, ShHidAddr: e.scShHid.Addr,
		FFNGateInp: gl.ffnGateInp.bda, FFNGateInpShexp: gl.ffnGateInpShexpGPU.bda,
		FFNGateShexp: gl.ffnGateShexp.bda, FFNUpShexp: gl.ffnUpShexp.bda,
		LayerFlags: isa.MegaFlagHasPrev | isa.MegaFlagWithInj | isa.MegaFlagWriteHostX,
	}
	return hcDesc, ffnDesc
}

func (e *Engine) uploadMegaDescTables(ms *megaState, uploader *StagingUploader) error {
	gdnHC := make([]isa.MegaQSAHCDesc, 36)
	gdnFFN := make([]isa.MegaQSAHCDesc, 36)
	qsaHC := make([]isa.MegaQSAHCDesc, 13)
	qsaFFN := make([]isa.MegaQSAHCDesc, 12)
	for l := 0; l < e.Cfg.BlockCount; l++ {
		hcDesc, ffnDesc := e.buildMegaLayerDescs(l)
		if e.layers[l].isQSA {
			qi := ms.qsaLayerIdx[l]
			qsaHC[qi], qsaFFN[qi] = hcDesc, ffnDesc
		} else {
			gi := e.gdnLayerIdx[l]
			gdnHC[gi], gdnFFN[gi] = hcDesc, ffnDesc
		}
	}
	var outESPAddr uint64
	var outESPSc float32
	if lastL := e.Cfg.BlockCount - 1; e.espLoaded && lastL >= 0 && e.espDirs[lastL] != 0 {
		outESPAddr, outESPSc = e.espDirs[lastL], e.espScales[lastL]
	}
	qsaHC[12] = isa.MegaQSAHCDesc{
		RAddr: e.scR.Addr, XNAddr: e.scXN.Addr, LoAddr: e.scLo.Addr, XAddr: e.scX.Addr,
		XHostAddr: e.scXHost.Addr, PrevOutAddr: e.scPrevOut.Addr, PrevInjAddr: e.scPrevInj.Addr,
		CPUMissAddr: e.scCPUMiss.Addr, ESPFlagAddr: e.scESPFlag.Addr, ESPDirAddr: outESPAddr,
		HCNorm: e.outputHCNorm, HCDown: e.outputHCDown.bda, HCUp: e.outputHCUp.bda,
		ESPScaleBits: math.Float32bits(outESPSc), LayerFlags: isa.MegaFlagHasPrev,
	}
	descSz := int(unsafe.Sizeof(isa.MegaQSAHCDesc{}))
	upload := func(s []isa.MegaQSAHCDesc) (*hsa.Buffer, error) {
		return uploader.UploadNewBuffer(unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*descSz))
	}
	var err error
	if ms.gdnHCDescBuf, err = upload(gdnHC); err != nil {
		return err
	}
	if ms.gdnFFNDescBuf, err = upload(gdnFFN); err != nil {
		return err
	}
	if ms.qsaHCDescBuf, err = upload(qsaHC); err != nil {
		return err
	}
	ms.qsaFFNDescBuf, err = upload(qsaFFN)
	return err
}

func (e *Engine) initMegakernel(sess *SessionState, uploader *StagingUploader) error {
	ms := &megaState{qsaLayerIdx: make([]int, e.Cfg.BlockCount)}
	qIdx := 0
	for l := 0; l < e.Cfg.BlockCount; l++ {
		if e.layers[l].isQSA {
			ms.qsaLayerIdx[l] = qIdx
			qIdx++
		} else {
			ms.qsaLayerIdx[l] = -1
		}
	}
	fail := func(err error) error {
		e.mega = ms
		e.closeMegakernel()
		return err
	}
	if err := e.loadMegaCorePipelines(ms); err != nil {
		return fail(err)
	}
	for bt := 1; bt <= 8; bt++ {
		if err := e.loadMegaBatchPipelinesForT(ms, bt); err != nil {
			return fail(err)
		}
	}
	if err := e.allocMegaDoorbellBufs(ms, uploader); err != nil {
		return fail(err)
	}
	if err := e.uploadMegaDescTables(ms, uploader); err != nil {
		return fail(err)
	}
	e.mega = ms
	e.syncAllExpertTable()
	for bt := 1; bt <= 5; bt++ {
		if err := e.recordPreRecGDNForT(sess, bt); err != nil {
			e.closeMegakernel()
			return err
		}
	}
	return nil
}

func destroyKernel(p *hsa.Kernel) {
	if p != nil {
		p.Destroy()
	}
}

func (e *Engine) closeMegakernel() {
	ms := e.mega
	if ms == nil || e.hsaCtx == nil {
		return
	}
	for _, p := range []*hsa.Kernel{
		ms.pipeConvL2, ms.pipeGPURouteDyn, ms.pipeWaitCPUMiss,
		ms.pipeHCUpMixDyn, ms.pipeHCUpMixHostDyn, ms.pipeRouterShDotDyn,
		ms.pipeGDNConvRec, ms.pipeHCWriteNormDown, ms.pipeShGateUpDyn,
	} {
		destroyKernel(p)
	}
	for bt := range 8 {
		destroyKernel(ms.pipeHCUpMix[bt])
		destroyKernel(ms.pipeHCUpMixHost[bt])
		destroyKernel(ms.pipeRouterShDot[bt])
		destroyKernel(ms.pipeGPURoute[bt])
	}
	for bt := range 6 {
		destroyKernel(ms.pipeHCDownSiLU[bt])
		destroyKernel(ms.pipeShGateUp[bt])
	}
	for bt := range 4 {
		destroyKernel(ms.pipeQSAHC[bt])
		destroyKernel(ms.pipeQSAFFN[bt])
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

// syncExpertTableEntry updates a single 32-byte slot in the GPU expert BDA mirror.
func (e *Engine) syncExpertTableEntry(flat int) {
	if e.mega == nil || flat < 0 || flat >= len(e.mega.hExpTable) {
		return
	}
	loc := &e.expertLocs[flat]
	switch {
	case loc.Tier == TierVRAM && loc.BDAGate != 0:
		e.mega.hExpTable[flat] = isa.ExpertTableEntry{BDAGate: loc.BDAGate, BDAUp: loc.BDAUp, BDADown: loc.BDADown}
	case loc.Tier == TierRAM && loc.GTTBDAGate != 0:
		e.mega.hExpTable[flat] = isa.ExpertTableEntry{BDAGate: loc.GTTBDAGate | 1, BDAUp: loc.GTTBDAUp, BDADown: loc.GTTBDADown}
	default:
		e.mega.hExpTable[flat] = isa.ExpertTableEntry{}
	}
}

// syncAllExpertTable refreshes the entire 768 KB GPU expert BDA table.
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
