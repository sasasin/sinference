package engine

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
)

func (e *Engine) ensureKVIndexMaps(needPages int) error {
	if needPages <= len(e.hKVSlotMap) && e.kvSlotMapBuf != nil && e.kvLogMapBuf != nil {
		return nil
	}
	if e.kvSlotMapBuf != nil {
		e.kvSlotMapBuf.Free()
		e.kvSlotMapBuf = nil
	}
	if e.kvLogMapBuf != nil {
		e.kvLogMapBuf.Free()
		e.kvLogMapBuf = nil
	}
	capP := 1024
	for capP < needPages {
		capP *= 2
	}
	sz := align64(uint64(capP) * 4)
	sb, err := e.hsaCtx.AllocHostFine(sz)
	if err != nil {
		return err
	}
	ps := sb.Ptr
	lb, err := e.hsaCtx.AllocHostFine(sz)
	if err != nil {
		sb.Free()
		return err
	}
	pl := lb.Ptr
	e.kvSlotMapBuf = sb
	e.kvLogMapBuf = lb
	e.hKVSlotMap = unsafe.Slice((*uint32)(ps), capP)
	e.hKVLogMap = unsafe.Slice((*uint32)(pl), capP)
	return nil
}

// initKVStreamingResources initializes Queue 2 async transfer pool/CB/semaphore, YaRN invFreq buffer, and KV transfer pipelines.
func (e *Engine) initKVStreamingResources() error {
	e.ropeInvFreq, e.ropeMScale = ComputeYaRNInvFreq(e.Cfg.RoPEDim, e.Cfg.RoPEFreqBase, e.Cfg.ContextLength, e.maxCtx)
	var err error
	e.ropeInvFreqBuf, err = allocReBAR(e.hsaCtx, align64(32*4))
	if err != nil {
		e.ropeInvFreqBuf, err = e.hsaCtx.AllocHostFine(align64(32 * 4))
		if err != nil {
			return err
		}
	}
	pFreq := e.ropeInvFreqBuf.Ptr
	copy(unsafe.Slice((*float32)(pFreq), 32), e.ropeInvFreq[:])

	if e.pipeKVScatter, err = e.hsaCtx.LoadSpec(isa.KVPageScatterSpec()); err != nil {
		return fmt.Errorf("KVPageScatter: %w", err)
	}
	e.registerPipeline(e.pipeKVScatter, "KVPageScatter")
	if e.pipeKVGather, err = e.hsaCtx.LoadSpec(isa.KVPageGatherSpec()); err != nil {
		return fmt.Errorf("KVPageGather: %w", err)
	}
	e.registerPipeline(e.pipeKVGather, "KVPageGather")
	if e.pipeKVCompactEvicted, err = e.hsaCtx.LoadSpec(isa.KVCompactEvictedPagesSpec()); err != nil {
		return fmt.Errorf("KVCompactEvictedPages: %w", err)
	}
	e.registerPipeline(e.pipeKVCompactEvicted, "KVCompactEvictedPages")
	maxPages := max((e.maxCtx+3)/4, 1024)
	usedWords := (maxPages + 31) / 32
	if e.kvSelUsedBits, err = e.hsaCtx.AllocVRAM(align64(uint64(usedWords) * 4)); err != nil {
		return fmt.Errorf("kvSelUsedBits: %w", err)
	}
	if e.kvSelLogPages, err = e.hsaCtx.AllocVRAM(align64(uint64(maxPages) * 4)); err != nil {
		return fmt.Errorf("kvSelLogPages: %w", err)
	}
	if e.kvSelIndirect, err = e.hsaCtx.AllocVRAM(64); err != nil {
		return fmt.Errorf("kvSelIndirect: %w", err)
	}
	if e.kvSelUsedBits2, err = e.hsaCtx.AllocVRAM(align64(uint64(usedWords) * 4)); err != nil {
		return fmt.Errorf("kvSelUsedBits2: %w", err)
	}
	if e.kvSelLogPages2, err = e.hsaCtx.AllocVRAM(align64(uint64(maxPages) * 4)); err != nil {
		return fmt.Errorf("kvSelLogPages2: %w", err)
	}
	if e.kvSelIndirect2, err = e.hsaCtx.AllocVRAM(64); err != nil {
		return fmt.Errorf("kvSelIndirect2: %w", err)
	}
	if e.kvSelPageToStage, err = e.hsaCtx.AllocVRAM(align64(uint64(maxPages) * 4)); err != nil {
		return fmt.Errorf("kvSelPageToStage: %w", err)
	}
	e.kvPfStageDesc, err = allocReBAR(e.hsaCtx, 128)
	if err != nil {
		e.kvPfStageDesc, err = e.hsaCtx.AllocHostFine(128)
		if err != nil {
			return fmt.Errorf("kvPfStageDesc: %w", err)
		}
	}
	pDesc := e.kvPfStageDesc.Ptr
	e.hKVPfStageDesc = unsafe.Slice((*uint64)(pDesc), 16)
	if e.pipeQSANormQuant, err = e.hsaCtx.LoadSpec(isa.QSANormRoPEKVQuantSpec()); err != nil {
		return fmt.Errorf("QSANormRoPEKVQuant: %w", err)
	}
	e.registerPipeline(e.pipeQSANormQuant, "QSANormRoPEKVQuant")
	if e.pipeQSAAttnQuant, err = e.hsaCtx.LoadSpec(isa.QSAAttentionQuantSpec()); err != nil {
		return fmt.Errorf("QSAAttentionQuant: %w", err)
	}
	e.registerPipeline(e.pipeQSAAttnQuant, "QSAAttentionQuant")

	e.kvQueue = 0
	if e.hsaCtx.Info.MaxQueues >= 3 {
		e.kvQueue = 2
	}
	e.kvPool = e.hsaCtx.NewCmdPool()
	if e.kvCB, err = e.kvPool.Alloc(); err != nil {
		return err
	}
	e.kvSem = e.hsaCtx.NewTimeline()
	if err := e.ensureKVIndexMaps(1024); err != nil {
		return err
	}
	for qi := range 12 {
		b, err := e.hsaCtx.AllocHostFine(64)
		if err != nil {
			return err
		}
		p := b.Ptr
		e.kvDecSlotBuf[qi] = b
		e.hKVDecSlot[qi] = unsafe.Slice((*uint32)(p), 16)
	}
	e.kvPrefetchLayer = -1
	e.kvPfStageLayer = -1
	return e.initSealKVResources()
}

func (e *Engine) freeKVPrefillStage() uint64 {
	var freed uint64
	if e.hsaCtx != nil {
		for _, b := range []*hsa.Buffer{e.kvPfStageK, e.kvPfStageV, e.kvPfStageKSc, e.kvPfStageVSc} {
			if b != nil {
				freed += b.Size
				b.Free()
			}
		}
	}
	e.kvPfStageK, e.kvPfStageV, e.kvPfStageKSc, e.kvPfStageVSc = nil, nil, nil, nil
	e.kvPfStageCapP = 0
	e.kvPfStageActiveCapP = 0
	e.kvPfStageKBDA, e.kvPfStageVBDA, e.kvPfStageKScBDA, e.kvPfStageVScBDA = 0, 0, 0, 0
	e.kvPfStageReadyP = 0
	e.kvPfStageLayer = -1
	return freed
}

// bindKVPrefillStage binds compact GDDR6 KV staging for QSA layer l.
func (e *Engine) bindKVPrefillStage(ws *prefill.Workspace, T, pStart int, selInBuf6K bool) bool {
	if pStart <= 0 {
		return false
	}
	lay := e.kvQuant.pageLayout()
	if e.kvQuant.IsSealKV() {
		lay = KVQuantINT8.pageLayout()
	}
	if e.tryBindKVPrefillStageBuf10K(ws, T, pStart, selInBuf6K, lay) {
		return true
	}
	if e.kvQuant.IsSealKV() {
		return false
	}
	if !e.ensureKVPrefillStage(pStart) {
		return false
	}
	e.kvPfStageKBDA = e.kvPfStageK.Addr
	e.kvPfStageVBDA = e.kvPfStageV.Addr
	e.kvPfStageKScBDA = e.kvPfStageKSc.Addr
	e.kvPfStageVScBDA = e.kvPfStageVSc.Addr
	e.kvPfStageActiveCapP = e.kvPfStageCapP
	return true
}

func (e *Engine) tryBindKVPrefillStageBuf10K(ws *prefill.Workspace, T, pStart int, selInBuf6K bool, lay kvPageLayout) bool {
	if (e.kvQuant != KVQuantINT8 && !e.kvQuant.IsSealKV()) || ws == nil || ws.Buf10K == nil || e.kvSelPageToStage == nil || e.kvPfStageDesc == nil {
		return false
	}
	pageBytes := lay.kBytes + lay.vBytes + lay.kScBytes + lay.vScBytes
	stageOff := uint64(0)
	if !selInBuf6K {
		stageOff = align64(uint64(T)*prefill.QSASelStride*4) + align64(uint64(T)*4)
	}
	if ws.Buf10K.Size <= stageOff+256 {
		return false
	}
	capP := int((ws.Buf10K.Size - stageOff - 256) / pageBytes)
	minCap := 16384
	if e.kvQuant.IsSealKV() {
		minCap = 4096
	}
	if capP < minCap && capP < pStart {
		return false
	}
	capP = min(capP, pStart)
	kBDA := ws.Buf10K.Addr + stageOff
	vBDA := kBDA + align64(uint64(capP)*lay.kBytes)
	kScBDA := vBDA + align64(uint64(capP)*lay.vBytes)
	vScBDA := kScBDA + align64(uint64(capP)*lay.kScBytes)
	e.kvPfStageKBDA = kBDA
	e.kvPfStageVBDA = vBDA
	e.kvPfStageKScBDA = kScBDA
	e.kvPfStageVScBDA = vScBDA
	e.kvPfStageActiveCapP = capP
	return true
}

func (e *Engine) chooseKVPrefillStageCap(needPages int, pageBytes uint64) (int, bool, bool) {
	maxStagePages := 147456
	if e.kvQuant != KVQuantINT8 {
		maxStagePages = 262144
	}
	wantPages := min(needPages, maxStagePages)
	if wantPages <= e.kvPfStageCapP && e.kvPfStageK != nil {
		return 0, true, true
	}
	capP := 16384
	if wantPages <= 65536 {
		for capP < wantPages {
			capP *= 2
		}
	} else {
		capP = ((wantPages + 16383) / 16384) * 16384
	}
	if capP > maxStagePages {
		capP = maxStagePages
	}
	oldBytes := uint64(e.kvPfStageCapP) * pageBytes
	_, freeVRAM := e.QueryVRAMFreeBytes()
	if _, _, sysFree, hasSys := ReadSysfsVRAM(); hasSys && sysFree > freeVRAM {
		freeVRAM = sysFree
	}
	const minHeadroom = uint64(128 << 20)
	if e.kvQuant != KVQuantINT8 {
		if freeVRAM+oldBytes < uint64(capP)*pageBytes+minHeadroom {
			return 0, false, false
		}
		return capP, false, true
	}
	for capP > 16384 && freeVRAM+oldBytes < uint64(capP)*pageBytes+minHeadroom {
		capP -= 16384
	}
	if capP < 16384 || freeVRAM+oldBytes < uint64(capP)*pageBytes+minHeadroom {
		return 0, e.kvPfStageK != nil && e.kvPfStageCapP >= 16384, false
	}
	if capP <= e.kvPfStageCapP && e.kvPfStageK != nil {
		return 0, true, true
	}
	return capP, false, true
}

func (e *Engine) allocKVPrefillStageBuffers(capP int, lay kvPageLayout) bool {
	var err error
	if e.kvPfStageK, err = e.hsaCtx.AllocVRAM(align64(uint64(capP) * lay.kBytes)); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	if e.kvPfStageV, err = e.hsaCtx.AllocVRAM(align64(uint64(capP) * lay.vBytes)); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	if e.kvPfStageKSc, err = e.hsaCtx.AllocVRAM(align64(uint64(capP) * lay.kScBytes)); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	if e.kvPfStageVSc, err = e.hsaCtx.AllocVRAM(align64(uint64(capP) * lay.vScBytes)); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	e.kvPfStageCapP = capP
	return true
}

// ensureKVPrefillStage ensures the single shared DEVICE_LOCAL GDDR6 compact prefix staging buffer holds up to
// min(needPages, maxStagePages) slots.
func (e *Engine) ensureKVPrefillStage(needPages int) bool {
	if needPages <= 0 {
		return false
	}
	lay := e.kvQuant.pageLayout()
	pageBytes := lay.kBytes + lay.vBytes + lay.kScBytes + lay.vScBytes
	capP, reuseOK, ok := e.chooseKVPrefillStageCap(needPages, pageBytes)
	if !ok || reuseOK {
		return reuseOK
	}
	_ = e.waitKVPrefetch()
	e.freeKVPrefillStage()
	return e.allocKVPrefillStageBuffers(capP, lay)
}

func (e *Engine) closeKVStreamingResources() {
	_ = e.waitKVPrefetch()
	e.closeSealKVResources()
	e.freeKVPrefillStage()
	if e.kvSlotMapBuf != nil {
		e.kvSlotMapBuf.Free()
		e.kvSlotMapBuf = nil
	}
	if e.kvLogMapBuf != nil {
		e.kvLogMapBuf.Free()
		e.kvLogMapBuf = nil
	}
	for qi := range 12 {
		if e.kvDecSlotBuf[qi] != nil {
			e.kvDecSlotBuf[qi].Free()
			e.kvDecSlotBuf[qi] = nil
		}
	}
	if e.ropeInvFreqBuf != nil {
		e.ropeInvFreqBuf.Free()
		e.ropeInvFreqBuf = nil
	}
	if e.pipeKVScatter != nil {
		e.pipeKVScatter.Destroy()
		e.pipeKVScatter = nil
	}
	if e.pipeKVGather != nil {
		e.pipeKVGather.Destroy()
		e.pipeKVGather = nil
	}
	if e.pipeKVCompactEvicted != nil {
		e.pipeKVCompactEvicted.Destroy()
		e.pipeKVCompactEvicted = nil
	}
	for _, b := range []*hsa.Buffer{e.kvSelUsedBits, e.kvSelLogPages, e.kvSelIndirect, e.kvSelUsedBits2, e.kvSelLogPages2, e.kvSelIndirect2, e.kvSelPageToStage, e.kvPfStageDesc} {
		if b != nil {
			b.Free()
		}
	}
	e.kvSelUsedBits, e.kvSelLogPages, e.kvSelIndirect = nil, nil, nil
	e.kvSelUsedBits2, e.kvSelLogPages2, e.kvSelIndirect2 = nil, nil, nil
	e.kvSelPageToStage, e.kvPfStageDesc, e.hKVPfStageDesc = nil, nil, nil
	if e.pipeQSANormQuant != nil {
		e.pipeQSANormQuant.Destroy()
		e.pipeQSANormQuant = nil
	}
	if e.pipeQSAAttnQuant != nil {
		e.pipeQSAAttnQuant.Destroy()
		e.pipeQSAAttnQuant = nil
	}
	if e.kvSem != nil {
		e.kvSem.Destroy()
		e.kvSem = nil
	}
	if e.kvPool != nil {
		e.kvPool.Destroy()
		e.kvPool = nil
	}
}

func (e *Engine) waitKVPrefetch() error {
	if e.kvPrefetchSig == 0 {
		return nil
	}
	sig := e.kvPrefetchSig
	e.kvPrefetchSig = 0
	e.kvPrefetchLayer = -1
	return e.hsaCtx.WaitTimeline(e.kvSem, sig, math.MaxUint64)
}

func (e *Engine) kvDirectTransferPC(st *SessionState, l int, slotMapBDA, logMapBDA uint64, stageBasePage, count int) isa.KVPageTransferPushConst {
	ks := st.kvLayers[l]
	lay := e.kvQuant.pageLayout()
	return isa.KVPageTransferPushConst{
		StageKAddr: ks.sysDirBuf.Addr,
		CacheKAddr: st.qsaKCache[l].Addr, CacheVAddr: st.qsaVCache[l].Addr, CacheKScAddr: st.qsaKScale[l].Addr, CacheVScAddr: st.qsaVScale[l].Addr,
		SlotMapAddr:    slotMapBDA,
		Count:          uint32(count),
		KU32PerPage:    uint32(lay.kBytes / 4),
		VU32PerPage:    uint32(lay.vBytes / 4),
		KScU32PerPage:  uint32(lay.kScBytes / 4),
		VScU32PerPage:  uint32(lay.vScBytes / 4),
		StageBasePage:  uint32(stageBasePage),
		LogPageMapAddr: logMapBDA,
		Flags:          isa.KVTransferFlagSegmented,
	}
}

// stageMissPagesToVRAM scatters (logPages[i] -> vSlots[i]) directly from SysRAM GTT -> VRAM in ONE zero-copy GPU dispatch!
func (e *Engine) stageMissPagesToVRAM(st *SessionState, l int, logPages []int32, vSlots []uint32, asyncOnQ2 bool) error {
	cnt := len(logPages)
	if cnt == 0 {
		return nil
	}
	if err := e.waitKVPrefetch(); err != nil {
		return err
	}
	if err := e.ensureKVIndexMaps(cnt); err != nil {
		return err
	}
	for i, lp := range logPages {
		e.hKVLogMap[i] = uint32(lp)
		e.hKVSlotMap[i] = vSlots[i]
	}
	pc := e.kvDirectTransferPC(st, l, e.kvSlotMapBuf.Addr, e.kvLogMapBuf.Addr, 0, cnt)
	e.hsaCtx.BeginCmd(e.kvCB)
	_ = e.hsaCtx.RecordDispatch(e.kvCB, e.pipeKVScatter, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), hsa.D3(uint32(cnt), 1, 1))
	if err := e.hsaCtx.EndCmd(e.kvCB); err != nil {
		return err
	}
	e.kvSemSeq++
	sig := e.kvSemSeq
	if err := e.hsaCtx.SubmitTimeline(e.kvQueue, e.kvCB, nil, 0, e.kvSem, sig); err != nil {
		return err
	}
	if asyncOnQ2 {
		e.kvPrefetchSig = sig
		e.kvPrefetchLayer = l
		return nil
	}
	return e.hsaCtx.WaitTimeline(e.kvSem, sig, math.MaxUint64)
}

type kvScatterCompactedLinearArgs struct {
	st          *SessionState
	layer       int
	pStart      int
	dstK        uint64
	dstV        uint64
	dstKSc      uint64
	dstVSc      uint64
	logPagesBuf *hsa.Buffer
	indBuf      *hsa.Buffer
	maxWGs      uint32
	recordProf  bool
}

// cmdScatterCompactedKVPassLinear scatters compacted evicted pages directly to linear slots [0..U-1] in target stage.
func (e *Engine) cmdScatterCompactedKVPassLinear(cb *hsa.PM4Recorder, a kvScatterCompactedLinearArgs) {
	ks := a.st.kvLayers[a.layer]
	lay := ks.layout
	if a.recordProf && e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_KVStage", a.layer)
	}
	flags := isa.KVTransferFlagSegmented | isa.KVTransferFlagLinearSlot
	stageVAddr := uint64(0)
	if a.maxWGs > 0 {
		flags |= isa.KVTransferFlagIndirectCount
		stageVAddr = a.indBuf.Addr
	}
	pcSc := isa.KVPageTransferPushConst{
		StageKAddr:     ks.sysDirBuf.Addr,
		StageVAddr:     stageVAddr,
		CacheKAddr:     a.dstK,
		CacheVAddr:     a.dstV,
		CacheKScAddr:   a.dstKSc,
		CacheVScAddr:   a.dstVSc,
		SlotMapAddr:    a.logPagesBuf.Addr,
		Count:          uint32(a.pStart),
		KU32PerPage:    uint32(lay.kBytes / 4),
		VU32PerPage:    uint32(lay.vBytes / 4),
		KScU32PerPage:  uint32(lay.kScBytes / 4),
		VScU32PerPage:  uint32(lay.vScBytes / 4),
		LogPageMapAddr: a.logPagesBuf.Addr,
		Flags:          flags,
	}
	_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeKVScatter, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.IndirectTarget{Buf: a.indBuf, Off: 0}, hsa.D3(uint32(a.pStart), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

type kvScatterCompactedArgs struct {
	st          *SessionState
	layer       int
	pStart      int
	logPagesBuf *hsa.Buffer
	indBuf      *hsa.Buffer
	maxWGs      uint32
	recordProf  bool
}

// cmdScatterCompactedKVPass scatters the compacted evicted pages prepared by cmdCompactEvictedKVPass.
func (e *Engine) cmdScatterCompactedKVPass(cb *hsa.PM4Recorder, a kvScatterCompactedArgs) {
	ks := a.st.kvLayers[a.layer]
	lay := ks.layout
	if a.recordProf && e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_KVStage", a.layer)
	}
	flags := isa.KVTransferFlagSegmented
	stageVAddr := uint64(0)
	if a.maxWGs > 0 {
		flags |= isa.KVTransferFlagIndirectCount
		stageVAddr = a.indBuf.Addr
	}
	slotMapBDA := a.logPagesBuf.Addr
	if e.kvQuant == KVQuantINT8 && e.kvSelPageToStage != nil {
		slotMapBDA = e.kvSelPageToStage.Addr
		flags |= isa.KVTransferFlagStageSlotByLogPage
	}
	pcSc := isa.KVPageTransferPushConst{
		StageKAddr:     ks.sysDirBuf.Addr,
		StageVAddr:     stageVAddr,
		CacheKAddr:     e.kvPfStageKBDA,
		CacheVAddr:     e.kvPfStageVBDA,
		CacheKScAddr:   e.kvPfStageKScBDA,
		CacheVScAddr:   e.kvPfStageVScBDA,
		SlotMapAddr:    slotMapBDA,
		Count:          uint32(a.pStart),
		KU32PerPage:    uint32(lay.kBytes / 4),
		VU32PerPage:    uint32(lay.vBytes / 4),
		KScU32PerPage:  uint32(lay.kScBytes / 4),
		VScU32PerPage:  uint32(lay.vScBytes / 4),
		LogPageMapAddr: a.logPagesBuf.Addr,
		Flags:          flags,
	}
	_ = e.hsaCtx.RecordDispatchIndirect(cb, e.pipeKVScatter, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), hsa.IndirectTarget{Buf: a.indBuf, Off: 0}, hsa.D3(uint32(a.pStart), 1, 1))
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) cmdSelectiveStageEvictedKV(cb *hsa.PM4Recorder, st *SessionState, l, pStart int) {
	e.cmdSelectiveStageEvictedKVRef(cb, st, l, pStart, 0, 0)
}

func (e *Engine) cmdSelectiveStageEvictedKVRef(cb *hsa.PM4Recorder, st *SessionState, l, pStart int, minRefs uint32, refCntBDA uint64) {
	ks := st.kvLayers[l]
	if e.GPUProf != nil {
		e.GPUProf.SetScope("Prefill/QSA_KVStage", l)
	}
	var p2StageBDA uint64
	var stageCap uint32
	if e.kvQuant == KVQuantINT8 && e.kvSelPageToStage != nil {
		p2StageBDA = e.kvSelPageToStage.Addr
		stageCap = uint32(e.kvPfStageActiveCapP)
	}
	nWords := (pStart + 31) / 32
	numWGs := max(uint32((nWords+255)/256), 1)
	if numWGs > 32 {
		numWGs = 32
	}
	pcCmp := isa.KVCompactEvictedPushConst{
		UsedBitsAddr:    e.kvSelUsedBits.Addr,
		PageToSlotAddr:  ks.pageToSlotBuf.Addr,
		OutLogPages:     e.kvSelLogPages.Addr,
		IndirectCmd:     e.kvSelIndirect.Addr,
		PStart:          uint32(pStart),
		MaxWGs:          0,
		SkipBitsAddr:    0,
		PageToStageAddr: p2StageBDA,
		BaseSlotPtr:     0,
		StageCapP:       stageCap,
		MinRefs:         minRefs,
		RefCntAddr:      refCntBDA,
		NumWGs:          numWGs,
	}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeKVCompactEvicted, unsafe.Pointer(&pcCmp), uint64(uint32(unsafe.Sizeof(pcCmp))), hsa.D3(numWGs, 1, 1))
	e.hsaCtx.RecordBarrierIndirect(cb)
	if e.kvQuant == KVQuantINT8 && e.kvSelPageToStage != nil {
		e.cmdScatterCompactedKVPassLinear(cb, kvScatterCompactedLinearArgs{st: st, layer: l, pStart: pStart, dstK: e.kvPfStageKBDA, dstV: e.kvPfStageVBDA, dstKSc: e.kvPfStageKScBDA, dstVSc: e.kvPfStageVScBDA, logPagesBuf: e.kvSelLogPages, indBuf: e.kvSelIndirect, recordProf: true})
	} else {
		e.cmdScatterCompactedKVPass(cb, kvScatterCompactedArgs{st: st, layer: l, pStart: pStart, logPagesBuf: e.kvSelLogPages, indBuf: e.kvSelIndirect, recordProf: true})
	}
	e.kvPfStageLayer = l
	e.kvPfStageReadyP = pStart
}

// ensureKVWritePages ensures SysRAM GTT capacity, allocates & pins VRAM slots for logical pages [pStart..pEnd].
func (e *Engine) ensureKVWritePages(st *SessionState, l int, basePos, T int) (pStart, pEnd int, err error) {
	if e.kvPrefetchLayer == l || e.kvPrefetchLayer == -2 {
		if err := e.waitKVPrefetch(); err != nil {
			return 0, 0, err
		}
	}
	ks := st.kvLayers[l]
	pStart = basePos / 4
	pEnd = (basePos + T - 1) / 4
	if growBytes := ks.EstimateSysGrowBytes(pEnd + 1); growBytes > 0 {
		e.ensureGTTBudget(growBytes)
		e.ensureSysRAMBudget(st, growBytes, true)
	}
	if err := ks.EnsureSysPages(e.hsaCtx, pEnd+1); err != nil {
		return 0, 0, err
	}
	ks.BeginPinGroup()
	writeCount := pEnd - pStart + 1
	if ks.resPages-writeCount >= 64 {
		lim := min(pStart, 64)
		for p := 0; p < lim; p++ {
			if s := ks.pageToSlot[p]; s >= 0 {
				ks.slotPinGen[s] = ks.pinGen
				ks.slotRef[s] = 1
			}
		}
	}
	hasPartialHead := (basePos % 4) != 0
	var headMissLog []int32
	var headMissSlot []uint32
	for p := pStart; p <= pEnd; p++ {
		vSlot, wasMiss := ks.PinOrAlloc(int32(p))
		if p == pStart && hasPartialHead && wasMiss && p < ks.touchedPages {
			headMissLog = append(headMissLog, int32(p))
			headMissSlot = append(headMissSlot, uint32(vSlot))
		}
	}
	if len(headMissLog) > 0 {
		if err := e.stageMissPagesToVRAM(st, l, headMissLog, headMissSlot, false); err != nil {
			return 0, 0, err
		}
	}
	return pStart, pEnd, nil
}

// ensurePagesResidentForAttn pins all requested logical pages in VRAM and scatters any misses directly from SysRAM GTT in 1 dispatch.
func (e *Engine) ensurePagesResidentForAttn(st *SessionState, l int, uniquePages []int32) error {
	cnt, err := e.prepareMissPagesForAttn(st, l, uniquePages)
	if err != nil || cnt == 0 {
		return err
	}
	return e.stageMissPagesToVRAM(st, l, e.kvMissLogScratch[:cnt], e.kvMissSlotScratch[:cnt], false)
}

// prepareMissPagesForAttn pins all requested logical pages in VRAM and populates e.hKVLogMap/e.hKVSlotMap for any misses.
func (e *Engine) prepareMissPagesForAttn(st *SessionState, l int, uniquePages []int32) (int, error) {
	if e.kvPrefetchLayer == l || e.kvPrefetchLayer == -2 {
		if err := e.waitKVPrefetch(); err != nil {
			return 0, err
		}
	}
	ks := st.kvLayers[l]
	ks.BeginPinGroup()
	missLog := e.kvMissLogScratch[:0]
	missSlots := e.kvMissSlotScratch[:0]
	for _, lp := range uniquePages {
		vSlot, wasMiss := ks.PinOrAlloc(lp)
		if wasMiss {
			missLog = append(missLog, lp)
			missSlots = append(missSlots, uint32(vSlot))
		}
	}
	e.kvMissLogScratch = missLog
	e.kvMissSlotScratch = missSlots
	cnt := len(missLog)
	if cnt == 0 {
		return 0, nil
	}
	if err := e.waitKVPrefetch(); err != nil {
		return 0, err
	}
	if err := e.ensureKVIndexMaps(cnt); err != nil {
		return 0, err
	}
	for i, lp := range missLog {
		e.hKVLogMap[i] = uint32(lp)
		e.hKVSlotMap[i] = missSlots[i]
	}
	return cnt, nil
}
