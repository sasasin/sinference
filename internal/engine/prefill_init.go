package engine

import (
	"fmt"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/prefill"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

// PrefillProfile accumulates per-stage wall milliseconds when attached to Engine.ProfilePrefill.
type PrefillProfile struct {
	Chunks    int
	Tokens    int
	ReadyMS   float64
	SpillSegs int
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
	ws               *prefill.Workspace
	ring             *prefill.ReBARExpertRing
	wsCapped         bool // true if ws had to be capped below requested desiredT under VRAM budget
	ringAutoUpgraded bool // true after attempting 128+ slot ring sizing for >=4K prompts
	cbMoE            *hsa.PM4Recorder
	cbShExp          [2]*hsa.PM4Recorder
	cbQSAScore2      *hsa.PM4Recorder
	cbQSAAttn        *hsa.PM4Recorder

	// Phase 10 CoopMatrix & Prefill pipelines (396-TOPS 128x128 S8 Dense + Grouped Fused S8 MoE + WaveReduce!)
	pConvF16          *hsa.Kernel
	pQuantBlk256S8    *hsa.Kernel
	pQuantBlk256F16S8 *hsa.Kernel
	pQuantRowF16S8    *hsa.Kernel
	pDequantBF16F16   *hsa.Kernel
	pDequantBF16S8    *hsa.Kernel
	pDequantQ8FP16    *hsa.Kernel
	pDequantQ6FP16    *hsa.Kernel
	pDequantQ8S8Row   *hsa.Kernel
	pDequantQ8S8256   *hsa.Kernel
	pDequantQ6S8256   *hsa.Kernel
	pFusedMoEGu32     map[gguf.TensorType]*hsa.Kernel
	pFusedMoEGu64     map[gguf.TensorType]*hsa.Kernel
	pFusedMoEGu32M256 map[gguf.TensorType]*hsa.Kernel
	pFusedMoEGu64M256 map[gguf.TensorType]*hsa.Kernel
	pFusedMoEDn       map[gguf.TensorType]*hsa.Kernel
	pFusedMoEGu32Tail map[gguf.TensorType]*hsa.Kernel
	pFusedMoEGu64Tail map[gguf.TensorType]*hsa.Kernel
	pFusedMoEDnTail   map[gguf.TensorType]*hsa.Kernel

	pGemmS8Row        *hsa.Kernel
	pGemmS8256        *hsa.Kernel
	pGemmFP16F16X     *hsa.Kernel
	pGemmFP16F16XFast *hsa.Kernel
	pGemmFP16F32W     *hsa.Kernel
	pHCDownInj        *hsa.Kernel
	pHCDownInjSmall   *hsa.Kernel
	pHCUpMixQ256      *hsa.Kernel

	pSwiGLUF16    *hsa.Kernel
	pWaveReduce   *hsa.Kernel
	pWaveReduceHC *hsa.Kernel
	pRouterTop10  *hsa.Kernel
	pDotRowF32    *hsa.Kernel

	pPLEDecodeIQ4NL    *hsa.Kernel
	pPLEDecodeQ8_0     *hsa.Kernel
	pPLEDecodeBF16     *hsa.Kernel
	pPLEPrep           *hsa.Kernel
	pPLEConvAdd        *hsa.Kernel
	pBroadcastEmb      *hsa.Kernel
	pBroadcastEmbIQ4XS *hsa.Kernel
	pMTPEmbNormF16     *hsa.Kernel
	pCompressQ16       *hsa.Kernel
	pHCWriteNormQ16    *hsa.Kernel
	pGDNConv           *hsa.Kernel
	pGDNConvF16        *hsa.Kernel
	pGDNConvHist       *hsa.Kernel
	pGDNChunkPrep      *hsa.Kernel
	pGDNChunkPrepF16   *hsa.Kernel
	pGDNChunkState     *hsa.Kernel
	pGDNChunkStateF16  *hsa.Kernel
	pGDNChunkOut       *hsa.Kernel
	pGDNChunkOutF16    *hsa.Kernel
	pGDNChunkOutS8     *hsa.Kernel
	pQSAIdxPoolK       *hsa.Kernel
	pQSAIdxNormQ       *hsa.Kernel
	pQSAQuantPoolK     *hsa.Kernel
	pPrefillQSANorm    *hsa.Kernel
	pQSAScorer         *hsa.Kernel
	pQSAScorerS8V4     *hsa.Kernel
	pQSAIdxPoolCoarseQ *hsa.Kernel
	pQSACoarseScorer   *hsa.Kernel
	pQSACoarseTopC     *hsa.Kernel
	pQSAScorerS8IndV4  *hsa.Kernel
	pQSATopK           *hsa.Kernel
	pQSATopKV3         *hsa.Kernel
	pQSAAttn           *hsa.Kernel

	// Reusable CPU router/bucket/wave-reduce scratch slices (0 per-layer heap allocs!)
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
	redLCnt   []uint8
	redLCur   []int32
	rtrLocCnt [12][512]int
	rtrLocCur [12][512]int
	rtrOffSrc [512]prefill.ExpertSource
}

func destroyKernelMap(m map[gguf.TensorType]*hsa.Kernel) {
	for _, p := range m {
		if p != nil {
			p.Destroy()
		}
	}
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
	if e.hsaCtx != nil {
		for _, p := range []*hsa.Kernel{
			ps.pConvF16, ps.pQuantBlk256S8, ps.pQuantBlk256F16S8, ps.pQuantRowF16S8,
			ps.pDequantBF16F16, ps.pDequantBF16S8, ps.pDequantQ8FP16, ps.pDequantQ6FP16, ps.pDequantQ8S8Row, ps.pDequantQ8S8256, ps.pDequantQ6S8256,
			ps.pGemmS8Row, ps.pGemmS8256, ps.pGemmFP16F16X, ps.pGemmFP16F16XFast, ps.pGemmFP16F32W, ps.pHCDownInj, ps.pHCDownInjSmall, ps.pHCUpMixQ256,
			ps.pSwiGLUF16, ps.pWaveReduce, ps.pWaveReduceHC, ps.pRouterTop10, ps.pDotRowF32,
			ps.pPLEDecodeIQ4NL, ps.pPLEDecodeQ8_0, ps.pPLEDecodeBF16, ps.pPLEPrep, ps.pPLEConvAdd, ps.pBroadcastEmb, ps.pBroadcastEmbIQ4XS, ps.pMTPEmbNormF16, ps.pCompressQ16, ps.pHCWriteNormQ16,
			ps.pGDNConv, ps.pGDNConvF16, ps.pGDNConvHist, ps.pGDNChunkPrep, ps.pGDNChunkPrepF16, ps.pGDNChunkState, ps.pGDNChunkStateF16, ps.pGDNChunkOut, ps.pGDNChunkOutF16, ps.pGDNChunkOutS8,
			ps.pQSAIdxPoolK, ps.pQSAIdxNormQ, ps.pQSAQuantPoolK, ps.pPrefillQSANorm, ps.pQSAScorer, ps.pQSAScorerS8V4, ps.pQSAIdxPoolCoarseQ, ps.pQSACoarseScorer, ps.pQSACoarseTopC, ps.pQSAScorerS8IndV4, ps.pQSATopK, ps.pQSATopKV3, ps.pQSAAttn,
		} {
			if p != nil {
				p.Destroy()
			}
		}
		for _, m := range []map[gguf.TensorType]*hsa.Kernel{
			ps.pFusedMoEGu32, ps.pFusedMoEGu64, ps.pFusedMoEGu32M256, ps.pFusedMoEGu64M256,
			ps.pFusedMoEDn, ps.pFusedMoEGu32Tail, ps.pFusedMoEGu64Tail, ps.pFusedMoEDnTail,
		} {
			destroyKernelMap(m)
		}
	}
	e.pf = nil
}

type prefillKernelEntry struct {
	dst  **hsa.Kernel
	spec rdna4.KernelSpec
	name string
}

func (e *Engine) loadPrefillEntries(entries []prefillKernelEntry) error {
	for _, ent := range entries {
		p, err := e.hsaCtx.LoadSpec(ent.spec)
		if err != nil {
			return fmt.Errorf("prefill compile %s: %w", ent.name, err)
		}
		e.registerPipeline(p, "Prefill_"+ent.name)
		*ent.dst = p
	}
	return nil
}

func (e *Engine) compilePrefillQuantAndDense(ps *prefillState) error {
	return e.loadPrefillEntries([]prefillKernelEntry{
		{&ps.pConvF16, isa.ConvertF32ToFP16Spec(), "ConvertF32ToFP16"},
		{&ps.pQuantBlk256S8, isa.QuantizePerBlock256S8Spec(), "QuantBlk256S8"},
		{&ps.pQuantBlk256F16S8, isa.QuantizePerBlock256FP16ToS8Spec(), "QuantBlk256F16S8"},
		{&ps.pQuantRowF16S8, isa.QuantizePerRowFP16ToS8Spec(), "QuantRowF16S8"},
		{&ps.pDequantBF16F16, isa.DequantBF16ToFP16Spec(), "DequantBF16ToFP16"},
		{&ps.pDequantBF16S8, isa.DequantBF16ToInt8Spec(), "DequantBF16S8"},
		{&ps.pDequantQ8FP16, isa.DequantQ8_0SoAToFP16Spec(), "DequantQ8FP16"},
		{&ps.pDequantQ6FP16, isa.DequantQ6_KToFP16Spec(), "DequantQ6FP16"},
		{&ps.pDequantQ8S8Row, isa.DequantQ8_0SoAToInt8Spec(false), "DequantQ8S8Row"},
		{&ps.pDequantQ8S8256, isa.DequantQ8_0SoAToInt8Spec(true), "DequantQ8S8256"},
		{&ps.pDequantQ6S8256, isa.DequantQ6_KToInt8Spec(true), "DequantQ6S8256"},
		{&ps.pGemmS8Row, isa.GemmS8Coop128x128Spec(false), "GemmS8_128x128_Row"},
		{&ps.pGemmS8256, isa.GemmS8Coop128x128Spec(true), "GemmS8_128x128_256"},
		{&ps.pGemmFP16F16X, isa.GemmFP16Coop128x128Spec(false), "GemmFP16_128x128"},
		{&ps.pGemmFP16F16XFast, isa.GemmFP16F16XF32OutSpec(), "GemmFP16_F16X_128x128"},
		{&ps.pGemmFP16F32W, isa.GemmFP16Coop128x128Spec(true), "GemmFP16_128x128_F32W"},
		{&ps.pHCDownInj, isa.FusedHCDownInjectSingleReadSpec(), "FusedHCDownInj"},
		{&ps.pHCDownInjSmall, isa.FusedHCDownInjectSmallTSpec(), "FusedHCDownInjSmall"},
		{&ps.pHCUpMixQ256, isa.FusedHCUpMixQuant256F16XSpec(), "FusedHCUpMixQ256"},
		{&ps.pSwiGLUF16, isa.PrefillSwiGLUF16Spec(), "SwiGLUF16"},
		{&ps.pWaveReduce, isa.MoEWaveReduceF16Q16Spec(), "MoEWaveReduceF16Q16"},
		{&ps.pWaveReduceHC, isa.MoEWaveReduceHCWriteNormSpec(), "MoEWaveReduceHCWriteNorm"},
		{&ps.pRouterTop10, isa.PrefillRouterTop10Spec(), "RouterTop10"},
		{&ps.pDotRowF32, isa.PrefillDotRowF16XSigmoidSpec(), "DotRowF16X"},
	})
}

func (e *Engine) loadMoEKernel(spec rdna4.KernelSpec, name string) (*hsa.Kernel, error) {
	p, err := e.hsaCtx.LoadSpec(spec)
	if err != nil {
		return nil, fmt.Errorf("prefill compile %s: %w", name, err)
	}
	e.registerPipeline(p, "Prefill_"+name)
	return p, nil
}

func (e *Engine) compilePrefillMoEPipelines(ps *prefillState) error {
	for _, typ := range []gguf.TensorType{gguf.TypeIQ2_S, gguf.TypeIQ2_XXS, gguf.TypeQ2_0} {
		items := []struct {
			dst  map[gguf.TensorType]*hsa.Kernel
			spec rdna4.KernelSpec
			name string
		}{
			{ps.pFusedMoEGu32, isa.GroupedFusedMoEGateUpS8V2Spec(typ, 32), "FusedMoEGuS8V2_" + typ.String() + "_q32"},
			{ps.pFusedMoEGu64, isa.GroupedFusedMoEGateUpS8V2Spec(typ, 64), "FusedMoEGuS8V2_" + typ.String() + "_q64"},
			{ps.pFusedMoEGu32M256, isa.GroupedFusedMoEGateUpS8V2M256Spec(typ, 32), "FusedMoEGuS8V2M256_" + typ.String() + "_q32"},
			{ps.pFusedMoEGu64M256, isa.GroupedFusedMoEGateUpS8V2M256Spec(typ, 64), "FusedMoEGuS8V2M256_" + typ.String() + "_q64"},
			{ps.pFusedMoEGu32Tail, isa.GroupedFusedMoEGateUpS8V2TailSpec(typ, 32), "FusedMoEGuS8V2Tail_" + typ.String() + "_q32"},
			{ps.pFusedMoEGu64Tail, isa.GroupedFusedMoEGateUpS8V2TailSpec(typ, 64), "FusedMoEGuS8V2Tail_" + typ.String() + "_q64"},
		}
		for _, it := range items {
			p, err := e.loadMoEKernel(it.spec, it.name)
			if err != nil {
				return err
			}
			it.dst[typ] = p
		}
	}
	for _, typ := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
		p, err := e.loadMoEKernel(isa.GroupedFusedMoEDownS8V2Spec(typ), "FusedMoEDnS8V2_"+typ.String())
		if err != nil {
			return err
		}
		ps.pFusedMoEDn[typ] = p
		pT, err := e.loadMoEKernel(isa.GroupedFusedMoEDownS8V2TailSpec(typ), "FusedMoEDnS8V2Tail_"+typ.String())
		if err != nil {
			return err
		}
		ps.pFusedMoEDnTail[typ] = pT
	}
	return nil
}

func (e *Engine) compilePrefillPLEAndGDN(ps *prefillState) error {
	return e.loadPrefillEntries([]prefillKernelEntry{
		{&ps.pPLEDecodeIQ4NL, isa.PLEDecodeIQ4NLSpec(), "PLEDecodeIQ4NL"},
		{&ps.pPLEDecodeQ8_0, isa.PLEDecodeQ8_0Spec(), "PLEDecodeQ8_0"},
		{&ps.pPLEDecodeBF16, isa.PLEDecodeBF16Spec(), "PLEDecodeBF16"},
		{&ps.pPLEPrep, isa.PrefillPLEPrepSpec(), "PLEPrep"},
		{&ps.pPLEConvAdd, isa.PrefillPLEConvAddSpec(), "PLEConvAdd"},
		{&ps.pBroadcastEmb, isa.PrefillBroadcastEmbSpec(), "BroadcastEmb"},
		{&ps.pBroadcastEmbIQ4XS, isa.PrefillBroadcastEmbIQ4XSSpec(), "BroadcastEmbIQ4XS"},
		{&ps.pMTPEmbNormF16, isa.PrefillMTPEmbNormF16Spec(), "MTPEmbNormF16"},
		{&ps.pCompressQ16, isa.CompressQ16Spec(), "CompressQ16"},
		{&ps.pHCWriteNormQ16, isa.PrefillHCWriteNormQ16Spec(), "HCWriteNormQ16"},
		{&ps.pGDNConv, isa.PrefillGDNConvL2Spec(), "GDNConvL2"},
		{&ps.pGDNConvF16, isa.PrefillGDNConvL2F16Spec(), "GDNConvL2F16"},
		{&ps.pGDNConvHist, isa.PrefillGDNConvHistUpdateSpec(), "GDNConvHist"},
		{&ps.pGDNChunkPrep, isa.GDNChunkPrepSpec(), "GDNChunkPrep"},
		{&ps.pGDNChunkPrepF16, isa.GDNChunkPrepF16Spec(), "GDNChunkPrepF16"},
		{&ps.pGDNChunkState, isa.GDNChunkStateSpec(), "GDNChunkState"},
		{&ps.pGDNChunkStateF16, isa.GDNChunkStateF16Spec(), "GDNChunkStateF16"},
		{&ps.pGDNChunkOut, isa.GDNChunkOutNormSpec(), "GDNChunkOutNorm"},
		{&ps.pGDNChunkOutF16, isa.GDNChunkOutNormF16Spec(), "GDNChunkOutNormF16"},
		{&ps.pGDNChunkOutS8, isa.GDNChunkOutNormS8Spec(), "GDNChunkOutNormS8"},
	})
}

func (e *Engine) compilePrefillQSAPipelines(ps *prefillState) error {
	return e.loadPrefillEntries([]prefillKernelEntry{
		{&ps.pQSAIdxPoolK, isa.QSAIdxPoolKSpec(), "QSAIdxPoolK"},
		{&ps.pQSAIdxNormQ, isa.QSAIdxNormQSpec(), "QSAIdxNormQ"},
		{&ps.pQSAQuantPoolK, isa.QSAQuantPoolKS8Spec(), "QSAQuantPoolKS8"},
		{&ps.pPrefillQSANorm, isa.PrefillQSANormRoPEKVSpec(), "PrefillQSANormRoPEKV"},
		{&ps.pQSAScorer, isa.QSABlockScorerCoopV2Spec(), "QSAScorerCoopV2"},
		{&ps.pQSAScorerS8V4, isa.QSABlockScorerS8CoopV4Spec(), "QSAScorerS8CoopV4"},
		{&ps.pQSAIdxPoolCoarseQ, isa.QSAIdxPoolCoarseQSpec(), "QSAIdxPoolCoarseQ"},
		{&ps.pQSACoarseScorer, isa.QSACoarseScorerS8Spec(), "QSACoarseScorerS8"},
		{&ps.pQSACoarseTopC, isa.QSACoarseTopCSpec(), "QSACoarseTopC"},
		{&ps.pQSAScorerS8IndV4, isa.QSABlockScorerS8IndirectV4Spec(), "QSAScorerS8IndV4"},
		{&ps.pQSATopK, isa.QSATopKSelectV2Spec(), "QSATopKV2"},
		{&ps.pQSATopKV3, isa.QSATopKSelectV3Spec(), "QSATopKV3"},
		{&ps.pQSAAttn, isa.QSAPrefillAttnV5Spec(), "QSAAttnV5"},
	})
}

func (e *Engine) compilePrefillPipelines() (*prefillState, error) {
	ps := &prefillState{
		pFusedMoEGu32:     make(map[gguf.TensorType]*hsa.Kernel),
		pFusedMoEGu64:     make(map[gguf.TensorType]*hsa.Kernel),
		pFusedMoEGu32M256: make(map[gguf.TensorType]*hsa.Kernel),
		pFusedMoEGu64M256: make(map[gguf.TensorType]*hsa.Kernel),
		pFusedMoEDn:       make(map[gguf.TensorType]*hsa.Kernel),
		pFusedMoEGu32Tail: make(map[gguf.TensorType]*hsa.Kernel),
		pFusedMoEGu64Tail: make(map[gguf.TensorType]*hsa.Kernel),
		pFusedMoEDnTail:   make(map[gguf.TensorType]*hsa.Kernel),
	}
	var err error
	if ps.cbMoE, err = e.cmdPool.Alloc(); err != nil {
		return nil, err
	}
	for i := range 2 {
		if ps.cbShExp[i], err = e.cmdPool.Alloc(); err != nil {
			return nil, err
		}
	}
	if ps.cbQSAScore2, err = e.cmdPool.Alloc(); err != nil {
		return nil, err
	}
	if ps.cbQSAAttn, err = e.cmdPool.Alloc(); err != nil {
		return nil, err
	}
	for _, fn := range []func(*prefillState) error{
		e.compilePrefillQuantAndDense,
		e.compilePrefillMoEPipelines,
		e.compilePrefillPLEAndGDN,
		e.compilePrefillQSAPipelines,
	} {
		if err := fn(ps); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
	}
	e.elasticMu.Lock()
	e.pf = ps
	e.elasticMu.Unlock()
	return ps, nil
}

type prefillAllocCfg struct {
	desiredT      int
	totalExps     int
	needRing      bool
	wantBigRing   bool
	wantRingSlots int
	maxSlotBytes  uint64
	keepReserve   uint64
	extraBuf10K   uint64
	spillTargetT  int
	didAutoSpill  bool
}

func (e *Engine) queryPrefillAvailVRAM() uint64 {
	av := uint64(0)
	if b, err := e.hsaCtx.QueryVRAMBudget(); err == nil {
		av = b.FreeBytes
	}
	if _, _, sysFree, hasSys := ReadSysfsVRAM(); hasSys && sysFree > av {
		av = sysFree
	}
	return av
}

func (e *Engine) maxOffVRAMSlotBytes() uint64 {
	var maxSlotBytes uint64 = 2560 << 10 // 2.50 MiB floor (covers IQ2_S+IQ2_S+Q5_0 = 2.49 MiB)
	e.locMu.RLock()
	for i := range e.expertLocs {
		loc := &e.expertLocs[i]
		if loc.Tier != TierVRAM {
			if sz := align64(loc.GateSize) + align64(loc.UpSize) + align64(loc.DownSize); sz > maxSlotBytes {
				maxSlotBytes = sz
			}
		}
	}
	e.locMu.RUnlock()
	return (maxSlotBytes + 4095) &^ 4095
}

func (e *Engine) buildPrefillAllocCfg(needTokens int) prefillAllocCfg {
	desiredT := max(needTokens, 2048)
	if desiredT > prefill.DefaultChunkTokens {
		desiredT = prefill.DefaultChunkTokens
	}
	desiredT = min(((desiredT+255)/256)*256, prefill.DefaultChunkTokens)
	totalExps := e.Cfg.BlockCount * e.Cfg.ExpertCount
	needRing := e.Metrics.VRAMExpertCount < totalExps
	wantBigRing := needRing && desiredT >= 4096 && !e.ownRegionShed
	wantRingSlots := 128
	if desiredT >= 8192 {
		if e.maxCtx >= 262144 && e.Metrics.VRAMExpertCount*5 >= totalExps*2 {
			wantRingSlots = 320
		} else {
			wantRingSlots = 384
		}
	}
	keepReserve := uint64(384 << 20)
	if e.keepVRAMMiB > 384 {
		keepReserve = e.keepVRAMMiB << 20
	}
	if keepReserve > (512 << 20) {
		keepReserve = 512 << 20
	}
	extraBuf10K := uint64(0)
	if e.kvQuant.IsSealKV() && e.maxCtx >= 512*1024 {
		extraBuf10K = 108 << 20
	}
	return prefillAllocCfg{
		desiredT:      desiredT,
		totalExps:     totalExps,
		needRing:      needRing,
		wantBigRing:   wantBigRing,
		wantRingSlots: wantRingSlots,
		keepReserve:   keepReserve,
		extraBuf10K:   extraBuf10K,
		spillTargetT:  min(desiredT, 18432),
	}
}

func (e *Engine) freeStalePrefillAllocs(ps *prefillState, cfg prefillAllocCfg) uint64 {
	availBeforeFree := e.queryPrefillAvailVRAM()
	var freedBytes uint64
	if ps.ws != nil {
		_ = e.hsaCtx.WaitIdle()
		e.elasticMu.Lock()
		freedBytes += ps.ws.TotalVRAMBytes
		ps.ws.Close()
		ps.ws = nil
		ps.wsCapped = false
		e.elasticMu.Unlock()
	}
	if ps.ring != nil && cfg.wantBigRing && ps.ring.NumSlots() < cfg.wantRingSlots && !ps.ringAutoUpgraded {
		_ = e.hsaCtx.WaitIdle()
		e.elasticMu.Lock()
		freedBytes += uint64(ps.ring.NumSlots()) * ps.ring.SlotBytes()
		ps.ring.Close()
		ps.ring = nil
		e.elasticMu.Unlock()
	}
	availVRAM := e.queryPrefillAvailVRAM()
	if freedBytes > 0 && availBeforeFree+freedBytes > availVRAM {
		return availBeforeFree + freedBytes
	}
	return availVRAM
}

func (e *Engine) spillVRAMSegmentsLocked(wantSegs int) int {
	minKeepSegs := max(int(ceilSegmentBytes(e.vramFloorBytes)/SegmentBytes), 8)
	if canSpill := len(e.vramSegs) - minKeepSegs; wantSegs > canSpill {
		wantSegs = canSpill
	}
	sysKeepBytes := e.elasticSysRAMKeepMiB << 20
	ramAvail := ReadMemAvailableBytes()
	ramSafety := sysKeepBytes + (1 << 30)
	if ramAvail <= ramSafety {
		return 0
	}
	if maxByRAM := int((ramAvail - ramSafety) / SegmentBytes); wantSegs > maxByRAM {
		wantSegs = maxByRAM
	}
	if wantSegs <= 0 {
		return 0
	}
	spilled := 0
	e.prepareElasticOpLocked()
	for range wantSegs {
		_, sd, errSp := e.shrinkTailVRAMSegmentLocked(e.elasticSysRAMKeepMiB)
		if errSp != nil {
			break
		}
		spilled++
		if sd > 0 {
			break
		}
	}
	if spilled > 0 {
		e.pfAutoSpilledSegs += spilled
		e.refreshTierMetricsLocked()
		e.syncAllExpertTable()
	}
	return spilled
}

func (e *Engine) autoSpillPrefillVRAM(ps *prefillState, cfg *prefillAllocCfg, availVRAM uint64) uint64 {
	if (cfg.desiredT < 4096 && (!e.kvQuant.IsSealKV() || e.maxCtx < 512*1024)) || e.ownRegionShed {
		return availVRAM
	}
	wantRingBytes := uint64(0)
	if ps.ring == nil && cfg.needRing {
		slots := 128
		if cfg.desiredT >= 8192 {
			slots = cfg.wantRingSlots
		}
		wantRingBytes = uint64(slots) * cfg.maxSlotBytes
	}
	ttmSlack := uint64(768 << 20)
	if e.kvQuant.IsSealKV() && e.maxCtx >= 512*1024 {
		ttmSlack += 256 << 20
	}
	needAvail := prefill.EstimateWorkspaceBytesExtra(cfg.spillTargetT, cfg.extraBuf10K) + wantRingBytes + cfg.keepReserve + ttmSlack
	if availVRAM >= needAvail {
		return availVRAM
	}
	wantSegs := int((needAvail - availVRAM + SegmentBytes - 1) / SegmentBytes)
	maxSpill := 9
	if cfg.desiredT < 4096 {
		maxSpill = 2
	}
	wantSegs = min(wantSegs, maxSpill)
	e.elasticMu.Lock()
	spilled := e.spillVRAMSegmentsLocked(wantSegs)
	e.elasticMu.Unlock()
	if spilled <= 0 {
		return availVRAM
	}
	cfg.didAutoSpill = true
	return max(e.queryPrefillAvailVRAM(), availVRAM+uint64(spilled)*SegmentBytes)
}

func (e *Engine) allocPrefillRing(ps *prefillState, cfg prefillAllocCfg, availVRAM uint64) (uint64, error) {
	if ps.ring != nil || e.Metrics.VRAMExpertCount >= cfg.totalExps {
		return availVRAM, nil
	}
	if cfg.wantBigRing {
		ps.ringAutoUpgraded = true
	}
	ringMargin := uint64(384 << 20)
	if cfg.didAutoSpill && cfg.keepReserve > ringMargin {
		ringMargin = cfg.keepReserve
	}
	estWS := func(t int) uint64 { return prefill.EstimateWorkspaceBytesExtra(t, cfg.extraBuf10K) }
	wsReserve := estWS(cfg.desiredT)
	if cfg.didAutoSpill {
		wsReserve = estWS(cfg.spillTargetT)
	} else if fullWS := estWS(prefill.DefaultChunkTokens); !e.ownRegionShed && availVRAM > fullWS+(512<<20) {
		wsReserve = fullWS
	}
	ringSlots := 32
	if !e.ownRegionShed {
		for _, cand := range []int{384, 320, 256, 192, 128, 64, 32} {
			if cand > cfg.wantRingSlots && cfg.wantRingSlots >= 128 {
				continue
			}
			if availVRAM >= wsReserve+uint64(cand)*cfg.maxSlotBytes+ringMargin {
				ringSlots = cand
				break
			}
		}
	}
	ring, err := prefill.NewReBARExpertRingSized(e.hsaCtx, ringSlots, cfg.maxSlotBytes)
	if err != nil && ringSlots > 128 {
		ring, err = prefill.NewReBARExpertRingSized(e.hsaCtx, 128, cfg.maxSlotBytes)
	}
	if err != nil && ringSlots > 32 {
		ring, err = prefill.NewReBARExpertRingSized(e.hsaCtx, 32, cfg.maxSlotBytes)
	}
	if err != nil {
		return availVRAM, fmt.Errorf("alloc prefill ReBAR ring: %w", err)
	}
	e.elasticMu.Lock()
	ps.ring = ring
	e.elasticMu.Unlock()
	ringBytes := uint64(ring.NumSlots()) * ring.SlotBytes()
	if availVRAM > ringBytes {
		return availVRAM - ringBytes, nil
	}
	return availVRAM, nil
}

func (e *Engine) choosePrefillTargetT(cfg prefillAllocCfg, availVRAM uint64) int {
	estWS := func(t int) uint64 { return prefill.EstimateWorkspaceBytesExtra(t, cfg.extraBuf10K) }
	targetT := cfg.desiredT
	if cfg.didAutoSpill && targetT > cfg.spillTargetT {
		targetT = cfg.spillTargetT
	}
	if !e.ownRegionShed && !cfg.didAutoSpill && e.keepVRAMMiB > 0 && targetT >= 12288 && targetT < 16384 {
		targetT = 16384
	}
	if !e.ownRegionShed && !cfg.didAutoSpill && targetT >= 2048 && targetT < prefill.DefaultChunkTokens {
		targetT = e.snapPrefillTargetT(targetT, availVRAM, estWS)
	}
	if e.ownRegionShed && targetT > 256 {
		targetT = 256
	}
	wsMargin := uint64(256 << 20)
	if cfg.didAutoSpill && cfg.keepReserve > wsMargin {
		wsMargin = cfg.keepReserve
	}
	safeBudget := uint64(512 << 20)
	if availVRAM > wsMargin+(256<<20) {
		safeBudget = availVRAM - wsMargin
	} else if availVRAM > (512 << 20) {
		safeBudget = availVRAM - (256 << 20)
	}
	for targetT > 256 && estWS(targetT) > safeBudget {
		targetT -= 256
	}
	return max(targetT, 256)
}

func (e *Engine) snapPrefillTargetT(targetT int, availVRAM uint64, estWS func(int) uint64) int {
	preSnapTarget := prefill.DefaultChunkTokens
	preSnapReserve := uint64(512 << 20)
	if e.maxCtx >= 262144 {
		preSnapReserve = 1792 << 20
		if targetT >= 12288 && targetT < 18432 {
			preSnapTarget = 18432
			preSnapReserve = 1024 << 20
		}
	}
	if availVRAM > estWS(preSnapTarget)+preSnapReserve {
		return preSnapTarget
	}
	return targetT
}

func (e *Engine) allocPrefillWorkspace(ps *prefillState, cfg prefillAllocCfg, availVRAM uint64) error {
	targetT := e.choosePrefillTargetT(cfg, availVRAM)
	ws, err := prefill.NewWorkspaceWithExtraBuf10K(e.hsaCtx, targetT, cfg.extraBuf10K)
	if err != nil {
		for _, fb := range []int{12288, 8192, 4096, 2048, 1024, 256} {
			if fb >= targetT {
				continue
			}
			ws, err = prefill.NewWorkspaceWithExtraBuf10K(e.hsaCtx, fb, 0)
			if err == nil {
				targetT = fb
				break
			}
		}
		if err != nil {
			return fmt.Errorf("alloc prefill workspace: %w", err)
		}
	}
	e.elasticMu.Lock()
	ps.ws = ws
	ps.wsCapped = targetT < cfg.desiredT
	e.elasticMu.Unlock()
	return nil
}

// ensurePrefillReady lazily compiles Phase 5 pipelines and allocates/grows a VRAM-safe Workspace & ReBARExpertRing.
func (e *Engine) ensurePrefillReady(needTokens int) (*prefillState, error) {
	cfg := e.buildPrefillAllocCfg(needTokens)
	if e.pf != nil && e.pf.ws != nil {
		wsLargeEnough := e.pf.ws.MaxTokens() >= cfg.desiredT ||
			(e.pf.ws.MaxTokens() >= 15360 && e.keepVRAMMiB > 0) ||
			(e.pf.wsCapped && (!cfg.wantBigRing || e.pf.ringAutoUpgraded))
		ringOK := !cfg.needRing || (e.pf.ring != nil && (!cfg.wantBigRing || e.pf.ring.NumSlots() >= cfg.wantRingSlots || e.pf.ringAutoUpgraded))
		if wsLargeEnough && ringOK {
			return e.pf, nil
		}
	}
	ps := e.pf
	if ps == nil {
		var err error
		if ps, err = e.compilePrefillPipelines(); err != nil {
			return nil, err
		}
	}
	availVRAM := e.freeStalePrefillAllocs(ps, cfg)
	if cfg.needRing {
		cfg.maxSlotBytes = e.maxOffVRAMSlotBytes()
	} else {
		cfg.maxSlotBytes = 2560 << 10
	}
	availVRAM = e.autoSpillPrefillVRAM(ps, &cfg, availVRAM)
	availVRAM, err := e.allocPrefillRing(ps, cfg, availVRAM)
	if err != nil {
		return nil, err
	}
	if err := e.allocPrefillWorkspace(ps, cfg, availVRAM); err != nil {
		return nil, err
	}
	return ps, nil
}
