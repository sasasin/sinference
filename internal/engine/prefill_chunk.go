package engine

import (
	"cmp"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/iouring"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/prefill"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/rdna4"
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
	pDequantBF16S8256 *hsa.Kernel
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
	pDotRowF32   *hsa.Kernel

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
	pQSAScorerS8       *hsa.Kernel
	pQSAScorerS8V4     *hsa.Kernel
	pQSAIdxPoolCoarseQ *hsa.Kernel
	pQSACoarseScorer   *hsa.Kernel
	pQSACoarseTopC     *hsa.Kernel
	pQSAScorerS8IndV4  *hsa.Kernel
	pQSATopK           *hsa.Kernel
	pQSATopKV3         *hsa.Kernel
	pQSAAttn           *hsa.Kernel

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
	redLCnt   []uint8
	redLCur   []int32
	rtrLocCnt [12][512]int
	rtrLocCur [12][512]int
	rtrOffSrc [512]prefill.ExpertSource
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
			ps.pDequantBF16F16, ps.pDequantBF16S8, ps.pDequantBF16S8256, ps.pDequantQ8FP16, ps.pDequantQ6FP16, ps.pDequantQ8S8Row, ps.pDequantQ8S8256, ps.pDequantQ6S8256,
			ps.pGemmS8Row, ps.pGemmS8256, ps.pGemmFP16F16X, ps.pGemmFP16F16XFast, ps.pGemmFP16F32W, ps.pHCDownInj, ps.pHCDownInjSmall, ps.pHCUpMixQ256,
			ps.pSwiGLUF16, ps.pWaveReduce, ps.pWaveReduceHC, ps.pRouterTop10, ps.pDotRowF32,
			ps.pPLEDecodeIQ4NL, ps.pPLEDecodeQ8_0, ps.pPLEDecodeBF16, ps.pPLEPrep, ps.pPLEConvAdd, ps.pBroadcastEmb, ps.pBroadcastEmbIQ4XS, ps.pMTPEmbNormF16, ps.pCompressQ16, ps.pHCWriteNormQ16,
			ps.pGDNConv, ps.pGDNConvF16, ps.pGDNConvHist, ps.pGDNChunkPrep, ps.pGDNChunkPrepF16, ps.pGDNChunkState, ps.pGDNChunkStateF16, ps.pGDNChunkOut, ps.pGDNChunkOutF16, ps.pGDNChunkOutS8,
			ps.pQSAIdxPoolK, ps.pQSAIdxNormQ, ps.pQSAQuantPoolK, ps.pPrefillQSANorm, ps.pQSAScorer, ps.pQSAScorerS8, ps.pQSAScorerS8V4, ps.pQSAIdxPoolCoarseQ, ps.pQSACoarseScorer, ps.pQSACoarseTopC, ps.pQSAScorerS8IndV4, ps.pQSATopK, ps.pQSATopKV3, ps.pQSAAttn,
		} {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEGu32 {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEGu64 {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEGu32M256 {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEGu64M256 {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEDn {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEGu32Tail {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEGu64Tail {
			if p != nil {
				p.Destroy()
			}
		}
		for _, p := range ps.pFusedMoEDnTail {
			if p != nil {
				p.Destroy()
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
	wantBigRing := needRing && desiredT >= 4096 && !e.ownRegionShed
	wantRingSlots := 128
	if desiredT >= 8192 {
		if e.maxCtx >= 262144 && e.Metrics.VRAMExpertCount*5 >= totalExps*2 {
			// Reserve 160 MiB VRAM for 1M KV staging while keeping 160+160 double-buffered MoE streaming at full speed!
			wantRingSlots = 320
		} else {
			wantRingSlots = 384
		}
	}
	// Never tear down a >=16K workspace (or >=15K when elastic keepVRAM is active) just to chase 18K-20K!
	if e.pf != nil && e.pf.ws != nil {
		wsLargeEnough := e.pf.ws.MaxTokens() >= desiredT ||
			(e.pf.ws.MaxTokens() >= 15360 && e.keepVRAMMiB > 0) ||
			(e.pf.wsCapped && (!wantBigRing || e.pf.ringAutoUpgraded))
		ringOK := !needRing || (e.pf.ring != nil && (!wantBigRing || e.pf.ring.NumSlots() >= wantRingSlots || e.pf.ringAutoUpgraded))
		if wsLargeEnough && ringOK {
			return e.pf, nil
		}
	}
	ps := e.pf
	if ps == nil {
		ps = &prefillState{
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
		for i := 0; i < 2; i++ {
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
		mk := func(spec rdna4.KernelSpec, _ uint32, name string) (*hsa.Kernel, error) {
			p, err := e.hsaCtx.LoadSpec(spec)
			if err != nil {
				return nil, fmt.Errorf("prefill compile %s: %w", name, err)
			}
			e.registerPipeline(p, "Prefill_"+name)
			return p, nil
		}
		qSz := uint32(unsafe.Sizeof(isa.QuantPushConst{}))
		gSz := uint32(unsafe.Sizeof(isa.PrefillGemmPushConst{}))
		mSz := uint32(unsafe.Sizeof(isa.MoEBucketOpPushConst{}))
		fmV2Sz := uint32(unsafe.Sizeof(isa.GroupedFusedMoEV2PushConst{}))

		if ps.pConvF16, err = mk(isa.ConvertF32ToFP16Spec(), qSz, "ConvertF32ToFP16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQuantBlk256S8, err = mk(isa.QuantizePerBlock256S8Spec(), qSz, "QuantBlk256S8"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQuantBlk256F16S8, err = mk(isa.QuantizePerBlock256FP16ToS8Spec(), qSz, "QuantBlk256F16S8"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQuantRowF16S8, err = mk(isa.QuantizePerRowFP16ToS8Spec(), qSz, "QuantRowF16S8"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantBF16F16, err = mk(isa.DequantBF16ToFP16Spec(), qSz, "DequantBF16ToFP16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantBF16S8, err = mk(isa.DequantBF16ToInt8Spec(), qSz, "DequantBF16S8"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantBF16S8256, err = mk(isa.DequantBF16ToInt8Block256Spec(), qSz, "DequantBF16S8256"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantQ8FP16, err = mk(isa.DequantQ8_0SoAToFP16Spec(), qSz, "DequantQ8FP16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantQ6FP16, err = mk(isa.DequantQ6_KToFP16Spec(), qSz, "DequantQ6FP16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantQ8S8Row, err = mk(isa.DequantQ8_0SoAToInt8Spec(false), qSz, "DequantQ8S8Row"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantQ8S8256, err = mk(isa.DequantQ8_0SoAToInt8Spec(true), qSz, "DequantQ8S8256"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDequantQ6S8256, err = mk(isa.DequantQ6_KToInt8Spec(true), qSz, "DequantQ6S8256"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		for _, typ := range []gguf.TensorType{gguf.TypeIQ2_S, gguf.TypeIQ2_XXS, gguf.TypeQ2_0} {
			p32, err := mk(isa.GroupedFusedMoEGateUpS8V2Spec(typ, 32), fmV2Sz, "FusedMoEGuS8V2_"+typ.String()+"_q32")
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEGu32[typ] = p32
			p64, err := mk(isa.GroupedFusedMoEGateUpS8V2Spec(typ, 64), fmV2Sz, "FusedMoEGuS8V2_"+typ.String()+"_q64")
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEGu64[typ] = p64
			p32M256, err := mk(isa.GroupedFusedMoEGateUpS8V2M256Spec(typ, 32), fmV2Sz, "FusedMoEGuS8V2M256_"+typ.String()+"_q32")
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEGu32M256[typ] = p32M256
			p64M256, err := mk(isa.GroupedFusedMoEGateUpS8V2M256Spec(typ, 64), fmV2Sz, "FusedMoEGuS8V2M256_"+typ.String()+"_q64")
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEGu64M256[typ] = p64M256
			p32T, err := mk(isa.GroupedFusedMoEGateUpS8V2TailSpec(typ, 32), fmV2Sz, "FusedMoEGuS8V2Tail_"+typ.String()+"_q32")
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEGu32Tail[typ] = p32T
			p64T, err := mk(isa.GroupedFusedMoEGateUpS8V2TailSpec(typ, 64), fmV2Sz, "FusedMoEGuS8V2Tail_"+typ.String()+"_q64")
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEGu64Tail[typ] = p64T
		}
		for _, typ := range []gguf.TensorType{gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ5_0} {
			p, err := mk(isa.GroupedFusedMoEDownS8V2Spec(typ), fmV2Sz, "FusedMoEDnS8V2_"+typ.String())
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEDn[typ] = p
			pT, err := mk(isa.GroupedFusedMoEDownS8V2TailSpec(typ), fmV2Sz, "FusedMoEDnS8V2Tail_"+typ.String())
			if err != nil {
				e.pf = ps
				e.closePrefill()
				return nil, err
			}
			ps.pFusedMoEDnTail[typ] = pT
		}
		if ps.pGemmS8Row, err = mk(isa.GemmS8Coop128x128Spec(false), gSz, "GemmS8_128x128_Row"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGemmS8256, err = mk(isa.GemmS8Coop128x128Spec(true), gSz, "GemmS8_128x128_256"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGemmFP16F16X, err = mk(isa.GemmFP16Coop128x128Spec(false), gSz, "GemmFP16_128x128"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGemmFP16F16XFast, err = mk(isa.GemmFP16F16XF32OutSpec(), uint32(unsafe.Sizeof(isa.PrefillGemmF16XPushConst{})), "GemmFP16_F16X_128x128"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGemmFP16F32W, err = mk(isa.GemmFP16Coop128x128Spec(true), gSz, "GemmFP16_128x128_F32W"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pHCDownInj, err = mk(isa.FusedHCDownInjectSingleReadSpec(), uint32(unsafe.Sizeof(isa.PrefillGemmF16XPushConst{})), "FusedHCDownInj"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pHCDownInjSmall, err = mk(isa.FusedHCDownInjectSmallTSpec(), uint32(unsafe.Sizeof(isa.PrefillGemmF16XPushConst{})), "FusedHCDownInjSmall"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pHCUpMixQ256, err = mk(isa.FusedHCUpMixQuant256F16XSpec(), uint32(unsafe.Sizeof(isa.FusedHCUpMixQuant256PushConst{})), "FusedHCUpMixQ256"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}

		if ps.pSwiGLUF16, err = mk(isa.PrefillSwiGLUF16Spec(), uint32(unsafe.Sizeof(isa.ElemPushConst{})), "SwiGLUF16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pWaveReduce, err = mk(isa.MoEWaveReduceF16Q16Spec(), uint32(unsafe.Sizeof(isa.MoEWaveReduceQ16PushConst{})), "MoEWaveReduceF16Q16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pWaveReduceHC, err = mk(isa.MoEWaveReduceHCWriteNormSpec(), uint32(unsafe.Sizeof(isa.MoEWaveReduceHCWriteNormPushConst{})), "MoEWaveReduceHCWriteNorm"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pRouterTop10, err = mk(isa.PrefillRouterTop10Spec(), uint32(unsafe.Sizeof(isa.PrefillRouterTop10PushConst{})), "RouterTop10"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pDotRowF32, err = mk(isa.PrefillDotRowF16XSigmoidSpec(), mSz, "DotRowF16X"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}

		pleDecSz := uint32(unsafe.Sizeof(isa.PLEDecodePushConst{}))
		if ps.pPLEDecodeIQ4NL, err = mk(isa.PLEDecodeIQ4NLSpec(), pleDecSz, "PLEDecodeIQ4NL"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pPLEDecodeQ8_0, err = mk(isa.PLEDecodeQ8_0Spec(), pleDecSz, "PLEDecodeQ8_0"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pPLEDecodeBF16, err = mk(isa.PLEDecodeBF16Spec(), pleDecSz, "PLEDecodeBF16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		pleSz := uint32(unsafe.Sizeof(isa.PLEBatchPushConst{}))
		if ps.pPLEPrep, err = mk(isa.PrefillPLEPrepSpec(), pleSz, "PLEPrep"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pPLEConvAdd, err = mk(isa.PrefillPLEConvAddSpec(), pleSz, "PLEConvAdd"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pBroadcastEmb, err = mk(isa.PrefillBroadcastEmbSpec(), uint32(unsafe.Sizeof(isa.PrefillBroadcastEmbPushConst{})), "BroadcastEmb"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pBroadcastEmbIQ4XS, err = mk(isa.PrefillBroadcastEmbIQ4XSSpec(), uint32(unsafe.Sizeof(isa.PrefillBroadcastEmbIQ4XSPushConst{})), "BroadcastEmbIQ4XS"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pMTPEmbNormF16, err = mk(isa.PrefillMTPEmbNormF16Spec(), uint32(unsafe.Sizeof(isa.PrefillMTPEmbNormPushConst{})), "MTPEmbNormF16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pCompressQ16, err = mk(isa.CompressQ16Spec(), uint32(unsafe.Sizeof(isa.Q16PushConst{})), "CompressQ16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pHCWriteNormQ16, err = mk(isa.PrefillHCWriteNormQ16Spec(), uint32(unsafe.Sizeof(isa.PrefillHCWriteNormPushConst{})), "HCWriteNormQ16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNConv, err = mk(isa.PrefillGDNConvL2Spec(), uint32(unsafe.Sizeof(isa.PrefillGDNConvPushConst{})), "GDNConvL2"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNConvF16, err = mk(isa.PrefillGDNConvL2F16Spec(), uint32(unsafe.Sizeof(isa.PrefillGDNConvPushConst{})), "GDNConvL2F16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNConvHist, err = mk(isa.PrefillGDNConvHistUpdateSpec(), uint32(unsafe.Sizeof(isa.PrefillGDNConvPushConst{})), "GDNConvHist"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		gdnChkSz := uint32(unsafe.Sizeof(isa.GDNChunkPushConst{}))
		if ps.pGDNChunkPrep, err = mk(isa.GDNChunkPrepSpec(), gdnChkSz, "GDNChunkPrep"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNChunkPrepF16, err = mk(isa.GDNChunkPrepF16Spec(), gdnChkSz, "GDNChunkPrepF16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNChunkState, err = mk(isa.GDNChunkStateSpec(), gdnChkSz, "GDNChunkState"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNChunkStateF16, err = mk(isa.GDNChunkStateF16Spec(), gdnChkSz, "GDNChunkStateF16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNChunkOut, err = mk(isa.GDNChunkOutNormSpec(), gdnChkSz, "GDNChunkOutNorm"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNChunkOutF16, err = mk(isa.GDNChunkOutNormF16Spec(), gdnChkSz, "GDNChunkOutNormF16"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pGDNChunkOutS8, err = mk(isa.GDNChunkOutNormS8Spec(), gdnChkSz, "GDNChunkOutNormS8"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAIdxPoolK, err = mk(isa.QSAIdxPoolKSpec(), uint32(unsafe.Sizeof(isa.QSAIdxPoolPushConst{})), "QSAIdxPoolK"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAIdxNormQ, err = mk(isa.QSAIdxNormQSpec(), uint32(unsafe.Sizeof(isa.QSAIdxPoolPushConst{})), "QSAIdxNormQ"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAQuantPoolK, err = mk(isa.QSAQuantPoolKS8Spec(), uint32(unsafe.Sizeof(isa.QSAIdxPoolPushConst{})), "QSAQuantPoolKS8"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pPrefillQSANorm, err = mk(isa.PrefillQSANormRoPEKVSpec(), uint32(unsafe.Sizeof(isa.QSANormRoPEKVBatchPushConst{})), "PrefillQSANormRoPEKV"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAScorer, err = mk(isa.QSABlockScorerCoopV2Spec(), uint32(unsafe.Sizeof(isa.QSAScorerPushConst{})), "QSAScorerCoopV2"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAScorerS8, err = mk(isa.QSABlockScorerS8CoopV3Spec(), uint32(unsafe.Sizeof(isa.QSAScorerPushConst{})), "QSAScorerS8CoopV3"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAScorerS8V4, err = mk(isa.QSABlockScorerS8CoopV4Spec(), uint32(unsafe.Sizeof(isa.QSAScorerPushConst{})), "QSAScorerS8CoopV4"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAIdxPoolCoarseQ, err = mk(isa.QSAIdxPoolCoarseQSpec(), uint32(unsafe.Sizeof(isa.QSAIdxPoolCoarseQPushConst{})), "QSAIdxPoolCoarseQ"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSACoarseScorer, err = mk(isa.QSACoarseScorerS8Spec(), uint32(unsafe.Sizeof(isa.QSACoarseScorerPushConst{})), "QSACoarseScorerS8"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSACoarseTopC, err = mk(isa.QSACoarseTopCSpec(), uint32(unsafe.Sizeof(isa.QSACoarseTopCPushConst{})), "QSACoarseTopC"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAScorerS8IndV4, err = mk(isa.QSABlockScorerS8IndirectV4Spec(), uint32(unsafe.Sizeof(isa.QSAScorerPushConst{})), "QSAScorerS8IndV4"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSATopK, err = mk(isa.QSATopKSelectV2Spec(), uint32(unsafe.Sizeof(isa.QSAScorerPushConst{})), "QSATopKV2"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSATopKV3, err = mk(isa.QSATopKSelectV3Spec(), uint32(unsafe.Sizeof(isa.QSAScorerPushConst{})), "QSATopKV3"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		if ps.pQSAAttn, err = mk(isa.QSAPrefillAttnV5Spec(), uint32(unsafe.Sizeof(isa.QSAAttentionBatchPushConst{})), "QSAAttnV5"); err != nil {
			e.pf = ps
			e.closePrefill()
			return nil, err
		}
		e.elasticMu.Lock()
		e.pf = ps
		e.elasticMu.Unlock()
	}

	// Size Workspace + ReBARExpertRing safely from live Vulkan memory budget!
	queryAvailVRAM := func() uint64 {
		av := uint64(0)
		if b, err := e.hsaCtx.QueryVRAMBudget(); err == nil {
			av = b.FreeBytes
		}
		if _, _, sysFree, hasSys := ReadSysfsVRAM(); hasSys && sysFree > av {
			av = sysFree
		}
		return av
	}

	// If resizing an existing smaller workspace (or upgrading a 32-slot ring for >=4K prompts),
	// capture availBeforeFree + freedBytes so delayed AMDGPU sysfs updates never cause double-spilling!
	availBeforeFree := queryAvailVRAM()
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
	if ps.ring != nil && wantBigRing && ps.ring.NumSlots() < wantRingSlots && !ps.ringAutoUpgraded {
		_ = e.hsaCtx.WaitIdle()
		e.elasticMu.Lock()
		freedBytes += uint64(ps.ring.NumSlots()) * ps.ring.SlotBytes()
		ps.ring.Close()
		ps.ring = nil
		e.elasticMu.Unlock()
	}
	availVRAM := queryAvailVRAM()
	if freedBytes > 0 && availBeforeFree+freedBytes > availVRAM {
		availVRAM = availBeforeFree + freedBytes
	}

	// Compute max off-VRAM expert slot bytes once so both auto-headroom sizing and ring allocation agree.
	var maxSlotBytes uint64 = 2560 << 10 // 2.50 MiB floor (covers IQ2_S+IQ2_S+Q5_0 = 2.49 MiB)
	if needRing {
		e.locMu.RLock()
		for i := range e.expertLocs {
			loc := &e.expertLocs[i]
			if loc.Tier != TierVRAM {
				sz := align64(loc.GateSize) + align64(loc.UpSize) + align64(loc.DownSize)
				if sz > maxSlotBytes {
					maxSlotBytes = sz
				}
			}
		}
		e.locMu.RUnlock()
		maxSlotBytes = (maxSlotBytes + 4095) &^ 4095
	}

	// Auto-headroom for large (>=4K) prompts when elastic keepVRAM left little free VRAM for own_region:
	// Temporarily spill up to 8 coldest tail VRAM expert segments into TierSpill RAM (never dropping to SSD!)
	// so own_region fits up to a 16K-token workspace + 128-slot ReBAR ring while still preserving keepVRAM headroom
	// (preventing elastic controller thrashing and cutting 32K prefill from 16x 2K chunks down to 2x 16K chunks!).
	didAutoSpill := false
	keepReserve := uint64(384 << 20)
	if e.keepVRAMMiB > 384 {
		keepReserve = e.keepVRAMMiB << 20
	}
	// Cap auto-spill reserve at 512 MiB so large Load-time KeepVRAMMiB (e.g. 5120 MiB intentionally left free
	// for Prefill own_region!) doesn't double-count and panic-spill 9 hot VRAM expert segments, while keeping
	// >=768 MiB headroom for >32K kvPfStage + QSAScoreBuffers so AMDGPU TTM never evicts ws to GTT!
	if keepReserve > (512 << 20) {
		keepReserve = 512 << 20
	}
	extraBuf10K := uint64(0)
	if e.kvQuant.IsSealKV() && e.maxCtx >= 512*1024 {
		// Append 108 MiB to ws.Buf10K so 2-tier Stage-1 (Buf10K 863 MiB = 207.4K pages) + Stage-2
		// (Buf6K free tail 188 MiB = 45.2K pages) = 252.6K pages >= 250.4K pages -> 1-chunk 960K+18K!
		extraBuf10K = 108 << 20
	}
	estWS := func(t int) uint64 { return prefill.EstimateWorkspaceBytesExtra(t, extraBuf10K) }
	spillTargetT := desiredT
	if spillTargetT > 18432 {
		spillTargetT = 18432
	}
	if (desiredT >= 4096 || (e.kvQuant.IsSealKV() && e.maxCtx >= 512*1024)) && !e.ownRegionShed {
		wantRingBytes := uint64(0)
		if ps.ring == nil && needRing {
			if desiredT >= 8192 {
				wantRingBytes = uint64(wantRingSlots) * maxSlotBytes
			} else {
				wantRingBytes = 128 * maxSlotBytes
			}
		}
		// Include 768 MiB AMDGPU driver/pipeline/TTM slack (+256 MiB for >=512K SealKV staging/codebook buffers)
		// so ring + ws + >32K kvPfStage + QSAScores stay comfortably in GDDR6 (zero AMDGPU TTM GTT spillover!).
		ttmSlack := uint64(768 << 20)
		if e.kvQuant.IsSealKV() && e.maxCtx >= 512*1024 {
			ttmSlack += 256 << 20
		}
		needAvail := estWS(spillTargetT) + wantRingBytes + keepReserve + ttmSlack
		if availVRAM < needAvail {
			deficit := needAvail - availVRAM
			wantSegs := int((deficit + SegmentBytes - 1) / SegmentBytes)
			maxSpill := 9
			if desiredT < 4096 {
				maxSpill = 2
			}
			if wantSegs > maxSpill {
				wantSegs = maxSpill
			}
			e.elasticMu.Lock()
			minKeepSegs := int(ceilSegmentBytes(e.vramFloorBytes) / SegmentBytes)
			if minKeepSegs < 8 {
				minKeepSegs = 8
			}
			canSpillSegs := len(e.vramSegs) - minKeepSegs
			if wantSegs > canSpillSegs {
				wantSegs = canSpillSegs
			}
			// Strictly avoid dropping any experts to SSD: require ample SysRAM for every spilled segment.
			sysKeepBytes := e.elasticSysRAMKeepMiB << 20
			ramAvail := ReadMemAvailableBytes()
			ramSafety := sysKeepBytes + (1 << 30)
			if ramAvail <= ramSafety {
				wantSegs = 0
			} else if maxByRAM := int((ramAvail - ramSafety) / SegmentBytes); wantSegs > maxByRAM {
				wantSegs = maxByRAM
			}
			spilledSegs := 0
			if wantSegs > 0 {
				e.prepareElasticOpLocked()
				for i := 0; i < wantSegs; i++ {
					sp, sd, errSp := e.shrinkTailVRAMSegmentLocked(e.elasticSysRAMKeepMiB)
					if errSp != nil {
						break
					}
					spilledSegs++
					_ = sp
					if sd > 0 {
						// Stop immediately if SysRAM tightened unexpectedly
						break
					}
				}
				if spilledSegs > 0 {
					e.pfAutoSpilledSegs += spilledSegs
					e.refreshTierMetricsLocked()
					e.syncAllExpertTable()
					needRing = e.Metrics.VRAMExpertCount < totalExps
					didAutoSpill = true
				}
			}
			e.elasticMu.Unlock()
			if spilledSegs > 0 {
				availAfter := queryAvailVRAM()
				availEst := availVRAM + uint64(spilledSegs)*SegmentBytes
				if availAfter > availEst {
					availVRAM = availAfter
				} else {
					availVRAM = availEst
				}
			}
		}
	}

	// Allocate 256-slot (128+128 double-buffered, ~640 MiB -> only 2 OffVRAM batches/layer, 100% overlapped with MoE_VRAM!)
	// ReBAR ring sized to exact max off-VRAM expert bytes, while strictly preserving Workspace headroom!
	ringMargin := uint64(384 << 20)
	if didAutoSpill && keepReserve > ringMargin {
		ringMargin = keepReserve
	}
	if ps.ring == nil && e.Metrics.VRAMExpertCount < totalExps {
		if wantBigRing {
			ps.ringAutoUpgraded = true
		}
		// Reserve room for workspace + margin so ring never starves workspace!
		wsReserve := estWS(desiredT)
		if didAutoSpill {
			wsReserve = estWS(spillTargetT)
		} else if fullWS := estWS(prefill.DefaultChunkTokens); !e.ownRegionShed && availVRAM > fullWS+(512<<20) {
			wsReserve = fullWS
		}
		ringSlots := 32
		if !e.ownRegionShed {
			for _, cand := range []int{384, 320, 256, 192, 128, 64, 32} {
				if cand > wantRingSlots && wantRingSlots >= 128 {
					continue
				}
				if availVRAM >= wsReserve+uint64(cand)*maxSlotBytes+ringMargin {
					ringSlots = cand
					break
				}
			}
		}
		ring, err := prefill.NewReBARExpertRingSized(e.hsaCtx, ringSlots, maxSlotBytes)
		if err != nil && ringSlots > 128 {
			ring, err = prefill.NewReBARExpertRingSized(e.hsaCtx, 128, maxSlotBytes)
		}
		if err != nil && ringSlots > 32 {
			ring, err = prefill.NewReBARExpertRingSized(e.hsaCtx, 32, maxSlotBytes)
		}
		if err != nil {
			return nil, fmt.Errorf("alloc prefill ReBAR ring: %w", err)
		}
		e.elasticMu.Lock()
		ps.ring = ring
		e.elasticMu.Unlock()
		ringBytes := uint64(ring.NumSlots()) * ring.SlotBytes()
		if availVRAM > ringBytes {
			availVRAM -= ringBytes
		}
	}

	targetT := desiredT
	if didAutoSpill && targetT > spillTargetT {
		targetT = spillTargetT
	}
	// Avoid repeated ~140 ms VRAM+pinned workspace reallocations when prompts grow from 8K..16K -> 24K+
	// (only when no auto-spill was needed; under auto-spill, keep exact spillTargetT to avoid over-spilling!).
	if !e.ownRegionShed && !didAutoSpill && e.keepVRAMMiB > 0 && targetT >= 12288 && targetT < 16384 {
		targetT = 16384
	}
	// Avoid repeated ~140 ms VRAM+pinned workspace reallocations when prompts grow from 2K -> 4K -> 18K:
	// if full 20K workspace fits comfortably with headroom (requiring 1.5 GiB reserve on >=256K sessions so
	// 1M KVPrefillStage + QSAScores + RFull never trigger AMDGPU TTM GTT spillover!), allocate it once!
	if !e.ownRegionShed && !didAutoSpill && targetT >= 2048 && targetT < prefill.DefaultChunkTokens {
		preSnapTarget := prefill.DefaultChunkTokens
		preSnapReserve := uint64(512 << 20)
		if e.maxCtx >= 262144 {
			// On >=256K sessions, snap 16K..18K requests to 18432 (not 20480) so 18K bulk turns stay 1-chunk
			// while keeping >=1024 MiB VRAM headroom for 1M QSAScores + idxPoolS8Buf + SealKV staging
			// (zero AMDGPU TTM GTT spillover on VRAM expert segments!).
			if targetT >= 12288 && targetT < 18432 {
				preSnapTarget = 18432
				preSnapReserve = 1024 << 20
			} else {
				preSnapReserve = 1792 << 20
			}
		}
		if fullWS := estWS(preSnapTarget); availVRAM > fullWS+preSnapReserve {
			targetT = preSnapTarget
		}
	}
	// While own_region is shed under VRAM pressure (Spec 7.2), cap Prefill workspace to minimal 256-token chunk
	// until Tier 1 VRAM Expert Cache has fully recovered!
	if e.ownRegionShed && targetT > 256 {
		targetT = 256
	}
	wsMargin := uint64(256 << 20)
	if didAutoSpill && keepReserve > wsMargin {
		wsMargin = keepReserve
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
	if targetT < 256 {
		targetT = 256
	}
	ws, err := prefill.NewWorkspaceWithExtraBuf10K(e.hsaCtx, targetT, extraBuf10K)
	if err != nil {
		// Step down gracefully (12K -> 8K -> 4K -> 2K -> 1K -> 256) instead of collapsing straight to 256!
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
			return nil, fmt.Errorf("alloc prefill workspace: %w", err)
		}
	}
	e.elasticMu.Lock()
	ps.ws = ws
	ps.wsCapped = targetT < desiredT
	e.elasticMu.Unlock()
	return ps, nil
}

func (e *Engine) cmdQuantBlk256S8(cb *hsa.PM4Recorder, ps *prefillState, srcF32BDA, dstS8BDA, dstScBDA uint64, rows, cols int) {
	pc := isa.QuantPushConst{
		SrcAddr: srcF32BDA, DstAddr: dstS8BDA, ScaleAddr: dstScBDA,
		Rows: uint32(rows), Cols: uint32(cols),
	}
	gy := uint32(rows)
	gz := uint32(1)
	if gy > 32768 {
		gy = 32768
		gz = uint32((rows + 32767) / 32768)
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pQuantBlk256S8, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), uint32(cols/256), gy, gz)
}

func (e *Engine) cmdQuantBlk256F16ToS8(cb *hsa.PM4Recorder, ps *prefillState, srcF16BDA, dstS8BDA, dstScBDA uint64, rows, cols int) {
	pc := isa.QuantPushConst{
		SrcAddr: srcF16BDA, DstAddr: dstS8BDA, ScaleAddr: dstScBDA,
		Rows: uint32(rows), Cols: uint32(cols),
	}
	gy := uint32(rows)
	gz := uint32(1)
	if gy > 32768 {
		gy = 32768
		gz = uint32((rows + 32767) / 32768)
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pQuantBlk256F16S8, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), uint32(cols/256), gy, gz)
}

func (e *Engine) cmdDequantBF16F16Safe(cb *hsa.PM4Recorder, ps *prefillState, srcBF16BDA, dstF16BDA uint64, rows, cols int) {
	total := rows * cols
	const maxElems = 8 << 20
	for off := 0; off < total; off += maxElems {
		n := total - off
		if n > maxElems {
			n = maxElems
		}
		pc := isa.QuantPushConst{
			SrcAddr: srcBF16BDA + uint64(off)*2,
			DstAddr: dstF16BDA + uint64(off)*2,
			Rows:    1,
			Cols:    uint32(n),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantBF16F16, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), uint32((n+255)/256), 1, 1)
	}
}

// cmdPrefillDenseFP16F16X dispatches Y[T, N] = W_FP16[N, K] @ X_FP16[T, K] using software-pipelined 128x128x32 FP16 CoopMatrix!
func (e *Engine) cmdPrefillDenseFP16F16X(cb *hsa.PM4Recorder, ps *prefillState, gt gpuTensor, xF16BDA, yBDA, y2BDA uint64, T int, flags uint32) {
	ws := ps.ws
	switch gt.typ {
	case gguf.TypeF32:
		totalV4 := (gt.rows * gt.cols) / 4
		pcC := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: ws.WFP16.Addr, Rows: gt.rows, Cols: gt.cols}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pConvF16, unsafe.Pointer(&pcC), uint64(uint32(unsafe.Sizeof(pcC))), (totalV4+127)/128, 1, 1)
	case gguf.TypeBF16:
		e.cmdDequantBF16F16Safe(cb, ps, gt.bda, ws.WFP16.Addr, int(gt.rows), int(gt.cols))
	case gguf.TypeQ8_0:
		pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: ws.WFP16.Addr, Rows: gt.rows, Cols: gt.cols}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ8FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.rows, 1, 1)
	default:
		pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: ws.WFP16.Addr, Rows: gt.rows, Cols: gt.cols}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ6FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.cols/256, gt.rows, 1)
	}
	e.hsaCtx.RecordBarrierCompute(cb)
	pcG := isa.PrefillGemmF16XPushConst{
		XAddr: xF16BDA, WAddr: ws.WFP16.Addr, YAddr: yBDA, Y2Addr: y2BDA,
		M: uint32(T), N: gt.rows, K: gt.cols, GScale: 1.0, Flags: flags,
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F16XFast, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), (gt.rows+127)/128, uint32((T+127)/128), 1)
	e.hsaCtx.RecordBarrierCompute(cb)
}

// cmdPrefillDenseFP16 dispatches Y[T, N] = W[N, K] @ X[T, K] in exact 10-bit FP16 CoopMatrix (used for F32-X small gates/ffnDownShexp).
func (e *Engine) cmdPrefillDenseFP16(cb *hsa.PM4Recorder, ps *prefillState, gt gpuTensor, xF32BDA, yBDA uint64, T int, flags uint32) {
	ws := ps.ws
	switch gt.typ {
	case gguf.TypeQ8_0, gguf.TypeQ6_K, gguf.TypeBF16:
		if gt.typ == gguf.TypeBF16 {
			e.cmdDequantBF16F16Safe(cb, ps, gt.bda, ws.WFP16.Addr, int(gt.rows), int(gt.cols))
		} else {
			pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: ws.WFP16.Addr, Rows: gt.rows, Cols: gt.cols}
			if gt.typ == gguf.TypeQ8_0 {
				_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ8FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.rows, 1, 1)
			} else {
				_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ6FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.cols/256, gt.rows, 1)
			}
		}
		e.hsaCtx.RecordBarrierCompute(cb)
		pcG := isa.PrefillGemmPushConst{
			XAddr: xF32BDA, WAddr: ws.WFP16.Addr, YAddr: yBDA,
			M: uint32(T), N: gt.rows, K: gt.cols, Scale: 1.0, Flags: flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F16X, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), (gt.rows+127)/128, uint32((T+127)/128), 1)
		e.hsaCtx.RecordBarrierCompute(cb)
	case gguf.TypeF32:
		pcG := isa.PrefillGemmPushConst{
			XAddr: xF32BDA, WAddr: gt.bda, YAddr: yBDA,
			M: uint32(T), N: gt.rows, K: gt.cols, Scale: 1.0, Flags: flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F32W, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), (gt.rows+127)/128, uint32((T+127)/128), 1)
		e.hsaCtx.RecordBarrierCompute(cb)
	}
}

// cmdPrefillDenseS8 dispatches Y[T, N] = W[N, K] @ X[T, K] using 396-TOPS 128x128 S8xS8->S32 CoopMatrix (Q8_0/Q6_K)
// or exact FP16 CoopMatrix (for BF16/F32 tensors). kBlock: 0 (per-row), 256 (per-256), or 512 (per-512).
func (e *Engine) cmdPrefillDenseS8(cb *hsa.PM4Recorder, ps *prefillState, gt gpuTensor, xF32BDA, xS8BDA, xScBDA, yBDA uint64, T int, flags uint32, kBlock uint32) {
	if !e.optInFast && xF32BDA != 0 {
		// OPTIN=0: exact FP16 CoopMatrix on FP16 ws.X activations (zero S8 activation quantization!)
		e.cmdPrefillDenseFP16F16X(cb, ps, gt, xF32BDA, yBDA, 0, T, flags)
		return
	}
	ws := ps.ws
	switch gt.typ {
	case gguf.TypeQ8_0, gguf.TypeQ6_K:
		wS8BDA := ws.WFP16.Addr
		wScBDA := wS8BDA + align64(uint64(gt.rows)*uint64(gt.cols))
		pcDQ := isa.QuantPushConst{
			SrcAddr:   gt.bda,
			DstAddr:   wS8BDA,
			ScaleAddr: wScBDA,
			Rows:      gt.rows,
			Cols:      gt.cols,
		}
		if gt.typ == gguf.TypeQ8_0 {
			_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ8S8256, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.cols/256, gt.rows, 1)
		} else {
			_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ6S8256, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.cols/256, gt.rows, 1)
		}
		e.hsaCtx.RecordBarrierCompute(cb)

		pcG := isa.PrefillGemmPushConst{
			XAddr:      xS8BDA,
			WAddr:      wS8BDA,
			YAddr:      yBDA,
			XScaleAddr: xScBDA,
			WScaleAddr: wScBDA,
			M:          uint32(T),
			N:          gt.rows,
			K:          gt.cols,
			Scale:      1.0,
			Flags:      flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmS8256, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), (gt.rows+127)/128, uint32((T+127)/128), 1)
		e.hsaCtx.RecordBarrierCompute(cb)

	case gguf.TypeBF16:
		// Tiny precision-sensitive BF16 gates (hc_*_inject, ssmAlpha/Beta, idxQ/K): exact 10-bit FP16 CoopMatrix!
		// Convert W BF16 -> FP16 into ws.WFP16, and X F32 -> FP16 into the upper half of ws.WFP16 (or run FP16F32W)!
		//Wait: check if X FP16 fits after W FP16 in ws.WFP16 (60 MiB): for K=2560, T*2560*2 <= 100 MiB (>60 MiB at 20K!).
		// Instead, convert W BF16 -> F32? Even simpler: keep a small FP16 path using ws.WFP16 for W and X directly via GemmFP16F16X when X is small,
		// OR pass X F32 directly! Wait: GemmFP16CoopShader (F32 X, FP16 W) already exists in kernels_prefill_gemm.go!
		e.cmdDequantBF16F16Safe(cb, ps, gt.bda, ws.WFP16.Addr, int(gt.rows), int(gt.cols))
		e.hsaCtx.RecordBarrierCompute(cb)
		pcG := isa.PrefillGemmPushConst{
			XAddr: xF32BDA,
			WAddr: ws.WFP16.Addr,
			YAddr: yBDA,
			M:     uint32(T),
			N:     gt.rows,
			K:     gt.cols,
			Scale: 1.0,
			Flags: flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F16X, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), (gt.rows+127)/128, uint32((T+127)/128), 1)
		e.hsaCtx.RecordBarrierCompute(cb)

	case gguf.TypeF32:
		pcG := isa.PrefillGemmPushConst{
			XAddr: xF32BDA,
			WAddr: gt.bda,
			YAddr: yBDA,
			M:     uint32(T),
			N:     gt.rows,
			K:     gt.cols,
			Scale: 1.0,
			Flags: flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F32W, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), (gt.rows+127)/128, uint32((T+127)/128), 1)
		e.hsaCtx.RecordBarrierCompute(cb)
	}
}

type moeFusedHCParams struct {
	normBDA   uint64
	espAddr   uint64
	espSc     float32
	espAdd    bool
	useQ16In  bool
	useQ16Out bool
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

func (e *Engine) cmdPrefillHCRead(cb *hsa.PM4Recorder, ps *prefillState, T int, normBDA uint64, down, up, inj gpuTensor, hasPrev, useQ16In, useQ16Out, prevIsQ16, prevIsF16, skipHCWriteNorm bool, espLayer int, espOn bool, s8Block uint32) {
	cfg := &e.Cfg
	ws := ps.ws

	if !skipHCWriteNorm {
		var flags uint32 = 2 | 64 // bit 1: DoNorm=1, bit 6: XNOut as packed FP16 (2x less DRAM!)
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
		if prevIsF16 {
			flags |= 256
		}
		var espAddr uint64
		var espSc float32
		if espOn && e.espLoaded && espLayer >= 0 && espLayer < cfg.BlockCount && e.espDirs[espLayer] != 0 {
			espAddr = e.espDirs[espLayer]
			espSc = e.espScales[espLayer]
			flags |= 32
			if e.espModeAdd {
				flags |= 128
			}
		}
		prevAddr := ws.PrevOut.Addr
		if prevIsQ16 {
			prevAddr = ws.DmQ16.Addr
		}

		// 1. Fused HC Write + In-Register ESP + Q16/F32 writeback + RMSNorm -> Buf10K (XN [T, 10240])
		// Because RQ16 + RQ16Scale are aliased in-place inside RFull (saves 425 MiB at 20K!),
		// the two format transition layers (Layer 1 F32->Q16 and Layer 40 Q16->F32) stage output to a free scratch buffer
		// (Buf6K for F32->Q16, Buf12K for Q16->F32) and copy back to RFull with zero race hazard!
		rFullAddr := ws.RFull.Addr
		rq16Addr := ws.RQ16BDA
		rq16ScAddr := ws.RQ16ScaleBDA
		f32ToQ16 := (!useQ16In && useQ16Out)
		q16ToF32 := (useQ16In && !useQ16Out)
		if f32ToQ16 {
			rq16Addr = ws.Buf6K.Addr
			rq16ScAddr = ws.Buf6K.Addr + align64(uint64(T)*uint64(cfg.HCD)*2)
		} else if q16ToF32 {
			rFullAddr = ws.Buf12K.Addr
		}
		pcHC := isa.PrefillHCWriteNormPushConst{
			RFullAddr:     rFullAddr,
			RQ16Addr:      rq16Addr,
			RQ16ScaleAddr: rq16ScAddr,
			PrevOutAddr:   prevAddr,
			PrevScAddr:    ws.DmQ16Scale.Addr,
			PrevInjAddr:   ws.PrevInj.Addr,
			NormWAddr:     normBDA,
			XNOutAddr:     ws.Buf10K.Addr,
			ESPDirAddr:    espAddr,
			ESPScale:      espSc,
			T:             uint32(T),
			Flags:         flags,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pHCWriteNormQ16, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), uint32(T), 1, 1)
		e.hsaCtx.RecordBarrierCompute(cb)
		if f32ToQ16 {
			e.cmdCopyBytes(cb, rq16Addr, ws.RQ16BDA, uint64(T)*uint64(cfg.HCD)*2)
			e.cmdCopyBytes(cb, rq16ScAddr, ws.RQ16ScaleBDA, uint64(T)*uint64(cfg.HCD/32)*4)
			e.hsaCtx.RecordBarrierCompute(cb)
		} else if q16ToF32 {
			e.cmdCopyBytes(cb, rFullAddr, ws.RFull.Addr, uint64(T)*uint64(cfg.HCD)*4)
			e.hsaCtx.RecordBarrierCompute(cb)
		}
	}

	// Helper: dequantize BF16 / Q8_0 / Q6_K dense tensor to FP16 at dstBDA
	dequantToF16 := func(gt gpuTensor, dstBDA uint64) {
		if gt.typ == gguf.TypeBF16 {
			e.cmdDequantBF16F16Safe(cb, ps, gt.bda, dstBDA, int(gt.rows), int(gt.cols))
		} else {
			pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: dstBDA, Rows: gt.rows, Cols: gt.cols}
			if gt.typ == gguf.TypeQ8_0 {
				_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ8FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.rows, 1, 1)
			} else {
				_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ6FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.cols/256, gt.rows, 1)
			}
		}
	}

	// 2. Single-Read Fused HC Down (N=320 -> FP16 Lo) + HC Inject (N=4 -> F32 PrevInj): reads XN ONLY ONCE (-72 GB GDDR6 traffic!)
	// For small/medium T <= 1280, use FusedHCDownInjSmall (16M x 16N grid -> 80-1680 WGs instead of 2-27 WGs: 1.5x-8.4x faster!).
	if inj.bda != 0 {
		dequantToF16(down, ws.WFP16.Addr)
		dequantToF16(inj, ws.WFP16.Addr+uint64(down.rows)*uint64(down.cols)*2)
		e.hsaCtx.RecordBarrierCompute(cb)
		pcG := isa.PrefillGemmF16XPushConst{
			XAddr: ws.Buf10K.Addr, WAddr: ws.WFP16.Addr, YAddr: ws.Lo.Addr, Y2Addr: ws.PrevInj.Addr,
			M: uint32(T), N: down.rows + inj.rows, K: down.cols, GScale: 1.0, Flags: 8,
		}
		if T <= 1280 && ps.pHCDownInjSmall != nil {
			_ = e.hsaCtx.RecordDispatch(cb, ps.pHCDownInjSmall, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), uint32((T+15)/16), (pcG.N+15)/16, 1)
		} else {
			_ = e.hsaCtx.RecordDispatch(cb, ps.pHCDownInj, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), uint32((T+63)/64), 1, 1)
		}
		e.hsaCtx.RecordBarrierCompute(cb)
	} else {
		dequantToF16(down, ws.WFP16.Addr)
		e.hsaCtx.RecordBarrierCompute(cb)
		pcG := isa.PrefillGemmF16XPushConst{
			XAddr: ws.Buf10K.Addr, WAddr: ws.WFP16.Addr, YAddr: ws.Lo.Addr,
			M: uint32(T), N: down.rows, K: down.cols, GScale: 1.0, Flags: 0,
		}
		if T <= 1280 && ps.pHCDownInjSmall != nil {
			_ = e.hsaCtx.RecordDispatch(cb, ps.pHCDownInjSmall, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), uint32((T+15)/16), (pcG.N+15)/16, 1)
		} else {
			_ = e.hsaCtx.RecordDispatch(cb, ps.pHCDownInj, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), uint32((T+63)/64), 1, 1)
		}
		e.hsaCtx.RecordBarrierCompute(cb)
	}

	// 3. FUSED HC Up + MixUp + Per-256 S8 Quantization!
	dequantToF16(up, ws.WFP16.Addr)
	e.hsaCtx.RecordBarrierCompute(cb)
	xS8BDA := ws.XFP16.Addr
	xScBDA := xS8BDA + align64(uint64(T)*uint64(cfg.D))
	pcUpMix := isa.FusedHCUpMixQuant256PushConst{
		LoAddr: ws.Lo.Addr, WUpAddr: ws.WFP16.Addr, XNF16Addr: ws.Buf10K.Addr,
		XOutAddr: ws.X.Addr, XS8Addr: xS8BDA, XScaleAddr: xScBDA, T: uint32(T),
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pHCUpMixQ256, unsafe.Pointer(&pcUpMix), uint64(uint32(unsafe.Sizeof(pcUpMix))), uint32(cfg.D/256), uint32((T+127)/128), 1)
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) cmdCopyBytes(cb *hsa.PM4Recorder, srcBDA, dstBDA uint64, numBytes uint64) {
	e.cmdCopyBytesMaxWGs(cb, srcBDA, dstBDA, numBytes, 512)
}

func (e *Engine) cmdCopyBytesMaxWGs(cb *hsa.PM4Recorder, srcBDA, dstBDA uint64, numBytes uint64, maxWGs uint32) {
	nVec4 := uint32((numBytes + 15) / 16)
	if nVec4 == 0 {
		return
	}
	wgs := (nVec4 + 255) / 256
	if wgs > maxWGs {
		wgs = maxWGs
	}
	pc := isa.CopyVec4PushConst{SrcAddr: srcBDA, DstAddr: dstBDA, Count: nVec4, Stride: wgs * 256}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeCopyVec4, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), wgs, 1, 1)
}

func (e *Engine) cmdSwiGLUSafe(cb *hsa.PM4Recorder, gateBDA, upBDA, outBDA uint64, totalElems int) {
	// Dispatch in chunks of <= 1M elems (16K WGs) so workgroupCountX always stays strictly <= 65535.
	const maxChunkElems = 1 << 20
	for off := 0; off < totalElems; off += maxChunkElems {
		n := totalElems - off
		if n > maxChunkElems {
			n = maxChunkElems
		}
		byteOff := uint64(off) * 4
		pc := isa.ElemPushConst{
			AAddr: gateBDA + byteOff,
			BAddr: upBDA + byteOff,
			CAddr: outBDA + byteOff,
			Count: uint32(n),
		}
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeSwiGLU, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), uint32((n+63)/64), 1, 1)
	}
}

type pleCompactRes struct {
	staged *iouring.CompactPLESetResult
	err    error
}

func (r *pleCompactRes) release() {
	if r != nil && r.staged != nil {
		r.staged.Release()
		r.staged = nil
	}
}

// shouldAllowPLEHeadStart decides whether to split Chunk 0 into a smaller head-start chunk to hide cold
// BF16 PLE SSD I/O behind ensurePrefillReady(). Samples up to 512 positions in the hot slab cache via
// zero-copy EstimateHitRate (~0.02 ms); when hit rate >= 70% (warm or preloaded cache), head-start is
// bypassed so 32K/64K prompts run in minimal balanced chunks instead of paying an extra MoE weight pass!
func (e *Engine) shouldAllowPLEHeadStart(pleToks []int32, baseOff, totalTokens, predMax int) bool {
	hasPLE := e.Cfg.PLELayer < e.Cfg.BlockCount && e.layers[e.Cfg.PLELayer].hasPLE && e.pleReader != nil
	if !hasPLE || e.pleType != gguf.TypeBF16 || totalTokens <= predMax {
		return false
	}
	wsWarmForPrompt := e.pf != nil && e.pf.ws != nil && e.pf.ws.MaxTokens() >= totalTokens
	if wsWarmForPrompt {
		return false
	}
	if sc := e.pleReader.SlabCache(); sc != nil {
		probeLen := totalTokens
		if probeLen > predMax {
			probeLen = predMax
		}
		if probeLen > 0 && baseOff+probeLen <= len(pleToks) {
			step := probeLen / 512
			if step < 1 {
				step = 1
			}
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

// startPLECompactRead launches an asynchronous 8-row-set deduplicated PLE hot-cache + O_DIRECT io_uring read
// into a reusable off-heap staging buffer with compact [T*2] set indices for T tokens starting at baseOff
// inside the immutable pleToks slice (which includes up to 2 preceding history tokens so pleHashKeys matches
// st.Tokens identically with zero data races).
func (e *Engine) startPLECompactRead(pleToks []int32, baseOff, T int) chan pleCompactRes {
	ch := make(chan pleCompactRes, 1)
	go func() {
		keys2 := make([]uint64, T)
		keys3 := make([]uint64, T)
		for t := 0; t < T; t++ {
			keys2[t], keys3[t] = e.pleHashKeys(pleToks, baseOff+t)
		}
		staged, err := e.pleReader.ReadSetsCompactStaged(keys2, keys3, e.Cfg.PLEHeadSizes, e.Cfg.PLEHeadOffsets)
		ch <- pleCompactRes{staged: staged, err: err}
	}()
	return ch
}

// PrefillChunk executes an arbitrary-length prompt token slice through the Phase 5 CoopMatrix Prefill pipeline:
//   - Balanced chunking (up to 20,480 tokens/chunk when VRAM permits),
//   - INT8 Per-Row (XCACHE) + Per-256-Block (K=6144) Dense CoopMatrix GEMM + BF16 Router protection,
//   - FP8 E4M3 MoE Bucket CoopMatrix GEMM with 12-thread CPU->ReBAR streaming ring overlap,
//   - Per-32-col 15-bit Q16 residual/MoE compression (layers 1..39) + In-Register ESP steering (layers 4..44),
//   - Compact deduplicated 4-ring O_DIRECT io_uring PLE -> GPU IQ4_NL decode,
//   - Register-resident 512-thread GDN Chunk Scan,
//   - GPU QSA Block Scorer + 2-Pass Top-K (0-ULP short-circuit <= 2051) + 12:1 GQA INT8/UINT8 CoopMatrix Attention.
//
// Returns final token logits [VocabSize] when computeLastLogits == true, and populates st.LastR[:HCD] (plus MTP KV when enabled).
// planPrefillSpans partitions totalTokens into 4-token-aligned chunks <= maxChunk.
// When slow disk-backed BF16 PLE is cold-starting without a pre-sized workspace, uses a head-start
// chunk 0 so chunk 0's PLE read hides behind ensurePrefillReady() and chunk 0's GPU execution hides
// chunk 1's PLE read. When the prompt already fits in 1 chunk on a warm workspace (or fast IQ4_NL/Q8_0 PLE),
// avoids splitting into an extra chunk so MoE 48-layer weights & ReBAR PCIe streaming run ONLY ONCE!
func planPrefillSpans(totalTokens, maxChunk int, allowHeadStart bool) []prefill.ChunkSpan {
	if !allowHeadStart || totalTokens < 6144 || maxChunk < 4096 {
		return prefill.PlanChunks(totalTokens, maxChunk)
	}
	// Never add an extra chunk on multi-chunk prompts unless strictly hiding cold BF16 PLE startup.
	var head0 int
	switch {
	case totalTokens < 12288:
		head0 = 2048
	case totalTokens < 24576:
		head0 = 6144
	default:
		if maxChunk >= 8192 {
			head0 = 8192
		} else {
			head0 = 4096
		}
	}
	if head0 >= totalTokens || totalTokens-head0 < 2048 {
		return prefill.PlanChunks(totalTokens, maxChunk)
	}
	out := make([]prefill.ChunkSpan, 0, 1+(totalTokens-head0+maxChunk-1)/maxChunk)
	out = append(out, prefill.ChunkSpan{Start: 0, End: head0})
	tail := prefill.PlanChunks(totalTokens-head0, maxChunk)
	for _, sp := range tail {
		out = append(out, prefill.ChunkSpan{Start: head0 + sp.Start, End: head0 + sp.End})
	}
	return out
}

func (e *Engine) PrefillChunk(st *SessionState, tokens []int32, computeLastLogits bool, espOn bool) ([]float32, error) {
	if err := e.waitPendingCommit(); err != nil {
		return nil, err
	}
	if e.adapt != nil {
		e.adapt.FlushPending(e)
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("PrefillChunk: empty tokens")
	}
	st.kvPromoteStep = 0
	// Priority 3: Head-align st.Pos to CompressRatio (4-token) boundary on long-context incremental
	// prefills so gpuIdxAligned stays true (enabling GPU INT8 Coarse-to-Fine Indexer, Queue-2 KVPageScatter
	// async overlap, and Hot-Page Selective Staging instead of falling back to CPU Indexer + FP32 brute-force).
	if e.Cfg.CompressRatio > 1 && st.Pos > 0 {
		headRem := (e.Cfg.CompressRatio - st.Pos%e.Cfg.CompressRatio) % e.Cfg.CompressRatio
		if headRem > 0 && len(tokens) >= 64 && len(tokens) > headRem && (st.Pos+len(tokens)) > (e.Cfg.IdxTopK+e.Cfg.CompressRatio-1) {
			var prevLastR []float32
			if e.mtp != nil && !e.disableSpeculative && len(st.LastR) >= e.Cfg.HCD {
				prevLastR = make([]float32, e.Cfg.HCD)
				copy(prevLastR, st.LastR[:e.Cfg.HCD])
			}
			headBasePos := st.Pos
			headPart := tokens[:headRem]
			if _, err := e.ForwardBatch(st, headPart, false, espOn, true); err != nil {
				return nil, fmt.Errorf("PrefillChunk head-align (%d tokens): %w", headRem, err)
			}
			if err := e.waitPendingCommit(); err != nil {
				return nil, err
			}
			if e.mtp != nil && !e.disableSpeculative {
				if len(e.mtp.pendToks) > 0 {
					_ = e.mtp.FlushPendingKV()
				}
				if len(prevLastR) == e.Cfg.HCD && headBasePos > 0 {
					_ = e.mtp.PopulateKV(headPart[0], prevLastR, headBasePos-1)
				}
				if headRem > 1 {
					_ = e.mtp.PopulateKVBatch(headPart[1:], st.LastR[:(headRem-1)*e.Cfg.HCD], headBasePos)
				}
			}
			if headRem > 1 {
				copy(st.LastR[:e.Cfg.HCD], st.LastR[(headRem-1)*e.Cfg.HCD:headRem*e.Cfg.HCD])
			}
			tokens = tokens[headRem:]
		}
	}
	// Build an immutable token slice with up to 2 preceding history tokens so PLE n-gram hashing
	// can safely prefetch chunk 0 during ensurePrefillReady() and pipeline chunk i+1 during chunk i's
	// Layers 2..47 (~2.8s GPU compute completely hides ~1.0s BF16 PLE O_DIRECT NVMe read!).
	hasPLE := e.Cfg.PLELayer < e.Cfg.BlockCount && e.layers[e.Cfg.PLELayer].hasPLE && e.pleReader != nil
	var pleToks []int32
	plePrefixLen := 0
	var preChunk0Ch chan pleCompactRes
	preChunk0Len := 0
	predMax := 18432
	if e.pf != nil && e.pf.ws != nil && e.pf.ws.MaxTokens() > predMax {
		predMax = e.pf.ws.MaxTokens()
	}
	if st.residentCells >= 512 && predMax > st.residentCells-4 {
		predMax = ((st.residentCells - 4) / 4) * 4
		if predMax < 256 {
			predMax = 256
		}
	}
	if hasPLE {
		plePrefixLen = len(st.Tokens)
		if plePrefixLen > 2 {
			plePrefixLen = 2
		}
		pleToks = make([]int32, plePrefixLen+len(tokens))
		if plePrefixLen > 0 {
			copy(pleToks[:plePrefixLen], st.Tokens[len(st.Tokens)-plePrefixLen:])
		}
		copy(pleToks[plePrefixLen:], tokens)
	}
	// Adaptively enable head-start chunk splitting ONLY when cold disk-backed BF16 PLE would otherwise stall
	// startup (workspace not yet sized AND sampled PLE cache hit rate < 70%). On warm/preloaded caches,
	// compact IQ4_NL/Q8_0 PLE, or ongoing continuations (st.Pos > 0 && len(tokens) <= 24576), keeping
	// balanced chunks avoids extra MoE 48-layer passes and keeps SealKV 2-tier staging capacity intact!
	allowHeadStart := !(st.Pos > 0 && len(tokens) <= 24576) && e.shouldAllowPLEHeadStart(pleToks, plePrefixLen, len(tokens), predMax)
	predSpans := planPrefillSpans(len(tokens), predMax, allowHeadStart)
	needWSTokens := len(tokens)
	if len(predSpans) > 0 {
		maxSpan := 0
		for _, sp := range predSpans {
			if d := sp.End - sp.Start; d > maxSpan {
				maxSpan = d
			}
		}
		if maxSpan > 0 && maxSpan < needWSTokens {
			needWSTokens = maxSpan
		}
	}
	// Ensure high-context (>600K) SealKV continuations allocate at least a 16K workspace so 2-tier
	// Stage-1 (Buf10K) + Stage-2 (Buf12K free tail) covers all 245K-262K pages on V5Rot + INT8Rot
	// instead of collapsing to 10x 2K chunks on V5_4_2 + FP16Rot!
	if e.kvQuant.IsSealKV() && e.optInFast && e.sealUseINT8Rot() && len(tokens) >= 2048 && (st.Pos+len(tokens)+3)/4 > 150000 {
		floorT := 16384
		if predMax < floorT {
			floorT = predMax
		}
		if needWSTokens < floorT {
			needWSTokens = floorT
		}
	}
	if hasPLE && len(predSpans) > 0 {
		preChunk0Len = predSpans[0].End - predSpans[0].Start
		preChunk0Ch = e.startPLECompactRead(pleToks, plePrefixLen, preChunk0Len)
	}
	var curPLECh chan pleCompactRes
	defer func() {
		if preChunk0Ch != nil {
			r := <-preChunk0Ch
			r.release()
		}
		if curPLECh != nil {
			r := <-curPLECh
			r.release()
		}
	}()

	var tReady time.Time
	if e.ProfilePrefill != nil {
		tReady = time.Now()
	}
	prevSpilled := e.pfAutoSpilledSegs
	ps, err := e.ensurePrefillReady(needWSTokens)
	if err != nil {
		return nil, err
	}
	if e.ProfilePrefill != nil {
		e.ProfilePrefill.ReadyMS += float64(time.Since(tReady).Microseconds()) / 1000.0
		if d := e.pfAutoSpilledSegs - prevSpilled; d > 0 {
			e.ProfilePrefill.SpillSegs += d
		}
	}
	maxChunk := ps.ws.MaxTokens()
	if st.residentCells >= 512 && maxChunk > st.residentCells-4 {
		maxChunk = ((st.residentCells - 4) / 4) * 4
		if maxChunk < 256 {
			maxChunk = 256
		}
	}
	spans := planPrefillSpans(len(tokens), maxChunk, allowHeadStart)
	if e.kvQuant.IsSealKV() && e.optInFast && e.sealUseINT8Rot() && ps.ws.Buf10K != nil && ps.ws.Buf12K != nil {
		// Exact dynamic Stage-1 (ws.Buf10K) + Stage-2 (max of ws.Buf12K free tail / ws.Buf6K free tail)
		// capacity guard: keeps full chunks all the way up to ~800K-1M (zero splits on 960K+18K at wsMaxT=18K!),
		// and above that only splits individual chunks down to the largest sub-chunk that keeps 100% 396-TOPS V5Rot!
		lay8 := KVQuantINT8.pageLayout()
		pb8 := lay8.kBytes + lay8.vBytes + lay8.kScBytes + lay8.vScBytes
		cap1 := int((ps.ws.Buf10K.Size - 256) / pb8)
		qFullStride := uint64(e.Cfg.NHead*2*e.Cfg.HeadDim) * 4
		sealStageCapPages := func(chunkT int) int {
			s2Bytes := uint64(0)
			qEnd := align64(uint64(chunkT) * qFullStride)
			if ps.ws.Buf12K.Size > qEnd+256 {
				s2Bytes = ps.ws.Buf12K.Size - qEnd
			}
			if ps.ws.Buf6K != nil {
				selOff := align64(uint64(chunkT)*uint64(e.Cfg.NHead*e.Cfg.HeadDim)) + align64(uint64(chunkT)*uint64(e.Cfg.NHead)*4)
				selNeed := align64(uint64(chunkT)*prefill.QSASelStride*4) + align64(uint64(chunkT)*4)
				if ps.ws.Buf6K.Size > selOff+selNeed+256 {
					if b6 := ps.ws.Buf6K.Size - (selOff + selNeed); b6 > s2Bytes {
						s2Bytes = b6
					}
				}
			}
			if ps.ws.QSAScores != nil && ps.ws.QSAScores.Size > s2Bytes {
				s2Bytes = ps.ws.QSAScores.Size
			}
			cap2 := 0
			if s2Bytes > 256 {
				cap2 = int((s2Bytes - 256) / pb8)
			}
			return cap1 + cap2
		}
		needResplit := false
		for _, sp := range spans {
			if (st.Pos+sp.End+3)/4 > sealStageCapPages(sp.End-sp.Start) {
				needResplit = true
				break
			}
		}
		if needResplit {
			var splitSpans []prefill.ChunkSpan
			for _, sp := range spans {
				spLen := sp.End - sp.Start
				endPages := (st.Pos + sp.End + 3) / 4
				if endPages <= sealStageCapPages(spLen) || spLen <= 2048 || endPages > sealStageCapPages(2048) {
					splitSpans = append(splitSpans, sp)
					continue
				}
				maxSub := spLen
				for maxSub > 2048 && endPages > sealStageCapPages(maxSub) {
					maxSub -= 256
				}
				if maxSub < 2048 {
					maxSub = 2048
				}
				nSub := (spLen + maxSub - 1) / maxSub
				base := sp.Start
				for k := 0; k < nSub; k++ {
					rem := sp.End - base
					sub := (rem + (nSub - k) - 1) / (nSub - k)
					if k < nSub-1 {
						sub = (sub + 3) &^ 3
					}
					if sub > rem {
						sub = rem
					}
					splitSpans = append(splitSpans, prefill.ChunkSpan{Start: base, End: base + sub})
					base += sub
				}
			}
			spans = splitSpans
		}
	}
	if hasPLE && len(spans) > 0 {
		ch0Len := spans[0].End - spans[0].Start
		if preChunk0Ch != nil && preChunk0Len == ch0Len {
			curPLECh = preChunk0Ch
			preChunk0Ch = nil
		} else {
			if preChunk0Ch != nil {
				r := <-preChunk0Ch
				r.release()
				preChunk0Ch = nil
			}
			curPLECh = e.startPLECompactRead(pleToks, plePrefixLen+spans[0].Start, ch0Len)
		}
	}
	var lastLogits []float32
	lastCPBucket := 0
	if e.checkpointIntv > 0 {
		lastCPBucket = st.Pos / e.checkpointIntv
	}
	for ci, sp := range spans {
		if st.activeCtx != nil {
			if err := st.activeCtx.Err(); err != nil {
				return nil, err
			}
		}
		isLast := (ci == len(spans)-1)
		inPLE := curPLECh
		curPLECh = nil
		var onPLEConsumed func()
		if hasPLE && !isLast {
			nextSp := spans[ci+1]
			onPLEConsumed = func() {
				// Start chunk ci+1's PLE read immediately after chunk ci consumes its PLE at Layer 1,
				// overlapping 100% of NVMe O_DIRECT I/O with Layers 2..47 GPU execution!
				curPLECh = e.startPLECompactRead(pleToks, plePrefixLen+nextSp.Start, nextSp.End-nextSp.Start)
			}
		}
		lg, err := e.prefillSingleChunk(ps, st, tokens[sp.Start:sp.End], computeLastLogits && isLast, espOn, inPLE, onPLEConsumed)
		if err != nil {
			return nil, fmt.Errorf("PrefillChunk[%d:%d]: %w", sp.Start, sp.End, err)
		}
		if isLast {
			lastLogits = lg
		}
		// Proactively expand PLE hot cache slabs at large Prefill chunk boundaries when SysRAM has ample
		// headroom and eviction pressure is observed (works across all PLE quant types without idle ticks).
		if hasPLE && (len(spans) > 1 || sp.End-sp.Start >= 4096) {
			e.maybeGrowPLECacheOnDemand()
		}
		// Auto-save off-heap 16K prefix checkpoint whenever st.Pos crosses a checkpointIntv boundary!
		if e.checkpointIntv > 0 && !isLast {
			if curBucket := st.Pos / e.checkpointIntv; curBucket > lastCPBucket {
				_ = e.SaveCheckpoint(st)
				lastCPBucket = curBucket
			}
		}
	}
	if err := e.waitKVPrefetch(); err != nil {
		return nil, err
	}
	return lastLogits, nil
}

// usePrefillSDMA selects Dual Hardware SDMA vs CPU 16t ReBAR streaming.
// Default ("auto"): Dual SDMA for T <= 8192 (exposed PCIe regime: +13% on 4K, 3.7x WaveRedTableCPU)
// and CPU 16t for T > 8192 (100% hidden & 275W power-capped regime: 0 W GPU TDP theft).
// Override with SINFERENCE_PREFILL_SDMA=1 (always SDMA) or =0 (always CPU 16t).
func usePrefillSDMA(T int) bool {
	switch os.Getenv("SINFERENCE_PREFILL_SDMA") {
	case "0":
		return false
	case "1":
		return true
	default:
		return T <= 8192
	}
}

func (e *Engine) makePrefillExpertSource(eid int, loc *ExpertLoc) prefill.ExpertSource {
	src := prefill.ExpertSource{
		ExpertID: eid,
		GatePtr:  loc.PtrGate, UpPtr: loc.PtrUp, DownPtr: loc.PtrDown,
		GateSize: loc.GateSize, UpSize: loc.UpSize, DownSize: loc.DownSize,
	}
	if loc.Tier == TierRAM && loc.GTTBDAGate != 0 && loc.SegIdx >= 0 && loc.SegIdx < len(e.ramSegs) {
		seg := e.ramSegs[loc.SegIdx]
		src.GTTGatePtr = seg.GTTPtrOf(loc.PtrGate)
		src.GTTUpPtr = seg.GTTPtrOf(loc.PtrUp)
		src.GTTDownPtr = seg.GTTPtrOf(loc.PtrDown)
	}
	return src
}

func (e *Engine) prefillSingleChunk(ps *prefillState, st *SessionState, tokens []int32, computeLastLogits bool, espOn bool, prefetchedPLE chan pleCompactRes, onPLEConsumed func()) ([]float32, error) {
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

	// 1. Use pre-launched async PLE read when pipelined from PrefillChunk, or launch immediately as fallback.
	needMTP := (e.mtp != nil && !e.disableSpeculative)
	// Populate chunk-boundary token[0] paired with previous chunk's st.LastR while GPU is idle (avoids sync bubble after Layer 47!)
	if needMTP && basePos > 0 && len(st.LastR) >= cfg.HCD {
		_ = e.mtp.PopulateKV(tokens[0], st.LastR[:cfg.HCD], basePos-1)
	}
	var pleCh chan pleCompactRes
	if cfg.PLELayer < cfg.BlockCount && e.layers[cfg.PLELayer].hasPLE {
		if prefetchedPLE != nil {
			pleCh = prefetchedPLE
		} else {
			pleCh = e.startPLECompactRead(st.Tokens, oldTokLen, T)
		}
		defer func() {
			if pleCh != nil {
				r := <-pleCh
				r.release()
			}
		}()
	}

	// 2. Stage embeddings into ws.HostR: for IQ4_XS copy compact raw rows (25 MB vs 189 MB F32 -> 0 CPU dequant, 7.5x less PCIe!);
	// when multimodal image embeddings overlap this chunk, use the F32 path so visual embeddings inject directly into ws.HHostR!
	embRB, _ := e.tokenEmbdInfo.RowBytes()
	hasChunkImages := false
	if len(st.activeImgEmbeds) > 0 {
		for t := 0; t < T; t++ {
			if st.activeImgEmbeds[basePos+t] != nil {
				hasChunkImages = true
				break
			}
		}
	}
	useGPUIQ4XSEmb := !hasChunkImages && e.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && cfg.D%256 == 0

	// Populate 3D Interleaved M-RoPE coordinates in ws.Pos3D when multimodal prompt or MRoPEDelta != 0 (0 overhead for pure text!)
	var chunkPos3DAddr uint64
	if len(st.activePos3D) > 0 || st.MRoPEDelta != 0 {
		for t := 0; t < T; t++ {
			p3 := st.ropePos3D(basePos + t)
			ws.HPos3D[t*3+0] = p3[0]
			ws.HPos3D[t*3+1] = p3[1]
			ws.HPos3D[t*3+2] = p3[2]
		}
		chunkPos3DAddr = ws.Pos3D.Addr
	}
	const embWorkers = 16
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
			if useGPUIQ4XSEmb {
				rb := int(embRB)
				for t := start; t < end; t++ {
					embOff := uint64(tokens[t]) * embRB
					copy(ws.HHostRBytes[t*rb:(t+1)*rb], e.tokenEmbdData[embOff:embOff+embRB])
				}
				return
			}
			for t := start; t < end; t++ {
				if hasChunkImages {
					if imgVec := st.activeImgEmbeds[basePos+t]; imgVec != nil {
						copy(ws.HHostR[t*cfg.D:(t+1)*cfg.D], imgVec)
						continue
					}
				}
				embOff := uint64(tokens[t]) * embRB
				if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], ws.HHostR[t*cfg.D:(t+1)*cfg.D]); err != nil {
					embErrOnce.Do(func() { embErr = err })
					return
				}
			}
		}(s, en)
	}
	embWG.Wait()
	if embErr != nil {
		return nil, embErr
	}
	if prof != nil {
		prof.EmbMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}

	// Upload & decode embeddings into ws.RFull[T, 4, D] asynchronously via ps.cbShExp[1] (free until Layer 1!)
	// and chain directly into Layer 0's e.cbA + launchPreStream(0) via timeline semaphore (0 ms CPU wait + 0 PCIe contention!).
	embCB := ps.cbShExp[1]
	e.hsaCtx.BeginCmd(embCB)
	if e.GPUProf != nil {
		e.GPUProf.BeginCB(embCB, "Prefill/EmbUpload", -1)
	}
	if useGPUIQ4XSEmb {
		pcEmb := isa.PrefillBroadcastEmbIQ4XSPushConst{
			RawAddr: ws.HostR.Addr, LutAddr: e.lutIQ4BDA, DstAddr: ws.RFull.Addr, T: uint32(T), D: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(embCB, ps.pBroadcastEmbIQ4XS, unsafe.Pointer(&pcEmb), uint64(uint32(unsafe.Sizeof(pcEmb))), uint32(cfg.D/256), uint32(T), 1)
	} else {
		pcEmb := isa.PrefillBroadcastEmbPushConst{
			SrcAddr: ws.HostR.Addr, DstAddr: ws.RFull.Addr, T: uint32(T), D: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(embCB, ps.pBroadcastEmb, unsafe.Pointer(&pcEmb), uint64(uint32(unsafe.Sizeof(pcEmb))), uint32((cfg.D/4+127)/128), uint32(T), 1)
	}
	if e.GPUProf != nil {
		e.GPUProf.EndCB(embCB)
	}
	if err := e.hsaCtx.EndCmd(embCB); err != nil {
		return nil, err
	}
	e.semSeq++
	embSig := e.semSeq
	if err := e.hsaCtx.SubmitTimeline(0, embCB, nil, 0, e.semGPU, embSig); err != nil {
		return nil, err
	}

	// 3. Process all 48 layers with zero-bubble inter-layer GPU timeline chaining + speculative ReBAR pre-streaming!
	// Precision policy (Section 5.2):
	//   - Layer 0: FP32 RFull (PLE runs at start of Layer 1 on FP32 RFull)
	//   - Layers 1..39: per-32-col 15-bit Q16 RQ16 & DmQ16 (in-register ESP compatible!)
	//   - Layers 40..47: FP32 RFull (Layer 40 Attn reads RQ16/DmQ16 and converts back to FP32 RFull!)
	type preStreamRes struct {
		half     int
		slotByID [512]int
		slots    []prefill.RingSlotInfo
	}
	pendingSem := embSig
	prevPreHalfFreeSem := embSig
	lastMoEHalf := 1 // Layer 0 pre-streams into half 0!
	var idxSyncWG sync.WaitGroup
	defer idxSyncWG.Wait()
	defer func() { _ = e.waitKVPrefetch() }()
	var idxPrePackedWrote [64]bool
	shortCtxChunk := (basePos + T) <= (cfg.IdxTopK + cfg.CompressRatio - 1)
	totalBChunk := (basePos + T) / cfg.CompressRatio
	if e.optInFast && !shortCtxChunk && basePos%cfg.CompressRatio == 0 && totalBChunk > 0 {
		// Pre-allocate QSA score buffers ONCE, then ensure per-layer S8 indexer buffers are allocated/grown
		// before the layer loop so QSA GPU-wait windows can pack the next QSA layer with pure CPU writes (0 Vulkan calls)!
		if err := e.ensureQSAScoreBuffersWithBudget(st, ws, totalBChunk); err != nil {
			return nil, err
		}
		for ql := 0; ql < cfg.BlockCount && ql < len(st.idxPoolS8Buf); ql++ {
			if !e.layers[ql].isQSA || e.layers[ql].idxKNormGPU == 0 || e.layers[ql].idxQNormGPU == 0 {
				continue
			}
			if st.idxPoolS8Buf[ql] == nil || st.idxPoolS8Cap[ql] < totalBChunk {
				_ = e.ensureSessionIdxPoolS8(st, ql, totalBChunk)
			}
		}
	}

	launchPreStream := func(layerIdx, preHalf int, waitFreeSem uint64) chan preStreamRes {
		if T < 64 || ps.ring == nil {
			return nil
		}
		halfRing := ps.ring.NumSlots() / 2
		if halfRing < 1 {
			return nil
		}
		// For medium prefills (64 <= T < 4096), cap pre-stream count proportionally to cbA GPU duration
		// (16..halfRing experts) and prioritize hottest off-VRAM experts via e.adapt.scores so PCIe overlaps
		// cbA + previous layer's final MoE batch with near-zero wasted transfers on unrouted experts.
		maxPre := halfRing
		useHotOrder := false
		if T < 4096 {
			maxPre = T / 16
			if maxPre < 16 {
				maxPre = 16
			}
			if maxPre > halfRing {
				maxPre = halfRing
			}
			useHotOrder = (e.adapt != nil)
		}
		ch := make(chan preStreamRes, 1)
		go func() {
			var res preStreamRes
			res.half = preHalf
			for i := range res.slotByID {
				res.slotByID[i] = -1
			}
			// Ensure previous consumer of ring[preHalf] has finished on GPU before overwriting it!
			if waitFreeSem > 0 {
				_ = e.hsaCtx.WaitTimeline(e.semGPU, waitFreeSem, math.MaxUint64)
			}
			type preEnt struct {
				src   prefill.ExpertSource
				gType gguf.TensorType
				dType gguf.TensorType
				score float32
			}
			var ents []preEnt
			e.locMu.RLock()
			baseFlat := layerIdx * cfg.ExpertCount
			for eid := 0; eid < cfg.ExpertCount; eid++ {
				flat := baseFlat + eid
				loc := &e.expertLocs[flat]
				if loc.Tier != TierVRAM && loc.PtrGate != nil {
					var sc float32
					if useHotOrder && flat < len(e.adapt.scores) {
						sc = e.adapt.scores[flat]
					}
					ents = append(ents, preEnt{
						src:   e.makePrefillExpertSource(eid, loc),
						gType: loc.GateType,
						dType: loc.DownType,
						score: sc,
					})
				}
			}
			e.locMu.RUnlock()
			if useHotOrder {
				sort.Slice(ents, func(i, j int) bool {
					if ents[i].score != ents[j].score {
						return ents[i].score > ents[j].score
					}
					if ents[i].gType != ents[j].gType {
						return ents[i].gType > ents[j].gType
					}
					if ents[i].dType != ents[j].dType {
						return ents[i].dType > ents[j].dType
					}
					return ents[i].src.ExpertID < ents[j].src.ExpertID
				})
			} else {
				// Sort descending by (gType, dType) so heavier IQ2_S+IQ4_NL experts pre-stream into Batch 0 during cbA!
				sort.Slice(ents, func(i, j int) bool {
					if ents[i].gType != ents[j].gType {
						return ents[i].gType > ents[j].gType
					}
					if ents[i].dType != ents[j].dType {
						return ents[i].dType > ents[j].dType
					}
					return ents[i].src.ExpertID < ents[j].src.ExpertID
				})
			}
			cnt := len(ents)
			if cnt > maxPre {
				cnt = maxPre
			}
			if cnt > 0 {
				srcs := make([]prefill.ExpertSource, cnt)
				for i := 0; i < cnt; i++ {
					srcs[i] = ents[i].src
				}
				var tStr time.Time
				if e.GPUProf != nil {
					tStr = time.Now()
				}
				var usedSDMA bool
				if usePrefillSDMA(T) {
					res.slots, usedSDMA = ps.ring.StreamBatchSDMA(srcs, preHalf*halfRing, 16)
				} else {
					res.slots = ps.ring.StreamBatchParallel(srcs, preHalf*halfRing, 16)
				}
				if e.GPUProf != nil {
					lbl := "ReBAR_PreStream16t"
					if usedSDMA {
						lbl = "ReBAR_PreStreamSDMA2"
					}
					e.GPUProf.RecordCPU("Prefill/MoE", lbl, float64(time.Since(tStr).Microseconds()))
				}
				for i, sl := range res.slots {
					res.slotByID[sl.ExpertID] = i
				}
			}
			ch <- res
		}()
		return ch
	}

	submitWaitCBAWithPre := func(preLayer int, shExpCB, kvAsyncCB *hsa.PM4Recorder) (chan preStreamRes, uint64, error) {
		var preCh chan preStreamRes
		var shExpSig uint64
		if pendingSem > 0 || preLayer >= 0 || shExpCB != nil {
			e.semSeq++
			routerSig := e.semSeq
			waitS := e.semGPU
			waitV := pendingSem
			if waitV == 0 {
				waitS = nil
			}
			if err := e.hsaCtx.SubmitTimeline(0, e.cbA, waitS, waitV, e.semGPU, routerSig); err != nil {
				return nil, 0, err
			}
			if shExpCB != nil {
				// Chain Shared Expert CB right after RouterTop10 so GPU runs ~3 ms Shared Expert
				// WHILE CPU executes Router+BucketCPU (0.5 ms) + MoE_VRAM CB recording -> 0.0 ms GPU idle bubble!
				e.semSeq++
				shExpSig = e.semSeq
				if err := e.hsaCtx.SubmitTimeline(0, shExpCB, e.semGPU, routerSig, e.semGPU, shExpSig); err != nil {
					return nil, 0, err
				}
			}
			if kvAsyncCB != nil {
				// Chain tiny 4-WG (6% CU) Queue-2 KVPageGather uplink right after e.cbA so it completes
				// invisibly during SharedExpert + MoE + next 3 GDN layers (~160 ms window) with 0 ms CPU overhead!
				e.kvSemSeq++
				kvGathSig := e.kvSemSeq
				if err := e.hsaCtx.SubmitTimeline(e.kvQueue, kvAsyncCB, e.semGPU, routerSig, e.kvSem, kvGathSig); err != nil {
					return nil, 0, err
				}
				e.kvPrefetchSig = kvGathSig
				e.kvPrefetchLayer = -2
			}
			if preLayer >= 0 {
				preCh = launchPreStream(preLayer, 1-lastMoEHalf, prevPreHalfFreeSem)
				prevPreHalfFreeSem = 0
			}
			if err := e.hsaCtx.WaitTimeline(e.semGPU, routerSig, math.MaxUint64); err != nil {
				if preCh != nil {
					<-preCh
				}
				return nil, 0, err
			}
			pendingSem = 0
		} else {
			if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
				return nil, 0, err
			}
		}
		if e.GPUProf != nil && shExpCB == nil {
			_ = e.GPUProf.Flush()
		}
		return preCh, shExpSig, nil
	}
	submitWaitCBA := func() error {
		_, _, err := submitWaitCBAWithPre(-1, nil, nil)
		return err
	}
	prevLayerFusedHC := false
	canSingleFlush := e.prefillCanSingleFlush(ws, T)
	for l := 0; l < cfg.BlockCount; l++ {
		skipAttnHC := prevLayerFusedHC
		prevLayerFusedHC = false
		var preCh chan preStreamRes
		var shExpSig uint64
		gl := &e.layers[l]

		// --- Layer 1 PLE prep (compact PCIe staging -> fused directly into Layer 1's e.cbA when !gl.isQSA!) ---
		var pleRawBytes uint64
		if gl.hasPLE {
			var tPLECPU time.Time
			if e.GPUProf != nil || prof != nil {
				tPLECPU = time.Now()
			}
			res := <-pleCh
			pleCh = nil
			if res.err != nil {
				res.release()
				return nil, fmt.Errorf("PLE compact read: %w", res.err)
			}
			// Stage compact raw PLE sets (IQ4_NL / Q8_0 / BF16) + 8x-smaller [T*2] SetMap into ws.HostR
			// using 8-worker parallel memcpy, then release the off-heap staging slot immediately!
			pleRawBytes = align64(uint64(len(res.staged.UniqRaw)))
			parallelCopyBytes(ws.HHostRBytes[:len(res.staged.UniqRaw)], res.staged.UniqRaw)
			mapDst := unsafe.Slice((*uint32)(unsafe.Pointer(&ws.HHostRBytes[pleRawBytes])), len(res.staged.SetMap))
			copy(mapDst, res.staged.SetMap)
			res.release()
			// Trigger next chunk's PLE prefetch immediately after releasing this chunk's staging slot!
			if onPLEConsumed != nil {
				onPLEConsumed()
				onPLEConsumed = nil
			}
			if e.GPUProf != nil || prof != nil {
				dtUS := float64(time.Since(tPLECPU).Microseconds())
				if e.GPUProf != nil {
					e.GPUProf.RecordCPU("Prefill/PLE", "IORingWait+Stage", dtUS)
				}
				if prof != nil {
					prof.PLEMS += dtUS / 1000.0
				}
			}
		}
		recordPLE := func(cb *hsa.PM4Recorder) {
			// Flush Layer 0 MoE PrevOut into RFull (FP32, DoNorm=0, HasPrev=1)
			pcFlush := isa.PrefillHCWriteNormPushConst{
				RFullAddr: ws.RFull.Addr, PrevOutAddr: ws.PrevOut.Addr, PrevInjAddr: ws.PrevInj.Addr,
				T: uint32(T), Flags: 1, // HasPrev=1, DoNorm=0, F32
			}
			_ = e.hsaCtx.RecordDispatch(cb, ps.pHCWriteNormQ16, unsafe.Pointer(&pcFlush), uint64(uint32(unsafe.Sizeof(pcFlush))), uint32(T), 1, 1)
			// Decode compact PLE sets (IQ4_NL / Q8_0 / BF16) via Flags=1 [T*2] SetMap -> ws.X [T, 2560] directly on GPU!
			pcDec := isa.PLEDecodePushConst{
				UniqRawAddr: ws.HostR.Addr,
				MapIdxAddr:  ws.HostR.Addr + pleRawBytes,
				LutAddr:     e.lutIQ4BDA,
				OutAddr:     ws.X.Addr,
				T:           uint32(T),
				Flags:       1,
			}
			var plePipe *hsa.Kernel
			switch e.pleType {
			case gguf.TypeIQ4_NL:
				plePipe = ps.pPLEDecodeIQ4NL
			case gguf.TypeQ8_0:
				plePipe = ps.pPLEDecodeQ8_0
			case gguf.TypeBF16:
				plePipe = ps.pPLEDecodeBF16
			}
			_ = e.hsaCtx.RecordDispatch(cb, plePipe, unsafe.Pointer(&pcDec), uint64(uint32(unsafe.Sizeof(pcDec))), uint32(T), 1, 1)
			e.hsaCtx.RecordBarrierCompute(cb)

			// Project PLE decoded embedding ws.X [T, 2560] F32 -> pleKey [T, 10240] & pleValue [T, 2560].
			// Use FP16 CoopMatrix GEMM (rather than per-256 S8) so high-precision Q8_0/BF16 PLE tables
			// preserve exact per-head dynamic range across the 16x160 head boundaries (1 layer of 48 -> ~1 ms at 16K).
			if gl.pleKey.typ == gguf.TypeBF16 && gl.pleValue.typ == gguf.TypeBF16 {
				totalV4 := uint32(T * cfg.D / 4)
				pcC := isa.QuantPushConst{SrcAddr: ws.X.Addr, DstAddr: ws.XFP16.Addr, Rows: uint32(T), Cols: uint32(cfg.D)}
				_ = e.hsaCtx.RecordDispatch(cb, ps.pConvF16, unsafe.Pointer(&pcC), uint64(uint32(unsafe.Sizeof(pcC))), (totalV4+127)/128, 1, 1)
				e.hsaCtx.RecordBarrierCompute(cb)
				e.cmdPrefillDenseFP16F16X(cb, ps, gl.pleKey, ws.XFP16.Addr, ws.Buf12K.Addr, 0, T, 0)
				e.cmdPrefillDenseFP16F16X(cb, ps, gl.pleValue, ws.XFP16.Addr, ws.PrevOut.Addr, 0, T, 0)
			} else {
				pleXS8BDA := ws.XFP16.Addr
				pleXScBDA := pleXS8BDA + align64(uint64(T)*uint64(cfg.D))
				e.cmdQuantBlk256S8(cb, ps, ws.X.Addr, pleXS8BDA, pleXScBDA, T, cfg.D)
				e.hsaCtx.RecordBarrierCompute(cb)
				e.cmdPrefillDenseS8(cb, ps, gl.pleKey, ws.X.Addr, pleXS8BDA, pleXScBDA, ws.Buf12K.Addr, T, 0, 256)
				e.cmdPrefillDenseS8(cb, ps, gl.pleValue, ws.X.Addr, pleXS8BDA, pleXScBDA, ws.PrevOut.Addr, T, 0, 256)
			}

			// Apply fully parallel 3-dispatch Layer-1 PLE across all T tokens (uses dead ws.Buf10K as PendingAddr -> 92 ms -> ~5 ms!)
			pcPLE := isa.PLEBatchPushConst{
				RAddr:        ws.RFull.Addr,
				KeyAddr:      ws.Buf12K.Addr,
				ValAddr:      ws.PrevOut.Addr,
				NormKeyAddr:  gl.pleNormKeyGPU,
				NormQAddr:    gl.pleNormQueryGPU,
				NormConvAddr: gl.pleNormConvGPU,
				ConvWAddr:    gl.pleConv1DGPU,
				HistAddr:     st.pleConvHistBuf.Addr,
				PendingAddr:  ws.Buf10K.Addr,
				BatchT:       uint32(T),
			}
			_ = e.hsaCtx.RecordDispatch(cb, ps.pPLEPrep, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), 4, uint32(T), 1)
			e.hsaCtx.RecordBarrierCompute(cb)
			_ = e.hsaCtx.RecordDispatch(cb, ps.pPLEConvAdd, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), uint32(cfg.HCD/128), uint32(T), 1)
			e.hsaCtx.RecordBarrierCompute(cb)
			_ = e.hsaCtx.RecordDispatch(cb, e.pipePLECommit, unsafe.Pointer(&pcPLE), uint64(uint32(unsafe.Sizeof(pcPLE))), uint32(cfg.HCD/128), 1, 1)
			e.hsaCtx.RecordBarrierCompute(cb)
		}
		if gl.hasPLE && gl.isQSA {
			if prof != nil {
				t0 = time.Now()
			}
			e.hsaCtx.BeginCmd(e.cbA)
			if e.GPUProf != nil {
				e.GPUProf.BeginCB(e.cbA, "Prefill/PLE", l)
			}
			recordPLE(e.cbA)
			if e.GPUProf != nil {
				e.GPUProf.EndCB(e.cbA)
			}
			if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
				return nil, err
			}
			if err := submitWaitCBA(); err != nil {
				return nil, err
			}
			if prof != nil {
				prof.PLEMS += float64(time.Since(t0).Microseconds()) / 1000.0
			}
		}

		// Determine Q16 flags for this layer's Attn & FFN HC passes (disabled when OPTIN=0 for FP32 determinism!)
		hasPrevAttn := (l > 0 && !gl.hasPLE)
		useQ16InAttn := e.optInFast && (l >= 2 && l <= 47)
		useQ16OutAttn := e.optInFast && (l >= 1 && l <= 46)
		prevIsQ16Attn := e.optInFast && (l >= 2 && l <= 47)
		espLayerAttn := l - 1
		if !hasPrevAttn {
			espLayerAttn = -1
		}
		useQ16FFN := e.optInFast && (l >= 1 && l <= 46)

		// --- Mixer (GDN or QSA) + HC_FFN + Router + Shared Expert ---
		var deferredSealQ2CB *hsa.PM4Recorder
		if !gl.isQSA {
			if prof != nil {
				t0 = time.Now()
			}
			e.hsaCtx.BeginCmd(e.cbA)
			if gl.hasPLE {
				if e.GPUProf != nil {
					e.GPUProf.BeginCB(e.cbA, "Prefill/PLE", l)
				}
				recordPLE(e.cbA)
				if e.GPUProf != nil {
					e.GPUProf.SetScope("Prefill/GDN_HC", l)
				}
			} else if e.GPUProf != nil {
				e.GPUProf.BeginCB(e.cbA, "Prefill/GDN_HC", l)
			}
			// 1. HC_Attn Read (with in-register ESP for layer l-1!) -> ws.X [T, 2560] FP16 + Per-256 S8!
			// When previous layer's FusedMoEWaveReduceHCWriteNorm already executed HCWriteNormQ16, skip it!
			e.cmdPrefillHCRead(e.cbA, ps, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject,
				hasPrevAttn, useQ16InAttn, useQ16OutAttn, prevIsQ16Attn, false, skipAttnHC, espLayerAttn, espOn, 256)

			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/GDN_Proj", l)
			}
			// 2. FUSED ssmAlpha+ssmBeta (N=48+48=96 in ONE FP16-X dispatch -> 4x less ws.X traffic!) + attnQKV & attnGate via S8!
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
				_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGemmFP16F16XFast, unsafe.Pointer(&pcAB), uint64(uint32(unsafe.Sizeof(pcAB))), 1, uint32((T+127)/128), 1)
				e.hsaCtx.RecordBarrierCompute(e.cbA)
			} else {
				e.cmdPrefillDenseFP16F16X(e.cbA, ps, gl.ssmAlpha, ws.X.Addr, ws.Alpha.Addr, 0, T, 0)
				e.cmdPrefillDenseFP16F16X(e.cbA, ps, gl.ssmBeta, ws.X.Addr, ws.Beta.Addr, 0, T, 0)
			}
			// Store QKVIn (attnQKV -> GDNConvL2) AND QKVOut (GDNConvL2 -> GDNChunkPrep/OutNorm) in packed FP16
			// (-54 GB GDDR6 across 36 layers!), while strictly keeping Z (attnGate) in F32 for Gate B accuracy!
			qkvInF16 := e.optInFast && (gl.attnQKV.typ == gguf.TypeQ8_0 || gl.attnQKV.typ == gguf.TypeQ6_K)
			var qkvOutFlags, convPad uint32
			chkPad := uint32(1) // bit 0: GDNChunkOutNorm writes FP16 GDNOut directly to dead wChunkBDA!
			pPrep := ps.pGDNChunkPrep
			pState := ps.pGDNChunkState
			pOut := ps.pGDNChunkOut
			if qkvInF16 {
				qkvOutFlags = 4 // GemmS8 writes packed FP16 QKVIn!
				convPad = 3     // bit 0: read FP16 QKVIn, bit 1: write FP16 QKVOut!
				chkPad = 3      // bit 0: FP16 GDNOut, bit 1: read FP16 QKVOut (Z stays F32 because bit 2 == 0!)
				pPrep = ps.pGDNChunkPrepF16
				pState = ps.pGDNChunkStateF16
				pOut = ps.pGDNChunkOutF16
			}
			e.cmdPrefillDenseS8(e.cbA, ps, gl.attnQKV, ws.X.Addr, x256S8BDA, x256ScBDA, ws.Buf12K.Addr, T, qkvOutFlags, 256)
			e.cmdPrefillDenseS8(e.cbA, ps, gl.attnGate, ws.X.Addr, x256S8BDA, x256ScBDA, ws.Buf6K.Addr, T, 0, 256)

			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/GDN_Scan", l)
			}
			// 4. Fused 64-tok Parallel GDN Conv1D+L2Norm (Buf12K -> Buf10K) + HistUpdate + 3-Stage Chunkwise Parallel WY GDN!
			// When using FP16 QKV + GDNChunkPrepF16, fuse V's Conv1D+SiLU directly into GDNChunkPrepF16 (Pad0 |= 4):
			// ConvL2F16 shrinks from 80 -> 32 WGs (Q+K only), eliminating -16.3 GB GDDR6 and saving ~32.6 ms/36L!
			// Order: Conv(32) -> PrepFused(reads QKVIn & old gdnHist) -> ConvHist(updates gdnHist) -> State(overwrites sHistBDA).
			fuseConvV := convPad == 3 && ps.pGDNConvF16 != nil && pPrep == ps.pGDNChunkPrepF16
			pcConv := isa.PrefillGDNConvPushConst{
				QKVInAddr: ws.Buf12K.Addr, QKVOutAddr: ws.Buf10K.Addr,
				HistAddr: st.gdnHistBufs[l].Addr, WeightAddr: gl.ssmConv1D, T: uint32(T), Pad: convPad,
			}
			if fuseConvV {
				_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvF16, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), 32, uint32((T+63)/64), 1)
			} else if convPad == 3 && ps.pGDNConvF16 != nil {
				_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvF16, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), uint32(cfg.HCD/128), uint32((T+63)/64), 1)
			} else {
				_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConv, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), uint32(cfg.HCD/128), uint32((T+15)/16), 1)
			}
			e.hsaCtx.RecordBarrierCompute(e.cbA)
			if !fuseConvV {
				_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvHist, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), uint32(cfg.HCD/128), 1, 1)
				e.hsaCtx.RecordBarrierCompute(e.cbA)
			}

			// Alias StateHist [NChunks, 48, 128, 128] fp16 in Buf12K lower half, and W + U [NChunks, 48, 64, 128] fp16 in Buf12K upper half (ZERO extra VRAM!)
			nChunks := (T + 63) / 64
			sHistBytes := align64(uint64(nChunks) * 48 * 128 * 128 * 2)
			wuBytes := align64(uint64(nChunks) * 48 * 64 * 128 * 2)
			sHistBDA := ws.Buf12K.Addr
			wChunkBDA := sHistBDA + sHistBytes
			uChunkBDA := wChunkBDA + wuBytes
			pcChk := isa.GDNChunkPushConst{
				QKVAddr: ws.Buf10K.Addr, AlphaAddr: ws.Alpha.Addr, BetaAddr: ws.Beta.Addr,
				DtBiasAddr: gl.ssmDtBias, SSMAAddr: gl.ssmA,
				WAddr: wChunkBDA, UAddr: uChunkBDA,
				StateAddr: st.gdnStateBufs[l].Addr, StateHistAddr: sHistBDA,
				ZOutAddr: ws.Buf6K.Addr, NormWAddr: gl.ssmNorm,
				T: uint32(T), NChunks: uint32(nChunks), Pad0: chkPad,
			}
			if fuseConvV {
				pcChkPrep := pcChk
				pcChkPrep.Pad0 = chkPad | 4
				pcChkPrep.StateAddr = ws.Buf12K.Addr
				pcChkPrep.StateHistAddr = st.gdnHistBufs[l].Addr
				pcChkPrep.ZOutAddr = gl.ssmConv1D
				_ = e.hsaCtx.RecordDispatch(e.cbA, pPrep, unsafe.Pointer(&pcChkPrep), uint64(uint32(unsafe.Sizeof(pcChkPrep))), uint32(cfg.SSMTimeRank), uint32(nChunks), 1)
				e.hsaCtx.RecordBarrierCompute(e.cbA)
				_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNConvHist, unsafe.Pointer(&pcConv), uint64(uint32(unsafe.Sizeof(pcConv))), uint32(cfg.HCD/128), 1, 1)
				e.hsaCtx.RecordBarrierCompute(e.cbA)
			} else {
				_ = e.hsaCtx.RecordDispatch(e.cbA, pPrep, unsafe.Pointer(&pcChk), uint64(uint32(unsafe.Sizeof(pcChk))), uint32(cfg.SSMTimeRank), uint32(nChunks), 1)
				e.hsaCtx.RecordBarrierCompute(e.cbA)
			}
			if pState == ps.pGDNChunkStateF16 {
				_ = e.hsaCtx.RecordDispatch(e.cbA, pState, unsafe.Pointer(&pcChk), uint64(uint32(unsafe.Sizeof(pcChk))), 4, uint32(cfg.SSMTimeRank), 1)
			} else {
				_ = e.hsaCtx.RecordDispatch(e.cbA, pState, unsafe.Pointer(&pcChk), uint64(uint32(unsafe.Sizeof(pcChk))), uint32(cfg.SSMTimeRank), 4, 1)
			}
			e.hsaCtx.RecordBarrierCompute(e.cbA)
			useFusedGDNS8 := e.optInFast && chkPad == 3 && (gl.ssmOut.typ == gguf.TypeQ8_0 || gl.ssmOut.typ == gguf.TypeQ6_K)
			outS8BDA := wChunkBDA
			outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.ssmOut.cols))
			if useFusedGDNS8 {
				pcChkS8 := pcChk
				pcChkS8.WAddr = outS8BDA
				pcChkS8.BetaAddr = outScBDA
				_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pGDNChunkOutS8, unsafe.Pointer(&pcChkS8), uint64(uint32(unsafe.Sizeof(pcChkS8))), uint32(cfg.SSMTimeRank/2), uint32(nChunks), 1)
			} else {
				_ = e.hsaCtx.RecordDispatch(e.cbA, pOut, unsafe.Pointer(&pcChk), uint64(uint32(unsafe.Sizeof(pcChk))), uint32(cfg.SSMTimeRank), uint32(nChunks), 1)
			}
			e.hsaCtx.RecordBarrierCompute(e.cbA)

			// 5. ssmOut: fused 2-head per-256 S8 directly from GDNChunkOutNormS8 (0 QuantBlk256F16S8!) -> 396-TOPS S8 GEMM!
			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/GDN_SSMOut", l)
			}
			prevIsF16 := false
			if useFusedGDNS8 {
				e.cmdPrefillDenseS8(e.cbA, ps, gl.ssmOut, 0, outS8BDA, outScBDA, ws.PrevOut.Addr, T, 0, 256)
			} else if e.optInFast && (gl.ssmOut.typ == gguf.TypeQ8_0 || gl.ssmOut.typ == gguf.TypeQ6_K) {
				qS8BDA := ws.Buf10K.Addr
				qScBDA := qS8BDA + align64(uint64(T)*uint64(gl.ssmOut.cols))
				e.cmdQuantBlk256F16ToS8(e.cbA, ps, wChunkBDA, qS8BDA, qScBDA, T, int(gl.ssmOut.cols))
				e.hsaCtx.RecordBarrierCompute(e.cbA)
				e.cmdPrefillDenseS8(e.cbA, ps, gl.ssmOut, 0, qS8BDA, qScBDA, ws.PrevOut.Addr, T, 0, 256)
			} else {
				e.cmdPrefillDenseFP16F16X(e.cbA, ps, gl.ssmOut, wChunkBDA, ws.PrevOut.Addr, 0, T, 0)
			}

			// 6. HC_FFN Read + RouterTop10 in e.cbA; Shared Expert in ping-pong ps.cbShExp[l&1] (overlaps Router+BucketCPU!)
			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/FFNPrep", l)
			}
			e.recordPrefillFFNPrepRouter(e.cbA, ps, gl, T, useQ16FFN, prevIsF16)
			if e.GPUProf != nil {
				e.GPUProf.EndCB(e.cbA)
			}
			if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
				return nil, err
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
				return nil, err
			}
			var subErr error
			preCh, shExpSig, subErr = submitWaitCBAWithPre(l, shCB, nil)
			if subErr != nil {
				return nil, subErr
			}
			if prof != nil {
				prof.GDNMS += float64(time.Since(t0).Microseconds()) / 1000.0
			}
		} else {
			if prof != nil {
				t0 = time.Now()
			}
			idxSyncWG.Wait() // ensure prior QSA layer's async host indexer sync finished before reusing HQSAPooledK/HostIdxK!
			shortCtx := (basePos + T) <= (cfg.IdxTopK + cfg.CompressRatio - 1)
			gpuIdxAligned := (basePos%cfg.CompressRatio == 0) && gl.idxKNormGPU != 0 && gl.idxQNormGPU != 0
			// Offsets inside ws.Buf10K / ws.Buf6K for QSA:
			// When OPTIN=1 (S8/FP16 QSAOut <= 216 MiB), place Sel & Widths in the upper half of ws.Buf6K
			// ([216..361 MiB] <= 432 MiB) so ws.Buf10K (720 MiB = 181K compact KV pages!) is 100% exclusively owned
			// by Queue-2 KVPageScatter with ZERO VkBuffer dma_resv overlap against Queue-0 QSATopKV3!
			kCurBDA := ws.Buf10K.Addr
			vCurBDA := kCurBDA + align64(uint64(T)*512*4)
			selInBuf6K := false
			selBDA := ws.Buf10K.Addr
			widthsBDA := selBDA + align64(uint64(T)*prefill.QSASelStride*4)
			var sealStage2BDA, sealStage2Bytes uint64
			if e.optInFast && ws.Buf6K != nil {
				selOff6K := align64(uint64(T) * uint64(cfg.NHead*cfg.HeadDim) * 2)
				if e.kvQuant.IsSealKV() && os.Getenv("SINFERENCE_SEAL_ATTN_MODE") != "ref" {
					if T <= 64 && e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil {
						selOff6K = align64(uint64(T) * uint64(cfg.NHead*cfg.HeadDim) * 4)
					} else if gl.attnOutput.typ == gguf.TypeQ8_0 || gl.attnOutput.typ == gguf.TypeQ6_K {
						selOff6K = align64(uint64(T)*uint64(cfg.NHead*cfg.HeadDim)) + align64(uint64(T)*uint64(cfg.NHead)*4)
					}
				}
				selNeed := align64(uint64(T)*prefill.QSASelStride*4) + align64(uint64(T)*4)
				if ws.Buf6K.Size >= selOff6K+selNeed {
					selInBuf6K = true
					selBDA = ws.Buf6K.Addr + selOff6K
					widthsBDA = selBDA + align64(uint64(T)*prefill.QSASelStride*4)
					tailOff := selOff6K + selNeed
					if ws.Buf6K.Size > tailOff+256 {
						sealStage2BDA = ws.Buf6K.Addr + tailOff
						sealStage2Bytes = ws.Buf6K.Size - tailOff
					}
				}
			}
			if e.kvQuant.IsSealKV() && e.optInFast && ws.Buf12K != nil {
				// ws.Buf12K free tail beyond QFull [0..T*NHead*2*HeadDim*4) is 100% idle during QSA Attention
				// (340 MB = 81.7K INT8Rot pages at T=12288/wsMaxT=18432 -> 263K total pages > full 1M context!).
				qFullEnd := align64(uint64(T) * uint64(cfg.NHead*2*cfg.HeadDim) * 4)
				if ws.Buf12K.Size > qFullEnd+256 {
					if b12Bytes := ws.Buf12K.Size - qFullEnd; b12Bytes > sealStage2Bytes {
						sealStage2BDA = ws.Buf12K.Addr + qFullEnd
						sealStage2Bytes = b12Bytes
					}
				}
			}
			// Ensure previous QSA layer's async Queue-2 KVGather / SealKV Viterbi finished before
			// reusing e.kvSlotMapBuf (hKVSlotMap) or e.sealStageKV!
			if err := e.waitKVPrefetch(); err != nil {
				return nil, err
			}

			firstB := len(st.idxPooled[l]) / cfg.IdxKeyDim
			totalB := (basePos + T) / cfg.CompressRatio
			newB := totalB - firstB
			useDiffIdxS8 := false
			diffIdxHostWrote := false
			if l < len(idxPrePackedWrote) && idxPrePackedWrote[l] {
				diffIdxHostWrote = true
				idxPrePackedWrote[l] = false
			}
			if gpuIdxAligned && totalB > 0 {
				if err := e.ensureQSAScoreBuffersWithBudget(st, ws, totalB); err != nil {
					return nil, err
				}
				// Issue #17 / #36: Differential S8 Block Indexer cache shared with Decode (st.idxPoolS8Buf[l])!
				// Layers 7..47 are already packed during the preceding QSA layer's ~95 ms GPU-wait window -> 0.00 ms stall!
				if e.optInFast && !shortCtx && len(st.idxPoolS8Buf) > l {
					prevSynced := st.idxPoolS8Synced[l]
					if err := e.syncSessionIdxPoolS8(st, l, totalB); err == nil {
						useDiffIdxS8 = true
						if st.idxPoolS8Synced[l] != prevSynced {
							diffIdxHostWrote = true
						}
					}
				}
				if !useDiffIdxS8 && firstB > 0 {
					// Fallback: stage prior prefix pooled K blocks in ONE contiguous SIMD copy into HOST_CACHED staging!
					copy(ws.HQSAPooledK[:firstB*cfg.IdxKeyDim], st.idxPooled[l][:firstB*cfg.IdxKeyDim])
				}
			}

			e.hsaCtx.BeginCmd(e.cbA)
			if e.GPUProf != nil {
				e.GPUProf.BeginCB(e.cbA, "Prefill/QSA_HC", l)
			}
			e.cmdPrefillHCRead(e.cbA, ps, T, gl.hcAttnNorm, gl.hcAttnDown, gl.hcAttnUp, gl.hcAttnInject,
				hasPrevAttn, useQ16InAttn, useQ16OutAttn, prevIsQ16Attn, false, skipAttnHC, espLayerAttn, espOn, 256)
			if e.GPUProf != nil {
				e.GPUProf.SetScope("Prefill/QSA_Proj", l)
			}
			// On GPU Indexer path (gpuIdxAligned), keep IdxK [T, 128] and IdxQ [T, 512] in pure 550 GB/s GDDR6 ws.Buf6K
			// (freed before QSAOut!) instead of PCIe HostIdxK/HostIdxQ -> eliminates ~1 GB PCIe traffic (-55 ms)!
			idxKBDA := ws.HostIdxK.Addr
			idxQBDA := ws.HostIdxQ.Addr
			var idxQF16BDA uint64
			if gpuIdxAligned {
				idxKBDA = ws.Buf6K.Addr
				idxQBDA = idxKBDA + align64(uint64(T)*uint64(cfg.IdxKeyDim)*4)
				idxQF16BDA = idxQBDA + align64(uint64(T)*uint64(cfg.IdxHeads*cfg.IdxKeyDim)*4)
			}
			// idxQ/idxK (FP16-X BF16->FP16!) + attnQ/K/V (Q6_K) via Per-Row 255-TOPS S8 XCACHE!
			x256S8BDA := ws.XFP16.Addr
			x256ScBDA := x256S8BDA + align64(uint64(T)*uint64(cfg.D))
			e.cmdPrefillDenseFP16F16X(e.cbA, ps, gl.idxKProj, ws.X.Addr, idxKBDA, 0, T, 0)
			if !shortCtx {
				e.cmdPrefillDenseFP16F16X(e.cbA, ps, gl.idxQProj, ws.X.Addr, idxQBDA, 0, T, 0)
			}
			e.cmdPrefillDenseS8(e.cbA, ps, gl.attnQ, ws.X.Addr, x256S8BDA, x256ScBDA, ws.Buf12K.Addr, T, 0, 256)
			e.cmdPrefillDenseS8(e.cbA, ps, gl.attnK, ws.X.Addr, x256S8BDA, x256ScBDA, kCurBDA, T, 0, 256)
			e.cmdPrefillDenseS8(e.cbA, ps, gl.attnV, ws.X.Addr, x256S8BDA, x256ScBDA, vCurBDA, T, 0, 256)

			// Ensure VRAM slots for newly written KV pages [pStart..pEnd] (preserving partial head page from SysRAM if basePos%4!=0!)
			ks := st.kvLayers[l]
			pStart := basePos / 4
			var nWriteP int
			var pcGath isa.KVPageTransferPushConst
			deferPCIeUplink := false
			var pendingSealJob sealDeferredJob
			if e.kvQuant.IsSealKV() {
				e.hsaCtx.RecordBarrierCompute(e.cbA)
				// Only defer Viterbi seal to Queue 2 when 2-tier INT8Rot staging is GUARANTEED to cover
				// all pages [0..totalPagesAll) (otherwise fallback FP16/V5 path reads sealed cache+winBuf directly!).
				totalPagesQ2 := (basePos + T + 3) / 4
				deferSealToQ2 := false
				if e.optInFast && gpuIdxAligned && T > 240 && e.kvQueue != 0 && e.kvCB != nil && e.sealUseINT8Rot() && ws.Buf10K != nil && e.kvSelPageToStage != nil && e.kvPfStageDesc != nil {
					lay8 := KVQuantINT8.pageLayout()
					pb8 := lay8.kBytes + lay8.vBytes + lay8.kScBytes + lay8.vScBytes
					stageOff := uint64(0)
					if !selInBuf6K {
						stageOff = align64(uint64(T)*prefill.QSASelStride*4) + align64(uint64(T)*4)
					}
					cap1Q2 := 0
					if ws.Buf10K.Size > stageOff+256 {
						cap1Q2 = int((ws.Buf10K.Size - stageOff - 256) / pb8)
					}
					s2BytesQ2 := sealStage2Bytes
					if ws.QSAScores != nil && ws.QSAScores.Size > s2BytesQ2 {
						s2BytesQ2 = ws.QSAScores.Size
					}
					cap2Q2 := 0
					if s2BytesQ2 > 256 {
						cap2Q2 = int((s2BytesQ2 - 256) / pb8)
					}
					if totalPagesQ2 <= cap1Q2+cap2Q2 && (totalPagesQ2 <= 16384 || (pStart > 0 && e.kvSelUsedBits != nil)) {
						deferSealToQ2 = true
					}
				}
				var errSeal error
				if pendingSealJob, errSeal = e.cmdSealKVPrepAndSealEx(e.cbA, st, l, gl, basePos, T, ws.Buf12K.Addr, kCurBDA, vCurBDA, chunkPos3DAddr, false, deferSealToQ2); errSeal != nil {
					return nil, errSeal
				}
			} else {
				var pEnd int
				var errKVW error
				pStart, pEnd, errKVW = e.ensureKVWritePages(st, l, basePos, T)
				if errKVW != nil {
					return nil, errKVW
				}
				nWriteP = pEnd - pStart + 1
				if err := e.ensureKVIndexMaps(nWriteP); err != nil {
					return nil, err
				}
				for pi := 0; pi < nWriteP; pi++ {
					e.hKVSlotMap[pi] = uint32(ks.pageToSlot[pStart+pi])
				}
				// Fast path (totalPos <= residentCells): verify prefix pages [0..pStart-1] are mapped (100% hit -> 0.00 ms!)
				if (basePos + T) <= st.residentCells {
					var prefMiss []int32
					for p := 0; p < pStart; p++ {
						if ks.pageToSlot[p] < 0 {
							prefMiss = append(prefMiss, int32(p))
						}
					}
					if len(prefMiss) > 0 {
						var mSlots []uint32
						for _, lp := range prefMiss {
							vs, _ := ks.PinOrAlloc(lp)
							mSlots = append(mSlots, uint32(vs))
						}
						if err := e.stageMissPagesToVRAM(st, l, prefMiss, mSlots, false); err != nil {
							return nil, err
						}
					}
				}

				// PrefillQSANormRoPEKV: Zero-LDS, zero-barrier 8-heads/WG Q/K RMSNorm + YaRN/3D M-RoPE + Paged KV write!
				pcQNorm := isa.QSANormRoPEKVBatchPushConst{
					QFullAddr: ws.Buf12K.Addr, KInAddr: kCurBDA, VInAddr: vCurBDA,
					QNormWAddr: gl.attnQNorm, KNormWAddr: gl.attnKNorm,
					KCacheAddr: st.qsaKCache[l].Addr, VCacheAddr: st.qsaVCache[l].Addr,
					KScaleAddr: st.qsaKScale[l].Addr, VScaleAddr: st.qsaVScale[l].Addr,
					BasePos: uint32(basePos), ResidentCells: uint32(st.residentCells),
					PageToSlotAddr:  ks.pageToSlotBuf.Addr,
					RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
					RoPEMScale:      e.ropeMScale,
					KVFlags:         e.kvFlags,
					Pos3DAddr:       chunkPos3DAddr,
				}
				if e.kvQuant == KVQuantINT8 {
					_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pPrefillQSANorm, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(T), 1)
				} else {
					_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeQSANormQuant, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), uint32((cfg.NHead+cfg.NHeadKV+7)/8), uint32(T), 1)
				}
				e.hsaCtx.RecordBarrierCompute(e.cbA)
				// Direct Zero-Copy GPU Write-Through: gather newly written KV pages straight into SysRAM GTT backing store!
				// On long-context GPU-indexer paths, defer GPU->Host PCIe writes (KVGather + QSAPooledK mirror) right
				// before QSAAttnV5 (no barrier) to overlap full-duplex PCIe uplink with QSAAttnV5's 25 ms GDDR6/downlink window!
				pcGath = e.kvDirectTransferPC(st, l, e.kvSlotMapBuf.Addr, 0, pStart, nWriteP)
				deferPCIeUplink = gpuIdxAligned && !shortCtx
				if !deferPCIeUplink {
					_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), uint32(nWriteP), 1, 1)
				}
				if pStart+nWriteP > ks.touchedPages {
					ks.touchedPages = pStart + nWriteP
				}
			}

			if gpuIdxAligned {
				// Phase 10.2 / 14 GPU QSA Path: Indexer PoolK/NormQ (YaRN) + CoopMatrix Scorer + TopK + Dual-Tier VRAM/GTT Attn in ONE ZERO-SYNC CB!
				neg2LnFB := float32(-2.0 * math.Log(float64(cfg.RoPEFreqBase)) / float64(cfg.RoPEDim))
				if e.GPUProf != nil {
					e.GPUProf.SetScope("Prefill/QSA_Score", l)
				}
				if newB > 0 {
					// Write newB blocks at relative offset 0 in ws.QSAPooledKDev (4 MiB VRAM instead of 128 MiB at 1M!)
					pcPK := isa.QSAIdxPoolPushConst{
						SrcAddr: idxKBDA, DstAddr: ws.QSAPooledKDev.Addr, NormWAddr: gl.idxKNormGPU,
						BasePos: uint32(firstB * cfg.CompressRatio), FirstBlock: 0, Count: uint32(newB),
						Eps: float32(cfg.RMSNormEps), NegTwoLnFB: neg2LnFB,
						RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
						Pos3DAddr: chunkPos3DAddr,
					}
					_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAIdxPoolK, unsafe.Pointer(&pcPK), uint64(uint32(unsafe.Sizeof(pcPK))), uint32(newB), 1, 1)
				}
				// Copy ONLY token 0 (for idxDead, 512B) and trailing (T%4) unpooled rows (<=1.5KB) to HostIdxK for Decode continuity!
				if basePos == 0 && T > 0 {
					e.cmdCopyBytes(e.cbA, idxKBDA, ws.HostIdxK.Addr, uint64(cfg.IdxKeyDim)*4)
				}
				remIdxStart := totalB * cfg.CompressRatio
				if remIdxStart < basePos+T {
					tRem := remIdxStart - basePos
					cntRem := (basePos + T) - remIdxStart
					byteOff := uint64(tRem) * uint64(cfg.IdxKeyDim) * 4
					e.cmdCopyBytes(e.cbA, idxKBDA+byteOff, ws.HostIdxK.Addr+byteOff, uint64(cntRem)*uint64(cfg.IdxKeyDim)*4)
				}
				qsaSubmitted := false
				if !shortCtx {
					pcNQ := isa.QSAIdxPoolPushConst{
						SrcAddr: idxQBDA, DstAddr: idxQF16BDA, NormWAddr: gl.idxQNormGPU,
						BasePos: uint32(basePos), Count: uint32(T),
						Eps: float32(cfg.RMSNormEps), NegTwoLnFB: neg2LnFB,
						RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr, RoPEMScale: e.ropeMScale,
						Pos3DAddr: chunkPos3DAddr,
					}
					_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAIdxNormQ, unsafe.Pointer(&pcNQ), uint64(uint32(unsafe.Sizeof(pcNQ))), 1, uint32(T), 1)
					e.hsaCtx.RecordBarrierCompute(e.cbA)
					if newB > 0 && !deferPCIeUplink {
						// Mirror ONLY the newly computed blocks back to HOST_CACHED QSAPooledK for async host indexer sync!
						offB := uint64(firstB) * uint64(cfg.IdxKeyDim) * 4
						e.cmdCopyBytes(e.cbA, ws.QSAPooledKDev.Addr, ws.QSAPooledK.Addr+offB, uint64(newB)*uint64(cfg.IdxKeyDim)*4)
					}
					pooledS8BDA := ws.QSAPooledKS8.Addr
					if useDiffIdxS8 {
						if diffIdxHostWrote {
							e.hsaCtx.RecordBarrierHostToCompute(e.cbA)
						}
						// Append ONLY the newly computed newB blocks directly into session's persistent S8 pool!
						if newB > 0 {
							pcQKNew := isa.QSAIdxPoolPushConst{
								SrcAddr: ws.QSAPooledKDev.Addr,
								DstAddr: st.idxPoolS8Buf[l].Addr + uint64(firstB)*36*4,
								Count:   uint32(newB),
							}
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAQuantPoolK, unsafe.Pointer(&pcQKNew), uint64(uint32(unsafe.Sizeof(pcQKNew))), uint32(newB), 1, 1)
							e.hsaCtx.RecordBarrierCompute(e.cbA)
						}
						if st.idxPoolS8VRAM[l] {
							// Already in 640 GB/s GDDR6 ReBAR VRAM -> zero copy!
							pooledS8BDA = st.idxPoolS8Buf[l].Addr
						} else {
							// GTT fallback layer: copy compact S8 (3.56x smaller than F32!) once into GDDR6 ws.QSAPooledKS8
							e.cmdCopyBytes(e.cbA, st.idxPoolS8Buf[l].Addr, ws.QSAPooledKS8.Addr, uint64(totalB)*36*4)
							e.hsaCtx.RecordBarrierCompute(e.cbA)
						}
					} else {
						if firstB > 0 {
							// Fused PCIe GTT -> GDDR6 S8 quantization directly from HOST_CACHED QSAPooledK (eliminates 258 MB FP32 CopyVec4!)
							pcQKPre := isa.QSAIdxPoolPushConst{
								SrcAddr: ws.QSAPooledK.Addr, DstAddr: ws.QSAPooledKS8.Addr, Count: uint32(firstB),
							}
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAQuantPoolK, unsafe.Pointer(&pcQKPre), uint64(uint32(unsafe.Sizeof(pcQKPre))), uint32(firstB), 1, 1)
						}
						if newB > 0 {
							pcQKNew := isa.QSAIdxPoolPushConst{
								SrcAddr: ws.QSAPooledKDev.Addr,
								DstAddr: ws.QSAPooledKS8.Addr + uint64(firstB)*36*4,
								Count:   uint32(newB),
							}
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAQuantPoolK, unsafe.Pointer(&pcQKNew), uint64(uint32(unsafe.Sizeof(pcQKNew))), uint32(newB), 1, 1)
						}
						if totalB > 0 {
							e.hsaCtx.RecordBarrierCompute(e.cbA)
						}
					}

					const (
						qsaCoarseMaxTiles  = 288
						qsaCoarseCandCount = 12288
						qsaCoarseSubQ      = 32
					)
					qsaCoarseFineBatchT := 3072
					if ws.QSAScores != nil {
						if maxBySc := int(ws.QSAScores.Size/(uint64(qsaCoarseCandCount)*2)) &^ 63; maxBySc >= 64 && qsaCoarseFineBatchT > maxBySc {
							qsaCoarseFineBatchT = maxBySc
						}
					}
					useCoarseToFine := e.optInFast && os.Getenv("SINFERENCE_QSA_EXACT") != "1" &&
						totalB > 24576 && basePos >= 65536 && T >= 256 &&
						ps.pQSAIdxPoolCoarseQ != nil && ps.pQSACoarseScorer != nil &&
						ps.pQSACoarseTopC != nil && ps.pQSAScorerS8IndV4 != nil &&
						ws.QSAGroupMax != nil && ws.QSAGroupMax.Size >= (32<<20)

					totalPagesAll := (basePos + T + 3) / 4
					pEndAll := totalPagesAll - 1
					nChunkPAll := pEndAll - pStart + 1
					useSealLinearStage := e.kvQuant.IsSealKV() && e.optInFast && T > 64 && e.pipeSealAttnF16Rot != nil && e.pipeSealStageFP16 != nil && totalPagesAll <= 16384 && e.bindKVPrefillStage(ws, T, totalPagesAll, selInBuf6K) && e.kvPfStageActiveCapP >= totalPagesAll
					useSealSelStage := e.kvQuant.IsSealKV() && !useSealLinearStage && e.optInFast && T > 64 && e.pipeSealAttnF16Rot != nil && e.pipeSealStageFP16 != nil && e.kvSelUsedBits != nil && pStart > 0 && e.bindKVPrefillStage(ws, T, totalPagesAll, selInBuf6K) && (e.kvPfStageActiveCapP >= nChunkPAll+4096 || e.kvPfStageActiveCapP >= totalPagesAll)
					useSelectiveStage := (!e.kvQuant.IsSealKV() && e.optInFast && (basePos+T) > st.residentCells && pStart > 0 && ks.sysSegCount > 0 && pStart <= ks.touchedPages && e.kvSelUsedBits != nil && e.bindKVPrefillStage(ws, T, pStart, selInBuf6K)) || useSealSelStage
					batchT := ws.QSAScoreBatchTokens()
					if useCoarseToFine {
						batchT = qsaCoarseFineBatchT
					}
					minRefsKV := uint32(0)
					if useSelectiveStage && e.kvQuant == KVQuantINT8 && e.kvSelLogPages2 != nil {
						// 0-ULP Hot-Page Selective Staging: stage evicted pages with >= 8 references into 640 GB/s GDDR6
						// while cold (< 8 ref) pages stream seamlessly via idle PCIe inside QSAAttnV5's 25 ms GDDR6 window!
						minRefsKV = 8
					}
					var usedBitsBDA uint64
					var refCntBDA uint64
					if useSelectiveStage {
						usedBitsBDA = e.kvSelUsedBits.Addr
						nUsedW := uint32((totalB + 32) / 32)
						if nUsedW < 1 {
							nUsedW = 1
						}
						pcZ := isa.ElemPushConst{AAddr: usedBitsBDA, Count: nUsedW}
						_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZ), uint64(uint32(unsafe.Sizeof(pcZ))), (nUsedW+255)/256, 1, 1)
						pcZI := isa.ElemPushConst{AAddr: e.kvSelIndirect.Addr, Count: 8}
						_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZI), uint64(uint32(unsafe.Sizeof(pcZI))), 1, 1, 1)
						if minRefsKV > 0 {
							// Reuse unused 1 MiB kvSelLogPages2 as per-page reference counter (0 extra VRAM!)
							refCntBDA = e.kvSelLogPages2.Addr
							pcZR := isa.ElemPushConst{AAddr: refCntBDA, Count: uint32(totalB + 1)}
							_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZR), uint64(uint32(unsafe.Sizeof(pcZR))), (uint32(totalB+1)+255)/256, 1, 1)
						}
						e.hsaCtx.RecordBarrierCompute(e.cbA)
					}
					nSG := (totalB + 127) / 128
					nGroupsFull := (totalB + 7) / 8
					candBaseBDA := uint64(0)
					coarseQBDA := uint64(0)
					coarseSGBDA := uint64(0)
					oneShotCoarse := false
					if useCoarseToFine {
						candBaseBDA = ws.QSAGroupMax.Addr + (12 << 20)
						coarseQBDA = ws.QSAGroupMax.Addr + (30 << 20)
						coarseSGBDA = ws.QSAGroupMax.Addr
						totalTiles := (T + 63) / 64
						if totalTiles <= qsaCoarseMaxTiles && uint64(totalTiles)*uint64(nGroupsFull)*16 <= ws.QSAScores.Size {
							// One-shot Stage-1 Coarse for ALL tiles ONCE inside e.cbA BEFORE Queue-2 starts:
							// eliminates duplicate K reads AND 100% of QSACoarseScorer/QSACoarseTopC Queue-2 contention!
							oneShotCoarse = true
							coarsePerTile := 64 / qsaCoarseSubQ
							tilesPerCoarseWG := 64 / coarsePerTile
							totalCoarseQ := totalTiles * coarsePerTile
							pcPool := isa.QSAIdxPoolCoarseQPushConst{
								SrcQS8Addr: idxQF16BDA,
								DstQS8Addr: coarseQBDA,
								T:          uint32(T),
								NCoarseQ:   uint32(totalCoarseQ),
								SubQ:       uint32(qsaCoarseSubQ),
							}
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAIdxPoolCoarseQ, unsafe.Pointer(&pcPool), uint64(uint32(unsafe.Sizeof(pcPool))), uint32(totalCoarseQ), 1, 1)
							e.hsaCtx.RecordBarrierCompute(e.cbA)

							pcCSc := isa.QSACoarseScorerPushConst{
								CoarseQAddr:      coarseQBDA,
								PooledKAddr:      pooledS8BDA,
								CoarseScoresAddr: ws.QSAScores.Addr,
								CoarseSGMaxAddr:  coarseSGBDA,
								BasePos:          uint32(basePos),
								T:                uint32(T),
								NTiles:           uint32(totalTiles),
								NBlocks:          uint32(totalB),
								SinkBlocks:       64,
								RecentBlocks:     512,
								SubQ:             uint32(qsaCoarseSubQ),
							}
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSACoarseScorer, unsafe.Pointer(&pcCSc), uint64(uint32(unsafe.Sizeof(pcCSc))), uint32(nSG), uint32((totalTiles+tilesPerCoarseWG-1)/tilesPerCoarseWG), 1)
							e.hsaCtx.RecordBarrierCompute(e.cbA)

							pcTopC := isa.QSACoarseTopCPushConst{
								CoarseScoresAddr: ws.QSAScores.Addr,
								CoarseSGMaxAddr:  coarseSGBDA,
								CandBlocksAddr:   candBaseBDA,
								BasePos:          uint32(basePos),
								T:                uint32(T),
								NTiles:           uint32(totalTiles),
								NBlocks:          uint32(totalB),
								CandCount:        uint32(qsaCoarseCandCount),
							}
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSACoarseTopC, unsafe.Pointer(&pcTopC), uint64(uint32(unsafe.Sizeof(pcTopC))), uint32(totalTiles), 1, 1)
							e.hsaCtx.RecordBarrierCompute(e.cbA)
						}
					}
					recordScoreRange := func(cb *hsa.PM4Recorder, tStart, tEnd int, uBits uint64) {
						if useCoarseToFine {
							candSG := qsaCoarseCandCount / 128
							if oneShotCoarse {
								// Stage-2 Fine ONLY (candBlocks[0..totalTiles-1] already computed in one shot!)
								for tOff := tStart; tOff < tEnd; tOff += qsaCoarseFineBatchT {
									bt := tEnd - tOff
									if bt > qsaCoarseFineBatchT {
										bt = qsaCoarseFineBatchT
									}
									gmFP16Bytes := align64(uint64(bt) * uint64(candSG*8) * 4)
									sgAddr := ws.QSAGroupMax.Addr + gmFP16Bytes
									topFlags := uint32(2 | 4)
									if refCntBDA != 0 {
										topFlags |= 8
									}
									pcSc := isa.QSAScorerPushConst{
										IdxQAddr:          idxQF16BDA + uint64(tOff)*132*4,
										PooledKAddr:       pooledS8BDA,
										ScoresAddr:        ws.QSAScores.Addr,
										GroupMaxAddr:      ws.QSAGroupMax.Addr,
										SelAddr:           selBDA + uint64(tOff)*prefill.QSASelStride*4,
										WidthsAddr:        widthsBDA + uint64(tOff)*4,
										BasePos:           uint32(basePos + tOff),
										T:                 uint32(bt),
										NBlocks:           uint32(totalB),
										ResidentCells:     0,
										SelStride:         prefill.QSASelStride,
										TopKBlocks:        uint32(cfg.IdxTopK / cfg.CompressRatio),
										UsedBitsAddr:      uBits,
										ChosenBlocksAddr:  refCntBDA,
										Flags:             topFlags,
										SuperGroupMaxAddr: sgAddr,
										CandBlocksAddr:    candBaseBDA,
										CandCount:         uint32(qsaCoarseCandCount),
										TileBase:          uint32(tOff / 64),
									}
									_ = e.hsaCtx.RecordDispatch(cb, ps.pQSAScorerS8IndV4, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32(candSG), uint32((bt+63)/64), 1)
									e.hsaCtx.RecordBarrierCompute(cb)
									_ = e.hsaCtx.RecordDispatch(cb, ps.pQSATopKV3, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32(bt), 1, 1)
									e.hsaCtx.RecordBarrierCompute(cb)
								}
								return
							}
							// Fallback segmented Coarse-to-Fine when T > 18,432
							maxTiles := int(ws.QSAScores.Size / (uint64(nGroupsFull) * 16))
							if maxTiles > qsaCoarseMaxTiles {
								maxTiles = qsaCoarseMaxTiles
							}
							if maxTiles < 1 {
								maxTiles = 1
							}
							coarsePerTile := 64 / qsaCoarseSubQ
							tilesPerCoarseWG := 64 / coarsePerTile
							segStep := maxTiles * 64
							for segStart := tStart; segStart < tEnd; segStart += segStep {
								segEnd := segStart + segStep
								if segEnd > tEnd {
									segEnd = tEnd
								}
								segT := segEnd - segStart
								segTiles := (segT + 63) / 64
								segCoarseQ := segTiles * coarsePerTile

								pcPool := isa.QSAIdxPoolCoarseQPushConst{
									SrcQS8Addr: idxQF16BDA + uint64(segStart)*132*4,
									DstQS8Addr: coarseQBDA,
									T:          uint32(segT),
									NCoarseQ:   uint32(segCoarseQ),
									SubQ:       uint32(qsaCoarseSubQ),
								}
								_ = e.hsaCtx.RecordDispatch(cb, ps.pQSAIdxPoolCoarseQ, unsafe.Pointer(&pcPool), uint64(uint32(unsafe.Sizeof(pcPool))), uint32(segCoarseQ), 1, 1)
								e.hsaCtx.RecordBarrierCompute(cb)

								pcCSc := isa.QSACoarseScorerPushConst{
									CoarseQAddr:      coarseQBDA,
									PooledKAddr:      pooledS8BDA,
									CoarseScoresAddr: ws.QSAScores.Addr,
									CoarseSGMaxAddr:  coarseSGBDA,
									BasePos:          uint32(basePos + segStart),
									T:                uint32(segT),
									NTiles:           uint32(segTiles),
									NBlocks:          uint32(totalB),
									SinkBlocks:       64,
									RecentBlocks:     512,
									SubQ:             uint32(qsaCoarseSubQ),
								}
								_ = e.hsaCtx.RecordDispatch(cb, ps.pQSACoarseScorer, unsafe.Pointer(&pcCSc), uint64(uint32(unsafe.Sizeof(pcCSc))), uint32(nSG), uint32((segTiles+tilesPerCoarseWG-1)/tilesPerCoarseWG), 1)
								e.hsaCtx.RecordBarrierCompute(cb)

								pcTopC := isa.QSACoarseTopCPushConst{
									CoarseScoresAddr: ws.QSAScores.Addr,
									CoarseSGMaxAddr:  coarseSGBDA,
									CandBlocksAddr:   candBaseBDA,
									BasePos:          uint32(basePos + segStart),
									T:                uint32(segT),
									NTiles:           uint32(segTiles),
									NBlocks:          uint32(totalB),
									CandCount:        uint32(qsaCoarseCandCount),
								}
								_ = e.hsaCtx.RecordDispatch(cb, ps.pQSACoarseTopC, unsafe.Pointer(&pcTopC), uint64(uint32(unsafe.Sizeof(pcTopC))), uint32(segTiles), 1, 1)
								e.hsaCtx.RecordBarrierCompute(cb)

								for tOff := segStart; tOff < segEnd; tOff += qsaCoarseFineBatchT {
									bt := segEnd - tOff
									if bt > qsaCoarseFineBatchT {
										bt = qsaCoarseFineBatchT
									}
									gmFP16Bytes := align64(uint64(bt) * uint64(candSG*8) * 4)
									sgAddr := ws.QSAGroupMax.Addr + gmFP16Bytes
									topFlags := uint32(2 | 4)
									if refCntBDA != 0 {
										topFlags |= 8
									}
									pcSc := isa.QSAScorerPushConst{
										IdxQAddr:          idxQF16BDA + uint64(tOff)*132*4,
										PooledKAddr:       pooledS8BDA,
										ScoresAddr:        ws.QSAScores.Addr,
										GroupMaxAddr:      ws.QSAGroupMax.Addr,
										SelAddr:           selBDA + uint64(tOff)*prefill.QSASelStride*4,
										WidthsAddr:        widthsBDA + uint64(tOff)*4,
										BasePos:           uint32(basePos + tOff),
										T:                 uint32(bt),
										NBlocks:           uint32(totalB),
										ResidentCells:     0,
										SelStride:         prefill.QSASelStride,
										TopKBlocks:        uint32(cfg.IdxTopK / cfg.CompressRatio),
										UsedBitsAddr:      uBits,
										ChosenBlocksAddr:  refCntBDA,
										Flags:             topFlags,
										SuperGroupMaxAddr: sgAddr,
										CandBlocksAddr:    candBaseBDA,
										CandCount:         uint32(qsaCoarseCandCount),
										TileBase:          uint32((tOff - segStart) / 64),
									}
									_ = e.hsaCtx.RecordDispatch(cb, ps.pQSAScorerS8IndV4, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32(candSG), uint32((bt+63)/64), 1)
									e.hsaCtx.RecordBarrierCompute(cb)
									_ = e.hsaCtx.RecordDispatch(cb, ps.pQSATopKV3, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32(bt), 1, 1)
									e.hsaCtx.RecordBarrierCompute(cb)
								}
							}
							return
						}
						for tOff := tStart; tOff < tEnd; tOff += batchT {
							bt := tEnd - tOff
							if bt > batchT {
								bt = batchT
							}
							// Sub-slice SuperGroupMax F32 from the unused second half of ws.QSAGroupMax (0 extra VRAM!)
							gmFP16Bytes := align64(uint64(bt) * uint64(nSG*8) * 4)
							sgAddr := ws.QSAGroupMax.Addr + gmFP16Bytes
							topFlags := uint32(2 | 4)
							if refCntBDA != 0 {
								topFlags |= 8
							}
							pcSc := isa.QSAScorerPushConst{
								IdxQAddr:          idxQF16BDA + uint64(tOff)*132*4,
								PooledKAddr:       pooledS8BDA,
								ScoresAddr:        ws.QSAScores.Addr,
								GroupMaxAddr:      ws.QSAGroupMax.Addr,
								SelAddr:           selBDA + uint64(tOff)*prefill.QSASelStride*4,
								WidthsAddr:        widthsBDA + uint64(tOff)*4,
								BasePos:           uint32(basePos + tOff),
								T:                 uint32(bt),
								NBlocks:           uint32(totalB),
								ResidentCells:     0, // raw logical cell IDs -> resolved via ks.pageToSlotBuf (VRAM hit / SysRAM GTT miss)!
								SelStride:         prefill.QSASelStride,
								TopKBlocks:        uint32(cfg.IdxTopK / cfg.CompressRatio),
								UsedBitsAddr:      uBits,
								ChosenBlocksAddr:  refCntBDA,
								Flags:             topFlags, // S8 PooledK + FP16 GroupMax + SuperGroupMax (+ optional RefCnt)!
								SuperGroupMaxAddr: sgAddr,
							}
							if basePos+tOff+bt > cfg.IdxTopK+cfg.CompressRatio-1 && totalB > 0 {
								_ = e.hsaCtx.RecordDispatch(cb, ps.pQSAScorerS8V4, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32(nSG), uint32((bt+63)/64), 1)
								e.hsaCtx.RecordBarrierCompute(cb)
							}
							_ = e.hsaCtx.RecordDispatch(cb, ps.pQSATopKV3, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32(bt), 1, 1)
							e.hsaCtx.RecordBarrierCompute(cb)
						}
					}
					if !qsaSubmitted {
						recordScoreRange(e.cbA, 0, T, usedBitsBDA)
						if useCoarseToFine && computeLastLogits && T > 0 {
							// Refine the final 2 tiles (up to 128 tokens: prompt-end question/assistant prefix + GDN lead-in)
							// with 0-ULP exact full scoring (~1.4 ms at 132K, ~2.4 ms at 960K across 12 layers!) so GDN state
							// and next-token logits match 0-ULP full scoring across abrupt document->question topic transitions!
							tailT := 128
							if maxBT := ws.QSAScoreBatchTokens(); maxBT > 0 && tailT > maxBT {
								tailT = maxBT
							}
							if T < tailT {
								tailT = T
							}
							tailOff := T - tailT
							gmFP16Tail := align64(uint64(tailT) * uint64(nSG*8) * 4)
							tailFlags := uint32(2 | 4)
							if refCntBDA != 0 {
								tailFlags |= 8
							}
							pcTail := isa.QSAScorerPushConst{
								IdxQAddr:          idxQF16BDA + uint64(tailOff)*132*4,
								PooledKAddr:       pooledS8BDA,
								ScoresAddr:        ws.QSAScores.Addr,
								GroupMaxAddr:      ws.QSAGroupMax.Addr,
								SelAddr:           selBDA + uint64(tailOff)*prefill.QSASelStride*4,
								WidthsAddr:        widthsBDA + uint64(tailOff)*4,
								BasePos:           uint32(basePos + tailOff),
								T:                 uint32(tailT),
								NBlocks:           uint32(totalB),
								ResidentCells:     0,
								SelStride:         prefill.QSASelStride,
								TopKBlocks:        uint32(cfg.IdxTopK / cfg.CompressRatio),
								UsedBitsAddr:      usedBitsBDA,
								ChosenBlocksAddr:  refCntBDA,
								Flags:             tailFlags,
								SuperGroupMaxAddr: ws.QSAGroupMax.Addr + gmFP16Tail,
							}
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAScorerS8V4, unsafe.Pointer(&pcTail), uint64(uint32(unsafe.Sizeof(pcTail))), uint32(nSG), uint32((tailT+63)/64), 1)
							e.hsaCtx.RecordBarrierCompute(e.cbA)
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopKV3, unsafe.Pointer(&pcTail), uint64(uint32(unsafe.Sizeof(pcTail))), uint32(tailT), 1, 1)
							e.hsaCtx.RecordBarrierCompute(e.cbA)
						}
						if useSealLinearStage {
							e.cmdSealStageFP16Linear(e.cbA, st, l, totalPagesAll)
						} else if useSealSelStage {
							s2BDA, s2Bytes := sealStage2BDA, sealStage2Bytes
							if ws.QSAScores != nil && ws.QSAScores.Size > s2Bytes {
								s2BDA, s2Bytes = ws.QSAScores.Addr, ws.QSAScores.Size
							}
							e.cmdSealStageFP16Selective(e.cbA, st, l, pStart, pEndAll, s2BDA, s2Bytes)
						} else if useSelectiveStage {
							if minRefsKV > 0 && refCntBDA != 0 {
								e.cmdSelectiveStageEvictedKVRef(e.cbA, st, l, pStart, minRefsKV, refCntBDA)
							} else {
								e.cmdSelectiveStageEvictedKV(e.cbA, st, l, pStart)
							}
						} else {
							e.kvPfStageLayer = -1
							e.kvPfStageReadyP = 0
							e.sealPfStageMode = 0
						}
					}
				} else {
					e.kvPfStageLayer = -1
					e.kvPfStageReadyP = 0
					e.sealPfStageMode = 0
					if e.kvQuant.IsSealKV() && e.optInFast && T > 64 && e.pipeSealAttnF16Rot != nil && e.pipeSealStageFP16 != nil {
						totalPagesShort := (basePos + T + 3) / 4
						if e.bindKVPrefillStage(ws, T, totalPagesShort, selInBuf6K) && e.kvPfStageActiveCapP >= totalPagesShort {
							e.cmdSealStageFP16Linear(e.cbA, st, l, totalPagesShort)
						}
					}
					if newB > 0 {
						e.hsaCtx.RecordBarrierCompute(e.cbA)
						offB := uint64(firstB) * uint64(cfg.IdxKeyDim) * 4
						e.cmdCopyBytes(e.cbA, ws.QSAPooledKDev.Addr, ws.QSAPooledK.Addr+offB, uint64(newB)*uint64(cfg.IdxKeyDim)*4)
					}
					pcSel := isa.QSAScorerPushConst{
						SelAddr: selBDA, WidthsAddr: widthsBDA,
						BasePos: uint32(basePos), T: uint32(T),
						ResidentCells: 0, SelStride: prefill.QSASelStride,
						TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio),
					}
					_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSel), uint64(uint32(unsafe.Sizeof(pcSel))), uint32(T), 1, 1)
					e.hsaCtx.RecordBarrierCompute(e.cbA)
				}

				// ZERO-SYNC 1-CB Fused QSA Attn (VRAM hit + seamless SysRAM GTT cold miss) + AttnOut + FFNPrep!
				if !qsaSubmitted {
					if e.GPUProf != nil {
						e.GPUProf.SetScope("Prefill/QSA_Attn", l)
					}
					asyncKVGather := deferPCIeUplink && e.kvQueue != 0 && e.kvCB != nil
					if deferPCIeUplink {
						if !asyncKVGather {
							_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeKVGather, unsafe.Pointer(&pcGath), uint64(uint32(unsafe.Sizeof(pcGath))), uint32(nWriteP), 1, 1)
						}
						if newB > 0 {
							offB := uint64(firstB) * uint64(cfg.IdxKeyDim) * 4
							e.cmdCopyBytes(e.cbA, ws.QSAPooledKDev.Addr, ws.QSAPooledK.Addr+offB, uint64(newB)*uint64(cfg.IdxKeyDim)*4)
						}
					}
					e.recordPrefillQSAPart2Router(e.cbA, ps, st, l, gl, T, selBDA, widthsBDA, useQ16FFN)
					if e.GPUProf != nil {
						e.GPUProf.EndCB(e.cbA)
					}
					if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
						return nil, err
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
						return nil, err
					}
					var kvAsyncCB *hsa.PM4Recorder
					if !pendingSealJob.active && asyncKVGather {
						if err := e.waitKVPrefetch(); err != nil {
							return nil, err
						}
						const gathWGs = uint32(4)
						gridWGs := uint32(nWriteP)
						pcGathAsync := pcGath
						if gridWGs > gathWGs {
							gridWGs = gathWGs
							pcGathAsync.Flags |= gathWGs << 16
						}
						e.hsaCtx.BeginCmd(e.kvCB)
						_ = e.hsaCtx.RecordDispatch(e.kvCB, e.pipeKVGather, unsafe.Pointer(&pcGathAsync), uint64(uint32(unsafe.Sizeof(pcGathAsync))), gridWGs, 1, 1)
						if err := e.hsaCtx.EndCmd(e.kvCB); err != nil {
							return nil, err
						}
						kvAsyncCB = e.kvCB
					}
					var subErr error
					preCh, shExpSig, subErr = submitWaitCBAWithPre(l, shCB, kvAsyncCB)
					if subErr != nil {
						return nil, subErr
					}
					if pendingSealJob.active {
						// e.cbA has now completed on GPU (WaitTimeline returned), so sl.meanBuf and
						// ks.pageToSlotBuf are no longer referenced by cbA. Safely grow/evict and record
						// Queue-2 SealViterbi + KVGather. For layers l < 47, defer Queue-2 launch until
						// AFTER Layer l's MoE finishes (wait on pendingSem) so 10 KiB-LDS Viterbi runs
						// concurrently with Layer l+1's <=28 KiB-LDS GDN layers instead of LDS-locking
						// Layer l's 41.5 KiB-LDS FusedMoEGuS8V2M256 (-250 ms)!
						sealQ2CB, errRec := e.recordSealDeferredQ2(st, pendingSealJob)
						if errRec != nil {
							return nil, errRec
						}
						launchDuringMoE := (os.Getenv("SINFERENCE_SEAL_Q2_LAUNCH") == "during_moe")
						if !launchDuringMoE {
							// Defer ALL QSA layers (including Layer 47!) until after the layer's MoE
							// completes (pendingSem), so Queue-2 Viterbi never contends with 41.5 KiB-LDS
							// FusedMoEGuS8V2M256. Layer 47 overlaps with LMHead/MTPKV and waits at chunk end.
							deferredSealQ2CB = sealQ2CB
						} else {
							e.kvSemSeq++
							kvGathSig := e.kvSemSeq
							waitSemQ2 := e.semGPU
							waitValQ2 := shExpSig
							if waitValQ2 == 0 {
								waitSemQ2 = nil
							}
							if err := e.hsaCtx.SubmitTimeline(e.kvQueue, sealQ2CB, waitSemQ2, waitValQ2, e.kvSem, kvGathSig); err != nil {
								return nil, err
							}
							e.kvPrefetchSig = kvGathSig
							e.kvPrefetchLayer = -2
						}
					}
				}
				if useDiffIdxS8 {
					// GPU pQSAQuantPoolK already appended [firstB..totalB-1] into st.idxPoolS8Buf[l]!
					st.idxPoolS8Synced[l] = totalB
				}
				// Async host indexer state sync overlapped with MoE & next 3 GDN layers (0 ms critical path)!
				kd := cfg.IdxKeyDim
				idxSyncWG.Add(1)
				go func(layerIdx, fB, tB, nB, bPos, tokLen int, normW []float32) {
					defer idxSyncWG.Done()
					var tIdxSync time.Time
					if e.GPUProf != nil {
						tIdxSync = time.Now()
					}
					if bPos == 0 && tokLen > 0 {
						rmsNormCPU(st.idxDead[layerIdx], ws.HHostIdxK[:kd], normW, cfg.RMSNormEps)
						if e.ropeMScale != 1.0 {
							for d := 0; d < cfg.RoPEDim; d++ {
								st.idxDead[layerIdx][d] *= e.ropeMScale
							}
						}
					}
					if nB > 0 {
						st.idxPooled[layerIdx] = append(st.idxPooled[layerIdx], ws.HQSAPooledK[fB*kd:tB*kd]...)
						if e.optInFast && !e.gpuDecodeIdxEnabled() {
							st.syncIdxPooledS8(layerIdx, kd)
						}
					}
					newRawLen := bPos + tokLen
					remStart := tB * cfg.CompressRatio
					st.idxKRaw[layerIdx].ResetAt(remStart)
					for pos := remStart; pos < newRawLen; pos++ {
						t := pos - bPos
						row := make([]float32, kd)
						copy(row, ws.HHostIdxK[t*kd:(t+1)*kd])
						st.idxKRaw[layerIdx].Append(row)
					}
					if e.GPUProf != nil {
						e.GPUProf.RecordCPU("Prefill/QSA", "IndexerSyncCPU", float64(time.Since(tIdxSync).Microseconds()))
					}
				}(l, firstB, totalB, newB, basePos, T, gl.idxKNorm)
				if prof != nil {
					prof.QSAMS += float64(time.Since(t0).Microseconds()) / 1000.0
				}
			} else {
				if shortCtx {
					if e.GPUProf != nil {
						e.GPUProf.SetScope("Prefill/QSA_Attn", l)
					}
					pcSel := isa.QSAScorerPushConst{
						SelAddr: selBDA, WidthsAddr: widthsBDA,
						BasePos: uint32(basePos), T: uint32(T),
						ResidentCells: 0, SelStride: prefill.QSASelStride,
						TopKBlocks: uint32(cfg.IdxTopK / cfg.CompressRatio),
					}
					_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSel), uint64(uint32(unsafe.Sizeof(pcSel))), uint32(T), 1, 1)
					e.hsaCtx.RecordBarrierCompute(e.cbA)
					e.recordPrefillQSAPart2(e.cbA, ps, st, l, gl, T, selBDA, widthsBDA, useQ16FFN)
				}
				if e.GPUProf != nil {
					e.GPUProf.EndCB(e.cbA)
				}
				if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
					return nil, err
				}
				if err := submitWaitCBA(); err != nil {
					return nil, err
				}
				if prof != nil {
					prof.QSAMS += float64(time.Since(t0).Microseconds()) / 1000.0
					t0 = time.Now()
				}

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
					nBlocks := len(st.idxPooled[l]) / cfg.IdxKeyDim
					if err := e.ensureQSAScoreBuffersWithBudget(st, ws, nBlocks); err != nil {
						return nil, err
					}
					if nBlocks > 0 {
						copy(ws.HQSAPooledK[:nBlocks*cfg.IdxKeyDim], st.idxPooled[l][:nBlocks*cfg.IdxKeyDim])
					}

					e.hsaCtx.BeginCmd(e.cbA)
					if e.GPUProf != nil {
						e.GPUProf.BeginCB(e.cbA, "Prefill/QSA_Score", l)
					}
					pooledF32BDA := ws.QSAPooledK.Addr
					if nBlocks > 0 {
						needF32Bytes := uint64(nBlocks) * uint64(cfg.IdxKeyDim) * 4
						if ws.QSAPooledKDev != nil && needF32Bytes <= ws.QSAPooledKDev.Size {
							e.cmdCopyBytes(e.cbA, ws.QSAPooledK.Addr, ws.QSAPooledKDev.Addr, needF32Bytes)
							e.hsaCtx.RecordBarrierCompute(e.cbA)
							pooledF32BDA = ws.QSAPooledKDev.Addr
						}
					}
					totalPagesAll := (basePos + T + 3) / 4
					pEndAll := totalPagesAll - 1
					nChunkPAll := pEndAll - pStart + 1
					useSealLinearStage := e.kvQuant.IsSealKV() && e.optInFast && T > 64 && e.pipeSealAttnF16Rot != nil && e.pipeSealStageFP16 != nil && totalPagesAll <= 16384 && e.bindKVPrefillStage(ws, T, totalPagesAll, selInBuf6K) && e.kvPfStageActiveCapP >= totalPagesAll
					useSealSelStage := e.kvQuant.IsSealKV() && !useSealLinearStage && e.optInFast && T > 64 && e.pipeSealAttnF16Rot != nil && e.pipeSealStageFP16 != nil && e.kvSelUsedBits != nil && pStart > 0 && e.bindKVPrefillStage(ws, T, totalPagesAll, selInBuf6K) && (e.kvPfStageActiveCapP >= nChunkPAll+4096 || e.kvPfStageActiveCapP >= totalPagesAll)
					useSelectiveStage := (!e.kvQuant.IsSealKV() && e.optInFast && (basePos+T) > st.residentCells && pStart > 0 && ks.sysSegCount > 0 && pStart <= ks.touchedPages && e.kvSelUsedBits != nil && e.bindKVPrefillStage(ws, T, pStart, selInBuf6K)) || useSealSelStage
					var usedBitsBDA uint64
					if useSelectiveStage {
						usedBitsBDA = e.kvSelUsedBits.Addr
						nUsedW := uint32((nBlocks + 32) / 32)
						if nUsedW < 1 {
							nUsedW = 1
						}
						pcZ := isa.ElemPushConst{AAddr: usedBitsBDA, Count: nUsedW}
						_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZ), uint64(uint32(unsafe.Sizeof(pcZ))), (nUsedW+255)/256, 1, 1)
						pcZI := isa.ElemPushConst{AAddr: e.kvSelIndirect.Addr, Count: 8}
						_ = e.hsaCtx.RecordDispatch(e.cbA, e.pipeZeroBuf, unsafe.Pointer(&pcZI), uint64(uint32(unsafe.Sizeof(pcZI))), 1, 1, 1)
						e.hsaCtx.RecordBarrierCompute(e.cbA)
					}
					batchT := ws.QSAScoreBatchTokens()
					for tOff := 0; tOff < T; tOff += batchT {
						bt := T - tOff
						if bt > batchT {
							bt = batchT
						}
						pcSc := isa.QSAScorerPushConst{
							IdxQAddr:      ws.HostIdxQ.Addr + uint64(tOff)*uint64(cfg.IdxHeads*cfg.IdxKeyDim)*4,
							PooledKAddr:   pooledF32BDA,
							ScoresAddr:    ws.QSAScores.Addr,
							GroupMaxAddr:  ws.QSAGroupMax.Addr,
							SelAddr:       selBDA + uint64(tOff)*prefill.QSASelStride*4,
							WidthsAddr:    widthsBDA + uint64(tOff)*4,
							BasePos:       uint32(basePos + tOff),
							T:             uint32(bt),
							NBlocks:       uint32(nBlocks),
							ResidentCells: 0,
							SelStride:     prefill.QSASelStride,
							TopKBlocks:    uint32(cfg.IdxTopK / cfg.CompressRatio),
							UsedBitsAddr:  usedBitsBDA,
						}
						if basePos+tOff+bt > cfg.IdxTopK+cfg.CompressRatio-1 && nBlocks > 0 {
							_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSAScorer, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32((nBlocks+63)/64), uint32((bt+127)/128), 1)
							e.hsaCtx.RecordBarrierCompute(e.cbA)
						}
						_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pQSATopK, unsafe.Pointer(&pcSc), uint64(uint32(unsafe.Sizeof(pcSc))), uint32(bt), 1, 1)
						e.hsaCtx.RecordBarrierCompute(e.cbA)
					}
					if useSealLinearStage {
						e.cmdSealStageFP16Linear(e.cbA, st, l, totalPagesAll)
					} else if useSealSelStage {
						s2BDA, s2Bytes := sealStage2BDA, sealStage2Bytes
						if ws.QSAScores != nil && ws.QSAScores.Size > s2Bytes {
							s2BDA, s2Bytes = ws.QSAScores.Addr, ws.QSAScores.Size
						}
						e.cmdSealStageFP16Selective(e.cbA, st, l, pStart, pEndAll, s2BDA, s2Bytes)
					} else if useSelectiveStage {
						e.cmdSelectiveStageEvictedKV(e.cbA, st, l, pStart)
					} else {
						e.kvPfStageLayer = -1
						e.kvPfStageReadyP = 0
						e.sealPfStageMode = 0
					}
					if e.GPUProf != nil {
						e.GPUProf.SetScope("Prefill/QSA_Attn", l)
					}
					e.recordPrefillQSAPart2(e.cbA, ps, st, l, gl, T, selBDA, widthsBDA, useQ16FFN)
					if e.GPUProf != nil {
						e.GPUProf.EndCB(e.cbA)
					}
					if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
						return nil, err
					}
					if err := e.hsaCtx.SubmitAndWait(0, e.cbA); err != nil {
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
		}

		// --- Routed MoE: 1-Flush-Per-Layer Buf12K + Speculative Pre-Streamed Batch 0 + Zero-Bubble Timeline Chaining! ---
		var preSlots []prefill.RingSlotInfo
		var preSlotByID *[512]int
		preHalf := -1
		if preCh != nil {
			res := <-preCh
			preHalf = res.half
			preSlots = res.slots
			preSlotByID = &res.slotByID
		}
		// Launch async compact IQ4_XS embedding staging for MTP tokens[1:] during Layer 47 MoE (~1 ms hidden behind ~15 ms GPU!)
		// Safe because ws.HostR is untouched after Layer 1 PLE finishes.
		var mtpEmbStageDone chan struct{}
		if l == cfg.BlockCount-1 && needMTP && T > 1 && e.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && cfg.D%256 == 0 && e.mtp.preFcNormEmbGPU != 0 && ps.pMTPEmbNormF16 != nil {
			mtpEmbStageDone = make(chan struct{})
			subToks := tokens[1:]
			rb := int(embRB)
			go func() {
				defer close(mtpEmbStageDone)
				nSub := len(subToks)
				nW := 12
				if nSub < nW {
					nW = nSub
				}
				var wg sync.WaitGroup
				ch := (nSub + nW - 1) / nW
				for w := 0; w < nW; w++ {
					s := w * ch
					if s >= nSub {
						break
					}
					en := s + ch
					if en > nSub {
						en = nSub
					}
					wg.Add(1)
					go func(start, end int) {
						defer wg.Done()
						for t := start; t < end; t++ {
							embOff := uint64(subToks[t]) * embRB
							copy(ws.HHostRBytes[t*rb:(t+1)*rb], e.tokenEmbdData[embOff:embOff+embRB])
						}
					}(s, en)
				}
				wg.Wait()
			}()
		}
		var fusedHC *moeFusedHCParams
		if e.optInFast && canSingleFlush && ps.pWaveReduceHC != nil && l+1 < cfg.BlockCount && !e.layers[l+1].hasPLE && (l+1) >= 2 && (l+1) <= 46 {
			var espAddr uint64
			var espSc float32
			espAdd := false
			if espOn && e.espLoaded && e.espDirs[l] != 0 {
				espAddr = e.espDirs[l]
				espSc = e.espScales[l]
				espAdd = e.espModeAdd
			}
			fusedHC = &moeFusedHCParams{
				normBDA:   e.layers[l+1].hcAttnNorm,
				espAddr:   espAddr,
				espSc:     espSc,
				espAdd:    espAdd,
				useQ16In:  true,
				useQ16Out: true,
			}
		}
		var moeErr error
		var hcFusedDone bool
		pendingSem, prevPreHalfFreeSem, lastMoEHalf, hcFusedDone, moeErr = e.runPrefillMoELayer(ps, l, T, useQ16FFN, false, fusedHC, shExpSig, preHalf, preSlots, preSlotByID)
		prevLayerFusedHC = hcFusedDone
		if moeErr != nil {
			if mtpEmbStageDone != nil {
				<-mtpEmbStageDone
			}
			return nil, fmt.Errorf("layer %d MoE: %w", l, moeErr)
		}
		if deferredSealQ2CB != nil {
			e.kvSemSeq++
			kvGathSig := e.kvSemSeq
			waitSemQ2 := e.semGPU
			waitValQ2 := pendingSem
			if waitValQ2 == 0 {
				waitSemQ2 = nil
			}
			if err := e.hsaCtx.SubmitTimeline(e.kvQueue, deferredSealQ2CB, waitSemQ2, waitValQ2, e.kvSem, kvGathSig); err != nil {
				return nil, err
			}
			e.kvPrefetchSig = kvGathSig
			e.kvPrefetchLayer = -2
		}
		if mtpEmbStageDone != nil {
			<-mtpEmbStageDone
		}
	}

	st.Pos += T

	// 4. Final Layer-47 flush -> RFull + MTP KV population + Last-token Logits (600 GB/s Q6_K!)
	if prof != nil {
		t0 = time.Now()
	}
	fusedMTP := needMTP && T > 1 && e.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && cfg.D%256 == 0 && e.mtp.preFcNormEmbGPU != 0 && ps.pMTPEmbNormF16 != nil && (T-1) <= ws.MaxTokens()
	if !computeLastLogits && !needMTP && pendingSem > 0 {
		if err := e.hsaCtx.WaitTimeline(e.semGPU, pendingSem, math.MaxUint64); err != nil {
			return nil, err
		}
		pendingSem = 0
		if e.GPUProf != nil {
			_ = e.GPUProf.Flush()
		}
	}
	if computeLastLogits || needMTP {
		e.hsaCtx.BeginCmd(e.cbA)
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbA, "Prefill/LMHead", -1)
		}
		if needMTP {
			// Flush all T tokens' Layer 47 PrevOut + ESP(47) into ws.RFull.
			// When fusedMTP is active, ALSO fuse m.preFcNormHidGPU RMSNorm -> ws.Buf10K FP16 in the SAME pass
			// (saves 1.68 GB GDDR6 + eliminates the separate MTPKV CB & CPU/GPU bubble!).
			var fl uint32 = 1 // HasPrev=1, F32
			var normWAddr, xnOutAddr uint64
			if fusedMTP {
				fl |= 2 | 64 // DoNorm=1, XNOutF16=1 -> ws.Buf10K ready for fcHid!
				normWAddr = e.mtp.preFcNormHidGPU
				xnOutAddr = ws.Buf10K.Addr
			}
			var espAddr uint64
			var espSc float32
			if espOn && e.espLoaded && e.espDirs[cfg.BlockCount-1] != 0 {
				espAddr = e.espDirs[cfg.BlockCount-1]
				espSc = e.espScales[cfg.BlockCount-1]
				fl |= 32
				if e.espModeAdd {
					fl |= 128
				}
			}
			pcFl := isa.PrefillHCWriteNormPushConst{
				RFullAddr: ws.RFull.Addr, PrevOutAddr: ws.PrevOut.Addr, PrevInjAddr: ws.PrevInj.Addr,
				NormWAddr: normWAddr, XNOutAddr: xnOutAddr,
				ESPDirAddr: espAddr, ESPScale: espSc, T: uint32(T), Flags: fl,
			}
			_ = e.hsaCtx.RecordDispatch(e.cbA, ps.pHCWriteNormQ16, unsafe.Pointer(&pcFl), uint64(uint32(unsafe.Sizeof(pcFl))), uint32(T), 1, 1)
			e.hsaCtx.RecordBarrierCompute(e.cbA)
			lastRByteOff := uint64(T-1) * uint64(cfg.HCD) * 4
			e.cmdCopyBytes(e.cbA, ws.RFull.Addr+lastRByteOff, e.scRHost.Addr, uint64(cfg.HCD*4))
			if computeLastLogits {
				// Copy last token's already-flushed R into e.scR -> run T=1 output_hc collapse + output.weight!
				e.cmdCopyBytes(e.cbA, ws.RFull.Addr+lastRByteOff, e.scR.Addr, uint64(cfg.HCD*4))
				e.hsaCtx.RecordBarrierCompute(e.cbA)
				e.recordHCReadBatch(e.cbA, 1, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 0, false, -1)
				e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.Addr, e.scLogits.Addr, 1, 1.0, 0)
			}
			if fusedMTP {
				if e.GPUProf != nil {
					e.GPUProf.SetScope("Prefill/MTPKV", -1)
				}
				e.recordMTPKVPrefillBody(e.cbA, ps, T-1, 0, basePos, true, true)
			}
		} else {
			// Fast path (no MTP): copy ONLY last token's (RFull, PrevOut, PrevInj) -> e.scR/scPrevOut/scPrevInj + T=1 output!
			if espOn && e.espLoaded {
				if e.espModeAdd {
					e.hESPFlag[0] = 2
				} else {
					e.hESPFlag[0] = 1
				}
			} else {
				e.hESPFlag[0] = 0
			}
			e.cmdCopyBytes(e.cbA, ws.RFull.Addr+uint64(T-1)*uint64(cfg.HCD)*4, e.scR.Addr, uint64(cfg.HCD*4))
			e.cmdCopyBytes(e.cbA, ws.PrevOut.Addr+uint64(T-1)*uint64(cfg.D)*4, e.scPrevOut.Addr, uint64(cfg.D*4))
			e.cmdCopyBytes(e.cbA, ws.PrevInj.Addr+uint64(T-1)*4*4, e.scPrevInj.Addr, 16)
			e.hsaCtx.RecordBarrierCompute(e.cbA)
			e.recordHCReadBatch(e.cbA, 1, e.outputHCNorm, e.outputHCDown, e.outputHCUp, gpuTensor{}, false, 1, false, cfg.BlockCount-1)
			e.cmdCopyF32(e.cbA, e.scR.Addr, e.scRHost.Addr, cfg.HCD)
			e.cmdMatVecBatch(e.cbA, e.outputWeight, e.scX.Addr, e.scLogits.Addr, 1, 1.0, 0)
		}
		if e.GPUProf != nil {
			e.GPUProf.EndCB(e.cbA)
		}
		if err := e.hsaCtx.EndCmd(e.cbA); err != nil {
			return nil, err
		}
		if err := submitWaitCBA(); err != nil {
			return nil, err
		}

		if needMTP {
			if fusedMTP {
				if e.mtp.idxQKProj.bda != 0 {
					e.mtp.recordIdxKFlat(basePos, ws.HHostIdxK[:(T-1)*cfg.IdxKeyDim], T-1)
				}
				e.mtp.kvPos = basePos + (T - 1)
				copy(st.LastR[:cfg.HCD], e.hR[:cfg.HCD])
			} else {
				var nextLastR [10240]float32
				copy(nextLastR[:cfg.HCD], e.hR[:cfg.HCD])
				if T > 1 {
					if err := e.populateMTPKVPrefill(ps, tokens[1:], basePos); err != nil {
						return nil, fmt.Errorf("populateMTPKVPrefill: %w", err)
					}
				}
				copy(st.LastR[:cfg.HCD], nextLastR[:cfg.HCD])
			}
		} else {
			copy(st.LastR[:cfg.HCD], e.hR[:cfg.HCD])
		}
	}
	if e.kvQuant.IsSealKV() {
		// Wait for Layer 47's async Queue-2 Viterbi seal + KVGather (already overlapped with Layer 47 MoE + LMHead!)
		if err := e.waitKVPrefetch(); err != nil {
			return nil, err
		}
		e.sealStageActive = false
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

	// Process in one single GPU pass for all N <= ws.MaxTokens() when using GPU IQ4_XS emb+norm
	// (22 MB raw IQ4_XS vs 168 MB FP32 -> 0 CPU dequant, 7.5x less PCIe, 1 single SubmitAndWait!).
	useGPUIQ4XS := e.tokenEmbdInfo.Type == gguf.TypeIQ4_XS && cfg.D%256 == 0 && m.preFcNormEmbGPU != 0 && ps.pMTPEmbNormF16 != nil
	maxSub := 8192
	if useGPUIQ4XS && ws.MaxTokens() > maxSub {
		maxSub = ws.MaxTokens()
	}
	for off := 0; off < N; off += maxSub {
		subN := N - off
		if subN > maxSub {
			subN = maxSub
		}
		subToks := nextTokens[off : off+subN]

		// 1. Parallel CPU staging into ws.HostR: compact raw IQ4_XS (~1 ms) or fallback F32 dequant+RMSNorm
		nW := 16
		if subN < nW {
			nW = subN
		}
		var wg sync.WaitGroup
		var firstErr error
		var errMu sync.Mutex
		chunk := (subN + nW - 1) / nW
		for w := 0; w < nW; w++ {
			s := w * chunk
			if s >= subN {
				break
			}
			en := s + chunk
			if en > subN {
				en = subN
			}
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				if useGPUIQ4XS {
					rb := int(embRB)
					for t := start; t < end; t++ {
						embOff := uint64(subToks[t]) * embRB
						copy(ws.HHostRBytes[t*rb:(t+1)*rb], e.tokenEmbdData[embOff:embOff+embRB])
					}
					return
				}
				var emb [2560]float32
				for t := start; t < end; t++ {
					embOff := uint64(subToks[t]) * embRB
					if err := quant.DequantizeRow(e.tokenEmbdInfo.Type, e.tokenEmbdData[embOff:embOff+embRB], emb[:]); err != nil {
						errMu.Lock()
						if firstErr == nil {
							firstErr = err
						}
						errMu.Unlock()
						return
					}
					rmsNormCPU(ws.HHostR[t*cfg.D:(t+1)*cfg.D], emb[:], m.preFcNormEmb, cfg.RMSNormEps)
				}
			}(s, en)
		}
		wg.Wait()
		if firstErr != nil {
			return firstErr
		}

		// 2. Single GPU command buffer for entire subN-token MTP KV + IdxK projection
		e.hsaCtx.BeginCmd(e.cbA)
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbA, "Prefill/MTPKV", -1)
		}
		e.recordMTPKVPrefillBody(e.cbA, ps, subN, off, startPos+off, useGPUIQ4XS, false)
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

// recordMTPKVPrefillBody records the GPU-batched MTP KV + Block Indexer projection into cb.
// When hidAlreadyNormed is true, ws.Buf10K already contains preFcNormHidGPU(R_48[0..subN-1]) in FP16
// (fused into Layer 47's final pHCWriteNormQ16 flush!).
func (e *Engine) recordMTPKVPrefillBody(cb *hsa.PM4Recorder, ps *prefillState, subN, rOff, startPos int, useGPUIQ4XS, hidAlreadyNormed bool) {
	m := e.mtp
	ws := ps.ws
	cfg := &e.Cfg

	// 2a. Decode raw IQ4_XS + RMSNorm -> ws.XFP16[subN, D] f16 (or convert F32 HostR -> ws.XFP16)
	if useGPUIQ4XS {
		pcME := isa.PrefillMTPEmbNormPushConst{
			RawAddr:    ws.HostR.Addr,
			LutAddr:    e.lutIQ4BDA,
			NormWAddr:  m.preFcNormEmbGPU,
			OutF16Addr: ws.XFP16.Addr,
			T:          uint32(subN),
			D:          uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pMTPEmbNormF16, unsafe.Pointer(&pcME), uint64(uint32(unsafe.Sizeof(pcME))), uint32(subN), 1, 1)
	} else {
		totalEmbV4 := uint32((subN * cfg.D) / 4)
		pcConvEmb := isa.QuantPushConst{SrcAddr: ws.HostR.Addr, DstAddr: ws.XFP16.Addr, Rows: uint32(subN), Cols: uint32(cfg.D)}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pConvF16, unsafe.Pointer(&pcConvEmb), uint64(uint32(unsafe.Sizeof(pcConvEmb))), (totalEmbV4+127)/128, 1, 1)
	}

	// 2b. Optional RMSNorm R_48[rOff..rOff+subN-1] with m.preFcNormHidGPU -> ws.Buf10K[subN, 4, D] f16
	if !hidAlreadyNormed {
		rSrcBDA := ws.RFull.Addr + uint64(rOff)*uint64(cfg.HCD)*4
		pcNormH := isa.PrefillHCWriteNormPushConst{
			RFullAddr:   rSrcBDA,
			PrevOutAddr: ws.PrevOut.Addr,
			PrevInjAddr: ws.PrevInj.Addr,
			NormWAddr:   m.preFcNormHidGPU,
			XNOutAddr:   ws.Buf10K.Addr,
			T:           uint32(subN),
			Flags:       2 | 64, // DoNorm=1, XNOutF16=1, HasPrev=0, F32 RFull
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pHCWriteNormQ16, unsafe.Pointer(&pcNormH), uint64(uint32(unsafe.Sizeof(pcNormH))), uint32(subN), 1, 1)
	}
	e.hsaCtx.RecordBarrierCompute(cb)

	// 2c. CoopMatrix GEMMs: fcEmb([subN, D]) -> ws.X, fcHid([4*subN, D]) -> ws.RFull[0..subN-1]
	// For large prefill chunks (subN >= 256), run Q8_0 or BF16 fcEmb & fcHid via 301-TOPS per-row S8 CoopMatrix (~2.5x faster!).
	if e.optInFast && subN >= 256 && ((m.fcEmb.typ == gguf.TypeQ8_0 && m.fcHid.typ == gguf.TypeQ8_0 && ps.pDequantQ8S8Row != nil) || (m.fcEmb.typ == gguf.TypeBF16 && m.fcHid.typ == gguf.TypeBF16 && ps.pDequantBF16S8 != nil)) && ps.pGemmS8Row != nil && ps.pQuantRowF16S8 != nil {
		hidRows := subN * cfg.HC
		embS8BDA := ws.Buf12K.Addr
		embScBDA := embS8BDA + align64(uint64(subN)*uint64(cfg.D))
		hidS8BDA := embScBDA + align64(uint64(subN)*4)
		hidScBDA := hidS8BDA + align64(uint64(hidRows)*uint64(cfg.D))

		wEmbS8BDA := ws.WFP16.Addr
		wEmbScBDA := wEmbS8BDA + align64(uint64(m.fcEmb.rows)*uint64(m.fcEmb.cols))
		wHidS8BDA := wEmbScBDA + align64(uint64(m.fcEmb.rows)*4)
		wHidScBDA := wHidS8BDA + align64(uint64(m.fcHid.rows)*uint64(m.fcHid.cols))

		qRowDispatch := func(srcBDA, dstBDA, scBDA uint64, rows, cols int) {
			pc := isa.QuantPushConst{SrcAddr: srcBDA, DstAddr: dstBDA, ScaleAddr: scBDA, Rows: uint32(rows), Cols: uint32(cols)}
			gx := uint32(rows)
			gy := uint32(1)
			if rows > 32768 {
				gx = 32768
				gy = uint32((rows + 32767) / 32768)
			}
			_ = e.hsaCtx.RecordDispatch(cb, ps.pQuantRowF16S8, unsafe.Pointer(&pc), uint64(uint32(unsafe.Sizeof(pc))), gx, gy, 1)
		}
		qRowDispatch(ws.XFP16.Addr, embS8BDA, embScBDA, subN, cfg.D)
		qRowDispatch(ws.Buf10K.Addr, hidS8BDA, hidScBDA, hidRows, cfg.D)
		pDq := ps.pDequantBF16S8
		if m.fcEmb.typ == gguf.TypeQ8_0 {
			pDq = ps.pDequantQ8S8Row
		}
		pcWE := isa.QuantPushConst{SrcAddr: m.fcEmb.bda, DstAddr: wEmbS8BDA, ScaleAddr: wEmbScBDA, Rows: m.fcEmb.rows, Cols: m.fcEmb.cols}
		_ = e.hsaCtx.RecordDispatch(cb, pDq, unsafe.Pointer(&pcWE), uint64(uint32(unsafe.Sizeof(pcWE))), m.fcEmb.rows, 1, 1)
		pcWH := isa.QuantPushConst{SrcAddr: m.fcHid.bda, DstAddr: wHidS8BDA, ScaleAddr: wHidScBDA, Rows: m.fcHid.rows, Cols: m.fcHid.cols}
		_ = e.hsaCtx.RecordDispatch(cb, pDq, unsafe.Pointer(&pcWH), uint64(uint32(unsafe.Sizeof(pcWH))), m.fcHid.rows, 1, 1)
		e.hsaCtx.RecordBarrierCompute(cb)

		pcGE := isa.PrefillGemmPushConst{
			XAddr: embS8BDA, WAddr: wEmbS8BDA, XScaleAddr: embScBDA, WScaleAddr: wEmbScBDA, YAddr: ws.X.Addr,
			M: uint32(subN), N: m.fcEmb.rows, K: m.fcEmb.cols, Scale: 1.0,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmS8Row, unsafe.Pointer(&pcGE), uint64(uint32(unsafe.Sizeof(pcGE))), (m.fcEmb.rows+127)/128, uint32((subN+127)/128), 1)
		pcGH := isa.PrefillGemmPushConst{
			XAddr: hidS8BDA, WAddr: wHidS8BDA, XScaleAddr: hidScBDA, WScaleAddr: wHidScBDA, YAddr: ws.RFull.Addr,
			M: uint32(hidRows), N: m.fcHid.rows, K: m.fcHid.cols, Scale: 1.0,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmS8Row, unsafe.Pointer(&pcGH), uint64(uint32(unsafe.Sizeof(pcGH))), (m.fcHid.rows+127)/128, uint32((hidRows+127)/128), 1)
		e.hsaCtx.RecordBarrierCompute(cb)
	} else {
		e.cmdPrefillDenseFP16F16X(cb, ps, m.fcEmb, ws.XFP16.Addr, ws.X.Addr, 0, subN, 0)
		e.cmdPrefillDenseFP16F16X(cb, ps, m.fcHid, ws.Buf10K.Addr, ws.RFull.Addr, 0, subN*cfg.HC, 0)
	}

	// 2d. Fuse ws.RFull[t, c, d] = ws.X[t, d] + ws.RFull[t, c, d]
	pcFuse := isa.ElemPushConst{AAddr: ws.X.Addr, BAddr: ws.RFull.Addr, CAddr: ws.RFull.Addr, Count: uint32(cfg.D)}
	_ = e.hsaCtx.RecordDispatch(cb, e.pipeMTPFuseR, unsafe.Pointer(&pcFuse), uint64(uint32(unsafe.Sizeof(pcFuse))), uint32((cfg.HCD+127)/128), uint32(subN), 1)
	e.hsaCtx.RecordBarrierCompute(cb)

	// 2e. MTP Attention HC Read: collapses ws.RFull[0..subN-1] -> ws.X[subN, D] FP16 (ready for FP16 CoopMatrix!)
	e.cmdPrefillHCRead(cb, ps, subN, m.hcAttnNorm, m.hcAttnDown, m.hcAttnUp, gpuTensor{}, false, false, false, false, false, false, -1, false, 0)

	// 2f. Project K, V into ws.Buf6K and write S8 KV cache into m.kCache/vCache (ring-mod m.resCells)
	kvBytes := align64(uint64(subN) * uint64(cfg.NHeadKV*cfg.HeadDim) * 4)
	kBDA := ws.Buf6K.Addr
	vBDA := kBDA + kvBytes
	idxKBDA := vBDA + kvBytes
	e.cmdPrefillDenseFP16F16X(cb, ps, m.attnK, ws.X.Addr, kBDA, 0, subN, 0)
	e.cmdPrefillDenseFP16F16X(cb, ps, m.attnV, ws.X.Addr, vBDA, 0, subN, 0)

	pcQNorm := isa.QSANormRoPEKVBatchPushConst{
		QFullAddr:       ws.Buf12K.Addr,
		KInAddr:         kBDA,
		VInAddr:         vBDA,
		QNormWAddr:      m.attnQNorm,
		KNormWAddr:      m.attnKNorm,
		KCacheAddr:      m.kCache.Addr,
		VCacheAddr:      m.vCache.Addr,
		KScaleAddr:      m.kScale.Addr,
		VScaleAddr:      m.vScale.Addr,
		BasePos:         uint32(startPos),
		ResidentCells:   uint32(m.resCells),
		RoPEInvFreqAddr: e.ropeInvFreqBuf.Addr,
		RoPEMScale:      e.ropeMScale,
		KVFlags:         2, // skipQ=1: MTPKV only populates K & V (skips 24 unused Q heads = -1.6 GB!)
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pPrefillQSANorm, unsafe.Pointer(&pcQNorm), uint64(uint32(unsafe.Sizeof(pcQNorm))), 1, uint32(subN), 1)

	// 2g. Project ONLY the K slice (rows [IdxHeads*kd .. IdxHeads*kd+kd-1]) of m.idxQKProj -> ws.HostIdxK!
	if m.idxQKProj.bda != 0 {
		gt := m.idxQKProj
		switch gt.typ {
		case gguf.TypeF32:
			totV4 := (gt.rows * gt.cols) / 4
			pcC := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: ws.WFP16.Addr, Rows: gt.rows, Cols: gt.cols}
			_ = e.hsaCtx.RecordDispatch(cb, ps.pConvF16, unsafe.Pointer(&pcC), uint64(uint32(unsafe.Sizeof(pcC))), (totV4+127)/128, 1, 1)
		case gguf.TypeBF16:
			e.cmdDequantBF16F16Safe(cb, ps, gt.bda, ws.WFP16.Addr, int(gt.rows), int(gt.cols))
		case gguf.TypeQ8_0:
			pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: ws.WFP16.Addr, Rows: gt.rows, Cols: gt.cols}
			_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ8FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.rows, 1, 1)
		default:
			pcDQ := isa.QuantPushConst{SrcAddr: gt.bda, DstAddr: ws.WFP16.Addr, Rows: gt.rows, Cols: gt.cols}
			_ = e.hsaCtx.RecordDispatch(cb, ps.pDequantQ6FP16, unsafe.Pointer(&pcDQ), uint64(uint32(unsafe.Sizeof(pcDQ))), gt.cols/256, gt.rows, 1)
		}
		e.hsaCtx.RecordBarrierCompute(cb)
		wIdxKBDA := ws.WFP16.Addr + uint64(cfg.IdxHeads*cfg.IdxKeyDim)*uint64(gt.cols)*2
		pcG := isa.PrefillGemmF16XPushConst{
			XAddr: ws.X.Addr, WAddr: wIdxKBDA, YAddr: idxKBDA,
			M: uint32(subN), N: uint32(cfg.IdxKeyDim), K: gt.cols, GScale: 1.0, Flags: 0,
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pGemmFP16F16XFast, unsafe.Pointer(&pcG), uint64(uint32(unsafe.Sizeof(pcG))), (uint32(cfg.IdxKeyDim)+127)/128, uint32((subN+127)/128), 1)
		e.hsaCtx.RecordBarrierCompute(cb)
		e.cmdCopyBytes(cb, idxKBDA, ws.HostIdxK.Addr, uint64(subN*cfg.IdxKeyDim*4))
	}
}

func (e *Engine) recordPrefillQSAPart2(cb *hsa.PM4Recorder, ps *prefillState, st *SessionState, l int, gl *gpuLayer, T int, selBDA, widthsBDA uint64, useQ16FFN bool) {
	e.recordPrefillQSAPart2Router(cb, ps, st, l, gl, T, selBDA, widthsBDA, useQ16FFN)
	e.recordPrefillFFNPrepShExp(cb, ps, gl, T, false)
}

func (e *Engine) recordPrefillQSAAttnOnly(cb *hsa.PM4Recorder, ps *prefillState, st *SessionState, l int, gl *gpuLayer, tOff, subT, totalT int, selBDA, widthsBDA uint64) {
	cfg := &e.Cfg
	ws := ps.ws
	ks := st.kvLayers[l]
	sysK, sysV, sysKSc, sysVSc, attnKVFlags := ks.sysBDAs(e.kvFlags)
	useExactFP32Attn := !e.optInFast && e.kvQuant == KVQuantINT8
	// If prefix stage populated the shared single-layer GDDR6 buffer for layer l,
	// point the evicted-page fallback directly to linear 640 GB/s GDDR6 instead of segmented PCIe SysRAM GTT!
	if !useExactFP32Attn && e.kvPfStageLayer == l && e.kvPfStageReadyP > 0 && e.kvPfStageKBDA != 0 {
		if e.kvQuant == KVQuantINT8 && e.kvPfStageDesc != nil && e.kvSelPageToStage != nil {
			e.hKVPfStageDesc[0] = e.kvPfStageKBDA
			e.hKVPfStageDesc[1] = e.kvPfStageVBDA
			e.hKVPfStageDesc[2] = e.kvPfStageKScBDA
			e.hKVPfStageDesc[3] = e.kvPfStageVScBDA
			e.hKVPfStageDesc[4] = e.kvSelPageToStage.Addr
			e.hKVPfStageDesc[5] = ks.sysDirBuf.Addr
			sysK, sysV, sysKSc, sysVSc = e.kvPfStageDesc.Addr, 0, 0, 0
			attnKVFlags = e.kvFlags | isa.KVFlagSysCompactStage
		} else {
			sysK, sysV, sysKSc, sysVSc = e.kvPfStageKBDA, e.kvPfStageVBDA, e.kvPfStageKScBDA, e.kvPfStageVScBDA
			attnKVFlags = e.kvFlags
		}
	}
	sealRefMode := e.kvQuant.IsSealKV() && os.Getenv("SINFERENCE_SEAL_ATTN_MODE") == "ref"
	useExactShortSeal := e.kvQuant.IsSealKV() && !sealRefMode && e.optInFast && totalT <= 64 && e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil
	useFusedS8 := e.optInFast && !useExactShortSeal && (e.kvQuant == KVQuantINT8 || (e.kvQuant.IsSealKV() && !sealRefMode)) && (gl.attnOutput.typ == gguf.TypeQ8_0 || gl.attnOutput.typ == gguf.TypeQ6_K)
	outStrideElem := uint64(cfg.NHead * cfg.HeadDim)
	outAddr := ws.Buf6K.Addr + uint64(tOff)*outStrideElem*2 // Pad=1 packed FP16!
	outScAddr := uint64(0)
	padFlag := uint32(1)
	if useExactFP32Attn || useExactShortSeal {
		outAddr = ws.Buf6K.Addr + uint64(tOff)*outStrideElem*4 // exact FP32 output!
		padFlag = 0
	} else if useFusedS8 {
		outAddr = ws.Buf6K.Addr + uint64(tOff)*outStrideElem
		outScAddr = ws.Buf6K.Addr + align64(uint64(totalT)*outStrideElem) + uint64(tOff)*uint64(cfg.NHead)*4
		padFlag = 2 // Pad=2: fused per-256 S8 + scales (eliminates QuantBlk256F16S8!)
	}
	pcAttn := isa.QSAAttentionBatchPushConst{
		QFullAddr:      ws.Buf12K.Addr + uint64(tOff)*uint64(cfg.NHead*2*cfg.HeadDim)*4,
		KCacheAddr:     st.qsaKCache[l].Addr,
		VCacheAddr:     st.qsaVCache[l].Addr,
		KScaleAddr:     st.qsaKScale[l].Addr,
		VScaleAddr:     st.qsaVScale[l].Addr,
		SelAddr:        selBDA + uint64(tOff)*prefill.QSASelStride*4,
		WidthsAddr:     widthsBDA + uint64(tOff)*4,
		OutAddr:        outAddr,
		SelStride:      prefill.QSASelStride,
		Pad:            padFlag,
		PageToSlotAddr: ks.pageToSlotBuf.Addr,
		KVFlags:        attnKVFlags,
		SysKCacheAddr:  sysK,
		SysVCacheAddr:  sysV,
		SysKScaleAddr:  sysKSc,
		SysVScaleAddr:  sysVSc,
		OutScaleAddr:   outScAddr,
	}
	if e.kvQuant.IsSealKV() {
		sealMode := os.Getenv("SINFERENCE_SEAL_ATTN_MODE")
		if sealMode == "ref" {
			qAddr := ws.Buf12K.Addr + uint64(tOff)*uint64(cfg.NHead*2*cfg.HeadDim)*4
			sAddr := selBDA + uint64(tOff)*prefill.QSASelStride*4
			wAddr := widthsBDA + uint64(tOff)*4
			e.cmdSealKVAttention(cb, st, l, qAddr, sAddr, wAddr, outAddr, prefill.QSASelStride, uint32(subT), padFlag)
		} else if useExactShortSeal {
			// Short query turns (T <= 64): run exact FP32 SplitKV attention (identical kernel & precision to Decode!)
			for off := 0; off < subT; off += MaxBatchT {
				bt := subT - off
				if bt > MaxBatchT {
					bt = MaxBatchT
				}
				qA := ws.Buf12K.Addr + uint64(tOff+off)*uint64(cfg.NHead*2*cfg.HeadDim)*4
				sA := selBDA + uint64(tOff+off)*prefill.QSASelStride*4
				wA := widthsBDA + uint64(tOff+off)*4
				oA := outAddr + uint64(off)*outStrideElem*4
				e.cmdSealKVAttentionDecode(cb, st, l, qA, sA, wA, oA, prefill.QSASelStride, bt, 0)
				if off+bt < subT {
					e.hsaCtx.RecordBarrierCompute(cb)
				}
			}
		} else if sealMode != "v5" && e.sealUseINT8Rot() && e.kvPfStageLayer == l && (e.sealPfStageMode == 1 || e.sealPfStageMode == 2) && e.pipeSealAttnV5Rot != nil {
			pcAttn.KCacheAddr = e.kvPfStageKBDA
			pcAttn.VCacheAddr = e.kvPfStageVBDA
			pcAttn.KScaleAddr = e.kvPfStageKScBDA
			pcAttn.VScaleAddr = e.kvPfStageVScBDA
			if e.sealPfStageMode == 1 {
				pcAttn.PageToSlotAddr = 0
			} else {
				pcAttn.PageToSlotAddr = e.kvSelPageToStage.Addr
			}
			pcAttn.KVFlags = 1
			pcAttn.SysKCacheAddr = e.kvPfStage2KBDA
			pcAttn.SysVCacheAddr = e.kvPfStage2VBDA
			pcAttn.SysKScaleAddr = e.kvPfStage2KScBDA
			pcAttn.SysVScaleAddr = e.kvPfStage2VScBDA
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealAttnV5Rot, unsafe.Pointer(&pcAttn), uint64(uint32(unsafe.Sizeof(pcAttn))), uint32(cfg.NHeadKV), uint32(subT), 1)
		} else if sealMode != "v5" && e.kvPfStageLayer == l && (e.sealPfStageMode == 1 || e.sealPfStageMode == 2) && e.pipeSealAttnF16Rot != nil {
			// Lossless fast path (0K..350K): 100% of referenced pages staged as exact rotated FP16 in ws.Buf10K -> pure QSAPrefillAttnF16Rot!
			p2StageAddr := uint64(0)
			if e.sealPfStageMode == 2 {
				p2StageAddr = e.kvSelPageToStage.Addr
			}
			pcF16 := isa.SealAttnF16RotPushConst{
				QFullAddr:         ws.Buf12K.Addr + uint64(tOff)*uint64(cfg.NHead*2*cfg.HeadDim)*4,
				StageKAddr:        e.kvPfStageKBDA,
				StageVAddr:        e.kvPfStageVBDA,
				SelAddr:           selBDA + uint64(tOff)*prefill.QSASelStride*4,
				WidthsAddr:        widthsBDA + uint64(tOff)*4,
				OutAddr:           outAddr,
				OutScaleAddr:      outScAddr,
				PageToStageAddr:   p2StageAddr,
				SelStrideAndFlags: isa.PackSealV5StrideFlags(prefill.QSASelStride, padFlag, false),
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealAttnF16Rot, unsafe.Pointer(&pcF16), uint64(uint32(unsafe.Sizeof(pcF16))), uint32(cfg.NHeadKV), uint32(subT), 1)
		} else if e.pipeSealAttnV5 != nil {
			sl := st.sealLayers[l]
			var meanAddr, sysOrDescAddr uint64
			if sl.meanBuf != nil {
				meanAddr = sl.meanBuf.Addr
			}
			compactStage := e.kvPfStageLayer == l && e.sealPfStageMode == 3 && e.kvPfStageDesc != nil
			if compactStage {
				sysOrDescAddr = e.kvPfStageDesc.Addr
			} else if ks.sysSegCount > 0 && ks.sysDirBuf != nil {
				sysOrDescAddr = ks.sysDirBuf.Addr
			}
			strideFlagsV5 := isa.PackSealV5StrideFlags(prefill.QSASelStride, padFlag, compactStage)
			if e.sealPreRotQEnabled() {
				strideFlagsV5 |= 1 << 21
			}
			pcV5 := isa.SealKVAttnV5PushConst{
				QFullAddr:         ws.Buf12K.Addr + uint64(tOff)*uint64(cfg.NHead*2*cfg.HeadDim)*4,
				KCacheAddr:        st.qsaKCache[l].Addr,
				VCacheAddr:        st.qsaVCache[l].Addr,
				KScaleAddr:        st.qsaKScale[l].Addr,
				VScaleAddr:        st.qsaVScale[l].Addr,
				SelAddr:           selBDA + uint64(tOff)*prefill.QSASelStride*4,
				WidthsAddr:        widthsBDA + uint64(tOff)*4,
				OutAddr:           outAddr,
				OutScaleAddr:      outScAddr,
				PageToSlotAddr:    ks.pageToSlotBuf.Addr,
				SysOrDescAddr:     sysOrDescAddr,
				SinkKVAddr:        sl.sinkBuf.Addr,
				WinKVAddr:         sl.winBuf.Addr,
				MeanAddr:          meanAddr,
				CodebookAddr:      e.sealCodebookBuf.Addr,
				SelStrideAndFlags: strideFlagsV5,
				SealedEnd:         uint32(sl.sealedEnd),
			}
			_ = e.hsaCtx.RecordDispatch(cb, e.pipeSealAttnV5, unsafe.Pointer(&pcV5), uint64(uint32(unsafe.Sizeof(pcV5))), uint32(cfg.NHeadKV), uint32(subT), 1)
		} else {
			qAddr := ws.Buf12K.Addr + uint64(tOff)*uint64(cfg.NHead*2*cfg.HeadDim)*4
			sAddr := selBDA + uint64(tOff)*prefill.QSASelStride*4
			wAddr := widthsBDA + uint64(tOff)*4
			e.cmdSealKVAttention(cb, st, l, qAddr, sAddr, wAddr, outAddr, prefill.QSASelStride, uint32(subT), padFlag)
		}
	} else if useExactFP32Attn {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnBatch, unsafe.Pointer(&pcAttn), uint64(uint32(unsafe.Sizeof(pcAttn))), uint32(cfg.NHead), uint32(subT), 1)
	} else if e.kvQuant == KVQuantINT8 {
		_ = e.hsaCtx.RecordDispatch(cb, ps.pQSAAttn, unsafe.Pointer(&pcAttn), uint64(uint32(unsafe.Sizeof(pcAttn))), uint32(cfg.NHeadKV), uint32(subT), 1)
	} else {
		_ = e.hsaCtx.RecordDispatch(cb, e.pipeQSAAttnQuant, unsafe.Pointer(&pcAttn), uint64(uint32(unsafe.Sizeof(pcAttn))), uint32(cfg.NHead), uint32(subT), 1)
	}
	e.hsaCtx.RecordBarrierCompute(cb)
}

func (e *Engine) recordPrefillQSAPostAttn(cb *hsa.PM4Recorder, ps *prefillState, gl *gpuLayer, T int, useQ16FFN bool) {
	ws := ps.ws
	prevIsF16 := false
	if !e.optInFast && e.kvQuant == KVQuantINT8 {
		// OPTIN=0: ws.Buf6K holds exact FP32 QSAOut -> FP16 CoopMatrix without S8 quantization!
		e.cmdPrefillDenseFP16(cb, ps, gl.attnOutput, ws.Buf6K.Addr, ws.PrevOut.Addr, T, 0)
	} else if gl.attnOutput.typ == gguf.TypeQ8_0 || gl.attnOutput.typ == gguf.TypeQ6_K {
		useExactShortSeal := e.kvQuant.IsSealKV() && e.optInFast && T <= 64 && e.pipeSealDecSplitS1 != nil && e.pipeSealDecSplitS2 != nil && e.scQSASplitPart != nil && os.Getenv("SINFERENCE_SEAL_ATTN_MODE") != "ref"
		var outFlags uint32
		if useExactShortSeal {
			outS8BDA := ws.Buf10K.Addr
			outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.attnOutput.cols))
			e.cmdQuantBlk256S8(cb, ps, ws.Buf6K.Addr, outS8BDA, outScBDA, T, int(gl.attnOutput.cols))
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdPrefillDenseS8(cb, ps, gl.attnOutput, 0, outS8BDA, outScBDA, ws.PrevOut.Addr, T, outFlags, 256)
		} else if e.optInFast && (e.kvQuant == KVQuantINT8 || (e.kvQuant.IsSealKV() && os.Getenv("SINFERENCE_SEAL_ATTN_MODE") != "ref")) {
			// Fused S8 + scales already written directly into ws.Buf6K by QSAPrefillAttnV5 (Pad=2)!
			outS8BDA := ws.Buf6K.Addr
			outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.attnOutput.cols))
			e.cmdPrefillDenseS8(cb, ps, gl.attnOutput, 0, outS8BDA, outScBDA, ws.PrevOut.Addr, T, outFlags, 256)
		} else {
			outS8BDA := ws.Buf10K.Addr
			outScBDA := outS8BDA + align64(uint64(T)*uint64(gl.attnOutput.cols))
			e.cmdQuantBlk256F16ToS8(cb, ps, ws.Buf6K.Addr, outS8BDA, outScBDA, T, int(gl.attnOutput.cols))
			e.hsaCtx.RecordBarrierCompute(cb)
			e.cmdPrefillDenseS8(cb, ps, gl.attnOutput, 0, outS8BDA, outScBDA, ws.PrevOut.Addr, T, outFlags, 256)
		}
	} else {
		e.cmdPrefillDenseFP16F16X(cb, ps, gl.attnOutput, ws.Buf6K.Addr, ws.PrevOut.Addr, 0, T, 0)
	}

	// HC_FFN + RouterTop10!
	e.recordPrefillFFNPrepRouter(cb, ps, gl, T, useQ16FFN, prevIsF16)
}

func (e *Engine) recordPrefillQSAPart2Router(cb *hsa.PM4Recorder, ps *prefillState, st *SessionState, l int, gl *gpuLayer, T int, selBDA, widthsBDA uint64, useQ16FFN bool) {
	e.recordPrefillQSAAttnOnly(cb, ps, st, l, gl, 0, T, T, selBDA, widthsBDA)
	e.recordPrefillQSAPostAttn(cb, ps, gl, T, useQ16FFN)
}

func (e *Engine) recordPrefillFFNPrepRouter(cb *hsa.PM4Recorder, ps *prefillState, gl *gpuLayer, T int, useQ16, prevIsF16 bool) {
	cfg := &e.Cfg
	ws := ps.ws

	// 1. HC_FFN Read (PrevOut is mixer output in F32 or packed FP16; no ESP at FFN!) -> ws.X [T, 2560] + per-256 XCACHE ws.XFP16!
	e.cmdPrefillHCRead(cb, ps, T, gl.hcFFNNorm, gl.hcFFNDown, gl.hcFFNUp, gl.hcFFNInject,
		true, useQ16, useQ16, false, prevIsF16, false, -1, false, 256)

	// 2. Shared Gate Dot (FP16-X -> pre-computed Sigmoid in ws.ShDot!) + Router (FP16-X + FP16-W -> ws.Buf10K)
	pcDot := isa.MoEBucketOpPushConst{
		SrcAddr: ws.X.Addr, Src2Addr: gl.ffnGateInpShexpGPU.bda, DstAddr: ws.ShDot.Addr,
		Count: uint32(T), Cols: uint32(cfg.D),
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pDotRowF32, unsafe.Pointer(&pcDot), uint64(uint32(unsafe.Sizeof(pcDot))), uint32(T), 1, 1)
	e.cmdPrefillDenseFP16F16X(cb, ps, gl.ffnGateInp, ws.X.Addr, ws.Buf10K.Addr, 0, T, 0)

	// GPU Top-10 + Softmax over Router logits in ws.Buf10K -> compact [T, 10] EID + Wt in HOST_CACHED ws.Router!
	pcTop10 := isa.PrefillRouterTop10PushConst{
		LogitsAddr: ws.Buf10K.Addr,
		OutEIDAddr: ws.Router.Addr,
		OutWtAddr:  ws.Router.Addr + align64(uint64(T)*10*4),
		T:          uint32(T),
	}
	_ = e.hsaCtx.RecordDispatch(cb, ps.pRouterTop10, unsafe.Pointer(&pcTop10), uint64(uint32(unsafe.Sizeof(pcTop10))), uint32(T), 1, 1)
}

func (e *Engine) recordPrefillFFNPrepShExp(cb *hsa.PM4Recorder, ps *prefillState, gl *gpuLayer, T int, outF16 bool) {
	cfg := &e.Cfg
	ws := ps.ws

	// 3. Shared Expert: Gate+Up via 396-TOPS S8 XCACHE -> SwiGLU FP16 -> FUSED ffnDownShexp * ShDot (eliminates ScaleSh 31 ms!)
	x256S8BDA := ws.XFP16.Addr
	x256ScBDA := x256S8BDA + align64(uint64(T)*uint64(cfg.D))
	shGateBDA := ws.Buf12K.Addr
	shUpBDA := shGateBDA + align64(uint64(T)*uint64(cfg.SharedFFNDim)*4)
	shF16BDA := shUpBDA + align64(uint64(T)*uint64(cfg.SharedFFNDim)*4)
	e.cmdPrefillDenseS8(cb, ps, gl.ffnGateShexp, ws.X.Addr, x256S8BDA, x256ScBDA, shGateBDA, T, 0, 256)
	e.cmdPrefillDenseS8(cb, ps, gl.ffnUpShexp, ws.X.Addr, x256S8BDA, x256ScBDA, shUpBDA, T, 0, 256)

	totSh := T * cfg.SharedFFNDim
	const maxSwiElems = 1 << 22 // 4M elems -> 1M vec4 -> 8192 WGs <= 65535
	for off := 0; off < totSh; off += maxSwiElems {
		n := totSh - off
		if n > maxSwiElems {
			n = maxSwiElems
		}
		pcSw := isa.ElemPushConst{
			AAddr: shGateBDA + uint64(off)*4,
			BAddr: shUpBDA + uint64(off)*4,
			CAddr: shF16BDA + uint64(off)*2,
			Count: uint32(n),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pSwiGLUF16, unsafe.Pointer(&pcSw), uint64(uint32(unsafe.Sizeof(pcSw))), uint32((n/4+127)/128), 1, 1)
	}
	e.hsaCtx.RecordBarrierCompute(cb)

	// Flags=16 fuses `val *= ShDot[mGlob]` directly into ffnDownShexp epilogue;
	// Flags=20 (16|4) additionally stores packed FP16 (-9.1 GB GDDR6 across 48 layers!).
	shOutFlags := uint32(16)
	if outF16 {
		shOutFlags = 20
	}
	e.cmdPrefillDenseFP16F16X(cb, ps, gl.ffnDownShexp, shF16BDA, ws.PrevOut.Addr, ws.ShDot.Addr, T, shOutFlags)
	// Note: ws.XFP16 ALREADY holds per-256-block S8 + Scale of ws.X (from cmdPrefillHCRead XCACHE) -> reused directly by MoE!
}

func (e *Engine) updateQSAIndexerChunk(st *SessionState, l int, gl *gpuLayer, ws *prefill.Workspace, basePos, T int, normIdxQ bool) {
	cfg := &e.Cfg
	kd := cfg.IdxKeyDim
	// Flat-allocate raw K slab for this chunk (reclaimed immediately by PrunePooled detach below!)
	rawSlab := make([]float32, T*kd)
	copy(rawSlab, ws.HHostIdxK[:T*kd])
	for t := 0; t < T; t++ {
		st.idxKRaw[l].Append(rawSlab[t*kd : (t+1)*kd])
	}
	if basePos == 0 && T > 0 {
		rmsNormCPU(st.idxDead[l], rawSlab[:kd], gl.idxKNorm, cfg.RMSNormEps)
		if e.ropeMScale != 1.0 {
			for d := 0; d < cfg.RoPEDim; d++ {
				st.idxDead[l][d] *= e.ropeMScale
			}
		}
	}
	firstB := len(st.idxPooled[l]) / kd
	totalB := (basePos + T) / cfg.CompressRatio
	newB := totalB - firstB
	if newB > 0 {
		needLen := totalB * kd
		if cap(st.idxPooled[l]) < needLen {
			newCap := cap(st.idxPooled[l]) * 2
			if newCap < needLen {
				newCap = needLen
			}
			grown := make([]float32, needLen, newCap)
			copy(grown, st.idxPooled[l])
			st.idxPooled[l] = grown
		} else {
			st.idxPooled[l] = st.idxPooled[l][:needLen]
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
						src := st.idxKRaw[l].Get(b*cfg.CompressRatio + j)
						for d := 0; d < kd; d++ {
							meanK[d] += src[d]
						}
					}
					for d := 0; d < kd; d++ {
						meanK[d] *= invR
					}
					dst := st.idxPooled[l][b*kd : (b+1)*kd]
					rmsNormCPU(dst, meanK[:kd], gl.idxKNorm, cfg.RMSNormEps)
					applyPartialMRoPEYaRNCPU(dst, st.ropePos3D(b*cfg.CompressRatio), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
				}
			}(s, en)
		}
		bwg.Wait()
		if e.optInFast {
			st.syncIdxPooledS8(l, kd)
		}
	}
	st.idxKRaw[l].PrunePooled(basePos+T, cfg.CompressRatio, true)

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
					applyPartialMRoPEYaRNCPU(iq, st.ropePos3D(pos), cfg.RoPEDim, e.ropeInvFreq[:], e.ropeMScale)
				}
			}
		}(s, en)
	}
	wg.Wait()
}

func (e *Engine) runPrefillMoELayer(ps *prefillState, l int, T int, compressDmQ16, shExpIsF16 bool, fusedHC *moeFusedHCParams, shExpWaitSem uint64, preHalf int, preSlots []prefill.RingSlotInfo, preSlotByID *[512]int) (uint64, uint64, int, bool, error) {
	cfg := &e.Cfg
	ws := ps.ws
	prof := e.ProfilePrefill
	var t0 time.Time
	if prof != nil || e.GPUProf != nil {
		t0 = time.Now()
	}

	// 1. Read GPU-computed compact Top-10 EIDs + softmax weights directly from HOST_CACHED ws.Router (1.47 MB vs 38 MB!)
	need10 := T * 10
	if cap(ps.flatIdx) < need10 {
		ps.flatIdx = make([]uint32, need10)
		ps.flatWt = make([]float32, need10)
	}
	topEID32 := unsafe.Slice((*uint32)(ws.Router.Ptr), need10)
	topWt := unsafe.Slice((*float32)(unsafe.Add(ws.Router.Ptr, align64(uint64(need10)*4))), need10)

	// 2. Parallel 6-thread histogram + scatter into 512 contiguous expert buckets + write-only burst to ReBAR!
	var bCnt [512]int
	var bOff [512]int
	tot := need10
	flatIdx := ps.flatIdx[:tot]
	flatWt := ps.flatWt[:tot]
	if T >= 2048 {
		const nW = 12
		ps.rtrLocCnt = [nW][512]int{}
		chunk := (T + nW - 1) / nW
		var bwg sync.WaitGroup
		for w := 0; w < nW; w++ {
			s := w * chunk
			if s >= T {
				break
			}
			en := s + chunk
			if en > T {
				en = T
			}
			bwg.Add(1)
			go func(wid, start, end int) {
				defer bwg.Done()
				cnt := &ps.rtrLocCnt[wid]
				sl := topEID32[start*10 : end*10]
				for _, eid := range sl {
					cnt[eid]++
				}
			}(w, s, en)
		}
		bwg.Wait()
		acc := 0
		for eid := 0; eid < 512; eid++ {
			bOff[eid] = acc
			cSum := 0
			for w := 0; w < nW; w++ {
				ps.rtrLocCur[w][eid] = acc + cSum
				cSum += ps.rtrLocCnt[w][eid]
			}
			bCnt[eid] = cSum
			acc += cSum
		}
		for w := 0; w < nW; w++ {
			s := w * chunk
			if s >= T {
				break
			}
			en := s + chunk
			if en > T {
				en = T
			}
			bwg.Add(1)
			go func(wid, start, end int) {
				defer bwg.Done()
				cur := &ps.rtrLocCur[wid]
				for t := start; t < end; t++ {
					base := t * 10
					for k := 0; k < 10; k++ {
						eid := topEID32[base+k]
						pos := cur[eid]
						cur[eid] = pos + 1
						flatIdx[pos] = uint32(t)
						flatWt[pos] = topWt[base+k]
					}
				}
			}(w, s, en)
		}
		bwg.Wait()
	} else {
		for _, eid := range topEID32 {
			bCnt[eid]++
		}
		var bCur [512]int
		acc := 0
		for eid := 0; eid < 512; eid++ {
			bOff[eid] = acc
			bCur[eid] = acc
			acc += bCnt[eid]
		}
		for t := 0; t < T; t++ {
			base := t * 10
			for k := 0; k < 10; k++ {
				eid := topEID32[base+k]
				pos := bCur[eid]
				bCur[eid] = pos + 1
				flatIdx[pos] = uint32(t)
				flatWt[pos] = topWt[base+k]
			}
		}
	}
	// Parallel write-only burst of BucketI -> ReBAR (MoEBucketWt is never read by GPU: WaveRedTableCPU uses flatWt directly!)
	if tot >= 32768 {
		const cW = 4
		cChunk := (tot + cW - 1) / cW
		var cwg sync.WaitGroup
		for w := 0; w < cW; w++ {
			s := w * cChunk
			en := s + cChunk
			if en > tot {
				en = tot
			}
			cwg.Add(1)
			go func(start, end int) {
				defer cwg.Done()
				copy(ws.HMoEBucketI[start:end], flatIdx[start:end])
			}(s, en)
		}
		cwg.Wait()
	} else {
		copy(ws.HMoEBucketI[:tot], flatIdx)
	}

	// 3. Classify active experts into VRAM-resident vs off-VRAM streaming list, grouped by (gType, dType) for minimal dispatches!
	type vramJob struct {
		eid              int
		bdaG, bdaU, bdaD uint64
		gType, dType     gguf.TensorType
		off, cnt         int
	}
	type offEntry struct {
		src          prefill.ExpertSource
		gType, dType gguf.TensorType
		off, cnt     int
	}
	var vramJobsBuf [512]vramJob
	var offEntriesBuf [512]offEntry
	vramJobs := vramJobsBuf[:0]
	offEntries := offEntriesBuf[:0]

	var vramHits, offHits int64
	e.locMu.RLock()
	for eid := 0; eid < cfg.ExpertCount; eid++ {
		cnt := bCnt[eid]
		if cnt == 0 {
			continue
		}
		flat := l*cfg.ExpertCount + eid
		if e.adapt != nil {
			w := float32(cnt)
			if w > 8.0 {
				w = 8.0
			}
			e.adapt.RecordAccessWeight(flat, w)
		}
		loc := &e.expertLocs[flat]
		if loc.Tier == TierVRAM {
			vramJobs = append(vramJobs, vramJob{
				eid: eid, bdaG: loc.BDAGate, bdaU: loc.BDAUp, bdaD: loc.BDADown,
				gType: loc.GateType, dType: loc.DownType, off: bOff[eid], cnt: cnt,
			})
			vramHits += int64(cnt)
		} else if preSlotByID != nil && preSlotByID[eid] >= 0 {
			// Already pre-streamed into ring[preHalf] during cbA -> execute immediately inside CB 1 alongside MoE_VRAM!
			sl := preSlots[preSlotByID[eid]]
			vramJobs = append(vramJobs, vramJob{
				eid: eid, bdaG: sl.BDAGate, bdaU: sl.BDAUp, bdaD: sl.BDADown,
				gType: loc.GateType, dType: loc.DownType, off: bOff[eid], cnt: cnt,
			})
			offHits += int64(cnt)
		} else {
			offEntries = append(offEntries, offEntry{
				src:   e.makePrefillExpertSource(eid, loc),
				gType: loc.GateType, dType: loc.DownType, off: bOff[eid], cnt: cnt,
			})
			offHits += int64(cnt)
		}
	}
	e.locMu.RUnlock()
	// Stable-group by (gType, dType) so each GPU wave executes 1 contiguous dispatch per type-pair (2-4x fewer MoEWaveReduce calls!)
	slices.SortFunc(vramJobs, func(a, b vramJob) int {
		if c := cmp.Compare(a.gType, b.gType); c != 0 {
			return c
		}
		if c := cmp.Compare(a.dType, b.dType); c != 0 {
			return c
		}
		return cmp.Compare(a.eid, b.eid)
	})
	// Sort offEntries descending by (gType, dType) so heavier IQ2_S+IQ4_NL experts run in Batch 0
	// (maximizing GPU compute during Overlap 1 so Batch 1's CPU streaming is 100% hidden!).
	slices.SortFunc(offEntries, func(a, b offEntry) int {
		if c := cmp.Compare(b.gType, a.gType); c != 0 {
			return c
		}
		if c := cmp.Compare(b.dType, a.dType); c != 0 {
			return c
		}
		return cmp.Compare(a.src.ExpertID, b.src.ExpertID)
	})
	offSrcs := ps.rtrOffSrc[:len(offEntries)]
	for i := range offEntries {
		offSrcs[i] = offEntries[i].src
	}
	e.Metrics.ExpertVRAMHits.Add(vramHits)
	e.Metrics.ExpertRAMMisses.Add(offHits)

	if e.GPUProf != nil {
		e.GPUProf.RecordCPU("Prefill/MoE", "Router+BucketCPU", float64(time.Since(t0).Microseconds()))
	}
	if prof != nil {
		prof.RouterMS += float64(time.Since(t0).Microseconds()) / 1000.0
		t0 = time.Now()
	}

	// Helper: Phase 10 V2 2-Flush-Per-Layer Grouped Fused S8xS8->S32 CoopMatrix MoE + Fused Q16 WaveReduce!
	// Accumulates ALL VRAM groups in Buf12K[0..totVRAM) -> ONE MoEWaveReduceF16;
	// Accumulates ALL OffVRAM ring batches in Buf12K[0..totOff) -> ONE MoEWaveReduceF16Q16 (fuses CompressQ16 & skips PrevOut write)!
	type moeExecItem struct {
		bdaG, bdaU, bdaD uint64
		gType, dType     gguf.TensorType
		off, cnt         int
	}
	type moeSubJob struct {
		item   moeExecItem
		subOff int
		sc     int
		outOff int
	}

	xS8BDA := ws.XFP16.Addr
	xS8ScBDA := xS8BDA + align64(uint64(T)*uint64(cfg.D))
	// Sub-batch capacity guaranteed safe inside Buf12K (MoEOutF16: 9.6x maxT!), Buf10K (HidS8+Sc: 56x maxT!), and MoERedRow (10x maxT!):
	subBatchMaxTok := int(ws.Buf12K.Size / uint64(cfg.D*2))
	row10K := uint64(cfg.ExpertFFNDim) + uint64(cfg.ExpertFFNDim/32)*4
	if buf10Cap := int((ws.Buf10K.Size - 256) / row10K); subBatchMaxTok > buf10Cap {
		subBatchMaxTok = buf10Cap
	}
	if redCap := len(ws.HMoERedRow); subBatchMaxTok > redCap {
		subBatchMaxTok = redCap
	}
	if subBatchMaxTok < 4096 {
		subBatchMaxTok = 4096
	}
	hidS8BDA := ws.Buf10K.Addr
	hidScBDA := hidS8BDA + align64(uint64(subBatchMaxTok)*uint64(cfg.ExpertFFNDim))
	moeOutF16BDA := ws.Buf12K.Addr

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
	if cap(ps.redRow) < T*10 {
		ps.redRow = make([]uint32, T*10)
		ps.redWt = make([]float32, T*10)
	}

	jobsReBAR := unsafe.Slice((*isa.MoEGroupJob)(unsafe.Pointer(&ws.HMoEJobsBytes[0])), prefill.MoEGroupMaxJobs)

	type preparedCompute struct {
		gType, dType gguf.TensorType
		jobs         []isa.MoEGroupJob
		guM256Tiles  []uint32
		nGuM256Tiles int
		guM128Tiles  []uint32
		nGuM128Tiles int
		guTailTiles  []uint32
		nGuTailTiles int
		tiles        []uint32
		nTiles       int
		tailTiles    []uint32
		nTailTiles   int
	}
	type preparedReduce struct {
		totTok   int
		uCount   int
		tokOff   []uint32
		row      []uint32
		wt       []float32
		writeQ16 bool
	}
	type preparedOp struct {
		isReduce bool
		comp     preparedCompute
		red      preparedReduce
	}

	buildReduceTable := func(sjs []moeSubJob, totTok int, writeQ16 bool, useScratch bool) preparedReduce {
		var tRedCPU time.Time
		if e.GPUProf != nil {
			tRedCPU = time.Now()
		}
		var uCount int
		var tokOff []uint32
		var row []uint32
		var wt []float32
		if useScratch && totTok <= cap(ps.redRow) {
			row = ps.redRow[:totTok]
			wt = ps.redWt[:totTok]
		} else {
			row = make([]uint32, totTok)
			wt = make([]float32, totTok)
		}
		// Fast zero-alloc parallel path for large T: count per token -> prefix sum -> parallel scatter!
		if T >= 2048 && len(sjs) >= 12 {
			const nW = 6
			// Per-worker flat count arrays? T=18432 -> 6*18432*4 = 442 KB (fits in L2!).
			// Even simpler & zero alloc: partition sjs into 6 disjoint chunks for count, OR since T=18432 and each token
			// has at most 10 hits across ALL 512 experts, partition by token-range or use fast uint8 local counts (18 KB/worker -> L1D!)
			var wg sync.WaitGroup
			sjChunk := (len(sjs) + nW - 1) / nW
			if cap(ps.redLCnt) < nW*T {
				ps.redLCnt = make([]uint8, nW*T)
				ps.redLCur = make([]int32, nW*T)
			}
			lCnt := ps.redLCnt[:nW*T]
			clear(lCnt)
			lCur := ps.redLCur[:nW*T]
			for w := 0; w < nW; w++ {
				s := w * sjChunk
				if s >= len(sjs) {
					break
				}
				en := s + sjChunk
				if en > len(sjs) {
					en = len(sjs)
				}
				wg.Add(1)
				go func(wid, start, end int) {
					defer wg.Done()
					cnt := lCnt[wid*T : (wid+1)*T]
					for _, sj := range sjs[start:end] {
						bStart := sj.item.off + sj.subOff
						sl := flatIdx[bStart : bStart+sj.sc]
						for _, tok := range sl {
							cnt[tok]++
						}
					}
				}(w, s, en)
			}
			wg.Wait()

			if useScratch {
				tokOff = ps.redTokOff[:T*2]
			} else {
				tokOff = make([]uint32, T*2)
			}
			// Compute prefix sums + per-worker write offsets (packed into lCur [nW][T] int32)
			acc := int32(0)
			if writeQ16 {
				uCount = T
				for t := 0; t < T; t++ {
					cSum := int32(0)
					for w := 0; w < nW; w++ {
						lCur[w*T+t] = acc + cSum
						cSum += int32(lCnt[w*T+t])
					}
					tokOff[t*2] = uint32(t)
					tokOff[t*2+1] = (uint32(acc) << 5) | uint32(cSum)
					acc += cSum
				}
			} else {
				for t := 0; t < T; t++ {
					cSum := int32(0)
					for w := 0; w < nW; w++ {
						lCur[w*T+t] = acc + cSum
						cSum += int32(lCnt[w*T+t])
					}
					if cSum > 0 {
						tokOff[uCount*2] = uint32(t)
						tokOff[uCount*2+1] = (uint32(acc) << 5) | uint32(cSum)
						uCount++
						acc += cSum
					}
				}
				tokOff = tokOff[:uCount*2]
			}
			for w := 0; w < nW; w++ {
				s := w * sjChunk
				if s >= len(sjs) {
					break
				}
				en := s + sjChunk
				if en > len(sjs) {
					en = len(sjs)
				}
				wg.Add(1)
				go func(wid, start, end int) {
					defer wg.Done()
					cur := lCur[wid*T : (wid+1)*T]
					for _, sj := range sjs[start:end] {
						bStart := sj.item.off + sj.subOff
						outOff := uint32(sj.outOff)
						fi := flatIdx[bStart : bStart+sj.sc]
						fw := flatWt[bStart : bStart+sj.sc]
						for i, tok := range fi {
							pos := cur[tok]
							cur[tok] = pos + 1
							row[pos] = outOff + uint32(i)
							wt[pos] = fw[i]
						}
					}
				}(w, s, en)
			}
			wg.Wait()
		} else if writeQ16 {
			// Include ALL T tokens (cnt=0 tokens still read PrevOut and compress directly to DmQ16 -> replaces CompressQ16!)
			uCount = T
			clear(ps.redUCnt[:T])
			for _, sj := range sjs {
				bStart := sj.item.off + sj.subOff
				for i := 0; i < sj.sc; i++ {
					ps.redUCnt[flatIdx[bStart+i]]++
				}
			}
			if useScratch {
				tokOff = ps.redTokOff[:T*2]
			} else {
				tokOff = make([]uint32, T*2)
			}
			acc := int32(0)
			for t := 0; t < T; t++ {
				cnt := ps.redUCnt[t]
				ps.redUCur[t] = acc
				tokOff[t*2] = uint32(t)
				tokOff[t*2+1] = (uint32(acc) << 5) | uint32(cnt)
				acc += cnt
			}
			for _, sj := range sjs {
				bStart := sj.item.off + sj.subOff
				for i := 0; i < sj.sc; i++ {
					tok := flatIdx[bStart+i]
					pos := ps.redUCur[tok]
					ps.redUCur[tok] = pos + 1
					row[pos] = uint32(sj.outOff + i)
					wt[pos] = flatWt[bStart+i]
				}
			}
		} else {
			ps.redGen++
			gen := ps.redGen
			if gen == 0 {
				clear(ps.redMark)
				ps.redGen = 1
				gen = 1
			}
			for _, sj := range sjs {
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
				ps.redUCur[u] = acc
				ps.redTokOff[u*2+1] = (uint32(acc) << 5) | uint32(cnt)
				acc += cnt
			}
			if useScratch {
				tokOff = ps.redTokOff[:uCount*2]
			} else {
				tokOff = make([]uint32, uCount*2)
				copy(tokOff, ps.redTokOff[:uCount*2])
			}
			for _, sj := range sjs {
				bStart := sj.item.off + sj.subOff
				for i := 0; i < sj.sc; i++ {
					tok := flatIdx[bStart+i]
					u := ps.redSlot[tok]
					pos := ps.redUCur[u]
					ps.redUCur[u] = pos + 1
					row[pos] = uint32(sj.outOff + i)
					wt[pos] = flatWt[bStart+i]
				}
			}
		}
		if e.GPUProf != nil {
			e.GPUProf.RecordCPU("Prefill/MoE", "WaveRedTableCPU", float64(time.Since(tRedCPU).Microseconds()))
		}
		return preparedReduce{totTok: totTok, uCount: uCount, tokOff: tokOff, row: row, wt: wt, writeQ16: writeQ16}
	}

	makeComputeOp := func(gType, dType gguf.TensorType, sjs []moeSubJob) preparedOp {
		jobs := make([]isa.MoEGroupJob, len(sjs))
		guM256Tiles := make([]uint32, 0, len(sjs)*4)
		guM128Tiles := make([]uint32, 0, len(sjs)*4)
		guTailTiles := make([]uint32, 0, len(sjs)*2)
		tiles := make([]uint32, 0, len(sjs)*8)
		tailTiles := make([]uint32, 0, len(sjs)*2)
		nGuM256Tiles, nGuM128Tiles, nGuTailTiles := 0, 0, 0
		nTiles, nTailTiles := 0, 0
		for i, sj := range sjs {
			jobs[i] = isa.MoEGroupJob{
				BDAGate: sj.item.bdaG,
				BDAUp:   sj.item.bdaU,
				BDADown: sj.item.bdaD,
				TokOff:  uint32(sj.item.off + sj.subOff),
				TokCnt:  uint32(sj.sc),
				OutOff:  uint32(sj.outOff),
			}
			// GateUp: M256 for >192 remaining rows (half W loads & dequant ALU, exact min padded rows!), then M128 + M64 tail.
			gm := 0
			for sj.sc-gm > 192 {
				guM256Tiles = append(guM256Tiles, uint32(i), uint32(gm))
				nGuM256Tiles++
				gm += 256
			}
			for ; gm < sj.sc; gm += 128 {
				if sj.sc-gm <= 64 {
					guTailTiles = append(guTailTiles, uint32(i), uint32(gm))
					nGuTailTiles++
				} else {
					guM128Tiles = append(guM128Tiles, uint32(i), uint32(gm))
					nGuM128Tiles++
				}
			}
			// Down: M128 + M64 tail (M128 is faster than M256 for Down).
			for m := 0; m < sj.sc; m += 128 {
				if sj.sc-m <= 64 {
					tailTiles = append(tailTiles, uint32(i), uint32(m))
					nTailTiles++
				} else {
					tiles = append(tiles, uint32(i), uint32(m))
					nTiles++
				}
			}
		}
		return preparedOp{
			isReduce: false,
			comp: preparedCompute{
				gType: gType, dType: dType, jobs: jobs,
				guM256Tiles: guM256Tiles, nGuM256Tiles: nGuM256Tiles,
				guM128Tiles: guM128Tiles, nGuM128Tiles: nGuM128Tiles,
				guTailTiles: guTailTiles, nGuTailTiles: nGuTailTiles,
				tiles: tiles, nTiles: nTiles, tailTiles: tailTiles, nTailTiles: nTailTiles,
			},
		}
	}

	// buildAccumBatch appends compute ops for `items` into the shared Buf12K accumulator (outOffBase / accSJs),
	// flushing automatically only if Buf12K reaches capacity, and emits a single final reduce when flushAtEnd == true!
	buildAccumBatch := func(items []moeExecItem, outOffBase *int, accSJs *[]moeSubJob, flushAtEnd bool, writeQ16AtEnd bool) []preparedOp {
		var ops []preparedOp
		if len(items) > 0 {
			var grpSJs []moeSubJob
			curG := items[0].gType
			curD := items[0].dType
			for _, it := range items {
				for sub := 0; sub < it.cnt; sub += subBatchMaxTok {
					sc := it.cnt - sub
					if sc > subBatchMaxTok {
						sc = subBatchMaxTok
					}
					if *outOffBase+sc > subBatchMaxTok {
						if len(grpSJs) > 0 {
							ops = append(ops, makeComputeOp(curG, curD, grpSJs))
							grpSJs = grpSJs[:0]
						}
						if len(*accSJs) > 0 {
							ops = append(ops, preparedOp{isReduce: true, red: buildReduceTable(*accSJs, *outOffBase, false, false)})
							*accSJs = (*accSJs)[:0]
							*outOffBase = 0
						}
					}
					if len(grpSJs) > 0 && (it.gType != curG || it.dType != curD) {
						ops = append(ops, makeComputeOp(curG, curD, grpSJs))
						grpSJs = grpSJs[:0]
						curG = it.gType
						curD = it.dType
					}
					sj := moeSubJob{item: it, subOff: sub, sc: sc, outOff: *outOffBase}
					grpSJs = append(grpSJs, sj)
					*accSJs = append(*accSJs, sj)
					*outOffBase += sc
				}
			}
			if len(grpSJs) > 0 {
				ops = append(ops, makeComputeOp(curG, curD, grpSJs))
			}
		}
		if flushAtEnd && (len(*accSJs) > 0 || writeQ16AtEnd) {
			ops = append(ops, preparedOp{isReduce: true, red: buildReduceTable(*accSJs, *outOffBase, writeQ16AtEnd, true)})
			*accSJs = (*accSJs)[:0]
			*outOffBase = 0
		}
		return ops
	}

	hcFusedDone := false
	recordPreparedOps := func(cb *hsa.PM4Recorder, ops []preparedOp, halfBuf int) {
		redTokBase := 0
		redEntBase := 0
		jobBase := 0
		tileBase := 0
		if halfBuf == 1 {
			jobBase = prefill.MoEGroupMaxJobs / 2
			tileBase = prefill.MoEGroupMaxTiles / 2
		}
		for _, op := range ops {
			if !op.isReduce {
				g := op.comp
				jStart := jobBase
				copy(jobsReBAR[jStart:jStart+len(g.jobs)], g.jobs)
				jobBase += len(g.jobs)

				tGu256Start := tileBase
				if g.nGuM256Tiles > 0 {
					copy(ws.HMoETilesU32[tileBase*2:(tileBase+g.nGuM256Tiles)*2], g.guM256Tiles)
					tileBase += g.nGuM256Tiles
				}
				tGu128Start := tileBase
				if g.nGuM128Tiles > 0 {
					copy(ws.HMoETilesU32[tileBase*2:(tileBase+g.nGuM128Tiles)*2], g.guM128Tiles)
					tileBase += g.nGuM128Tiles
				}
				tGuTailStart := tileBase
				if g.nGuTailTiles > 0 {
					copy(ws.HMoETilesU32[tileBase*2:(tileBase+g.nGuTailTiles)*2], g.guTailTiles)
					tileBase += g.nGuTailTiles
				}
				tDnStart := tGu128Start
				tDnTailStart := tGuTailStart
				if g.nGuM256Tiles > 0 {
					tDnStart = tileBase
					if g.nTiles > 0 {
						copy(ws.HMoETilesU32[tileBase*2:(tileBase+g.nTiles)*2], g.tiles)
						tileBase += g.nTiles
					}
					tDnTailStart = tileBase
					if g.nTailTiles > 0 {
						copy(ws.HMoETilesU32[tileBase*2:(tileBase+g.nTailTiles)*2], g.tailTiles)
						tileBase += g.nTailTiles
					}
				}

				jobsBDA := ws.MoEJobsBuf.Addr + uint64(jStart)*48
				gu256TilesBDA := ws.MoETilesBuf.Addr + uint64(tGu256Start)*8
				gu128TilesBDA := ws.MoETilesBuf.Addr + uint64(tGu128Start)*8
				guTailTilesBDA := ws.MoETilesBuf.Addr + uint64(tGuTailStart)*8
				tilesBDA := ws.MoETilesBuf.Addr + uint64(tDnStart)*8
				tailTilesBDA := ws.MoETilesBuf.Addr + uint64(tDnTailStart)*8
				gL1, gL2 := e.lutFor(g.gType)
				dL1, _ := e.lutFor(g.dType)

				// M256, M128, and M64-tail GateUp write disjoint rows -> execute concurrently before a single barrier!
				if g.nGuM256Tiles > 0 {
					pGU256 := ps.pFusedMoEGu32M256[g.gType]
					if g.dType == gguf.TypeQ2_0 {
						pGU256 = ps.pFusedMoEGu64M256[g.gType]
					}
					pcGU256 := isa.GroupedFusedMoEV2PushConst{
						JobsAddr: jobsBDA, TileMapAddr: gu256TilesBDA,
						XS8Addr: xS8BDA, XScAddr: xS8ScBDA,
						BucketIdx: ws.MoEBucketIdx.Addr, OutAddr: hidS8BDA, OutScAddr: hidScBDA,
						LUTAddr: gL1, LUT2Addr: gL2,
						N: uint32(cfg.ExpertFFNDim), K: uint32(cfg.D),
						TotalMTiles: uint32(g.nGuM256Tiles),
					}
					_ = e.hsaCtx.RecordDispatch(cb, pGU256, unsafe.Pointer(&pcGU256), uint64(uint32(unsafe.Sizeof(pcGU256))), uint32(cfg.ExpertFFNDim/64), uint32(g.nGuM256Tiles), 1)
				}
				if g.nGuM128Tiles > 0 {
					pGU := ps.pFusedMoEGu32[g.gType]
					if g.dType == gguf.TypeQ2_0 {
						pGU = ps.pFusedMoEGu64[g.gType]
					}
					pcGU := isa.GroupedFusedMoEV2PushConst{
						JobsAddr: jobsBDA, TileMapAddr: gu128TilesBDA,
						XS8Addr: xS8BDA, XScAddr: xS8ScBDA,
						BucketIdx: ws.MoEBucketIdx.Addr, OutAddr: hidS8BDA, OutScAddr: hidScBDA,
						LUTAddr: gL1, LUT2Addr: gL2,
						N: uint32(cfg.ExpertFFNDim), K: uint32(cfg.D),
						TotalMTiles: uint32(g.nGuM128Tiles),
					}
					_ = e.hsaCtx.RecordDispatch(cb, pGU, unsafe.Pointer(&pcGU), uint64(uint32(unsafe.Sizeof(pcGU))), uint32(cfg.ExpertFFNDim/64), uint32(g.nGuM128Tiles), 1)
				}
				if g.nGuTailTiles > 0 {
					pGUT := ps.pFusedMoEGu32Tail[g.gType]
					if g.dType == gguf.TypeQ2_0 {
						pGUT = ps.pFusedMoEGu64Tail[g.gType]
					}
					pcGUT := isa.GroupedFusedMoEV2PushConst{
						JobsAddr: jobsBDA, TileMapAddr: guTailTilesBDA,
						XS8Addr: xS8BDA, XScAddr: xS8ScBDA,
						BucketIdx: ws.MoEBucketIdx.Addr, OutAddr: hidS8BDA, OutScAddr: hidScBDA,
						LUTAddr: gL1, LUT2Addr: gL2,
						N: uint32(cfg.ExpertFFNDim), K: uint32(cfg.D),
						TotalMTiles: uint32(g.nGuTailTiles),
					}
					_ = e.hsaCtx.RecordDispatch(cb, pGUT, unsafe.Pointer(&pcGUT), uint64(uint32(unsafe.Sizeof(pcGUT))), uint32(cfg.ExpertFFNDim/128), uint32(g.nGuTailTiles), 1)
				}
				e.hsaCtx.RecordBarrierCompute(cb)

				if g.nTiles > 0 {
					pcDn := isa.GroupedFusedMoEV2PushConst{
						JobsAddr: jobsBDA, TileMapAddr: tilesBDA,
						XS8Addr: hidS8BDA, XScAddr: hidScBDA,
						OutAddr: moeOutF16BDA, LUTAddr: dL1,
						N: uint32(cfg.D), K: uint32(cfg.ExpertFFNDim),
						TotalMTiles: uint32(g.nTiles),
					}
					_ = e.hsaCtx.RecordDispatch(cb, ps.pFusedMoEDn[g.dType], unsafe.Pointer(&pcDn), uint64(uint32(unsafe.Sizeof(pcDn))), uint32(cfg.D/128), uint32(g.nTiles), 1)
				}
				if g.nTailTiles > 0 {
					pcDnT := isa.GroupedFusedMoEV2PushConst{
						JobsAddr: jobsBDA, TileMapAddr: tailTilesBDA,
						XS8Addr: hidS8BDA, XScAddr: hidScBDA,
						OutAddr: moeOutF16BDA, LUTAddr: dL1,
						N: uint32(cfg.D), K: uint32(cfg.ExpertFFNDim),
						TotalMTiles: uint32(g.nTailTiles),
					}
					_ = e.hsaCtx.RecordDispatch(cb, ps.pFusedMoEDnTail[g.dType], unsafe.Pointer(&pcDnT), uint64(uint32(unsafe.Sizeof(pcDnT))), uint32(cfg.D)/isa.MoEDownTailNTile(g.dType), uint32(g.nTailTiles), 1)
				}
				e.hsaCtx.RecordBarrierCompute(cb)
			} else {
				r := op.red
				if r.uCount == 0 {
					continue
				}
				copy(ws.HMoERedTokOff[redTokBase*2:(redTokBase+r.uCount)*2], r.tokOff)
				if r.totTok > 0 {
					copy(ws.HMoERedRow[redEntBase:redEntBase+r.totTok], r.row)
					copy(ws.HMoERedWt[redEntBase:redEntBase+r.totTok], r.wt)
				}
				if r.writeQ16 && fusedHC != nil && r.uCount == T && ps.pWaveReduceHC != nil {
					flHC := uint32(2 | 64) // DoNorm=1, XNOutF16=1
					if fusedHC.useQ16In {
						flHC |= 4
					}
					if fusedHC.useQ16Out {
						flHC |= 8
					}
					if fusedHC.espAddr != 0 {
						flHC |= 32
						if fusedHC.espAdd {
							flHC |= 128
						}
					}
					if shExpIsF16 {
						flHC |= 512
					}
					pcHC := isa.MoEWaveReduceHCWriteNormPushConst{
						SrcAddr:       moeOutF16BDA,
						DstAddr:       ws.PrevOut.Addr,
						TokOffAddr:    ws.MoERedTokOff.Addr + uint64(redTokBase)*8,
						RowAddr:       ws.MoERedRow.Addr + uint64(redEntBase)*4,
						WtAddr:        ws.MoERedWt.Addr + uint64(redEntBase)*4,
						RFullAddr:     ws.RFull.Addr,
						RQ16Addr:      ws.RQ16BDA,
						RQ16ScaleAddr: ws.RQ16ScaleBDA,
						PrevInjAddr:   ws.PrevInj.Addr,
						NormWAddr:     fusedHC.normBDA,
						XNOutAddr:     ws.Buf10K.Addr,
						ESPDirAddr:    fusedHC.espAddr,
						ESPScale:      fusedHC.espSc,
						UCount:        uint32(r.uCount),
						Flags:         flHC,
					}
					_ = e.hsaCtx.RecordDispatch(cb, ps.pWaveReduceHC, unsafe.Pointer(&pcHC), uint64(uint32(unsafe.Sizeof(pcHC))), uint32(r.uCount), 1, 1)
					e.hsaCtx.RecordBarrierCompute(cb)
					hcFusedDone = true
				} else {
					var fl uint32
					if r.writeQ16 {
						fl = 1
					}
					if shExpIsF16 {
						fl |= 2
					}
					pcRed := isa.MoEWaveReduceQ16PushConst{
						SrcAddr:     moeOutF16BDA,
						DstAddr:     ws.PrevOut.Addr,
						TokOffAddr:  ws.MoERedTokOff.Addr + uint64(redTokBase)*8,
						RowAddr:     ws.MoERedRow.Addr + uint64(redEntBase)*4,
						WtAddr:      ws.MoERedWt.Addr + uint64(redEntBase)*4,
						DmQ16Addr:   ws.DmQ16.Addr,
						DmQ16ScAddr: ws.DmQ16Scale.Addr,
						UCount:      uint32(r.uCount),
						Cols:        uint32(cfg.D),
						Flags:       fl,
					}
					_ = e.hsaCtx.RecordDispatch(cb, ps.pWaveReduce, unsafe.Pointer(&pcRed), uint64(uint32(unsafe.Sizeof(pcRed))), uint32((cfg.D+1279)/1280), uint32(r.uCount), 1)
					e.hsaCtx.RecordBarrierCompute(cb)
				}
				redTokBase += r.uCount
				redEntBase += r.totTok
			}
		}
	}

	// Unified 1-Flush-Per-Layer Buf12K accumulator shared across MoE_VRAM + PreStreamed Batch 0 + RemOffVRAM!
	// At 18K (184,320 rows <= 196,608 Buf12K FP16 rows), ALL 512 experts accumulate into Buf12K with ONE single
	// MoEWaveReduceF16Q16 at the very end -> cuts MoEWaveReduce & WaveRedTableCPU calls in HALF (-65 ms)!
	layerOutBase := 0
	var layerAccSJs []moeSubJob
	buildOffOps := func(start int, slots []prefill.RingSlotInfo, isLastBatch bool) []preparedOp {
		items := make([]moeExecItem, len(slots))
		for i, sl := range slots {
			m := offEntries[start+i]
			items[i] = moeExecItem{bdaG: sl.BDAGate, bdaU: sl.BDAUp, bdaD: sl.BDADown, gType: m.gType, dType: m.dType, off: m.off, cnt: m.cnt}
		}
		return buildAccumBatch(items, &layerOutBase, &layerAccSJs, isLastBatch, isLastBatch && compressDmQ16)
	}

	appendQ16 := func(cb *hsa.PM4Recorder) {
		if !compressDmQ16 {
			return
		}
		pcQ16 := isa.Q16PushConst{
			F32Addr: ws.PrevOut.Addr, Q16Addr: ws.DmQ16.Addr, ScaleAddr: ws.DmQ16Scale.Addr,
			Rows: uint32(T), Cols: uint32(cfg.D),
		}
		_ = e.hsaCtx.RecordDispatch(cb, ps.pCompressQ16, unsafe.Pointer(&pcQ16), uint64(uint32(unsafe.Sizeof(pcQ16))), uint32(cfg.D/32), uint32(T), 1)
	}

	// 4. Execute CB 1 (MoE_VRAM + Pre-Streamed Batch 0 = ~16 ms continuous GPU work, NO WaveReduce!)
	// while OVERLAPPING 16-thread CPU->ReBAR streaming of remaining OffVRAM experts (~7.5 ms << 16 ms -> 100% hidden!)
	// + building the ONE single WaveReduce table for the entire layer!
	hasOff := len(offSrcs) > 0
	var firstRingSlots []prefill.RingSlotInfo
	var firstOffOps []preparedOp
	var firstStreamDone chan struct{}
	var firstStreamUS float64
	var firstStreamLabel string
	waitFirstStream := func() {
		if firstStreamDone != nil {
			<-firstStreamDone
			firstStreamDone = nil
			if e.GPUProf != nil && firstStreamUS > 0 {
				lbl := firstStreamLabel
				if lbl == "" {
					lbl = "ReBAR_Stream16t"
				}
				e.GPUProf.RecordCPU("Prefill/MoE", lbl, firstStreamUS)
			}
			firstStreamUS = 0
			firstStreamLabel = ""
		}
	}
	defer waitFirstStream()
	var cb1Sig uint64 = shExpWaitSem
	halfRing := 0
	if ps.ring != nil {
		halfRing = ps.ring.NumSlots() / 2
		if halfRing < 1 {
			halfRing = 1
		}
	}
	// Stream remaining OffVRAM into the opposite half from preHalf (or half 0 if no pre-stream)!
	remStartHalf := 0
	if preHalf >= 0 {
		remStartHalf = 1 - preHalf
	}
	lastRingHalf := preHalf
	if lastRingHalf < 0 {
		lastRingHalf = 1
	}

	if len(vramJobs) > 0 {
		vItems := make([]moeExecItem, len(vramJobs))
		for i, j := range vramJobs {
			vItems[i] = moeExecItem{bdaG: j.bdaG, bdaU: j.bdaU, bdaD: j.bdaD, gType: j.gType, dType: j.dType, off: j.off, cnt: j.cnt}
		}
		deferRed := (hasOff && ps.ring != nil)
		vOps := buildAccumBatch(vItems, &layerOutBase, &layerAccSJs, !deferRed, !hasOff && compressDmQ16)
		hasInternalVRed := false
		for _, op := range vOps {
			if op.isReduce {
				hasInternalVRed = true
				break
			}
		}

		e.hsaCtx.BeginCmd(e.cbB)
		if e.GPUProf != nil {
			e.GPUProf.BeginCB(e.cbB, "Prefill/MoE_VRAM", l)
		}
		recordPreparedOps(e.cbB, vOps, 0)
		if e.GPUProf != nil {
			e.GPUProf.EndCB(e.cbB)
		}
		if err := e.hsaCtx.EndCmd(e.cbB); err != nil {
			return 0, 0, lastRingHalf, false, err
		}
		if deferRed {
			e.semSeq++
			sigVal := e.semSeq
			waitS := e.semGPU
			if shExpWaitSem == 0 {
				waitS = nil
			}
			if err := e.hsaCtx.SubmitTimeline(0, e.cbB, waitS, shExpWaitSem, e.semGPU, sigVal); err != nil {
				return 0, 0, lastRingHalf, false, err
			}
			firstCnt := len(offSrcs)
			if firstCnt > halfRing {
				firstCnt = halfRing
			}
			// Overlap 16-thread PCIe ReBAR streaming concurrently with WaveRedTableCPU + OffVRAM CB recording!
			firstRingSlots = ps.ring.PredictBatchSlots(offSrcs[:firstCnt], remStartHalf*halfRing)
			firstStreamDone = make(chan struct{})
			go func(srcs []prefill.ExpertSource, slotStart int) {
				var tStr time.Time
				if e.GPUProf != nil {
					tStr = time.Now()
				}
				var usedSDMA bool
				if usePrefillSDMA(T) {
					_, usedSDMA = ps.ring.StreamBatchSDMA(srcs, slotStart, 12)
				} else {
					ps.ring.StreamBatchParallel(srcs, slotStart, 12)
				}
				if e.GPUProf != nil {
					firstStreamUS = float64(time.Since(tStr).Microseconds())
					if usedSDMA {
						firstStreamLabel = "ReBAR_StreamSDMA2"
					} else {
						firstStreamLabel = "ReBAR_Stream16t"
					}
				}
				close(firstStreamDone)
			}(offSrcs[:firstCnt], remStartHalf*halfRing)
			// Build OffVRAM batch 0 + ONE single final WaveReduce concurrently with ReBAR_Stream16t!
			firstOffOps = buildOffOps(0, firstRingSlots, firstCnt >= len(offSrcs))
			if hasInternalVRed {
				if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
					return 0, 0, lastRingHalf, false, err
				}
				if e.GPUProf != nil {
					_ = e.GPUProf.Flush()
				}
				cb1Sig = 0
			} else {
				cb1Sig = sigVal
			}
		} else {
			e.semSeq++
			sigVal := e.semSeq
			waitS := e.semGPU
			if shExpWaitSem == 0 {
				waitS = nil
			}
			if err := e.hsaCtx.SubmitTimeline(0, e.cbB, waitS, shExpWaitSem, e.semGPU, sigVal); err != nil {
				return 0, 0, lastRingHalf, false, err
			}
			if !hasOff {
				if prof != nil {
					prof.MoEMS += float64(time.Since(t0).Microseconds()) / 1000.0
				}
				return sigVal, sigVal, lastRingHalf, hcFusedDone, nil
			}
			if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
				return 0, 0, lastRingHalf, false, err
			}
			if e.GPUProf != nil {
				_ = e.GPUProf.Flush()
			}
			cb1Sig = 0
		}
	}

	// 5. Execute remaining OffVRAM batches + ONE SINGLE fused Q16 WaveReduce at final batch!
	var finalSig uint64
	var preHalfFreeSig uint64
	if hasOff {
		if ps.ring == nil {
			return 0, 0, lastRingHalf, false, fmt.Errorf("off-VRAM experts present (%d) but ReBARExpertRing is nil", len(offSrcs))
		}
		curStart := 0
		curSlots := firstRingSlots
		curOps := firstOffOps
		curHalf := remStartHalf
		if len(curSlots) == 0 {
			firstCnt := len(offSrcs)
			if firstCnt > halfRing {
				firstCnt = halfRing
			}
			if usePrefillSDMA(T) {
				curSlots, _ = ps.ring.StreamBatchSDMA(offSrcs[:firstCnt], curHalf*halfRing, 16)
			} else {
				curSlots = ps.ring.StreamBatchParallel(offSrcs[:firstCnt], curHalf*halfRing, 16)
			}
			curOps = buildOffOps(0, curSlots, firstCnt >= len(offSrcs))
		}

		cb1BusySig := cb1Sig
		for curStart < len(offSrcs) {
			curCnt := len(curSlots)
			nextStart := curStart + curCnt
			isLastBatch := (nextStart >= len(offSrcs))

			useAltCB := (curHalf == 1)
			if cb1BusySig > 0 {
				useAltCB = true
			}
			cb := e.cbB
			halfBuf := 0
			if useAltCB {
				cb = ps.cbMoE
				halfBuf = 1
			}
			e.hsaCtx.BeginCmd(cb)
			if e.GPUProf != nil {
				e.GPUProf.BeginCB(cb, "Prefill/MoE_OffVRAM", l)
			}
			recordPreparedOps(cb, curOps, halfBuf)
			if e.GPUProf != nil {
				e.GPUProf.EndCB(cb)
			}
			if err := e.hsaCtx.EndCmd(cb); err != nil {
				return 0, 0, lastRingHalf, false, err
			}
			// Ensure async ReBAR streaming of batch 0 experts finished before GPU reads the ring slots!
			waitFirstStream()

			waitS := e.semGPU
			waitV := cb1BusySig
			if cb1BusySig == 0 {
				waitS = nil
			}
			cb1BusySig = 0

			if !isLastBatch {
				e.semSeq++
				sigVal := e.semSeq
				if err := e.hsaCtx.SubmitTimeline(0, cb, waitS, waitV, e.semGPU, sigVal); err != nil {
					return 0, 0, lastRingHalf, false, err
				}
				// Before writing to 1-curHalf (which may be preHalf used by CB 1!), ensure CB 1 finished!
				if waitV > 0 {
					if err := e.hsaCtx.WaitTimeline(e.semGPU, waitV, math.MaxUint64); err != nil {
						return 0, 0, lastRingHalf, false, err
					}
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
				var nextSlots []prefill.RingSlotInfo
				var usedSDMA bool
				if usePrefillSDMA(T) {
					nextSlots, usedSDMA = ps.ring.StreamBatchSDMA(offSrcs[nextStart:nextStart+nextCnt], nextHalf*halfRing, 16)
				} else {
					nextSlots = ps.ring.StreamBatchParallel(offSrcs[nextStart:nextStart+nextCnt], nextHalf*halfRing, 16)
				}
				if e.GPUProf != nil {
					lbl := "ReBAR_Stream16t"
					if usedSDMA {
						lbl = "ReBAR_StreamSDMA2"
					}
					e.GPUProf.RecordCPU("Prefill/MoE", lbl, float64(time.Since(tStr).Microseconds()))
				}
				nextOps := buildOffOps(nextStart, nextSlots, nextStart+nextCnt >= len(offSrcs))
				if e.GPUProf != nil {
					tStr = time.Now()
				}
				if err := e.hsaCtx.WaitTimeline(e.semGPU, sigVal, math.MaxUint64); err != nil {
					return 0, 0, lastRingHalf, false, err
				}
				if e.GPUProf != nil {
					e.GPUProf.RecordCPU("Prefill/MoE", "WaitGPU_AfterStream", float64(time.Since(tStr).Microseconds()))
					_ = e.GPUProf.Flush()
				}
				curStart = nextStart
				curSlots = nextSlots
				curOps = nextOps
				curHalf = nextHalf
			} else {
				// Final batch: submit asynchronously & return sigVal so Layer l+1 cbA records in parallel & chains on GPU!
				// Also return cb1Sig as preHalfFreeSig so Layer l+1's pre-stream goroutine waits ONLY for CB 1 (ring[preHalf])!
				e.semSeq++
				sigVal := e.semSeq
				if err := e.hsaCtx.SubmitTimeline(0, cb, waitS, waitV, e.semGPU, sigVal); err != nil {
					return 0, 0, lastRingHalf, false, err
				}
				finalSig = sigVal
				lastRingHalf = curHalf
				preHalfFreeSig = waitV
				break
			}
		}
	} else if len(vramJobs) == 0 && compressDmQ16 {
		e.hsaCtx.BeginCmd(e.cbB)
		appendQ16(e.cbB)
		if err := e.hsaCtx.EndCmd(e.cbB); err != nil {
			return 0, 0, lastRingHalf, false, err
		}
		e.semSeq++
		sigVal := e.semSeq
		if err := e.hsaCtx.SubmitTimeline(0, e.cbB, nil, 0, e.semGPU, sigVal); err != nil {
			return 0, 0, lastRingHalf, false, err
		}
		finalSig = sigVal
	}

	if prof != nil {
		prof.MoEMS += float64(time.Since(t0).Microseconds()) / 1000.0
	}
	return finalSig, preHalfFreeSig, lastRingHalf, hcFusedDone, nil
}
