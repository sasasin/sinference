package vision

import (
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/rdna4"
)

type vitBlockGPU struct {
	ln1W, ln1B         uint64
	ln2W, ln2B         uint64
	qkvW, qkvB         uint64
	outW, outB         uint64
	ffnUpW, ffnUpB     uint64
	ffnDownW, ffnDownB uint64
}

type gpuState struct {
	baseBDA uint64

	postLnW, postLnB uint64
	mm0W, mm0B       uint64
	mm2W, mm2B       uint64
	blocks           []vitBlockGPU

	queue *hsa.Queue
	rec   *hsa.PM4Recorder
	exe   *hsa.Executable

	kLN    *hsa.Kernel
	kGemm  *hsa.Kernel
	kRoPE  *hsa.Kernel
	kAttn  *hsa.Kernel
	kMerge *hsa.Kernel

	// Reusable scratch workspace (grown lazily up to max N seen, freed completely on Close)
	wsMu       sync.Mutex
	wsCapPatch int
	bufHS      *hsa.Buffer // [N, D] F32 (ReBAR/host-accessible for zero-copy patch upload)
	hHS        []float32
	bufNorm    *hsa.Buffer // [N, D] F32
	bufQKV     *hsa.Buffer // [N, 3*D] F32
	bufAttn    *hsa.Buffer // [N, D] F32
	bufFFN     *hsa.Buffer // [N, FFNDim] F32
	bufMergeIn *hsa.Buffer // [MergedN, 4*D] F32
	bufMergeMd *hsa.Buffer // [MergedN, 4*D] F32
	bufOut     *hsa.Buffer // [MergedN, ProjDim] F32 (host-fine for zero-copy readback)
	hOut       []float32
}

func (e *Encoder) initGPU(vramBuf *hsa.Buffer) error {
	ctx := e.hsaCtx
	gs := &gpuState{
		baseBDA: vramBuf.Addr,
		blocks:  make([]vitBlockGPU, e.Cfg.BlockCount),
	}

	bdaOf := func(name string) (uint64, error) {
		ti := e.mmFile.TensorMap[name]
		if ti == nil {
			return 0, fmt.Errorf("missing GPU vision tensor %s", name)
		}
		return gs.baseBDA + ti.Offset, nil
	}

	var err error
	if gs.postLnW, err = bdaOf("v.post_ln.weight"); err != nil {
		return err
	}
	if gs.postLnB, err = bdaOf("v.post_ln.bias"); err != nil {
		return err
	}
	if gs.mm0W, err = bdaOf("mm.0.weight"); err != nil {
		return err
	}
	if gs.mm0B, err = bdaOf("mm.0.bias"); err != nil {
		return err
	}
	if gs.mm2W, err = bdaOf("mm.2.weight"); err != nil {
		return err
	}
	if gs.mm2B, err = bdaOf("mm.2.bias"); err != nil {
		return err
	}
	for l := 0; l < e.Cfg.BlockCount; l++ {
		p := fmt.Sprintf("v.blk.%d.", l)
		b := &gs.blocks[l]
		if b.ln1W, err = bdaOf(p + "ln1.weight"); err != nil {
			return err
		}
		if b.ln1B, err = bdaOf(p + "ln1.bias"); err != nil {
			return err
		}
		if b.ln2W, err = bdaOf(p + "ln2.weight"); err != nil {
			return err
		}
		if b.ln2B, err = bdaOf(p + "ln2.bias"); err != nil {
			return err
		}
		if b.qkvW, err = bdaOf(p + "attn_qkv.weight"); err != nil {
			return err
		}
		if b.qkvB, err = bdaOf(p + "attn_qkv.bias"); err != nil {
			return err
		}
		if b.outW, err = bdaOf(p + "attn_out.weight"); err != nil {
			return err
		}
		if b.outB, err = bdaOf(p + "attn_out.bias"); err != nil {
			return err
		}
		if b.ffnUpW, err = bdaOf(p + "ffn_up.weight"); err != nil {
			return err
		}
		if b.ffnUpB, err = bdaOf(p + "ffn_up.bias"); err != nil {
			return err
		}
		if b.ffnDownW, err = bdaOf(p + "ffn_down.weight"); err != nil {
			return err
		}
		if b.ffnDownB, err = bdaOf(p + "ffn_down.bias"); err != nil {
			return err
		}
	}

	if gs.queue, err = ctx.CreateQueue(1024, false); err != nil {
		gs.destroy()
		return fmt.Errorf("vision queue: %w", err)
	}
	if gs.rec, err = ctx.NewPM4Recorder(512*1024, 256*1024); err != nil {
		gs.destroy()
		return fmt.Errorf("vision PM4Recorder: %w", err)
	}
	elf := rdna4.BuildMultiHSACO([]rdna4.KernelSpec{
		isa.ViTLayerNormSpec(),
		isa.ViTBF16GemmSpec(),
		isa.ViT2DRoPESpec(),
		isa.ViTAttentionSpec(),
		isa.ViTSpatialMergeSpec(),
	})
	if gs.exe, err = ctx.LoadExecutable(elf); err != nil {
		gs.destroy()
		return fmt.Errorf("vision LoadExecutable: %w", err)
	}
	if gs.kLN, err = gs.exe.ResolveKernel("vit_layer_norm"); err != nil {
		gs.destroy()
		return fmt.Errorf("vision kLN: %w", err)
	}
	if gs.kGemm, err = gs.exe.ResolveKernel("vit_bf16_gemm"); err != nil {
		gs.destroy()
		return fmt.Errorf("vision kGemm: %w", err)
	}
	if gs.kRoPE, err = gs.exe.ResolveKernel("vit_2d_rope"); err != nil {
		gs.destroy()
		return fmt.Errorf("vision kRoPE: %w", err)
	}
	if gs.kAttn, err = gs.exe.ResolveKernel("vit_attention"); err != nil {
		gs.destroy()
		return fmt.Errorf("vision kAttn: %w", err)
	}
	if gs.kMerge, err = gs.exe.ResolveKernel("vit_spatial_merge"); err != nil {
		gs.destroy()
		return fmt.Errorf("vision kMerge: %w", err)
	}
	e.gpu = gs
	return nil
}

func (gs *gpuState) destroyWorkspace() {
	if gs == nil {
		return
	}
	for _, b := range []*hsa.Buffer{gs.bufHS, gs.bufNorm, gs.bufQKV, gs.bufAttn, gs.bufFFN, gs.bufMergeIn, gs.bufMergeMd, gs.bufOut} {
		if b != nil {
			b.Free()
		}
	}
	gs.bufHS, gs.bufNorm, gs.bufQKV, gs.bufAttn, gs.bufFFN = nil, nil, nil, nil, nil
	gs.bufMergeIn, gs.bufMergeMd, gs.bufOut = nil, nil, nil
	gs.hHS, gs.hOut = nil, nil
	gs.wsCapPatch = 0
}

func (gs *gpuState) destroy() {
	if gs == nil {
		return
	}
	gs.destroyWorkspace()
	if gs.exe != nil {
		gs.exe.Destroy()
		gs.exe = nil
	}
	gs.kLN, gs.kGemm, gs.kRoPE, gs.kAttn, gs.kMerge = nil, nil, nil, nil, nil
	if gs.rec != nil {
		gs.rec.Free()
		gs.rec = nil
	}
	if gs.queue != nil {
		gs.queue.Destroy()
		gs.queue = nil
	}
}

func (gs *gpuState) ensureWorkspace(ctx *hsa.Context, cfg *Config, nPatches int) error {
	if gs.wsCapPatch >= nPatches {
		return nil
	}
	gs.destroyWorkspace()
	capN := nPatches
	if capN < 256 {
		capN = 256
	}
	sm2 := cfg.SpatialMergeSize * cfg.SpatialMergeSize
	capMerged := (capN + sm2 - 1) / sm2
	if capMerged < 64 {
		capMerged = 64
	}
	D := uint64(cfg.HiddenDim)
	FFN := uint64(cfg.FFNDim)
	MD := uint64(cfg.HiddenDim * sm2)
	PD := uint64(cfg.ProjDim)

	mkDev := func(sz uint64) (*hsa.Buffer, error) {
		return ctx.AllocVRAM((sz + 255) &^ 255)
	}
	mkHost := func(sz uint64) (*hsa.Buffer, []float32, error) {
		aligned := (sz + 255) &^ 255
		if b, err := ctx.AllocVRAM(aligned); err == nil {
			if err := b.AllowCPUAccess(); err == nil {
				return b, unsafe.Slice((*float32)(b.Ptr), sz/4), nil
			}
			b.Free()
		}
		b, err := ctx.AllocHostFine(aligned)
		if err != nil {
			return nil, nil, err
		}
		return b, unsafe.Slice((*float32)(b.Ptr), sz/4), nil
	}
	mkHostRead := func(sz uint64) (*hsa.Buffer, []float32, error) {
		b, err := ctx.AllocHostFine((sz + 255) &^ 255)
		if err != nil {
			return nil, nil, err
		}
		return b, unsafe.Slice((*float32)(b.Ptr), sz/4), nil
	}

	var err error
	if gs.bufHS, gs.hHS, err = mkHost(uint64(capN) * D * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	if gs.bufNorm, err = mkDev(uint64(capN) * D * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	if gs.bufQKV, err = mkDev(uint64(capN) * 3 * D * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	if gs.bufAttn, err = mkDev(uint64(capN) * D * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	if gs.bufFFN, err = mkDev(uint64(capN) * FFN * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	if gs.bufMergeIn, err = mkDev(uint64(capMerged) * MD * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	if gs.bufMergeMd, err = mkDev(uint64(capMerged) * MD * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	if gs.bufOut, gs.hOut, err = mkHostRead(uint64(capMerged) * PD * 4); err != nil {
		gs.destroyWorkspace()
		return err
	}
	gs.wsCapPatch = capN
	return nil
}

// encodeImageGPU runs the entire 27-layer ViT + 2D Vision RoPE + 2x2 qwen3vl_merger on RDNA4 GPU in a single PM4_IB.
func (e *Encoder) encodeImageGPU(rgbCHW []float32, w, h int) ([][]float32, error) {
	cfg := &e.Cfg
	gs := e.gpu
	gs.wsMu.Lock()
	defer gs.wsMu.Unlock()

	p := cfg.PatchSize
	sm := cfg.SpatialMergeSize
	gridW := w / p
	gridH := h / p
	nPatches := gridW * gridH
	mergedW := gridW / sm
	mergedH := gridH / sm
	mergedN := mergedW * mergedH
	D := cfg.HiddenDim

	if err := gs.ensureWorkspace(e.hsaCtx, cfg, nPatches); err != nil {
		return nil, fmt.Errorf("vision workspace: %w", err)
	}

	// 1. Patch embedding + bilinear 2D position embedding directly into ReBAR/host-accessible bufHS [nPatches, D]
	e.computePatchEmbedInto(rgbCHW, w, h, gs.hHS[:nPatches*D])

	// 2. Record all 27 ViT layers + Post-LN + 2x2 Spatial Merger + mm.0/mm.2 MLP in ONE PM4_IB!
	rec := gs.rec
	rec.Reset()

	dispatchGemm := func(xBDA, wBDA, bBDA, resBDA, yBDA uint64, M, N, K int, flags uint32) error {
		pc := isa.ViTBF16GemmPushConst{
			XAddr: xBDA, WAddr: wBDA, BAddr: bBDA, ResAddr: resBDA, YAddr: yBDA,
			M: uint32(M), N: uint32(N), K: uint32(K), Flags: flags,
		}
		return rec.DispatchDirectArgs(gs.kGemm, 256, 1, 1, uint32((N+63)/64), uint32((M+63)/64), 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
	}
	dispatchLN := func(srcBDA, dstBDA, wBDA, bBDA uint64) error {
		pc := isa.ViTLayerNormPushConst{
			SrcAddr: srcBDA, DstAddr: dstBDA, WAddr: wBDA, BAddr: bBDA,
			N: uint32(nPatches), D: uint32(D), Eps: float32(cfg.LayerNormEps),
		}
		return rec.DispatchDirectArgs(gs.kLN, 256, 1, 1, uint32(nPatches), 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
	}

	thetaLog := float32(-2.0 * math.Log(10000.0) / float64(cfg.HeadDim/2))
	attnScale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))

	for l := 0; l < cfg.BlockCount; l++ {
		blk := &gs.blocks[l]
		if err := dispatchLN(gs.bufHS.Addr, gs.bufNorm.Addr, blk.ln1W, blk.ln1B); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)
		if err := dispatchGemm(gs.bufNorm.Addr, blk.qkvW, blk.qkvB, 0, gs.bufQKV.Addr, nPatches, 3*D, D, 1); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)

		pcRoPE := isa.ViT2DRoPEPushConst{
			QKVAddr: gs.bufQKV.Addr, N: uint32(nPatches), GridW: uint32(gridW),
			D: uint32(D), HeadDim: uint32(cfg.HeadDim), ThetaLog: thetaLog,
		}
		if err := rec.DispatchDirectArgs(gs.kRoPE, 64, 1, 1, uint32(nPatches), uint32(cfg.NumHeads), 1, unsafe.Pointer(&pcRoPE), uint64(unsafe.Sizeof(pcRoPE))); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)

		pcAttn := isa.ViTAttentionPushConst{
			QKVAddr: gs.bufQKV.Addr, OutAddr: gs.bufAttn.Addr,
			N: uint32(nPatches), D: uint32(D), HeadDim: uint32(cfg.HeadDim), Scale: attnScale,
		}
		if err := rec.DispatchDirectArgs(gs.kAttn, 32, 1, 1, uint32(nPatches), uint32(cfg.NumHeads), 1, unsafe.Pointer(&pcAttn), uint64(unsafe.Sizeof(pcAttn))); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)

		if err := dispatchGemm(gs.bufAttn.Addr, blk.outW, blk.outB, gs.bufHS.Addr, gs.bufHS.Addr, nPatches, D, D, 1|4); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)

		if err := dispatchLN(gs.bufHS.Addr, gs.bufNorm.Addr, blk.ln2W, blk.ln2B); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)
		if err := dispatchGemm(gs.bufNorm.Addr, blk.ffnUpW, blk.ffnUpB, 0, gs.bufFFN.Addr, nPatches, cfg.FFNDim, D, 1|2); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)
		if err := dispatchGemm(gs.bufFFN.Addr, blk.ffnDownW, blk.ffnDownB, gs.bufHS.Addr, gs.bufHS.Addr, nPatches, D, cfg.FFNDim, 1|4); err != nil {
			return nil, err
		}
		rec.BarrierCompute(false)
	}

	if err := dispatchLN(gs.bufHS.Addr, gs.bufNorm.Addr, gs.postLnW, gs.postLnB); err != nil {
		return nil, err
	}
	rec.BarrierCompute(false)

	pcMerge := isa.ViTSpatialMergePushConst{
		SrcAddr: gs.bufNorm.Addr, DstAddr: gs.bufMergeIn.Addr,
		GridW: uint32(gridW), MergedW: uint32(mergedW), MergedN: uint32(mergedN),
		D: uint32(D), SM: uint32(sm),
	}
	if err := rec.DispatchDirectArgs(gs.kMerge, 256, 1, 1, uint32(mergedN), 1, 1, unsafe.Pointer(&pcMerge), uint64(unsafe.Sizeof(pcMerge))); err != nil {
		return nil, err
	}
	rec.BarrierCompute(false)

	mergeDim := D * sm * sm
	if err := dispatchGemm(gs.bufMergeIn.Addr, gs.mm0W, gs.mm0B, 0, gs.bufMergeMd.Addr, mergedN, mergeDim, mergeDim, 1|2); err != nil {
		return nil, err
	}
	rec.BarrierCompute(false)
	if err := dispatchGemm(gs.bufMergeMd.Addr, gs.mm2W, gs.mm2B, 0, gs.bufOut.Addr, mergedN, cfg.ProjDim, mergeDim, 1); err != nil {
		return nil, err
	}

	if _, err := rec.SubmitAndWait(gs.queue); err != nil {
		return nil, fmt.Errorf("vision GPU submit: %w", err)
	}

	outTokens := make([][]float32, mergedN)
	for i := 0; i < mergedN; i++ {
		tok := make([]float32, cfg.ProjDim)
		copy(tok, gs.hOut[i*cfg.ProjDim:(i+1)*cfg.ProjDim])
		outTokens[i] = tok
	}
	return outTokens, nil
}
