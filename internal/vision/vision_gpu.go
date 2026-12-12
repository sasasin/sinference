package vision

import (
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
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

	cmdPool *vk.CommandPool
	cb      *vk.CommandBuffer

	pLN    *vk.ComputePipeline
	pGemm  *vk.ComputePipeline
	pRoPE  *vk.ComputePipeline
	pAttn  *vk.ComputePipeline
	pMerge *vk.ComputePipeline

	// Reusable scratch workspace (grown lazily up to max N seen, freed completely on Close!)
	wsMu       sync.Mutex
	wsCapPatch int
	bufHS      *vk.Buffer // [N, D] F32 (ReBAR/host-visible for zero-copy patch upload!)
	hHS        []float32
	bufNorm    *vk.Buffer // [N, D] F32
	bufQKV     *vk.Buffer // [N, 3*D] F32
	bufAttn    *vk.Buffer // [N, D] F32
	bufFFN     *vk.Buffer // [N, FFNDim] F32
	bufMergeIn *vk.Buffer // [MergedN, 4*D] F32
	bufMergeMd *vk.Buffer // [MergedN, 4*D] F32
	bufOut     *vk.Buffer // [MergedN, ProjDim] F32 (host-visible for zero-copy readback!)
	hOut       []float32
}

func (e *Encoder) initGPU(vramBuf *vk.Buffer) error {
	ctx := e.vkCtx
	gs := &gpuState{
		baseBDA: vramBuf.BDA,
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

	if gs.cmdPool, err = ctx.CreateCommandPool(); err != nil {
		return fmt.Errorf("vision cmdPool: %w", err)
	}
	if gs.cb, err = ctx.AllocCommandBuffer(gs.cmdPool); err != nil {
		gs.destroy(ctx)
		return fmt.Errorf("vision cb: %w", err)
	}
	if gs.pLN, err = ctx.CreateComputePipeline(spirv.ViTLayerNormShader(), uint32(unsafe.Sizeof(spirv.ViTLayerNormPushConst{})), 32); err != nil {
		gs.destroy(ctx)
		return fmt.Errorf("vision pLN: %w", err)
	}
	if gs.pGemm, err = ctx.CreateComputePipeline(spirv.ViTBF16GemmShader(), uint32(unsafe.Sizeof(spirv.ViTBF16GemmPushConst{})), 32); err != nil {
		gs.destroy(ctx)
		return fmt.Errorf("vision pGemm: %w", err)
	}
	if gs.pRoPE, err = ctx.CreateComputePipeline(spirv.ViT2DRoPEShader(), uint32(unsafe.Sizeof(spirv.ViT2DRoPEPushConst{})), 32); err != nil {
		gs.destroy(ctx)
		return fmt.Errorf("vision pRoPE: %w", err)
	}
	if gs.pAttn, err = ctx.CreateComputePipeline(spirv.ViTAttentionShader(), uint32(unsafe.Sizeof(spirv.ViTAttentionPushConst{})), 32); err != nil {
		gs.destroy(ctx)
		return fmt.Errorf("vision pAttn: %w", err)
	}
	if gs.pMerge, err = ctx.CreateComputePipeline(spirv.ViTSpatialMergeShader(), uint32(unsafe.Sizeof(spirv.ViTSpatialMergePushConst{})), 32); err != nil {
		gs.destroy(ctx)
		return fmt.Errorf("vision pMerge: %w", err)
	}
	e.gpu = gs
	return nil
}

func (gs *gpuState) destroyWorkspace(ctx *vk.Context) {
	if gs == nil {
		return
	}
	for _, b := range []*vk.Buffer{gs.bufHS, gs.bufNorm, gs.bufQKV, gs.bufAttn, gs.bufFFN, gs.bufMergeIn, gs.bufMergeMd, gs.bufOut} {
		if b != nil {
			ctx.DestroyBuffer(b)
		}
	}
	gs.bufHS, gs.bufNorm, gs.bufQKV, gs.bufAttn, gs.bufFFN = nil, nil, nil, nil, nil
	gs.bufMergeIn, gs.bufMergeMd, gs.bufOut = nil, nil, nil
	gs.hHS, gs.hOut = nil, nil
	gs.wsCapPatch = 0
}

func (gs *gpuState) destroy(ctx *vk.Context) {
	if gs == nil {
		return
	}
	gs.destroyWorkspace(ctx)
	for _, p := range []*vk.ComputePipeline{gs.pLN, gs.pGemm, gs.pRoPE, gs.pAttn, gs.pMerge} {
		if p != nil {
			ctx.DestroyComputePipeline(p)
		}
	}
	gs.pLN, gs.pGemm, gs.pRoPE, gs.pAttn, gs.pMerge = nil, nil, nil, nil, nil
	if gs.cmdPool != nil {
		ctx.DestroyCommandPool(gs.cmdPool)
		gs.cmdPool = nil
	}
}

func (gs *gpuState) ensureWorkspace(ctx *vk.Context, cfg *Config, nPatches int) error {
	if gs.wsCapPatch >= nPatches {
		return nil
	}
	gs.destroyWorkspace(ctx)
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

	devFlags := vk.BufUsageStorage | vk.BufUsageBDA
	devProps := vk.MemPropDeviceLocal
	hostProps := vk.MemPropHostVisible | vk.MemPropHostCoherent
	rebarProps := vk.MemPropDeviceLocal | vk.MemPropHostVisible | vk.MemPropHostCoherent

	mkDev := func(sz uint64) (*vk.Buffer, error) {
		return ctx.CreateBuffer((sz+255)&^255, devFlags, devProps, 0)
	}
	mkHost := func(sz uint64) (*vk.Buffer, []float32, error) {
		b, err := ctx.CreateBuffer((sz+255)&^255, devFlags, rebarProps, 0)
		if err != nil {
			b, err = ctx.CreateBuffer((sz+255)&^255, devFlags, hostProps, 0)
			if err != nil {
				return nil, nil, err
			}
		}
		ptr, err := ctx.MapBuffer(b)
		if err != nil {
			ctx.DestroyBuffer(b)
			return nil, nil, err
		}
		return b, unsafe.Slice((*float32)(ptr), sz/4), nil
	}

	mkHostRead := func(sz uint64) (*vk.Buffer, []float32, error) {
		b, err := ctx.CreateBuffer((sz+255)&^255, devFlags, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			b, err = ctx.CreateBuffer((sz+255)&^255, devFlags, hostProps, 0)
			if err != nil {
				return nil, nil, err
			}
		}
		ptr, err := ctx.MapBuffer(b)
		if err != nil {
			ctx.DestroyBuffer(b)
			return nil, nil, err
		}
		return b, unsafe.Slice((*float32)(ptr), sz/4), nil
	}

	var err error
	if gs.bufHS, gs.hHS, err = mkHost(uint64(capN) * D * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	if gs.bufNorm, err = mkDev(uint64(capN) * D * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	if gs.bufQKV, err = mkDev(uint64(capN) * 3 * D * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	if gs.bufAttn, err = mkDev(uint64(capN) * D * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	if gs.bufFFN, err = mkDev(uint64(capN) * FFN * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	if gs.bufMergeIn, err = mkDev(uint64(capMerged) * MD * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	if gs.bufMergeMd, err = mkDev(uint64(capMerged) * MD * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	if gs.bufOut, gs.hOut, err = mkHostRead(uint64(capMerged) * PD * 4); err != nil {
		gs.destroyWorkspace(ctx)
		return err
	}
	gs.wsCapPatch = capN
	return nil
}

// encodeImageGPU runs the entire 27-layer ViT + 2D Vision RoPE + 2x2 qwen3vl_merger on Vulkan GPU in a single command buffer.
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

	if err := gs.ensureWorkspace(e.vkCtx, cfg, nPatches); err != nil {
		return nil, fmt.Errorf("vision workspace: %w", err)
	}

	// 1. Patch embedding + bilinear 2D position embedding directly into mapped ReBAR bufHS [nPatches, D]
	e.computePatchEmbedInto(rgbCHW, w, h, gs.hHS[:nPatches*D])

	// 2. Record all 27 ViT layers + Post-LN + 2x2 Spatial Merger + mm.0/mm.2 MLP in ONE Vulkan command buffer!
	ctx := e.vkCtx
	cb := gs.cb
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}

	dispatchGemm := func(xBDA, wBDA, bBDA, resBDA, yBDA uint64, M, N, K int, flags uint32) {
		pc := spirv.ViTBF16GemmPushConst{
			XAddr: xBDA, WAddr: wBDA, BAddr: bBDA, ResAddr: resBDA, YAddr: yBDA,
			M: uint32(M), N: uint32(N), K: uint32(K), Flags: flags,
		}
		ctx.CmdBindDispatch(cb, gs.pGemm, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32((N+63)/64), uint32((M+63)/64), 1)
	}
	dispatchLN := func(srcBDA, dstBDA, wBDA, bBDA uint64) {
		pc := spirv.ViTLayerNormPushConst{
			SrcAddr: srcBDA, DstAddr: dstBDA, WAddr: wBDA, BAddr: bBDA,
			N: uint32(nPatches), D: uint32(D), Eps: float32(cfg.LayerNormEps),
		}
		ctx.CmdBindDispatch(cb, gs.pLN, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(nPatches), 1, 1)
	}

	thetaLog := float32(-2.0 * math.Log(10000.0) / float64(cfg.HeadDim/2))
	attnScale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))

	for l := 0; l < cfg.BlockCount; l++ {
		blk := &gs.blocks[l]
		// LN1 -> QKV
		dispatchLN(gs.bufHS.BDA, gs.bufNorm.BDA, blk.ln1W, blk.ln1B)
		ctx.CmdBarrierCompute(cb)
		dispatchGemm(gs.bufNorm.BDA, blk.qkvW, blk.qkvB, 0, gs.bufQKV.BDA, nPatches, 3*D, D, 1)
		ctx.CmdBarrierCompute(cb)

		// 2D Vision RoPE on Q & K in-place
		pcRoPE := spirv.ViT2DRoPEPushConst{
			QKVAddr: gs.bufQKV.BDA, N: uint32(nPatches), GridW: uint32(gridW),
			D: uint32(D), HeadDim: uint32(cfg.HeadDim), ThetaLog: thetaLog,
		}
		ctx.CmdBindDispatch(cb, gs.pRoPE, unsafe.Pointer(&pcRoPE), uint32(unsafe.Sizeof(pcRoPE)), uint32(nPatches), uint32(cfg.NumHeads), 1)
		ctx.CmdBarrierCompute(cb)

		// Bidirectional Self-Attention
		pcAttn := spirv.ViTAttentionPushConst{
			QKVAddr: gs.bufQKV.BDA, OutAddr: gs.bufAttn.BDA,
			N: uint32(nPatches), D: uint32(D), HeadDim: uint32(cfg.HeadDim), Scale: attnScale,
		}
		ctx.CmdBindDispatch(cb, gs.pAttn, unsafe.Pointer(&pcAttn), uint32(unsafe.Sizeof(pcAttn)), uint32(nPatches), uint32(cfg.NumHeads), 1)
		ctx.CmdBarrierCompute(cb)

		// Out Proj + Bias + Residual into HS
		dispatchGemm(gs.bufAttn.BDA, blk.outW, blk.outB, gs.bufHS.BDA, gs.bufHS.BDA, nPatches, D, D, 1|4)
		ctx.CmdBarrierCompute(cb)

		// LN2 -> FFN Up (Bias + GELU) -> FFN Down (Bias + Residual into HS)
		dispatchLN(gs.bufHS.BDA, gs.bufNorm.BDA, blk.ln2W, blk.ln2B)
		ctx.CmdBarrierCompute(cb)
		dispatchGemm(gs.bufNorm.BDA, blk.ffnUpW, blk.ffnUpB, 0, gs.bufFFN.BDA, nPatches, cfg.FFNDim, D, 1|2)
		ctx.CmdBarrierCompute(cb)
		dispatchGemm(gs.bufFFN.BDA, blk.ffnDownW, blk.ffnDownB, gs.bufHS.BDA, gs.bufHS.BDA, nPatches, D, cfg.FFNDim, 1|4)
		ctx.CmdBarrierCompute(cb)
	}

	// 3. Post LayerNorm -> 2x2 Spatial Merge -> mm.0 (4608->4608 + Bias + GELU) -> mm.2 (4608->2560 + Bias)
	dispatchLN(gs.bufHS.BDA, gs.bufNorm.BDA, gs.postLnW, gs.postLnB)
	ctx.CmdBarrierCompute(cb)

	pcMerge := spirv.ViTSpatialMergePushConst{
		SrcAddr: gs.bufNorm.BDA, DstAddr: gs.bufMergeIn.BDA,
		GridW: uint32(gridW), MergedW: uint32(mergedW), MergedN: uint32(mergedN),
		D: uint32(D), SM: uint32(sm),
	}
	ctx.CmdBindDispatch(cb, gs.pMerge, unsafe.Pointer(&pcMerge), uint32(unsafe.Sizeof(pcMerge)), uint32(mergedN), 1, 1)
	ctx.CmdBarrierCompute(cb)

	mergeDim := D * sm * sm
	dispatchGemm(gs.bufMergeIn.BDA, gs.mm0W, gs.mm0B, 0, gs.bufMergeMd.BDA, mergedN, mergeDim, mergeDim, 1|2)
	ctx.CmdBarrierCompute(cb)
	dispatchGemm(gs.bufMergeMd.BDA, gs.mm2W, gs.mm2B, 0, gs.bufOut.BDA, mergedN, cfg.ProjDim, mergeDim, 1)

	if err := ctx.EndCmd(cb); err != nil {
		return nil, err
	}
	if err := ctx.SubmitAndWait(0, cb); err != nil {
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
