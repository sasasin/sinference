package vision

import (
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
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

type bdaSlot struct {
	dst  *uint64
	name string
}

func (gs *gpuState) bindBDAs(mmFile *gguf.File, slots []bdaSlot) error {
	for _, s := range slots {
		ti := mmFile.TensorMap[s.name]
		if ti == nil {
			return fmt.Errorf("missing GPU vision tensor %s", s.name)
		}
		*s.dst = gs.baseBDA + ti.Offset
	}
	return nil
}

func (gs *gpuState) bindTensorBDAs(mmFile *gguf.File, blockCount int) error {
	core := []bdaSlot{
		{&gs.postLnW, "v.post_ln.weight"},
		{&gs.postLnB, "v.post_ln.bias"},
		{&gs.mm0W, "mm.0.weight"},
		{&gs.mm0B, "mm.0.bias"},
		{&gs.mm2W, "mm.2.weight"},
		{&gs.mm2B, "mm.2.bias"},
	}
	if err := gs.bindBDAs(mmFile, core); err != nil {
		return err
	}
	for l := range blockCount {
		p := fmt.Sprintf("v.blk.%d.", l)
		b := &gs.blocks[l]
		slots := []bdaSlot{
			{&b.ln1W, p + "ln1.weight"},
			{&b.ln1B, p + "ln1.bias"},
			{&b.ln2W, p + "ln2.weight"},
			{&b.ln2B, p + "ln2.bias"},
			{&b.qkvW, p + "attn_qkv.weight"},
			{&b.qkvB, p + "attn_qkv.bias"},
			{&b.outW, p + "attn_out.weight"},
			{&b.outB, p + "attn_out.bias"},
			{&b.ffnUpW, p + "ffn_up.weight"},
			{&b.ffnUpB, p + "ffn_up.bias"},
			{&b.ffnDownW, p + "ffn_down.weight"},
			{&b.ffnDownB, p + "ffn_down.bias"},
		}
		if err := gs.bindBDAs(mmFile, slots); err != nil {
			return err
		}
	}
	return nil
}

func (gs *gpuState) buildKernels(ctx *hsa.Context) error {
	var err error
	if gs.queue, err = ctx.CreateQueue(1024, false); err != nil {
		return fmt.Errorf("vision queue: %w", err)
	}
	if gs.rec, err = ctx.NewPM4Recorder(512*1024, 256*1024); err != nil {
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
		return fmt.Errorf("vision LoadExecutable: %w", err)
	}
	kernels := []struct {
		dst  **hsa.Kernel
		name string
		tag  string
	}{
		{&gs.kLN, "vit_layer_norm", "vision kLN"},
		{&gs.kGemm, "vit_bf16_gemm", "vision kGemm"},
		{&gs.kRoPE, "vit_2d_rope", "vision kRoPE"},
		{&gs.kAttn, "vit_attention", "vision kAttn"},
		{&gs.kMerge, "vit_spatial_merge", "vision kMerge"},
	}
	for _, k := range kernels {
		kk, err := gs.exe.ResolveKernel(k.name)
		if err != nil {
			return fmt.Errorf("%s: %w", k.tag, err)
		}
		*k.dst = kk
	}
	return nil
}

func (e *Encoder) initGPU(vramBuf *hsa.Buffer) error {
	gs := &gpuState{
		baseBDA: vramBuf.Addr,
		blocks:  make([]vitBlockGPU, e.Cfg.BlockCount),
	}
	if err := gs.bindTensorBDAs(e.mmFile, e.Cfg.BlockCount); err != nil {
		return err
	}
	if err := gs.buildKernels(e.hsaCtx); err != nil {
		gs.destroy()
		return err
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
	capN := max(nPatches, 256)
	sm2 := cfg.SpatialMergeSize * cfg.SpatialMergeSize
	capMerged := max((capN+sm2-1)/sm2, 64)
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

type vitBlockDims struct {
	nPatches  int
	gridW     int
	hiddenDim int
	thetaLog  float32
	attnScale float32
}

func (gs *gpuState) dispatchGemm(pc isa.ViTBF16GemmPushConst) error {
	return gs.rec.DispatchDirectArgs(gs.kGemm, hsa.D3(256, 1, 1), hsa.D3((pc.N+63)/64, (pc.M+63)/64, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
}

func (gs *gpuState) dispatchLN(srcBDA, dstBDA, wBDA, bBDA uint64, pc isa.ViTLayerNormPushConst) error {
	pc.SrcAddr, pc.DstAddr, pc.WAddr, pc.BAddr = srcBDA, dstBDA, wBDA, bBDA
	return gs.rec.DispatchDirectArgs(gs.kLN, hsa.D3(256, 1, 1), hsa.D3(pc.N, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
}

func (gs *gpuState) recordViTBlock(cfg *Config, blk *vitBlockGPU, d vitBlockDims) error {
	rec := gs.rec
	D := uint32(d.hiddenDim)
	N := uint32(d.nPatches)
	lnBase := isa.ViTLayerNormPushConst{N: N, D: D, Eps: float32(cfg.LayerNormEps)}

	if err := gs.dispatchLN(gs.bufHS.Addr, gs.bufNorm.Addr, blk.ln1W, blk.ln1B, lnBase); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	if err := gs.dispatchGemm(isa.ViTBF16GemmPushConst{
		XAddr: gs.bufNorm.Addr, WAddr: blk.qkvW, BAddr: blk.qkvB, YAddr: gs.bufQKV.Addr,
		M: N, N: 3 * D, K: D, Flags: 1,
	}); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	pcRoPE := isa.ViT2DRoPEPushConst{
		QKVAddr: gs.bufQKV.Addr, N: N, GridW: uint32(d.gridW),
		D: D, HeadDim: uint32(cfg.HeadDim), ThetaLog: d.thetaLog,
	}
	if err := rec.DispatchDirectArgs(gs.kRoPE, hsa.D3(64, 1, 1), hsa.D3(N, uint32(cfg.NumHeads), 1), unsafe.Pointer(&pcRoPE), uint64(unsafe.Sizeof(pcRoPE))); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	pcAttn := isa.ViTAttentionPushConst{
		QKVAddr: gs.bufQKV.Addr, OutAddr: gs.bufAttn.Addr,
		N: N, D: D, HeadDim: uint32(cfg.HeadDim), Scale: d.attnScale,
	}
	if err := rec.DispatchDirectArgs(gs.kAttn, hsa.D3(32, 1, 1), hsa.D3(N, uint32(cfg.NumHeads), 1), unsafe.Pointer(&pcAttn), uint64(unsafe.Sizeof(pcAttn))); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	if err := gs.dispatchGemm(isa.ViTBF16GemmPushConst{
		XAddr: gs.bufAttn.Addr, WAddr: blk.outW, BAddr: blk.outB, ResAddr: gs.bufHS.Addr, YAddr: gs.bufHS.Addr,
		M: N, N: D, K: D, Flags: 1 | 4,
	}); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	if err := gs.dispatchLN(gs.bufHS.Addr, gs.bufNorm.Addr, blk.ln2W, blk.ln2B, lnBase); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	if err := gs.dispatchGemm(isa.ViTBF16GemmPushConst{
		XAddr: gs.bufNorm.Addr, WAddr: blk.ffnUpW, BAddr: blk.ffnUpB, YAddr: gs.bufFFN.Addr,
		M: N, N: uint32(cfg.FFNDim), K: D, Flags: 1 | 2,
	}); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	if err := gs.dispatchGemm(isa.ViTBF16GemmPushConst{
		XAddr: gs.bufFFN.Addr, WAddr: blk.ffnDownW, BAddr: blk.ffnDownB, ResAddr: gs.bufHS.Addr, YAddr: gs.bufHS.Addr,
		M: N, N: D, K: uint32(cfg.FFNDim), Flags: 1 | 4,
	}); err != nil {
		return err
	}
	rec.BarrierCompute(false)
	return nil
}

// encodeImageGPU runs the entire 27-layer ViT + 2D Vision RoPE + 2x2 qwen3vl_merger on RDNA4 GPU in a single PM4_IB.
func (e *Encoder) encodeImageGPU(rgbCHW []float32, w, h int) ([][]float32, error) {
	cfg := &e.Cfg
	gs := e.gpu
	gs.wsMu.Lock()
	defer gs.wsMu.Unlock()

	p, sm := cfg.PatchSize, cfg.SpatialMergeSize
	gridW, gridH := w/p, h/p
	nPatches := gridW * gridH
	mergedW, mergedH := gridW/sm, gridH/sm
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
	dims := vitBlockDims{
		nPatches:  nPatches,
		gridW:     gridW,
		hiddenDim: D,
		thetaLog:  float32(-2.0 * math.Log(10000.0) / float64(cfg.HeadDim/2)),
		attnScale: float32(1.0 / math.Sqrt(float64(cfg.HeadDim))),
	}
	for l := range cfg.BlockCount {
		if err := gs.recordViTBlock(cfg, &gs.blocks[l], dims); err != nil {
			return nil, err
		}
	}
	lnBase := isa.ViTLayerNormPushConst{N: uint32(nPatches), D: uint32(D), Eps: float32(cfg.LayerNormEps)}
	if err := gs.dispatchLN(gs.bufHS.Addr, gs.bufNorm.Addr, gs.postLnW, gs.postLnB, lnBase); err != nil {
		return nil, err
	}
	rec.BarrierCompute(false)

	pcMerge := isa.ViTSpatialMergePushConst{
		SrcAddr: gs.bufNorm.Addr, DstAddr: gs.bufMergeIn.Addr,
		GridW: uint32(gridW), MergedW: uint32(mergedW), MergedN: uint32(mergedN),
		D: uint32(D), SM: uint32(sm),
	}
	if err := rec.DispatchDirectArgs(gs.kMerge, hsa.D3(256, 1, 1), hsa.D3(uint32(mergedN), 1, 1), unsafe.Pointer(&pcMerge), uint64(unsafe.Sizeof(pcMerge))); err != nil {
		return nil, err
	}
	rec.BarrierCompute(false)

	mergeDim := uint32(D * sm * sm)
	if err := gs.dispatchGemm(isa.ViTBF16GemmPushConst{
		XAddr: gs.bufMergeIn.Addr, WAddr: gs.mm0W, BAddr: gs.mm0B, YAddr: gs.bufMergeMd.Addr,
		M: uint32(mergedN), N: mergeDim, K: mergeDim, Flags: 1 | 2,
	}); err != nil {
		return nil, err
	}
	rec.BarrierCompute(false)
	if err := gs.dispatchGemm(isa.ViTBF16GemmPushConst{
		XAddr: gs.bufMergeMd.Addr, WAddr: gs.mm2W, BAddr: gs.mm2B, YAddr: gs.bufOut.Addr,
		M: uint32(mergedN), N: uint32(cfg.ProjDim), K: mergeDim, Flags: 1,
	}); err != nil {
		return nil, err
	}

	if _, err := rec.SubmitAndWait(gs.queue); err != nil {
		return nil, fmt.Errorf("vision GPU submit: %w", err)
	}

	outTokens := make([][]float32, mergedN)
	for i := range mergedN {
		tok := make([]float32, cfg.ProjDim)
		copy(tok, gs.hOut[i*cfg.ProjDim:(i+1)*cfg.ProjDim])
		outTokens[i] = tok
	}
	return outTokens, nil
}
