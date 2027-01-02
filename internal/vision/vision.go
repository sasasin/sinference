package vision

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
)

// Config holds Qwen3.8-Flash-Next Vision (27-layer ViT + qwen3vl_merger) hyperparameters.
type Config struct {
	BlockCount       int // 27
	HiddenDim        int // 1152
	FFNDim           int // 4304
	NumHeads         int // 16
	HeadDim          int // 72
	PatchSize        int // 16
	ImageSize        int // 768
	SpatialMergeSize int // 2
	ProjDim          int // 2560
	LayerNormEps     float64
	ImageMean        [3]float32
	ImageStd         [3]float32
}

type vitBlock struct {
	ln1W, ln1B []float32
	ln2W, ln2B []float32
	qkvW       []byte // BF16 [1152, 3456]
	qkvB       []float32
	outW       []byte // BF16 [1152, 1152]
	outB       []float32
	ffnUpW     []byte // BF16 [1152, 4304]
	ffnUpB     []float32
	ffnDownW   []byte // BF16 [4304, 1152]
	ffnDownB   []float32
}

// Encoder holds the 27-layer ViT + qwen3vl_merger weights with Raw HSA + RDNA4 ISA kernels & independent HSA Context.
type Encoder struct {
	Cfg           Config
	LoadDurationS float64
	VRAMBytes     uint64

	mmFile   *gguf.File
	hsaCtx   *hsa.Context // owns its own HSA Context so Vision can be loaded/unloaded completely independently
	vramBufs []*hsa.Buffer
	gpu      *gpuState

	patchWSum []float32 // [1152 * 3 * 16 * 16] = patchW0 + patchW1
	patchB    []float32 // [1152]
	posEmb    []float32 // [2304 * 1152]
	postLnW   []float32
	postLnB   []float32
	mm0W      []byte // BF16 [4608, 4608]
	mm0B      []float32
	mm2W      []byte // BF16 [4608, 2560]
	mm2B      []float32
	blocks    []vitBlock
}

// Load opens mmproj GGUF, uploads its ~866 MiB weights into GPU VRAM, and builds the 5 RDNA4 ViT compute kernels.
// Safe to run concurrently with Engine initialization; closes gate channel once VRAM is committed.
func Load(mmprojPath string) (*Encoder, error) {
	t0 := time.Now()
	gf, err := gguf.Open(mmprojPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		return nil, fmt.Errorf("vision open %s: %w", mmprojPath, err)
	}
	hsaCtx, err := hsa.NewContext()
	if err != nil {
		_ = gf.Close()
		return nil, fmt.Errorf("vision hsa init: %w", err)
	}
	cfg := parseVisionConfig(gf)
	enc := &Encoder{
		Cfg:    cfg,
		mmFile: gf,
		hsaCtx: hsaCtx,
		blocks: make([]vitBlock, cfg.BlockCount),
	}
	vramBuf, err := enc.uploadMMProjVRAM(gf)
	if err != nil {
		enc.Close()
		return nil, err
	}
	if err := enc.loadCoreWeights(gf); err != nil {
		enc.Close()
		return nil, err
	}
	if err := enc.loadBlockWeights(gf); err != nil {
		enc.Close()
		return nil, err
	}
	if err := enc.initGPU(vramBuf); err != nil {
		enc.Close()
		return nil, fmt.Errorf("vision GPU init: %w", err)
	}
	enc.LoadDurationS = time.Since(t0).Seconds()
	return enc, nil
}

func parseVisionConfig(gf *gguf.File) Config {
	u64 := func(k string, def uint64) int {
		if v, ok := gf.Uint64(k); ok {
			return int(v)
		}
		return int(def)
	}
	f64 := func(k string, def float64) float64 {
		if v, ok := gf.Float64(k); ok {
			return v
		}
		return def
	}
	cfg := Config{
		BlockCount:       u64("clip.vision.block_count", 27),
		HiddenDim:        u64("clip.vision.embedding_length", 1152),
		FFNDim:           u64("clip.vision.feed_forward_length", 4304),
		NumHeads:         u64("clip.vision.attention.head_count", 16),
		PatchSize:        u64("clip.vision.patch_size", 16),
		ImageSize:        u64("clip.vision.image_size", 768),
		SpatialMergeSize: u64("clip.vision.spatial_merge_size", 2),
		ProjDim:          u64("clip.vision.projection_dim", 2560),
		LayerNormEps:     f64("clip.vision.attention.layer_norm_epsilon", 1e-6),
		ImageMean:        [3]float32{0.5, 0.5, 0.5},
		ImageStd:         [3]float32{0.5, 0.5, 0.5},
	}
	cfg.HeadDim = cfg.HiddenDim / cfg.NumHeads
	if mv, ok := gf.Metadata["clip.vision.image_mean"].([]float32); ok && len(mv) >= 3 {
		copy(cfg.ImageMean[:], mv[:3])
	}
	if sv, ok := gf.Metadata["clip.vision.image_std"].([]float32); ok && len(sv) >= 3 {
		copy(cfg.ImageStd[:], sv[:3])
	}
	return cfg
}

// uploadMMProjVRAM uploads the entire mmproj tensor data payload (~866 MiB) into a single VRAM slab
// so Vision's real VRAM footprint (~866 MiB) is immediately reserved before Engine sizes Tier 1 Expert Cache.
func (e *Encoder) uploadMMProjVRAM(gf *gguf.File) (*hsa.Buffer, error) {
	payloadSize := uint64(gf.FileSize) - gf.DataOffset
	alignedSz := (payloadSize + 65535) &^ 65535
	vramBuf, err := e.hsaCtx.AllocVRAM(alignedSz)
	if err != nil {
		return nil, fmt.Errorf("vision alloc VRAM (%d B): %w", alignedSz, err)
	}
	e.vramBufs = append(e.vramBufs, vramBuf)
	e.VRAMBytes = alignedSz

	const chunk = 16 << 20
	if err := vramBuf.AllowCPUAccess(); err == nil {
		dst := unsafe.Slice((*byte)(vramBuf.Ptr), payloadSize)
		for off := uint64(0); off < payloadSize; off += chunk {
			end := min(off+chunk, payloadSize)
			if _, err := gf.ReadAt(dst[off:end], int64(gf.DataOffset+off)); err != nil {
				return nil, fmt.Errorf("vision copy to VRAM: %w", err)
			}
		}
		return vramBuf, nil
	}
	stg, sErr := e.hsaCtx.AllocHostFine(chunk)
	if sErr != nil {
		return nil, fmt.Errorf("vision staging buf: %w", sErr)
	}
	defer stg.Free()
	sBuf := stg.Bytes()
	for off := uint64(0); off < payloadSize; off += chunk {
		sz := min(payloadSize-off, chunk)
		if _, err := gf.ReadAt(sBuf[:sz], int64(gf.DataOffset+off)); err != nil {
			return nil, fmt.Errorf("vision read chunk: %w", err)
		}
		if err := e.hsaCtx.SDMACopySync(unsafe.Add(vramBuf.Ptr, off), true, stg.Ptr, false, sz, 0); err != nil {
			return nil, fmt.Errorf("vision SDMA copy: %w", err)
		}
	}
	return vramBuf, nil
}

func loadVisionRaw(gf *gguf.File, name string) ([]byte, error) {
	ti := gf.TensorMap[name]
	if ti == nil {
		return nil, fmt.Errorf("missing vision tensor %s", name)
	}
	return gf.RawBytes(ti)
}

func loadVisionF32(gf *gguf.File, name string) ([]float32, error) {
	ti := gf.TensorMap[name]
	if ti == nil {
		return nil, fmt.Errorf("missing vision tensor %s", name)
	}
	raw, err := gf.RawBytes(ti)
	if err != nil {
		return nil, err
	}
	out := make([]float32, ti.NumElements())
	if err := quant.DequantizeRow(ti.Type, raw, out); err != nil {
		return nil, err
	}
	return out, nil
}

type f32TensorSlot struct {
	dst  *[]float32
	name string
}

type rawTensorSlot struct {
	dst  *[]byte
	name string
}

func loadVisionSlots(gf *gguf.File, f32Slots []f32TensorSlot, rawSlots []rawTensorSlot) error {
	for _, s := range f32Slots {
		v, err := loadVisionF32(gf, s.name)
		if err != nil {
			return err
		}
		*s.dst = v
	}
	for _, s := range rawSlots {
		v, err := loadVisionRaw(gf, s.name)
		if err != nil {
			return err
		}
		*s.dst = v
	}
	return nil
}

func (e *Encoder) loadCoreWeights(gf *gguf.File) error {
	pw0, err := loadVisionF32(gf, "v.patch_embd.weight")
	if err != nil {
		return err
	}
	pw1, err := loadVisionF32(gf, "v.patch_embd.weight.1")
	if err != nil {
		return err
	}
	e.patchWSum = make([]float32, len(pw0))
	for i := range pw0 {
		e.patchWSum[i] = pw0[i] + pw1[i]
	}
	return loadVisionSlots(gf,
		[]f32TensorSlot{
			{&e.patchB, "v.patch_embd.bias"},
			{&e.posEmb, "v.position_embd.weight"},
			{&e.postLnW, "v.post_ln.weight"},
			{&e.postLnB, "v.post_ln.bias"},
			{&e.mm0B, "mm.0.bias"},
			{&e.mm2B, "mm.2.bias"},
		},
		[]rawTensorSlot{
			{&e.mm0W, "mm.0.weight"},
			{&e.mm2W, "mm.2.weight"},
		},
	)
}

func (e *Encoder) loadBlockWeights(gf *gguf.File) error {
	for l := range e.Cfg.BlockCount {
		p := fmt.Sprintf("v.blk.%d.", l)
		b := &e.blocks[l]
		err := loadVisionSlots(gf,
			[]f32TensorSlot{
				{&b.ln1W, p + "ln1.weight"},
				{&b.ln1B, p + "ln1.bias"},
				{&b.ln2W, p + "ln2.weight"},
				{&b.ln2B, p + "ln2.bias"},
				{&b.qkvB, p + "attn_qkv.bias"},
				{&b.outB, p + "attn_out.bias"},
				{&b.ffnUpB, p + "ffn_up.bias"},
				{&b.ffnDownB, p + "ffn_down.bias"},
			},
			[]rawTensorSlot{
				{&b.qkvW, p + "attn_qkv.weight"},
				{&b.outW, p + "attn_out.weight"},
				{&b.ffnUpW, p + "ffn_up.weight"},
				{&b.ffnDownW, p + "ffn_down.weight"},
			},
		)
		if err != nil {
			return err
		}
	}
	return nil
}

// Close releases 100% of Vision VRAM (weights + GPU executable + scratch workspace) and closes the GGUF file.
func (e *Encoder) LoadDurationSec() float64 {
	if e == nil {
		return 0
	}
	return e.LoadDurationS
}

func (e *Encoder) Close() {
	if e == nil {
		return
	}
	if e.hsaCtx != nil {
		if e.gpu != nil {
			e.gpu.destroy()
			e.gpu = nil
		}
		for _, b := range e.vramBufs {
			b.Free()
		}
		e.vramBufs = nil
		e.hsaCtx.Close()
		e.hsaCtx = nil
	}
	if e.mmFile != nil {
		_ = e.mmFile.Close()
		e.mmFile = nil
	}
}

func layerNorm(dst, src, w, b []float32, eps float64) {
	var mean float64
	for _, v := range src {
		mean += float64(v)
	}
	mean /= float64(len(src))
	var vsum float64
	for _, v := range src {
		d := float64(v) - mean
		vsum += d * d
	}
	inv := float32(1.0 / math.Sqrt(vsum/float64(len(src))+eps))
	m32 := float32(mean)
	for i, v := range src {
		dst[i] = (v-m32)*inv*w[i] + b[i]
	}
}

func gelu(x float32) float32 {
	xf := float64(x)
	return float32(0.5 * xf * (1.0 + math.Tanh(math.Sqrt(2.0/math.Pi)*(xf+0.044715*xf*xf*xf))))
}

type patchDims struct {
	w, h, p    int
	gridW      int
	gridH      int
	numGrid    int
	hiddenDim  int
	patchElems int
}

// computePatchEmbedInto computes patch projection (patchW0+patchW1 + bias) plus Qwen3-VL bilinear 2D position embedding
// into flat dst [nPatches * HiddenDim] using parallel CPU workers.
func (e *Encoder) computePatchEmbedInto(rgbCHW []float32, w, h int, dst []float32) {
	cfg := &e.Cfg
	d := patchDims{
		w: w, h: h, p: cfg.PatchSize,
		gridW:      w / cfg.PatchSize,
		gridH:      h / cfg.PatchSize,
		numGrid:    cfg.ImageSize / cfg.PatchSize, // 48
		hiddenDim:  cfg.HiddenDim,
		patchElems: 3 * cfg.PatchSize * cfg.PatchSize,
	}
	nPatches := d.gridW * d.gridH
	workers := max(min(min(runtime.NumCPU(), 12), nPatches), 1)
	chunk := (nPatches + workers - 1) / workers

	var wg sync.WaitGroup
	for wi := range workers {
		start := wi * chunk
		if start >= nPatches {
			break
		}
		end := min(start+chunk, nPatches)
		wg.Add(1)
		go func(s, en int) {
			defer wg.Done()
			flat := make([]float32, d.patchElems)
			localVec := make([]float32, d.hiddenDim)
			for pIdx := s; pIdx < en; pIdx++ {
				e.embedOnePatch(rgbCHW, d, pIdx, flat, localVec)
				// Single write-only burst copy to ReBAR WC destination (0 uncached PCIe reads!).
				copy(dst[pIdx*d.hiddenDim:(pIdx+1)*d.hiddenDim], localVec)
			}
		}(start, end)
	}
	wg.Wait()
}

func (e *Encoder) embedOnePatch(rgbCHW []float32, d patchDims, pIdx int, flat, localVec []float32) {
	py, px := pIdx/d.gridW, pIdx%d.gridW
	copy(localVec, e.patchB)
	fi := 0
	for ch := range 3 {
		cOff := ch * d.h * d.w
		for dy := range d.p {
			rowOff := cOff + (py*d.p+dy)*d.w + px*d.p
			for dx := range d.p {
				flat[fi] = rgbCHW[rowOff+dx]
				fi++
			}
		}
	}
	for dim := range d.hiddenDim {
		wRow := e.patchWSum[dim*d.patchElems : (dim+1)*d.patchElems]
		var acc float32
		for k := range d.patchElems {
			acc += wRow[k] * flat[k]
		}
		localVec[dim] += acc
	}
	e.addPosEmbedBilinear(localVec, py, px, d)
}

// Qwen3-VL fast_pos_embed_interpolate: bilinear 2D interpolation over 48x48 grid.
func (e *Encoder) addPosEmbedBilinear(localVec []float32, py, px int, d patchDims) {
	var hIdx, wIdx float64
	if d.gridH > 1 {
		hIdx = float64(py) * float64(d.numGrid-1) / float64(d.gridH-1)
	}
	if d.gridW > 1 {
		wIdx = float64(px) * float64(d.numGrid-1) / float64(d.gridW-1)
	}
	h0, w0 := int(math.Floor(hIdx)), int(math.Floor(wIdx))
	h1 := min(h0+1, d.numGrid-1)
	w1 := min(w0+1, d.numGrid-1)
	dh := float32(hIdx - float64(h0))
	dw := float32(wIdx - float64(w0))
	w00, w01 := (1-dh)*(1-dw), (1-dh)*dw
	w10, w11 := dh*(1-dw), dh*dw
	D := d.hiddenDim
	p00 := e.posEmb[(h0*d.numGrid+w0)*D : (h0*d.numGrid+w0+1)*D]
	p01 := e.posEmb[(h0*d.numGrid+w1)*D : (h0*d.numGrid+w1+1)*D]
	p10 := e.posEmb[(h1*d.numGrid+w0)*D : (h1*d.numGrid+w0+1)*D]
	p11 := e.posEmb[(h1*d.numGrid+w1)*D : (h1*d.numGrid+w1+1)*D]
	for dim := range D {
		localVec[dim] += w00*p00[dim] + w01*p01[dim] + w10*p10[dim] + w11*p11[dim]
	}
}

// EncodeImageBytes decodes PNG/JPEG image bytes, resizes to multiples of 32, and encodes to [mergedH*mergedW][2560] visual tokens on GPU.
func (e *Encoder) EncodeImageBytes(data []byte) ([][]float32, int, int, error) {
	align := e.Cfg.PatchSize * e.Cfg.SpatialMergeSize
	maxPixels := e.Cfg.ImageSize * e.Cfg.ImageSize
	rgb, w, h, mergedW, mergedH, err := DecodeImageBytes(data, align, align*align, maxPixels, e.Cfg.ImageMean, e.Cfg.ImageStd)
	if err != nil {
		return nil, 0, 0, err
	}
	embeds, err := e.EncodeImage(rgb, w, h)
	if err != nil {
		return nil, 0, 0, err
	}
	return embeds, mergedW, mergedH, nil
}

// EncodeImage runs the 27-layer ViT + 2D Vision RoPE + 2x2 qwen3vl_merger on an RGB image (CHW float32 normalized to [-1,1], w & h multiples of 32)
// using GPU compute (Raw HSA / RDNA4), and returns [numMergedTokens][2560] visual embeddings ready for <|image_pad|> injection.
func (e *Encoder) EncodeImage(rgbCHW []float32, w, h int) ([][]float32, error) {
	cfg := &e.Cfg
	p := cfg.PatchSize
	sm := cfg.SpatialMergeSize
	if w <= 0 || h <= 0 || w%(p*sm) != 0 || h%(p*sm) != 0 {
		return nil, fmt.Errorf("image dims %dx%d must be positive multiples of %d", w, h, p*sm)
	}
	if len(rgbCHW) < 3*w*h {
		return nil, fmt.Errorf("rgbCHW len %d < %d", len(rgbCHW), 3*w*h)
	}
	if e.gpu != nil {
		return e.encodeImageGPU(rgbCHW, w, h)
	}
	return e.EncodeImageCPU(rgbCHW, w, h)
}

type vitCPUWork struct {
	normBuf []float32
	qkvAll  [][]float32
	attnOut []float32
	projBuf []float32
	ffnMid  []float32
	scores  []float64
	scale   float64
	gridW   int
	rope    func(vec []float32, py, px int)
}

func make2DRoPEFunc(headDim int) func(vec []float32, py, px int) {
	half := headDim / 2 // 36
	qtr := half / 2     // 18
	invFreq := make([]float64, qtr)
	for k := range qtr {
		invFreq[k] = math.Pow(10000.0, -2.0*float64(k)/float64(half))
	}
	return func(vec []float32, py, px int) {
		for d := range half {
			angle := float64(py) * invFreq[d]
			if d >= qtr {
				angle = float64(px) * invFreq[d-qtr]
			}
			c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
			x0, x1 := vec[d], vec[d+half]
			vec[d] = x0*c - x1*s
			vec[d+half] = x0*s + x1*c
		}
	}
}

// EncodeImageCPU is the exact pure-Go FP32/FP64 reference oracle for the 27-layer ViT + 2D Vision RoPE + 2x2 qwen3vl_merger.
func (e *Encoder) EncodeImageCPU(rgbCHW []float32, w, h int) ([][]float32, error) {
	cfg := &e.Cfg
	p, sm := cfg.PatchSize, cfg.SpatialMergeSize
	if w <= 0 || h <= 0 || w%(p*sm) != 0 || h%(p*sm) != 0 {
		return nil, fmt.Errorf("image dims %dx%d must be positive multiples of %d", w, h, p*sm)
	}
	if len(rgbCHW) < 3*w*h {
		return nil, fmt.Errorf("rgbCHW len %d < %d", len(rgbCHW), 3*w*h)
	}
	gridW, gridH := w/p, h/p
	nPatches, D := gridW*gridH, cfg.HiddenDim

	// 1. Patch embedding + bilinear 2D pos emb
	flatHS := make([]float32, nPatches*D)
	e.computePatchEmbedInto(rgbCHW, w, h, flatHS)
	hs := make([][]float32, nPatches)
	for i := range nPatches {
		hs[i] = flatHS[i*D : (i+1)*D]
	}

	// 2. 27-layer ViT transformer blocks
	qkvAll := make([][]float32, nPatches)
	for i := range qkvAll {
		qkvAll[i] = make([]float32, 3*D)
	}
	ws := &vitCPUWork{
		normBuf: make([]float32, D),
		qkvAll:  qkvAll,
		attnOut: make([]float32, D),
		projBuf: make([]float32, D),
		ffnMid:  make([]float32, cfg.FFNDim),
		scores:  make([]float64, nPatches),
		scale:   1.0 / math.Sqrt(float64(cfg.HeadDim)),
		gridW:   gridW,
		rope:    make2DRoPEFunc(cfg.HeadDim),
	}
	for l := range cfg.BlockCount {
		e.runViTBlockCPU(&e.blocks[l], hs, ws)
	}

	// 3. Post LayerNorm + 2x2 Spatial Merger (4608 -> 4608 GELU -> 2560)
	for i := range nPatches {
		layerNorm(hs[i], hs[i], e.postLnW, e.postLnB, cfg.LayerNormEps)
	}
	return e.mergePatchesCPU(hs, gridW, gridH), nil
}

func (e *Encoder) runViTBlockCPU(blk *vitBlock, hs [][]float32, ws *vitCPUWork) {
	cfg := &e.Cfg
	D := cfg.HiddenDim
	for i := range hs {
		layerNorm(ws.normBuf, hs[i], blk.ln1W, blk.ln1B, cfg.LayerNormEps)
		quant.MatVecF32(gguf.TypeBF16, blk.qkvW, 3*D, D, ws.normBuf, ws.qkvAll[i])
		for j := range ws.qkvAll[i] {
			ws.qkvAll[i][j] += blk.qkvB[j]
		}
		py, px := i/ws.gridW, i%ws.gridW
		for hd := range cfg.NumHeads {
			hOff := hd * cfg.HeadDim
			ws.rope(ws.qkvAll[i][hOff:hOff+cfg.HeadDim], py, px)
			ws.rope(ws.qkvAll[i][D+hOff:D+hOff+cfg.HeadDim], py, px)
		}
	}
	for i := range hs {
		e.attentionPatchCPU(ws, i)
		quant.MatVecF32(gguf.TypeBF16, blk.outW, D, D, ws.attnOut, ws.projBuf)
		for d := range D {
			hs[i][d] += ws.projBuf[d] + blk.outB[d]
		}
		layerNorm(ws.normBuf, hs[i], blk.ln2W, blk.ln2B, cfg.LayerNormEps)
		quant.MatVecF32(gguf.TypeBF16, blk.ffnUpW, cfg.FFNDim, D, ws.normBuf, ws.ffnMid)
		for j := range ws.ffnMid {
			ws.ffnMid[j] = gelu(ws.ffnMid[j] + blk.ffnUpB[j])
		}
		quant.MatVecF32(gguf.TypeBF16, blk.ffnDownW, D, cfg.FFNDim, ws.ffnMid, ws.projBuf)
		for d := range D {
			hs[i][d] += ws.projBuf[d] + blk.ffnDownB[d]
		}
	}
}

func (e *Encoder) attentionPatchCPU(ws *vitCPUWork, i int) {
	cfg := &e.Cfg
	D := cfg.HiddenDim
	nPatches := len(ws.qkvAll)
	for hd := range cfg.NumHeads {
		hOff := hd * cfg.HeadDim
		q := ws.qkvAll[i][hOff : hOff+cfg.HeadDim]
		maxS := math.Inf(-1)
		for j := range nPatches {
			k := ws.qkvAll[j][D+hOff : D+hOff+cfg.HeadDim]
			var dot float64
			for d := range cfg.HeadDim {
				dot += float64(q[d]) * float64(k[d])
			}
			sc := dot * ws.scale
			ws.scores[j] = sc
			maxS = max(maxS, sc)
		}
		var sumE float64
		for j := range nPatches {
			ws.scores[j] = math.Exp(ws.scores[j] - maxS)
			sumE += ws.scores[j]
		}
		invS := 1.0 / sumE
		for d := range cfg.HeadDim {
			var acc float64
			for j := range nPatches {
				acc += (ws.scores[j] * invS) * float64(ws.qkvAll[j][2*D+hOff+d])
			}
			ws.attnOut[hOff+d] = float32(acc)
		}
	}
}

func (e *Encoder) mergePatchesCPU(hs [][]float32, gridW, gridH int) [][]float32 {
	cfg := &e.Cfg
	D, sm := cfg.HiddenDim, cfg.SpatialMergeSize
	mergedW, mergedH := gridW/sm, gridH/sm
	outTokens := make([][]float32, 0, mergedW*mergedH)
	mergedIn := make([]float32, D*sm*sm)
	mergedMid := make([]float32, D*sm*sm)
	for my := range mergedH {
		for mx := range mergedW {
			off := 0
			for dy := range sm {
				for dx := range sm {
					pIdx := (my*sm+dy)*gridW + (mx*sm + dx)
					copy(mergedIn[off:off+D], hs[pIdx])
					off += D
				}
			}
			quant.MatVecF32(gguf.TypeBF16, e.mm0W, len(mergedMid), len(mergedIn), mergedIn, mergedMid)
			for j := range mergedMid {
				mergedMid[j] = gelu(mergedMid[j] + e.mm0B[j])
			}
			tokEmb := make([]float32, cfg.ProjDim)
			quant.MatVecF32(gguf.TypeBF16, e.mm2W, cfg.ProjDim, len(mergedMid), mergedMid, tokEmb)
			for j := range tokEmb {
				tokEmb[j] += e.mm2B[j]
			}
			outTokens = append(outTokens, tokEmb)
		}
	}
	return outTokens
}
