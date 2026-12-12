package vision

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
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

// Encoder holds the 27-layer ViT + qwen3vl_merger weights with Vulkan GPU compute pipelines & independent VkContext.
type Encoder struct {
	Cfg           Config
	LoadDurationS float64
	VRAMBytes     uint64

	mmFile   *gguf.File
	vkCtx    *vk.Context // owns its own VkContext so Vision can be loaded/unloaded completely independently!
	vramBufs []*vk.Buffer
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

// Load opens mmproj GGUF, uploads its ~866 MiB weights into GPU VRAM, and builds the 5 Vulkan ViT compute pipelines.
// Safe to run concurrently with Engine initialization; closes gate channel once VRAM is committed.
func Load(mmprojPath string) (*Encoder, error) {
	t0 := time.Now()
	gf, err := gguf.Open(mmprojPath, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		return nil, fmt.Errorf("vision open %s: %w", mmprojPath, err)
	}

	vkCtx, err := vk.NewContext()
	if err != nil {
		gf.Close()
		return nil, fmt.Errorf("vision vk init: %w", err)
	}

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

	enc := &Encoder{
		Cfg:    cfg,
		mmFile: gf,
		vkCtx:  vkCtx,
		blocks: make([]vitBlock, cfg.BlockCount),
	}

	// Upload the entire mmproj tensor data payload (~866 MiB) into a single ReBAR/DEVICE_LOCAL VRAM slab
	// so Vision's real VRAM footprint (~866 MiB) is immediately reserved before Engine sizes Tier 1 Expert Cache!
	payloadSize := uint64(gf.FileSize) - gf.DataOffset
	alignedSz := (payloadSize + 65535) &^ 65535
	vramBuf, err := vkCtx.CreateBuffer(alignedSz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		vramBuf, err = vkCtx.CreateBuffer(alignedSz, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			enc.Close()
			return nil, fmt.Errorf("vision alloc VRAM (%d B): %w", alignedSz, err)
		}
	}
	enc.vramBufs = append(enc.vramBufs, vramBuf)
	enc.VRAMBytes = alignedSz

	// Copy mmproj data directly into ReBAR VRAM (or via staging copy if non-ReBAR)
	if ptr, err := vkCtx.MapBuffer(vramBuf); err == nil {
		dst := unsafe.Slice((*byte)(ptr), payloadSize)
		const chunk = 16 << 20
		for off := uint64(0); off < payloadSize; off += chunk {
			end := off + chunk
			if end > payloadSize {
				end = payloadSize
			}
			if _, err := gf.ReadAt(dst[off:end], int64(gf.DataOffset+off)); err != nil {
				enc.Close()
				return nil, fmt.Errorf("vision copy to VRAM: %w", err)
			}
		}
	} else {
		// Non-ReBAR fallback: 16 MiB host staging buffer -> vkCmdCopyBuffer
		const chunk = 16 << 20
		stg, sErr := vkCtx.CreateBuffer(chunk, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if sErr != nil {
			enc.Close()
			return nil, fmt.Errorf("vision staging buf: %w", sErr)
		}
		defer vkCtx.DestroyBuffer(stg)
		sPtr, sErr := vkCtx.MapBuffer(stg)
		if sErr != nil {
			enc.Close()
			return nil, fmt.Errorf("vision staging map: %w", sErr)
		}
		sBuf := unsafe.Slice((*byte)(sPtr), chunk)
		cp, cErr := vkCtx.CreateCommandPool()
		if cErr != nil {
			enc.Close()
			return nil, fmt.Errorf("vision copy pool: %w", cErr)
		}
		defer vkCtx.DestroyCommandPool(cp)
		cb, cErr := vkCtx.AllocCommandBuffer(cp)
		if cErr != nil {
			enc.Close()
			return nil, fmt.Errorf("vision copy cb: %w", cErr)
		}
		for off := uint64(0); off < payloadSize; off += chunk {
			sz := payloadSize - off
			if sz > chunk {
				sz = chunk
			}
			if _, err := gf.ReadAt(sBuf[:sz], int64(gf.DataOffset+off)); err != nil {
				enc.Close()
				return nil, fmt.Errorf("vision read chunk: %w", err)
			}
			_ = vkCtx.BeginCmd(cb, vk.CmdUsageOneTime)
			vkCtx.CmdCopyBuffer(cb, stg, 0, vramBuf, off, sz)
			_ = vkCtx.EndCmd(cb)
			if err := vkCtx.SubmitAndWait(0, cb); err != nil {
				enc.Close()
				return nil, fmt.Errorf("vision copy submit: %w", err)
			}
		}
	}

	getRaw := func(name string) ([]byte, error) {
		ti := gf.TensorMap[name]
		if ti == nil {
			return nil, fmt.Errorf("missing vision tensor %s", name)
		}
		return gf.RawBytes(ti)
	}
	getF32 := func(name string) ([]float32, error) {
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

	pw0, err := getF32("v.patch_embd.weight")
	if err != nil {
		enc.Close()
		return nil, err
	}
	pw1, err := getF32("v.patch_embd.weight.1")
	if err != nil {
		enc.Close()
		return nil, err
	}
	enc.patchWSum = make([]float32, len(pw0))
	for i := range pw0 {
		enc.patchWSum[i] = pw0[i] + pw1[i]
	}
	if enc.patchB, err = getF32("v.patch_embd.bias"); err != nil {
		enc.Close()
		return nil, err
	}
	if enc.posEmb, err = getF32("v.position_embd.weight"); err != nil {
		enc.Close()
		return nil, err
	}
	if enc.postLnW, err = getF32("v.post_ln.weight"); err != nil {
		enc.Close()
		return nil, err
	}
	if enc.postLnB, err = getF32("v.post_ln.bias"); err != nil {
		enc.Close()
		return nil, err
	}
	if enc.mm0W, err = getRaw("mm.0.weight"); err != nil {
		enc.Close()
		return nil, err
	}
	if enc.mm0B, err = getF32("mm.0.bias"); err != nil {
		enc.Close()
		return nil, err
	}
	if enc.mm2W, err = getRaw("mm.2.weight"); err != nil {
		enc.Close()
		return nil, err
	}
	if enc.mm2B, err = getF32("mm.2.bias"); err != nil {
		enc.Close()
		return nil, err
	}

	for l := 0; l < cfg.BlockCount; l++ {
		p := fmt.Sprintf("v.blk.%d.", l)
		b := &enc.blocks[l]
		if b.ln1W, err = getF32(p + "ln1.weight"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.ln1B, err = getF32(p + "ln1.bias"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.ln2W, err = getF32(p + "ln2.weight"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.ln2B, err = getF32(p + "ln2.bias"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.qkvW, err = getRaw(p + "attn_qkv.weight"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.qkvB, err = getF32(p + "attn_qkv.bias"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.outW, err = getRaw(p + "attn_out.weight"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.outB, err = getF32(p + "attn_out.bias"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.ffnUpW, err = getRaw(p + "ffn_up.weight"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.ffnUpB, err = getF32(p + "ffn_up.bias"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.ffnDownW, err = getRaw(p + "ffn_down.weight"); err != nil {
			enc.Close()
			return nil, err
		}
		if b.ffnDownB, err = getF32(p + "ffn_down.bias"); err != nil {
			enc.Close()
			return nil, err
		}
	}

	if err := enc.initGPU(vramBuf); err != nil {
		enc.Close()
		return nil, fmt.Errorf("vision GPU init: %w", err)
	}

	enc.LoadDurationS = time.Since(t0).Seconds()
	return enc, nil
}

// Close releases 100% of Vision VRAM (weights + GPU pipelines + scratch workspace) and closes the GGUF file.
func (e *Encoder) Close() {
	if e == nil {
		return
	}
	if e.vkCtx != nil {
		_ = e.vkCtx.DeviceWaitIdle()
		if e.gpu != nil {
			e.gpu.destroy(e.vkCtx)
			e.gpu = nil
		}
		for _, b := range e.vramBufs {
			e.vkCtx.DestroyBuffer(b)
		}
		e.vramBufs = nil
		e.vkCtx.Close()
		e.vkCtx = nil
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

// computePatchEmbedInto computes patch projection (patchW0+patchW1 + bias) plus Qwen3-VL bilinear 2D position embedding
// into flat dst [nPatches * HiddenDim] using parallel CPU workers.
func (e *Encoder) computePatchEmbedInto(rgbCHW []float32, w, h int, dst []float32) {
	cfg := &e.Cfg
	p := cfg.PatchSize
	gridW := w / p
	gridH := h / p
	nPatches := gridW * gridH
	D := cfg.HiddenDim
	patchElems := 3 * p * p
	numGrid := cfg.ImageSize / p // 48

	workers := runtime.NumCPU()
	if workers > 12 {
		workers = 12
	}
	if workers > nPatches {
		workers = nPatches
	}
	if workers < 1 {
		workers = 1
	}

	var wg sync.WaitGroup
	chunk := (nPatches + workers - 1) / workers
	for wi := 0; wi < workers; wi++ {
		start := wi * chunk
		if start >= nPatches {
			break
		}
		end := start + chunk
		if end > nPatches {
			end = nPatches
		}
		wg.Add(1)
		go func(s, en int) {
			defer wg.Done()
			flat := make([]float32, patchElems)
			localVec := make([]float32, D)
			for pIdx := s; pIdx < en; pIdx++ {
				py := pIdx / gridW
				px := pIdx % gridW
				copy(localVec, e.patchB)

				fi := 0
				for ch := 0; ch < 3; ch++ {
					cOff := ch * h * w
					for dy := 0; dy < p; dy++ {
						rowOff := cOff + (py*p+dy)*w + px*p
						for dx := 0; dx < p; dx++ {
							flat[fi] = rgbCHW[rowOff+dx]
							fi++
						}
					}
				}
				for d := 0; d < D; d++ {
					wRow := e.patchWSum[d*patchElems : (d+1)*patchElems]
					var acc float32
					for k := 0; k < patchElems; k++ {
						acc += wRow[k] * flat[k]
					}
					localVec[d] += acc
				}

				// Qwen3-VL fast_pos_embed_interpolate: bilinear 2D interpolation over 48x48 grid
				var hIdx, wIdx float64
				if gridH > 1 {
					hIdx = float64(py) * float64(numGrid-1) / float64(gridH-1)
				}
				if gridW > 1 {
					wIdx = float64(px) * float64(numGrid-1) / float64(gridW-1)
				}
				h0 := int(math.Floor(hIdx))
				w0 := int(math.Floor(wIdx))
				h1 := h0 + 1
				if h1 >= numGrid {
					h1 = numGrid - 1
				}
				w1 := w0 + 1
				if w1 >= numGrid {
					w1 = numGrid - 1
				}
				dh := float32(hIdx - float64(h0))
				dw := float32(wIdx - float64(w0))
				w00 := (1 - dh) * (1 - dw)
				w01 := (1 - dh) * dw
				w10 := dh * (1 - dw)
				w11 := dh * dw

				p00 := e.posEmb[(h0*numGrid+w0)*D : (h0*numGrid+w0+1)*D]
				p01 := e.posEmb[(h0*numGrid+w1)*D : (h0*numGrid+w1+1)*D]
				p10 := e.posEmb[(h1*numGrid+w0)*D : (h1*numGrid+w0+1)*D]
				p11 := e.posEmb[(h1*numGrid+w1)*D : (h1*numGrid+w1+1)*D]
				for d := 0; d < D; d++ {
					localVec[d] += w00*p00[d] + w01*p01[d] + w10*p10[d] + w11*p11[d]
				}
				// Single write-only burst copy to ReBAR WC destination (0 uncached PCIe reads!).
				copy(dst[pIdx*D:(pIdx+1)*D], localVec)
			}
		}(start, end)
	}
	wg.Wait()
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
// using Vulkan GPU compute, and returns [numMergedTokens][2560] visual embeddings ready for <|image_pad|> injection.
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

// EncodeImageCPU is the exact pure-Go FP32/FP64 reference oracle for the 27-layer ViT + 2D Vision RoPE + 2x2 qwen3vl_merger.
func (e *Encoder) EncodeImageCPU(rgbCHW []float32, w, h int) ([][]float32, error) {
	cfg := &e.Cfg
	p := cfg.PatchSize
	sm := cfg.SpatialMergeSize
	if w <= 0 || h <= 0 || w%(p*sm) != 0 || h%(p*sm) != 0 {
		return nil, fmt.Errorf("image dims %dx%d must be positive multiples of %d", w, h, p*sm)
	}
	if len(rgbCHW) < 3*w*h {
		return nil, fmt.Errorf("rgbCHW len %d < %d", len(rgbCHW), 3*w*h)
	}

	gridW := w / p
	gridH := h / p
	nPatches := gridW * gridH
	D := cfg.HiddenDim

	// 1. Patch embedding + bilinear 2D pos emb
	flatHS := make([]float32, nPatches*D)
	e.computePatchEmbedInto(rgbCHW, w, h, flatHS)
	hs := make([][]float32, nPatches)
	for i := 0; i < nPatches; i++ {
		hs[i] = flatHS[i*D : (i+1)*D]
	}

	// Precompute 2D Vision RoPE inv_freq for head_dim/2 = 36 (18 Y + 18 X)
	half := cfg.HeadDim / 2 // 36
	qtr := half / 2         // 18
	invFreq := make([]float64, qtr)
	for k := 0; k < qtr; k++ {
		invFreq[k] = math.Pow(10000.0, -2.0*float64(k)/float64(half))
	}
	apply2DRoPE := func(vec []float32, py, px int) {
		for d := 0; d < half; d++ {
			var angle float64
			if d < qtr {
				angle = float64(py) * invFreq[d]
			} else {
				angle = float64(px) * invFreq[d-qtr]
			}
			c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
			x0, x1 := vec[d], vec[d+half]
			vec[d] = x0*c - x1*s
			vec[d+half] = x0*s + x1*c
		}
	}

	// 2. 27-layer ViT transformer blocks
	normBuf := make([]float32, D)
	qkvAll := make([][]float32, nPatches)
	for i := range qkvAll {
		qkvAll[i] = make([]float32, 3*D)
	}
	attnOut := make([]float32, D)
	projBuf := make([]float32, D)
	ffnMid := make([]float32, cfg.FFNDim)
	scale := 1.0 / math.Sqrt(float64(cfg.HeadDim))

	for l := 0; l < cfg.BlockCount; l++ {
		blk := &e.blocks[l]
		for i := 0; i < nPatches; i++ {
			layerNorm(normBuf, hs[i], blk.ln1W, blk.ln1B, cfg.LayerNormEps)
			quant.MatVecF32(gguf.TypeBF16, blk.qkvW, 3*D, D, normBuf, qkvAll[i])
			for j := range qkvAll[i] {
				qkvAll[i][j] += blk.qkvB[j]
			}
			py, px := i/gridW, i%gridW
			for hd := 0; hd < cfg.NumHeads; hd++ {
				hOff := hd * cfg.HeadDim
				apply2DRoPE(qkvAll[i][hOff:hOff+cfg.HeadDim], py, px)
				apply2DRoPE(qkvAll[i][D+hOff:D+hOff+cfg.HeadDim], py, px)
			}
		}
		// Multi-head self-attention across patches
		scores := make([]float64, nPatches)
		for i := 0; i < nPatches; i++ {
			for hd := 0; hd < cfg.NumHeads; hd++ {
				hOff := hd * cfg.HeadDim
				q := qkvAll[i][hOff : hOff+cfg.HeadDim]
				maxS := math.Inf(-1)
				for j := 0; j < nPatches; j++ {
					k := qkvAll[j][D+hOff : D+hOff+cfg.HeadDim]
					var dot float64
					for d := 0; d < cfg.HeadDim; d++ {
						dot += float64(q[d]) * float64(k[d])
					}
					sc := dot * scale
					scores[j] = sc
					if sc > maxS {
						maxS = sc
					}
				}
				var sumE float64
				for j := 0; j < nPatches; j++ {
					scores[j] = math.Exp(scores[j] - maxS)
					sumE += scores[j]
				}
				invS := 1.0 / sumE
				for d := 0; d < cfg.HeadDim; d++ {
					var acc float64
					for j := 0; j < nPatches; j++ {
						acc += (scores[j] * invS) * float64(qkvAll[j][2*D+hOff+d])
					}
					attnOut[hOff+d] = float32(acc)
				}
			}
			quant.MatVecF32(gguf.TypeBF16, blk.outW, D, D, attnOut, projBuf)
			for d := 0; d < D; d++ {
				hs[i][d] += projBuf[d] + blk.outB[d]
			}
			// FFN
			layerNorm(normBuf, hs[i], blk.ln2W, blk.ln2B, cfg.LayerNormEps)
			quant.MatVecF32(gguf.TypeBF16, blk.ffnUpW, cfg.FFNDim, D, normBuf, ffnMid)
			for j := range ffnMid {
				ffnMid[j] = gelu(ffnMid[j] + blk.ffnUpB[j])
			}
			quant.MatVecF32(gguf.TypeBF16, blk.ffnDownW, D, cfg.FFNDim, ffnMid, projBuf)
			for d := 0; d < D; d++ {
				hs[i][d] += projBuf[d] + blk.ffnDownB[d]
			}
		}
	}

	// 3. Post LayerNorm + 2x2 Spatial Merger (4608 -> 4608 GELU -> 2560)
	for i := 0; i < nPatches; i++ {
		layerNorm(hs[i], hs[i], e.postLnW, e.postLnB, cfg.LayerNormEps)
	}
	mergedW := gridW / sm
	mergedH := gridH / sm
	outTokens := make([][]float32, 0, mergedW*mergedH)
	mergedIn := make([]float32, D*sm*sm)
	mergedMid := make([]float32, D*sm*sm)
	for my := 0; my < mergedH; my++ {
		for mx := 0; mx < mergedW; mx++ {
			off := 0
			for dy := 0; dy < sm; dy++ {
				for dx := 0; dx < sm; dx++ {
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
	return outTokens, nil
}
