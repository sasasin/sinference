package engine

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

// KVQuantMode selects KV cache storage quantization (Spec §3.3).
type KVQuantMode uint32

const (
	KVQuantINT8 KVQuantMode = 0 // Default: per-head/per-cell INT8 K & V (4,160 B/page)
	KVQuantK8V4 KVQuantMode = 1 // K=INT8, V=Hadamard-rotated Q4_0 (3,232 B/page, -22.3%)
	KVQuantQ4_0 KVQuantMode = 2 // K & V=Hadamard-rotated Q4_0 (2,304 B/page, -44.6%)
)

func ParseKVQuantMode(s string) (KVQuantMode, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "int8", "k8v8":
		return KVQuantINT8, nil
	case "k8v4":
		return KVQuantK8V4, nil
	case "q4_0", "q4":
		return KVQuantQ4_0, nil
	default:
		return KVQuantINT8, fmt.Errorf("unsupported kv-quant mode %q (want int8, k8v4, or q4_0)", s)
	}
}

func (m KVQuantMode) String() string {
	switch m {
	case KVQuantK8V4:
		return "k8v4"
	case KVQuantQ4_0:
		return "q4_0"
	default:
		return "int8"
	}
}

// KVFlags returns the shader KVFlags bitmask:
// bit 0 = 1 (paged [vPage][kv_head][4][...] layout), bits 1..2 = quant mode (0=INT8, 1=K8V4, 2=Q4_0).
func (m KVQuantMode) KVFlags() uint32 {
	return 1 | (uint32(m) << 1)
}

type kvPageLayout struct {
	kBytes   uint64 // per 4-cell page (2 kv_heads)
	vBytes   uint64
	kScBytes uint64
	vScBytes uint64
}

func (m KVQuantMode) pageLayout() kvPageLayout {
	switch m {
	case KVQuantK8V4:
		// K: 2*4*256=2048 B + 2*4*4=32 B; V: 2*4*128=1024 B + 2*4*16=128 B -> 3,232 B/page (-22.3%)
		return kvPageLayout{kBytes: 2048, vBytes: 1024, kScBytes: 32, vScBytes: 128}
	case KVQuantQ4_0:
		// K & V: 2*4*128=1024 B + 2*4*16=128 B -> 2,304 B/page (-44.6%)
		return kvPageLayout{kBytes: 1024, vBytes: 1024, kScBytes: 128, vScBytes: 128}
	default:
		// INT8: K & V: 2*4*256=2048 B + 2*4*4=32 B -> 4,160 B/page
		return kvPageLayout{kBytes: 2048, vBytes: 2048, kScBytes: 32, vScBytes: 32}
	}
}

// ComputeYaRNInvFreq computes YaRN RoPE inverse frequencies and mscale (Spec §2.1 / §2.4(D)).
// When maxCtx <= origCtx (262144), returns unscaled inv_freq and mscale = 1.0 (0-ULP identical to standard RoPE).
// At maxCtx = 1048576 (1M), applies factor = 4.0 interpolation ramp and mscale = 0.1*ln(4)+1 ≈ 1.1386294.
func ComputeYaRNInvFreq(ropeDim int, freqBase float64, origCtx, maxCtx int) ([32]float32, float32) {
	var out [32]float32
	half := ropeDim / 2
	if half > 32 {
		half = 32
	}
	if maxCtx <= origCtx || origCtx <= 0 {
		for i := 0; i < half; i++ {
			out[i] = float32(1.0 / math.Pow(freqBase, float64(2*i)/float64(ropeDim)))
		}
		return out, 1.0
	}
	factor := float64(maxCtx) / float64(origCtx)
	const betaFast = 32.0
	const betaSlow = 1.0
	findCorrDim := func(nRot float64) float64 {
		return float64(ropeDim) * math.Log(float64(origCtx)/(nRot*2.0*math.Pi)) / (2.0 * math.Log(freqBase))
	}
	low := math.Max(math.Floor(findCorrDim(betaFast)), 0.0)
	high := math.Min(math.Ceil(findCorrDim(betaSlow)), float64(half-1))
	if high <= low {
		high = low + 0.001
	}
	for i := 0; i < half; i++ {
		base := 1.0 / math.Pow(freqBase, float64(2*i)/float64(ropeDim))
		interp := base / factor
		ramp := (float64(i) - low) / (high - low)
		if ramp < 0 {
			ramp = 0
		} else if ramp > 1 {
			ramp = 1
		}
		// ramp=0 -> high-freq (keep base); ramp=1 -> low-freq (fully interpolated)
		out[i] = float32((1.0-ramp)*base + ramp*interp)
	}
	mscale := float32(0.1*math.Log(factor) + 1.0)
	return out, mscale
}

// applyPartialRoPEYaRNCPU applies partial NeoX RoPE(64) with precomputed YaRN invFreq and mscale.
func applyPartialRoPEYaRNCPU(x []float32, pos int, ropeDim int, invFreq []float32, mscale float32) {
	u := uint32(pos)
	applyPartialMRoPEYaRNCPU(x, [3]uint32{u, u, u}, ropeDim, invFreq, mscale)
}

// applyPartialMRoPEYaRNCPU applies partial NeoX 3D Interleaved M-RoPE [11, 11, 10, 0] with YaRN invFreq and mscale.
func applyPartialMRoPEYaRNCPU(x []float32, pos3 [3]uint32, ropeDim int, invFreq []float32, mscale float32) {
	half := ropeDim / 2
	ms := float64(mscale)
	for i := 0; i < half; i++ {
		p := float64(pos3[i%3])
		angle := p * float64(invFreq[i])
		c := math.Cos(angle) * ms
		s := math.Sin(angle) * ms
		x0 := float64(x[i])
		x1 := float64(x[i+half])
		x[i] = float32(x0*c - x1*s)
		x[i+half] = float32(x0*s + x1*c)
	}
}

// ropePos3D resolves the 3D Interleaved M-RoPE position (posT, posH, posW) for logical token index logicalPos.
func (st *SessionState) ropePos3D(logicalPos int) [3]uint32 {
	if logicalPos >= 0 && (logicalPos+1)*3 <= len(st.activePos3D) {
		return [3]uint32{st.activePos3D[logicalPos*3], st.activePos3D[logicalPos*3+1], st.activePos3D[logicalPos*3+2]}
	}
	p := int64(logicalPos) + int64(st.MRoPEDelta)
	if p < 0 {
		p = 0
	}
	u := uint32(p)
	return [3]uint32{u, u, u}
}

// kvLayerStore manages a single QSA layer's two-tier KV cache:
//   - Tier 1 (VRAM): resPages (default 8192 = 32K cells) managed by O(1) Clock-LRU with generation pinning.
//   - Tier 2 (SysRAM GTT): lazily-grown GPU-addressable HOST_CACHED GTT backing store (up to maxPages = 1M cells).
//     Allows zero-copy GPU Write-Through (KVPageGather directly to SysRAM), zero-copy GPU Scatter (KVPageScatter
//     directly from SysRAM), and seamless zero-thrashing 1-CB Prefill fallback via R9700's 64 MiB Infinity Cache!
type kvLayerStore struct {
	maxPages int
	resPages int
	layout   kvPageLayout

	// Lazily-grown Vulkan HOST_CACHED GTT backing store (0 bytes at startup; grows in powers of 2 as context grows)
	sysCapPages  int
	sysKBuf      *vk.Buffer
	sysVBuf      *vk.Buffer
	sysKScBuf    *vk.Buffer
	sysVScBuf    *vk.Buffer
	hSysK        []byte
	hSysV        []byte
	hSysKSc      []byte
	hSysVSc      []byte
	touchedPages int

	// GPU-visible logicalPage -> VRAM vPage slot table (-1 = evicted to SysRAM GTT).
	// pageToSlot is an L1/L2-cached CPU shadow so CPU lookups never perform uncached PCIe WC reads!
	pageToSlotBuf *vk.Buffer
	hPageToSlot   []int32
	pageToSlot    []int32

	// Resident VRAM slot metadata (length = resPages)
	slotToPage []int32
	slotPinGen []uint32
	slotRef    []uint8
	pinGen     uint32
	clockHand  int
}

func newKVLayerStore(vkCtx *vk.Context, maxPages, resPages int, mode KVQuantMode) (*kvLayerStore, error) {
	lay := mode.pageLayout()
	ks := &kvLayerStore{
		maxPages:   maxPages,
		resPages:   resPages,
		layout:     lay,
		slotToPage: make([]int32, resPages),
		slotPinGen: make([]uint32, resPages),
		slotRef:    make([]uint8, resPages),
		pageToSlot: make([]int32, maxPages),
		pinGen:     1,
	}
	var err error
	p2sBytes := align64(uint64(maxPages) * 4)
	// Prefer ReBAR DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT so GPU reads page table from L2/GDDR6 at 0 PCIe latency!
	ks.pageToSlotBuf, err = vkCtx.CreateBuffer(p2sBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		ks.pageToSlotBuf, err = vkCtx.CreateBuffer(p2sBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			ks.Close(vkCtx)
			return nil, err
		}
	}
	ptr, err := vkCtx.MapBuffer(ks.pageToSlotBuf)
	if err != nil {
		ks.Close(vkCtx)
		return nil, err
	}
	ks.hPageToSlot = unsafe.Slice((*int32)(ptr), maxPages)
	ks.Reset(vkCtx)
	return ks, nil
}

func (ks *kvLayerStore) freeSysBufs(vkCtx *vk.Context) {
	if vkCtx != nil {
		for _, b := range []*vk.Buffer{ks.sysKBuf, ks.sysVBuf, ks.sysKScBuf, ks.sysVScBuf} {
			if b != nil {
				vkCtx.DestroyBuffer(b)
			}
		}
	}
	ks.sysKBuf, ks.sysVBuf, ks.sysKScBuf, ks.sysVScBuf = nil, nil, nil, nil
	ks.hSysK, ks.hSysV, ks.hSysKSc, ks.hSysVSc = nil, nil, nil, nil
	ks.sysCapPages = 0
}

func (ks *kvLayerStore) Close(vkCtx *vk.Context) {
	if ks == nil {
		return
	}
	if ks.pageToSlotBuf != nil && vkCtx != nil {
		vkCtx.DestroyBuffer(ks.pageToSlotBuf)
		ks.pageToSlotBuf = nil
	}
	ks.freeSysBufs(vkCtx)
}

// EstimateSysGrowBytes returns the peak transient SysRAM bytes required if EnsureSysPages(needPages)
// needs to allocate a larger GTT backing buffer (0 if already large enough).
func (ks *kvLayerStore) EstimateSysGrowBytes(needPages int) uint64 {
	if needPages <= ks.sysCapPages && ks.sysKBuf != nil {
		return 0
	}
	capP := ks.resPages
	if capP < 4096 {
		capP = 4096
	}
	if ks.sysCapPages > capP {
		capP = ks.sysCapPages
	}
	for capP < needPages {
		capP *= 2
	}
	if capP > ks.maxPages {
		capP = ks.maxPages
	}
	lay := ks.layout
	return uint64(capP) * (lay.kBytes + lay.vBytes + lay.kScBytes + lay.vScBytes)
}

// EnsureSysPages ensures the GPU-addressable SysRAM GTT backing store holds at least needPages logical pages.
func (ks *kvLayerStore) EnsureSysPages(vkCtx *vk.Context, needPages int) error {
	if needPages <= ks.sysCapPages && ks.sysKBuf != nil {
		return nil
	}
	if needPages > ks.maxPages {
		return fmt.Errorf("KV context overflow: need %d pages > maxPages %d", needPages, ks.maxPages)
	}
	capP := ks.resPages
	if capP < 4096 {
		capP = 4096
	}
	if ks.sysCapPages > capP {
		capP = ks.sysCapPages
	}
	for capP < needPages {
		capP *= 2
	}
	if capP > ks.maxPages {
		capP = ks.maxPages
	}
	lay := ks.layout
	mkGTT := func(sz uint64) (*vk.Buffer, []byte, error) {
		b, err := vkCtx.CreateBuffer(align64(sz), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return nil, nil, err
		}
		p, err := vkCtx.MapBuffer(b)
		if err != nil {
			vkCtx.DestroyBuffer(b)
			return nil, nil, err
		}
		return b, unsafe.Slice((*byte)(p), sz), nil
	}
	nK, hK, err := mkGTT(uint64(capP) * lay.kBytes)
	if err != nil {
		return err
	}
	nV, hV, err := mkGTT(uint64(capP) * lay.vBytes)
	if err != nil {
		vkCtx.DestroyBuffer(nK)
		return err
	}
	nKSc, hKSc, err := mkGTT(uint64(capP) * lay.kScBytes)
	if err != nil {
		vkCtx.DestroyBuffer(nK)
		vkCtx.DestroyBuffer(nV)
		return err
	}
	nVSc, hVSc, err := mkGTT(uint64(capP) * lay.vScBytes)
	if err != nil {
		vkCtx.DestroyBuffer(nK)
		vkCtx.DestroyBuffer(nV)
		vkCtx.DestroyBuffer(nKSc)
		return err
	}
	// Preserve previously written pages on growth (parallel DDR4 copy -> ~5-15 ms, only on rare 2x growth)
	if ks.touchedPages > 0 && ks.sysKBuf != nil {
		tp := ks.touchedPages
		if tp > ks.sysCapPages {
			tp = ks.sysCapPages
		}
		parallelCopy := func(dst, src []byte) {
			n := len(src)
			if n < 256*1024 {
				copy(dst[:n], src)
				return
			}
			const nW = 8
			blk := (n + nW - 1) / nW
			var wg sync.WaitGroup
			for w := 0; w < nW; w++ {
				lo := w * blk
				if lo >= n {
					break
				}
				hi := lo + blk
				if hi > n {
					hi = n
				}
				wg.Add(1)
				go func(lo, hi int) {
					defer wg.Done()
					copy(dst[lo:hi], src[lo:hi])
				}(lo, hi)
			}
			wg.Wait()
		}
		parallelCopy(hK, ks.hSysK[:uint64(tp)*lay.kBytes])
		parallelCopy(hV, ks.hSysV[:uint64(tp)*lay.vBytes])
		copy(hKSc[:uint64(tp)*lay.kScBytes], ks.hSysKSc[:uint64(tp)*lay.kScBytes])
		copy(hVSc[:uint64(tp)*lay.vScBytes], ks.hSysVSc[:uint64(tp)*lay.vScBytes])
	}
	ks.freeSysBufs(vkCtx)
	ks.sysKBuf, ks.hSysK = nK, hK
	ks.sysVBuf, ks.hSysV = nV, hV
	ks.sysKScBuf, ks.hSysKSc = nKSc, hKSc
	ks.sysVScBuf, ks.hSysVSc = nVSc, hVSc
	ks.sysCapPages = capP
	return nil
}

func (ks *kvLayerStore) Reset(vkCtx *vk.Context) {
	if ks == nil {
		return
	}
	// Return oversized SysRAM GTT backing buffers from long 128K-1M sessions back to the OS immediately!
	if ks.sysCapPages > ks.resPages*2 {
		ks.freeSysBufs(vkCtx)
	}
	ks.touchedPages = 0
	for i := range ks.pageToSlot {
		ks.pageToSlot[i] = -1
		ks.hPageToSlot[i] = -1
	}
	for i := range ks.slotToPage {
		ks.slotToPage[i] = -1
		ks.slotPinGen[i] = 0
		ks.slotRef[i] = 0
	}
	ks.pinGen = 1
	ks.clockHand = 0
}

// RollbackToPos rolls back logical KV cache state to token position pos (0..Pos-1 preserved in SysRAM GTT!).
// Invalidates VRAM mappings for pages >= pos/4 so any partial tail page at pos/4 is cleanly reloaded from SysRAM GTT on next write.
func (ks *kvLayerStore) RollbackToPos(pos int) {
	if ks == nil {
		return
	}
	newTouched := (pos + 3) / 4
	if newTouched < ks.touchedPages {
		ks.touchedPages = newTouched
	}
	invFrom := pos / 4
	for s := 0; s < ks.resPages; s++ {
		lp := ks.slotToPage[s]
		if lp >= int32(invFrom) {
			ks.pageToSlot[lp] = -1
			ks.hPageToSlot[lp] = -1
			ks.slotToPage[s] = -1
			ks.slotPinGen[s] = 0
			ks.slotRef[s] = 0
		}
	}
}

// BeginPinGroup starts a new O(1) pin generation (unpinning all previously pinned slots).
func (ks *kvLayerStore) BeginPinGroup() {
	ks.pinGen++
	if ks.pinGen == 0 {
		for i := range ks.slotPinGen {
			ks.slotPinGen[i] = 0
		}
		ks.pinGen = 1
	}
}

// PinOrAlloc maps logPage to a VRAM slot and pins it in the current pin group.
// Returns (vSlot, wasMiss). When wasMiss==true, caller must populate VRAM slot vSlot (either by writing new K/V or staging from SysRAM).
func (ks *kvLayerStore) PinOrAlloc(logPage int32) (int32, bool) {
	if s := ks.pageToSlot[logPage]; s >= 0 {
		ks.slotPinGen[s] = ks.pinGen
		ks.slotRef[s] = 1
		return s, false
	}
	// Fast direct placement when VRAM slot logPage itself is free (gives 1:1 identity mapping for 0..residentCells-1!)
	if int(logPage) < ks.resPages && ks.slotToPage[logPage] < 0 {
		s := int(logPage)
		ks.slotToPage[s] = logPage
		ks.pageToSlot[logPage] = int32(s)
		ks.hPageToSlot[logPage] = int32(s)
		ks.slotPinGen[s] = ks.pinGen
		ks.slotRef[s] = 1
		return int32(s), true
	}
	// Clock-LRU victim scan (amortized O(1), strictly skipping pinned slots)
	n := ks.resPages
	for pass := 0; pass < 2*n+1; pass++ {
		s := ks.clockHand
		ks.clockHand++
		if ks.clockHand >= n {
			ks.clockHand = 0
		}
		if ks.slotToPage[s] < 0 {
			ks.slotToPage[s] = logPage
			ks.pageToSlot[logPage] = int32(s)
			ks.hPageToSlot[logPage] = int32(s)
			ks.slotPinGen[s] = ks.pinGen
			ks.slotRef[s] = 1
			return int32(s), true
		}
		if ks.slotPinGen[s] == ks.pinGen {
			continue
		}
		if ks.slotRef[s] != 0 {
			ks.slotRef[s] = 0
			continue
		}
		oldPage := ks.slotToPage[s]
		if oldPage >= 0 && int(oldPage) < ks.maxPages {
			ks.pageToSlot[oldPage] = -1
			ks.hPageToSlot[oldPage] = -1
		}
		ks.slotToPage[s] = logPage
		ks.pageToSlot[logPage] = int32(s)
		ks.hPageToSlot[logPage] = int32(s)
		ks.slotPinGen[s] = ks.pinGen
		ks.slotRef[s] = 1
		return int32(s), true
	}
	panic(fmt.Sprintf("kvLayerStore: all %d VRAM slots pinned while allocating page %d", n, logPage))
}

func (ks *kvLayerStore) sysBDAs() (k, v, kSc, vSc uint64) {
	if ks == nil || ks.sysKBuf == nil {
		return 0, 0, 0, 0
	}
	return ks.sysKBuf.BDA, ks.sysVBuf.BDA, ks.sysKScBuf.BDA, ks.sysVScBuf.BDA
}

func (e *Engine) ensureKVIndexMaps(needPages int) error {
	if needPages <= len(e.hKVSlotMap) && e.kvSlotMapBuf != nil && e.kvLogMapBuf != nil {
		return nil
	}
	if e.kvSlotMapBuf != nil {
		e.vkCtx.DestroyBuffer(e.kvSlotMapBuf)
		e.kvSlotMapBuf = nil
	}
	if e.kvLogMapBuf != nil {
		e.vkCtx.DestroyBuffer(e.kvLogMapBuf)
		e.kvLogMapBuf = nil
	}
	capP := 1024
	for capP < needPages {
		capP *= 2
	}
	sz := align64(uint64(capP) * 4)
	sb, err := e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return err
	}
	ps, err := e.vkCtx.MapBuffer(sb)
	if err != nil {
		e.vkCtx.DestroyBuffer(sb)
		return err
	}
	lb, err := e.vkCtx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		e.vkCtx.DestroyBuffer(sb)
		return err
	}
	pl, err := e.vkCtx.MapBuffer(lb)
	if err != nil {
		e.vkCtx.DestroyBuffer(sb)
		e.vkCtx.DestroyBuffer(lb)
		return err
	}
	e.kvSlotMapBuf = sb
	e.kvLogMapBuf = lb
	e.hKVSlotMap = unsafe.Slice((*uint32)(ps), capP)
	e.hKVLogMap = unsafe.Slice((*uint32)(pl), capP)
	return nil
}

// initKVStreamingResources initializes Queue 2 async transfer pool/CB/semaphore, YaRN invFreq buffer, and KV transfer pipelines.
func (e *Engine) initKVStreamingResources() error {
	// 1. Compute & upload YaRN RoPE inverse frequencies [32] f32 + mscale
	e.ropeInvFreq, e.ropeMScale = ComputeYaRNInvFreq(e.Cfg.RoPEDim, e.Cfg.RoPEFreqBase, e.Cfg.ContextLength, e.maxCtx)
	var err error
	e.ropeInvFreqBuf, err = e.vkCtx.CreateBuffer(align64(32*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		e.ropeInvFreqBuf, err = e.vkCtx.CreateBuffer(align64(32*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return err
		}
	}
	pFreq, err := e.vkCtx.MapBuffer(e.ropeInvFreqBuf)
	if err != nil {
		return err
	}
	copy(unsafe.Slice((*float32)(pFreq), 32), e.ropeInvFreq[:])

	// 2. Compile KVPageScatter, KVPageGather, and Hadamard Quant KV pipelines
	if e.pipeKVScatter, err = e.vkCtx.CreateComputePipeline(spirv.KVPageScatterShader(), uint32(unsafe.Sizeof(spirv.KVPageTransferPushConst{})), 32); err != nil {
		return fmt.Errorf("KVPageScatter: %w", err)
	}
	e.registerPipeline(e.pipeKVScatter, "KVPageScatter")
	if e.pipeKVGather, err = e.vkCtx.CreateComputePipeline(spirv.KVPageGatherShader(), uint32(unsafe.Sizeof(spirv.KVPageTransferPushConst{})), 32); err != nil {
		return fmt.Errorf("KVPageGather: %w", err)
	}
	e.registerPipeline(e.pipeKVGather, "KVPageGather")
	if e.pipeQSANormQuant, err = e.vkCtx.CreateComputePipeline(spirv.QSANormRoPEKVQuantShader(), uint32(unsafe.Sizeof(spirv.QSANormRoPEKVBatchPushConst{})), 32); err != nil {
		return fmt.Errorf("QSANormRoPEKVQuant: %w", err)
	}
	e.registerPipeline(e.pipeQSANormQuant, "QSANormRoPEKVQuant")
	if e.pipeQSAAttnQuant, err = e.vkCtx.CreateComputePipeline(spirv.QSAAttentionQuantShader(), uint32(unsafe.Sizeof(spirv.QSAAttentionBatchPushConst{})), 32); err != nil {
		return fmt.Errorf("QSAAttentionQuant: %w", err)
	}
	e.registerPipeline(e.pipeQSAAttnQuant, "QSAAttentionQuant")

	// 3. Dedicated Queue 2 async KV transfer pool + CB + timeline semaphore (Spec §5.3 #3 / §8.3)
	e.kvQueue = 0
	if e.vkCtx.Info.QueueCount >= 3 {
		e.kvQueue = 2
	}
	if e.kvPool, err = e.vkCtx.CreateCommandPool(); err != nil {
		return err
	}
	if e.kvCB, err = e.vkCtx.AllocCommandBuffer(e.kvPool); err != nil {
		return err
	}
	if e.kvSem, err = e.vkCtx.CreateTimelineSemaphore(0); err != nil {
		return err
	}
	// Tiny index map buffers (8 KiB initially; grown lazily to at most 32 KiB)
	if err := e.ensureKVIndexMaps(1024); err != nil {
		return err
	}
	// Per-QSA-layer 64-byte slot map for Decode's direct GPU Write-Through KVPageGather
	for qi := 0; qi < 12; qi++ {
		b, err := e.vkCtx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			return err
		}
		p, err := e.vkCtx.MapBuffer(b)
		if err != nil {
			e.vkCtx.DestroyBuffer(b)
			return err
		}
		e.kvDecSlotBuf[qi] = b
		e.hKVDecSlot[qi] = unsafe.Slice((*uint32)(p), 16)
	}
	e.kvPrefetchLayer = -1
	e.kvPfStageLayer = -1
	return nil
}

func (e *Engine) freeKVPrefillStage() {
	if e.vkCtx != nil {
		for _, b := range []*vk.Buffer{e.kvPfStageK, e.kvPfStageV, e.kvPfStageKSc, e.kvPfStageVSc} {
			if b != nil {
				e.vkCtx.DestroyBuffer(b)
			}
		}
	}
	e.kvPfStageK, e.kvPfStageV, e.kvPfStageKSc, e.kvPfStageVSc = nil, nil, nil, nil
	e.kvPfStageCapP = 0
	e.kvPfStageReadyP = 0
	e.kvPfStageLayer = -1
}

// ensureKVPrefillStage ensures the single shared DEVICE_LOCAL GDDR6 prefix staging buffer holds needPages
// (up to 262,144 pages = 1M cells ~1,040 MiB INT8, dynamically bounded by live free VRAM!).
// Returns false (without error) if needPages exceeds maxStagePages or live VRAM headroom, letting caller fall back seamlessly to SysRAM GTT.
func (e *Engine) ensureKVPrefillStage(needPages int) bool {
	const maxStagePages = 262144 // up to 1M cells = 1,040 MiB INT8 (reused across all 12 QSA layers!)
	if needPages <= 0 || needPages > maxStagePages {
		return false
	}
	if needPages <= e.kvPfStageCapP && e.kvPfStageK != nil {
		return true
	}
	capP := 16384 // 64K cells = 65 MiB initial
	for capP < needPages {
		capP *= 2
	}
	if capP > maxStagePages {
		capP = maxStagePages
	}
	lay := e.kvQuant.pageLayout()
	pageBytes := lay.kBytes + lay.vBytes + lay.kScBytes + lay.vScBytes
	needBytes := uint64(capP) * pageBytes
	oldBytes := uint64(e.kvPfStageCapP) * pageBytes
	_, freeVRAM := e.QueryVRAMFreeBytes()
	// Require >= 512 MiB headroom above live free VRAM (accounting for old stage freed before realloc)
	// so Prefill workspace / experts never starve or OOM.
	if freeVRAM+oldBytes < needBytes+(512<<20) {
		return false
	}
	_ = e.waitKVPrefetch()
	e.freeKVPrefillStage()
	mkDev := func(sz uint64) (*vk.Buffer, error) {
		return e.vkCtx.CreateBuffer(align64(sz), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	}
	var err error
	if e.kvPfStageK, err = mkDev(uint64(capP) * lay.kBytes); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	if e.kvPfStageV, err = mkDev(uint64(capP) * lay.vBytes); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	if e.kvPfStageKSc, err = mkDev(uint64(capP) * lay.kScBytes); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	if e.kvPfStageVSc, err = mkDev(uint64(capP) * lay.vScBytes); err != nil {
		e.freeKVPrefillStage()
		return false
	}
	e.kvPfStageCapP = capP
	return true
}

func (e *Engine) closeKVStreamingResources() {
	_ = e.waitKVPrefetch()
	e.freeKVPrefillStage()
	if e.kvSlotMapBuf != nil {
		e.vkCtx.DestroyBuffer(e.kvSlotMapBuf)
		e.kvSlotMapBuf = nil
	}
	if e.kvLogMapBuf != nil {
		e.vkCtx.DestroyBuffer(e.kvLogMapBuf)
		e.kvLogMapBuf = nil
	}
	for qi := 0; qi < 12; qi++ {
		if e.kvDecSlotBuf[qi] != nil {
			e.vkCtx.DestroyBuffer(e.kvDecSlotBuf[qi])
			e.kvDecSlotBuf[qi] = nil
		}
	}
	if e.ropeInvFreqBuf != nil {
		e.vkCtx.DestroyBuffer(e.ropeInvFreqBuf)
		e.ropeInvFreqBuf = nil
	}
	if e.pipeKVScatter != nil {
		e.vkCtx.DestroyComputePipeline(e.pipeKVScatter)
		e.pipeKVScatter = nil
	}
	if e.pipeKVGather != nil {
		e.vkCtx.DestroyComputePipeline(e.pipeKVGather)
		e.pipeKVGather = nil
	}
	if e.pipeQSANormQuant != nil {
		e.vkCtx.DestroyComputePipeline(e.pipeQSANormQuant)
		e.pipeQSANormQuant = nil
	}
	if e.pipeQSAAttnQuant != nil {
		e.vkCtx.DestroyComputePipeline(e.pipeQSAAttnQuant)
		e.pipeQSAAttnQuant = nil
	}
	if e.kvSem != nil {
		e.vkCtx.DestroySemaphore(e.kvSem)
		e.kvSem = nil
	}
	if e.kvPool != nil {
		e.vkCtx.DestroyCommandPool(e.kvPool)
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
	return e.vkCtx.WaitTimeline(e.kvSem, sig, math.MaxUint64)
}

func (e *Engine) kvDirectTransferPC(st *SessionState, l int, slotMapBDA, logMapBDA uint64, stageBasePage, count int) spirv.KVPageTransferPushConst {
	ks := st.kvLayers[l]
	lay := e.kvQuant.pageLayout()
	return spirv.KVPageTransferPushConst{
		StageKAddr: ks.sysKBuf.BDA, StageVAddr: ks.sysVBuf.BDA, StageKScAddr: ks.sysKScBuf.BDA, StageVScAddr: ks.sysVScBuf.BDA,
		CacheKAddr: st.qsaKCache[l].BDA, CacheVAddr: st.qsaVCache[l].BDA, CacheKScAddr: st.qsaKScale[l].BDA, CacheVScAddr: st.qsaVScale[l].BDA,
		SlotMapAddr:    slotMapBDA,
		Count:          uint32(count),
		KU32PerPage:    uint32(lay.kBytes / 4),
		VU32PerPage:    uint32(lay.vBytes / 4),
		KScU32PerPage:  uint32(lay.kScBytes / 4),
		VScU32PerPage:  uint32(lay.vScBytes / 4),
		StageBasePage:  uint32(stageBasePage),
		LogPageMapAddr: logMapBDA,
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
	pc := e.kvDirectTransferPC(st, l, e.kvSlotMapBuf.BDA, e.kvLogMapBuf.BDA, 0, cnt)
	if err := e.vkCtx.BeginCmd(e.kvCB, vk.CmdUsageOneTime); err != nil {
		return err
	}
	e.vkCtx.CmdBindDispatch(e.kvCB, e.pipeKVScatter, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), uint32(cnt), 1, 1)
	if err := e.vkCtx.EndCmd(e.kvCB); err != nil {
		return err
	}
	e.kvSemSeq++
	sig := e.kvSemSeq
	if err := e.vkCtx.SubmitTimeline(e.kvQueue, e.kvCB, nil, 0, 0, e.kvSem, sig, vk.StageAllCommands); err != nil {
		return err
	}
	if asyncOnQ2 {
		e.kvPrefetchSig = sig
		e.kvPrefetchLayer = l
		return nil
	}
	return e.vkCtx.WaitTimeline(e.kvSem, sig, math.MaxUint64)
}

// prefetchNextQSALayerAsync schedules Queue 2 async DMA of upcoming QSA layer's SysRAM GTT prefix [0..pStart-1]
// into the shared single-layer DEVICE_LOCAL GDDR6 staging buffer while Queue 0 executes the 3 preceding GDN layers!
// (~5.3 ms DMA at 146K hidden completely inside ~140 ms of GDN compute -> 0.00 ms stall, 640 GB/s GDDR6 Attention, Spec §5.3 #3!)
func (e *Engine) prefetchNextQSALayerAsync(st *SessionState, qsaLayer int, basePos, T int) {
	if qsaLayer < 0 || qsaLayer >= e.Cfg.BlockCount || !e.layers[qsaLayer].isQSA {
		return
	}
	if basePos+T <= st.residentCells {
		e.kvPfStageLayer = -1
		e.kvPfStageReadyP = 0
		return
	}
	pStart := basePos / 4
	ks := st.kvLayers[qsaLayer]
	if ks == nil || ks.sysKBuf == nil || pStart <= 0 || pStart > ks.touchedPages {
		e.kvPfStageLayer = -1
		e.kvPfStageReadyP = 0
		return
	}
	// Stage all prefix pages [0..pStart-1] into shared single-layer GDDR6 buffer asynchronously on Queue 2!
	if !e.ensureKVPrefillStage(pStart) {
		e.kvPfStageLayer = -1
		e.kvPfStageReadyP = 0
		return
	}
	if err := e.waitKVPrefetch(); err != nil {
		return
	}
	lay := ks.layout
	nP := uint64(pStart)
	if err := e.vkCtx.BeginCmd(e.kvCB, vk.CmdUsageOneTime); err != nil {
		return
	}
	// Throttle Queue 2 async DMA with NT CopyVec4 so it finishes well within the 3-GDN-layer window (~135 ms)
	// with zero L2$ pollution for Queue 0 GDN/MoE: 4 WGs up to 256K (~6% of CUs), 8 WGs above 256K (~12.5% of CUs)
	// so 512K..1M (~520..1040 MiB) stays 100% overlapped!
	copyWGs := uint32(4)
	if pStart > 65536 {
		copyWGs = 8
	}
	e.cmdCopyBytesMaxWGs(e.kvCB, ks.sysKBuf.BDA, e.kvPfStageK.BDA, nP*lay.kBytes, copyWGs)
	e.cmdCopyBytesMaxWGs(e.kvCB, ks.sysVBuf.BDA, e.kvPfStageV.BDA, nP*lay.vBytes, copyWGs)
	e.cmdCopyBytesMaxWGs(e.kvCB, ks.sysKScBuf.BDA, e.kvPfStageKSc.BDA, nP*lay.kScBytes, copyWGs)
	e.cmdCopyBytesMaxWGs(e.kvCB, ks.sysVScBuf.BDA, e.kvPfStageVSc.BDA, nP*lay.vScBytes, copyWGs)
	if err := e.vkCtx.EndCmd(e.kvCB); err != nil {
		return
	}
	e.kvSemSeq++
	sig := e.kvSemSeq
	if err := e.vkCtx.SubmitTimeline(e.kvQueue, e.kvCB, nil, 0, 0, e.kvSem, sig, vk.StageAllCommands); err != nil {
		return
	}
	e.kvPrefetchSig = sig
	e.kvPrefetchLayer = qsaLayer
	e.kvPfStageLayer = qsaLayer
	e.kvPfStageReadyP = pStart
}

// ensureKVWritePages ensures SysRAM GTT capacity, allocates & pins VRAM slots for logical pages [pStart..pEnd].
// If basePos%4 != 0 and pStart was evicted, loads pStart from SysRAM GTT into VRAM first so cells [0..basePos%4-1] are preserved!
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
		e.ensureSysRAMBudget(st, growBytes, true)
	}
	if err := ks.EnsureSysPages(e.vkCtx, pEnd+1); err != nil {
		return 0, 0, err
	}
	ks.BeginPinGroup()
	// Keep early sink/anchor pages [0..min(63, pStart-1)] pinned in VRAM if already resident and budget permits!
	writeCount := pEnd - pStart + 1
	if ks.resPages-writeCount >= 64 {
		lim := 64
		if pStart < lim {
			lim = pStart
		}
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
// Caller must guarantee len(uniquePages) <= ks.resPages.
func (e *Engine) ensurePagesResidentForAttn(st *SessionState, l int, uniquePages []int32) error {
	cnt, err := e.prepareMissPagesForAttn(st, l, uniquePages)
	if err != nil || cnt == 0 {
		return err
	}
	return e.stageMissPagesToVRAM(st, l, e.kvMissLogScratch[:cnt], e.kvMissSlotScratch[:cnt], false)
}

// prepareMissPagesForAttn pins all requested logical pages in VRAM, populates e.hKVLogMap/e.hKVSlotMap
// for any cache misses (zero heap allocs), and returns the miss count so the caller can either fuse
// e.pipeKVScatter directly into QSA_Part2 CB (0 extra submits!) or submit via stageMissPagesToVRAM.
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
