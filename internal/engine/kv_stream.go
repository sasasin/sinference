package engine

import (
	"fmt"
	"math"
	"strings"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

// KVQuantMode selects KV cache storage quantization (Spec §3.3).
type KVQuantMode uint32

const (
	KVQuantINT8   KVQuantMode = 0 // Default: per-head/per-cell INT8 K & V (4,160 B/page)
	KVQuantK8V4   KVQuantMode = 1 // K=INT8, V=Hadamard-rotated Q4_0 (3,232 B/page, -22.3%)
	KVQuantQ4_0   KVQuantMode = 2 // K & V=Hadamard-rotated Q4_0 (2,304 B/page, -44.6%)
	KVQuantSeal4  KVQuantMode = 4 // SealKV K4V4: L=10 CPTC 4b K + 4b V + INT4 BMS (2,112 + 136 B/page, -46.0%)
	KVQuantSeal42 KVQuantMode = 5 // SealKV K4V2: L=10 CPTC 4b K + 2b V + INT4 BMS (1,600 + 136 B/page, -58.3%)
	KVQuantSeal2  KVQuantMode = 6 // SealKV K2V2: L=10 CPTC 2b K + 2b V + INT4 BMS (1,088 + 136 B/page, -70.6%)
)

func (m KVQuantMode) IsSealKV() bool {
	return m == KVQuantSeal4 || m == KVQuantSeal42 || m == KVQuantSeal2
}

func (m KVQuantMode) SealBits() (kBits, vBits int) {
	switch m {
	case KVQuantSeal4:
		return 4, 4
	case KVQuantSeal42:
		return 4, 2
	case KVQuantSeal2:
		return 2, 2
	default:
		return 0, 0
	}
}

func ParseKVQuantMode(s string) (KVQuantMode, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "int8", "k8v8":
		return KVQuantINT8, nil
	case "k8v4":
		return KVQuantK8V4, nil
	case "q4_0", "q4":
		return KVQuantQ4_0, nil
	case "sealkv4", "sealkv44", "k4v4":
		return KVQuantSeal4, nil
	case "sealkv42", "k4v2":
		return KVQuantSeal42, nil
	case "sealkv2", "sealkv22", "k2v2":
		return KVQuantSeal2, nil
	default:
		return KVQuantINT8, fmt.Errorf("unsupported kv-quant mode %q (want int8, k8v4, q4_0, sealkv4, sealkv42, or sealkv2)", s)
	}
}

func (m KVQuantMode) String() string {
	switch m {
	case KVQuantK8V4:
		return "k8v4"
	case KVQuantQ4_0:
		return "q4_0"
	case KVQuantSeal4:
		return "sealkv4"
	case KVQuantSeal42:
		return "sealkv42"
	case KVQuantSeal2:
		return "sealkv2"
	default:
		return "int8"
	}
}

// KVFlags returns the shader KVFlags bitmask:
// bit 0 = 1 (paged [vPage][kv_head][4][...] layout), bits 1..2 = quant mode (0=INT8, 1=K8V4, 2=Q4_0).
func (m KVQuantMode) KVFlags() uint32 {
	if m.IsSealKV() {
		return 1 | (1 << 5)
	}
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
		return kvPageLayout{kBytes: 2048, vBytes: 1024, kScBytes: 32, vScBytes: 128}
	case KVQuantQ4_0:
		return kvPageLayout{kBytes: 1024, vBytes: 1024, kScBytes: 128, vScBytes: 128}
	case KVQuantSeal4:
		return kvPageLayout{kBytes: 1024, vBytes: 1024, kScBytes: 32, vScBytes: 32}
	case KVQuantSeal42:
		return kvPageLayout{kBytes: 1024, vBytes: 512, kScBytes: 32, vScBytes: 32}
	case KVQuantSeal2:
		return kvPageLayout{kBytes: 512, vBytes: 512, kScBytes: 32, vScBytes: 32}
	default:
		return kvPageLayout{kBytes: 2048, vBytes: 2048, kScBytes: 32, vScBytes: 32}
	}
}

// ComputeYaRNInvFreq computes YaRN RoPE inverse frequencies and mscale (Spec §2.1 / §2.4(D)).
// When maxCtx <= origCtx (262144), returns unscaled inv_freq and mscale = 1.0 (0-ULP identical to standard RoPE).
// At maxCtx = 1048576 (1M), applies factor = 4.0 interpolation ramp and mscale = 0.1*ln(4)+1 ≈ 1.1386294.
func ComputeYaRNInvFreq(ropeDim int, freqBase float64, origCtx, maxCtx int) ([32]float32, float32) {
	var out [32]float32
	half := min(ropeDim/2, 32)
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
	for i := range half {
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
	p := max(int64(logicalPos)+int64(st.MRoPEDelta), 0)
	u := uint32(p)
	return [3]uint32{u, u, u}
}

// kvSysSegment holds a single fixed-size (KVSysSegPages = 8192 pages = 32K cells)
// packed HOST_CACHED SysRAM GTT backing segment (1 allocation = K+V+KSc+VSc).
type kvSysSegment struct {
	buf    *hsa.Buffer
	hK     []byte
	hV     []byte
	hKSc   []byte
	hVSc   []byte
	bdaK   uint64
	bdaV   uint64
	bdaKSc uint64
	bdaVSc uint64
}

// kvLayerStore manages a single QSA layer's two-tier KV cache:
//   - Tier 1 (VRAM): resPages (default 8192 = 32K cells) managed by O(1) Clock-LRU with generation pinning.
//   - Tier 2 (SysRAM GTT): zero-copy fixed-size segmented HOST_CACHED GTT backing store (up to 2M cells).
type kvLayerStore struct {
	maxPages int
	resPages int
	layout   kvPageLayout

	sysCapPages  int
	sysSegCount  int
	sysSegs      [isa.KVSysMaxSegs]kvSysSegment
	sysDirBuf    *hsa.Buffer
	hSysDir      []uint64
	touchedPages int

	pageToSlotBuf *hsa.Buffer
	hPageToSlot   []int32
	pageToSlot    []int32

	slotToPage []int32
	slotPinGen []uint32
	slotRef    []uint8
	pinGen     uint32
	clockHand  int
}

func newKVLayerStore(hsaCtx *hsa.Context, maxPages, resPages int, mode KVQuantMode) (*kvLayerStore, error) {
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
	ks.pageToSlotBuf, err = allocReBAR(hsaCtx, p2sBytes)
	if err != nil {
		ks.pageToSlotBuf, err = hsaCtx.AllocHostFine(p2sBytes)
		if err != nil {
			ks.Close(hsaCtx)
			return nil, err
		}
	}
	ptr := ks.pageToSlotBuf.Ptr
	ks.hPageToSlot = unsafe.Slice((*int32)(ptr), maxPages)

	dirBytes := align64(uint64(isa.KVSysMaxSegs*4) * 8)
	ks.sysDirBuf, err = allocReBAR(hsaCtx, dirBytes)
	if err != nil {
		ks.sysDirBuf, err = hsaCtx.AllocHostFine(dirBytes)
		if err != nil {
			ks.Close(hsaCtx)
			return nil, err
		}
	}
	dirPtr := ks.sysDirBuf.Ptr
	ks.hSysDir = unsafe.Slice((*uint64)(dirPtr), isa.KVSysMaxSegs*4)
	clear(ks.hSysDir)

	ks.Reset(hsaCtx)
	return ks, nil
}

func (ks *kvLayerStore) freeSysBufsFrom(hsaCtx *hsa.Context, keepSegs int) {
	if keepSegs < 0 {
		keepSegs = 0
	}
	for i := keepSegs; i < ks.sysSegCount; i++ {
		if ks.sysSegs[i].buf != nil && hsaCtx != nil {
			ks.sysSegs[i].buf.Free()
		}
		ks.sysSegs[i] = kvSysSegment{}
		if ks.hSysDir != nil && i*4+3 < len(ks.hSysDir) {
			ks.hSysDir[i*4+0] = 0
			ks.hSysDir[i*4+1] = 0
			ks.hSysDir[i*4+2] = 0
			ks.hSysDir[i*4+3] = 0
		}
	}
	if keepSegs < ks.sysSegCount {
		ks.sysSegCount = keepSegs
		ks.sysCapPages = keepSegs * isa.KVSysSegPages
	}
}

func (ks *kvLayerStore) freeSysBufs(hsaCtx *hsa.Context) {
	ks.freeSysBufsFrom(hsaCtx, 0)
}

func (ks *kvLayerStore) Close(hsaCtx *hsa.Context) {
	if ks == nil {
		return
	}
	if ks.pageToSlotBuf != nil && hsaCtx != nil {
		ks.pageToSlotBuf.Free()
		ks.pageToSlotBuf = nil
	}
	ks.freeSysBufs(hsaCtx)
	if ks.sysDirBuf != nil && hsaCtx != nil {
		ks.sysDirBuf.Free()
		ks.sysDirBuf = nil
	}
	ks.hSysDir = nil
}

func (ks *kvLayerStore) segLayoutBytes() (offK, offV, offKSc, offVSc, total uint64) {
	lay := ks.layout
	nP := uint64(isa.KVSysSegPages)
	offK = 0
	offV = align64(nP * lay.kBytes)
	offKSc = offV + align64(nP*lay.vBytes)
	offVSc = offKSc + align64(nP*lay.kScBytes)
	total = offVSc + align64(nP*lay.vScBytes)
	return
}

// EstimateSysGrowBytes returns the incremental SysRAM bytes required if EnsureSysPages(needPages)
// needs to append new 8192-page segments (0 if already large enough; zero-copy, no 2x peak!).
func (ks *kvLayerStore) EstimateSysGrowBytes(needPages int) uint64 {
	if needPages <= ks.sysCapPages && ks.sysSegCount > 0 {
		return 0
	}
	needSegs := max((needPages+isa.KVSysSegPages-1)/isa.KVSysSegPages, 1)
	if needSegs <= ks.sysSegCount {
		return 0
	}
	_, _, _, _, segTotal := ks.segLayoutBytes()
	return uint64(needSegs-ks.sysSegCount) * segTotal
}

// EnsureSysPages appends fixed-size 8192-page (32K-cell) SysRAM GTT segments until capacity >= needPages.
// Zero-copy: existing segments are never reallocated or copied, and sysDirBuf.Addr never changes!
func (ks *kvLayerStore) EnsureSysPages(hsaCtx *hsa.Context, needPages int) error {
	if needPages <= ks.sysCapPages && ks.sysSegCount > 0 {
		return nil
	}
	if needPages > ks.maxPages {
		return fmt.Errorf("KV context overflow: need %d pages > maxPages %d", needPages, ks.maxPages)
	}
	needSegs := max((needPages+isa.KVSysSegPages-1)/isa.KVSysSegPages, 1)
	if needSegs > isa.KVSysMaxSegs {
		return fmt.Errorf("KV context overflow: need %d segments > maxSegs %d", needSegs, isa.KVSysMaxSegs)
	}
	lay := ks.layout
	nP := uint64(isa.KVSysSegPages)
	offK, offV, offKSc, offVSc, segTotal := ks.segLayoutBytes()
	for s := ks.sysSegCount; s < needSegs; s++ {
		buf, err := hsaCtx.AllocHostFine(align64(segTotal))
		if err != nil {
			return err
		}
		p := buf.Ptr
		raw := unsafe.Slice((*byte)(p), segTotal)
		seg := kvSysSegment{
			buf:    buf,
			hK:     raw[offK : offK+nP*lay.kBytes],
			hV:     raw[offV : offV+nP*lay.vBytes],
			hKSc:   raw[offKSc : offKSc+nP*lay.kScBytes],
			hVSc:   raw[offVSc : offVSc+nP*lay.vScBytes],
			bdaK:   buf.Addr + offK,
			bdaV:   buf.Addr + offV,
			bdaKSc: buf.Addr + offKSc,
			bdaVSc: buf.Addr + offVSc,
		}
		ks.sysSegs[s] = seg
		ks.hSysDir[s*4+0] = seg.bdaK
		ks.hSysDir[s*4+1] = seg.bdaV
		ks.hSysDir[s*4+2] = seg.bdaKSc
		ks.hSysDir[s*4+3] = seg.bdaVSc
		ks.sysSegCount = s + 1
		ks.sysCapPages = ks.sysSegCount * isa.KVSysSegPages
	}
	return nil
}

// CopySysPages copies count logical pages from [srcPage..srcPage+count) to [dstPage..dstPage+count) across segments.
func (ks *kvLayerStore) CopySysPages(dstPage, srcPage, count int) {
	lay := ks.layout
	rem := count
	dp, sp := dstPage, srcPage
	for rem > 0 {
		dSeg, dOff := dp>>isa.KVSysSegShift, dp&isa.KVSysSegMask
		sSeg, sOff := sp>>isa.KVSysSegShift, sp&isa.KVSysSegMask
		n := min(isa.KVSysSegPages-dOff, rem)
		if isa.KVSysSegPages-sOff < n {
			n = isa.KVSysSegPages - sOff
		}
		ds := &ks.sysSegs[dSeg]
		ss := &ks.sysSegs[sSeg]
		copy(ds.hK[uint64(dOff)*lay.kBytes:uint64(dOff+n)*lay.kBytes], ss.hK[uint64(sOff)*lay.kBytes:uint64(sOff+n)*lay.kBytes])
		copy(ds.hV[uint64(dOff)*lay.vBytes:uint64(dOff+n)*lay.vBytes], ss.hV[uint64(sOff)*lay.vBytes:uint64(sOff+n)*lay.vBytes])
		copy(ds.hKSc[uint64(dOff)*lay.kScBytes:uint64(dOff+n)*lay.kScBytes], ss.hKSc[uint64(sOff)*lay.kScBytes:uint64(sOff+n)*lay.kScBytes])
		copy(ds.hVSc[uint64(dOff)*lay.vScBytes:uint64(dOff+n)*lay.vScBytes], ss.hVSc[uint64(sOff)*lay.vScBytes:uint64(sOff+n)*lay.vScBytes])
		dp += n
		sp += n
		rem -= n
	}
}

func (ks *kvLayerStore) Reset(hsaCtx *hsa.Context) {
	if ks == nil {
		return
	}
	keepSegs := max((ks.resPages*2+isa.KVSysSegPages-1)/isa.KVSysSegPages, 1)
	if ks.sysSegCount > keepSegs {
		ks.freeSysBufsFrom(hsaCtx, keepSegs)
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
	if int(logPage) < ks.resPages && ks.slotToPage[logPage] < 0 {
		s := int(logPage)
		ks.slotToPage[s] = logPage
		ks.pageToSlot[logPage] = int32(s)
		ks.hPageToSlot[logPage] = int32(s)
		ks.slotPinGen[s] = ks.pinGen
		ks.slotRef[s] = 1
		return int32(s), true
	}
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

func (ks *kvLayerStore) sysBDAs(baseFlags uint32) (k, v, kSc, vSc uint64, kvFlags uint32) {
	if ks == nil || ks.sysSegCount == 0 || ks.sysDirBuf == nil {
		return 0, 0, 0, 0, baseFlags
	}
	return ks.sysDirBuf.Addr, 0, 0, 0, baseFlags | isa.KVFlagSysSegmented
}
