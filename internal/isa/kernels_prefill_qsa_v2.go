package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

const (
	// KVSysSegShift / KVSysSegPages / KVSysSegMask define fixed-size zero-copy SysRAM GTT segments:
	//   - 8192 pages = 32,768 cells per segment (~32.5 MiB/layer for INT8).
	//   - Segment directory [KVSysMaxSegs][4] uint64 holds {segK, segV, segKSc, segVSc} BDAs.
	KVSysSegShift = 13
	KVSysSegPages = 1 << KVSysSegShift // 8192 pages = 32K tokens
	KVSysSegMask  = KVSysSegPages - 1  // 8191
	KVSysMaxSegs  = 64                 // up to 524,288 pages = 2M tokens

	// KVFlagSysSegmented (bit 3 of KVFlags) selects segmented SysRAM directory addressing in QSA Attention kernels
	// (SysKCacheAddr = dirBDA; SysV/KSc/VSc unused). Linear staging buffers keep bit 3 = 0 for zero overhead.
	KVFlagSysSegmented = uint32(1 << 3)

	// KVFlagSysCompactStage (bit 4 of KVFlags) selects compact GDDR6 staging + seamless segmented SysRAM overflow
	// in QSAPrefillAttnV5 (SysKCacheAddr points to [6]uint64 {stageK, stageV, stageKSc, stageVSc, pageToStage, sysDir}).
	KVFlagSysCompactStage = uint32(1 << 4)

	// KVTransferFlagSegmented (bit 0 of KVPageTransferPushConst.Flags) selects segmented SysRAM directory addressing
	// in KVPageScatter/KVPageGather (StageKAddr = dirBDA; StageV/KSc/VSc unused).
	KVTransferFlagSegmented = uint32(1 << 0)

	// KVTransferFlagIndirectCount (bit 1 of KVPageTransferPushConst.Flags) enables persistent-grid indirect scatter
	// where StageVAddr holds the IndirectCmd BDA ({gridX, 1, 1, totalU}).
	KVTransferFlagIndirectCount = uint32(1 << 1)
)

// Balanced 256-bit random sign mask (exact 128 +1s and 128 -1s) for SealKV Randomized Hadamard Transform:
//   - Forward:  x' = FWHT256(x) * s
//   - Inverse:  x  = FWHT256(x' * s)
var sealSignMask = [8]uint32{
	0x9E3779B9, 0x61C88646, 0x7F4A7C15, 0x80B583EA,
	0xBF58476D, 0x40A7B892, 0x1CE4E5B9, 0xE31B1A46,
}

const (
	SealKVSinkTokens   = 128 // first 128 tokens stay exact FP16
	SealKVWindowTokens = 256 // trailing 256 tokens stay exact FP16
	SealKVRingTokens   = 512 // power-of-2 FP16 ring buffer (>= WindowTokens + max decode batch)
	SealKVBlockTokens  = 16  // 16 tokens per sealed block (= 4 QSA pages)
	SealKVMeanU32PerH  = 68  // [32 kMu u32 | 32 vMu u32 | kMuSc f32 | vMuSc f32 | 2 pad] = 272 B/head = 544 B/block
)

// emitFWHT256Strided performs an exact orthonormal 256-point Walsh-Hadamard Transform (H_256 / 16)
// in registers on a Wave32 where lane owns elements d = lane + j*32 (j = 0..7). Zero LDS, zero barriers.
func emitFWHT256Strided(kb *KB, lane ir.Val, v [8]ir.Val) [8]ir.Val {
	// 1. Inter-lane butterflies for bits 0..4 (strides 1, 2, 4, 8, 16)
	for b := uint32(0); b < 5; b++ {
		mask := kb.U32(1 << b)
		isHi := kb.INe(kb.BitAnd(lane, mask), kb.C0)
		for j := 0; j < 8; j++ {
			other := kb.SubgroupShuffleXor(v[j], mask)
			add := kb.FAdd(other, v[j])
			sub := kb.FSub(other, v[j])
			v[j] = kb.Select(isHi, sub, add)
		}
	}
	// 2. Intra-lane butterflies for bits 5, 6, 7 (strides 32, 64, 128 -> j ^ 1, j ^ 2, j ^ 4)
	for step := 1; step <= 4; step <<= 1 {
		var nxt [8]ir.Val
		for j := 0; j < 8; j++ {
			if (j & step) == 0 {
				a, bVal := v[j], v[j|step]
				nxt[j] = kb.FAdd(a, bVal)
				nxt[j|step] = kb.FSub(a, bVal)
			}
		}
		v = nxt
	}
	cfInv16 := kb.F32(1.0 / 16.0)
	for j := 0; j < 8; j++ {
		v[j] = kb.FMul(v[j], cfInv16)
	}
	return v
}

// emitFWHT256Block4 performs the exact same orthonormal 256-point Walsh-Hadamard Transform (H_256 / 16)
// in registers on a Wave32 where lane owns elements d = lane*4 + 0..3 and (lane+32)*4 + 0..3.
func emitFWHT256Block4(kb *KB, lane ir.Val, v [8]ir.Val) [8]ir.Val {
	for base := 0; base < 8; base += 2 {
		a, b := v[base], v[base+1]
		v[base] = kb.FAdd(a, b)
		v[base+1] = kb.FSub(a, b)
	}
	for _, base := range []int{0, 4} {
		a0, b0 := v[base], v[base+2]
		a1, b1 := v[base+1], v[base+3]
		v[base], v[base+2] = kb.FAdd(a0, b0), kb.FSub(a0, b0)
		v[base+1], v[base+3] = kb.FAdd(a1, b1), kb.FSub(a1, b1)
	}
	for b := uint32(0); b < 5; b++ {
		mask := kb.U32(1 << b)
		isHi := kb.INe(kb.BitAnd(lane, mask), kb.C0)
		for j := 0; j < 8; j++ {
			other := kb.SubgroupShuffleXor(v[j], mask)
			add := kb.FAdd(other, v[j])
			sub := kb.FSub(other, v[j])
			v[j] = kb.Select(isHi, sub, add)
		}
	}
	for j := 0; j < 4; j++ {
		a, b := v[j], v[j+4]
		v[j] = kb.FAdd(a, b)
		v[j+4] = kb.FSub(a, b)
	}
	cfInv16 := kb.F32(1.0 / 16.0)
	for j := 0; j < 8; j++ {
		v[j] = kb.FMul(v[j], cfInv16)
	}
	return v
}

func emitSealFlipSigns256(kb *KB, lane ir.Val, v [8]ir.Val) [8]ir.Val {
	for j := 0; j < 8; j++ {
		m := kb.U32(sealSignMask[j])
		bit := kb.BitAnd(kb.Shr(m, lane), kb.C1)
		v[j] = kb.Select(kb.INe(bit, kb.C0), kb.FNeg(v[j]), v[j])
	}
	return v
}

func emitSealRHT256Fwd(kb *KB, lane ir.Val, v [8]ir.Val) [8]ir.Val {
	return emitSealFlipSigns256(kb, lane, emitFWHT256Strided(kb, lane, v))
}

func emitSealRHT256Inv(kb *KB, lane ir.Val, v [8]ir.Val) [8]ir.Val {
	return emitFWHT256Strided(kb, lane, emitSealFlipSigns256(kb, lane, v))
}

// emitCosSinHighPrec computes (cos(theta), sin(theta)) using 3-term Cody-Waite 2*pi range reduction
// so FP32 GPU RoPE stays accurate (< 1e-5) against FP64 even at 300K-1M+ context positions.
func emitCosSinHighPrec(kb *KB, theta ir.Val) (ir.Val, ir.Val) {
	cfInv2Pi := kb.F32(float32(1.0 / (2.0 * math.Pi)))
	cf2Pi0 := kb.F32(-6.25)
	cf2Pi1 := kb.F32(-0.033203125)
	cf2Pi2 := kb.F32(float32(-(2.0*math.Pi - 6.25 - 0.033203125)))
	k := kb.Rndne(kb.FMul(theta, cfInv2Pi))
	r := kb.FMA(k, cf2Pi2, kb.FMA(k, cf2Pi1, kb.FMA(k, cf2Pi0, theta)))
	return kb.Cos(r), kb.Sin(r)
}

// emitMRoPEPos resolves the 3D Interleaved M-RoPE [11, 11, 10, 0] position for (tokIdx, pairIdx in 0..31):
//   - If pos3DAddr == 0: returns fallbackPos (1D RoPE, zero overhead).
//   - If pos3DAddr != 0: loads pos3D[tokIdx*3 + (pairIdx % 3)] (0=T: 11 pairs, 1=H: 11 pairs, 2=W: 10 pairs).
func emitMRoPEPos(kb *KB, vPos ir.LocalVar, pos3DAddr, tokIdx, pairIdx, fallbackPos ir.Val) ir.Val {
	kb.StoreLocal(vPos, fallbackPos)
	kb.If(kb.INeU64(pos3DAddr, kb.U64(0)), func() {
		axis := kb.UMod(pairIdx, kb.C3)
		kb.StoreLocal(vPos, kb.LoadU32(pos3DAddr, kb.IAdd(kb.IMul(tokIdx, kb.C3), axis)))
	})
	return kb.LoadLocal(vPos)
}

// QSAIdxPoolPushConst is the kernarg block for QSAIdxPoolK, QSAIdxNormQ, and QSAQuantPoolKS8 (72 bytes).
type QSAIdxPoolPushConst struct {
	SrcAddr         uint64 // PoolK: RawK [T, 128] f32; NormQ: IdxQ [T, 4, 128] f32 (in-place!)
	DstAddr         uint64 // PoolK: PooledK [totalB, 128] f32; NormQ: optional S8 [T, 132 u32]
	NormWAddr       uint64 // [128] f32 (idxKNorm or idxQNorm)
	BasePos         uint32 // PoolK: firstBlock*4; NormQ: basePos
	FirstBlock      uint32 // PoolK: firstBlock index in PooledK; NormQ: unused
	Count           uint32 // PoolK: newB (number of new 4-token blocks); NormQ: T
	Eps             float32
	NegTwoLnFB      float32 // -2.0 * ln(RoPEFreqBase) / RoPEDim
	Pad0            uint32
	RoPEInvFreqAddr uint64  // optional BDA to [32] F32 YaRN inv_freq (0 = unscaled NegTwoLnFB)
	RoPEMScale      float32 // optional YaRN mscale (0 = 1.0)
	Pad1            uint32
	Pos3DAddr       uint64 // optional BDA to [T*3] u32 3D Interleaved M-RoPE (posT, posH, posW); 0 = 1D RoPE
}

// QSAScorerPushConst is the kernarg block for QSABlockScorer* and QSATopKSelect* (128 bytes).
type QSAScorerPushConst struct {
	IdxQAddr          uint64 // [T, 4, 128] f32 (or S8 [T, 132 u32])
	PooledKAddr       uint64 // [NBlocks, 128] f32 (or S8 [NBlocks, 36 u32])
	ScoresAddr        uint64 // [T, ceil(NBlocks/8)] Vec4U32 (8 packed FP16s/group)
	GroupMaxAddr      uint64 // [T, ceil(NBlocks/8)] f32 (V2/V3) or packed FP16 Vec4U32 (V4)
	SelAddr           uint64 // [T, SelStride] u32
	WidthsAddr        uint64 // [T] u32
	BasePos           uint32
	T                 uint32
	NBlocks           uint32
	ResidentCells     uint32 // 0 = output raw logical cell IDs; >0 = modulo ResidentCells
	SelStride         uint32
	TopKBlocks        uint32 // 512 (= 2048 tokens / 4)
	UsedBitsAddr      uint64 // optional BDA to [ceil(totalPages/32)] u32 atomic bitset of selected logical pages
	ChosenBlocksAddr  uint64 // optional BDA to [T, 512] u32 selected logical block IDs (or refcount when Flags&8)
	Flags             uint32 // bit 0: FP16 IdxQ; bit 1: S8 PooledK; bit 2: FP16 GM+SG; bit 3: refcount
	Pad0              uint32
	LiveBasePosAddr   uint64 // optional BDA to [1] u32 live basePos
	SuperGroupMaxAddr uint64 // optional BDA to [T, ceil(NBlocks/128)] f32 supergroup maxima (V4/TopKV3)
	CandBlocksAddr    uint64 // optional BDA to [nTiles, CandCount] u32 candidate block IDs (Coarse-to-Fine V5)
	CandCount         uint32 // number of candidate blocks per 64-query tile when CandBlocksAddr != 0
	TileBase          uint32 // starting 64-query tile index for this fine batch when CandBlocksAddr != 0
}

// QSANormRoPEKVBatchPushConst is the kernarg block for PrefillQSANormRoPEKV and QSANormRoPEKVBatch (120 bytes).
type QSANormRoPEKVBatchPushConst struct {
	QFullAddr       uint64 // [T, 24 * 512] F32
	KInAddr         uint64 // [T, 2 * 256] F32
	VInAddr         uint64 // [T, 2 * 256] F32
	QNormWAddr      uint64 // [256] F32
	KNormWAddr      uint64 // [256] F32
	KCacheAddr      uint64 // [ResidentCells * 2 * 256] int8 (or Q4_0)
	VCacheAddr      uint64 // [ResidentCells * 2 * 256] int8 (or Q4_0)
	KScaleAddr      uint64 // [ResidentCells * 2] F32 (or Q4_0 packed FP16)
	VScaleAddr      uint64 // [ResidentCells * 2] F32 (or Q4_0 packed FP16)
	BasePos         uint32 // token position of t=0 (or 0xFFFFFFFF to load from BasePosPtr)
	ResidentCells   uint32 // ring size for slot = (BasePos + t) % ResidentCells (fallback when PageToSlotAddr==0)
	BasePosPtr      uint64 // optional BDA to uint32 live BasePos
	PageToSlotAddr  uint64 // optional BDA to [maxPages] u32 logicalPage -> VRAM vPage slot
	RoPEInvFreqAddr uint64 // optional BDA to [32] F32 YaRN inv_freq table (0 = unscaled freq_base=1e7)
	RoPEMScale      float32
	KVFlags         uint32 // bit 0: paged [vPage][kvh][4][256] layout; bit 1: KV-only in PrefillQSANormRoPEKV (or quant mode in Quant)
	Pos3DAddr       uint64 // optional BDA to [T*3] u32 3D Interleaved M-RoPE
}

// QSAAttentionBatchPushConst is the kernarg block for QSAPrefillAttnV5* and QSAAttention* (128 bytes).
type QSAAttentionBatchPushConst struct {
	QFullAddr      uint64 // [T, 24 * 512] F32
	KCacheAddr     uint64 // [maxCells * 2 * 256] int8 (or Q4_0) in VRAM
	VCacheAddr     uint64 // [maxCells * 2 * 256] int8 (or Q4_0) in VRAM
	KScaleAddr     uint64 // [maxCells * 2] F32 (or Q4_0 packed FP16) in VRAM
	VScaleAddr     uint64 // [maxCells * 2] F32 (or Q4_0 packed FP16) in VRAM
	SelAddr        uint64 // [T, SelStride] uint32 selected KV cell slots
	WidthsAddr     uint64 // [T] uint32 width per token
	OutAddr        uint64 // [T, 24 * 256] F32 (Pad=0), FP16 (Pad=1), or per-256 S8 (Pad=2)
	SelStride      uint32 // stride in uint32 elements between token t and t+1 in SelAddr
	Pad            uint32 // 0=F32, 1=packed FP16, 2=fused per-256 S8 + OutScaleAddr (Prefill QSA)
	PageToSlotAddr uint64 // optional BDA to [maxPages] u32 logicalPage -> VRAM vPage slot
	KVFlags        uint32 // bit 0: paged layout; bit 3: SysSegmented; bit 4: SysCompactStage
	Pad2           uint32
	SysKCacheAddr  uint64 // optional SysRAM GTT backing store (or compact stage desc / dir BDA)
	SysVCacheAddr  uint64
	SysKScaleAddr  uint64
	SysVScaleAddr  uint64
	OutScaleAddr   uint64 // [T, 24] F32 per-256-block scales when Pad==2
}

// QSAIdxPoolKSpec computes mean-pool(4) + RMSNorm + NeoX partial RoPE(64) (+ optional YaRN / 3D M-RoPE)
// on GPU for all new QSA Indexer K blocks.
// Grid = (newB, 1, 1), local_size_x = 128 (4 Wave32s, 1 dim/thread).
func QSAIdxPoolKSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeF32, ArgTypeU32,
		ArgTypeU64, ArgTypeF32, ArgTypeU32, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 60, 64}
	kb := NewKB("qsa_idx_pool_k", 128, pcTypes, pcOffs)
	smemRed := kb.DeclareSharedF32(4)
	smemV := kb.DeclareSharedF32(128)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vFreq := kb.DeclareLocal(ir.TF32, kb.CF0)

	bi := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	count := kb.ArgU32(5)
	kb.If(kb.ULt(bi, count), func() {
		srcBuf := kb.ArgU64(0)
		dstBuf := kb.ArgU64(1)
		normWBuf := kb.ArgU64(2)
		basePos := kb.ArgU32(3)
		firstBlk := kb.ArgU32(4)
		eps := kb.ArgF32(6)
		neg2LnFB := kb.ArgF32(7)

		c128 := kb.U32(128)
		c512 := kb.U32(512)
		c64 := kb.U32(64)
		cfInv128 := kb.F32(1.0 / 128.0)

		// 1. Mean pool 4 consecutive raw K rows [bi*4 + 0..3]
		rawBase := kb.IAdd(kb.IMul(bi, c512), lid)
		s0 := kb.LoadF32(srcBuf, rawBase)
		s1 := kb.LoadF32(srcBuf, kb.IAdd(rawBase, c128))
		s2 := kb.LoadF32(srcBuf, kb.IAdd(rawBase, kb.U32(256)))
		s3 := kb.LoadF32(srcBuf, kb.IAdd(rawBase, kb.U32(384)))
		mean := kb.FMul(kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3)), kb.CFQuarter)

		// 2. RMSNorm
		subSq := kb.SubgroupFAdd(kb.FMul(mean, mean))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, subSq) })
		kb.WorkgroupBarrier()
		totSq := kb.FAdd(
			kb.FAdd(kb.LoadShared(smemRed, kb.C0), kb.LoadShared(smemRed, kb.C1)),
			kb.FAdd(kb.LoadShared(smemRed, kb.C2), kb.LoadShared(smemRed, kb.C3)),
		)
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), eps)))
		normed := kb.FMul(kb.FMul(mean, invRMS), kb.LoadF32(normWBuf, lid))
		kb.StoreShared(smemV, lid, normed)
		kb.WorkgroupBarrier()

		// 3. Partial NeoX RoPE (ropeDim = 64 -> half = 32) (+ optional YaRN / 3D M-RoPE) at pos = basePos + bi*4
		invFreqAddr := kb.ArgU64(9)
		mscalePC := kb.ArgF32(10)
		pos3DAddr := kb.ArgU64(12)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		dstBase := kb.IMul(kb.IAdd(firstBlk, bi), c128)
		kb.If(kb.ULt(lid, kb.C32), func() {
			pos := kb.IAdd(basePos, kb.Shl(bi, kb.C2))
			ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, kb.Shl(bi, kb.C2), lid, pos)
			kb.IfElse(kb.INeU64(invFreqAddr, kb.U64(0)), func() {
				kb.StoreLocal(vFreq, kb.LoadF32(invFreqAddr, lid))
			}, func() {
				kb.StoreLocal(vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lid), neg2LnFB)))
			})
			theta := kb.FMul(kb.U32ToF32(ropePos), kb.LoadLocal(vFreq))
			cRaw, sRaw := emitCosSinHighPrec(kb, theta)
			cv := kb.FMul(cRaw, mscale)
			sv := kb.FMul(sRaw, mscale)
			x0 := kb.LoadShared(smemV, lid)
			x1 := kb.LoadShared(smemV, kb.IAdd(lid, kb.C32))
			kb.StoreF32(dstBuf, kb.IAdd(dstBase, lid), kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv)))
			kb.StoreF32(dstBuf, kb.IAdd(dstBase, kb.IAdd(lid, kb.C32)), kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv)))
		})
		kb.If(kb.UGe(lid, c64), func() {
			kb.StoreF32(dstBuf, kb.IAdd(dstBase, lid), kb.LoadShared(smemV, lid))
		})
	})
	return kb.Build()
}

// QSAIdxNormQSpec computes in-place RMSNorm + NeoX partial RoPE(64) on IdxQ[t, h, 0..127],
// and optionally packs S8 + 4 F32 scales into DstAddr [T, 132 u32] when DstAddr != 0.
// Grid = (1, T, 1), local_size_x = 128.
func QSAIdxNormQSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeF32, ArgTypeU32,
		ArgTypeU64, ArgTypeF32, ArgTypeU32, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 60, 64}
	kb := NewKB("qsa_idx_norm_q", 128, pcTypes, pcOffs)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vFreq := kb.DeclareLocal(ir.TF32, kb.CF0)

	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	h := kb.Shr(lid, kb.C5) // 0..3

	count := kb.ArgU32(5)
	kb.If(kb.ULt(t, count), func() {
		qBuf := kb.ArgU64(0)
		normWBuf := kb.ArgU64(2)
		basePos := kb.ArgU32(3)
		eps := kb.ArgF32(6)
		neg2LnFB := kb.ArgF32(7)

		c64 := kb.U32(64)
		c96 := kb.U32(96)
		c128 := kb.U32(128)
		c512 := kb.U32(512)
		cfInv128 := kb.F32(1.0 / 128.0)

		qBase := kb.IAdd(kb.IMul(t, c512), kb.IMul(h, c128))
		d0 := lane
		d1 := kb.IAdd(lane, kb.C32)
		d2 := kb.IAdd(lane, c64)
		d3 := kb.IAdd(lane, c96)
		v0 := kb.LoadF32(qBuf, kb.IAdd(qBase, d0))
		v1 := kb.LoadF32(qBuf, kb.IAdd(qBase, d1))
		v2 := kb.LoadF32(qBuf, kb.IAdd(qBase, d2))
		v3 := kb.LoadF32(qBuf, kb.IAdd(qBase, d3))

		sq := kb.FMA(v0, v0, kb.FMA(v1, v1, kb.FMA(v2, v2, kb.FMul(v3, v3))))
		totSq := kb.SubgroupFAdd(sq)
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), eps)))

		x0 := kb.FMul(kb.FMul(v0, invRMS), kb.LoadF32(normWBuf, d0))
		x1 := kb.FMul(kb.FMul(v1, invRMS), kb.LoadF32(normWBuf, d1))
		x2 := kb.FMul(kb.FMul(v2, invRMS), kb.LoadF32(normWBuf, d2))
		x3 := kb.FMul(kb.FMul(v3, invRMS), kb.LoadF32(normWBuf, d3))

		pos := kb.IAdd(basePos, t)
		invFreqAddr := kb.ArgU64(9)
		mscalePC := kb.ArgF32(10)
		pos3DAddr := kb.ArgU64(12)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		kb.IfElse(kb.INeU64(invFreqAddr, kb.U64(0)), func() {
			kb.StoreLocal(vFreq, kb.LoadF32(invFreqAddr, lane))
		}, func() {
			kb.StoreLocal(vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), neg2LnFB)))
		})
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, t, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), kb.LoadLocal(vFreq))
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		r0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		r1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		dstAddr := kb.ArgU64(1)
		kb.IfElse(kb.INeU64(dstAddr, kb.U64(0)), func() {
			cf127 := kb.F32(127.0)
			cfNeg127 := kb.F32(-127.0)
			cfInv127 := kb.F32(1.0 / 127.0)
			cfTiny := kb.F32(1e-30)
			cFF := kb.U32(0xFF)
			c132 := kb.U32(132)
			c24 := kb.U32(24)
			maxLocal := kb.FMax(kb.FMax(kb.FAbs(r0), kb.FAbs(r1)), kb.FMax(kb.FAbs(x2), kb.FAbs(x3)))
			maxAbs := kb.SubgroupFMax(maxLocal)
			qSc := kb.FMul(maxAbs, cfInv127)
			invQSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			tokBaseU32 := kb.IMul(t, c132)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreF32(dstAddr, kb.IAdd(tokBaseU32, kb.IAdd(c128, h)), qSc)
			})
			packLane4 := func(vf ir.Val) ir.Val {
				qf := kb.FClamp(kb.Rndne(kb.FMul(vf, invQSc)), cfNeg127, cf127)
				b0 := kb.BitAnd(kb.BitcastU32(kb.F32ToS32(qf)), cFF)
				return kb.BitOr(
					kb.BitOr(b0, kb.Shl(kb.SubgroupShuffleXor(b0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(b0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(b0, kb.C3), c24)),
				)
			}
			p0 := packLane4(r0)
			p1 := packLane4(r1)
			p2 := packLane4(x2)
			p3 := packLane4(x3)
			kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
				hBase := kb.IAdd(tokBaseU32, kb.Shl(h, kb.C5))
				qLane := kb.Shr(lane, kb.C2)
				kb.StoreU32(dstAddr, kb.IAdd(hBase, qLane), p0)
				kb.StoreU32(dstAddr, kb.IAdd(hBase, kb.IAdd(qLane, kb.C8)), p1)
				kb.StoreU32(dstAddr, kb.IAdd(hBase, kb.IAdd(qLane, kb.C16)), p2)
				kb.StoreU32(dstAddr, kb.IAdd(hBase, kb.IAdd(qLane, c24)), p3)
			})
		}, func() {
			kb.StoreF32(qBuf, kb.IAdd(qBase, d0), r0)
			kb.StoreF32(qBuf, kb.IAdd(qBase, d1), r1)
			kb.StoreF32(qBuf, kb.IAdd(qBase, d2), x2)
			kb.StoreF32(qBuf, kb.IAdd(qBase, d3), x3)
		})
	})
	return kb.Build()
}

// PrefillQSANormRoPEKVSpec applies Q/K RMSNorm + partial NeoX RoPE(64) + coalesced 32-bit S8 KV cache write in ONE dispatch.
// Zero-LDS, zero-barrier 8-heads/WG design: Grid = (4, T, 1) (or (1, T, 1) with KVFlags&2), local_size_x = 256.
// Uses QSANormRoPEKVBatchPushConst.
func PrefillQSANormRoPEKVSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeF32, ArgTypeU32, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112}
	kb := NewKB("prefill_qsa_norm_rope_kv", 256, pcTypes, pcOffs)
	vVPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vFreq := kb.DeclareLocal(ir.TF32, kb.CF0)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7
	kvFlags := kb.ArgU32(15)
	skipQ := kb.INe(kb.BitAnd(kvFlags, kb.C2), kb.C0)
	c24 := kb.U32(24)
	c26 := kb.U32(26)
	h := kb.Select(skipQ, kb.IAdd(c24, subID), kb.IAdd(kb.Shl(wg, kb.C3), subID))

	kb.If(kb.ULt(h, c26), func() {
		qFullBuf := kb.ArgU64(0)
		kInBuf := kb.ArgU64(1)
		vInBuf := kb.ArgU64(2)
		qNormBuf := kb.ArgU64(3)
		kNormBuf := kb.ArgU64(4)
		kCacheU32 := kb.ArgU64(5)
		vCacheU32 := kb.ArgU64(6)
		kScBuf := kb.ArgU64(7)
		vScBuf := kb.ArgU64(8)
		basePos := kb.ArgU32(9)
		resCells := kb.ArgU32(10)

		pos := kb.IAdd(basePos, tok)
		slot := kb.UMod(pos, resCells)
		p2sAddr := kb.ArgU64(12)
		invFreqAddr := kb.ArgU64(13)
		mscalePC := kb.ArgF32(14)
		isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)

		kb.StoreLocal(vVPage, kb.Shr(slot, kb.C2))
		kb.If(kb.INeU64(p2sAddr, kb.U64(0)), func() {
			kb.StoreLocal(vVPage, kb.LoadU32(p2sAddr, kb.Shr(pos, kb.C2)))
		})
		vPage := kb.LoadLocal(vVPage)
		subCell := kb.BitAnd(pos, kb.C3)

		c64 := kb.U32(64)
		c256 := kb.U32(256)
		c512 := kb.U32(512)
		c12288 := kb.U32(24 * 512)
		cFF := kb.U32(0xFF)
		cfInv256 := kb.F32(1.0 / 256.0)
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfEps := kb.F32(1e-6)
		cfMinSc := kb.F32(1e-12)
		cfLogFreqStep := kb.F32(float32(math.Log(1e7) * (-2.0 / 64.0)))

		isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		packCol := kb.Shr(lane, kb.C2)

		quantPackStore := func(dstU32, baseU32, invSc ir.Val, vals [8]ir.Val) {
			for j := uint32(0); j < 8; j++ {
				scaled := kb.FMul(vals[j], invSc)
				adj := kb.Select(kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
				adj = kb.FClamp(adj, cfNeg127, cf127)
				q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToS32(adj)), cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
				)
				kb.If(isPackLeader, func() {
					kb.StoreU32(dstU32, kb.IAdd(baseU32, kb.IAdd(kb.U32(j*8), packCol)), pk)
				})
			}
		}

		kb.IfElse(kb.INeU64(invFreqAddr, kb.U64(0)), func() {
			kb.StoreLocal(vFreq, kb.LoadF32(invFreqAddr, lane))
		}, func() {
			kb.StoreLocal(vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), cfLogFreqStep)))
		})
		pos3DAddr := kb.ArgU64(16)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), kb.LoadLocal(vFreq))
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		kb.IfElse(kb.ULt(h, c24), func() {
			qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(h, c512))
			var v [8]ir.Val
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				v[j] = kb.LoadF32(qFullBuf, kb.IAdd(qBase, d))
				sq = kb.FMA(v[j], v[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(qNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(v[0], cv), kb.FMul(v[1], sv))
			r1 := kb.FAdd(kb.FMul(v[0], sv), kb.FMul(v[1], cv))
			v[0], v[1] = r0, r1
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), v[j])
			}
		}, func() {
			kvh := kb.ISub(h, c24)
			kvBase := kb.IAdd(kb.IMul(tok, c512), kb.IMul(kvh, c256))
			pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(vPage, kb.C1), kvh), kb.C2), subCell)
			flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
			cellHead := kb.Select(isPaged, pagedCH, flatCH)
			cacheU32Base := kb.IMul(cellHead, c64)

			// K: RMSNorm + RoPE + S8 quant + coalesced 32-bit store
			var kv [8]ir.Val
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				kv[j] = kb.LoadF32(kInBuf, kb.IAdd(kvBase, d))
				sq = kb.FMA(kv[j], kv[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(kNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(kv[0], cv), kb.FMul(kv[1], sv))
			r1 := kb.FAdd(kb.FMul(kv[0], sv), kb.FMul(kv[1], cv))
			kv[0], kv[1] = r0, r1
			kMax := kb.CF0
			for j := 0; j < 8; j++ {
				kMax = kb.FMax(kMax, kb.FAbs(kv[j]))
			}
			kScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(kMax), cf127), cfMinSc)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(kScBuf, cellHead, kScale) })
			quantPackStore(kCacheU32, cacheU32Base, kb.FDiv(kb.CF1, kScale), kv)

			// V: S8 quant + coalesced 32-bit store
			var vv [8]ir.Val
			vMax := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				vv[j] = kb.LoadF32(vInBuf, kb.IAdd(kvBase, d))
				vMax = kb.FMax(vMax, kb.FAbs(vv[j]))
			}
			vScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(vMax), cf127), cfMinSc)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(vScBuf, cellHead, vScale) })
			quantPackStore(vCacheU32, cacheU32Base, kb.FDiv(kb.CF1, vScale), vv)
		})
	})
	return kb.Build()
}

// QSAQuantPoolKS8Spec quantizes PooledKDev [count, 128] f32 -> [count, 36 u32] packed S8 + f32 scale (144 B/block).
// Grid = (count, 1, 1), local_size_x = 32. Uses QSAIdxPoolPushConst (SrcAddr=f32, DstAddr=s8+scale, Count=totalB).
func QSAQuantPoolKS8Spec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeF32, ArgTypeF32, ArgTypeU32, ArgTypeU64, ArgTypeF32, ArgTypeU32, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 60, 64}
	kb := NewKB("qsa_quant_pool_k_s8", 32, pcTypes, pcOffs)

	b := kb.WGIdX()
	lane := kb.SubLane()
	count := kb.ArgU32(5)
	kb.If(kb.ULt(b, count), func() {
		srcV4 := kb.ArgU64(0)
		dstAddr := kb.ArgU64(1)

		c24 := kb.U32(24)
		c36 := kb.U32(36)
		cFF := kb.U32(0xFF)
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfInv127 := kb.F32(1.0 / 127.0)
		cfTiny := kb.F32(1e-30)

		kv := kb.LoadVec4F32(srcV4, kb.IAdd(kb.Shl(b, kb.C5), lane))
		v0 := kb.Extract(kv, 0)
		v1 := kb.Extract(kv, 1)
		v2 := kb.Extract(kv, 2)
		v3 := kb.Extract(kv, 3)
		maxLocal := kb.FMax(kb.FMax(kb.FAbs(v0), kb.FAbs(v1)), kb.FMax(kb.FAbs(v2), kb.FAbs(v3)))
		maxAbs := kb.SubgroupFMax(maxLocal)
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)

		dstBase := kb.IMul(b, c36)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(dstAddr, kb.IAdd(dstBase, kb.C32), sc)
		})
		toByte := func(vf ir.Val) ir.Val {
			qf := kb.FClamp(kb.Rndne(kb.FMul(vf, invSc)), cfNeg127, cf127)
			return kb.BitAnd(kb.BitcastU32(kb.F32ToS32(qf)), cFF)
		}
		pk := kb.BitOr(
			kb.BitOr(toByte(v0), kb.Shl(toByte(v1), kb.C8)),
			kb.BitOr(kb.Shl(toByte(v2), kb.C16), kb.Shl(toByte(v3), c24)),
		)
		kb.StoreU32(dstAddr, kb.IAdd(dstBase, lane), pk)
	})
	return kb.Build()
}

// QSAPrefillAttnV5Spec is an 8-wave (256-thread) B_kv=64 register-Q, bank-conflict-free, zero-smemC QSA Attention kernel.
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s). Uses QSAAttentionBatchPushConst.
func QSAPrefillAttnV5Spec() rdna4.KernelSpec {
	return BuildQSAPrefillAttnV5RawSpec("qsa_prefill_attn_v5", false)
}

// QSAPrefillAttnV5RotSpec is the 396-TOPS INT8-WMMA Prefill Attention kernel operating in RHT256-rotated
// space for SealKV (Q is pre-rotated in SealPrep; inverse RHT256 applied to normalized O in epilogue).
func QSAPrefillAttnV5RotSpec() rdna4.KernelSpec {
	return BuildQSAPrefillAttnV5RawSpec("qsa_prefill_attn_v5_rot", true)
}

func qsaPrefillAttnV5Spec(name string, isRotated bool) rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112, 120}
	kb := NewKB(name, 256, pcTypes, pcOffs)

	// LDS = 16,896 (KV 64x66) + 3,072 (atomic S32 smemLog 12x64) + 1,152 (P 16x18) + 384 (Sc 96) = 21,504 B
	smemKV := kb.DeclareSharedU32(64 * 66)
	smemLog := kb.DeclareSharedU32(12 * 64)
	smemP := kb.DeclareSharedU32(16 * 18)
	smemSc := kb.DeclareSharedF32(96)

	vCV4Base := kb.DeclareLocal(ir.TU32, kb.C0)
	vJValid := kb.DeclareLocal(ir.TU32, kb.C0)
	vIsSys := kb.DeclareLocal(ir.TU32, kb.C0)
	vVPageTmp := kb.DeclareLocal(ir.TU32, kb.C0)
	vChTmp := kb.DeclareLocal(ir.TU32, kb.C0)
	vSysTmp := kb.DeclareLocal(ir.TU32, kb.C0)
	vSlotTmp := kb.DeclareLocal(ir.TU32, kb.C0)
	vKScN := kb.DeclareLocal(ir.TF32, kb.CF0)
	vVScN := kb.DeclareLocal(ir.TF32, kb.CF0)
	vEffBuf0 := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffBuf1 := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffBuf2 := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vSysKBase := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vSysVBase := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vSysKScBase := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vSysVScBase := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vP2StageAddr := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vSysDirAddr := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffPageTmp := kb.DeclareLocal(ir.TU32, kb.C0)
	vSysInfoTmp := kb.DeclareLocal(ir.TU32, kb.C0)

	var vAcc [2][8]ir.LocalVar
	for g := 0; g < 2; g++ {
		for k := 0; k < 8; k++ {
			vAcc[g][k] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qFullAddr := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selBuf := kb.ArgU64(5)
	widthsBuf := kb.ArgU64(6)
	outAddr := kb.ArgU64(7)
	outScBuf := kb.ArgU64(17)
	selStride := kb.ArgU32(8)
	padMode := kb.ArgU32(9)
	outIsF16 := kb.IEq(padMode, kb.C1)
	outIsS8 := kb.IEq(padMode, kb.C2)
	p2sAddr := kb.ArgU64(10)
	kvFlags := kb.ArgU32(11)
	sysKAddr := kb.ArgU64(13)
	sysVAddr := kb.ArgU64(14)
	sysKScAddr := kb.ArgU64(15)
	sysVScAddr := kb.ArgU64(16)

	cU64Zero := kb.U64(0)
	cInvalidSlot := kb.U32(0xFFFFFFFF)
	cSegShift := kb.U32(KVSysSegShift)
	cSegMask := kb.U32(KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysKAddr, cU64Zero)
	isSysSeg := kb.INe(kb.BitAnd(kvFlags, kb.C8), kb.C0)
	isCompactStage := kb.INe(kb.BitAnd(kvFlags, kb.C16), kb.C0)
	kb.StoreLocal(vSysKBase, sysKAddr)
	kb.StoreLocal(vSysVBase, sysVAddr)
	kb.StoreLocal(vSysKScBase, sysKScAddr)
	kb.StoreLocal(vSysVScBase, sysVScAddr)
	kb.StoreLocal(vP2StageAddr, cU64Zero)
	kb.StoreLocal(vSysDirAddr, sysKAddr)
	kb.If(isCompactStage, func() {
		kb.StoreLocal(vSysKBase, kb.LoadU64(sysKAddr, kb.C0))
		kb.StoreLocal(vSysVBase, kb.LoadU64(sysKAddr, kb.C1))
		kb.StoreLocal(vSysKScBase, kb.LoadU64(sysKAddr, kb.C2))
		kb.StoreLocal(vSysVScBase, kb.LoadU64(sysKAddr, kb.C3))
		kb.StoreLocal(vP2StageAddr, kb.LoadU64(sysKAddr, kb.C4))
		kb.StoreLocal(vSysDirAddr, kb.LoadU64(sysKAddr, kb.C5))
	})
	effSysK := kb.LoadLocal(vSysKBase)
	effSysV := kb.LoadLocal(vSysVBase)
	effSysKSc := kb.LoadLocal(vSysKScBase)
	effSysVSc := kb.LoadLocal(vSysVScBase)
	p2StageAddr := kb.LoadLocal(vP2StageAddr)
	sysDirAddr := kb.LoadLocal(vSysDirAddr)
	isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)

	resolveCellHead := func(slot ir.Val) (ir.Val, ir.Val) {
		logPage := kb.Shr(slot, kb.C2)
		kb.StoreLocal(vVPageTmp, logPage)
		kb.If(hasP2S, func() {
			kb.StoreLocal(vVPageTmp, kb.LoadU32(p2sAddr, logPage))
		})
		vp := kb.LoadLocal(vVPageTmp)
		if isRotated {
			isStg2 := kb.LogAnd(hasSys, kb.INe(kb.BitAnd(vp, kb.U32(0x80000000)), kb.C0))
			effPage := kb.BitAnd(vp, kb.U32(0x7FFFFFFF))
			sysInfo := kb.Select(isStg2, kb.C1, kb.C0)
			pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))
			return pagedCH, sysInfo
		}
		isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
		kb.StoreLocal(vEffPageTmp, vp)
		kb.StoreLocal(vSysInfoTmp, kb.C0)
		kb.If(isSys, func() {
			kb.IfElse(isCompactStage, func() {
				stSlot := kb.LoadU32(p2StageAddr, logPage)
				inStage := kb.INe(stSlot, cInvalidSlot)
				kb.StoreLocal(vEffPageTmp, kb.Select(inStage, stSlot, kb.BitAnd(logPage, cSegMask)))
				kb.StoreLocal(vSysInfoTmp, kb.Select(inStage, kb.C1, kb.BitOr(kb.Shl(kb.Shr(logPage, cSegShift), kb.C2), kb.C2)))
			}, func() {
				kb.StoreLocal(vEffPageTmp, kb.Select(isSysSeg, kb.BitAnd(logPage, cSegMask), logPage))
				kb.StoreLocal(vSysInfoTmp, kb.Select(isSysSeg, kb.BitOr(kb.Shl(kb.Shr(logPage, cSegShift), kb.C2), kb.C2), kb.C1))
			})
		})
		effPage := kb.LoadLocal(vEffPageTmp)
		sysInfo := kb.LoadLocal(vSysInfoTmp)
		pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))
		flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		return kb.Select(isPaged, pagedCH, flatCH), sysInfo
	}
	resolveKScVSc := func(sysInfo ir.Val) (ir.Val, ir.Val, ir.Val) {
		isSys := kb.INe(sysInfo, kb.C0)
		useSeg := kb.IEq(kb.BitAnd(sysInfo, kb.C3), kb.C2)
		kb.StoreLocal(vEffBuf0, kb.Select(isSys, effSysK, kCacheAddr))
		kb.StoreLocal(vEffBuf1, kb.Select(isSys, effSysKSc, kScAddr))
		kb.StoreLocal(vEffBuf2, kb.Select(isSys, effSysVSc, vScAddr))
		kb.If(useSeg, func() {
			dirBase := kb.Shl(kb.Shr(sysInfo, kb.C2), kb.C2)
			kb.StoreLocal(vEffBuf0, kb.LoadU64(sysDirAddr, dirBase))
			kb.StoreLocal(vEffBuf1, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C2)))
			kb.StoreLocal(vEffBuf2, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C3)))
		})
		return kb.LoadLocal(vEffBuf0), kb.LoadLocal(vEffBuf1), kb.LoadLocal(vEffBuf2)
	}
	resolveV := func(sysInfo ir.Val) ir.Val {
		isSys := kb.INe(sysInfo, kb.C0)
		useSeg := kb.IEq(kb.BitAnd(sysInfo, kb.C3), kb.C2)
		kb.StoreLocal(vEffBuf0, kb.Select(isSys, effSysV, vCacheAddr))
		kb.If(useSeg, func() {
			dirBase := kb.Shl(kb.Shr(sysInfo, kb.C2), kb.C2)
			kb.StoreLocal(vEffBuf0, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C1)))
		})
		return kb.LoadLocal(vEffBuf0)
	}

	c12 := kb.U32(12)
	c15 := kb.U32(15)
	c18 := kb.U32(18)
	c24 := kb.U32(24)
	c31 := kb.U32(31)
	c48 := kb.U32(48)
	c64 := kb.U32(64)
	c65 := kb.U32(65)
	c66 := kb.U32(66)
	c72 := kb.U32(72)
	c80 := kb.U32(80)
	c256 := kb.U32(256)
	c384 := kb.U32(384)
	c512 := kb.U32(512)
	c768 := kb.U32(768)
	c1536 := kb.U32(1536)
	c3072 := kb.U32(3072)
	cFF := kb.U32(0xFF)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfInv127 := kb.F32(1.0 / 127.0)
	cf255 := kb.F32(255.0)
	cfInv255 := kb.F32(1.0 / 255.0)
	cfTiny := kb.F32(1e-30)
	cfScaleLog2 := kb.F32(float32(math.Log2E / math.Sqrt(256.0)))
	cfNegInf := kb.F32(-3.4028234e38)

	kb.If(kb.ULt(lid, kb.C16), func() {
		kb.If(kb.UGe(lid, c12), func() {
			kb.StoreShared(smemSc, lid, kb.CF0)
		})
		kb.StoreShared(smemSc, kb.IAdd(kb.C16, lid), cfNegInf)
		kb.StoreShared(smemSc, kb.IAdd(kb.C32, lid), kb.CF0)
	})
	kb.If(kb.ULt(lid, c72), func() {
		kb.StoreShared(smemP, kb.IAdd(kb.U32(12*18), lid), kb.C0)
	})
	qPadRow := kb.IAdd(c12, kb.Shr(lid, kb.C6))
	qPadCol := kb.BitAnd(lid, kb.U32(63))
	kb.StoreShared(smemKV, kb.IAdd(kb.IMul(qPadRow, c66), qPadCol), kb.C0)
	kb.StoreShared(smemLog, lid, kb.C0)
	kb.StoreShared(smemLog, kb.IAdd(lid, c256), kb.C0)
	kb.StoreShared(smemLog, kb.IAdd(lid, c512), kb.C0)

	// Coalesced LoadVec4F32NT Q load & S8 quant into smemKV[0..11, 0..63]
	qTokV4Base := kb.IMul(tok, c3072)
	kvhQStart := kb.IMul(kvh, c12)
	kb.If(kb.ULt(subID, kb.C6), func() {
		for hi := uint32(0); hi < 2; hi++ {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), kb.U32(hi))
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadV4Base := kb.IAdd(qTokV4Base, kb.Shl(qh, kb.C7))
			v0 := kb.LoadVec4F32NT(qFullAddr, kb.IAdd(qHeadV4Base, lane))
			v1 := kb.LoadVec4F32NT(qFullAddr, kb.IAdd(qHeadV4Base, kb.IAdd(lane, kb.C32)))
			var qVals [8]ir.Val
			maxPart := kb.CF0
			for j := uint32(0); j < 4; j++ {
				qVals[j] = kb.Extract(v0, j)
				maxPart = kb.FMax(maxPart, kb.FAbs(qVals[j]))
				qVals[4+j] = kb.Extract(v1, j)
				maxPart = kb.FMax(maxPart, kb.FAbs(qVals[4+j]))
			}
			maxAbs := kb.SubgroupFMax(maxPart)
			qSc := kb.FMul(kb.FMul(maxAbs, cfInv127), cfScaleLog2)
			invQSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smemSc, hLocal, qSc)
			})
			pack4 := func(a0, a1, a2, a3 ir.Val) ir.Val {
				toByte := func(vf ir.Val) ir.Val {
					qF := kb.FClamp(kb.Rndne(kb.FMul(vf, invQSc)), cfNeg127, cf127)
					return kb.BitAnd(kb.BitcastU32(kb.F32ToS32(qF)), cFF)
				}
				return kb.BitOr(
					kb.BitOr(toByte(a0), kb.Shl(toByte(a1), kb.C8)),
					kb.BitOr(kb.Shl(toByte(a2), kb.C16), kb.Shl(toByte(a3), c24)),
				)
			}
			rowBase := kb.IMul(hLocal, c66)
			kb.StoreShared(smemKV, kb.IAdd(rowBase, lane), pack4(qVals[0], qVals[1], qVals[2], qVals[3]))
			kb.StoreShared(smemKV, kb.IAdd(rowBase, kb.IAdd(lane, kb.C32)), pack4(qVals[4], qVals[5], qVals[6], qVals[7]))
		}
	})
	kb.WorkgroupBarrier()

	// Each wave loads 8 1-term S8 Q matrices
	subKV := kb.Shr(subID, kb.C1)      // 0..3
	subHalf := kb.BitAnd(subID, kb.C1) // 0..1
	subKOff := kb.Shl(subHalf, kb.C5)  // 0 or 32 u32s
	var mQHi [8]ir.Val
	for ks := uint32(0); ks < 8; ks++ {
		off := kb.IAdd(subKOff, kb.U32(ks*4))
		mQHi[ks] = kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemKV, off, c66, ir.WMMARowMajor)
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	tokJ := kb.Shr(lid, kb.C2)           // 0..63
	colPart := kb.BitAnd(lid, kb.C3)     // 0..3
	colU32Base := kb.Shl(colPart, kb.C2) // 0, 4, 8, 12
	smKVBase := kb.IAdd(kb.IMul(tokJ, c66), colU32Base)
	smKScSlot := kb.IAdd(kb.IMul(tokJ, c66), c64)
	smVScSlot := kb.IAdd(kb.IMul(tokJ, c66), c65)
	isTokLeader := kb.IEq(colPart, kb.C0)
	laneGrpBase := kb.BitAnd(lane, kb.U32(0xFFFFFFFC))

	resolveLeaderBroadcast := func(siSafe ir.Val) (ir.Val, ir.Val) {
		kb.If(isTokLeader, func() {
			sl := kb.LoadU32NT(selBuf, kb.IAdd(selBase, siSafe))
			ch, sysInfo := resolveCellHead(sl)
			kb.StoreLocal(vChTmp, ch)
			kb.StoreLocal(vSysTmp, sysInfo)
		})
		chB := kb.SubgroupShuffle(kb.LoadLocal(vChTmp), laneGrpBase)
		sysB := kb.SubgroupShuffle(kb.LoadLocal(vSysTmp), laneGrpBase)
		return chB, sysB
	}

	subKVRowOff := kb.IMul(kb.Shl(subKV, kb.C4), c66)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 or 8
	isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
	packCol := kb.Shr(lane, kb.C2)
	j64Wave := kb.IAdd(kb.Shl(subKV, kb.C4), rnLane)

	// Preload b0 = 0 K + scales ONCE before the double-pumped K<->V loop
	kb.If(kb.UGt(width, kb.C0), func() {
		jValid0 := kb.ULt(tokJ, width)
		siSafe0 := kb.Select(jValid0, tokJ, kb.C0)
		ch0, sysInfo0 := resolveLeaderBroadcast(siSafe0)
		kCacheV40, kScBuf0, vScBuf0 := resolveKScVSc(sysInfo0)
		kb.If(isTokLeader, func() {
			kSc0 := kb.Select(jValid0, kb.LoadF32(kScBuf0, ch0), kb.CF0)
			vSc0 := kb.Select(jValid0, kb.LoadF32(vScBuf0, ch0), kb.CF0)
			kb.StoreShared(smemKV, smKScSlot, kb.F32ToU32Bits(kSc0))
			kb.StoreShared(smemKV, smVScSlot, kb.F32ToU32Bits(vSc0))
		})
		cV40 := kb.IAdd(kb.Shl(ch0, kb.C4), colPart)
		kb.StoreLocal(vCV4Base, cV40)
		kb.StoreLocal(vJValid, kb.Select(jValid0, kb.C1, kb.C0))
		kb.StoreLocal(vIsSys, sysInfo0)
		for v4i := uint32(0); v4i < 4; v4i++ {
			kv4 := kb.LoadVec4U32(kCacheV40, kb.IAdd(cV40, kb.U32(v4i*4)))
			for wi := uint32(0); wi < 4; wi++ {
				kw := kb.Extract(kv4, wi)
				kb.StoreShared(smemKV, kb.IAdd(smKVBase, kb.U32(v4i*16+wi)), kb.Select(jValid0, kw, kb.C0))
			}
		}
		kb.WorkgroupBarrier()
	})

	kb.ForU32(kb.C0, width, c64, func(b0 ir.Val) {
		cV4Base := kb.LoadLocal(vCV4Base)
		jValid := kb.INe(kb.LoadLocal(vJValid), kb.C0)
		vCacheV4Cur := resolveV(kb.LoadLocal(vIsSys))

		// 1. Overlap V prefetch with 8 Q.K WMMAs
		var vPref [4]ir.Val
		for v4i := uint32(0); v4i < 4; v4i++ {
			vPref[v4i] = kb.LoadVec4U32(vCacheV4Cur, kb.IAdd(cV4Base, kb.U32(v4i*4)))
		}
		accHi := kb.WMMAZero(ir.TMatC_S32)
		for ks := uint32(0); ks < 8; ks++ {
			mB := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemKV, kb.IAdd(subKVRowOff, kb.IAdd(subKOff, kb.U32(ks*4))), c66, ir.WMMAColMajor)
			accHi = kb.WMMAMulAdd(mQHi[ks], mB, accHi)
		}
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.U32(e))
			kb.If(kb.ULt(h, c12), func() {
				kb.AtomicAddSharedU32(smemLog, kb.IAdd(kb.Shl(h, kb.C6), j64Wave), kb.BitcastU32(kb.WMMAExtract(accHi, e)))
			})
		}
		kb.WorkgroupBarrier()

		// 2. Commit prefetched V into smemKV + overlap next slotN prefetch with Softmax
		for v4i := uint32(0); v4i < 4; v4i++ {
			for wi := uint32(0); wi < 4; wi++ {
				vw := kb.Extract(vPref[v4i], wi)
				kb.StoreShared(smemKV, kb.IAdd(smKVBase, kb.U32(v4i*16+wi)), kb.Select(jValid, vw, kb.C0))
			}
		}
		bNext := kb.IAdd(b0, c64)
		hasNext := kb.ULt(bNext, width)
		siN := kb.IAdd(bNext, tokJ)
		jValidN := kb.ULt(siN, width)
		siSafeN := kb.Select(jValidN, siN, kb.C0)
		kb.If(isTokLeader, func() {
			kb.StoreLocal(vSlotTmp, kb.LoadU32NT(selBuf, kb.IAdd(selBase, siSafeN)))
		})
		kb.If(kb.ULt(subID, kb.C6), func() {
			row0Off := kb.IMul(lane, c66)
			row1Off := kb.IMul(kb.IAdd(lane, kb.C32), c66)
			kSc0 := kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(row0Off, c64)))
			kSc1 := kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(row1Off, c64)))
			vSc0 := kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(row0Off, c65)))
			vSc1 := kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(row1Off, c65)))
			ok0 := kb.ULt(kb.IAdd(b0, lane), width)
			ok1 := kb.ULt(kb.IAdd(b0, kb.IAdd(lane, kb.C32)), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.U32(hi))
				qScH := kb.LoadShared(smemSc, h)
				hLogBase := kb.Shl(h, kb.C6)
				idx0 := kb.IAdd(hLogBase, lane)
				idx1 := kb.IAdd(hLogBase, kb.IAdd(lane, kb.C32))
				s0 := kb.S32ToF32(kb.BitcastS32(kb.LoadShared(smemLog, idx0)))
				s1 := kb.S32ToF32(kb.BitcastS32(kb.LoadShared(smemLog, idx1)))
				lv0 := kb.Select(ok0, kb.FMul(s0, kb.FMul(qScH, kSc0)), cfNegInf)
				lv1 := kb.Select(ok1, kb.FMul(s1, kb.FMul(qScH, kSc1)), cfNegInf)
				oldM := kb.LoadShared(smemSc, kb.IAdd(kb.C16, h))
				oldL := kb.LoadShared(smemSc, kb.IAdd(kb.C32, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(kb.FMax(lv0, lv1)))
				alpha := kb.Exp2(kb.FSub(oldM, newM))
				p0 := kb.Select(ok0, kb.Exp2(kb.FSub(lv0, newM)), kb.CF0)
				p1 := kb.Select(ok1, kb.Exp2(kb.FSub(lv1, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(kb.FAdd(p0, p1)))
				pv0 := kb.FMul(p0, vSc0)
				pv1 := kb.FMul(p1, vSc1)
				pvMax0 := kb.SubgroupFMax(pv0)
				pvMax1 := kb.SubgroupFMax(pv1)
				pvScale0 := kb.FMul(pvMax0, cfInv255)
				pvScale1 := kb.FMul(pvMax1, cfInv255)
				invPV0 := kb.Select(kb.FGt(pvMax0, cfTiny), kb.FDiv(cf255, pvMax0), kb.CF0)
				invPV1 := kb.Select(kb.FGt(pvMax1, cfTiny), kb.FDiv(cf255, pvMax1), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemSc, kb.IAdd(kb.C16, h), newM)
					kb.StoreShared(smemSc, kb.IAdd(kb.C32, h), newL)
					kb.StoreShared(smemSc, kb.IAdd(c48, h), alpha)
					kb.StoreShared(smemSc, kb.IAdd(c64, h), pvScale0)
					kb.StoreShared(smemSc, kb.IAdd(c80, h), pvScale1)
				})
				hPBase := kb.IMul(h, c18)
				packPV := func(pv, invPV, pColOff ir.Val) {
					qf := kb.FClamp(kb.Rndne(kb.FMul(pv, invPV)), kb.CF0, cf255)
					q0 := kb.BitAnd(kb.F32ToU32(qf), cFF)
					pk := kb.BitOr(
						kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
						kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
					)
					kb.If(isPackLeader, func() {
						kb.StoreShared(smemP, kb.IAdd(hPBase, kb.IAdd(pColOff, packCol)), pk)
					})
				}
				packPV(pv0, invPV0, kb.C0)
				packPV(pv1, invPV1, kb.C8)
			}
		})
		kb.WorkgroupBarrier()

		// 3. Overlap next b0+64 K prefetch + P.V U8xS8 WMMA
		kb.If(isTokLeader, func() {
			chL, sysInfoL := resolveCellHead(kb.LoadLocal(vSlotTmp))
			kb.StoreLocal(vChTmp, chL)
			kb.StoreLocal(vSysTmp, sysInfoL)
		})
		chN := kb.SubgroupShuffle(kb.LoadLocal(vChTmp), laneGrpBase)
		sysInfoN := kb.SubgroupShuffle(kb.LoadLocal(vSysTmp), laneGrpBase)
		kCacheV4N, kScBufN, vScBufN := resolveKScVSc(sysInfoN)
		cV4N := kb.IAdd(kb.Shl(chN, kb.C4), colPart)
		var kPref [4]ir.Val
		for v4i := uint32(0); v4i < 4; v4i++ {
			kPref[v4i] = kb.LoadVec4U32(kCacheV4N, kb.IAdd(cV4N, kb.U32(v4i*4)))
		}
		kb.If(isTokLeader, func() {
			kb.StoreLocal(vKScN, kb.Select(jValidN, kb.LoadF32(kScBufN, chN), kb.CF0))
			kb.StoreLocal(vVScN, kb.Select(jValidN, kb.LoadF32(vScBufN, chN), kb.CF0))
		})

		for half := uint32(0); half < 2; half++ {
			for g := uint32(0); g < 2; g++ {
				dU32Off := kb.IAdd(kb.Shl(subID, kb.C3), kb.U32(g*4))
				pvAcc := kb.WMMAZero(ir.TMatC_S32)
				for ks := uint32(0); ks < 2; ks++ {
					mA := kb.WMMALoadSharedU32AsS8(ir.TMatA_U8, smemP, kb.U32((half*2+ks)*4), c18, ir.WMMARowMajor)
					mB := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemKV, kb.IAdd(kb.U32((half*2+ks)*16*66), dU32Off), c66, ir.WMMARowMajor)
					pvAcc = kb.WMMAMulAdd(mA, mB, pvAcc)
				}
				for e := uint32(0); e < 8; e++ {
					h := kb.IAdd(rmBase, kb.U32(e))
					hSafe := kb.Select(kb.ULt(h, c12), h, kb.C0)
					sVal := kb.S32ToF32(kb.WMMAExtract(pvAcc, e))
					curA := kb.LoadLocal(vAcc[g][e])
					if half == 0 {
						al := kb.LoadShared(smemSc, kb.IAdd(c48, hSafe))
						pv0 := kb.LoadShared(smemSc, kb.IAdd(c64, hSafe))
						kb.StoreLocal(vAcc[g][e], kb.FMA(sVal, pv0, kb.FMul(curA, al)))
					} else {
						pv1 := kb.LoadShared(smemSc, kb.IAdd(c80, hSafe))
						kb.StoreLocal(vAcc[g][e], kb.FMA(sVal, pv1, curA))
					}
				}
			}
		}

		// Commit already-prefetched next K + scales into smemKV + clear dead smemLog
		kb.If(hasNext, func() {
			kb.StoreShared(smemLog, lid, kb.C0)
			kb.StoreShared(smemLog, kb.IAdd(lid, c256), kb.C0)
			kb.StoreShared(smemLog, kb.IAdd(lid, c512), kb.C0)
			kb.WorkgroupBarrier()
			kb.If(isTokLeader, func() {
				kb.StoreShared(smemKV, smKScSlot, kb.F32ToU32Bits(kb.LoadLocal(vKScN)))
				kb.StoreShared(smemKV, smVScSlot, kb.F32ToU32Bits(kb.LoadLocal(vVScN)))
			})
			for v4i := uint32(0); v4i < 4; v4i++ {
				for wi := uint32(0); wi < 4; wi++ {
					kw := kb.Extract(kPref[v4i], wi)
					kb.StoreShared(smemKV, kb.IAdd(smKVBase, kb.U32(v4i*16+wi)), kb.Select(jValidN, kw, kb.C0))
				}
			}
			kb.StoreLocal(vCV4Base, cV4N)
			kb.StoreLocal(vJValid, kb.Select(jValidN, kb.C1, kb.C0))
			kb.StoreLocal(vIsSys, sysInfoN)
			kb.WorkgroupBarrier()
		})
	})

	// Epilogue: stage 12x256 normalized outputs in dead smemKV
	kb.WorkgroupBarrier()
	var invLArr [8]ir.Val
	for e := uint32(0); e < 8; e++ {
		h := kb.IAdd(rmBase, kb.U32(e))
		hSafe := kb.Select(kb.ULt(h, c12), h, kb.C0)
		invLArr[e] = kb.FDiv(kb.CF1, kb.LoadShared(smemSc, kb.IAdd(kb.C32, hSafe)))
	}
	for g := uint32(0); g < 2; g++ {
		dTileBase := kb.IAdd(kb.Shl(subID, kb.C5), kb.U32(g*16))
		d := kb.IAdd(dTileBase, rnLane)
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.U32(e))
			kb.If(kb.ULt(h, c12), func() {
				normA := kb.FMul(kb.LoadLocal(vAcc[g][e]), invLArr[e])
				kb.StoreShared(smemKV, kb.IAdd(kb.Shl(h, kb.C8), d), kb.F32ToU32Bits(normA))
			})
		}
	}
	kb.WorkgroupBarrier()
	if isRotated {
		kb.If(kb.ULt(subID, kb.C6), func() {
			kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
				hLocal := kb.IAdd(kb.Shl(subID, kb.C1), hi)
				hBase := kb.Shl(hLocal, kb.C8)
				var rv [8]ir.Val
				for j := uint32(0); j < 8; j++ {
					rv[j] = kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(hBase, kb.IAdd(lane, kb.U32(j*32)))))
				}
				unrot := emitSealRHT256Inv(kb, lane, rv)
				for j := uint32(0); j < 8; j++ {
					kb.StoreShared(smemKV, kb.IAdd(hBase, kb.IAdd(lane, kb.U32(j*32))), kb.F32ToU32Bits(unrot[j]))
				}
			})
		})
		kb.WorkgroupBarrier()
	}

	outTokV8Base := kb.IMul(tok, c768)
	outTokV4Base := kb.IMul(tok, c1536)
	for iter := uint32(0); iter < 2; iter++ {
		v8Idx := kb.IAdd(kb.U32(iter*256), lid)
		kb.If(kb.ULt(v8Idx, c384), func() {
			h := kb.Shr(v8Idx, kb.C5)    // 0..11
			dV8 := kb.BitAnd(v8Idx, c31) // 0..31
			qh := kb.IAdd(kvhQStart, h)
			gBaseV4 := kb.IAdd(qTokV4Base, kb.IAdd(kb.Shl(qh, kb.C7), kb.IAdd(c64, kb.Shl(dV8, kb.C1))))
			g0 := kb.LoadVec4F32NT(qFullAddr, gBaseV4)
			g1 := kb.LoadVec4F32NT(qFullAddr, kb.IAdd(gBaseV4, kb.C1))
			smBase := kb.IAdd(kb.Shl(h, kb.C8), kb.Shl(dV8, kb.C3))
			var o [8]ir.Val
			for j := uint32(0); j < 4; j++ {
				a0 := kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(smBase, kb.U32(j))))
				a1 := kb.U32BitsToF32(kb.LoadShared(smemKV, kb.IAdd(smBase, kb.U32(4+j))))
				o[j] = kb.FMul(a0, kb.Sigmoid(kb.Extract(g0, j)))
				o[4+j] = kb.FMul(a1, kb.Sigmoid(kb.Extract(g1, j)))
			}
			kb.IfElse(outIsS8, func() {
				var f [8]ir.Val
				for wi := 0; wi < 4; wi++ {
					pk := kb.PackHalf2x16(o[wi*2+0], o[wi*2+1])
					f[wi*2+0] = kb.UnpackFP16Low(pk)
					f[wi*2+1] = kb.UnpackFP16High(pk)
				}
				m0 := kb.FMax(kb.FMax(kb.FAbs(f[0]), kb.FAbs(f[1])), kb.FMax(kb.FAbs(f[2]), kb.FAbs(f[3])))
				m1 := kb.FMax(kb.FMax(kb.FAbs(f[4]), kb.FAbs(f[5])), kb.FMax(kb.FAbs(f[6]), kb.FAbs(f[7])))
				maxAbs := kb.SubgroupFMax(kb.FMax(m0, m1))
				sc := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				kb.If(kb.IEq(dV8, kb.C0), func() {
					kb.StoreF32(outScBuf, kb.IAdd(kb.IMul(tok, c24), qh), sc)
				})
				pk0 := kb.Pack4S32ToS8U32(
					kb.F32ToClampedS8(kb.FMul(f[0], invSc), cfNeg127, cf127),
					kb.F32ToClampedS8(kb.FMul(f[1], invSc), cfNeg127, cf127),
					kb.F32ToClampedS8(kb.FMul(f[2], invSc), cfNeg127, cf127),
					kb.F32ToClampedS8(kb.FMul(f[3], invSc), cfNeg127, cf127),
				)
				pk1 := kb.Pack4S32ToS8U32(
					kb.F32ToClampedS8(kb.FMul(f[4], invSc), cfNeg127, cf127),
					kb.F32ToClampedS8(kb.FMul(f[5], invSc), cfNeg127, cf127),
					kb.F32ToClampedS8(kb.FMul(f[6], invSc), cfNeg127, cf127),
					kb.F32ToClampedS8(kb.FMul(f[7], invSc), cfNeg127, cf127),
				)
				s8Off := kb.IAdd(outTokV4Base, kb.IAdd(kb.Shl(qh, kb.C6), kb.Shl(dV8, kb.C1)))
				kb.StoreU32(outAddr, s8Off, pk0)
				kb.StoreU32(outAddr, kb.IAdd(s8Off, kb.C1), pk1)
			}, func() {
				kb.IfElse(outIsF16, func() {
					p0 := kb.PackHalf2x16(o[0], o[1])
					p1 := kb.PackHalf2x16(o[2], o[3])
					p2 := kb.PackHalf2x16(o[4], o[5])
					p3 := kb.PackHalf2x16(o[6], o[7])
					v4 := kb.ConstructVec4U32(p0, p1, p2, p3)
					kb.StoreVec4U32NT(outAddr, kb.IAdd(outTokV8Base, kb.IAdd(kb.Shl(qh, kb.C5), dV8)), v4)
				}, func() {
					vf0 := kb.ConstructVec4F32(o[0], o[1], o[2], o[3])
					vf1 := kb.ConstructVec4F32(o[4], o[5], o[6], o[7])
					outV4Idx := kb.IAdd(outTokV4Base, kb.IAdd(kb.Shl(qh, kb.C6), kb.Shl(dV8, kb.C1)))
					kb.StoreVec4F32NT(outAddr, outV4Idx, vf0)
					kb.StoreVec4F32NT(outAddr, kb.IAdd(outV4Idx, kb.C1), vf1)
				})
			})
		})
	}
	return kb.Build()
}

// QSABlockScorerCoopV2Spec computes 128x64 FP16-output QSA Indexer Block Scores with FP16 WMMA.
// Grid = (ceil(nBlocks/64), ceil(T/128), 1), local_size_x = 256. Uses QSAScorerPushConst.
func QSABlockScorerCoopV2Spec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_block_scorer_coop_v2", 256, pcTypes, pcOffs)

	smemK := kb.DeclareSharedU32(64 * 68)
	smemQ := kb.DeclareSharedU32(128 * 20)

	var accSc [2][2][8]ir.LocalVar
	var vC [2][2]ir.LocalVar
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 2; tn++ {
			vC[tm][tn] = kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))
			for e := 0; e < 8; e++ {
				accSc[tm][tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
			}
		}
	}

	wgB := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C1)    // 0..3
	subN := kb.BitAnd(subID, kb.C1) // 0..1

	basePos := kb.ArgU32(6)
	T := kb.ArgU32(7)
	nBlocks := kb.ArgU32(8)

	c10 := kb.U32(10)
	c15 := kb.U32(15)
	c20 := kb.U32(20)
	c34 := kb.U32(34)
	c64 := kb.U32(64)
	c68 := kb.U32(68)
	c128 := kb.U32(128)
	t0 := kb.IMul(wgT, c128)
	b0 := kb.IMul(wgB, c64)

	lastT := kb.IAdd(t0, kb.U32(127))
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, lastT), kb.C1), kb.C2)
	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(b0, maxValidB)), func() {
		qAddr := kb.ArgU64(0)
		kV4Buf := kb.ArgU64(1)
		scV4Buf := kb.ArgU64(2)
		gmBuf := kb.ArgU64(3)
		scFlags := kb.ArgU32(14)
		qIsF16 := kb.INe(kb.BitAnd(scFlags, kb.C1), kb.C0)

		cfClampHi := kb.F32(65504.0)
		cfNegInf := kb.F32(-3.4028234e38)
		cV4Zero := kb.ConstructVec4F32(kb.CF0, kb.CF0, kb.CF0, kb.CF0)
		cV4UZero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

		// 1. Stage K[b0..b0+63, 0..127] into packed FP16 smemK[64 x 68 u32]
		kRow0 := kb.Shr(lid, kb.C5)
		kColV4 := kb.BitAnd(lid, kb.U32(31))
		kColU32 := kb.Shl(kColV4, kb.C1)
		kb.ForU32(kb.C0, c64, kb.C8, func(rStep ir.Val) {
			rLoc := kb.IAdd(kRow0, rStep)
			bGlob := kb.IAdd(b0, rLoc)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(bOk, bGlob, kb.C0)
			kv := kb.Select(bOk, kb.LoadVec4F32(kV4Buf, kb.IAdd(kb.Shl(bSafe, kb.C5), kColV4)), cV4Zero)
			smBase := kb.IAdd(kb.IMul(rLoc, c68), kColU32)
			kb.StoreShared(smemK, smBase, kb.PackHalf2x16(kb.Extract(kv, 0), kb.Extract(kv, 1)))
			kb.StoreShared(smemK, kb.IAdd(smBase, kb.C1), kb.PackHalf2x16(kb.Extract(kv, 2), kb.Extract(kv, 3)))
		})

		qRow0 := kb.Shr(lid, kb.C3)
		qColV4 := kb.BitAnd(lid, kb.C7)
		qColU32 := kb.Shl(qColV4, kb.C1)
		qRowF16 := kb.Shr(lid, kb.C2)
		qColF16V4 := kb.BitAnd(lid, kb.C3)
		qColF16U32 := kb.Shl(qColF16V4, kb.C2)

		subMInWG := kb.Shl(subM, kb.C5)
		subNInWG := kb.Shl(subN, kb.C5)

		// 2. Rolled loop over 4 Indexer query heads h = 0..3
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(h ir.Val) {
			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 2; tn++ {
					kb.StoreLocal(vC[tm][tn], kb.WMMAZero(ir.TMatC_F32))
				}
			}
			hV4Off := kb.Shl(h, kb.C5)
			hF16V4Off := kb.Shl(h, kb.C4)

			kb.ForU32(kb.C0, c128, kb.C32, func(kBase ir.Val) {
				kV4 := kb.Shr(kBase, kb.C2)
				kF16V4 := kb.Shr(kBase, kb.C3)
				kU32 := kb.Shr(kBase, kb.C1)
				kb.IfElse(qIsF16, func() {
					for rStep := uint32(0); rStep < 128; rStep += 64 {
						rLoc := kb.IAdd(qRowF16, kb.U32(rStep))
						tGlob := kb.IAdd(t0, rLoc)
						tOk := kb.ULt(tGlob, T)
						tSafe := kb.Select(tOk, tGlob, kb.C0)
						qv := kb.Select(tOk, kb.LoadVec4U32(qAddr, kb.IAdd(kb.IAdd(kb.Shl(tSafe, kb.C6), hF16V4Off), kb.IAdd(kF16V4, qColF16V4))), cV4UZero)
						smBase := kb.IAdd(kb.IMul(rLoc, c20), qColF16U32)
						for wi := uint32(0); wi < 4; wi++ {
							kb.StoreShared(smemQ, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(qv, wi))
						}
					}
				}, func() {
					for rStep := uint32(0); rStep < 128; rStep += 32 {
						rLoc := kb.IAdd(qRow0, kb.U32(rStep))
						tGlob := kb.IAdd(t0, rLoc)
						tOk := kb.ULt(tGlob, T)
						tSafe := kb.Select(tOk, tGlob, kb.C0)
						qv := kb.Select(tOk, kb.LoadVec4F32(qAddr, kb.IAdd(kb.IAdd(kb.IMul(tSafe, c128), hV4Off), kb.IAdd(kV4, qColV4))), cV4Zero)
						smBase := kb.IAdd(kb.IMul(rLoc, c20), qColU32)
						kb.StoreShared(smemQ, smBase, kb.PackHalf2x16(kb.Extract(qv, 0), kb.Extract(qv, 1)))
						kb.StoreShared(smemQ, kb.IAdd(smBase, kb.C1), kb.PackHalf2x16(kb.Extract(qv, 2), kb.Extract(qv, 3)))
					}
				})
				kb.WorkgroupBarrier()

				var curC [2][2]ir.Val
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 2; tn++ {
						curC[tm][tn] = kb.LoadLocal(vC[tm][tn])
					}
				}
				for ks := uint32(0); ks < 2; ks++ {
					var mA [2]ir.Val
					for tm := uint32(0); tm < 2; tm++ {
						rowM := kb.IAdd(subMInWG, kb.U32(tm*16))
						mA[tm] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemQ, kb.IAdd(kb.IMul(rowM, c20), kb.U32(ks*8)), c20, ir.WMMARowMajor)
					}
					kColOffU32 := kb.IAdd(kU32, kb.U32(ks*8))
					var mB [2]ir.Val
					for tn := uint32(0); tn < 2; tn++ {
						rowN := kb.IAdd(subNInWG, kb.U32(tn*16))
						mB[tn] = kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemK, kb.IAdd(kb.IMul(rowN, c68), kColOffU32), c68, ir.WMMAColMajor)
					}
					for tm := 0; tm < 2; tm++ {
						for tn := 0; tn < 2; tn++ {
							curC[tm][tn] = kb.WMMAMulAdd(mA[tm], mB[tn], curC[tm][tn])
						}
					}
				}
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 2; tn++ {
						kb.StoreLocal(vC[tm][tn], curC[tm][tn])
					}
				}
				kb.WorkgroupBarrier()
			})

			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 2; tn++ {
					cMat := kb.LoadLocal(vC[tm][tn])
					for e := uint32(0); e < 8; e++ {
						dot := kb.WMMAExtract(cMat, e)
						prev := kb.LoadLocal(accSc[tm][tn][e])
						kb.StoreLocal(accSc[tm][tn][e], kb.FAdd(prev, kb.FMax(dot, kb.CF0)))
					}
				}
			}
		})

		// 3. Coalesced epilogue
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		isGrpLeader := kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)

		for tm := uint32(0); tm < 2; tm++ {
			tLocBase := kb.IAdd(subMInWG, kb.U32(tm*16))
			for tn := uint32(0); tn < 2; tn++ {
				bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.U32(tn*16), rnLane))
				bGlob := kb.IAdd(b0, bLoc)
				bOk := kb.ULt(bGlob, nBlocks)
				bPairLoc := kb.Shr(bLoc, kb.C1)
				gLoc := kb.Shr(bLoc, kb.C3)
				for e := uint32(0); e < 8; e++ {
					tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
					tGlob := kb.IAdd(t0, tLoc)
					nValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, tGlob), kb.C1), kb.C2)
					sc := kb.LoadLocal(accSc[tm][tn][e])
					causalOk := kb.LogAnd(bOk, kb.ULt(bGlob, nValidB))
					clampedSc := kb.Select(causalOk, kb.FClamp(sc, kb.CF0, cfClampHi), kb.CF0)
					sF32 := kb.UnpackFP16Low(kb.F32ToFP16Bits(clampedSc))

					partner := kb.SubgroupShuffleXor(sF32, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreShared(smemK, kb.IAdd(kb.IMul(tLoc, c34), bPairLoc), kb.PackHalf2x16(sF32, partner))
					})

					gmIn := kb.Select(causalOk, sF32, cfNegInf)
					gMax := kb.FMax(gmIn, kb.SubgroupShuffleXor(gmIn, kb.C1))
					gMax = kb.FMax(gMax, kb.SubgroupShuffleXor(gMax, kb.C2))
					gMax = kb.FMax(gMax, kb.SubgroupShuffleXor(gMax, kb.C4))
					kb.If(isGrpLeader, func() {
						kb.StoreShared(smemQ, kb.IAdd(kb.IMul(tLoc, c10), gLoc), kb.F32ToU32Bits(gMax))
					})
				}
			}
		}
		kb.WorkgroupBarrier()

		stR := kb.Shr(lid, kb.C3)
		stC8 := kb.BitAnd(lid, kb.C7)
		stCU32 := kb.Shl(stC8, kb.C2)
		gGlob := kb.IAdd(kb.Shr(b0, kb.C3), stC8)
		gOk := kb.ULt(gGlob, nGroups)
		for pass := uint32(0); pass < 4; pass++ {
			tLoc := kb.IAdd(kb.U32(pass*32), stR)
			tGlob := kb.IAdd(t0, tLoc)
			kb.If(kb.LogAnd(kb.ULt(tGlob, T), gOk), func() {
				sBase := kb.IAdd(kb.IMul(tLoc, c34), stCU32)
				v4 := kb.ConstructVec4U32(
					kb.LoadShared(smemK, sBase),
					kb.LoadShared(smemK, kb.IAdd(sBase, kb.C1)),
					kb.LoadShared(smemK, kb.IAdd(sBase, kb.C2)),
					kb.LoadShared(smemK, kb.IAdd(sBase, kb.C3)),
				)
				outIdx := kb.IAdd(kb.IMul(tGlob, nGroups), gGlob)
				kb.StoreVec4U32NT(scV4Buf, outIdx, v4)
				kb.StoreF32NT(gmBuf, outIdx, kb.U32BitsToF32(kb.LoadShared(smemQ, kb.IAdd(kb.IMul(tLoc, c10), stC8))))
			})
		}
	})
	return kb.Build()
}

// QSABlockScorerS8CoopV3Spec computes 64x128 FP16-output QSA Indexer Block Scores using 396-TOPS S8 WMMA.
// Grid = (ceil(nBlocks/128), ceil(T/64), 1), local_size_x = 256. Uses QSAScorerPushConst.
func QSABlockScorerS8CoopV3Spec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_block_scorer_s8_coop_v3", 256, pcTypes, pcOffs)

	smemK := kb.DeclareSharedU32(128 * 34)
	smemQ := kb.DeclareSharedU32(64 * 34)
	smemSc := kb.DeclareSharedF32(192)

	cV4UZeroInit := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
	vNextQ0 := kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	vNextQ1 := kb.DeclareLocal(ir.TVec4U32, cV4UZeroInit)
	vNextQSc := kb.DeclareLocal(ir.TF32, kb.CF0)

	var accSc [2][2][8]ir.LocalVar
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 2; tn++ {
			for e := 0; e < 8; e++ {
				accSc[tm][tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
			}
		}
	}

	wgB := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1
	subN := kb.BitAnd(subID, kb.C3) // 0..3

	basePos := kb.ArgU32(6)
	T := kb.ArgU32(7)
	nBlocks := kb.ArgU32(8)
	scFlags := kb.ArgU32(14)
	kIsS8 := kb.INe(kb.BitAnd(scFlags, kb.C2), kb.C0)

	c9 := kb.U32(9)
	c15 := kb.U32(15)
	c24 := kb.U32(24)
	c33 := kb.U32(33)
	c34 := kb.U32(34)
	c36 := kb.U32(36)
	c64 := kb.U32(64)
	c66 := kb.U32(66)
	c128 := kb.U32(128)
	c132 := kb.U32(132)
	cFF := kb.U32(0xFF)

	t0 := kb.IMul(wgT, c64)
	b0 := kb.IMul(wgB, c128)
	lastT := kb.IAdd(t0, kb.U32(63))
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, lastT), kb.C1), kb.C2)

	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(b0, maxValidB)), func() {
		qAddr := kb.ArgU64(0)
		kAddr := kb.ArgU64(1)
		scV4Buf := kb.ArgU64(2)
		gmBuf := kb.ArgU64(3)

		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfInv127 := kb.F32(1.0 / 127.0)
		cfTiny := kb.F32(1e-30)
		cfClampHi := kb.F32(65504.0)
		cfNegInf := kb.F32(-3.4028234e38)
		cV4Zero := kb.ConstructVec4F32(kb.CF0, kb.CF0, kb.CF0, kb.CF0)
		cV4UZero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

		// 1. Stage K[b0..b0+127, 0..127] into S8 smemK[128 x 34 u32] + smemSc[0..127]
		kb.IfElse(kIsS8, func() {
			kRow0 := kb.Shr(lid, kb.C3)
			kColV4 := kb.BitAnd(lid, kb.C7)
			kColU32 := kb.Shl(kColV4, kb.C2)
			for rStep := uint32(0); rStep < 128; rStep += 32 {
				rLoc := kb.IAdd(kRow0, kb.U32(rStep))
				bGlob := kb.IAdd(b0, rLoc)
				bOk := kb.ULt(bGlob, nBlocks)
				bSafe := kb.Select(bOk, bGlob, kb.C0)
				kv := kb.Select(bOk, kb.LoadVec4U32(kAddr, kb.IAdd(kb.IMul(bSafe, c9), kColV4)), cV4UZero)
				smBase := kb.IAdd(kb.IMul(rLoc, c34), kColU32)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemK, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(kv, wi))
				}
			}
			kb.If(kb.ULt(lid, c128), func() {
				bGlob := kb.IAdd(b0, lid)
				bOk := kb.ULt(bGlob, nBlocks)
				bSafe := kb.Select(bOk, bGlob, kb.C0)
				ksc := kb.Select(bOk, kb.LoadF32(kAddr, kb.IAdd(kb.IMul(bSafe, c36), kb.C32)), kb.CF0)
				kb.StoreShared(smemSc, lid, ksc)
			})
		}, func() {
			kRow0 := kb.Shr(lid, kb.C2)
			kSeg := kb.BitAnd(lid, kb.C3)
			for rStep := uint32(0); rStep < 128; rStep += 64 {
				rLoc := kb.IAdd(kRow0, kb.U32(rStep))
				bGlob := kb.IAdd(b0, rLoc)
				bOk := kb.ULt(bGlob, nBlocks)
				bSafe := kb.Select(bOk, bGlob, kb.C0)
				kRowV4Base := kb.IAdd(kb.Shl(bSafe, kb.C5), kb.Shl(kSeg, kb.C3))
				var kvArr [8]ir.Val
				maxPartK := kb.CF0
				for vi := uint32(0); vi < 8; vi++ {
					kv := kb.Select(bOk, kb.LoadVec4F32(kAddr, kb.IAdd(kRowV4Base, kb.U32(vi))), cV4Zero)
					kvArr[vi] = kv
					for j := uint32(0); j < 4; j++ {
						maxPartK = kb.FMax(maxPartK, kb.FAbs(kb.Extract(kv, j)))
					}
				}
				maxAbsK := kb.FMax(maxPartK, kb.SubgroupShuffleXor(maxPartK, kb.C1))
				maxAbsK = kb.FMax(maxAbsK, kb.SubgroupShuffleXor(maxAbsK, kb.C2))
				kSc := kb.FMul(maxAbsK, cfInv127)
				invKSc := kb.Select(kb.FGt(maxAbsK, cfTiny), kb.FDiv(cf127, maxAbsK), kb.CF0)
				kb.If(kb.IEq(kSeg, kb.C0), func() {
					kb.StoreShared(smemSc, rLoc, kSc)
				})
				smKBase := kb.IAdd(kb.IMul(rLoc, c34), kb.Shl(kSeg, kb.C3))
				for vi := uint32(0); vi < 8; vi++ {
					var b [4]ir.Val
					for j := uint32(0); j < 4; j++ {
						qf := kb.FClamp(kb.Rndne(kb.FMul(kb.Extract(kvArr[vi], j), invKSc)), cfNeg127, cf127)
						b[j] = kb.BitAnd(kb.BitcastU32(kb.F32ToS32(qf)), cFF)
					}
					pk := kb.BitOr(
						kb.BitOr(b[0], kb.Shl(b[1], kb.C8)),
						kb.BitOr(kb.Shl(b[2], kb.C16), kb.Shl(b[3], c24)),
					)
					kb.StoreShared(smemK, kb.IAdd(smKBase, kb.U32(vi)), pk)
				}
			}
		})

		// Preload head h=0 Q
		qRow := kb.Shr(lid, kb.C2)
		qCol4 := kb.BitAnd(lid, kb.C3)
		tGlobQ := kb.IAdd(t0, qRow)
		tOkQ := kb.ULt(tGlobQ, T)
		tSafeQ := kb.Select(tOkQ, tGlobQ, kb.C0)
		qRowBaseV4 := kb.IAdd(kb.IMul(tSafeQ, c33), qCol4)
		smQBase0 := kb.IAdd(kb.IMul(qRow, c34), kb.Shl(qCol4, kb.C2))
		smQBase1 := kb.IAdd(smQBase0, kb.C16)

		tGlobSc := kb.IAdd(t0, lid)
		tOkSc := kb.LogAnd(kb.ULt(lid, c64), kb.ULt(tGlobSc, T))
		tSafeSc := kb.Select(tOkSc, tGlobSc, kb.C0)
		qScRowBase := kb.IAdd(kb.IMul(tSafeSc, c132), c128)
		{
			qv0 := kb.Select(tOkQ, kb.LoadVec4U32(qAddr, qRowBaseV4), cV4UZero)
			qv1 := kb.Select(tOkQ, kb.LoadVec4U32(qAddr, kb.IAdd(qRowBaseV4, kb.C4)), cV4UZero)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemQ, kb.IAdd(smQBase0, kb.U32(wi)), kb.Extract(qv0, wi))
				kb.StoreShared(smemQ, kb.IAdd(smQBase1, kb.U32(wi)), kb.Extract(qv1, wi))
			}
			kb.If(kb.ULt(lid, c64), func() {
				kb.StoreShared(smemSc, kb.IAdd(c128, lid), kb.Select(tOkSc, kb.LoadF32(qAddr, qScRowBase), kb.CF0))
			})
		}
		kb.WorkgroupBarrier()

		subMInWG := kb.Shl(subM, kb.C5)
		subNInWG := kb.Shl(subN, kb.C5)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		var kScReg [2]ir.Val
		for tn := uint32(0); tn < 2; tn++ {
			bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.U32(tn*16), rnLane))
			kScReg[tn] = kb.LoadShared(smemSc, bLoc)
		}

		var qRowOff [2]ir.Val
		for tm := uint32(0); tm < 2; tm++ {
			qRowOff[tm] = kb.IMul(kb.IAdd(subMInWG, kb.U32(tm*16)), c34)
		}
		var kRowOff [2]ir.Val
		for tn := uint32(0); tn < 2; tn++ {
			kRowOff[tn] = kb.IMul(kb.IAdd(subNInWG, kb.U32(tn*16)), c34)
		}

		// 2. Software-pipelined 4-head S8 WMMA loop
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(h ir.Val) {
			hNext := kb.IAdd(h, kb.C1)
			hasNextH := kb.ULt(hNext, kb.C4)
			kb.If(hasNextH, func() {
				qBaseNext := kb.IAdd(qRowBaseV4, kb.Shl(hNext, kb.C3))
				kb.StoreLocal(vNextQ0, kb.Select(tOkQ, kb.LoadVec4U32(qAddr, qBaseNext), cV4UZero))
				kb.StoreLocal(vNextQ1, kb.Select(tOkQ, kb.LoadVec4U32(qAddr, kb.IAdd(qBaseNext, kb.C4)), cV4UZero))
				kb.If(kb.ULt(lid, c64), func() {
					kb.StoreLocal(vNextQSc, kb.Select(tOkSc, kb.LoadF32(qAddr, kb.IAdd(qScRowBase, hNext)), kb.CF0))
				})
			})

			var curC [2][2]ir.Val
			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 2; tn++ {
					curC[tm][tn] = kb.WMMAZero(ir.TMatC_S32)
				}
			}
			for ks := uint32(0); ks < 8; ks++ {
				ksOff := kb.U32(ks * 4)
				var mA [2]ir.Val
				for tm := 0; tm < 2; tm++ {
					mA[tm] = kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemQ, kb.IAdd(qRowOff[tm], ksOff), c34, ir.WMMARowMajor)
				}
				var mB [2]ir.Val
				for tn := 0; tn < 2; tn++ {
					mB[tn] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemK, kb.IAdd(kRowOff[tn], ksOff), c34, ir.WMMAColMajor)
				}
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 2; tn++ {
						curC[tm][tn] = kb.WMMAMulAdd(mA[tm], mB[tn], curC[tm][tn])
					}
				}
			}

			for tm := uint32(0); tm < 2; tm++ {
				tLocBase := kb.IAdd(subMInWG, kb.U32(tm*16))
				for e := uint32(0); e < 8; e++ {
					tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
					qScE := kb.LoadShared(smemSc, kb.IAdd(c128, tLoc))
					for tn := uint32(0); tn < 2; tn++ {
						dot := kb.FMul(kb.S32ToF32(kb.WMMAExtract(curC[tm][tn], e)), kb.FMul(qScE, kScReg[tn]))
						prev := kb.LoadLocal(accSc[tm][tn][e])
						kb.StoreLocal(accSc[tm][tn][e], kb.FAdd(prev, kb.FMax(dot, kb.CF0)))
					}
				}
			}

			kb.If(hasNextH, func() {
				kb.WorkgroupBarrier()
				nq0 := kb.LoadLocal(vNextQ0)
				nq1 := kb.LoadLocal(vNextQ1)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemQ, kb.IAdd(smQBase0, kb.U32(wi)), kb.Extract(nq0, wi))
					kb.StoreShared(smemQ, kb.IAdd(smQBase1, kb.U32(wi)), kb.Extract(nq1, wi))
				}
				kb.If(kb.ULt(lid, c64), func() {
					kb.StoreShared(smemSc, kb.IAdd(c128, lid), kb.LoadLocal(vNextQSc))
				})
				kb.WorkgroupBarrier()
			})
		})

		// 3. Coalesced epilogue
		kb.WorkgroupBarrier()
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		isGrpLeader := kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)

		for tm := uint32(0); tm < 2; tm++ {
			tLocBase := kb.IAdd(subMInWG, kb.U32(tm*16))
			for tn := uint32(0); tn < 2; tn++ {
				bLoc := kb.IAdd(subNInWG, kb.IAdd(kb.U32(tn*16), rnLane))
				bGlob := kb.IAdd(b0, bLoc)
				bOk := kb.ULt(bGlob, nBlocks)
				bPairLoc := kb.Shr(bLoc, kb.C1)
				gLoc := kb.Shr(bLoc, kb.C3)
				for e := uint32(0); e < 8; e++ {
					tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
					tGlob := kb.IAdd(t0, tLoc)
					nValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, tGlob), kb.C1), kb.C2)
					sc := kb.LoadLocal(accSc[tm][tn][e])
					causalOk := kb.LogAnd(bOk, kb.ULt(bGlob, nValidB))
					clampedSc := kb.Select(causalOk, kb.FClamp(sc, kb.CF0, cfClampHi), kb.CF0)
					sF32 := kb.UnpackFP16Low(kb.F32ToFP16Bits(clampedSc))

					partner := kb.SubgroupShuffleXor(sF32, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreShared(smemK, kb.IAdd(kb.IMul(tLoc, c66), bPairLoc), kb.PackHalf2x16(sF32, partner))
					})

					gmIn := kb.Select(causalOk, sF32, cfNegInf)
					gMax := kb.FMax(gmIn, kb.SubgroupShuffleXor(gmIn, kb.C1))
					gMax = kb.FMax(gMax, kb.SubgroupShuffleXor(gMax, kb.C2))
					gMax = kb.FMax(gMax, kb.SubgroupShuffleXor(gMax, kb.C4))
					kb.If(isGrpLeader, func() {
						kb.StoreShared(smemQ, kb.IAdd(kb.Shl(tLoc, kb.C4), gLoc), kb.F32ToU32Bits(gMax))
					})
				}
			}
		}
		kb.WorkgroupBarrier()

		stR := kb.Shr(lid, kb.C4)
		stC16 := kb.BitAnd(lid, c15)
		stCU32 := kb.Shl(stC16, kb.C2)
		gGlob := kb.IAdd(kb.Shr(b0, kb.C3), stC16)
		gOk := kb.ULt(gGlob, nGroups)
		for pass := uint32(0); pass < 4; pass++ {
			tLoc := kb.IAdd(kb.U32(pass*16), stR)
			tGlob := kb.IAdd(t0, tLoc)
			kb.If(kb.LogAnd(kb.ULt(tGlob, T), gOk), func() {
				sBase := kb.IAdd(kb.IMul(tLoc, c66), stCU32)
				v4 := kb.ConstructVec4U32(
					kb.LoadShared(smemK, sBase),
					kb.LoadShared(smemK, kb.IAdd(sBase, kb.C1)),
					kb.LoadShared(smemK, kb.IAdd(sBase, kb.C2)),
					kb.LoadShared(smemK, kb.IAdd(sBase, kb.C3)),
				)
				outIdx := kb.IAdd(kb.IMul(tGlob, nGroups), gGlob)
				kb.StoreVec4U32NT(scV4Buf, outIdx, v4)
				kb.StoreF32NT(gmBuf, outIdx, kb.U32BitsToF32(kb.LoadShared(smemQ, kb.IAdd(kb.Shl(tLoc, kb.C4), stC16))))
			})
		}
	})
	return kb.Build()
}

// QSATopKSelectV2Spec selects exact Top-K blocks (K=512 -> 2048 KV tokens) from packed FP16 QSAScores
// with F32 GroupMax pruning and deterministic ascending tie-breaking + Bitonic Sort.
// Grid = (T, 1, 1), local_size_x = 256. Uses QSAScorerPushConst.
func QSATopKSelectV2Spec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 92, 96, 104, 112, 120, 124}
	kb := NewKB("qsa_topk_select_v2", 256, pcTypes, pcOffs)

	smemHist := kb.DeclareSharedU32(2048)
	smemChosen := kb.DeclareSharedU32(512)
	smemCtrl := kb.DeclareSharedU32(16)
	smemMaxRed := kb.DeclareSharedF32(8)

	vAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqCnt := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqMask := kb.DeclareLocal(ir.TU32, kb.C0)
	vEqRank := kb.DeclareLocal(ir.TU32, kb.C0)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	pcBasePos := kb.ArgU32(6)
	T := kb.ArgU32(7)
	pcNBlocks := kb.ArgU32(8)
	resCells := kb.ArgU32(9)
	selStride := kb.ArgU32(10)
	topKB := kb.ArgU32(11)
	usedBitsAddr := kb.ArgU64(12)
	chosenBlocksAddr := kb.ArgU64(13)
	liveBasePosAddr := kb.ArgU64(16)
	cU64Zero := kb.U64(0)

	kb.StoreLocal(vBasePos, pcBasePos)
	kb.StoreLocal(vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBasePosAddr, cU64Zero), func() {
		lb := kb.LoadU32(liveBasePosAddr, kb.C0)
		kb.StoreLocal(vBasePos, lb)
		kb.StoreLocal(vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos := kb.LoadLocal(vBasePos)
	nBlocks := kb.LoadLocal(vNBlocks)
	hasUsedBits := kb.INeU64(usedBitsAddr, cU64Zero)
	hasChosenBlocks := kb.INeU64(chosenBlocksAddr, cU64Zero)
	useRawLogical := kb.IEq(resCells, kb.C0)
	resSafe := kb.Select(useRawLogical, kb.C1, resCells)
	mapCell := func(p ir.Val) ir.Val {
		return kb.Select(useRawLogical, p, kb.UMod(p, resSafe))
	}
	c31 := kb.U32(31)
	markPageUsed := func(pg ir.Val) {
		kb.If(hasUsedBits, func() {
			wordIdx := kb.Shr(pg, kb.C5)
			bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, c31))
			kb.If(kb.IEq(kb.BitAnd(kb.LoadU32(usedBitsAddr, wordIdx), bitMask), kb.C0), func() {
				kb.AtomicOrGlobalU32(usedBitsAddr, wordIdx, bitMask)
			})
		})
	}

	kb.If(kb.ULt(t, T), func() {
		scV4Buf := kb.ArgU64(2)
		gmBuf := kb.ArgU64(3)
		selAddr := kb.ArgU64(4)
		widthsBuf := kb.ArgU64(5)

		c256 := kb.U32(256)
		c512 := kb.U32(512)
		c2048 := kb.U32(2048)
		c2051 := kb.U32(2051)
		c2047 := kb.U32(2047)

		nKV := kb.IAdd(kb.IAdd(basePos, t), kb.C1)
		selBase := kb.IMul(t, selStride)

		// Fast path: nKV <= 2051
		isShort := kb.ULt(nKV, kb.IAdd(c2051, kb.C1))
		kb.If(isShort, func() {
			kb.ForU32(lid, nKV, c256, func(p ir.Val) {
				kb.StoreU32(selAddr, kb.IAdd(selBase, p), mapCell(p))
			})
			nPagesShort := kb.Shr(kb.IAdd(nKV, kb.C3), kb.C2)
			kb.ForU32(lid, nPagesShort, c256, func(pg ir.Val) {
				markPageUsed(pg)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsBuf, t, nKV)
			})
		})

		// Long-context path: nKV > 2051
		kb.If(kb.UGt(nKV, c2051), func() {
			nValid := kb.Shr(nKV, kb.C2)
			nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
			gmBase := kb.IMul(t, nGroups)
			nValidGroups := kb.Shr(kb.IAdd(nValid, kb.C7), kb.C3)

			lane := kb.SubLane()
			subID := kb.Shr(lid, kb.C5)
			cf2047 := kb.F32(2047.0)
			cfTiny := kb.F32(1e-30)

			maxPart := kb.ForU32Accum(lid, nValidGroups, c256, kb.CF0, func(g, curM ir.Val) ir.Val {
				return kb.FMax(curM, kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemMaxRed, subID, subM) })
			kb.WorkgroupBarrier()
			maxSc := kb.LoadShared(smemMaxRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxSc = kb.FMax(maxSc, kb.LoadShared(smemMaxRed, kb.U32(s)))
			}
			bktScale := kb.Select(kb.FGt(maxSc, cfTiny), kb.FDiv(cf2047, maxSc), kb.CF0)

			scoreToBkt := func(vF32 ir.Val) ir.Val {
				cl := kb.FClamp(kb.FMul(kb.FMax(vF32, kb.CF0), bktScale), kb.CF0, cf2047)
				return kb.F32ToU32(cl)
			}

			kb.ForU32(lid, c2048, c256, func(i ir.Val) {
				kb.StoreShared(smemHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, kb.C8), func() {
				kb.StoreShared(smemCtrl, lid, kb.C0)
			})
			kb.WorkgroupBarrier()

			// Pass 0: Exact 0-ULP GroupMax Lower-Bound Pruning
			nFullGroups := kb.Shr(nValid, kb.C3)
			kb.If(kb.UGe(nFullGroups, topKB), func() {
				kb.ForU32(lid, nFullGroups, c256, func(g ir.Val) {
					gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
					kb.If(kb.UGt(gmBkt, kb.C0), func() {
						kb.AtomicAddSharedU32(smemHist, gmBkt, kb.C1)
					})
				})
				kb.WorkgroupBarrier()

				revBase0 := kb.Shl(lid, kb.C3)
				cSum0 := kb.C0
				for k := uint32(0); k < 8; k++ {
					bkt := kb.ISub(c2047, kb.IAdd(revBase0, kb.U32(k)))
					cSum0 = kb.IAdd(cSum0, kb.LoadShared(smemHist, bkt))
				}
				kb.StoreShared(smemChosen, lid, cSum0)
				wSum0 := kb.SubgroupUAdd(cSum0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemCtrl, kb.IAdd(kb.C8, subID), wSum0)
				})
				kb.WorkgroupBarrier()

				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.StoreLocal(vAcc, kb.C0)
					kb.StoreLocal(vFound, kb.C0)
					kb.StoreShared(smemCtrl, kb.C5, kb.C0)
					kb.ForU32(kb.C0, kb.C8, kb.C1, func(w ir.Val) {
						kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
							ws := kb.LoadShared(smemCtrl, kb.IAdd(kb.C8, w))
							cur := kb.LoadLocal(vAcc)
							nxt := kb.IAdd(cur, ws)
							kb.IfElse(kb.UGe(nxt, topKB), func() {
								wBase := kb.Shl(w, kb.C5)
								kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci ir.Val) {
									kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
										chIdx := kb.IAdd(wBase, ci)
										cs := kb.LoadShared(smemChosen, chIdx)
										cCur := kb.LoadLocal(vAcc)
										cNxt := kb.IAdd(cCur, cs)
										kb.IfElse(kb.UGe(cNxt, topKB), func() {
											chRevBase := kb.Shl(chIdx, kb.C3)
											kb.ForU32(kb.C0, kb.C8, kb.C1, func(k ir.Val) {
												kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
													bkt := kb.ISub(c2047, kb.IAdd(chRevBase, k))
													cnt := kb.LoadShared(smemHist, bkt)
													bCur := kb.LoadLocal(vAcc)
													bNxt := kb.IAdd(bCur, cnt)
													kb.If(kb.UGe(bNxt, topKB), func() {
														kb.StoreShared(smemCtrl, kb.C5, bkt)
														kb.StoreLocal(vFound, kb.C1)
													})
													kb.StoreLocal(vAcc, bNxt)
												})
											})
										}, func() {
											kb.StoreLocal(vAcc, cNxt)
										})
									})
								})
							}, func() {
								kb.StoreLocal(vAcc, nxt)
							})
						})
					})
				})
				kb.WorkgroupBarrier()
				kb.ForU32(lid, c2048, c256, func(i ir.Val) {
					kb.StoreShared(smemHist, i, kb.C0)
				})
				kb.WorkgroupBarrier()
			})
			gmFloorBkt := kb.LoadShared(smemCtrl, kb.C5)

			// Pass 1: GroupMax-pruned 8-block FP16 histogram
			kb.ForU32(lid, nValidGroups, c256, func(g ir.Val) {
				gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
				pass1Hit := kb.LogOr(kb.LogAnd(kb.UGt(gmBkt, kb.C0), kb.UGe(gmBkt, gmFloorBkt)), kb.IEq(g, nFullGroups))
				kb.If(pass1Hit, func() {
					sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(sv4, wi)
						vLo := kb.UnpackFP16Low(w)
						vHi := kb.UnpackFP16High(w)
						vals := [2]ir.Val{vLo, vHi}
						for pair := uint32(0); pair < 2; pair++ {
							b := kb.IAdd(bStart, kb.U32(wi*2+pair))
							kb.If(kb.ULt(b, nValid), func() {
								bkt := scoreToBkt(vals[pair])
								kb.If(kb.LogAnd(kb.UGt(bkt, kb.C0), kb.UGe(bkt, gmFloorBkt)), func() {
									kb.AtomicAddSharedU32(smemHist, bkt, kb.C1)
								})
							})
						}
					}
				})
			})
			kb.WorkgroupBarrier()

			// Parallel 256-thread hierarchical scan of 2048 descending buckets
			revBase := kb.Shl(lid, kb.C3)
			cSum := kb.C0
			for k := uint32(0); k < 8; k++ {
				bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.U32(k)))
				cSum = kb.IAdd(cSum, kb.LoadShared(smemHist, bkt))
			}
			kb.StoreShared(smemChosen, lid, cSum)
			wSum := kb.SubgroupUAdd(cSum)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smemCtrl, kb.IAdd(kb.C8, subID), wSum)
			})
			kb.WorkgroupBarrier()

			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreLocal(vAcc, kb.C0)
				kb.StoreLocal(vFound, kb.C0)
				kb.ForU32(kb.C0, kb.C8, kb.C1, func(w ir.Val) {
					kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
						ws := kb.LoadShared(smemCtrl, kb.IAdd(kb.C8, w))
						cur := kb.LoadLocal(vAcc)
						nxt := kb.IAdd(cur, ws)
						kb.IfElse(kb.UGe(nxt, topKB), func() {
							wBase := kb.Shl(w, kb.C5)
							kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci ir.Val) {
								kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
									chIdx := kb.IAdd(wBase, ci)
									cs := kb.LoadShared(smemChosen, chIdx)
									cCur := kb.LoadLocal(vAcc)
									cNxt := kb.IAdd(cCur, cs)
									kb.IfElse(kb.UGe(cNxt, topKB), func() {
										chRevBase := kb.Shl(chIdx, kb.C3)
										kb.ForU32(kb.C0, kb.C8, kb.C1, func(k ir.Val) {
											kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
												bkt := kb.ISub(c2047, kb.IAdd(chRevBase, k))
												cnt := kb.LoadShared(smemHist, bkt)
												bCur := kb.LoadLocal(vAcc)
												bNxt := kb.IAdd(bCur, cnt)
												kb.If(kb.UGe(bNxt, topKB), func() {
													kb.StoreShared(smemCtrl, kb.C0, bkt)
													kb.StoreShared(smemCtrl, kb.C1, bCur)
													kb.StoreShared(smemCtrl, kb.C3, kb.ISub(topKB, bCur))
													kb.StoreLocal(vFound, kb.C1)
												})
												kb.StoreLocal(vAcc, bNxt)
											})
										})
									}, func() {
										kb.StoreLocal(vAcc, cNxt)
									})
								})
							})
						}, func() {
							kb.StoreLocal(vAcc, nxt)
						})
					})
				})
				kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
					totNZ := kb.LoadLocal(vAcc)
					kb.StoreShared(smemCtrl, kb.C0, kb.C0)
					kb.StoreShared(smemCtrl, kb.C1, totNZ)
					kb.StoreShared(smemCtrl, kb.C3, kb.ISub(topKB, totNZ))
				})
				kb.StoreShared(smemCtrl, kb.C2, kb.C0)
				kb.StoreShared(smemCtrl, kb.C4, kb.C0)
			})
			kb.WorkgroupBarrier()

			// Pass 2A: Collect blocks strictly above threshBkt
			threshBkt := kb.LoadShared(smemCtrl, kb.C0)
			strictCount := kb.LoadShared(smemCtrl, kb.C1)
			eqLimit := kb.LoadShared(smemCtrl, kb.C3)
			kb.ForU32(lid, nValidGroups, c256, func(g ir.Val) {
				gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
				kb.If(kb.UGt(gmBkt, threshBkt), func() {
					sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(sv4, wi)
						vals := [2]ir.Val{kb.UnpackFP16Low(w), kb.UnpackFP16High(w)}
						for pair := uint32(0); pair < 2; pair++ {
							b := kb.IAdd(bStart, kb.U32(wi*2+pair))
							kb.If(kb.ULt(b, nValid), func() {
								bkt := scoreToBkt(vals[pair])
								kb.If(kb.UGt(bkt, threshBkt), func() {
									slot := kb.AtomicAddSharedU32(smemCtrl, kb.C2, kb.C1)
									kb.If(kb.ULt(slot, topKB), func() {
										kb.StoreShared(smemChosen, slot, b)
									})
								})
							})
						}
					}
				})
			})
			kb.WorkgroupBarrier()

			// Pass 2B: Deterministic lower-block-ID tie-breaking for bkt == threshBkt
			kb.If(kb.UGt(eqLimit, kb.C0), func() {
				kb.ForU32(kb.C0, nValidGroups, c256, func(gBase ir.Val) {
					curEq := kb.LoadShared(smemCtrl, kb.C4)
					kb.If(kb.ULt(curEq, eqLimit), func() {
						kb.StoreLocal(vEqCnt, kb.C0)
						kb.StoreLocal(vEqMask, kb.C0)
						g := kb.IAdd(gBase, lid)
						kb.If(kb.ULt(g, nValidGroups), func() {
							gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
							kb.If(kb.UGe(gmBkt, threshBkt), func() {
								sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(gmBase, g))
								bStart := kb.Shl(g, kb.C3)
								for wi := uint32(0); wi < 4; wi++ {
									w := kb.Extract(sv4, wi)
									vals := [2]ir.Val{kb.UnpackFP16Low(w), kb.UnpackFP16High(w)}
									for pair := uint32(0); pair < 2; pair++ {
										bitIdx := wi*2 + pair
										b := kb.IAdd(bStart, kb.U32(bitIdx))
										kb.If(kb.ULt(b, nValid), func() {
											bkt := scoreToBkt(vals[pair])
											kb.If(kb.IEq(bkt, threshBkt), func() {
												kb.StoreLocal(vEqCnt, kb.IAdd(kb.LoadLocal(vEqCnt), kb.C1))
												kb.StoreLocal(vEqMask, kb.BitOr(kb.LoadLocal(vEqMask), kb.U32(1<<bitIdx)))
											})
										})
									}
								}
							})
						})
						eqCnt := kb.LoadLocal(vEqCnt)
						inWave := kb.SubgroupExclusiveAddU32(eqCnt)
						waveTot := kb.SubgroupUAdd(eqCnt)
						kb.If(kb.IEq(lane, kb.C0), func() {
							kb.StoreShared(smemCtrl, kb.IAdd(kb.C8, subID), waveTot)
						})
						kb.WorkgroupBarrier()
						wavePref := kb.C0
						chunkTot := kb.C0
						for w := uint32(0); w < 8; w++ {
							cw := kb.U32(w)
							wv := kb.LoadShared(smemCtrl, kb.IAdd(kb.C8, cw))
							wavePref = kb.IAdd(wavePref, kb.Select(kb.ULt(cw, subID), wv, kb.C0))
							chunkTot = kb.IAdd(chunkTot, wv)
						}
						kb.If(kb.IEq(lid, kb.C0), func() {
							kb.StoreShared(smemCtrl, kb.C4, kb.IAdd(curEq, chunkTot))
						})
						kb.If(kb.UGt(eqCnt, kb.C0), func() {
							eqMask := kb.LoadLocal(vEqMask)
							kb.StoreLocal(vEqRank, kb.IAdd(curEq, kb.IAdd(wavePref, inWave)))
							bStart := kb.Shl(g, kb.C3)
							for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
								kb.If(kb.INe(kb.BitAnd(eqMask, kb.U32(1<<bitIdx)), kb.C0), func() {
									rk := kb.LoadLocal(vEqRank)
									kb.If(kb.ULt(rk, eqLimit), func() {
										kb.StoreShared(smemChosen, kb.IAdd(strictCount, rk), kb.IAdd(bStart, kb.U32(bitIdx)))
									})
									kb.StoreLocal(vEqRank, kb.IAdd(rk, kb.C1))
								})
							}
						})
						kb.WorkgroupBarrier()
					})
				})
			})

			// Rolled Bitonic Sort of smemChosen[0..511] ascending
			kb.ForU32(kb.C1, kb.U32(10), kb.C1, func(stage ir.Val) {
				kSize := kb.Shl(kb.C1, stage)
				kb.ForU32(kb.C0, stage, kb.C1, func(si ir.Val) {
					sub := kb.ISub(stage, si)
					subM1 := kb.ISub(sub, kb.C1)
					jDist := kb.Shl(kb.C1, subM1)
					lo := kb.BitOr(kb.Shl(kb.Shr(lid, subM1), sub), kb.BitAnd(lid, kb.ISub(jDist, kb.C1)))
					hi := kb.IAdd(lo, jDist)
					asc := kb.IEq(kb.BitAnd(lo, kSize), kb.C0)
					vLo := kb.LoadShared(smemChosen, lo)
					vHi := kb.LoadShared(smemChosen, hi)
					swap := kb.Select(asc, kb.UGt(vLo, vHi), kb.ULt(vLo, vHi))
					kb.StoreShared(smemChosen, lo, kb.Select(swap, vHi, vLo))
					kb.StoreShared(smemChosen, hi, kb.Select(swap, vLo, vHi))
					kb.WorkgroupBarrier()
				})
			})

			// Expand 512 sorted blocks -> 2048 KV cell indices
			chosenBase := kb.IMul(t, c512)
			selV4Base := kb.Shr(selBase, kb.C2)
			kb.ForU32(lid, c512, c256, func(i ir.Val) {
				b := kb.LoadShared(smemChosen, i)
				markPageUsed(b)
				kb.If(hasChosenBlocks, func() {
					kb.StoreU32(chosenBlocksAddr, kb.IAdd(chosenBase, i), b)
				})
				baseP := kb.Shl(b, kb.C2)
				sv4 := kb.ConstructVec4U32(
					mapCell(baseP),
					mapCell(kb.IAdd(baseP, kb.C1)),
					mapCell(kb.IAdd(baseP, kb.C2)),
					mapCell(kb.IAdd(baseP, kb.C3)),
				)
				kb.StoreVec4U32NT(selAddr, kb.IAdd(selV4Base, i), sv4)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				pooledEnd := kb.Shl(nValid, kb.C2)
				rem := kb.ISub(nKV, pooledEnd)
				kb.If(kb.UGt(rem, kb.C0), func() {
					markPageUsed(nValid)
				})
				kb.ForU32(kb.C0, rem, kb.C1, func(r ir.Val) {
					kb.StoreU32(selAddr, kb.IAdd(selBase, kb.IAdd(c2048, r)), mapCell(kb.IAdd(pooledEnd, r)))
				})
				kb.StoreU32(widthsBuf, t, kb.IAdd(c2048, rem))
			})
		})
	})
	return kb.Build()
}
