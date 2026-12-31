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
	for b := range uint32(5) {
		mask := kb.U32(1 << b)
		isHi := kb.INe(kb.BitAnd(lane, mask), kb.C0)
		for j := range 8 {
			other := kb.SubgroupShuffleXor(v[j], mask)
			add := kb.FAdd(other, v[j])
			sub := kb.FSub(other, v[j])
			v[j] = kb.Select(isHi, sub, add)
		}
	}
	// 2. Intra-lane butterflies for bits 5, 6, 7 (strides 32, 64, 128 -> j ^ 1, j ^ 2, j ^ 4)
	for step := 1; step <= 4; step <<= 1 {
		var nxt [8]ir.Val
		for j := range 8 {
			if (j & step) == 0 {
				a, bVal := v[j], v[j|step]
				nxt[j] = kb.FAdd(a, bVal)
				nxt[j|step] = kb.FSub(a, bVal)
			}
		}
		v = nxt
	}
	cfInv16 := kb.F32(1.0 / 16.0)
	for j := range 8 {
		v[j] = kb.FMul(v[j], cfInv16)
	}
	return v
}

func emitSealFlipSigns256(kb *KB, lane ir.Val, v [8]ir.Val) [8]ir.Val {
	for j := range 8 {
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
type prefillQSANormRoPEKVCtx struct {
	kb           *KB
	vFreq        ir.LocalVar
	vRopePos     ir.LocalVar
	h, tok, lane ir.Val
	c24, c64     ir.Val
	c256, c512   ir.Val
	c12288, cFF  ir.Val
	cfInv256     ir.Val
	cf127        ir.Val
	cfNeg127     ir.Val
	cfEps        ir.Val
	cfMinSc      ir.Val
	isPackLeader ir.Val
	packCol      ir.Val
	qFullBuf     ir.Val
	kInBuf       ir.Val
	vInBuf       ir.Val
	qNormBuf     ir.Val
	kNormBuf     ir.Val
	kCacheU32    ir.Val
	vCacheU32    ir.Val
	kScBuf       ir.Val
	vScBuf       ir.Val
	slot, vPage  ir.Val
	subCell      ir.Val
	isPaged      ir.Val
	cv, sv       ir.Val
}

func (c *prefillQSANormRoPEKVCtx) quantPackStore(dstU32, baseU32, invSc ir.Val, vals [8]ir.Val) {
	kb := c.kb
	for j := range uint32(8) {
		scaled := kb.FMul(vals[j], invSc)
		adj := kb.Select(kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
		adj = kb.FClamp(adj, c.cfNeg127, c.cf127)
		q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToS32(adj)), c.cFF)
		pk := kb.BitOr(
			kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
			kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c.c24)),
		)
		kb.If(c.isPackLeader, func() {
			kb.StoreU32(dstU32, kb.IAdd(baseU32, kb.IAdd(kb.U32(j*8), c.packCol)), pk)
		})
	}
}

func (c *prefillQSANormRoPEKVCtx) emitQ() {
	kb := c.kb
	qBase := kb.IAdd(kb.IMul(c.tok, c.c12288), kb.IMul(c.h, c.c512))
	var v [8]ir.Val
	sq := kb.CF0
	for j := range uint32(8) {
		d := kb.IAdd(c.lane, kb.U32(j*32))
		v[j] = kb.LoadF32(c.qFullBuf, kb.IAdd(qBase, d))
		sq = kb.FMA(v[j], v[j], sq)
	}
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), c.cfInv256), c.cfEps)))
	for j := range uint32(8) {
		d := kb.IAdd(c.lane, kb.U32(j*32))
		v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(c.qNormBuf, d)), invRMS)
	}
	r0 := kb.FSub(kb.FMul(v[0], c.cv), kb.FMul(v[1], c.sv))
	r1 := kb.FAdd(kb.FMul(v[0], c.sv), kb.FMul(v[1], c.cv))
	v[0], v[1] = r0, r1
	for j := range uint32(8) {
		d := kb.IAdd(c.lane, kb.U32(j*32))
		kb.StoreF32(c.qFullBuf, kb.IAdd(qBase, d), v[j])
	}
}

func (c *prefillQSANormRoPEKVCtx) emitKV() {
	kb := c.kb
	kvh := kb.ISub(c.h, c.c24)
	kvBase := kb.IAdd(kb.IMul(c.tok, c.c512), kb.IMul(kvh, c.c256))
	pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(c.vPage, kb.C1), kvh), kb.C2), c.subCell)
	flatCH := kb.IAdd(kb.IMul(c.slot, kb.C2), kvh)
	cellHead := kb.Select(c.isPaged, pagedCH, flatCH)
	cacheU32Base := kb.IMul(cellHead, c.c64)

	var kv [8]ir.Val
	sq := kb.CF0
	for j := range uint32(8) {
		d := kb.IAdd(c.lane, kb.U32(j*32))
		kv[j] = kb.LoadF32(c.kInBuf, kb.IAdd(kvBase, d))
		sq = kb.FMA(kv[j], kv[j], sq)
	}
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), c.cfInv256), c.cfEps)))
	for j := range uint32(8) {
		d := kb.IAdd(c.lane, kb.U32(j*32))
		kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(c.kNormBuf, d)), invRMS)
	}
	r0 := kb.FSub(kb.FMul(kv[0], c.cv), kb.FMul(kv[1], c.sv))
	r1 := kb.FAdd(kb.FMul(kv[0], c.sv), kb.FMul(kv[1], c.cv))
	kv[0], kv[1] = r0, r1
	kMax := kb.CF0
	for j := range 8 {
		kMax = kb.FMax(kMax, kb.FAbs(kv[j]))
	}
	kScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(kMax), c.cf127), c.cfMinSc)
	kb.If(kb.IEq(c.lane, kb.C0), func() { kb.StoreF32(c.kScBuf, cellHead, kScale) })
	c.quantPackStore(c.kCacheU32, cacheU32Base, kb.FDiv(kb.CF1, kScale), kv)

	var vv [8]ir.Val
	vMax := kb.CF0
	for j := range uint32(8) {
		d := kb.IAdd(c.lane, kb.U32(j*32))
		vv[j] = kb.LoadF32(c.vInBuf, kb.IAdd(kvBase, d))
		vMax = kb.FMax(vMax, kb.FAbs(vv[j]))
	}
	vScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(vMax), c.cf127), c.cfMinSc)
	kb.If(kb.IEq(c.lane, kb.C0), func() { kb.StoreF32(c.vScBuf, cellHead, vScale) })
	c.quantPackStore(c.vCacheU32, cacheU32Base, kb.FDiv(kb.CF1, vScale), vv)
}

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
	subID := kb.Shr(lid, kb.C5)
	kvFlags := kb.ArgU32(15)
	skipQ := kb.INe(kb.BitAnd(kvFlags, kb.C2), kb.C0)
	c24 := kb.U32(24)
	c26 := kb.U32(26)
	h := kb.Select(skipQ, kb.IAdd(c24, subID), kb.IAdd(kb.Shl(wg, kb.C3), subID))

	kb.If(kb.ULt(h, c26), func() {
		c := prefillQSANormRoPEKVCtx{
			kb: kb, vFreq: vFreq, vRopePos: vRopePos, h: h, tok: tok, lane: lane, c24: c24,
			qFullBuf: kb.ArgU64(0), kInBuf: kb.ArgU64(1), vInBuf: kb.ArgU64(2),
			qNormBuf: kb.ArgU64(3), kNormBuf: kb.ArgU64(4),
			kCacheU32: kb.ArgU64(5), vCacheU32: kb.ArgU64(6),
			kScBuf: kb.ArgU64(7), vScBuf: kb.ArgU64(8),
		}
		basePos := kb.ArgU32(9)
		resCells := kb.ArgU32(10)
		pos := kb.IAdd(basePos, tok)
		c.slot = kb.UMod(pos, resCells)
		p2sAddr := kb.ArgU64(12)
		invFreqAddr := kb.ArgU64(13)
		mscalePC := kb.ArgF32(14)
		c.isPaged = kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)

		kb.StoreLocal(vVPage, kb.Shr(c.slot, kb.C2))
		kb.If(kb.INeU64(p2sAddr, kb.U64(0)), func() {
			kb.StoreLocal(vVPage, kb.LoadU32(p2sAddr, kb.Shr(pos, kb.C2)))
		})
		c.vPage = kb.LoadLocal(vVPage)
		c.subCell = kb.BitAnd(pos, kb.C3)

		c.c64 = kb.U32(64)
		c.c256 = kb.U32(256)
		c.c512 = kb.U32(512)
		c.c12288 = kb.U32(24 * 512)
		c.cFF = kb.U32(0xFF)
		c.cfInv256 = kb.F32(1.0 / 256.0)
		c.cf127 = kb.F32(127.0)
		c.cfNeg127 = kb.F32(-127.0)
		c.cfEps = kb.F32(1e-6)
		c.cfMinSc = kb.F32(1e-12)
		cfLogFreqStep := kb.F32(float32(math.Log(1e7) * (-2.0 / 64.0)))
		c.isPackLeader = kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		c.packCol = kb.Shr(lane, kb.C2)

		kb.IfElse(kb.INeU64(invFreqAddr, kb.U64(0)), func() {
			kb.StoreLocal(vFreq, kb.LoadF32(invFreqAddr, lane))
		}, func() {
			kb.StoreLocal(vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), cfLogFreqStep)))
		})
		pos3DAddr := kb.ArgU64(16)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), kb.LoadLocal(vFreq))
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		c.cv = kb.FMul(cRaw, mscale)
		c.sv = kb.FMul(sRaw, mscale)

		kb.IfElse(kb.ULt(h, c24), c.emitQ, c.emitKV)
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

type qsaScorerCoopV2Ctx struct {
	kb                      *KB
	smemK, smemQ            ir.SharedArray
	accSc                   [2][2][8]ir.LocalVar
	vC                      [2][2]ir.LocalVar
	wgB, wgT, lid, lane     ir.Val
	subM, subN              ir.Val
	basePos, T, nBlocks     ir.Val
	t0, b0                  ir.Val
	c10, c15, c20, c34, c64 ir.Val
	c68, c128               ir.Val
	qAddr, kV4Buf           ir.Val
	scV4Buf, gmBuf, qIsF16  ir.Val
	cfClampHi, cfNegInf     ir.Val
	cV4Zero, cV4UZero       ir.Val
	subMInWG, subNInWG      ir.Val
}

func (c *qsaScorerCoopV2Ctx) loadQTileF16(qRowF16, qColF16V4, qColF16U32, hF16V4Off, kF16V4 ir.Val) {
	kb := c.kb
	for rStep := uint32(0); rStep < 128; rStep += 64 {
		rLoc := kb.IAdd(qRowF16, kb.U32(rStep))
		tGlob := kb.IAdd(c.t0, rLoc)
		tOk := kb.ULt(tGlob, c.T)
		tSafe := kb.Select(tOk, tGlob, kb.C0)
		qv := kb.Select(tOk, kb.LoadVec4U32(c.qAddr, kb.IAdd(kb.IAdd(kb.Shl(tSafe, kb.C6), hF16V4Off), kb.IAdd(kF16V4, qColF16V4))), c.cV4UZero)
		smBase := kb.IAdd(kb.IMul(rLoc, c.c20), qColF16U32)
		for wi := range uint32(4) {
			kb.StoreShared(c.smemQ, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(qv, wi))
		}
	}
}

func (c *qsaScorerCoopV2Ctx) loadQTileF32(qRow0, qColV4, qColU32, hV4Off, kV4 ir.Val) {
	kb := c.kb
	for rStep := uint32(0); rStep < 128; rStep += 32 {
		rLoc := kb.IAdd(qRow0, kb.U32(rStep))
		tGlob := kb.IAdd(c.t0, rLoc)
		tOk := kb.ULt(tGlob, c.T)
		tSafe := kb.Select(tOk, tGlob, kb.C0)
		qv := kb.Select(tOk, kb.LoadVec4F32(c.qAddr, kb.IAdd(kb.IAdd(kb.IMul(tSafe, c.c128), hV4Off), kb.IAdd(kV4, qColV4))), c.cV4Zero)
		smBase := kb.IAdd(kb.IMul(rLoc, c.c20), qColU32)
		kb.StoreShared(c.smemQ, smBase, kb.PackHalf2x16(kb.Extract(qv, 0), kb.Extract(qv, 1)))
		kb.StoreShared(c.smemQ, kb.IAdd(smBase, kb.C1), kb.PackHalf2x16(kb.Extract(qv, 2), kb.Extract(qv, 3)))
	}
}

func (c *qsaScorerCoopV2Ctx) stageKAndLoopHeads() {
	kb := c.kb
	kRow0 := kb.Shr(c.lid, kb.C5)
	kColV4 := kb.BitAnd(c.lid, kb.U32(31))
	kColU32 := kb.Shl(kColV4, kb.C1)
	kb.ForU32(kb.C0, c.c64, kb.C8, func(rStep ir.Val) {
		rLoc := kb.IAdd(kRow0, rStep)
		bGlob := kb.IAdd(c.b0, rLoc)
		bOk := kb.ULt(bGlob, c.nBlocks)
		bSafe := kb.Select(bOk, bGlob, kb.C0)
		kv := kb.Select(bOk, kb.LoadVec4F32(c.kV4Buf, kb.IAdd(kb.Shl(bSafe, kb.C5), kColV4)), c.cV4Zero)
		smBase := kb.IAdd(kb.IMul(rLoc, c.c68), kColU32)
		kb.StoreShared(c.smemK, smBase, kb.PackHalf2x16(kb.Extract(kv, 0), kb.Extract(kv, 1)))
		kb.StoreShared(c.smemK, kb.IAdd(smBase, kb.C1), kb.PackHalf2x16(kb.Extract(kv, 2), kb.Extract(kv, 3)))
	})
	qRow0 := kb.Shr(c.lid, kb.C3)
	qColV4 := kb.BitAnd(c.lid, kb.C7)
	qColU32 := kb.Shl(qColV4, kb.C1)
	qRowF16 := kb.Shr(c.lid, kb.C2)
	qColF16V4 := kb.BitAnd(c.lid, kb.C3)
	qColF16U32 := kb.Shl(qColF16V4, kb.C2)
	c.subMInWG = kb.Shl(c.subM, kb.C5)
	c.subNInWG = kb.Shl(c.subN, kb.C5)

	kb.ForU32(kb.C0, kb.C4, kb.C1, func(h ir.Val) {
		for tm := range 2 {
			for tn := range 2 {
				kb.StoreLocal(c.vC[tm][tn], kb.WMMAZero(ir.TMatC_F32))
			}
		}
		hV4Off := kb.Shl(h, kb.C5)
		hF16V4Off := kb.Shl(h, kb.C4)
		kb.ForU32(kb.C0, c.c128, kb.C32, func(kBase ir.Val) {
			kV4 := kb.Shr(kBase, kb.C2)
			kF16V4 := kb.Shr(kBase, kb.C3)
			kU32 := kb.Shr(kBase, kb.C1)
			kb.IfElse(c.qIsF16, func() {
				c.loadQTileF16(qRowF16, qColF16V4, qColF16U32, hF16V4Off, kF16V4)
			}, func() {
				c.loadQTileF32(qRow0, qColV4, qColU32, hV4Off, kV4)
			})
			kb.WorkgroupBarrier()
			c.emitWMMAStep(kU32)
			kb.WorkgroupBarrier()
		})
		c.accumHeadScores()
	})
}

func (c *qsaScorerCoopV2Ctx) accumHeadScores() {
	kb := c.kb
	for tm := range 2 {
		for tn := range 2 {
			cMat := kb.LoadLocal(c.vC[tm][tn])
			for e := range uint32(8) {
				dot := kb.WMMAExtract(cMat, e)
				prev := kb.LoadLocal(c.accSc[tm][tn][e])
				kb.StoreLocal(c.accSc[tm][tn][e], kb.FAdd(prev, kb.FMax(dot, kb.CF0)))
			}
		}
	}
}

func (c *qsaScorerCoopV2Ctx) emitWMMAStep(kU32 ir.Val) {
	kb := c.kb
	var curC [2][2]ir.Val
	for tm := range 2 {
		for tn := range 2 {
			curC[tm][tn] = kb.LoadLocal(c.vC[tm][tn])
		}
	}
	for ks := range uint32(2) {
		var mA [2]ir.Val
		for tm := range uint32(2) {
			rowM := kb.IAdd(c.subMInWG, kb.U32(tm*16))
			mA[tm] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, c.smemQ, kb.IAdd(kb.IMul(rowM, c.c20), kb.U32(ks*8)), c.c20, ir.WMMARowMajor)
		}
		kColOffU32 := kb.IAdd(kU32, kb.U32(ks*8))
		var mB [2]ir.Val
		for tn := range uint32(2) {
			rowN := kb.IAdd(c.subNInWG, kb.U32(tn*16))
			mB[tn] = kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, c.smemK, kb.IAdd(kb.IMul(rowN, c.c68), kColOffU32), c.c68, ir.WMMAColMajor)
		}
		for tm := range 2 {
			for tn := range 2 {
				curC[tm][tn] = kb.WMMAMulAdd(mA[tm], mB[tn], curC[tm][tn])
			}
		}
	}
	for tm := range 2 {
		for tn := range 2 {
			kb.StoreLocal(c.vC[tm][tn], curC[tm][tn])
		}
	}
}

func (c *qsaScorerCoopV2Ctx) emitEpilogue() {
	kb := c.kb
	nGroups := kb.Shr(kb.IAdd(c.nBlocks, kb.C7), kb.C3)
	rnLane := kb.BitAnd(c.lane, c.c15)
	rmBase := kb.Shl(kb.Shr(c.lane, kb.C4), kb.C3)
	isEvenLane := kb.IEq(kb.BitAnd(c.lane, kb.C1), kb.C0)
	isGrpLeader := kb.IEq(kb.BitAnd(c.lane, kb.C7), kb.C0)
	for tm := range uint32(2) {
		tLocBase := kb.IAdd(c.subMInWG, kb.U32(tm*16))
		for tn := range uint32(2) {
			bLoc := kb.IAdd(c.subNInWG, kb.IAdd(kb.U32(tn*16), rnLane))
			bGlob := kb.IAdd(c.b0, bLoc)
			bOk := kb.ULt(bGlob, c.nBlocks)
			bPairLoc := kb.Shr(bLoc, kb.C1)
			gLoc := kb.Shr(bLoc, kb.C3)
			for e := range uint32(8) {
				tLoc := kb.IAdd(tLocBase, kb.IAdd(rmBase, kb.U32(e)))
				tGlob := kb.IAdd(c.t0, tLoc)
				nValidB := kb.Shr(kb.IAdd(kb.IAdd(c.basePos, tGlob), kb.C1), kb.C2)
				sc := kb.LoadLocal(c.accSc[tm][tn][e])
				causalOk := kb.LogAnd(bOk, kb.ULt(bGlob, nValidB))
				clampedSc := kb.Select(causalOk, kb.FClamp(sc, kb.CF0, c.cfClampHi), kb.CF0)
				sF32 := kb.UnpackFP16Low(kb.F32ToFP16Bits(clampedSc))
				partner := kb.SubgroupShuffleXor(sF32, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreShared(c.smemK, kb.IAdd(kb.IMul(tLoc, c.c34), bPairLoc), kb.PackHalf2x16(sF32, partner))
				})
				gmIn := kb.Select(causalOk, sF32, c.cfNegInf)
				gMax := kb.FMax(gmIn, kb.SubgroupShuffleXor(gmIn, kb.C1))
				gMax = kb.FMax(gMax, kb.SubgroupShuffleXor(gMax, kb.C2))
				gMax = kb.FMax(gMax, kb.SubgroupShuffleXor(gMax, kb.C4))
				kb.If(isGrpLeader, func() {
					kb.StoreShared(c.smemQ, kb.IAdd(kb.IMul(tLoc, c.c10), gLoc), kb.F32ToU32Bits(gMax))
				})
			}
		}
	}
	kb.WorkgroupBarrier()
	stR := kb.Shr(c.lid, kb.C3)
	stC8 := kb.BitAnd(c.lid, kb.C7)
	stCU32 := kb.Shl(stC8, kb.C2)
	gGlob := kb.IAdd(kb.Shr(c.b0, kb.C3), stC8)
	gOk := kb.ULt(gGlob, nGroups)
	for pass := range uint32(4) {
		tLoc := kb.IAdd(kb.U32(pass*32), stR)
		tGlob := kb.IAdd(c.t0, tLoc)
		kb.If(kb.LogAnd(kb.ULt(tGlob, c.T), gOk), func() {
			sBase := kb.IAdd(kb.IMul(tLoc, c.c34), stCU32)
			v4 := kb.ConstructVec4U32(
				kb.LoadShared(c.smemK, sBase),
				kb.LoadShared(c.smemK, kb.IAdd(sBase, kb.C1)),
				kb.LoadShared(c.smemK, kb.IAdd(sBase, kb.C2)),
				kb.LoadShared(c.smemK, kb.IAdd(sBase, kb.C3)),
			)
			outIdx := kb.IAdd(kb.IMul(tGlob, nGroups), gGlob)
			kb.StoreVec4U32NT(c.scV4Buf, outIdx, v4)
			kb.StoreF32NT(c.gmBuf, outIdx, kb.U32BitsToF32(kb.LoadShared(c.smemQ, kb.IAdd(kb.IMul(tLoc, c.c10), stC8))))
		})
	}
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
	c := qsaScorerCoopV2Ctx{
		kb: kb, smemK: kb.DeclareSharedU32(64 * 68), smemQ: kb.DeclareSharedU32(128 * 20),
	}
	for tm := range 2 {
		for tn := range 2 {
			c.vC[tm][tn] = kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))
			for e := range 8 {
				c.accSc[tm][tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
			}
		}
	}
	c.wgB = kb.WGIdX()
	c.wgT = kb.WGIdY()
	c.lid = kb.LocalIdx()
	c.lane = kb.SubLane()
	subID := kb.Shr(c.lid, kb.C5)
	c.subM = kb.Shr(subID, kb.C1)
	c.subN = kb.BitAnd(subID, kb.C1)
	c.basePos = kb.ArgU32(6)
	c.T = kb.ArgU32(7)
	c.nBlocks = kb.ArgU32(8)
	c.c10 = kb.U32(10)
	c.c15 = kb.U32(15)
	c.c20 = kb.U32(20)
	c.c34 = kb.U32(34)
	c.c64 = kb.U32(64)
	c.c68 = kb.U32(68)
	c.c128 = kb.U32(128)
	c.t0 = kb.IMul(c.wgT, c.c128)
	c.b0 = kb.IMul(c.wgB, c.c64)
	lastT := kb.IAdd(c.t0, kb.U32(127))
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(c.basePos, lastT), kb.C1), kb.C2)
	kb.If(kb.LogAnd(kb.ULt(c.t0, c.T), kb.ULt(c.b0, maxValidB)), func() {
		c.qAddr = kb.ArgU64(0)
		c.kV4Buf = kb.ArgU64(1)
		c.scV4Buf = kb.ArgU64(2)
		c.gmBuf = kb.ArgU64(3)
		scFlags := kb.ArgU32(14)
		c.qIsF16 = kb.INe(kb.BitAnd(scFlags, kb.C1), kb.C0)
		c.cfClampHi = kb.F32(65504.0)
		c.cfNegInf = kb.F32(-3.4028234e38)
		c.cV4Zero = kb.ConstructVec4F32(kb.CF0, kb.CF0, kb.CF0, kb.CF0)
		c.cV4UZero = kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)
		c.stageKAndLoopHeads()
		c.emitEpilogue()
	})
	return kb.Build()
}
