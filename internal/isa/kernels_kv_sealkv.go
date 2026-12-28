package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SealKVPrepPushConst (104 bytes <= 128 B) for QSANormRoPEKVSealPrepSpec.
type SealKVPrepPushConst struct {
	QFullAddr       uint64 // [T, 24*512] f32 (in-place RMSNorm + YaRN RoPE on Q[0..255])
	KInAddr         uint64 // [T, 2*256] f32
	VInAddr         uint64 // [T, 2*256] f32
	QNormWAddr      uint64 // [256] f32
	KNormWAddr      uint64 // [256] f32
	SinkKVAddr      uint64 // [128, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V'
	WinKVAddr       uint64 // [512, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V' ring (pos & 511)
	StageKVAddr     uint64 // optional [T, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V' (for Prefill)
	RoPEInvFreqAddr uint64
	Pos3DAddr       uint64
	BasePos         uint32
	T               uint32
	RoPEMScale      float32
	Flags           uint32 // bit 0 = also apply RHT256 forward rotation to Q in-place (for fast V5Rot / SplitKV)
	BasePosPtr      uint64 // optional ReBAR [1] u32 live basePos (0 = use BasePos)
}

// QSANormRoPEKVSealPrepSpec applies Q/K RMSNorm + partial YaRN RoPE(64) + RHT256 rotation on K & V,
// storing exact FP16x2 rotated K'/V' into SinkKV (pos < 128), WinKV ring (pos & 511), and optional StageKV.
// Grid = (4, T, 1) [8 heads/WG], local_size_x = 256.
func QSANormRoPEKVSealPrepSpec() rdna4.KernelSpec {
	return BuildQSANormRoPEKVSealPrepRawSpec()
}

func qsaNormRoPEKVSealPrepIRSpec() rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84, 88, 92, 96}
	kb := NewKB("qsa_norm_rope_kv_seal_prep", localX, pcTypes, pcOffs)

	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vFreq := kb.DeclareLocal(ir.TF32, kb.CF0)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7
	h := kb.IAdd(kb.Shl(wg, kb.C3), subID)
	c26 := kb.U32(26)

	kb.If(kb.ULt(h, c26), func() {
		qFullBuf := kb.ArgU64(0)
		kInBuf := kb.ArgU64(1)
		vInBuf := kb.ArgU64(2)
		qNormBuf := kb.ArgU64(3)
		kNormBuf := kb.ArgU64(4)
		sinkU32 := kb.ArgU64(5)
		winU32 := kb.ArgU64(6)
		stageAddr := kb.ArgU64(7)
		invFreqAddr := kb.ArgU64(8)
		pos3DAddr := kb.ArgU64(9)
		basePosPC := kb.ArgU32(10)
		tokCount := kb.ArgU32(11)
		mscalePC := kb.ArgF32(12)
		prepFlags := kb.ArgU32(13)
		basePosPtr := kb.ArgU64(14)
		rotQInPlace := kb.INe(kb.BitAnd(prepFlags, kb.C1), kb.C0)

		cU64Zero := kb.U64(0)
		kb.StoreLocal(vBasePos, basePosPC)
		kb.If(kb.INeU64(basePosPtr, cU64Zero), func() {
			kb.StoreLocal(vBasePos, kb.LoadU32(basePosPtr, kb.C0))
		})
		basePos := kb.LoadLocal(vBasePos)

		pos := kb.IAdd(basePos, tok)
		hasStage := kb.INeU64(stageAddr, cU64Zero)

		c24 := kb.U32(24)
		c128 := kb.U32(128)
		c256 := kb.U32(256)
		c511 := kb.U32(511)
		c512 := kb.U32(512)
		c12288 := kb.U32(24 * 512)
		cfInv256 := kb.F32(1.0 / 256.0)
		cfEps := kb.F32(1e-6)
		cfLogFreqStep := kb.F32(float32(math.Log(1e7) * (-2.0 / 64.0)))

		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			kb.StoreLocal(vFreq, kb.LoadF32(invFreqAddr, lane))
		}, func() {
			kb.StoreLocal(vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), cfLogFreqStep)))
		})
		freq := kb.LoadLocal(vFreq)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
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
			kb.IfElse(rotQInPlace, func() {
				qRot := emitSealRHT256Fwd(kb, lane, v)
				for j := uint32(0); j < 8; j++ {
					d := kb.IAdd(lane, kb.U32(j*32))
					kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), qRot[j])
				}
			}, func() {
				for j := uint32(0); j < 8; j++ {
					d := kb.IAdd(lane, kb.U32(j*32))
					kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), v[j])
				}
			})
		}, func() {
			kvh := kb.ISub(h, c24)
			kvBase := kb.IAdd(kb.IMul(tok, c512), kb.IMul(kvh, c256))

			// K: RMSNorm + RoPE + RHT256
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
			kRot := emitSealRHT256Fwd(kb, lane, kv)

			// V: RHT256
			var vv [8]ir.Val
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				vv[j] = kb.LoadF32(vInBuf, kb.IAdd(kvBase, d))
			}
			vRot := emitSealRHT256Fwd(kb, lane, vv)

			// Pack FP16x2 contiguously by d (word = j*16 + (lane>>1) == d>>1)
			isEven := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
			halfLane := kb.Shr(lane, kb.C1) // 0..15
			isSink := kb.ULt(pos, c128)
			writeWin := kb.UGe(kb.IAdd(tok, c512), tokCount)
			winSlot := kb.BitAnd(pos, c511)

			storeSide := func(rot [8]ir.Val, side uint32) {
				cSide := kb.U32(side)
				sinkBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(pos, kb.C1), kvh), kb.C1), cSide), c128)
				winBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(winSlot, kb.C1), kvh), kb.C1), cSide), c128)
				stgBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tok, kb.C1), kvh), kb.C1), cSide), c128)
				for j := uint32(0); j < 8; j++ {
					partner := kb.SubgroupShuffleXor(rot[j], kb.C1)
					kb.If(isEven, func() {
						pk := kb.PackHalf2x16(rot[j], partner)
						wOff := kb.IAdd(kb.U32(j*16), halfLane)
						kb.If(isSink, func() {
							kb.StoreU32(sinkU32, kb.IAdd(sinkBase, wOff), pk)
						})
						kb.If(writeWin, func() {
							kb.StoreU32(winU32, kb.IAdd(winBase, wOff), pk)
						})
						kb.If(hasStage, func() {
							kb.StoreU32(stageAddr, kb.IAdd(stgBase, wOff), pk)
						})
					})
				}
			}
			storeSide(kRot, 0)
			storeSide(vRot, 1)
		})
	})
	return kb.Build()
}

// SealKVBlockMeanPushConst (56 bytes <= 128 B) for SealKVBlockMeanSpec.
type SealKVBlockMeanPushConst struct {
	WinKVAddr    uint64 // [512, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V' ring
	StageKVAddr  uint64 // optional [T, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V'
	MeanAddr     uint64 // [maxBlocks, 2 kvh, 68 u32] INT4 block means + FP32 scales
	ResNormAddr  uint64 // [numBlocks*16, 2 kvh, 2 side, 256 f32] normalized residual (x - mu_hat) * (2/sd)
	ResScaleAddr uint64 // [numBlocks*16, 2 kvh, 2 side] u32 packed FP16x2 {sd0*0.5, sd1*0.5}
	StartBlock   uint32 // first 16-token block index to seal (tok0 = StartBlock * 16)
	StageBasePos uint32 // logical token position of StageKV[0] (used when StageKVAddr != 0)
	StageT       uint32 // valid token count in StageKV
	Pad          uint32
}

// SealKVBlockMeanSpec computes INT4 Block-Mean Subtraction (BMS) + per-128-half residual std normalization
// for sealed 16-token blocks (exact match to sealkv/codec.py + sealkv/csrc/rocm/seal.hip).
// Grid = (numBlocks, 2 kvh, 2 sides [0=K, 1=V]), local_size_x = 256 (1 thread per dim d=0..255).
func SealKVBlockMeanSpec() rdna4.KernelSpec {
	return BuildSealKVBlockMeanRawSpec()
}

func sealKVBlockMeanIRSpec() rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKB("sealkv_block_mean", localX, pcTypes, pcOffs)

	smemPeak := kb.DeclareSharedF32(8)
	smemSum := kb.DeclareSharedF32(8)
	smemSq := kb.DeclareSharedF32(8)

	var vTok [16]ir.LocalVar
	for i := 0; i < 16; i++ {
		vTok[i] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	vVal := kb.DeclareLocal(ir.TF32, kb.CF0)

	winU32 := kb.ArgU64(0)
	stageAddr := kb.ArgU64(1)
	meanAddr := kb.ArgU64(2)
	resNormF32 := kb.ArgU64(3)
	resScU32 := kb.ArgU64(4)
	startBlk := kb.ArgU32(5)
	stageBase := kb.ArgU32(6)
	stageT := kb.ArgU32(7)

	blkLocal := kb.WGIdX()
	kvh := kb.WGIdY()
	side := kb.WGIdZ()
	d := kb.LocalIdx() // 0..255
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5) // 0..7

	blk := kb.IAdd(startBlk, blkLocal)
	tok0 := kb.Shl(blk, kb.C4) // blk * 16
	cU64Zero := kb.U64(0)
	hasStage := kb.INeU64(stageAddr, cU64Zero)
	stageEnd := kb.IAdd(stageBase, stageT)

	c64 := kb.U32(64)
	c68 := kb.U32(SealKVMeanU32PerH)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c511 := kb.U32(511)
	cF := kb.U32(0xF)
	cfInv16 := kb.F32(1.0 / 16.0)
	cfInv7 := kb.F32(1.0 / 7.0)
	cfInv128 := kb.F32(1.0 / 128.0)
	cf2 := kb.F32(2.0)
	cfHalf := kb.CFHalf
	cf8 := kb.F32(8.0)
	cf15 := kb.F32(15.0)
	cfMinSc := kb.F32(1e-30)
	cfMinSD := kb.F32(1e-12)

	wordInVec := kb.Shr(d, kb.C1) // 0..127
	isOddD := kb.INe(kb.BitAnd(d, kb.C1), kb.C0)

	// 1. Load all 16 tokens for dim d
	for i := uint32(0); i < 16; i++ {
		tPos := kb.IAdd(tok0, kb.U32(i))
		inStage := kb.LogAnd(hasStage, kb.LogAnd(kb.UGe(tPos, stageBase), kb.ULt(tPos, stageEnd)))
		kb.IfElse(inStage, func() {
			sTok := kb.ISub(tPos, stageBase)
			base := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(sTok, kb.C1), kvh), kb.C1), side), c128)
			pk := kb.LoadU32(stageAddr, kb.IAdd(base, wordInVec))
			val := kb.Select(isOddD, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
			kb.StoreLocal(vVal, val)
		}, func() {
			wSlot := kb.BitAnd(tPos, c511)
			base := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), side), c128)
			pk := kb.LoadU32(winU32, kb.IAdd(base, wordInVec))
			val := kb.Select(isOddD, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
			kb.StoreLocal(vVal, val)
		})
		kb.StoreLocal(vTok[i], kb.LoadLocal(vVal))
	}

	// 2. Pairwise tree sum for exact block mean
	var tr [16]ir.Val
	for i := 0; i < 16; i++ {
		tr[i] = kb.LoadLocal(vTok[i])
	}
	for stride := 1; stride < 16; stride <<= 1 {
		for i := 0; i < 16; i += stride * 2 {
			tr[i] = kb.FAdd(tr[i], tr[i+stride])
		}
	}
	mean := kb.FMul(tr[0], cfInv16)

	// 3. Max-abs across all 256 dims -> INT4 block mean scale
	wMax := kb.SubgroupFMax(kb.FAbs(mean))
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreShared(smemPeak, subID, wMax)
	})
	kb.WorkgroupBarrier()
	hi := kb.LoadShared(smemPeak, kb.C0)
	for w := uint32(1); w < 8; w++ {
		hi = kb.FMax(hi, kb.LoadShared(smemPeak, kb.U32(w)))
	}
	muScale := kb.FMul(hi, cfInv7)
	safeMuSc := kb.FMax(muScale, cfMinSc)
	qF := kb.FClamp(kb.FAdd(kb.Rndne(kb.FDiv(mean, safeMuSc)), cf8), kb.CF0, cf15)
	nib := kb.BitAnd(kb.F32ToU32(qF), cF)
	deqMu := kb.FMul(kb.FSub(kb.U32ToF32(nib), cf8), muScale)

	// Pack 8 consecutive lanes' INT4 nibbles into 1 u32 -> store in meanBuf[(blk*2+kvh)*68 + side*32 + (d>>3)]
	n1 := kb.SubgroupShuffleXor(nib, kb.C1)
	p2 := kb.BitOr(nib, kb.Shl(n1, kb.C4))
	p2n := kb.SubgroupShuffleXor(p2, kb.C2)
	p4 := kb.BitOr(p2, kb.Shl(p2n, kb.C8))
	p4n := kb.SubgroupShuffleXor(p4, kb.C4)
	p8 := kb.BitOr(p4, kb.Shl(p4n, kb.C16))
	recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)
	kb.If(kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0), func() {
		dstWord := kb.IAdd(recBase, kb.IAdd(kb.Shl(side, kb.C5), kb.Shr(d, kb.C3)))
		kb.StoreU32(meanAddr, dstWord, p8)
	})
	kb.If(kb.IEq(d, kb.C0), func() {
		kb.StoreF32(meanAddr, kb.IAdd(recBase, kb.IAdd(c64, side)), muScale)
	})

	// 4. For each of the 16 tokens: subtract deqMu, compute per-128-dim-half std, write normRes & scale
	isHiHalf := kb.UGe(d, c128)
	for i := uint32(0); i < 16; i++ {
		raw := kb.LoadLocal(vTok[i])
		res := kb.FSub(raw, deqMu)
		sW := kb.SubgroupFAdd(res)
		sqW := kb.SubgroupFAdd(kb.FMul(res, res))
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreShared(smemSum, subID, sW)
			kb.StoreShared(smemSq, subID, sqW)
		})
		kb.WorkgroupBarrier()

		sum0 := kb.FAdd(kb.FAdd(kb.LoadShared(smemSum, kb.C0), kb.LoadShared(smemSum, kb.C1)),
			kb.FAdd(kb.LoadShared(smemSum, kb.C2), kb.LoadShared(smemSum, kb.C3)))
		sq0 := kb.FAdd(kb.FAdd(kb.LoadShared(smemSq, kb.C0), kb.LoadShared(smemSq, kb.C1)),
			kb.FAdd(kb.LoadShared(smemSq, kb.C2), kb.LoadShared(smemSq, kb.C3)))
		m0 := kb.FMul(sum0, cfInv128)
		sd0 := kb.FMax(kb.Sqrt(kb.FMax(kb.FSub(kb.FMul(sq0, cfInv128), kb.FMul(m0, m0)), kb.CF0)), cfMinSD)

		sum1 := kb.FAdd(kb.FAdd(kb.LoadShared(smemSum, kb.C4), kb.LoadShared(smemSum, kb.C5)),
			kb.FAdd(kb.LoadShared(smemSum, kb.C6), kb.LoadShared(smemSum, kb.C7)))
		sq1 := kb.FAdd(kb.FAdd(kb.LoadShared(smemSq, kb.C4), kb.LoadShared(smemSq, kb.C5)),
			kb.FAdd(kb.LoadShared(smemSq, kb.C6), kb.LoadShared(smemSq, kb.C7)))
		m1 := kb.FMul(sum1, cfInv128)
		sd1 := kb.FMax(kb.Sqrt(kb.FMax(kb.FSub(kb.FMul(sq1, cfInv128), kb.FMul(m1, m1)), kb.CF0)), cfMinSD)

		mySD := kb.Select(isHiHalf, sd1, sd0)
		normVal := kb.FMul(res, kb.FDiv(cf2, mySD))

		tokLocal := kb.IAdd(kb.Shl(blkLocal, kb.C4), kb.U32(i))
		rowIdx := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tokLocal, kb.C1), kvh), kb.C1), side)
		kb.StoreF32(resNormF32, kb.IAdd(kb.IMul(rowIdx, c256), d), normVal)
		kb.If(kb.IEq(d, kb.C0), func() {
			kb.StoreU32(resScU32, rowIdx, kb.PackHalf2x16(kb.FMul(sd0, cfHalf), kb.FMul(sd1, cfHalf)))
		})
		kb.WorkgroupBarrier()
	}
	return kb.Build()
}

// SealKVViterbiPushConst (72 bytes <= 128 B) for SealKVViterbiEncode*Spec.
type SealKVViterbiPushConst struct {
	ResNormAddr    uint64 // [numTokens, 2 kvh, 2 side, 256 f32] normalized residual
	ResScaleAddr   uint64 // [numTokens, 2 kvh, 2 side] u32 FP16x2 {sc0, sc1}
	CodebookAddr   uint64 // [1024] f32 exact L=10 CPTC codebook
	CacheCodeAddr  uint64 // VRAM paged cache K or V codes
	CacheScaleAddr uint64 // VRAM paged cache K or V scales
	PageToSlotAddr uint64 // [maxPages] u32 logicalPage -> VRAM vSlot (0xFFFFFFFF -> SysRAM fallback)
	SysDirAddr     uint64 // [KVSysMaxSegs*4] u64 segmented SysRAM directory (optional)
	StartTok       uint32 // first logical token index (= StartBlock * 16)
	Side           uint32 // 0 = K, 1 = V
	TotalJobs      uint32 // optional persistent grid-stride total jobs (0 = 1 job per WG)
	GridStride     uint32 // optional persistent grid-stride step (= launched gridX)
}

// SealKVAttnPushConst (128 bytes <= 128 B) for QSAAttentionSealKVSpec.
type SealKVAttnPushConst struct {
	QFullAddr      uint64 // 0:  [T, 24*512] f32
	KCacheAddr     uint64 // 8:  VRAM sealed K codes
	VCacheAddr     uint64 // 16: VRAM sealed V codes
	KScaleAddr     uint64 // 24: VRAM sealed K FP16x2 scales
	VScaleAddr     uint64 // 32: VRAM sealed V FP16x2 scales
	SelAddr        uint64 // 40: [T, SelStride] u32 logical cell IDs
	WidthsAddr     uint64 // 48: [T] u32
	OutAddr        uint64 // 56: [T, 24*256] f32 or f16
	PageToSlotAddr uint64 // 64: [maxPages] u32
	SysDirAddr     uint64 // 72: [KVSysMaxSegs*4] u64 (segmented SysRAM GTT)
	SinkKVAddr     uint64 // 80: [128, 2, 2, 128 u32] exact FP16 rotated K'/V'
	WinKVAddr      uint64 // 88: [512, 2, 2, 128 u32] exact FP16 rotated K'/V' ring
	MeanAddr       uint64 // 96: [maxBlocks, 2, 68 u32] INT4 block means + FP32 scales
	CodebookAddr   uint64 // 104: [1024] f32 L=10 CPTC codebook
	SelStride      uint32 // 112
	SealedEnd      uint32 // 116: tokens in [128 .. SealedEnd) are sealed; <128 in Sink, >=SealedEnd in Win
	PadOutF16      uint32 // 120: 0=F32 out, 1=FP16 out
	Pad            uint32 // 124
}

// QSAAttentionSealKVSpec computes causal 12:1 GQA attention over 3-region SealKV caches
// (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS middle).
// Grid = (24, T, 1), local_size_x = 256.
func QSAAttentionSealKVSpec(kBits, vBits int) rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116, 120, 124}
	kb := NewKB(fmt.Sprintf("qsa_attention_sealkv_k%dv%d", kBits, vBits), localX, pcTypes, pcOffs)

	smemCB := kb.DeclareSharedF32(1024)
	smemM := kb.DeclareSharedF32(8)
	smemL := kb.DeclareSharedF32(8)
	smemAcc := kb.DeclareSharedF32(8 * 256)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	vLogit := kb.DeclareLocal(ir.TF32, kb.CF0)
	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffKSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffVSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	var vAcc [8]ir.LocalVar
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	qFullF32 := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selBuf := kb.ArgU64(5)
	widthsBuf := kb.ArgU64(6)
	outAddr := kb.ArgU64(7)
	p2sAddr := kb.ArgU64(8)
	sysDirAddr := kb.ArgU64(9)
	sinkU32 := kb.ArgU64(10)
	winU32 := kb.ArgU64(11)
	meanAddr := kb.ArgU64(12)
	cbF32 := kb.ArgU64(13)
	selStride := kb.ArgU32(14)
	sealedEnd := kb.ArgU32(15)
	padOutF16 := kb.ArgU32(16)

	// Load 1,024-entry L=10 CPTC codebook into LDS once per workgroup (4 loads/thread)
	for c := uint32(0); c < 4; c++ {
		idx := kb.IAdd(lid, kb.U32(c*256))
		kb.StoreShared(smemCB, idx, kb.LoadF32(cbF32, idx))
	}
	kb.WorkgroupBarrier()

	cU64Zero := kb.U64(0)
	cInvalid := kb.U32(0xFFFFFFFF)
	cSegShift := kb.U32(KVSysSegShift)
	cSegMask := kb.U32(KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysDirAddr, cU64Zero)
	outIsF16 := kb.INe(padOutF16, kb.C0)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.U32(12)
	c22 := kb.U32(22)
	c31 := kb.U32(31)
	c64 := kb.U32(64)
	c65 := kb.U32(65)
	c68 := kb.U32(SealKVMeanU32PerH)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c511 := kb.U32(511)
	c512 := kb.U32(512)
	c1023 := kb.U32(1023)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cF := kb.U32(0xF)
	cf8 := kb.F32(8.0)
	cfInvSqrt256 := kb.F32(1.0 / 16.0)

	kvh := kb.UDiv(qh, c12)
	qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	var q8 [8]ir.Val
	for j := uint32(0); j < 8; j++ {
		q8[j] = kb.LoadF32(qFullF32, kb.IAdd(qBase, kb.IAdd(lane, kb.U32(j*32))))
	}
	qRot := emitSealRHT256Fwd(kb, lane, q8)

	isOddLane := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)
	halfLane := kb.Shr(lane, kb.C1)
	muWordInSub := kb.Shr(lane, kb.C3)
	muShift := kb.Shl(kb.BitAnd(lane, kb.C7), kb.C2)

	decodeCPTC := func(bufU32, halfBaseU32 ir.Val, jLocal uint32, bits int) ir.Val {
		nWords := uint32(4 * bits)
		cNWMask := kb.U32(nWords - 1)
		cBits := kb.U32(uint32(bits))
		dLocal := kb.IAdd(lane, kb.U32(jLocal*32))
		bitPos := kb.IMul(dLocal, cBits)
		wIdx := kb.Shr(bitPos, kb.C5)
		wNxt := kb.BitAnd(kb.IAdd(wIdx, kb.C1), cNWMask)
		sh := kb.BitAnd(bitPos, c31)
		w0 := kb.LoadU32(bufU32, kb.IAdd(halfBaseU32, wIdx))
		lo := kb.Shr(w0, sh)
		needHi := kb.UGt(sh, c22)
		safeShHi := kb.Select(needHi, kb.ISub(kb.C32, sh), kb.C0)
		w1 := kb.LoadU32(bufU32, kb.IAdd(halfBaseU32, wNxt))
		hi := kb.Select(needHi, kb.Shl(w1, safeShHi), kb.C0)
		win := kb.BitAnd(kb.BitOr(lo, hi), c1023)
		return kb.LoadShared(smemCB, win)
	}

	kWordsHalf := kb.U32(uint32(4 * kBits))
	kWordsCell := kb.U32(uint32(8 * kBits))
	vWordsHalf := kb.U32(uint32(4 * vBits))
	vWordsCell := kb.U32(uint32(8 * vBits))

	kb.ForU32(subID, width, kb.C8, func(si ir.Val) {
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, si))
		isSink := kb.ULt(slot, c128)
		isWin := kb.UGe(slot, sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
			kb.IfElse(isSink, func() {
				kBase := kb.IMul(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), c128)
				dotPart := kb.CF0
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(sinkU32, kb.IAdd(kBase, kb.IAdd(kb.U32(j*16), halfLane)))
					kv := kb.Select(isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
					dotPart = kb.FMA(qRot[j], kv, dotPart)
				}
				kb.StoreLocal(vLogit, kb.FMul(kb.SubgroupFAdd(dotPart), cfInvSqrt256))
			}, func() {
				wSlot := kb.BitAnd(slot, c511)
				kBase := kb.IMul(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), c128)
				dotW := kb.CF0
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(winU32, kb.IAdd(kBase, kb.IAdd(kb.U32(j*16), halfLane)))
					kv := kb.Select(isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
					dotW = kb.FMA(qRot[j], kv, dotW)
				}
				kb.StoreLocal(vLogit, kb.FMul(kb.SubgroupFAdd(dotW), cfInvSqrt256))
			})
			logit := kb.LoadLocal(vLogit)

			curM := kb.LoadLocal(vMax)
			curL := kb.LoadLocal(vSum)
			newM := kb.FMax(curM, logit)
			alpha := kb.Exp(kb.FSub(curM, newM))
			p := kb.Exp(kb.FSub(logit, newM))
			kb.StoreLocal(vMax, newM)
			kb.StoreLocal(vSum, kb.FMA(curL, alpha, p))

			kb.IfElse(isSink, func() {
				vBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), kb.C1), c128)
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(sinkU32, kb.IAdd(vBase, kb.IAdd(kb.U32(j*16), halfLane)))
					vv := kb.Select(isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
					curA := kb.LoadLocal(vAcc[j])
					kb.StoreLocal(vAcc[j], kb.FMA(p, vv, kb.FMul(curA, alpha)))
				}
			}, func() {
				wSlot := kb.BitAnd(slot, c511)
				vBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), kb.C1), c128)
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(winU32, kb.IAdd(vBase, kb.IAdd(kb.U32(j*16), halfLane)))
					vv := kb.Select(isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
					curA := kb.LoadLocal(vAcc[j])
					kb.StoreLocal(vAcc[j], kb.FMA(p, vv, kb.FMul(curA, alpha)))
				}
			})
		}, func() {
			// Sealed middle [128 .. sealedEnd): L=10 CPTC + INT4 BMS
			logPage := kb.Shr(slot, kb.C2)
			kb.StoreLocal(vEffPage, logPage)
			kb.StoreLocal(vEffK, kCacheAddr)
			kb.StoreLocal(vEffV, vCacheAddr)
			kb.StoreLocal(vEffKSc, kScAddr)
			kb.StoreLocal(vEffVSc, vScAddr)
			kb.If(hasP2S, func() {
				vp := kb.LoadU32(p2sAddr, logPage)
				isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.StoreLocal(vEffK, kb.LoadU64(sysDirAddr, dirBase))
					kb.StoreLocal(vEffV, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C1)))
					kb.StoreLocal(vEffKSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C2)))
					kb.StoreLocal(vEffVSc, kb.LoadU64(sysDirAddr, kb.IAdd(dirBase, kb.C3)))
				}, func() {
					kb.StoreLocal(vEffPage, vp)
				})
			})
			effPage := kb.LoadLocal(vEffPage)
			effK := kb.LoadLocal(vEffK)
			effV := kb.LoadLocal(vEffV)
			effKSc := kb.LoadLocal(vEffKSc)
			effVSc := kb.LoadLocal(vEffVSc)
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))

			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)

			kScPack := kb.LoadU32(effKSc, cellHead)
			kSc0 := kb.UnpackFP16Low(kScPack)
			kSc1 := kb.UnpackFP16High(kScPack)
			kMuSc := kb.LoadF32(meanAddr, kb.IAdd(recBase, c64))
			kBase0 := kb.IMul(cellHead, kWordsCell)
			kBase1 := kb.IAdd(kBase0, kWordsHalf)

			dotK := kb.CF0
			for j := uint32(0); j < 8; j++ {
				hBase := kBase0
				sc := kSc0
				jLoc := j
				if j >= 4 {
					hBase = kBase1
					sc = kSc1
					jLoc = j - 4
				}
				cbVal := decodeCPTC(effK, hBase, jLoc, kBits)
				mw := kb.LoadU32(meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(j*4), muWordInSub)))
				muNib := kb.BitAnd(kb.Shr(mw, muShift), cF)
				muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), kMuSc)
				kVal := kb.FMA(cbVal, sc, muVal)
				dotK = kb.FMA(qRot[j], kVal, dotK)
			}
			logit := kb.FMul(kb.SubgroupFAdd(dotK), cfInvSqrt256)

			curM := kb.LoadLocal(vMax)
			curL := kb.LoadLocal(vSum)
			newM := kb.FMax(curM, logit)
			alpha := kb.Exp(kb.FSub(curM, newM))
			p := kb.Exp(kb.FSub(logit, newM))
			kb.StoreLocal(vMax, newM)
			kb.StoreLocal(vSum, kb.FMA(curL, alpha, p))

			vScPack := kb.LoadU32(effVSc, cellHead)
			vSc0 := kb.UnpackFP16Low(vScPack)
			vSc1 := kb.UnpackFP16High(vScPack)
			vMuSc := kb.LoadF32(meanAddr, kb.IAdd(recBase, c65))
			vBase0 := kb.IMul(cellHead, vWordsCell)
			vBase1 := kb.IAdd(vBase0, vWordsHalf)

			for j := uint32(0); j < 8; j++ {
				hBase := vBase0
				sc := vSc0
				jLoc := j
				if j >= 4 {
					hBase = vBase1
					sc = vSc1
					jLoc = j - 4
				}
				cbVal := decodeCPTC(effV, hBase, jLoc, vBits)
				mw := kb.LoadU32(meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(32+j*4), muWordInSub)))
				muNib := kb.BitAnd(kb.Shr(mw, muShift), cF)
				muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), vMuSc)
				vVal := kb.FMA(cbVal, sc, muVal)
				curA := kb.LoadLocal(vAcc[j])
				kb.StoreLocal(vAcc[j], kb.FMA(p, vVal, kb.FMul(curA, alpha)))
			}
		})
	})

	// Merge 8 Wave32 online-softmax partials in LDS
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreShared(smemM, subID, kb.LoadLocal(vMax))
		kb.StoreShared(smemL, subID, kb.LoadLocal(vSum))
	})
	subAccBase := kb.IMul(subID, c256)
	for j := uint32(0); j < 8; j++ {
		kb.StoreShared(smemAcc, kb.IAdd(subAccBase, kb.IAdd(lane, kb.U32(j*32))), kb.LoadLocal(vAcc[j]))
	}
	kb.WorkgroupBarrier()

	// Wave 0 merges all 8 waves, applies inverse RHT256 ONCE, gates & stores
	kb.If(kb.IEq(subID, kb.C0), func() {
		var mArr [8]ir.Val
		var lArr [8]ir.Val
		mGlob := cNegHuge
		for w := uint32(0); w < 8; w++ {
			cw := kb.U32(w)
			mArr[w] = kb.LoadShared(smemM, cw)
			lArr[w] = kb.LoadShared(smemL, cw)
			mGlob = kb.FMax(mGlob, mArr[w])
		}
		var scaleW [8]ir.Val
		totL := kb.CF0
		for w := uint32(0); w < 8; w++ {
			sw := kb.Select(kb.FGt(lArr[w], kb.CF0), kb.Exp(kb.FSub(mArr[w], mGlob)), kb.CF0)
			scaleW[w] = sw
			totL = kb.FMA(lArr[w], sw, totL)
		}
		invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)

		var merged [8]ir.Val
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.U32(j*32))
			sumA := kb.CF0
			for w := uint32(0); w < 8; w++ {
				a := kb.LoadShared(smemAcc, kb.IAdd(kb.U32(w*256), d))
				sumA = kb.FMA(a, scaleW[w], sumA)
			}
			merged[j] = kb.FMul(sumA, invL)
		}
		unrot := emitSealRHT256Inv(kb, lane, merged)

		outTokBase := kb.IAdd(kb.IMul(tok, c6144), kb.IMul(qh, c256))
		gateBase := kb.IAdd(qBase, c256)
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.U32(j*32))
			gateVal := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
			outVal := kb.FMul(unrot[j], kb.Sigmoid(gateVal))
			outIdx := kb.IAdd(outTokBase, d)
			kb.IfElse(outIsF16, func() {
				partner := kb.SubgroupShuffleXor(outVal, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreU32(outAddr, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
				})
			}, func() {
				kb.StoreF32(outAddr, outIdx, outVal)
			})
		}
	})
	return kb.Build()
}
