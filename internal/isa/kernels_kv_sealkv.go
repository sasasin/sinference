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
	subID := kb.Shr(lid, kb.C5)
	h := kb.IAdd(kb.Shl(wg, kb.C3), subID)
	c26 := kb.U32(26)

	kb.If(kb.ULt(h, c26), func() {
		p := newSealPrepIRCtx(kb, sealPrepHeadArgs{vRopePos: vRopePos, vBasePos: vBasePos, vFreq: vFreq, tok: tok, lane: lane, h: h})
		kb.IfElse(kb.ULt(h, p.c24), p.emitQ, p.emitKV)
	})
	return kb.Build()
}

type sealPrepHeadArgs struct {
	vRopePos, vBasePos, vFreq ir.LocalVar
	tok, lane, h              ir.Val
}

type sealPrepIRCtx struct {
	kb                                           *KB
	tok, lane, h                                 ir.Val
	qFullBuf, kInBuf, vInBuf, qNormBuf, kNormBuf ir.Val
	sinkU32, winU32, stageAddr                   ir.Val
	tokCount, pos, hasStage                      ir.Val
	c24, c128, c256, c511, c512, c12288          ir.Val
	cfInv256, cfEps, cv, sv, rotQInPlace         ir.Val
}

func newSealPrepIRCtx(kb *KB, a sealPrepHeadArgs) *sealPrepIRCtx {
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
	kb.StoreLocal(a.vBasePos, basePosPC)
	kb.If(kb.INeU64(basePosPtr, cU64Zero), func() {
		kb.StoreLocal(a.vBasePos, kb.LoadU32(basePosPtr, kb.C0))
	})
	basePos := kb.LoadLocal(a.vBasePos)
	pos := kb.IAdd(basePos, a.tok)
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
		kb.StoreLocal(a.vFreq, kb.LoadF32(invFreqAddr, a.lane))
	}, func() {
		kb.StoreLocal(a.vFreq, kb.Exp(kb.FMul(kb.U32ToF32(a.lane), cfLogFreqStep)))
	})
	freq := kb.LoadLocal(a.vFreq)
	mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
	ropePos := emitMRoPEPos(kb, a.vRopePos, pos3DAddr, a.tok, a.lane, pos)
	theta := kb.FMul(kb.U32ToF32(ropePos), freq)
	cRaw, sRaw := emitCosSinHighPrec(kb, theta)
	cv := kb.FMul(cRaw, mscale)
	sv := kb.FMul(sRaw, mscale)
	return &sealPrepIRCtx{
		kb: kb, tok: a.tok, lane: a.lane, h: a.h,
		qFullBuf: qFullBuf, kInBuf: kInBuf, vInBuf: vInBuf, qNormBuf: qNormBuf, kNormBuf: kNormBuf,
		sinkU32: sinkU32, winU32: winU32, stageAddr: stageAddr,
		tokCount: tokCount, pos: pos, hasStage: hasStage,
		c24: c24, c128: c128, c256: c256, c511: c511, c512: c512, c12288: c12288,
		cfInv256: cfInv256, cfEps: cfEps, cv: cv, sv: sv, rotQInPlace: rotQInPlace,
	}
}

func (p *sealPrepIRCtx) emitQ() {
	kb := p.kb
	qBase := kb.IAdd(kb.IMul(p.tok, p.c12288), kb.IMul(p.h, p.c512))
	var v [8]ir.Val
	sq := kb.CF0
	for j := range uint32(8) {
		d := kb.IAdd(p.lane, kb.U32(j*32))
		v[j] = kb.LoadF32(p.qFullBuf, kb.IAdd(qBase, d))
		sq = kb.FMA(v[j], v[j], sq)
	}
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), p.cfInv256), p.cfEps)))
	for j := range uint32(8) {
		d := kb.IAdd(p.lane, kb.U32(j*32))
		v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(p.qNormBuf, d)), invRMS)
	}
	r0 := kb.FSub(kb.FMul(v[0], p.cv), kb.FMul(v[1], p.sv))
	r1 := kb.FAdd(kb.FMul(v[0], p.sv), kb.FMul(v[1], p.cv))
	v[0], v[1] = r0, r1
	kb.IfElse(p.rotQInPlace, func() {
		qRot := emitSealRHT256Fwd(kb, p.lane, v)
		for j := range uint32(8) {
			d := kb.IAdd(p.lane, kb.U32(j*32))
			kb.StoreF32(p.qFullBuf, kb.IAdd(qBase, d), qRot[j])
		}
	}, func() {
		for j := range uint32(8) {
			d := kb.IAdd(p.lane, kb.U32(j*32))
			kb.StoreF32(p.qFullBuf, kb.IAdd(qBase, d), v[j])
		}
	})
}

func (p *sealPrepIRCtx) emitKV() {
	kb := p.kb
	kvh := kb.ISub(p.h, p.c24)
	kvBase := kb.IAdd(kb.IMul(p.tok, p.c512), kb.IMul(kvh, p.c256))

	var kv [8]ir.Val
	sq := kb.CF0
	for j := range uint32(8) {
		d := kb.IAdd(p.lane, kb.U32(j*32))
		kv[j] = kb.LoadF32(p.kInBuf, kb.IAdd(kvBase, d))
		sq = kb.FMA(kv[j], kv[j], sq)
	}
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), p.cfInv256), p.cfEps)))
	for j := range uint32(8) {
		d := kb.IAdd(p.lane, kb.U32(j*32))
		kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(p.kNormBuf, d)), invRMS)
	}
	r0 := kb.FSub(kb.FMul(kv[0], p.cv), kb.FMul(kv[1], p.sv))
	r1 := kb.FAdd(kb.FMul(kv[0], p.sv), kb.FMul(kv[1], p.cv))
	kv[0], kv[1] = r0, r1
	kRot := emitSealRHT256Fwd(kb, p.lane, kv)

	var vv [8]ir.Val
	for j := range uint32(8) {
		d := kb.IAdd(p.lane, kb.U32(j*32))
		vv[j] = kb.LoadF32(p.vInBuf, kb.IAdd(kvBase, d))
	}
	vRot := emitSealRHT256Fwd(kb, p.lane, vv)

	isEven := kb.IEq(kb.BitAnd(p.lane, kb.C1), kb.C0)
	halfLane := kb.Shr(p.lane, kb.C1)
	isSink := kb.ULt(p.pos, p.c128)
	writeWin := kb.UGe(kb.IAdd(p.tok, p.c512), p.tokCount)
	winSlot := kb.BitAnd(p.pos, p.c511)

	storeSide := func(rot [8]ir.Val, side uint32) {
		cSide := kb.U32(side)
		sinkBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(p.pos, kb.C1), kvh), kb.C1), cSide), p.c128)
		winBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(winSlot, kb.C1), kvh), kb.C1), cSide), p.c128)
		stgBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(p.tok, kb.C1), kvh), kb.C1), cSide), p.c128)
		for j := range uint32(8) {
			partner := kb.SubgroupShuffleXor(rot[j], kb.C1)
			kb.If(isEven, func() {
				pk := kb.PackHalf2x16(rot[j], partner)
				wOff := kb.IAdd(kb.U32(j*16), halfLane)
				kb.If(isSink, func() { kb.StoreU32(p.sinkU32, kb.IAdd(sinkBase, wOff), pk) })
				kb.If(writeWin, func() { kb.StoreU32(p.winU32, kb.IAdd(winBase, wOff), pk) })
				kb.If(p.hasStage, func() { kb.StoreU32(p.stageAddr, kb.IAdd(stgBase, wOff), pk) })
			})
		}
	}
	storeSide(kRot, 0)
	storeSide(vRot, 1)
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
	b := newSealKVBlockMeanIRBuilder(kb)
	b.loadTokens()
	deqMu := b.computeAndStoreMean()
	b.emitResiduals(deqMu)
	return kb.Build()
}

type sealKVBlockMeanIRBuilder struct {
	kb                                       *KB
	smemPeak, smemSum, smemSq                ir.SharedArray
	vTok                                     [16]ir.LocalVar
	vVal                                     ir.LocalVar
	winU32, stageAddr, meanAddr              ir.Val
	resNormF32, resScU32                     ir.Val
	blkLocal, kvh, side, d, lane, subID      ir.Val
	blk, tok0, hasStage, stageBase, stageEnd ir.Val
	c64, c68, c128, c256, c511, cF           ir.Val
	cfInv16, cfInv7, cfInv128, cf2, cfHalf   ir.Val
	cf8, cf15, cfMinSc, cfMinSD              ir.Val
}

func newSealKVBlockMeanIRBuilder(kb *KB) *sealKVBlockMeanIRBuilder {
	smemPeak := kb.DeclareSharedF32(8)
	smemSum := kb.DeclareSharedF32(8)
	smemSq := kb.DeclareSharedF32(8)
	var vTok [16]ir.LocalVar
	for i := range 16 {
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
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

	blk := kb.IAdd(startBlk, blkLocal)
	tok0 := kb.Shl(blk, kb.C4)
	cU64Zero := kb.U64(0)
	hasStage := kb.INeU64(stageAddr, cU64Zero)
	stageEnd := kb.IAdd(stageBase, stageT)

	return &sealKVBlockMeanIRBuilder{
		kb: kb, smemPeak: smemPeak, smemSum: smemSum, smemSq: smemSq,
		vTok: vTok, vVal: vVal,
		winU32: winU32, stageAddr: stageAddr, meanAddr: meanAddr,
		resNormF32: resNormF32, resScU32: resScU32,
		blkLocal: blkLocal, kvh: kvh, side: side, d: d, lane: lane, subID: subID,
		blk: blk, tok0: tok0, hasStage: hasStage, stageBase: stageBase, stageEnd: stageEnd,
		c64: kb.U32(64), c68: kb.U32(SealKVMeanU32PerH), c128: kb.U32(128),
		c256: kb.U32(256), c511: kb.U32(511), cF: kb.U32(0xF),
		cfInv16: kb.F32(1.0 / 16.0), cfInv7: kb.F32(1.0 / 7.0), cfInv128: kb.F32(1.0 / 128.0),
		cf2: kb.F32(2.0), cfHalf: kb.CFHalf, cf8: kb.F32(8.0), cf15: kb.F32(15.0),
		cfMinSc: kb.F32(1e-30), cfMinSD: kb.F32(1e-12),
	}
}

func (b *sealKVBlockMeanIRBuilder) loadTokens() {
	kb := b.kb
	wordInVec := kb.Shr(b.d, kb.C1)
	isOddD := kb.INe(kb.BitAnd(b.d, kb.C1), kb.C0)
	for i := range uint32(16) {
		tPos := kb.IAdd(b.tok0, kb.U32(i))
		inStage := kb.LogAnd(b.hasStage, kb.LogAnd(kb.UGe(tPos, b.stageBase), kb.ULt(tPos, b.stageEnd)))
		kb.IfElse(inStage, func() {
			sTok := kb.ISub(tPos, b.stageBase)
			base := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(sTok, kb.C1), b.kvh), kb.C1), b.side), b.c128)
			pk := kb.LoadU32(b.stageAddr, kb.IAdd(base, wordInVec))
			kb.StoreLocal(b.vVal, kb.Select(isOddD, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk)))
		}, func() {
			wSlot := kb.BitAnd(tPos, b.c511)
			base := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), b.kvh), kb.C1), b.side), b.c128)
			pk := kb.LoadU32(b.winU32, kb.IAdd(base, wordInVec))
			kb.StoreLocal(b.vVal, kb.Select(isOddD, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk)))
		})
		kb.StoreLocal(b.vTok[i], kb.LoadLocal(b.vVal))
	}
}

func (b *sealKVBlockMeanIRBuilder) computeAndStoreMean() ir.Val {
	kb := b.kb
	var tr [16]ir.Val
	for i := range 16 {
		tr[i] = kb.LoadLocal(b.vTok[i])
	}
	for stride := 1; stride < 16; stride <<= 1 {
		for i := 0; i < 16; i += stride * 2 {
			tr[i] = kb.FAdd(tr[i], tr[i+stride])
		}
	}
	mean := kb.FMul(tr[0], b.cfInv16)

	wMax := kb.SubgroupFMax(kb.FAbs(mean))
	kb.If(kb.IEq(b.lane, kb.C0), func() {
		kb.StoreShared(b.smemPeak, b.subID, wMax)
	})
	kb.WorkgroupBarrier()
	hi := kb.LoadShared(b.smemPeak, kb.C0)
	for w := uint32(1); w < 8; w++ {
		hi = kb.FMax(hi, kb.LoadShared(b.smemPeak, kb.U32(w)))
	}
	muScale := kb.FMul(hi, b.cfInv7)
	safeMuSc := kb.FMax(muScale, b.cfMinSc)
	qF := kb.FClamp(kb.FAdd(kb.Rndne(kb.FDiv(mean, safeMuSc)), b.cf8), kb.CF0, b.cf15)
	nib := kb.BitAnd(kb.F32ToU32(qF), b.cF)
	deqMu := kb.FMul(kb.FSub(kb.U32ToF32(nib), b.cf8), muScale)

	n1 := kb.SubgroupShuffleXor(nib, kb.C1)
	p2 := kb.BitOr(nib, kb.Shl(n1, kb.C4))
	p2n := kb.SubgroupShuffleXor(p2, kb.C2)
	p4 := kb.BitOr(p2, kb.Shl(p2n, kb.C8))
	p4n := kb.SubgroupShuffleXor(p4, kb.C4)
	p8 := kb.BitOr(p4, kb.Shl(p4n, kb.C16))
	recBase := kb.IMul(kb.IAdd(kb.Shl(b.blk, kb.C1), b.kvh), b.c68)
	kb.If(kb.IEq(kb.BitAnd(b.lane, kb.C7), kb.C0), func() {
		dstWord := kb.IAdd(recBase, kb.IAdd(kb.Shl(b.side, kb.C5), kb.Shr(b.d, kb.C3)))
		kb.StoreU32(b.meanAddr, dstWord, p8)
	})
	kb.If(kb.IEq(b.d, kb.C0), func() {
		kb.StoreF32(b.meanAddr, kb.IAdd(recBase, kb.IAdd(b.c64, b.side)), muScale)
	})
	return deqMu
}

func (b *sealKVBlockMeanIRBuilder) emitResiduals(deqMu ir.Val) {
	kb := b.kb
	isHiHalf := kb.UGe(b.d, b.c128)
	for i := range uint32(16) {
		res := kb.FSub(kb.LoadLocal(b.vTok[i]), deqMu)
		sW := kb.SubgroupFAdd(res)
		sqW := kb.SubgroupFAdd(kb.FMul(res, res))
		kb.If(kb.IEq(b.lane, kb.C0), func() {
			kb.StoreShared(b.smemSum, b.subID, sW)
			kb.StoreShared(b.smemSq, b.subID, sqW)
		})
		kb.WorkgroupBarrier()

		sum0 := kb.FAdd(kb.FAdd(kb.LoadShared(b.smemSum, kb.C0), kb.LoadShared(b.smemSum, kb.C1)),
			kb.FAdd(kb.LoadShared(b.smemSum, kb.C2), kb.LoadShared(b.smemSum, kb.C3)))
		sq0 := kb.FAdd(kb.FAdd(kb.LoadShared(b.smemSq, kb.C0), kb.LoadShared(b.smemSq, kb.C1)),
			kb.FAdd(kb.LoadShared(b.smemSq, kb.C2), kb.LoadShared(b.smemSq, kb.C3)))
		m0 := kb.FMul(sum0, b.cfInv128)
		sd0 := kb.FMax(kb.Sqrt(kb.FMax(kb.FSub(kb.FMul(sq0, b.cfInv128), kb.FMul(m0, m0)), kb.CF0)), b.cfMinSD)

		sum1 := kb.FAdd(kb.FAdd(kb.LoadShared(b.smemSum, kb.C4), kb.LoadShared(b.smemSum, kb.C5)),
			kb.FAdd(kb.LoadShared(b.smemSum, kb.C6), kb.LoadShared(b.smemSum, kb.C7)))
		sq1 := kb.FAdd(kb.FAdd(kb.LoadShared(b.smemSq, kb.C4), kb.LoadShared(b.smemSq, kb.C5)),
			kb.FAdd(kb.LoadShared(b.smemSq, kb.C6), kb.LoadShared(b.smemSq, kb.C7)))
		m1 := kb.FMul(sum1, b.cfInv128)
		sd1 := kb.FMax(kb.Sqrt(kb.FMax(kb.FSub(kb.FMul(sq1, b.cfInv128), kb.FMul(m1, m1)), kb.CF0)), b.cfMinSD)

		mySD := kb.Select(isHiHalf, sd1, sd0)
		normVal := kb.FMul(res, kb.FDiv(b.cf2, mySD))

		tokLocal := kb.IAdd(kb.Shl(b.blkLocal, kb.C4), kb.U32(i))
		rowIdx := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tokLocal, kb.C1), b.kvh), kb.C1), b.side)
		kb.StoreF32(b.resNormF32, kb.IAdd(kb.IMul(rowIdx, b.c256), b.d), normVal)
		kb.If(kb.IEq(b.d, kb.C0), func() {
			kb.StoreU32(b.resScU32, rowIdx, kb.PackHalf2x16(kb.FMul(sd0, b.cfHalf), kb.FMul(sd1, b.cfHalf)))
		})
		kb.WorkgroupBarrier()
	}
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
	b := newQSAAttnSealKVBuilder(kb, kBits, vBits)
	b.emitKVLoop()
	b.emitMergeAndStore()
	return kb.Build()
}

type qsaAttnSealKVBuilder struct {
	kb                                        *KB
	kBits, vBits                              int
	smemCB, smemM, smemL, smemAcc             ir.SharedArray
	cNegHuge                                  ir.Val
	vMax, vSum, vLogit, vEffPage              ir.LocalVar
	vEffK, vEffV, vEffKSc, vEffVSc            ir.LocalVar
	vAcc                                      [8]ir.LocalVar
	qh, tok, lid, lane, subID                 ir.Val
	qFullF32, kCacheAddr, vCacheAddr          ir.Val
	kScAddr, vScAddr, selBuf, widthsBuf       ir.Val
	outAddr, p2sAddr, sysDirAddr              ir.Val
	sinkU32, winU32, meanAddr                 ir.Val
	selStride, sealedEnd                      ir.Val
	cInvalid, cSegShift, cSegMask             ir.Val
	hasP2S, hasSys, outIsF16                  ir.Val
	width, selBase                            ir.Val
	c22, c31, c64, c65, c68, c128, c256       ir.Val
	c511, c1023, c6144, cF                    ir.Val
	cf8, cfInvSqrt256                         ir.Val
	kvh, qBase                                ir.Val
	qRot                                      [8]ir.Val
	isOddLane, halfLane, muWordInSub, muShift ir.Val
	kWordsHalf, kWordsCell                    ir.Val
	vWordsHalf, vWordsCell                    ir.Val
}

func newQSAAttnSealKVBuilder(kb *KB, kBits, vBits int) *qsaAttnSealKVBuilder {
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
	for j := range 8 {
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

	for c := range uint32(4) {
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
	for j := range uint32(8) {
		q8[j] = kb.LoadF32(qFullF32, kb.IAdd(qBase, kb.IAdd(lane, kb.U32(j*32))))
	}
	qRot := emitSealRHT256Fwd(kb, lane, q8)

	return &qsaAttnSealKVBuilder{
		kb: kb, kBits: kBits, vBits: vBits,
		smemCB: smemCB, smemM: smemM, smemL: smemL, smemAcc: smemAcc,
		cNegHuge: cNegHuge, vMax: vMax, vSum: vSum, vLogit: vLogit, vEffPage: vEffPage,
		vEffK: vEffK, vEffV: vEffV, vEffKSc: vEffKSc, vEffVSc: vEffVSc, vAcc: vAcc,
		qh: qh, tok: tok, lid: lid, lane: lane, subID: subID,
		qFullF32: qFullF32, kCacheAddr: kCacheAddr, vCacheAddr: vCacheAddr,
		kScAddr: kScAddr, vScAddr: vScAddr, selBuf: selBuf, widthsBuf: widthsBuf,
		outAddr: outAddr, p2sAddr: p2sAddr, sysDirAddr: sysDirAddr,
		sinkU32: sinkU32, winU32: winU32, meanAddr: meanAddr,
		selStride: selStride, sealedEnd: sealedEnd,
		cInvalid: cInvalid, cSegShift: cSegShift, cSegMask: cSegMask,
		hasP2S: hasP2S, hasSys: hasSys, outIsF16: outIsF16,
		width: width, selBase: selBase,
		c22: c22, c31: c31, c64: c64, c65: c65, c68: c68, c128: c128, c256: c256,
		c511: c511, c1023: c1023, c6144: c6144, cF: cF,
		cf8: cf8, cfInvSqrt256: cfInvSqrt256,
		kvh: kvh, qBase: qBase, qRot: qRot,
		isOddLane:   kb.INe(kb.BitAnd(lane, kb.C1), kb.C0),
		halfLane:    kb.Shr(lane, kb.C1),
		muWordInSub: kb.Shr(lane, kb.C3),
		muShift:     kb.Shl(kb.BitAnd(lane, kb.C7), kb.C2),
		kWordsHalf:  kb.U32(uint32(4 * kBits)),
		kWordsCell:  kb.U32(uint32(8 * kBits)),
		vWordsHalf:  kb.U32(uint32(4 * vBits)),
		vWordsCell:  kb.U32(uint32(8 * vBits)),
	}
}

func (b *qsaAttnSealKVBuilder) decodeCPTC(bufU32, halfBaseU32 ir.Val, jLocal uint32, bits int) ir.Val {
	kb := b.kb
	nWords := uint32(4 * bits)
	cNWMask := kb.U32(nWords - 1)
	cBits := kb.U32(uint32(bits))
	dLocal := kb.IAdd(b.lane, kb.U32(jLocal*32))
	bitPos := kb.IMul(dLocal, cBits)
	wIdx := kb.Shr(bitPos, kb.C5)
	wNxt := kb.BitAnd(kb.IAdd(wIdx, kb.C1), cNWMask)
	sh := kb.BitAnd(bitPos, b.c31)
	w0 := kb.LoadU32(bufU32, kb.IAdd(halfBaseU32, wIdx))
	lo := kb.Shr(w0, sh)
	needHi := kb.UGt(sh, b.c22)
	safeShHi := kb.Select(needHi, kb.ISub(kb.C32, sh), kb.C0)
	w1 := kb.LoadU32(bufU32, kb.IAdd(halfBaseU32, wNxt))
	hi := kb.Select(needHi, kb.Shl(w1, safeShHi), kb.C0)
	win := kb.BitAnd(kb.BitOr(lo, hi), b.c1023)
	return kb.LoadShared(b.smemCB, win)
}

func (b *qsaAttnSealKVBuilder) emitUnsealedSlot(slot, isSink ir.Val) {
	kb := b.kb
	kb.IfElse(isSink, func() {
		kBase := kb.IMul(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), b.kvh), kb.C1), b.c128)
		dotPart := kb.CF0
		for j := range uint32(8) {
			pk := kb.LoadU32(b.sinkU32, kb.IAdd(kBase, kb.IAdd(kb.U32(j*16), b.halfLane)))
			kv := kb.Select(b.isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
			dotPart = kb.FMA(b.qRot[j], kv, dotPart)
		}
		kb.StoreLocal(b.vLogit, kb.FMul(kb.SubgroupFAdd(dotPart), b.cfInvSqrt256))
	}, func() {
		wSlot := kb.BitAnd(slot, b.c511)
		kBase := kb.IMul(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), b.kvh), kb.C1), b.c128)
		dotW := kb.CF0
		for j := range uint32(8) {
			pk := kb.LoadU32(b.winU32, kb.IAdd(kBase, kb.IAdd(kb.U32(j*16), b.halfLane)))
			kv := kb.Select(b.isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
			dotW = kb.FMA(b.qRot[j], kv, dotW)
		}
		kb.StoreLocal(b.vLogit, kb.FMul(kb.SubgroupFAdd(dotW), b.cfInvSqrt256))
	})
	logit := kb.LoadLocal(b.vLogit)
	curM := kb.LoadLocal(b.vMax)
	curL := kb.LoadLocal(b.vSum)
	newM := kb.FMax(curM, logit)
	alpha := kb.Exp(kb.FSub(curM, newM))
	p := kb.Exp(kb.FSub(logit, newM))
	kb.StoreLocal(b.vMax, newM)
	kb.StoreLocal(b.vSum, kb.FMA(curL, alpha, p))

	kb.IfElse(isSink, func() {
		vBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), b.kvh), kb.C1), kb.C1), b.c128)
		for j := range uint32(8) {
			pk := kb.LoadU32(b.sinkU32, kb.IAdd(vBase, kb.IAdd(kb.U32(j*16), b.halfLane)))
			vv := kb.Select(b.isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
			kb.StoreLocal(b.vAcc[j], kb.FMA(p, vv, kb.FMul(kb.LoadLocal(b.vAcc[j]), alpha)))
		}
	}, func() {
		wSlot := kb.BitAnd(slot, b.c511)
		vBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), b.kvh), kb.C1), kb.C1), b.c128)
		for j := range uint32(8) {
			pk := kb.LoadU32(b.winU32, kb.IAdd(vBase, kb.IAdd(kb.U32(j*16), b.halfLane)))
			vv := kb.Select(b.isOddLane, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk))
			kb.StoreLocal(b.vAcc[j], kb.FMA(p, vv, kb.FMul(kb.LoadLocal(b.vAcc[j]), alpha)))
		}
	})
}

func (b *qsaAttnSealKVBuilder) emitSealedSlot(slot ir.Val) {
	kb := b.kb
	logPage := kb.Shr(slot, kb.C2)
	kb.StoreLocal(b.vEffPage, logPage)
	kb.StoreLocal(b.vEffK, b.kCacheAddr)
	kb.StoreLocal(b.vEffV, b.vCacheAddr)
	kb.StoreLocal(b.vEffKSc, b.kScAddr)
	kb.StoreLocal(b.vEffVSc, b.vScAddr)
	kb.If(b.hasP2S, func() {
		vp := kb.LoadU32(b.p2sAddr, logPage)
		isSys := kb.LogAnd(b.hasSys, kb.IEq(vp, b.cInvalid))
		kb.IfElse(isSys, func() {
			dirBase := kb.Shl(kb.Shr(logPage, b.cSegShift), kb.C2)
			kb.StoreLocal(b.vEffPage, kb.BitAnd(logPage, b.cSegMask))
			kb.StoreLocal(b.vEffK, kb.LoadU64(b.sysDirAddr, dirBase))
			kb.StoreLocal(b.vEffV, kb.LoadU64(b.sysDirAddr, kb.IAdd(dirBase, kb.C1)))
			kb.StoreLocal(b.vEffKSc, kb.LoadU64(b.sysDirAddr, kb.IAdd(dirBase, kb.C2)))
			kb.StoreLocal(b.vEffVSc, kb.LoadU64(b.sysDirAddr, kb.IAdd(dirBase, kb.C3)))
		}, func() {
			kb.StoreLocal(b.vEffPage, vp)
		})
	})
	effPage := kb.LoadLocal(b.vEffPage)
	effK := kb.LoadLocal(b.vEffK)
	effV := kb.LoadLocal(b.vEffV)
	effKSc := kb.LoadLocal(b.vEffKSc)
	effVSc := kb.LoadLocal(b.vEffVSc)
	cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), b.kvh), kb.C2), kb.BitAnd(slot, kb.C3))
	blk := kb.Shr(slot, kb.C4)
	recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), b.kvh), b.c68)

	kScPack := kb.LoadU32(effKSc, cellHead)
	kSc0 := kb.UnpackFP16Low(kScPack)
	kSc1 := kb.UnpackFP16High(kScPack)
	kMuSc := kb.LoadF32(b.meanAddr, kb.IAdd(recBase, b.c64))
	kBase0 := kb.IMul(cellHead, b.kWordsCell)
	kBase1 := kb.IAdd(kBase0, b.kWordsHalf)
	dotK := kb.CF0
	for j := range uint32(8) {
		hBase, sc, jLoc := kBase0, kSc0, j
		if j >= 4 {
			hBase, sc, jLoc = kBase1, kSc1, j-4
		}
		cbVal := b.decodeCPTC(effK, hBase, jLoc, b.kBits)
		mw := kb.LoadU32(b.meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(j*4), b.muWordInSub)))
		muNib := kb.BitAnd(kb.Shr(mw, b.muShift), b.cF)
		muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), b.cf8), kMuSc)
		dotK = kb.FMA(b.qRot[j], kb.FMA(cbVal, sc, muVal), dotK)
	}
	logit := kb.FMul(kb.SubgroupFAdd(dotK), b.cfInvSqrt256)
	curM := kb.LoadLocal(b.vMax)
	curL := kb.LoadLocal(b.vSum)
	newM := kb.FMax(curM, logit)
	alpha := kb.Exp(kb.FSub(curM, newM))
	p := kb.Exp(kb.FSub(logit, newM))
	kb.StoreLocal(b.vMax, newM)
	kb.StoreLocal(b.vSum, kb.FMA(curL, alpha, p))

	vScPack := kb.LoadU32(effVSc, cellHead)
	vSc0 := kb.UnpackFP16Low(vScPack)
	vSc1 := kb.UnpackFP16High(vScPack)
	vMuSc := kb.LoadF32(b.meanAddr, kb.IAdd(recBase, b.c65))
	vBase0 := kb.IMul(cellHead, b.vWordsCell)
	vBase1 := kb.IAdd(vBase0, b.vWordsHalf)
	for j := range uint32(8) {
		hBase, sc, jLoc := vBase0, vSc0, j
		if j >= 4 {
			hBase, sc, jLoc = vBase1, vSc1, j-4
		}
		cbVal := b.decodeCPTC(effV, hBase, jLoc, b.vBits)
		mw := kb.LoadU32(b.meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(32+j*4), b.muWordInSub)))
		muNib := kb.BitAnd(kb.Shr(mw, b.muShift), b.cF)
		muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), b.cf8), vMuSc)
		vVal := kb.FMA(cbVal, sc, muVal)
		kb.StoreLocal(b.vAcc[j], kb.FMA(p, vVal, kb.FMul(kb.LoadLocal(b.vAcc[j]), alpha)))
	}
}

func (b *qsaAttnSealKVBuilder) emitKVLoop() {
	kb := b.kb
	kb.ForU32(b.subID, b.width, kb.C8, func(si ir.Val) {
		slot := kb.LoadU32(b.selBuf, kb.IAdd(b.selBase, si))
		isSink := kb.ULt(slot, b.c128)
		isWin := kb.UGe(slot, b.sealedEnd)
		kb.IfElse(kb.LogOr(isSink, isWin), func() {
			b.emitUnsealedSlot(slot, isSink)
		}, func() {
			b.emitSealedSlot(slot)
		})
	})
}

func (b *qsaAttnSealKVBuilder) emitMergeAndStore() {
	kb := b.kb
	kb.If(kb.IEq(b.lane, kb.C0), func() {
		kb.StoreShared(b.smemM, b.subID, kb.LoadLocal(b.vMax))
		kb.StoreShared(b.smemL, b.subID, kb.LoadLocal(b.vSum))
	})
	subAccBase := kb.IMul(b.subID, b.c256)
	for j := range uint32(8) {
		kb.StoreShared(b.smemAcc, kb.IAdd(subAccBase, kb.IAdd(b.lane, kb.U32(j*32))), kb.LoadLocal(b.vAcc[j]))
	}
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(b.subID, kb.C0), func() {
		var mArr, lArr [8]ir.Val
		mGlob := b.cNegHuge
		for w := range uint32(8) {
			cw := kb.U32(w)
			mArr[w] = kb.LoadShared(b.smemM, cw)
			lArr[w] = kb.LoadShared(b.smemL, cw)
			mGlob = kb.FMax(mGlob, mArr[w])
		}
		var scaleW [8]ir.Val
		totL := kb.CF0
		for w := range uint32(8) {
			sw := kb.Select(kb.FGt(lArr[w], kb.CF0), kb.Exp(kb.FSub(mArr[w], mGlob)), kb.CF0)
			scaleW[w] = sw
			totL = kb.FMA(lArr[w], sw, totL)
		}
		invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)

		var merged [8]ir.Val
		for j := range uint32(8) {
			d := kb.IAdd(b.lane, kb.U32(j*32))
			sumA := kb.CF0
			for w := range uint32(8) {
				sumA = kb.FMA(kb.LoadShared(b.smemAcc, kb.IAdd(kb.U32(w*256), d)), scaleW[w], sumA)
			}
			merged[j] = kb.FMul(sumA, invL)
		}
		unrot := emitSealRHT256Inv(kb, b.lane, merged)

		outTokBase := kb.IAdd(kb.IMul(b.tok, b.c6144), kb.IMul(b.qh, b.c256))
		gateBase := kb.IAdd(b.qBase, b.c256)
		isEvenLane := kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
		for j := range uint32(8) {
			d := kb.IAdd(b.lane, kb.U32(j*32))
			gateVal := kb.LoadF32(b.qFullF32, kb.IAdd(gateBase, d))
			outVal := kb.FMul(unrot[j], kb.Sigmoid(gateVal))
			outIdx := kb.IAdd(outTokBase, d)
			kb.IfElse(b.outIsF16, func() {
				partner := kb.SubgroupShuffleXor(outVal, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreU32(b.outAddr, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
				})
			}, func() {
				kb.StoreF32(b.outAddr, outIdx, outVal)
			})
		}
	})
}
