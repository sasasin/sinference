package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

type QSAAttentionSplitReducePushConst struct {
	PartAddr  uint64 // [T, 24, NumSplits, 260] F32
	QFullAddr uint64 // [T, 24 * 512] F32
	OutAddr   uint64 // [T, 24 * 256] F32
	NumSplits uint32 // 1..32
	Pad       uint32
}

// QSAAttentionSplitPartStrideF32 is the per-(tok, qh, split) stride in float32 elements (16B-aligned).
const QSAAttentionSplitPartStrideF32 = 260

// QSAAttentionGQASplitKVStage1Spec is Stage 1 of GQA-grouped (12 Q heads per 1 KV head) Split-KV FlashDecoding.
// Grid = (2, T, NumSplits), localX = 384. Uses QSAAttentionBatchPushConst (OutAddr=PartAddr, Pad=NumSplits).
func QSAAttentionGQASplitKVStage1Spec() rdna4.KernelSpec {
	const localX = 384
	kb := NewKB("qsa_attn_gqa_splitkv_s1", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU32, ArgTypeU32,
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112, 120})
	b := newQSASplitKVStage1Builder(kb)
	b.emitWorkAndStore()
	return kb.Build()
}

type qsaSplitKVStage1Builder struct {
	kb                                       *KB
	smemK, smemV, smemKSc, smemVSc           ir.SharedArray
	vMax, vSum                               ir.LocalVar
	vAcc                                     [8]ir.LocalVar
	rv                                       qsaKVResolveVars
	cfg                                      qsaKVResolveCfg
	tok, lid, lane, subID, qh                ir.Val
	qAddr, selAddr, partAddr, width, selBase ir.Val
	splitStart, chunk, slotIdx               ir.Val
	c12, c24, c64, c65, c128, c256, c257     ir.Val
	c260, c3072, cfInvSqrt256                ir.Val
}

func newQSASplitKVStage1Builder(kb *KB) *qsaSplitKVStage1Builder {
	smemK := kb.DeclareSharedU32(12 * 64)
	smemV := kb.DeclareSharedU32(12 * 64)
	smemKSc := kb.DeclareSharedF32(12)
	smemVSc := kb.DeclareSharedF32(12)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	rv := newQSAKVResolveVars(kb)
	var vAcc [8]ir.LocalVar
	for j := range 8 {
		vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	split := kb.WGIdZ()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c12 := kb.U32(12)
	c24 := kb.U32(24)
	c64 := kb.U32(64)
	c65 := kb.U32(65)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c257 := kb.U32(257)
	c260 := kb.U32(QSAAttentionSplitPartStrideF32)
	c3072 := kb.U32(24 * 128)
	cNot3 := kb.U32(^uint32(3))
	cfInvSqrt256 := kb.F32(1.0 / 16.0)

	qh := kb.IAdd(kb.IMul(kvh, c12), subID)

	qAddr := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selAddr := kb.ArgU64(5)
	widthsAddr := kb.ArgU64(6)
	partAddr := kb.ArgU64(7)
	selStride := kb.ArgU32(8)
	numSplits := kb.ArgU32(9)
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
	isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)

	width := kb.LoadU32(widthsAddr, tok)
	selBase := kb.IMul(tok, selStride)

	rawChunk := kb.UDiv(kb.IAdd(width, kb.ISub(numSplits, kb.C1)), numSplits)
	chunk := kb.BitAnd(kb.IAdd(rawChunk, kb.C3), cNot3)
	splitStart := kb.IMul(split, chunk)

	slotIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits), split)
	return &qsaSplitKVStage1Builder{
		kb:      kb,
		smemK:   smemK,
		smemV:   smemV,
		smemKSc: smemKSc,
		smemVSc: smemVSc,
		vMax:    vMax,
		vSum:    vSum,
		vAcc:    vAcc,
		rv:      rv,
		cfg: qsaKVResolveCfg{
			kCacheAddr: kCacheAddr, vCacheAddr: vCacheAddr, kScAddr: kScAddr, vScAddr: vScAddr,
			p2sAddr: p2sAddr, sysKAddr: sysKAddr, sysVAddr: sysVAddr,
			sysKScAddr: sysKScAddr, sysVScAddr: sysVScAddr,
			hasP2S: hasP2S, hasSys: hasSys, isSysSeg: isSysSeg, isPaged: isPaged, kvh: kvh,
			cInvalidSlot: cInvalidSlot, cSegShift: cSegShift, cSegMask: cSegMask,
		},
		tok: tok, lid: lid, lane: lane, subID: subID, qh: qh,
		qAddr: qAddr, selAddr: selAddr, partAddr: partAddr, width: width, selBase: selBase,
		splitStart: splitStart, chunk: chunk, slotIdx: slotIdx,
		c12: c12, c24: c24, c64: c64, c65: c65, c128: c128, c256: c256, c257: c257,
		c260: c260, c3072: c3072, cfInvSqrt256: cfInvSqrt256,
	}
}

func (b *qsaSplitKVStage1Builder) emitWorkAndStore() {
	kb := b.kb
	kb.If(kb.ULt(b.splitStart, b.width), func() {
		candEnd := kb.IAdd(b.splitStart, b.chunk)
		splitEnd := kb.Select(kb.ULt(candEnd, b.width), candEnd, b.width)
		qBaseV4 := kb.IAdd(kb.IMul(b.tok, b.c3072), kb.IMul(b.qh, b.c128))
		qv0 := kb.LoadVec4F32(b.qAddr, kb.IAdd(qBaseV4, b.lane))
		qv1 := kb.LoadVec4F32(b.qAddr, kb.IAdd(qBaseV4, kb.IAdd(b.lane, kb.C32)))
		var q8 [8]ir.Val
		for j := range uint32(4) {
			q8[j] = kb.Extract(qv0, j)
			q8[j+4] = kb.Extract(qv1, j)
		}
		smDst0 := kb.IAdd(kb.Shl(b.subID, kb.C6), b.lane)
		smDst1 := kb.IAdd(smDst0, kb.C32)

		kb.ForU32(b.splitStart, splitEnd, b.c12, func(tileBase ir.Val) {
			ti := kb.IAdd(tileBase, b.subID)
			kb.If(kb.ULt(ti, splitEnd), func() {
				slot := kb.LoadU32(b.selAddr, kb.IAdd(b.selBase, ti))
				effK, effV, effKSc, effVSc, cellHead := emitQSAResolveCellHead(kb, b.rv, b.cfg, slot)
				cU32Base := kb.IMul(cellHead, b.c64)
				kSc := kb.LoadF32(effKSc, cellHead)
				vSc := kb.LoadF32(effVSc, cellHead)
				idx0 := kb.IAdd(cU32Base, b.lane)
				idx1 := kb.IAdd(idx0, kb.C32)
				kb.StoreShared(b.smemK, smDst0, kb.LoadU32(effK, idx0))
				kb.StoreShared(b.smemK, smDst1, kb.LoadU32(effK, idx1))
				kb.StoreShared(b.smemV, smDst0, kb.LoadU32(effV, idx0))
				kb.StoreShared(b.smemV, smDst1, kb.LoadU32(effV, idx1))
				kb.If(kb.IEq(b.lane, kb.C0), func() {
					kb.StoreShared(b.smemKSc, b.subID, kSc)
					kb.StoreShared(b.smemVSc, b.subID, vSc)
				})
			})
			kb.WorkgroupBarrier()

			rem := kb.ISub(splitEnd, tileBase)
			tileCnt := kb.Select(kb.ULt(rem, b.c12), rem, b.c12)
			kb.ForU32(kb.C0, tileCnt, kb.C1, func(j ir.Val) {
				kSc := kb.LoadShared(b.smemKSc, j)
				vSc := kb.LoadShared(b.smemVSc, j)
				smIdx0 := kb.IAdd(kb.Shl(j, kb.C6), b.lane)
				smIdx1 := kb.IAdd(smIdx0, kb.C32)
				kW0 := kb.LoadShared(b.smemK, smIdx0)
				kW1 := kb.LoadShared(b.smemK, smIdx1)
				vW0 := kb.LoadShared(b.smemV, smIdx0)
				vW1 := kb.LoadShared(b.smemV, smIdx1)
				emitQSADotS8OnlineUpdate(kb, qsaDotS8Args{
					vMax: b.vMax, vSum: b.vSum, vAcc: b.vAcc, q8: q8,
					kW0: kW0, kW1: kW1, vW0: vW0, vW1: vW1, kSc: kSc, vSc: vSc,
					c24: b.c24, cfInvSqrt256: b.cfInvSqrt256,
				})
			})
			kb.WorkgroupBarrier()
		})

		slotBaseV4 := kb.IMul(b.slotIdx, b.c65)
		outV0 := kb.ConstructVec4F32(kb.LoadLocal(b.vAcc[0]), kb.LoadLocal(b.vAcc[1]), kb.LoadLocal(b.vAcc[2]), kb.LoadLocal(b.vAcc[3]))
		outV1 := kb.ConstructVec4F32(kb.LoadLocal(b.vAcc[4]), kb.LoadLocal(b.vAcc[5]), kb.LoadLocal(b.vAcc[6]), kb.LoadLocal(b.vAcc[7]))
		kb.StoreVec4F32(b.partAddr, kb.IAdd(slotBaseV4, b.lane), outV0)
		kb.StoreVec4F32(b.partAddr, kb.IAdd(slotBaseV4, kb.IAdd(b.lane, kb.C32)), outV1)
	})

	kb.If(kb.IEq(b.lane, kb.C0), func() {
		slotBaseF32 := kb.IMul(b.slotIdx, b.c260)
		kb.StoreF32(b.partAddr, kb.IAdd(slotBaseF32, b.c256), kb.LoadLocal(b.vMax))
		kb.StoreF32(b.partAddr, kb.IAdd(slotBaseF32, b.c257), kb.LoadLocal(b.vSum))
	})
}

// QSAAttentionGQASplitKVReduceSpec is Stage 2 of GQA Split-KV Decode Attention.
// Grid = (24, T, 1), localX = 256.
func QSAAttentionGQASplitKVReduceSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_attn_gqa_splitkv_reduce", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()

	smemW := kb.DeclareSharedF32(32)
	vAcc := kb.DeclareLocal(ir.TF32, kb.CF0)

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()

	partAddr := kb.ArgU64(0)
	qFullAddr := kb.ArgU64(1)
	outAddr := kb.ArgU64(2)
	numSplits := kb.ArgU32(3)

	c24 := kb.U32(24)
	c256 := kb.U32(256)
	c257 := kb.U32(257)
	c260 := kb.U32(QSAAttentionSplitPartStrideF32)
	c512 := kb.U32(512)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cNegHuge := kb.F32(-1e30)

	headBase := kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits)

	kb.If(kb.ULt(lid, kb.C32), func() {
		hasSplit := kb.ULt(lid, numSplits)
		safeS := kb.Select(hasSplit, lid, kb.C0)
		slotBase := kb.IMul(kb.IAdd(headBase, safeS), c260)
		mVal := kb.Select(hasSplit, kb.LoadF32(partAddr, kb.IAdd(slotBase, c256)), cNegHuge)
		lVal := kb.Select(hasSplit, kb.LoadF32(partAddr, kb.IAdd(slotBase, c257)), kb.CF0)
		isActive := kb.FGt(lVal, kb.CF0)
		mAct := kb.Select(isActive, mVal, cNegHuge)
		mMax := kb.SubgroupFMax(mAct)
		wVal := kb.Select(isActive, kb.Exp(kb.FSub(mVal, mMax)), kb.CF0)
		totL := kb.SubgroupFAdd(kb.FMul(lVal, wVal))
		invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
		kb.StoreShared(smemW, lid, kb.FMul(wVal, invL))
	})
	kb.WorkgroupBarrier()

	kb.ForU32(kb.C0, numSplits, kb.C1, func(s ir.Val) {
		ws := kb.LoadShared(smemW, s)
		kb.If(kb.FGt(ws, kb.CF0), func() {
			a := kb.LoadF32(partAddr, kb.IAdd(kb.IMul(kb.IAdd(headBase, s), c260), lid))
			kb.StoreLocal(vAcc, kb.FMA(a, ws, kb.LoadLocal(vAcc)))
		})
	})

	qBaseF32 := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	gateVal := kb.LoadF32(qFullAddr, kb.IAdd(kb.IAdd(qBaseF32, c256), lid))
	gated := kb.FMul(kb.LoadLocal(vAcc), kb.Sigmoid(gateVal))
	kb.StoreF32(outAddr, kb.IAdd(kb.IMul(tok, c6144), kb.IAdd(kb.IMul(qh, c256), lid)), gated)
	return kb.Build()
}
