package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

func QSANormRoPEKVQuantSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_norm_rope_kv_quant", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeF32, ArgTypeU32, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112})

	vBP := kb.DeclareLocal(ir.TU32, kb.C0)
	vVPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vFreq := kb.DeclareLocal(ir.TF32, kb.CF0)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	h := kb.IAdd(kb.Shl(wg, kb.C3), subID)
	c26 := kb.U32(26)

	kb.If(kb.ULt(h, c26), func() {
		q := newQSANormRoPEKVQuantCtx(kb, qsaNormQuantHeadArgs{vBP: vBP, vVPage: vVPage, vRopePos: vRopePos, vFreq: vFreq, tok: tok, lane: lane, h: h})
		kb.IfElse(kb.ULt(h, q.c24), q.emitQ, q.emitKV)
	})
	return kb.Build()
}

type qsaNormQuantHeadArgs struct {
	vBP, vVPage, vRopePos, vFreq ir.LocalVar
	tok, lane, h                 ir.Val
}

type qsaNormRoPEKVQuantCtx struct {
	kb                                       *KB
	tok, lane, h, vPage, subCell, kvFlags    ir.Val
	qFullAddr, kInAddr, vInAddr              ir.Val
	qNormAddr, kNormAddr                     ir.Val
	kCacheAddr, vCacheAddr, kScAddr, vScAddr ir.Val
	c24, c64, c256, c512, c12288, cFF, cF    ir.Val
	cfInv256, cf127, cfNeg127, cf7, cfNeg8   ir.Val
	cf8, cfEps, cfMinSc, cv, sv              ir.Val
	isPack4Leader, pack4Col                  ir.Val
	isPack8Leader, pack8Col                  ir.Val
}

func newQSANormRoPEKVQuantCtx(kb *KB, a qsaNormQuantHeadArgs) *qsaNormRoPEKVQuantCtx {
	qFullAddr := kb.ArgU64(0)
	kInAddr := kb.ArgU64(1)
	vInAddr := kb.ArgU64(2)
	qNormAddr := kb.ArgU64(3)
	kNormAddr := kb.ArgU64(4)
	kCacheAddr := kb.ArgU64(5)
	vCacheAddr := kb.ArgU64(6)
	kScAddr := kb.ArgU64(7)
	vScAddr := kb.ArgU64(8)
	basePosPC := kb.ArgU32(9)
	resCells := kb.ArgU32(10)
	basePosPtrAddr := kb.ArgU64(11)
	p2sAddr := kb.ArgU64(12)
	invFreqAddr := kb.ArgU64(13)
	mscalePC := kb.ArgF32(14)
	kvFlags := kb.ArgU32(15)
	pos3DAddr := kb.ArgU64(16)

	cU64Zero := kb.U64(0)
	kb.StoreLocal(a.vBP, basePosPC)
	kb.If(kb.INeU64(basePosPtrAddr, cU64Zero), func() {
		kb.StoreLocal(a.vBP, kb.LoadU32(basePosPtrAddr, kb.C0))
	})
	pos := kb.IAdd(kb.LoadLocal(a.vBP), a.tok)

	kb.StoreLocal(a.vVPage, kb.Shr(kb.UMod(pos, resCells), kb.C2))
	kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
		kb.StoreLocal(a.vVPage, kb.LoadU32(p2sAddr, kb.Shr(pos, kb.C2)))
	})
	vPage := kb.LoadLocal(a.vVPage)
	subCell := kb.BitAnd(pos, kb.C3)

	c24 := kb.U32(24)
	c64 := kb.U32(64)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c12288 := kb.U32(24 * 512)
	cFF := kb.U32(0xFF)
	cF := kb.U32(0xF)
	cfInv256 := kb.F32(1.0 / 256.0)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cf7 := kb.F32(7.0)
	cfNeg8 := kb.F32(-8.0)
	cf8 := kb.F32(8.0)
	cfEps := kb.F32(1e-6)
	cfMinSc := kb.F32(1e-12)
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

	return &qsaNormRoPEKVQuantCtx{
		kb: kb, tok: a.tok, lane: a.lane, h: a.h, vPage: vPage, subCell: subCell, kvFlags: kvFlags,
		qFullAddr: qFullAddr, kInAddr: kInAddr, vInAddr: vInAddr, qNormAddr: qNormAddr, kNormAddr: kNormAddr,
		kCacheAddr: kCacheAddr, vCacheAddr: vCacheAddr, kScAddr: kScAddr, vScAddr: vScAddr,
		c24: c24, c64: c64, c256: c256, c512: c512, c12288: c12288, cFF: cFF, cF: cF,
		cfInv256: cfInv256, cf127: cf127, cfNeg127: cfNeg127, cf7: cf7, cfNeg8: cfNeg8,
		cf8: cf8, cfEps: cfEps, cfMinSc: cfMinSc, cv: cv, sv: sv,
		isPack4Leader: kb.IEq(kb.BitAnd(a.lane, kb.C3), kb.C0),
		pack4Col:      kb.Shr(a.lane, kb.C2),
		isPack8Leader: kb.IEq(kb.BitAnd(a.lane, kb.C7), kb.C0),
		pack8Col:      kb.Shr(a.lane, kb.C3),
	}
}

func (q *qsaNormRoPEKVQuantCtx) quantQ4Store(dstDataAddr, dstScAddr, cellHead ir.Val, vals [8]ir.Val) {
	kb := q.kb
	rot := emitFWHT256Strided(kb, q.lane, vals)
	dataBase := kb.IMul(cellHead, kb.C32)
	scBase := kb.Shl(cellHead, kb.C2)
	var sc [8]ir.Val
	for j := range uint32(8) {
		mx := kb.SubgroupFMax(kb.FAbs(rot[j]))
		s := kb.FMax(kb.FDiv(mx, q.cf7), q.cfMinSc)
		sc[j] = s
		scaled := kb.FMul(rot[j], kb.FDiv(kb.CF1, s))
		adj := kb.FAdd(kb.FClamp(kb.Rndne(scaled), q.cfNeg8, q.cf7), q.cf8)
		q0 := kb.BitAnd(kb.F32ToU32(adj), q.cF)
		p2 := kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C4))
		p4 := kb.BitOr(p2, kb.Shl(kb.SubgroupShuffleXor(p2, kb.C2), kb.C8))
		p8 := kb.BitOr(p4, kb.Shl(kb.SubgroupShuffleXor(p4, kb.C4), kb.C16))
		kb.If(q.isPack8Leader, func() {
			kb.StoreU32(dstDataAddr, kb.IAdd(dataBase, kb.IAdd(kb.U32(j*4), q.pack8Col)), p8)
		})
	}
	kb.If(kb.IEq(q.lane, kb.C0), func() {
		for p := range uint32(4) {
			kb.StoreU32(dstScAddr, kb.IAdd(scBase, kb.U32(p)), kb.PackHalf2x16(sc[p*2], sc[p*2+1]))
		}
	})
}

func (q *qsaNormRoPEKVQuantCtx) quantS8Store(dstAddr, baseU32, invSc ir.Val, vals [8]ir.Val) {
	kb := q.kb
	for j := range uint32(8) {
		scaled := kb.FMul(vals[j], invSc)
		adj := kb.Select(kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
		s32 := kb.F32ToS32(kb.FClamp(adj, q.cfNeg127, q.cf127))
		q0 := kb.BitAnd(kb.BitcastU32(s32), q.cFF)
		pk := kb.BitOr(
			kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
			kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), q.c24)),
		)
		kb.If(q.isPack4Leader, func() {
			kb.StoreU32(dstAddr, kb.IAdd(baseU32, kb.IAdd(kb.U32(j*8), q.pack4Col)), pk)
		})
	}
}

func (q *qsaNormRoPEKVQuantCtx) emitQ() {
	kb := q.kb
	qBase := kb.IAdd(kb.IMul(q.tok, q.c12288), kb.IMul(q.h, q.c512))
	var v [8]ir.Val
	sq := kb.CF0
	for j := range uint32(8) {
		d := kb.IAdd(q.lane, kb.U32(j*32))
		v[j] = kb.LoadF32(q.qFullAddr, kb.IAdd(qBase, d))
		sq = kb.FMA(v[j], v[j], sq)
	}
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), q.cfInv256), q.cfEps)))
	for j := range uint32(8) {
		d := kb.IAdd(q.lane, kb.U32(j*32))
		v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(q.qNormAddr, d)), invRMS)
	}
	r0 := kb.FSub(kb.FMul(v[0], q.cv), kb.FMul(v[1], q.sv))
	r1 := kb.FAdd(kb.FMul(v[0], q.sv), kb.FMul(v[1], q.cv))
	v[0], v[1] = r0, r1
	for j := range uint32(8) {
		d := kb.IAdd(q.lane, kb.U32(j*32))
		kb.StoreF32(q.qFullAddr, kb.IAdd(qBase, d), v[j])
	}
}

func (q *qsaNormRoPEKVQuantCtx) emitKV() {
	kb := q.kb
	kvh := kb.ISub(q.h, q.c24)
	kvBase := kb.IAdd(kb.IMul(q.tok, q.c512), kb.IMul(kvh, q.c256))
	cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(q.vPage, kb.C1), kvh), kb.C2), q.subCell)

	var kv [8]ir.Val
	sq := kb.CF0
	for j := range uint32(8) {
		d := kb.IAdd(q.lane, kb.U32(j*32))
		kv[j] = kb.LoadF32(q.kInAddr, kb.IAdd(kvBase, d))
		sq = kb.FMA(kv[j], kv[j], sq)
	}
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), q.cfInv256), q.cfEps)))
	for j := range uint32(8) {
		d := kb.IAdd(q.lane, kb.U32(j*32))
		kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(q.kNormAddr, d)), invRMS)
	}
	r0 := kb.FSub(kb.FMul(kv[0], q.cv), kb.FMul(kv[1], q.sv))
	r1 := kb.FAdd(kb.FMul(kv[0], q.sv), kb.FMul(kv[1], q.cv))
	kv[0], kv[1] = r0, r1

	isKQ4 := kb.INe(kb.BitAnd(q.kvFlags, kb.C4), kb.C0)
	kb.IfElse(isKQ4, func() {
		q.quantQ4Store(q.kCacheAddr, q.kScAddr, cellHead, kv)
	}, func() {
		kMax := kb.CF0
		for j := range 8 {
			kMax = kb.FMax(kMax, kb.FAbs(kv[j]))
		}
		kScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(kMax), q.cf127), q.cfMinSc)
		kb.If(kb.IEq(q.lane, kb.C0), func() { kb.StoreF32(q.kScAddr, cellHead, kScale) })
		q.quantS8Store(q.kCacheAddr, kb.IMul(cellHead, q.c64), kb.FDiv(kb.CF1, kScale), kv)
	})

	var vv [8]ir.Val
	for j := range uint32(8) {
		d := kb.IAdd(q.lane, kb.U32(j*32))
		vv[j] = kb.LoadF32(q.vInAddr, kb.IAdd(kvBase, d))
	}
	q.quantQ4Store(q.vCacheAddr, q.vScAddr, cellHead, vv)
}

// QSAAttentionQuantSpec computes causal 12:1 GQA attention over Paged Hadamard Q4_0 / K8V4 KV caches.
// Grid = (24, T, 1), localX = 256. Uses QSAAttentionBatchPushConst.
func QSAAttentionQuantSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_attention_quant", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU32, ArgTypeU32,
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112, 120})
	b := newQSAAttnQuantBuilder(kb)
	b.emitKVLoop()
	b.emitMergeAndStore()
	return kb.Build()
}

type qsaAttnQuantBuilder struct {
	kb                                         *KB
	smemM, smemL, smemAcc                      ir.SharedArray
	cNegHuge                                   ir.Val
	vMax, vSum, vLogit                         ir.LocalVar
	vAcc                                       [8]ir.LocalVar
	rv                                         qsaKVResolveVars
	cfg                                        qsaKVResolveCfg
	qh, tok, lid, lane, subID                  ir.Val
	qAddr, selAddr, outAddr, width, selBase    ir.Val
	isKQ4, outIsF16                            ir.Val
	c64, c256, c6144, cF, cf8, cfInvSqrt256    ir.Val
	qBase                                      ir.Val
	q8                                         [8]ir.Val
	q4WordInBlk, q4Shift, s8WordInBlk, s8Shift ir.Val
}

func newQSAAttnQuantBuilder(kb *KB) *qsaAttnQuantBuilder {
	smemM := kb.DeclareSharedF32(8)
	smemL := kb.DeclareSharedF32(8)
	smemAcc := kb.DeclareSharedF32(8 * 256)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	vLogit := kb.DeclareLocal(ir.TF32, kb.CF0)
	rv := newQSAKVResolveVars(kb)
	var vAcc [8]ir.LocalVar
	for j := range 8 {
		vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	qAddr := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selAddr := kb.ArgU64(5)
	widthsAddr := kb.ArgU64(6)
	outAddr := kb.ArgU64(7)
	selStride := kb.ArgU32(8)
	padOutF16 := kb.ArgU32(9)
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
	isKQ4 := kb.INe(kb.BitAnd(kvFlags, kb.C4), kb.C0)
	outIsF16 := kb.INe(padOutF16, kb.C0)

	width := kb.LoadU32(widthsAddr, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.U32(12)
	c64 := kb.U32(64)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cF := kb.U32(0xF)
	cf8 := kb.F32(8.0)
	cfInvSqrt256 := kb.F32(1.0 / 16.0)

	kvh := kb.UDiv(qh, c12)
	qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	var q8 [8]ir.Val
	for j := range uint32(8) {
		q8[j] = kb.LoadF32(qAddr, kb.IAdd(qBase, kb.IAdd(lane, kb.U32(j*32))))
	}
	qRot := emitFWHT256Strided(kb, lane, q8)
	for j := range 8 {
		q8[j] = kb.Select(isKQ4, qRot[j], q8[j])
	}

	return &qsaAttnQuantBuilder{
		kb: kb, smemM: smemM, smemL: smemL, smemAcc: smemAcc,
		cNegHuge: cNegHuge, vMax: vMax, vSum: vSum, vLogit: vLogit, vAcc: vAcc,
		rv: rv,
		cfg: qsaKVResolveCfg{
			kCacheAddr: kCacheAddr, vCacheAddr: vCacheAddr, kScAddr: kScAddr, vScAddr: vScAddr,
			p2sAddr: p2sAddr, sysKAddr: sysKAddr, sysVAddr: sysVAddr,
			sysKScAddr: sysKScAddr, sysVScAddr: sysVScAddr,
			hasP2S: hasP2S, hasSys: hasSys, isSysSeg: isSysSeg, isPaged: kb.C1, kvh: kvh,
			cInvalidSlot: cInvalidSlot, cSegShift: cSegShift, cSegMask: cSegMask,
		},
		qh: qh, tok: tok, lid: lid, lane: lane, subID: subID,
		qAddr: qAddr, selAddr: selAddr, outAddr: outAddr, width: width, selBase: selBase,
		isKQ4: isKQ4, outIsF16: outIsF16,
		c64: c64, c256: c256, c6144: c6144, cF: cF, cf8: cf8, cfInvSqrt256: cfInvSqrt256,
		qBase: qBase, q8: q8,
		q4WordInBlk: kb.Shr(lane, kb.C3),
		q4Shift:     kb.Shl(kb.BitAnd(lane, kb.C7), kb.C2),
		s8WordInBlk: kb.Shr(lane, kb.C2),
		s8Shift:     kb.Shl(kb.BitAnd(lane, kb.C3), kb.C3),
	}
}

func (b *qsaAttnQuantBuilder) unpackQ4SubBlockSc(scAddr, scBase ir.Val) [8]ir.Val {
	kb := b.kb
	var sc [8]ir.Val
	for p := range uint32(4) {
		w := kb.LoadU32(scAddr, kb.IAdd(scBase, kb.U32(p)))
		sc[p*2] = kb.UnpackFP16Low(w)
		sc[p*2+1] = kb.UnpackFP16High(w)
	}
	return sc
}

func (b *qsaAttnQuantBuilder) emitKVLoop() {
	kb := b.kb
	kb.ForU32(b.subID, b.width, kb.C8, func(si ir.Val) {
		slot := kb.LoadU32(b.selAddr, kb.IAdd(b.selBase, si))
		effK, effV, effKSc, effVSc, cellHead := b.resolvePagedCell(slot)
		kb.IfElse(b.isKQ4, func() {
			kDataBase := kb.IMul(cellHead, kb.C32)
			kSc := b.unpackQ4SubBlockSc(effKSc, kb.Shl(cellHead, kb.C2))
			dotPart := kb.CF0
			for j := range uint32(8) {
				w := kb.LoadU32(effK, kb.IAdd(kDataBase, kb.IAdd(kb.U32(j*4), b.q4WordInBlk)))
				qVal := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, b.q4Shift), b.cF)), b.cf8)
				dotPart = kb.FMA(b.q8[j], kb.FMul(qVal, kSc[j]), dotPart)
			}
			kb.StoreLocal(b.vLogit, kb.FMul(kb.SubgroupFAdd(dotPart), b.cfInvSqrt256))
		}, func() {
			kDataBase := kb.IMul(cellHead, b.c64)
			kSc := kb.LoadF32(effKSc, cellHead)
			dotPart := kb.CF0
			for j := range uint32(8) {
				w := kb.LoadU32(effK, kb.IAdd(kDataBase, kb.IAdd(kb.U32(j*8), b.s8WordInBlk)))
				qVal := kb.S32ToF32(kb.BitFieldSExtract(w, b.s8Shift, kb.C8))
				dotPart = kb.FMA(b.q8[j], qVal, dotPart)
			}
			kb.StoreLocal(b.vLogit, kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), b.cfInvSqrt256))
		})
		logit := kb.LoadLocal(b.vLogit)
		curM := kb.LoadLocal(b.vMax)
		curL := kb.LoadLocal(b.vSum)
		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		kb.StoreLocal(b.vMax, newM)
		kb.StoreLocal(b.vSum, kb.FMA(curL, alpha, p))

		vDataBase := kb.IMul(cellHead, kb.C32)
		vSc := b.unpackQ4SubBlockSc(effVSc, kb.Shl(cellHead, kb.C2))
		for j := range uint32(8) {
			w := kb.LoadU32(effV, kb.IAdd(vDataBase, kb.IAdd(kb.U32(j*4), b.q4WordInBlk)))
			vVal := kb.FMul(kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, b.q4Shift), b.cF)), b.cf8), vSc[j])
			kb.StoreLocal(b.vAcc[j], kb.FMA(p, vVal, kb.FMul(kb.LoadLocal(b.vAcc[j]), alpha)))
		}
	})
}

func (b *qsaAttnQuantBuilder) resolvePagedCell(slot ir.Val) (effK, effV, effKSc, effVSc, cellHead ir.Val) {
	kb := b.kb
	rv, cfg := b.rv, b.cfg
	logPage := kb.Shr(slot, kb.C2)
	kb.StoreLocal(rv.vVPage, logPage)
	kb.If(cfg.hasP2S, func() {
		kb.StoreLocal(rv.vVPage, kb.LoadU32(cfg.p2sAddr, logPage))
	})
	vp := kb.LoadLocal(rv.vVPage)
	isSys := kb.LogAnd(cfg.hasSys, kb.IEq(vp, cfg.cInvalidSlot))
	kb.StoreLocal(rv.vEffPage, kb.Select(isSys, logPage, vp))
	kb.StoreLocal(rv.vEffK, kb.Select(isSys, cfg.sysKAddr, cfg.kCacheAddr))
	kb.StoreLocal(rv.vEffV, kb.Select(isSys, cfg.sysVAddr, cfg.vCacheAddr))
	kb.StoreLocal(rv.vEffKSc, kb.Select(isSys, cfg.sysKScAddr, cfg.kScAddr))
	kb.StoreLocal(rv.vEffVSc, kb.Select(isSys, cfg.sysVScAddr, cfg.vScAddr))
	kb.If(kb.LogAnd(isSys, cfg.isSysSeg), func() {
		dirBase := kb.Shl(kb.Shr(logPage, cfg.cSegShift), kb.C2)
		kb.StoreLocal(rv.vEffPage, kb.BitAnd(logPage, cfg.cSegMask))
		kb.StoreLocal(rv.vEffK, kb.LoadU64(cfg.sysKAddr, dirBase))
		kb.StoreLocal(rv.vEffV, kb.LoadU64(cfg.sysKAddr, kb.IAdd(dirBase, kb.C1)))
		kb.StoreLocal(rv.vEffKSc, kb.LoadU64(cfg.sysKAddr, kb.IAdd(dirBase, kb.C2)))
		kb.StoreLocal(rv.vEffVSc, kb.LoadU64(cfg.sysKAddr, kb.IAdd(dirBase, kb.C3)))
	})
	effPage := kb.LoadLocal(rv.vEffPage)
	return kb.LoadLocal(rv.vEffK), kb.LoadLocal(rv.vEffV), kb.LoadLocal(rv.vEffKSc), kb.LoadLocal(rv.vEffVSc),
		kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), cfg.kvh), kb.C2), kb.BitAnd(slot, kb.C3))
}

func (b *qsaAttnQuantBuilder) emitMergeAndStore() {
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
		unrot := emitFWHT256Strided(kb, b.lane, merged)

		outTokBase := kb.IAdd(kb.IMul(b.tok, b.c6144), kb.IMul(b.qh, b.c256))
		gateBase := kb.IAdd(b.qBase, b.c256)
		isEvenLane := kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
		for j := range uint32(8) {
			d := kb.IAdd(b.lane, kb.U32(j*32))
			outVal := kb.FMul(unrot[j], kb.Sigmoid(kb.LoadF32(b.qAddr, kb.IAdd(gateBase, d))))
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
