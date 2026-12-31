package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QSANormRoPEKVPushConst is the 80-byte kernarg block for QSANormRoPEKVSpec.
type QSANormRoPEKVPushConst struct {
	QFullAddr  uint64 // [24 * 512] F32
	KInAddr    uint64 // [2 * 256] F32
	VInAddr    uint64 // [2 * 256] F32
	QNormWAddr uint64 // [256] F32
	KNormWAddr uint64 // [256] F32
	KCacheAddr uint64 // [maxCells * 2 * 256] int8
	VCacheAddr uint64 // [maxCells * 2 * 256] int8
	KScaleAddr uint64 // [maxCells * 2] F32
	VScaleAddr uint64 // [maxCells * 2] F32
	Pos        uint32
	CellSlot   uint32
}

// QSANormRoPEKVSpec applies 256-dim RMSNorm + partial NeoX RoPE(64) to Q (WG 0..23) and K (WG 24..25),
// and writes symmetric INT8 quantized K & V + scales into the KV cache at CellSlot.
// Grid = (26, 1, 1), localX = 256.
func QSANormRoPEKVSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_norm_rope_kv", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76})
	smemVal := kb.DeclareSharedF32(256)
	smemRed := kb.DeclareSharedF32(8)

	wg := kb.WGIdX()
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

	qFullAddr := kb.ArgU64(0)
	kInAddr := kb.ArgU64(1)
	vInAddr := kb.ArgU64(2)
	qNormAddr := kb.ArgU64(3)
	kNormAddr := kb.ArgU64(4)
	kCacheAddr := kb.ArgU64(5)
	vCacheAddr := kb.ArgU64(6)
	kScAddr := kb.ArgU64(7)
	vScAddr := kb.ArgU64(8)
	pos := kb.ArgU32(9)
	slot := kb.ArgU32(10)

	c24 := kb.U32(24)
	c64 := kb.U32(64)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	cf256 := kb.F32(256.0)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfEps := kb.F32(1e-6)
	cfMinSc := kb.F32(1e-12)
	cfLogFreqStep := kb.F32(float32(math.Log(1e7) * (-2.0 / 64.0)))

	wgSum8 := func(val ir.Val) ir.Val {
		s := kb.SubgroupFAdd(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadShared(smemRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FAdd(tot, kb.LoadShared(smemRed, kb.U32(i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}
	wgMax8 := func(val ir.Val) ir.Val {
		s := kb.SubgroupFMax(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadShared(smemRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FMax(tot, kb.LoadShared(smemRed, kb.U32(i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}
	quantToS8 := func(valF, invScale ir.Val) ir.Val {
		scaled := kb.FMul(valF, invScale)
		adj := kb.Select(kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
		return kb.F32ToS32(kb.FClamp(adj, cfNeg127, cf127))
	}

	isQ := kb.ULt(wg, c24)
	qIdx := kb.IAdd(kb.IMul(wg, c512), d)
	kvh := kb.ISub(wg, c24)
	kIdx := kb.IAdd(kb.IMul(kvh, c256), d)

	kb.IfElse(isQ, func() {
		kb.StoreShared(smemVal, d, kb.LoadF32(qFullAddr, qIdx))
	}, func() {
		kb.StoreShared(smemVal, d, kb.LoadF32(kInAddr, kIdx))
	})
	kb.WorkgroupBarrier()
	rawVal := kb.LoadShared(smemVal, d)
	normW := kb.Select(isQ, kb.LoadF32(qNormAddr, d), kb.LoadF32(kNormAddr, d))

	sumSq := wgSum8(kb.FMul(rawVal, rawVal))
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, cf256), cfEps)))
	normed := kb.FMul(kb.FMul(rawVal, normW), invRMS)
	kb.StoreShared(smemVal, d, normed)
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(d, c64), func() {
		isHi := kb.INe(kb.BitAnd(d, kb.C32), kb.C0)
		pairI := kb.BitAnd(d, kb.U32(31))
		x0 := kb.LoadShared(smemVal, pairI)
		x1 := kb.LoadShared(smemVal, kb.IAdd(pairI, kb.C32))
		theta := kb.FMul(kb.U32ToF32(pos), kb.Exp(kb.FMul(kb.U32ToF32(pairI), cfLogFreqStep)))
		cv := kb.Cos(theta)
		sv := kb.Sin(theta)
		rot0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		rot1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		kb.StoreShared(smemVal, d, kb.Select(isHi, rot1, rot0))
	})
	kb.WorkgroupBarrier()
	finalVal := kb.LoadShared(smemVal, d)

	kb.IfElse(isQ, func() {
		kb.StoreF32(qFullAddr, qIdx, finalVal)
	}, func() {
		cellHead := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cacheIdx := kb.IAdd(kb.IMul(cellHead, c256), d)

		kAbsMax := wgMax8(kb.FAbs(finalVal))
		kScale := kb.FMax(kb.FDiv(kAbsMax, cf127), cfMinSc)
		kb.StoreS8(kCacheAddr, cacheIdx, quantToS8(finalVal, kb.FDiv(kb.CF1, kScale)))
		kb.If(kb.IEq(d, kb.C0), func() { kb.StoreF32(kScAddr, cellHead, kScale) })

		vVal := kb.LoadF32(vInAddr, kIdx)
		vAbsMax := wgMax8(kb.FAbs(vVal))
		vScale := kb.FMax(kb.FDiv(vAbsMax, cf127), cfMinSc)
		kb.StoreS8(vCacheAddr, cacheIdx, quantToS8(vVal, kb.FDiv(kb.CF1, vScale)))
		kb.If(kb.IEq(d, kb.C0), func() { kb.StoreF32(vScAddr, cellHead, vScale) })
	})
	return kb.Build()
}

// QSANormRoPEKVBatchSpec applies Norm + partial NeoX RoPE (+ YaRN / 3D M-RoPE) + INT8 KV write across T tokens.
// Grid = (26, T, 1), localX = 256. Uses QSANormRoPEKVBatchPushConst.
func QSANormRoPEKVBatchSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_norm_rope_kv_batch", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeF32, ArgTypeU32, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112})
	b := newQSANormRoPEKVBatchBuilder(kb)
	b.emitNorm()
	b.emitRoPE()
	b.emitStore()
	return kb.Build()
}

type qsaNormRoPEKVBatchBuilder struct {
	kb                                       *KB
	smemVal, smemRed                         ir.SharedArray
	vRopePos, vFreq                          ir.LocalVar
	d, lane, subID, tok                      ir.Val
	qFullAddr, kInAddr, vInAddr              ir.Val
	qNormAddr, kNormAddr                     ir.Val
	kCacheAddr, vCacheAddr, kScAddr, vScAddr ir.Val
	pos, slot, vPage, subCell                ir.Val
	invFreqAddr, mscale, pos3DAddr, isPaged  ir.Val
	isQ, qIdx, kvh, kIdx                     ir.Val
	cU64Zero, c64, c256                      ir.Val
	cf256, cf127, cfNeg127, cfEps, cfMinSc   ir.Val
	cfLogFreqStep                            ir.Val
}

func newQSANormRoPEKVBatchBuilder(kb *KB) *qsaNormRoPEKVBatchBuilder {
	smemVal := kb.DeclareSharedF32(256)
	smemRed := kb.DeclareSharedF32(8)

	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vVPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vFreq := kb.DeclareLocal(ir.TF32, kb.CF0)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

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
	kb.StoreLocal(vBasePos, basePosPC)
	kb.If(kb.IEq(basePosPC, kb.U32(0xFFFFFFFF)), func() {
		kb.StoreLocal(vBasePos, kb.LoadU32(kb.ArgU64(11), kb.C0))
	})
	basePos := kb.LoadLocal(vBasePos)

	pos := kb.IAdd(basePos, tok)
	slot := kb.UMod(pos, resCells)
	p2sAddr := kb.ArgU64(12)
	invFreqAddr := kb.ArgU64(13)
	mscalePC := kb.ArgF32(14)
	kvFlags := kb.ArgU32(15)
	pos3DAddr := kb.ArgU64(16)
	cU64Zero := kb.U64(0)
	isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)
	mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)

	kb.StoreLocal(vVPage, kb.Shr(slot, kb.C2))
	kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
		kb.StoreLocal(vVPage, kb.LoadU32(p2sAddr, kb.Shr(pos, kb.C2)))
	})
	vPage := kb.LoadLocal(vVPage)
	subCell := kb.BitAnd(pos, kb.C3)

	c24 := kb.U32(24)
	c64 := kb.U32(64)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c12288 := kb.U32(24 * 512)
	cf256 := kb.F32(256.0)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfEps := kb.F32(1e-6)
	cfMinSc := kb.F32(1e-12)
	cfLogFreqStep := kb.F32(float32(math.Log(1e7) * (-2.0 / 64.0)))

	isQ := kb.ULt(wg, c24)
	qIdx := kb.IAdd(kb.IMul(tok, c12288), kb.IAdd(kb.IMul(wg, c512), d))
	kvh := kb.ISub(wg, c24)
	kIdx := kb.IAdd(kb.IMul(tok, c512), kb.IAdd(kb.IMul(kvh, c256), d))
	return &qsaNormRoPEKVBatchBuilder{
		kb:            kb,
		smemVal:       smemVal,
		smemRed:       smemRed,
		vRopePos:      vRopePos,
		vFreq:         vFreq,
		d:             d,
		lane:          lane,
		subID:         subID,
		tok:           tok,
		qFullAddr:     qFullAddr,
		kInAddr:       kInAddr,
		vInAddr:       vInAddr,
		qNormAddr:     qNormAddr,
		kNormAddr:     kNormAddr,
		kCacheAddr:    kCacheAddr,
		vCacheAddr:    vCacheAddr,
		kScAddr:       kScAddr,
		vScAddr:       vScAddr,
		pos:           pos,
		slot:          slot,
		vPage:         vPage,
		subCell:       subCell,
		invFreqAddr:   invFreqAddr,
		mscale:        mscale,
		pos3DAddr:     pos3DAddr,
		isPaged:       isPaged,
		isQ:           isQ,
		qIdx:          qIdx,
		kvh:           kvh,
		kIdx:          kIdx,
		cU64Zero:      cU64Zero,
		c64:           c64,
		c256:          c256,
		cf256:         cf256,
		cf127:         cf127,
		cfNeg127:      cfNeg127,
		cfEps:         cfEps,
		cfMinSc:       cfMinSc,
		cfLogFreqStep: cfLogFreqStep,
	}
}

func (b *qsaNormRoPEKVBatchBuilder) wgSum8(val ir.Val) ir.Val {
	kb := b.kb
	s := kb.SubgroupFAdd(val)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemRed, b.subID, s) })
	kb.WorkgroupBarrier()
	tot := kb.LoadShared(b.smemRed, kb.C0)
	for i := uint32(1); i < 8; i++ {
		tot = kb.FAdd(tot, kb.LoadShared(b.smemRed, kb.U32(i)))
	}
	kb.WorkgroupBarrier()
	return tot
}

func (b *qsaNormRoPEKVBatchBuilder) wgMax8(val ir.Val) ir.Val {
	kb := b.kb
	s := kb.SubgroupFMax(val)
	kb.If(kb.IEq(b.lane, kb.C0), func() { kb.StoreShared(b.smemRed, b.subID, s) })
	kb.WorkgroupBarrier()
	tot := kb.LoadShared(b.smemRed, kb.C0)
	for i := uint32(1); i < 8; i++ {
		tot = kb.FMax(tot, kb.LoadShared(b.smemRed, kb.U32(i)))
	}
	kb.WorkgroupBarrier()
	return tot
}

func (b *qsaNormRoPEKVBatchBuilder) quantToS8(valF, invScale ir.Val) ir.Val {
	kb := b.kb
	scaled := kb.FMul(valF, invScale)
	adj := kb.Select(kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
	return kb.F32ToS32(kb.FClamp(adj, b.cfNeg127, b.cf127))
}

func (b *qsaNormRoPEKVBatchBuilder) emitNorm() {
	kb := b.kb
	kb.IfElse(b.isQ, func() {
		kb.StoreShared(b.smemVal, b.d, kb.LoadF32(b.qFullAddr, b.qIdx))
	}, func() {
		kb.StoreShared(b.smemVal, b.d, kb.LoadF32(b.kInAddr, b.kIdx))
	})
	kb.WorkgroupBarrier()
	rawVal := kb.LoadShared(b.smemVal, b.d)
	normW := kb.Select(b.isQ, kb.LoadF32(b.qNormAddr, b.d), kb.LoadF32(b.kNormAddr, b.d))
	sumSq := b.wgSum8(kb.FMul(rawVal, rawVal))
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, b.cf256), b.cfEps)))
	kb.StoreShared(b.smemVal, b.d, kb.FMul(kb.FMul(rawVal, normW), invRMS))
	kb.WorkgroupBarrier()
}

func (b *qsaNormRoPEKVBatchBuilder) emitRoPE() {
	kb := b.kb
	kb.If(kb.ULt(b.d, b.c64), func() {
		isHi := kb.INe(kb.BitAnd(b.d, kb.C32), kb.C0)
		pairI := kb.BitAnd(b.d, kb.U32(31))
		x0 := kb.LoadShared(b.smemVal, pairI)
		x1 := kb.LoadShared(b.smemVal, kb.IAdd(pairI, kb.C32))
		kb.IfElse(kb.INeU64(b.invFreqAddr, b.cU64Zero), func() {
			kb.StoreLocal(b.vFreq, kb.LoadF32(b.invFreqAddr, pairI))
		}, func() {
			kb.StoreLocal(b.vFreq, kb.Exp(kb.FMul(kb.U32ToF32(pairI), b.cfLogFreqStep)))
		})
		ropePos := emitMRoPEPos(kb, b.vRopePos, b.pos3DAddr, b.tok, pairI, b.pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), kb.LoadLocal(b.vFreq))
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, b.mscale)
		sv := kb.FMul(sRaw, b.mscale)
		rot0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		rot1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		kb.StoreShared(b.smemVal, b.d, kb.Select(isHi, rot1, rot0))
	})
	kb.WorkgroupBarrier()
}

func (b *qsaNormRoPEKVBatchBuilder) emitStore() {
	kb := b.kb
	finalVal := kb.LoadShared(b.smemVal, b.d)
	kb.IfElse(b.isQ, func() {
		kb.StoreF32(b.qFullAddr, b.qIdx, finalVal)
	}, func() {
		pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(b.vPage, kb.C1), b.kvh), kb.C2), b.subCell)
		flatCH := kb.IAdd(kb.IMul(b.slot, kb.C2), b.kvh)
		cellHead := kb.Select(b.isPaged, pagedCH, flatCH)
		cacheIdx := kb.IAdd(kb.IMul(cellHead, b.c256), b.d)

		kAbsMax := b.wgMax8(kb.FAbs(finalVal))
		kScale := kb.FMax(kb.FDiv(kAbsMax, b.cf127), b.cfMinSc)
		kb.StoreS8(b.kCacheAddr, cacheIdx, b.quantToS8(finalVal, kb.FDiv(kb.CF1, kScale)))
		kb.If(kb.IEq(b.d, kb.C0), func() { kb.StoreF32(b.kScAddr, cellHead, kScale) })

		vVal := kb.LoadF32(b.vInAddr, b.kIdx)
		vAbsMax := b.wgMax8(kb.FAbs(vVal))
		vScale := kb.FMax(kb.FDiv(vAbsMax, b.cf127), b.cfMinSc)
		kb.StoreS8(b.vCacheAddr, cacheIdx, b.quantToS8(vVal, kb.FDiv(kb.CF1, vScale)))
		kb.If(kb.IEq(b.d, kb.C0), func() { kb.StoreF32(b.vScAddr, cellHead, vScale) })
	})
}

// QSAAttentionPushConst is the 64-byte kernarg block for QSAAttentionSpec.
type QSAAttentionPushConst struct {
	QFullAddr  uint64
	KCacheAddr uint64
	VCacheAddr uint64
	KScaleAddr uint64
	VScaleAddr uint64
	SelAddr    uint64
	OutAddr    uint64
	Width      uint32
	Pad        uint32
}

// QSAAttentionSpec computes GQA attention (kv_h = q_h / 12) over INT8 KV cache + sigmoid(Gate).
// Grid = (24, 1, 1), localX = 256.
func QSAAttentionSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_attention", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 60})
	kb.EnableDirectUserSGPR()
	smemRed := kb.DeclareSharedF32(8)

	vMax := kb.DeclareLocal(ir.TF32, kb.F32(-1e30))
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	vAcc := kb.DeclareLocal(ir.TF32, kb.CF0)

	qh := kb.WGIdX()
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

	qFullAddr := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selAddr := kb.ArgU64(5)
	outAddr := kb.ArgU64(6)
	width := kb.ArgU32(7)

	c12 := kb.U32(12)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	cfInvSqrt256 := kb.F32(1.0 / 16.0)

	kvh := kb.UDiv(qh, c12)
	qBase := kb.IMul(qh, c512)
	qVal := kb.LoadF32(qFullAddr, kb.IAdd(qBase, d))
	gateVal := kb.LoadF32(qFullAddr, kb.IAdd(kb.IAdd(qBase, c256), d))

	kb.ForU32(kb.C0, width, kb.C1, func(si ir.Val) {
		slot := kb.LoadU32(selAddr, si)
		cellHead := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cIdx := kb.IAdd(kb.IMul(cellHead, c256), d)

		kSc := kb.LoadF32(kScAddr, cellHead)
		kVal := kb.FMul(kb.LoadS8AsF32(kCacheAddr, cIdx), kSc)

		subS := kb.SubgroupFAdd(kb.FMul(qVal, kVal))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, subS) })
		kb.WorkgroupBarrier()
		dot := kb.LoadShared(smemRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			dot = kb.FAdd(dot, kb.LoadShared(smemRed, kb.U32(i)))
		}
		kb.WorkgroupBarrier()
		logit := kb.FMul(dot, cfInvSqrt256)

		curM := kb.LoadLocal(vMax)
		curL := kb.LoadLocal(vSum)
		curA := kb.LoadLocal(vAcc)

		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		kb.StoreLocal(vMax, newM)
		kb.StoreLocal(vSum, kb.FMA(curL, alpha, p))

		vSc := kb.LoadF32(vScAddr, cellHead)
		vVal := kb.FMul(kb.LoadS8AsF32(vCacheAddr, cIdx), vSc)
		kb.StoreLocal(vAcc, kb.FMA(p, vVal, kb.FMul(curA, alpha)))
	})

	gated := kb.FMul(kb.FDiv(kb.LoadLocal(vAcc), kb.LoadLocal(vSum)), kb.Sigmoid(gateVal))
	kb.StoreF32(outAddr, kb.IAdd(kb.IMul(qh, c256), d), gated)
	return kb.Build()
}

// QSAAttentionBatchV2Spec is an 8-wave in-WG Split-KV QSA Attention kernel with ZERO WorkgroupBarriers in the KV loop.
// Grid = (24, T, 1), localX = 256. Uses QSAAttentionBatchPushConst.
func QSAAttentionBatchV2Spec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_attention_batch_v2", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU32, ArgTypeU32,
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112, 120})
	b := newQSAAttnBatchV2Builder(kb)
	b.emitKVLoop()
	b.emitReduceAndStore()
	return kb.Build()
}

type qsaKVResolveVars struct {
	vVPage, vEffPage               ir.LocalVar
	vEffK, vEffV, vEffKSc, vEffVSc ir.LocalVar
}

func newQSAKVResolveVars(kb *KB) qsaKVResolveVars {
	return qsaKVResolveVars{
		vVPage:   kb.DeclareLocal(ir.TU32, kb.C0),
		vEffPage: kb.DeclareLocal(ir.TU32, kb.C0),
		vEffK:    kb.DeclareLocal(ir.TU64, kb.U64(0)),
		vEffV:    kb.DeclareLocal(ir.TU64, kb.U64(0)),
		vEffKSc:  kb.DeclareLocal(ir.TU64, kb.U64(0)),
		vEffVSc:  kb.DeclareLocal(ir.TU64, kb.U64(0)),
	}
}

type qsaKVResolveCfg struct {
	kCacheAddr, vCacheAddr, kScAddr, vScAddr ir.Val
	p2sAddr, sysKAddr, sysVAddr              ir.Val
	sysKScAddr, sysVScAddr                   ir.Val
	hasP2S, hasSys, isSysSeg, isPaged, kvh   ir.Val
	cInvalidSlot, cSegShift, cSegMask        ir.Val
}

func emitQSAResolveCellHead(kb *KB, rv qsaKVResolveVars, cfg qsaKVResolveCfg, slot ir.Val) (effK, effV, effKSc, effVSc, cellHead ir.Val) {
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
	effK = kb.LoadLocal(rv.vEffK)
	effV = kb.LoadLocal(rv.vEffV)
	effKSc = kb.LoadLocal(rv.vEffKSc)
	effVSc = kb.LoadLocal(rv.vEffVSc)
	pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), cfg.kvh), kb.C2), kb.BitAnd(slot, kb.C3))
	flatCH := kb.IAdd(kb.IMul(slot, kb.C2), cfg.kvh)
	return effK, effV, effKSc, effVSc, kb.Select(cfg.isPaged, pagedCH, flatCH)
}

type qsaDotS8Args struct {
	vMax, vSum         ir.LocalVar
	vAcc               [8]ir.LocalVar
	q8                 [8]ir.Val
	kW0, kW1, vW0, vW1 ir.Val
	kSc, vSc           ir.Val
	c24, cfInvSqrt256  ir.Val
}

func emitQSADotS8OnlineUpdate(kb *KB, a qsaDotS8Args) {
	dotPart := kb.FMul(a.q8[0], kb.S32ToF32(kb.BitFieldSExtract(a.kW0, kb.C0, kb.C8)))
	dotPart = kb.FMA(a.q8[1], kb.S32ToF32(kb.BitFieldSExtract(a.kW0, kb.C8, kb.C8)), dotPart)
	dotPart = kb.FMA(a.q8[2], kb.S32ToF32(kb.BitFieldSExtract(a.kW0, kb.C16, kb.C8)), dotPart)
	dotPart = kb.FMA(a.q8[3], kb.S32ToF32(kb.BitFieldSExtract(a.kW0, a.c24, kb.C8)), dotPart)
	dotPart = kb.FMA(a.q8[4], kb.S32ToF32(kb.BitFieldSExtract(a.kW1, kb.C0, kb.C8)), dotPart)
	dotPart = kb.FMA(a.q8[5], kb.S32ToF32(kb.BitFieldSExtract(a.kW1, kb.C8, kb.C8)), dotPart)
	dotPart = kb.FMA(a.q8[6], kb.S32ToF32(kb.BitFieldSExtract(a.kW1, kb.C16, kb.C8)), dotPart)
	dotPart = kb.FMA(a.q8[7], kb.S32ToF32(kb.BitFieldSExtract(a.kW1, a.c24, kb.C8)), dotPart)
	logit := kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), a.kSc), a.cfInvSqrt256)

	curM := kb.LoadLocal(a.vMax)
	curL := kb.LoadLocal(a.vSum)
	newM := kb.FMax(curM, logit)
	alpha := kb.Exp(kb.FSub(curM, newM))
	p := kb.Exp(kb.FSub(logit, newM))
	kb.StoreLocal(a.vMax, newM)
	kb.StoreLocal(a.vSum, kb.FMA(curL, alpha, p))

	pv := kb.FMul(p, a.vSc)
	vWords := [2]ir.Val{a.vW0, a.vW1}
	shifts := [4]ir.Val{kb.C0, kb.C8, kb.C16, a.c24}
	for h := range 2 {
		for j := range 4 {
			vv := kb.S32ToF32(kb.BitFieldSExtract(vWords[h], shifts[j], kb.C8))
			kb.StoreLocal(a.vAcc[h*4+j], kb.FMA(pv, vv, kb.FMul(kb.LoadLocal(a.vAcc[h*4+j]), alpha)))
		}
	}
}

type qsaAttnBatchV2Builder struct {
	kb                          *KB
	smemM, smemL, smemAcc       ir.SharedArray
	vMax, vSum                  ir.LocalVar
	vAcc                        [8]ir.LocalVar
	rv                          qsaKVResolveVars
	cfg                         qsaKVResolveCfg
	qh, tok, lid, lane, subID   ir.Val
	qAddr, selAddr, outAddr     ir.Val
	width, selBase              ir.Val
	c24, c64, c128, c256, c512  ir.Val
	c6144, c12288, cfInvSqrt256 ir.Val
	q8                          [8]ir.Val
}

func newQSAAttnBatchV2Builder(kb *KB) *qsaAttnBatchV2Builder {
	smemM := kb.DeclareSharedF32(8)
	smemL := kb.DeclareSharedF32(8)
	smemAcc := kb.DeclareSharedF32(8 * 256)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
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

	c12 := kb.U32(12)
	c24 := kb.U32(24)
	c64 := kb.U32(64)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c3072 := kb.U32(24 * 128)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cfInvSqrt256 := kb.F32(1.0 / 16.0)

	kvh := kb.UDiv(qh, c12)
	qBaseV4 := kb.IAdd(kb.IMul(tok, c3072), kb.IMul(qh, c128))
	qv0 := kb.LoadVec4F32(qAddr, kb.IAdd(qBaseV4, lane))
	qv1 := kb.LoadVec4F32(qAddr, kb.IAdd(qBaseV4, kb.IAdd(lane, kb.C32)))
	var q8 [8]ir.Val
	for j := range uint32(4) {
		q8[j] = kb.Extract(qv0, j)
		q8[j+4] = kb.Extract(qv1, j)
	}
	return &qsaAttnBatchV2Builder{
		kb:      kb,
		smemM:   smemM,
		smemL:   smemL,
		smemAcc: smemAcc,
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
		qh: qh, tok: tok, lid: lid, lane: lane, subID: subID,
		qAddr: qAddr, selAddr: selAddr, outAddr: outAddr,
		width: width, selBase: selBase,
		c24: c24, c64: c64, c128: c128, c256: c256, c512: c512,
		c6144: c6144, c12288: c12288, cfInvSqrt256: cfInvSqrt256,
		q8: q8,
	}
}

func (b *qsaAttnBatchV2Builder) emitKVLoop() {
	kb := b.kb
	kb.ForU32(b.subID, b.width, kb.C8, func(si ir.Val) {
		slot := kb.LoadU32(b.selAddr, kb.IAdd(b.selBase, si))
		effK, effV, effKSc, effVSc, cellHead := emitQSAResolveCellHead(kb, b.rv, b.cfg, slot)
		cU32Base := kb.IMul(cellHead, b.c64)
		kSc := kb.LoadF32(effKSc, cellHead)
		vSc := kb.LoadF32(effVSc, cellHead)
		idx0 := kb.IAdd(cU32Base, b.lane)
		idx1 := kb.IAdd(idx0, kb.C32)
		kW0 := kb.LoadU32(effK, idx0)
		kW1 := kb.LoadU32(effK, idx1)
		vW0 := kb.LoadU32(effV, idx0)
		vW1 := kb.LoadU32(effV, idx1)
		emitQSADotS8OnlineUpdate(kb, qsaDotS8Args{
			vMax: b.vMax, vSum: b.vSum, vAcc: b.vAcc, q8: b.q8,
			kW0: kW0, kW1: kW1, vW0: vW0, vW1: vW1, kSc: kSc, vSc: vSc,
			c24: b.c24, cfInvSqrt256: b.cfInvSqrt256,
		})
	})
}

func (b *qsaAttnBatchV2Builder) emitReduceAndStore() {
	kb := b.kb
	kb.If(kb.IEq(b.lane, kb.C0), func() {
		kb.StoreShared(b.smemM, b.subID, kb.LoadLocal(b.vMax))
		kb.StoreShared(b.smemL, b.subID, kb.LoadLocal(b.vSum))
	})
	subAccBase := kb.Shl(b.subID, kb.C8)
	d0Base := kb.Shl(b.lane, kb.C2)
	d1Base := kb.IAdd(d0Base, b.c128)
	for j := range uint32(4) {
		kb.StoreShared(b.smemAcc, kb.IAdd(subAccBase, kb.IAdd(d0Base, kb.U32(j))), kb.LoadLocal(b.vAcc[j]))
		kb.StoreShared(b.smemAcc, kb.IAdd(subAccBase, kb.IAdd(d1Base, kb.U32(j))), kb.LoadLocal(b.vAcc[j+4]))
	}
	kb.WorkgroupBarrier()

	mMax := kb.LoadShared(b.smemM, kb.C0)
	for w := uint32(1); w < 8; w++ {
		mMax = kb.FMax(mMax, kb.LoadShared(b.smemM, kb.U32(w)))
	}
	totL := kb.CF0
	totA := kb.CF0
	for w := range uint32(8) {
		cW := kb.U32(w)
		lw := kb.LoadShared(b.smemL, cW)
		mw := kb.LoadShared(b.smemM, cW)
		ww := kb.Select(kb.FGt(lw, kb.CF0), kb.Exp(kb.FSub(mw, mMax)), kb.CF0)
		totL = kb.FMA(lw, ww, totL)
		totA = kb.FMA(kb.LoadShared(b.smemAcc, kb.IAdd(kb.U32(w*256), b.lid)), ww, totA)
	}
	qBaseF32 := kb.IAdd(kb.IMul(b.tok, b.c12288), kb.IMul(b.qh, b.c512))
	gateVal := kb.LoadF32(b.qAddr, kb.IAdd(kb.IAdd(qBaseF32, b.c256), b.lid))
	gated := kb.FMul(kb.FDiv(totA, totL), kb.Sigmoid(gateVal))
	kb.StoreF32(b.outAddr, kb.IAdd(kb.IMul(b.tok, b.c6144), kb.IAdd(kb.IMul(b.qh, b.c256), b.lid)), gated)
}

// QSAAttentionSplitReducePushConst is the 32-byte kernarg block for QSAAttentionGQASplitKVReduceSpec.
