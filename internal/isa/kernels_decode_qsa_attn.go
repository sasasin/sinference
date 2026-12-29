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
	qIdx := kb.IAdd(kb.IMul(tok, c12288), kb.IAdd(kb.IMul(wg, c512), d))
	kvh := kb.ISub(wg, c24)
	kIdx := kb.IAdd(kb.IMul(tok, c512), kb.IAdd(kb.IMul(kvh, c256), d))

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
		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			kb.StoreLocal(vFreq, kb.LoadF32(invFreqAddr, pairI))
		}, func() {
			kb.StoreLocal(vFreq, kb.Exp(kb.FMul(kb.U32ToF32(pairI), cfLogFreqStep)))
		})
		freq := kb.LoadLocal(vFreq)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, pairI, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)
		rot0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		rot1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		kb.StoreShared(smemVal, d, kb.Select(isHi, rot1, rot0))
	})
	kb.WorkgroupBarrier()
	finalVal := kb.LoadShared(smemVal, d)

	kb.IfElse(isQ, func() {
		kb.StoreF32(qFullAddr, qIdx, finalVal)
	}, func() {
		pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(vPage, kb.C1), kvh), kb.C2), subCell)
		flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cellHead := kb.Select(isPaged, pagedCH, flatCH)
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

	smemM := kb.DeclareSharedF32(8)
	smemL := kb.DeclareSharedF32(8)
	smemAcc := kb.DeclareSharedF32(8 * 256)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	vVPage := kb.DeclareLocal(ir.TU32, kb.C0)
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
	for j := uint32(0); j < 4; j++ {
		q8[j] = kb.Extract(qv0, j)
		q8[j+4] = kb.Extract(qv1, j)
	}

	kb.ForU32(subID, width, kb.C8, func(si ir.Val) {
		slot := kb.LoadU32(selAddr, kb.IAdd(selBase, si))
		logPage := kb.Shr(slot, kb.C2)
		kb.StoreLocal(vVPage, logPage)
		kb.If(hasP2S, func() {
			kb.StoreLocal(vVPage, kb.LoadU32(p2sAddr, logPage))
		})
		vp := kb.LoadLocal(vVPage)
		isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
		kb.StoreLocal(vEffPage, kb.Select(isSys, logPage, vp))
		kb.StoreLocal(vEffK, kb.Select(isSys, sysKAddr, kCacheAddr))
		kb.StoreLocal(vEffV, kb.Select(isSys, sysVAddr, vCacheAddr))
		kb.StoreLocal(vEffKSc, kb.Select(isSys, sysKScAddr, kScAddr))
		kb.StoreLocal(vEffVSc, kb.Select(isSys, sysVScAddr, vScAddr))
		kb.If(kb.LogAnd(isSys, isSysSeg), func() {
			dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
			kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
			kb.StoreLocal(vEffK, kb.LoadU64(sysKAddr, dirBase))
			kb.StoreLocal(vEffV, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C1)))
			kb.StoreLocal(vEffKSc, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C2)))
			kb.StoreLocal(vEffVSc, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C3)))
		})
		effPage := kb.LoadLocal(vEffPage)
		effK := kb.LoadLocal(vEffK)
		effV := kb.LoadLocal(vEffV)
		effKSc := kb.LoadLocal(vEffKSc)
		effVSc := kb.LoadLocal(vEffVSc)
		pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))
		flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cellHead := kb.Select(isPaged, pagedCH, flatCH)
		cU32Base := kb.IMul(cellHead, c64)

		kSc := kb.LoadF32(effKSc, cellHead)
		vSc := kb.LoadF32(effVSc, cellHead)
		idx0 := kb.IAdd(cU32Base, lane)
		idx1 := kb.IAdd(idx0, kb.C32)
		kW0 := kb.LoadU32(effK, idx0)
		kW1 := kb.LoadU32(effK, idx1)
		vW0 := kb.LoadU32(effV, idx0)
		vW1 := kb.LoadU32(effV, idx1)

		dotPart := kb.FMul(q8[0], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C0, kb.C8)))
		dotPart = kb.FMA(q8[1], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C8, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[2], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C16, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[3], kb.S32ToF32(kb.BitFieldSExtract(kW0, c24, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[4], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C0, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[5], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C8, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[6], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C16, kb.C8)), dotPart)
		dotPart = kb.FMA(q8[7], kb.S32ToF32(kb.BitFieldSExtract(kW1, c24, kb.C8)), dotPart)
		logit := kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), cfInvSqrt256)

		curM := kb.LoadLocal(vMax)
		curL := kb.LoadLocal(vSum)
		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		kb.StoreLocal(vMax, newM)
		kb.StoreLocal(vSum, kb.FMA(curL, alpha, p))

		pv := kb.FMul(p, vSc)
		vWords := [2]ir.Val{vW0, vW1}
		shifts := [4]ir.Val{kb.C0, kb.C8, kb.C16, c24}
		for h := 0; h < 2; h++ {
			for j := 0; j < 4; j++ {
				vv := kb.S32ToF32(kb.BitFieldSExtract(vWords[h], shifts[j], kb.C8))
				kb.StoreLocal(vAcc[h*4+j], kb.FMA(pv, vv, kb.FMul(kb.LoadLocal(vAcc[h*4+j]), alpha)))
			}
		}
	})

	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreShared(smemM, subID, kb.LoadLocal(vMax))
		kb.StoreShared(smemL, subID, kb.LoadLocal(vSum))
	})
	subAccBase := kb.Shl(subID, kb.C8)
	d0Base := kb.Shl(lane, kb.C2)
	d1Base := kb.IAdd(d0Base, c128)
	for j := uint32(0); j < 4; j++ {
		kb.StoreShared(smemAcc, kb.IAdd(subAccBase, kb.IAdd(d0Base, kb.U32(j))), kb.LoadLocal(vAcc[j]))
		kb.StoreShared(smemAcc, kb.IAdd(subAccBase, kb.IAdd(d1Base, kb.U32(j))), kb.LoadLocal(vAcc[j+4]))
	}
	kb.WorkgroupBarrier()

	mMax := kb.LoadShared(smemM, kb.C0)
	for w := uint32(1); w < 8; w++ {
		mMax = kb.FMax(mMax, kb.LoadShared(smemM, kb.U32(w)))
	}
	totL := kb.CF0
	totA := kb.CF0
	for w := uint32(0); w < 8; w++ {
		cW := kb.U32(w)
		lw := kb.LoadShared(smemL, cW)
		mw := kb.LoadShared(smemM, cW)
		ww := kb.Select(kb.FGt(lw, kb.CF0), kb.Exp(kb.FSub(mw, mMax)), kb.CF0)
		totL = kb.FMA(lw, ww, totL)
		totA = kb.FMA(kb.LoadShared(smemAcc, kb.IAdd(kb.U32(w*256), lid)), ww, totA)
	}
	qBaseF32 := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	gateVal := kb.LoadF32(qAddr, kb.IAdd(kb.IAdd(qBaseF32, c256), lid))
	gated := kb.FMul(kb.FDiv(totA, totL), kb.Sigmoid(gateVal))
	kb.StoreF32(outAddr, kb.IAdd(kb.IMul(tok, c6144), kb.IAdd(kb.IMul(qh, c256), lid)), gated)
	return kb.Build()
}

// QSAAttentionSplitReducePushConst is the 32-byte kernarg block for QSAAttentionGQASplitKVReduceSpec.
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

	smemK := kb.DeclareSharedU32(12 * 64)
	smemV := kb.DeclareSharedU32(12 * 64)
	smemKSc := kb.DeclareSharedF32(12)
	smemVSc := kb.DeclareSharedF32(12)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	vVPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffKSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffVSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	var vAcc [8]ir.LocalVar
	for j := 0; j < 8; j++ {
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
	kb.If(kb.ULt(splitStart, width), func() {
		candEnd := kb.IAdd(splitStart, chunk)
		splitEnd := kb.Select(kb.ULt(candEnd, width), candEnd, width)

		qBaseV4 := kb.IAdd(kb.IMul(tok, c3072), kb.IMul(qh, c128))
		qv0 := kb.LoadVec4F32(qAddr, kb.IAdd(qBaseV4, lane))
		qv1 := kb.LoadVec4F32(qAddr, kb.IAdd(qBaseV4, kb.IAdd(lane, kb.C32)))
		var q8 [8]ir.Val
		for j := uint32(0); j < 4; j++ {
			q8[j] = kb.Extract(qv0, j)
			q8[j+4] = kb.Extract(qv1, j)
		}

		smDst0 := kb.IAdd(kb.Shl(subID, kb.C6), lane)
		smDst1 := kb.IAdd(smDst0, kb.C32)

		kb.ForU32(splitStart, splitEnd, c12, func(tileBase ir.Val) {
			ti := kb.IAdd(tileBase, subID)
			kb.If(kb.ULt(ti, splitEnd), func() {
				slot := kb.LoadU32(selAddr, kb.IAdd(selBase, ti))
				logPage := kb.Shr(slot, kb.C2)
				kb.StoreLocal(vVPage, logPage)
				kb.If(hasP2S, func() {
					kb.StoreLocal(vVPage, kb.LoadU32(p2sAddr, logPage))
				})
				vp := kb.LoadLocal(vVPage)
				isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
				kb.StoreLocal(vEffPage, kb.Select(isSys, logPage, vp))
				kb.StoreLocal(vEffK, kb.Select(isSys, sysKAddr, kCacheAddr))
				kb.StoreLocal(vEffV, kb.Select(isSys, sysVAddr, vCacheAddr))
				kb.StoreLocal(vEffKSc, kb.Select(isSys, sysKScAddr, kScAddr))
				kb.StoreLocal(vEffVSc, kb.Select(isSys, sysVScAddr, vScAddr))
				kb.If(kb.LogAnd(isSys, isSysSeg), func() {
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.StoreLocal(vEffK, kb.LoadU64(sysKAddr, dirBase))
					kb.StoreLocal(vEffV, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C1)))
					kb.StoreLocal(vEffKSc, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C2)))
					kb.StoreLocal(vEffVSc, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C3)))
				})
				effPage := kb.LoadLocal(vEffPage)
				effK := kb.LoadLocal(vEffK)
				effV := kb.LoadLocal(vEffV)
				effKSc := kb.LoadLocal(vEffKSc)
				effVSc := kb.LoadLocal(vEffVSc)

				pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))
				flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
				cellHead := kb.Select(isPaged, pagedCH, flatCH)
				cU32Base := kb.IMul(cellHead, c64)

				kSc := kb.LoadF32(effKSc, cellHead)
				vSc := kb.LoadF32(effVSc, cellHead)
				idx0 := kb.IAdd(cU32Base, lane)
				idx1 := kb.IAdd(idx0, kb.C32)
				kb.StoreShared(smemK, smDst0, kb.LoadU32(effK, idx0))
				kb.StoreShared(smemK, smDst1, kb.LoadU32(effK, idx1))
				kb.StoreShared(smemV, smDst0, kb.LoadU32(effV, idx0))
				kb.StoreShared(smemV, smDst1, kb.LoadU32(effV, idx1))
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreShared(smemKSc, subID, kSc)
					kb.StoreShared(smemVSc, subID, vSc)
				})
			})
			kb.WorkgroupBarrier()

			rem := kb.ISub(splitEnd, tileBase)
			tileCnt := kb.Select(kb.ULt(rem, c12), rem, c12)
			kb.ForU32(kb.C0, tileCnt, kb.C1, func(j ir.Val) {
				kSc := kb.LoadShared(smemKSc, j)
				vSc := kb.LoadShared(smemVSc, j)
				smIdx0 := kb.IAdd(kb.Shl(j, kb.C6), lane)
				smIdx1 := kb.IAdd(smIdx0, kb.C32)
				kW0 := kb.LoadShared(smemK, smIdx0)
				kW1 := kb.LoadShared(smemK, smIdx1)
				vW0 := kb.LoadShared(smemV, smIdx0)
				vW1 := kb.LoadShared(smemV, smIdx1)

				dotPart := kb.FMul(q8[0], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C0, kb.C8)))
				dotPart = kb.FMA(q8[1], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C8, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[2], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C16, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[3], kb.S32ToF32(kb.BitFieldSExtract(kW0, c24, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[4], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C0, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[5], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C8, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[6], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C16, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[7], kb.S32ToF32(kb.BitFieldSExtract(kW1, c24, kb.C8)), dotPart)
				logit := kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), cfInvSqrt256)

				curM := kb.LoadLocal(vMax)
				curL := kb.LoadLocal(vSum)
				newM := kb.FMax(curM, logit)
				alpha := kb.Exp(kb.FSub(curM, newM))
				p := kb.Exp(kb.FSub(logit, newM))
				kb.StoreLocal(vMax, newM)
				kb.StoreLocal(vSum, kb.FMA(curL, alpha, p))

				pv := kb.FMul(p, vSc)
				vWords := [2]ir.Val{vW0, vW1}
				shifts := [4]ir.Val{kb.C0, kb.C8, kb.C16, c24}
				for h := 0; h < 2; h++ {
					for k := 0; k < 4; k++ {
						vv := kb.S32ToF32(kb.BitFieldSExtract(vWords[h], shifts[k], kb.C8))
						kb.StoreLocal(vAcc[h*4+k], kb.FMA(pv, vv, kb.FMul(kb.LoadLocal(vAcc[h*4+k]), alpha)))
					}
				}
			})
			kb.WorkgroupBarrier()
		})

		slotBaseV4 := kb.IMul(slotIdx, c65)
		outV0 := kb.ConstructVec4F32(kb.LoadLocal(vAcc[0]), kb.LoadLocal(vAcc[1]), kb.LoadLocal(vAcc[2]), kb.LoadLocal(vAcc[3]))
		outV1 := kb.ConstructVec4F32(kb.LoadLocal(vAcc[4]), kb.LoadLocal(vAcc[5]), kb.LoadLocal(vAcc[6]), kb.LoadLocal(vAcc[7]))
		kb.StoreVec4F32(partAddr, kb.IAdd(slotBaseV4, lane), outV0)
		kb.StoreVec4F32(partAddr, kb.IAdd(slotBaseV4, kb.IAdd(lane, kb.C32)), outV1)
	})

	kb.If(kb.IEq(lane, kb.C0), func() {
		slotBaseF32 := kb.IMul(slotIdx, c260)
		kb.StoreF32(partAddr, kb.IAdd(slotBaseF32, c256), kb.LoadLocal(vMax))
		kb.StoreF32(partAddr, kb.IAdd(slotBaseF32, c257), kb.LoadLocal(vSum))
	})
	return kb.Build()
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
