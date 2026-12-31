package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SealKVAttnV5PushConst (128 bytes) for QSAPrefillAttnSealKV_V5Spec.
type SealKVAttnV5PushConst struct {
	QFullAddr         uint64 // 0
	KCacheAddr        uint64 // 8
	VCacheAddr        uint64 // 16
	KScaleAddr        uint64 // 24
	VScaleAddr        uint64 // 32
	SelAddr           uint64 // 40
	WidthsAddr        uint64 // 48
	OutAddr           uint64 // 56
	OutScaleAddr      uint64 // 64
	PageToSlotAddr    uint64 // 72
	SysOrDescAddr     uint64 // 80: sysDirBuf (default) or kvPfStageDesc (when CompactStage bit set)
	SinkKVAddr        uint64 // 88
	WinKVAddr         uint64 // 96
	MeanAddr          uint64 // 104
	CodebookAddr      uint64 // 112
	SelStrideAndFlags uint32 // 120
	SealedEnd         uint32 // 124
}

// PackSealV5StrideFlags packs selStride, padMode (0=F32, 1=F16, 2=S8), and compactStage into SelStrideAndFlags.
func PackSealV5StrideFlags(selStride, padMode uint32, compactStage bool) uint32 {
	v := (selStride & 0xFFFF) | ((padMode & 0xF) << 16)
	if compactStage {
		v |= 1 << 20
	}
	return v
}

type sealAttnV5Builder struct {
	kb    *KB
	kBits int
	vBits int

	c16  ir.Val
	c18  ir.Val
	c132 ir.Val

	smemCB   ir.SharedArray
	smemKV   ir.SharedArray
	smemPart ir.SharedArray
	smemP    ir.SharedArray
	smemSc   ir.SharedArray

	vSlot    ir.LocalVar
	vCh      ir.LocalVar
	vSysInfo ir.LocalVar
	vEffPage ir.LocalVar
	vEffBuf0 ir.LocalVar
	vEffBuf1 ir.LocalVar
	vStageK  ir.LocalVar
	vStageV  ir.LocalVar
	vP2Stage ir.LocalVar
	vSysDir  ir.LocalVar
	vQTmp    [8]ir.LocalVar
	vAcc     [2][8]ir.LocalVar

	kvh   ir.Val
	tok   ir.Val
	lid   ir.Val
	lane  ir.Val
	subID ir.Val

	qFullF32       ir.Val
	kCacheAddr     ir.Val
	vCacheAddr     ir.Val
	kScAddr        ir.Val
	vScAddr        ir.Val
	selBuf         ir.Val
	widthsBuf      ir.Val
	outAddr        ir.Val
	outScBuf       ir.Val
	p2sAddr        ir.Val
	sysOrDescAddr  ir.Val
	sinkAddr       ir.Val
	winAddr        ir.Val
	meanAddr       ir.Val
	cbF32          ir.Val
	strideFlags    ir.Val
	sealedEnd      ir.Val
	selStride      ir.Val
	isCompactStage ir.Val
	outIsF16       ir.Val
	outIsS8        ir.Val

	cU64Zero   ir.Val
	cInvalid   ir.Val
	cSegShift  ir.Val
	cSegMask   ir.Val
	hasP2S     ir.Val
	hasSys     ir.Val
	stageK     ir.Val
	stageV     ir.Val
	p2StageAdd ir.Val
	sysDirAddr ir.Val
	hasSysDir  ir.Val

	c12         ir.Val
	c15         ir.Val
	c17         ir.Val
	c32         ir.Val
	c68         ir.Val
	c72         ir.Val
	c128        ir.Val
	c256        ir.Val
	c384        ir.Val
	c511        ir.Val
	c512        ir.Val
	c1023       ir.Val
	c6144       ir.Val
	c12288      ir.Val
	cF          ir.Val
	cFF         ir.Val
	cf8         ir.Val
	cf127       ir.Val
	cfNeg127    ir.Val
	cfInv127    ir.Val
	cfTiny      ir.Val
	cfScaleLog2 ir.Val
	cfNegInf    ir.Val

	qTokBase    ir.Val
	kvhQStart   ir.Val
	isEvenLane  ir.Val
	halfLane    ir.Val
	subN        ir.Val
	subK        ir.Val
	subKU32Off  ir.Val
	mQ          [4]ir.Val
	width       ir.Val
	selBase     ir.Val
	tokJ        ir.Val
	c           ir.Val
	cHalf       ir.Val
	cInHalf     ir.Val
	isTokLeader ir.Val
	laneGrpBase ir.Val
	smDstBase   ir.Val
	isHiHalf    ir.Val
	subNRowOff  ir.Val
	rnLane      ir.Val
	rmBase      ir.Val
	subPartBase ir.Val
	j32Wave     ir.Val
}

func (b *sealAttnV5Builder) initBuilder(kBits, vBits int) {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 124}
	kb := NewKB(fmt.Sprintf("qsa_prefill_attn_sealkv_v5_k%dv%d", kBits, vBits), localX, pcTypes, pcOffs)

	b.kb = kb
	b.kBits = kBits
	b.vBits = vBits

	b.c16 = kb.C16
	b.c18 = kb.U32(18)
	b.c132 = kb.U32(132)

	b.smemCB = kb.DeclareSharedF32(1024)
	b.smemKV = kb.DeclareSharedU32(32 * 132)
	b.smemPart = kb.DeclareSharedF32(4 * 12 * 32)
	b.smemP = kb.DeclareSharedU32(16 * 18)
	b.smemSc = kb.DeclareSharedF32(64)

	b.vSlot = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vCh = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vSysInfo = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffPage = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffBuf0 = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffBuf1 = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vStageK = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vStageV = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vP2Stage = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vSysDir = kb.DeclareLocal(ir.TU64, kb.U64(0))
	for j := range 8 {
		b.vQTmp[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	for tn := range 2 {
		for e := range 8 {
			b.vAcc[tn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	b.kvh = kb.WGIdX()
	b.tok = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)

	b.initArgsAndConstants()
}

func (b *sealAttnV5Builder) initArgsAndConstants() {
	kb := b.kb
	b.qFullF32 = kb.ArgU64(0)
	b.kCacheAddr = kb.ArgU64(1)
	b.vCacheAddr = kb.ArgU64(2)
	b.kScAddr = kb.ArgU64(3)
	b.vScAddr = kb.ArgU64(4)
	b.selBuf = kb.ArgU64(5)
	b.widthsBuf = kb.ArgU64(6)
	b.outAddr = kb.ArgU64(7)
	b.outScBuf = kb.ArgU64(8)
	b.p2sAddr = kb.ArgU64(9)
	b.sysOrDescAddr = kb.ArgU64(10)
	b.sinkAddr = kb.ArgU64(11)
	b.winAddr = kb.ArgU64(12)
	b.meanAddr = kb.ArgU64(13)
	b.cbF32 = kb.ArgU64(14)
	b.strideFlags = kb.ArgU32(15)
	b.sealedEnd = kb.ArgU32(16)

	b.selStride = kb.BitAnd(b.strideFlags, kb.U32(0xFFFF))
	padMode := kb.BitAnd(kb.Shr(b.strideFlags, b.c16), kb.U32(0xF))
	b.isCompactStage = kb.INe(kb.BitAnd(b.strideFlags, kb.U32(1<<20)), kb.C0)
	b.outIsF16 = kb.IEq(padMode, kb.C1)
	b.outIsS8 = kb.IEq(padMode, kb.C2)

	b.cU64Zero = kb.U64(0)
	b.cInvalid = kb.U32(0xFFFFFFFF)
	b.cSegShift = kb.U32(KVSysSegShift)
	b.cSegMask = kb.U32(KVSysSegMask)
	b.hasP2S = kb.INeU64(b.p2sAddr, b.cU64Zero)
	b.hasSys = kb.INeU64(b.sysOrDescAddr, b.cU64Zero)

	kb.StoreLocal(b.vSysDir, b.sysOrDescAddr)
	kb.If(kb.LogAnd(b.isCompactStage, b.hasSys), func() {
		kb.StoreLocal(b.vStageK, kb.LoadU64(b.sysOrDescAddr, kb.C0))
		kb.StoreLocal(b.vStageV, kb.LoadU64(b.sysOrDescAddr, kb.C1))
		kb.StoreLocal(b.vP2Stage, kb.LoadU64(b.sysOrDescAddr, kb.C2))
		kb.StoreLocal(b.vSysDir, kb.LoadU64(b.sysOrDescAddr, kb.C3))
	})
	b.stageK = kb.LoadLocal(b.vStageK)
	b.stageV = kb.LoadLocal(b.vStageV)
	b.p2StageAdd = kb.LoadLocal(b.vP2Stage)
	b.sysDirAddr = kb.LoadLocal(b.vSysDir)
	b.hasSysDir = kb.INeU64(b.sysDirAddr, b.cU64Zero)

	b.c12 = kb.U32(12)
	b.c15 = kb.U32(15)
	b.c17 = kb.U32(17)
	b.c32 = kb.C32
	b.c68 = kb.U32(SealKVMeanU32PerH)
	b.c72 = kb.U32(72)
	b.c128 = kb.U32(128)
	b.c256 = kb.U32(256)
	b.c384 = kb.U32(384)
	b.c511 = kb.U32(511)
	b.c512 = kb.U32(512)
	b.c1023 = kb.U32(1023)
	b.c6144 = kb.U32(24 * 256)
	b.c12288 = kb.U32(24 * 512)
	b.cF = kb.U32(0xF)
	b.cFF = kb.U32(0xFF)
	b.cf8 = kb.F32(8.0)
	b.cf127 = kb.F32(127.0)
	b.cfNeg127 = kb.F32(-127.0)
	b.cfInv127 = kb.F32(1.0 / 127.0)
	b.cfTiny = kb.F32(1e-30)
	b.cfScaleLog2 = kb.F32(float32(math.Log2E / math.Sqrt(256.0)))
	b.cfNegInf = kb.F32(-3.4028234e38)
}

func (b *sealAttnV5Builder) initLDSAndLoadQ() {
	kb := b.kb
	for i := range uint32(4) {
		idx := kb.IAdd(b.lid, kb.U32(i*256))
		kb.StoreShared(b.smemCB, idx, kb.LoadF32(b.cbF32, idx))
	}
	kb.If(kb.ULt(b.lid, b.c16), func() {
		kb.StoreShared(b.smemSc, b.lid, b.cfNegInf)
		kb.StoreShared(b.smemSc, kb.IAdd(b.c16, b.lid), kb.CF0)
		kb.StoreShared(b.smemSc, kb.IAdd(b.c32, b.lid), kb.CF0)
	})
	kb.If(kb.ULt(b.lid, b.c72), func() {
		kb.StoreShared(b.smemP, kb.IAdd(kb.U32(12*18), b.lid), kb.C0)
	})
	qPadRow0 := kb.IAdd(b.c12, kb.Shr(b.lid, kb.C7))
	qPadCol := kb.BitAnd(b.lid, kb.U32(127))
	kb.StoreShared(b.smemKV, kb.IAdd(kb.IMul(qPadRow0, b.c132), qPadCol), kb.C0)
	kb.StoreShared(b.smemKV, kb.IAdd(kb.IMul(kb.IAdd(qPadRow0, kb.C2), b.c132), qPadCol), kb.C0)

	qPreRot := kb.INe(kb.BitAnd(b.strideFlags, kb.U32(1<<21)), kb.C0)
	b.qTokBase = kb.IMul(b.tok, b.c12288)
	b.kvhQStart = kb.IMul(b.kvh, b.c12)
	b.isEvenLane = kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	b.halfLane = kb.Shr(b.lane, kb.C1)
	kb.If(kb.ULt(b.subID, kb.C6), func() {
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(b.subID, kb.C1), hi)
			qh := kb.IAdd(b.kvhQStart, hLocal)
			qHeadBase := kb.IAdd(b.qTokBase, kb.IMul(qh, b.c512))
			var qv [8]ir.Val
			for j := range uint32(8) {
				qv[j] = kb.LoadF32(b.qFullF32, kb.IAdd(qHeadBase, kb.IAdd(b.lane, kb.U32(j*32))))
				kb.StoreLocal(b.vQTmp[j], qv[j])
			}
			kb.If(kb.LogNot(qPreRot), func() {
				qRot := emitSealRHT256Fwd(kb, b.lane, qv)
				for j := range uint32(8) {
					kb.StoreLocal(b.vQTmp[j], qRot[j])
				}
			})
			rowBase := kb.IMul(hLocal, b.c132)
			for j := range uint32(8) {
				val := kb.LoadLocal(b.vQTmp[j])
				partner := kb.SubgroupShuffleXor(val, kb.C1)
				kb.If(b.isEvenLane, func() {
					kb.StoreShared(b.smemKV, kb.IAdd(rowBase, kb.IAdd(kb.U32(j*16), b.halfLane)), kb.PackHalf2x16(val, partner))
				})
			}
		})
	})
	kb.WorkgroupBarrier()

	b.subN = kb.Shr(b.subID, kb.C2)
	b.subK = kb.BitAnd(b.subID, kb.C3)
	b.subKU32Off = kb.Shl(b.subK, kb.C5)
	for ks := range uint32(4) {
		b.mQ[ks] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemKV, kb.IAdd(b.subKU32Off, kb.U32(ks*8)), b.c132, ir.WMMARowMajor)
	}
	kb.WorkgroupBarrier()

	b.width = kb.LoadU32(b.widthsBuf, b.tok)
	b.selBase = kb.IMul(b.tok, b.selStride)
	b.tokJ = kb.Shr(b.lid, kb.C3)
	b.c = kb.BitAnd(b.lid, kb.C7)
	b.cHalf = kb.Shr(b.c, kb.C2)
	b.cInHalf = kb.BitAnd(b.c, kb.C3)
	b.isTokLeader = kb.IEq(b.c, kb.C0)
	b.laneGrpBase = kb.BitAnd(b.lane, kb.U32(0xFFFFFFF8))
	b.smDstBase = kb.IAdd(kb.IMul(b.tokJ, b.c132), kb.Shl(b.c, kb.C4))
	b.isHiHalf = kb.INe(b.cHalf, kb.C0)
}

func (b *sealAttnV5Builder) resolveTokLeader(siSafe ir.Val) (ir.Val, ir.Val, ir.Val) {
	kb := b.kb
	kb.If(b.isTokLeader, func() {
		sl := kb.LoadU32NT(b.selBuf, kb.IAdd(b.selBase, siSafe))
		kb.StoreLocal(b.vSlot, sl)
		logPage := kb.Shr(sl, kb.C2)
		kb.StoreLocal(b.vEffPage, logPage)
		kb.StoreLocal(b.vSysInfo, kb.C0)
		kb.If(b.isCompactStage, func() {
			stSlot := kb.LoadU32(b.p2StageAdd, logPage)
			kb.If(kb.INe(stSlot, b.cInvalid), func() {
				kb.StoreLocal(b.vEffPage, stSlot)
				kb.StoreLocal(b.vSysInfo, kb.C1)
			})
		})
		siNow := kb.LoadLocal(b.vSysInfo)
		kb.If(kb.LogAnd(kb.IEq(siNow, kb.C0), kb.LogAnd(b.hasP2S, kb.LogAnd(kb.UGe(sl, b.c128), kb.ULt(sl, b.sealedEnd)))), func() {
			vp := kb.LoadU32(b.p2sAddr, logPage)
			isSys := kb.LogAnd(b.hasSysDir, kb.IEq(vp, b.cInvalid))
			kb.IfElse(isSys, func() {
				kb.StoreLocal(b.vEffPage, kb.BitAnd(logPage, b.cSegMask))
				kb.StoreLocal(b.vSysInfo, kb.BitOr(kb.Shl(kb.Shr(logPage, b.cSegShift), kb.C2), kb.C2))
			}, func() {
				kb.StoreLocal(b.vEffPage, vp)
			})
		})
		ep := kb.LoadLocal(b.vEffPage)
		ch := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(ep, kb.C1), b.kvh), kb.C2), kb.BitAnd(sl, kb.C3))
		kb.StoreLocal(b.vCh, ch)
	})
	return kb.SubgroupShuffle(kb.LoadLocal(b.vSlot), b.laneGrpBase),
		kb.SubgroupShuffle(kb.LoadLocal(b.vCh), b.laneGrpBase),
		kb.SubgroupShuffle(kb.LoadLocal(b.vSysInfo), b.laneGrpBase)
}

func (b *sealAttnV5Builder) decodeOne4(wCur, wNxt, mw, sc, muSc ir.Val, k uint32) ir.Val {
	kb := b.kb
	bitOff := k * 4
	var win ir.Val
	switch {
	case bitOff == 0:
		win = kb.BitAnd(wCur, b.c1023)
	case bitOff <= 22:
		win = kb.BitAnd(kb.Shr(wCur, kb.U32(bitOff)), b.c1023)
	default:
		lo := kb.Shr(wCur, kb.U32(bitOff))
		hi := kb.Shl(wNxt, kb.U32(32-bitOff))
		win = kb.BitAnd(kb.BitOr(lo, hi), b.c1023)
	}
	cbVal := kb.LoadShared(b.smemCB, win)
	var muNib ir.Val
	if bitOff == 0 {
		muNib = kb.BitAnd(mw, b.cF)
	} else {
		muNib = kb.BitAnd(kb.Shr(mw, kb.U32(bitOff)), b.cF)
	}
	muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), b.cf8), muSc)
	return kb.FMA(cbVal, sc, muVal)
}

type sealDecode2Args struct {
	wCur, wNxt, mw, sc, muSc ir.Val
}

func (b *sealAttnV5Builder) decodeOne2(a sealDecode2Args, halfW, kInByte uint32) ir.Val {
	kb := b.kb
	k := halfW*8 + kInByte
	bitOff := k * 2
	var win ir.Val
	switch {
	case bitOff == 0:
		win = kb.BitAnd(a.wCur, b.c1023)
	case bitOff <= 22:
		win = kb.BitAnd(kb.Shr(a.wCur, kb.U32(bitOff)), b.c1023)
	default:
		lo := kb.Shr(a.wCur, kb.U32(bitOff))
		hi := kb.Shl(a.wNxt, kb.U32(32-bitOff))
		win = kb.BitAnd(kb.BitOr(lo, hi), b.c1023)
	}
	cbVal := kb.LoadShared(b.smemCB, win)
	muBitOff := kInByte * 4
	var muNib ir.Val
	if muBitOff == 0 {
		muNib = kb.BitAnd(a.mw, b.cF)
	} else {
		muNib = kb.BitAnd(kb.Shr(a.mw, kb.U32(muBitOff)), b.cF)
	}
	muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), b.cf8), a.muSc)
	return kb.FMA(cbVal, a.sc, muVal)
}

func (b *sealAttnV5Builder) emitDecodeSealed4Bit(aCode, halfBase ir.Val, muW [4]ir.Val, sc, muSc ir.Val) {
	kb := b.kb
	wBaseV4 := kb.IAdd(kb.Shr(halfBase, kb.C2), b.cInHalf)
	cw4 := kb.LoadVec4U32(aCode, wBaseV4)
	var cw [5]ir.Val
	for wi := range uint32(4) {
		cw[wi] = kb.Extract(cw4, wi)
	}
	w4Idx := kb.BitAnd(kb.IAdd(kb.Shl(b.cInHalf, kb.C2), kb.C4), b.c15)
	cw[4] = kb.LoadU32(aCode, kb.IAdd(halfBase, w4Idx))
	for wi := range uint32(4) {
		wCur := cw[wi]
		wNxt := cw[wi+1]
		mw := muW[wi]
		for pair := range uint32(4) {
			vEven := b.decodeOne4(wCur, wNxt, mw, sc, muSc, pair*2)
			vOdd := b.decodeOne4(wCur, wNxt, mw, sc, muSc, pair*2+1)
			kb.StoreShared(b.smemKV, kb.IAdd(b.smDstBase, kb.U32(wi*4+pair)), kb.PackHalf2x16(vEven, vOdd))
		}
	}
}

func (b *sealAttnV5Builder) emitDecodeSealed2Bit(aCode, halfBase ir.Val, muW [4]ir.Val, sc, muSc ir.Val) {
	kb := b.kb
	w0Idx := kb.Shl(b.cInHalf, kb.C1)
	w1Idx := kb.IAdd(w0Idx, kb.C1)
	w2Idx := kb.BitAnd(kb.IAdd(w0Idx, kb.C2), kb.C7)
	var cw [3]ir.Val
	cw[0] = kb.LoadU32(aCode, kb.IAdd(halfBase, w0Idx))
	cw[1] = kb.LoadU32(aCode, kb.IAdd(halfBase, w1Idx))
	cw[2] = kb.LoadU32(aCode, kb.IAdd(halfBase, w2Idx))
	for wi := range uint32(2) {
		wCur := cw[wi]
		wNxt := cw[wi+1]
		for halfW := range uint32(2) {
			mw := muW[wi*2+halfW]
			for pair := range uint32(4) {
				da := sealDecode2Args{wCur, wNxt, mw, sc, muSc}
				vEven := b.decodeOne2(da, halfW, pair*2)
				vOdd := b.decodeOne2(da, halfW, pair*2+1)
				kb.StoreShared(b.smemKV, kb.IAdd(b.smDstBase, kb.U32(wi*8+halfW*4+pair)), kb.PackHalf2x16(vEven, vOdd))
			}
		}
	}
}

func (b *sealAttnV5Builder) emitDecodeSideFast(isStageHit, isSink, slot, cellHead ir.Val, side int) {
	kb := b.kb
	cSide := kb.U32(uint32(side))
	stAddr := b.stageK
	if side == 1 {
		stAddr = b.stageV
	}
	uSlot := kb.Select(isSink, slot, kb.BitAnd(slot, b.c511))
	unsealedVecBase := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(uSlot, kb.C1), b.kvh), kb.C1), cSide), kb.C5), kb.Shl(b.c, kb.C2))
	stageVecBase := kb.IAdd(kb.Shl(cellHead, kb.C5), kb.Shl(b.c, kb.C2))
	srcAddr := kb.Select(isStageHit, stAddr, kb.Select(isSink, b.sinkAddr, b.winAddr))
	vecBase := kb.Select(isStageHit, stageVecBase, unsealedVecBase)
	for vi := range uint32(4) {
		v4 := kb.LoadVec4U32(srcAddr, kb.IAdd(vecBase, kb.U32(vi)))
		for wi := range uint32(4) {
			kb.StoreShared(b.smemKV, kb.IAdd(b.smDstBase, kb.U32(vi*4+wi)), kb.Extract(v4, wi))
		}
	}
}

func (b *sealAttnV5Builder) emitDecodeSideSealed(slot, cellHead, sysInfo ir.Val, side, bits int) {
	kb := b.kb
	baseCode := b.kCacheAddr
	baseSc := b.kScAddr
	dirCodeOff := kb.C0
	dirScOff := kb.C2
	if side == 1 {
		baseCode = b.vCacheAddr
		baseSc = b.vScAddr
		dirCodeOff = kb.C1
		dirScOff = kb.C3
	}
	useSeg := kb.IEq(kb.BitAnd(sysInfo, kb.C3), kb.C2)
	kb.StoreLocal(b.vEffBuf0, baseCode)
	kb.StoreLocal(b.vEffBuf1, baseSc)
	kb.If(useSeg, func() {
		dirBase := kb.Shl(kb.Shr(sysInfo, kb.C2), kb.C2)
		kb.StoreLocal(b.vEffBuf0, kb.LoadU64(b.sysDirAddr, kb.IAdd(dirBase, dirCodeOff)))
		kb.StoreLocal(b.vEffBuf1, kb.LoadU64(b.sysDirAddr, kb.IAdd(dirBase, dirScOff)))
	})
	aCode := kb.LoadLocal(b.vEffBuf0)
	aSc := kb.LoadLocal(b.vEffBuf1)

	scPack := kb.LoadU32(aSc, cellHead)
	sc := kb.Select(b.isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))

	blk := kb.Shr(slot, kb.C4)
	recIdx := kb.IAdd(kb.Shl(blk, kb.C1), b.kvh)
	recBase := kb.IMul(recIdx, b.c68)
	muSc := kb.LoadF32(b.meanAddr, kb.IAdd(recBase, kb.U32(uint32(64+side))))
	muV4 := kb.LoadVec4U32(b.meanAddr, kb.IAdd(kb.IAdd(kb.IMul(recIdx, b.c17), kb.U32(uint32(side*8))), b.c))
	var muW [4]ir.Val
	for wi := range uint32(4) {
		muW[wi] = kb.Extract(muV4, wi)
	}

	nWordsHalf := uint32(4 * bits)
	halfBase := kb.IAdd(kb.IMul(cellHead, kb.U32(nWordsHalf*2)), kb.IMul(b.cHalf, kb.U32(nWordsHalf)))
	if bits == 4 {
		b.emitDecodeSealed4Bit(aCode, halfBase, muW, sc, muSc)
	} else {
		b.emitDecodeSealed2Bit(aCode, halfBase, muW, sc, muSc)
	}
}

func (b *sealAttnV5Builder) emitDecodeSideToLDS(jValid, slot, cellHead, sysInfo ir.Val, side, bits int) {
	kb := b.kb
	kb.IfElse(jValid, func() {
		isStageHit := kb.IEq(sysInfo, kb.C1)
		isSink := kb.ULt(slot, b.c128)
		isWin := kb.UGe(slot, b.sealedEnd)
		isFastFP16 := kb.LogOr(isStageHit, kb.LogOr(isSink, isWin))
		kb.IfElse(isFastFP16, func() {
			b.emitDecodeSideFast(isStageHit, isSink, slot, cellHead, side)
		}, func() {
			b.emitDecodeSideSealed(slot, cellHead, sysInfo, side, bits)
		})
	}, func() {
		kb.ForU32(kb.C0, b.c16, kb.C1, func(wi ir.Val) {
			kb.StoreShared(b.smemKV, kb.IAdd(b.smDstBase, wi), kb.C0)
		})
	})
}

func (b *sealAttnV5Builder) emitOnlineSoftmax(b0 ir.Val) {
	kb := b.kb
	kb.If(kb.ULt(b.subID, kb.C6), func() {
		okJ := kb.ULt(kb.IAdd(b0, b.lane), b.width)
		for hi := range uint32(2) {
			h := kb.IAdd(kb.Shl(b.subID, kb.C1), kb.U32(hi))
			hOff := kb.IAdd(kb.Shl(h, kb.C5), b.lane)
			s0 := kb.LoadShared(b.smemPart, hOff)
			s1 := kb.LoadShared(b.smemPart, kb.IAdd(hOff, b.c384))
			s2 := kb.LoadShared(b.smemPart, kb.IAdd(hOff, kb.U32(768)))
			s3 := kb.LoadShared(b.smemPart, kb.IAdd(hOff, kb.U32(1152)))
			dot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
			lv := kb.Select(okJ, kb.FMul(dot, b.cfScaleLog2), b.cfNegInf)

			oldM := kb.LoadShared(b.smemSc, h)
			oldL := kb.LoadShared(b.smemSc, kb.IAdd(b.c16, h))
			newM := kb.FMax(oldM, kb.SubgroupFMax(lv))
			alpha := kb.Exp2(kb.FSub(oldM, newM))
			p := kb.Select(okJ, kb.Exp2(kb.FSub(lv, newM)), kb.CF0)
			newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(p))

			kb.If(kb.IEq(b.lane, kb.C0), func() {
				kb.StoreShared(b.smemSc, h, newM)
				kb.StoreShared(b.smemSc, kb.IAdd(b.c16, h), newL)
				kb.StoreShared(b.smemSc, kb.IAdd(b.c32, h), alpha)
			})
			partnerP := kb.SubgroupShuffleXor(p, kb.C1)
			kb.If(b.isEvenLane, func() {
				kb.StoreShared(b.smemP, kb.IAdd(kb.IMul(h, b.c18), b.halfLane), kb.PackHalf2x16(p, partnerP))
			})
		}
	})
}

func (b *sealAttnV5Builder) emitTileLoop() {
	kb := b.kb
	b.subNRowOff = kb.IMul(kb.Shl(b.subN, kb.C4), b.c132)
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	b.subPartBase = kb.IMul(b.subK, b.c384)
	b.j32Wave = kb.IAdd(kb.Shl(b.subN, kb.C4), b.rnLane)

	kb.ForU32(kb.C0, b.width, b.c32, func(b0 ir.Val) {
		si := kb.IAdd(b0, b.tokJ)
		jValid := kb.ULt(si, b.width)
		siSafe := kb.Select(jValid, si, kb.C0)
		slot, ch, sysInfo := b.resolveTokLeader(siSafe)

		b.emitDecodeSideToLDS(jValid, slot, ch, sysInfo, 0, b.kBits)
		kb.WorkgroupBarrier()

		accQK := kb.WMMAZero(ir.TMatC_F32)
		for ks := range uint32(4) {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemKV, kb.IAdd(b.subNRowOff, kb.IAdd(b.subKU32Off, kb.U32(ks*8))), b.c132, ir.WMMAColMajor)
			accQK = kb.WMMAMulAdd(b.mQ[ks], mB, accQK)
		}
		for e := range uint32(8) {
			h := kb.IAdd(b.rmBase, kb.U32(e))
			kb.If(kb.ULt(h, b.c12), func() {
				kb.StoreShared(b.smemPart, kb.IAdd(b.subPartBase, kb.IAdd(kb.Shl(h, kb.C5), b.j32Wave)), kb.WMMAExtract(accQK, e))
			})
		}
		kb.WorkgroupBarrier()

		b.emitDecodeSideToLDS(jValid, slot, ch, sysInfo, 1, b.vBits)
		b.emitOnlineSoftmax(b0)
		kb.WorkgroupBarrier()

		var accPV [2]ir.Val
		accPV[0] = kb.WMMAZero(ir.TMatC_F32)
		accPV[1] = kb.WMMAZero(ir.TMatC_F32)
		subDU32 := kb.Shl(b.subID, kb.C4)
		for ks := range uint32(2) {
			mP := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, b.smemP, kb.U32(ks*8), b.c18, ir.WMMARowMajor)
			vRowOff := kb.IMul(kb.U32(ks*16), b.c132)
			for tn := range uint32(2) {
				mV := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, b.smemKV, kb.IAdd(vRowOff, kb.IAdd(subDU32, kb.U32(tn*8))), b.c132, ir.WMMARowMajor)
				accPV[tn] = kb.WMMAMulAdd(mP, mV, accPV[tn])
			}
		}
		for e := range uint32(8) {
			h := kb.IAdd(b.rmBase, kb.U32(e))
			al := kb.LoadShared(b.smemSc, kb.IAdd(b.c32, h))
			for tn := range uint32(2) {
				prev := kb.LoadLocal(b.vAcc[tn][e])
				kb.StoreLocal(b.vAcc[tn][e], kb.FMA(prev, al, kb.WMMAExtract(accPV[tn], e)))
			}
		}
		kb.WorkgroupBarrier()
	})
}

func (b *sealAttnV5Builder) emitEpilogueStore(ep sealEpilogueCtx, qh ir.Val, outV [8]ir.Val, maxPart ir.Val) {
	kb := b.kb
	outHeadBase := kb.IAdd(ep.outTokBase, kb.Shl(qh, kb.C8))
	kb.IfElse(b.outIsS8, func() {
		maxAbs := kb.SubgroupFMax(maxPart)
		scOut := kb.FMul(maxAbs, b.cfInv127)
		invSc := kb.Select(kb.FGt(maxAbs, b.cfTiny), kb.FDiv(b.cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(b.lane, kb.C0), func() {
			kb.StoreF32(b.outScBuf, kb.IAdd(ep.outScTokBase, qh), scOut)
		})
		outHeadU32 := kb.Shr(outHeadBase, kb.C2)
		for j := range uint32(8) {
			s := kb.F32ToClampedS8(kb.FMul(outV[j], invSc), b.cfNeg127, b.cf127)
			b0 := kb.BitAnd(kb.BitcastU32(s), b.cFF)
			b1 := kb.SubgroupShuffleXor(b0, kb.C1)
			b2 := kb.SubgroupShuffleXor(b0, kb.C2)
			b3 := kb.SubgroupShuffleXor(b0, kb.C3)
			pk := kb.BitOr(kb.BitOr(b0, kb.Shl(b1, kb.C8)), kb.BitOr(kb.Shl(b2, b.c16), kb.Shl(b3, kb.U32(24))))
			kb.If(ep.isS8Leader, func() {
				kb.StoreU32(b.outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*8), ep.s8WordInGrp)), pk)
			})
		}
	}, func() {
		kb.IfElse(b.outIsF16, func() {
			outHeadU32 := kb.Shr(outHeadBase, kb.C1)
			for j := range uint32(8) {
				partner := kb.SubgroupShuffleXor(outV[j], kb.C1)
				kb.If(b.isEvenLane, func() {
					kb.StoreU32(b.outAddr, kb.IAdd(outHeadU32, kb.IAdd(kb.U32(j*16), b.halfLane)), kb.PackHalf2x16(outV[j], partner))
				})
			}
		}, func() {
			for j := range uint32(8) {
				d := kb.IAdd(b.lane, kb.U32(j*32))
				kb.StoreF32(b.outAddr, kb.IAdd(outHeadBase, d), outV[j])
			}
		})
	})
}

func (b *sealAttnV5Builder) emitEpilogue() {
	kb := b.kb
	for e := range uint32(8) {
		h := kb.IAdd(b.rmBase, kb.U32(e))
		kb.If(kb.ULt(h, b.c12), func() {
			totL := kb.LoadShared(b.smemSc, kb.IAdd(b.c16, h))
			invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
			hBase := kb.Shl(h, kb.C8)
			for tn := range uint32(2) {
				a := kb.LoadLocal(b.vAcc[tn][e])
				d := kb.IAdd(kb.IAdd(kb.Shl(b.subID, kb.C5), kb.U32(tn*16)), b.rnLane)
				kb.StoreShared(b.smemKV, kb.IAdd(hBase, d), kb.F32ToU32Bits(kb.FMul(a, invL)))
			}
		})
	}
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(b.subID, kb.C6), func() {
		outTokBase := kb.IMul(b.tok, b.c6144)
		outScTokBase := kb.IMul(b.tok, kb.U32(24))
		isS8Leader := kb.IEq(kb.BitAnd(b.lane, kb.C3), kb.C0)
		s8WordInGrp := kb.Shr(b.lane, kb.C2)
		kb.ForU32(kb.C0, kb.C2, kb.C1, func(hi ir.Val) {
			hLocal := kb.IAdd(kb.Shl(b.subID, kb.C1), hi)
			qh := kb.IAdd(b.kvhQStart, hLocal)
			hBase := kb.Shl(hLocal, kb.C8)
			var merged [8]ir.Val
			for j := range uint32(8) {
				d := kb.IAdd(b.lane, kb.U32(j*32))
				merged[j] = kb.U32BitsToF32(kb.LoadShared(b.smemKV, kb.IAdd(hBase, d)))
			}
			unrot := emitSealRHT256Inv(kb, b.lane, merged)

			gateBase := kb.IAdd(kb.IAdd(b.qTokBase, kb.IMul(qh, b.c512)), b.c256)
			var outV [8]ir.Val
			maxPart := kb.CF0
			for j := range uint32(8) {
				d := kb.IAdd(b.lane, kb.U32(j*32))
				gVal := kb.LoadF32(b.qFullF32, kb.IAdd(gateBase, d))
				ov := kb.FMul(unrot[j], kb.Sigmoid(gVal))
				outV[j] = ov
				maxPart = kb.FMax(maxPart, kb.FAbs(ov))
			}
			b.emitEpilogueStore(sealEpilogueCtx{outTokBase, outScTokBase, isS8Leader, s8WordInGrp}, qh, outV, maxPart)
		})
	})
}

// QSAPrefillAttnSealKV_V5Spec is a 12:1 GQA-grouped FP16-WMMA Prefill Attention kernel
// for 3-region SealKV caches (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS).
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s).
func QSAPrefillAttnSealKV_V5Spec(kBits, vBits int) rdna4.KernelSpec {
	var b sealAttnV5Builder
	b.initBuilder(kBits, vBits)
	b.initLDSAndLoadQ()
	b.emitTileLoop()
	b.emitEpilogue()
	return b.kb.Build()
}
