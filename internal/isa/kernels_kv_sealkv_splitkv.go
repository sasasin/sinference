package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SealKVSplitS1PushConst (128 bytes) for QSAAttentionSealKVGQASplitKVStage1Spec.
type SealKVSplitS1PushConst struct {
	QFullAddr         uint64 // 0
	KCacheAddr        uint64 // 8
	VCacheAddr        uint64 // 16
	KScaleAddr        uint64 // 24
	VScaleAddr        uint64 // 32
	SelAddr           uint64 // 40
	WidthsAddr        uint64 // 48
	PartAddr          uint64 // 56: [T, 24, NumSplits, 260] F32
	PageToSlotAddr    uint64 // 64
	SysDirAddr        uint64 // 72
	SinkKVAddr        uint64 // 80
	WinKVAddr         uint64 // 88
	MeanAddr          uint64 // 96
	CodebookAddr      uint64 // 104
	SealedEndPtr      uint64 // 112: optional ReBAR [1] u32 live sealedEnd (0 = use SealedEnd)
	SelStrideAndSplit uint32 // 120: bits 0..15 = SelStride, bits 16..23 = NumSplits
	SealedEnd         uint32 // 124: fallback sealedEnd when SealedEndPtr == 0
}

// PackSealSplitStrideNum packs selStride and numSplits (1..32) into SelStrideAndSplit.
func PackSealSplitStrideNum(selStride, numSplits uint32) uint32 {
	return (selStride & 0xFFFF) | ((numSplits & 0xFF) << 16)
}

// QSAAttentionSealKVGQASplitKVStage1Spec returns the hand-scheduled raw RDNA4 ISA kernel.
func QSAAttentionSealKVGQASplitKVStage1Spec(kBits, vBits int) rdna4.KernelSpec {
	return BuildQSAAttentionSealKVGQASplitKVStage1RawSpec(kBits, vBits)
}

type sealSplitS1Builder struct {
	kb    *KB
	kBits int
	vBits int

	smemCB ir.SharedArray
	smemK  ir.SharedArray
	smemV  ir.SharedArray

	vMax       ir.LocalVar
	vSum       ir.LocalVar
	vSealedEnd ir.LocalVar
	vEffPage   ir.LocalVar
	vEffK      ir.LocalVar
	vEffV      ir.LocalVar
	vEffKSc    ir.LocalVar
	vEffVSc    ir.LocalVar
	vAcc       [8]ir.LocalVar

	kvh, tok, split, lid, lane, subID, qh ir.Val

	c12, c15, c24, c64, c65, c68  ir.Val
	c128, c256, c257, c260, c384  ir.Val
	c511, c1023, c1024, cF, cNot3 ir.Val
	cInvalid, cSegShift, cSegMask ir.Val
	cU64Zero, cf8, cfInvSqrt256   ir.Val

	qFullAddr, kCacheAddr, vCacheAddr ir.Val
	kScAddr, vScAddr, selBuf          ir.Val
	widthsBuf, partAddr, p2sAddr      ir.Val
	sysDirAddr, sinkV4, winV4         ir.Val
	meanAddr, cbF32, sealedEndPtr     ir.Val
	selStride, numSplits, sealedEndPC ir.Val
	sealedEnd, width, selBase         ir.Val
	splitStart, slotIdx               ir.Val
	half, isHiHalf, lInHalf           ir.Val
	smDstBase, hasP2S, hasSys         ir.Val
}

func (b *sealSplitS1Builder) init(kBits, vBits int) {
	const localX = 384
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 124}
	kb := NewKB(fmt.Sprintf("qsa_attn_sealkv_splitkv_s1_k%dv%d", kBits, vBits), localX, pcTypes, pcOffs)

	b.kb = kb
	b.kBits = kBits
	b.vBits = vBits

	b.smemCB = kb.DeclareSharedF32(1024)
	b.smemK = kb.DeclareSharedU32(12 * 128)
	b.smemV = kb.DeclareSharedU32(12 * 128)

	cNegHuge := kb.F32(-1e30)
	b.vMax = kb.DeclareLocal(ir.TF32, cNegHuge)
	b.vSum = kb.DeclareLocal(ir.TF32, kb.CF0)
	b.vSealedEnd = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffPage = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffK = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffV = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffKSc = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffVSc = kb.DeclareLocal(ir.TU64, kb.U64(0))
	for j := range 8 {
		b.vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	b.kvh = kb.WGIdX()
	b.tok = kb.WGIdY()
	b.split = kb.WGIdZ()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)

	b.c12 = kb.U32(12)
	b.c15 = kb.U32(15)
	b.c24 = kb.U32(24)
	b.c64 = kb.U32(64)
	b.c65 = kb.U32(65)
	b.c68 = kb.U32(SealKVMeanU32PerH)
	b.c128 = kb.U32(128)
	b.c256 = kb.U32(256)
	b.c257 = kb.U32(257)
	b.c260 = kb.U32(QSAAttentionSplitPartStrideF32)
	b.c384 = kb.U32(384)
	b.c511 = kb.U32(511)
	b.c1023 = kb.U32(1023)
	b.c1024 = kb.U32(1024)
	b.cF = kb.U32(0xF)
	b.cNot3 = kb.U32(^uint32(3))
	b.cInvalid = kb.U32(0xFFFFFFFF)
	b.cSegShift = kb.U32(KVSysSegShift)
	b.cSegMask = kb.U32(KVSysSegMask)
	b.cU64Zero = kb.U64(0)
	b.cf8 = kb.F32(8.0)
	b.cfInvSqrt256 = kb.F32(1.0 / 16.0)

	b.qh = kb.IAdd(kb.IMul(b.kvh, b.c12), b.subID)

	b.qFullAddr = kb.ArgU64(0)
	b.kCacheAddr = kb.ArgU64(1)
	b.vCacheAddr = kb.ArgU64(2)
	b.kScAddr = kb.ArgU64(3)
	b.vScAddr = kb.ArgU64(4)
	b.selBuf = kb.ArgU64(5)
	b.widthsBuf = kb.ArgU64(6)
	b.partAddr = kb.ArgU64(7)
	b.p2sAddr = kb.ArgU64(8)
	b.sysDirAddr = kb.ArgU64(9)
	b.sinkV4 = kb.ArgU64(10)
	b.winV4 = kb.ArgU64(11)
	b.meanAddr = kb.ArgU64(12)
	b.cbF32 = kb.ArgU64(13)
	b.sealedEndPtr = kb.ArgU64(14)
	strideAndSplit := kb.ArgU32(15)
	b.sealedEndPC = kb.ArgU32(16)

	b.selStride = kb.BitAnd(strideAndSplit, kb.U32(0xFFFF))
	b.numSplits = kb.BitAnd(kb.Shr(strideAndSplit, kb.C16), kb.U32(0xFF))
}

func (b *sealSplitS1Builder) decode4BitVal(wCur, wNxt, mw, sc, muSc ir.Val, k uint32) ir.Val {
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
	return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), b.cf8), muSc))
}

func (b *sealSplitS1Builder) decode2BitVal(cur32, mw, sc, muSc ir.Val, k uint32) ir.Val {
	kb := b.kb
	bitOff := k * 2
	var win ir.Val
	if bitOff == 0 {
		win = kb.BitAnd(cur32, b.c1023)
	} else {
		win = kb.BitAnd(kb.Shr(cur32, kb.U32(bitOff)), b.c1023)
	}
	cbVal := kb.LoadShared(b.smemCB, win)
	muBitOff := k * 4
	var muNib ir.Val
	if muBitOff == 0 {
		muNib = kb.BitAnd(mw, b.cF)
	} else {
		muNib = kb.BitAnd(kb.Shr(mw, kb.U32(muBitOff)), b.cF)
	}
	return kb.FMA(cbVal, sc, kb.FMul(kb.FSub(kb.U32ToF32(muNib), b.cf8), muSc))
}

func (b *sealSplitS1Builder) decodeSideToLDS(codeAddr, scAddr, cellHead, recBase ir.Val, bits int, isV bool) {
	kb := b.kb
	muWordOff := uint32(0)
	muScOff := b.c64
	dstArr := b.smemK
	if isV {
		muWordOff = 32
		muScOff = b.c65
		dstArr = b.smemV
	}
	scPack := kb.LoadU32(scAddr, cellHead)
	sc := kb.Select(b.isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))
	muSc := kb.LoadF32(b.meanAddr, kb.IAdd(recBase, muScOff))
	mw := kb.LoadU32(b.meanAddr, kb.IAdd(recBase, kb.IAdd(kb.U32(muWordOff), b.lane)))

	nWords := uint32(4 * bits)
	hBase := kb.IAdd(kb.IMul(cellHead, kb.U32(nWords*2)), kb.IMul(b.half, kb.U32(nWords)))
	if bits == 4 {
		wCur := kb.LoadU32(codeAddr, kb.IAdd(hBase, b.lInHalf))
		wNxt := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(b.lInHalf, kb.C1), b.c15)))
		for pair := range uint32(4) {
			lo := b.decode4BitVal(wCur, wNxt, mw, sc, muSc, pair*2)
			hi := b.decode4BitVal(wCur, wNxt, mw, sc, muSc, pair*2+1)
			kb.StoreShared(dstArr, kb.IAdd(b.smDstBase, kb.U32(pair)), kb.PackHalf2x16(lo, hi))
		}
		return
	}
	wIdx := kb.Shr(b.lInHalf, kb.C1)
	isHi16 := kb.INe(kb.BitAnd(b.lInHalf, kb.C1), kb.C0)
	w0 := kb.LoadU32(codeAddr, kb.IAdd(hBase, wIdx))
	w1 := kb.LoadU32(codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
	cur32 := kb.Select(isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
	for pair := range uint32(4) {
		lo := b.decode2BitVal(cur32, mw, sc, muSc, pair*2)
		hi := b.decode2BitVal(cur32, mw, sc, muSc, pair*2+1)
		kb.StoreShared(dstArr, kb.IAdd(b.smDstBase, kb.U32(pair)), kb.PackHalf2x16(lo, hi))
	}
}

func (b *sealSplitS1Builder) loadUnsealed(slot, isSink ir.Val) {
	kb := b.kb
	kb.IfElse(isSink, func() {
		kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), b.kvh), kb.C1), kb.C5), b.lane)
		kv4 := kb.LoadVec4U32(b.sinkV4, kVec)
		vv4 := kb.LoadVec4U32(b.sinkV4, kb.IAdd(kVec, kb.C32))
		for wi := range uint32(4) {
			kb.StoreShared(b.smemK, kb.IAdd(b.smDstBase, kb.U32(wi)), kb.Extract(kv4, wi))
			kb.StoreShared(b.smemV, kb.IAdd(b.smDstBase, kb.U32(wi)), kb.Extract(vv4, wi))
		}
	}, func() {
		wSlot := kb.BitAnd(slot, b.c511)
		kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), b.kvh), kb.C1), kb.C5), b.lane)
		kv4 := kb.LoadVec4U32(b.winV4, kVec)
		vv4 := kb.LoadVec4U32(b.winV4, kb.IAdd(kVec, kb.C32))
		for wi := range uint32(4) {
			kb.StoreShared(b.smemK, kb.IAdd(b.smDstBase, kb.U32(wi)), kb.Extract(kv4, wi))
			kb.StoreShared(b.smemV, kb.IAdd(b.smDstBase, kb.U32(wi)), kb.Extract(vv4, wi))
		}
	})
}

func (b *sealSplitS1Builder) loadSealed(slot ir.Val) {
	kb := b.kb
	logPage := kb.Shr(slot, kb.C2)
	subCell := kb.BitAnd(slot, kb.C3)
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
	cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), b.kvh), kb.C2), subCell)

	blk := kb.Shr(slot, kb.C4)
	recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), b.kvh), b.c68)
	b.decodeSideToLDS(effK, effKSc, cellHead, recBase, b.kBits, false)
	b.decodeSideToLDS(effV, effVSc, cellHead, recBase, b.vBits, true)
}

func (b *sealSplitS1Builder) emitTileDot(j ir.Val, q8 [8]ir.Val) {
	kb := b.kb
	smBase := kb.IAdd(kb.Shl(j, kb.C7), kb.Shl(b.lane, kb.C2))
	dotPart := kb.CF0
	for pair := range uint32(4) {
		pkK := kb.LoadShared(b.smemK, kb.IAdd(smBase, kb.U32(pair)))
		kLo := kb.UnpackFP16Low(pkK)
		kHi := kb.UnpackFP16High(pkK)
		if pair == 0 {
			dotPart = kb.FMul(q8[0], kLo)
			dotPart = kb.FMA(q8[1], kHi, dotPart)
		} else {
			dotPart = kb.FMA(q8[pair*2], kLo, dotPart)
			dotPart = kb.FMA(q8[pair*2+1], kHi, dotPart)
		}
	}
	logit := kb.FMul(kb.SubgroupFAdd(dotPart), b.cfInvSqrt256)

	curM := kb.LoadLocal(b.vMax)
	curL := kb.LoadLocal(b.vSum)
	newM := kb.FMax(curM, logit)
	alpha := kb.Exp(kb.FSub(curM, newM))
	p := kb.Exp(kb.FSub(logit, newM))
	kb.StoreLocal(b.vMax, newM)
	kb.StoreLocal(b.vSum, kb.FMA(curL, alpha, p))

	for pair := range uint32(4) {
		pkV := kb.LoadShared(b.smemV, kb.IAdd(smBase, kb.U32(pair)))
		vLo := kb.UnpackFP16Low(pkV)
		vHi := kb.UnpackFP16High(pkV)
		a0 := kb.LoadLocal(b.vAcc[pair*2])
		a1 := kb.LoadLocal(b.vAcc[pair*2+1])
		kb.StoreLocal(b.vAcc[pair*2], kb.FMA(p, vLo, kb.FMul(a0, alpha)))
		kb.StoreLocal(b.vAcc[pair*2+1], kb.FMA(p, vHi, kb.FMul(a1, alpha)))
	}
}

// QSAAttentionSealKVGQASplitKVStage1IRSpec is a 12:1 GQA-grouped Split-KV FlashDecoding Stage-1 kernel
// for 3-region SealKV caches (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS).
// Grid = (NHeadKV=2, T, NumSplits), local_size_x = 384 (12 Wave32s).
func QSAAttentionSealKVGQASplitKVStage1IRSpec(kBits, vBits int) rdna4.KernelSpec {
	var b sealSplitS1Builder
	b.init(kBits, vBits)
	kb := b.kb

	kb.StoreLocal(b.vSealedEnd, b.sealedEndPC)
	kb.If(kb.INeU64(b.sealedEndPtr, b.cU64Zero), func() {
		kb.StoreLocal(b.vSealedEnd, kb.LoadU32(b.sealedEndPtr, kb.C0))
	})
	b.sealedEnd = kb.LoadLocal(b.vSealedEnd)

	b.width = kb.LoadU32(b.widthsBuf, b.tok)
	b.selBase = kb.IMul(b.tok, b.selStride)

	rawChunk := kb.UDiv(kb.IAdd(b.width, kb.ISub(b.numSplits, kb.C1)), b.numSplits)
	chunk := kb.BitAnd(kb.IAdd(rawChunk, kb.C3), b.cNot3)
	b.splitStart = kb.IMul(b.split, chunk)

	b.slotIdx = kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(b.tok, b.c24), b.qh), b.numSplits), b.split)
	hasWork := kb.ULt(b.splitStart, b.width)

	kb.If(hasWork, func() {
		candEnd := kb.IAdd(b.splitStart, chunk)
		splitEnd := kb.Select(kb.ULt(candEnd, b.width), candEnd, b.width)

		for i := range uint32(3) {
			idx := kb.IAdd(b.lid, kb.IMul(kb.U32(i), b.c384))
			kb.If(kb.ULt(idx, b.c1024), func() {
				kb.StoreShared(b.smemCB, idx, kb.LoadF32(b.cbF32, idx))
			})
		}

		c3072 := kb.U32(24 * 128)
		qBaseV4 := kb.IAdd(kb.IMul(b.tok, c3072), kb.IMul(b.qh, b.c128))
		lane2 := kb.Shl(b.lane, kb.C1)
		qv0 := kb.LoadVec4F32(b.qFullAddr, kb.IAdd(qBaseV4, lane2))
		qv1 := kb.LoadVec4F32(b.qFullAddr, kb.IAdd(qBaseV4, kb.IAdd(lane2, kb.C1)))
		var q8 [8]ir.Val
		for k := range uint32(4) {
			q8[k] = kb.Extract(qv0, k)
			q8[k+4] = kb.Extract(qv1, k)
		}
		kb.WorkgroupBarrier()

		smSubBase := kb.Shl(b.subID, kb.C7)
		b.half = kb.Shr(b.lane, kb.C4)
		b.isHiHalf = kb.INe(b.half, kb.C0)
		b.lInHalf = kb.BitAnd(b.lane, b.c15)
		b.smDstBase = kb.IAdd(smSubBase, kb.Shl(b.lane, kb.C2))
		b.hasP2S = kb.INeU64(b.p2sAddr, b.cU64Zero)
		b.hasSys = kb.INeU64(b.sysDirAddr, b.cU64Zero)

		kb.ForU32(b.splitStart, splitEnd, b.c12, func(tileBase ir.Val) {
			ti := kb.IAdd(tileBase, b.subID)
			kb.If(kb.ULt(ti, splitEnd), func() {
				slot := kb.LoadU32(b.selBuf, kb.IAdd(b.selBase, ti))
				isSink := kb.ULt(slot, b.c128)
				isWin := kb.UGe(slot, b.sealedEnd)
				kb.IfElse(kb.LogOr(isSink, isWin), func() {
					b.loadUnsealed(slot, isSink)
				}, func() {
					b.loadSealed(slot)
				})
			})
			kb.WorkgroupBarrier()

			rem := kb.ISub(splitEnd, tileBase)
			tileCnt := kb.Select(kb.ULt(rem, b.c12), rem, b.c12)
			kb.ForU32(kb.C0, tileCnt, kb.C1, func(j ir.Val) {
				b.emitTileDot(j, q8)
			})
			kb.WorkgroupBarrier()
		})

		slotBaseV4 := kb.IMul(b.slotIdx, b.c65)
		var aVals [8]ir.Val
		for k := range 8 {
			aVals[k] = kb.LoadLocal(b.vAcc[k])
		}
		kb.StoreVec4F32(b.partAddr, kb.IAdd(slotBaseV4, lane2), kb.ConstructVec4F32(aVals[0], aVals[1], aVals[2], aVals[3]))
		kb.StoreVec4F32(b.partAddr, kb.IAdd(slotBaseV4, kb.IAdd(lane2, kb.C1)), kb.ConstructVec4F32(aVals[4], aVals[5], aVals[6], aVals[7]))
	})

	kb.If(kb.IEq(b.lane, kb.C0), func() {
		slotBaseF32 := kb.IMul(b.slotIdx, b.c260)
		kb.StoreF32(b.partAddr, kb.IAdd(slotBaseF32, b.c256), kb.LoadLocal(b.vMax))
		kb.StoreF32(b.partAddr, kb.IAdd(slotBaseF32, b.c257), kb.LoadLocal(b.vSum))
	})
	return kb.Build()
}

// QSAAttentionSealKVSplitKVReduceSpec returns the hand-scheduled raw RDNA4 ISA kernel.
func QSAAttentionSealKVSplitKVReduceSpec() rdna4.KernelSpec {
	return BuildQSAAttentionSealKVSplitKVReduceRawSpec()
}

// QSAAttentionSealKVSplitKVReduceIRSpec is Stage 2 of SealKV 12:1 GQA Split-KV Decode Attention.
// Grid = (24, T, 1), local_size_x = 32 (1 Wave32 per Q head).
// Reuses QSAAttentionSplitReducePushConst.
func QSAAttentionSealKVSplitKVReduceIRSpec() rdna4.KernelSpec {
	const localX = 32
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 28}
	kb := NewKB("qsa_attn_sealkv_splitkv_reduce", localX, pcTypes, pcOffs)

	smemW := kb.DeclareSharedF32(32)
	var vAcc [8]ir.LocalVar
	for j := range 8 {
		vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lane := kb.LocalIdx()

	partF32 := kb.ArgU64(0)
	qFullF32 := kb.ArgU64(1)
	outF32 := kb.ArgU64(2)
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

	hasSplit := kb.ULt(lane, numSplits)
	safeS := kb.Select(hasSplit, lane, kb.C0)
	sSlotBase := kb.IMul(kb.IAdd(headBase, safeS), c260)
	mVal := kb.Select(hasSplit, kb.LoadF32(partF32, kb.IAdd(sSlotBase, c256)), cNegHuge)
	lVal := kb.Select(hasSplit, kb.LoadF32(partF32, kb.IAdd(sSlotBase, c257)), kb.CF0)
	isActive := kb.FGt(lVal, kb.CF0)
	mAct := kb.Select(isActive, mVal, cNegHuge)
	mMax := kb.SubgroupFMax(mAct)
	wVal := kb.Select(isActive, kb.Exp(kb.FSub(mVal, mMax)), kb.CF0)
	totL := kb.SubgroupFAdd(kb.FMul(lVal, wVal))
	invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
	kb.StoreShared(smemW, lane, kb.FMul(wVal, invL))

	kb.ForU32(kb.C0, numSplits, kb.C1, func(s ir.Val) {
		ws := kb.LoadShared(smemW, s)
		kb.If(kb.FGt(ws, kb.CF0), func() {
			sBase := kb.IMul(kb.IAdd(headBase, s), c260)
			for j := range uint32(8) {
				a := kb.LoadF32(partF32, kb.IAdd(sBase, kb.IAdd(lane, kb.U32(j*32))))
				cur := kb.LoadLocal(vAcc[j])
				kb.StoreLocal(vAcc[j], kb.FMA(a, ws, cur))
			}
		})
	})

	var merged [8]ir.Val
	for j := range 8 {
		merged[j] = kb.LoadLocal(vAcc[j])
	}
	unrot := emitSealRHT256Inv(kb, lane, merged)

	gateBase := kb.IAdd(kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512)), c256)
	outBase := kb.IAdd(kb.IMul(tok, c6144), kb.IMul(qh, c256))
	for j := range uint32(8) {
		d := kb.IAdd(lane, kb.U32(j*32))
		g := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
		kb.StoreF32(outF32, kb.IAdd(outBase, d), kb.FMul(unrot[j], kb.Sigmoid(g)))
	}
	return kb.Build()
}
