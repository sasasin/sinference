package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// SealStageToFP16RotPushConst (128 bytes) for SealStageToFP16RotSpec and SealStageToINT8RotSpec.
type SealStageToFP16RotPushConst struct {
	KCacheAddr      uint64 // 0:  VRAM SealKV K codes
	VCacheAddr      uint64 // 8:  VRAM SealKV V codes
	KScaleAddr      uint64 // 16: VRAM SealKV K FP16x2 scales
	VScaleAddr      uint64 // 24: VRAM SealKV V FP16x2 scales
	PageToSlotAddr  uint64 // 32: [maxPages] u32 SealKV logicalPage -> VRAM slot
	SysDirAddr      uint64 // 40: [KVSysMaxSegs*4] u64 SealKV segmented SysRAM directory
	SinkKVAddr      uint64 // 48: [128, 2, 2, 128 u32] exact FP16 rotated K'/V'
	WinKVAddr       uint64 // 56: [512, 2, 2, 128 u32] exact FP16 rotated K'/V' ring
	MeanAddr        uint64 // 64: [maxBlocks, 2, 68 u32] INT4 block means + FP32 scales
	CodebookAddr    uint64 // 72: [1024] f32 L=10 CPTC codebook
	DstDescAddr     uint64 // 80: [2+] u64 {dstK, dstV, ...}
	LogPagesAddr    uint64 // 88: optional [U] u32 logical pages (0 = contiguous StartPage + wgIdx)
	PageToStageAddr uint64 // 96: optional [maxPages] u32
	CountPtrAddr    uint64 // 104: optional [4] u32 indirect header (count at word 3)
	StartPageOrDst  uint32 // 112
	PageCount       uint32 // 116
	SealedEnd       uint32 // 120
	Flags           uint32 // 124
}

type sealStageCommon struct {
	kb      *KB
	kBits   int
	vBits   int
	smemCB  ir.SharedArray
	vEffPg  ir.LocalVar
	vEffK   ir.LocalVar
	vEffV   ir.LocalVar
	vEffKSc ir.LocalVar
	vEffVSc ir.LocalVar
	vCount  ir.LocalVar
	vLogPg  ir.LocalVar

	wg, lid, lane, subCell, kvh ir.Val

	kCache, vCache, kSc, vSc ir.Val
	p2s, sysDir, sink, win   ir.Val
	mean, cbF32, dstDesc     ir.Val
	logPages, p2Stage        ir.Val
	countPtr, startOrDst     ir.Val
	pageCntPC, sealedEnd     ir.Val
	flags, cU64Zero          ir.Val

	c15, c64, c65, c68, c128, c511, c1023, cF ir.Val
	cInvalid, cSegShift, cSegMask             ir.Val
	cf8                                       ir.Val
}

func (b *sealStageCommon) initCommon(name string, kBits, vBits int) {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116, 120, 124}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	b.kb = kb
	b.kBits = kBits
	b.vBits = vBits
	b.smemCB = kb.DeclareSharedF32(1024)
	b.vEffPg = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vEffK = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffV = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffKSc = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vEffVSc = kb.DeclareLocal(ir.TU64, kb.U64(0))
	b.vCount = kb.DeclareLocal(ir.TU32, kb.C0)
	b.vLogPg = kb.DeclareLocal(ir.TU32, kb.C0)

	b.wg = kb.WGIdX()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	subID := kb.Shr(b.lid, kb.C5)
	b.subCell = kb.Shr(subID, kb.C1)
	b.kvh = kb.BitAnd(subID, kb.C1)

	b.kCache = kb.ArgU64(0)
	b.vCache = kb.ArgU64(1)
	b.kSc = kb.ArgU64(2)
	b.vSc = kb.ArgU64(3)
	b.p2s = kb.ArgU64(4)
	b.sysDir = kb.ArgU64(5)
	b.sink = kb.ArgU64(6)
	b.win = kb.ArgU64(7)
	b.mean = kb.ArgU64(8)
	b.cbF32 = kb.ArgU64(9)
	b.dstDesc = kb.ArgU64(10)
	b.logPages = kb.ArgU64(11)
	b.p2Stage = kb.ArgU64(12)
	b.countPtr = kb.ArgU64(13)
	b.startOrDst = kb.ArgU32(14)
	b.pageCntPC = kb.ArgU32(15)
	b.sealedEnd = kb.ArgU32(16)
	b.flags = kb.ArgU32(17)
	b.cU64Zero = kb.U64(0)
}

func (b *sealStageCommon) initSealConsts() {
	kb := b.kb
	b.c15 = kb.U32(15)
	b.c64 = kb.U32(64)
	b.c65 = kb.U32(65)
	b.c68 = kb.U32(SealKVMeanU32PerH)
	b.c128 = kb.U32(128)
	b.c511 = kb.U32(511)
	b.c1023 = kb.U32(1023)
	b.cF = kb.U32(0xF)
	b.cInvalid = kb.U32(0xFFFFFFFF)
	b.cSegShift = kb.U32(KVSysSegShift)
	b.cSegMask = kb.U32(KVSysSegMask)
	b.cf8 = kb.F32(8.0)
}

func (b *sealStageCommon) resolveCount() ir.Val {
	kb := b.kb
	kb.StoreLocal(b.vCount, b.pageCntPC)
	kb.If(kb.INeU64(b.countPtr, b.cU64Zero), func() {
		kb.StoreLocal(b.vCount, kb.LoadU32(b.countPtr, kb.C3))
	})
	return kb.LoadLocal(b.vCount)
}

func (b *sealStageCommon) loadCBAndDstSlot() (ir.Val, ir.Val) {
	kb := b.kb
	for i := range uint32(4) {
		idx := kb.IAdd(b.lid, kb.U32(i*256))
		kb.StoreShared(b.smemCB, idx, kb.LoadF32(b.cbF32, idx))
	}
	kb.WorkgroupBarrier()
	hasLogList := kb.INeU64(b.logPages, b.cU64Zero)
	kb.IfElse(hasLogList, func() {
		kb.StoreLocal(b.vLogPg, kb.LoadU32(b.logPages, b.wg))
	}, func() {
		kb.StoreLocal(b.vLogPg, kb.IAdd(b.startOrDst, b.wg))
	})
	logPage := kb.LoadLocal(b.vLogPg)
	idDst := kb.INe(kb.BitAnd(b.flags, kb.C1), kb.C0)
	customDst := kb.IAdd(kb.Shr(b.flags, kb.C1), b.wg)
	dstSlot := kb.Select(idDst, logPage, kb.Select(hasLogList, kb.IAdd(b.startOrDst, b.wg), customDst))
	return logPage, dstSlot
}

func (b *sealStageCommon) resolveSealedPtrs(logPage ir.Val) (effK, effV, effKSc, effVSc, cellHead ir.Val) {
	kb := b.kb
	kb.StoreLocal(b.vEffPg, logPage)
	kb.StoreLocal(b.vEffK, b.kCache)
	kb.StoreLocal(b.vEffV, b.vCache)
	kb.StoreLocal(b.vEffKSc, b.kSc)
	kb.StoreLocal(b.vEffVSc, b.vSc)
	kb.If(kb.INeU64(b.p2s, b.cU64Zero), func() {
		vp := kb.LoadU32(b.p2s, logPage)
		isSys := kb.LogAnd(kb.INeU64(b.sysDir, b.cU64Zero), kb.IEq(vp, b.cInvalid))
		kb.IfElse(isSys, func() {
			dirBase := kb.Shl(kb.Shr(logPage, b.cSegShift), kb.C2)
			kb.StoreLocal(b.vEffPg, kb.BitAnd(logPage, b.cSegMask))
			kb.StoreLocal(b.vEffK, kb.LoadU64(b.sysDir, dirBase))
			kb.StoreLocal(b.vEffV, kb.LoadU64(b.sysDir, kb.IAdd(dirBase, kb.C1)))
			kb.StoreLocal(b.vEffKSc, kb.LoadU64(b.sysDir, kb.IAdd(dirBase, kb.C2)))
			kb.StoreLocal(b.vEffVSc, kb.LoadU64(b.sysDir, kb.IAdd(dirBase, kb.C3)))
		}, func() {
			kb.StoreLocal(b.vEffPg, vp)
		})
	})
	effPage := kb.LoadLocal(b.vEffPg)
	effK = kb.LoadLocal(b.vEffK)
	effV = kb.LoadLocal(b.vEffV)
	effKSc = kb.LoadLocal(b.vEffKSc)
	effVSc = kb.LoadLocal(b.vEffVSc)
	cellHead = kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), b.kvh), kb.C2), b.subCell)
	return effK, effV, effKSc, effVSc, cellHead
}

func (b *sealStageCommon) decode4BitVal(wCur, wNxt, mw, sc, muSc ir.Val, k uint32) ir.Val {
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

func (b *sealStageCommon) decode2BitVal(cur32, mw, sc, muSc ir.Val, k uint32) ir.Val {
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

type stageSideArgs struct {
	codeAddr  ir.Val
	scAddr    ir.Val
	cellHead  ir.Val
	recBase   ir.Val
	half      ir.Val
	isHiHalf  ir.Val
	lInHalf   ir.Val
	bits      int
	muWordOff uint32
	muScOff   ir.Val
}

func (b *sealStageCommon) decodeSide8Args(a stageSideArgs) [8]ir.Val {
	kb := b.kb
	scPack := kb.LoadU32(a.scAddr, a.cellHead)
	sc := kb.Select(a.isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))
	muSc := kb.LoadF32(b.mean, kb.IAdd(a.recBase, a.muScOff))
	mw := kb.LoadU32(b.mean, kb.IAdd(a.recBase, kb.IAdd(kb.U32(a.muWordOff), b.lane)))

	nWords := uint32(4 * a.bits)
	hBase := kb.IAdd(kb.IMul(a.cellHead, kb.U32(nWords*2)), kb.IMul(a.half, kb.U32(nWords)))
	var vals [8]ir.Val
	if a.bits == 4 {
		wCur := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, a.lInHalf))
		wNxt := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(a.lInHalf, kb.C1), b.c15)))
		for k := range uint32(8) {
			vals[k] = b.decode4BitVal(wCur, wNxt, mw, sc, muSc, k)
		}
		return vals
	}
	wIdx := kb.Shr(a.lInHalf, kb.C1)
	isHi16 := kb.INe(kb.BitAnd(a.lInHalf, kb.C1), kb.C0)
	w0 := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, wIdx))
	w1 := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
	cur32 := kb.Select(isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
	for k := range uint32(8) {
		vals[k] = b.decode2BitVal(cur32, mw, sc, muSc, k)
	}
	return vals
}

func (b *sealStageCommon) decodeSidePack4Args(a stageSideArgs) [4]ir.Val {
	kb := b.kb
	scPack := kb.LoadU32(a.scAddr, a.cellHead)
	sc := kb.Select(a.isHiHalf, kb.UnpackFP16High(scPack), kb.UnpackFP16Low(scPack))
	muSc := kb.LoadF32(b.mean, kb.IAdd(a.recBase, a.muScOff))
	mw := kb.LoadU32(b.mean, kb.IAdd(a.recBase, kb.IAdd(kb.U32(a.muWordOff), b.lane)))

	nWords := uint32(4 * a.bits)
	hBase := kb.IAdd(kb.IMul(a.cellHead, kb.U32(nWords*2)), kb.IMul(a.half, kb.U32(nWords)))
	var pk [4]ir.Val
	if a.bits == 4 {
		wCur := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, a.lInHalf))
		wNxt := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(a.lInHalf, kb.C1), b.c15)))
		for pair := range uint32(4) {
			lo := b.decode4BitVal(wCur, wNxt, mw, sc, muSc, pair*2)
			hi := b.decode4BitVal(wCur, wNxt, mw, sc, muSc, pair*2+1)
			pk[pair] = kb.PackHalf2x16(lo, hi)
		}
		return pk
	}
	wIdx := kb.Shr(a.lInHalf, kb.C1)
	isHi16 := kb.INe(kb.BitAnd(a.lInHalf, kb.C1), kb.C0)
	w0 := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, wIdx))
	w1 := kb.LoadU32(a.codeAddr, kb.IAdd(hBase, kb.BitAnd(kb.IAdd(wIdx, kb.C1), kb.C7)))
	cur32 := kb.Select(isHi16, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
	for pair := range uint32(4) {
		lo := b.decode2BitVal(cur32, mw, sc, muSc, pair*2)
		hi := b.decode2BitVal(cur32, mw, sc, muSc, pair*2+1)
		pk[pair] = kb.PackHalf2x16(lo, hi)
	}
	return pk
}

// SealStageToFP16RotSpec decodes unique 3-region SealKV pages ONCE directly to lossless rotated FP16.
// Grid = (numPages, 1, 1), local_size_x = 256 (8 Wave32s).
func SealStageToFP16RotSpec(kBits, vBits int) rdna4.KernelSpec {
	var b sealStageCommon
	b.initCommon(fmt.Sprintf("seal_stage_to_fp16_rot_k%dv%d", kBits, vBits), kBits, vBits)
	kb := b.kb

	totalCnt := b.resolveCount()
	kb.If(kb.ULt(b.wg, totalCnt), func() {
		logPage, dstSlot := b.loadCBAndDstSlot()
		kb.If(kb.LogAnd(kb.IEq(b.lid, kb.C0), kb.INeU64(b.p2Stage, b.cU64Zero)), func() {
			kb.StoreU32(b.p2Stage, logPage, dstSlot)
		})

		dstKV4 := kb.LoadU64(b.dstDesc, kb.C0)
		dstVV4 := kb.LoadU64(b.dstDesc, kb.C1)
		dstCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(dstSlot, kb.C1), b.kvh), kb.C2), b.subCell)
		dstVecIdx := kb.IAdd(kb.Shl(dstCH, kb.C5), b.lane)

		slot := kb.BitOr(kb.Shl(logPage, kb.C2), b.subCell)
		b.initSealConsts()
		isSink := kb.ULt(slot, b.c128)
		isWin := kb.UGe(slot, b.sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
			kb.IfElse(isSink, func() {
				kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), b.kvh), kb.C1), kb.C5), b.lane)
				vVec := kb.IAdd(kVec, kb.C32)
				kb.StoreVec4U32(dstKV4, dstVecIdx, kb.LoadVec4U32(b.sink, kVec))
				kb.StoreVec4U32(dstVV4, dstVecIdx, kb.LoadVec4U32(b.sink, vVec))
			}, func() {
				wSlot := kb.BitAnd(slot, b.c511)
				kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), b.kvh), kb.C1), kb.C5), b.lane)
				vVec := kb.IAdd(kVec, kb.C32)
				kb.StoreVec4U32(dstKV4, dstVecIdx, kb.LoadVec4U32(b.win, kVec))
				kb.StoreVec4U32(dstVV4, dstVecIdx, kb.LoadVec4U32(b.win, vVec))
			})
		}, func() {
			effK, effV, effKSc, effVSc, cellHead := b.resolveSealedPtrs(logPage)
			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), b.kvh), b.c68)
			half := kb.Shr(b.lane, kb.C4)
			isHiHalf := kb.INe(half, kb.C0)
			lInHalf := kb.BitAnd(b.lane, b.c15)

			pkK := b.decodeSidePack4Args(stageSideArgs{effK, effKSc, cellHead, recBase, half, isHiHalf, lInHalf, b.kBits, 0, b.c64})
			kb.StoreVec4U32(dstKV4, dstVecIdx, kb.ConstructVec4U32(pkK[0], pkK[1], pkK[2], pkK[3]))

			pkV := b.decodeSidePack4Args(stageSideArgs{effV, effVSc, cellHead, recBase, half, isHiHalf, lInHalf, b.vBits, 32, b.c65})
			kb.StoreVec4U32(dstVV4, dstVecIdx, kb.ConstructVec4U32(pkV[0], pkV[1], pkV[2], pkV[3]))
		})
	})
	return kb.Build()
}

// SealStageToINT8RotSpec decodes unique 3-region SealKV pages ONCE directly to rotated INT8.
// Uses SealStageToFP16RotPushConst (DstDescAddr = [4+] u64 {dstK, dstV, dstKSc, dstVSc, ...}).
func SealStageToINT8RotSpec(kBits, vBits int) rdna4.KernelSpec {
	return BuildSealStageToINT8RotRawSpec(kBits, vBits)
}

type sealStageINT8Cfg struct {
	sealStageCommon
	cf127    ir.Val
	cfNeg127 ir.Val
	cfInv127 ir.Val
	cfTiny   ir.Val
	dstCH    ir.Val
	dstWord0 ir.Val
}

func (b *sealStageINT8Cfg) quant8Store(vals [8]ir.Val, dstBuf, dstSc ir.Val) {
	kb := b.kb
	m0 := kb.FMax(kb.FMax(kb.FAbs(vals[0]), kb.FAbs(vals[1])), kb.FMax(kb.FAbs(vals[2]), kb.FAbs(vals[3])))
	m1 := kb.FMax(kb.FMax(kb.FAbs(vals[4]), kb.FAbs(vals[5])), kb.FMax(kb.FAbs(vals[6]), kb.FAbs(vals[7])))
	maxAbs := kb.SubgroupFMax(kb.FMax(m0, m1))
	sc := kb.FMul(maxAbs, b.cfInv127)
	invSc := kb.Select(kb.FGt(maxAbs, b.cfTiny), kb.FDiv(b.cf127, maxAbs), kb.CF0)
	kb.If(kb.IEq(b.lane, kb.C0), func() {
		kb.StoreF32(dstSc, b.dstCH, sc)
	})
	pk0 := kb.Pack4S32ToS8U32(
		kb.F32ToClampedS8(kb.FMul(vals[0], invSc), b.cfNeg127, b.cf127),
		kb.F32ToClampedS8(kb.FMul(vals[1], invSc), b.cfNeg127, b.cf127),
		kb.F32ToClampedS8(kb.FMul(vals[2], invSc), b.cfNeg127, b.cf127),
		kb.F32ToClampedS8(kb.FMul(vals[3], invSc), b.cfNeg127, b.cf127),
	)
	pk1 := kb.Pack4S32ToS8U32(
		kb.F32ToClampedS8(kb.FMul(vals[4], invSc), b.cfNeg127, b.cf127),
		kb.F32ToClampedS8(kb.FMul(vals[5], invSc), b.cfNeg127, b.cf127),
		kb.F32ToClampedS8(kb.FMul(vals[6], invSc), b.cfNeg127, b.cf127),
		kb.F32ToClampedS8(kb.FMul(vals[7], invSc), b.cfNeg127, b.cf127),
	)
	kb.StoreU32(dstBuf, b.dstWord0, pk0)
	kb.StoreU32(dstBuf, kb.IAdd(b.dstWord0, kb.C1), pk1)
}

func (b *sealStageINT8Cfg) unpackV4(v4 ir.Val) [8]ir.Val {
	kb := b.kb
	var vals [8]ir.Val
	for wi := range uint32(4) {
		w := kb.Extract(v4, wi)
		vals[wi*2+0] = kb.UnpackFP16Low(w)
		vals[wi*2+1] = kb.UnpackFP16High(w)
	}
	return vals
}

type sealStageINT8Dsts struct {
	dstK, dstV, dstKSc, dstVSc ir.Val
}

func (b *sealStageINT8Cfg) emitUnsealed(slot, stageKVAddr, stageBasePos ir.Val, dsts sealStageINT8Dsts, isSink ir.Val) {
	kb := b.kb
	kb.IfElse(isSink, func() {
		kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), b.kvh), kb.C1), kb.C5), b.lane)
		b.quant8Store(b.unpackV4(kb.LoadVec4U32(b.sink, kVec)), dsts.dstK, dsts.dstKSc)
		b.quant8Store(b.unpackV4(kb.LoadVec4U32(b.sink, kb.IAdd(kVec, kb.C32))), dsts.dstV, dsts.dstVSc)
	}, func() {
		useStageKV := kb.LogAnd(kb.INeU64(stageKVAddr, b.cU64Zero), kb.UGe(slot, stageBasePos))
		kb.IfElse(useStageKV, func() {
			relTok := kb.ISub(slot, stageBasePos)
			kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(relTok, kb.C1), b.kvh), kb.C1), kb.C5), b.lane)
			b.quant8Store(b.unpackV4(kb.LoadVec4U32(stageKVAddr, kVec)), dsts.dstK, dsts.dstKSc)
			b.quant8Store(b.unpackV4(kb.LoadVec4U32(stageKVAddr, kb.IAdd(kVec, kb.C32))), dsts.dstV, dsts.dstVSc)
		}, func() {
			wSlot := kb.BitAnd(slot, b.c511)
			kVec := kb.IAdd(kb.Shl(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), b.kvh), kb.C1), kb.C5), b.lane)
			b.quant8Store(b.unpackV4(kb.LoadVec4U32(b.win, kVec)), dsts.dstK, dsts.dstKSc)
			b.quant8Store(b.unpackV4(kb.LoadVec4U32(b.win, kb.IAdd(kVec, kb.C32))), dsts.dstV, dsts.dstVSc)
		})
	})
}

func sealStageToINT8RotIRSpec(kBits, vBits int) rdna4.KernelSpec {
	var b sealStageINT8Cfg
	b.initCommon(fmt.Sprintf("seal_stage_to_int8_rot_k%dv%d", kBits, vBits), kBits, vBits)
	kb := b.kb

	totalCnt := b.resolveCount()
	kb.If(kb.ULt(b.wg, totalCnt), func() {
		logPage, dstSlot := b.loadCBAndDstSlot()
		desc4 := kb.LoadU64(b.dstDesc, kb.C4)
		desc5 := kb.LoadU64(b.dstDesc, kb.C5)
		desc6 := kb.LoadU64(b.dstDesc, kb.C6)
		desc7 := kb.LoadU64(b.dstDesc, kb.C7)
		stageKVAddr := kb.LoadU64(b.dstDesc, kb.C8)
		metaU64 := kb.LoadU64(b.dstDesc, kb.U32(9))
		stageBasePos := kb.U64ToU32(metaU64)
		stage1CapP := kb.U64ToU32(kb.ShrU64(metaU64, kb.U64(32)))

		useStg2 := kb.LogAnd(kb.INeU64(desc4, b.cU64Zero), kb.LogAnd(kb.UGt(stage1CapP, kb.C0), kb.UGe(dstSlot, stage1CapP)))
		effDstSlot := kb.Select(useStg2, kb.ISub(dstSlot, stage1CapP), dstSlot)
		taggedSlot := kb.Select(useStg2, kb.BitOr(effDstSlot, kb.U32(0x80000000)), effDstSlot)
		kb.If(kb.LogAnd(kb.IEq(b.lid, kb.C0), kb.INeU64(b.p2Stage, b.cU64Zero)), func() {
			kb.StoreU32(b.p2Stage, logPage, taggedSlot)
		})

		dstKAddr := kb.Select(useStg2, desc4, kb.LoadU64(b.dstDesc, kb.C0))
		dstVAddr := kb.Select(useStg2, desc5, kb.LoadU64(b.dstDesc, kb.C1))
		dstKScAddr := kb.Select(useStg2, desc6, kb.LoadU64(b.dstDesc, kb.C2))
		dstVScAddr := kb.Select(useStg2, desc7, kb.LoadU64(b.dstDesc, kb.C3))
		b.dstCH = kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effDstSlot, kb.C1), b.kvh), kb.C2), b.subCell)
		b.dstWord0 = kb.IAdd(kb.Shl(b.dstCH, kb.C6), kb.Shl(b.lane, kb.C1))

		slot := kb.BitOr(kb.Shl(logPage, kb.C2), b.subCell)
		b.initSealConsts()
		b.cf127 = kb.F32(127.0)
		b.cfNeg127 = kb.F32(-127.0)
		b.cfInv127 = kb.F32(1.0 / 127.0)
		b.cfTiny = kb.F32(1e-30)

		isSink := kb.ULt(slot, b.c128)
		isWin := kb.UGe(slot, b.sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
			b.emitUnsealed(slot, stageKVAddr, stageBasePos, sealStageINT8Dsts{dstKAddr, dstVAddr, dstKScAddr, dstVScAddr}, isSink)
		}, func() {
			effK, effV, effKSc, effVSc, cellHead := b.resolveSealedPtrs(logPage)
			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), b.kvh), b.c68)
			half := kb.Shr(b.lane, kb.C4)
			isHiHalf := kb.INe(half, kb.C0)
			lInHalf := kb.BitAnd(b.lane, b.c15)

			kVals := b.decodeSide8Args(stageSideArgs{effK, effKSc, cellHead, recBase, half, isHiHalf, lInHalf, b.kBits, 0, b.c64})
			b.quant8Store(kVals, dstKAddr, dstKScAddr)
			vVals := b.decodeSide8Args(stageSideArgs{effV, effVSc, cellHead, recBase, half, isHiHalf, lInHalf, b.vBits, 32, b.c65})
			b.quant8Store(vVals, dstVAddr, dstVScAddr)
		})
	})
	return kb.Build()
}
