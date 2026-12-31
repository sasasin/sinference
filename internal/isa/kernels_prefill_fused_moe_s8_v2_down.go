package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// GroupedFusedMoEDownS8V2Spec builds the M_tile=128 x N_tile=128 Grouped Fused MoE Down kernel.
// Grid = (ceil(N/128) = 20, TotalMTiles, 1), localX = 256.
func GroupedFusedMoEDownS8V2Spec(dType gguf.TensorType) rdna4.KernelSpec {
	if dType == gguf.TypeIQ4_NL || dType == gguf.TypeQ2_0 || dType == gguf.TypeQ5_0 {
		return BuildGroupedFusedMoEDownRawSpec(dType, false)
	}
	var b moeDownV2Builder
	b.init(dType)
	b.loadLUTs()
	b.kb.If(b.kb.ULt(b.wgM, b.totalMTiles), func() {
		b.emitSetupCoords()
		if b.isK64 {
			b.emitLoopK64()
		} else {
			b.emitLoopQ5_0()
		}
		b.emitEpilogue()
	})
	return b.kb.Build()
}

type moeDownPref struct {
	x0, x1, xSc, wD ir.Val
	wQ              [4]ir.Val
}

type moeDownV2Builder struct {
	kb                               *KB
	isQ2, isIQ4, isDual32, isK64     bool
	kStep, smStride, ksCount         uint32
	c15, c16, c24, c128, c256        ir.Val
	cKStep, cStride, cFF, cFF00      ir.Val
	smemA, smemB, smemXSc, smemD     ir.SharedArray
	smemLut                          ir.SharedArray
	accF32                           [8][8]ir.LocalVar
	jobsAddr, tileMapAddr            ir.Val
	xS8Addr, xScAddr, outF16Addr     ir.Val
	lutAddr, N, K, totalMTiles       ir.Val
	wgN, wgM, lid, lane, subID       ir.Val
	subM, subN                       ir.Val
	mLocalBase, tokCnt, outOff       ir.Val
	tileNBase, kDiv16, nBlkX         ir.Val
	wRowLoc, wHalf, isFirstH, wSmOff ir.Val
	wRowOk, wRowBase                 ir.Val
	subMBase, subNBase, subMOff      ir.Val
	subNOff, rnLane, rmBase          ir.Val
}

func (b *moeDownV2Builder) init(dType gguf.TensorType) {
	const localX = 256
	const mTile = 128
	name := fmt.Sprintf("GroupedFusedMoEDownS8V2_%s", dType.String())
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb
	b.isQ2 = dType == gguf.TypeQ2_0
	b.isIQ4 = dType == gguf.TypeIQ4_NL
	b.isDual32 = b.isIQ4
	b.isK64 = b.isQ2 || b.isIQ4
	b.kStep, b.smStride, b.ksCount = 32, 12, 2
	if b.isK64 {
		b.kStep, b.smStride, b.ksCount = 64, 18, 4
	}
	b.c15 = kb.U32(15)
	b.c16 = kb.C16
	b.c24 = kb.U32(24)
	b.c128 = kb.U32(128)
	b.c256 = kb.U32(256)
	b.cKStep = kb.U32(b.kStep)
	b.cStride = kb.U32(b.smStride)
	b.cFF = kb.U32(0xFF)
	b.cFF00 = kb.U32(0xFF00)

	b.smemA = kb.DeclareSharedU32(mTile * b.smStride)
	b.smemB = kb.DeclareSharedU32(128 * b.smStride)
	scLenX, scLenW := uint32(mTile), uint32(128)
	if b.isDual32 {
		scLenX, scLenW = mTile*2, 256
	}
	b.smemXSc = kb.DeclareSharedF32(scLenX)
	b.smemD = kb.DeclareSharedF32(scLenW)
	lutLen := uint32(16)
	if b.isK64 {
		lutLen = 256
	}
	b.smemLut = kb.DeclareSharedU32(lutLen)
	for t := range 8 {
		for e := range 8 {
			b.accF32[t][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	b.jobsAddr = kb.ArgU64(0)
	b.tileMapAddr = kb.ArgU64(1)
	b.xS8Addr = kb.ArgU64(2)
	b.xScAddr = kb.ArgU64(3)
	b.outF16Addr = kb.ArgU64(5)
	b.lutAddr = kb.ArgU64(7)
	b.N = kb.ArgU32(9)
	b.K = kb.ArgU32(10)
	b.totalMTiles = kb.ArgU32(11)

	b.wgN = kb.WGIdX()
	b.wgM = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.subM = kb.Shr(b.subID, kb.C2)
	b.subN = kb.BitAnd(b.subID, kb.C3)
}

func (b *moeDownV2Builder) loadLUTs() {
	kb := b.kb
	switch {
	case b.isIQ4:
		kb.If(kb.ULt(b.lid, b.c256), func() {
			sLo := kb.LoadS8(b.lutAddr, kb.BitAnd(b.lid, b.c15))
			sHi := kb.LoadS8(b.lutAddr, kb.Shr(b.lid, kb.C4))
			pk := kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), b.cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), b.cFF), kb.C8))
			kb.StoreShared(b.smemLut, b.lid, pk)
		})
		kb.WorkgroupBarrier()
	case b.isQ2:
		kb.If(kb.ULt(b.lid, b.c256), func() {
			cS1 := kb.S32(1)
			var bs [4]ir.Val
			for k := range uint32(4) {
				q := kb.BitFieldUExtract(b.lid, kb.U32(k*2), kb.C2)
				qS := kb.ISub(kb.BitcastS32(q), cS1)
				bs[k] = kb.BitAnd(kb.BitcastU32(qS), b.cFF)
			}
			pk := kb.BitOr(
				kb.BitOr(bs[0], kb.Shl(bs[1], kb.C8)),
				kb.BitOr(kb.Shl(bs[2], kb.C16), kb.Shl(bs[3], b.c24)),
			)
			kb.StoreShared(b.smemLut, b.lid, pk)
		})
		kb.WorkgroupBarrier()
	}
}

func (b *moeDownV2Builder) emitSetupCoords() {
	kb := b.kb
	jobIdx := kb.LoadU32(b.tileMapAddr, kb.Shl(b.wgM, kb.C1))
	b.mLocalBase = kb.LoadU32(b.tileMapAddr, kb.IAdd(kb.Shl(b.wgM, kb.C1), kb.C1))
	jobBase := kb.IAddU64(b.jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
	bdaDown := kb.LoadU64(jobBase, kb.C2)
	b.tokCnt = kb.LoadU32(jobBase, kb.C7)
	b.outOff = kb.LoadU32(jobBase, kb.C8)

	b.tileNBase = kb.IMul(b.wgN, b.c128)
	b.kDiv16 = kb.Shr(b.K, kb.C4)
	b.nBlkX = kb.Shr(b.K, kb.C5)
	if b.isQ2 {
		b.nBlkX = kb.Shr(b.K, kb.C6)
	}
	b.wRowLoc = kb.Shr(b.lid, kb.C1)
	b.wHalf = kb.BitAnd(b.lid, kb.C1)
	b.isFirstH = kb.IEq(b.wHalf, kb.C0)
	wHShift := kb.C2
	if b.isK64 {
		wHShift = kb.C3
	}
	b.wSmOff = kb.IAdd(kb.IMul(b.wRowLoc, b.cStride), kb.Shl(b.wHalf, wHShift))
	wRowGlob := kb.IAdd(b.tileNBase, b.wRowLoc)
	b.wRowOk = kb.ULt(wRowGlob, b.N)
	wRowSafe := kb.Select(b.wRowOk, wRowGlob, kb.C0)
	var rowBytes ir.Val
	switch {
	case b.isIQ4:
		rowBytes = kb.IMul(kb.Shr(b.K, kb.C5), kb.U32(18))
	case b.isQ2:
		rowBytes = kb.IMul(kb.Shr(b.K, kb.C6), kb.U32(18))
	default:
		rowBytes = kb.IMul(kb.Shr(b.K, kb.C5), kb.U32(22))
	}
	b.wRowBase = kb.IAddU64(bdaDown, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))
	b.subMBase = kb.Shl(b.subM, kb.C6)
	b.subNBase = kb.Shl(b.subN, kb.C5)
	b.subMOff = kb.IMul(b.subMBase, b.cStride)
	b.subNOff = kb.IMul(b.subNBase, b.cStride)
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
}

func (b *moeDownV2Builder) emitDownWMMA() {
	kb := b.kb
	const mTile = 128
	nSubBlks := uint32(1)
	ksPerBlk := b.ksCount
	if b.isDual32 {
		nSubBlks = 2
		ksPerBlk = 2
	}
	for sb := range nSubBlks {
		scOffW := kb.U32(sb * 128)
		scOffX := kb.U32(sb * mTile)
		wSc0 := kb.LoadShared(b.smemD, kb.IAdd(scOffW, kb.IAdd(b.subNBase, b.rnLane)))
		wSc1 := kb.LoadShared(b.smemD, kb.IAdd(scOffW, kb.IAdd(b.subNBase, kb.IAdd(b.c16, b.rnLane))))
		var b0Arr, b1Arr [4]ir.Val
		for kLoc := range ksPerBlk {
			ks := sb*2 + kLoc
			b0Arr[kLoc] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, b.smemB, kb.IAdd(b.subNOff, kb.U32(ks*4)), b.cStride, ir.WMMAColMajor)
			b1Arr[kLoc] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, b.smemB, kb.IAdd(b.subNOff, kb.U32(16*b.smStride+ks*4)), b.cStride, ir.WMMAColMajor)
		}
		for hm := range uint32(4) {
			mOff := kb.IAdd(b.subMOff, kb.U32(hm*16*b.smStride))
			c0 := kb.WMMAZero(ir.TMatC_S32)
			c1 := kb.WMMAZero(ir.TMatC_S32)
			for kLoc := range ksPerBlk {
				ks := sb*2 + kLoc
				a0 := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, b.smemA, kb.IAdd(mOff, kb.U32(ks*4)), b.cStride, ir.WMMARowMajor)
				c0 = kb.WMMAMulAdd(a0, b0Arr[kLoc], c0)
				c1 = kb.WMMAMulAdd(a0, b1Arr[kLoc], c1)
			}
			for eIdx := range uint32(8) {
				rm := kb.IAdd(b.rmBase, kb.U32(eIdx))
				mInWG := kb.IAdd(b.subMBase, kb.IAdd(kb.U32(hm*16), rm))
				xSc := kb.LoadShared(b.smemXSc, kb.IAdd(scOffX, mInWG))
				ci0 := hm * 2
				kb.StoreLocal(b.accF32[ci0][eIdx], kb.FMA(kb.S32ToF32(kb.WMMAExtract(c0, eIdx)), kb.FMul(xSc, wSc0), kb.LoadLocal(b.accF32[ci0][eIdx])))
				ci1 := hm*2 + 1
				kb.StoreLocal(b.accF32[ci1][eIdx], kb.FMA(kb.S32ToF32(kb.WMMAExtract(c1, eIdx)), kb.FMul(xSc, wSc1), kb.LoadLocal(b.accF32[ci1][eIdx])))
			}
		}
	}
}

func (b *moeDownV2Builder) emitLoopK64() {
	kb := b.kb
	const mTile = 128
	ldRow0 := kb.Shr(b.lid, kb.C2)
	ldColV4 := kb.BitAnd(b.lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)
	var xRowAddr, smBaseX [2]ir.Val
	c16U64 := kb.U64(16)
	for ri := range uint32(2) {
		rLoc := kb.IAdd(ldRow0, kb.U32(ri*(mTile/2)))
		smBaseX[ri] = kb.IAdd(kb.IMul(rLoc, b.cStride), ldColU32)
		mLoc := kb.IAdd(b.mLocalBase, rLoc)
		rowSafe := kb.Select(kb.ULt(mLoc, b.tokCnt), kb.IAdd(b.outOff, mLoc), kb.C0)
		v4Off := kb.IAdd(kb.IMul(rowSafe, b.kDiv16), ldColV4)
		xRowAddr[ri] = kb.IAddU64(b.xS8Addr, kb.IMulU64(kb.U32ToU64(v4Off), c16U64))
	}
	c9 := kb.U32(9)
	dIdx := b.wRowLoc
	if b.isDual32 {
		dIdx = kb.IAdd(kb.IMul(b.wHalf, b.c128), b.wRowLoc)
	}
	scBlkHalf := kb.Shr(b.lid, kb.C7)
	scRowM := kb.BitAnd(b.lid, kb.U32(mTile-1))
	scMLoc := kb.IAdd(b.mLocalBase, scRowM)
	scOk := kb.ULt(scMLoc, b.tokCnt)
	scRowBase := kb.IMul(kb.Select(scOk, kb.IAdd(b.outOff, scMLoc), kb.C0), b.nBlkX)
	isScLid := kb.ULt(b.lid, b.c128)

	issuePref := func(kBase ir.Val) moeDownPref {
		var p moeDownPref
		kBaseV4 := kb.Shr(kBase, kb.C4)
		p.x0 = kb.LoadVec4U32(xRowAddr[0], kBaseV4)
		p.x1 = kb.LoadVec4U32(xRowAddr[1], kBaseV4)
		if b.isIQ4 {
			blkIdx := kb.IAdd(kb.Shr(kBase, kb.C5), scBlkHalf)
			p.xSc = kb.Select(scOk, kb.LoadF32(b.xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
			uOff := kb.IAdd(kb.IMul(kb.Shr(kBase, kb.C6), c9), kb.Shl(b.wHalf, kb.C2))
			u0 := kb.LoadU32(b.wRowBase, uOff)
			u1 := kb.LoadU32(b.wRowBase, kb.IAdd(uOff, kb.C1))
			u2 := kb.LoadU32(b.wRowBase, kb.IAdd(uOff, kb.C2))
			u3 := kb.LoadU32(b.wRowBase, kb.IAdd(uOff, kb.C3))
			u4 := kb.LoadU32(b.wRowBase, kb.IAdd(uOff, kb.C4))
			p.wD = kb.Select(b.isFirstH, u0, kb.Shr(u0, b.c16))
			p.wQ[0] = kb.Select(b.isFirstH, kb.BitOr(kb.Shr(u0, b.c16), kb.Shl(u1, b.c16)), u1)
			p.wQ[1] = kb.Select(b.isFirstH, kb.BitOr(kb.Shr(u1, b.c16), kb.Shl(u2, b.c16)), u2)
			p.wQ[2] = kb.Select(b.isFirstH, kb.BitOr(kb.Shr(u2, b.c16), kb.Shl(u3, b.c16)), u3)
			p.wQ[3] = kb.Select(b.isFirstH, kb.BitOr(kb.Shr(u3, b.c16), kb.Shl(u4, b.c16)), u4)
		} else {
			blkIdx := kb.Shr(kBase, kb.C6)
			p.xSc = kb.Select(kb.LogAnd(isScLid, scOk), kb.LoadF32(b.xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
			pairU32 := kb.IMul(kb.Shr(blkIdx, kb.C1), c9)
			isOddBlk := kb.INe(kb.BitAnd(blkIdx, kb.C1), kb.C0)
			uOff := kb.Select(isOddBlk, kb.IAdd(pairU32, kb.Select(b.isFirstH, kb.C4, kb.C6)), kb.IAdd(pairU32, kb.Shl(b.wHalf, kb.C1)))
			u0 := kb.LoadU32(b.wRowBase, uOff)
			u1 := kb.LoadU32(b.wRowBase, kb.IAdd(uOff, kb.C1))
			u2 := kb.LoadU32(b.wRowBase, kb.IAdd(uOff, kb.C2))
			p.wD = kb.Select(isOddBlk, kb.Shr(u0, b.c16), u0)
			p.wQ[0] = kb.Select(isOddBlk, u1, kb.BitOr(kb.Shr(u0, b.c16), kb.Shl(u1, b.c16)))
			p.wQ[1] = kb.Select(isOddBlk, u2, kb.BitOr(kb.Shr(u1, b.c16), kb.Shl(u2, b.c16)))
		}
		return p
	}
	commitPref := func(p moeDownPref) {
		b.commitDownPref(p, isScLid, dIdx, smBaseX)
	}
	commitPref(issuePref(kb.C0))
	kb.WorkgroupBarrier()
	kb.ForU32(b.cKStep, b.K, b.cKStep, func(kNext ir.Val) {
		pref := issuePref(kNext)
		b.emitDownWMMA()
		kb.WorkgroupBarrier()
		commitPref(pref)
		kb.WorkgroupBarrier()
	})
	b.emitDownWMMA()
	kb.WorkgroupBarrier()
}

func (b *moeDownV2Builder) commitDownPref(p moeDownPref, isScLid, dIdx ir.Val, smBaseX [2]ir.Val) {
	kb := b.kb
	if b.isDual32 {
		kb.StoreShared(b.smemXSc, b.lid, p.xSc)
	} else {
		kb.If(isScLid, func() { kb.StoreShared(b.smemXSc, b.lid, p.xSc) })
	}
	xs := [2]ir.Val{p.x0, p.x1}
	for ri := range 2 {
		for wi := range uint32(4) {
			kb.StoreShared(b.smemA, kb.IAdd(smBaseX[ri], kb.U32(wi)), kb.Extract(xs[ri], wi))
		}
	}
	if b.isDual32 {
		kb.StoreShared(b.smemD, dIdx, kb.Select(b.wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0))
		for wi := range uint32(4) {
			qw := p.wQ[wi]
			var v [4]ir.Val
			for j := range uint32(4) {
				v[j] = kb.LoadShared(b.smemLut, kb.BitFieldUExtract(qw, kb.U32(j*8), kb.C8))
			}
			pLo := kb.BitOr(
				kb.BitOr(kb.BitAnd(v[0], b.cFF), kb.Shl(kb.BitAnd(v[1], b.cFF), kb.C8)),
				kb.BitOr(kb.Shl(kb.BitAnd(v[2], b.cFF), b.c16), kb.Shl(kb.BitAnd(v[3], b.cFF), b.c24)),
			)
			pHi := kb.BitOr(
				kb.BitOr(kb.Shr(v[0], kb.C8), kb.BitAnd(v[1], b.cFF00)),
				kb.BitOr(kb.Shl(kb.BitAnd(v[2], b.cFF00), kb.C8), kb.Shl(kb.BitAnd(v[3], b.cFF00), b.c16)),
			)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(wi)), pLo)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(4+wi)), pHi)
		}
		return
	}
	kb.If(b.isFirstH, func() {
		kb.StoreShared(b.smemD, b.wRowLoc, kb.Select(b.wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0))
	})
	for wIdx := range uint32(2) {
		qw := p.wQ[wIdx]
		for bi := range uint32(4) {
			b8 := kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(wIdx*4+bi)), kb.LoadShared(b.smemLut, b8))
		}
	}
}

func (b *moeDownV2Builder) emitLoopQ5_0() {
	kb := b.kb
	xRow32 := kb.Shr(b.lid, kb.C1)
	xHalf32 := kb.BitAnd(b.lid, kb.C1)
	smBaseX32 := kb.IAdd(kb.IMul(xRow32, b.cStride), kb.Shl(xHalf32, kb.C2))
	mLoc32 := kb.IAdd(b.mLocalBase, xRow32)
	mOk32 := kb.ULt(mLoc32, b.tokCnt)
	xRowBase32 := kb.IAdd(kb.IMul(kb.Select(mOk32, kb.IAdd(b.outOff, mLoc32), kb.C0), b.kDiv16), xHalf32)
	c11 := kb.U32(11)
	cS16 := kb.S32(16)
	nibShift := kb.Shl(b.wHalf, kb.C2)
	qhBase := kb.Shl(b.wHalf, kb.C4)

	kb.ForU32(kb.C0, b.K, b.cKStep, func(kBase ir.Val) {
		kBaseV4 := kb.Shr(kBase, kb.C4)
		blkIdx := kb.Shr(kBase, kb.C5)
		kb.If(kb.ULt(b.lid, b.c128), func() {
			mLoc := kb.IAdd(b.mLocalBase, b.lid)
			ok := kb.ULt(mLoc, b.tokCnt)
			rowSafe := kb.Select(ok, kb.IAdd(b.outOff, mLoc), kb.C0)
			sc := kb.Select(ok, kb.LoadF32(b.xScAddr, kb.IAdd(kb.IMul(rowSafe, b.nBlkX), blkIdx)), kb.CF0)
			kb.StoreShared(b.smemXSc, b.lid, sc)
		})
		xv := kb.LoadVec4U32(b.xS8Addr, kb.IAdd(xRowBase32, kBaseV4))
		for wi := range uint32(4) {
			w := kb.Select(mOk32, kb.Extract(xv, wi), kb.C0)
			kb.StoreShared(b.smemA, kb.IAdd(smBaseX32, kb.U32(wi)), w)
		}
		bOff16 := kb.IMul(blkIdx, c11)
		kb.If(b.isFirstH, func() {
			kb.StoreShared(b.smemD, b.wRowLoc, kb.Select(b.wRowOk, kb.UnpackFP16Low(kb.LoadU16(b.wRowBase, bOff16)), kb.CF0))
		})
		qh := kb.BitOr(kb.LoadU16(b.wRowBase, kb.IAdd(bOff16, kb.C1)), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(bOff16, kb.C2)), b.c16))
		for wi := range uint32(4) {
			qw := kb.BitOr(
				kb.LoadU16(b.wRowBase, kb.IAdd(bOff16, kb.U32(3+wi*2))),
				kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(bOff16, kb.U32(4+wi*2))), b.c16),
			)
			var sVals [4]ir.Val
			for j := range uint32(4) {
				lo := kb.BitFieldUExtract(qw, kb.IAdd(kb.U32(j*8), nibShift), kb.C4)
				hi := kb.Shl(kb.BitFieldUExtract(qh, kb.IAdd(qhBase, kb.U32(wi*4+j)), kb.C1), kb.C4)
				sVals[j] = kb.ISub(kb.BitcastS32(kb.BitOr(lo, hi)), cS16)
			}
			p := kb.Select(b.wRowOk, kb.Pack4S32ToS8U32(sVals[0], sVals[1], sVals[2], sVals[3]), kb.C0)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(wi)), p)
		}
		kb.WorkgroupBarrier()
		b.emitDownWMMA()
		kb.WorkgroupBarrier()
	})
}

func (b *moeDownV2Builder) emitEpilogue() {
	kb := b.kb
	nDiv8 := kb.Shr(b.N, kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	if b.isK64 {
		c66 := kb.U32(66)
		subNColU32 := kb.Shl(b.subN, kb.C4)
		colPair8 := kb.Shr(b.rnLane, kb.C1)
		subMR32 := kb.Shl(b.subM, kb.C4)
		stR0 := kb.Shr(b.lid, kb.C4)
		stC16 := kb.BitAnd(b.lid, b.c15)
		stCU32 := kb.Shl(stC16, kb.C2)
		colGlobV8 := kb.IAdd(kb.Shr(b.tileNBase, kb.C3), stC16)
		colOk := kb.ULt(colGlobV8, nDiv8)
		for hm := range uint32(4) {
			for hn := range uint32(2) {
				ci := hm*2 + hn
				colU32 := kb.IAdd(subNColU32, kb.IAdd(kb.U32(hn*8), colPair8))
				for eIdx := range uint32(8) {
					fv := kb.LoadLocal(b.accF32[ci][eIdx])
					pk := kb.PackHalf2x16(fv, kb.SubgroupShuffleXor(fv, kb.C1))
					kb.If(isEvenCol, func() {
						r32 := kb.IAdd(subMR32, kb.IAdd(b.rmBase, kb.U32(eIdx)))
						kb.StoreShared(b.smemA, kb.IAdd(kb.IMul(r32, c66), colU32), pk)
					})
				}
			}
			kb.WorkgroupBarrier()
			for sM := range uint32(2) {
				rBuf := kb.IAdd(kb.U32(sM*16), stR0)
				mSub := kb.Shr(rBuf, kb.C4)
				rIn16 := kb.BitAnd(rBuf, b.c15)
				mLoc := kb.IAdd(b.mLocalBase, kb.IAdd(kb.Shl(mSub, kb.C6), kb.IAdd(kb.U32(hm*16), rIn16)))
				kb.If(kb.LogAnd(kb.ULt(mLoc, b.tokCnt), colOk), func() {
					sBase := kb.IAdd(kb.IMul(rBuf, c66), stCU32)
					v4 := kb.ConstructVec4U32(
						kb.LoadShared(b.smemA, sBase),
						kb.LoadShared(b.smemA, kb.IAdd(sBase, kb.C1)),
						kb.LoadShared(b.smemA, kb.IAdd(sBase, kb.C2)),
						kb.LoadShared(b.smemA, kb.IAdd(sBase, kb.C3)),
					)
					kb.StoreVec4U32NT(b.outF16Addr, kb.IAdd(kb.IMul(kb.IAdd(b.outOff, mLoc), nDiv8), colGlobV8), v4)
				})
			}
			if hm < 3 {
				kb.WorkgroupBarrier()
			}
		}
		return
	}
	subNGlob := kb.IAdd(b.tileNBase, b.subNBase)
	colPair := kb.Shr(b.rnLane, kb.C1)
	waveSBase := kb.Shl(b.subID, kb.C7)
	stRow := kb.Shr(b.lane, kb.C1)
	stHalf := kb.BitAnd(b.lane, kb.C1)
	stBase := kb.IAdd(waveSBase, kb.IAdd(kb.Shl(stRow, kb.C3), kb.Shl(stHalf, kb.C2)))
	for hm := range uint32(4) {
		mLoc := kb.IAdd(b.mLocalBase, kb.IAdd(b.subMBase, kb.IAdd(kb.U32(hm*16), stRow)))
		mOk := kb.ULt(mLoc, b.tokCnt)
		for hn := range uint32(2) {
			ci := hm*2 + hn
			for eIdx := range uint32(8) {
				fv := kb.LoadLocal(b.accF32[ci][eIdx])
				pk := kb.PackHalf2x16(fv, kb.SubgroupShuffleXor(fv, kb.C1))
				kb.If(isEvenCol, func() {
					row16 := kb.IAdd(b.rmBase, kb.U32(eIdx))
					kb.StoreShared(b.smemA, kb.IAdd(waveSBase, kb.IAdd(kb.Shl(row16, kb.C3), colPair)), pk)
				})
			}
			kb.SubgroupBarrier()
			colGlob := kb.IAdd(subNGlob, kb.IAdd(kb.U32(hn*16), kb.Shl(stHalf, kb.C3)))
			kb.If(kb.LogAnd(mOk, kb.ULt(colGlob, b.N)), func() {
				v4 := kb.ConstructVec4U32(
					kb.LoadShared(b.smemA, stBase),
					kb.LoadShared(b.smemA, kb.IAdd(stBase, kb.C1)),
					kb.LoadShared(b.smemA, kb.IAdd(stBase, kb.C2)),
					kb.LoadShared(b.smemA, kb.IAdd(stBase, kb.C3)),
				)
				kb.StoreVec4U32NT(b.outF16Addr, kb.IAdd(kb.IMul(kb.IAdd(b.outOff, mLoc), nDiv8), kb.Shr(colGlob, kb.C3)), v4)
			})
			kb.SubgroupBarrier()
		}
	}
}

// MoEWaveReduceF16Q16Spec fuses MoEWaveReduceF16 + per-32-col signed 15-bit Q16 compression.
// Grid = (ceil(Cols/1280) = 2, UCount, 1), localX = 160.
func MoEWaveReduceF16Q16Spec() rdna4.KernelSpec {
	return BuildMoEWaveReduceF16Q16RawSpec()
}

func moeWaveReduceF16Q16IRSpec() rdna4.KernelSpec {
	const localX = 160
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68}
	kb := NewKB("MoEWaveReduceF16Q16", localX, pcTypes, pcOffs)

	d8 := kb.GIdX()
	u := kb.WGIdY()
	lane := kb.SubLane()
	uCount := kb.ArgU32(7)
	cols := kb.ArgU32(8)
	flags := kb.ArgU32(9)
	colsV8 := kb.Shr(cols, kb.C3)
	colsV4 := kb.Shr(cols, kb.C2)
	nGroups := kb.Shr(cols, kb.C5)

	kb.If(kb.LogAnd(kb.ULt(u, uCount), kb.ULt(d8, colsV8)), func() {
		srcAddr := kb.ArgU64(0)
		dstAddr := kb.ArgU64(1)
		tokOffAddr := kb.ArgU64(2)
		rowAddr := kb.ArgU64(3)
		wtAddr := kb.ArgU64(4)

		u2 := kb.Shl(u, kb.C1)
		tok := kb.LoadU32(tokOffAddr, u2)
		packed := kb.LoadU32(tokOffAddr, kb.IAdd(u2, kb.C1))
		start := kb.Shr(packed, kb.C5)
		cnt := kb.BitAnd(packed, kb.U32(31))
		end := kb.IAdd(start, cnt)

		dstIdx0 := kb.IAdd(kb.IMul(tok, colsV4), kb.Shl(d8, kb.C1))
		dstIdx1 := kb.IAdd(dstIdx0, kb.C1)
		v0 := kb.LoadVec4F32NT(dstAddr, dstIdx0)
		v1 := kb.LoadVec4F32NT(dstAddr, dstIdx1)
		initAccs := []ir.Val{
			kb.Extract(v0, 0), kb.Extract(v0, 1), kb.Extract(v0, 2), kb.Extract(v0, 3),
			kb.Extract(v1, 0), kb.Extract(v1, 1), kb.Extract(v1, 2), kb.Extract(v1, 3),
		}
		finalAccs := kb.ForU32AccumN(start, end, kb.C1, initAccs, func(k ir.Val, accs []ir.Val) []ir.Val {
			row := kb.LoadU32(rowAddr, k)
			wt := kb.LoadF32(wtAddr, k)
			sv := kb.LoadVec4U32NT(srcAddr, kb.IAdd(kb.IMul(row, colsV8), d8))
			out := make([]ir.Val, 8)
			for wi := range uint32(4) {
				pk := kb.Extract(sv, wi)
				out[wi*2+0] = kb.FMA(wt, kb.UnpackFP16Low(pk), accs[wi*2+0])
				out[wi*2+1] = kb.FMA(wt, kb.UnpackFP16High(pk), accs[wi*2+1])
			}
			return out
		})

		isQ16 := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
		kb.IfElse(isQ16, func() {
			dmQ16Addr := kb.ArgU64(5)
			dmQ16ScAddr := kb.ArgU64(6)

			cfMax := kb.F32(32767.0)
			cfMin := kb.F32(-32767.0)
			cfInvMax := kb.F32(1.0 / 32767.0)
			cfTiny := kb.F32(1e-30)
			cFFFF := kb.U32(0xFFFF)

			mLoc := kb.FMax(kb.FMax(kb.FAbs(finalAccs[0]), kb.FAbs(finalAccs[1])), kb.FMax(kb.FAbs(finalAccs[2]), kb.FAbs(finalAccs[3])))
			mLoc2 := kb.FMax(kb.FMax(kb.FAbs(finalAccs[4]), kb.FAbs(finalAccs[5])), kb.FMax(kb.FAbs(finalAccs[6]), kb.FAbs(finalAccs[7])))
			mLoc = kb.FMax(mLoc, mLoc2)
			m1 := kb.FMax(mLoc, kb.SubgroupShuffleXor(mLoc, kb.C1))
			maxAbs := kb.FMax(m1, kb.SubgroupShuffleXor(m1, kb.C2))

			sc := kb.FMul(maxAbs, cfInvMax)
			invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax, maxAbs), kb.CF0)

			kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
				kb.StoreF32NT(dmQ16ScAddr, kb.IAdd(kb.IMul(tok, nGroups), kb.Shr(d8, kb.C2)), sc)
			})
			toU16 := func(v ir.Val) ir.Val {
				qf := kb.FClamp(kb.Rndne(kb.FMul(v, invSc)), cfMin, cfMax)
				return kb.BitAnd(kb.BitcastU32(kb.F32ToS32(qf)), cFFFF)
			}
			var pk [4]ir.Val
			for wi := range 4 {
				pk[wi] = kb.BitOr(toU16(finalAccs[wi*2+0]), kb.Shl(toU16(finalAccs[wi*2+1]), kb.C16))
			}
			kb.StoreVec4U32NT(dmQ16Addr, kb.IAdd(kb.IMul(tok, colsV8), d8), kb.ConstructVec4U32(pk[0], pk[1], pk[2], pk[3]))
		}, func() {
			kb.StoreVec4F32(dstAddr, dstIdx0, kb.ConstructVec4F32(finalAccs[0], finalAccs[1], finalAccs[2], finalAccs[3]))
			kb.StoreVec4F32(dstAddr, dstIdx1, kb.ConstructVec4F32(finalAccs[4], finalAccs[5], finalAccs[6], finalAccs[7]))
		})
	})
	return kb.Build()
}

// PrefillRouterTop10Spec computes exact Top-10 expert IDs + normalized softmax weights across 512 experts.
// Grid = (T, 1, 1), localX = 128.
func PrefillRouterTop10Spec() rdna4.KernelSpec {
	kb := NewKB("PrefillRouterTop10", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 28})
	smemVal := kb.DeclareSharedF32(4)
	smemID := kb.DeclareSharedU32(4)
	smemTopV := kb.DeclareSharedF32(10)

	var vLog [4]ir.LocalVar
	for j := range 4 {
		vLog[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	tok := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	T := kb.ArgU32(3)

	kb.If(kb.ULt(tok, T), func() {
		logAddr := kb.ArgU64(0)
		outEIDAddr := kb.ArgU64(1)
		outWtAddr := kb.ArgU64(2)

		c10 := kb.U32(10)
		c128 := kb.U32(128)
		cMaxU32 := kb.U32(0xFFFFFFFF)
		cfNegInf := kb.F32(-3.4028234e38)

		lv4 := kb.LoadVec4F32(logAddr, kb.IAdd(kb.IMul(tok, c128), lid))
		for j := range uint32(4) {
			kb.StoreLocal(vLog[j], kb.Extract(lv4, j))
		}
		eidBase := kb.Shl(lid, kb.C2)

		for k := range uint32(10) {
			ck := kb.U32(k)
			bestV := kb.LoadLocal(vLog[0])
			bestID := eidBase
			for j := uint32(1); j < 4; j++ {
				vj := kb.LoadLocal(vLog[j])
				gt := kb.FGt(vj, bestV)
				bestV = kb.Select(gt, vj, bestV)
				bestID = kb.Select(gt, kb.IAdd(eidBase, kb.U32(j)), bestID)
			}
			wMax := kb.SubgroupFMax(bestV)
			isTied := kb.FEq(bestV, wMax)
			wMinID := kb.SubgroupUMin(kb.Select(isTied, bestID, cMaxU32))
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smemVal, subID, wMax)
				kb.StoreShared(smemID, subID, wMinID)
			})
			kb.WorkgroupBarrier()

			gV := kb.LoadShared(smemVal, kb.C0)
			gID := kb.LoadShared(smemID, kb.C0)
			for s := uint32(1); s < 4; s++ {
				cs := kb.U32(s)
				sv := kb.LoadShared(smemVal, cs)
				sid := kb.LoadShared(smemID, cs)
				better := kb.LogOr(kb.FGt(sv, gV), kb.LogAnd(kb.FEq(sv, gV), kb.ULt(sid, gID)))
				gV = kb.Select(better, sv, gV)
				gID = kb.Select(better, sid, gID)
			}
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreShared(smemTopV, ck, gV)
				kb.StoreU32(outEIDAddr, kb.IAdd(kb.IMul(tok, c10), ck), gID)
			})
			for j := range uint32(4) {
				cur := kb.LoadLocal(vLog[j])
				isWin := kb.IEq(kb.IAdd(eidBase, kb.U32(j)), gID)
				kb.StoreLocal(vLog[j], kb.Select(isWin, cfNegInf, cur))
			}
			kb.WorkgroupBarrier()
		}

		kb.If(kb.IEq(subID, kb.C0), func() {
			in10 := kb.ULt(lane, c10)
			lSafe := kb.Select(in10, lane, kb.C0)
			maxR := kb.LoadShared(smemTopV, kb.C0)
			ev := kb.Select(in10, kb.Exp(kb.FSub(kb.LoadShared(smemTopV, lSafe), maxR)), kb.CF0)
			sumE := kb.SubgroupFAdd(ev)
			kb.If(in10, func() {
				kb.StoreF32(outWtAddr, kb.IAdd(kb.IMul(tok, c10), lane), kb.FDiv(ev, sumE))
			})
		})
	})
	return kb.Build()
}

// PrefillPLEPrepSpec executes Stage 1 of parallel Layer-1 PLE across all (4 streams x T tokens).
// Grid = (4, T, 1), localX = 256. Uses PLEBatchPushConst.
func PrefillPLEPrepSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKB("PrefillPLEPrep", 256, pcTypes, pcOffs)
	smemRed := kb.DeclareSharedF32(8)

	var regR [10]ir.LocalVar
	var regK [10]ir.LocalVar
	for i := range 10 {
		regR[i] = kb.DeclareLocal(ir.TF32, kb.CF0)
		regK[i] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	c := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	batchT := kb.ArgU32(9)

	kb.If(kb.ULt(t, batchT), func() {
		rAddr := kb.ArgU64(0)
		keyAddr := kb.ArgU64(1)
		valAddr := kb.ArgU64(2)
		nKeyAddr := kb.ArgU64(3)
		nQAddr := kb.ArgU64(4)
		nConvAddr := kb.ArgU64(5)
		pendAddr := kb.ArgU64(8)

		c2560 := kb.U32(2560)
		c10240 := kb.U32(10240)
		cfInv2560 := kb.F32(1.0 / 2560.0)
		cfInvSqrt2560 := kb.F32(0.01976423537605237)
		cfEps := kb.F32(1e-6)
		cOff := kb.IMul(c, c2560)
		tcOff := kb.IAdd(kb.IMul(t, c10240), cOff)
		t2560 := kb.IMul(t, c2560)

		wgSum := func(part ir.Val) ir.Val {
			s := kb.SubgroupFAdd(part)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, s) })
			kb.WorkgroupBarrier()
			tot := kb.LoadShared(smemRed, kb.C0)
			for i := uint32(1); i < 8; i++ {
				tot = kb.FAdd(tot, kb.LoadShared(smemRed, kb.U32(i)))
			}
			kb.WorkgroupBarrier()
			return tot
		}

		sqR := kb.CF0
		sqK := kb.CF0
		for it := range uint32(10) {
			d := kb.IAdd(lid, kb.U32(it*256))
			idx := kb.IAdd(tcOff, d)
			rv := kb.LoadF32(rAddr, idx)
			kv := kb.LoadF32(keyAddr, idx)
			kb.StoreLocal(regR[it], rv)
			kb.StoreLocal(regK[it], kv)
			sqR = kb.FMA(rv, rv, sqR)
			sqK = kb.FMA(kv, kv, sqK)
		}
		invR := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqR), cfInv2560), cfEps)))
		invK := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqK), cfInv2560), cfEps)))

		dotP := kb.CF0
		for it := range uint32(10) {
			d := kb.IAdd(lid, kb.U32(it*256))
			ch := kb.IAdd(cOff, d)
			dotP = kb.FMA(
				kb.FMul(kb.FMul(kb.LoadLocal(regK[it]), invK), kb.LoadF32(nKeyAddr, ch)),
				kb.FMul(kb.FMul(kb.LoadLocal(regR[it]), invR), kb.LoadF32(nQAddr, ch)),
				dotP,
			)
		}
		sc := kb.FMul(wgSum(dotP), cfInvSqrt2560)
		ssAbs := kb.Sqrt(kb.FMax(kb.FAbs(sc), cfEps))
		g := kb.Sigmoid(kb.Select(kb.FLt(sc, kb.CF0), kb.FNeg(ssAbs), ssAbs))

		sqG := kb.CF0
		for it := range uint32(10) {
			d := kb.IAdd(lid, kb.U32(it*256))
			gv := kb.FMul(kb.LoadF32(valAddr, kb.IAdd(t2560, d)), g)
			kb.StoreLocal(regK[it], gv)
			sqG = kb.FMA(gv, gv, sqG)
			kb.StoreF32(rAddr, kb.IAdd(tcOff, d), kb.FAdd(kb.LoadLocal(regR[it]), gv))
		}
		invG := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqG), cfInv2560), cfEps)))

		for it := range uint32(10) {
			d := kb.IAdd(lid, kb.U32(it*256))
			ch := kb.IAdd(cOff, d)
			normed := kb.FMul(kb.FMul(kb.LoadLocal(regK[it]), invG), kb.LoadF32(nConvAddr, ch))
			kb.StoreF32(pendAddr, kb.IAdd(tcOff, d), normed)
		}
	})
	return kb.Build()
}

// PrefillPLEConvAddSpec executes Stage 2 of parallel Layer-1 PLE: dilated depthwise Conv1D (taps 0,3,6,9) + SiLU.
// Grid = (10240/128 = 80, T, 1), localX = 128. Uses PLEBatchPushConst.
func PrefillPLEConvAddSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKB("PrefillPLEConvAdd", 128, pcTypes, pcOffs)

	ch := kb.GIdX()
	t := kb.WGIdY()
	batchT := kb.ArgU32(9)
	c10240 := kb.U32(10240)
	c9 := kb.U32(9)

	kb.If(kb.LogAnd(kb.ULt(ch, c10240), kb.ULt(t, batchT)), func() {
		rAddr := kb.ArgU64(0)
		convWAddr := kb.ArgU64(6)
		histAddr := kb.ArgU64(7)
		pendAddr := kb.ArgU64(8)

		loadTap := func(tapOff ir.Val) ir.Val {
			idx := kb.IAdd(t, tapOff)
			isHist := kb.ULt(idx, c9)
			hIdx := kb.Select(isHist, idx, kb.C0)
			pIdx := kb.Select(isHist, kb.C0, kb.ISub(idx, c9))
			hVal := kb.LoadF32(histAddr, kb.IAdd(kb.IMul(hIdx, c10240), ch))
			pVal := kb.LoadF32(pendAddr, kb.IAdd(kb.IMul(pIdx, c10240), ch))
			return kb.Select(isHist, hVal, pVal)
		}
		t10240 := kb.IMul(t, c10240)
		wb := kb.Shl(ch, kb.C2)
		conv := kb.FMul(kb.LoadF32(convWAddr, wb), loadTap(kb.C0))
		conv = kb.FMA(kb.LoadF32(convWAddr, kb.IAdd(wb, kb.C1)), loadTap(kb.C3), conv)
		conv = kb.FMA(kb.LoadF32(convWAddr, kb.IAdd(wb, kb.C2)), loadTap(kb.C6), conv)
		conv = kb.FMA(kb.LoadF32(convWAddr, kb.IAdd(wb, kb.C3)), kb.LoadF32(pendAddr, kb.IAdd(t10240, ch)), conv)
		rIdx := kb.IAdd(t10240, ch)
		kb.StoreF32(rAddr, rIdx, kb.FAdd(kb.LoadF32(rAddr, rIdx), kb.SiLU(conv)))
	})
	return kb.Build()
}
