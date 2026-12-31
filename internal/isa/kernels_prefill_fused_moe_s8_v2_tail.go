package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// MoEDownTailNTile returns the N-tile width for GroupedFusedMoEDownS8V2TailSpec(dType).
func MoEDownTailNTile(dType gguf.TensorType) uint32 {
	if dType == gguf.TypeIQ4_NL || dType == gguf.TypeQ5_0 {
		return 128
	}
	return 256
}

// GroupedFusedMoEGateUpS8V2TailSpec builds the M64 x N128 tail-tile Grouped Fused MoE GateUp kernel.
// Grid = (N/128, TotalMTiles, 1), localX = 256. Uses GroupedFusedMoEV2PushConst.
func GroupedFusedMoEGateUpS8V2TailSpec(gType gguf.TensorType, quantBlk int) rdna4.KernelSpec {
	if gType == gguf.TypeIQ2_S || gType == gguf.TypeIQ2_XXS {
		return BuildGroupedFusedMoEGateUpRawSpec(gType, quantBlk, 64)
	}
	var b moeGateUpTailBuilder
	b.init(gType, quantBlk)
	b.loadLUTs()
	b.kb.If(b.kb.ULt(b.wgM, b.totalMTiles), func() {
		b.emitSetupCoords()
		b.emitOuterLoop()
		b.emitEpilogue()
	})
	return b.kb.Build()
}

type moeGateUpTailMeta struct {
	blkAddr, isOdd, iq2sQh0, iq2sQh1, iq2sSc0, iq2sSc1 ir.Val
}

type moeGateUpTailBuilder struct {
	kb       *KB
	gType    gguf.TensorType
	quantBlk int

	c15, c16, c17, c18, c19, c20, c24, c33, c41   ir.Val
	c64, c127, c128, c256, c2048, cFF, c0F        ir.Val
	smemA, smemB, smemTok, smemXSc, smemD         ir.SharedArray
	smemGrid, smemSigns                           ir.SharedArray
	accF32                                        [8][8]ir.LocalVar
	vCS32                                         [8]ir.LocalVar
	jobsAddr, tileMapAddr, xS8Addr, xScAddr       ir.Val
	bucketIdxAddr, outS8Addr, outScAddr           ir.Val
	lutAddr, lut2Addr, N, K, totalMTiles          ir.Val
	wgN, wgM, lid, lane, subID, subIsUp, subN     ir.Val
	mLocalBase, tokCnt, outOff, tileNBase         ir.Val
	smBaseX, xRowAddr, wRowMerged, wRowOk, wSmOff ir.Val
	wRowBase, subBBase, subBOff, outerStep        ir.Val
	rnLane, rmBase, isScLid, scMOk, scRowBase     ir.Val
	c00FF00FF, cFF00FF00, c00100010, c00204081    ir.Val
	c01010101, cfFourThirds, c9                   ir.Val
}

func (b *moeGateUpTailBuilder) init(gType gguf.TensorType, quantBlk int) {
	const localX = 256
	const mTile = 64
	b.gType = gType
	b.quantBlk = quantBlk
	name := fmt.Sprintf("GroupedFusedMoEGateUpS8V2Tail_%s_q%d", gType.String(), quantBlk)
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb
	b.c15 = kb.U32(15)
	b.c16 = kb.C16
	b.c17 = kb.U32(17)
	b.c18 = kb.U32(18)
	b.c19 = kb.U32(19)
	b.c20 = kb.U32(20)
	b.c24 = kb.U32(24)
	b.c33 = kb.U32(33)
	b.c41 = kb.U32(41)
	b.c64 = kb.U32(64)
	b.c127 = kb.U32(127)
	b.c128 = kb.U32(128)
	b.c256 = kb.U32(256)
	b.c2048 = kb.U32(2048)
	b.cFF = kb.U32(0xFF)
	b.c0F = kb.U32(0x0F)
	b.smemA = kb.DeclareSharedU32(mTile * 18)
	b.smemB = kb.DeclareSharedU32(256 * 18)
	b.smemTok = kb.DeclareSharedU32(mTile)
	b.smemXSc = kb.DeclareSharedF32(mTile)
	b.smemD = kb.DeclareSharedF32(256)
	switch gType {
	case gguf.TypeIQ2_S:
		b.smemGrid = kb.DeclareSharedVec2U32(1024)
	case gguf.TypeIQ2_XXS:
		b.smemGrid = kb.DeclareSharedVec2U32(256)
		b.smemSigns = kb.DeclareSharedU32(32)
	case gguf.TypeQ2_0:
		b.smemGrid = kb.DeclareSharedU32(256)
	default:
		panic(fmt.Sprintf("GroupedFusedMoEGateUpS8V2TailSpec: unsupported type %s", gType))
	}
	for ti := range 8 {
		for e := range 8 {
			b.accF32[ti][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	for ti := range 8 {
		b.vCS32[ti] = kb.DeclareLocal(ir.TMatC_S32, kb.WMMAZero(ir.TMatC_S32))
	}
	b.jobsAddr = kb.ArgU64(0)
	b.tileMapAddr = kb.ArgU64(1)
	b.xS8Addr = kb.ArgU64(2)
	b.xScAddr = kb.ArgU64(3)
	b.bucketIdxAddr = kb.ArgU64(4)
	b.outS8Addr = kb.ArgU64(5)
	b.outScAddr = kb.ArgU64(6)
	b.lutAddr = kb.ArgU64(7)
	b.lut2Addr = kb.ArgU64(8)
	b.N = kb.ArgU32(9)
	b.K = kb.ArgU32(10)
	b.totalMTiles = kb.ArgU32(11)
	b.wgN = kb.WGIdX()
	b.wgM = kb.WGIdY()
	b.lid = kb.LocalIdx()
	b.lane = kb.SubLane()
	b.subID = kb.Shr(b.lid, kb.C5)
	b.subIsUp = kb.Shr(b.subID, kb.C2)
	b.subN = kb.BitAnd(b.subID, kb.C3)
}

func (b *moeGateUpTailBuilder) loadLUTs() {
	kb := b.kb
	switch b.gType {
	case gguf.TypeIQ2_S:
		for i := range uint32(2) {
			v4Idx := kb.IAdd(b.lid, kb.U32(i*256))
			gv := kb.LoadVec4U32(b.lutAddr, v4Idx)
			v20 := kb.ConstructVec2U32(kb.Extract(gv, 0), kb.Extract(gv, 1))
			v21 := kb.ConstructVec2U32(kb.Extract(gv, 2), kb.Extract(gv, 3))
			smBase := kb.Shl(v4Idx, kb.C1)
			kb.StoreShared(b.smemGrid, smBase, v20)
			kb.StoreShared(b.smemGrid, kb.IAdd(smBase, kb.C1), v21)
		}
		kb.WorkgroupBarrier()
	case gguf.TypeIQ2_XXS:
		v2 := kb.ConstructVec2U32(kb.LoadU32(b.lutAddr, kb.Shl(b.lid, kb.C1)), kb.LoadU32(b.lutAddr, kb.IAdd(kb.Shl(b.lid, kb.C1), kb.C1)))
		kb.StoreShared(b.smemGrid, b.lid, v2)
		kb.If(kb.ULt(b.lid, kb.C32), func() {
			kb.StoreShared(b.smemSigns, b.lid, kb.LoadU32(b.lut2Addr, b.lid))
		})
		kb.WorkgroupBarrier()
	case gguf.TypeQ2_0:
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
		kb.StoreShared(b.smemGrid, b.lid, pk)
		kb.WorkgroupBarrier()
	}
}

func (b *moeGateUpTailBuilder) emitSetupCoords() {
	kb := b.kb
	jobIdx := kb.LoadU32(b.tileMapAddr, kb.Shl(b.wgM, kb.C1))
	b.mLocalBase = kb.LoadU32(b.tileMapAddr, kb.IAdd(kb.Shl(b.wgM, kb.C1), kb.C1))
	jobBase := kb.IAddU64(b.jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
	bdaGate := kb.LoadU64(jobBase, kb.C0)
	bdaUp := kb.LoadU64(jobBase, kb.C1)
	tokOff := kb.LoadU32(jobBase, kb.C6)
	b.tokCnt = kb.LoadU32(jobBase, kb.C7)
	b.outOff = kb.LoadU32(jobBase, kb.C8)

	kb.If(kb.ULt(b.lid, b.c64), func() {
		mLoc := kb.IAdd(b.mLocalBase, b.lid)
		mSafe := kb.Select(kb.ULt(mLoc, b.tokCnt), mLoc, kb.C0)
		kb.StoreShared(b.smemTok, b.lid, kb.LoadU32(b.bucketIdxAddr, kb.IAdd(tokOff, mSafe)))
	})
	kb.WorkgroupBarrier()

	b.tileNBase = kb.IMul(b.wgN, b.c128)
	kDiv16 := kb.Shr(b.K, kb.C4)
	nBlk256 := kb.Shr(b.K, kb.C8)
	ldRow0 := kb.Shr(b.lid, kb.C2)
	ldColV4 := kb.BitAnd(b.lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)
	b.smBaseX = kb.IAdd(kb.IMul(ldRow0, b.c18), ldColU32)
	srcTokX := kb.LoadShared(b.smemTok, ldRow0)
	v4OffX := kb.IAdd(kb.IMul(srcTokX, kDiv16), ldColV4)
	b.xRowAddr = kb.IAddU64(b.xS8Addr, kb.IMulU64(kb.U32ToU64(v4OffX), kb.U64(16)))

	b.wRowMerged = b.lid
	wIsUpDec := kb.UGe(b.wRowMerged, b.c128)
	wRowLoc := kb.BitAnd(b.wRowMerged, b.c127)
	wRowGlob := kb.IAdd(b.tileNBase, wRowLoc)
	b.wRowOk = kb.ULt(wRowGlob, b.N)
	wRowSafe := kb.Select(b.wRowOk, wRowGlob, kb.C0)
	wMatAddr := kb.Select(wIsUpDec, bdaUp, bdaGate)
	b.wSmOff = kb.IMul(b.wRowMerged, b.c18)
	var rowBytes ir.Val
	switch b.gType {
	case gguf.TypeIQ2_S:
		rowBytes = kb.IMul(kb.Shr(b.K, kb.C8), kb.U32(82))
	case gguf.TypeIQ2_XXS:
		rowBytes = kb.IMul(kb.Shr(b.K, kb.C8), kb.U32(66))
	case gguf.TypeQ2_0:
		rowBytes = kb.IMul(kb.Shr(b.K, kb.C6), kb.U32(18))
	}
	b.wRowBase = kb.IAddU64(wMatAddr, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))
	b.subBBase = kb.IAdd(kb.Shl(b.subIsUp, kb.C7), kb.Shl(b.subN, kb.C5))
	b.subBOff = kb.IMul(b.subBBase, b.c18)
	b.outerStep = b.c256
	if b.gType == gguf.TypeQ2_0 {
		b.outerStep = b.c64
	}
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
	b.isScLid = kb.ULt(b.lid, b.c64)
	scMLoc := kb.IAdd(b.mLocalBase, kb.Select(b.isScLid, b.lid, kb.C0))
	b.scMOk = kb.ULt(scMLoc, b.tokCnt)
	b.scRowBase = kb.IMul(kb.LoadShared(b.smemTok, kb.Select(b.isScLid, b.lid, kb.C0)), nBlk256)
	b.c00FF00FF = kb.U32(0x00FF00FF)
	b.cFF00FF00 = kb.U32(0xFF00FF00)
	b.c00100010 = kb.U32(0x00100010)
	b.c00204081 = kb.U32(0x00204081)
	b.c01010101 = kb.U32(0x01010101)
	b.cfFourThirds = kb.F32(4.0 / 3.0)
	b.c9 = kb.U32(9)
}

func (b *moeGateUpTailBuilder) emitSWAR4(gw, sc3, s4 ir.Val) ir.Val {
	kb := b.kb
	even := kb.BitAnd(gw, b.c00FF00FF)
	odd := kb.BitAnd(kb.Shr(gw, kb.C8), b.c00FF00FF)
	pE := kb.BitAnd(kb.Shr(kb.IAdd(kb.IMul(even, sc3), b.c00100010), kb.C5), b.c00FF00FF)
	pO := kb.BitAnd(kb.Shl(kb.IAdd(kb.IMul(odd, sc3), b.c00100010), kb.C3), b.cFF00FF00)
	p := kb.BitOr(pE, pO)
	t := kb.BitAnd(kb.IMul(s4, b.c00204081), b.c01010101)
	mask := kb.ISub(kb.Shl(t, kb.C8), t)
	return kb.IAdd(kb.BitXor(p, mask), t)
}

func (b *moeGateUpTailBuilder) loadMeta(kOuter ir.Val) moeGateUpTailMeta {
	kb := b.kb
	var m moeGateUpTailMeta
	b256 := kb.Shr(kOuter, kb.C8)
	kb.If(b.isScLid, func() {
		sc := kb.Select(b.scMOk, kb.LoadF32(b.xScAddr, kb.IAdd(b.scRowBase, b256)), kb.CF0)
		kb.StoreShared(b.smemXSc, b.lid, sc)
	})
	switch b.gType {
	case gguf.TypeIQ2_S:
		pairU32 := kb.IMul(kb.Shr(b256, kb.C1), b.c41)
		m.isOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
		m.blkAddr = kb.IAddU64(b.wRowBase, kb.IMulU64(kb.U32ToU64(kb.IAdd(pairU32, kb.Select(m.isOdd, b.c20, kb.C0))), kb.U64(4)))
		dWord := kb.LoadU32(m.blkAddr, kb.C0)
		dVal := kb.FMul(kb.UnpackFP16Low(kb.Select(m.isOdd, kb.Shr(dWord, b.c16), dWord)), b.cfFourThirds)
		kb.StoreShared(b.smemD, b.wRowMerged, kb.Select(b.wRowOk, dVal, kb.CF0))
		a16, a17, a18, a19, a20 := kb.LoadU32(m.blkAddr, b.c16), kb.LoadU32(m.blkAddr, b.c17), kb.LoadU32(m.blkAddr, b.c18), kb.LoadU32(m.blkAddr, b.c19), kb.LoadU32(m.blkAddr, b.c20)
		m.iq2sQh0 = kb.Select(m.isOdd, a17, kb.BitOr(kb.Shr(a16, b.c16), kb.Shl(a17, b.c16)))
		m.iq2sQh1 = kb.Select(m.isOdd, a18, kb.BitOr(kb.Shr(a17, b.c16), kb.Shl(a18, b.c16)))
		m.iq2sSc0 = kb.Select(m.isOdd, a19, kb.BitOr(kb.Shr(a18, b.c16), kb.Shl(a19, b.c16)))
		m.iq2sSc1 = kb.Select(m.isOdd, a20, kb.BitOr(kb.Shr(a19, b.c16), kb.Shl(a20, b.c16)))
	case gguf.TypeIQ2_XXS:
		pairU32 := kb.IMul(kb.Shr(b256, kb.C1), b.c33)
		m.isOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
		m.blkAddr = kb.IAddU64(b.wRowBase, kb.IMulU64(kb.U32ToU64(kb.IAdd(pairU32, kb.Select(m.isOdd, b.c16, kb.C0))), kb.U64(4)))
		dWord := kb.LoadU32(m.blkAddr, kb.C0)
		dVal := kb.FMul(kb.UnpackFP16Low(kb.Select(m.isOdd, kb.Shr(dWord, b.c16), dWord)), b.cfFourThirds)
		kb.StoreShared(b.smemD, b.wRowMerged, kb.Select(b.wRowOk, dVal, kb.CF0))
	case gguf.TypeQ2_0:
		dVal := kb.UnpackFP16Low(kb.LoadU16(b.wRowBase, kb.IMul(kb.Shr(kOuter, kb.C6), b.c9)))
		kb.StoreShared(b.smemD, b.wRowMerged, kb.Select(b.wRowOk, dVal, kb.CF0))
	}
	return m
}

func (b *moeGateUpTailBuilder) decodeSub(m moeGateUpTailMeta, subOff, kBase ir.Val) {
	switch b.gType {
	case gguf.TypeIQ2_S:
		b.decodeIQ2S(m, subOff)
	case gguf.TypeIQ2_XXS:
		b.decodeIQ2XXS(m, subOff)
	case gguf.TypeQ2_0:
		b.decodeQ2_0(kBase)
	}
}

func (b *moeGateUpTailBuilder) decodeIQ2S(m moeGateUpTailMeta, subOff ir.Val) {
	kb := b.kb
	subIdx := kb.Shr(subOff, kb.C6)
	isLoHalf := kb.ULt(subIdx, kb.C2)
	sh16 := kb.Shl(kb.BitAnd(subIdx, kb.C1), kb.C4)
	qh16 := kb.BitFieldUExtract(kb.Select(isLoHalf, m.iq2sQh0, m.iq2sQh1), sh16, b.c16)
	sc16 := kb.BitFieldUExtract(kb.Select(isLoHalf, m.iq2sSc0, m.iq2sSc1), sh16, b.c16)
	ibBase := kb.Shl(subIdx, kb.C1)
	q0, q1, q2 := kb.LoadU32(m.blkAddr, ibBase), kb.LoadU32(m.blkAddr, kb.IAdd(ibBase, kb.C1)), kb.LoadU32(m.blkAddr, kb.IAdd(ibBase, kb.C2))
	sBase := kb.IAdd(kb.C8, ibBase)
	s0, s1, s2 := kb.LoadU32(m.blkAddr, sBase), kb.LoadU32(m.blkAddr, kb.IAdd(sBase, kb.C1)), kb.LoadU32(m.blkAddr, kb.IAdd(sBase, kb.C2))
	qss := [2]ir.Val{kb.Select(m.isOdd, q1, kb.BitOr(kb.Shr(q0, b.c16), kb.Shl(q1, b.c16))), kb.Select(m.isOdd, q2, kb.BitOr(kb.Shr(q1, b.c16), kb.Shl(q2, b.c16)))}
	sgs := [2]ir.Val{kb.Select(m.isOdd, s1, kb.BitOr(kb.Shr(s0, b.c16), kb.Shl(s1, b.c16))), kb.Select(m.isOdd, s2, kb.BitOr(kb.Shr(s1, b.c16), kb.Shl(s2, b.c16)))}
	for h := range uint32(2) {
		qhB, scB := kb.BitFieldUExtract(qh16, kb.U32(h*8), kb.C8), kb.BitFieldUExtract(sc16, kb.U32(h*8), kb.C8)
		scLo2p1, scHi2p1 := kb.IAdd(kb.Shl(kb.BitAnd(scB, b.c0F), kb.C1), kb.C1), kb.IAdd(kb.Shl(kb.Shr(scB, kb.C4), kb.C1), kb.C1)
		sc3Lo, sc3Hi := kb.IAdd(scLo2p1, kb.Shl(scLo2p1, kb.C1)), kb.IAdd(scHi2p1, kb.Shl(scHi2p1, kb.C1))
		var gv2s [4]ir.Val
		for grp := range uint32(4) {
			gv2s[grp] = kb.LoadShared(b.smemGrid, kb.BitOr(kb.BitFieldUExtract(qss[h], kb.U32(grp*8), kb.C8), kb.BitAnd(kb.Shl(qhB, kb.U32(8-grp*2)), kb.U32(0x300))))
		}
		for grp := range uint32(4) {
			sc3 := sc3Lo
			if grp >= 2 {
				sc3 = sc3Hi
			}
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(h*8+grp*2)), b.emitSWAR4(kb.Extract(gv2s[grp], 0), sc3, kb.BitFieldUExtract(sgs[h], kb.U32(grp*8), kb.C4)))
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(h*8+grp*2+1)), b.emitSWAR4(kb.Extract(gv2s[grp], 1), sc3, kb.BitFieldUExtract(sgs[h], kb.U32(grp*8+4), kb.C4)))
		}
	}
}

func (b *moeGateUpTailBuilder) decodeIQ2XXS(m moeGateUpTailMeta, subOff ir.Val) {
	kb := b.kb
	uOff := kb.Shr(subOff, kb.C4)
	var u [5]ir.Val
	for j := range uint32(5) {
		u[j] = kb.LoadU32(m.blkAddr, kb.IAdd(uOff, kb.U32(j)))
	}
	for h := range uint32(2) {
		aux0 := kb.Select(m.isOdd, u[h*2+1], kb.BitOr(kb.Shr(u[h*2], b.c16), kb.Shl(u[h*2+1], b.c16)))
		aux1 := kb.Select(m.isOdd, u[h*2+2], kb.BitOr(kb.Shr(u[h*2+1], b.c16), kb.Shl(u[h*2+2], b.c16)))
		sc2p1 := kb.IAdd(kb.Shl(kb.Shr(aux1, kb.U32(28)), kb.C1), kb.C1)
		sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
		var gv2s, sgns [4]ir.Val
		for grp := range uint32(4) {
			sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.U32(grp*7)), b.c127)
			sgns[grp] = kb.BitFieldUExtract(kb.LoadShared(b.smemSigns, kb.Shr(sgnIdx, kb.C2)), kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
			gv2s[grp] = kb.LoadShared(b.smemGrid, kb.BitFieldUExtract(aux0, kb.U32(grp*8), kb.C8))
		}
		for grp := range uint32(4) {
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(h*8+grp*2)), b.emitSWAR4(kb.Extract(gv2s[grp], 0), sc3, kb.BitAnd(sgns[grp], b.c0F)))
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(h*8+grp*2+1)), b.emitSWAR4(kb.Extract(gv2s[grp], 1), sc3, kb.Shr(sgns[grp], kb.C4)))
		}
	}
}

func (b *moeGateUpTailBuilder) decodeQ2_0(kBase ir.Val) {
	kb := b.kb
	base16 := kb.IAdd(kb.IMul(kb.Shr(kBase, kb.C6), b.c9), kb.C1)
	for wIdx := range uint32(4) {
		qw := kb.BitOr(kb.LoadU16(b.wRowBase, kb.IAdd(base16, kb.U32(wIdx*2))), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(base16, kb.U32(wIdx*2+1))), b.c16))
		for bi := range uint32(4) {
			b8 := kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(wIdx*4+bi)), kb.Select(b.wRowOk, kb.LoadShared(b.smemGrid, b8), kb.C0))
		}
	}
}

func (b *moeGateUpTailBuilder) emitSubTileWMMA() {
	kb := b.kb
	for ks := range uint32(4) {
		b0 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, b.smemB, kb.IAdd(b.subBOff, kb.U32(ks*4)), b.c18, ir.WMMAColMajor)
		b1 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, b.smemB, kb.IAdd(b.subBOff, kb.U32(16*18+ks*4)), b.c18, ir.WMMAColMajor)
		for hm := range uint32(4) {
			a := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, b.smemA, kb.U32(hm*16*18+ks*4), b.c18, ir.WMMARowMajor)
			kb.StoreLocal(b.vCS32[hm*2], kb.WMMAMulAdd(a, b0, kb.LoadLocal(b.vCS32[hm*2])))
			kb.StoreLocal(b.vCS32[hm*2+1], kb.WMMAMulAdd(a, b1, kb.LoadLocal(b.vCS32[hm*2+1])))
		}
	}
}

func (b *moeGateUpTailBuilder) emitAccumScaled() {
	kb := b.kb
	wSc0 := kb.LoadShared(b.smemD, kb.IAdd(b.subBBase, b.rnLane))
	wSc1 := kb.LoadShared(b.smemD, kb.IAdd(b.subBBase, kb.IAdd(b.c16, b.rnLane)))
	for hm := range uint32(4) {
		var xScs [8]ir.Val
		for eIdx := range uint32(8) {
			rm := kb.IAdd(b.rmBase, kb.U32(eIdx))
			mInWG := kb.IAdd(kb.U32(hm*16), rm)
			xScs[eIdx] = kb.LoadShared(b.smemXSc, mInWG)
		}
		for hn := range uint32(2) {
			ci := hm*2 + hn
			wSc := wSc0
			if hn == 1 {
				wSc = wSc1
			}
			mat := kb.LoadLocal(b.vCS32[ci])
			for eIdx := range uint32(8) {
				s32Val := kb.WMMAExtract(mat, eIdx)
				kb.StoreLocal(b.accF32[ci][eIdx], kb.FMA(kb.S32ToF32(s32Val), kb.FMul(xScs[eIdx], wSc), kb.LoadLocal(b.accF32[ci][eIdx])))
			}
		}
	}
}

func (b *moeGateUpTailBuilder) emitOuterLoop() {
	kb := b.kb
	kb.ForU32(kb.C0, b.K, b.outerStep, func(kOuter ir.Val) {
		m := b.loadMeta(kOuter)
		for i := range 8 {
			kb.StoreLocal(b.vCS32[i], kb.WMMAZero(ir.TMatC_S32))
		}
		kb.ForU32(kb.C0, b.outerStep, b.c64, func(subOff ir.Val) {
			kBase := kb.IAdd(kOuter, subOff)
			pX := kb.LoadVec4U32(b.xRowAddr, kb.Shr(kBase, kb.C4))
			b.decodeSub(m, subOff, kBase)
			for wi := range uint32(4) {
				kb.StoreShared(b.smemA, kb.IAdd(b.smBaseX, kb.U32(wi)), kb.Extract(pX, wi))
			}
			kb.WorkgroupBarrier()
			b.emitSubTileWMMA()
			kb.If(kb.ULt(kb.IAdd(subOff, b.c64), b.outerStep), func() { kb.WorkgroupBarrier() })
		})
		b.emitAccumScaled()
		kb.WorkgroupBarrier()
	})
}

type moeGateUpTailEpiArgs struct {
	r16, mLoc, nDiv4, nBlkQ ir.Val
	cf127, cfInv127, cfTiny ir.Val
	packU32Col              ir.Val
	quantStore              func(sv, invSc, outRowV4, colBase ir.Val, h uint32)
}

func (b *moeGateUpTailBuilder) emitEpilogue() {
	kb := b.kb
	nDiv4 := kb.Shr(b.N, kb.C2)
	nBlkQ := kb.Shr(b.N, kb.C5)
	if b.quantBlk == 64 {
		nBlkQ = kb.Shr(b.N, kb.C6)
	}
	cf127, cfNeg127, cfInv127, cfTiny := kb.F32(127.0), kb.F32(-127.0), kb.F32(1.0/127.0), kb.F32(1e-30)
	isPackLeader := kb.IEq(kb.BitAnd(b.lane, kb.C3), kb.C0)
	packU32Col := kb.Shr(b.lane, kb.C2)
	upSmOff := kb.Select(kb.IEq(b.subIsUp, kb.C0), kb.C0, b.c2048)

	quantStore := func(sv, invSc, outRowV4, colBase ir.Val, h uint32) {
		q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToClampedS8(kb.FMul(sv, invSc), cfNeg127, cf127)), b.cFF)
		pk := kb.BitOr(
			kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
			kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), b.c24)),
		)
		u32Col := kb.IAdd(kb.Shr(kb.IAdd(b.tileNBase, colBase), kb.C2), kb.IAdd(kb.U32(h*8), packU32Col))
		kb.If(kb.LogAnd(isPackLeader, kb.ULt(u32Col, nDiv4)), func() {
			kb.StoreU32(b.outS8Addr, kb.IAdd(outRowV4, u32Col), pk)
		})
	}
	for hm := range uint32(4) {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			cLoc := kb.IAdd(kb.Shl(b.subN, kb.C5), kb.IAdd(kb.U32(hn*16), b.rnLane))
			for eIdx := range uint32(8) {
				rm := kb.IAdd(b.rmBase, kb.U32(eIdx))
				kb.StoreShared(b.smemB, kb.IAdd(upSmOff, kb.IAdd(kb.Shl(rm, kb.C7), cLoc)), kb.F32ToU32Bits(kb.LoadLocal(b.accF32[ci][eIdx])))
			}
		}
		kb.WorkgroupBarrier()
		for rr := range uint32(2) {
			r16 := kb.IAdd(kb.Shl(b.subID, kb.C1), kb.U32(rr))
			mInWG := kb.IAdd(kb.U32(hm*16), r16)
			mLoc := kb.IAdd(b.mLocalBase, mInWG)
			kb.If(kb.ULt(mLoc, b.tokCnt), func() {
				b.emitEpilogueRow(moeGateUpTailEpiArgs{
					r16: r16, mLoc: mLoc, nDiv4: nDiv4, nBlkQ: nBlkQ,
					cf127: cf127, cfInv127: cfInv127, cfTiny: cfTiny,
					packU32Col: packU32Col, quantStore: quantStore,
				})
			})
		}
		if hm < 3 {
			kb.WorkgroupBarrier()
		}
	}
}

func (b *moeGateUpTailBuilder) emitEpilogueRow(a moeGateUpTailEpiArgs) {
	kb := b.kb
	rowBase := kb.Shl(a.r16, kb.C7)
	outRow := kb.IAdd(b.outOff, a.mLoc)
	outRowV4, outRowSc := kb.IMul(outRow, a.nDiv4), kb.IMul(outRow, a.nBlkQ)
	for pair := range uint32(2) {
		colBase := kb.U32(pair * 64)
		idx0 := kb.IAdd(rowBase, kb.IAdd(colBase, b.lane))
		idx1 := kb.IAdd(idx0, kb.C32)
		g0 := kb.U32BitsToF32(kb.LoadShared(b.smemB, idx0))
		u0 := kb.U32BitsToF32(kb.LoadShared(b.smemB, kb.IAdd(b.c2048, idx0)))
		s0 := kb.FMul(kb.SiLU(g0), u0)
		g1 := kb.U32BitsToF32(kb.LoadShared(b.smemB, idx1))
		u1 := kb.U32BitsToF32(kb.LoadShared(b.smemB, kb.IAdd(b.c2048, idx1)))
		s1 := kb.FMul(kb.SiLU(g1), u1)
		if b.quantBlk == 64 {
			maxAbs := kb.SubgroupFMax(kb.FMax(kb.FAbs(s0), kb.FAbs(s1)))
			sc := kb.FMul(maxAbs, a.cfInv127)
			invSc := kb.Select(kb.FGt(maxAbs, a.cfTiny), kb.FDiv(a.cf127, maxAbs), kb.CF0)
			blkGlob := kb.IAdd(kb.Shr(b.tileNBase, kb.C6), kb.U32(pair))
			kb.If(kb.LogAnd(kb.IEq(b.lane, kb.C0), kb.ULt(blkGlob, a.nBlkQ)), func() {
				kb.StoreF32(b.outScAddr, kb.IAdd(outRowSc, blkGlob), sc)
			})
			for h := range uint32(2) {
				sv := s0
				if h == 1 {
					sv = s1
				}
				a.quantStore(sv, invSc, outRowV4, colBase, h)
			}
			continue
		}
		for h := range uint32(2) {
			sv := s0
			if h == 1 {
				sv = s1
			}
			maxAbs := kb.SubgroupFMax(kb.FAbs(sv))
			sc := kb.FMul(maxAbs, a.cfInv127)
			invSc := kb.Select(kb.FGt(maxAbs, a.cfTiny), kb.FDiv(a.cf127, maxAbs), kb.CF0)
			blkGlob := kb.IAdd(kb.Shr(b.tileNBase, kb.C5), kb.U32(pair*2+h))
			kb.If(kb.LogAnd(kb.IEq(b.lane, kb.C0), kb.ULt(blkGlob, a.nBlkQ)), func() {
				kb.StoreF32(b.outScAddr, kb.IAdd(outRowSc, blkGlob), sc)
			})
			a.quantStore(sv, invSc, outRowV4, colBase, h)
		}
	}
}

// GroupedFusedMoEDownS8V2TailSpec dispatches the fastest M64 tail-tile Down kernel per dtype.
func GroupedFusedMoEDownS8V2TailSpec(dType gguf.TensorType) rdna4.KernelSpec {
	if dType == gguf.TypeIQ4_NL || dType == gguf.TypeQ2_0 || dType == gguf.TypeQ5_0 {
		return BuildGroupedFusedMoEDownRawSpec(dType, true)
	}
	return groupedFusedMoEDownS8V2TailM64N256Spec(dType)
}

type moeDownTailPref struct {
	x0, xSc, odd ir.Val
	u            [9]ir.Val
}

type moeDownTailBuilder struct {
	kb                                *KB
	isIQ4, isQ2, isK64, isDual32      bool
	kStep, smStride, ksCount          uint32
	c15, c16, c24, c64, c256          ir.Val
	cKStep, cStride, cFF, cFF00       ir.Val
	smemA, smemB, smemD, smemXSc      ir.SharedArray
	smemLut                           ir.SharedArray
	accF32                            [8][8]ir.LocalVar
	jobsAddr, tileMapAddr             ir.Val
	xS8Addr, xScAddr, outF16Addr      ir.Val
	lutAddr, N, K, totalMTiles        ir.Val
	wgN, wgM, lid, lane, subID        ir.Val
	mLocalBase, tokCnt, outOff        ir.Val
	tileNBase, kDiv16, nBlkX          ir.Val
	wRowLoc, wRowOk, wSmOff, wRowBase ir.Val
	subNBase, subNOff, rnLane, rmBase ir.Val
}

func (b *moeDownTailBuilder) init(dType gguf.TensorType) {
	const localX = 256
	const mTile = 64
	b.isIQ4 = dType == gguf.TypeIQ4_NL
	b.isQ2 = dType == gguf.TypeQ2_0
	b.isK64 = b.isIQ4 || b.isQ2
	b.isDual32 = b.isIQ4
	b.kStep, b.smStride, b.ksCount = 32, 10, 2
	if b.isK64 {
		b.kStep, b.smStride, b.ksCount = 64, 18, 4
	}
	name := fmt.Sprintf("GroupedFusedMoEDownS8V2Tail_%s", dType.String())
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb
	b.c15 = kb.U32(15)
	b.c16 = kb.C16
	b.c24 = kb.U32(24)
	b.c64 = kb.U32(64)
	b.c256 = kb.U32(256)
	b.cKStep = kb.U32(b.kStep)
	b.cStride = kb.U32(b.smStride)
	b.cFF = kb.U32(0xFF)
	b.cFF00 = kb.U32(0xFF00)
	b.smemA = kb.DeclareSharedU32(mTile * b.smStride)
	b.smemB = kb.DeclareSharedU32(256 * b.smStride)
	nScD, nScX := uint32(256), uint32(mTile)
	if b.isDual32 {
		nScD, nScX = 512, mTile*2
	}
	b.smemD = kb.DeclareSharedF32(nScD)
	b.smemXSc = kb.DeclareSharedF32(nScX)
	if b.isIQ4 || b.isQ2 {
		b.smemLut = kb.DeclareSharedU32(256)
	}
	for ti := range 8 {
		for e := range 8 {
			b.accF32[ti][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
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
}

func (b *moeDownTailBuilder) loadLUTs() {
	kb := b.kb
	switch {
	case b.isIQ4:
		sLo := kb.LoadS8(b.lutAddr, kb.BitAnd(b.lid, b.c15))
		sHi := kb.LoadS8(b.lutAddr, kb.Shr(b.lid, kb.C4))
		kb.StoreShared(b.smemLut, b.lid, kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), b.cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), b.cFF), kb.C8)))
		kb.WorkgroupBarrier()
	case b.isQ2:
		cS1 := kb.S32(1)
		var bs [4]ir.Val
		for k := range uint32(4) {
			q := kb.BitFieldUExtract(b.lid, kb.U32(k*2), kb.C2)
			qS := kb.ISub(kb.BitcastS32(q), cS1)
			bs[k] = kb.BitAnd(kb.BitcastU32(qS), b.cFF)
		}
		kb.StoreShared(b.smemLut, b.lid, kb.BitOr(kb.BitOr(bs[0], kb.Shl(bs[1], kb.C8)), kb.BitOr(kb.Shl(bs[2], b.c16), kb.Shl(bs[3], b.c24))))
		kb.WorkgroupBarrier()
	}
}

func (b *moeDownTailBuilder) emitSetupCoords() {
	kb := b.kb
	jobIdx := kb.LoadU32(b.tileMapAddr, kb.Shl(b.wgM, kb.C1))
	b.mLocalBase = kb.LoadU32(b.tileMapAddr, kb.IAdd(kb.Shl(b.wgM, kb.C1), kb.C1))
	jobBase := kb.IAddU64(b.jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
	bdaDown := kb.LoadU64(jobBase, kb.C2)
	b.tokCnt = kb.LoadU32(jobBase, kb.C7)
	b.outOff = kb.LoadU32(jobBase, kb.C8)
	b.tileNBase = kb.IMul(b.wgN, b.c256)
	b.kDiv16 = kb.Shr(b.K, kb.C4)
	b.nBlkX = kb.Shr(b.K, kb.C5)
	if b.isQ2 {
		b.nBlkX = kb.Shr(b.K, kb.C6)
	}
	b.wRowLoc = b.lid
	wRowGlob := kb.IAdd(b.tileNBase, b.wRowLoc)
	b.wRowOk = kb.ULt(wRowGlob, b.N)
	wRowSafe := kb.Select(b.wRowOk, wRowGlob, kb.C0)
	b.wSmOff = kb.IMul(b.wRowLoc, b.cStride)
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
	b.subNBase = kb.Shl(b.subID, kb.C5)
	b.subNOff = kb.IMul(b.subNBase, b.cStride)
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)
}

func (b *moeDownTailBuilder) emitDownWMMA() {
	kb := b.kb
	const mTile = 64
	nSubBlks, ksPerBlk := uint32(1), b.ksCount
	if b.isDual32 {
		nSubBlks, ksPerBlk = 2, 2
	}
	for sb := range nSubBlks {
		scOffW := kb.U32(sb * 256)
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
			c0, c1 := kb.WMMAZero(ir.TMatC_S32), kb.WMMAZero(ir.TMatC_S32)
			for kLoc := range ksPerBlk {
				ks := sb*2 + kLoc
				a0 := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, b.smemA, kb.U32(hm*16*b.smStride+ks*4), b.cStride, ir.WMMARowMajor)
				c0 = kb.WMMAMulAdd(a0, b0Arr[kLoc], c0)
				c1 = kb.WMMAMulAdd(a0, b1Arr[kLoc], c1)
			}
			for eIdx := range uint32(8) {
				rm := kb.IAdd(b.rmBase, kb.U32(eIdx))
				xSc := kb.LoadShared(b.smemXSc, kb.IAdd(scOffX, kb.IAdd(kb.U32(hm*16), rm)))
				ci0 := hm * 2
				kb.StoreLocal(b.accF32[ci0][eIdx], kb.FMA(kb.S32ToF32(kb.WMMAExtract(c0, eIdx)), kb.FMul(xSc, wSc0), kb.LoadLocal(b.accF32[ci0][eIdx])))
				ci1 := hm*2 + 1
				kb.StoreLocal(b.accF32[ci1][eIdx], kb.FMA(kb.S32ToF32(kb.WMMAExtract(c1, eIdx)), kb.FMul(xSc, wSc1), kb.LoadLocal(b.accF32[ci1][eIdx])))
			}
		}
	}
}

func (b *moeDownTailBuilder) emitLoopK64() {
	kb := b.kb
	ldRow0 := kb.Shr(b.lid, kb.C2)
	ldColV4 := kb.BitAnd(b.lid, kb.C3)
	smBaseX := kb.IAdd(kb.IMul(ldRow0, b.cStride), kb.Shl(ldColV4, kb.C2))
	mLocX := kb.IAdd(b.mLocalBase, ldRow0)
	rowSafeX := kb.Select(kb.ULt(mLocX, b.tokCnt), kb.IAdd(b.outOff, mLocX), kb.C0)
	xRowAddr := kb.IAddU64(b.xS8Addr, kb.IMulU64(kb.U32ToU64(kb.IAdd(kb.IMul(rowSafeX, b.kDiv16), ldColV4)), kb.U64(16)))
	c9, c63, c128 := kb.U32(9), kb.U32(63), kb.U32(128)
	scBlkHalf := kb.BitAnd(kb.Shr(b.lid, kb.C6), kb.C1)
	scMLoc := kb.IAdd(b.mLocalBase, kb.BitAnd(b.lid, c63))
	isScLid := kb.ULt(b.lid, b.c64)
	if b.isDual32 {
		isScLid = kb.ULt(b.lid, c128)
	}
	scOk := kb.LogAnd(isScLid, kb.ULt(scMLoc, b.tokCnt))
	scRowBase := kb.IMul(kb.Select(scOk, kb.IAdd(b.outOff, scMLoc), kb.C0), b.nBlkX)

	issuePref := func(kBase ir.Val) moeDownTailPref {
		var p moeDownTailPref
		p.x0 = kb.LoadVec4U32(xRowAddr, kb.Shr(kBase, kb.C4))
		if b.isIQ4 {
			blkIdx := kb.IAdd(kb.Shr(kBase, kb.C5), scBlkHalf)
			p.xSc = kb.Select(scOk, kb.LoadF32(b.xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
			pairU32 := kb.IMul(kb.Shr(kBase, kb.C6), c9)
			for j := range uint32(9) {
				p.u[j] = kb.LoadU32(b.wRowBase, kb.IAdd(pairU32, kb.U32(j)))
			}
		} else {
			blkIdx := kb.Shr(kBase, kb.C6)
			p.xSc = kb.Select(scOk, kb.LoadF32(b.xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
			pairU32 := kb.IMul(kb.Shr(blkIdx, kb.C1), c9)
			p.odd = kb.INe(kb.BitAnd(blkIdx, kb.C1), kb.C0)
			uBase := kb.IAdd(pairU32, kb.Select(p.odd, kb.C4, kb.C0))
			for j := range uint32(5) {
				p.u[j] = kb.LoadU32(b.wRowBase, kb.IAdd(uBase, kb.U32(j)))
			}
		}
		return p
	}
	commitPref := func(p moeDownTailPref) { b.commitK64Pref(p, isScLid, smBaseX) }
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

func (b *moeDownTailBuilder) commitK64Pref(p moeDownTailPref, isScLid, smBaseX ir.Val) {
	kb := b.kb
	kb.If(isScLid, func() { kb.StoreShared(b.smemXSc, b.lid, p.xSc) })
	for wi := range uint32(4) {
		kb.StoreShared(b.smemA, kb.IAdd(smBaseX, kb.U32(wi)), kb.Extract(p.x0, wi))
	}
	if b.isIQ4 {
		kb.StoreShared(b.smemD, b.wRowLoc, kb.Select(b.wRowOk, kb.UnpackFP16Low(p.u[0]), kb.CF0))
		kb.StoreShared(b.smemD, kb.IAdd(b.c256, b.wRowLoc), kb.Select(b.wRowOk, kb.UnpackFP16Low(kb.Shr(p.u[4], b.c16)), kb.CF0))
		for h := range uint32(2) {
			for wi := range uint32(4) {
				qw := p.u[5+wi]
				if h == 0 {
					qw = kb.BitOr(kb.Shr(p.u[wi], b.c16), kb.Shl(p.u[wi+1], b.c16))
				}
				var v [4]ir.Val
				for j := range uint32(4) {
					v[j] = kb.LoadShared(b.smemLut, kb.BitFieldUExtract(qw, kb.U32(j*8), kb.C8))
				}
				pLo := kb.BitOr(kb.BitOr(kb.BitAnd(v[0], b.cFF), kb.Shl(kb.BitAnd(v[1], b.cFF), kb.C8)), kb.BitOr(kb.Shl(kb.BitAnd(v[2], b.cFF), b.c16), kb.Shl(kb.BitAnd(v[3], b.cFF), b.c24)))
				pHi := kb.BitOr(kb.BitOr(kb.Shr(v[0], kb.C8), kb.BitAnd(v[1], b.cFF00)), kb.BitOr(kb.Shl(kb.BitAnd(v[2], b.cFF00), kb.C8), kb.Shl(kb.BitAnd(v[3], b.cFF00), b.c16)))
				kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(h*8+wi)), pLo)
				kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(h*8+4+wi)), pHi)
			}
		}
		return
	}
	dRaw := kb.Select(p.odd, kb.Shr(p.u[0], b.c16), p.u[0])
	kb.StoreShared(b.smemD, b.wRowLoc, kb.Select(b.wRowOk, kb.UnpackFP16Low(dRaw), kb.CF0))
	for wIdx := range uint32(4) {
		qw := kb.Select(p.odd, p.u[wIdx+1], kb.BitOr(kb.Shr(p.u[wIdx], b.c16), kb.Shl(p.u[wIdx+1], b.c16)))
		for bi := range uint32(4) {
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(wIdx*4+bi)), kb.LoadShared(b.smemLut, kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)))
		}
	}
}

func (b *moeDownTailBuilder) emitLoopQ5_0() {
	kb := b.kb
	xRow32 := kb.Shr(b.lid, kb.C1)
	xHalf32 := kb.BitAnd(b.lid, kb.C1)
	isXLd32 := kb.ULt(xRow32, b.c64)
	smBaseX32 := kb.IAdd(kb.IMul(xRow32, b.cStride), kb.Shl(xHalf32, kb.C2))
	mLoc32 := kb.IAdd(b.mLocalBase, xRow32)
	mOk32 := kb.LogAnd(isXLd32, kb.ULt(mLoc32, b.tokCnt))
	rowSafe32 := kb.Select(mOk32, kb.IAdd(b.outOff, mLoc32), kb.C0)
	c11, cS16 := kb.U32(11), kb.S32(16)
	isScLid := kb.ULt(b.lid, b.c64)
	scMLoc := kb.IAdd(b.mLocalBase, kb.Select(isScLid, b.lid, kb.C0))
	scOk := kb.ULt(scMLoc, b.tokCnt)
	scRowBase := kb.IMul(kb.Select(scOk, kb.IAdd(b.outOff, scMLoc), kb.C0), b.nBlkX)

	kb.ForU32(kb.C0, b.K, b.cKStep, func(kBase ir.Val) {
		blkIdx := kb.Shr(kBase, kb.C5)
		kb.If(isScLid, func() {
			kb.StoreShared(b.smemXSc, b.lid, kb.Select(scOk, kb.LoadF32(b.xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0))
		})
		kb.If(isXLd32, func() {
			xv := kb.LoadVec4U32(b.xS8Addr, kb.IAdd(kb.IMul(rowSafe32, b.kDiv16), kb.IAdd(kb.Shr(kBase, kb.C4), xHalf32)))
			for wi := range uint32(4) {
				kb.StoreShared(b.smemA, kb.IAdd(smBaseX32, kb.U32(wi)), kb.Extract(xv, wi))
			}
		})
		b16 := kb.IMul(blkIdx, c11)
		dVal := kb.Select(b.wRowOk, kb.UnpackFP16Low(kb.LoadU16(b.wRowBase, b16)), kb.CF0)
		kb.StoreShared(b.smemD, b.wRowLoc, dVal)
		qh := kb.BitOr(kb.LoadU16(b.wRowBase, kb.IAdd(b16, kb.C1)), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(b16, kb.C2)), b.c16))
		for wi := range uint32(4) {
			qs32 := kb.BitOr(kb.LoadU16(b.wRowBase, kb.IAdd(b16, kb.U32(3+wi*2))), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(b16, kb.U32(4+wi*2))), b.c16))
			var loB, hiB [4]ir.Val
			for j := range uint32(4) {
				b8 := kb.BitFieldUExtract(qs32, kb.U32(j*8), kb.C8)
				lo4 := kb.BitAnd(b8, b.c15)
				hi4 := kb.Shr(b8, kb.C4)
				hbLo := kb.BitFieldUExtract(qh, kb.U32(wi*4+j), kb.C1)
				hbHi := kb.BitFieldUExtract(qh, kb.U32(16+wi*4+j), kb.C1)
				vLoS := kb.ISub(kb.BitcastS32(kb.BitOr(lo4, kb.Shl(hbLo, kb.C4))), cS16)
				vHiS := kb.ISub(kb.BitcastS32(kb.BitOr(hi4, kb.Shl(hbHi, kb.C4))), cS16)
				loB[j] = kb.BitAnd(kb.BitcastU32(vLoS), b.cFF)
				hiB[j] = kb.BitAnd(kb.BitcastU32(vHiS), b.cFF)
			}
			pLo := kb.BitOr(kb.BitOr(loB[0], kb.Shl(loB[1], kb.C8)), kb.BitOr(kb.Shl(loB[2], b.c16), kb.Shl(loB[3], b.c24)))
			pHi := kb.BitOr(kb.BitOr(hiB[0], kb.Shl(hiB[1], kb.C8)), kb.BitOr(kb.Shl(hiB[2], b.c16), kb.Shl(hiB[3], b.c24)))
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(wi)), pLo)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(4+wi)), pHi)
		}
		kb.WorkgroupBarrier()
		b.emitDownWMMA()
		kb.WorkgroupBarrier()
	})
}

func (b *moeDownTailBuilder) emitEpilogue() {
	kb := b.kb
	nDiv2 := kb.Shr(b.N, kb.C1)
	isEvenCol := kb.IEq(kb.BitAnd(b.lane, kb.C1), kb.C0)
	for hm := range uint32(4) {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			nGlob := kb.IAdd(b.tileNBase, kb.IAdd(b.subNBase, kb.IAdd(kb.U32(hn*16), b.rnLane)))
			nOk := kb.ULt(nGlob, b.N)
			nPair := kb.Shr(nGlob, kb.C1)
			for eIdx := range uint32(8) {
				rm := kb.IAdd(b.rmBase, kb.U32(eIdx))
				mLoc := kb.IAdd(b.mLocalBase, kb.IAdd(kb.U32(hm*16), rm))
				v := kb.LoadLocal(b.accF32[ci][eIdx])
				pk := kb.PackHalf2x16(v, kb.SubgroupShuffleXor(v, kb.C1))
				kb.If(kb.LogAnd(kb.LogAnd(kb.ULt(mLoc, b.tokCnt), nOk), isEvenCol), func() {
					kb.StoreU32(b.outF16Addr, kb.IAdd(kb.IMul(kb.IAdd(b.outOff, mLoc), nDiv2), nPair), pk)
				})
			}
		}
	}
}

func groupedFusedMoEDownS8V2TailM64N256Spec(dType gguf.TensorType) rdna4.KernelSpec {
	var b moeDownTailBuilder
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
