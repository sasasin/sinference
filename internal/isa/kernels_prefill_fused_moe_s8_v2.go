package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// MoEGroupJob describes one expert job in Grouped Fused MoE (48 bytes).
type MoEGroupJob struct {
	BDAGate uint64 // byte 0
	BDAUp   uint64 // byte 8
	BDADown uint64 // byte 16
	TokOff  uint32 // byte 24: start offset in BucketIdx[]
	TokCnt  uint32 // byte 28: number of tokens routed to this expert
	OutOff  uint32 // byte 32: start row in compact MoEHidden / MoEOut buffers
	Pad0    uint32 // byte 36
	Pad1    uint64 // byte 40 (total 48 bytes)
}

// MoETileMapEntry maps one Workgroup Y index to (JobIdx, MLocalBase) (8 bytes).
type MoETileMapEntry struct {
	JobIdx     uint32 // byte 0
	MLocalBase uint32 // byte 4
}

// MoEBucketOpPushConst is the 48-byte kernarg block for Prefill MoE bucket helper kernels.
type MoEBucketOpPushConst struct {
	SrcAddr  uint64
	Src2Addr uint64
	DstAddr  uint64
	Dst2Addr uint64
	IdxAddr  uint64
	Count    uint32
	Cols     uint32
}

// GroupedFusedMoEV2PushConst is the kernarg block for GroupedFusedMoE{GateUp,Down}S8V2* kernels (88 bytes -> 96 aligned).
type GroupedFusedMoEV2PushConst struct {
	JobsAddr    uint64
	TileMapAddr uint64
	XS8Addr     uint64
	XScAddr     uint64
	BucketIdx   uint64
	OutAddr     uint64
	OutScAddr   uint64
	LUTAddr     uint64
	LUT2Addr    uint64
	N           uint32
	K           uint32
	TotalMTiles uint32
	Pad0        uint32
}

// MoEWaveReduceQ16PushConst is the kernarg block for MoEWaveReduceF16Q16Spec (72 bytes).
type MoEWaveReduceQ16PushConst struct {
	SrcAddr     uint64
	DstAddr     uint64
	TokOffAddr  uint64
	RowAddr     uint64
	WtAddr      uint64
	DmQ16Addr   uint64
	DmQ16ScAddr uint64
	UCount      uint32
	Cols        uint32
	Flags       uint32
	Pad0        uint32
}

// PrefillRouterTop10PushConst is the kernarg block for PrefillRouterTop10Spec (32 bytes).
type PrefillRouterTop10PushConst struct {
	LogitsAddr uint64
	OutEIDAddr uint64
	OutWtAddr  uint64
	T          uint32
	Pad0       uint32
}

// GroupedFusedMoEGateUpS8V2Spec builds the M_tile=128 x N_tile=64 Grouped Fused MoE Gate+Up+SwiGLU+QuantS8 kernel.
// Grid = (ceil(N/64) = 10, TotalMTiles, 1), localX = 256.
func GroupedFusedMoEGateUpS8V2Spec(gType gguf.TensorType, quantBlk int) rdna4.KernelSpec {
	return groupedFusedMoEGateUpS8V2Spec(gType, quantBlk, 128)
}

// GroupedFusedMoEGateUpS8V2M256Spec builds the M_tile=256 x N_tile=64 variant (localX = 512).
// Grid = (ceil(N/64) = 10, TotalMTiles256, 1), localX = 512.
func GroupedFusedMoEGateUpS8V2M256Spec(gType gguf.TensorType, quantBlk int) rdna4.KernelSpec {
	return groupedFusedMoEGateUpS8V2Spec(gType, quantBlk, 256)
}

type prefillMoEGateUpV2Builder struct {
	kb       *KB
	gType    gguf.TensorType
	quantBlk int
	mTile    int
	isM256   bool

	c15, c16, c20, c24, c33, c41, c63, c64, c127, c256, cFF, c0F ir.Val
	smemA, smemB, smemTok, smemXSc, smemD                        ir.SharedArray
	smemGrid, smemSigns                                          ir.SharedArray
	accF32                                                       [8][8]ir.LocalVar
	vCS32                                                        [8]ir.LocalVar

	jobsAddr, tileMapAddr, xS8Addr, xScAddr, bucketIdxAddr ir.Val
	outS8Addr, outScAddr, lutAddr, lut2Addr                ir.Val
	N, K, totalMTiles                                      ir.Val
	wgN, wgM, lid, lane, subID, subM, subN, subIsUp        ir.Val

	mLocalBase, tokCnt, outOff, tileNBase, nBlk256           ir.Val
	wRowMerged, wHalf, wQuad, wSub4, wSmOff, isScW, wColTile ir.Val
	wRowOk, wRowBase, subMBase, subBBase, subMOff, subBOff   ir.Val
	outerStep, rnLane, rmBase                                ir.Val
	smBaseX, xRowAddr                                        [2]ir.Val
	isScLid, scMOk, scRowBase                                ir.Val
	c00FF00FF, cFF00FF00, c00100010, c00204081, c01010101    ir.Val
	cfFourThirds, c9, wHalfShift                             ir.Val
}

type moeGateUpOuterMeta struct {
	b256, iq2sBlkAddr, iq2sIsOdd, iq2sQh0, iq2sQh1, iq2sSc0, iq2sSc1 ir.Val
	m256BOff16, m256Qh16, m256Sc16                                   ir.Val
}

func (b *prefillMoEGateUpV2Builder) init(gType gguf.TensorType, quantBlk, mTile int) {
	b.gType = gType
	b.quantBlk = quantBlk
	b.mTile = mTile
	b.isM256 = mTile == 256
	localX := uint32(256)
	if b.isM256 {
		localX = 512
	}
	name := fmt.Sprintf("GroupedFusedMoEGateUpS8V2_%s_q%d_m%d", gType.String(), quantBlk, mTile)
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84}
	kb := NewKB(name, localX, pcTypes, pcOffs)
	b.kb = kb

	b.c15 = kb.U32(15)
	b.c16 = kb.C16
	b.c20 = kb.U32(20)
	b.c24 = kb.U32(24)
	b.c33 = kb.U32(33)
	b.c41 = kb.U32(41)
	b.c63 = kb.U32(63)
	b.c64 = kb.U32(64)
	b.c127 = kb.U32(127)
	b.c256 = kb.U32(256)
	b.cFF = kb.U32(0xFF)
	b.c0F = kb.U32(0x0F)

	b.smemA = kb.DeclareSharedU32(uint32(mTile) * 20)
	b.smemB = kb.DeclareSharedU32(128 * 20)
	b.smemTok = kb.DeclareSharedU32(uint32(mTile))
	b.smemXSc = kb.DeclareSharedF32(uint32(mTile))
	b.smemD = kb.DeclareSharedF32(128)
	switch gType {
	case gguf.TypeIQ2_S:
		b.smemGrid = kb.DeclareSharedVec2U32(1024)
	case gguf.TypeIQ2_XXS:
		b.smemGrid = kb.DeclareSharedVec2U32(256)
		b.smemSigns = kb.DeclareSharedU32(32)
	case gguf.TypeQ2_0:
		b.smemGrid = kb.DeclareSharedU32(256)
	default:
		panic(fmt.Sprintf("GroupedFusedMoEGateUpS8V2Spec: unsupported type %s", gType))
	}

	for t := range 8 {
		for e := range 8 {
			b.accF32[t][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	for i := range 8 {
		b.vCS32[i] = kb.DeclareLocal(ir.TMatC_S32, kb.WMMAZero(ir.TMatC_S32))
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
	b.subM = kb.Shr(b.subID, kb.C2)
	b.subN = kb.BitAnd(kb.Shr(b.subID, kb.C1), kb.C1)
	b.subIsUp = kb.BitAnd(b.subID, kb.C1)
}

func (b *prefillMoEGateUpV2Builder) loadLUTs() {
	kb := b.kb
	switch b.gType {
	case gguf.TypeIQ2_S:
		nGridPasses := uint32(2)
		if b.isM256 {
			nGridPasses = 1
		}
		for i := uint32(0); i < nGridPasses; i++ {
			v4Idx := kb.IAdd(b.lid, kb.U32(i*256))
			gv := kb.LoadVec4U32(b.lutAddr, v4Idx)
			v20 := kb.ConstructVec2U32(kb.Extract(gv, 0), kb.Extract(gv, 1))
			v21 := kb.ConstructVec2U32(kb.Extract(gv, 2), kb.Extract(gv, 3))
			smBase := kb.Shl(v4Idx, kb.C1)
			kb.StoreShared(b.smemGrid, smBase, v20)
			kb.StoreShared(b.smemGrid, kb.IAdd(smBase, kb.C1), v21)
		}
	case gguf.TypeIQ2_XXS:
		kb.If(kb.ULt(b.lid, b.c256), func() {
			v2 := kb.ConstructVec2U32(kb.LoadU32(b.lutAddr, kb.Shl(b.lid, kb.C1)), kb.LoadU32(b.lutAddr, kb.IAdd(kb.Shl(b.lid, kb.C1), kb.C1)))
			kb.StoreShared(b.smemGrid, b.lid, v2)
		})
		kb.If(kb.ULt(b.lid, kb.C32), func() {
			kb.StoreShared(b.smemSigns, b.lid, kb.LoadU32(b.lut2Addr, b.lid))
		})
	case gguf.TypeQ2_0:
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
			kb.StoreShared(b.smemGrid, b.lid, pk)
		})
	}
}

func (b *prefillMoEGateUpV2Builder) emitSetupCoords() {
	kb := b.kb
	jobIdx := kb.LoadU32(b.tileMapAddr, kb.Shl(b.wgM, kb.C1))
	b.mLocalBase = kb.LoadU32(b.tileMapAddr, kb.IAdd(kb.Shl(b.wgM, kb.C1), kb.C1))
	jobBase := kb.IAddU64(b.jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
	bdaGate := kb.LoadU64(jobBase, kb.C0)
	bdaUp := kb.LoadU64(jobBase, kb.C1)
	tokOff := kb.LoadU32(jobBase, kb.C6)
	b.tokCnt = kb.LoadU32(jobBase, kb.C7)
	b.outOff = kb.LoadU32(jobBase, kb.C8)

	cMTile := kb.U32(uint32(b.mTile))
	kb.If(kb.ULt(b.lid, cMTile), func() {
		mLoc := kb.IAdd(b.mLocalBase, b.lid)
		mSafe := kb.Select(kb.ULt(mLoc, b.tokCnt), mLoc, kb.C0)
		kb.StoreShared(b.smemTok, b.lid, kb.LoadU32(b.bucketIdxAddr, kb.IAdd(tokOff, mSafe)))
	})
	kb.WorkgroupBarrier()

	b.tileNBase = kb.IMul(b.wgN, b.c64)
	kDiv16 := kb.Shr(b.K, kb.C4)
	b.nBlk256 = kb.Shr(b.K, kb.C8)
	cStride := b.c20

	ldRow0 := kb.Shr(b.lid, kb.C2)
	ldColV4 := kb.BitAnd(b.lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)
	if b.isM256 {
		b.wRowMerged = kb.Shr(b.lid, kb.C2)
		b.wSub4 = kb.BitAnd(b.lid, kb.C3)
		b.wHalf = kb.Shr(b.wSub4, kb.C1)
		b.wQuad = kb.BitAnd(b.wSub4, kb.C1)
		b.wColTile = kb.Shl(b.wSub4, kb.C4)
		b.wSmOff = kb.IAdd(kb.IMul(b.wRowMerged, cStride), kb.Shl(b.wSub4, kb.C2))
		b.isScW = kb.IEq(b.wSub4, kb.C0)
	} else {
		b.wRowMerged = kb.Shr(b.lid, kb.C1)
		b.wHalf = kb.BitAnd(b.lid, kb.C1)
		b.wColTile = kb.Shl(b.wHalf, kb.C5)
		b.wSmOff = kb.IAdd(kb.IMul(b.wRowMerged, cStride), kb.Shl(b.wHalf, kb.C3))
		b.isScW = kb.IEq(b.wHalf, kb.C0)
	}
	wIsUpDec := kb.UGe(b.wRowMerged, b.c64)
	wRowLoc := kb.BitAnd(b.wRowMerged, b.c63)
	wRowGlob := kb.IAdd(b.tileNBase, wRowLoc)
	b.wRowOk = kb.ULt(wRowGlob, b.N)
	wRowSafe := kb.Select(b.wRowOk, wRowGlob, kb.C0)
	wMatAddr := kb.Select(wIsUpDec, bdaUp, bdaGate)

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
	b.subMBase = kb.Shl(b.subM, kb.C6)
	b.subBBase = kb.IAdd(kb.Shl(b.subIsUp, kb.C6), kb.Shl(b.subN, kb.C5))
	b.subMOff = kb.IMul(b.subMBase, cStride)
	b.subBOff = kb.IMul(b.subBBase, cStride)
	b.outerStep = b.c256
	if b.gType == gguf.TypeQ2_0 {
		b.outerStep = b.c64
	}
	b.rnLane = kb.BitAnd(b.lane, b.c15)
	b.rmBase = kb.Shl(kb.Shr(b.lane, kb.C4), kb.C3)

	xRowStep := uint32(b.mTile / 2)
	c16U64 := kb.U64(16)
	for rIdx := range uint32(2) {
		rLoc := kb.IAdd(ldRow0, kb.U32(rIdx*xRowStep))
		b.smBaseX[rIdx] = kb.IAdd(kb.IMul(rLoc, cStride), ldColU32)
		srcTok := kb.LoadShared(b.smemTok, rLoc)
		v4Off := kb.IAdd(kb.IMul(srcTok, kDiv16), ldColV4)
		b.xRowAddr[rIdx] = kb.IAddU64(b.xS8Addr, kb.IMulU64(kb.U32ToU64(v4Off), c16U64))
	}
	b.isScLid = kb.ULt(b.lid, cMTile)
	scMLoc := kb.IAdd(b.mLocalBase, kb.Select(b.isScLid, b.lid, kb.C0))
	b.scMOk = kb.ULt(scMLoc, b.tokCnt)
	b.scRowBase = kb.IMul(kb.LoadShared(b.smemTok, kb.Select(b.isScLid, b.lid, kb.C0)), b.nBlk256)

	b.c00FF00FF = kb.U32(0x00FF00FF)
	b.cFF00FF00 = kb.U32(0xFF00FF00)
	b.c00100010 = kb.U32(0x00100010)
	b.c00204081 = kb.U32(0x00204081)
	b.c01010101 = kb.U32(0x01010101)
	b.cfFourThirds = kb.F32(4.0 / 3.0)
	b.c9 = kb.U32(9)
	b.wHalfShift = kb.Shl(b.wHalf, kb.C3)
}

func (b *prefillMoEGateUpV2Builder) emitSWAR4(gw, sc3, s4 ir.Val) ir.Val {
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

func (b *prefillMoEGateUpV2Builder) loadOuterMeta(kOuter ir.Val) moeGateUpOuterMeta {
	kb := b.kb
	var m moeGateUpOuterMeta
	m.b256 = kb.Shr(kOuter, kb.C8)
	kb.If(b.isScLid, func() {
		sc := kb.Select(b.scMOk, kb.LoadF32(b.xScAddr, kb.IAdd(b.scRowBase, m.b256)), kb.CF0)
		kb.StoreShared(b.smemXSc, b.lid, sc)
	})
	switch {
	case b.gType == gguf.TypeIQ2_S && !b.isM256:
		pairU32 := kb.IMul(kb.Shr(m.b256, kb.C1), b.c41)
		m.iq2sIsOdd = kb.INe(kb.BitAnd(m.b256, kb.C1), kb.C0)
		uOffBase := kb.IAdd(pairU32, kb.Select(m.iq2sIsOdd, b.c20, kb.C0))
		m.iq2sBlkAddr = kb.IAddU64(b.wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.U64(4)))
		kb.If(b.isScW, func() {
			dWord := kb.LoadU32(m.iq2sBlkAddr, kb.C0)
			dRaw := kb.Select(m.iq2sIsOdd, kb.Shr(dWord, kb.C16), dWord)
			dVal := kb.FMul(kb.UnpackFP16Low(dRaw), b.cfFourThirds)
			kb.StoreShared(b.smemD, b.wRowMerged, kb.Select(b.wRowOk, dVal, kb.CF0))
		})
		metaOff := kb.IAdd(b.c16, kb.Shl(b.wHalf, kb.C1))
		a0 := kb.LoadU32(m.iq2sBlkAddr, metaOff)
		a1 := kb.LoadU32(m.iq2sBlkAddr, kb.IAdd(metaOff, kb.C1))
		a2 := kb.LoadU32(m.iq2sBlkAddr, kb.IAdd(metaOff, kb.C2))
		m0 := kb.Select(m.iq2sIsOdd, a1, kb.BitOr(kb.Shr(a0, kb.C16), kb.Shl(a1, kb.C16)))
		m1 := kb.Select(m.iq2sIsOdd, a2, kb.BitOr(kb.Shr(a1, kb.C16), kb.Shl(a2, kb.C16)))
		m0Oth := kb.SubgroupShuffleXor(m0, kb.C1)
		m1Oth := kb.SubgroupShuffleXor(m1, kb.C1)
		m.iq2sQh0 = kb.Select(b.isScW, m0, m0Oth)
		m.iq2sQh1 = kb.Select(b.isScW, m1, m1Oth)
		m.iq2sSc0 = kb.Select(b.isScW, m0Oth, m0)
		m.iq2sSc1 = kb.Select(b.isScW, m1Oth, m1)
	case b.gType == gguf.TypeIQ2_XXS && !b.isM256:
		pairU32 := kb.IMul(kb.Shr(m.b256, kb.C1), b.c33)
		m.iq2sIsOdd = kb.INe(kb.BitAnd(m.b256, kb.C1), kb.C0)
		uOffBase := kb.IAdd(pairU32, kb.Select(m.iq2sIsOdd, b.c16, kb.C0))
		m.iq2sBlkAddr = kb.IAddU64(b.wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.U64(4)))
		kb.If(b.isScW, func() {
			dWord := kb.LoadU32(m.iq2sBlkAddr, kb.C0)
			dRaw := kb.Select(m.iq2sIsOdd, kb.Shr(dWord, kb.C16), dWord)
			dVal := kb.FMul(kb.UnpackFP16Low(dRaw), b.cfFourThirds)
			kb.StoreShared(b.smemD, b.wRowMerged, kb.Select(b.wRowOk, dVal, kb.CF0))
		})
	default:
		if b.gType == gguf.TypeIQ2_S && b.isM256 {
			m.m256BOff16 = kb.IMul(m.b256, b.c41)
			m.m256Qh16 = kb.LoadU16(b.wRowBase, kb.IAdd(m.m256BOff16, kb.IAdd(b.c33, b.wSub4)))
			m.m256Sc16 = kb.LoadU16(b.wRowBase, kb.IAdd(m.m256BOff16, kb.IAdd(kb.U32(37), b.wSub4)))
		}
		kb.If(b.isScW, func() {
			var dVal ir.Val
			switch b.gType {
			case gguf.TypeIQ2_S:
				dVal = kb.FMul(kb.UnpackFP16Low(kb.LoadU16(b.wRowBase, m.m256BOff16)), b.cfFourThirds)
			case gguf.TypeIQ2_XXS:
				dVal = kb.FMul(kb.UnpackFP16Low(kb.LoadU16(b.wRowBase, kb.IMul(m.b256, b.c33))), b.cfFourThirds)
			case gguf.TypeQ2_0:
				dVal = kb.UnpackFP16Low(kb.LoadU16(b.wRowBase, kb.IMul(kb.Shr(kOuter, kb.C6), b.c9)))
			}
			kb.StoreShared(b.smemD, b.wRowMerged, kb.Select(b.wRowOk, dVal, kb.CF0))
		})
	}
	return m
}

func (b *prefillMoEGateUpV2Builder) decodeIQ2S(m moeGateUpOuterMeta, subOff ir.Val) {
	kb := b.kb
	subIdx := kb.Shr(subOff, kb.C6)
	ib32 := kb.IAdd(kb.Shl(subIdx, kb.C1), b.wHalf)
	if b.isM256 {
		srcLane := kb.BitOr(kb.BitAnd(b.lane, kb.U32(0xFFFFFFFC)), subIdx)
		qhB := kb.BitFieldUExtract(kb.SubgroupShuffle(m.m256Qh16, srcLane), b.wHalfShift, kb.C8)
		scB := kb.BitFieldUExtract(kb.SubgroupShuffle(m.m256Sc16, srcLane), b.wHalfShift, kb.C8)
		wQuad4 := kb.Shl(b.wQuad, kb.C2)
		scNib := kb.BitFieldUExtract(scB, wQuad4, kb.C4)
		sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
		sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
		qh4 := kb.Shr(qhB, wQuad4)
		qs16 := kb.LoadU16(b.wRowBase, kb.IAdd(m.m256BOff16, kb.IAdd(kb.C1, kb.IAdd(kb.Shl(ib32, kb.C1), b.wQuad))))
		sg16 := kb.LoadU16(b.wRowBase, kb.IAdd(m.m256BOff16, kb.IAdd(kb.U32(17), kb.IAdd(kb.Shl(ib32, kb.C1), b.wQuad))))
		var gv2s [2]ir.Val
		for grp := range uint32(2) {
			qsB := kb.BitFieldUExtract(qs16, kb.U32(grp*8), kb.C8)
			gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qh4, kb.U32(8-grp*2)), kb.U32(0x300)))
			gv2s[grp] = kb.LoadShared(b.smemGrid, gIdx)
		}
		for grp := range uint32(2) {
			sLo := kb.BitFieldUExtract(sg16, kb.U32(grp*8), kb.C4)
			sHi := kb.BitFieldUExtract(sg16, kb.U32(grp*8+4), kb.C4)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2)), b.emitSWAR4(kb.Extract(gv2s[grp], 0), sc3, sLo))
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2+1)), b.emitSWAR4(kb.Extract(gv2s[grp], 1), sc3, sHi))
		}
		return
	}
	isLoHalf := kb.ULt(subIdx, kb.C2)
	byteShift := kb.IAdd(kb.Shl(kb.BitAnd(subIdx, kb.C1), kb.C4), b.wHalfShift)
	qhB := kb.BitFieldUExtract(kb.Select(isLoHalf, m.iq2sQh0, m.iq2sQh1), byteShift, kb.C8)
	scB := kb.BitFieldUExtract(kb.Select(isLoHalf, m.iq2sSc0, m.iq2sSc1), byteShift, kb.C8)
	scLo := kb.BitAnd(scB, b.c0F)
	scHi := kb.Shr(scB, kb.C4)
	scLo2p1 := kb.IAdd(kb.Shl(scLo, kb.C1), kb.C1)
	scHi2p1 := kb.IAdd(kb.Shl(scHi, kb.C1), kb.C1)
	sc3Lo := kb.IAdd(scLo2p1, kb.Shl(scLo2p1, kb.C1))
	sc3Hi := kb.IAdd(scHi2p1, kb.Shl(scHi2p1, kb.C1))
	q0 := kb.LoadU32(m.iq2sBlkAddr, ib32)
	q1 := kb.LoadU32(m.iq2sBlkAddr, kb.IAdd(ib32, kb.C1))
	qsW := kb.Select(m.iq2sIsOdd, q1, kb.BitOr(kb.Shr(q0, kb.C16), kb.Shl(q1, kb.C16)))
	sOff := kb.IAdd(kb.C8, ib32)
	s0 := kb.LoadU32(m.iq2sBlkAddr, sOff)
	s1 := kb.LoadU32(m.iq2sBlkAddr, kb.IAdd(sOff, kb.C1))
	sgW := kb.Select(m.iq2sIsOdd, s1, kb.BitOr(kb.Shr(s0, kb.C16), kb.Shl(s1, kb.C16)))
	var gv2s [4]ir.Val
	for grp := range uint32(4) {
		qsB := kb.BitFieldUExtract(qsW, kb.U32(grp*8), kb.C8)
		gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, kb.U32(8-grp*2)), kb.U32(0x300)))
		gv2s[grp] = kb.LoadShared(b.smemGrid, gIdx)
	}
	for grp := range uint32(4) {
		sc3 := sc3Lo
		if grp >= 2 {
			sc3 = sc3Hi
		}
		sLo := kb.BitFieldUExtract(sgW, kb.U32(grp*8), kb.C4)
		sHi := kb.BitFieldUExtract(sgW, kb.U32(grp*8+4), kb.C4)
		kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2)), b.emitSWAR4(kb.Extract(gv2s[grp], 0), sc3, sLo))
		kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2+1)), b.emitSWAR4(kb.Extract(gv2s[grp], 1), sc3, sHi))
	}
}

func (b *prefillMoEGateUpV2Builder) decodeIQ2XXS(m moeGateUpOuterMeta, subOff ir.Val) {
	kb := b.kb
	ib32 := kb.IAdd(kb.Shr(subOff, kb.C5), b.wHalf)
	if b.isM256 {
		bOff16 := kb.IMul(m.b256, b.c33)
		sub16 := kb.IAdd(bOff16, kb.IAdd(kb.C1, kb.Shl(ib32, kb.C2)))
		aux1 := kb.BitOr(kb.LoadU16(b.wRowBase, kb.IAdd(sub16, kb.C2)), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(sub16, kb.C3)), kb.C16))
		scNib := kb.Shr(aux1, kb.U32(28))
		sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
		sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
		qs16 := kb.LoadU16(b.wRowBase, kb.IAdd(sub16, b.wQuad))
		sgnBase := kb.IMul(b.wQuad, kb.U32(14))
		var gv2s, sgns [2]ir.Val
		for grp := range uint32(2) {
			gIdx := kb.BitFieldUExtract(qs16, kb.U32(grp*8), kb.C8)
			sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.IAdd(sgnBase, kb.U32(grp*7))), b.c127)
			sgnW := kb.LoadShared(b.smemSigns, kb.Shr(sgnIdx, kb.C2))
			sgns[grp] = kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
			gv2s[grp] = kb.LoadShared(b.smemGrid, gIdx)
		}
		for grp := range uint32(2) {
			sLo := kb.BitAnd(sgns[grp], b.c0F)
			sHi := kb.Shr(sgns[grp], kb.C4)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2)), b.emitSWAR4(kb.Extract(gv2s[grp], 0), sc3, sLo))
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2+1)), b.emitSWAR4(kb.Extract(gv2s[grp], 1), sc3, sHi))
		}
		return
	}
	uOff := kb.Shl(ib32, kb.C1)
	u0 := kb.LoadU32(m.iq2sBlkAddr, uOff)
	u1 := kb.LoadU32(m.iq2sBlkAddr, kb.IAdd(uOff, kb.C1))
	u2 := kb.LoadU32(m.iq2sBlkAddr, kb.IAdd(uOff, kb.C2))
	aux0 := kb.Select(m.iq2sIsOdd, u1, kb.BitOr(kb.Shr(u0, kb.C16), kb.Shl(u1, kb.C16)))
	aux1 := kb.Select(m.iq2sIsOdd, u2, kb.BitOr(kb.Shr(u1, kb.C16), kb.Shl(u2, kb.C16)))
	scNib := kb.Shr(aux1, kb.U32(28))
	sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
	sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
	var gv2s, sgns [4]ir.Val
	for grp := range uint32(4) {
		gIdx := kb.BitFieldUExtract(aux0, kb.U32(grp*8), kb.C8)
		sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.U32(grp*7)), b.c127)
		sgnW := kb.LoadShared(b.smemSigns, kb.Shr(sgnIdx, kb.C2))
		sgns[grp] = kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
		gv2s[grp] = kb.LoadShared(b.smemGrid, gIdx)
	}
	for grp := range uint32(4) {
		sLo := kb.BitAnd(sgns[grp], b.c0F)
		sHi := kb.Shr(sgns[grp], kb.C4)
		kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2)), b.emitSWAR4(kb.Extract(gv2s[grp], 0), sc3, sLo))
		kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(grp*2+1)), b.emitSWAR4(kb.Extract(gv2s[grp], 1), sc3, sHi))
	}
}

func (b *prefillMoEGateUpV2Builder) decodeQ2_0(colGlob ir.Val) {
	kb := b.kb
	blk := kb.Shr(colGlob, kb.C6)
	if b.isM256 {
		base16 := kb.IAdd(kb.IMul(blk, b.c9), kb.IAdd(kb.C1, kb.Shl(b.wSub4, kb.C1)))
		qw := kb.BitOr(kb.LoadU16(b.wRowBase, base16), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(base16, kb.C1)), kb.C16))
		for bi := range uint32(4) {
			b8 := kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(bi)), kb.Select(b.wRowOk, kb.LoadShared(b.smemGrid, b8), kb.C0))
		}
		return
	}
	u16Off := kb.IAdd(kb.C1, kb.Shl(b.wHalf, kb.C2))
	base16 := kb.IAdd(kb.IMul(blk, b.c9), u16Off)
	qw0 := kb.BitOr(kb.LoadU16(b.wRowBase, base16), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(base16, kb.C1)), kb.C16))
	qw1 := kb.BitOr(kb.LoadU16(b.wRowBase, kb.IAdd(base16, kb.C2)), kb.Shl(kb.LoadU16(b.wRowBase, kb.IAdd(base16, kb.C3)), kb.C16))
	qws := [2]ir.Val{qw0, qw1}
	for wIdx := range uint32(2) {
		for bi := range uint32(4) {
			b8 := kb.BitFieldUExtract(qws[wIdx], kb.U32(bi*8), kb.C8)
			kb.StoreShared(b.smemB, kb.IAdd(b.wSmOff, kb.U32(wIdx*4+bi)), kb.Select(b.wRowOk, kb.LoadShared(b.smemGrid, b8), kb.C0))
		}
	}
}

func (b *prefillMoEGateUpV2Builder) emitOuterLoop() {
	kb := b.kb
	kb.ForU32(kb.C0, b.K, b.outerStep, func(kOuter ir.Val) {
		m := b.loadOuterMeta(kOuter)
		for i := range 8 {
			kb.StoreLocal(b.vCS32[i], kb.WMMAZero(ir.TMatC_S32))
		}
		kb.ForU32(kb.C0, b.outerStep, b.c64, func(subOff ir.Val) {
			kBase := kb.IAdd(kOuter, subOff)
			kBaseV4 := kb.Shr(kBase, kb.C4)
			pX0 := kb.LoadVec4U32(b.xRowAddr[0], kBaseV4)
			pX1 := kb.LoadVec4U32(b.xRowAddr[1], kBaseV4)
			colGlob := kb.IAdd(kBase, b.wColTile)
			switch b.gType {
			case gguf.TypeIQ2_S:
				b.decodeIQ2S(m, subOff)
			case gguf.TypeIQ2_XXS:
				b.decodeIQ2XXS(m, subOff)
			case gguf.TypeQ2_0:
				b.decodeQ2_0(colGlob)
			}
			xs := [2]ir.Val{pX0, pX1}
			for rIdx := range uint32(2) {
				for wi := range uint32(4) {
					kb.StoreShared(b.smemA, kb.IAdd(b.smBaseX[rIdx], kb.U32(wi)), kb.Extract(xs[rIdx], wi))
				}
			}
			kb.WorkgroupBarrier()
			for ks := range uint32(4) {
				b0 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, b.smemB, kb.IAdd(b.subBOff, kb.U32(ks*4)), b.c20, ir.WMMAColMajor)
				b1 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, b.smemB, kb.IAdd(b.subBOff, kb.U32(16*20+ks*4)), b.c20, ir.WMMAColMajor)
				for hm := range uint32(4) {
					a := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, b.smemA, kb.IAdd(b.subMOff, kb.U32(hm*16*20+ks*4)), b.c20, ir.WMMARowMajor)
					kb.StoreLocal(b.vCS32[hm*2], kb.WMMAMulAdd(a, b0, kb.LoadLocal(b.vCS32[hm*2])))
					kb.StoreLocal(b.vCS32[hm*2+1], kb.WMMAMulAdd(a, b1, kb.LoadLocal(b.vCS32[hm*2+1])))
				}
			}
			kb.If(kb.ULt(kb.IAdd(subOff, b.c64), b.outerStep), func() {
				kb.WorkgroupBarrier()
			})
		})
		b.emitAccumScaled()
		kb.WorkgroupBarrier()
	})
}

func (b *prefillMoEGateUpV2Builder) emitAccumScaled() {
	kb := b.kb
	wSc0 := kb.LoadShared(b.smemD, kb.IAdd(b.subBBase, b.rnLane))
	wSc1 := kb.LoadShared(b.smemD, kb.IAdd(b.subBBase, kb.IAdd(b.c16, b.rnLane)))
	for hm := range uint32(4) {
		var xScs [8]ir.Val
		for eIdx := range uint32(8) {
			rm := kb.IAdd(b.rmBase, kb.U32(eIdx))
			mInWG := kb.IAdd(b.subMBase, kb.IAdd(kb.U32(hm*16), rm))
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

func (b *prefillMoEGateUpV2Builder) emitEpilogue() {
	kb := b.kb
	nDiv4 := kb.Shr(b.N, kb.C2)
	nBlkQ := kb.Shr(b.N, kb.C5)
	if b.quantBlk == 64 {
		nBlkQ = kb.Shr(b.N, kb.C6)
	}
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfInv127 := kb.F32(1.0 / 127.0)
	cfTiny := kb.F32(1e-30)
	isPackLeader := kb.IEq(kb.BitAnd(b.lane, kb.C3), kb.C0)
	packU32Col := kb.Shr(b.lane, kb.C2)

	nMHalves := uint32(1)
	nRR := uint32(4)
	rrShift := kb.C2
	if b.isM256 {
		nMHalves = 2
		nRR = 2
		rrShift = kb.C1
	}
	packStore := func(outRow, swi, maxAbs, blkCol32 ir.Val, writeSc bool, scBlkIdx ir.Val) {
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		if writeSc {
			kb.If(kb.IEq(b.lane, kb.C0), func() {
				kb.StoreF32(b.outScAddr, kb.IAdd(kb.IMul(outRow, nBlkQ), scBlkIdx), sc)
			})
		}
		q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToClampedS8(kb.FMul(swi, invSc), cfNeg127, cf127)), b.cFF)
		pk := kb.BitOr(
			kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
			kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), b.c24)),
		)
		kb.If(isPackLeader, func() {
			u32Col := kb.IAdd(kb.Shr(blkCol32, kb.C2), packU32Col)
			kb.StoreU32(b.outS8Addr, kb.IAdd(kb.IMul(outRow, nDiv4), u32Col), pk)
		})
	}
	for hm := range uint32(4) {
		for mHalf := range nMHalves {
			b.emitEpilogueHalf(hm, mHalf, nMHalves, nRR, rrShift, packStore)
		}
	}
}

func (b *prefillMoEGateUpV2Builder) emitEpilogueHalf(hm, mHalf, nMHalves, nRR uint32, rrShift ir.Val, packStore func(outRow, swi, maxAbs, blkCol32 ir.Val, writeSc bool, scBlkIdx ir.Val)) {
	kb := b.kb
	writeWave := kb.IEq(kb.Shr(b.subM, kb.C1), kb.U32(mHalf))
	subMInH := kb.BitAnd(b.subM, kb.C1)
	emitStoreHalf := func() {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			cLoc := kb.IAdd(kb.Shl(b.subN, kb.C5), kb.IAdd(kb.U32(hn*16), b.rnLane))
			for eIdx := range uint32(8) {
				rm := kb.IAdd(b.rmBase, kb.U32(eIdx))
				r32 := kb.IAdd(kb.Shl(subMInH, kb.C4), rm)
				smIdx := kb.IAdd(kb.Shl(r32, kb.C6), cLoc)
				bits := kb.F32ToU32Bits(kb.LoadLocal(b.accF32[ci][eIdx]))
				kb.IfElse(kb.IEq(b.subIsUp, kb.C0), func() {
					kb.StoreShared(b.smemA, smIdx, bits)
				}, func() {
					kb.StoreShared(b.smemB, smIdx, bits)
				})
			}
		}
	}
	if b.isM256 {
		kb.If(writeWave, emitStoreHalf)
	} else {
		emitStoreHalf()
	}
	kb.WorkgroupBarrier()
	for rr := range nRR {
		r32 := kb.IAdd(kb.Shl(b.subID, rrShift), kb.U32(rr))
		mSub := kb.IAdd(kb.U32(mHalf*2), kb.Shr(r32, kb.C4))
		rIn16 := kb.BitAnd(r32, b.c15)
		mInWG := kb.IAdd(kb.Shl(mSub, kb.C6), kb.IAdd(kb.U32(hm*16), rIn16))
		mLoc := kb.IAdd(b.mLocalBase, mInWG)
		kb.If(kb.ULt(mLoc, b.tokCnt), func() {
			rowBase := kb.Shl(r32, kb.C6)
			idx0 := kb.IAdd(rowBase, b.lane)
			idx1 := kb.IAdd(rowBase, kb.IAdd(kb.C32, b.lane))
			g0 := kb.U32BitsToF32(kb.LoadShared(b.smemA, idx0))
			u0 := kb.U32BitsToF32(kb.LoadShared(b.smemB, idx0))
			s0 := kb.FMul(kb.SiLU(g0), u0)
			g1 := kb.U32BitsToF32(kb.LoadShared(b.smemA, idx1))
			u1 := kb.U32BitsToF32(kb.LoadShared(b.smemB, idx1))
			s1 := kb.FMul(kb.SiLU(g1), u1)
			outRow := kb.IAdd(b.outOff, mLoc)
			if b.quantBlk == 64 {
				max64 := kb.SubgroupFMax(kb.FMax(kb.FAbs(s0), kb.FAbs(s1)))
				packStore(outRow, s0, max64, b.tileNBase, true, b.wgN)
				packStore(outRow, s1, max64, kb.IAdd(b.tileNBase, kb.C32), false, b.wgN)
			} else {
				max0 := kb.SubgroupFMax(kb.FAbs(s0))
				max1 := kb.SubgroupFMax(kb.FAbs(s1))
				b0 := kb.Shl(b.wgN, kb.C1)
				packStore(outRow, s0, max0, b.tileNBase, true, b0)
				packStore(outRow, s1, max1, kb.IAdd(b.tileNBase, kb.C32), true, kb.IAdd(b0, kb.C1))
			}
		})
	}
	if hm < 3 || mHalf+1 < nMHalves {
		kb.WorkgroupBarrier()
	}
}

func groupedFusedMoEGateUpS8V2Spec(gType gguf.TensorType, quantBlk, mTile int) rdna4.KernelSpec {
	if gType == gguf.TypeIQ2_S || gType == gguf.TypeIQ2_XXS {
		return BuildGroupedFusedMoEGateUpRawSpec(gType, quantBlk, mTile)
	}
	var b prefillMoEGateUpV2Builder
	b.init(gType, quantBlk, mTile)
	b.kb.If(b.kb.ULt(b.wgM, b.totalMTiles), func() {
		b.loadLUTs()
		b.emitSetupCoords()
		b.emitOuterLoop()
		b.emitEpilogue()
	})
	return b.kb.Build()
}
