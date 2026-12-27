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

func groupedFusedMoEGateUpS8V2Spec(gType gguf.TensorType, quantBlk int, mTile int) rdna4.KernelSpec {
	if gType == gguf.TypeIQ2_S || gType == gguf.TypeIQ2_XXS {
		return BuildGroupedFusedMoEGateUpRawSpec(gType, quantBlk, mTile)
	}
	isM256 := (mTile == 256)
	localX := uint32(256)
	if isM256 {
		localX = 512
	}
	name := fmt.Sprintf("GroupedFusedMoEGateUpS8V2_%s_q%d_m%d", gType.String(), quantBlk, mTile)
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c16 := kb.C16
	c20 := kb.U32(20)
	c24 := kb.U32(24)
	c33 := kb.U32(33)
	c41 := kb.U32(41)
	c63 := kb.U32(63)
	c64 := kb.U32(64)
	c127 := kb.U32(127)
	c256 := kb.U32(256)
	cFF := kb.U32(0xFF)
	c0F := kb.U32(0x0F)

	smemA := kb.DeclareSharedU32(uint32(mTile) * 20)
	smemB := kb.DeclareSharedU32(128 * 20)
	smemTok := kb.DeclareSharedU32(uint32(mTile))
	smemXSc := kb.DeclareSharedF32(uint32(mTile))
	smemD := kb.DeclareSharedF32(128)
	var smemGrid, smemSigns ir.SharedArray
	switch gType {
	case gguf.TypeIQ2_S:
		smemGrid = kb.DeclareSharedVec2U32(1024)
	case gguf.TypeIQ2_XXS:
		smemGrid = kb.DeclareSharedVec2U32(256)
		smemSigns = kb.DeclareSharedU32(32)
	case gguf.TypeQ2_0:
		smemGrid = kb.DeclareSharedU32(256)
	default:
		panic(fmt.Sprintf("GroupedFusedMoEGateUpS8V2Spec: unsupported type %s", gType))
	}

	var accF32 [8][8]ir.LocalVar
	for t := 0; t < 8; t++ {
		for e := 0; e < 8; e++ {
			accF32[t][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	var vCS32 [8]ir.LocalVar
	for i := 0; i < 8; i++ {
		vCS32[i] = kb.DeclareLocal(ir.TMatC_S32, kb.WMMAZero(ir.TMatC_S32))
	}

	jobsAddr := kb.ArgU64(0)
	tileMapAddr := kb.ArgU64(1)
	xS8Addr := kb.ArgU64(2)
	xScAddr := kb.ArgU64(3)
	bucketIdxAddr := kb.ArgU64(4)
	outS8Addr := kb.ArgU64(5)
	outScAddr := kb.ArgU64(6)
	lutAddr := kb.ArgU64(7)
	lut2Addr := kb.ArgU64(8)
	N := kb.ArgU32(9)
	K := kb.ArgU32(10)
	totalMTiles := kb.ArgU32(11)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C2)
	subN := kb.BitAnd(kb.Shr(subID, kb.C1), kb.C1)
	subIsUp := kb.BitAnd(subID, kb.C1)

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		switch gType {
		case gguf.TypeIQ2_S:
			nGridPasses := uint32(2)
			if isM256 {
				nGridPasses = 1
			}
			for i := uint32(0); i < nGridPasses; i++ {
				v4Idx := kb.IAdd(lid, kb.U32(i*256))
				gv := kb.LoadVec4U32(lutAddr, v4Idx)
				v20 := kb.ConstructVec2U32(kb.Extract(gv, 0), kb.Extract(gv, 1))
				v21 := kb.ConstructVec2U32(kb.Extract(gv, 2), kb.Extract(gv, 3))
				smBase := kb.Shl(v4Idx, kb.C1)
				kb.StoreShared(smemGrid, smBase, v20)
				kb.StoreShared(smemGrid, kb.IAdd(smBase, kb.C1), v21)
			}
		case gguf.TypeIQ2_XXS:
			kb.If(kb.ULt(lid, c256), func() {
				v2 := kb.ConstructVec2U32(kb.LoadU32(lutAddr, kb.Shl(lid, kb.C1)), kb.LoadU32(lutAddr, kb.IAdd(kb.Shl(lid, kb.C1), kb.C1)))
				kb.StoreShared(smemGrid, lid, v2)
			})
			kb.If(kb.ULt(lid, kb.C32), func() {
				kb.StoreShared(smemSigns, lid, kb.LoadU32(lut2Addr, lid))
			})
		case gguf.TypeQ2_0:
			kb.If(kb.ULt(lid, c256), func() {
				cS1 := kb.S32(1)
				var bs [4]ir.Val
				for k := uint32(0); k < 4; k++ {
					q := kb.BitFieldUExtract(lid, kb.U32(k*2), kb.C2)
					qS := kb.ISub(kb.BitcastS32(q), cS1)
					bs[k] = kb.BitAnd(kb.BitcastU32(qS), cFF)
				}
				pk := kb.BitOr(
					kb.BitOr(bs[0], kb.Shl(bs[1], kb.C8)),
					kb.BitOr(kb.Shl(bs[2], kb.C16), kb.Shl(bs[3], c24)),
				)
				kb.StoreShared(smemGrid, lid, pk)
			})
		}

		jobIdx := kb.LoadU32(tileMapAddr, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapAddr, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
		bdaGate := kb.LoadU64(jobBase, kb.C0)
		bdaUp := kb.LoadU64(jobBase, kb.C1)
		tokOff := kb.LoadU32(jobBase, kb.C6)
		tokCnt := kb.LoadU32(jobBase, kb.C7)
		outOff := kb.LoadU32(jobBase, kb.C8)

		cMTile := kb.U32(uint32(mTile))
		kb.If(kb.ULt(lid, cMTile), func() {
			mLoc := kb.IAdd(mLocalBase, lid)
			mSafe := kb.Select(kb.ULt(mLoc, tokCnt), mLoc, kb.C0)
			kb.StoreShared(smemTok, lid, kb.LoadU32(bucketIdxAddr, kb.IAdd(tokOff, mSafe)))
		})
		kb.WorkgroupBarrier()

		tileNBase := kb.IMul(wgN, c64)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlk256 := kb.Shr(K, kb.C8)
		cStride := c20

		ldRow0 := kb.Shr(lid, kb.C2)
		ldColV4 := kb.BitAnd(lid, kb.C3)
		ldColU32 := kb.Shl(ldColV4, kb.C2)

		var wRowMerged, wHalf, wQuad, wSub4, wSmOff, isScW, wColInTile ir.Val
		if isM256 {
			wRowMerged = kb.Shr(lid, kb.C2)
			wSub4 = kb.BitAnd(lid, kb.C3)
			wHalf = kb.Shr(wSub4, kb.C1)
			wQuad = kb.BitAnd(wSub4, kb.C1)
			wColInTile = kb.Shl(wSub4, kb.C4)
			wSmOff = kb.IAdd(kb.IMul(wRowMerged, cStride), kb.Shl(wSub4, kb.C2))
			isScW = kb.IEq(wSub4, kb.C0)
		} else {
			wRowMerged = kb.Shr(lid, kb.C1)
			wHalf = kb.BitAnd(lid, kb.C1)
			wColInTile = kb.Shl(wHalf, kb.C5)
			wSmOff = kb.IAdd(kb.IMul(wRowMerged, cStride), kb.Shl(wHalf, kb.C3))
			isScW = kb.IEq(wHalf, kb.C0)
		}
		wIsUpDec := kb.UGe(wRowMerged, c64)
		wRowLoc := kb.BitAnd(wRowMerged, c63)
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(wRowOk, wRowGlob, kb.C0)
		wMatAddr := kb.Select(wIsUpDec, bdaUp, bdaGate)

		var rowBytes ir.Val
		switch gType {
		case gguf.TypeIQ2_S:
			rowBytes = kb.IMul(kb.Shr(K, kb.C8), kb.U32(82))
		case gguf.TypeIQ2_XXS:
			rowBytes = kb.IMul(kb.Shr(K, kb.C8), kb.U32(66))
		case gguf.TypeQ2_0:
			rowBytes = kb.IMul(kb.Shr(K, kb.C6), kb.U32(18))
		}
		wRowBase := kb.IAddU64(wMatAddr, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))

		subMBase := kb.Shl(subM, kb.C6)
		subBBase := kb.IAdd(kb.Shl(subIsUp, kb.C6), kb.Shl(subN, kb.C5))
		subMOff := kb.IMul(subMBase, cStride)
		subBOff := kb.IMul(subBBase, cStride)

		outerStep := c256
		if gType == gguf.TypeQ2_0 {
			outerStep = c64
		}
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		var smBaseX [2]ir.Val
		var xRowAddr [2]ir.Val
		xRowStep := uint32(mTile / 2)
		c16U64 := kb.U64(16)
		for rIdx := uint32(0); rIdx < 2; rIdx++ {
			rLoc := kb.IAdd(ldRow0, kb.U32(rIdx*xRowStep))
			smBaseX[rIdx] = kb.IAdd(kb.IMul(rLoc, cStride), ldColU32)
			srcTok := kb.LoadShared(smemTok, rLoc)
			v4Off := kb.IAdd(kb.IMul(srcTok, kDiv16), ldColV4)
			xRowAddr[rIdx] = kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4Off), c16U64))
		}
		isScLid := kb.ULt(lid, cMTile)
		scMLoc := kb.IAdd(mLocalBase, kb.Select(isScLid, lid, kb.C0))
		scMOk := kb.ULt(scMLoc, tokCnt)
		scRowBase := kb.IMul(kb.LoadShared(smemTok, kb.Select(isScLid, lid, kb.C0)), nBlk256)

		c00FF00FF := kb.U32(0x00FF00FF)
		cFF00FF00 := kb.U32(0xFF00FF00)
		c00100010 := kb.U32(0x00100010)
		c00204081 := kb.U32(0x00204081)
		c01010101 := kb.U32(0x01010101)
		cfFourThirds := kb.F32(4.0 / 3.0)
		c9 := kb.U32(9)
		wHalfShift := kb.Shl(wHalf, kb.C3)

		emitSWAR4 := func(gw, sc3, s4 ir.Val) ir.Val {
			even := kb.BitAnd(gw, c00FF00FF)
			odd := kb.BitAnd(kb.Shr(gw, kb.C8), c00FF00FF)
			pE := kb.BitAnd(kb.Shr(kb.IAdd(kb.IMul(even, sc3), c00100010), kb.C5), c00FF00FF)
			pO := kb.BitAnd(kb.Shl(kb.IAdd(kb.IMul(odd, sc3), c00100010), kb.C3), cFF00FF00)
			p := kb.BitOr(pE, pO)
			t := kb.BitAnd(kb.IMul(s4, c00204081), c01010101)
			mask := kb.ISub(kb.Shl(t, kb.C8), t)
			return kb.IAdd(kb.BitXor(p, mask), t)
		}

		kb.ForU32(kb.C0, K, outerStep, func(kOuter ir.Val) {
			b256 := kb.Shr(kOuter, kb.C8)
			kb.If(isScLid, func() {
				sc := kb.Select(scMOk, kb.LoadF32(xScAddr, kb.IAdd(scRowBase, b256)), kb.CF0)
				kb.StoreShared(smemXSc, lid, sc)
			})
			var iq2sBlkAddr, iq2sIsOdd, iq2sQh0, iq2sQh1, iq2sSc0, iq2sSc1, m256BOff16, m256Qh16, m256Sc16 ir.Val
			if gType == gguf.TypeIQ2_S && !isM256 {
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c41)
				iq2sIsOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(iq2sIsOdd, c20, kb.C0))
				iq2sBlkAddr = kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.U64(4)))
				kb.If(isScW, func() {
					dWord := kb.LoadU32(iq2sBlkAddr, kb.C0)
					dRaw := kb.Select(iq2sIsOdd, kb.Shr(dWord, kb.C16), dWord)
					dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
					kb.StoreShared(smemD, wRowMerged, kb.Select(wRowOk, dVal, kb.CF0))
				})
				metaOff := kb.IAdd(c16, kb.Shl(wHalf, kb.C1))
				a0 := kb.LoadU32(iq2sBlkAddr, metaOff)
				a1 := kb.LoadU32(iq2sBlkAddr, kb.IAdd(metaOff, kb.C1))
				a2 := kb.LoadU32(iq2sBlkAddr, kb.IAdd(metaOff, kb.C2))
				m0 := kb.Select(iq2sIsOdd, a1, kb.BitOr(kb.Shr(a0, kb.C16), kb.Shl(a1, kb.C16)))
				m1 := kb.Select(iq2sIsOdd, a2, kb.BitOr(kb.Shr(a1, kb.C16), kb.Shl(a2, kb.C16)))
				m0Oth := kb.SubgroupShuffleXor(m0, kb.C1)
				m1Oth := kb.SubgroupShuffleXor(m1, kb.C1)
				iq2sQh0 = kb.Select(isScW, m0, m0Oth)
				iq2sQh1 = kb.Select(isScW, m1, m1Oth)
				iq2sSc0 = kb.Select(isScW, m0Oth, m0)
				iq2sSc1 = kb.Select(isScW, m1Oth, m1)
			} else if gType == gguf.TypeIQ2_XXS && !isM256 {
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c33)
				iq2sIsOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(iq2sIsOdd, c16, kb.C0))
				iq2sBlkAddr = kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.U64(4)))
				kb.If(isScW, func() {
					dWord := kb.LoadU32(iq2sBlkAddr, kb.C0)
					dRaw := kb.Select(iq2sIsOdd, kb.Shr(dWord, kb.C16), dWord)
					dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
					kb.StoreShared(smemD, wRowMerged, kb.Select(wRowOk, dVal, kb.CF0))
				})
			} else {
				if gType == gguf.TypeIQ2_S && isM256 {
					m256BOff16 = kb.IMul(b256, c41)
					m256Qh16 = kb.LoadU16(wRowBase, kb.IAdd(m256BOff16, kb.IAdd(c33, wSub4)))
					m256Sc16 = kb.LoadU16(wRowBase, kb.IAdd(m256BOff16, kb.IAdd(kb.U32(37), wSub4)))
				}
				kb.If(isScW, func() {
					var dVal ir.Val
					switch gType {
					case gguf.TypeIQ2_S:
						dVal = kb.FMul(kb.UnpackFP16Low(kb.LoadU16(wRowBase, m256BOff16)), cfFourThirds)
					case gguf.TypeIQ2_XXS:
						dVal = kb.FMul(kb.UnpackFP16Low(kb.LoadU16(wRowBase, kb.IMul(b256, c33))), cfFourThirds)
					case gguf.TypeQ2_0:
						dVal = kb.UnpackFP16Low(kb.LoadU16(wRowBase, kb.IMul(kb.Shr(kOuter, kb.C6), c9)))
					}
					kb.StoreShared(smemD, wRowMerged, kb.Select(wRowOk, dVal, kb.CF0))
				})
			}
			for i := 0; i < 8; i++ {
				kb.StoreLocal(vCS32[i], kb.WMMAZero(ir.TMatC_S32))
			}

			kb.ForU32(kb.C0, outerStep, c64, func(subOff ir.Val) {
				kBase := kb.IAdd(kOuter, subOff)
				kBaseV4 := kb.Shr(kBase, kb.C4)
				pX0 := kb.LoadVec4U32(xRowAddr[0], kBaseV4)
				pX1 := kb.LoadVec4U32(xRowAddr[1], kBaseV4)

				colGlob := kb.IAdd(kBase, wColInTile)
				switch gType {
				case gguf.TypeIQ2_S:
					subIdx := kb.Shr(subOff, kb.C6)
					ib32 := kb.IAdd(kb.Shl(subIdx, kb.C1), wHalf)
					if isM256 {
						srcLane := kb.BitOr(kb.BitAnd(lane, kb.U32(0xFFFFFFFC)), subIdx)
						qhB := kb.BitFieldUExtract(kb.SubgroupShuffle(m256Qh16, srcLane), wHalfShift, kb.C8)
						scB := kb.BitFieldUExtract(kb.SubgroupShuffle(m256Sc16, srcLane), wHalfShift, kb.C8)
						wQuad4 := kb.Shl(wQuad, kb.C2)
						scNib := kb.BitFieldUExtract(scB, wQuad4, kb.C4)
						sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
						sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
						qh4 := kb.Shr(qhB, wQuad4)
						qs16 := kb.LoadU16(wRowBase, kb.IAdd(m256BOff16, kb.IAdd(kb.C1, kb.IAdd(kb.Shl(ib32, kb.C1), wQuad))))
						sg16 := kb.LoadU16(wRowBase, kb.IAdd(m256BOff16, kb.IAdd(kb.U32(17), kb.IAdd(kb.Shl(ib32, kb.C1), wQuad))))
						var gv2s [2]ir.Val
						for grp := uint32(0); grp < 2; grp++ {
							qsB := kb.BitFieldUExtract(qs16, kb.U32(grp*8), kb.C8)
							gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qh4, kb.U32(8-grp*2)), kb.U32(0x300)))
							gv2s[grp] = kb.LoadShared(smemGrid, gIdx)
						}
						for grp := uint32(0); grp < 2; grp++ {
							gw0 := kb.Extract(gv2s[grp], 0)
							gw1 := kb.Extract(gv2s[grp], 1)
							sLo := kb.BitFieldUExtract(sg16, kb.U32(grp*8), kb.C4)
							sHi := kb.BitFieldUExtract(sg16, kb.U32(grp*8+4), kb.C4)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					} else {
						isLoHalf := kb.ULt(subIdx, kb.C2)
						byteShift := kb.IAdd(kb.Shl(kb.BitAnd(subIdx, kb.C1), kb.C4), wHalfShift)
						qhB := kb.BitFieldUExtract(kb.Select(isLoHalf, iq2sQh0, iq2sQh1), byteShift, kb.C8)
						scB := kb.BitFieldUExtract(kb.Select(isLoHalf, iq2sSc0, iq2sSc1), byteShift, kb.C8)
						scLo := kb.BitAnd(scB, c0F)
						scHi := kb.Shr(scB, kb.C4)
						scLo2p1 := kb.IAdd(kb.Shl(scLo, kb.C1), kb.C1)
						scHi2p1 := kb.IAdd(kb.Shl(scHi, kb.C1), kb.C1)
						sc3Lo := kb.IAdd(scLo2p1, kb.Shl(scLo2p1, kb.C1))
						sc3Hi := kb.IAdd(scHi2p1, kb.Shl(scHi2p1, kb.C1))
						q0 := kb.LoadU32(iq2sBlkAddr, ib32)
						q1 := kb.LoadU32(iq2sBlkAddr, kb.IAdd(ib32, kb.C1))
						qsW := kb.Select(iq2sIsOdd, q1, kb.BitOr(kb.Shr(q0, kb.C16), kb.Shl(q1, kb.C16)))
						sOff := kb.IAdd(kb.C8, ib32)
						s0 := kb.LoadU32(iq2sBlkAddr, sOff)
						s1 := kb.LoadU32(iq2sBlkAddr, kb.IAdd(sOff, kb.C1))
						sgW := kb.Select(iq2sIsOdd, s1, kb.BitOr(kb.Shr(s0, kb.C16), kb.Shl(s1, kb.C16)))
						var gv2s [4]ir.Val
						for grp := uint32(0); grp < 4; grp++ {
							qsB := kb.BitFieldUExtract(qsW, kb.U32(grp*8), kb.C8)
							gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, kb.U32(8-grp*2)), kb.U32(0x300)))
							gv2s[grp] = kb.LoadShared(smemGrid, gIdx)
						}
						for grp := uint32(0); grp < 4; grp++ {
							sc3 := sc3Lo
							if grp >= 2 {
								sc3 = sc3Hi
							}
							gw0 := kb.Extract(gv2s[grp], 0)
							gw1 := kb.Extract(gv2s[grp], 1)
							sLo := kb.BitFieldUExtract(sgW, kb.U32(grp*8), kb.C4)
							sHi := kb.BitFieldUExtract(sgW, kb.U32(grp*8+4), kb.C4)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeIQ2_XXS:
					ib32 := kb.IAdd(kb.Shr(subOff, kb.C5), wHalf)
					if isM256 {
						bOff16 := kb.IMul(b256, c33)
						sub16 := kb.IAdd(bOff16, kb.IAdd(kb.C1, kb.Shl(ib32, kb.C2)))
						aux1 := kb.BitOr(kb.LoadU16(wRowBase, kb.IAdd(sub16, kb.C2)), kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(sub16, kb.C3)), kb.C16))
						scNib := kb.Shr(aux1, kb.U32(28))
						sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
						sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
						qs16 := kb.LoadU16(wRowBase, kb.IAdd(sub16, wQuad))
						sgnBase := kb.IMul(wQuad, kb.U32(14))
						var gv2s [2]ir.Val
						var sgns [2]ir.Val
						for grp := uint32(0); grp < 2; grp++ {
							gIdx := kb.BitFieldUExtract(qs16, kb.U32(grp*8), kb.C8)
							sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.IAdd(sgnBase, kb.U32(grp*7))), c127)
							sgnW := kb.LoadShared(smemSigns, kb.Shr(sgnIdx, kb.C2))
							sgns[grp] = kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
							gv2s[grp] = kb.LoadShared(smemGrid, gIdx)
						}
						for grp := uint32(0); grp < 2; grp++ {
							gw0 := kb.Extract(gv2s[grp], 0)
							gw1 := kb.Extract(gv2s[grp], 1)
							sLo := kb.BitAnd(sgns[grp], c0F)
							sHi := kb.Shr(sgns[grp], kb.C4)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					} else {
						uOff := kb.Shl(ib32, kb.C1)
						u0 := kb.LoadU32(iq2sBlkAddr, uOff)
						u1 := kb.LoadU32(iq2sBlkAddr, kb.IAdd(uOff, kb.C1))
						u2 := kb.LoadU32(iq2sBlkAddr, kb.IAdd(uOff, kb.C2))
						aux0 := kb.Select(iq2sIsOdd, u1, kb.BitOr(kb.Shr(u0, kb.C16), kb.Shl(u1, kb.C16)))
						aux1 := kb.Select(iq2sIsOdd, u2, kb.BitOr(kb.Shr(u1, kb.C16), kb.Shl(u2, kb.C16)))
						scNib := kb.Shr(aux1, kb.U32(28))
						sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
						sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
						var gv2s [4]ir.Val
						var sgns [4]ir.Val
						for grp := uint32(0); grp < 4; grp++ {
							gIdx := kb.BitFieldUExtract(aux0, kb.U32(grp*8), kb.C8)
							sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.U32(grp*7)), c127)
							sgnW := kb.LoadShared(smemSigns, kb.Shr(sgnIdx, kb.C2))
							sgns[grp] = kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
							gv2s[grp] = kb.LoadShared(smemGrid, gIdx)
						}
						for grp := uint32(0); grp < 4; grp++ {
							gw0 := kb.Extract(gv2s[grp], 0)
							gw1 := kb.Extract(gv2s[grp], 1)
							sLo := kb.BitAnd(sgns[grp], c0F)
							sHi := kb.Shr(sgns[grp], kb.C4)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeQ2_0:
					b := kb.Shr(colGlob, kb.C6)
					if isM256 {
						base16 := kb.IAdd(kb.IMul(b, c9), kb.IAdd(kb.C1, kb.Shl(wSub4, kb.C1)))
						qw := kb.BitOr(kb.LoadU16(wRowBase, base16), kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(base16, kb.C1)), kb.C16))
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(bi)), kb.Select(wRowOk, kb.LoadShared(smemGrid, b8), kb.C0))
						}
					} else {
						u16Off := kb.IAdd(kb.C1, kb.Shl(wHalf, kb.C2))
						base16 := kb.IAdd(kb.IMul(b, c9), u16Off)
						qw0 := kb.BitOr(kb.LoadU16(wRowBase, base16), kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(base16, kb.C1)), kb.C16))
						qw1 := kb.BitOr(kb.LoadU16(wRowBase, kb.IAdd(base16, kb.C2)), kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(base16, kb.C3)), kb.C16))
						qws := [2]ir.Val{qw0, qw1}
						for wIdx := uint32(0); wIdx < 2; wIdx++ {
							for bi := uint32(0); bi < 4; bi++ {
								b8 := kb.BitFieldUExtract(qws[wIdx], kb.U32(bi*8), kb.C8)
								kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(wIdx*4+bi)), kb.Select(wRowOk, kb.LoadShared(smemGrid, b8), kb.C0))
							}
						}
					}
				}

				xs := [2]ir.Val{pX0, pX1}
				for rIdx := uint32(0); rIdx < 2; rIdx++ {
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreShared(smemA, kb.IAdd(smBaseX[rIdx], kb.U32(wi)), kb.Extract(xs[rIdx], wi))
					}
				}
				kb.WorkgroupBarrier()
				for ks := uint32(0); ks < 4; ks++ {
					b0 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subBOff, kb.U32(ks*4)), cStride, ir.WMMAColMajor)
					b1 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subBOff, kb.U32(16*20+ks*4)), cStride, ir.WMMAColMajor)
					for hm := uint32(0); hm < 4; hm++ {
						a := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemA, kb.IAdd(subMOff, kb.U32(hm*16*20+ks*4)), cStride, ir.WMMARowMajor)
						kb.StoreLocal(vCS32[hm*2], kb.WMMAMulAdd(a, b0, kb.LoadLocal(vCS32[hm*2])))
						kb.StoreLocal(vCS32[hm*2+1], kb.WMMAMulAdd(a, b1, kb.LoadLocal(vCS32[hm*2+1])))
					}
				}
				kb.If(kb.ULt(kb.IAdd(subOff, c64), outerStep), func() {
					kb.WorkgroupBarrier()
				})
			})

			wSc0 := kb.LoadShared(smemD, kb.IAdd(subBBase, rnLane))
			wSc1 := kb.LoadShared(smemD, kb.IAdd(subBBase, kb.IAdd(c16, rnLane)))
			for hm := uint32(0); hm < 4; hm++ {
				var xScs [8]ir.Val
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.U32(eIdx))
					mInWG := kb.IAdd(subMBase, kb.IAdd(kb.U32(hm*16), rm))
					xScs[eIdx] = kb.LoadShared(smemXSc, mInWG)
				}
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					wSc := wSc0
					if hn == 1 {
						wSc = wSc1
					}
					mat := kb.LoadLocal(vCS32[ci])
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						s32Val := kb.WMMAExtract(mat, eIdx)
						kb.StoreLocal(accF32[ci][eIdx], kb.FMA(kb.S32ToF32(s32Val), kb.FMul(xScs[eIdx], wSc), kb.LoadLocal(accF32[ci][eIdx])))
					}
				}
			}
			kb.WorkgroupBarrier()
		})

		// Epilogue: Fused SwiGLU + Per-32 (or Per-64) S8 Quantization
		nDiv4 := kb.Shr(N, kb.C2)
		nBlkQ := kb.Shr(N, kb.C5)
		if quantBlk == 64 {
			nBlkQ = kb.Shr(N, kb.C6)
		}
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfInv127 := kb.F32(1.0 / 127.0)
		cfTiny := kb.F32(1e-30)
		isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		packU32Col := kb.Shr(lane, kb.C2)

		nMHalves := uint32(1)
		nRR := uint32(4)
		rrShift := kb.C2
		if isM256 {
			nMHalves = 2
			nRR = 2
			rrShift = kb.C1
		}
		for hm := uint32(0); hm < 4; hm++ {
			for mHalf := uint32(0); mHalf < nMHalves; mHalf++ {
				writeWave := kb.IEq(kb.Shr(subM, kb.C1), kb.U32(mHalf))
				subMInH := kb.BitAnd(subM, kb.C1)
				emitStoreHalf := func() {
					for hn := uint32(0); hn < 2; hn++ {
						ci := hm*2 + hn
						cLoc := kb.IAdd(kb.Shl(subN, kb.C5), kb.IAdd(kb.U32(hn*16), rnLane))
						for eIdx := uint32(0); eIdx < 8; eIdx++ {
							rm := kb.IAdd(rmBase, kb.U32(eIdx))
							r32 := kb.IAdd(kb.Shl(subMInH, kb.C4), rm)
							smIdx := kb.IAdd(kb.Shl(r32, kb.C6), cLoc)
							bits := kb.F32ToU32Bits(kb.LoadLocal(accF32[ci][eIdx]))
							kb.IfElse(kb.IEq(subIsUp, kb.C0), func() {
								kb.StoreShared(smemA, smIdx, bits)
							}, func() {
								kb.StoreShared(smemB, smIdx, bits)
							})
						}
					}
				}
				if isM256 {
					kb.If(writeWave, emitStoreHalf)
				} else {
					emitStoreHalf()
				}
				kb.WorkgroupBarrier()

				for rr := uint32(0); rr < nRR; rr++ {
					r32 := kb.IAdd(kb.Shl(subID, rrShift), kb.U32(rr))
					mSub := kb.IAdd(kb.U32(mHalf*2), kb.Shr(r32, kb.C4))
					rIn16 := kb.BitAnd(r32, c15)
					mInWG := kb.IAdd(kb.Shl(mSub, kb.C6), kb.IAdd(kb.U32(hm*16), rIn16))
					mLoc := kb.IAdd(mLocalBase, mInWG)
					kb.If(kb.ULt(mLoc, tokCnt), func() {
						rowBase := kb.Shl(r32, kb.C6)
						idx0 := kb.IAdd(rowBase, lane)
						idx1 := kb.IAdd(rowBase, kb.IAdd(kb.C32, lane))
						g0 := kb.U32BitsToF32(kb.LoadShared(smemA, idx0))
						u0 := kb.U32BitsToF32(kb.LoadShared(smemB, idx0))
						s0 := kb.FMul(kb.SiLU(g0), u0)
						g1 := kb.U32BitsToF32(kb.LoadShared(smemA, idx1))
						u1 := kb.U32BitsToF32(kb.LoadShared(smemB, idx1))
						s1 := kb.FMul(kb.SiLU(g1), u1)

						outRow := kb.IAdd(outOff, mLoc)
						emitPackStore32 := func(swi, maxAbs, blkCol32 ir.Val, writeSc bool, scBlkIdx ir.Val) {
							sc := kb.FMul(maxAbs, cfInv127)
							invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
							if writeSc {
								kb.If(kb.IEq(lane, kb.C0), func() {
									kb.StoreF32(outScAddr, kb.IAdd(kb.IMul(outRow, nBlkQ), scBlkIdx), sc)
								})
							}
							q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToClampedS8(kb.FMul(swi, invSc), cfNeg127, cf127)), cFF)
							pk := kb.BitOr(
								kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
								kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
							)
							kb.If(isPackLeader, func() {
								u32Col := kb.IAdd(kb.Shr(blkCol32, kb.C2), packU32Col)
								kb.StoreU32(outS8Addr, kb.IAdd(kb.IMul(outRow, nDiv4), u32Col), pk)
							})
						}

						if quantBlk == 64 {
							max64 := kb.SubgroupFMax(kb.FMax(kb.FAbs(s0), kb.FAbs(s1)))
							emitPackStore32(s0, max64, tileNBase, true, wgN)
							emitPackStore32(s1, max64, kb.IAdd(tileNBase, kb.C32), false, wgN)
						} else {
							max0 := kb.SubgroupFMax(kb.FAbs(s0))
							max1 := kb.SubgroupFMax(kb.FAbs(s1))
							b0 := kb.Shl(wgN, kb.C1)
							emitPackStore32(s0, max0, tileNBase, true, b0)
							emitPackStore32(s1, max1, kb.IAdd(tileNBase, kb.C32), true, kb.IAdd(b0, kb.C1))
						}
					})
				}
				if hm < 3 || mHalf+1 < nMHalves {
					kb.WorkgroupBarrier()
				}
			}
		}
	})
	return kb.Build()
}

// GroupedFusedMoEDownS8V2Spec builds the M_tile=128 x N_tile=128 Grouped Fused MoE Down kernel.
// Grid = (ceil(N/128) = 20, TotalMTiles, 1), localX = 256.
func GroupedFusedMoEDownS8V2Spec(dType gguf.TensorType) rdna4.KernelSpec {
	if dType == gguf.TypeIQ4_NL || dType == gguf.TypeQ2_0 || dType == gguf.TypeQ5_0 {
		return BuildGroupedFusedMoEDownRawSpec(dType, false)
	}
	const localX = 256
	const mTile = 128
	name := fmt.Sprintf("GroupedFusedMoEDownS8V2_%s", dType.String())
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	isQ2 := (dType == gguf.TypeQ2_0)
	isIQ4 := (dType == gguf.TypeIQ4_NL)
	isDual32 := isIQ4
	isK64 := isQ2 || isIQ4
	var kStep uint32 = 32
	var smStride uint32 = 12
	var ksCount uint32 = 2
	if isK64 {
		kStep = 64
		smStride = 18
		ksCount = 4
	}

	c15 := kb.U32(15)
	c16 := kb.C16
	c24 := kb.U32(24)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	cKStep := kb.U32(kStep)
	cStride := kb.U32(smStride)
	cFF := kb.U32(0xFF)
	cFF00 := kb.U32(0xFF00)

	smemA := kb.DeclareSharedU32(mTile * smStride)
	smemB := kb.DeclareSharedU32(128 * smStride)
	scLenX := uint32(mTile)
	scLenW := uint32(128)
	if isDual32 {
		scLenX = mTile * 2
		scLenW = 256
	}
	smemXSc := kb.DeclareSharedF32(scLenX)
	smemD := kb.DeclareSharedF32(scLenW)
	lutLen := uint32(16)
	if isK64 {
		lutLen = 256
	}
	smemLut := kb.DeclareSharedU32(lutLen)

	var accF32 [8][8]ir.LocalVar
	for t := 0; t < 8; t++ {
		for e := 0; e < 8; e++ {
			accF32[t][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	jobsAddr := kb.ArgU64(0)
	tileMapAddr := kb.ArgU64(1)
	xS8Addr := kb.ArgU64(2)
	xScAddr := kb.ArgU64(3)
	outF16Addr := kb.ArgU64(5)
	lutAddr := kb.ArgU64(7)
	N := kb.ArgU32(9)
	K := kb.ArgU32(10)
	totalMTiles := kb.ArgU32(11)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C2)
	subN := kb.BitAnd(subID, kb.C3)

	if isIQ4 {
		kb.If(kb.ULt(lid, c256), func() {
			sLo := kb.LoadS8(lutAddr, kb.BitAnd(lid, c15))
			sHi := kb.LoadS8(lutAddr, kb.Shr(lid, kb.C4))
			pk := kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), cFF), kb.C8))
			kb.StoreShared(smemLut, lid, pk)
		})
		kb.WorkgroupBarrier()
	} else if isQ2 {
		kb.If(kb.ULt(lid, c256), func() {
			cS1 := kb.S32(1)
			var bs [4]ir.Val
			for k := uint32(0); k < 4; k++ {
				q := kb.BitFieldUExtract(lid, kb.U32(k*2), kb.C2)
				qS := kb.ISub(kb.BitcastS32(q), cS1)
				bs[k] = kb.BitAnd(kb.BitcastU32(qS), cFF)
			}
			pk := kb.BitOr(
				kb.BitOr(bs[0], kb.Shl(bs[1], kb.C8)),
				kb.BitOr(kb.Shl(bs[2], kb.C16), kb.Shl(bs[3], c24)),
			)
			kb.StoreShared(smemLut, lid, pk)
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		jobIdx := kb.LoadU32(tileMapAddr, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapAddr, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
		bdaDown := kb.LoadU64(jobBase, kb.C2)
		tokCnt := kb.LoadU32(jobBase, kb.C7)
		outOff := kb.LoadU32(jobBase, kb.C8)

		tileNBase := kb.IMul(wgN, c128)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlkX := kb.Shr(K, kb.C5)
		if isQ2 {
			nBlkX = kb.Shr(K, kb.C6)
		}

		wRowLoc := kb.Shr(lid, kb.C1)
		wHalf := kb.BitAnd(lid, kb.C1)
		isFirstH := kb.IEq(wHalf, kb.C0)
		wHShift := kb.C2
		if isK64 {
			wHShift = kb.C3
		}
		wSmOff := kb.IAdd(kb.IMul(wRowLoc, cStride), kb.Shl(wHalf, wHShift))
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(wRowOk, wRowGlob, kb.C0)

		var rowBytes ir.Val
		if isIQ4 {
			rowBytes = kb.IMul(kb.Shr(K, kb.C5), kb.U32(18))
		} else if isQ2 {
			rowBytes = kb.IMul(kb.Shr(K, kb.C6), kb.U32(18))
		} else {
			rowBytes = kb.IMul(kb.Shr(K, kb.C5), kb.U32(22))
		}
		wRowBase := kb.IAddU64(bdaDown, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))

		subMBase := kb.Shl(subM, kb.C6)
		subNBase := kb.Shl(subN, kb.C5)
		subMOff := kb.IMul(subMBase, cStride)
		subNOff := kb.IMul(subNBase, cStride)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		emitDownWMMA := func() {
			nSubBlks := uint32(1)
			ksPerBlk := ksCount
			if isDual32 {
				nSubBlks = 2
				ksPerBlk = 2
			}
			for sb := uint32(0); sb < nSubBlks; sb++ {
				scOffW := kb.U32(sb * 128)
				scOffX := kb.U32(sb * mTile)
				wSc0 := kb.LoadShared(smemD, kb.IAdd(scOffW, kb.IAdd(subNBase, rnLane)))
				wSc1 := kb.LoadShared(smemD, kb.IAdd(scOffW, kb.IAdd(subNBase, kb.IAdd(c16, rnLane))))
				var b0Arr [4]ir.Val
				var b1Arr [4]ir.Val
				for kLoc := uint32(0); kLoc < ksPerBlk; kLoc++ {
					ks := sb*2 + kLoc
					b0Arr[kLoc] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subNOff, kb.U32(ks*4)), cStride, ir.WMMAColMajor)
					b1Arr[kLoc] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subNOff, kb.U32(16*smStride+ks*4)), cStride, ir.WMMAColMajor)
				}
				for hm := uint32(0); hm < 4; hm++ {
					mOff := kb.IAdd(subMOff, kb.U32(hm*16*smStride))
					c0 := kb.WMMAZero(ir.TMatC_S32)
					c1 := kb.WMMAZero(ir.TMatC_S32)
					for kLoc := uint32(0); kLoc < ksPerBlk; kLoc++ {
						ks := sb*2 + kLoc
						a0 := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemA, kb.IAdd(mOff, kb.U32(ks*4)), cStride, ir.WMMARowMajor)
						c0 = kb.WMMAMulAdd(a0, b0Arr[kLoc], c0)
						c1 = kb.WMMAMulAdd(a0, b1Arr[kLoc], c1)
					}
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						rm := kb.IAdd(rmBase, kb.U32(eIdx))
						mInWG := kb.IAdd(subMBase, kb.IAdd(kb.U32(hm*16), rm))
						xSc := kb.LoadShared(smemXSc, kb.IAdd(scOffX, mInWG))
						ci0 := hm * 2
						kb.StoreLocal(accF32[ci0][eIdx], kb.FMA(kb.S32ToF32(kb.WMMAExtract(c0, eIdx)), kb.FMul(xSc, wSc0), kb.LoadLocal(accF32[ci0][eIdx])))
						ci1 := hm*2 + 1
						kb.StoreLocal(accF32[ci1][eIdx], kb.FMA(kb.S32ToF32(kb.WMMAExtract(c1, eIdx)), kb.FMul(xSc, wSc1), kb.LoadLocal(accF32[ci1][eIdx])))
					}
				}
			}
		}

		if isK64 {
			ldRow0 := kb.Shr(lid, kb.C2)
			ldColV4 := kb.BitAnd(lid, kb.C3)
			ldColU32 := kb.Shl(ldColV4, kb.C2)
			var xRowAddr [2]ir.Val
			var smBaseX [2]ir.Val
			c16U64 := kb.U64(16)
			for ri := uint32(0); ri < 2; ri++ {
				rLoc := kb.IAdd(ldRow0, kb.U32(ri*(mTile/2)))
				smBaseX[ri] = kb.IAdd(kb.IMul(rLoc, cStride), ldColU32)
				mLoc := kb.IAdd(mLocalBase, rLoc)
				rowSafe := kb.Select(kb.ULt(mLoc, tokCnt), kb.IAdd(outOff, mLoc), kb.C0)
				v4Off := kb.IAdd(kb.IMul(rowSafe, kDiv16), ldColV4)
				xRowAddr[ri] = kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4Off), c16U64))
			}
			c9 := kb.U32(9)
			dIdx := wRowLoc
			if isDual32 {
				dIdx = kb.IAdd(kb.IMul(wHalf, c128), wRowLoc)
			}
			scBlkHalf := kb.Shr(lid, kb.C7)
			scRowM := kb.BitAnd(lid, kb.U32(mTile-1))
			scMLoc := kb.IAdd(mLocalBase, scRowM)
			scOk := kb.ULt(scMLoc, tokCnt)
			scRowBase := kb.IMul(kb.Select(scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)
			isScLid := kb.ULt(lid, c128)

			type downPref struct {
				x0, x1, xSc, wD ir.Val
				wQ              [4]ir.Val
			}
			issuePrefetch := func(kBase ir.Val) downPref {
				var p downPref
				kBaseV4 := kb.Shr(kBase, kb.C4)
				p.x0 = kb.LoadVec4U32(xRowAddr[0], kBaseV4)
				p.x1 = kb.LoadVec4U32(xRowAddr[1], kBaseV4)
				if isIQ4 {
					blkIdx := kb.IAdd(kb.Shr(kBase, kb.C5), scBlkHalf)
					p.xSc = kb.Select(scOk, kb.LoadF32(xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					pairU32 := kb.IMul(kb.Shr(kBase, kb.C6), c9)
					uOff := kb.IAdd(pairU32, kb.Shl(wHalf, kb.C2))
					u0 := kb.LoadU32(wRowBase, uOff)
					u1 := kb.LoadU32(wRowBase, kb.IAdd(uOff, kb.C1))
					u2 := kb.LoadU32(wRowBase, kb.IAdd(uOff, kb.C2))
					u3 := kb.LoadU32(wRowBase, kb.IAdd(uOff, kb.C3))
					u4 := kb.LoadU32(wRowBase, kb.IAdd(uOff, kb.C4))
					p.wD = kb.Select(isFirstH, u0, kb.Shr(u0, c16))
					p.wQ[0] = kb.Select(isFirstH, kb.BitOr(kb.Shr(u0, c16), kb.Shl(u1, c16)), u1)
					p.wQ[1] = kb.Select(isFirstH, kb.BitOr(kb.Shr(u1, c16), kb.Shl(u2, c16)), u2)
					p.wQ[2] = kb.Select(isFirstH, kb.BitOr(kb.Shr(u2, c16), kb.Shl(u3, c16)), u3)
					p.wQ[3] = kb.Select(isFirstH, kb.BitOr(kb.Shr(u3, c16), kb.Shl(u4, c16)), u4)
				} else {
					blkIdx := kb.Shr(kBase, kb.C6)
					p.xSc = kb.Select(kb.LogAnd(isScLid, scOk), kb.LoadF32(xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					pairU32 := kb.IMul(kb.Shr(blkIdx, kb.C1), c9)
					isOddBlk := kb.INe(kb.BitAnd(blkIdx, kb.C1), kb.C0)
					uOffEven := kb.IAdd(pairU32, kb.Shl(wHalf, kb.C1))
					uOffOdd := kb.IAdd(pairU32, kb.Select(isFirstH, kb.C4, kb.C6))
					uOff := kb.Select(isOddBlk, uOffOdd, uOffEven)
					u0 := kb.LoadU32(wRowBase, uOff)
					u1 := kb.LoadU32(wRowBase, kb.IAdd(uOff, kb.C1))
					u2 := kb.LoadU32(wRowBase, kb.IAdd(uOff, kb.C2))
					p.wD = kb.Select(isOddBlk, kb.Shr(u0, c16), u0)
					p.wQ[0] = kb.Select(isOddBlk, u1, kb.BitOr(kb.Shr(u0, c16), kb.Shl(u1, c16)))
					p.wQ[1] = kb.Select(isOddBlk, u2, kb.BitOr(kb.Shr(u1, c16), kb.Shl(u2, c16)))
				}
				return p
			}
			commitPrefetch := func(p downPref) {
				if isDual32 {
					kb.StoreShared(smemXSc, lid, p.xSc)
				} else {
					kb.If(isScLid, func() {
						kb.StoreShared(smemXSc, lid, p.xSc)
					})
				}
				xs := [2]ir.Val{p.x0, p.x1}
				for ri := 0; ri < 2; ri++ {
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreShared(smemA, kb.IAdd(smBaseX[ri], kb.U32(wi)), kb.Extract(xs[ri], wi))
					}
				}
				if isDual32 {
					kb.StoreShared(smemD, dIdx, kb.Select(wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0))
					for wi := uint32(0); wi < 4; wi++ {
						qw := p.wQ[wi]
						var v [4]ir.Val
						for j := uint32(0); j < 4; j++ {
							b8 := kb.BitFieldUExtract(qw, kb.U32(j*8), kb.C8)
							v[j] = kb.LoadShared(smemLut, b8)
						}
						pLo := kb.BitOr(
							kb.BitOr(kb.BitAnd(v[0], cFF), kb.Shl(kb.BitAnd(v[1], cFF), kb.C8)),
							kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF), c16), kb.Shl(kb.BitAnd(v[3], cFF), c24)),
						)
						pHi := kb.BitOr(
							kb.BitOr(kb.Shr(v[0], kb.C8), kb.BitAnd(v[1], cFF00)),
							kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF00), kb.C8), kb.Shl(kb.BitAnd(v[3], cFF00), c16)),
						)
						kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(wi)), pLo)
						kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(4+wi)), pHi)
					}
				} else {
					kb.If(isFirstH, func() {
						kb.StoreShared(smemD, wRowLoc, kb.Select(wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0))
					})
					for wIdx := uint32(0); wIdx < 2; wIdx++ {
						qw := p.wQ[wIdx]
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(wIdx*4+bi)), kb.LoadShared(smemLut, b8))
						}
					}
				}
			}

			commitPrefetch(issuePrefetch(kb.C0))
			kb.WorkgroupBarrier()
			kb.ForU32(cKStep, K, cKStep, func(kNext ir.Val) {
				pref := issuePrefetch(kNext)
				emitDownWMMA()
				kb.WorkgroupBarrier()
				commitPrefetch(pref)
				kb.WorkgroupBarrier()
			})
			emitDownWMMA()
			kb.WorkgroupBarrier()
		} else {
			// Q5_0 (K_step = 32, 22B = 11 u16s)
			xRow32 := kb.Shr(lid, kb.C1)
			xHalf32 := kb.BitAnd(lid, kb.C1)
			smBaseX32 := kb.IAdd(kb.IMul(xRow32, cStride), kb.Shl(xHalf32, kb.C2))
			mLoc32 := kb.IAdd(mLocalBase, xRow32)
			mOk32 := kb.ULt(mLoc32, tokCnt)
			xRowBase32 := kb.IAdd(kb.IMul(kb.Select(mOk32, kb.IAdd(outOff, mLoc32), kb.C0), kDiv16), xHalf32)
			c11 := kb.U32(11)
			cS16 := kb.S32(16)
			nibShift := kb.Shl(wHalf, kb.C2)
			qhBase := kb.Shl(wHalf, kb.C4)

			kb.ForU32(kb.C0, K, cKStep, func(kBase ir.Val) {
				kBaseV4 := kb.Shr(kBase, kb.C4)
				blkIdx := kb.Shr(kBase, kb.C5)
				kb.If(kb.ULt(lid, c128), func() {
					mLoc := kb.IAdd(mLocalBase, lid)
					ok := kb.ULt(mLoc, tokCnt)
					rowSafe := kb.Select(ok, kb.IAdd(outOff, mLoc), kb.C0)
					sc := kb.Select(ok, kb.LoadF32(xScAddr, kb.IAdd(kb.IMul(rowSafe, nBlkX), blkIdx)), kb.CF0)
					kb.StoreShared(smemXSc, lid, sc)
				})
				xv := kb.LoadVec4U32(xS8Addr, kb.IAdd(xRowBase32, kBaseV4))
				for wi := uint32(0); wi < 4; wi++ {
					w := kb.Select(mOk32, kb.Extract(xv, wi), kb.C0)
					kb.StoreShared(smemA, kb.IAdd(smBaseX32, kb.U32(wi)), w)
				}
				bOff16 := kb.IMul(blkIdx, c11)
				kb.If(isFirstH, func() {
					kb.StoreShared(smemD, wRowLoc, kb.Select(wRowOk, kb.UnpackFP16Low(kb.LoadU16(wRowBase, bOff16)), kb.CF0))
				})
				qh := kb.BitOr(kb.LoadU16(wRowBase, kb.IAdd(bOff16, kb.C1)), kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(bOff16, kb.C2)), c16))
				for wi := uint32(0); wi < 4; wi++ {
					qw := kb.BitOr(
						kb.LoadU16(wRowBase, kb.IAdd(bOff16, kb.U32(3+wi*2))),
						kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(bOff16, kb.U32(4+wi*2))), c16),
					)
					var sVals [4]ir.Val
					for j := uint32(0); j < 4; j++ {
						lo := kb.BitFieldUExtract(qw, kb.IAdd(kb.U32(j*8), nibShift), kb.C4)
						hi := kb.Shl(kb.BitFieldUExtract(qh, kb.IAdd(qhBase, kb.U32(wi*4+j)), kb.C1), kb.C4)
						sVals[j] = kb.ISub(kb.BitcastS32(kb.BitOr(lo, hi)), cS16)
					}
					p := kb.Select(wRowOk, kb.Pack4S32ToS8U32(sVals[0], sVals[1], sVals[2], sVals[3]), kb.C0)
					kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(wi)), p)
				}
				kb.WorkgroupBarrier()
				emitDownWMMA()
				kb.WorkgroupBarrier()
			})
		}

		// Epilogue: coalesced StoreVec4U32NT
		nDiv8 := kb.Shr(N, kb.C3)
		isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		if isK64 {
			c66 := kb.U32(66)
			subNColU32 := kb.Shl(subN, kb.C4)
			colPair8 := kb.Shr(rnLane, kb.C1)
			subMR32 := kb.Shl(subM, kb.C4)
			stR0 := kb.Shr(lid, kb.C4)
			stC16 := kb.BitAnd(lid, c15)
			stCU32 := kb.Shl(stC16, kb.C2)
			tileNV8 := kb.Shr(tileNBase, kb.C3)
			colGlobV8 := kb.IAdd(tileNV8, stC16)
			colOk := kb.ULt(colGlobV8, nDiv8)
			for hm := uint32(0); hm < 4; hm++ {
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					colU32 := kb.IAdd(subNColU32, kb.IAdd(kb.U32(hn*8), colPair8))
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						fv := kb.LoadLocal(accF32[ci][eIdx])
						fv1 := kb.SubgroupShuffleXor(fv, kb.C1)
						pk := kb.PackHalf2x16(fv, fv1)
						kb.If(isEvenCol, func() {
							r32 := kb.IAdd(subMR32, kb.IAdd(rmBase, kb.U32(eIdx)))
							kb.StoreShared(smemA, kb.IAdd(kb.IMul(r32, c66), colU32), pk)
						})
					}
				}
				kb.WorkgroupBarrier()
				for sM := uint32(0); sM < 2; sM++ {
					rBuf := kb.IAdd(kb.U32(sM*16), stR0)
					mSub := kb.Shr(rBuf, kb.C4)
					rIn16 := kb.BitAnd(rBuf, c15)
					mLoc := kb.IAdd(mLocalBase, kb.IAdd(kb.Shl(mSub, kb.C6), kb.IAdd(kb.U32(hm*16), rIn16)))
					kb.If(kb.LogAnd(kb.ULt(mLoc, tokCnt), colOk), func() {
						sBase := kb.IAdd(kb.IMul(rBuf, c66), stCU32)
						v4 := kb.ConstructVec4U32(
							kb.LoadShared(smemA, sBase),
							kb.LoadShared(smemA, kb.IAdd(sBase, kb.C1)),
							kb.LoadShared(smemA, kb.IAdd(sBase, kb.C2)),
							kb.LoadShared(smemA, kb.IAdd(sBase, kb.C3)),
						)
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreVec4U32NT(outF16Addr, kb.IAdd(kb.IMul(outRow, nDiv8), colGlobV8), v4)
					})
				}
				if hm < 3 {
					kb.WorkgroupBarrier()
				}
			}
		} else {
			subNGlob := kb.IAdd(tileNBase, subNBase)
			colPair := kb.Shr(rnLane, kb.C1)
			waveSBase := kb.Shl(subID, kb.C7)
			stRow := kb.Shr(lane, kb.C1)
			stHalf := kb.BitAnd(lane, kb.C1)
			stBase := kb.IAdd(waveSBase, kb.IAdd(kb.Shl(stRow, kb.C3), kb.Shl(stHalf, kb.C2)))
			for hm := uint32(0); hm < 4; hm++ {
				mLoc := kb.IAdd(mLocalBase, kb.IAdd(subMBase, kb.IAdd(kb.U32(hm*16), stRow)))
				mOk := kb.ULt(mLoc, tokCnt)
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						fv := kb.LoadLocal(accF32[ci][eIdx])
						fv1 := kb.SubgroupShuffleXor(fv, kb.C1)
						pk := kb.PackHalf2x16(fv, fv1)
						kb.If(isEvenCol, func() {
							row16 := kb.IAdd(rmBase, kb.U32(eIdx))
							kb.StoreShared(smemA, kb.IAdd(waveSBase, kb.IAdd(kb.Shl(row16, kb.C3), colPair)), pk)
						})
					}
					kb.SubgroupBarrier()
					colGlob := kb.IAdd(subNGlob, kb.IAdd(kb.U32(hn*16), kb.Shl(stHalf, kb.C3)))
					kb.If(kb.LogAnd(mOk, kb.ULt(colGlob, N)), func() {
						v4 := kb.ConstructVec4U32(
							kb.LoadShared(smemA, stBase),
							kb.LoadShared(smemA, kb.IAdd(stBase, kb.C1)),
							kb.LoadShared(smemA, kb.IAdd(stBase, kb.C2)),
							kb.LoadShared(smemA, kb.IAdd(stBase, kb.C3)),
						)
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreVec4U32NT(outF16Addr, kb.IAdd(kb.IMul(outRow, nDiv8), kb.Shr(colGlob, kb.C3)), v4)
					})
					kb.SubgroupBarrier()
				}
			}
		}
	})
	return kb.Build()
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
			for wi := uint32(0); wi < 4; wi++ {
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
			for wi := 0; wi < 4; wi++ {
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
	for j := 0; j < 4; j++ {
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
		for j := uint32(0); j < 4; j++ {
			kb.StoreLocal(vLog[j], kb.Extract(lv4, j))
		}
		eidBase := kb.Shl(lid, kb.C2)

		for k := uint32(0); k < 10; k++ {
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
			for j := uint32(0); j < 4; j++ {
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
	for i := 0; i < 10; i++ {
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
		for it := uint32(0); it < 10; it++ {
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
		for it := uint32(0); it < 10; it++ {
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
		for it := uint32(0); it < 10; it++ {
			d := kb.IAdd(lid, kb.U32(it*256))
			gv := kb.FMul(kb.LoadF32(valAddr, kb.IAdd(t2560, d)), g)
			kb.StoreLocal(regK[it], gv)
			sqG = kb.FMA(gv, gv, sqG)
			kb.StoreF32(rAddr, kb.IAdd(tcOff, d), kb.FAdd(kb.LoadLocal(regR[it]), gv))
		}
		invG := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqG), cfInv2560), cfEps)))

		for it := uint32(0); it < 10; it++ {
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
