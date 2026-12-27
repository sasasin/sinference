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
	const localX = 256
	const mTile = 64
	name := fmt.Sprintf("GroupedFusedMoEGateUpS8V2Tail_%s_q%d", gType.String(), quantBlk)
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c16 := kb.C16
	c17 := kb.U32(17)
	c18 := kb.U32(18)
	c19 := kb.U32(19)
	c20 := kb.U32(20)
	c24 := kb.U32(24)
	c33 := kb.U32(33)
	c41 := kb.U32(41)
	c64 := kb.U32(64)
	c127 := kb.U32(127)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c2048 := kb.U32(2048)
	cFF := kb.U32(0xFF)
	c0F := kb.U32(0x0F)

	smemA := kb.DeclareSharedU32(mTile * 18)
	smemB := kb.DeclareSharedU32(256 * 18)
	smemTok := kb.DeclareSharedU32(mTile)
	smemXSc := kb.DeclareSharedF32(mTile)
	smemD := kb.DeclareSharedF32(256)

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
		panic(fmt.Sprintf("GroupedFusedMoEGateUpS8V2TailSpec: unsupported type %s", gType))
	}

	var accF32 [8][8]ir.LocalVar
	for ti := 0; ti < 8; ti++ {
		for e := 0; e < 8; e++ {
			accF32[ti][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	var vCS32 [8]ir.LocalVar
	for ti := 0; ti < 8; ti++ {
		vCS32[ti] = kb.DeclareLocal(ir.TMatC_S32, kb.WMMAZero(ir.TMatC_S32))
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
	subIsUp := kb.Shr(subID, kb.C2)
	subN := kb.BitAnd(subID, kb.C3)

	switch gType {
	case gguf.TypeIQ2_S:
		for i := uint32(0); i < 2; i++ {
			v4Idx := kb.IAdd(lid, kb.U32(i*256))
			gv := kb.LoadVec4U32(lutAddr, v4Idx)
			v20 := kb.ConstructVec2U32(kb.Extract(gv, 0), kb.Extract(gv, 1))
			v21 := kb.ConstructVec2U32(kb.Extract(gv, 2), kb.Extract(gv, 3))
			smBase := kb.Shl(v4Idx, kb.C1)
			kb.StoreShared(smemGrid, smBase, v20)
			kb.StoreShared(smemGrid, kb.IAdd(smBase, kb.C1), v21)
		}
		kb.WorkgroupBarrier()
	case gguf.TypeIQ2_XXS:
		v2 := kb.ConstructVec2U32(kb.LoadU32(lutAddr, kb.Shl(lid, kb.C1)), kb.LoadU32(lutAddr, kb.IAdd(kb.Shl(lid, kb.C1), kb.C1)))
		kb.StoreShared(smemGrid, lid, v2)
		kb.If(kb.ULt(lid, kb.C32), func() {
			kb.StoreShared(smemSigns, lid, kb.LoadU32(lut2Addr, lid))
		})
		kb.WorkgroupBarrier()
	case gguf.TypeQ2_0:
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
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		jobIdx := kb.LoadU32(tileMapAddr, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapAddr, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
		bdaGate := kb.LoadU64(jobBase, kb.C0)
		bdaUp := kb.LoadU64(jobBase, kb.C1)
		tokOff := kb.LoadU32(jobBase, kb.C6)
		tokCnt := kb.LoadU32(jobBase, kb.C7)
		outOff := kb.LoadU32(jobBase, kb.C8)

		kb.If(kb.ULt(lid, c64), func() {
			mLoc := kb.IAdd(mLocalBase, lid)
			mSafe := kb.Select(kb.ULt(mLoc, tokCnt), mLoc, kb.C0)
			kb.StoreShared(smemTok, lid, kb.LoadU32(bucketIdxAddr, kb.IAdd(tokOff, mSafe)))
		})
		kb.WorkgroupBarrier()

		tileNBase := kb.IMul(wgN, c128)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlk256 := kb.Shr(K, kb.C8)

		ldRow0 := kb.Shr(lid, kb.C2)
		ldColV4 := kb.BitAnd(lid, kb.C3)
		ldColU32 := kb.Shl(ldColV4, kb.C2)
		smBaseX := kb.IAdd(kb.IMul(ldRow0, c18), ldColU32)
		srcTokX := kb.LoadShared(smemTok, ldRow0)
		v4OffX := kb.IAdd(kb.IMul(srcTokX, kDiv16), ldColV4)
		xRowAddr := kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4OffX), kb.U64(16)))

		wRowMerged := lid
		wIsUpDec := kb.UGe(wRowMerged, c128)
		wRowLoc := kb.BitAnd(wRowMerged, c127)
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(wRowOk, wRowGlob, kb.C0)
		wMatAddr := kb.Select(wIsUpDec, bdaUp, bdaGate)
		wSmOff := kb.IMul(wRowMerged, c18)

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

		subBBase := kb.IAdd(kb.Shl(subIsUp, kb.C7), kb.Shl(subN, kb.C5))
		subBOff := kb.IMul(subBBase, c18)

		outerStep := c256
		if gType == gguf.TypeQ2_0 {
			outerStep = c64
		}
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		isScLid := kb.ULt(lid, c64)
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
			var blkAddr, isOdd, iq2sQh0, iq2sQh1, iq2sSc0, iq2sSc1 ir.Val
			switch gType {
			case gguf.TypeIQ2_S:
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c41)
				isOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(isOdd, c20, kb.C0))
				blkAddr = kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.U64(4)))
				dWord := kb.LoadU32(blkAddr, kb.C0)
				dRaw := kb.Select(isOdd, kb.Shr(dWord, c16), dWord)
				dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
				kb.StoreShared(smemD, wRowMerged, kb.Select(wRowOk, dVal, kb.CF0))
				a16 := kb.LoadU32(blkAddr, c16)
				a17 := kb.LoadU32(blkAddr, c17)
				a18 := kb.LoadU32(blkAddr, c18)
				a19 := kb.LoadU32(blkAddr, c19)
				a20 := kb.LoadU32(blkAddr, c20)
				iq2sQh0 = kb.Select(isOdd, a17, kb.BitOr(kb.Shr(a16, c16), kb.Shl(a17, c16)))
				iq2sQh1 = kb.Select(isOdd, a18, kb.BitOr(kb.Shr(a17, c16), kb.Shl(a18, c16)))
				iq2sSc0 = kb.Select(isOdd, a19, kb.BitOr(kb.Shr(a18, c16), kb.Shl(a19, c16)))
				iq2sSc1 = kb.Select(isOdd, a20, kb.BitOr(kb.Shr(a19, c16), kb.Shl(a20, c16)))
			case gguf.TypeIQ2_XXS:
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c33)
				isOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(isOdd, c16, kb.C0))
				blkAddr = kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.U64(4)))
				dWord := kb.LoadU32(blkAddr, kb.C0)
				dRaw := kb.Select(isOdd, kb.Shr(dWord, c16), dWord)
				dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
				kb.StoreShared(smemD, wRowMerged, kb.Select(wRowOk, dVal, kb.CF0))
			case gguf.TypeQ2_0:
				dVal := kb.UnpackFP16Low(kb.LoadU16(wRowBase, kb.IMul(kb.Shr(kOuter, kb.C6), c9)))
				kb.StoreShared(smemD, wRowMerged, kb.Select(wRowOk, dVal, kb.CF0))
			}

			for i := 0; i < 8; i++ {
				kb.StoreLocal(vCS32[i], kb.WMMAZero(ir.TMatC_S32))
			}

			kb.ForU32(kb.C0, outerStep, c64, func(subOff ir.Val) {
				kBase := kb.IAdd(kOuter, subOff)
				pX := kb.LoadVec4U32(xRowAddr, kb.Shr(kBase, kb.C4))

				switch gType {
				case gguf.TypeIQ2_S:
					subIdx := kb.Shr(subOff, kb.C6)
					isLoHalf := kb.ULt(subIdx, kb.C2)
					sh16 := kb.Shl(kb.BitAnd(subIdx, kb.C1), kb.C4)
					qh16 := kb.BitFieldUExtract(kb.Select(isLoHalf, iq2sQh0, iq2sQh1), sh16, c16)
					sc16 := kb.BitFieldUExtract(kb.Select(isLoHalf, iq2sSc0, iq2sSc1), sh16, c16)
					ibBase := kb.Shl(subIdx, kb.C1)
					q0 := kb.LoadU32(blkAddr, ibBase)
					q1 := kb.LoadU32(blkAddr, kb.IAdd(ibBase, kb.C1))
					q2 := kb.LoadU32(blkAddr, kb.IAdd(ibBase, kb.C2))
					qs0 := kb.Select(isOdd, q1, kb.BitOr(kb.Shr(q0, c16), kb.Shl(q1, c16)))
					qs1 := kb.Select(isOdd, q2, kb.BitOr(kb.Shr(q1, c16), kb.Shl(q2, c16)))
					sBase := kb.IAdd(kb.C8, ibBase)
					s0 := kb.LoadU32(blkAddr, sBase)
					s1 := kb.LoadU32(blkAddr, kb.IAdd(sBase, kb.C1))
					s2 := kb.LoadU32(blkAddr, kb.IAdd(sBase, kb.C2))
					sg0 := kb.Select(isOdd, s1, kb.BitOr(kb.Shr(s0, c16), kb.Shl(s1, c16)))
					sg1 := kb.Select(isOdd, s2, kb.BitOr(kb.Shr(s1, c16), kb.Shl(s2, c16)))
					qss := [2]ir.Val{qs0, qs1}
					sgs := [2]ir.Val{sg0, sg1}
					for h := uint32(0); h < 2; h++ {
						qhB := kb.BitFieldUExtract(qh16, kb.U32(h*8), kb.C8)
						scB := kb.BitFieldUExtract(sc16, kb.U32(h*8), kb.C8)
						scLo := kb.BitAnd(scB, c0F)
						scHi := kb.Shr(scB, kb.C4)
						scLo2p1 := kb.IAdd(kb.Shl(scLo, kb.C1), kb.C1)
						scHi2p1 := kb.IAdd(kb.Shl(scHi, kb.C1), kb.C1)
						sc3Lo := kb.IAdd(scLo2p1, kb.Shl(scLo2p1, kb.C1))
						sc3Hi := kb.IAdd(scHi2p1, kb.Shl(scHi2p1, kb.C1))
						var gv2s [4]ir.Val
						for grp := uint32(0); grp < 4; grp++ {
							qsB := kb.BitFieldUExtract(qss[h], kb.U32(grp*8), kb.C8)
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
							sLo := kb.BitFieldUExtract(sgs[h], kb.U32(grp*8), kb.C4)
							sHi := kb.BitFieldUExtract(sgs[h], kb.U32(grp*8+4), kb.C4)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(h*8+grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(h*8+grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeIQ2_XXS:
					uOff := kb.Shr(subOff, kb.C4)
					var u [5]ir.Val
					for j := uint32(0); j < 5; j++ {
						u[j] = kb.LoadU32(blkAddr, kb.IAdd(uOff, kb.U32(j)))
					}
					for h := uint32(0); h < 2; h++ {
						aux0 := kb.Select(isOdd, u[h*2+1], kb.BitOr(kb.Shr(u[h*2], c16), kb.Shl(u[h*2+1], c16)))
						aux1 := kb.Select(isOdd, u[h*2+2], kb.BitOr(kb.Shr(u[h*2+1], c16), kb.Shl(u[h*2+2], c16)))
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
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(h*8+grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(h*8+grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeQ2_0:
					b := kb.Shr(kBase, kb.C6)
					base16 := kb.IAdd(kb.IMul(b, c9), kb.C1)
					for wIdx := uint32(0); wIdx < 4; wIdx++ {
						qw := kb.BitOr(
							kb.LoadU16(wRowBase, kb.IAdd(base16, kb.U32(wIdx*2))),
							kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(base16, kb.U32(wIdx*2+1))), c16),
						)
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(wIdx*4+bi)), kb.Select(wRowOk, kb.LoadShared(smemGrid, b8), kb.C0))
						}
					}
				}

				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemA, kb.IAdd(smBaseX, kb.U32(wi)), kb.Extract(pX, wi))
				}
				kb.WorkgroupBarrier()
				for ks := uint32(0); ks < 4; ks++ {
					b0 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subBOff, kb.U32(ks*4)), c18, ir.WMMAColMajor)
					b1 := kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subBOff, kb.U32(16*18+ks*4)), c18, ir.WMMAColMajor)
					for hm := uint32(0); hm < 4; hm++ {
						a := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemA, kb.U32(hm*16*18+ks*4), c18, ir.WMMARowMajor)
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
					mInWG := kb.IAdd(kb.U32(hm*16), rm)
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

		// Epilogue: Fused SwiGLU + Per-32/64 S8 quantization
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
		upSmOff := kb.Select(kb.IEq(subIsUp, kb.C0), kb.C0, c2048)

		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				cLoc := kb.IAdd(kb.Shl(subN, kb.C5), kb.IAdd(kb.U32(hn*16), rnLane))
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.U32(eIdx))
					smIdx := kb.IAdd(upSmOff, kb.IAdd(kb.Shl(rm, kb.C7), cLoc))
					kb.StoreShared(smemB, smIdx, kb.F32ToU32Bits(kb.LoadLocal(accF32[ci][eIdx])))
				}
			}
			kb.WorkgroupBarrier()

			for rr := uint32(0); rr < 2; rr++ {
				r16 := kb.IAdd(kb.Shl(subID, kb.C1), kb.U32(rr))
				mInWG := kb.IAdd(kb.U32(hm*16), r16)
				mLoc := kb.IAdd(mLocalBase, mInWG)
				kb.If(kb.ULt(mLoc, tokCnt), func() {
					rowBase := kb.Shl(r16, kb.C7)
					outRow := kb.IAdd(outOff, mLoc)
					outRowV4 := kb.IMul(outRow, nDiv4)
					outRowSc := kb.IMul(outRow, nBlkQ)
					for pair := uint32(0); pair < 2; pair++ {
						colBase := kb.U32(pair * 64)
						idx0 := kb.IAdd(rowBase, kb.IAdd(colBase, lane))
						idx1 := kb.IAdd(idx0, kb.C32)
						g0 := kb.U32BitsToF32(kb.LoadShared(smemB, idx0))
						u0 := kb.U32BitsToF32(kb.LoadShared(smemB, kb.IAdd(c2048, idx0)))
						s0 := kb.FMul(kb.SiLU(g0), u0)
						g1 := kb.U32BitsToF32(kb.LoadShared(smemB, idx1))
						u1 := kb.U32BitsToF32(kb.LoadShared(smemB, kb.IAdd(c2048, idx1)))
						s1 := kb.FMul(kb.SiLU(g1), u1)

						if quantBlk == 64 {
							maxAbs := kb.SubgroupFMax(kb.FMax(kb.FAbs(s0), kb.FAbs(s1)))
							sc := kb.FMul(maxAbs, cfInv127)
							invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
							blkGlob := kb.IAdd(kb.Shr(tileNBase, kb.C6), kb.U32(pair))
							kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.ULt(blkGlob, nBlkQ)), func() {
								kb.StoreF32(outScAddr, kb.IAdd(outRowSc, blkGlob), sc)
							})
							for h := uint32(0); h < 2; h++ {
								sv := s0
								if h == 1 {
									sv = s1
								}
								q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToClampedS8(kb.FMul(sv, invSc), cfNeg127, cf127)), cFF)
								pk := kb.BitOr(
									kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
									kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
								)
								u32Col := kb.IAdd(kb.Shr(kb.IAdd(tileNBase, colBase), kb.C2), kb.IAdd(kb.U32(h*8), packU32Col))
								kb.If(kb.LogAnd(isPackLeader, kb.ULt(u32Col, nDiv4)), func() {
									kb.StoreU32(outS8Addr, kb.IAdd(outRowV4, u32Col), pk)
								})
							}
						} else {
							for h := uint32(0); h < 2; h++ {
								sv := s0
								if h == 1 {
									sv = s1
								}
								maxAbs := kb.SubgroupFMax(kb.FAbs(sv))
								sc := kb.FMul(maxAbs, cfInv127)
								invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
								blkGlob := kb.IAdd(kb.Shr(tileNBase, kb.C5), kb.U32(pair*2+h))
								kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.ULt(blkGlob, nBlkQ)), func() {
									kb.StoreF32(outScAddr, kb.IAdd(outRowSc, blkGlob), sc)
								})
								q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToClampedS8(kb.FMul(sv, invSc), cfNeg127, cf127)), cFF)
								pk := kb.BitOr(
									kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
									kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
								)
								u32Col := kb.IAdd(kb.Shr(kb.IAdd(tileNBase, colBase), kb.C2), kb.IAdd(kb.U32(h*8), packU32Col))
								kb.If(kb.LogAnd(isPackLeader, kb.ULt(u32Col, nDiv4)), func() {
									kb.StoreU32(outS8Addr, kb.IAdd(outRowV4, u32Col), pk)
								})
							}
						}
					}
				})
			}
			if hm < 3 {
				kb.WorkgroupBarrier()
			}
		}
	})
	return kb.Build()
}

// GroupedFusedMoEDownS8V2TailSpec dispatches the fastest M64 tail-tile Down kernel per dtype.
func GroupedFusedMoEDownS8V2TailSpec(dType gguf.TensorType) rdna4.KernelSpec {
	if dType == gguf.TypeIQ4_NL || dType == gguf.TypeQ2_0 || dType == gguf.TypeQ5_0 {
		return BuildGroupedFusedMoEDownRawSpec(dType, true)
	}
	return groupedFusedMoEDownS8V2TailM64N256Spec(dType)
}

func groupedFusedMoEDownS8V2TailIQ4M64N128Spec() rdna4.KernelSpec {
	const localX = 256
	const mTile = 64
	const smStride = 18
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKB("GroupedFusedMoEDownS8V2Tail_IQ4_NL", localX, pcTypes, pcOffs)

	c9 := kb.U32(9)
	c15 := kb.U32(15)
	c16 := kb.C16
	c24 := kb.U32(24)
	c63 := kb.U32(63)
	c64 := kb.U32(64)
	c128 := kb.U32(128)
	cStride := kb.U32(smStride)
	cFF := kb.U32(0xFF)
	cFF00 := kb.U32(0xFF00)

	smemA := kb.DeclareSharedU32(mTile * smStride)
	smemB := kb.DeclareSharedU32(128 * smStride)
	smemD := kb.DeclareSharedF32(256)
	smemXSc := kb.DeclareSharedF32(mTile * 2)
	smemLut := kb.DeclareSharedU32(256)

	var accF32 [4][8]ir.LocalVar
	for ti := 0; ti < 4; ti++ {
		for e := 0; e < 8; e++ {
			accF32[ti][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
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

	sLo := kb.LoadS8(lutAddr, kb.BitAnd(lid, c15))
	sHi := kb.LoadS8(lutAddr, kb.Shr(lid, kb.C4))
	kb.StoreShared(smemLut, lid, kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), cFF), kb.C8)))
	kb.WorkgroupBarrier()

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

		wRowLoc := kb.Shr(lid, kb.C1)
		wHalf := kb.BitAnd(lid, kb.C1)
		isFirstH := kb.IEq(wHalf, kb.C0)
		wSmOff := kb.IAdd(kb.IMul(wRowLoc, cStride), kb.Shl(wHalf, kb.C3))
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(wRowOk, wRowGlob, kb.C0)
		rowBytes := kb.IMul(kb.Shr(K, kb.C5), kb.U32(18))
		wRowBase := kb.IAddU64(bdaDown, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))
		dIdx := kb.IAdd(kb.IMul(wHalf, c128), wRowLoc)

		ldRow0 := kb.Shr(lid, kb.C2)
		ldColV4 := kb.BitAnd(lid, kb.C3)
		ldColU32 := kb.Shl(ldColV4, kb.C2)
		smBaseX := kb.IAdd(kb.IMul(ldRow0, cStride), ldColU32)
		mLocX := kb.IAdd(mLocalBase, ldRow0)
		rowSafeX := kb.Select(kb.ULt(mLocX, tokCnt), kb.IAdd(outOff, mLocX), kb.C0)
		v4OffX := kb.IAdd(kb.IMul(rowSafeX, kDiv16), ldColV4)
		xRowAddr := kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4OffX), kb.U64(16)))

		scBlkHalf := kb.BitAnd(kb.Shr(lid, kb.C6), kb.C1)
		scRowM := kb.BitAnd(lid, c63)
		scMLoc := kb.IAdd(mLocalBase, scRowM)
		isScLid := kb.ULt(lid, c128)
		scOk := kb.LogAnd(isScLid, kb.ULt(scMLoc, tokCnt))
		scRowBase := kb.IMul(kb.Select(scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)

		subMBase := kb.Shl(subM, kb.C5)
		subNBase := kb.Shl(subN, kb.C5)
		subMOff := kb.IMul(subMBase, cStride)
		subNOff := kb.IMul(subNBase, cStride)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		emitWMMA := func() {
			for sb := uint32(0); sb < 2; sb++ {
				scOffW := kb.U32(sb * 128)
				scOffX := kb.U32(sb * mTile)
				wSc0 := kb.LoadShared(smemD, kb.IAdd(scOffW, kb.IAdd(subNBase, rnLane)))
				wSc1 := kb.LoadShared(smemD, kb.IAdd(scOffW, kb.IAdd(subNBase, kb.IAdd(c16, rnLane))))
				var b0Arr [2]ir.Val
				var b1Arr [2]ir.Val
				for kLoc := uint32(0); kLoc < 2; kLoc++ {
					ks := sb*2 + kLoc
					b0Arr[kLoc] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subNOff, kb.U32(ks*4)), cStride, ir.WMMAColMajor)
					b1Arr[kLoc] = kb.WMMALoadSharedU32AsS8(ir.TMatB_S8, smemB, kb.IAdd(subNOff, kb.U32(16*smStride+ks*4)), cStride, ir.WMMAColMajor)
				}
				for hm := uint32(0); hm < 2; hm++ {
					mOff := kb.IAdd(subMOff, kb.U32(hm*16*smStride))
					c0 := kb.WMMAZero(ir.TMatC_S32)
					c1 := kb.WMMAZero(ir.TMatC_S32)
					for kLoc := uint32(0); kLoc < 2; kLoc++ {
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

		type iq4Pref struct {
			x0, xSc, wD ir.Val
			wQ          [4]ir.Val
		}
		issuePref := func(kBase ir.Val) iq4Pref {
			var p iq4Pref
			p.x0 = kb.LoadVec4U32(xRowAddr, kb.Shr(kBase, kb.C4))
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
			return p
		}
		commitPref := func(p iq4Pref) {
			kb.If(isScLid, func() {
				kb.StoreShared(smemXSc, lid, p.xSc)
			})
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemA, kb.IAdd(smBaseX, kb.U32(wi)), kb.Extract(p.x0, wi))
			}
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
		}

		commitPref(issuePref(kb.C0))
		kb.WorkgroupBarrier()
		kb.ForU32(c64, K, c64, func(kNext ir.Val) {
			pref := issuePref(kNext)
			emitWMMA()
			kb.WorkgroupBarrier()
			commitPref(pref)
			kb.WorkgroupBarrier()
		})
		emitWMMA()
		kb.WorkgroupBarrier()

		nDiv2 := kb.Shr(N, kb.C1)
		isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for hm := uint32(0); hm < 2; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				nGlob := kb.IAdd(tileNBase, kb.IAdd(subNBase, kb.IAdd(kb.U32(hn*16), rnLane)))
				nOk := kb.ULt(nGlob, N)
				nPair := kb.Shr(nGlob, kb.C1)
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.U32(eIdx))
					mLoc := kb.IAdd(mLocalBase, kb.IAdd(subMBase, kb.IAdd(kb.U32(hm*16), rm)))
					v := kb.LoadLocal(accF32[ci][eIdx])
					v1 := kb.SubgroupShuffleXor(v, kb.C1)
					pk := kb.PackHalf2x16(v, v1)
					kb.If(kb.LogAnd(kb.LogAnd(kb.ULt(mLoc, tokCnt), nOk), isEvenCol), func() {
						kb.StoreU32(outF16Addr, kb.IAdd(kb.IMul(kb.IAdd(outOff, mLoc), nDiv2), nPair), pk)
					})
				}
			}
		}
	})
	return kb.Build()
}

func groupedFusedMoEDownS8V2TailM64N256Spec(dType gguf.TensorType) rdna4.KernelSpec {
	const localX = 256
	const mTile = 64
	isIQ4 := dType == gguf.TypeIQ4_NL
	isQ2 := dType == gguf.TypeQ2_0
	isK64 := isIQ4 || isQ2
	isDual32 := isIQ4

	kStep := uint32(32)
	smStride := uint32(10)
	ksCount := uint32(2)
	if isK64 {
		kStep = 64
		smStride = 18
		ksCount = 4
	}

	name := fmt.Sprintf("GroupedFusedMoEDownS8V2Tail_%s", dType.String())
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c16 := kb.C16
	c24 := kb.U32(24)
	c64 := kb.U32(64)
	c256 := kb.U32(256)
	cKStep := kb.U32(kStep)
	cStride := kb.U32(smStride)
	cFF := kb.U32(0xFF)
	cFF00 := kb.U32(0xFF00)

	smemA := kb.DeclareSharedU32(mTile * smStride)
	smemB := kb.DeclareSharedU32(256 * smStride)
	nScD := uint32(256)
	nScX := uint32(mTile)
	if isDual32 {
		nScD = 512
		nScX = mTile * 2
	}
	smemD := kb.DeclareSharedF32(nScD)
	smemXSc := kb.DeclareSharedF32(nScX)
	var smemLut ir.SharedArray
	if isIQ4 || isQ2 {
		smemLut = kb.DeclareSharedU32(256)
	}

	var accF32 [8][8]ir.LocalVar
	for ti := 0; ti < 8; ti++ {
		for e := 0; e < 8; e++ {
			accF32[ti][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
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

	if isIQ4 {
		sLo := kb.LoadS8(lutAddr, kb.BitAnd(lid, c15))
		sHi := kb.LoadS8(lutAddr, kb.Shr(lid, kb.C4))
		kb.StoreShared(smemLut, lid, kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), cFF), kb.C8)))
		kb.WorkgroupBarrier()
	} else if isQ2 {
		cS1 := kb.S32(1)
		var bs [4]ir.Val
		for k := uint32(0); k < 4; k++ {
			q := kb.BitFieldUExtract(lid, kb.U32(k*2), kb.C2)
			qS := kb.ISub(kb.BitcastS32(q), cS1)
			bs[k] = kb.BitAnd(kb.BitcastU32(qS), cFF)
		}
		pk := kb.BitOr(
			kb.BitOr(bs[0], kb.Shl(bs[1], kb.C8)),
			kb.BitOr(kb.Shl(bs[2], c16), kb.Shl(bs[3], c24)),
		)
		kb.StoreShared(smemLut, lid, pk)
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		jobIdx := kb.LoadU32(tileMapAddr, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapAddr, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), kb.U64(48)))
		bdaDown := kb.LoadU64(jobBase, kb.C2)
		tokCnt := kb.LoadU32(jobBase, kb.C7)
		outOff := kb.LoadU32(jobBase, kb.C8)

		tileNBase := kb.IMul(wgN, c256)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlkX := kb.Shr(K, kb.C5)
		if isQ2 {
			nBlkX = kb.Shr(K, kb.C6)
		}

		wRowLoc := lid
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(wRowOk, wRowGlob, kb.C0)
		wSmOff := kb.IMul(wRowLoc, cStride)

		var rowBytes ir.Val
		if isIQ4 {
			rowBytes = kb.IMul(kb.Shr(K, kb.C5), kb.U32(18))
		} else if isQ2 {
			rowBytes = kb.IMul(kb.Shr(K, kb.C6), kb.U32(18))
		} else {
			rowBytes = kb.IMul(kb.Shr(K, kb.C5), kb.U32(22))
		}
		wRowBase := kb.IAddU64(bdaDown, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))

		subNBase := kb.Shl(subID, kb.C5)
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
				scOffW := kb.U32(sb * 256)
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
					c0 := kb.WMMAZero(ir.TMatC_S32)
					c1 := kb.WMMAZero(ir.TMatC_S32)
					for kLoc := uint32(0); kLoc < ksPerBlk; kLoc++ {
						ks := sb*2 + kLoc
						a0 := kb.WMMALoadSharedU32AsS8(ir.TMatA_S8, smemA, kb.U32(hm*16*smStride+ks*4), cStride, ir.WMMARowMajor)
						c0 = kb.WMMAMulAdd(a0, b0Arr[kLoc], c0)
						c1 = kb.WMMAMulAdd(a0, b1Arr[kLoc], c1)
					}
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						rm := kb.IAdd(rmBase, kb.U32(eIdx))
						mInWG := kb.IAdd(kb.U32(hm*16), rm)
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
			smBaseX := kb.IAdd(kb.IMul(ldRow0, cStride), ldColU32)
			mLocX := kb.IAdd(mLocalBase, ldRow0)
			rowSafeX := kb.Select(kb.ULt(mLocX, tokCnt), kb.IAdd(outOff, mLocX), kb.C0)
			v4OffX := kb.IAdd(kb.IMul(rowSafeX, kDiv16), ldColV4)
			xRowAddr := kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4OffX), kb.U64(16)))

			c9 := kb.U32(9)
			c63 := kb.U32(63)
			c128 := kb.U32(128)
			scBlkHalf := kb.BitAnd(kb.Shr(lid, kb.C6), kb.C1)
			scRowM := kb.BitAnd(lid, c63)
			scMLoc := kb.IAdd(mLocalBase, scRowM)
			isScLid := kb.ULt(lid, c64)
			if isDual32 {
				isScLid = kb.ULt(lid, c128)
			}
			scOk := kb.LogAnd(isScLid, kb.ULt(scMLoc, tokCnt))
			scRowBase := kb.IMul(kb.Select(scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)

			type tailPref struct {
				x0, xSc, odd ir.Val
				u            [9]ir.Val
			}
			issuePref := func(kBase ir.Val) tailPref {
				var p tailPref
				p.x0 = kb.LoadVec4U32(xRowAddr, kb.Shr(kBase, kb.C4))
				if isIQ4 {
					blkIdx := kb.IAdd(kb.Shr(kBase, kb.C5), scBlkHalf)
					p.xSc = kb.Select(scOk, kb.LoadF32(xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					pairU32 := kb.IMul(kb.Shr(kBase, kb.C6), c9)
					for j := uint32(0); j < 9; j++ {
						p.u[j] = kb.LoadU32(wRowBase, kb.IAdd(pairU32, kb.U32(j)))
					}
				} else {
					blkIdx := kb.Shr(kBase, kb.C6)
					p.xSc = kb.Select(scOk, kb.LoadF32(xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					pairU32 := kb.IMul(kb.Shr(blkIdx, kb.C1), c9)
					p.odd = kb.INe(kb.BitAnd(blkIdx, kb.C1), kb.C0)
					uBase := kb.IAdd(pairU32, kb.Select(p.odd, kb.C4, kb.C0))
					for j := uint32(0); j < 5; j++ {
						p.u[j] = kb.LoadU32(wRowBase, kb.IAdd(uBase, kb.U32(j)))
					}
				}
				return p
			}
			commitPref := func(p tailPref) {
				kb.If(isScLid, func() {
					kb.StoreShared(smemXSc, lid, p.xSc)
				})
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemA, kb.IAdd(smBaseX, kb.U32(wi)), kb.Extract(p.x0, wi))
				}
				if isIQ4 {
					kb.StoreShared(smemD, wRowLoc, kb.Select(wRowOk, kb.UnpackFP16Low(p.u[0]), kb.CF0))
					kb.StoreShared(smemD, kb.IAdd(c256, wRowLoc), kb.Select(wRowOk, kb.UnpackFP16Low(kb.Shr(p.u[4], c16)), kb.CF0))
					for h := uint32(0); h < 2; h++ {
						for wi := uint32(0); wi < 4; wi++ {
							var qw ir.Val
							if h == 0 {
								qw = kb.BitOr(kb.Shr(p.u[wi], c16), kb.Shl(p.u[wi+1], c16))
							} else {
								qw = p.u[5+wi]
							}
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
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(h*8+wi)), pLo)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(h*8+4+wi)), pHi)
						}
					}
				} else {
					dRaw := kb.Select(p.odd, kb.Shr(p.u[0], c16), p.u[0])
					kb.StoreShared(smemD, wRowLoc, kb.Select(wRowOk, kb.UnpackFP16Low(dRaw), kb.CF0))
					for wIdx := uint32(0); wIdx < 4; wIdx++ {
						qw := kb.Select(p.odd, p.u[wIdx+1], kb.BitOr(kb.Shr(p.u[wIdx], c16), kb.Shl(p.u[wIdx+1], c16)))
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.U32(bi*8), kb.C8)
							kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(wIdx*4+bi)), kb.LoadShared(smemLut, b8))
						}
					}
				}
			}

			commitPref(issuePref(kb.C0))
			kb.WorkgroupBarrier()
			kb.ForU32(cKStep, K, cKStep, func(kNext ir.Val) {
				pref := issuePref(kNext)
				emitDownWMMA()
				kb.WorkgroupBarrier()
				commitPref(pref)
				kb.WorkgroupBarrier()
			})
			emitDownWMMA()
			kb.WorkgroupBarrier()
		} else {
			// Q5_0 (K_step = 32, 22B = 11 u16s)
			xRow32 := kb.Shr(lid, kb.C1)
			xHalf32 := kb.BitAnd(lid, kb.C1)
			isXLd32 := kb.ULt(xRow32, c64)
			smBaseX32 := kb.IAdd(kb.IMul(xRow32, cStride), kb.Shl(xHalf32, kb.C2))
			mLoc32 := kb.IAdd(mLocalBase, xRow32)
			mOk32 := kb.LogAnd(isXLd32, kb.ULt(mLoc32, tokCnt))
			rowSafe32 := kb.Select(mOk32, kb.IAdd(outOff, mLoc32), kb.C0)
			c11 := kb.U32(11)
			cS16 := kb.S32(16)
			isScLid := kb.ULt(lid, c64)
			scMLoc := kb.IAdd(mLocalBase, kb.Select(isScLid, lid, kb.C0))
			scOk := kb.ULt(scMLoc, tokCnt)
			scRowBase := kb.IMul(kb.Select(scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)

			kb.ForU32(kb.C0, K, cKStep, func(kBase ir.Val) {
				blkIdx := kb.Shr(kBase, kb.C5)
				kb.If(isScLid, func() {
					kb.StoreShared(smemXSc, lid, kb.Select(scOk, kb.LoadF32(xScAddr, kb.IAdd(scRowBase, blkIdx)), kb.CF0))
				})
				kb.If(isXLd32, func() {
					xv := kb.LoadVec4U32(xS8Addr, kb.IAdd(kb.IMul(rowSafe32, kDiv16), kb.IAdd(kb.Shr(kBase, kb.C4), xHalf32)))
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreShared(smemA, kb.IAdd(smBaseX32, kb.U32(wi)), kb.Extract(xv, wi))
					}
				})
				b16 := kb.IMul(blkIdx, c11)
				dVal := kb.Select(wRowOk, kb.UnpackFP16Low(kb.LoadU16(wRowBase, b16)), kb.CF0)
				kb.StoreShared(smemD, wRowLoc, dVal)
				qh := kb.BitOr(kb.LoadU16(wRowBase, kb.IAdd(b16, kb.C1)), kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(b16, kb.C2)), c16))
				for wi := uint32(0); wi < 4; wi++ {
					qs32 := kb.BitOr(
						kb.LoadU16(wRowBase, kb.IAdd(b16, kb.U32(3+wi*2))),
						kb.Shl(kb.LoadU16(wRowBase, kb.IAdd(b16, kb.U32(4+wi*2))), c16),
					)
					var loB [4]ir.Val
					var hiB [4]ir.Val
					for j := uint32(0); j < 4; j++ {
						b8 := kb.BitFieldUExtract(qs32, kb.U32(j*8), kb.C8)
						lo4 := kb.BitAnd(b8, c15)
						hi4 := kb.Shr(b8, kb.C4)
						hbLo := kb.BitFieldUExtract(qh, kb.U32(wi*4+j), kb.C1)
						hbHi := kb.BitFieldUExtract(qh, kb.U32(16+wi*4+j), kb.C1)
						vLoS := kb.ISub(kb.BitcastS32(kb.BitOr(lo4, kb.Shl(hbLo, kb.C4))), cS16)
						vHiS := kb.ISub(kb.BitcastS32(kb.BitOr(hi4, kb.Shl(hbHi, kb.C4))), cS16)
						loB[j] = kb.BitAnd(kb.BitcastU32(vLoS), cFF)
						hiB[j] = kb.BitAnd(kb.BitcastU32(vHiS), cFF)
					}
					pLo := kb.BitOr(kb.BitOr(loB[0], kb.Shl(loB[1], kb.C8)), kb.BitOr(kb.Shl(loB[2], c16), kb.Shl(loB[3], c24)))
					pHi := kb.BitOr(kb.BitOr(hiB[0], kb.Shl(hiB[1], kb.C8)), kb.BitOr(kb.Shl(hiB[2], c16), kb.Shl(hiB[3], c24)))
					kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(wi)), pLo)
					kb.StoreShared(smemB, kb.IAdd(wSmOff, kb.U32(4+wi)), pHi)
				}
				kb.WorkgroupBarrier()
				emitDownWMMA()
				kb.WorkgroupBarrier()
			})
		}

		nDiv2 := kb.Shr(N, kb.C1)
		isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				nGlob := kb.IAdd(tileNBase, kb.IAdd(subNBase, kb.IAdd(kb.U32(hn*16), rnLane)))
				nOk := kb.ULt(nGlob, N)
				nPair := kb.Shr(nGlob, kb.C1)
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.U32(eIdx))
					mLoc := kb.IAdd(mLocalBase, kb.IAdd(kb.U32(hm*16), rm))
					v := kb.LoadLocal(accF32[ci][eIdx])
					v1 := kb.SubgroupShuffleXor(v, kb.C1)
					pk := kb.PackHalf2x16(v, v1)
					kb.If(kb.LogAnd(kb.LogAnd(kb.ULt(mLoc, tokCnt), nOk), isEvenCol), func() {
						kb.StoreU32(outF16Addr, kb.IAdd(kb.IMul(kb.IAdd(outOff, mLoc), nDiv2), nPair), pk)
					})
				}
			}
		}
	})
	return kb.Build()
}
