package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// BatchHitPlanEntry is a 32-byte GPU-readable descriptor for one VRAM-hit MoE expert in a batched verify window.
type BatchHitPlanEntry struct {
	BDAGate  uint64
	BDAUp    uint64
	BDADown  uint64
	Weight   float32
	TokenIdx uint32
}

// BatchTokenRange holds the [StartHit, EndHit) slice in the flat BatchHitPlanEntry array + SharedScale for one token t.
type BatchTokenRange struct {
	StartHit    uint32
	EndHit      uint32
	SharedScale float32
	Pad         uint32
}

// UniqueExpertPlanEntry is a 64-byte descriptor grouping up to 4 tokens in a batch that share the same VRAM-resident MoE expert.
type UniqueExpertPlanEntry struct {
	BDAGate uint64    // off 0
	BDAUp   uint64    // off 8
	BDADown uint64    // off 16
	Count   uint32    // off 24 (1..4)
	Pad     uint32    // off 28
	TokIdx  [4]uint32 // off 32
	HidSlot [4]uint32 // off 48
}

// HitReduceEntry is an 8-byte descriptor mapping one token's expert hit to its HidSlot in scExpDownTmp and router Weight.
type HitReduceEntry struct {
	HidSlot uint32
	Weight  float32
}

// BatchMultiExpertPushConst is the 64-byte kernarg block for BatchUnique/MultiExpert GateUpSwiGLU & Down kernels.
type BatchMultiExpertPushConst struct {
	PlanAddr   uint64 // off 0
	RangesAddr uint64 // off 8
	XAddr      uint64 // off 16
	OutAddr    uint64 // off 24
	LutAddr    uint64 // off 32
	Lut2Addr   uint64 // off 40
	TotalHits  uint32 // off 48 (0xFFFFFFFF -> read from RangesAddr[0 or 1])
	Rows       uint32 // off 52
	Cols       uint32 // off 56
	Pad        uint32 // off 60
}

var (
	moeV2ArgTypes = []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	moeV2ArgOffs = []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
)

// BatchUniqueExpertGateUpSwiGLUV2Spec fuses Gate + Up + SwiGLU across deduplicated VRAM-hit experts (up to 4 tokens/expert).
// Grid = (ceil(Rows/4), NumUnique or Indirect, 1), localX = 128.
func BatchUniqueExpertGateUpSwiGLUV2Spec(gateType gguf.TensorType) rdna4.KernelSpec {
	return batchGateUpV2Core(gateType, true)
}

// BatchMultiExpertGateUpSwiGLUV2Spec fuses Gate + Up + SwiGLU across per-hit (T=1 & MTP) MoE experts.
// Grid = (ceil(Rows/4), TotalHits or Indirect, 1), localX = 128.
func BatchMultiExpertGateUpSwiGLUV2Spec(gateType gguf.TensorType) rdna4.KernelSpec {
	return batchGateUpV2Core(gateType, false)
}

func batchGateUpV2Core(gateType gguf.TensorType, uniqueMode bool) rdna4.KernelSpec {
	if gateType == gguf.TypeIQ2_S {
		return BuildMoEGateUpV2IQ2SRawSpec(uniqueMode)
	}
	if gateType == gguf.TypeIQ2_XXS {
		return BuildMoEGateUpV2IQ2XXSRawSpec(uniqueMode)
	}
	const localX = 128
	maxK := 1
	modeName := "Multi"
	if uniqueMode {
		maxK = 4
		modeName = "Uniq"
	}
	kb := NewKB(fmt.Sprintf("MoE_%sGateUpV2_%d", modeName, gateType), localX, moeV2ArgTypes, moeV2ArgOffs)

	var halfWords uint32
	switch gateType {
	case gguf.TypeQ2_0:
		halfWords = 720
	case gguf.TypeIQ2_XXS:
		halfWords = 660
	case gguf.TypeIQ4_NL:
		halfWords = 720
	case gguf.TypeQ8_0:
		halfWords = 1360
	default:
		halfWords = 820
	}
	smemW := kb.DeclareSharedU32(2 * halfWords)
	var smemSign, smemSign16, smemLutF32 ir.SharedArray
	switch gateType {
	case gguf.TypeIQ2_S:
		smemSign16 = kb.DeclareSharedVec2U32(16)
	case gguf.TypeIQ2_XXS:
		smemSign = kb.DeclareSharedVec4U32(128)
	case gguf.TypeIQ4_NL:
		smemLutF32 = kb.DeclareSharedF32(16)
	}

	vUniq := kb.DeclareLocal(ir.TU32, kb.C0)
	var vG, vU [4]ir.LocalVar
	for k := 0; k < maxK; k++ {
		vG[k] = kb.DeclareLocal(ir.TF32, kb.CF0)
		vU[k] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	numUniqPC := kb.ArgU32(6)
	kb.StoreLocal(vUniq, numUniqPC)
	kb.If(kb.IEq(numUniqPC, kb.U32(0xFFFFFFFF)), func() {
		cntIdx := kb.C0
		if uniqueMode {
			cntIdx = kb.C1
		}
		kb.StoreLocal(vUniq, kb.LoadU32(kb.ArgU64(1), cntIdx))
	})
	numUnique := kb.LoadLocal(vUniq)

	kb.If(kb.ULt(uIdx, numUnique), func() {
		rows := kb.ArgU32(7)
		cols := kb.ArgU32(8)

		planAddr := kb.ArgU64(0)
		xBaseAddr := kb.ArgU64(2)
		outAddr := kb.ArgU64(3)
		lutAddr := kb.ArgU64(4)
		lut2Addr := kb.ArgU64(5)

		var gBaseAddr, uBaseAddr, count ir.Val
		var xTokAddrs [4]ir.Val
		var hidSlot [4]ir.Val
		if uniqueMode {
			pBase64 := kb.Shl(uIdx, kb.C3)
			pBase32 := kb.Shl(uIdx, kb.C4)
			gBaseAddr = kb.LoadU64(planAddr, pBase64)
			uBaseAddr = kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C1))
			count = kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(6)))
			for k := uint32(0); k < 4; k++ {
				tok := kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(8+k)))
				hidSlot[k] = kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(12+k)))
				xTokAddrs[k] = kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tok, cols)), kb.U64(4)))
			}
		} else {
			pBase64 := kb.Shl(uIdx, kb.C2)
			gBaseAddr = kb.LoadU64(planAddr, pBase64)
			uBaseAddr = kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C1))
			tok := kb.LoadU32(planAddr, kb.IAdd(kb.Shl(uIdx, kb.C3), kb.C7))
			hidSlot[0] = uIdx
			xTokAddrs[0] = kb.IAddU64(xBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(tok, cols)), kb.U64(4)))
		}

		cHalfW := kb.U32(halfWords)
		c128 := kb.U32(128)
		wgRow0 := kb.Shl(wgX, kb.C2)
		remR := kb.ISub(rows, wgRow0)
		remRows := kb.Select(kb.UGt(remR, kb.C4), kb.C4, remR)

		c9 := kb.U32(9)
		var rowWords ir.Val
		switch gateType {
		case gguf.TypeQ2_0:
			rowWords = kb.IMul(kb.Shr(cols, c9), kb.U32(36))
		case gguf.TypeIQ2_XXS:
			rowWords = kb.IMul(kb.Shr(cols, c9), kb.U32(33))
		case gguf.TypeIQ4_NL:
			rowWords = kb.IMul(kb.Shr(cols, kb.C6), c9)
		case gguf.TypeQ8_0:
			rowWords = kb.IMul(kb.Shr(cols, kb.C6), kb.U32(17))
		default:
			rowWords = kb.IMul(kb.Shr(cols, c9), kb.U32(41))
		}
		rowBytes := kb.IMulU64(kb.U32ToU64(rowWords), kb.U64(4))
		totalV4 := kb.Shr(kb.IMul(remRows, rowWords), kb.C2)
		wgByteOff := kb.IMulU64(kb.U32ToU64(wgRow0), rowBytes)
		gV4Addr := kb.IAddU64(gBaseAddr, wgByteOff)
		uV4Addr := kb.IAddU64(uBaseAddr, wgByteOff)

		switch gateType {
		case gguf.TypeIQ2_S:
			kb.If(kb.ULt(lid, kb.C16), func() {
				w0 := kb.BitOr(kb.Shl(kb.BitAnd(lid, kb.C1), kb.U32(15)), kb.Shl(kb.BitAnd(lid, kb.C2), kb.U32(30)))
				w1 := kb.BitOr(kb.Shl(kb.BitAnd(lid, kb.C4), kb.U32(13)), kb.Shl(kb.BitAnd(lid, kb.C8), kb.U32(28)))
				kb.StoreShared(smemSign16, lid, kb.ConstructVec2U32(w0, w1))
			})
		case gguf.TypeIQ2_XXS:
			kb.StoreShared(smemSign, lid, kb.LoadVec4U32(lut2Addr, lid))
		case gguf.TypeIQ4_NL:
			kb.If(kb.ULt(lid, kb.C16), func() {
				kb.StoreShared(smemLutF32, lid, kb.LoadS8AsF32(lutAddr, lid))
			})
			kb.WorkgroupBarrier()
		}

		storeV4ToSmem := func(base, vIdx, v4 ir.Val) {
			wBase := kb.IAdd(base, kb.Shl(vIdx, kb.C2))
			kb.StoreShared(smemW, wBase, kb.Extract(v4, 0))
			kb.StoreShared(smemW, kb.IAdd(wBase, kb.C1), kb.Extract(v4, 1))
			kb.StoreShared(smemW, kb.IAdd(wBase, kb.C2), kb.Extract(v4, 2))
			kb.StoreShared(smemW, kb.IAdd(wBase, kb.C3), kb.Extract(v4, 3))
		}
		if gateType != gguf.TypeQ8_0 && gateType != gguf.TypeIQ4_NL {
			iv1 := kb.IAdd(lid, c128)
			ok0 := kb.ULt(lid, totalV4)
			ok1 := kb.ULt(iv1, totalV4)
			s0 := kb.Select(ok0, lid, kb.C0)
			s1 := kb.Select(ok1, iv1, kb.C0)
			g0 := kb.LoadVec4U32NT(gV4Addr, s0)
			u0 := kb.LoadVec4U32NT(uV4Addr, s0)
			g1 := kb.LoadVec4U32NT(gV4Addr, s1)
			u1 := kb.LoadVec4U32NT(uV4Addr, s1)
			kb.If(ok0, func() {
				storeV4ToSmem(kb.C0, lid, g0)
				storeV4ToSmem(cHalfW, lid, u0)
			})
			kb.If(ok1, func() {
				storeV4ToSmem(kb.C0, iv1, g1)
				storeV4ToSmem(cHalfW, iv1, u1)
			})
			kb.WorkgroupBarrier()
		}

		subBaseG := kb.IMul(subID, rowWords)
		subBaseU := kb.IAdd(cHalfW, subBaseG)

		smemU8At := func(base, byteOff ir.Val) ir.Val {
			w := kb.LoadShared(smemW, kb.IAdd(base, kb.Shr(byteOff, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C3), kb.C3)
			return kb.BitFieldUExtract(w, bitOff, kb.C8)
		}
		smemU16At := func(base, byteOff ir.Val) ir.Val {
			w := kb.LoadShared(smemW, kb.IAdd(base, kb.Shr(byteOff, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3)
			return kb.BitFieldUExtract(w, bitOff, kb.C16)
		}
		smemU32Unaligned2At := func(base, byteOff ir.Val) ir.Val {
			wIdx := kb.IAdd(base, kb.Shr(byteOff, kb.C2))
			w0 := kb.LoadShared(smemW, wIdx)
			w1 := kb.LoadShared(smemW, kb.IAdd(wIdx, kb.C1))
			isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
			return kb.Select(isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
		}
		addVar := func(lv ir.LocalVar, delta ir.Val) {
			kb.StoreLocal(lv, kb.FAdd(kb.LoadLocal(lv), delta))
		}

		row := kb.IAdd(wgRow0, subID)
		kb.If(kb.ULt(row, rows), func() {
			for k := 0; k < maxK; k++ {
				kb.StoreLocal(vG[k], kb.CF0)
				kb.StoreLocal(vU[k], kb.CF0)
			}

			switch gateType {
			case gguf.TypeQ2_0:
				c18 := kb.U32(18)
				c36 := kb.U32(36)
				nb := kb.Shr(cols, kb.C6)
				nChunks8 := kb.Shr(nb, kb.C3)

				bLocal := kb.Shr(lane, kb.C2)
				q4 := kb.BitAnd(lane, kb.C3)
				bOff := kb.IMul(bLocal, c18)
				qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))

				kb.ForU32(kb.C0, nChunks8, kb.C1, func(cIdx ir.Val) {
					cOffW := kb.IMul(cIdx, c36)
					gC := kb.IAdd(subBaseG, cOffW)
					uC := kb.IAdd(subBaseU, cOffW)

					dG := kb.UnpackFP16Low(smemU16At(gC, bOff))
					dU := kb.UnpackFP16Low(smemU16At(uC, bOff))
					qsG := smemU32Unaligned2At(gC, qsOff)
					qsU := smemU32Unaligned2At(uC, qsOff)
					var wG, wU [16]ir.Val
					for k := uint32(0); k < 4; k++ {
						sh := kb.U32(k * 8)
						qbG := kb.BitFieldUExtract(qsG, sh, kb.C8)
						qbU := kb.BitFieldUExtract(qsU, sh, kb.C8)
						wG[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qbG, kb.C3)), kb.CF1)
						wG[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C2), kb.C3)), kb.CF1)
						wG[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C4), kb.C3)), kb.CF1)
						wG[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbG, kb.C6), kb.C3)), kb.CF1)
						wU[k*4+0] = kb.FSub(kb.U32ToF32(kb.BitAnd(qbU, kb.C3)), kb.CF1)
						wU[k*4+1] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C2), kb.C3)), kb.CF1)
						wU[k*4+2] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C4), kb.C3)), kb.CF1)
						wU[k*4+3] = kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qbU, kb.C6), kb.C3)), kb.CF1)
					}
					bGlob := kb.IAdd(kb.Shl(cIdx, kb.C3), bLocal)
					xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C4), kb.Shl(q4, kb.C2))
					for t := uint32(0); t < uint32(maxK); t++ {
						dotOne := func() {
							bsG := kb.CF0
							bsU := kb.CF0
							for k := uint32(0); k < 4; k++ {
								xv := kb.LoadVec4F32(xTokAddrs[t], kb.IAdd(xBaseV4, kb.U32(k)))
								x0, x1, x2, x3 := kb.Extract(xv, 0), kb.Extract(xv, 1), kb.Extract(xv, 2), kb.Extract(xv, 3)
								bsG = kb.FMA(wG[k*4+0], x0, bsG)
								bsG = kb.FMA(wG[k*4+1], x1, bsG)
								bsG = kb.FMA(wG[k*4+2], x2, bsG)
								bsG = kb.FMA(wG[k*4+3], x3, bsG)
								bsU = kb.FMA(wU[k*4+0], x0, bsU)
								bsU = kb.FMA(wU[k*4+1], x1, bsU)
								bsU = kb.FMA(wU[k*4+2], x2, bsU)
								bsU = kb.FMA(wU[k*4+3], x3, bsU)
							}
							addVar(vG[t], kb.FMul(dG, bsG))
							addVar(vU[t], kb.FMul(dU, bsU))
						}
						if t == 0 {
							dotOne()
						} else {
							kb.If(kb.UGt(count, kb.U32(t)), dotOne)
						}
					}
				})

			case gguf.TypeIQ4_NL:
				c18 := kb.U32(18)
				c0F := kb.U32(0x0F)
				nbHalf := kb.Shr(cols, kb.C6)
				halfRowW := kb.Shr(rowWords, kb.C1)
				halfRowV4 := kb.Shr(halfRowW, kb.C2)
				rowV4 := kb.Shr(rowWords, kb.C2)
				nChunksHalf := kb.Shl(nbHalf, kb.C2)
				subBaseGH := kb.IMul(subID, halfRowW)
				subBaseUH := kb.IAdd(cHalfW, subBaseGH)
				laneRow := kb.Shr(lid, kb.C5)
				laneInRow := kb.BitAnd(lid, kb.U32(31))

				kb.ForU32(kb.C0, kb.C2, kb.C1, func(pass ir.Val) {
					passV4Off := kb.IMul(pass, halfRowV4)
					src0 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, laneInRow))
					dst0 := kb.IAdd(kb.IMul(laneRow, halfRowV4), laneInRow)
					storeV4ToSmem(kb.C0, dst0, kb.LoadVec4U32NT(gV4Addr, src0))
					storeV4ToSmem(cHalfW, dst0, kb.LoadVec4U32NT(uV4Addr, src0))
					j1 := kb.IAdd(laneInRow, kb.C32)
					kb.If(kb.ULt(j1, halfRowV4), func() {
						src1 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, j1))
						dst1 := kb.IAdd(kb.IMul(laneRow, halfRowV4), j1)
						storeV4ToSmem(kb.C0, dst1, kb.LoadVec4U32NT(gV4Addr, src1))
						storeV4ToSmem(cHalfW, dst1, kb.LoadVec4U32NT(uV4Addr, src1))
					})
					kb.SubgroupBarrier()

					bPassOff := kb.IMul(pass, nbHalf)
					kb.ForU32(lane, nChunksHalf, kb.C32, func(c ir.Val) {
						b := kb.Shr(c, kb.C2)
						q4 := kb.BitAnd(c, kb.C3)
						bOff := kb.IMul(b, c18)
						qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2)))
						dG := kb.UnpackFP16Low(smemU16At(subBaseGH, bOff))
						dU := kb.UnpackFP16Low(smemU16At(subBaseUH, bOff))
						qsG := smemU32Unaligned2At(subBaseGH, qsOff)
						qsU := smemU32Unaligned2At(subBaseUH, qsOff)
						bGlob := kb.IAdd(bPassOff, b)
						xBaseV4 := kb.IAdd(kb.Shl(bGlob, kb.C3), q4)
						var gLo, gHi, uLo, uHi [4]ir.Val
						for k := uint32(0); k < 4; k++ {
							sh := kb.U32(k * 8)
							qbG := kb.BitFieldUExtract(qsG, sh, kb.C8)
							qbU := kb.BitFieldUExtract(qsU, sh, kb.C8)
							gLo[k] = kb.LoadShared(smemLutF32, kb.BitAnd(qbG, c0F))
							gHi[k] = kb.LoadShared(smemLutF32, kb.Shr(qbG, kb.C4))
							uLo[k] = kb.LoadShared(smemLutF32, kb.BitAnd(qbU, c0F))
							uHi[k] = kb.LoadShared(smemLutF32, kb.Shr(qbU, kb.C4))
						}
						for t := uint32(0); t < uint32(maxK); t++ {
							dotOne := func() {
								xvLo := kb.LoadVec4F32(xTokAddrs[t], xBaseV4)
								xvHi := kb.LoadVec4F32(xTokAddrs[t], kb.IAdd(xBaseV4, kb.C4))
								bsG, bsU := kb.CF0, kb.CF0
								for k := uint32(0); k < 4; k++ {
									xLo := kb.Extract(xvLo, k)
									xHi := kb.Extract(xvHi, k)
									bsG = kb.FMA(gLo[k], xLo, bsG)
									bsG = kb.FMA(gHi[k], xHi, bsG)
									bsU = kb.FMA(uLo[k], xLo, bsU)
									bsU = kb.FMA(uHi[k], xHi, bsU)
								}
								addVar(vG[t], kb.FMul(dG, bsG))
								addVar(vU[t], kb.FMul(dU, bsU))
							}
							if t == 0 {
								dotOne()
							} else {
								kb.If(kb.UGt(count, kb.U32(t)), dotOne)
							}
						}
					})
					kb.SubgroupBarrier()
				})

			case gguf.TypeQ8_0:
				c34 := kb.U32(34)
				nbHalf := kb.Shr(cols, kb.C6)
				halfRowW := kb.Shr(rowWords, kb.C1)
				halfRowV4 := kb.Shr(halfRowW, kb.C2)
				rowV4 := kb.Shr(rowWords, kb.C2)
				nChunksHalf := kb.Shl(nbHalf, kb.C3)
				subBaseGH := kb.IMul(subID, halfRowW)
				subBaseUH := kb.IAdd(cHalfW, subBaseGH)
				laneRow := kb.Shr(lid, kb.C5)
				laneInRow := kb.BitAnd(lid, kb.U32(31))

				kb.ForU32(kb.C0, kb.C2, kb.C1, func(pass ir.Val) {
					passV4Off := kb.IMul(pass, halfRowV4)
					kb.ForU32(laneInRow, halfRowV4, kb.C32, func(jv ir.Val) {
						kb.If(kb.ULt(laneRow, remRows), func() {
							srcV4 := kb.IAdd(kb.IMul(laneRow, rowV4), kb.IAdd(passV4Off, jv))
							dstV4 := kb.IAdd(kb.IMul(laneRow, halfRowV4), jv)
							storeV4ToSmem(kb.C0, dstV4, kb.LoadVec4U32NT(gV4Addr, srcV4))
							storeV4ToSmem(cHalfW, dstV4, kb.LoadVec4U32NT(uV4Addr, srcV4))
						})
					})
					kb.SubgroupBarrier()

					bPassOff := kb.IMul(pass, nbHalf)
					kb.ForU32(lane, nChunksHalf, kb.C32, func(c ir.Val) {
						b := kb.Shr(c, kb.C3)
						q8 := kb.BitAnd(c, kb.C7)
						bOff := kb.IMul(b, c34)
						qsOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2)))
						dG := kb.UnpackFP16Low(smemU16At(subBaseGH, bOff))
						dU := kb.UnpackFP16Low(smemU16At(subBaseUH, bOff))
						qsG := smemU32Unaligned2At(subBaseGH, qsOff)
						qsU := smemU32Unaligned2At(subBaseUH, qsOff)
						bGlob := kb.IAdd(bPassOff, b)
						xIdx := kb.IAdd(kb.Shl(bGlob, kb.C3), q8)
						var wG, wU [4]ir.Val
						for k := uint32(0); k < 4; k++ {
							sh := kb.U32(k * 8)
							wG[k] = kb.S32ToF32(kb.BitFieldSExtract(qsG, sh, kb.C8))
							wU[k] = kb.S32ToF32(kb.BitFieldSExtract(qsU, sh, kb.C8))
						}
						for t := uint32(0); t < uint32(maxK); t++ {
							dotOne := func() {
								xv := kb.LoadVec4F32(xTokAddrs[t], xIdx)
								bsG, bsU := kb.CF0, kb.CF0
								for k := uint32(0); k < 4; k++ {
									xk := kb.Extract(xv, k)
									bsG = kb.FMA(wG[k], xk, bsG)
									bsU = kb.FMA(wU[k], xk, bsU)
								}
								addVar(vG[t], kb.FMul(dG, bsG))
								addVar(vU[t], kb.FMul(dU, bsU))
							}
							if t == 0 {
								dotOne()
							} else {
								kb.If(kb.UGt(count, kb.U32(t)), dotOne)
							}
						}
					})
					kb.SubgroupBarrier()
				})

			default: // IQ2_XXS, IQ2_S
				nb := kb.Shr(cols, kb.C8)
				nPairs := kb.Shr(nb, kb.C1)
				ib32 := kb.Shr(lane, kb.C2)
				l := kb.BitAnd(lane, kb.C3)
				xLaneV4 := kb.Shl(lane, kb.C1)

				var pairWords, blkBytes uint32
				if gateType == gguf.TypeIQ2_XXS {
					pairWords, blkBytes = 33, 66
				} else {
					pairWords, blkBytes = 41, 82
				}
				cPairW := kb.U32(pairWords)
				cBlkB := kb.U32(blkBytes)
				c64 := kb.U32(64)

				var sQsW, sQsB, sQhW, sQhB [2]ir.Val
				var sQhShift, sIsHiHalf, sC0F, sC300, c20 ir.Val
				if gateType == gguf.TypeIQ2_S {
					sC0F = kb.U32(0x0F)
					sC300 = kb.U32(0x300)
					c20 = kb.U32(20)
					sIsHiHalf = kb.INe(kb.BitAnd(l, kb.C2), kb.C0)
					sQhShift = kb.ISub(kb.C8, kb.Shl(l, kb.C1))
					for bi, bo := range [2]uint32{0, 82} {
						qsOff := kb.IAdd(kb.U32(bo+2), lane)
						sQsW[bi] = kb.Shr(qsOff, kb.C2)
						sQsB[bi] = kb.Shl(kb.BitAnd(qsOff, kb.C3), kb.C3)
						qhOff := kb.IAdd(kb.U32(bo+66), ib32)
						sQhW[bi] = kb.Shr(qhOff, kb.C2)
						sQhB[bi] = kb.Shl(kb.BitAnd(qhOff, kb.C3), kb.C3)
					}
				}

				decodeMeta := func(smemBase, bOff ir.Val, bi int) (ir.Val, ir.Val, ir.Val) {
					if gateType == gguf.TypeIQ2_XXS {
						d := kb.UnpackFP16Low(smemU16At(smemBase, bOff))
						subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
						gIdx := smemU8At(smemBase, kb.IAdd(subOff, l))
						aux1 := smemU32Unaligned2At(smemBase, kb.IAdd(subOff, kb.C4))
						db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, kb.U32(28))))), kb.CFQuarter)
						sIdx := kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), kb.U32(127))
						return db, gIdx, sIdx
					}
					var d ir.Val
					if bi == 0 {
						d = kb.UnpackFP16Low(kb.LoadShared(smemW, smemBase))
					} else {
						d = kb.UnpackFP16High(kb.LoadShared(smemW, kb.IAdd(smemBase, c20)))
					}
					qsIdx := kb.IAdd(smemBase, sQsW[bi])
					qsB := kb.BitFieldUExtract(kb.LoadShared(smemW, qsIdx), sQsB[bi], kb.C8)
					sIdx := kb.BitFieldUExtract(kb.LoadShared(smemW, kb.IAdd(qsIdx, kb.C8)), sQsB[bi], kb.C8)
					qhIdx := kb.IAdd(smemBase, sQhW[bi])
					qhB := kb.BitFieldUExtract(kb.LoadShared(smemW, qhIdx), sQhB[bi], kb.C8)
					scB := kb.BitFieldUExtract(kb.LoadShared(smemW, kb.IAdd(qhIdx, kb.C2)), sQhB[bi], kb.C8)
					scNib := kb.Select(sIsHiHalf, kb.Shr(scB, kb.C4), kb.BitAnd(scB, sC0F))
					db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)
					gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, sQhShift), sC300))
					return db, gIdx, sIdx
				}

				evalPairBlock := func(gBase, uBase, bOff, xIdx ir.Val, bi int) {
					dbG, gIdxG, sIdxG := decodeMeta(gBase, bOff, bi)
					dbU, gIdxU, sIdxU := decodeMeta(uBase, bOff, bi)
					g4G := kb.LoadVec4U32(lutAddr, gIdxG)
					g4U := kb.LoadVec4U32(lutAddr, gIdxU)
					xv0_0 := kb.LoadVec4F32(xTokAddrs[0], xIdx)
					xv1_0 := kb.LoadVec4F32(xTokAddrs[0], kb.IAdd(xIdx, kb.C1))

					var smG, smU [4]ir.Val
					if gateType == gguf.TypeIQ2_S {
						loG := kb.LoadShared(smemSign16, kb.BitAnd(sIdxG, sC0F))
						hiG := kb.LoadShared(smemSign16, kb.Shr(sIdxG, kb.C4))
						loU := kb.LoadShared(smemSign16, kb.BitAnd(sIdxU, sC0F))
						hiU := kb.LoadShared(smemSign16, kb.Shr(sIdxU, kb.C4))
						smG = [4]ir.Val{kb.Extract(loG, 0), kb.Extract(loG, 1), kb.Extract(hiG, 0), kb.Extract(hiG, 1)}
						smU = [4]ir.Val{kb.Extract(loU, 0), kb.Extract(loU, 1), kb.Extract(hiU, 0), kb.Extract(hiU, 1)}
					} else {
						sm4G := kb.LoadShared(smemSign, sIdxG)
						sm4U := kb.LoadShared(smemSign, sIdxU)
						for wi := uint32(0); wi < 4; wi++ {
							smG[wi] = kb.Extract(sm4G, wi)
							smU[wi] = kb.Extract(sm4U, wi)
						}
					}

					var wG, wU [8]ir.Val
					for wi := uint32(0); wi < 4; wi++ {
						pg := kb.BitXor(kb.Extract(g4G, wi), smG[wi])
						wG[wi*2+0] = kb.UnpackFP16Low(pg)
						wG[wi*2+1] = kb.UnpackFP16High(pg)
						pu := kb.BitXor(kb.Extract(g4U, wi), smU[wi])
						wU[wi*2+0] = kb.UnpackFP16Low(pu)
						wU[wi*2+1] = kb.UnpackFP16High(pu)
					}

					dotPair := func(t uint32, xv0, xv1 ir.Val) {
						x0, x1, x2, x3 := kb.Extract(xv0, 0), kb.Extract(xv0, 1), kb.Extract(xv0, 2), kb.Extract(xv0, 3)
						x4, x5, x6, x7 := kb.Extract(xv1, 0), kb.Extract(xv1, 1), kb.Extract(xv1, 2), kb.Extract(xv1, 3)
						sG := kb.FMul(wG[0], x0)
						sG = kb.FMA(wG[1], x1, sG)
						sG = kb.FMA(wG[2], x2, sG)
						sG = kb.FMA(wG[3], x3, sG)
						sG = kb.FMA(wG[4], x4, sG)
						sG = kb.FMA(wG[5], x5, sG)
						sG = kb.FMA(wG[6], x6, sG)
						sG = kb.FMA(wG[7], x7, sG)
						sU := kb.FMul(wU[0], x0)
						sU = kb.FMA(wU[1], x1, sU)
						sU = kb.FMA(wU[2], x2, sU)
						sU = kb.FMA(wU[3], x3, sU)
						sU = kb.FMA(wU[4], x4, sU)
						sU = kb.FMA(wU[5], x5, sU)
						sU = kb.FMA(wU[6], x6, sU)
						sU = kb.FMA(wU[7], x7, sU)
						addVar(vG[t], kb.FMul(dbG, sG))
						addVar(vU[t], kb.FMul(dbU, sU))
					}
					dotPair(0, xv0_0, xv1_0)
					for t := uint32(1); t < uint32(maxK); t++ {
						kb.If(kb.UGt(count, kb.U32(t)), func() {
							xv0 := kb.LoadVec4F32(xTokAddrs[t], xIdx)
							xv1 := kb.LoadVec4F32(xTokAddrs[t], kb.IAdd(xIdx, kb.C1))
							dotPair(t, xv0, xv1)
						})
					}
				}

				kb.ForU32(kb.C0, nPairs, kb.C1, func(p ir.Val) {
					pOffW := kb.IMul(p, cPairW)
					gP := kb.IAdd(subBaseG, pOffW)
					uP := kb.IAdd(subBaseU, pOffW)
					b0 := kb.Shl(p, kb.C1)
					x0Idx := kb.IAdd(kb.Shl(b0, kb.C6), xLaneV4)
					x1Idx := kb.IAdd(x0Idx, c64)
					evalPairBlock(gP, uP, kb.C0, x0Idx, 0)
					evalPairBlock(gP, uP, cBlkB, x1Idx, 1)
				})
			}

			for k := uint32(0); k < uint32(maxK); k++ {
				emitOne := func() {
					gSum := kb.SubgroupFAdd(kb.LoadLocal(vG[k]))
					uSum := kb.SubgroupFAdd(kb.LoadLocal(vU[k]))
					kb.If(kb.IEq(lane, kb.C0), func() {
						outIdx := kb.IAdd(kb.IMul(hidSlot[k], rows), row)
						kb.StoreF32(outAddr, outIdx, kb.FMul(kb.SiLU(gSum), uSum))
					})
				}
				if k == 0 {
					emitOne()
				} else {
					kb.If(kb.UGt(count, kb.U32(k)), emitOne)
				}
			}
		})
	})
	return kb.Build()
}

// BatchUniqueExpertDownV2Spec computes MoE Down projection for deduplicated VRAM-hit experts (up to 4 tokens/expert).
// Supports IQ4_NL, Q2_0, Q5_0, Q8_0. Grid = (ceil(Rows/16), NumUnique or Indirect, 1), localX = 128.
func BatchUniqueExpertDownV2Spec(downType gguf.TensorType) rdna4.KernelSpec {
	if downType == gguf.TypeIQ4_NL {
		return BuildMoEUniqDownV2IQ4NLRawSpec()
	}
	if downType == gguf.TypeQ2_0 {
		return BuildMoEUniqDownV2Q20RawSpec()
	}
	if downType == gguf.TypeQ5_0 {
		return BuildMoEUniqDownV2Q50RawSpec()
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MoE_UniqDownV2_%d", downType), localX, moeV2ArgTypes, moeV2ArgOffs)

	var waveWords uint32 = 184
	if downType == gguf.TypeQ5_0 {
		waveWords = 224
	} else if downType == gguf.TypeQ8_0 {
		waveWords = 344
	}
	smemW := kb.DeclareSharedU32(4 * waveWords)
	var smemLut ir.SharedArray
	if downType == gguf.TypeIQ4_NL {
		smemLut = kb.DeclareSharedF32(16)
	} else if downType == gguf.TypeQ2_0 {
		smemLut = kb.DeclareSharedU32(16)
	}

	vUniq := kb.DeclareLocal(ir.TU32, kb.C0)
	var vAcc [4]ir.LocalVar
	for k := 0; k < 4; k++ {
		vAcc[k] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	wgX := kb.WGIdX()
	uIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	numUniqPC := kb.ArgU32(6)
	kb.StoreLocal(vUniq, numUniqPC)
	kb.If(kb.IEq(numUniqPC, kb.U32(0xFFFFFFFF)), func() {
		kb.StoreLocal(vUniq, kb.LoadU32(kb.ArgU64(1), kb.C1))
	})
	numUnique := kb.LoadLocal(vUniq)

	kb.If(kb.ULt(uIdx, numUnique), func() {
		if downType == gguf.TypeIQ4_NL {
			lutAddr := kb.ArgU64(4)
			kb.If(kb.ULt(lid, kb.C16), func() {
				kb.StoreShared(smemLut, lid, kb.LoadS8AsF32(lutAddr, lid))
			})
			kb.WorkgroupBarrier()
		} else if downType == gguf.TypeQ2_0 {
			kb.If(kb.ULt(lid, kb.C16), func() {
				cBC00 := kb.U32(0xBC00)
				c3C00 := kb.U32(0x3C00)
				c4000 := kb.U32(0x4000)
				q2f16 := func(q ir.Val) ir.Val {
					v01 := kb.Select(kb.IEq(q, kb.C0), cBC00, kb.C0)
					v23 := kb.Select(kb.IEq(q, kb.C2), c3C00, c4000)
					return kb.Select(kb.ULt(q, kb.C2), v01, v23)
				}
				lo := q2f16(kb.BitAnd(lid, kb.C3))
				hi := q2f16(kb.Shr(lid, kb.C2))
				kb.StoreShared(smemLut, lid, kb.BitOr(lo, kb.Shl(hi, kb.C16)))
			})
			kb.WorkgroupBarrier()
		}

		rows := kb.ArgU32(7)
		cols := kb.ArgU32(8)
		planAddr := kb.ArgU64(0)
		hidBaseAddr := kb.ArgU64(2)
		outAddr := kb.ArgU64(3)

		pBase64 := kb.Shl(uIdx, kb.C3)
		pBase32 := kb.Shl(uIdx, kb.C4)
		dAddr := kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C2))
		count := kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(6)))

		var hidSlot [4]ir.Val
		var xAddrs [4]ir.Val
		for k := uint32(0); k < 4; k++ {
			hidSlot[k] = kb.LoadU32(planAddr, kb.IAdd(pBase32, kb.U32(12+k)))
			xAddrs[k] = kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(hidSlot[k], cols)), kb.U64(4)))
		}

		subBase := kb.IMul(subID, kb.U32(waveWords))

		smemU16 := func(byteOff ir.Val) ir.Val {
			w := kb.LoadShared(smemW, kb.IAdd(subBase, kb.Shr(byteOff, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3)
			return kb.BitFieldUExtract(w, bitOff, kb.C16)
		}
		smemU32Unaligned2 := func(byteOff ir.Val) ir.Val {
			wIdx := kb.IAdd(subBase, kb.Shr(byteOff, kb.C2))
			w0 := kb.LoadShared(smemW, wIdx)
			w1 := kb.LoadShared(smemW, kb.IAdd(wIdx, kb.C1))
			isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
			return kb.Select(isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
		}
		addAcc := func(t uint32, delta ir.Val) {
			kb.StoreLocal(vAcc[t], kb.FAdd(kb.LoadLocal(vAcc[t]), delta))
		}

		rowWaveBase := kb.IAdd(kb.Shl(wgX, kb.C4), kb.Shl(subID, kb.C2))

		switch downType {
		case gguf.TypeIQ4_NL:
			c15 := kb.U32(15)
			c18 := kb.U32(18)
			c0F := kb.U32(0x0F)
			nb := kb.Shr(cols, kb.C5)
			rowBytesU32 := kb.IMul(nb, c18)
			pairWords := kb.Shr(rowBytesU32, kb.C1)
			nChunks := kb.Shl(nb, kb.C2)

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

			pair0Addr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32)))
			pair1Addr := kb.IAddU64(pair0Addr, kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1)))
			pairV4 := kb.Shr(pairWords, kb.C2)
			remV4 := kb.ISub(pairV4, kb.C32)
			vLast0 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))
			vLast1 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))

			p0V4 := kb.LoadVec4U32NT(pair0Addr, lane)
			kb.If(kb.ULt(lane, remV4), func() {
				kb.StoreLocal(vLast0, kb.LoadVec4U32NT(pair0Addr, kb.IAdd(lane, kb.C32)))
			})

			storeV4Burst := func(v0 ir.Val, vLast ir.LocalVar) {
				b0 := kb.IAdd(subBase, kb.Shl(lane, kb.C2))
				kb.StoreShared(smemW, b0, kb.Extract(v0, 0))
				kb.StoreShared(smemW, kb.IAdd(b0, kb.C1), kb.Extract(v0, 1))
				kb.StoreShared(smemW, kb.IAdd(b0, kb.C2), kb.Extract(v0, 2))
				kb.StoreShared(smemW, kb.IAdd(b0, kb.C3), kb.Extract(v0, 3))
				kb.If(kb.ULt(lane, remV4), func() {
					vl := kb.LoadLocal(vLast)
					b1 := kb.IAdd(subBase, kb.Shl(kb.IAdd(lane, kb.C32), kb.C2))
					kb.StoreShared(smemW, b1, kb.Extract(vl, 0))
					kb.StoreShared(smemW, kb.IAdd(b1, kb.C1), kb.Extract(vl, 1))
					kb.StoreShared(smemW, kb.IAdd(b1, kb.C2), kb.Extract(vl, 2))
					kb.StoreShared(smemW, kb.IAdd(b1, kb.C3), kb.Extract(vl, 3))
				})
				kb.SubgroupBarrier()
			}

			evalPair := func(pairIdx uint32, doPrefetchNext bool) {
				for k := 0; k < 4; k++ {
					kb.StoreLocal(vAcc[k], kb.CF0)
				}
				var p1V4 ir.Val
				if doPrefetchNext {
					p1V4 = kb.LoadVec4U32NT(pair1Addr, lane)
					kb.If(kb.ULt(lane, remV4), func() {
						kb.StoreLocal(vLast1, kb.LoadVec4U32NT(pair1Addr, kb.IAdd(lane, kb.C32)))
					})
				}

				kb.ForU32(lane16, nChunks, kb.C16, func(c ir.Val) {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c18))
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
					var vLo, vHi [4]ir.Val
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
						vLo[k] = kb.LoadShared(smemLut, kb.BitAnd(qb, c0F))
						vHi[k] = kb.LoadShared(smemLut, kb.Shr(qb, kb.C4))
					}
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
					for t := uint32(0); t < 4; t++ {
						doOne := func() {
							xvLo := kb.LoadVec4F32(xAddrs[t], xBaseV4)
							xvHi := kb.LoadVec4F32(xAddrs[t], kb.IAdd(xBaseV4, kb.C4))
							bs := kb.FMul(vLo[0], kb.Extract(xvLo, 0))
							bs = kb.FMA(vHi[0], kb.Extract(xvHi, 0), bs)
							bs = kb.FMA(vLo[1], kb.Extract(xvLo, 1), bs)
							bs = kb.FMA(vHi[1], kb.Extract(xvHi, 1), bs)
							bs = kb.FMA(vLo[2], kb.Extract(xvLo, 2), bs)
							bs = kb.FMA(vHi[2], kb.Extract(xvHi, 2), bs)
							bs = kb.FMA(vLo[3], kb.Extract(xvLo, 3), bs)
							bs = kb.FMA(vHi[3], kb.Extract(xvHi, 3), bs)
							addAcc(t, kb.FMul(d, bs))
						}
						if t == 0 {
							doOne()
						} else {
							kb.If(kb.UGt(count, kb.U32(t)), doOne)
						}
					}
				})

				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.U32(pairIdx*2), rHalf))
				for k := uint32(0); k < 4; k++ {
					emitOne := func() {
						av := kb.LoadLocal(vAcc[k])
						s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
						kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
							kb.StoreF32(outAddr, kb.IAdd(kb.IMul(hidSlot[k], rows), row), s)
						})
					}
					if k == 0 {
						emitOne()
					} else {
						kb.If(kb.UGt(count, kb.U32(k)), emitOne)
					}
				}
				if doPrefetchNext {
					storeV4Burst(p1V4, vLast1)
				}
			}

			storeV4Burst(p0V4, vLast0)
			evalPair(0, true)
			evalPair(1, false)

		case gguf.TypeQ2_0:
			c18 := kb.U32(18)
			c0F := kb.U32(0x0F)
			nb := kb.Shr(cols, kb.C6)
			rowBytesU32 := kb.IMul(nb, c18)
			quadWords := rowBytesU32
			nChunks := kb.Shl(nb, kb.C2)

			rQuad := kb.Shr(lane, kb.C3)
			lane8 := kb.BitAnd(lane, kb.C7)
			isQuadLeader := kb.IEq(lane8, kb.C0)
			rQuadByteOff := kb.IMul(rQuad, rowBytesU32)

			quadAddr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32)))
			quadV4 := kb.Shr(quadWords, kb.C2)
			remQ4 := kb.ISub(quadV4, kb.C32)

			qv0 := kb.LoadVec4U32NT(quadAddr, lane)
			qb0 := kb.IAdd(subBase, kb.Shl(lane, kb.C2))
			kb.StoreShared(smemW, qb0, kb.Extract(qv0, 0))
			kb.StoreShared(smemW, kb.IAdd(qb0, kb.C1), kb.Extract(qv0, 1))
			kb.StoreShared(smemW, kb.IAdd(qb0, kb.C2), kb.Extract(qv0, 2))
			kb.StoreShared(smemW, kb.IAdd(qb0, kb.C3), kb.Extract(qv0, 3))
			kb.If(kb.ULt(lane, remQ4), func() {
				qv1 := kb.LoadVec4U32NT(quadAddr, kb.IAdd(lane, kb.C32))
				qb1 := kb.IAdd(subBase, kb.Shl(kb.IAdd(lane, kb.C32), kb.C2))
				kb.StoreShared(smemW, qb1, kb.Extract(qv1, 0))
				kb.StoreShared(smemW, kb.IAdd(qb1, kb.C1), kb.Extract(qv1, 1))
				kb.StoreShared(smemW, kb.IAdd(qb1, kb.C2), kb.Extract(qv1, 2))
				kb.StoreShared(smemW, kb.IAdd(qb1, kb.C3), kb.Extract(qv1, 3))
			})
			kb.SubgroupBarrier()

			for k := 0; k < 4; k++ {
				kb.StoreLocal(vAcc[k], kb.CF0)
			}
			kb.ForU32(lane8, nChunks, kb.C8, func(c ir.Val) {
				b := kb.Shr(c, kb.C2)
				q4 := kb.BitAnd(c, kb.C3)
				bOff := kb.IAdd(rQuadByteOff, kb.IMul(b, c18))
				d := kb.UnpackFP16Low(smemU16(bOff))
				qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
				var wVals [16]ir.Val
				for k := uint32(0); k < 8; k++ {
					nib := kb.BitAnd(kb.Shr(qsW, kb.U32(k*4)), c0F)
					p2 := kb.LoadShared(smemLut, nib)
					wVals[k*2+0] = kb.UnpackFP16Low(p2)
					wVals[k*2+1] = kb.UnpackFP16High(p2)
				}
				xBaseV4 := kb.IAdd(kb.Shl(b, kb.C4), kb.Shl(q4, kb.C2))
				for t := uint32(0); t < 4; t++ {
					doOne := func() {
						bs := kb.CF0
						for k := uint32(0); k < 4; k++ {
							xv := kb.LoadVec4F32(xAddrs[t], kb.IAdd(xBaseV4, kb.U32(k)))
							bs = kb.FMA(wVals[k*4+0], kb.Extract(xv, 0), bs)
							bs = kb.FMA(wVals[k*4+1], kb.Extract(xv, 1), bs)
							bs = kb.FMA(wVals[k*4+2], kb.Extract(xv, 2), bs)
							bs = kb.FMA(wVals[k*4+3], kb.Extract(xv, 3), bs)
						}
						addAcc(t, kb.FMul(d, bs))
					}
					if t == 0 {
						doOne()
					} else {
						kb.If(kb.UGt(count, kb.U32(t)), doOne)
					}
				}
			})

			row := kb.IAdd(rowWaveBase, rQuad)
			for k := uint32(0); k < 4; k++ {
				emitOne := func() {
					av := kb.LoadLocal(vAcc[k])
					s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
					s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
					s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
					kb.If(kb.LogAnd(isQuadLeader, kb.ULt(row, rows)), func() {
						kb.StoreF32(outAddr, kb.IAdd(kb.IMul(hidSlot[k], rows), row), s)
					})
				}
				if k == 0 {
					emitOne()
				} else {
					kb.If(kb.UGt(count, kb.U32(k)), emitOne)
				}
			}

		case gguf.TypeQ5_0:
			c15 := kb.U32(15)
			c22 := kb.U32(22)
			c0F := kb.U32(0x0F)
			cf16 := kb.F32(16.0)
			nb := kb.Shr(cols, kb.C5)
			rowBytesU32 := kb.IMul(nb, c22)
			pairWords := kb.Shr(rowBytesU32, kb.C1)
			nChunks := kb.Shl(nb, kb.C2)

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

			kb.ForU32(kb.C0, kb.C2, kb.C1, func(pairIdx ir.Val) {
				rowPairBase := kb.IAdd(rowWaveBase, kb.Shl(pairIdx, kb.C1))
				pairAddr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowPairBase), kb.U32ToU64(rowBytesU32)))
				kb.ForU32(lane, pairWords, kb.C32, func(wi ir.Val) {
					kb.StoreShared(smemW, kb.IAdd(subBase, wi), kb.LoadU32(pairAddr, wi))
				})
				kb.SubgroupBarrier()

				for k := 0; k < 4; k++ {
					kb.StoreLocal(vAcc[k], kb.CF0)
				}
				kb.ForU32(lane16, nChunks, kb.C16, func(c ir.Val) {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c22))
					d := kb.UnpackFP16Low(smemU16(bOff))
					qh := smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
					jBase := kb.Shl(q4, kb.C2)
					var wLo, wHi [4]ir.Val
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
						jk := kb.IAdd(jBase, kb.U32(k))
						xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, jk), kb.C1), kb.C4)
						xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(jk, kb.C16)), kb.C1), kb.C4)
						wLo[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
						wHi[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
					}
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
					for t := uint32(0); t < 4; t++ {
						doOne := func() {
							xvLo := kb.LoadVec4F32(xAddrs[t], xBaseV4)
							xvHi := kb.LoadVec4F32(xAddrs[t], kb.IAdd(xBaseV4, kb.C4))
							bs := kb.FMul(wLo[0], kb.Extract(xvLo, 0))
							bs = kb.FMA(wHi[0], kb.Extract(xvHi, 0), bs)
							bs = kb.FMA(wLo[1], kb.Extract(xvLo, 1), bs)
							bs = kb.FMA(wHi[1], kb.Extract(xvHi, 1), bs)
							bs = kb.FMA(wLo[2], kb.Extract(xvLo, 2), bs)
							bs = kb.FMA(wHi[2], kb.Extract(xvHi, 2), bs)
							bs = kb.FMA(wLo[3], kb.Extract(xvLo, 3), bs)
							bs = kb.FMA(wHi[3], kb.Extract(xvHi, 3), bs)
							addAcc(t, kb.FMul(d, bs))
						}
						if t == 0 {
							doOne()
						} else {
							kb.If(kb.UGt(count, kb.U32(t)), doOne)
						}
					}
				})

				row := kb.IAdd(rowPairBase, rHalf)
				for k := uint32(0); k < 4; k++ {
					emitOne := func() {
						av := kb.LoadLocal(vAcc[k])
						s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
						kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
							kb.StoreF32(outAddr, kb.IAdd(kb.IMul(hidSlot[k], rows), row), s)
						})
					}
					if k == 0 {
						emitOne()
					} else {
						kb.If(kb.UGt(count, kb.U32(k)), emitOne)
					}
				}
			})

		case gguf.TypeQ8_0:
			c15 := kb.U32(15)
			c34 := kb.U32(34)
			nb := kb.Shr(cols, kb.C5)
			rowBytesU32 := kb.IMul(nb, c34)
			pairWords := kb.Shr(rowBytesU32, kb.C1)
			nChunks := kb.Shl(nb, kb.C3)

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)

			kb.ForU32(kb.C0, kb.C2, kb.C1, func(pairIdx ir.Val) {
				rowPairBase := kb.IAdd(rowWaveBase, kb.Shl(pairIdx, kb.C1))
				pairAddr := kb.IAddU64(dAddr, kb.IMulU64(kb.U32ToU64(rowPairBase), kb.U32ToU64(rowBytesU32)))
				kb.ForU32(lane, pairWords, kb.C32, func(wi ir.Val) {
					kb.StoreShared(smemW, kb.IAdd(subBase, wi), kb.LoadU32(pairAddr, wi))
				})
				kb.SubgroupBarrier()

				for k := 0; k < 4; k++ {
					kb.StoreLocal(vAcc[k], kb.CF0)
				}
				kb.ForU32(lane16, nChunks, kb.C16, func(c ir.Val) {
					b := kb.Shr(c, kb.C3)
					q8 := kb.BitAnd(c, kb.C7)
					bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c34))
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2))))
					var wVals [4]ir.Val
					for k := uint32(0); k < 4; k++ {
						wVals[k] = kb.S32ToF32(kb.BitFieldSExtract(qsW, kb.U32(k*8), kb.C8))
					}
					xIdx := kb.IAdd(kb.Shl(b, kb.C3), q8)
					for t := uint32(0); t < 4; t++ {
						doOne := func() {
							xv := kb.LoadVec4F32(xAddrs[t], xIdx)
							bs := kb.FMul(wVals[0], kb.Extract(xv, 0))
							bs = kb.FMA(wVals[1], kb.Extract(xv, 1), bs)
							bs = kb.FMA(wVals[2], kb.Extract(xv, 2), bs)
							bs = kb.FMA(wVals[3], kb.Extract(xv, 3), bs)
							addAcc(t, kb.FMul(d, bs))
						}
						if t == 0 {
							doOne()
						} else {
							kb.If(kb.UGt(count, kb.U32(t)), doOne)
						}
					}
				})

				row := kb.IAdd(rowPairBase, rHalf)
				for k := uint32(0); k < 4; k++ {
					emitOne := func() {
						av := kb.LoadLocal(vAcc[k])
						s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
						s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
						kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
							kb.StoreF32(outAddr, kb.IAdd(kb.IMul(hidSlot[k], rows), row), s)
						})
					}
					if k == 0 {
						emitOne()
					} else {
						kb.If(kb.UGt(count, kb.U32(k)), emitOne)
					}
				}
			})
		}
	})
	return kb.Build()
}

// BatchMultiExpertDownAccumV2Spec computes weighted Down+Accum across per-hit (T=1 & MTP) MoE experts.
// Supports Q2_0, IQ4_NL, Q5_0, Q8_0. Grid = (ceil(Rows/16), T, 1), localX = 128.
func BatchMultiExpertDownAccumV2Spec(downType gguf.TensorType) rdna4.KernelSpec {
	if downType == gguf.TypeQ2_0 {
		return BuildMoEMultiDownV2Q20RawSpec()
	}
	if downType == gguf.TypeIQ4_NL {
		return BuildMoEMultiDownV2IQ4NLRawSpec()
	}
	const localX = 128
	kb := NewKB(fmt.Sprintf("MoE_MultiDownAccumV2_%d", downType), localX, moeV2ArgTypes, moeV2ArgOffs)

	var waveWords uint32 = 184
	if downType == gguf.TypeQ5_0 {
		waveWords = 224
	} else if downType == gguf.TypeQ8_0 {
		waveWords = 344
	}
	smemW := kb.DeclareSharedU32(4 * waveWords)
	var smemLut ir.SharedArray
	if downType == gguf.TypeIQ4_NL {
		smemLut = kb.DeclareSharedF32(16)
	}

	vTot0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vTot1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vLast0 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))
	vLast1 := kb.DeclareLocal(ir.TVec4U32, kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0))

	wgX := kb.WGIdX()
	tokIdx := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	batchT := kb.ArgU32(6)
	rows := kb.ArgU32(7)
	cols := kb.ArgU32(8)

	if downType == gguf.TypeIQ4_NL {
		lutAddr := kb.ArgU64(4)
		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreShared(smemLut, lid, kb.LoadS8AsF32(lutAddr, lid))
		})
		kb.WorkgroupBarrier()
	}

	kb.If(kb.ULt(tokIdx, batchT), func() {
		rowWaveBase := kb.IAdd(kb.Shl(wgX, kb.C4), kb.Shl(subID, kb.C2))
		planAddr := kb.ArgU64(0)
		rangesAddr := kb.ArgU64(1)
		hidBaseAddr := kb.ArgU64(2)
		outAddr := kb.ArgU64(3)

		subBase := kb.IMul(subID, kb.U32(waveWords))
		rBase := kb.Shl(tokIdx, kb.C2)
		startHit := kb.LoadU32(rangesAddr, rBase)
		endHit := kb.LoadU32(rangesAddr, kb.IAdd(rBase, kb.C1))
		shScale := kb.LoadF32(rangesAddr, kb.IAdd(rBase, kb.C2))

		smemU16 := func(byteOff ir.Val) ir.Val {
			w := kb.LoadShared(smemW, kb.IAdd(subBase, kb.Shr(byteOff, kb.C2)))
			bitOff := kb.Shl(kb.BitAnd(byteOff, kb.C2), kb.C3)
			return kb.BitFieldUExtract(w, bitOff, kb.C16)
		}
		smemU32Unaligned2 := func(byteOff ir.Val) ir.Val {
			wIdx := kb.IAdd(subBase, kb.Shr(byteOff, kb.C2))
			w0 := kb.LoadShared(smemW, wIdx)
			w1 := kb.LoadShared(smemW, kb.IAdd(wIdx, kb.C1))
			isHalf := kb.INe(kb.BitAnd(byteOff, kb.C2), kb.C0)
			return kb.Select(isHalf, kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16)), w0)
		}
		addTot := func(lv ir.LocalVar, delta ir.Val) {
			kb.StoreLocal(lv, kb.FAdd(kb.LoadLocal(lv), delta))
		}

		switch downType {
		case gguf.TypeQ2_0:
			c18 := kb.U32(18)
			nb := kb.Shr(cols, kb.C6)
			rowBytesU32 := kb.IMul(nb, c18)
			quadWords := rowBytesU32
			nChunks := kb.Shl(nb, kb.C2)

			rQuad := kb.Shr(lane, kb.C3)
			lane8 := kb.BitAnd(lane, kb.C7)
			isQuadLeader := kb.IEq(lane8, kb.C0)
			rQuadByteOff := kb.IMul(rQuad, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))

			kb.ForU32(startHit, endHit, kb.C1, func(h ir.Val) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U64(4)))
				wBase := kb.IAddU64(dAddr, rowOff64)

				for wi := uint32(0); wi < 5; wi++ {
					idx := kb.IAdd(lane, kb.U32(wi*32))
					kb.StoreShared(smemW, kb.IAdd(subBase, idx), kb.LoadU32(wBase, idx))
				}
				idxTail := kb.IAdd(lane, kb.U32(160))
				kb.If(kb.ULt(idxTail, quadWords), func() {
					kb.StoreShared(smemW, kb.IAdd(subBase, idxTail), kb.LoadU32(wBase, idxTail))
				})
				kb.SubgroupBarrier()

				dot := kb.ForU32Accum(lane8, nChunks, kb.C8, kb.CF0, func(c, acc ir.Val) ir.Val {
					b := kb.Shr(c, kb.C2)
					q4 := kb.BitAnd(c, kb.C3)
					bOff := kb.IAdd(rQuadByteOff, kb.IMul(b, c18))
					d := kb.UnpackFP16Low(smemU16(bOff))
					qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
					xBaseV4 := kb.IAdd(kb.Shl(b, kb.C4), kb.Shl(q4, kb.C2))
					bs := kb.CF0
					for k := uint32(0); k < 4; k++ {
						qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
						xv := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.U32(k)))
						q0 := kb.FSub(kb.U32ToF32(kb.BitAnd(qb, kb.C3)), kb.CF1)
						q1 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C2), kb.C3)), kb.CF1)
						q2 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C4), kb.C3)), kb.CF1)
						q3 := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(qb, kb.C6), kb.C3)), kb.CF1)
						bs = kb.FMA(q0, kb.Extract(xv, 0), bs)
						bs = kb.FMA(q1, kb.Extract(xv, 1), bs)
						bs = kb.FMA(q2, kb.Extract(xv, 2), bs)
						bs = kb.FMA(q3, kb.Extract(xv, 3), bs)
					}
					return kb.FMA(d, bs, acc)
				})
				addTot(vTot0, kb.FMul(wF32, dot))
			})

			av := kb.LoadLocal(vTot0)
			s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
			s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
			s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
			row := kb.IAdd(rowWaveBase, rQuad)
			kb.If(kb.LogAnd(isQuadLeader, kb.ULt(row, rows)), func() {
				outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
				prev := kb.LoadF32(outAddr, outIdx)
				kb.StoreF32(outAddr, outIdx, kb.FMA(shScale, prev, s))
			})

		case gguf.TypeIQ4_NL:
			c15 := kb.U32(15)
			c18 := kb.U32(18)
			c0F := kb.U32(0x0F)
			nb := kb.Shr(cols, kb.C5)
			rowBytesU32 := kb.IMul(nb, c18)
			pairWords := kb.Shr(rowBytesU32, kb.C1)
			nChunks := kb.Shl(nb, kb.C2)

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))
			pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))
			pairV4 := kb.Shr(pairWords, kb.C2)
			remV4 := kb.ISub(pairV4, kb.C32)

			kb.ForU32(startHit, endHit, kb.C1, func(h ir.Val) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U64(4)))

				pair0Addr := kb.IAddU64(dAddr, rowOff64)
				pair1Addr := kb.IAddU64(pair0Addr, pair2Off64)

				p0V4 := kb.LoadVec4U32NT(pair0Addr, lane)
				kb.If(kb.ULt(lane, remV4), func() {
					kb.StoreLocal(vLast0, kb.LoadVec4U32NT(pair0Addr, kb.IAdd(lane, kb.C32)))
				})
				storeV4 := func(v0 ir.Val, vL ir.LocalVar) {
					b0 := kb.IAdd(subBase, kb.Shl(lane, kb.C2))
					kb.StoreShared(smemW, b0, kb.Extract(v0, 0))
					kb.StoreShared(smemW, kb.IAdd(b0, kb.C1), kb.Extract(v0, 1))
					kb.StoreShared(smemW, kb.IAdd(b0, kb.C2), kb.Extract(v0, 2))
					kb.StoreShared(smemW, kb.IAdd(b0, kb.C3), kb.Extract(v0, 3))
					kb.If(kb.ULt(lane, remV4), func() {
						vl := kb.LoadLocal(vL)
						b1 := kb.IAdd(subBase, kb.Shl(kb.IAdd(lane, kb.C32), kb.C2))
						kb.StoreShared(smemW, b1, kb.Extract(vl, 0))
						kb.StoreShared(smemW, kb.IAdd(b1, kb.C1), kb.Extract(vl, 1))
						kb.StoreShared(smemW, kb.IAdd(b1, kb.C2), kb.Extract(vl, 2))
						kb.StoreShared(smemW, kb.IAdd(b1, kb.C3), kb.Extract(vl, 3))
					})
					kb.SubgroupBarrier()
				}
				storeV4(p0V4, vLast0)

				p1V4 := kb.LoadVec4U32NT(pair1Addr, lane)
				kb.If(kb.ULt(lane, remV4), func() {
					kb.StoreLocal(vLast1, kb.LoadVec4U32NT(pair1Addr, kb.IAdd(lane, kb.C32)))
				})

				evalHalf := func() ir.Val {
					return kb.ForU32Accum(lane16, nChunks, kb.C16, kb.CF0, func(c, acc ir.Val) ir.Val {
						b := kb.Shr(c, kb.C2)
						q4 := kb.BitAnd(c, kb.C3)
						bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c18))
						d := kb.UnpackFP16Low(smemU16(bOff))
						qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q4, kb.C2))))
						xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
						xvLo := kb.LoadVec4F32(xAddr, xBaseV4)
						xvHi := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.C4))
						bs := kb.CF0
						for k := uint32(0); k < 4; k++ {
							qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
							v0 := kb.LoadShared(smemLut, kb.BitAnd(qb, c0F))
							v1 := kb.LoadShared(smemLut, kb.Shr(qb, kb.C4))
							bs = kb.FMA(v0, kb.Extract(xvLo, k), bs)
							bs = kb.FMA(v1, kb.Extract(xvHi, k), bs)
						}
						return kb.FMA(d, bs, acc)
					})
				}

				addTot(vTot0, kb.FMul(wF32, evalHalf()))
				storeV4(p1V4, vLast1)
				addTot(vTot1, kb.FMul(wF32, evalHalf()))
			})

			for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
				lv := vTot0
				if pairIdx == 1 {
					lv = vTot1
				}
				av := kb.LoadLocal(lv)
				s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.U32(pairIdx*2), rHalf))
				kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
					outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
					prev := kb.LoadF32(outAddr, outIdx)
					kb.StoreF32(outAddr, outIdx, kb.FMA(shScale, prev, s))
				})
			}

		case gguf.TypeQ5_0:
			c15 := kb.U32(15)
			c22 := kb.U32(22)
			c0F := kb.U32(0x0F)
			cf16 := kb.F32(16.0)
			nb := kb.Shr(cols, kb.C5)
			rowBytesU32 := kb.IMul(nb, c22)
			pairWords := kb.Shr(rowBytesU32, kb.C1)
			nChunks := kb.Shl(nb, kb.C2)

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))
			pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))

			kb.ForU32(startHit, endHit, kb.C1, func(h ir.Val) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U64(4)))

				for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
					pAddr := kb.IAddU64(dAddr, rowOff64)
					lv := vTot0
					if pairIdx == 1 {
						pAddr = kb.IAddU64(pAddr, pair2Off64)
						lv = vTot1
					}
					kb.ForU32(lane, pairWords, kb.C32, func(wi ir.Val) {
						kb.StoreShared(smemW, kb.IAdd(subBase, wi), kb.LoadU32(pAddr, wi))
					})
					kb.SubgroupBarrier()

					res := kb.ForU32Accum(lane16, nChunks, kb.C16, kb.CF0, func(c, acc ir.Val) ir.Val {
						b := kb.Shr(c, kb.C2)
						q4 := kb.BitAnd(c, kb.C3)
						bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c22))
						d := kb.UnpackFP16Low(smemU16(bOff))
						qh := smemU32Unaligned2(kb.IAdd(bOff, kb.C2))
						qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C6, kb.Shl(q4, kb.C2))))
						jBase := kb.Shl(q4, kb.C2)
						xBaseV4 := kb.IAdd(kb.Shl(b, kb.C3), q4)
						xvLo := kb.LoadVec4F32(xAddr, xBaseV4)
						xvHi := kb.LoadVec4F32(xAddr, kb.IAdd(xBaseV4, kb.C4))
						bs := kb.CF0
						for k := uint32(0); k < 4; k++ {
							qb := kb.BitFieldUExtract(qsW, kb.U32(k*8), kb.C8)
							jk := kb.IAdd(jBase, kb.U32(k))
							xh0 := kb.Shl(kb.BitAnd(kb.Shr(qh, jk), kb.C1), kb.C4)
							xh1 := kb.Shl(kb.BitAnd(kb.Shr(qh, kb.IAdd(jk, kb.C16)), kb.C1), kb.C4)
							w0 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(qb, c0F), xh0)), cf16)
							w1 := kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(qb, kb.C4), xh1)), cf16)
							bs = kb.FMA(w0, kb.Extract(xvLo, k), bs)
							bs = kb.FMA(w1, kb.Extract(xvHi, k), bs)
						}
						return kb.FMA(d, bs, acc)
					})
					addTot(lv, kb.FMul(wF32, res))
				}
			})

			for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
				lv := vTot0
				if pairIdx == 1 {
					lv = vTot1
				}
				av := kb.LoadLocal(lv)
				s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.U32(pairIdx*2), rHalf))
				kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
					outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
					prev := kb.LoadF32(outAddr, outIdx)
					kb.StoreF32(outAddr, outIdx, kb.FMA(shScale, prev, s))
				})
			}

		case gguf.TypeQ8_0:
			c15 := kb.U32(15)
			c34 := kb.U32(34)
			nb := kb.Shr(cols, kb.C5)
			rowBytesU32 := kb.IMul(nb, c34)
			pairWords := kb.Shr(rowBytesU32, kb.C1)
			nChunks := kb.Shl(nb, kb.C3)

			rHalf := kb.Shr(lane, kb.C4)
			lane16 := kb.BitAnd(lane, c15)
			isHalfLeader := kb.IEq(lane16, kb.C0)
			rHalfByteOff := kb.IMul(rHalf, rowBytesU32)
			rowOff64 := kb.IMulU64(kb.U32ToU64(rowWaveBase), kb.U32ToU64(rowBytesU32))
			pair2Off64 := kb.U32ToU64(kb.Shl(rowBytesU32, kb.C1))

			kb.ForU32(startHit, endHit, kb.C1, func(h ir.Val) {
				pBase64 := kb.Shl(h, kb.C2)
				dAddr := kb.LoadU64(planAddr, kb.IAdd(pBase64, kb.C2))
				wF32 := kb.LoadF32(planAddr, kb.IAdd(kb.Shl(h, kb.C3), kb.C6))
				xAddr := kb.IAddU64(hidBaseAddr, kb.IMulU64(kb.U32ToU64(kb.IMul(h, cols)), kb.U64(4)))

				pair0Addr := kb.IAddU64(dAddr, rowOff64)
				pair1Addr := kb.IAddU64(pair0Addr, pair2Off64)

				for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
					pAddr := pair0Addr
					lv := vTot0
					if pairIdx == 1 {
						pAddr = pair1Addr
						lv = vTot1
					}
					kb.ForU32(lane, pairWords, kb.C32, func(idx ir.Val) {
						kb.StoreShared(smemW, kb.IAdd(subBase, idx), kb.LoadU32(pAddr, idx))
					})
					kb.SubgroupBarrier()

					res := kb.ForU32Accum(lane16, nChunks, kb.C16, kb.CF0, func(c, acc ir.Val) ir.Val {
						b := kb.Shr(c, kb.C3)
						q8 := kb.BitAnd(c, kb.C7)
						bOff := kb.IAdd(rHalfByteOff, kb.IMul(b, c34))
						d := kb.UnpackFP16Low(smemU16(bOff))
						qsW := smemU32Unaligned2(kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(q8, kb.C2))))
						xv := kb.LoadVec4F32(xAddr, kb.IAdd(kb.Shl(b, kb.C3), q8))
						bs := kb.CF0
						for k := uint32(0); k < 4; k++ {
							w := kb.S32ToF32(kb.BitFieldSExtract(qsW, kb.U32(k*8), kb.C8))
							bs = kb.FMA(w, kb.Extract(xv, k), bs)
						}
						return kb.FMA(d, bs, acc)
					})
					addTot(lv, kb.FMul(wF32, res))
				}
			})

			for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
				lv := vTot0
				if pairIdx == 1 {
					lv = vTot1
				}
				av := kb.LoadLocal(lv)
				s := kb.FAdd(av, kb.SubgroupShuffleXor(av, kb.C1))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C2))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C4))
				s = kb.FAdd(s, kb.SubgroupShuffleXor(s, kb.C8))
				row := kb.IAdd(rowWaveBase, kb.IAdd(kb.U32(pairIdx*2), rHalf))
				kb.If(kb.LogAnd(isHalfLeader, kb.ULt(row, rows)), func() {
					outIdx := kb.IAdd(kb.IMul(tokIdx, rows), row)
					prev := kb.LoadF32(outAddr, outIdx)
					kb.StoreF32(outAddr, outIdx, kb.FMA(shScale, prev, s))
				})
			}
		}
	})
	return kb.Build()
}
