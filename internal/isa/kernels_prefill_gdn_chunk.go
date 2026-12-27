package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// GDNChunkPushConst is the kernarg block for Chunkwise Parallel WY GDN kernels (104 bytes -> 112 aligned).
type GDNChunkPushConst struct {
	QKVAddr       uint64 // [T, 10240] f32/fp16
	AlphaAddr     uint64 // [T, 48] f32 (Prep overwrites in-place with chunk cumsum G[t, h])
	BetaAddr      uint64 // [T, 48] f32 (OutNormS8 reuses as OutSc [T, 24] f32)
	DtBiasAddr    uint64 // [48] f32
	SSMAAddr      uint64 // [48] f32
	WAddr         uint64 // [48, NChunks, 64, 128] fp16 (OutNormF16/S8 reuses as Out)
	UAddr         uint64 // [48, NChunks, 64, 128] fp16
	StateAddr     uint64 // [48, 128, 128] f32
	StateHistAddr uint64 // [48, NChunks, 128, 128] fp16
	ZOutAddr      uint64 // [T, 48, 128] f32
	NormWAddr     uint64 // [128] f32
	T             uint32
	NChunks       uint32
	Pad0          uint32
	Pad1          uint32
}

// GDNChunkPrepSpec executes Stage 1 of Chunkwise Parallel WY GDN (C=64) for F32 QKV.
// Grid = (48, NChunks, 1), localX = 256.
func GDNChunkPrepSpec() rdna4.KernelSpec {
	return gdnChunkPrepSpec("GDNChunkPrep", false)
}

// GDNChunkPrepF16Spec executes Stage 1 of Chunkwise Parallel WY GDN (C=64) for FP16 QKV.
// Grid = (48, NChunks, 1), localX = 256.
func GDNChunkPrepF16Spec() rdna4.KernelSpec {
	return gdnChunkPrepSpec("GDNChunkPrepF16", true)
}

func gdnChunkPrepSpec(name string, qkvIsF16 bool) rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 100}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c16 := kb.C16
	c34 := kb.U32(34)
	c48 := kb.U32(48)
	c64 := kb.U32(64)
	c66 := kb.U32(66)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c1024 := kb.U32(1024)
	c1280 := kb.U32(1280)
	c2560 := kb.U32(2560)
	cV4Zero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	smemKV := kb.DeclareSharedU32(64 * 66)
	smemT := kb.DeclareSharedU32(64 * 34)
	smemC := kb.DeclareSharedF32(4 * 256)
	smemG := kb.DeclareSharedF32(64)
	smemBet := kb.DeclareSharedF32(64)

	sumVar := kb.DeclareLocal(ir.TF32, kb.CF0)

	h := kb.WGIdX()
	c := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	waveR := kb.Shr(subID, kb.C1)
	waveC := kb.BitAnd(subID, kb.C1)

	qkvAddr := kb.ArgU64(0)
	alphaAddr := kb.ArgU64(1)
	betaAddr := kb.ArgU64(2)
	dtBiasAddr := kb.ArgU64(3)
	ssmAAddr := kb.ArgU64(4)
	wAddr := kb.ArgU64(5)
	uAddr := kb.ArgU64(6)
	T := kb.ArgU32(11)

	t0 := kb.Shl(c, kb.C6)
	gIdx := kb.BitAnd(h, c15)
	cf20 := kb.F32(20.0)
	cfNeg1000 := kb.F32(-1000.0)
	cfNeg1 := kb.F32(-1.0)

	// 1. Compute g[0..63] & beta[0..63] + parallel 2-wave cumsum G[0..63]
	dtBias := kb.LoadF32(dtBiasAddr, h)
	ssmA := kb.LoadF32(ssmAAddr, h)
	kb.If(kb.ULt(lid, c64), func() {
		ti := kb.IAdd(t0, lid)
		ok := kb.ULt(ti, T)
		tiSafe := kb.Select(ok, ti, kb.C0)
		abIdx := kb.IAdd(kb.IMul(tiSafe, c48), h)
		aRaw := kb.FAdd(kb.LoadF32(alphaAddr, abIdx), dtBias)
		sp := kb.Select(kb.FGt(aRaw, cf20), aRaw, kb.Log(kb.FAdd(kb.CF1, kb.Exp(aRaw))))
		gv := kb.Select(ok, kb.FMul(ssmA, sp), kb.CF0)
		bv := kb.Select(ok, kb.Sigmoid(kb.LoadF32(betaAddr, abIdx)), kb.CF0)
		kb.StoreShared(smemBet, lid, bv)
		kb.StoreShared(smemG, lid, kb.SubgroupInclusiveAddF32(gv))
	})
	kb.WorkgroupBarrier()
	kb.If(kb.ULt(lid, c64), func() {
		gVal := kb.LoadShared(smemG, lid)
		w0Tot := kb.LoadShared(smemG, kb.U32(31))
		gFinal := kb.Select(kb.UGe(lid, kb.C32), kb.FAdd(gVal, w0Tot), gVal)
		kb.StoreShared(smemG, lid, gFinal)
		ti := kb.IAdd(t0, lid)
		kb.If(kb.ULt(ti, T), func() {
			kb.StoreF32(alphaAddr, kb.IAdd(kb.IMul(ti, c48), h), gFinal)
		})
	})

	// 2. Load K into packed smemKV[64 x 66 u32]
	row8 := kb.Shr(lid, kb.C5)
	colU32 := kb.Shl(lane, kb.C1)
	row16 := kb.Shr(lid, kb.C4)
	colV8 := kb.BitAnd(lid, c15)
	colU32_8 := kb.Shl(colV8, kb.C2)
	if qkvIsF16 {
		kHeadF16Off := kb.IAdd(c256, kb.Shl(gIdx, kb.C4))
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(row16, kb.U32(rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			kv := kb.Select(ok, kb.LoadVec4U32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(kHeadF16Off, colV8))), cV4Zero)
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32_8)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemKV, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(kv, wi))
			}
		}
	} else {
		kHeadV4Off := kb.IAdd(c512, kb.Shl(gIdx, kb.C5))
		for rStep := uint32(0); rStep < 64; rStep += 8 {
			ri := kb.IAdd(row8, kb.U32(rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			kv := kb.LoadVec4F32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(kHeadV4Off, lane)))
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32)
			p0 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 0)), kb.ClampF16(kb.Extract(kv, 1))), kb.C0)
			p1 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 2)), kb.ClampF16(kb.Extract(kv, 3))), kb.C0)
			kb.StoreShared(smemKV, smBase, p0)
			kb.StoreShared(smemKV, kb.IAdd(smBase, kb.C1), p1)
		}
	}
	kb.WorkgroupBarrier()

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)

	storeMatCToT := func(mat ir.Val, dstR, dstC uint32, neg bool) {
		colPair := kb.IAdd(kb.U32(dstC*8), kb.Shr(rnLane, kb.C1))
		rBase := kb.IAdd(kb.U32(dstR*16), rmBase)
		for e := uint32(0); e < 8; e++ {
			v := kb.WMMAExtract(mat, e)
			if neg {
				v = kb.FMul(v, cfNeg1)
			}
			v = kb.ClampF16(v)
			v1 := kb.SubgroupShuffleXor(v, kb.C1)
			pk := kb.PackHalf2x16(v, v1)
			kb.If(isEvenCol, func() {
				rr := kb.IAdd(rBase, kb.U32(e))
				kb.StoreShared(smemT, kb.IAdd(kb.IMul(rr, c34), colPair), pk)
			})
		}
	}

	// 3. Lower-triangular A = tril(K@K^T) * beta * exp(G_i - G_j)
	brOff := kb.Shl(waveR, kb.C4)
	brKVBase := kb.IMul(brOff, c66)
	kb.ForU32(waveC, kb.IAdd(waveR, kb.C1), kb.C2, func(bc ir.Val) {
		bcOff := kb.Shl(bc, kb.C4)
		bcKVBase := kb.IMul(bcOff, c66)
		acc := kb.WMMAZero(ir.TMatC_F32)
		for ks := uint32(0); ks < 8; ks++ {
			ksOff := kb.U32(ks * 8)
			mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemKV, kb.IAdd(brKVBase, ksOff), c66, ir.WMMARowMajor)
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemKV, kb.IAdd(bcKVBase, ksOff), c66, ir.WMMAColMajor)
			acc = kb.WMMAMulAdd(mA, mB, acc)
		}
		j := kb.IAdd(bcOff, rnLane)
		gj := kb.LoadShared(smemG, j)
		jPair := kb.Shr(j, kb.C1)
		for e := uint32(0); e < 8; e++ {
			i := kb.IAdd(brOff, kb.IAdd(rmBase, kb.U32(e)))
			dot := kb.WMMAExtract(acc, e)
			gi := kb.LoadShared(smemG, i)
			bi := kb.LoadShared(smemBet, i)
			keep := kb.UGt(i, j)
			diff := kb.Select(keep, kb.FSub(gi, gj), cfNeg1000)
			val := kb.Select(keep, kb.ClampF16(kb.FMul(kb.FMul(bi, kb.Exp(diff)), dot)), kb.CF0)
			val1 := kb.SubgroupShuffleXor(val, kb.C1)
			pk := kb.PackHalf2x16(val, val1)
			kb.If(isEvenCol, func() {
				kb.StoreShared(smemT, kb.IAdd(kb.IMul(i, c34), jPair), pk)
			})
		}
	})
	zColPair := lane
	for rStep := uint32(0); rStep < 64; rStep += 8 {
		ri := kb.IAdd(row8, kb.U32(rStep))
		kb.If(kb.UGt(kb.Shr(zColPair, kb.C3), kb.Shr(ri, kb.C4)), func() {
			kb.StoreShared(smemT, kb.IAdd(kb.IMul(ri, c34), zColPair), kb.C0)
		})
	}
	kb.WorkgroupBarrier()

	// 4. Invert the 4 diagonal 16x16 blocks T_bb = (I + A_bb)^{-1} on waves 0..3
	subCBase := kb.IMul(kb.BitAnd(subID, kb.C3), c256)
	kb.If(kb.ULt(subID, kb.C4), func() {
		bOff := kb.Shl(subID, kb.C4)
		for e := uint32(0); e < 8; e++ {
			flat := kb.IAdd(lane, kb.U32(e*32))
			rr := kb.Shr(flat, kb.C4)
			cc := kb.BitAnd(flat, c15)
			kb.StoreShared(smemC, kb.IAdd(subCBase, flat), kb.Select(kb.IEq(rr, cc), kb.CF1, kb.CF0))
		}
		kb.If(kb.ULt(lane, c16), func() {
			j := lane
			kb.ForU32(kb.C1, c16, kb.C1, func(ci ir.Val) {
				kb.If(kb.ULt(j, ci), func() {
					kb.StoreLocal(sumVar, kb.CF0)
					iGlob := kb.IAdd(bOff, ci)
					aRowBase := kb.IMul(iGlob, c34)
					kb.ForU32(j, ci, kb.C1, func(m ir.Val) {
						mGlob := kb.IAdd(bOff, m)
						pkA := kb.LoadShared(smemT, kb.IAdd(aRowBase, kb.Shr(mGlob, kb.C1)))
						aVal := kb.Select(kb.INe(kb.BitAnd(mGlob, kb.C1), kb.C0), kb.UnpackFP16High(pkA), kb.UnpackFP16Low(pkA))
						tVal := kb.LoadShared(smemC, kb.IAdd(subCBase, kb.IAdd(kb.Shl(m, kb.C4), j)))
						kb.StoreLocal(sumVar, kb.FMA(aVal, tVal, kb.LoadLocal(sumVar)))
					})
					kb.StoreShared(smemC, kb.IAdd(subCBase, kb.IAdd(kb.Shl(ci, kb.C4), j)), kb.FMul(kb.LoadLocal(sumVar), cfNeg1))
				})
			})
		})
		bColPair := kb.Shr(bOff, kb.C1)
		for e := uint32(0); e < 4; e++ {
			flatPair := kb.IAdd(lane, kb.U32(e*32))
			rr := kb.Shr(flatPair, kb.C3)
			cp := kb.BitAnd(flatPair, kb.C7)
			cIdx := kb.IAdd(subCBase, kb.Shl(flatPair, kb.C1))
			v0 := kb.ClampF16(kb.LoadShared(smemC, cIdx))
			v1 := kb.ClampF16(kb.LoadShared(smemC, kb.IAdd(cIdx, kb.C1)))
			kb.StoreShared(smemT, kb.IAdd(kb.IMul(kb.IAdd(bOff, rr), c34), kb.IAdd(bColPair, cp)), kb.PackHalf2x16(v0, v1))
		}
	})
	kb.WorkgroupBarrier()

	loadTA := func(br, bc uint32) ir.Val {
		return kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemT, kb.U32(br*16*34+bc*8), c34, ir.WMMARowMajor)
	}
	loadTB := func(br, bc uint32) ir.Val {
		return kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemT, kb.U32(br*16*34+bc*8), c34, ir.WMMARowMajor)
	}

	// 5a: 32x32 off-diagonal blocks
	kb.If(kb.IEq(subID, kb.C0), func() {
		r := kb.WMMAMulAdd(loadTA(1, 0), loadTB(0, 0), kb.WMMAZero(ir.TMatC_F32))
		storeMatCToT(r, 1, 0, false)
		kb.SubgroupBarrier()
		res := kb.WMMAMulAdd(loadTA(1, 1), loadTB(1, 0), kb.WMMAZero(ir.TMatC_F32))
		storeMatCToT(res, 1, 0, true)
	})
	kb.If(kb.IEq(subID, kb.C1), func() {
		r := kb.WMMAMulAdd(loadTA(3, 2), loadTB(2, 2), kb.WMMAZero(ir.TMatC_F32))
		storeMatCToT(r, 3, 2, false)
		kb.SubgroupBarrier()
		res := kb.WMMAMulAdd(loadTA(3, 3), loadTB(3, 2), kb.WMMAZero(ir.TMatC_F32))
		storeMatCToT(res, 3, 2, true)
	})
	kb.WorkgroupBarrier()

	// 5b1: B_BL = A_BL @ T_TL
	kb.If(kb.IEq(subID, kb.C0), func() {
		r0 := kb.WMMAMulAdd(loadTA(2, 0), loadTB(0, 0), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(loadTA(2, 1), loadTB(1, 0), r0)
		kb.WMMAStoreShared(smemC, subCBase, c16, r1, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(subID, kb.C1), func() {
		r0 := kb.WMMAMulAdd(loadTA(2, 1), loadTB(1, 1), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(smemC, subCBase, c16, r0, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(subID, kb.C2), func() {
		r0 := kb.WMMAMulAdd(loadTA(3, 0), loadTB(0, 0), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(loadTA(3, 1), loadTB(1, 0), r0)
		kb.WMMAStoreShared(smemC, subCBase, c16, r1, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(subID, kb.C3), func() {
		r0 := kb.WMMAMulAdd(loadTA(3, 1), loadTB(1, 1), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(smemC, subCBase, c16, r0, ir.WMMARowMajor)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.ULt(subID, kb.C4), func() {
		blR := kb.IAdd(kb.C2, kb.Shr(subID, kb.C1))
		blC := kb.BitAnd(subID, kb.C1)
		blROff := kb.Shl(blR, kb.C4)
		blCPair := kb.Shl(blC, kb.C3)
		for e := uint32(0); e < 4; e++ {
			flatPair := kb.IAdd(lane, kb.U32(e*32))
			rr := kb.IAdd(blROff, kb.Shr(flatPair, kb.C3))
			cp := kb.IAdd(blCPair, kb.BitAnd(flatPair, kb.C7))
			cIdx := kb.IAdd(subCBase, kb.Shl(flatPair, kb.C1))
			v0 := kb.ClampF16(kb.LoadShared(smemC, cIdx))
			v1 := kb.ClampF16(kb.LoadShared(smemC, kb.IAdd(cIdx, kb.C1)))
			kb.StoreShared(smemT, kb.IAdd(kb.IMul(rr, c34), cp), kb.PackHalf2x16(v0, v1))
		}
	})
	kb.WorkgroupBarrier()

	// 5b2: T_BL = -T_BR @ B_BL
	kb.If(kb.IEq(subID, kb.C0), func() {
		r0 := kb.WMMAMulAdd(loadTA(2, 2), loadTB(2, 0), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(smemC, subCBase, c16, r0, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(subID, kb.C1), func() {
		r0 := kb.WMMAMulAdd(loadTA(2, 2), loadTB(2, 1), kb.WMMAZero(ir.TMatC_F32))
		kb.WMMAStoreShared(smemC, subCBase, c16, r0, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(subID, kb.C2), func() {
		r0 := kb.WMMAMulAdd(loadTA(3, 2), loadTB(2, 0), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(loadTA(3, 3), loadTB(3, 0), r0)
		kb.WMMAStoreShared(smemC, subCBase, c16, r1, ir.WMMARowMajor)
	})
	kb.If(kb.IEq(subID, kb.C3), func() {
		r0 := kb.WMMAMulAdd(loadTA(3, 2), loadTB(2, 1), kb.WMMAZero(ir.TMatC_F32))
		r1 := kb.WMMAMulAdd(loadTA(3, 3), loadTB(3, 1), r0)
		kb.WMMAStoreShared(smemC, subCBase, c16, r1, ir.WMMARowMajor)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.ULt(subID, kb.C4), func() {
		blR := kb.IAdd(kb.C2, kb.Shr(subID, kb.C1))
		blC := kb.BitAnd(subID, kb.C1)
		blROff := kb.Shl(blR, kb.C4)
		blCPair := kb.Shl(blC, kb.C3)
		for e := uint32(0); e < 4; e++ {
			flatPair := kb.IAdd(lane, kb.U32(e*32))
			rr := kb.IAdd(blROff, kb.Shr(flatPair, kb.C3))
			cp := kb.IAdd(blCPair, kb.BitAnd(flatPair, kb.C7))
			cIdx := kb.IAdd(subCBase, kb.Shl(flatPair, kb.C1))
			v0 := kb.ClampF16(kb.FMul(kb.LoadShared(smemC, cIdx), cfNeg1))
			v1 := kb.ClampF16(kb.FMul(kb.LoadShared(smemC, kb.IAdd(cIdx, kb.C1)), cfNeg1))
			kb.StoreShared(smemT, kb.IAdd(kb.IMul(rr, c34), cp), kb.PackHalf2x16(v0, v1))
		}
	})

	// Scale K in packed smemKV by beta[i]*exp(G[i])
	for rStep := uint32(0); rStep < 64; rStep += 8 {
		ri := kb.IAdd(row8, kb.U32(rStep))
		sc := kb.FMul(kb.LoadShared(smemBet, ri), kb.Exp(kb.LoadShared(smemG, ri)))
		smBase := kb.IAdd(kb.IMul(ri, c66), colU32)
		for wi := uint32(0); wi < 2; wi++ {
			idx := kb.IAdd(smBase, kb.U32(wi))
			pk := kb.LoadShared(smemKV, idx)
			k0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), sc))
			k1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), sc))
			kb.StoreShared(smemKV, idx, kb.PackHalf2x16(k0, k1))
		}
	}
	kb.WorkgroupBarrier()

	// 6. W = T @ (beta*exp(G)*K)
	chunkU32Base := kb.Shl(kb.IAdd(kb.IMul(c, c48), h), kb.U32(12))
	nbStart := kb.Shl(waveC, kb.C2)
	colPair16 := kb.Shr(rnLane, kb.C1)
	emitTMatMulStoreDirect := func(dstAddr ir.Val) {
		tRowOff := kb.IMul(brOff, c34)
		var mA [4]ir.Val
		for kbBlk := uint32(0); kbBlk < 4; kbBlk++ {
			mA[kbBlk] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemT, kb.IAdd(tRowOff, kb.U32(kbBlk*8)), c34, ir.WMMARowMajor)
		}
		for nLoc := uint32(0); nLoc < 4; nLoc++ {
			nb := kb.IAdd(nbStart, kb.U32(nLoc))
			nb8 := kb.Shl(nb, kb.C3)
			acc := kb.WMMAZero(ir.TMatC_F32)
			for kbBlk := uint32(0); kbBlk < 4; kbBlk++ {
				mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemKV, kb.IAdd(kb.U32(kbBlk*16*66), nb8), c66, ir.WMMARowMajor)
				acc = kb.WMMAMulAdd(mA[kbBlk], mB, acc)
			}
			dstCol := kb.IAdd(nb8, colPair16)
			for e := uint32(0); e < 8; e++ {
				v0 := kb.ClampF16(kb.WMMAExtract(acc, e))
				v1 := kb.SubgroupShuffleXor(v0, kb.C1)
				pk := kb.PackHalf2x16(v0, v1)
				kb.If(isEvenCol, func() {
					rr := kb.IAdd(brOff, kb.IAdd(rmBase, kb.U32(e)))
					kb.StoreU32NT(dstAddr, kb.IAdd(chunkU32Base, kb.IAdd(kb.Shl(rr, kb.C6), dstCol)), pk)
				})
			}
		}
	}
	emitTMatMulStoreDirect(wAddr)
	kb.WorkgroupBarrier()

	// 7. U_tilde = T @ (beta*V)
	if qkvIsF16 {
		vHeadF16Off := kb.IAdd(c512, kb.Shl(h, kb.C4))
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(row16, kb.U32(rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			vv := kb.LoadVec4U32NT(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(vHeadF16Off, colV8)))
			bi := kb.Select(ok, kb.LoadShared(smemBet, ri), kb.CF0)
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32_8)
			for wi := uint32(0); wi < 4; wi++ {
				pk := kb.Extract(vv, wi)
				e0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), bi))
				e1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), bi))
				kb.StoreShared(smemKV, kb.IAdd(smBase, kb.U32(wi)), kb.PackHalf2x16(e0, e1))
			}
		}
	} else {
		vHeadV4Off := kb.IAdd(c1024, kb.Shl(h, kb.C5))
		for rStep := uint32(0); rStep < 64; rStep += 8 {
			ri := kb.IAdd(row8, kb.U32(rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			vv := kb.LoadVec4F32NT(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(vHeadV4Off, lane)))
			bi := kb.Select(ok, kb.LoadShared(smemBet, ri), kb.CF0)
			smBase := kb.IAdd(kb.IMul(ri, c66), colU32)
			p0 := kb.PackHalf2x16(kb.ClampF16(kb.FMul(kb.Extract(vv, 0), bi)), kb.ClampF16(kb.FMul(kb.Extract(vv, 1), bi)))
			p1 := kb.PackHalf2x16(kb.ClampF16(kb.FMul(kb.Extract(vv, 2), bi)), kb.ClampF16(kb.FMul(kb.Extract(vv, 3), bi)))
			kb.StoreShared(smemKV, smBase, p0)
			kb.StoreShared(smemKV, kb.IAdd(smBase, kb.C1), p1)
		}
	}
	kb.WorkgroupBarrier()
	emitTMatMulStoreDirect(uAddr)

	return kb.Build()
}
