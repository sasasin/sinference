package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// FusedHCUpMixQuant256PushConst is the kernarg block for FusedHCUpMixQuant256* kernels (56 bytes -> 64 aligned).
type FusedHCUpMixQuant256PushConst struct {
	LoAddr     uint64 // [T, 320] fp16
	WUpAddr    uint64 // [10240, 320] fp16 (row-major: 4 streams x 2560 dims x 320)
	XNF16Addr  uint64 // [T, 10240] fp16
	XOutAddr   uint64 // [T, 2560] f32 (or fp16 when using FusedHCUpMixQuant256F16XSpec)
	XS8Addr    uint64 // [T, 2560] s8 (packed u32)
	XScaleAddr uint64 // [T, 10] f32 (per-256-block scale)
	T          uint32
	Pad0       uint32
}

// FusedHCDownInjectSingleReadSpec computes hc_down [T, 320] (SiLU(x*0.25) FP16) + hc_inject [T, 4] (F32)
// in ONE pass reading XN [T, 10240] FP16 ONCE. Tile = 48 x 336 x 32, localX = 384 (12 Wave32s).
// Grid = (ceil(T/48), 1, 1). Uses PrefillGemmF16XPushConst (Flags&8 enables Y2Addr hc_inject write).
func FusedHCDownInjectSingleReadSpec() rdna4.KernelSpec {
	return BuildFusedHCDownInjectSingleReadRawSpec()
}

func fusedHCDownInjectSingleReadIRSpec() rdna4.KernelSpec {
	const localX = 384
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKB("FusedHCDownInjectSingleRead", localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c18 := kb.U32(18) // stride = 18 u32s = 36 FP16 elems (72 B, bank-conflict free)
	c32 := kb.C32
	c48 := kb.U32(48)
	c80 := kb.U32(80)
	c96 := kb.U32(96)
	c160 := kb.U32(160)
	c192 := kb.U32(192)
	c288 := kb.U32(288)
	c320 := kb.U32(320)
	cV4Zero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	// LDS: smemA (48*18 u32) + smemB (336*18 u32) = 27,648 B
	smemA := kb.DeclareSharedU32(48 * 18)
	smemB := kb.DeclareSharedU32(336 * 18)

	vPX := kb.DeclareLocal(ir.TVec4U32, cV4Zero)
	vPW3 := kb.DeclareLocal(ir.TVec4U32, cV4Zero)
	var vC [6]ir.LocalVar
	for hn := 0; hn < 6; hn++ {
		vC[hn] = kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))
	}

	xAddr := kb.ArgU64(0)
	wAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	y2Addr := kb.ArgU64(3)
	M := kb.ArgU32(4)
	N := kb.ArgU32(5)
	K := kb.ArgU32(6)
	flags := kb.ArgU32(8)

	wgM := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..11
	subM := kb.Shr(subID, kb.C2)    // 0..2
	subN := kb.BitAnd(subID, kb.C3) // 0..3

	tileMBase := kb.IMul(wgM, c48)
	subMInWG := kb.Shl(subM, kb.C4)
	subNInWG := kb.IMul(subN, c80)
	subMBase := kb.IAdd(tileMBase, subMInWG)
	hasInj := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)
	isInjWave := kb.LogAnd(kb.IEq(subN, kb.C3), hasInj)

	kDiv8 := kb.Shr(K, kb.C3)
	ldRow := kb.Shr(lid, kb.C2)
	ldColV4 := kb.BitAnd(lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)

	isALd := kb.ULt(ldRow, c48)
	mGlobA := kb.IAdd(tileMBase, ldRow)
	mOkA := kb.LogAnd(isALd, kb.ULt(mGlobA, M))
	mRowBaseV4 := kb.IAdd(kb.IMul(kb.Select(mOkA, mGlobA, kb.C0), kDiv8), ldColV4)
	smABase := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)

	wRow0BaseV4 := kb.IAdd(kb.IMul(ldRow, kDiv8), ldColV4)
	wRow1BaseV4 := kb.IAdd(kb.IMul(kb.IAdd(ldRow, c96), kDiv8), ldColV4)
	wRow2BaseV4 := kb.IAdd(kb.IMul(kb.IAdd(ldRow, c192), kDiv8), ldColV4)
	rW3 := kb.IAdd(ldRow, c288)
	w3Ok := kb.LogAnd(isALd, kb.ULt(rW3, N))
	wRow3BaseV4 := kb.IAdd(kb.IMul(kb.Select(w3Ok, rW3, kb.C0), kDiv8), ldColV4)

	smB0Base := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)
	smB1Base := kb.IAdd(smB0Base, kb.U32(96*18))
	smB2Base := kb.IAdd(smB0Base, kb.U32(192*18))
	smB3Base := kb.IAdd(smB0Base, kb.U32(288*18))

	storeV4U32 := func(smem ir.SharedArray, smBase, uv4, ok ir.Val) {
		vSel := kb.Select(ok, uv4, cV4Zero)
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreShared(smem, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(vSel, wi))
		}
	}
	storeV4U32NoMask := func(smem ir.SharedArray, smBase, uv4 ir.Val) {
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreShared(smem, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(uv4, wi))
		}
	}

	var offA [2]ir.Val
	mOff := kb.IMul(subMInWG, c18)
	for ks := uint32(0); ks < 2; ks++ {
		offA[ks] = kb.IAdd(mOff, kb.U32(ks*8))
	}
	var offB [6][2]ir.Val
	for hn := uint32(0); hn < 5; hn++ {
		nOff := kb.IMul(kb.IAdd(subNInWG, kb.U32(hn*16)), c18)
		for ks := uint32(0); ks < 2; ks++ {
			offB[hn][ks] = kb.IAdd(nOff, kb.U32(ks*8))
		}
	}
	for ks := uint32(0); ks < 2; ks++ {
		offB[5][ks] = kb.IAdd(kb.IMul(c320, c18), kb.U32(ks*8))
	}

	emitWMMA := func() {
		for ks := uint32(0); ks < 2; ks++ {
			a0 := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemA, offA[ks], c18, ir.WMMARowMajor)
			for hn := 0; hn < 5; hn++ {
				b := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, offB[hn][ks], c18, ir.WMMAColMajor)
				kb.StoreLocal(vC[hn], kb.WMMAMulAdd(a0, b, kb.LoadLocal(vC[hn])))
			}
			kb.If(isInjWave, func() {
				b := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, offB[5][ks], c18, ir.WMMAColMajor)
				kb.StoreLocal(vC[5], kb.WMMAMulAdd(a0, b, kb.LoadLocal(vC[5])))
			})
		}
	}

	// Preload K = 0
	kb.If(isALd, func() {
		storeV4U32(smemA, smABase, kb.LoadVec4U32NT(xAddr, mRowBaseV4), mOkA)
	})
	storeV4U32NoMask(smemB, smB0Base, kb.LoadVec4U32(wAddr, wRow0BaseV4))
	storeV4U32NoMask(smemB, smB1Base, kb.LoadVec4U32(wAddr, wRow1BaseV4))
	storeV4U32NoMask(smemB, smB2Base, kb.LoadVec4U32(wAddr, wRow2BaseV4))
	kb.If(isALd, func() {
		storeV4U32(smemB, smB3Base, kb.LoadVec4U32(wAddr, wRow3BaseV4), w3Ok)
	})
	kb.WorkgroupBarrier()

	// Pipelined K-loop
	kb.ForU32(c32, K, c32, func(kNext ir.Val) {
		kV8 := kb.Shr(kNext, kb.C3)
		pW0 := kb.LoadVec4U32(wAddr, kb.IAdd(wRow0BaseV4, kV8))
		pW1 := kb.LoadVec4U32(wAddr, kb.IAdd(wRow1BaseV4, kV8))
		pW2 := kb.LoadVec4U32(wAddr, kb.IAdd(wRow2BaseV4, kV8))
		kb.If(isALd, func() {
			kb.StoreLocal(vPX, kb.LoadVec4U32NT(xAddr, kb.IAdd(mRowBaseV4, kV8)))
			kb.StoreLocal(vPW3, kb.LoadVec4U32(wAddr, kb.IAdd(wRow3BaseV4, kV8)))
		})
		emitWMMA()
		kb.WorkgroupBarrier()
		storeV4U32NoMask(smemB, smB0Base, pW0)
		storeV4U32NoMask(smemB, smB1Base, pW1)
		storeV4U32NoMask(smemB, smB2Base, pW2)
		kb.If(isALd, func() {
			storeV4U32(smemA, smABase, kb.LoadLocal(vPX), mOkA)
			storeV4U32(smemB, smB3Base, kb.LoadLocal(vPW3), w3Ok)
		})
		kb.WorkgroupBarrier()
	})
	emitWMMA()

	// Epilogue
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	mBaseHM := kb.IAdd(subMBase, rmBase)

	for hn := uint32(0); hn < 5; hn++ {
		mat := kb.LoadLocal(vC[hn])
		colGlob := kb.IAdd(subNInWG, kb.IAdd(kb.U32(hn*16), rnLane))
		colPair := kb.Shr(colGlob, kb.C1)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			v := kb.SiLU(kb.FMul(kb.WMMAExtract(mat, eIdx), kb.CFQuarter))
			v1 := kb.SubgroupShuffleXor(v, kb.C1)
			pk := kb.PackHalf2x16(v, v1)
			mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
			kb.If(kb.LogAnd(isEvenCol, kb.ULt(mGlob, M)), func() {
				kb.StoreU32(yAddr, kb.IAdd(kb.IMul(mGlob, c160), colPair), pk)
			})
		}
	}
	kb.If(isInjWave, func() {
		mat := kb.LoadLocal(vC[5])
		kb.If(kb.ULt(rnLane, kb.C4), func() {
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
				kb.If(kb.ULt(mGlob, M), func() {
					kb.StoreF32(y2Addr, kb.IAdd(kb.Shl(mGlob, kb.C2), rnLane), kb.WMMAExtract(mat, eIdx))
				})
			}
		})
	})

	return kb.Build()
}

// FusedHCDownInjectSmallTSpec is the small-T specialization (T <= 1024) of FusedHCDownInjectSingleReadSpec.
// Grid = (ceil(M/16), 21, 1) when Flags&8 != 0, else (ceil(M/16), 20, 1); localX = 128.
func FusedHCDownInjectSmallTSpec() rdna4.KernelSpec {
	const localX = 128
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60}
	kb := NewKB("FusedHCDownInjectSmallT", localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c18 := kb.U32(18)
	c128 := kb.U32(128)
	c160 := kb.U32(160)
	c256 := kb.U32(256)
	c288 := kb.U32(288)
	c320 := kb.U32(320)
	c512 := kb.U32(512)
	c768 := kb.U32(768)
	cV4Zero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	smemA := kb.DeclareSharedU32(4 * 16 * 18)
	smemB := kb.DeclareSharedU32(4 * 16 * 18)
	smemRed := kb.DeclareSharedF32(4 * 256)

	vC := kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))

	xAddr := kb.ArgU64(0)
	wAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	y2Addr := kb.ArgU64(3)
	M := kb.ArgU32(4)
	N := kb.ArgU32(5)
	K := kb.ArgU32(6)
	flags := kb.ArgU32(8)

	wgM := kb.WGIdX()
	wgN := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	tileMBase := kb.Shl(wgM, kb.C4)
	tileNBase := kb.Shl(wgN, kb.C4)
	hasInj := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)

	kDiv8 := kb.Shr(K, kb.C3)
	ldRow0 := kb.Shr(lane, kb.C2)
	ldRow1 := kb.IAdd(ldRow0, kb.C8)
	ldColV4 := kb.BitAnd(lane, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)

	mGlob0 := kb.IAdd(tileMBase, ldRow0)
	mGlob1 := kb.IAdd(tileMBase, ldRow1)
	mOk0 := kb.ULt(mGlob0, M)
	mOk1 := kb.ULt(mGlob1, M)
	nGlob0 := kb.IAdd(tileNBase, ldRow0)
	nGlob1 := kb.IAdd(tileNBase, ldRow1)
	nOk0 := kb.ULt(nGlob0, N)
	nOk1 := kb.ULt(nGlob1, N)

	aBase0 := kb.IAdd(kb.IMul(kb.Select(mOk0, mGlob0, kb.C0), kDiv8), ldColV4)
	aBase1 := kb.IAdd(kb.IMul(kb.Select(mOk1, mGlob1, kb.C0), kDiv8), ldColV4)
	bBase0 := kb.IAdd(kb.IMul(kb.Select(nOk0, nGlob0, kb.C0), kDiv8), ldColV4)
	bBase1 := kb.IAdd(kb.IMul(kb.Select(nOk1, nGlob1, kb.C0), kDiv8), ldColV4)

	waveLDSBase := kb.IMul(subID, c288)
	smA0 := kb.IAdd(waveLDSBase, kb.IAdd(kb.IMul(ldRow0, c18), ldColU32))
	smA1 := kb.IAdd(waveLDSBase, kb.IAdd(kb.IMul(ldRow1, c18), ldColU32))

	var offAB [2]ir.Val
	for ks := uint32(0); ks < 2; ks++ {
		offAB[ks] = kb.IAdd(waveLDSBase, kb.U32(ks*8))
	}

	storeV4U32 := func(smem ir.SharedArray, smBase, uv4, ok ir.Val) {
		vSel := kb.Select(ok, uv4, cV4Zero)
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreShared(smem, kb.IAdd(smBase, kb.U32(wi)), kb.Extract(vSel, wi))
		}
	}

	kStart := kb.Shl(subID, kb.C5)
	kb.ForU32(kStart, K, c128, func(k ir.Val) {
		kV8 := kb.Shr(k, kb.C3)
		a0 := kb.LoadVec4U32(xAddr, kb.IAdd(aBase0, kV8))
		a1 := kb.LoadVec4U32(xAddr, kb.IAdd(aBase1, kV8))
		b0 := kb.LoadVec4U32(wAddr, kb.IAdd(bBase0, kV8))
		b1 := kb.LoadVec4U32(wAddr, kb.IAdd(bBase1, kV8))
		storeV4U32(smemA, smA0, a0, mOk0)
		storeV4U32(smemA, smA1, a1, mOk1)
		storeV4U32(smemB, smA0, b0, nOk0)
		storeV4U32(smemB, smA1, b1, nOk1)
		kb.SubgroupBarrier()
		for ks := uint32(0); ks < 2; ks++ {
			ma := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemA, offAB[ks], c18, ir.WMMARowMajor)
			mb := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, offAB[ks], c18, ir.WMMAColMajor)
			kb.StoreLocal(vC, kb.WMMAMulAdd(ma, mb, kb.LoadLocal(vC)))
		}
		kb.SubgroupBarrier()
	})

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	redBase := kb.Shl(subID, kb.C8)

	mat := kb.LoadLocal(vC)
	for eIdx := uint32(0); eIdx < 8; eIdx++ {
		rInTile := kb.IAdd(rmBase, kb.U32(eIdx))
		idx := kb.IAdd(redBase, kb.IAdd(kb.Shl(rInTile, kb.C4), rnLane))
		kb.StoreShared(smemRed, idx, kb.WMMAExtract(mat, eIdx))
	}
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(subID, kb.C0), func() {
		isDownTile := kb.ULt(tileNBase, c320)
		mBaseHM := kb.IAdd(tileMBase, rmBase)
		kb.IfElse(isDownTile, func() {
			colGlob := kb.IAdd(tileNBase, rnLane)
			colPair := kb.Shr(colGlob, kb.C1)
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				rInTile := kb.IAdd(rmBase, kb.U32(eIdx))
				cell := kb.IAdd(kb.Shl(rInTile, kb.C4), rnLane)
				s01 := kb.FAdd(kb.LoadShared(smemRed, cell), kb.LoadShared(smemRed, kb.IAdd(cell, c256)))
				s23 := kb.FAdd(kb.LoadShared(smemRed, kb.IAdd(cell, c512)), kb.LoadShared(smemRed, kb.IAdd(cell, c768)))
				v := kb.SiLU(kb.FMul(kb.FAdd(s01, s23), kb.CFQuarter))
				v1 := kb.SubgroupShuffleXor(v, kb.C1)
				pk := kb.PackHalf2x16(v, v1)
				mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
				kb.If(kb.LogAnd(isEvenCol, kb.ULt(mGlob, M)), func() {
					kb.StoreU32(yAddr, kb.IAdd(kb.IMul(mGlob, c160), colPair), pk)
				})
			}
		}, func() {
			kb.If(kb.LogAnd(hasInj, kb.ULt(rnLane, kb.C4)), func() {
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rInTile := kb.IAdd(rmBase, kb.U32(eIdx))
					cell := kb.IAdd(kb.Shl(rInTile, kb.C4), rnLane)
					s01 := kb.FAdd(kb.LoadShared(smemRed, cell), kb.LoadShared(smemRed, kb.IAdd(cell, c256)))
					s23 := kb.FAdd(kb.LoadShared(smemRed, kb.IAdd(cell, c512)), kb.LoadShared(smemRed, kb.IAdd(cell, c768)))
					sum := kb.FAdd(s01, s23)
					mGlob := kb.IAdd(mBaseHM, kb.U32(eIdx))
					kb.If(kb.ULt(mGlob, M), func() {
						kb.StoreF32(y2Addr, kb.IAdd(kb.Shl(mGlob, kb.C2), rnLane), sum)
					})
				}
			})
		})
	})

	return kb.Build()
}

// FusedHCUpMixQuant256Spec fuses hc_up + HCMixUp + per-256-block S8 quantization (F32 XOut).
// Grid = (D/256 = 10, ceil(T/32), 1), localX = 256.
func FusedHCUpMixQuant256Spec() rdna4.KernelSpec {
	return BuildFusedHCUpMixQuant256RawSpec("FusedHCUpMixQuant256", false)
}

// FusedHCUpMixQuant256F16XSpec is the FP16-X output variant + per-256-block S8 quantization.
// Grid = (D/256 = 10, ceil(T/32), 1), localX = 256.
func FusedHCUpMixQuant256F16XSpec() rdna4.KernelSpec {
	return BuildFusedHCUpMixQuant256RawSpec("FusedHCUpMixQuant256F16X", true)
}

func fusedHCUpMixQuant256Spec(name string, outXAsF16 bool) rdna4.KernelSpec {
	const localX = 256
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	c10 := kb.U32(10)
	c15 := kb.U32(15)
	c18 := kb.U32(18)
	c32 := kb.C32
	c40 := kb.U32(40)
	c130 := kb.U32(130)
	c320 := kb.U32(320)
	c640 := kb.U32(640)
	c1280 := kb.U32(1280)
	c2560 := kb.U32(2560)
	cV4Zero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	smemA := kb.DeclareSharedU32(32 * 18)
	smemB := kb.DeclareSharedU32(256 * 18)
	smemMax := kb.DeclareSharedF32(32 * 4)

	var accX [4][8]ir.LocalVar
	for hn := 0; hn < 4; hn++ {
		for e := 0; e < 8; e++ {
			accX[hn][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	var vC [4]ir.LocalVar
	for hn := 0; hn < 4; hn++ {
		vC[hn] = kb.DeclareLocal(ir.TMatC_F32, kb.WMMAZero(ir.TMatC_F32))
	}
	vPrefLo := kb.DeclareLocal(ir.TVec4U32, cV4Zero)

	loAddr := kb.ArgU64(0)
	wUpAddr := kb.ArgU64(1)
	xnAddr := kb.ArgU64(2)
	xOutAddr := kb.ArgU64(3)
	xS8Addr := kb.ArgU64(4)
	xScAddr := kb.ArgU64(5)
	T := kb.ArgU32(6)

	blk256 := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C2)
	subN := kb.BitAnd(subID, kb.C3)

	dBase := kb.Shl(blk256, kb.C8)
	dBaseV8 := kb.Shl(blk256, kb.C5)
	tileMBase := kb.Shl(wgM, kb.C5)
	subMInWG := kb.Shl(subM, kb.C4)
	subNInWG := kb.Shl(subN, kb.C6)

	ldRow := kb.Shr(lid, kb.C2)
	ldColV4 := kb.BitAnd(lid, kb.C3)
	ldColU32 := kb.Shl(ldColV4, kb.C2)
	isALoader := kb.ULt(lid, kb.U32(128))
	mGlobA := kb.IAdd(tileMBase, ldRow)
	mOkA := kb.ULt(mGlobA, T)
	loRowBaseV4 := kb.IAdd(kb.IMul(kb.Select(mOkA, mGlobA, kb.C0), c40), ldColV4)
	smABase := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)
	smB0Base := kb.IAdd(kb.IMul(ldRow, c18), ldColU32)
	smBStride := kb.U32(64 * 18)
	wRowStride := kb.U32(64 * 40)

	xnLdRow0 := kb.Shr(lid, kb.C5)
	xnLdColV4 := kb.BitAnd(lid, kb.U32(31))
	xnLdColU32 := kb.Shl(xnLdColV4, kb.C2)

	var offA [2]ir.Val
	for ks := uint32(0); ks < 2; ks++ {
		offA[ks] = kb.IAdd(kb.IMul(subMInWG, c18), kb.U32(ks*8))
	}
	var offB [4][2]ir.Val
	for hn := uint32(0); hn < 4; hn++ {
		nOff := kb.IMul(kb.IAdd(subNInWG, kb.U32(hn*16)), c18)
		for ks := uint32(0); ks < 2; ks++ {
			offB[hn][ks] = kb.IAdd(nOff, kb.U32(ks*8))
		}
	}

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isOddCol := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)

	emitWMMA := func() {
		var a [2]ir.Val
		for ks := uint32(0); ks < 2; ks++ {
			a[ks] = kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemA, offA[ks], c18, ir.WMMARowMajor)
		}
		for hn := uint32(0); hn < 4; hn++ {
			cur := kb.LoadLocal(vC[hn])
			for ks := uint32(0); ks < 2; ks++ {
				b := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, offB[hn][ks], c18, ir.WMMAColMajor)
				cur = kb.WMMAMulAdd(a[ks], b, cur)
			}
			kb.StoreLocal(vC[hn], cur)
		}
	}

	kb.ForU32(kb.C0, kb.C4, kb.C1, func(c ir.Val) {
		for hn := 0; hn < 4; hn++ {
			kb.StoreLocal(vC[hn], kb.WMMAZero(ir.TMatC_F32))
		}
		c2560Off := kb.IMul(c, c2560)
		wRow0 := kb.IAdd(kb.IMul(kb.IAdd(kb.IAdd(c2560Off, dBase), ldRow), c40), ldColV4)

		// Preload k = 0
		kb.If(isALoader, func() {
			lv := kb.Select(mOkA, kb.LoadVec4U32(loAddr, loRowBaseV4), cV4Zero)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemA, kb.IAdd(smABase, kb.U32(wi)), kb.Extract(lv, wi))
			}
		})
		for s := uint32(0); s < 4; s++ {
			wv := kb.LoadVec4U32(wUpAddr, kb.IAdd(wRow0, kb.IMul(kb.U32(s), wRowStride)))
			sb := kb.IAdd(smB0Base, kb.IMul(kb.U32(s), smBStride))
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemB, kb.IAdd(sb, kb.U32(wi)), kb.Extract(wv, wi))
			}
		}
		kb.WorkgroupBarrier()

		// Pipelined K-loop kNext = 32..288
		kb.ForU32(c32, c320, c32, func(kNext ir.Val) {
			kV8 := kb.Shr(kNext, kb.C3)
			kb.If(isALoader, func() {
				kb.StoreLocal(vPrefLo, kb.Select(mOkA, kb.LoadVec4U32(loAddr, kb.IAdd(loRowBaseV4, kV8)), cV4Zero))
			})
			wK0 := kb.IAdd(wRow0, kV8)
			var pW [4]ir.Val
			for s := uint32(0); s < 4; s++ {
				pW[s] = kb.LoadVec4U32(wUpAddr, kb.IAdd(wK0, kb.IMul(kb.U32(s), wRowStride)))
			}
			emitWMMA()
			kb.WorkgroupBarrier()
			kb.If(isALoader, func() {
				lv := kb.LoadLocal(vPrefLo)
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemA, kb.IAdd(smABase, kb.U32(wi)), kb.Extract(lv, wi))
				}
			})
			for s := uint32(0); s < 4; s++ {
				sb := kb.IAdd(smB0Base, kb.IMul(kb.U32(s), smBStride))
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreShared(smemB, kb.IAdd(sb, kb.U32(wi)), kb.Extract(pW[s], wi))
				}
			}
			kb.WorkgroupBarrier()
		})
		emitWMMA()
		kb.WorkgroupBarrier()

		// Stage XN into smemB
		xnColBaseV8 := kb.IAdd(kb.IMul(c, c320), kb.IAdd(dBaseV8, xnLdColV4))
		for rs := uint32(0); rs < 4; rs++ {
			rLoc := kb.IAdd(xnLdRow0, kb.U32(rs*8))
			mGlob := kb.IAdd(tileMBase, rLoc)
			mSafe := kb.Select(kb.ULt(mGlob, T), mGlob, kb.C0)
			xv := kb.LoadVec4U32NT(xnAddr, kb.IAdd(kb.IMul(mSafe, c1280), xnColBaseV8))
			sb := kb.IAdd(kb.IMul(rLoc, c130), xnLdColU32)
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreShared(smemB, kb.IAdd(sb, kb.U32(wi)), kb.Extract(xv, wi))
			}
		}
		kb.WorkgroupBarrier()

		for hn := uint32(0); hn < 4; hn++ {
			mat := kb.LoadLocal(vC[hn])
			col256 := kb.IAdd(subNInWG, kb.IAdd(kb.U32(hn*16), rnLane))
			colPair := kb.Shr(col256, kb.C1)
			for eIdx := uint32(0); eIdx < 8; eIdx++ {
				r32 := kb.IAdd(subMInWG, kb.IAdd(rmBase, kb.U32(eIdx)))
				pkU32 := kb.LoadShared(smemB, kb.IAdd(kb.IMul(r32, c130), colPair))
				xnF := kb.Select(isOddCol, kb.UnpackFP16High(pkU32), kb.UnpackFP16Low(pkU32))
				upF := kb.Sigmoid(kb.WMMAExtract(mat, eIdx))
				kb.StoreLocal(accX[hn][eIdx], kb.FMA(xnF, upF, kb.LoadLocal(accX[hn][eIdx])))
			}
		}
		kb.WorkgroupBarrier()
	})

	isRowLeader := kb.IEq(rnLane, kb.C0)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
	isSubN0 := kb.IEq(subN, kb.C0)
	cf127 := kb.F32(127.0)
	cfNeg127 := kb.F32(-127.0)
	cfInv127 := kb.F32(1.0 / 127.0)
	cfTiny := kb.F32(1e-30)
	cFF := kb.U32(0xFF)
	c24 := kb.U32(24)

	for eIdx := uint32(0); eIdx < 8; eIdx++ {
		rIn32 := kb.IAdd(subMInWG, kb.IAdd(rmBase, kb.U32(eIdx)))
		mGlob := kb.IAdd(tileMBase, rIn32)
		mOk := kb.ULt(mGlob, T)
		maxLocal := kb.CF0
		for hn := uint32(0); hn < 4; hn++ {
			v := kb.FMul(kb.LoadLocal(accX[hn][eIdx]), kb.CFQuarter)
			kb.StoreLocal(accX[hn][eIdx], v)
			maxLocal = kb.FMax(maxLocal, kb.FAbs(v))
			colD := kb.IAdd(dBase, kb.IAdd(subNInWG, kb.IAdd(kb.U32(hn*16), rnLane)))
			if outXAsF16 {
				v1 := kb.SubgroupShuffleXor(v, kb.C1)
				pk := kb.PackHalf2x16(v, v1)
				kb.If(kb.LogAnd(mOk, isEvenCol), func() {
					kb.StoreU32(xOutAddr, kb.IAdd(kb.IMul(mGlob, c1280), kb.Shr(colD, kb.C1)), pk)
				})
			} else {
				kb.If(mOk, func() {
					kb.StoreF32(xOutAddr, kb.IAdd(kb.IMul(mGlob, c2560), colD), v)
				})
			}
		}
		for _, off := range []uint32{8, 4, 2, 1} {
			maxLocal = kb.FMax(maxLocal, kb.SubgroupShuffleXor(maxLocal, kb.U32(off)))
		}
		kb.If(isRowLeader, func() {
			kb.StoreShared(smemMax, kb.IAdd(kb.Shl(rIn32, kb.C2), subN), maxLocal)
		})
	}
	kb.WorkgroupBarrier()

	for eIdx := uint32(0); eIdx < 8; eIdx++ {
		rIn32 := kb.IAdd(subMInWG, kb.IAdd(rmBase, kb.U32(eIdx)))
		mGlob := kb.IAdd(tileMBase, rIn32)
		mBase := kb.Shl(rIn32, kb.C2)
		m01 := kb.FMax(kb.LoadShared(smemMax, mBase), kb.LoadShared(smemMax, kb.IAdd(mBase, kb.C1)))
		m23 := kb.FMax(kb.LoadShared(smemMax, kb.IAdd(mBase, kb.C2)), kb.LoadShared(smemMax, kb.IAdd(mBase, kb.C3)))
		maxAbs := kb.FMax(m01, m23)
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		mOk := kb.ULt(mGlob, T)
		kb.If(kb.LogAnd(mOk, kb.LogAnd(isSubN0, isRowLeader)), func() {
			kb.StoreF32(xScAddr, kb.IAdd(kb.IMul(mGlob, c10), blk256), sc)
		})
		for hn := uint32(0); hn < 4; hn++ {
			v := kb.LoadLocal(accX[hn][eIdx])
			q0 := kb.BitAnd(kb.BitcastU32(kb.F32ToClampedS8(kb.FMul(v, invSc), cfNeg127, cf127)), cFF)
			pk := kb.BitOr(
				kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
				kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
			)
			colD := kb.IAdd(dBase, kb.IAdd(subNInWG, kb.IAdd(kb.U32(hn*16), rnLane)))
			kb.If(kb.LogAnd(mOk, isPackLeader), func() {
				kb.StoreU32(xS8Addr, kb.IAdd(kb.IMul(mGlob, c640), kb.Shr(colD, kb.C2)), pk)
			})
		}
	}

	return kb.Build()
}
