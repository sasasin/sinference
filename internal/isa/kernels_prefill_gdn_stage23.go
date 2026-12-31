package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// GDNChunkStateSpec executes Stage 2 (sequential state recurrence) of Chunkwise Parallel WY GDN.
// Grid = (48, 4, 1), localX = 128. Uses GDNChunkPushConst.
func GDNChunkStateSpec() rdna4.KernelSpec {
	return gdnChunkStateSpec("GDNChunkState", false)
}

// GDNChunkStateF16Spec is the FP16-QKVOut specialized Stage 2 kernel.
// Grid = (48, 4, 1), localX = 128. Uses GDNChunkPushConst.
func GDNChunkStateF16Spec() rdna4.KernelSpec {
	return BuildGDNChunkStateF16RawSpec()
}

func gdnChunkStateSpec(name string, forceF16QKV bool) rdna4.KernelSpec {
	const localX = 128
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92, 96, 100}
	kb := NewKB(name, localX, pcTypes, pcOffs)

	c15 := kb.U32(15)
	c16 := kb.C16
	c18 := kb.U32(18)
	c48 := kb.U32(48)
	c64 := kb.U32(64)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c1280 := kb.U32(1280)
	c2560 := kb.U32(2560)
	c16384 := kb.U32(16384)

	smemS := kb.DeclareSharedU32(128 * 18)
	smemWK := kb.DeclareSharedU32(64 * 18)
	smemU := kb.DeclareSharedU32(64 * 18)
	smemG := kb.DeclareSharedF32(128)

	var regS [4][8]ir.LocalVar
	for ks := range 4 {
		for e := range 8 {
			regS[ks][e] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}

	h := kb.WGIdX()
	vBlk := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subK := kb.Shr(subID, kb.C1)
	subN := kb.BitAnd(subID, kb.C1)

	qkvAddr := kb.ArgU64(0)
	gAddr := kb.ArgU64(1)
	wAddr := kb.ArgU64(5)
	uAddr := kb.ArgU64(6)
	stateAddr := kb.ArgU64(7)
	sHistAddr := kb.ArgU64(8)
	T := kb.ArgU32(11)
	nChunks := kb.ArgU32(12)
	qkvIsF16 := kb.INe(kb.BitAnd(kb.ArgU32(13), kb.C2), kb.C0)

	gIdx := kb.BitAnd(h, c15)
	vCol0 := kb.Shl(vBlk, kb.C5)

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isOddCol := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)

	// Load initial F32 state S[h] ONCE into regS[4][8]
	sBase := kb.IMul(h, c16384)
	sColLoc := kb.IAdd(kb.Shl(subN, kb.C4), rnLane)
	sColPair := kb.Shr(sColLoc, kb.C1)
	sColGlob := kb.IAdd(vCol0, sColLoc)
	for ks := range uint32(4) {
		kBase := kb.IAdd(kb.U32(ks*32), kb.IAdd(kb.Shl(subK, kb.C4), rmBase))
		for e := range uint32(8) {
			ki := kb.IAdd(kBase, kb.U32(e))
			kb.StoreLocal(regS[ks][e], kb.LoadF32(stateAddr, kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), sColGlob))))
		}
	}

	uRow0 := kb.Shr(lid, kb.C2)
	uColV4 := kb.BitAnd(lid, kb.C3)
	uColU32 := kb.Shl(uColV4, kb.C2)
	kRow0 := kb.Shr(lid, kb.C3)
	kColV4 := kb.BitAnd(lid, kb.C7)
	kColU32 := kb.Shl(kColV4, kb.C1)
	vBlkV4Off := kb.Shl(vBlk, kb.C2)
	kHeadV4Off := kb.IAdd(c512, kb.Shl(gIdx, kb.C5))
	kHeadF16Off := kb.IAdd(c256, kb.Shl(gIdx, kb.C4))
	mRowBase := kb.Shl(subID, kb.C4)

	kb.ForU32(kb.C0, nChunks, kb.C1, func(c ir.Val) {
		t0 := kb.Shl(c, kb.C6)
		hcIdx := kb.IAdd(kb.IMul(c, c48), h)
		chunkV4Off := kb.Shl(hcIdx, kb.U32(10))
		sHistV4Off := kb.Shl(hcIdx, kb.U32(11))

		// 1. Stage S_c -> smemS + load G + load U_tilde
		for ks := range uint32(4) {
			kBase := kb.IAdd(kb.U32(ks*32), kb.IAdd(kb.Shl(subK, kb.C4), rmBase))
			for e := range uint32(8) {
				c0 := kb.ClampF16(kb.LoadLocal(regS[ks][e]))
				c1 := kb.SubgroupShuffleXor(c0, kb.C1)
				pk := kb.PackHalf2x16(c0, c1)
				kb.If(isEvenCol, func() {
					ki := kb.IAdd(kBase, kb.U32(e))
					kb.StoreShared(smemS, kb.IAdd(kb.IMul(ki, c18), sColPair), pk)
				})
			}
		}
		kb.If(kb.ULt(lid, c64), func() {
			ti := kb.IAdd(t0, lid)
			tiSafe := kb.Select(kb.ULt(ti, T), ti, kb.ISub(T, kb.C1))
			kb.StoreShared(smemG, lid, kb.LoadF32(gAddr, kb.IAdd(kb.IMul(tiSafe, c48), h)))
		})
		for rStep := uint32(0); rStep < 64; rStep += 32 {
			ri := kb.IAdd(uRow0, kb.U32(rStep))
			utV4 := kb.LoadVec4U32(uAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(vBlkV4Off, uColV4))))
			smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
			for wi := range uint32(4) {
				kb.StoreShared(smemU, kb.IAdd(smB, kb.U32(wi)), kb.Extract(utV4, wi))
			}
		}
		kb.WorkgroupBarrier()

		// Save S_c to StateHistAddr
		for rStep := uint32(0); rStep < 128; rStep += 32 {
			ki := kb.IAdd(uRow0, kb.U32(rStep))
			smB := kb.IAdd(kb.IMul(ki, c18), uColU32)
			v4 := kb.ConstructVec4U32(
				kb.LoadShared(smemS, smB),
				kb.LoadShared(smemS, kb.IAdd(smB, kb.C1)),
				kb.LoadShared(smemS, kb.IAdd(smB, kb.C2)),
				kb.LoadShared(smemS, kb.IAdd(smB, kb.C3)),
			)
			kb.StoreVec4U32NT(sHistAddr, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(ki, kb.C4), kb.IAdd(vBlkV4Off, uColV4))), v4)
		}

		// 2. WS = W_c @ S_c
		loadWStrip := func(ks uint32) [2]ir.Val {
			kV4Off := kb.U32(ks * 4)
			var wv [2]ir.Val
			for rIdx := range uint32(2) {
				ri := kb.IAdd(uRow0, kb.U32(rIdx*32))
				wv[rIdx] = kb.LoadVec4U32(wAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(kV4Off, uColV4))))
			}
			return wv
		}
		commitWStrip := func(wv [2]ir.Val) {
			for rIdx := range uint32(2) {
				ri := kb.IAdd(uRow0, kb.U32(rIdx*32))
				smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
				for wi := range uint32(4) {
					kb.StoreShared(smemWK, kb.IAdd(smB, kb.U32(wi)), kb.Extract(wv[rIdx], wi))
				}
			}
		}
		commitWStrip(loadWStrip(0))
		kb.WorkgroupBarrier()
		ws0 := kb.WMMAZero(ir.TMatC_F32)
		ws1 := kb.WMMAZero(ir.TMatC_F32)
		for ks := range uint32(4) {
			var nextW [2]ir.Val
			if ks+1 < 4 {
				nextW = loadWStrip(ks + 1)
			}
			for kk := range uint32(2) {
				mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemWK, kb.IAdd(kb.IMul(mRowBase, c18), kb.U32(kk*8)), c18, ir.WMMARowMajor)
				sOff := (ks*32 + kk*16) * 18
				mB0 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemS, kb.U32(sOff), c18, ir.WMMARowMajor)
				mB1 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemS, kb.U32(sOff+8), c18, ir.WMMARowMajor)
				ws0 = kb.WMMAMulAdd(mA, mB0, ws0)
				ws1 = kb.WMMAMulAdd(mA, mB1, ws1)
			}
			if ks+1 < 4 {
				kb.WorkgroupBarrier()
				commitWStrip(nextW)
				kb.WorkgroupBarrier()
			}
		}

		// U_c = U_tilde - WS + kDec[0..63]
		gEnd := kb.LoadShared(smemG, kb.U32(63))
		decEnd := kb.Exp(gEnd)
		wsTiles := [2]ir.Val{ws0, ws1}
		for nt := range uint32(2) {
			colPair := kb.IAdd(kb.U32(nt*8), kb.Shr(rnLane, kb.C1))
			for e := range uint32(8) {
				ri := kb.IAdd(mRowBase, kb.IAdd(rmBase, kb.U32(e)))
				uIdx := kb.IAdd(kb.IMul(ri, c18), colPair)
				pkOld := kb.LoadShared(smemU, uIdx)
				uOld := kb.Select(isOddCol, kb.UnpackFP16High(pkOld), kb.UnpackFP16Low(pkOld))
				ok := kb.ULt(kb.IAdd(t0, ri), T)
				uNew := kb.Select(ok, kb.ClampF16(kb.FSub(uOld, kb.WMMAExtract(wsTiles[nt], e))), kb.CF0)
				uNew1 := kb.SubgroupShuffleXor(uNew, kb.C1)
				pk := kb.PackHalf2x16(uNew, uNew1)
				kb.If(isEvenCol, func() {
					kb.StoreShared(smemU, uIdx, pk)
				})
			}
		}
		kb.If(kb.ULt(lid, c64), func() {
			ti := kb.IAdd(t0, lid)
			ok := kb.ULt(ti, T)
			kDec := kb.Select(ok, kb.Exp(kb.FSub(gEnd, kb.LoadShared(smemG, lid))), kb.CF0)
			kb.StoreShared(smemG, kb.IAdd(lid, c64), kDec)
		})
		kb.WorkgroupBarrier()
		for rStep := uint32(0); rStep < 64; rStep += 32 {
			ri := kb.IAdd(uRow0, kb.U32(rStep))
			smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
			v4 := kb.ConstructVec4U32(
				kb.LoadShared(smemU, smB),
				kb.LoadShared(smemU, kb.IAdd(smB, kb.C1)),
				kb.LoadShared(smemU, kb.IAdd(smB, kb.C2)),
				kb.LoadShared(smemU, kb.IAdd(smB, kb.C3)),
			)
			kb.StoreVec4U32NT(uAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(ri, kb.C4), kb.IAdd(vBlkV4Off, uColV4))), v4)
		}

		// 3. S_{c+1} = exp(G_end)*S_c + K_dec^T @ U_c
		kRowOffU32 := kb.Shl(subK, kb.C3)
		uColOffU32 := kb.Shl(subN, kb.C3)
		if forceF16QKV {
			loadKF16Strip := func(ks uint32) [2]ir.Val {
				kF16Off := kb.IAdd(kHeadF16Off, kb.U32(ks*4))
				var kv [2]ir.Val
				for rIdx := range uint32(2) {
					ri := kb.IAdd(uRow0, kb.U32(rIdx*32))
					ti := kb.IAdd(t0, ri)
					tiSafe := kb.Select(kb.ULt(ti, T), ti, kb.C0)
					kv[rIdx] = kb.LoadVec4U32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(kF16Off, uColV4)))
				}
				return kv
			}
			commitKF16Strip := func(kv [2]ir.Val) {
				for rIdx := range uint32(2) {
					ri := kb.IAdd(uRow0, kb.U32(rIdx*32))
					kDec := kb.LoadShared(smemG, kb.IAdd(ri, c64))
					smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
					for wi := range uint32(4) {
						pk := kb.Extract(kv[rIdx], wi)
						k0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), kDec))
						k1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), kDec))
						kb.StoreShared(smemWK, kb.IAdd(smB, kb.U32(wi)), kb.PackHalf2x16(k0, k1))
					}
				}
			}
			commitKF16Strip(loadKF16Strip(0))
			kb.WorkgroupBarrier()
			for ks := range uint32(4) {
				var nextK [2]ir.Val
				if ks+1 < 4 {
					nextK = loadKF16Strip(ks + 1)
				}
				dS := kb.WMMAZero(ir.TMatC_F32)
				for ts := range uint32(4) {
					mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemWK, kb.IAdd(kb.U32(ts*16*18), kRowOffU32), c18, ir.WMMAColMajor)
					mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemU, kb.IAdd(kb.U32(ts*16*18), uColOffU32), c18, ir.WMMARowMajor)
					dS = kb.WMMAMulAdd(mA, mB, dS)
				}
				for e := range uint32(8) {
					dv := kb.WMMAExtract(dS, e)
					kb.StoreLocal(regS[ks][e], kb.FMA(kb.LoadLocal(regS[ks][e]), decEnd, dv))
				}
				kb.WorkgroupBarrier()
				if ks+1 < 4 {
					commitKF16Strip(nextK)
					kb.WorkgroupBarrier()
				}
			}
		} else {
			for ks := range uint32(4) {
				kV4Off := kb.IAdd(kHeadV4Off, kb.U32(ks*8))
				kF16Off := kb.IAdd(kHeadF16Off, kb.U32(ks*4))
				kb.IfElse(qkvIsF16, func() {
					for rStep := uint32(0); rStep < 64; rStep += 32 {
						ri := kb.IAdd(uRow0, kb.U32(rStep))
						ti := kb.IAdd(t0, ri)
						tiSafe := kb.Select(kb.ULt(ti, T), ti, kb.C0)
						kv := kb.LoadVec4U32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(kF16Off, uColV4)))
						kDec := kb.LoadShared(smemG, kb.IAdd(ri, c64))
						smB := kb.IAdd(kb.IMul(ri, c18), uColU32)
						for wi := range uint32(4) {
							pk := kb.Extract(kv, wi)
							k0 := kb.ClampF16(kb.FMul(kb.UnpackFP16Low(pk), kDec))
							k1 := kb.ClampF16(kb.FMul(kb.UnpackFP16High(pk), kDec))
							kb.StoreShared(smemWK, kb.IAdd(smB, kb.U32(wi)), kb.PackHalf2x16(k0, k1))
						}
					}
				}, func() {
					for rStep := uint32(0); rStep < 64; rStep += 16 {
						ri := kb.IAdd(kRow0, kb.U32(rStep))
						ti := kb.IAdd(t0, ri)
						tiSafe := kb.Select(kb.ULt(ti, T), ti, kb.C0)
						kv := kb.LoadVec4F32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(kV4Off, kColV4)))
						kDec := kb.LoadShared(smemG, kb.IAdd(ri, c64))
						k0 := kb.ClampF16(kb.FMul(kb.Extract(kv, 0), kDec))
						k1 := kb.ClampF16(kb.FMul(kb.Extract(kv, 1), kDec))
						k2 := kb.ClampF16(kb.FMul(kb.Extract(kv, 2), kDec))
						k3 := kb.ClampF16(kb.FMul(kb.Extract(kv, 3), kDec))
						smB := kb.IAdd(kb.IMul(ri, c18), kColU32)
						kb.StoreShared(smemWK, smB, kb.PackHalf2x16(k0, k1))
						kb.StoreShared(smemWK, kb.IAdd(smB, kb.C1), kb.PackHalf2x16(k2, k3))
					}
				})
				kb.WorkgroupBarrier()
				dS := kb.WMMAZero(ir.TMatC_F32)
				for ts := range uint32(4) {
					mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemWK, kb.IAdd(kb.U32(ts*16*18), kRowOffU32), c18, ir.WMMAColMajor)
					mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemU, kb.IAdd(kb.U32(ts*16*18), uColOffU32), c18, ir.WMMARowMajor)
					dS = kb.WMMAMulAdd(mA, mB, dS)
				}
				for e := range uint32(8) {
					dv := kb.WMMAExtract(dS, e)
					kb.StoreLocal(regS[ks][e], kb.FMA(kb.LoadLocal(regS[ks][e]), decEnd, dv))
				}
				kb.WorkgroupBarrier()
			}
		}
	})

	// Store final F32 state S[h] ONCE
	for ks := range uint32(4) {
		kBase := kb.IAdd(kb.U32(ks*32), kb.IAdd(kb.Shl(subK, kb.C4), rmBase))
		for e := range uint32(8) {
			ki := kb.IAdd(kBase, kb.U32(e))
			kb.StoreF32(stateAddr, kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), sColGlob)), kb.LoadLocal(regS[ks][e]))
		}
	}
	_ = c16
	return kb.Build()
}

// GDNChunkOutNormSpec executes Stage 3 + fused GDNOutNorm. Grid = (48, NChunks, 1), localX = 256.
func GDNChunkOutNormSpec() rdna4.KernelSpec {
	return gdnChunkOutNormSpec("GDNChunkOutNorm", false)
}

// GDNChunkOutNormF16Spec is the FP16-QKVOut + F32-Z + FP16-Out specialized Stage 3 kernel.
func GDNChunkOutNormF16Spec() rdna4.KernelSpec {
	return gdnChunkOutNormSpec("GDNChunkOutNormF16", true)
}

func gdnChunkOutNormSpec(name string, forceF16Path bool) rdna4.KernelSpec {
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
	c18 := kb.U32(18)
	c34 := kb.U32(34)
	c48 := kb.U32(48)
	c64 := kb.U32(64)
	c66 := kb.U32(66)
	c128 := kb.U32(128)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c1280 := kb.U32(1280)
	c2560 := kb.U32(2560)
	c3072 := kb.U32(3072)
	c6144 := kb.U32(6144)
	cV4Zero := kb.ConstructVec4U32(kb.C0, kb.C0, kb.C0, kb.C0)

	smemQ := kb.DeclareSharedU32(64 * 66)
	smemM := kb.DeclareSharedU32(64 * 34)
	smemB := kb.DeclareSharedU32(64 * 18)
	smemG := kb.DeclareSharedF32(64)
	smemRed := kb.DeclareSharedF32(64 * 2)
	smemNW := kb.DeclareSharedF32(128)

	vZ := kb.DeclareLocal(ir.TF32, kb.CF0)

	h := kb.WGIdX()
	c := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	waveR := kb.Shr(subID, kb.C1)
	waveV := kb.BitAnd(subID, kb.C1)

	qkvAddr := kb.ArgU64(0)
	gAddr := kb.ArgU64(1)
	outF16Addr := kb.ArgU64(5)
	uAddr := kb.ArgU64(6)
	sHistAddr := kb.ArgU64(8)
	zOutAddr := kb.ArgU64(9)
	normWAddr := kb.ArgU64(10)
	T := kb.ArgU32(11)
	pad0 := kb.ArgU32(13)
	outIsF16 := kb.INe(kb.BitAnd(pad0, kb.C1), kb.C0)
	qkvIsF16 := kb.INe(kb.BitAnd(pad0, kb.C2), kb.C0)
	zIsF16 := kb.INe(kb.BitAnd(pad0, kb.C4), kb.C0)

	t0 := kb.Shl(c, kb.C6)
	gIdx := kb.BitAnd(h, c15)
	cfInvSqrt128 := kb.F32(float32(1.0 / math.Sqrt(128.0)))
	cfInv128 := kb.F32(1.0 / 128.0)
	cfEps := kb.F32(1e-6)
	cfNeg1000 := kb.F32(-1000.0)

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
	isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	isOddCol := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)

	qHeadV4Off := kb.Shl(gIdx, kb.C5)
	kHeadV4Off := kb.IAdd(c512, qHeadV4Off)
	qHeadF16Off := kb.Shl(gIdx, kb.C4)
	kHeadF16Off := kb.IAdd(c256, qHeadF16Off)
	hcIdx := kb.IAdd(kb.IMul(c, c48), h)
	chunkV4Off := kb.Shl(hcIdx, kb.U32(10))
	sHistV4Off := kb.Shl(hcIdx, kb.U32(11))

	// 1. Load G, normW, Q_c
	kb.If(kb.ULt(lid, c64), func() {
		ti := kb.IAdd(t0, lid)
		tiSafe := kb.Select(kb.ULt(ti, T), ti, kb.ISub(T, kb.C1))
		kb.StoreShared(smemG, lid, kb.LoadF32(gAddr, kb.IAdd(kb.IMul(tiSafe, c48), h)))
	})
	kb.If(kb.ULt(lid, c128), func() {
		kb.StoreShared(smemNW, lid, kb.LoadF32(normWAddr, lid))
	})
	suRow := kb.Shr(lid, kb.C4)
	suColV4 := kb.BitAnd(lid, c15)
	suColU32 := kb.Shl(suColV4, kb.C2)
	qRow0 := kb.Shr(lid, kb.C5)
	qColU32 := kb.Shl(lane, kb.C1)
	if forceF16Path {
		for rStep := uint32(0); rStep < 64; rStep += 16 {
			ri := kb.IAdd(suRow, kb.U32(rStep))
			ti := kb.IAdd(t0, ri)
			ok := kb.ULt(ti, T)
			tiSafe := kb.Select(ok, ti, kb.C0)
			qv := kb.Select(ok, kb.LoadVec4U32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(qHeadF16Off, suColV4))), cV4Zero)
			smB := kb.IAdd(kb.IMul(ri, c66), suColU32)
			for wi := range uint32(4) {
				kb.StoreShared(smemQ, kb.IAdd(smB, kb.U32(wi)), kb.Extract(qv, wi))
			}
		}
	} else {
		kb.IfElse(qkvIsF16, func() {
			for rStep := uint32(0); rStep < 64; rStep += 16 {
				ri := kb.IAdd(suRow, kb.U32(rStep))
				ti := kb.IAdd(t0, ri)
				ok := kb.ULt(ti, T)
				tiSafe := kb.Select(ok, ti, kb.C0)
				qv := kb.Select(ok, kb.LoadVec4U32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c1280), kb.IAdd(qHeadF16Off, suColV4))), cV4Zero)
				smB := kb.IAdd(kb.IMul(ri, c66), suColU32)
				for wi := range uint32(4) {
					kb.StoreShared(smemQ, kb.IAdd(smB, kb.U32(wi)), kb.Extract(qv, wi))
				}
			}
		}, func() {
			for rStep := uint32(0); rStep < 64; rStep += 8 {
				ri := kb.IAdd(qRow0, kb.U32(rStep))
				ti := kb.IAdd(t0, ri)
				ok := kb.ULt(ti, T)
				tiSafe := kb.Select(ok, ti, kb.C0)
				qv := kb.LoadVec4F32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(qHeadV4Off, lane)))
				smB := kb.IAdd(kb.IMul(ri, c66), qColU32)
				p0 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(qv, 0)), kb.ClampF16(kb.Extract(qv, 1))), kb.C0)
				p1 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(qv, 2)), kb.ClampF16(kb.Extract(qv, 3))), kb.C0)
				kb.StoreShared(smemQ, smB, p0)
				kb.StoreShared(smemQ, kb.IAdd(smB, kb.C1), p1)
			}
		})
	}
	kb.WorkgroupBarrier()

	// 2. M_intra = tril((Q_c @ K_c^T) * exp(G_i - G_j))
	kRow0 := kb.Shr(lid, kb.C3)
	kColV4 := kb.BitAnd(lid, kb.C7)
	kColU32 := kb.Shl(kColV4, kb.C1)
	kfRow := kb.Shr(lid, kb.C2)
	kfColV4 := kb.BitAnd(lid, kb.C3)
	kfColU32 := kb.Shl(kfColV4, kb.C2)
	kfSmBase := kb.IAdd(kb.IMul(kfRow, c18), kfColU32)
	kfTi := kb.IAdd(t0, kfRow)
	kfOk := kb.ULt(kfTi, T)
	kfRowBase := kb.IAdd(kb.IMul(kb.Select(kfOk, kfTi, kb.C0), c1280), kb.IAdd(kHeadF16Off, kfColV4))
	qWaveRowBase := kb.IMul(kb.Shl(waveR, kb.C4), c66)
	qk0 := kb.WMMAZero(ir.TMatC_F32)
	qk1 := kb.WMMAZero(ir.TMatC_F32)
	if forceF16Path {
		storeKV4 := func(kv ir.Val) {
			for wi := range uint32(4) {
				kb.StoreShared(smemB, kb.IAdd(kfSmBase, kb.U32(wi)), kb.Extract(kv, wi))
			}
		}
		storeKV4(kb.Select(kfOk, kb.LoadVec4U32(qkvAddr, kfRowBase), cV4Zero))
		kb.WorkgroupBarrier()
		for kh := range uint32(4) {
			var nextK ir.Val
			if kh+1 < 4 {
				nextK = kb.Select(kfOk, kb.LoadVec4U32(qkvAddr, kb.IAdd(kfRowBase, kb.U32((kh+1)*4))), cV4Zero)
			}
			for ks := range uint32(2) {
				mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemQ, kb.IAdd(qWaveRowBase, kb.U32(kh*16+ks*8)), c66, ir.WMMARowMajor)
				mB0 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, kb.IAdd(kb.IMul(kb.Shl(waveV, kb.C5), c18), kb.U32(ks*8)), c18, ir.WMMAColMajor)
				mB1 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, kb.IAdd(kb.IMul(kb.IAdd(kb.Shl(waveV, kb.C5), c16), c18), kb.U32(ks*8)), c18, ir.WMMAColMajor)
				qk0 = kb.WMMAMulAdd(mA, mB0, qk0)
				qk1 = kb.WMMAMulAdd(mA, mB1, qk1)
			}
			kb.WorkgroupBarrier()
			if kh+1 < 4 {
				storeKV4(nextK)
				kb.WorkgroupBarrier()
			}
		}
	} else {
		for kh := range uint32(4) {
			kV4Off := kb.IAdd(kHeadV4Off, kb.U32(kh*8))
			kb.IfElse(qkvIsF16, func() {
				kv := kb.Select(kfOk, kb.LoadVec4U32(qkvAddr, kb.IAdd(kfRowBase, kb.U32(kh*4))), cV4Zero)
				for wi := range uint32(4) {
					kb.StoreShared(smemB, kb.IAdd(kfSmBase, kb.U32(wi)), kb.Extract(kv, wi))
				}
			}, func() {
				for rStep := uint32(0); rStep < 64; rStep += 32 {
					ri := kb.IAdd(kRow0, kb.U32(rStep))
					ti := kb.IAdd(t0, ri)
					ok := kb.ULt(ti, T)
					tiSafe := kb.Select(ok, ti, kb.C0)
					kv := kb.LoadVec4F32(qkvAddr, kb.IAdd(kb.IMul(tiSafe, c2560), kb.IAdd(kV4Off, kColV4)))
					smB := kb.IAdd(kb.IMul(ri, c18), kColU32)
					p0 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 0)), kb.ClampF16(kb.Extract(kv, 1))), kb.C0)
					p1 := kb.Select(ok, kb.PackHalf2x16(kb.ClampF16(kb.Extract(kv, 2)), kb.ClampF16(kb.Extract(kv, 3))), kb.C0)
					kb.StoreShared(smemB, smB, p0)
					kb.StoreShared(smemB, kb.IAdd(smB, kb.C1), p1)
				}
			})
			kb.WorkgroupBarrier()
			for ks := range uint32(2) {
				mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemQ, kb.IAdd(qWaveRowBase, kb.U32(kh*16+ks*8)), c66, ir.WMMARowMajor)
				mB0 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, kb.IAdd(kb.IMul(kb.Shl(waveV, kb.C5), c18), kb.U32(ks*8)), c18, ir.WMMAColMajor)
				mB1 := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, kb.IAdd(kb.IMul(kb.IAdd(kb.Shl(waveV, kb.C5), c16), c18), kb.U32(ks*8)), c18, ir.WMMAColMajor)
				qk0 = kb.WMMAMulAdd(mA, mB0, qk0)
				qk1 = kb.WMMAMulAdd(mA, mB1, qk1)
			}
			kb.WorkgroupBarrier()
		}
	}

	qkTiles := [2]ir.Val{qk0, qk1}
	for nt := range uint32(2) {
		j := kb.IAdd(kb.Shl(waveV, kb.C5), kb.IAdd(kb.U32(nt*16), rnLane))
		gj := kb.LoadShared(smemG, j)
		jPair := kb.Shr(j, kb.C1)
		for e := range uint32(8) {
			i := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.U32(e)))
			gi := kb.LoadShared(smemG, i)
			keep := kb.UGe(i, j)
			diff := kb.Select(keep, kb.FSub(gi, gj), cfNeg1000)
			val := kb.Select(keep, kb.ClampF16(kb.FMul(kb.Exp(diff), kb.WMMAExtract(qkTiles[nt], e))), kb.CF0)
			val1 := kb.SubgroupShuffleXor(val, kb.C1)
			pk := kb.PackHalf2x16(val, val1)
			kb.If(isEvenCol, func() {
				kb.StoreShared(smemM, kb.IAdd(kb.IMul(i, c34), jPair), pk)
			})
		}
	}
	kb.WorkgroupBarrier()

	// 3. O_inter = Q_c @ S_c
	suSmBase := kb.IAdd(kb.IMul(suRow, c66), suColU32)
	vHalfU32 := kb.Shl(waveV, kb.C5)
	vHalfD := kb.Shl(waveV, kb.C6)
	oi := [4]ir.Val{
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
	}
	storeStripB := func(v4 ir.Val) {
		for wi := range uint32(4) {
			kb.StoreShared(smemB, kb.IAdd(suSmBase, kb.U32(wi)), kb.Extract(v4, wi))
		}
	}
	storeStripB(kb.LoadVec4U32(sHistAddr, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(suRow, kb.C4), suColV4))))
	kb.WorkgroupBarrier()
	for strip := range uint32(8) {
		var nextS ir.Val
		if strip+1 < 8 {
			kRowN := kb.IAdd(kb.U32((strip+1)*16), suRow)
			nextS = kb.LoadVec4U32(sHistAddr, kb.IAdd(sHistV4Off, kb.IAdd(kb.Shl(kRowN, kb.C4), suColV4)))
		}
		mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemQ, kb.IAdd(qWaveRowBase, kb.U32(strip*8)), c66, ir.WMMARowMajor)
		for nt := range uint32(4) {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, kb.IAdd(vHalfU32, kb.U32(nt*8)), c66, ir.WMMARowMajor)
			oi[nt] = kb.WMMAMulAdd(mA, mB, oi[nt])
		}
		kb.WorkgroupBarrier()
		if strip+1 < 8 {
			storeStripB(nextS)
			kb.WorkgroupBarrier()
		}
	}

	uPref0 := kb.LoadVec4U32(uAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(suRow, kb.C4), suColV4)))
	var expG [8]ir.Val
	for e := range uint32(8) {
		ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.U32(e)))
		expG[e] = kb.Exp(kb.LoadShared(smemG, ri))
	}
	var oReg [4][8]ir.Val
	for nt := range uint32(4) {
		for e := range uint32(8) {
			oReg[nt][e] = kb.FMul(kb.WMMAExtract(oi[nt], e), expG[e])
		}
	}

	// 4. O_intra = M_intra @ U_c
	oa := [4]ir.Val{
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
		kb.WMMAZero(ir.TMatC_F32), kb.WMMAZero(ir.TMatC_F32),
	}
	mWaveRowBase := kb.IMul(kb.Shl(waveR, kb.C4), c34)
	storeStripB(uPref0)
	kb.WorkgroupBarrier()
	for strip := range uint32(4) {
		var nextU ir.Val
		if strip+1 < 4 {
			uRowN := kb.IAdd(kb.U32((strip+1)*16), suRow)
			nextU = kb.LoadVec4U32(uAddr, kb.IAdd(chunkV4Off, kb.IAdd(kb.Shl(uRowN, kb.C4), suColV4)))
		}
		mA := kb.WMMALoadSharedU32AsF16(ir.TMatA_F16, smemM, kb.IAdd(mWaveRowBase, kb.U32(strip*8)), c34, ir.WMMARowMajor)
		for nt := range uint32(4) {
			mB := kb.WMMALoadSharedU32AsF16(ir.TMatB_F16, smemB, kb.IAdd(vHalfU32, kb.U32(nt*8)), c66, ir.WMMARowMajor)
			oa[nt] = kb.WMMAMulAdd(mA, mB, oa[nt])
		}
		if strip+1 < 4 {
			kb.WorkgroupBarrier()
			storeStripB(nextU)
			kb.WorkgroupBarrier()
		}
	}

	// 5. RMSNorm * normW * sigmoid(Z)
	isRowLeader := kb.IEq(rnLane, kb.C0)
	for e := range uint32(8) {
		ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.U32(e)))
		sq4 := kb.CF0
		for nt := range uint32(4) {
			v := kb.FMul(kb.FAdd(oReg[nt][e], kb.WMMAExtract(oa[nt], e)), cfInvSqrt128)
			oReg[nt][e] = v
			sq4 = kb.FMA(v, v, sq4)
		}
		for _, off := range []uint32{8, 4, 2, 1} {
			sq4 = kb.FAdd(sq4, kb.SubgroupShuffleXor(sq4, kb.U32(off)))
		}
		kb.If(isRowLeader, func() {
			kb.StoreShared(smemRed, kb.IAdd(kb.Shl(ri, kb.C1), waveV), sq4)
		})
	}
	kb.WorkgroupBarrier()

	hOff128 := kb.Shl(h, kb.C7)
	hOff64 := kb.Shl(h, kb.C6)
	for e := range uint32(8) {
		ri := kb.IAdd(kb.Shl(waveR, kb.C4), kb.IAdd(rmBase, kb.U32(e)))
		ti := kb.IAdd(t0, ri)
		tOk := kb.ULt(ti, T)
		redBase := kb.Shl(ri, kb.C1)
		totSq := kb.FAdd(kb.LoadShared(smemRed, redBase), kb.LoadShared(smemRed, kb.IAdd(redBase, kb.C1)))
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), cfEps)))
		zRowBase := kb.IAdd(kb.IMul(kb.Select(tOk, ti, kb.C0), c6144), hOff128)
		f16RowBase := kb.IAdd(kb.IMul(kb.Select(tOk, ti, kb.C0), c3072), hOff64)
		for nt := range uint32(4) {
			d := kb.IAdd(vHalfD, kb.IAdd(kb.U32(nt*16), rnLane))
			zIdx := kb.IAdd(zRowBase, d)
			var zf ir.Val
			if forceF16Path {
				zf = kb.LoadF32(zOutAddr, zIdx)
			} else {
				kb.IfElse(zIsF16, func() {
					pkZ := kb.LoadU32(zOutAddr, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)))
					kb.StoreLocal(vZ, kb.Select(isOddCol, kb.UnpackFP16High(pkZ), kb.UnpackFP16Low(pkZ)))
				}, func() {
					kb.StoreLocal(vZ, kb.LoadF32(zOutAddr, zIdx))
				})
				zf = kb.LoadLocal(vZ)
			}
			nw := kb.LoadShared(smemNW, d)
			outVal := kb.FMul(kb.FMul(kb.FMul(oReg[nt][e], invRMS), nw), kb.Sigmoid(zf))
			if forceF16Path {
				outVal1 := kb.SubgroupShuffleXor(outVal, kb.C1)
				pk := kb.PackHalf2x16(outVal, outVal1)
				kb.If(kb.LogAnd(tOk, isEvenCol), func() {
					kb.StoreU32(outF16Addr, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)), pk)
				})
			} else {
				kb.IfElse(outIsF16, func() {
					outVal1 := kb.SubgroupShuffleXor(outVal, kb.C1)
					pk := kb.PackHalf2x16(outVal, outVal1)
					kb.If(kb.LogAnd(tOk, isEvenCol), func() {
						kb.StoreU32(outF16Addr, kb.IAdd(f16RowBase, kb.Shr(d, kb.C1)), pk)
					})
				}, func() {
					kb.If(tOk, func() {
						kb.StoreF32(zOutAddr, zIdx, outVal)
					})
				})
			}
		}
	}
	return kb.Build()
}

// PrefillGDNConvL2Spec fuses causal depthwise Conv1D (k=4) + SiLU + Q/K L2Norm (16 tokens/WG).
// Grid = (80, ceil(T/16), 1), localX = 128. Uses PrefillGDNConvPushConst.
func PrefillGDNConvL2Spec() rdna4.KernelSpec {
	kb := NewKB("PrefillGDNConvL2", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36})
	smemRed := kb.DeclareSharedF32(8)

	vT0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vT1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vT2 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vCur := kb.DeclareLocal(ir.TF32, kb.CF0)

	wgX := kb.WGIdX()
	tBase := kb.Shl(kb.WGIdY(), kb.C4)
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	ch := kb.IAdd(kb.Shl(wgX, kb.C7), lid)
	chPair := kb.Shr(ch, kb.C1)
	isEvenCh := kb.IEq(kb.BitAnd(ch, kb.C1), kb.C0)
	isOddCh := kb.INe(kb.BitAnd(ch, kb.C1), kb.C0)
	T := kb.ArgU32(4)
	pad := kb.ArgU32(5)
	inIsF16 := kb.INe(kb.BitAnd(pad, kb.C1), kb.C0)
	outIsF16 := kb.INe(kb.BitAnd(pad, kb.C2), kb.C0)

	c5120 := kb.U32(5120)
	c10240 := kb.U32(10240)
	cfEps := kb.F32(1e-6)

	kb.If(kb.ULt(tBase, T), func() {
		inAddr := kb.ArgU64(0)
		outAddr := kb.ArgU64(1)
		histAddr := kb.ArgU64(2)
		wAddr := kb.ArgU64(3)

		loadIn := func(tok ir.Val, dstVar ir.LocalVar) {
			kb.IfElse(inIsF16, func() {
				pk := kb.LoadU32(inAddr, kb.IAdd(kb.IMul(tok, c5120), chPair))
				kb.StoreLocal(dstVar, kb.Select(isOddCh, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk)))
			}, func() {
				kb.StoreLocal(dstVar, kb.LoadF32(inAddr, kb.IAdd(kb.IMul(tok, c10240), ch)))
			})
		}
		storeOut := func(tok, val ir.Val) {
			kb.IfElse(outIsF16, func() {
				v1 := kb.SubgroupShuffleXor(val, kb.C1)
				pk := kb.PackHalf2x16(val, v1)
				kb.If(isEvenCh, func() {
					kb.StoreU32(outAddr, kb.IAdd(kb.IMul(tok, c5120), chPair), pk)
				})
			}, func() {
				kb.StoreF32(outAddr, kb.IAdd(kb.IMul(tok, c10240), ch), val)
			})
		}

		wv := kb.LoadVec4F32(wAddr, ch)
		w0 := kb.Extract(wv, 0)
		w1 := kb.Extract(wv, 1)
		w2 := kb.Extract(wv, 2)
		w3 := kb.Extract(wv, 3)

		kb.IfElse(kb.IEq(tBase, kb.C0), func() {
			kb.StoreLocal(vT0, kb.LoadF32(histAddr, ch))
			kb.StoreLocal(vT1, kb.LoadF32(histAddr, kb.IAdd(c10240, ch)))
			kb.StoreLocal(vT2, kb.LoadF32(histAddr, kb.IAdd(kb.U32(20480), ch)))
		}, func() {
			b0 := kb.ISub(tBase, kb.C3)
			loadIn(b0, vT0)
			loadIn(kb.IAdd(b0, kb.C1), vT1)
			loadIn(kb.IAdd(b0, kb.C2), vT2)
		})

		rem := kb.ISub(T, tBase)
		nTok := kb.Select(kb.ULt(rem, kb.C16), rem, kb.C16)
		needL2 := kb.ULt(wgX, kb.C32)

		kb.ForU32(kb.C0, nTok, kb.C1, func(dt ir.Val) {
			t := kb.IAdd(tBase, dt)
			t0 := kb.LoadLocal(vT0)
			t1 := kb.LoadLocal(vT1)
			t2 := kb.LoadLocal(vT2)
			loadIn(t, vCur)
			t3 := kb.LoadLocal(vCur)
			kb.StoreLocal(vT0, t1)
			kb.StoreLocal(vT1, t2)
			kb.StoreLocal(vT2, t3)

			acc := kb.FMA(w3, t3, kb.FMA(w2, t2, kb.FMA(w1, t1, kb.FMul(w0, t0))))
			val := kb.SiLU(acc)
			kb.IfElse(needL2, func() {
				subSq := kb.SubgroupFAdd(kb.FMul(val, val))
				redOff := kb.Shl(kb.BitAnd(dt, kb.C1), kb.C2)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, kb.IAdd(redOff, subID), subSq) })
				kb.WorkgroupBarrier()
				totSq := kb.FAdd(
					kb.FAdd(kb.LoadShared(smemRed, redOff), kb.LoadShared(smemRed, kb.IAdd(redOff, kb.C1))),
					kb.FAdd(kb.LoadShared(smemRed, kb.IAdd(redOff, kb.C2)), kb.LoadShared(smemRed, kb.IAdd(redOff, kb.C3))),
				)
				invL2 := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(totSq, cfEps)))
				storeOut(t, kb.FMul(val, invL2))
			}, func() {
				storeOut(t, val)
			})
		})
	})
	return kb.Build()
}

// PrefillGDNConvL2F16Spec is the FP16-in/FP16-out 64-tok/WG Conv1D+SiLU+L2Norm kernel.
// Grid = (80, ceil(T/64), 1), localX = 128. Uses PrefillGDNConvPushConst.
func PrefillGDNConvL2F16Spec() rdna4.KernelSpec {
	return BuildPrefillGDNConvL2F16RawSpec()
}

// GDNChunkOutNormS8Spec fuses 2 adjacent V-heads of Stage 3 GDNChunkOutNormF16 + QuantizePerBlock256FP16ToS8.
// Grid = (24, NChunks, 1), localX = 256. Uses GDNChunkPushConst (WAddr=OutS8, BetaAddr=OutSc).
func GDNChunkOutNormS8Spec() rdna4.KernelSpec {
	return BuildGDNChunkOutNormS8RawSpec()
}
