package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// DecodeHCDownSiLUPushConst is the 32-byte kernarg for DecodeHCDownSiLUSpec.
type DecodeHCDownSiLUPushConst struct {
	WAddr uint64
	XAddr uint64
	YAddr uint64
	Rows  uint32 // 320
	Cols  uint32 // 10240
}

// DecodeHCUpMixPushConst is the 40-byte kernarg for DecodeHCUpMixSpec.
type DecodeHCUpMixPushConst struct {
	WUpAddr   uint64 // [10240, 320] Q8_0 SoA
	LoAddr    uint64 // [T, 320] F32
	XNAddr    uint64 // [T, 10240] F32
	XAddr     uint64 // [T, 2560] F32
	XHostAddr uint64 // [T, 2560] F32 (only written when writeHostX=true)
}

// DecodeRouterShDotPushConst is the 40-byte kernarg for DecodeRouterShDotSpec.
type DecodeRouterShDotPushConst struct {
	XAddr         uint64 // [T, 2560] F32
	WRouterAddr   uint64 // [512, 2560] F32
	RouterOutAddr uint64 // [T, 512] F32
	WShDotAddr    uint64 // [2560] F32
	ShDotOutAddr  uint64 // [T] F32
}

// DecodeSharedGateUpPushConst is the 32-byte kernarg for DecodeSharedGateUpSwiGLUSpec.
type DecodeSharedGateUpPushConst struct {
	XAddr        uint64 // [T, 2560] F32
	WShGateAddr  uint64 // [640, 2560] Q8_0 SoA
	WShUpAddr    uint64 // [640, 2560] Q8_0 SoA
	ShHidOutAddr uint64 // [T, 640] F32
}

// DecodeHCDownSiLUSpec computes Y[t, r] = SiLU(0.25 * (W_q8_soa[r] . X[t])) for hc_*_down [320 x 10240].
// Grid = (320, 1, 1), local_size_x = 128.
func DecodeHCDownSiLUSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 28}
	kb := NewKB(fmt.Sprintf("decode_hc_down_silu_t%d", batchT), 128, pcTypes, pcOffs)
	smemRed := kb.DeclareSharedF32(uint32(batchT * 4))

	wAddr := kb.ArgU64(0)
	xAddr := kb.ArgU64(1)
	yAddr := kb.ArgU64(2)
	rows := kb.ArgU32(3)
	cols := kb.ArgU32(4)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c24 := kb.U32(24)
	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	nb64 := kb.U32ToU64(nb)
	rowBytes := kb.IMulU64(nb64, kb.U64(34))
	scaleBytes := kb.IMulU64(nb64, kb.U64(2))

	rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
	qsBase := kb.IAddU64(rowBase, scaleBytes)

	bStart := kb.Shr(lid, kb.C3)    // 0..15
	wInBlk := kb.BitAnd(lid, kb.C7) // 0..7

	initAccs := make([]ir.Val, batchT)
	for t := 0; t < batchT; t++ {
		initAccs[t] = kb.CF0
	}
	var partials []ir.Val
	if batchT <= 2 {
		partials = kb.ForU32AccumN(bStart, nb, kb.C32, initAccs, func(b0 ir.Val, accs []ir.Val) []ir.Val {
			b1 := kb.IAdd(b0, kb.C16)
			idx0 := kb.IAdd(kb.Shl(b0, kb.C3), wInBlk)
			idx1 := kb.IAdd(kb.Shl(b1, kb.C3), wInBlk)
			d0 := kb.UnpackFP16Low(kb.LoadU16(rowBase, b0))
			qW0 := kb.LoadU32(qsBase, idx0)
			d1 := kb.UnpackFP16Low(kb.LoadU16(rowBase, b1))
			qW1 := kb.LoadU32(qsBase, idx1)

			q00 := kb.S32ToF32(kb.BitFieldSExtract(qW0, kb.C0, kb.C8))
			q01 := kb.S32ToF32(kb.BitFieldSExtract(qW0, kb.C8, kb.C8))
			q02 := kb.S32ToF32(kb.BitFieldSExtract(qW0, kb.C16, kb.C8))
			q03 := kb.S32ToF32(kb.BitFieldSExtract(qW0, c24, kb.C8))

			q10 := kb.S32ToF32(kb.BitFieldSExtract(qW1, kb.C0, kb.C8))
			q11 := kb.S32ToF32(kb.BitFieldSExtract(qW1, kb.C8, kb.C8))
			q12 := kb.S32ToF32(kb.BitFieldSExtract(qW1, kb.C16, kb.C8))
			q13 := kb.S32ToF32(kb.BitFieldSExtract(qW1, c24, kb.C8))

			outAccs := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				x0Idx, x1Idx := idx0, idx1
				if t > 0 {
					tOff := kb.IMul(kb.U32(uint32(t)), colsV4)
					x0Idx = kb.IAdd(idx0, tOff)
					x1Idx = kb.IAdd(idx1, tOff)
				}
				xv0 := kb.LoadVec4F32(xAddr, x0Idx)
				xv1 := kb.LoadVec4F32(xAddr, x1Idx)
				bs0 := kb.FMul(q00, kb.Extract(xv0, 0))
				bs0 = kb.FMA(q01, kb.Extract(xv0, 1), bs0)
				bs0 = kb.FMA(q02, kb.Extract(xv0, 2), bs0)
				bs0 = kb.FMA(q03, kb.Extract(xv0, 3), bs0)
				a := kb.FMA(d0, bs0, accs[t])

				bs1 := kb.FMul(q10, kb.Extract(xv1, 0))
				bs1 = kb.FMA(q11, kb.Extract(xv1, 1), bs1)
				bs1 = kb.FMA(q12, kb.Extract(xv1, 2), bs1)
				bs1 = kb.FMA(q13, kb.Extract(xv1, 3), bs1)
				outAccs[t] = kb.FMA(d1, bs1, a)
			}
			return outAccs
		})
	} else {
		partials = kb.ForU32AccumN(bStart, nb, kb.C16, initAccs, func(b ir.Val, accs []ir.Val) []ir.Val {
			d := kb.UnpackFP16Low(kb.LoadU16(rowBase, b))
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			qWord := kb.LoadU32NT(qsBase, idx)
			q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
			q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
			q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
			q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

			outAccs := make([]ir.Val, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.IMul(kb.U32(uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32(xAddr, xIdx)
				bs := kb.FMul(q0, kb.Extract(xv, 0))
				bs = kb.FMA(q1, kb.Extract(xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(xv, 3), bs)
				outAccs[t] = kb.FMA(d, bs, accs[t])
			}
			return outAccs
		})
	}

	for t := 0; t < batchT; t++ {
		subS := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreShared(smemRed, kb.IAdd(kb.U32(uint32(t*4)), subID), subS)
		})
	}
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(lid, kb.C0), func() {
		for t := 0; t < batchT; t++ {
			base := uint32(t * 4)
			s0 := kb.LoadShared(smemRed, kb.U32(base))
			s1 := kb.LoadShared(smemRed, kb.U32(base+1))
			s2 := kb.LoadShared(smemRed, kb.U32(base+2))
			s3 := kb.LoadShared(smemRed, kb.U32(base+3))
			tot := kb.SiLU(kb.FMul(kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3)), kb.CFQuarter))
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.IMul(kb.U32(uint32(t)), rows))
			}
			kb.StoreF32(yAddr, yIdx, tot)
		}
	})
	return kb.Build()
}

// DecodeHCUpMixSpec fuses hc_*_up (10240 x 320 Q8_0 SoA) + HCMixUp directly into X[t, d] (and optionally XHost[t, d]).
// Grid = (640, 1, 1), local_size_x = 128.
func DecodeHCUpMixSpec(batchT int, writeHostX bool) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const D = 2560
	const K = 320
	suffix := ""
	if writeHostX {
		suffix = "_host"
	}
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64}
	pcOffs := []uint32{0, 8, 16, 24, 32}
	kb := NewKB(fmt.Sprintf("decode_hc_up_mix_t%d%s", batchT, suffix), 128, pcTypes, pcOffs)
	smemV4 := kb.DeclareSharedVec4F32(uint32(batchT * (K / 4)))

	vMix := make([]ir.LocalVar, batchT)
	for t := 0; t < batchT; t++ {
		vMix[t] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	wUpAddr := kb.ArgU64(0)
	loAddr := kb.ArgU64(1)
	xnAddr := kb.ArgU64(2)
	xAddr := kb.ArgU64(3)
	xHostAddr := kb.ArgU64(4)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	cD := kb.U32(D)
	c24 := kb.U32(24)
	c128 := kb.U32(128)
	nb := kb.U32(K / 32)
	totalLoV4 := kb.U32(uint32(batchT * (K / 4)))
	rowBytes := kb.U64(uint64(K/32) * 34)
	scaleBytes := kb.U64(uint64(K/32) * 2)

	kb.ForU32(lid, totalLoV4, c128, func(i ir.Val) {
		kb.StoreShared(smemV4, i, kb.LoadVec4F32(loAddr, i))
	})
	kb.WorkgroupBarrier()

	d := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	bLane := kb.Shr(lane, kb.C3)
	wInBlk := kb.BitAnd(lane, kb.C7)
	b1Lane := kb.IAdd(bLane, kb.C4)
	b2Lane := kb.IAdd(bLane, kb.C8)
	b2Ok := kb.ULt(b2Lane, nb)
	b2Safe := kb.Select(b2Ok, b2Lane, kb.C0)
	idx0 := kb.IAdd(kb.Shl(bLane, kb.C3), wInBlk)
	idx1 := kb.IAdd(kb.Shl(b1Lane, kb.C3), wInBlk)
	idx2 := kb.IAdd(kb.Shl(b2Safe, kb.C3), wInBlk)

	kb.ForU32(kb.C0, kb.C4, kb.C1, func(c ir.Val) {
		row := kb.IAdd(kb.IMul(c, cD), d)
		rowBase := kb.IAddU64(wUpAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		qsBase := kb.IAddU64(rowBase, scaleBytes)

		sc0 := kb.UnpackFP16Low(kb.LoadU16(rowBase, bLane))
		qw0 := kb.LoadU32NT(qsBase, idx0)
		sc1 := kb.UnpackFP16Low(kb.LoadU16(rowBase, b1Lane))
		qw1 := kb.LoadU32NT(qsBase, idx1)
		sc2 := kb.Select(b2Ok, kb.UnpackFP16Low(kb.LoadU16(rowBase, b2Safe)), kb.CF0)
		qw2 := kb.LoadU32NT(qsBase, idx2)

		accs := make([]ir.Val, batchT)
		evalBlk := func(sc, qw, idx ir.Val, first bool) {
			q0 := kb.S32ToF32(kb.BitFieldSExtract(qw, kb.C0, kb.C8))
			q1 := kb.S32ToF32(kb.BitFieldSExtract(qw, kb.C8, kb.C8))
			q2 := kb.S32ToF32(kb.BitFieldSExtract(qw, kb.C16, kb.C8))
			q3 := kb.S32ToF32(kb.BitFieldSExtract(qw, c24, kb.C8))
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.U32(uint32(t*(K/4))))
				}
				xv := kb.LoadShared(smemV4, xIdx)
				bs := kb.FMul(q0, kb.Extract(xv, 0))
				bs = kb.FMA(q1, kb.Extract(xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(xv, 3), bs)
				if first {
					accs[t] = kb.FMul(sc, bs)
				} else {
					accs[t] = kb.FMA(sc, bs, accs[t])
				}
			}
		}
		evalBlk(sc0, qw0, idx0, true)
		evalBlk(sc1, qw1, idx1, false)
		evalBlk(sc2, qw2, idx2, false)

		for t := 0; t < batchT; t++ {
			upVal := kb.SubgroupFAdd(accs[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				xnIdx := kb.IAdd(kb.U32(uint32(t)*10240), row)
				xnVal := kb.LoadF32(xnAddr, xnIdx)
				kb.StoreLocal(vMix[t], kb.FMA(xnVal, kb.Sigmoid(upVal), kb.LoadLocal(vMix[t])))
			})
		}
	})

	kb.If(kb.IEq(lane, kb.C0), func() {
		for t := 0; t < batchT; t++ {
			xIdx := d
			if t > 0 {
				xIdx = kb.IAdd(d, kb.U32(uint32(t)*D))
			}
			res := kb.FMul(kb.LoadLocal(vMix[t]), kb.CFQuarter)
			kb.StoreF32(xAddr, xIdx, res)
			if writeHostX {
				kb.StoreF32(xHostAddr, xIdx, res, ir.MemSystemScope)
			}
		}
	})
	return kb.Build()
}

// DecodeRouterShDotSpec computes Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32).
// Grid = (512, 1, 1), local_size_x = 64.
func DecodeRouterShDotSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const D = 2560
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64}
	pcOffs := []uint32{0, 8, 16, 24, 32}
	kb := NewKB(fmt.Sprintf("decode_router_shdot_t%d", batchT), 64, pcTypes, pcOffs)
	smemRed := kb.DeclareSharedF32(uint32(batchT * 4))

	vShAcc := make([]ir.LocalVar, batchT)
	for t := 0; t < batchT; t++ {
		vShAcc[t] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	xAddr := kb.ArgU64(0)
	wRouterAddr := kb.ArgU64(1)
	routerAddr := kb.ArgU64(2)
	wShAddr := kb.ArgU64(3)
	shDotAddr := kb.ArgU64(4)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c64 := kb.U32(64)
	c128 := kb.U32(128)
	colsV4 := kb.U32(D / 4)
	wRowBase := kb.IAddU64(wRouterAddr, kb.IMulU64(kb.U32ToU64(row), kb.U64(uint64(D)*4)))
	isShWG := kb.IEq(row, kb.C0)

	initAccs := make([]ir.Val, batchT)
	for t := 0; t < batchT; t++ {
		initAccs[t] = kb.CF0
	}
	partials := kb.ForU32AccumN(lid, colsV4, c128, initAccs, func(iv0 ir.Val, accs []ir.Val) []ir.Val {
		iv1 := kb.IAdd(iv0, c64)
		wv0 := kb.LoadVec4F32NT(wRowBase, iv0)
		wv1 := kb.LoadVec4F32NT(wRowBase, iv1)
		f00, f01, f02, f03 := kb.Extract(wv0, 0), kb.Extract(wv0, 1), kb.Extract(wv0, 2), kb.Extract(wv0, 3)
		f10, f11, f12, f13 := kb.Extract(wv1, 0), kb.Extract(wv1, 1), kb.Extract(wv1, 2), kb.Extract(wv1, 3)

		outAccs := make([]ir.Val, batchT)
		for t := 0; t < batchT; t++ {
			x0Idx, x1Idx := iv0, iv1
			if t > 0 {
				tOff := kb.U32(uint32(t * (D / 4)))
				x0Idx = kb.IAdd(iv0, tOff)
				x1Idx = kb.IAdd(iv1, tOff)
			}
			xv0 := kb.LoadVec4F32(xAddr, x0Idx)
			xv1 := kb.LoadVec4F32(xAddr, x1Idx)
			a := kb.FMA(f00, kb.Extract(xv0, 0), accs[t])
			a = kb.FMA(f01, kb.Extract(xv0, 1), a)
			a = kb.FMA(f02, kb.Extract(xv0, 2), a)
			a = kb.FMA(f03, kb.Extract(xv0, 3), a)
			a = kb.FMA(f10, kb.Extract(xv1, 0), a)
			a = kb.FMA(f11, kb.Extract(xv1, 1), a)
			a = kb.FMA(f12, kb.Extract(xv1, 2), a)
			outAccs[t] = kb.FMA(f13, kb.Extract(xv1, 3), a)
		}
		kb.If(isShWG, func() {
			ws0 := kb.LoadVec4F32(wShAddr, iv0)
			ws1 := kb.LoadVec4F32(wShAddr, iv1)
			s00, s01, s02, s03 := kb.Extract(ws0, 0), kb.Extract(ws0, 1), kb.Extract(ws0, 2), kb.Extract(ws0, 3)
			s10, s11, s12, s13 := kb.Extract(ws1, 0), kb.Extract(ws1, 1), kb.Extract(ws1, 2), kb.Extract(ws1, 3)
			for t := 0; t < batchT; t++ {
				x0Idx, x1Idx := iv0, iv1
				if t > 0 {
					tOff := kb.U32(uint32(t * (D / 4)))
					x0Idx = kb.IAdd(iv0, tOff)
					x1Idx = kb.IAdd(iv1, tOff)
				}
				xv0 := kb.LoadVec4F32(xAddr, x0Idx)
				xv1 := kb.LoadVec4F32(xAddr, x1Idx)
				a := kb.FMA(s00, kb.Extract(xv0, 0), kb.LoadLocal(vShAcc[t]))
				a = kb.FMA(s01, kb.Extract(xv0, 1), a)
				a = kb.FMA(s02, kb.Extract(xv0, 2), a)
				a = kb.FMA(s03, kb.Extract(xv0, 3), a)
				a = kb.FMA(s10, kb.Extract(xv1, 0), a)
				a = kb.FMA(s11, kb.Extract(xv1, 1), a)
				a = kb.FMA(s12, kb.Extract(xv1, 2), a)
				a = kb.FMA(s13, kb.Extract(xv1, 3), a)
				kb.StoreLocal(vShAcc[t], a)
			}
		})
		return outAccs
	})

	for t := 0; t < batchT; t++ {
		subS := kb.SubgroupFAdd(partials[t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreShared(smemRed, kb.IAdd(kb.U32(uint32(t*2)), subID), subS)
		})
	}
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(lid, kb.C0), func() {
		for t := 0; t < batchT; t++ {
			s0 := kb.LoadShared(smemRed, kb.U32(uint32(t*2)))
			s1 := kb.LoadShared(smemRed, kb.U32(uint32(t*2+1)))
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.U32(uint32(t)*512))
			}
			kb.StoreF32(routerAddr, yIdx, kb.FAdd(s0, s1))
		}
	})
	kb.If(isShWG, func() {
		shOff := uint32(batchT * 2)
		for t := 0; t < batchT; t++ {
			subS := kb.SubgroupFAdd(kb.LoadLocal(vShAcc[t]))
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreShared(smemRed, kb.IAdd(kb.U32(shOff+uint32(t*2)), subID), subS)
			})
		}
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				s0 := kb.LoadShared(smemRed, kb.U32(shOff+uint32(t*2)))
				s1 := kb.LoadShared(smemRed, kb.U32(shOff+uint32(t*2+1)))
				kb.StoreF32(shDotAddr, kb.U32(uint32(t)), kb.FAdd(s0, s1))
			}
		})
	})
	return kb.Build()
}

// DecodeSharedGateUpSwiGLUSpec fuses SharedGate + SharedUp + SwiGLU (640 x 2560 Q8_0 SoA -> scShHid).
// Grid = (160, 1, 1), local_size_x = 128.
func DecodeSharedGateUpSwiGLUSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const D = 2560
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64}
	pcOffs := []uint32{0, 8, 16, 24}
	kb := NewKB(fmt.Sprintf("decode_shared_gate_up_swiglu_t%d", batchT), 128, pcTypes, pcOffs)
	smemV4 := kb.DeclareSharedVec4F32(uint32(batchT * 64))

	xAddr := kb.ArgU64(0)
	wShGateAddr := kb.ArgU64(1)
	wShUpAddr := kb.ArgU64(2)
	shHidAddr := kb.ArgU64(3)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c10 := kb.U32(10)
	c24 := kb.U32(24)
	c63 := kb.U32(63)
	c128 := kb.U32(128)
	colsV4 := kb.U32(D / 4)
	tileV4Total := kb.U32(uint32(batchT * 64))
	rowBytesQ8 := kb.U64(uint64(D/32) * 34)
	scaleBytesQ8 := kb.U64(uint64(D/32) * 2)

	row := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	rOff := kb.IMulU64(kb.U32ToU64(row), rowBytesQ8)
	gBase := kb.IAddU64(wShGateAddr, rOff)
	uBase := kb.IAddU64(wShUpAddr, rOff)
	gQs := kb.IAddU64(gBase, scaleBytesQ8)
	uQs := kb.IAddU64(uBase, scaleBytesQ8)

	bLane := kb.Shr(lane, kb.C3)
	wInBlk := kb.BitAnd(lane, kb.C7)

	initAccs := make([]ir.Val, 2*batchT)
	for i := range initAccs {
		initAccs[i] = kb.CF0
	}
	partials := kb.ForU32AccumN(kb.C0, c10, kb.C1, initAccs, func(tile ir.Val, accs []ir.Val) []ir.Val {
		tileBaseV4 := kb.Shl(tile, kb.C6)
		tileBaseB := kb.Shl(tile, kb.C3)
		kb.ForU32(lid, tileV4Total, c128, func(idx ir.Val) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gIdx := kb.IAdd(kb.IAdd(kb.IMul(t, colsV4), tileBaseV4), j)
			kb.StoreShared(smemV4, idx, kb.LoadVec4F32(xAddr, gIdx))
		})
		kb.WorkgroupBarrier()

		cur := make([]ir.Val, 2*batchT)
		copy(cur, accs)
		for bStep := uint32(0); bStep < 2; bStep++ {
			locB := bLane
			if bStep == 1 {
				locB = kb.IAdd(bLane, kb.C4)
			}
			b := kb.IAdd(tileBaseB, locB)
			locIdx := kb.IAdd(kb.Shl(locB, kb.C3), wInBlk)
			gIdx := kb.IAdd(tileBaseV4, locIdx)

			dg := kb.UnpackFP16Low(kb.LoadU16(gBase, b))
			du := kb.UnpackFP16Low(kb.LoadU16(uBase, b))
			gw := kb.LoadU32(gQs, gIdx)
			uw := kb.LoadU32(uQs, gIdx)
			gq0 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C0, kb.C8))
			gq1 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C8, kb.C8))
			gq2 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C16, kb.C8))
			gq3 := kb.S32ToF32(kb.BitFieldSExtract(gw, c24, kb.C8))
			uq0 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C0, kb.C8))
			uq1 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C8, kb.C8))
			uq2 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C16, kb.C8))
			uq3 := kb.S32ToF32(kb.BitFieldSExtract(uw, c24, kb.C8))

			for t := 0; t < batchT; t++ {
				sIdx := locIdx
				if t > 0 {
					sIdx = kb.IAdd(locIdx, kb.U32(uint32(t*64)))
				}
				xv := kb.LoadShared(smemV4, sIdx)
				x0 := kb.Extract(xv, 0)
				x1 := kb.Extract(xv, 1)
				x2 := kb.Extract(xv, 2)
				x3 := kb.Extract(xv, 3)

				gs := kb.FMul(gq0, x0)
				gs = kb.FMA(gq1, x1, gs)
				gs = kb.FMA(gq2, x2, gs)
				gs = kb.FMA(gq3, x3, gs)
				cur[t] = kb.FMA(dg, gs, cur[t])

				us := kb.FMul(uq0, x0)
				us = kb.FMA(uq1, x1, us)
				us = kb.FMA(uq2, x2, us)
				us = kb.FMA(uq3, x3, us)
				cur[batchT+t] = kb.FMA(du, us, cur[batchT+t])
			}
		}
		kb.WorkgroupBarrier()
		return cur
	})

	for t := 0; t < batchT; t++ {
		gSum := kb.SubgroupFAdd(partials[t])
		uSum := kb.SubgroupFAdd(partials[batchT+t])
		kb.If(kb.IEq(lane, kb.C0), func() {
			yIdx := row
			if t > 0 {
				yIdx = kb.IAdd(row, kb.U32(uint32(t)*640))
			}
			kb.StoreF32(shHidAddr, yIdx, kb.FMul(kb.SiLU(gSum), uSum))
		})
	}
	return kb.Build()
}
