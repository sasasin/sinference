package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// HCWriteNormBatchPushConst extends HCWriteNormPushConst with dynamic ESPFlagAddr and optional CPUMiss add.
type HCWriteNormBatchPushConst struct {
	RAddr       uint64  // [T, 4, 2560] F32
	XNAddr      uint64  // [T, 4, 2560] F32
	NormWAddr   uint64  // [4, 2560] F32
	PrevOutAddr uint64  // [T, 2560] F32
	PrevInjAddr uint64  // [T, 4] F32
	ESPDirAddr  uint64  // [2560] F32 unit vector
	ESPFlagAddr uint64  // [1] uint32 (0=off, 1=project, 2=add)
	D           uint32  // 2560
	HasPrev     uint32  // bit 0: flush PrevOut; bit 1: add CPUMissAddr; bit 2: dynamic check MoEHdrAddr[3]!=0
	DoNorm      uint32  // 0 or 1
	ESPScale    float32
	CPUMissAddr uint64  // optional [T, 2560] F32 CPU miss buffer
	MoEHdrAddr  uint64  // optional [16] u32 MegaMoEHeader
}

// HCWriteNormBatchSpec runs Grid = (4, T, 1), local_size_x = 256.
func HCWriteNormBatchSpec() rdna4.KernelSpec {
	return BuildHCWriteNormBatchRawSpec()
}

func hcWriteNormBatchIRUnused() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32,
		ArgTypeU64, ArgTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68, 72, 80}
	kb := NewKB("hc_write_norm_batch", 256, pcTypes, pcOffs)
	smem := kb.DeclareSharedF32(8)
	vAddMiss := kb.DeclareLocal(ir.TU32, kb.C0)

	c := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	rAddr := kb.ArgU64(0)
	xnAddr := kb.ArgU64(1)
	nwAddr := kb.ArgU64(2)
	prevOutAddr := kb.ArgU64(3)
	prevInjAddr := kb.ArgU64(4)
	espDirAddr := kb.ArgU64(5)
	espFlagAddr := kb.ArgU64(6)

	D := kb.ArgU32(7)
	hasPrev := kb.ArgU32(8)
	doNorm := kb.ArgU32(9)
	espScale := kb.ArgF32(10)
	cpuMissAddr := kb.ArgU64(11)
	moeHdrAddr := kb.ArgU64(12)

	c256 := kb.U32(256)
	cf2 := kb.F32(2.0)
	cfEps := kb.F32(1e-6)
	dV4 := kb.Shr(D, kb.C2)
	hcdV4 := kb.Shl(dV4, kb.C2)
	nwOffV4 := kb.IMul(c, dV4)
	tokROffV4 := kb.IAdd(kb.IMul(tok, hcdV4), nwOffV4)
	tokPOffV4 := kb.IMul(tok, dV4)
	tokInjIdx := kb.IAdd(kb.Shl(tok, kb.C2), c)

	wgSum := func(val ir.Val) ir.Val {
		s := kb.SubgroupFAdd(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smem, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadShared(smem, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FAdd(tot, kb.LoadShared(smem, kb.U32(i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}

	kb.If(kb.INe(kb.BitAnd(hasPrev, kb.C1), kb.C0), func() {
		inj := kb.LoadF32(prevInjAddr, tokInjIdx)
		sc := kb.FMul(cf2, kb.Sigmoid(kb.FMul(inj, kb.CFQuarter)))
		kb.StoreLocal(vAddMiss, kb.Select(kb.INe(kb.BitAnd(hasPrev, kb.C2), kb.C0), kb.C1, kb.C0))
		kb.If(kb.INe(kb.BitAnd(hasPrev, kb.C4), kb.C0), func() {
			mc := kb.LoadU32(moeHdrAddr, kb.C3)
			kb.StoreLocal(vAddMiss, kb.Select(kb.INe(mc, kb.C0), kb.C1, kb.C0))
		})
		addMiss := kb.INe(kb.LoadLocal(vAddMiss), kb.C0)
		kb.IfElse(addMiss, func() {
			kb.ForU32(lid, dV4, c256, func(d ir.Val) {
				idx := kb.IAdd(tokROffV4, d)
				pIdx := kb.IAdd(tokPOffV4, d)
				rv := kb.LoadVec4F32(rAddr, idx)
				pv0 := kb.LoadVec4F32(prevOutAddr, pIdx)
				mv := kb.LoadVec4F32(cpuMissAddr, pIdx, ir.MemSystemScope)
				o0 := kb.FMA(kb.FAdd(kb.Extract(pv0, 0), kb.Extract(mv, 0)), sc, kb.Extract(rv, 0))
				o1 := kb.FMA(kb.FAdd(kb.Extract(pv0, 1), kb.Extract(mv, 1)), sc, kb.Extract(rv, 1))
				o2 := kb.FMA(kb.FAdd(kb.Extract(pv0, 2), kb.Extract(mv, 2)), sc, kb.Extract(rv, 2))
				o3 := kb.FMA(kb.FAdd(kb.Extract(pv0, 3), kb.Extract(mv, 3)), sc, kb.Extract(rv, 3))
				kb.StoreVec4F32(rAddr, idx, kb.ConstructVec4F32(o0, o1, o2, o3))
			})
		}, func() {
			kb.ForU32(lid, dV4, c256, func(d ir.Val) {
				idx := kb.IAdd(tokROffV4, d)
				rv := kb.LoadVec4F32(rAddr, idx)
				pv := kb.LoadVec4F32(prevOutAddr, kb.IAdd(tokPOffV4, d))
				o0 := kb.FMA(kb.Extract(pv, 0), sc, kb.Extract(rv, 0))
				o1 := kb.FMA(kb.Extract(pv, 1), sc, kb.Extract(rv, 1))
				o2 := kb.FMA(kb.Extract(pv, 2), sc, kb.Extract(rv, 2))
				o3 := kb.FMA(kb.Extract(pv, 3), sc, kb.Extract(rv, 3))
				kb.StoreVec4F32(rAddr, idx, kb.ConstructVec4F32(o0, o1, o2, o3))
			})
		})
	})

	kb.If(kb.INe(kb.F32ToU32Bits(espScale), kb.C0), func() {
		espFlag := kb.LoadU32(espFlagAddr, kb.C0)
		kb.If(kb.INe(espFlag, kb.C0), func() {
			partDot := kb.ForU32Accum(lid, dV4, c256, kb.CF0, func(d, acc ir.Val) ir.Val {
				rv := kb.LoadVec4F32(rAddr, kb.IAdd(tokROffV4, d))
				vv := kb.LoadVec4F32(espDirAddr, d)
				a := kb.FMA(kb.Extract(rv, 0), kb.Extract(vv, 0), acc)
				a = kb.FMA(kb.Extract(rv, 1), kb.Extract(vv, 1), a)
				a = kb.FMA(kb.Extract(rv, 2), kb.Extract(vv, 2), a)
				return kb.FMA(kb.Extract(rv, 3), kb.Extract(vv, 3), a)
			})
			dot := wgSum(partDot)
			projCoeff := kb.FMul(espScale, dot)
			addCoeff := kb.FSub(kb.CF0, espScale)
			coeff := kb.Select(kb.IEq(espFlag, kb.C2), addCoeff, projCoeff)
			kb.ForU32(lid, dV4, c256, func(d ir.Val) {
				idx := kb.IAdd(tokROffV4, d)
				rv := kb.LoadVec4F32(rAddr, idx)
				vv := kb.LoadVec4F32(espDirAddr, d)
				o0 := kb.FSub(kb.Extract(rv, 0), kb.FMul(coeff, kb.Extract(vv, 0)))
				o1 := kb.FSub(kb.Extract(rv, 1), kb.FMul(coeff, kb.Extract(vv, 1)))
				o2 := kb.FSub(kb.Extract(rv, 2), kb.FMul(coeff, kb.Extract(vv, 2)))
				o3 := kb.FSub(kb.Extract(rv, 3), kb.FMul(coeff, kb.Extract(vv, 3)))
				kb.StoreVec4F32(rAddr, idx, kb.ConstructVec4F32(o0, o1, o2, o3))
			})
		})
	})

	kb.If(kb.INe(doNorm, kb.C0), func() {
		partSq := kb.ForU32Accum(lid, dV4, c256, kb.CF0, func(d, acc ir.Val) ir.Val {
			rv := kb.LoadVec4F32(rAddr, kb.IAdd(tokROffV4, d))
			x0, x1, x2, x3 := kb.Extract(rv, 0), kb.Extract(rv, 1), kb.Extract(rv, 2), kb.Extract(rv, 3)
			a := kb.FMA(x0, x0, acc)
			a = kb.FMA(x1, x1, a)
			a = kb.FMA(x2, x2, a)
			return kb.FMA(x3, x3, a)
		})
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(wgSum(partSq), kb.U32ToF32(D)), cfEps)))
		kb.ForU32(lid, dV4, c256, func(d ir.Val) {
			idx := kb.IAdd(tokROffV4, d)
			rv := kb.LoadVec4F32(rAddr, idx)
			wv := kb.LoadVec4F32(nwAddr, kb.IAdd(nwOffV4, d))
			o0 := kb.FMul(kb.FMul(kb.Extract(rv, 0), kb.Extract(wv, 0)), rs)
			o1 := kb.FMul(kb.FMul(kb.Extract(rv, 1), kb.Extract(wv, 1)), rs)
			o2 := kb.FMul(kb.FMul(kb.Extract(rv, 2), kb.Extract(wv, 2)), rs)
			o3 := kb.FMul(kb.FMul(kb.Extract(rv, 3), kb.Extract(wv, 3)), rs)
			kb.StoreVec4F32(xnAddr, idx, kb.ConstructVec4F32(o0, o1, o2, o3))
		})
	})
	return kb.Build()
}

// HCMixUpBatchSpec computes C[t, d] = 0.25 * sum_{c=0..3} A[t, c*D+d] * sigmoid(B[t, c*D+d]).
// Grid = (ceil(D/128), T, 1), local_size_x = 128.
func HCMixUpBatchSpec() rdna4.KernelSpec {
	kb := NewKB("hc_mix_up_batch", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeF32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	d := kb.GIdX()
	tok := kb.WGIdY()
	D := kb.ArgU32(3)
	kb.If(kb.ULt(d, D), func() {
		xnBuf := kb.ArgU64(0)
		upBuf := kb.ArgU64(1)
		xBuf := kb.ArgU64(2)
		hcd := kb.Shl(D, kb.C2)
		tBase := kb.IMul(tok, hcd)
		acc := kb.CF0
		for c := uint32(0); c < 4; c++ {
			idx := kb.IAdd(tBase, kb.IAdd(kb.IMul(kb.U32(c), D), d))
			acc = kb.FMA(kb.LoadF32(xnBuf, idx), kb.Sigmoid(kb.LoadF32(upBuf, idx)), acc)
		}
		kb.StoreF32(xBuf, kb.IAdd(kb.IMul(tok, D), d), kb.FMul(acc, kb.CFQuarter))
	})
	return kb.Build()
}

// GDNConvBatchPushConst is for GDNConvBatchSpec, GDNConvCommitSpec, and GDNConvL2BatchSpec.
type GDNConvBatchPushConst struct {
	QKVInAddr  uint64 // [T, 10240] F32 raw qkv
	QKVOutAddr uint64 // [T, 10240] F32 conv+silu output
	HistAddr   uint64 // [3, 10240] F32 history [t-3, t-2, t-1]
	WeightAddr uint64 // [10240, 4] F32 ssm_conv1d
	Channels   uint32 // 10240
	BatchT     uint32 // T (or acceptedK for Commit)
	UpdateHist uint32 // 1 = update HistAddr in-place, 0 = deferred commit
	Pad        uint32
}

// GDNConvBatchSpec computes causal 4-tap depthwise Conv1D + SiLU for T tokens in 1 dispatch.
// Grid = (10240/128, 1, 1), local_size_x = 128.
func GDNConvBatchSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKB("gdn_conv_batch", 128, pcTypes, pcOffs)
	kb.EnableDirectUserSGPR()
	vH0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vH1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vH2 := kb.DeclareLocal(ir.TF32, kb.CF0)

	ch := kb.GIdX()
	C := kb.ArgU32(4)
	T := kb.ArgU32(5)
	upd := kb.ArgU32(6)

	kb.If(kb.ULt(ch, C), func() {
		inBuf := kb.ArgU64(0)
		outBuf := kb.ArgU64(1)
		histBuf := kb.ArgU64(2)
		wBuf := kb.ArgU64(3)

		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		kb.StoreLocal(vH0, kb.LoadF32(histBuf, i0))
		kb.StoreLocal(vH1, kb.LoadF32(histBuf, i1))
		kb.StoreLocal(vH2, kb.LoadF32(histBuf, i2))

		wb := kb.Shl(ch, kb.C2)
		w0 := kb.LoadF32(wBuf, wb)
		w1 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1))
		w2 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2))
		w3 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3))

		kb.ForU32(kb.C0, T, kb.C1, func(t ir.Val) {
			idx := kb.IAdd(kb.IMul(t, C), ch)
			x := kb.LoadF32(inBuf, idx)
			h0 := kb.LoadLocal(vH0)
			h1 := kb.LoadLocal(vH1)
			h2 := kb.LoadLocal(vH2)

			v := kb.FMul(w0, h0)
			v = kb.FMA(w1, h1, v)
			v = kb.FMA(w2, h2, v)
			v = kb.FMA(w3, x, v)
			kb.StoreF32(outBuf, idx, kb.SiLU(v))

			kb.StoreLocal(vH0, h1)
			kb.StoreLocal(vH1, h2)
			kb.StoreLocal(vH2, x)
		})

		kb.If(kb.INe(upd, kb.C0), func() {
			kb.StoreF32(histBuf, i0, kb.LoadLocal(vH0))
			kb.StoreF32(histBuf, i1, kb.LoadLocal(vH1))
			kb.StoreF32(histBuf, i2, kb.LoadLocal(vH2))
		})
	})
	return kb.Build()
}

// GDNConvCommitSpec shifts HistAddr by BatchT=acceptedK tokens from QKVInAddr[0..acceptedK-1].
// Grid = (10240/128, 1, 1), local_size_x = 128.
func GDNConvCommitSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKB("gdn_conv_commit", 128, pcTypes, pcOffs)
	vH0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vH1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vH2 := kb.DeclareLocal(ir.TF32, kb.CF0)

	ch := kb.GIdX()
	C := kb.ArgU32(4)
	K := kb.ArgU32(5)

	kb.If(kb.ULt(ch, C), func() {
		inBuf := kb.ArgU64(0)
		histBuf := kb.ArgU64(2)
		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		kb.StoreLocal(vH0, kb.LoadF32(histBuf, i0))
		kb.StoreLocal(vH1, kb.LoadF32(histBuf, i1))
		kb.StoreLocal(vH2, kb.LoadF32(histBuf, i2))

		kb.ForU32(kb.C0, K, kb.C1, func(t ir.Val) {
			x := kb.LoadF32(inBuf, kb.IAdd(kb.IMul(t, C), ch))
			h1 := kb.LoadLocal(vH1)
			h2 := kb.LoadLocal(vH2)
			kb.StoreLocal(vH0, h1)
			kb.StoreLocal(vH1, h2)
			kb.StoreLocal(vH2, x)
		})

		kb.StoreF32(histBuf, i0, kb.LoadLocal(vH0))
		kb.StoreF32(histBuf, i1, kb.LoadLocal(vH1))
		kb.StoreF32(histBuf, i2, kb.LoadLocal(vH2))
	})
	return kb.Build()
}

// GDNConvL2BatchSpec fuses GDNConvBatch (10240 ch) + GDNL2NormBatch (32 Q/K heads) into one dispatch.
// Grid = (80, 1, 1), local_size_x = 128.
func GDNConvL2BatchSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKB("gdn_conv_l2_batch", 128, pcTypes, pcOffs)
	kb.EnableDirectUserSGPR()
	smemRed := kb.DeclareSharedF32(4)
	vH0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vH1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vH2 := kb.DeclareLocal(ir.TF32, kb.CF0)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	ch := kb.IAdd(kb.Shl(wg, kb.C7), lid)

	C := kb.ArgU32(4)
	T := kb.ArgU32(5)
	upd := kb.ArgU32(6)

	wgBase := kb.Shl(wg, kb.C7)
	kb.If(kb.ULt(wgBase, C), func() {
		inBuf := kb.ArgU64(0)
		outBuf := kb.ArgU64(1)
		histBuf := kb.ArgU64(2)
		wBuf := kb.ArgU64(3)
		cfEps := kb.F32(1e-6)
		inRange := kb.ULt(ch, C)

		vW0 := kb.DeclareLocal(ir.TF32, kb.CF0)
		vW1 := kb.DeclareLocal(ir.TF32, kb.CF0)
		vW2 := kb.DeclareLocal(ir.TF32, kb.CF0)
		vW3 := kb.DeclareLocal(ir.TF32, kb.CF0)
		vX := kb.DeclareLocal(ir.TF32, kb.CF0)

		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		wb := kb.Shl(ch, kb.C2)
		kb.If(inRange, func() {
			kb.StoreLocal(vH0, kb.LoadF32(histBuf, i0))
			kb.StoreLocal(vH1, kb.LoadF32(histBuf, i1))
			kb.StoreLocal(vH2, kb.LoadF32(histBuf, i2))
			kb.StoreLocal(vW0, kb.LoadF32(wBuf, wb))
			kb.StoreLocal(vW1, kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1)))
			kb.StoreLocal(vW2, kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2)))
			kb.StoreLocal(vW3, kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3)))
		})
		w0 := kb.LoadLocal(vW0)
		w1 := kb.LoadLocal(vW1)
		w2 := kb.LoadLocal(vW2)
		w3 := kb.LoadLocal(vW3)
		isQK := kb.ULt(wg, kb.C32)

		kb.ForU32(kb.C0, T, kb.C1, func(t ir.Val) {
			idx := kb.IAdd(kb.IMul(t, C), ch)
			kb.StoreLocal(vX, kb.CF0)
			kb.If(inRange, func() {
				kb.StoreLocal(vX, kb.LoadF32(inBuf, idx))
			})
			x := kb.LoadLocal(vX)
			h0 := kb.LoadLocal(vH0)
			h1 := kb.LoadLocal(vH1)
			h2 := kb.LoadLocal(vH2)

			v := kb.FMul(w0, h0)
			v = kb.FMA(w1, h1, v)
			v = kb.FMA(w2, h2, v)
			v = kb.FMA(w3, x, v)
			sv := kb.Select(inRange, kb.SiLU(v), kb.CF0)

			kb.IfElse(isQK, func() {
				sq := kb.SubgroupFAdd(kb.FMul(sv, sv))
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, sq) })
				kb.WorkgroupBarrier()
				tot := kb.FAdd(
					kb.FAdd(kb.LoadShared(smemRed, kb.C0), kb.LoadShared(smemRed, kb.C1)),
					kb.FAdd(kb.LoadShared(smemRed, kb.C2), kb.LoadShared(smemRed, kb.C3)),
				)
				inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(tot, cfEps)))
				kb.If(inRange, func() {
					kb.StoreF32(outBuf, idx, kb.FMul(sv, inv))
				})
				kb.WorkgroupBarrier()
			}, func() {
				kb.If(inRange, func() {
					kb.StoreF32(outBuf, idx, sv)
				})
			})

			kb.StoreLocal(vH0, h1)
			kb.StoreLocal(vH1, h2)
			kb.StoreLocal(vH2, x)
		})

		kb.If(kb.LogAnd(inRange, kb.INe(upd, kb.C0)), func() {
			kb.StoreF32(histBuf, i0, kb.LoadLocal(vH0))
			kb.StoreF32(histBuf, i1, kb.LoadLocal(vH1))
			kb.StoreF32(histBuf, i2, kb.LoadLocal(vH2))
		})
	})
	return kb.Build()
}

// GDNL2NormBatchSpec normalizes 32 heads x T tokens at QKVOutAddr[t*10240 + h*128 ..].
// Grid = (32, T, 1), local_size_x = 128.
func GDNL2NormBatchSpec() rdna4.KernelSpec {
	kb := NewKB("gdn_l2_norm_batch", 128,
		[]uint32{ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 12})
	kb.EnableDirectUserSGPR()
	smem := kb.DeclareSharedF32(4)

	h := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	buf := kb.ArgU64(0)
	idx := kb.IAdd(kb.IMul(tok, kb.U32(10240)), kb.IAdd(kb.Shl(h, kb.C7), lid))
	v := kb.LoadF32(buf, idx)
	sq := kb.SubgroupFAdd(kb.FMul(v, v))
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smem, subID, sq) })
	kb.WorkgroupBarrier()
	tot := kb.FAdd(
		kb.FAdd(kb.LoadShared(smem, kb.C0), kb.LoadShared(smem, kb.C1)),
		kb.FAdd(kb.LoadShared(smem, kb.C2), kb.LoadShared(smem, kb.C3)),
	)
	inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(tot, kb.F32(1e-6))))
	kb.StoreF32(buf, idx, kb.FMul(v, inv))
	return kb.Build()
}

// GDNRecurrenceBatchPushConst is for GDNRecurrenceBatchSpec & GDNStateCommitSpec.
type GDNRecurrenceBatchPushConst struct {
	QKVAddr       uint64 // [T, 10240] F32
	ZAddr         uint64 // [T, 6144] F32
	AlphaAddr     uint64 // [T, 48] F32
	BetaAddr      uint64 // [T, 48] F32
	DtBiasAddr    uint64 // [48] F32
	SSMAAdr       uint64 // [48] F32
	NormWAddr     uint64 // [128] F32
	StateAddr     uint64 // [48, 128, 128] F32 committed state
	WorkStateAddr uint64 // [48, 128, 128] F32 scratch state
	LogAddr       uint64 // [T, 48, 257] F32
	OutAddr       uint64 // [T, 6144] F32
	BatchT        uint32 // T (or acceptedK for Commit)
	CommitMode    uint32 // 1 = write directly into StateAddr, 0 = read-only StateAddr + log
}

// GDNRecurrenceBatchSpec executes all 48 value heads across T tokens causally in ONE dispatch.
// Register-resident 512-thread design (48 WGs x 512 threads = 4 ki-strips x 128 vi).
func GDNRecurrenceBatchSpec() rdna4.KernelSpec {
	return BuildGDNRecurrenceBatchRawSpec()
}

// GDNConvRecurrenceBatchPushConst is the 112-byte kernarg for fused GDNConvL2 + GDNRecurrenceBatch.
// HistAddr is read-only inside the kernel so there is no cross-WG race; commit-mode callers
// run GDNConvCommitSpec in parallel with ssmOut after this dispatch completes.
type GDNConvRecurrenceBatchPushConst struct {
	QKVInAddr  uint64 // 0x00: [T, 10240] F32 (raw pre-conv QKV)
	ZAddr      uint64 // 0x08: [T, 6144] F32
	AlphaAddr  uint64 // 0x10: [T, 48] F32
	BetaAddr   uint64 // 0x18: [T, 48] F32
	DtBiasAddr uint64 // 0x20: [48] F32
	SSMAAdr    uint64 // 0x28: [48] F32
	NormWAddr  uint64 // 0x30: [128] F32
	StateAddr  uint64 // 0x38: [48, 128, 128] F32
	HistAddr   uint64 // 0x40: [3, 10240] F32 (READ-ONLY)
	ConvWAddr  uint64 // 0x48: [10240, 4] F32
	LogAddr    uint64 // 0x50: [T, 48, 257] F32
	OutAddr    uint64 // 0x58: [T, 6144] F32
	BatchT     uint32 // 0x60: T
	CommitMode uint32 // 0x64: 1 = write StateAddr, 0 = read-only StateAddr + log
	Pad0       uint32 // 0x68
	Pad1       uint32 // 0x6C
}

// GDNConvRecurrenceBatchSpec fuses GDNConvL2Batch (Conv1D + SiLU + Q/K L2Norm) and
// GDNRecurrenceBatch into a single 48-WG dispatch with 3 barriers/token.
func GDNConvRecurrenceBatchSpec() rdna4.KernelSpec {
	return BuildGDNConvRecurrenceBatchRawSpec()
}

func gdnRecurrenceBatchIRUnused() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92}
	kb := NewKB("gdn_recurrence_batch", 512, pcTypes, pcOffs)
	smemQ := kb.DeclareSharedF32(128)
	smemK := kb.DeclareSharedF32(128)
	smemStrip := kb.DeclareSharedF32(512)
	smemRed := kb.DeclareSharedF32(4)

	var vS [32]ir.LocalVar
	for j := 0; j < 32; j++ {
		vS[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	vh := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	vi := kb.BitAnd(lid, kb.U32(127))
	kStrip := kb.Shr(lid, kb.C7)
	subInStrip := kb.Shr(vi, kb.C5)

	qkvBuf := kb.ArgU64(0)
	zBuf := kb.ArgU64(1)
	alphaBuf := kb.ArgU64(2)
	betaBuf := kb.ArgU64(3)
	dtBuf := kb.ArgU64(4)
	aBuf := kb.ArgU64(5)
	normBuf := kb.ArgU64(6)
	stateBuf := kb.ArgU64(7)
	logBuf := kb.ArgU64(9)
	outBuf := kb.ArgU64(10)
	batchT := kb.ArgU32(11)
	commitMode := kb.ArgU32(12)

	c48 := kb.U32(48)
	c128 := kb.U32(128)
	c129 := kb.U32(129)
	c256 := kb.U32(256)
	c257 := kb.U32(257)
	c384 := kb.U32(384)
	c2048 := kb.U32(2048)
	c4096 := kb.U32(4096)
	c6144 := kb.U32(6144)
	c10240 := kb.U32(10240)
	c16384 := kb.U32(16384)
	c15 := kb.U32(15)
	cf20 := kb.F32(20.0)
	cfInvSqrt128 := kb.F32(float32(1.0 / math.Sqrt(128.0)))
	cf128 := kb.F32(128.0)
	cfEps := kb.F32(1e-6)

	qh := kb.BitAnd(vh, c15)
	qhBase := kb.Shl(qh, kb.C7)
	vhOff := kb.Shl(vh, kb.C7)
	sBase := kb.IMul(vh, c16384)
	kOff := kb.Shl(kStrip, kb.C5)
	dtBias := kb.LoadF32(dtBuf, vh)
	ssmA := kb.LoadF32(aBuf, vh)
	normW := kb.LoadF32(normBuf, vi)

	for j := uint32(0); j < 32; j++ {
		ki := kb.IAdd(kOff, kb.U32(j))
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		kb.StoreLocal(vS[j], kb.LoadF32(stateBuf, sIdx))
	}
	isStrip0 := kb.IEq(kStrip, kb.C0)

	kb.ForU32(kb.C0, batchT, kb.C1, func(t ir.Val) {
		qkvTBase := kb.IMul(t, c10240)
		zTBase := kb.IMul(t, c6144)
		abIdx := kb.IAdd(kb.IMul(t, c48), vh)

		kb.If(isStrip0, func() {
			kb.StoreShared(smemQ, vi, kb.LoadF32(qkvBuf, kb.IAdd(qkvTBase, kb.IAdd(qhBase, vi))))
			kb.StoreShared(smemK, vi, kb.LoadF32(qkvBuf, kb.IAdd(qkvTBase, kb.IAdd(c2048, kb.IAdd(qhBase, vi)))))
		})
		kb.WorkgroupBarrier()

		u := kb.FAdd(kb.LoadF32(alphaBuf, abIdx), dtBias)
		sp := kb.Select(kb.FGt(u, cf20), u, kb.Log(kb.FAdd(kb.CF1, kb.Exp(u))))
		gt := kb.Exp(kb.FMul(sp, ssmA))
		bt := kb.Sigmoid(kb.LoadF32(betaBuf, abIdx))
		vVal := kb.LoadF32(qkvBuf, kb.IAdd(qkvTBase, kb.IAdd(c4096, kb.IAdd(vhOff, vi))))

		kvPart := kb.CF0
		for j := uint32(0); j < 32; j++ {
			ki := kb.IAdd(kOff, kb.U32(j))
			kvPart = kb.FMA(kb.LoadLocal(vS[j]), kb.LoadShared(smemK, ki), kvPart)
		}
		kb.StoreShared(smemStrip, lid, kvPart)
		kb.WorkgroupBarrier()

		kv0 := kb.LoadShared(smemStrip, vi)
		kv1 := kb.LoadShared(smemStrip, kb.IAdd(c128, vi))
		kv2 := kb.LoadShared(smemStrip, kb.IAdd(c256, vi))
		kv3 := kb.LoadShared(smemStrip, kb.IAdd(c384, vi))
		kv := kb.FAdd(kb.FAdd(kv0, kv1), kb.FAdd(kv2, kv3))
		delta := kb.FMul(kb.FSub(vVal, kb.FMul(gt, kv)), bt)

		kb.If(kb.IEq(commitMode, kb.C0), func() {
			kb.If(isStrip0, func() {
				logBase := kb.IMul(kb.IAdd(kb.IMul(t, c48), vh), c257)
				kb.If(kb.IEq(vi, kb.C0), func() { kb.StoreF32(logBuf, logBase, gt) })
				kb.StoreF32(logBuf, kb.IAdd(logBase, kb.IAdd(kb.C1, vi)), kb.LoadShared(smemK, vi))
				kb.StoreF32(logBuf, kb.IAdd(logBase, kb.IAdd(c129, vi)), delta)
			})
		})

		oPart := kb.CF0
		for j := uint32(0); j < 32; j++ {
			ki := kb.IAdd(kOff, kb.U32(j))
			nv := kb.FMA(kb.LoadShared(smemK, ki), delta, kb.FMul(gt, kb.LoadLocal(vS[j])))
			kb.StoreLocal(vS[j], nv)
			oPart = kb.FMA(nv, kb.LoadShared(smemQ, ki), oPart)
		}
		kb.WorkgroupBarrier()
		kb.StoreShared(smemStrip, lid, oPart)
		kb.WorkgroupBarrier()

		kb.If(isStrip0, func() {
			o0 := kb.LoadShared(smemStrip, vi)
			o1 := kb.LoadShared(smemStrip, kb.IAdd(c128, vi))
			o2 := kb.LoadShared(smemStrip, kb.IAdd(c256, vi))
			o3 := kb.LoadShared(smemStrip, kb.IAdd(c384, vi))
			oScaled := kb.FMul(kb.FAdd(kb.FAdd(o0, o1), kb.FAdd(o2, o3)), cfInvSqrt128)
			sq := kb.SubgroupFAdd(kb.FMul(oScaled, oScaled))
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subInStrip, sq) })
			kb.StoreShared(smemStrip, vi, oScaled)
		})
		kb.WorkgroupBarrier()
		kb.If(isStrip0, func() {
			totSq := kb.FAdd(
				kb.FAdd(kb.LoadShared(smemRed, kb.C0), kb.LoadShared(smemRed, kb.C1)),
				kb.FAdd(kb.LoadShared(smemRed, kb.C2), kb.LoadShared(smemRed, kb.C3)),
			)
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, cf128), cfEps)))
			oScaled := kb.LoadShared(smemStrip, vi)
			oNorm := kb.FMul(kb.FMul(oScaled, normW), invRMS)
			outIdx := kb.IAdd(zTBase, kb.IAdd(vhOff, vi))
			kb.StoreF32(outBuf, outIdx, kb.FMul(oNorm, kb.Sigmoid(kb.LoadF32(zBuf, outIdx))))
		})
		kb.WorkgroupBarrier()
	})

	kb.If(kb.INe(commitMode, kb.C0), func() {
		for j := uint32(0); j < 32; j++ {
			ki := kb.IAdd(kOff, kb.U32(j))
			sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
			kb.StoreF32(stateBuf, sIdx, kb.LoadLocal(vS[j]))
		}
	})
	return kb.Build()
}

// GDNStateCommitSpec replays acceptedK (1..16) rank-1 updates from LogAddr onto StateAddr.
// Grid = (48, 4, 1), local_size_x = 128.
func GDNStateCommitSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 20}
	kb := NewKB("gdn_state_commit", 128, pcTypes, pcOffs)
	smemK := kb.DeclareSharedF32(16 * 32)
	smemD := kb.DeclareSharedF32(16 * 128)
	smemG := kb.DeclareSharedF32(16)

	vh := kb.WGIdX()
	strip := kb.WGIdY()
	vi := kb.LocalIdx()
	stateBuf := kb.ArgU64(0)
	logBuf := kb.ArgU64(1)
	acceptedK := kb.ArgU32(2)

	c48 := kb.U32(48)
	c129 := kb.U32(129)
	c257 := kb.U32(257)
	c16384 := kb.U32(16384)
	sBase := kb.IMul(vh, c16384)
	kiBase := kb.Shl(strip, kb.C5)

	kb.ForU32(kb.C0, acceptedK, kb.C1, func(t ir.Val) {
		logBase := kb.IMul(kb.IAdd(kb.IMul(t, c48), vh), c257)
		kb.If(kb.IEq(vi, kb.C0), func() { kb.StoreShared(smemG, t, kb.LoadF32(logBuf, logBase)) })
		kb.If(kb.ULt(vi, kb.C32), func() {
			kVal := kb.LoadF32(logBuf, kb.IAdd(logBase, kb.IAdd(kb.C1, kb.IAdd(kiBase, vi))))
			kb.StoreShared(smemK, kb.IAdd(kb.Shl(t, kb.C5), vi), kVal)
		})
		dVal := kb.LoadF32(logBuf, kb.IAdd(logBase, kb.IAdd(c129, vi)))
		kb.StoreShared(smemD, kb.IAdd(kb.Shl(t, kb.C7), vi), dVal)
	})
	kb.WorkgroupBarrier()

	kb.ForU32(kb.C0, kb.C32, kb.C1, func(r ir.Val) {
		ki := kb.IAdd(kiBase, r)
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		sv0 := kb.LoadF32(stateBuf, sIdx)
		sv := kb.ForU32Accum(kb.C0, acceptedK, kb.C1, sv0, func(t, cur ir.Val) ir.Val {
			gt := kb.LoadShared(smemG, t)
			kt := kb.LoadShared(smemK, kb.IAdd(kb.Shl(t, kb.C5), r))
			dt := kb.LoadShared(smemD, kb.IAdd(kb.Shl(t, kb.C7), vi))
			return kb.FMA(kt, dt, kb.FMul(gt, cur))
		})
		kb.StoreF32(stateBuf, sIdx, sv)
	})
	return kb.Build()
}

// ReduceExpertDownSpec deterministically reduces per-hit Down outputs into prevOut[t, d].
// Grid = (D/128, T, 1), local_size_x = 128. Uses BatchMultiExpertPushConst.
func ReduceExpertDownSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKB("reduce_expert_down", 128, pcTypes, pcOffs)
	kb.EnableDirectUserSGPR()

	d := kb.GIdX()
	tokIdx := kb.WGIdY()
	batchT := kb.ArgU32(6)
	D := kb.ArgU32(7)

	kb.If(kb.LogAnd(kb.ULt(d, D), kb.ULt(tokIdx, batchT)), func() {
		redAddr := kb.ArgU64(0)
		rangesAddr := kb.ArgU64(1)
		tmpBuf := kb.ArgU64(2)
		outBuf := kb.ArgU64(3)

		rBase := kb.Shl(tokIdx, kb.C2)
		startHit := kb.LoadU32(rangesAddr, rBase)
		endHit := kb.LoadU32(rangesAddr, kb.IAdd(rBase, kb.C1))
		shScale := kb.LoadF32(rangesAddr, kb.IAdd(rBase, kb.C2))

		outIdx := kb.IAdd(kb.IMul(tokIdx, D), d)
		initAcc := kb.FMul(kb.LoadF32(outBuf, outIdx), shScale)
		tot := kb.ForU32Accum(startHit, endHit, kb.C1, initAcc, func(h, acc ir.Val) ir.Val {
			h2 := kb.Shl(h, kb.C1)
			hidSlot := kb.LoadU32(redAddr, h2)
			w := kb.LoadF32(redAddr, kb.IAdd(h2, kb.C1))
			val := kb.LoadF32(tmpBuf, kb.IAdd(kb.IMul(hidSlot, D), d))
			return kb.FMA(w, val, acc)
		})
		kb.StoreF32(outBuf, outIdx, tot)
	})
	return kb.Build()
}

// PLEBatchPushConst is the kernarg block for PLEApplyBatchSpec and PLECommitSpec.
type PLEBatchPushConst struct {
	RAddr        uint64 // [T, 4, 2560] in/out residual R
	KeyAddr      uint64 // [T, 4, 2560] ple_key output
	ValAddr      uint64 // [T, 2560] ple_value output
	NormKeyAddr  uint64 // [4, 2560] ple_norm_key weights
	NormQAddr    uint64 // [4, 2560] ple_norm_query weights
	NormConvAddr uint64 // [4, 2560] ple_norm_conv weights
	ConvWAddr    uint64 // [10240, 4] ple_conv1d weights
	HistAddr     uint64 // [9, 10240] committed PLE conv history
	PendingAddr  uint64 // [MaxBatchT, 10240] tentative PLE normed outputs
	BatchT       uint32 // T (or acceptedK for PLECommit)
	Pad          uint32
}

// PLEApplyBatchSpec runs Layer 1 PLE gating + RMSNorms + dilated Conv1D + SiLU + residual update.
// Grid = (4, 1, 1), local_size_x = 256.
func PLEApplyBatchSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKB("ple_apply_batch", 256, pcTypes, pcOffs)
	smemR := kb.DeclareSharedF32(2560)
	smemK := kb.DeclareSharedF32(2560)
	smemG := kb.DeclareSharedF32(2560)
	smemRed := kb.DeclareSharedF32(16)

	c := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	rBuf := kb.ArgU64(0)
	keyBuf := kb.ArgU64(1)
	valBuf := kb.ArgU64(2)
	nKeyBuf := kb.ArgU64(3)
	nQBuf := kb.ArgU64(4)
	nConvBuf := kb.ArgU64(5)
	convWBuf := kb.ArgU64(6)
	histBuf := kb.ArgU64(7)
	pendBuf := kb.ArgU64(8)
	batchT := kb.ArgU32(9)

	c256 := kb.U32(256)
	c2560 := kb.U32(2560)
	c10240 := kb.U32(10240)
	c9 := kb.U32(9)
	cfInv2560 := kb.F32(1.0 / 2560.0)
	cfInvSqrt2560 := kb.F32(float32(1.0 / math.Sqrt(2560.0)))
	cfEps := kb.F32(1e-6)
	cOff := kb.IMul(c, c2560)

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

	kb.ForU32(kb.C0, batchT, kb.C1, func(t ir.Val) {
		t10240 := kb.IMul(t, c10240)
		tcOff := kb.IAdd(t10240, cOff)
		t2560 := kb.IMul(t, c2560)

		sqs := kb.ForU32AccumN(lid, c2560, c256, []ir.Val{kb.CF0, kb.CF0}, func(d ir.Val, a []ir.Val) []ir.Val {
			idx := kb.IAdd(tcOff, d)
			rv := kb.LoadF32(rBuf, idx)
			kv := kb.LoadF32(keyBuf, idx)
			kb.StoreShared(smemR, d, rv)
			kb.StoreShared(smemK, d, kv)
			return []ir.Val{kb.FMA(rv, rv, a[0]), kb.FMA(kv, kv, a[1])}
		})
		invR := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqs[0]), cfInv2560), cfEps)))
		invK := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqs[1]), cfInv2560), cfEps)))

		dotPart := kb.ForU32Accum(lid, c2560, c256, kb.CF0, func(d, acc ir.Val) ir.Val {
			ch := kb.IAdd(cOff, d)
			kn := kb.FMul(kb.FMul(kb.LoadShared(smemK, d), invK), kb.LoadF32(nKeyBuf, ch))
			qn := kb.FMul(kb.FMul(kb.LoadShared(smemR, d), invR), kb.LoadF32(nQBuf, ch))
			return kb.FMA(kn, qn, acc)
		})
		sc := kb.FMul(wgSum(dotPart), cfInvSqrt2560)
		ssAbs := kb.Sqrt(kb.FMax(kb.FAbs(sc), cfEps))
		g := kb.Sigmoid(kb.Select(kb.FLt(sc, kb.CF0), kb.FNeg(ssAbs), ssAbs))

		sqGPart := kb.ForU32Accum(lid, c2560, c256, kb.CF0, func(d, acc ir.Val) ir.Val {
			gv := kb.FMul(kb.LoadF32(valBuf, kb.IAdd(t2560, d)), g)
			kb.StoreShared(smemG, d, gv)
			return kb.FMA(gv, gv, acc)
		})
		invG := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqGPart), cfInv2560), cfEps)))

		loadTap := func(tapOff, ch ir.Val) ir.Val {
			idx := kb.IAdd(t, tapOff)
			isHist := kb.ULt(idx, c9)
			hIdx := kb.Select(isHist, idx, kb.C0)
			pIdx := kb.Select(isHist, kb.C0, kb.ISub(idx, c9))
			hVal := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hIdx, c10240), ch))
			pVal := kb.LoadF32(pendBuf, kb.IAdd(kb.IMul(pIdx, c10240), ch))
			return kb.Select(isHist, hVal, pVal)
		}
		kb.ForU32(lid, c2560, c256, func(d ir.Val) {
			ch := kb.IAdd(cOff, d)
			gv := kb.LoadShared(smemG, d)
			normed := kb.FMul(kb.FMul(gv, invG), kb.LoadF32(nConvBuf, ch))
			kb.StoreF32(pendBuf, kb.IAdd(t10240, ch), normed)

			wb := kb.Shl(ch, kb.C2)
			conv := kb.FMul(kb.LoadF32(convWBuf, wb), loadTap(kb.C0, ch))
			conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C1)), loadTap(kb.C3, ch), conv)
			conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C2)), loadTap(kb.C6, ch), conv)
			conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C3)), normed, conv)

			kb.StoreF32(rBuf, kb.IAdd(t10240, ch), kb.FAdd(kb.LoadShared(smemR, d), kb.FAdd(gv, kb.SiLU(conv))))
		})
		kb.WorkgroupBarrier()
	})
	return kb.Build()
}

// PLECommitSpec shifts the 9-slot GPU PLE conv history forward by BatchT (= acceptedK) steps.
// Grid = (10240/128, 1, 1), local_size_x = 128. Uses PLEBatchPushConst.
func PLECommitSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKB("ple_commit", 128, pcTypes, pcOffs)

	ch := kb.GIdX()
	c10240 := kb.U32(10240)
	c9 := kb.U32(9)
	kb.If(kb.ULt(ch, c10240), func() {
		histBuf := kb.ArgU64(7)
		pendBuf := kb.ArgU64(8)
		accK := kb.ArgU32(9)

		var newH [9]ir.Val
		for j := uint32(0); j < 9; j++ {
			idx := kb.IAdd(accK, kb.U32(j))
			isHist := kb.ULt(idx, c9)
			hIdx := kb.Select(isHist, idx, kb.C0)
			pIdx := kb.Select(isHist, kb.C0, kb.ISub(idx, c9))
			hVal := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hIdx, c10240), ch))
			pVal := kb.LoadF32(pendBuf, kb.IAdd(kb.IMul(pIdx, c10240), ch))
			newH[j] = kb.Select(isHist, hVal, pVal)
		}
		for j := uint32(0); j < 9; j++ {
			kb.StoreF32(histBuf, kb.IAdd(kb.IMul(kb.U32(j), c10240), ch), newH[j])
		}
	})
	return kb.Build()
}

// MTPEmbLookupNormPushConst is for MTPEmbLookupNormSpec (72 bytes).
type MTPEmbLookupNormPushConst struct {
	EmbRawAddr   uint64 // [nDraftVocab, 10*136 B] raw IQ4_XS embedding rows
	LutAddr      uint64 // [16] int8 IQ4_NL LUT
	NormWAddr    uint64 // [2560] F32 pre_fc_norm_embedding
	EmbOutAddr   uint64 // [2560] F32 -> m.scEmbIn
	PrevTop1Addr uint64 // [2] u32 -> reads bestIdx at u32[0]
	PosBufAddr   uint64 // [1] u32 -> increments pos in place
	WidthsAddr   uint64 // [1] u32 -> increments width in place
	SelAddr      uint64 // [QSASelStride] u32 -> appends newPos % ResCells at sel[newWidth-1]
	D            uint32 // 2560
	ResCells     uint32 // MTP ring size
}

// MTPEmbLookupNormSpec runs Grid = (1, 1, 1), local_size_x = 320 (10 Wave32s).
func MTPEmbLookupNormSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKB("mtp_emb_lookup_norm", 320, pcTypes, pcOffs)
	smemLut := kb.DeclareSharedF32(16)
	smemSq := kb.DeclareSharedF32(10)

	lid := kb.LocalIdx()
	blkIdx := kb.Shr(lid, kb.C5)
	lane := kb.SubLane()

	rawU32 := kb.ArgU64(0)
	lutS8 := kb.ArgU64(1)
	normW := kb.ArgU64(2)
	embOut := kb.ArgU64(3)
	prevTop1 := kb.ArgU64(4)
	posBufAddr := kb.ArgU64(5)
	widthsAddr := kb.ArgU64(6)
	selAddr := kb.ArgU64(7)
	D := kb.ArgU32(8)
	resCells := kb.ArgU32(9)
	cZero64 := kb.U64(0)

	kb.If(kb.ULt(lid, kb.C16), func() {
		kb.StoreShared(smemLut, lid, kb.LoadS8AsF32(lutS8, lid))
	})
	kb.If(kb.LogAnd(kb.IEq(lid, kb.C0), kb.INeU64(posBufAddr, cZero64)), func() {
		newPos := kb.IAdd(kb.LoadU32(posBufAddr, kb.C0), kb.C1)
		kb.StoreU32(posBufAddr, kb.C0, newPos)
		newW := kb.IAdd(kb.LoadU32(widthsAddr, kb.C0), kb.C1)
		kb.StoreU32(widthsAddr, kb.C0, newW)
		kb.If(kb.INeU64(selAddr, cZero64), func() {
			kb.StoreU32(selAddr, kb.ISub(newW, kb.C1), kb.UMod(newPos, resCells))
		})
	})
	kb.WorkgroupBarrier()

	bestIdx := kb.LoadU32(prevTop1, kb.C0)
	nBlks := kb.Shr(D, kb.C8)
	c34 := kb.U32(34)
	c0F := kb.U32(0x0F)
	cf32 := kb.F32(32.0)
	cfEps := kb.F32(1e-6)

	bU32Off := kb.IMul(kb.IAdd(kb.IMul(bestIdx, nBlks), blkIdx), c34)
	w0 := kb.LoadU32(rawU32, bU32Off)
	d := kb.UnpackFP16Low(w0)
	scalesH := kb.Shr(w0, kb.C16)
	w1 := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.C1))

	ib := kb.Shr(lane, kb.C2)
	j4 := kb.BitAnd(lane, kb.C3)
	lo4 := kb.BitAnd(kb.Shr(w1, kb.Shl(ib, kb.C2)), c0F)
	hi2 := kb.BitAnd(kb.Shr(scalesH, kb.Shl(ib, kb.C1)), kb.C3)
	ls := kb.BitOr(lo4, kb.Shl(hi2, kb.C4))
	dl := kb.FMul(d, kb.FSub(kb.U32ToF32(ls), cf32))

	qWord := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.IAdd(kb.C2, lane)))
	var loVals [4]ir.Val
	var hiVals [4]ir.Val
	sq := kb.CF0
	for bi := uint32(0); bi < 4; bi++ {
		qByte := kb.Shr(qWord, kb.U32(bi*8))
		lv := kb.FMul(dl, kb.LoadShared(smemLut, kb.BitAnd(qByte, c0F)))
		hv := kb.FMul(dl, kb.LoadShared(smemLut, kb.BitAnd(kb.Shr(qByte, kb.C4), c0F)))
		loVals[bi] = lv
		hiVals[bi] = hv
		sq = kb.FMA(lv, lv, sq)
		sq = kb.FMA(hv, hv, sq)
	}
	wSq := kb.SubgroupFAdd(sq)
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemSq, blkIdx, wSq) })
	kb.WorkgroupBarrier()

	totSq := kb.LoadShared(smemSq, kb.C0)
	for i := uint32(1); i < 10; i++ {
		totSq = kb.FAdd(totSq, kb.LoadShared(smemSq, kb.U32(i)))
	}
	rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, kb.U32ToF32(D)), cfEps)))

	colLoBase := kb.IAdd(kb.Shl(blkIdx, kb.C8), kb.IAdd(kb.Shl(ib, kb.C5), kb.Shl(j4, kb.C2)))
	colHiBase := kb.IAdd(colLoBase, kb.C16)
	for bi := uint32(0); bi < 4; bi++ {
		cLo := kb.IAdd(colLoBase, kb.U32(bi))
		cHi := kb.IAdd(colHiBase, kb.U32(bi))
		kb.StoreF32(embOut, cLo, kb.FMul(kb.FMul(loVals[bi], kb.LoadF32(normW, cLo)), rs))
		kb.StoreF32(embOut, cHi, kb.FMul(kb.FMul(hiVals[bi], kb.LoadF32(normW, cHi)), rs))
	}
	return kb.Build()
}
