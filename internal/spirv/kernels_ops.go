package spirv

import "math"

// HCWriteNormPushConst is the push constant struct for HCWriteNormShader (64 bytes).
type HCWriteNormPushConst struct {
	RAddr       uint64 // [4, 2560] F32 (read-write)
	XNAddr      uint64 // [4, 2560] F32 (write)
	NormWAddr   uint64 // [4, 2560] F32 (read)
	PrevOutAddr uint64 // [2560] F32 (read, if HasPrev != 0)
	PrevInjAddr uint64 // [4] F32 (read, if HasPrev != 0)
	ESPDirAddr  uint64 // [2560] F32 unit vector (read, if ESPScale > 0)
	D           uint32 // 2560
	HasPrev     uint32 // 0 or 1
	DoNorm      uint32 // 0 (flush only) or 1 (flush + RMSNorm)
	ESPScale    float32
}

// HCWriteNormShader runs 4 workgroups (1 per HC stream c in 0..3), 256 threads/WG.
// Fuses: residual writeback + optional in-register ESP orthogonal ablation + stream-independent RMSNorm.
func HCWriteNormShader() []uint32 {
	const localX = 256 // 8 Wave32 subgroups
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	c := kb.WGIdX() // stream 0..3
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	rBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	xnBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	nwBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	prevOutBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	prevInjBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	espBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))

	D := kb.LoadPC(6, kb.TU32)
	hasPrev := kb.LoadPC(7, kb.TU32)
	doNorm := kb.LoadPC(8, kb.TU32)
	espScale := kb.LoadPC(9, kb.TF32)

	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cf2 := kb.M.ConstantF32(kb.TF32, 2.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	streamOff := kb.IMul(c, D)

	// Helper: 256-thread workgroup sum using SubgroupFAdd + smem[8]
	wgSum := func(val uint32) uint32 {
		s := kb.SubgroupFAdd(val)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smem, ptrSmem, subID, s)
		})
		kb.WorkgroupBarrier()
		tot := kb.LoadSharedF32(smem, ptrSmem, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FAdd(tot, kb.LoadSharedF32(smem, ptrSmem, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}

	// Step 1: optional residual writeback R[c,d] += prevOut[d] * 2 * sigmoid(prevInj[c]/4)
	kb.If(kb.INe(hasPrev, kb.C0), func() {
		inj := kb.LoadF32(prevInjBuf, c)
		sc := kb.FMul(cf2, kb.Sigmoid(kb.FMul(inj, kb.CFQuarter)))
		kb.ForU32(lid, D, c256, func(d uint32) {
			idx := kb.IAdd(streamOff, d)
			rv := kb.LoadF32(rBuf, idx)
			pv := kb.LoadF32(prevOutBuf, d)
			kb.StoreF32(rBuf, idx, kb.FAdd(rv, kb.FMul(pv, sc)))
		})
	})

	// Step 2: optional ESP orthogonal projection R[c,:] -= espScale * (R[c,:] . v) * v
	kb.If(kb.FGt(espScale, kb.CF0), func() {
		partDot := kb.ForU32Accum(lid, D, c256, kb.CF0, func(d, acc uint32) uint32 {
			rv := kb.LoadF32(rBuf, kb.IAdd(streamOff, d))
			vv := kb.LoadF32(espBuf, d)
			return kb.FAdd(acc, kb.FMul(rv, vv))
		})
		dot := wgSum(partDot)
		coeff := kb.FMul(espScale, dot)
		kb.ForU32(lid, D, c256, func(d uint32) {
			idx := kb.IAdd(streamOff, d)
			rv := kb.LoadF32(rBuf, idx)
			vv := kb.LoadF32(espBuf, d)
			kb.StoreF32(rBuf, idx, kb.FSub(rv, kb.FMul(coeff, vv)))
		})
	})

	// Step 3: stream-independent RMSNorm
	kb.If(kb.INe(doNorm, kb.C0), func() {
		partSq := kb.ForU32Accum(lid, D, c256, kb.CF0, func(d, acc uint32) uint32 {
			rv := kb.LoadF32(rBuf, kb.IAdd(streamOff, d))
			return kb.FAdd(acc, kb.FMul(rv, rv))
		})
		sumSq := wgSum(partSq)
		meanSq := kb.FDiv(sumSq, kb.U32ToF32(D))
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(meanSq, cfEps)))
		kb.ForU32(lid, D, c256, func(d uint32) {
			idx := kb.IAdd(streamOff, d)
			rv := kb.LoadF32(rBuf, idx)
			wv := kb.LoadF32(nwBuf, idx)
			kb.StoreF32(xnBuf, idx, kb.FMul(kb.FMul(rv, wv), rs))
		})
	})

	return kb.EndMain()
}

// ElemPushConst is shared by SiLUDiv4, HCMixUp, SwiGLU, and VecAddScaled.
type ElemPushConst struct {
	AAddr uint64
	BAddr uint64
	CAddr uint64
	Count uint32
	Scale float32
}

// SiLUDiv4Shader computes A[i] = silu(A[i] * 0.25) in-place (local_size_x = 64).
func SiLUDiv4Shader() []uint32 {
	const localX = 64
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)
	gid := kb.GIdX()
	cnt := kb.LoadPC(3, kb.TU32)
	kb.If(kb.ULt(gid, cnt), func() {
		buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		v := kb.FMul(kb.LoadF32(buf, gid), kb.CFQuarter)
		kb.StoreF32(buf, gid, kb.SiLU(v))
	})
	return kb.EndMain()
}

// HCMixUpShader computes C[d] = 0.25 * sum_{c=0..3} A[c*Count+d] * sigmoid(B[c*Count+d]) (local_size_x = 128).
func HCMixUpShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)
	d := kb.GIdX()
	D := kb.LoadPC(3, kb.TU32)
	kb.If(kb.ULt(d, D), func() {
		xnBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		upBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		acc := kb.CF0
		for c := uint32(0); c < 4; c++ {
			idx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, c), D), d)
			acc = kb.FAdd(acc, kb.FMul(kb.LoadF32(xnBuf, idx), kb.Sigmoid(kb.LoadF32(upBuf, idx))))
		}
		kb.StoreF32(xBuf, d, kb.FMul(acc, kb.CFQuarter))
	})
	return kb.EndMain()
}

// SwiGLUShader computes C[i] = silu(A[i]) * B[i] (local_size_x = 64).
func SwiGLUShader() []uint32 {
	const localX = 64
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)
	i := kb.GIdX()
	cnt := kb.LoadPC(3, kb.TU32)
	kb.If(kb.ULt(i, cnt), func() {
		aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		cBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		kb.StoreF32(cBuf, i, kb.FMul(kb.SiLU(kb.LoadF32(aBuf, i)), kb.LoadF32(bBuf, i)))
	})
	return kb.EndMain()
}

// VecAddScaledShader computes B[i] += Scale * A[i] (local_size_x = 128).
func VecAddScaledShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeF32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)
	i := kb.GIdX()
	cnt := kb.LoadPC(3, kb.TU32)
	kb.If(kb.ULt(i, cnt), func() {
		aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		sc := kb.LoadPC(4, kb.TF32)
		kb.StoreF32(bBuf, i, kb.FAdd(kb.LoadF32(bBuf, i), kb.FMul(sc, kb.LoadF32(aBuf, i))))
	})
	return kb.EndMain()
}

// GDNConvPushConst is for GDNConvShader (causal 4-tap Conv1D + SiLU + history shift).
type GDNConvPushConst struct {
	QKVInAddr  uint64 // [10240] F32 raw qkv
	QKVOutAddr uint64 // [10240] F32 conv+silu output
	HistAddr   uint64 // [3 * 10240] F32 history [t-3, t-2, t-1]
	WeightAddr uint64 // [10240 * 4] F32 ssm_conv1d
	Channels   uint32 // 10240
	Pad        uint32
}

// GDNConvShader computes causal 4-tap depthwise Conv1D + SiLU and shifts the 3-row history in-place.
func GDNConvShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, false)
	kb.BeginMain(localX)
	ch := kb.GIdX()
	C := kb.LoadPC(4, kb.TU32)
	kb.If(kb.ULt(ch, C), func() {
		inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		h0 := kb.LoadF32(histBuf, i0)
		h1 := kb.LoadF32(histBuf, i1)
		h2 := kb.LoadF32(histBuf, i2)
		x := kb.LoadF32(inBuf, ch)

		wb := kb.Shl(ch, kb.C2) // ch * 4
		v := kb.FMul(kb.LoadF32(wBuf, wb), h0)
		v = kb.FAdd(v, kb.FMul(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1)), h1))
		v = kb.FAdd(v, kb.FMul(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2)), h2))
		v = kb.FAdd(v, kb.FMul(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3)), x))
		kb.StoreF32(outBuf, ch, kb.SiLU(v))

		// Shift history [t-3, t-2, t-1] <- [t-2, t-1, t]
		kb.StoreF32(histBuf, i0, h1)
		kb.StoreF32(histBuf, i1, h2)
		kb.StoreF32(histBuf, i2, x)
	})
	return kb.EndMain()
}

// GDNL2NormShader normalizes 32 heads (16 Q + 16 K, each 128 dims) in-place at QKVOutAddr[0..4096).
// Dispatched with gridX = 32, local_size_x = 128.
func GDNL2NormShader() []uint32 {
	const localX = 128 // 4 Wave32 subgroups
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 12}, true)
	smem, ptrSmem := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	h := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	idx := kb.IAdd(kb.Shl(h, kb.C7), lid) // h*128 + lid
	v := kb.LoadF32(buf, idx)
	sq := kb.SubgroupFAdd(kb.FMul(v, v))
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smem, ptrSmem, subID, sq)
	})
	kb.WorkgroupBarrier()
	tot := kb.FAdd(
		kb.FAdd(kb.LoadSharedF32(smem, ptrSmem, kb.C0), kb.LoadSharedF32(smem, ptrSmem, kb.C1)),
		kb.FAdd(kb.LoadSharedF32(smem, ptrSmem, kb.C2), kb.LoadSharedF32(smem, ptrSmem, kb.C3)),
	)
	inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(tot, kb.M.ConstantF32(kb.TF32, 1e-6))))
	kb.StoreF32(buf, idx, kb.FMul(v, inv))
	return kb.EndMain()
}

// GDNRecurrencePushConst is for GDNRecurrenceShader (48 WGs x 128 threads).
type GDNRecurrencePushConst struct {
	QKVAddr    uint64 // [10240] F32 (Q:0..2048, K:2048..4096, V:4096..10240)
	ZAddr      uint64 // [6144] F32
	AlphaAddr  uint64 // [48] F32
	BetaAddr   uint64 // [48] F32
	DtBiasAddr uint64 // [48] F32
	SSMAAdr    uint64 // [48] F32
	NormWAddr  uint64 // [128] F32
	StateAddr  uint64 // [48 * 128 * 128] F32
	OutAddr    uint64 // [6144] F32
}

// GDNRecurrenceShader executes all 48 value heads in parallel (48 WGs x 128 threads, 1 thread per vi in 0..127).
// Enforces Trap 4 (qh = vh % 16) and Trap 5 (output gate = sigmoid(z)).
func GDNRecurrenceShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemQ, ptrSQ := kb.DeclareWorkgroupF32(128)
	smemK, ptrSK := kb.DeclareWorkgroupF32(128)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	vh := kb.WGIdX()
	vi := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(vi, kb.C5)

	qkvBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	zBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	alphaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	betaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	dtBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	normBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	stateBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))

	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c2048 := kb.M.ConstantU32(kb.TU32, 2048)
	c4096 := kb.M.ConstantU32(kb.TU32, 4096)
	c16384 := kb.M.ConstantU32(kb.TU32, 16384)
	c15 := kb.M.ConstantU32(kb.TU32, 15)

	// Trap 4: qh = vh % 16
	qh := kb.BitAnd(vh, c15)
	qhBase := kb.Shl(qh, kb.C7)
	kb.StoreSharedF32(smemQ, ptrSQ, vi, kb.LoadF32(qkvBuf, kb.IAdd(qhBase, vi)))
	kb.StoreSharedF32(smemK, ptrSK, vi, kb.LoadF32(qkvBuf, kb.IAdd(c2048, kb.IAdd(qhBase, vi))))
	kb.WorkgroupBarrier()

	// Gate g_t = exp(softplus(alpha + dtBias) * ssmA), beta_t = sigmoid(beta)
	u := kb.FAdd(kb.LoadF32(alphaBuf, vh), kb.LoadF32(dtBuf, vh))
	cf20 := kb.M.ConstantF32(kb.TF32, 20.0)
	sp := kb.Select(kb.TF32, kb.FGt(u, cf20), u, kb.Log(kb.FAdd(kb.CF1, kb.Exp(u))))
	gt := kb.Exp(kb.FMul(sp, kb.LoadF32(aBuf, vh)))
	bt := kb.Sigmoid(kb.LoadF32(betaBuf, vh))

	vhOff := kb.Shl(vh, kb.C7) // vh * 128
	vVal := kb.LoadF32(qkvBuf, kb.IAdd(c4096, kb.IAdd(vhOff, vi)))
	sBase := kb.IMul(vh, c16384) // vh * 128 * 128

	// Pass 1: kv = sum_ki S[ki, vi] * k[ki] (DontUnroll prevents RADV ACO from unrolling 128 iterations into 142 VGPR spills!)
	kv := kb.ForU32AccumNDontUnroll(kb.C0, c128, kb.C1, []uint32{kb.CF0}, func(ki uint32, accs []uint32) []uint32 {
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		sv := kb.LoadF32(stateBuf, sIdx)
		kvElem := kb.LoadSharedF32(smemK, ptrSK, ki)
		return []uint32{kb.FAdd(accs[0], kb.FMul(sv, kvElem))}
	})[0]

	delta := kb.FMul(kb.FSub(vVal, kb.FMul(gt, kv)), bt)

	// Pass 2: S[ki, vi] = gt*S[ki, vi] + k[ki]*delta; o = sum_ki S_new[ki, vi] * q[ki]
	oRaw := kb.ForU32AccumNDontUnroll(kb.C0, c128, kb.C1, []uint32{kb.CF0}, func(ki uint32, accs []uint32) []uint32 {
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		sv := kb.LoadF32(stateBuf, sIdx)
		kvElem := kb.LoadSharedF32(smemK, ptrSK, ki)
		qvElem := kb.LoadSharedF32(smemQ, ptrSQ, ki)
		nv := kb.FAdd(kb.FMul(gt, sv), kb.FMul(kvElem, delta))
		kb.StoreF32(stateBuf, sIdx, nv)
		return []uint32{kb.FAdd(accs[0], kb.FMul(nv, qvElem))}
	})[0]

	oScaled := kb.FMul(oRaw, kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(128.0))))

	// Head RMSNorm (128 dims) + Trap 5 sigmoid(z) gate
	sq := kb.SubgroupFAdd(kb.FMul(oScaled, oScaled))
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemRed, ptrSRed, subID, sq)
	})
	kb.WorkgroupBarrier()
	totSq := kb.FAdd(
		kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C0), kb.LoadSharedF32(smemRed, ptrSRed, kb.C1)),
		kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C2), kb.LoadSharedF32(smemRed, ptrSRed, kb.C3)),
	)
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, kb.M.ConstantF32(kb.TF32, 128.0)), kb.M.ConstantF32(kb.TF32, 1e-6))))
	oNorm := kb.FMul(kb.FMul(oScaled, kb.LoadF32(normBuf, vi)), invRMS)

	outIdx := kb.IAdd(vhOff, vi)
	zVal := kb.LoadF32(zBuf, outIdx)
	kb.StoreF32(outBuf, outIdx, kb.FMul(oNorm, kb.Sigmoid(zVal)))
	return kb.EndMain()
}

// QSANormRoPEKVPushConst is for QSANormRoPEKVShader (26 WGs x 256 threads: 24 Q + 2 KV).
type QSANormRoPEKVPushConst struct {
	QFullAddr  uint64 // [24 * 512] F32 (interleaved Q_256, Gate_256)
	KInAddr    uint64 // [2 * 256] F32
	VInAddr    uint64 // [2 * 256] F32
	QNormWAddr uint64 // [256] F32
	KNormWAddr uint64 // [256] F32
	KCacheAddr uint64 // [maxCells * 2 * 256] int8 (slot = CellSlot)
	VCacheAddr uint64 // [maxCells * 2 * 256] int8
	KScaleAddr uint64 // [maxCells * 2] F32
	VScaleAddr uint64 // [maxCells * 2] F32
	Pos        uint32 // token position for RoPE
	CellSlot   uint32 // destination cell slot in KV cache
}

// QSANormRoPEKVShader applies 256-dim RMSNorm + partial NEOX RoPE (dim=64, freqBase=1e7) to Q (WG 0..23) and K (WG 24..25),
// and writes symmetric INT8 quantized K & V + per-head FP32 scales into the KV cache at CellSlot.
func QSANormRoPEKVShader() []uint32 {
	const localX = 256 // 1 thread per head dim d in 0..255
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemVal, ptrSVal := kb.DeclareWorkgroupF32(256)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	wg := kb.WGIdX()
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	vInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	qNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	kNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	kCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(5, kb.TU64))
	vCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(6, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))
	pos := kb.LoadPC(9, kb.TU32)
	slot := kb.LoadPC(10, kb.TU32)

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	cf256 := kb.M.ConstantF32(kb.TF32, 256.0)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	cfMinSc := kb.M.ConstantF32(kb.TF32, 1e-12)
	// ln(1e7) * (-2.0 / 64.0)
	cfLogFreqStep := kb.M.ConstantF32(kb.TF32, float32(math.Log(1e7)*(-2.0/64.0)))

	wgSum8 := func(val uint32) uint32 {
		s := kb.SubgroupFAdd(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FAdd(tot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}
	wgMax8 := func(val uint32) uint32 {
		s := kb.SubgroupFMax(val)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, s) })
		kb.WorkgroupBarrier()
		tot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			tot = kb.FMax(tot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		return tot
	}

	// Helper: quantize valF to signed int8 using symmetric scale
	quantToS8 := func(valF, invScale uint32) uint32 {
		scaled := kb.FMul(valF, invScale)
		// Round half away from zero: val >= 0 ? floor(val+0.5) : ceil(val-0.5) via FToS(val ± 0.5)
		adj := kb.Select(kb.TF32, kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
		adj = kb.FMax(adj, kb.M.ConstantF32(kb.TF32, -127.0))
		adj = kb.Select(kb.TF32, kb.FGt(adj, cf127), cf127, adj)
		s32 := kb.M.NewID()
		kb.M.Op(OpConvertFToS, kb.TS32, s32, adj)
		s8 := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS8, s8, s32)
		return s8
	}

	isQ := kb.ULt(wg, c24)
	// Load input value + norm weight
	qIdx := kb.IAdd(kb.IMul(wg, c512), d)
	kvh := kb.ISub(wg, c24)
	kIdx := kb.IAdd(kb.IMul(kvh, c256), d)

	rawVal := kb.CF0
	normW := kb.CF0
	kb.If(isQ, func() {
		kb.StoreSharedF32(smemVal, ptrSVal, d, kb.LoadF32(qFullBuf, qIdx))
	})
	kb.If(kb.IEq(kb.Select(kb.TU32, isQ, kb.C1, kb.C0), kb.C0), func() {
		kb.StoreSharedF32(smemVal, ptrSVal, d, kb.LoadF32(kInBuf, kIdx))
	})
	kb.WorkgroupBarrier()
	rawVal = kb.LoadSharedF32(smemVal, ptrSVal, d)
	normW = kb.Select(kb.TF32, isQ, kb.LoadF32(qNormBuf, d), kb.LoadF32(kNormBuf, d))

	// RMSNorm
	sumSq := wgSum8(kb.FMul(rawVal, rawVal))
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, cf256), cfEps)))
	normed := kb.FMul(kb.FMul(rawVal, normW), invRMS)
	kb.StoreSharedF32(smemVal, ptrSVal, d, normed)
	kb.WorkgroupBarrier()

	// Partial NEOX RoPE on dims 0..63 (pairs i and i+32)
	isRoPE := kb.ULt(d, c64)
	finalVal := normed
	kb.If(isRoPE, func() {
		isHi := kb.INe(kb.BitAnd(d, kb.C32), kb.C0)
		pairI := kb.BitAnd(d, kb.M.ConstantU32(kb.TU32, 31))
		x0 := kb.LoadSharedF32(smemVal, ptrSVal, pairI)
		x1 := kb.LoadSharedF32(smemVal, ptrSVal, kb.IAdd(pairI, kb.C32))
		theta := kb.FMul(kb.U32ToF32(pos), kb.Exp(kb.FMul(kb.U32ToF32(pairI), cfLogFreqStep)))
		cv := kb.Cos(theta)
		sv := kb.Sin(theta)
		rot0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		rot1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		kb.StoreSharedF32(smemVal, ptrSVal, d, kb.Select(kb.TF32, isHi, rot1, rot0))
	})
	kb.WorkgroupBarrier()
	finalVal = kb.LoadSharedF32(smemVal, ptrSVal, d)

	// Store Q back or quantize K & V to INT8 KV cache
	kb.If(isQ, func() {
		kb.StoreF32(qFullBuf, qIdx, finalVal)
	})
	kb.If(kb.IEq(kb.Select(kb.TU32, isQ, kb.C1, kb.C0), kb.C0), func() {
		cellHead := kb.IAdd(kb.IMul(slot, kb.C2), kvh) // slot*2 + kvh
		cacheIdx := kb.IAdd(kb.IMul(cellHead, c256), d)

		// Quantize K
		kAbsMax := wgMax8(kb.FAbs(finalVal))
		kScale := kb.FMax(kb.FDiv(kAbsMax, cf127), cfMinSc)
		kb.StoreS8(kCacheS8, cacheIdx, quantToS8(finalVal, kb.FDiv(kb.CF1, kScale)))
		kb.If(kb.IEq(d, kb.C0), func() { kb.StoreF32(kScBuf, cellHead, kScale) })

		// Quantize V
		vVal := kb.LoadF32(vInBuf, kIdx)
		vAbsMax := wgMax8(kb.FAbs(vVal))
		vScale := kb.FMax(kb.FDiv(vAbsMax, cf127), cfMinSc)
		kb.StoreS8(vCacheS8, cacheIdx, quantToS8(vVal, kb.FDiv(kb.CF1, vScale)))
		kb.If(kb.IEq(d, kb.C0), func() { kb.StoreF32(vScBuf, cellHead, vScale) })
	})

	return kb.EndMain()
}

// QSAAttentionPushConst is for QSAAttentionShader (24 WGs x 256 threads).
type QSAAttentionPushConst struct {
	QFullAddr  uint64 // [24 * 512] F32 (interleaved Q_256, Gate_256)
	KCacheAddr uint64 // [maxCells * 2 * 256] int8
	VCacheAddr uint64 // [maxCells * 2 * 256] int8
	KScaleAddr uint64 // [maxCells * 2] F32
	VScaleAddr uint64 // [maxCells * 2] F32
	SelAddr    uint64 // [width] uint32 selected KV cell slots
	OutAddr    uint64 // [24 * 256] F32
	Width      uint32 // number of selected KV cells (<= 2051)
	Pad        uint32
}

// QSAAttentionShader computes GQA attention (kv_h = q_h / 12) over INT8 KV cache + sigmoid(Gate) output gating.
// 24 WGs x 256 threads (1 WG per query head qh, 1 thread per dim d in 0..255).
func QSAAttentionShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	// Per-thread local state for online softmax (m, l, acc) using function variables
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vAcc, StorageFunction)

	kb.M.Op(OpStore, vMax, kb.M.ConstantF32(kb.TF32, -1e30))
	kb.M.Op(OpStore, vSum, kb.CF0)
	kb.M.Op(OpStore, vAcc, kb.CF0)

	qh := kb.WGIdX()
	d := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5)

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
	vCacheS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(2, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	width := kb.LoadPC(7, kb.TU32)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	// Trap 6: kv_h = q_h / 12
	kvh := kb.UDiv(qh, c12)
	qBase := kb.IMul(qh, c512)
	qVal := kb.LoadF32(qFullBuf, kb.IAdd(qBase, d))
	gateVal := kb.LoadF32(qFullBuf, kb.IAdd(kb.IAdd(qBase, c256), d))

	kb.ForU32(kb.C0, width, kb.C1, func(si uint32) {
		slot := kb.LoadU32(selBuf, si)
		cellHead := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cIdx := kb.IAdd(kb.IMul(cellHead, c256), d)

		kSc := kb.LoadF32(kScBuf, cellHead)
		kVal := kb.FMul(kb.LoadS8AsF32(kCacheS8, cIdx), kSc)

		// 256-dim Q.K dot via subgroup + smem[8]
		subS := kb.SubgroupFAdd(kb.FMul(qVal, kVal))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subS) })
		kb.WorkgroupBarrier()
		dot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
		for i := uint32(1); i < 8; i++ {
			dot = kb.FAdd(dot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
		}
		kb.WorkgroupBarrier()
		logit := kb.FMul(dot, cfInvSqrt256)

		curM := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curM, vMax)
		curL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curL, vSum)
		curA := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, curA, vAcc)

		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		newL := kb.FAdd(kb.FMul(curL, alpha), p)

		vSc := kb.LoadF32(vScBuf, cellHead)
		vVal := kb.FMul(kb.LoadS8AsF32(vCacheS8, cIdx), vSc)
		newA := kb.FAdd(kb.FMul(curA, alpha), kb.FMul(p, vVal))

		kb.M.Op(OpStore, vMax, newM)
		kb.M.Op(OpStore, vSum, newL)
		kb.M.Op(OpStore, vAcc, newA)
	})

	finalL := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, finalL, vSum)
	finalA := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, finalA, vAcc)
	attn := kb.FDiv(finalA, finalL)
	gated := kb.FMul(attn, kb.Sigmoid(gateVal))
	kb.StoreF32(outBuf, kb.IAdd(kb.IMul(qh, c256), d), gated)

	return kb.EndMain()
}
