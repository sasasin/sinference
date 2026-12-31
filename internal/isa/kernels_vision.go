package isa

import (
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// ViTLayerNormPushConst is the 48-byte kernarg block for ViTLayerNormSpec.
type ViTLayerNormPushConst struct {
	SrcAddr uint64 // [N, D] F32
	DstAddr uint64 // [N, D] F32 (may alias SrcAddr)
	WAddr   uint64 // [D] F32
	BAddr   uint64 // [D] F32
	N       uint32
	D       uint32 // 1152
	Eps     float32
	Pad     uint32
}

// ViTLayerNormSpec computes exact F32 LayerNorm over [N, D]. Grid = (N, 1, 1), localX = 256.
func ViTLayerNormSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("vit_layer_norm", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36, 40, 44})
	smemRed := kb.DeclareSharedF32(8)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	nTok := kb.ArgU32(4)
	kb.If(kb.ULt(t, nTok), func() {
		srcAddr := kb.ArgU64(0)
		dstAddr := kb.ArgU64(1)
		wAddr := kb.ArgU64(2)
		bAddr := kb.ArgU64(3)
		D := kb.ArgU32(5)
		eps := kb.ArgF32(6)

		rowBase := kb.IMul(t, D)
		c256 := kb.U32(256)

		kb.StoreLocal(vSum, kb.CF0)
		kb.ForU32(lid, D, c256, func(d ir.Val) {
			kb.StoreLocal(vSum, kb.FAdd(kb.LoadLocal(vSum), kb.LoadF32(srcAddr, kb.IAdd(rowBase, d))))
		})
		wSum := kb.SubgroupFAdd(kb.LoadLocal(vSum))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, wSum) })
		kb.WorkgroupBarrier()
		totSum := kb.CF0
		for w := range uint32(8) {
			totSum = kb.FAdd(totSum, kb.LoadShared(smemRed, kb.U32(w)))
		}
		invD := kb.FDiv(kb.CF1, kb.U32ToF32(D))
		mean := kb.FMul(totSum, invD)
		kb.WorkgroupBarrier()

		kb.StoreLocal(vSum, kb.CF0)
		kb.ForU32(lid, D, c256, func(d ir.Val) {
			diff := kb.FSub(kb.LoadF32(srcAddr, kb.IAdd(rowBase, d)), mean)
			kb.StoreLocal(vSum, kb.FMA(diff, diff, kb.LoadLocal(vSum)))
		})
		wVar := kb.SubgroupFAdd(kb.LoadLocal(vSum))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, wVar) })
		kb.WorkgroupBarrier()
		totVar := kb.CF0
		for w := range uint32(8) {
			totVar = kb.FAdd(totVar, kb.LoadShared(smemRed, kb.U32(w)))
		}
		invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totVar, invD), eps)))

		kb.ForU32(lid, D, c256, func(d ir.Val) {
			x := kb.LoadF32(srcAddr, kb.IAdd(rowBase, d))
			w := kb.LoadF32(wAddr, d)
			b := kb.LoadF32(bAddr, d)
			kb.StoreF32(dstAddr, kb.IAdd(rowBase, d), kb.FMA(kb.FMul(kb.FSub(x, mean), invStd), w, b))
		})
	})
	return kb.Build()
}

// ViTBF16GemmPushConst is the 56-byte kernarg block for ViTBF16GemmSpec.
type ViTBF16GemmPushConst struct {
	XAddr   uint64 // [M, K] F32
	WAddr   uint64 // [N, K] BF16
	BAddr   uint64 // [N] F32 (Flags&1)
	ResAddr uint64 // [M, N] F32 (Flags&4)
	YAddr   uint64 // [M, N] F32
	M       uint32
	N       uint32
	K       uint32
	Flags   uint32 // bit 0: +bias, bit 1: GELU, bit 2: +residual
}

// ViTBF16GemmSpec computes Y[M, N] = act(X[M, K] @ W_bf16[N, K]^T + bias) + res.
// Grid = ((N+63)/64, (M+63)/64, 1), localX = 256.
func ViTBF16GemmSpec() rdna4.KernelSpec {
	const (
		localX = 256
		BM     = 64
		BN     = 64
		BK     = 16
	)
	kb := NewKB("vit_bf16_gemm", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 40, 44, 48, 52})
	b := newViTBF16GemmBuilder(kb, BM, BN, BK)
	b.emitMainLoop()
	b.emitEpilogue()
	return kb.Build()
}

type vitBF16GemmBuilder struct {
	kb                                  *KB
	smemA, smemB                        ir.SharedArray
	acc                                 [16]ir.LocalVar
	vTmp, vOut                          ir.LocalVar
	xAddr, wAddr, bAddr, resAddr, yAddr ir.Val
	mDim, nDim, kDim, flags             ir.Val
	mTileBase, nTileBase, ty, tx        ir.Val
	tmBase, tnBase                      ir.Val
}

func newViTBF16GemmBuilder(kb *KB, bm, bn, bk uint32) *vitBF16GemmBuilder {
	smemA := kb.DeclareSharedF32(bm * bk)
	smemB := kb.DeclareSharedF32(bn * bk)
	var acc [16]ir.LocalVar
	for i := range 16 {
		acc[i] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	vTmp := kb.DeclareLocal(ir.TF32, kb.CF0)
	vOut := kb.DeclareLocal(ir.TF32, kb.CF0)

	xAddr := kb.ArgU64(0)
	wAddr := kb.ArgU64(1)
	bAddr := kb.ArgU64(2)
	resAddr := kb.ArgU64(3)
	yAddr := kb.ArgU64(4)
	mDim := kb.ArgU32(5)
	nDim := kb.ArgU32(6)
	kDim := kb.ArgU32(7)
	flags := kb.ArgU32(8)

	lid := kb.LocalIdx()
	wgN := kb.WGIdX()
	wgM := kb.WGIdY()

	c15 := kb.U32(15)
	c64 := kb.U32(64)
	mTileBase := kb.IMul(wgM, c64)
	nTileBase := kb.IMul(wgN, c64)
	ty := kb.Shr(lid, kb.C4)
	tx := kb.BitAnd(lid, c15)
	return &vitBF16GemmBuilder{
		kb:        kb,
		smemA:     smemA,
		smemB:     smemB,
		acc:       acc,
		vTmp:      vTmp,
		vOut:      vOut,
		xAddr:     xAddr,
		wAddr:     wAddr,
		bAddr:     bAddr,
		resAddr:   resAddr,
		yAddr:     yAddr,
		mDim:      mDim,
		nDim:      nDim,
		kDim:      kDim,
		flags:     flags,
		mTileBase: mTileBase,
		nTileBase: nTileBase,
		ty:        ty,
		tx:        tx,
		tmBase:    kb.Shl(ty, kb.C2),
		tnBase:    kb.Shl(tx, kb.C2),
	}
}

func (b *vitBF16GemmBuilder) emitMainLoop() {
	kb := b.kb
	kb.ForU32(kb.C0, b.kDim, kb.C16, func(k0 ir.Val) {
		kCol := kb.IAdd(k0, b.tx)
		kValid := kb.ULt(kCol, b.kDim)
		for p := range uint32(4) {
			rowLocal := kb.IAdd(b.ty, kb.U32(p*16))
			smIdx := kb.IAdd(kb.Shl(rowLocal, kb.C4), b.tx)

			mIdx := kb.IAdd(b.mTileBase, rowLocal)
			kb.StoreLocal(b.vTmp, kb.CF0)
			kb.If(kb.LogAnd(kb.ULt(mIdx, b.mDim), kValid), func() {
				kb.StoreLocal(b.vTmp, kb.LoadF32(b.xAddr, kb.IAdd(kb.IMul(mIdx, b.kDim), kCol)))
			})
			kb.StoreShared(b.smemA, smIdx, kb.LoadLocal(b.vTmp))

			nIdx := kb.IAdd(b.nTileBase, rowLocal)
			kb.StoreLocal(b.vTmp, kb.CF0)
			kb.If(kb.LogAnd(kb.ULt(nIdx, b.nDim), kValid), func() {
				kb.StoreLocal(b.vTmp, kb.UnpackBF16Low(kb.LoadU16(b.wAddr, kb.IAdd(kb.IMul(nIdx, b.kDim), kCol))))
			})
			kb.StoreShared(b.smemB, smIdx, kb.LoadLocal(b.vTmp))
		}
		kb.WorkgroupBarrier()

		kb.ForU32(kb.C0, kb.C16, kb.C1, func(kk ir.Val) {
			var aReg, bReg [4]ir.Val
			for r := range uint32(4) {
				mr := kb.IAdd(b.tmBase, kb.U32(r))
				aReg[r] = kb.LoadShared(b.smemA, kb.IAdd(kb.Shl(mr, kb.C4), kk))
			}
			for c := range uint32(4) {
				nc := kb.IAdd(b.tnBase, kb.U32(c))
				bReg[c] = kb.LoadShared(b.smemB, kb.IAdd(kb.Shl(nc, kb.C4), kk))
			}
			for r := range 4 {
				for c := range 4 {
					kb.StoreLocal(b.acc[r*4+c], kb.FMA(aReg[r], bReg[c], kb.LoadLocal(b.acc[r*4+c])))
				}
			}
		})
		kb.WorkgroupBarrier()
	})
}

func (b *vitBF16GemmBuilder) emitEpilogue() {
	kb := b.kb
	hasBias := kb.INe(kb.BitAnd(b.flags, kb.C1), kb.C0)
	hasGelu := kb.INe(kb.BitAnd(b.flags, kb.C2), kb.C0)
	hasRes := kb.INe(kb.BitAnd(b.flags, kb.C4), kb.C0)

	cSqrt2Pi := kb.F32(float32(math.Sqrt(2.0 / math.Pi)))
	cGeluK := kb.F32(0.044715)
	cNeg2 := kb.F32(-2.0)
	cClampLo := kb.F32(-80.0)
	cClampHi := kb.F32(80.0)

	var biasReg [4]ir.Val
	for c := range uint32(4) {
		nc := kb.IAdd(b.nTileBase, kb.IAdd(b.tnBase, kb.U32(c)))
		kb.StoreLocal(b.vTmp, kb.CF0)
		kb.If(kb.LogAnd(hasBias, kb.ULt(nc, b.nDim)), func() {
			kb.StoreLocal(b.vTmp, kb.LoadF32(b.bAddr, nc))
		})
		biasReg[c] = kb.LoadLocal(b.vTmp)
	}

	for r := range uint32(4) {
		mIdx := kb.IAdd(b.mTileBase, kb.IAdd(b.tmBase, kb.U32(r)))
		kb.If(kb.ULt(mIdx, b.mDim), func() {
			rowOff := kb.IMul(mIdx, b.nDim)
			for c := range uint32(4) {
				nIdx := kb.IAdd(b.nTileBase, kb.IAdd(b.tnBase, kb.U32(c)))
				kb.If(kb.ULt(nIdx, b.nDim), func() {
					val := kb.FAdd(kb.LoadLocal(b.acc[r*4+c]), biasReg[c])
					kb.StoreLocal(b.vOut, val)

					kb.If(hasGelu, func() {
						x := val
						x3 := kb.FMul(kb.FMul(x, x), x)
						y := kb.FMul(cSqrt2Pi, kb.FMA(cGeluK, x3, x))
						eArg := kb.FClamp(kb.FMul(cNeg2, y), cClampLo, cClampHi)
						kb.StoreLocal(b.vOut, kb.FDiv(x, kb.FAdd(kb.CF1, kb.Exp(eArg))))
					})
					kb.If(hasRes, func() {
						kb.StoreLocal(b.vOut, kb.FAdd(kb.LoadLocal(b.vOut), kb.LoadF32(b.resAddr, kb.IAdd(rowOff, nIdx))))
					})
					kb.StoreF32(b.yAddr, kb.IAdd(rowOff, nIdx), kb.LoadLocal(b.vOut))
				})
			}
		})
	}
}

// ViT2DRoPEPushConst is the 32-byte kernarg block for ViT2DRoPESpec.
type ViT2DRoPEPushConst struct {
	QKVAddr  uint64 // [N, 3 * D] F32
	N        uint32
	GridW    uint32
	D        uint32  // 1152
	HeadDim  uint32  // 72
	ThetaLog float32 // -2.0 * ln(10000.0) / 36.0
	Pad      uint32
}

// ViT2DRoPESpec applies Qwen3-VL 2D Vision RoPE in-place to Q and K inside QKV[N, 3*D].
// Grid = (N, NumHeads, 1), localX = 64.
func ViT2DRoPESpec() rdna4.KernelSpec {
	const localX = 64
	kb := NewKB("vit_2d_rope", localX,
		[]uint32{ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeU32},
		[]uint32{0, 8, 12, 16, 20, 24, 28})

	t := kb.WGIdX()
	h := kb.WGIdY()
	lid := kb.LocalIdx()

	N := kb.ArgU32(1)
	gridW := kb.ArgU32(2)
	D := kb.ArgU32(3)
	headDim := kb.ArgU32(4)
	thetaLog := kb.ArgF32(5)

	half := kb.Shr(headDim, kb.C1)
	qtr := kb.Shr(half, kb.C1)

	kb.If(kb.LogAnd(kb.ULt(t, N), kb.ULt(lid, half)), func() {
		qkvAddr := kb.ArgU64(0)
		py := kb.UDiv(t, gridW)
		px := kb.UMod(t, gridW)
		isX := kb.UGe(lid, qtr)
		coord := kb.Select(isX, px, py)
		kIdx := kb.Select(isX, kb.ISub(lid, qtr), lid)
		invFreq := kb.Exp(kb.FMul(kb.U32ToF32(kIdx), thetaLog))
		angle := kb.FMul(kb.U32ToF32(coord), invFreq)
		cv := kb.Cos(angle)
		sv := kb.Sin(angle)

		rowBase := kb.IMul(t, kb.IMul(kb.C3, D))
		hOff := kb.IMul(h, headDim)

		q0Idx := kb.IAdd(rowBase, kb.IAdd(hOff, lid))
		q1Idx := kb.IAdd(q0Idx, half)
		q0 := kb.LoadF32(qkvAddr, q0Idx)
		q1 := kb.LoadF32(qkvAddr, q1Idx)
		kb.StoreF32(qkvAddr, q0Idx, kb.FSub(kb.FMul(q0, cv), kb.FMul(q1, sv)))
		kb.StoreF32(qkvAddr, q1Idx, kb.FAdd(kb.FMul(q0, sv), kb.FMul(q1, cv)))

		k0Idx := kb.IAdd(q0Idx, D)
		k1Idx := kb.IAdd(k0Idx, half)
		k0 := kb.LoadF32(qkvAddr, k0Idx)
		k1 := kb.LoadF32(qkvAddr, k1Idx)
		kb.StoreF32(qkvAddr, k0Idx, kb.FSub(kb.FMul(k0, cv), kb.FMul(k1, sv)))
		kb.StoreF32(qkvAddr, k1Idx, kb.FAdd(kb.FMul(k0, sv), kb.FMul(k1, cv)))
	})
	return kb.Build()
}

// ViTAttentionPushConst is the 32-byte kernarg block for ViTAttentionSpec.
type ViTAttentionPushConst struct {
	QKVAddr uint64 // [N, 3 * D] F32
	OutAddr uint64 // [N, D] F32
	N       uint32
	D       uint32  // 1152
	HeadDim uint32  // 72 (<= 96)
	Scale   float32 // 1 / sqrt(72)
}

// ViTAttentionSpec computes bidirectional multi-head self-attention for ViT (head_dim <= 96).
// Grid = (N, NumHeads, 1), localX = 32.
func ViTAttentionSpec() rdna4.KernelSpec {
	const localX = 32
	kb := NewKB("vit_attention", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32},
		[]uint32{0, 8, 16, 20, 24, 28})

	vTmp := kb.DeclareLocal(ir.TF32, kb.CF0)
	vm := kb.DeclareLocal(ir.TF32, kb.F32(-1e30))
	vl := kb.DeclareLocal(ir.TF32, kb.CF0)
	vo0 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vo1 := kb.DeclareLocal(ir.TF32, kb.CF0)
	vo2 := kb.DeclareLocal(ir.TF32, kb.CF0)

	i := kb.WGIdX()
	h := kb.WGIdY()
	lane := kb.LocalIdx()

	N := kb.ArgU32(2)
	D := kb.ArgU32(3)
	headDim := kb.ArgU32(4)
	scale := kb.ArgF32(5)

	kb.If(kb.ULt(i, N), func() {
		qkvAddr := kb.ArgU64(0)
		outAddr := kb.ArgU64(1)

		c64 := kb.U32(64)
		strideQKV := kb.IMul(kb.C3, D)
		hOff := kb.IMul(h, headDim)
		twoD := kb.Shl(D, kb.C1)

		d0 := lane
		d1 := kb.IAdd(lane, kb.C32)
		d2 := kb.IAdd(lane, c64)
		v0 := kb.ULt(d0, headDim)
		v1 := kb.ULt(d1, headDim)
		v2 := kb.ULt(d2, headDim)

		loadDim := func(base, d, valid ir.Val) ir.Val {
			kb.StoreLocal(vTmp, kb.CF0)
			kb.If(valid, func() {
				kb.StoreLocal(vTmp, kb.LoadF32(qkvAddr, kb.IAdd(base, d)))
			})
			return kb.LoadLocal(vTmp)
		}

		qBase := kb.IAdd(kb.IMul(i, strideQKV), hOff)
		q0 := loadDim(qBase, d0, v0)
		q1 := loadDim(qBase, d1, v1)
		q2 := loadDim(qBase, d2, v2)

		kb.ForU32(kb.C0, N, kb.C1, func(j ir.Val) {
			jRow := kb.IMul(j, strideQKV)
			kBase := kb.IAdd(jRow, kb.IAdd(D, hOff))
			k0 := loadDim(kBase, d0, v0)
			k1 := loadDim(kBase, d1, v1)
			k2 := loadDim(kBase, d2, v2)
			part := kb.FMA(q2, k2, kb.FMA(q1, k1, kb.FMul(q0, k0)))
			dot := kb.FMul(kb.SubgroupFAdd(part), scale)

			mCur := kb.LoadLocal(vm)
			mNew := kb.FMax(mCur, dot)
			alpha := kb.Exp(kb.FSub(mCur, mNew))
			p := kb.Exp(kb.FSub(dot, mNew))

			kb.StoreLocal(vl, kb.FMA(kb.LoadLocal(vl), alpha, p))
			kb.StoreLocal(vm, mNew)

			vBase := kb.IAdd(jRow, kb.IAdd(twoD, hOff))
			vv0 := loadDim(vBase, d0, v0)
			vv1 := loadDim(vBase, d1, v1)
			vv2 := loadDim(vBase, d2, v2)

			kb.StoreLocal(vo0, kb.FMA(kb.LoadLocal(vo0), alpha, kb.FMul(p, vv0)))
			kb.StoreLocal(vo1, kb.FMA(kb.LoadLocal(vo1), alpha, kb.FMul(p, vv1)))
			kb.StoreLocal(vo2, kb.FMA(kb.LoadLocal(vo2), alpha, kb.FMul(p, vv2)))
		})

		invL := kb.FDiv(kb.CF1, kb.LoadLocal(vl))
		outBase := kb.IAdd(kb.IMul(i, D), hOff)
		kb.If(v0, func() { kb.StoreF32(outAddr, kb.IAdd(outBase, d0), kb.FMul(kb.LoadLocal(vo0), invL)) })
		kb.If(v1, func() { kb.StoreF32(outAddr, kb.IAdd(outBase, d1), kb.FMul(kb.LoadLocal(vo1), invL)) })
		kb.If(v2, func() { kb.StoreF32(outAddr, kb.IAdd(outBase, d2), kb.FMul(kb.LoadLocal(vo2), invL)) })
	})
	return kb.Build()
}

// ViTSpatialMergePushConst is the 40-byte kernarg block for ViTSpatialMergeSpec.
type ViTSpatialMergePushConst struct {
	SrcAddr uint64 // [GridH * GridW, D] F32
	DstAddr uint64 // [MergedH * MergedW, SM*SM*D] F32
	GridW   uint32
	MergedW uint32
	MergedN uint32 // MergedH * MergedW
	D       uint32 // 1152
	SM      uint32 // 2
	Pad     uint32
}

// ViTSpatialMergeSpec concatenates SM x SM spatial patches into [MergedN, SM*SM*D].
// Grid = (MergedW * MergedH, 1, 1), localX = 256.
func ViTSpatialMergeSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("vit_spatial_merge", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 20, 24, 28, 32, 36})

	mIdx := kb.WGIdX()
	lid := kb.LocalIdx()
	mergedN := kb.ArgU32(4)
	kb.If(kb.ULt(mIdx, mergedN), func() {
		srcAddr := kb.ArgU64(0)
		dstAddr := kb.ArgU64(1)
		gridW := kb.ArgU32(2)
		mergedW := kb.ArgU32(3)
		D := kb.ArgU32(5)
		sm := kb.ArgU32(6)

		my := kb.UDiv(mIdx, mergedW)
		mx := kb.UMod(mIdx, mergedW)
		outDim := kb.IMul(kb.IMul(sm, sm), D)
		dstRow := kb.IMul(mIdx, outDim)
		c256 := kb.U32(256)

		kb.ForU32(lid, outDim, c256, func(j ir.Val) {
			sub := kb.UDiv(j, D)
			d := kb.UMod(j, D)
			dy := kb.UDiv(sub, sm)
			dx := kb.UMod(sub, sm)
			py := kb.IAdd(kb.IMul(my, sm), dy)
			px := kb.IAdd(kb.IMul(mx, sm), dx)
			pIdx := kb.IAdd(kb.IMul(py, gridW), px)
			kb.StoreF32(dstAddr, kb.IAdd(dstRow, j), kb.LoadF32(srcAddr, kb.IAdd(kb.IMul(pIdx, D), d)))
		})
	})
	return kb.Build()
}
