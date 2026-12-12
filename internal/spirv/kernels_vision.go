package spirv

import "math"

// ViTLayerNormPushConst is the push constant block for ViTLayerNormShader (Grid = (N, 1, 1), local_size_x = 256).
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

// ViTLayerNormShader computes exact F32 LayerNorm over [N, D] (D <= 1280, e.g. D=1152).
// Grid = (N, 1, 1), local_size_x = 256 (8 Wave32s, 64B LDS).
func ViTLayerNormShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	nTok := kb.LoadPC(4, kb.TU32)
	kb.If(kb.ULt(t, nTok), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		D := kb.LoadPC(5, kb.TU32)
		eps := kb.LoadPC(6, kb.TF32)

		rowBase := kb.IMul(t, D)
		c256 := kb.M.ConstantU32(kb.TU32, 256)

		// Pass 1: mean
		kb.M.Op(OpStore, vSum, kb.CF0)
		kb.ForU32(lid, D, c256, func(d uint32) {
			x := kb.LoadF32(srcBuf, kb.IAdd(rowBase, d))
			cur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, cur, vSum)
			kb.M.Op(OpStore, vSum, kb.FAdd(cur, x))
		})
		lSum := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, lSum, vSum)
		wSum := kb.SubgroupFAdd(lSum)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrRed, subID, wSum) })
		kb.WorkgroupBarrier()
		totSum := kb.CF0
		for w := uint32(0); w < 8; w++ {
			totSum = kb.FAdd(totSum, kb.LoadSharedF32(smemRed, ptrRed, kb.M.ConstantU32(kb.TU32, w)))
		}
		invD := kb.FDiv(kb.CF1, kb.U32ToF32(D))
		mean := kb.FMul(totSum, invD)
		kb.WorkgroupBarrier()

		// Pass 2: variance
		kb.M.Op(OpStore, vSum, kb.CF0)
		kb.ForU32(lid, D, c256, func(d uint32) {
			diff := kb.FSub(kb.LoadF32(srcBuf, kb.IAdd(rowBase, d)), mean)
			cur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, cur, vSum)
			kb.M.Op(OpStore, vSum, kb.FAdd(cur, kb.FMul(diff, diff)))
		})
		lVar := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, lVar, vSum)
		wVar := kb.SubgroupFAdd(lVar)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrRed, subID, wVar) })
		kb.WorkgroupBarrier()
		totVar := kb.CF0
		for w := uint32(0); w < 8; w++ {
			totVar = kb.FAdd(totVar, kb.LoadSharedF32(smemRed, ptrRed, kb.M.ConstantU32(kb.TU32, w)))
		}
		invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totVar, invD), eps)))

		// Pass 3: normalize + affine
		kb.ForU32(lid, D, c256, func(d uint32) {
			x := kb.LoadF32(srcBuf, kb.IAdd(rowBase, d))
			w := kb.LoadF32(wBuf, d)
			b := kb.LoadF32(bBuf, d)
			out := kb.FAdd(kb.FMul(kb.FMul(kb.FSub(x, mean), invStd), w), b)
			kb.StoreF32(dstBuf, kb.IAdd(rowBase, d), out)
		})
	})
	return kb.EndMain()
}

// ViTBF16GemmPushConst is the push constant block for ViTBF16GemmShader.
// Grid = ((N+63)/64, (M+63)/64, 1), local_size_x = 256.
type ViTBF16GemmPushConst struct {
	XAddr   uint64 // [M, K] F32
	WAddr   uint64 // [N, K] BF16 (row-major: row n has K BF16 elements)
	BAddr   uint64 // [N] F32 (optional, used if Flags&1 != 0)
	ResAddr uint64 // [M, N] F32 (optional residual to add, used if Flags&4 != 0)
	YAddr   uint64 // [M, N] F32 (may alias ResAddr)
	M       uint32
	N       uint32
	K       uint32
	Flags   uint32 // bit 0: +bias, bit 1: GELU, bit 2: +residual
}

// ViTBF16GemmShader computes Y[M, N] = act(X[M, K] @ W_bf16[N, K]^T + bias) + res.
// Tiled BM=64, BN=64, BK=16 with 256 threads (16x16 thread grid, 4x4 register tile per thread, 8 KiB LDS).
func ViTBF16GemmShader() []uint32 {
	const (
		localX = 256
		BM     = 64
		BN     = 64
		BK     = 16
	)
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	smemA, ptrSA := kb.DeclareWorkgroupF32(BM * BK) // 1024 F32 = 4 KiB
	smemB, ptrSB := kb.DeclareWorkgroupF32(BN * BK) // 1024 F32 = 4 KiB
	kb.BeginMain(localX)

	// Declare all function-scope variables in the entry block (SPIR-V rule).
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var acc [16]uint32
	for i := 0; i < 16; i++ {
		acc[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, acc[i], StorageFunction)
	}
	vTmp := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vTmp, StorageFunction)
	vOut := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vOut, StorageFunction)

	for i := 0; i < 16; i++ {
		kb.M.Op(OpStore, acc[i], kb.CF0)
	}

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	wBuf := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(1, kb.TU64))
	bAddr := kb.LoadPC(2, kb.TU64)
	resAddr := kb.LoadPC(3, kb.TU64)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	M := kb.LoadPC(5, kb.TU32)
	N := kb.LoadPC(6, kb.TU32)
	K := kb.LoadPC(7, kb.TU32)
	flags := kb.LoadPC(8, kb.TU32)

	lid := kb.LocalIdx()
	wgN := kb.WGIdX()
	wgM := kb.WGIdY()

	c4 := kb.C4
	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c15 := kb.M.ConstantU32(kb.TU32, 15)

	mTileBase := kb.IMul(wgM, c64)
	nTileBase := kb.IMul(wgN, c64)

	// 16x16 thread layout: ty = lid / 16 (0..15), tx = lid % 16 (0..15)
	// Each thread computes 4 rows (ty*4 + r) x 4 cols (tx*4 + c).
	ty := kb.Shr(lid, c4)
	tx := kb.BitAnd(lid, c15)
	tmBase := kb.Shl(ty, kb.C2)
	tnBase := kb.Shl(tx, kb.C2)

	// Cooperative load indices: 256 threads load 64x16 = 1024 elements (4 elements/thread)
	// Row = ty + p*16 (p=0..3), Col = tx (0..15)
	kb.ForU32(kb.C0, K, c16, func(k0 uint32) {
		kCol := kb.IAdd(k0, tx)
		kValid := kb.ULt(kCol, K)
		for p := uint32(0); p < 4; p++ {
			rowLocal := kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, p*16))
			smIdx := kb.IAdd(kb.Shl(rowLocal, c4), tx)

			// Load A[mTileBase + rowLocal, k0 + tx]
			mIdx := kb.IAdd(mTileBase, rowLocal)
			kb.M.Op(OpStore, vTmp, kb.CF0)
			kb.If(kb.LogAnd(kb.ULt(mIdx, M), kValid), func() {
				kb.M.Op(OpStore, vTmp, kb.LoadF32(xBuf, kb.IAdd(kb.IMul(mIdx, K), kCol)))
			})
			aVal := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, aVal, vTmp)
			kb.StoreSharedF32(smemA, ptrSA, smIdx, aVal)

			// Load B[nTileBase + rowLocal, k0 + tx] (BF16 -> F32)
			nIdx := kb.IAdd(nTileBase, rowLocal)
			kb.M.Op(OpStore, vTmp, kb.CF0)
			kb.If(kb.LogAnd(kb.ULt(nIdx, N), kValid), func() {
				u16 := kb.LoadU16AsU32(wBuf, kb.IAdd(kb.IMul(nIdx, K), kCol))
				bf := kb.U32BitsToF32(kb.Shl(u16, c16))
				kb.M.Op(OpStore, vTmp, bf)
			})
			bVal := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, bVal, vTmp)
			kb.StoreSharedF32(smemB, ptrSB, smIdx, bVal)
		}
		kb.WorkgroupBarrier()

		// Compute 4x4 outer product over kk = 0..15
		kb.ForU32(kb.C0, c16, kb.C1, func(kk uint32) {
			var aReg [4]uint32
			var bReg [4]uint32
			for r := uint32(0); r < 4; r++ {
				mr := kb.IAdd(tmBase, kb.M.ConstantU32(kb.TU32, r))
				aReg[r] = kb.LoadSharedF32(smemA, ptrSA, kb.IAdd(kb.Shl(mr, c4), kk))
			}
			for c := uint32(0); c < 4; c++ {
				nc := kb.IAdd(tnBase, kb.M.ConstantU32(kb.TU32, c))
				bReg[c] = kb.LoadSharedF32(smemB, ptrSB, kb.IAdd(kb.Shl(nc, c4), kk))
			}
			for r := 0; r < 4; r++ {
				for c := 0; c < 4; c++ {
					cur := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, cur, acc[r*4+c])
					kb.M.Op(OpStore, acc[r*4+c], kb.FMA(aReg[r], bReg[c], cur))
				}
			}
		})
		kb.WorkgroupBarrier()
	})

	// Epilogue: optional bias (bit 0), GELU (bit 1), residual add (bit 2)
	hasBias := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
	hasGelu := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)
	hasRes := kb.INe(kb.BitAnd(flags, kb.C4), kb.C0)
	bBuf := kb.U64ToBuf(kb.PtrBufF32, bAddr)
	resBuf := kb.U64ToBuf(kb.PtrBufF32, resAddr)

	cSqrt2Pi := kb.M.ConstantF32(kb.TF32, float32(math.Sqrt(2.0/math.Pi)))
	cGeluK := kb.M.ConstantF32(kb.TF32, 0.044715)
	cNeg2 := kb.M.ConstantF32(kb.TF32, -2.0)
	cClampLo := kb.M.ConstantF32(kb.TF32, -80.0)
	cClampHi := kb.M.ConstantF32(kb.TF32, 80.0)

	var biasReg [4]uint32
	for c := uint32(0); c < 4; c++ {
		nc := kb.IAdd(nTileBase, kb.IAdd(tnBase, kb.M.ConstantU32(kb.TU32, c)))
		kb.M.Op(OpStore, vTmp, kb.CF0)
		kb.If(kb.LogAnd(hasBias, kb.ULt(nc, N)), func() {
			kb.M.Op(OpStore, vTmp, kb.LoadF32(bBuf, nc))
		})
		bv := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, bv, vTmp)
		biasReg[c] = bv
	}

	for r := uint32(0); r < 4; r++ {
		mIdx := kb.IAdd(mTileBase, kb.IAdd(tmBase, kb.M.ConstantU32(kb.TU32, r)))
		kb.If(kb.ULt(mIdx, M), func() {
			rowOff := kb.IMul(mIdx, N)
			for c := uint32(0); c < 4; c++ {
				nIdx := kb.IAdd(nTileBase, kb.IAdd(tnBase, kb.M.ConstantU32(kb.TU32, c)))
				kb.If(kb.ULt(nIdx, N), func() {
					val := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, val, acc[r*4+c])
					val = kb.FAdd(val, biasReg[c])
					kb.M.Op(OpStore, vOut, val)

					kb.If(hasGelu, func() {
						x := val
						x3 := kb.FMul(kb.FMul(x, x), x)
						y := kb.FMul(cSqrt2Pi, kb.FAdd(x, kb.FMul(cGeluK, x3)))
						eArg := kb.FMul(cNeg2, y)
						eArg = kb.FMax(cClampLo, kb.Select(kb.TF32, kb.FGt(eArg, cClampHi), cClampHi, eArg))
						g := kb.FDiv(x, kb.FAdd(kb.CF1, kb.Exp(eArg)))
						kb.M.Op(OpStore, vOut, g)
					})
					kb.If(hasRes, func() {
						cur := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, cur, vOut)
						rv := kb.LoadF32(resBuf, kb.IAdd(rowOff, nIdx))
						kb.M.Op(OpStore, vOut, kb.FAdd(cur, rv))
					})
					finalVal := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, finalVal, vOut)
					kb.StoreF32(yBuf, kb.IAdd(rowOff, nIdx), finalVal)
				})
			}
		})
	}
	return kb.EndMain()
}

// ViT2DRoPEPushConst is the push constant block for ViT2DRoPEShader.
// Grid = (N, NumHeads, 1), local_size_x = 64.
type ViT2DRoPEPushConst struct {
	QKVAddr  uint64  // [N, 3 * D] F32 (in-place on Q and K)
	N        uint32
	GridW    uint32
	D        uint32  // 1152
	HeadDim  uint32  // 72 (half=36: 18 Y pairs + 18 X pairs)
	ThetaLog float32 // -2.0 * ln(10000.0) / 36.0
	Pad      uint32
}

// ViT2DRoPEShader applies Qwen3-VL 2D Vision RoPE in-place to Q and K inside QKV[N, 3*D].
// Pairs d in 0..17 use py = t / GridW; pairs d in 18..35 use px = t % GridW; NeoX pair (d, d+36).
func ViT2DRoPEShader() []uint32 {
	const localX = 64
	pcTypes := []uint32{PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32}
	pcOffs := []uint32{0, 8, 12, 16, 20, 24, 28}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	kb.BeginMain(localX)

	t := kb.WGIdX()
	h := kb.WGIdY()
	lid := kb.LocalIdx()

	N := kb.LoadPC(1, kb.TU32)
	gridW := kb.LoadPC(2, kb.TU32)
	D := kb.LoadPC(3, kb.TU32)
	headDim := kb.LoadPC(4, kb.TU32)
	thetaLog := kb.LoadPC(5, kb.TF32)

	half := kb.Shr(headDim, kb.C1) // 36
	qtr := kb.Shr(half, kb.C1)     // 18

	kb.If(kb.LogAnd(kb.ULt(t, N), kb.ULt(lid, half)), func() {
		qkvBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		py := kb.UDiv(t, gridW)
		px := kb.UMod(t, gridW)
		isX := kb.UGe(lid, qtr)
		coord := kb.Select(kb.TU32, isX, px, py)
		kIdx := kb.Select(kb.TU32, isX, kb.ISub(lid, qtr), lid)
		invFreq := kb.Exp(kb.FMul(kb.U32ToF32(kIdx), thetaLog))
		angle := kb.FMul(kb.U32ToF32(coord), invFreq)
		cv := kb.Cos(angle)
		sv := kb.Sin(angle)

		c3 := kb.C3
		rowBase := kb.IMul(t, kb.IMul(c3, D))
		hOff := kb.IMul(h, headDim)

		// Rotate Q[t, h, lid] and Q[t, h, lid+half]
		q0Idx := kb.IAdd(rowBase, kb.IAdd(hOff, lid))
		q1Idx := kb.IAdd(q0Idx, half)
		q0 := kb.LoadF32(qkvBuf, q0Idx)
		q1 := kb.LoadF32(qkvBuf, q1Idx)
		kb.StoreF32(qkvBuf, q0Idx, kb.FSub(kb.FMul(q0, cv), kb.FMul(q1, sv)))
		kb.StoreF32(qkvBuf, q1Idx, kb.FAdd(kb.FMul(q0, sv), kb.FMul(q1, cv)))

		// Rotate K[t, h, lid] and K[t, h, lid+half]
		k0Idx := kb.IAdd(q0Idx, D)
		k1Idx := kb.IAdd(k0Idx, half)
		k0 := kb.LoadF32(qkvBuf, k0Idx)
		k1 := kb.LoadF32(qkvBuf, k1Idx)
		kb.StoreF32(qkvBuf, k0Idx, kb.FSub(kb.FMul(k0, cv), kb.FMul(k1, sv)))
		kb.StoreF32(qkvBuf, k1Idx, kb.FAdd(kb.FMul(k0, sv), kb.FMul(k1, cv)))
	})
	return kb.EndMain()
}

// ViTAttentionPushConst is the push constant block for ViTAttentionShader.
// Grid = (N, NumHeads, 1), local_size_x = 32 (1 Wave32 per (query, head), zero LDS!).
type ViTAttentionPushConst struct {
	QKVAddr uint64  // [N, 3 * D] F32
	OutAddr uint64  // [N, D] F32
	N       uint32
	D       uint32  // 1152
	HeadDim uint32  // 72 (must be <= 96)
	Scale   float32 // 1 / sqrt(72)
}

// ViTAttentionShader computes exact bidirectional multi-head self-attention for ViT (head_dim <= 96, e.g. 72).
// Zero-LDS Wave32 online FlashAttention: 1 Wave32 per (query i, head h), 3 dims/lane in VGPRs.
func ViTAttentionShader() []uint32 {
	const localX = 32
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32}
	pcOffs := []uint32{0, 8, 16, 20, 24, 28}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vTmp := kb.M.NewID()
	vm := kb.M.NewID()
	vl := kb.M.NewID()
	vo0 := kb.M.NewID()
	vo1 := kb.M.NewID()
	vo2 := kb.M.NewID()
	for _, v := range []uint32{vTmp, vm, vl, vo0, vo1, vo2} {
		kb.M.Op(OpVariable, tPtrFnF32, v, StorageFunction)
	}

	i := kb.WGIdX()
	h := kb.WGIdY()
	lane := kb.LocalIdx() // 0..31

	N := kb.LoadPC(2, kb.TU32)
	D := kb.LoadPC(3, kb.TU32)
	headDim := kb.LoadPC(4, kb.TU32)
	scale := kb.LoadPC(5, kb.TF32)

	kb.If(kb.ULt(i, N), func() {
		qkvBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))

		c3 := kb.C3
		c32 := kb.C32
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		strideQKV := kb.IMul(c3, D)
		hOff := kb.IMul(h, headDim)
		twoD := kb.Shl(D, kb.C1)

		d0 := lane
		d1 := kb.IAdd(lane, c32)
		d2 := kb.IAdd(lane, c64)
		v0 := kb.ULt(d0, headDim)
		v1 := kb.ULt(d1, headDim)
		v2 := kb.ULt(d2, headDim)

		loadDim := func(base, d, valid uint32) uint32 {
			kb.M.Op(OpStore, vTmp, kb.CF0)
			kb.If(valid, func() {
				kb.M.Op(OpStore, vTmp, kb.LoadF32(qkvBuf, kb.IAdd(base, d)))
			})
			r := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, r, vTmp)
			return r
		}

		qBase := kb.IAdd(kb.IMul(i, strideQKV), hOff)
		q0 := loadDim(qBase, d0, v0)
		q1 := loadDim(qBase, d1, v1)
		q2 := loadDim(qBase, d2, v2)

		kb.M.Op(OpStore, vm, kb.M.ConstantF32(kb.TF32, -1e30))
		kb.M.Op(OpStore, vl, kb.CF0)
		kb.M.Op(OpStore, vo0, kb.CF0)
		kb.M.Op(OpStore, vo1, kb.CF0)
		kb.M.Op(OpStore, vo2, kb.CF0)

		kb.ForU32(kb.C0, N, kb.C1, func(j uint32) {
			jRow := kb.IMul(j, strideQKV)
			kBase := kb.IAdd(jRow, kb.IAdd(D, hOff))
			k0 := loadDim(kBase, d0, v0)
			k1 := loadDim(kBase, d1, v1)
			k2 := loadDim(kBase, d2, v2)
			part := kb.FAdd(kb.FAdd(kb.FMul(q0, k0), kb.FMul(q1, k1)), kb.FMul(q2, k2))
			dot := kb.FMul(kb.SubgroupFAdd(part), scale)

			mCur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, mCur, vm)
			mNew := kb.FMax(mCur, dot)
			alpha := kb.Exp(kb.FSub(mCur, mNew))
			p := kb.Exp(kb.FSub(dot, mNew))

			lCur := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, lCur, vl)
			kb.M.Op(OpStore, vl, kb.FAdd(kb.FMul(lCur, alpha), p))
			kb.M.Op(OpStore, vm, mNew)

			vBase := kb.IAdd(jRow, kb.IAdd(twoD, hOff))
			vv0 := loadDim(vBase, d0, v0)
			vv1 := loadDim(vBase, d1, v1)
			vv2 := loadDim(vBase, d2, v2)

			c0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, c0, vo0)
			kb.M.Op(OpStore, vo0, kb.FAdd(kb.FMul(c0, alpha), kb.FMul(p, vv0)))
			c1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, c1, vo1)
			kb.M.Op(OpStore, vo1, kb.FAdd(kb.FMul(c1, alpha), kb.FMul(p, vv1)))
			c2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, c2, vo2)
			kb.M.Op(OpStore, vo2, kb.FAdd(kb.FMul(c2, alpha), kb.FMul(p, vv2)))
		})

		lFin := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, lFin, vl)
		invL := kb.FDiv(kb.CF1, lFin)
		outBase := kb.IAdd(kb.IMul(i, D), hOff)
		o0 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, o0, vo0)
		o1 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, o1, vo1)
		o2 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, o2, vo2)

		kb.If(v0, func() { kb.StoreF32(outBuf, kb.IAdd(outBase, d0), kb.FMul(o0, invL)) })
		kb.If(v1, func() { kb.StoreF32(outBuf, kb.IAdd(outBase, d1), kb.FMul(o1, invL)) })
		kb.If(v2, func() { kb.StoreF32(outBuf, kb.IAdd(outBase, d2), kb.FMul(o2, invL)) })
	})
	return kb.EndMain()
}

// ViTSpatialMergePushConst is the push constant block for ViTSpatialMergeShader.
// Grid = (MergedW * MergedH, 1, 1), local_size_x = 256.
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

// ViTSpatialMergeShader concatenates SM x SM spatial patches into [MergedN, SM*SM*D].
func ViTSpatialMergeShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 20, 24, 28, 32, 36}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	kb.BeginMain(localX)

	mIdx := kb.WGIdX()
	lid := kb.LocalIdx()
	mergedN := kb.LoadPC(4, kb.TU32)
	kb.If(kb.ULt(mIdx, mergedN), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		gridW := kb.LoadPC(2, kb.TU32)
		mergedW := kb.LoadPC(3, kb.TU32)
		D := kb.LoadPC(5, kb.TU32)
		sm := kb.LoadPC(6, kb.TU32)

		my := kb.UDiv(mIdx, mergedW)
		mx := kb.UMod(mIdx, mergedW)
		sm2 := kb.IMul(sm, sm)
		outDim := kb.IMul(sm2, D)
		dstRow := kb.IMul(mIdx, outDim)
		c256 := kb.M.ConstantU32(kb.TU32, 256)

		kb.ForU32(lid, outDim, c256, func(j uint32) {
			sub := kb.UDiv(j, D)
			d := kb.UMod(j, D)
			dy := kb.UDiv(sub, sm)
			dx := kb.UMod(sub, sm)
			py := kb.IAdd(kb.IMul(my, sm), dy)
			px := kb.IAdd(kb.IMul(mx, sm), dx)
			pIdx := kb.IAdd(kb.IMul(py, gridW), px)
			val := kb.LoadF32(srcBuf, kb.IAdd(kb.IMul(pIdx, D), d))
			kb.StoreF32(dstBuf, kb.IAdd(dstRow, j), val)
		})
	})
	return kb.EndMain()
}
