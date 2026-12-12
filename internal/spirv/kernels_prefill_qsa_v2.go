package spirv

import "math"

// QSAIdxPoolPushConst is the push constant block for QSAIdxPoolKShader and QSAIdxNormQShader (72 bytes).
type QSAIdxPoolPushConst struct {
	SrcAddr         uint64 // PoolK: RawK [T, 128] f32; NormQ: IdxQ [T, 4, 128] f32 (in-place!)
	DstAddr         uint64 // PoolK: PooledK [totalB, 128] f32; NormQ: unused
	NormWAddr       uint64 // [128] f32 (idxKNorm or idxQNorm)
	BasePos         uint32 // PoolK: firstBlock*4; NormQ: basePos
	FirstBlock      uint32 // PoolK: firstBlock index in PooledK; NormQ: unused
	Count           uint32 // PoolK: newB (number of new 4-token blocks); NormQ: T
	Eps             float32
	NegTwoLnFB      float32 // -2.0 * ln(RoPEFreqBase) / RoPEDim
	Pad0            uint32
	RoPEInvFreqAddr uint64  // optional BDA to [32] F32 YaRN inv_freq (0 = unscaled NegTwoLnFB)
	RoPEMScale      float32 // optional YaRN mscale (0 = 1.0)
	Pad1            uint32
	Pos3DAddr       uint64 // optional BDA to [T*3] u32 3D Interleaved M-RoPE (posT, posH, posW); 0 = 1D RoPE
}

// QSAIdxPoolKShader computes mean-pool(4) + RMSNorm + NeoX partial RoPE(64) (+ optional YaRN / 3D M-RoPE) on GPU for all new QSA Indexer K blocks!
// Replaces 380 ms of IndexerCPU Go loops with ~0.2 ms/layer GPU compute!
// Grid = (newB, 1, 1), local_size_x = 128 (4 Wave32s, 1 dim/thread).
func QSAIdxPoolKShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeF32, PCTypeU32,
		PCTypeU64, PCTypeF32, PCTypeU32, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 60, 64}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrRed := kb.DeclareWorkgroupF32(4)
	smemV, ptrSV := kb.DeclareWorkgroupF32(128)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)
	vFreq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vFreq, StorageFunction)

	bi := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	count := kb.LoadPC(5, kb.TU32)
	kb.If(kb.ULt(bi, count), func() {
		srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		basePos := kb.LoadPC(3, kb.TU32)
		firstBlk := kb.LoadPC(4, kb.TU32)
		eps := kb.LoadPC(6, kb.TF32)
		neg2LnFB := kb.LoadPC(7, kb.TF32)

		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c32 := kb.C32
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)

		// 1. Mean pool 4 consecutive raw K rows [bi*4 + 0..3]
		rawBase := kb.IAdd(kb.IMul(bi, c512), lid)
		s0 := kb.LoadF32(srcBuf, rawBase)
		s1 := kb.LoadF32(srcBuf, kb.IAdd(rawBase, c128))
		s2 := kb.LoadF32(srcBuf, kb.IAdd(rawBase, kb.M.ConstantU32(kb.TU32, 256)))
		s3 := kb.LoadF32(srcBuf, kb.IAdd(rawBase, kb.M.ConstantU32(kb.TU32, 384)))
		mean := kb.FMul(kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3)), kb.CFQuarter)

		// 2. RMSNorm
		subSq := kb.SubgroupFAdd(kb.FMul(mean, mean))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrRed, subID, subSq) })
		kb.WorkgroupBarrier()
		totSq := kb.FAdd(
			kb.FAdd(kb.LoadSharedF32(smemRed, ptrRed, kb.C0), kb.LoadSharedF32(smemRed, ptrRed, kb.C1)),
			kb.FAdd(kb.LoadSharedF32(smemRed, ptrRed, kb.C2), kb.LoadSharedF32(smemRed, ptrRed, kb.C3)),
		)
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), eps)))
		normed := kb.FMul(kb.FMul(mean, invRMS), kb.LoadF32(normWBuf, lid))
		kb.StoreSharedF32(smemV, ptrSV, lid, normed)
		kb.WorkgroupBarrier()

		// 3. Partial NeoX RoPE (ropeDim = 64 -> half = 32) (+ optional YaRN / 3D M-RoPE) at pos = basePos + bi*4!
		invFreqAddr := kb.LoadPC(9, kb.TU64)
		mscalePC := kb.LoadPC(10, kb.TF32)
		pos3DAddr := kb.LoadPC(12, kb.TU64)
		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		dstBase := kb.IMul(kb.IAdd(firstBlk, bi), c128)
		kb.If(kb.ULt(lid, c32), func() {
			pos := kb.IAdd(basePos, kb.Shl(bi, kb.C2))
			ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, kb.Shl(bi, kb.C2), lid, pos)
			kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
				ifBuf := kb.U64ToBuf(kb.PtrBufF32, invFreqAddr)
				kb.M.Op(OpStore, vFreq, kb.LoadF32(ifBuf, lid))
			}, func() {
				kb.M.Op(OpStore, vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lid), neg2LnFB)))
			})
			freq := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, freq, vFreq)
			theta := kb.FMul(kb.U32ToF32(ropePos), freq)
			cRaw, sRaw := emitCosSinHighPrec(kb, theta)
			cv := kb.FMul(cRaw, mscale)
			sv := kb.FMul(sRaw, mscale)
			x0 := kb.LoadSharedF32(smemV, ptrSV, lid)
			x1 := kb.LoadSharedF32(smemV, ptrSV, kb.IAdd(lid, c32))
			kb.StoreF32(dstBuf, kb.IAdd(dstBase, lid), kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv)))
			kb.StoreF32(dstBuf, kb.IAdd(dstBase, kb.IAdd(lid, c32)), kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv)))
		})
		kb.If(kb.UGe(lid, c64), func() {
			kb.StoreF32(dstBuf, kb.IAdd(dstBase, lid), kb.LoadSharedF32(smemV, ptrSV, lid))
		})
	})
	return kb.EndMain()
}

// QSAIdxNormQShader computes in-place RMSNorm + NeoX partial RoPE(64) on IdxQ[t, h, 0..127] on GPU!
// Zero-LDS, zero-barrier 4-wave-per-token design: 1 Wave32 per head (subID=0..3), lane owns (lane, lane+32, lane+64, lane+96)
// so NeoX RoPE pairs (lane, lane+32) live in the SAME thread's VGPRs with 100% coalesced 128B loads/stores & 0 idle lanes!
// Grid = (1, T, 1) (or legacy (4, T, 1): handles both via wgX==0? No, callers dispatch (1, T, 1) for 4x fewer WGs!).
func QSAIdxNormQShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32, PCTypeF32, PCTypeU32,
		PCTypeU64, PCTypeF32, PCTypeU32, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 60, 64}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)
	vFreq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vFreq, StorageFunction)

	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	h := kb.Shr(lid, kb.C5) // 0..3 (1 Wave32 per head!)

	count := kb.LoadPC(5, kb.TU32)
	kb.If(kb.ULt(t, count), func() {
		qBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		basePos := kb.LoadPC(3, kb.TU32)
		eps := kb.LoadPC(6, kb.TF32)
		neg2LnFB := kb.LoadPC(7, kb.TF32)

		c32 := kb.C32
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c96 := kb.M.ConstantU32(kb.TU32, 96)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)

		qBase := kb.IAdd(kb.IMul(t, c512), kb.IMul(h, c128))
		d0 := lane
		d1 := kb.IAdd(lane, c32)
		d2 := kb.IAdd(lane, c64)
		d3 := kb.IAdd(lane, c96)
		v0 := kb.LoadF32(qBuf, kb.IAdd(qBase, d0))
		v1 := kb.LoadF32(qBuf, kb.IAdd(qBase, d1))
		v2 := kb.LoadF32(qBuf, kb.IAdd(qBase, d2))
		v3 := kb.LoadF32(qBuf, kb.IAdd(qBase, d3))

		sq := kb.FMA(v0, v0, kb.FMA(v1, v1, kb.FMA(v2, v2, kb.FMul(v3, v3))))
		totSq := kb.SubgroupFAdd(sq)
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), eps)))

		x0 := kb.FMul(kb.FMul(v0, invRMS), kb.LoadF32(normWBuf, d0))
		x1 := kb.FMul(kb.FMul(v1, invRMS), kb.LoadF32(normWBuf, d1))
		x2 := kb.FMul(kb.FMul(v2, invRMS), kb.LoadF32(normWBuf, d2))
		x3 := kb.FMul(kb.FMul(v3, invRMS), kb.LoadF32(normWBuf, d3))

		pos := kb.IAdd(basePos, t)
		invFreqAddr := kb.LoadPC(9, kb.TU64)
		mscalePC := kb.LoadPC(10, kb.TF32)
		pos3DAddr := kb.LoadPC(12, kb.TU64)
		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			ifBuf := kb.U64ToBuf(kb.PtrBufF32, invFreqAddr)
			kb.M.Op(OpStore, vFreq, kb.LoadF32(ifBuf, lane))
		}, func() {
			kb.M.Op(OpStore, vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), neg2LnFB)))
		})
		freq := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, freq, vFreq)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, t, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		kb.StoreF32(qBuf, kb.IAdd(qBase, d0), kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv)))
		kb.StoreF32(qBuf, kb.IAdd(qBase, d1), kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv)))
		kb.StoreF32(qBuf, kb.IAdd(qBase, d2), x2)
		kb.StoreF32(qBuf, kb.IAdd(qBase, d3), x3)
	})
	return kb.EndMain()
}

// PrefillQSANormRoPEKVShader applies Q/K RMSNorm + partial NeoX RoPE(64) + coalesced 32-bit S8 KV cache write in ONE dispatch!
// Zero-LDS, zero-barrier 8-heads/WG design: each Wave32 owns 1 head (8 dims/lane: lane + j*32) so RoPE pairs (lane, lane+32)
// stay in the SAME thread's VGPRs, 6.5x fewer WGs (Grid=(4, T, 1) vs (26, T, 1)), and 4x fewer KV store ops (StoreU32)!
// Uses QSANormRoPEKVBatchPushConst.
func PrefillQSANormRoPEKVShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeF32, PCTypeU32, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)
	vFreq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vFreq, StorageFunction)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7
	h := kb.IAdd(kb.Shl(wg, kb.C3), subID)
	c26 := kb.M.ConstantU32(kb.TU32, 26)

	kb.If(kb.ULt(h, c26), func() {
		qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		kInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		vInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		qNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		kNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
		kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
		vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
		kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
		vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))
		basePos := kb.LoadPC(9, kb.TU32)
		resCells := kb.LoadPC(10, kb.TU32)

		pos := kb.IAdd(basePos, tok)
		slot := kb.UMod(pos, resCells)
		p2sAddr := kb.LoadPC(12, kb.TU64)
		invFreqAddr := kb.LoadPC(13, kb.TU64)
		mscalePC := kb.LoadPC(14, kb.TF32)
		kvFlags := kb.LoadPC(15, kb.TU32)
		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)
		mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)

		kb.M.Op(OpStore, vVPage, kb.Shr(slot, kb.C2))
		kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
			p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
			kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, kb.Shr(pos, kb.C2)))
		})
		vPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vPage, vVPage)
		subCell := kb.BitAnd(pos, kb.C3)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		cfInv256 := kb.M.ConstantF32(kb.TF32, 1.0/256.0)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
		cfMinSc := kb.M.ConstantF32(kb.TF32, 1e-12)
		cfLogFreqStep := kb.M.ConstantF32(kb.TF32, float32(math.Log(1e7)*(-2.0/64.0)))

		isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		packCol := kb.Shr(lane, kb.C2) // 0..7 u32s per 32-elem chunk

		quantPackStore := func(dstU32, baseU32, invSc uint32, vals [8]uint32) {
			for j := uint32(0); j < 8; j++ {
				scaled := kb.FMul(vals[j], invSc)
				adj := kb.Select(kb.TF32, kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
				adj = kb.ExtF32(GLSLFClamp, adj, cfNeg127, cf127)
				s32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, s32, adj)
				q0 := kb.BitAnd(kb.BitcastU32(s32), cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
				)
				kb.If(isPackLeader, func() {
					kb.StoreU32(dstU32, kb.IAdd(baseU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), packCol)), pk)
				})
			}
		}

		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			ifBuf := kb.U64ToBuf(kb.PtrBufF32, invFreqAddr)
			kb.M.Op(OpStore, vFreq, kb.LoadF32(ifBuf, lane))
		}, func() {
			kb.M.Op(OpStore, vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), cfLogFreqStep)))
		})
		freq := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, freq, vFreq)
		pos3DAddr := kb.LoadPC(16, kb.TU64)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		kb.IfElse(kb.ULt(h, c24), func() {
			qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(h, c512))
			var v [8]uint32
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				v[j] = kb.LoadF32(qFullBuf, kb.IAdd(qBase, d))
				sq = kb.FMA(v[j], v[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(qNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(v[0], cv), kb.FMul(v[1], sv))
			r1 := kb.FAdd(kb.FMul(v[0], sv), kb.FMul(v[1], cv))
			v[0], v[1] = r0, r1
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), v[j])
			}
		}, func() {
			kvh := kb.ISub(h, c24)
			kvBase := kb.IAdd(kb.IMul(tok, c512), kb.IMul(kvh, c256))
			pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(vPage, kb.C1), kvh), kb.C2), subCell)
			flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
			cellHead := kb.Select(kb.TU32, isPaged, pagedCH, flatCH)
			cacheU32Base := kb.IMul(cellHead, c64)

			// K: RMSNorm + RoPE + S8 quant + coalesced 32-bit store
			var kv [8]uint32
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kv[j] = kb.LoadF32(kInBuf, kb.IAdd(kvBase, d))
				sq = kb.FMA(kv[j], kv[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(kNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(kv[0], cv), kb.FMul(kv[1], sv))
			r1 := kb.FAdd(kb.FMul(kv[0], sv), kb.FMul(kv[1], cv))
			kv[0], kv[1] = r0, r1
			kMax := kb.CF0
			for j := 0; j < 8; j++ {
				kMax = kb.FMax(kMax, kb.FAbs(kv[j]))
			}
			kScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(kMax), cf127), cfMinSc)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(kScBuf, cellHead, kScale) })
			quantPackStore(kCacheU32, cacheU32Base, kb.FDiv(kb.CF1, kScale), kv)

			// V: S8 quant + coalesced 32-bit store
			var vv [8]uint32
			vMax := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				vv[j] = kb.LoadF32(vInBuf, kb.IAdd(kvBase, d))
				vMax = kb.FMax(vMax, kb.FAbs(vv[j]))
			}
			vScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(vMax), cf127), cfMinSc)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(vScBuf, cellHead, vScale) })
			quantPackStore(vCacheU32, cacheU32Base, kb.FDiv(kb.CF1, vScale), vv)
		})
	})
	return kb.EndMain()
}
// using 197-TFLOPS FP16 CoopMatrix (64 queries x 64 blocks per WG, causal upper-triangle skip, in-wave ShuffleXor GroupMax)!
// Replaces 597 ms scalar QSABlockScorer with ~15-25 ms CoopMatrix (~25x faster)!
// Grid = (ceil(NBlocks/64), ceil(T/64), 1), local_size_x = 256 (8 Wave32s: 4M x 2N = 1x2 tiles/wave).
func QSABlockScorerCoopShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c136 := kb.M.ConstantU32(kb.TU32, 136)
	c40 := kb.M.ConstantU32(kb.TU32, 40)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cF16Zero := kb.M.ConstantNull(tF16)

	declSharedF16 := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(tF16, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, tF16)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	// LDS: smemK (64*136*2 = 17.4 KB) + smemQ (64*40*2 = 5.1 KB) + smemC (8*256*4 = 8.2 KB) = 30.7 KB (< 32 KB -> 2 WGs/CU!)
	smemK, ptrSK := declSharedF16(64 * 136)
	smemQ, ptrSQ := declSharedF16(64 * 40)
	smemC, ptrSC := kb.DeclareWorkgroupF32(8 * 256)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var accSc [2][8]uint32
	for hn := 0; hn < 2; hn++ {
		for e := 0; e < 8; e++ {
			accSc[hn][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accSc[hn][e], StorageFunction)
		}
	}
	for hn := 0; hn < 2; hn++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accSc[hn][e], kb.CF0)
		}
	}

	wgB := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C1)    // 0..3 (16 queries each)
	subN := kb.BitAnd(subID, kb.C1) // 0..1 (32 blocks each)

	basePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	nBlocks := kb.LoadPC(8, kb.TU32)

	t0 := kb.IMul(wgT, c64)
	b0 := kb.IMul(wgB, c64)

	// Causal early-exit: max valid block for this tile's last query is (basePos + min(t0+63, T-1) + 1) / 4!
	// If b0 >= maxValidBlocks, the entire 64x64 tile is strictly above the causal diagonal -> ZERO compute!
	lastT := kb.IAdd(t0, kb.M.ConstantU32(kb.TU32, 63))
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, lastT), kb.C1), kb.C2)
	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(b0, maxValidB)), func() {
		qV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		kV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)
		cfClampLo := kb.M.ConstantF32(kb.TF32, -65504.0)
		cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

		// 1. Stage ALL K[b0..b0+63, 0..127] ONCE into smemK[64 x 136] FP16!
		// 64 rows x 32 vec4_f32 = 2048 vec4 / 256 threads = 8 vec4/thread!
		kRow0 := kb.Shr(lid, kb.C5)     // 0..7
		kColV4 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31)) // 0..31
		kCol := kb.Shl(kColV4, kb.C2)   // 0..124
		for rStep := uint32(0); rStep < 64; rStep += 8 {
			rLoc := kb.IAdd(kRow0, kb.M.ConstantU32(kb.TU32, rStep))
			bGlob := kb.IAdd(b0, rLoc)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(kb.TU32, bOk, bGlob, kb.C0)
			kv := kb.LoadVec4F32(kV4Buf, kb.IAdd(kb.Shl(bSafe, kb.C5), kColV4))
			smBase := kb.IAdd(kb.IMul(rLoc, c136), kCol)
			for wi := uint32(0); wi < 4; wi++ {
				kf := kb.ExtF32(GLSLFClamp, kb.Extract(kb.TF32, kv, wi), cfClampLo, cfClampHi)
				kE := kb.M.NewID()
				kb.M.Op(OpFConvert, tF16, kE, kf)
				p := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSK, p, smemK, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)))
				kb.M.Op(OpStore, p, kb.Select(tF16, bOk, kE, cF16Zero))
			}
		}

		// Q load mapping for K_step=32: 64 rows x 8 vec4 = 512 vec4 / 256 threads = 2 vec4/thread!
		qRow0 := kb.Shr(lid, kb.C3)    // 0..31
		qColV4 := kb.BitAnd(lid, kb.C7) // 0..7
		qCol := kb.Shl(qColV4, kb.C2)  // 0..28

		subMInWG := kb.Shl(subM, kb.C4) // 0, 16, 32, 48
		subNInWG := kb.Shl(subN, kb.C5) // 0, 32
		subCBase := kb.IMul(subID, c256)
		ptrC := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

		var ptrQ [2]uint32
		for ks := uint32(0); ks < 2; ks++ {
			ptrQ[ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQ, ptrQ[ks], smemQ, kb.IAdd(kb.IMul(subMInWG, c40), kb.M.ConstantU32(kb.TU32, ks*16)))
		}

		// 2. Loop over the 4 Indexer query heads h = 0..3
		for h := uint32(0); h < 4; h++ {
			c0 := cNullC
			c1 := cNullC
			hV4Off := kb.M.ConstantU32(kb.TU32, h*32)
			for kBase := uint32(0); kBase < 128; kBase += 32 {
				kV4 := kb.M.ConstantU32(kb.TU32, kBase/4)
				for rStep := uint32(0); rStep < 64; rStep += 32 {
					rLoc := kb.IAdd(qRow0, kb.M.ConstantU32(kb.TU32, rStep))
					tGlob := kb.IAdd(t0, rLoc)
					tOk := kb.ULt(tGlob, T)
					tSafe := kb.Select(kb.TU32, tOk, tGlob, kb.C0)
					qv := kb.LoadVec4F32(qV4Buf, kb.IAdd(kb.IAdd(kb.IMul(tSafe, c128), hV4Off), kb.IAdd(kV4, qColV4)))
					smBase := kb.IAdd(kb.IMul(rLoc, c40), qCol)
					for wi := uint32(0); wi < 4; wi++ {
						qf := kb.ExtF32(GLSLFClamp, kb.Extract(kb.TF32, qv, wi), cfClampLo, cfClampHi)
						qE := kb.M.NewID()
						kb.M.Op(OpFConvert, tF16, qE, qf)
						p := kb.M.NewID()
						kb.M.Op(OpAccessChain, ptrSQ, p, smemQ, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)))
						kb.M.Op(OpStore, p, kb.Select(tF16, tOk, qE, cF16Zero))
					}
				}
				kb.WorkgroupBarrier()

				for ks := uint32(0); ks < 2; ks++ {
					mA := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA, ptrQ[ks], cRowMajor, c40)
					kColOff := kb.M.ConstantU32(kb.TU32, kBase+ks*16)
					pK0 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSK, pK0, smemK, kb.IAdd(kb.IMul(subNInWG, c136), kColOff))
					pK1 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSK, pK1, smemK, kb.IAdd(kb.IMul(kb.IAdd(subNInWG, c16), c136), kColOff))
					mB0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB0, pK0, cColMajor, c136)
					mB1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB1, pK1, cColMajor, c136)
					n0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, mA, mB0, c0)
					n1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, mA, mB1, c1)
					c0, c1 = n0, n1
				}
				kb.WorkgroupBarrier()
			}
			// Wave-private ReLU accumulation: accSc[hn][e] += max(0.0, dot_h)!
			cTiles := [2]uint32{c0, c1}
			for hn := 0; hn < 2; hn++ {
				kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, cTiles[hn], cRowMajor, c16)
				for e := uint32(0); e < 8; e++ {
					flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
					dot := kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, flat))
					prev := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev, accSc[hn][e])
					kb.M.Op(OpStore, accSc[hn][e], kb.FAdd(prev, kb.FMax(dot, kb.CF0)))
				}
			}
		}

		// 3. Epilogue: write Scores[t, b] + in-wave ShuffleXor 8-block GroupMax[t, b/8] (ZERO LDS, ZERO barriers!)
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shr(lane, kb.C4)
		isGrpLeader := kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)

		for hn := uint32(0); hn < 2; hn++ {
			bGlob := kb.IAdd(b0, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane)))
			bOk := kb.ULt(bGlob, nBlocks)
			grpGlob := kb.Shr(bGlob, kb.C3)
			for e := uint32(0); e < 8; e++ {
				rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e*2))
				tGlob := kb.IAdd(t0, kb.IAdd(subMInWG, rm))
				tOk := kb.ULt(tGlob, T)
				nValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, tGlob), kb.C1), kb.C2)
				sc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, sc, accSc[hn][e])
				causalOk := kb.LogAnd(bOk, kb.ULt(bGlob, nValidB))
				finalSc := kb.Select(kb.TF32, causalOk, sc, cfNegInf)
				kb.If(kb.LogAnd(tOk, bOk), func() {
					kb.StoreF32(scBuf, kb.IAdd(kb.IMul(tGlob, nBlocks), bGlob), finalSc)
				})
				// 8-lane intra-wave max reduction (lanes 0..7 and 8..15 belong to the same query tGlob!)
				gMax := kb.FMax(finalSc, kb.SubgroupShuffleXorF32(finalSc, kb.C1))
				gMax = kb.FMax(gMax, kb.SubgroupShuffleXorF32(gMax, kb.C2))
				gMax = kb.FMax(gMax, kb.SubgroupShuffleXorF32(gMax, kb.C4))
				kb.If(kb.LogAnd(kb.LogAnd(tOk, isGrpLeader), kb.ULt(grpGlob, nGroups)), func() {
					kb.StoreF32(gmBuf, kb.IAdd(kb.IMul(tGlob, nGroups), grpGlob), gMax)
				})
			}
		}
	})
	return kb.EndMain()
}
//   - 100%-lane-parallel 32-lane online softmax + ShuffleXor unbiased rintf U8 pack!
//   - Full 15-bit 2-term Q.K precision (cos=0.99999 vs v1)!
// Grid = (2, T, 1), local_size_x = 256. Uses QSAAttentionBatchPushConst.
func QSAPrefillAttnV2Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	opsS8S8 := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
	opsU8S8 := CoopOpBSigned | CoopOpCSigned | CoopOpRSigned

	tMatAS8 := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatBS8 := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatAU8 := kb.M.TypeCoopMatrix(kb.TU8, kb.CScopeSub, c16, c16, cUseA)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullCS32 := kb.M.ConstantNull(tMatCS32)

	// LDS = 4 + 4 + 8 + 8 + 2 + 0.5 + 0.75 = 27.25 KB (< 32 KB -> 2 WGs/CU = 16 waves/CU = 8 W/SM!)
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(16 * 64)    // 4,096 B
	smemQLo, ptrSQLo := kb.DeclareWorkgroupU32(16 * 64) // 4,096 B
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(32 * 64)   // 8,192 B: 32 KV tokens x 256 s8
	smemC, ptrSC := kb.DeclareWorkgroupU32(8 * 256)     // 8,192 B: 8 waves x 16x16 s32
	smemLog, ptrSLog := kb.DeclareWorkgroupF32(16 * 32) // 2,048 B: 16 heads x 32 KV logits
	smemP, ptrSP := kb.DeclareWorkgroupU32(16 * 8)      //   512 B: 16 heads x 32 u8
	smemSlots, ptrSSlot := kb.DeclareWorkgroupU32(32)   //   128 B
	// smemSc[160] f32: [0..15]=qSc, [16..31]=M, [32..47]=L, [48..63]=alpha, [64..79]=pvSc, [96..127]=kSc[32], [128..159]=vSc[32]
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(160)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAcc [2][8]uint32 // ONLY 16 VGPRs! Each wave owns 2 x 16 = 32 output dims!
	for g := 0; g < 2; g++ {
		for k := 0; k < 8; k++ {
			vAcc[g][k] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAcc[g][k], StorageFunction)
		}
	}
	for g := 0; g < 2; g++ {
		for k := 0; k < 8; k++ {
			kb.M.Op(OpStore, vAcc[g][k], kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	vCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	selStride := kb.LoadPC(8, kb.TU32)
	outIsF16 := kb.INe(kb.LoadPC(9, kb.TU32), kb.C0)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c12288 := kb.M.ConstantU32(kb.TU32, 12288)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cf254 := kb.M.ConstantF32(kb.TF32, 254.0)
	cfInv254 := kb.M.ConstantF32(kb.TF32, 1.0/254.0)
	cf255 := kb.M.ConstantF32(kb.TF32, 255.0)
	cfInv255 := kb.M.ConstantF32(kb.TF32, 1.0/255.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(256.0)))
	cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	// Init online softmax state & zero-pad rows 12..15
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreSharedF32(smemSc, ptrSSc, lid, kb.CF0)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, lid), cfNegInf)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*64), lid), kb.C0)
	kb.StoreSharedU32(smemQLo, ptrSQLo, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*64), lid), kb.C0)
	kb.If(kb.ULt(lid, c32), func() {
		kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*8), lid), kb.C0)
	})

	// Stage & quantize the 12 Q heads across 6 waves (subID 0..5 -> 2 heads/wave!)
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	kb.If(kb.ULt(subID, kb.C6), func() {
		for hi := uint32(0); hi < 2; hi++ {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
			var qVals [8]uint32
			maxPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(kb.Shl(lane, kb.C3), kb.M.ConstantU32(kb.TU32, j))
				v := kb.LoadF32(qFullBuf, kb.IAdd(qHeadBase, d))
				qVals[j] = v
				maxPart = kb.FMax(maxPart, kb.FAbs(v))
			}
			maxAbs := kb.SubgroupFMax(maxPart)
			qSc := kb.FMul(maxAbs, cfInv127)
			invQSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedF32(smemSc, ptrSSc, hLocal, qSc)
			})
			pack4Pair := func(v0, v1, v2, v3 uint32) (uint32, uint32) {
				toBytes := func(vf uint32) (uint32, uint32) {
					scaled := kb.FMul(vf, invQSc)
					qHiF := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, scaled), cfNeg127, cf127)
					res := kb.FSub(scaled, qHiF)
					qLoF := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(res, cf254)), cfNeg127, cf127)
					sHi := kb.M.NewID()
					kb.M.Op(OpConvertFToS, kb.TS32, sHi, qHiF)
					sLo := kb.M.NewID()
					kb.M.Op(OpConvertFToS, kb.TS32, sLo, qLoF)
					return kb.BitAnd(kb.BitcastU32(sHi), cFF), kb.BitAnd(kb.BitcastU32(sLo), cFF)
				}
				h0, l0 := toBytes(v0)
				h1, l1 := toBytes(v1)
				h2, l2 := toBytes(v2)
				h3, l3 := toBytes(v3)
				wHi := kb.BitOr(kb.BitOr(h0, kb.Shl(h1, kb.C8)), kb.BitOr(kb.Shl(h2, kb.C16), kb.Shl(h3, kb.M.ConstantU32(kb.TU32, 24))))
				wLo := kb.BitOr(kb.BitOr(l0, kb.Shl(l1, kb.C8)), kb.BitOr(kb.Shl(l2, kb.C16), kb.Shl(l3, kb.M.ConstantU32(kb.TU32, 24))))
				return wHi, wLo
			}
			w0Hi, w0Lo := pack4Pair(qVals[0], qVals[1], qVals[2], qVals[3])
			w1Hi, w1Lo := pack4Pair(qVals[4], qVals[5], qVals[6], qVals[7])
			dstU32 := kb.IAdd(kb.Shl(hLocal, kb.C6), kb.Shl(lane, kb.C1))
			kb.StoreSharedU32(smemQ, ptrSQ, dstU32, w0Hi)
			kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(dstU32, kb.C1), w1Hi)
			kb.StoreSharedU32(smemQLo, ptrSQLo, dstU32, w0Lo)
			kb.StoreSharedU32(smemQLo, ptrSQLo, kb.IAdd(dstU32, kb.C1), w1Lo)
		}
	})
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)
	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

	// 256 threads loading 32 KV tokens x 16 uvec4 = 512 uvec4 -> ONLY 2 LoadVec4U32 per thread!
	tokJ := kb.Shr(lid, kb.C3)                       // 0..31
	colV4Base := kb.Shl(kb.BitAnd(lid, kb.C7), kb.C1) // 0, 2, ..., 14
	colU32Base := kb.Shl(kb.BitAnd(lid, kb.C7), kb.C3)
	smKVBase := kb.IAdd(kb.Shl(tokJ, kb.C6), colU32Base)

	// Q.K wave assignment: subKV (0..1) = which 16-KV tile, subSlice (0..3) = 64-dim slice of D=256
	subKV := kb.Shr(subID, kb.C2)    // 0 or 1
	subSlice := kb.BitAnd(subID, kb.C3) // 0..3
	subKOff := kb.Shl(subSlice, kb.C4)  // 0, 16, 32, 48 u32s
	subKVRowOff := kb.Shl(subKV, kb.M.ConstantU32(kb.TU32, 10)) // subKV * 16 * 64

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shr(lane, kb.C4)
	isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
	packCol := kb.Shr(lane, kb.C2) // 0..7

	// Main KV loop: 32 KV tokens/step (64 iters for 2048 KV)
	kb.ForU32(kb.C0, width, c32, func(b0 uint32) {
		// 1. Load 32 cellHead slots + kSc/vSc (threads 0..31)
		kb.If(kb.ULt(lid, c32), func() {
			si := kb.IAdd(b0, lid)
			ok := kb.ULt(si, width)
			siSafe := kb.Select(kb.TU32, ok, si, kb.C0)
			slot := kb.LoadU32(selBuf, kb.IAdd(selBase, siSafe))
			ch := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
			kb.StoreSharedU32(smemSlots, ptrSSlot, lid, ch)
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c96, lid), kb.Select(kb.TF32, ok, kb.LoadF32(kScBuf, ch), kb.CF0))
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c128, lid), kb.Select(kb.TF32, ok, kb.LoadF32(vScBuf, ch), kb.CF0))
		})
		kb.WorkgroupBarrier()

		// 2. Load K[b0..b0+31, 0..255]: ONLY 2 LoadVec4U32/thread!
		jValid := kb.ULt(kb.IAdd(b0, tokJ), width)
		ch := kb.LoadSharedU32(smemSlots, ptrSSlot, tokJ)
		cV4Base := kb.Shl(ch, kb.C4)
		for v4i := uint32(0); v4i < 2; v4i++ {
			kv4 := kb.LoadVec4U32(kCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, kb.M.ConstantU32(kb.TU32, v4i))))
			for wi := uint32(0); wi < 4; wi++ {
				kw := kb.Extract(kb.TU32, kv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*4+wi)), kb.Select(kb.TU32, jValid, kw, kb.C0))
			}
		}
		kb.WorkgroupBarrier()

		// 3. 15-bit 2-term Q.K: 8 waves split 2 KV tiles x 4 64-dim slices -> ONLY 4 K=16 steps/wave!
		accHi := cNullCS32
		accLo := cNullCS32
		for ks := uint32(0); ks < 4; ks++ {
			kOff := kb.IAdd(subKOff, kb.M.ConstantU32(kb.TU32, ks*4))
			pAH := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQ, pAH, smemQ, kOff)
			pAL := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQLo, pAL, smemQLo, kOff)
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pB, smemKV, kb.IAdd(subKVRowOff, kOff))
			mAH := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mAH, pAH, cRowMajor, c64)
			mAL := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mAL, pAL, cRowMajor, c64)
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pB, cColMajor, c64)
			nH := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nH, mAH, mB, accHi, opsS8S8)
			accHi = nH
			nL := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nL, mAL, mB, accLo, opsS8S8)
			accLo = nL
		}
		// Reduce Hi across 4 slices (256 threads handle 512 elements = 2/thread!) -> smemLog, then Lo -> finalize smemLog!
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, accHi, cRowMajor, c16)
		kb.WorkgroupBarrier()
		sum4S32 := func(tileBase, idx uint32) uint32 {
			v0 := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(tileBase, idx)))
			v1 := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(kb.IAdd(tileBase, c256), idx)))
			v2 := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(kb.IAdd(tileBase, c512), idx)))
			v3 := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(kb.IAdd(tileBase, kb.M.ConstantU32(kb.TU32, 768)), idx)))
			return kb.BinOp(OpIAdd, kb.TS32, kb.BinOp(OpIAdd, kb.TS32, v0, v1), kb.BinOp(OpIAdd, kb.TS32, v2, v3))
		}
		c1024 := kb.M.ConstantU32(kb.TU32, 1024)
		for kvT := uint32(0); kvT < 2; kvT++ {
			tBase := kb.M.ConstantU32(kb.TU32, kvT*1024)
			if kvT == 0 {
				tBase = kb.C0
			} else {
				tBase = c1024
			}
			h := kb.Shr(lid, kb.C4)
			j := kb.BitAnd(lid, c15)
			j32 := kb.IAdd(kb.M.ConstantU32(kb.TU32, kvT*16), j)
			totH := kb.S32ToF32(sum4S32(tBase, lid))
			kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(kb.Shl(h, kb.C5), j32), totH)
		}
		kb.WorkgroupBarrier()
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, accLo, cRowMajor, c16)
		kb.WorkgroupBarrier()
		for kvT := uint32(0); kvT < 2; kvT++ {
			tBase := kb.C0
			if kvT == 1 {
				tBase = c1024
			}
			h := kb.Shr(lid, kb.C4)
			j := kb.BitAnd(lid, c15)
			j32 := kb.IAdd(kb.M.ConstantU32(kb.TU32, kvT*16), j)
			logIdx := kb.IAdd(kb.Shl(h, kb.C5), j32)
			totH := kb.LoadSharedF32(smemLog, ptrSLog, logIdx)
			totL := kb.S32ToF32(sum4S32(tBase, lid))
			qSc := kb.LoadSharedF32(smemSc, ptrSSc, h)
			kSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c96, j32))
			dotComb := kb.FMA(totL, cfInv254, totH)
			logit := kb.FMul(kb.FMul(dotComb, kb.FMul(qSc, kSc)), cfInvSqrt256)
			ok := kb.ULt(kb.IAdd(b0, j32), width)
			kb.StoreSharedF32(smemLog, ptrSLog, logIdx, kb.Select(kb.TF32, ok, logit, cfNegInf))
		}
		kb.WorkgroupBarrier()

		// 4. 100%-lane-parallel Online Softmax + unbiased rintf U8 pack -> smemP[16 x 8 u32] (6 waves x 2 heads/wave!)
		kb.If(kb.ULt(subID, kb.C6), func() {
			vSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c128, lane))
			ok := kb.ULt(kb.IAdd(b0, lane), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
				lv := kb.LoadSharedF32(smemLog, ptrSLog, kb.IAdd(kb.Shl(h, kb.C5), lane))
				oldM := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
				oldL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(lv))
				alpha := kb.Exp(kb.FSub(oldM, newM))
				p := kb.Select(kb.TF32, ok, kb.Exp(kb.FSub(lv, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(p))
				pv := kb.FMul(p, vSc)
				pvMax := kb.SubgroupFMax(pv)
				pvScale := kb.FMul(pvMax, cfInv255)
				invPV := kb.Select(kb.TF32, kb.FGt(pvMax, cfTiny), kb.FDiv(cf255, pvMax), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h), newM)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h), newL)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h), alpha)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h), pvScale)
				})
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(pv, invPV)), kb.CF0, cf255)
				qu := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, qu, qf)
				q0 := kb.BitAnd(qu, cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
				)
				kb.If(isPackLeader, func() {
					kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.Shl(h, kb.C3), packCol), pk)
				})
			}
		})

		// 5. Load V[b0..b0+31, 0..255]: ONLY 2 LoadVec4U32/thread!
		for v4i := uint32(0); v4i < 2; v4i++ {
			vv4 := kb.LoadVec4U32(vCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, kb.M.ConstantU32(kb.TU32, v4i))))
			for wi := uint32(0); wi < 4; wi++ {
				vw := kb.Extract(kb.TU32, vv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*4+wi)), kb.Select(kb.TU32, jValid, vw, kb.C0))
			}
		}
		kb.WorkgroupBarrier()

		// 6. P . V via U8xS8->S32 CoopMatrix: 8 waves x 2 tiles (32 dims/wave!) x 2 K=16 steps (32 KV tokens)!
		mA0 := kb.M.NewID()
		pA0 := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSP, pA0, smemP, kb.C0)
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAU8, mA0, pA0, cRowMajor, kb.C8)
		mA1 := kb.M.NewID()
		pA1 := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSP, pA1, smemP, kb.C4)
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAU8, mA1, pA1, cRowMajor, kb.C8)

		for g := uint32(0); g < 2; g++ {
			dU32Off := kb.IAdd(kb.Shl(subID, kb.C3), kb.M.ConstantU32(kb.TU32, g*4))
			pV0 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pV0, smemKV, dU32Off)
			pV1 := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pV1, smemKV, kb.IAdd(c1024, dU32Off))
			mB0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB0, pV0, cRowMajor, c64)
			mB1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB1, pV1, cRowMajor, c64)
			pv0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, pv0, mA0, mB0, cNullCS32, opsU8S8)
			pv1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, pv1, mA1, mB1, pv0, opsU8S8)
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, pv1, cRowMajor, c16)
			for e := uint32(0); e < 8; e++ {
				flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
				h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e*2))
				s32v := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(subCBase, flat)))
				al := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h))
				pvSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h))
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				kb.M.Op(OpStore, vAcc[g][e], kb.FMA(kb.S32ToF32(s32v), pvSc, kb.FMul(curA, al)))
			}
		}
		kb.WorkgroupBarrier()
	})

	// Epilogue: normalize by L[h] and apply QSA sigmoid(gate[h, d]) -> write F32 or packed FP16 QSAOut[tok, kvh*12 + h, d]!
	outTokBase := kb.IMul(tok, c6144)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	for g := uint32(0); g < 2; g++ {
		dTileBase := kb.IAdd(kb.Shl(subID, kb.C5), kb.M.ConstantU32(kb.TU32, g*16))
		d := kb.IAdd(dTileBase, rnLane)
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e*2))
			kb.If(kb.ULt(h, c12), func() {
				qh := kb.IAdd(kvhQStart, h)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				invL := kb.FDiv(kb.CF1, kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h)))
				gate := kb.LoadF32(qFullBuf, kb.IAdd(qTokBase, kb.IAdd(kb.IMul(qh, c512), kb.IAdd(c256, d))))
				outVal := kb.FMul(kb.FMul(curA, invL), kb.Sigmoid(gate))
				outIdx := kb.IAdd(outTokBase, kb.IAdd(kb.IMul(qh, c256), d))
				kb.IfElse(outIsF16, func() {
					partner := kb.SubgroupShuffleXorF32(outVal, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreU32(outU32Buf, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
					})
				}, func() {
					kb.StoreF32(outBuf, outIdx, outVal)
				})
			})
		}
	}
	return kb.EndMain()
}

// QSAPrefillAttnV3Shader is an 8-wave (256-thread) B_kv=64 1-term S8xS8->S32 + U8xS8->S32 CoopMatrix QSA Attention shader:
// - 8 Wave32s x only 16 vAcc VGPRs (each wave owns 32 output dims) -> VGPR<=160, W/SM=8+ (2x occupancy of 4-wave V3!).
// - Only 4 LoadVec4U32/thread per K or V tile!
// - 1-term S8 Q.K: 8 waves = 4 KV-tiles x 2 D-halves (only 8 K=16 steps/wave, 1 simple 2-slice add!).
// - Only 32 loop iters for 2048 KV!
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s).
func QSAPrefillAttnV3Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapInt8)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tS8 := kb.TS8
	tU8 := kb.TU8
	c16 := kb.C16
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	opsS8S8 := uint32(CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned)
	opsU8S8 := uint32(CoopOpBSigned | CoopOpCSigned | CoopOpRSigned)

	tMatAS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseA)
	tMatAU8 := kb.M.TypeCoopMatrix(tU8, kb.CScopeSub, c16, c16, cUseA)
	tMatBS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullCS32 := kb.M.ConstantNull(tMatCS32)

	// LDS budget: 4096 (Q) + 16384 (KV) + 8192 (C: 8x256 u32) + 4096 (Log: 16x64 f32) + 1024 (P) + 896 (Sc) = 34.7 KB
	// Alias smemLog INSIDE smemC? Even simpler: smemC[8*256] IS 8192 B; smemLog[16*64] IS 4096 B!
	// Wait: keeping total <= 32 KB gives 2 WGs/CU = 16 waves/CU!
	// Let's alias smemLog inside smemC[0..1023] during Softmax!
	// Total LDS = 4096 (Q) + 16384 (KV) + 8192 (C/Log) + 1024 (P) + 896 (Sc) = 30,592 B (< 32 KB -> 2 WGs/CU = 16 waves/CU!)
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(16 * 64)   //  4,096 B: 16 heads x 256 s8
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(64 * 64) // 16,384 B: 64 KV tokens x 256 s8
	smemC, ptrSC := kb.DeclareWorkgroupU32(8 * 256)   //  8,192 B: 8 wave tiles (also holds smemLog[0..1023] as bitcast f32!)
	smemP, ptrSP := kb.DeclareWorkgroupU32(16 * 16)   //  1,024 B: 16 heads x 64 u8
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(224)     //    896 B

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAcc [2][8]uint32 // ONLY 16 VGPRs! Each of 8 waves owns 2 x 16 = 32 output dims!
	for g := 0; g < 2; g++ {
		for k := 0; k < 8; k++ {
			vAcc[g][k] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAcc[g][k], StorageFunction)
		}
	}
	for g := 0; g < 2; g++ {
		for k := 0; k < 8; k++ {
			kb.M.Op(OpStore, vAcc[g][k], kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	vCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	selStride := kb.LoadPC(8, kb.TU32)
	outIsF16 := kb.INe(kb.LoadPC(9, kb.TU32), kb.C0)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c160 := kb.M.ConstantU32(kb.TU32, 160)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c12288 := kb.M.ConstantU32(kb.TU32, 12288)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cf255 := kb.M.ConstantF32(kb.TF32, 255.0)
	cfInv255 := kb.M.ConstantF32(kb.TF32, 1.0/255.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(256.0)))
	cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	// Init online softmax state & zero-pad rows 12..15
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreSharedF32(smemSc, ptrSSc, lid, kb.CF0)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, lid), cfNegInf)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*64), lid), kb.C0)
	kb.If(kb.ULt(lid, c64), func() {
		kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*16), lid), kb.C0)
	})

	// Stage & quantize the 12 Q heads across 6 waves (2 heads/wave)
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	kb.If(kb.ULt(subID, kb.C6), func() {
		for hi := uint32(0); hi < 2; hi++ {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
			var qVals [8]uint32
			maxPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(kb.Shl(lane, kb.C3), kb.M.ConstantU32(kb.TU32, j))
				v := kb.LoadF32(qFullBuf, kb.IAdd(qHeadBase, d))
				qVals[j] = v
				maxPart = kb.FMax(maxPart, kb.FAbs(v))
			}
			maxAbs := kb.SubgroupFMax(maxPart)
			qSc := kb.FMul(maxAbs, cfInv127)
			invQSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedF32(smemSc, ptrSSc, hLocal, qSc)
			})
			pack4 := func(v0, v1, v2, v3 uint32) uint32 {
				toB := func(vf uint32) uint32 {
					qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invQSc)), cfNeg127, cf127)
					sv := kb.M.NewID()
					kb.M.Op(OpConvertFToS, kb.TS32, sv, qf)
					return kb.BitAnd(kb.BitcastU32(sv), cFF)
				}
				return kb.BitOr(
					kb.BitOr(toB(v0), kb.Shl(toB(v1), kb.C8)),
					kb.BitOr(kb.Shl(toB(v2), kb.C16), kb.Shl(toB(v3), kb.M.ConstantU32(kb.TU32, 24))),
				)
			}
			dstU32 := kb.IAdd(kb.Shl(hLocal, kb.C6), kb.Shl(lane, kb.C1))
			kb.StoreSharedU32(smemQ, ptrSQ, dstU32, pack4(qVals[0], qVals[1], qVals[2], qVals[3]))
			kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(dstU32, kb.C1), pack4(qVals[4], qVals[5], qVals[6], qVals[7]))
		}
	})
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)
	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

	// 256 threads loading 64 KV tokens x 16 uvec4 = 1024 uvec4 -> ONLY 4 uvec4/thread (4 threads/KV token!)
	tokJ := kb.Shr(lid, kb.C2)                         // 0..63
	colPart := kb.BitAnd(lid, kb.C3)                   // 0..3
	colV4Base := kb.Shl(colPart, kb.C2)                // 0, 4, 8, 12
	colU32Base := kb.Shl(colPart, kb.C4)               // 0, 16, 32, 48
	smKVBase := kb.IAdd(kb.Shl(tokJ, kb.C6), colU32Base)
	isTokLeader := kb.IEq(colPart, kb.C0)

	// Q.K wave assignment: subKV (0..3) = which 16-KV tile, subHalf (0..1) = which 128-dim half of D=256!
	subKV := kb.Shr(subID, kb.C1)                      // 0..3
	subHalf := kb.BitAnd(subID, kb.C1)                 // 0..1
	subKOff := kb.Shl(subHalf, kb.C5)                  // 0 or 32 u32s (128 bytes)
	subKVRowOff := kb.Shl(subKV, kb.M.ConstantU32(kb.TU32, 10)) // subKV * 16 * 64

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shr(lane, kb.C4)
	isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
	packCol := kb.Shr(lane, kb.C2) // 0..7

	// Main KV loop: 64 KV tokens/step (32 iters for 2048 KV)
	kb.ForU32(kb.C0, width, c64, func(b0 uint32) {
		// 1. Load slot + kSc/vSc + K[b0..b0+63, 0..255]: ONLY 4 LoadVec4U32/thread, ZERO slot barrier!
		si := kb.IAdd(b0, tokJ)
		jValid := kb.ULt(si, width)
		siSafe := kb.Select(kb.TU32, jValid, si, kb.C0)
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, siSafe))
		ch := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		kb.If(isTokLeader, func() {
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c96, tokJ), kb.Select(kb.TF32, jValid, kb.LoadF32(kScBuf, ch), kb.CF0))
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c160, tokJ), kb.Select(kb.TF32, jValid, kb.LoadF32(vScBuf, ch), kb.CF0))
		})
		cV4Base := kb.Shl(ch, kb.C4)
		for v4i := uint32(0); v4i < 4; v4i++ {
			kv4 := kb.LoadVec4U32(kCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, kb.M.ConstantU32(kb.TU32, v4i))))
			for wi := uint32(0); wi < 4; wi++ {
				kw := kb.Extract(kb.TU32, kv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*4+wi)), kb.Select(kb.TU32, jValid, kw, kb.C0))
			}
		}
		kb.WorkgroupBarrier() // Barrier #1

		// 2. 1-term S8xS8->S32 Q.K: 8 waves = 4 KV tiles x 2 D-halves -> ONLY 8 K=16 steps/wave!
		acc := cNullCS32
		for ks := uint32(0); ks < 8; ks++ {
			kOff := kb.IAdd(subKOff, kb.M.ConstantU32(kb.TU32, ks*4))
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQ, pA, smemQ, kOff)
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pB, smemKV, kb.IAdd(subKVRowOff, kOff))
			mA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mA, pA, cRowMajor, c64)
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pB, cColMajor, c64)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nxt, mA, mB, acc, opsS8S8)
			acc = nxt
		}
		// Store all 8 16x16 S32 partial tiles to smemC[0..2047]
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, acc, cRowMajor, c16)
		kb.WorkgroupBarrier() // Barrier #2

		// Reduce the 2 D-halves for each of 4 KV-tiles into smemC[1024..2047] (aliased smemLog[h*64 + j64]!),
		// reading from smemC[0..2047] first into registers so there's ZERO overlap hazard!
		// 256 threads x 4 KV-tiles = 1024 logits!
		hRed := kb.Shr(lid, kb.C4)
		jRed := kb.BitAnd(lid, c15)
		qScR := kb.LoadSharedF32(smemSc, ptrSSc, hRed)
		var logVals [4]uint32
		for kvT := uint32(0); kvT < 4; kvT++ {
			base0 := kb.M.ConstantU32(kb.TU32, kvT*512)
			base1 := kb.M.ConstantU32(kb.TU32, kvT*512+256)
			v0 := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(base0, lid)))
			v1 := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(base1, lid)))
			sSum := kb.BinOp(OpIAdd, kb.TS32, v0, v1)
			j64 := kb.IAdd(kb.M.ConstantU32(kb.TU32, kvT*16), jRed)
			kScR := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c96, j64))
			logit := kb.FMul(kb.FMul(kb.S32ToF32(sSum), kb.FMul(qScR, kScR)), cfInvSqrt256)
			ok := kb.ULt(kb.IAdd(b0, j64), width)
			logVals[kvT] = kb.BitcastU32(kb.Select(kb.TF32, ok, logit, cfNegInf))
		}
		kb.WorkgroupBarrier() // Barrier #3: all reads of smemC[0..2047] finished!
		for kvT := uint32(0); kvT < 4; kvT++ {
			j64 := kb.IAdd(kb.M.ConstantU32(kb.TU32, kvT*16), jRed)
			kb.StoreSharedU32(smemC, ptrSC, kb.IAdd(kb.Shl(hRed, kb.C6), j64), logVals[kvT])
		}
		kb.WorkgroupBarrier() // Barrier #4: smemLog (in smemC[0..1023]) ready!

		// 3. Online Softmax over 64 KV tokens (6 waves x 2 heads/wave, 2 KV/lane!) -> smemP[16 x 16 u32]!
		kb.If(kb.ULt(subID, kb.C6), func() {
			vSc0 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c160, lane))
			vSc1 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c160, kb.IAdd(lane, c32)))
			ok0 := kb.ULt(kb.IAdd(b0, lane), width)
			ok1 := kb.ULt(kb.IAdd(b0, kb.IAdd(lane, c32)), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
				hLogBase := kb.Shl(h, kb.C6)
				lv0 := kb.M.NewID()
				kb.M.Op(OpBitcast, kb.TF32, lv0, kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(hLogBase, lane)))
				lv1 := kb.M.NewID()
				kb.M.Op(OpBitcast, kb.TF32, lv1, kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(hLogBase, kb.IAdd(lane, c32))))
				oldM := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
				oldL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(kb.FMax(lv0, lv1)))
				alpha := kb.Exp(kb.FSub(oldM, newM))
				p0 := kb.Select(kb.TF32, ok0, kb.Exp(kb.FSub(lv0, newM)), kb.CF0)
				p1 := kb.Select(kb.TF32, ok1, kb.Exp(kb.FSub(lv1, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(kb.FAdd(p0, p1)))
				pv0 := kb.FMul(p0, vSc0)
				pv1 := kb.FMul(p1, vSc1)
				pvMax := kb.SubgroupFMax(kb.FMax(pv0, pv1))
				pvScale := kb.FMul(pvMax, cfInv255)
				invPV := kb.Select(kb.TF32, kb.FGt(pvMax, cfTiny), kb.FDiv(cf255, pvMax), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h), newM)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h), newL)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h), alpha)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h), pvScale)
				})
				packPV := func(pv uint32, pColOff uint32) {
					qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(pv, invPV)), kb.CF0, cf255)
					qu := kb.M.NewID()
					kb.M.Op(OpConvertFToU, kb.TU32, qu, qf)
					q0 := kb.BitAnd(qu, cFF)
					pk := kb.BitOr(
						kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
						kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
					)
					kb.If(isPackLeader, func() {
						kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.Shl(h, kb.C4), kb.IAdd(pColOff, packCol)), pk)
					})
				}
				packPV(pv0, kb.C0)
				packPV(pv1, kb.C8)
			}
		})

		// 4. Load V[b0..b0+63, 0..255]: ONLY 4 LoadVec4U32/thread!
		for v4i := uint32(0); v4i < 4; v4i++ {
			vv4 := kb.LoadVec4U32(vCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, kb.M.ConstantU32(kb.TU32, v4i))))
			for wi := uint32(0); wi < 4; wi++ {
				vw := kb.Extract(kb.TU32, vv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*4+wi)), kb.Select(kb.TU32, jValid, vw, kb.C0))
			}
		}
		kb.WorkgroupBarrier() // Barrier #5: smemP & V ready!

		// 5. P . V via U8xS8->S32 CoopMatrix: 8 waves x 2 tiles (32 dims/wave!) x 4 K=16 steps (64 KV tokens)!
		var mA [4]uint32
		for ks := uint32(0); ks < 4; ks++ {
			pA := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSP, pA, smemP, kb.M.ConstantU32(kb.TU32, ks*4))
			mA[ks] = kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAU8, mA[ks], pA, cRowMajor, c16)
		}
		for g := uint32(0); g < 2; g++ {
			dU32Off := kb.IAdd(kb.Shl(subID, kb.C3), kb.M.ConstantU32(kb.TU32, g*4))
			pvAcc := cNullCS32
			for ks := uint32(0); ks < 4; ks++ {
				pV := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSKV, pV, smemKV, kb.IAdd(kb.M.ConstantU32(kb.TU32, ks*1024), dU32Off))
				mB := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pV, cRowMajor, c64)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nxt, mA[ks], mB, pvAcc, opsU8S8)
				pvAcc = nxt
			}
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, pvAcc, cRowMajor, c16)
			for e := uint32(0); e < 8; e++ {
				flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, e*32))
				h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e*2))
				s32v := kb.BitcastS32(kb.LoadSharedU32(smemC, ptrSC, kb.IAdd(subCBase, flat)))
				al := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h))
				pvSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h))
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				kb.M.Op(OpStore, vAcc[g][e], kb.FMA(kb.S32ToF32(s32v), pvSc, kb.FMul(curA, al)))
			}
		}
		kb.WorkgroupBarrier() // Barrier #6
	})

	// Epilogue: normalize by L[h] and apply QSA sigmoid(gate[h, d]) -> write F32 or packed FP16 QSAOut[tok, kvh*12 + h, d]!
	outTokBase := kb.IMul(tok, c6144)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	for g := uint32(0); g < 2; g++ {
		dTileBase := kb.IAdd(kb.Shl(subID, kb.C5), kb.M.ConstantU32(kb.TU32, g*16))
		d := kb.IAdd(dTileBase, rnLane)
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e*2))
			kb.If(kb.ULt(h, c12), func() {
				qh := kb.IAdd(kvhQStart, h)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				invL := kb.FDiv(kb.CF1, kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h)))
				gate := kb.LoadF32(qFullBuf, kb.IAdd(qTokBase, kb.IAdd(kb.IMul(qh, c512), kb.IAdd(c256, d))))
				outVal := kb.FMul(kb.FMul(curA, invL), kb.Sigmoid(gate))
				outIdx := kb.IAdd(outTokBase, kb.IAdd(kb.IMul(qh, c256), d))
				kb.IfElse(outIsF16, func() {
					partner := kb.SubgroupShuffleXorF32(outVal, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreU32(outU32Buf, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
					})
				}, func() {
					kb.StoreF32(outBuf, outIdx, outVal)
				})
			})
		}
	}
	return kb.EndMain()
}

// QSAPrefillAttnV4Shader is a 4-wave (128-thread) B_kv=64 register-Q, bank-conflict-free, zero-smemC QSA Attention kernel!
// Key upgrades over V3 (551 ms):
//   - Q[16, 256] stays 100% in 16 CoopMatrix registers (mQ[0..15] = 32 VGPRs) -> ZERO smemQ, ZERO Q LDS loads in loop!
//   - NO D-split across waves (each of 4 waves owns 16 KV tokens x full D=256) -> eliminates smemC (8 KB) AND cuts barriers 6 -> 4!
//   - Direct RDNA4 OpCompositeExtract for BOTH Q.K and P.V (ZERO OpCooperativeMatrixStoreKHR!).
//   - Bank-conflict-free LDS strides (smemKV stride 68 u32s instead of 64; smemP stride 20 u32s instead of 16!).
//   - Native single-instruction Exp2 (pre-scaled by log2(e)) + 100% active 4-wave Softmax (3 heads/wave)!
// Grid = (NHeadKV=2, T, 1), local_size_x = 128 (4 Wave32s).
func QSAPrefillAttnV4Shader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapInt8)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tS8 := kb.TS8
	tU8 := kb.TU8
	c16 := kb.C16
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c68 := kb.M.ConstantU32(kb.TU32, 68) // bank-conflict-free stride for 64 u32s!
	c20 := kb.M.ConstantU32(kb.TU32, 20) // bank-conflict-free stride for 16 u32s!
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	opsS8S8 := uint32(CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned)
	opsU8S8 := uint32(CoopOpBSigned | CoopOpCSigned | CoopOpRSigned)

	tMatAS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseA)
	tMatAU8 := kb.M.TypeCoopMatrix(tU8, kb.CScopeSub, c16, c16, cUseA)
	tMatBS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullCS32 := kb.M.ConstantNull(tMatCS32)

	// LDS: smemQ (16*68*4 = 4,352 B) + smemKV (64*68*4 = 17,408 B) + smemLog (12*64*4 = 3,072 B) + smemP (16*20*4 = 1,280 B) + smemSc (896 B) = 27,008 B!
	// Storing Q in LDS frees ~128 VGPRs (VGPR 256 -> <=128 -> W/SM jumps 4 -> 12!)
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(16 * 68)
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(64 * 68)
	smemLog, ptrSLog := kb.DeclareWorkgroupF32(12 * 64)
	smemP, ptrSP := kb.DeclareWorkgroupU32(16 * 20)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(224)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAcc [4][8]uint32 // 32 VGPRs: 4 x 16 = 64 output dims/wave!
	for g := 0; g < 4; g++ {
		for k := 0; k < 8; k++ {
			vAcc[g][k] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAcc[g][k], StorageFunction)
		}
	}
	for g := 0; g < 4; g++ {
		for k := 0; k < 8; k++ {
			kb.M.Op(OpStore, vAcc[g][k], kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	vCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	selStride := kb.LoadPC(8, kb.TU32)
	outIsF16 := kb.INe(kb.LoadPC(9, kb.TU32), kb.C0)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c160 := kb.M.ConstantU32(kb.TU32, 160)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c12288 := kb.M.ConstantU32(kb.TU32, 12288)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cf255 := kb.M.ConstantF32(kb.TF32, 255.0)
	cfInv255 := kb.M.ConstantF32(kb.TF32, 1.0/255.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	// Pre-multiply 1/sqrt(256) by log2(e) so Softmax uses single-instruction Exp2!
	cfScaleLog2 := kb.M.ConstantF32(kb.TF32, float32(math.Log2E/math.Sqrt(256.0)))
	cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	// Init online softmax state & zero-pad smemP rows 12..15
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreSharedF32(smemSc, ptrSSc, lid, kb.CF0)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, lid), cfNegInf)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.If(kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 80)), func() {
		kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*20), lid), kb.C0)
	})

	// Stage & quantize 12 Q heads across ALL 4 waves (3 heads/wave!) temporarily inside smemKV[0..11, 0..63] (stride 68)!
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	for hi := uint32(0); hi < 3; hi++ {
		hLocal := kb.IAdd(kb.IMul(subID, kb.C3), kb.M.ConstantU32(kb.TU32, hi))
		qh := kb.IAdd(kvhQStart, hLocal)
		qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
		var qVals [8]uint32
		maxPart := kb.CF0
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(kb.Shl(lane, kb.C3), kb.M.ConstantU32(kb.TU32, j))
			v := kb.LoadF32(qFullBuf, kb.IAdd(qHeadBase, d))
			qVals[j] = v
			maxPart = kb.FMax(maxPart, kb.FAbs(v))
		}
		maxAbs := kb.SubgroupFMax(maxPart)
		qSc := kb.FMul(kb.FMul(maxAbs, cfInv127), cfScaleLog2) // pre-baked log2(e)/sqrt(256) into qSc!
		invQSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemSc, ptrSSc, hLocal, qSc)
		})
		pack4 := func(v0, v1, v2, v3 uint32) uint32 {
			toB := func(vf uint32) uint32 {
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invQSc)), cfNeg127, cf127)
				sv := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, sv, qf)
				return kb.BitAnd(kb.BitcastU32(sv), cFF)
			}
			return kb.BitOr(
				kb.BitOr(toB(v0), kb.Shl(toB(v1), kb.C8)),
				kb.BitOr(kb.Shl(toB(v2), kb.C16), kb.Shl(toB(v3), kb.M.ConstantU32(kb.TU32, 24))),
			)
		}
		dstU32 := kb.IAdd(kb.IMul(hLocal, c68), kb.Shl(lane, kb.C1))
		kb.StoreSharedU32(smemQ, ptrSQ, dstU32, pack4(qVals[0], qVals[1], qVals[2], qVals[3]))
		kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(dstU32, kb.C1), pack4(qVals[4], qVals[5], qVals[6], qVals[7]))
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	// 128 threads loading 64 KV tokens x 16 uvec4 = 1024 uvec4 -> 8 uvec4/thread (2 threads/KV token!)
	tokJ := kb.Shr(lid, kb.C1)            // 0..63
	colHalf := kb.BitAnd(lid, kb.C1)      // 0 or 1
	colV4Base := kb.Shl(colHalf, kb.C3)   // 0 or 8
	colU32Base := kb.Shl(colHalf, kb.C5)  // 0 or 32
	smKVBase := kb.IAdd(kb.IMul(tokJ, c68), colU32Base)
	isTokLeader := kb.IEq(colHalf, kb.C0)

	// Precompute only base offsets (compute LDS pointers inside loops to drop VGPR 256 -> <=168 -> 2x W/SM!)
	subKVRowOff := kb.IMul(kb.Shl(subID, kb.C4), c68)

	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // RDNA4 extract layout: 0 or 8!
	isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
	packCol := kb.Shr(lane, kb.C2) // 0..7
	j64Wave := kb.IAdd(kb.Shl(subID, kb.C4), rnLane)

	// Main KV loop: 64 KV tokens/step (ONLY 4 barriers/iter, ZERO smemC, ZERO D-split!)
	kb.ForU32(kb.C0, width, c64, func(b0 uint32) {
		// 1. Load slot + kSc/vSc + K[b0..b0+63, 0..255]
		si := kb.IAdd(b0, tokJ)
		jValid := kb.ULt(si, width)
		siSafe := kb.Select(kb.TU32, jValid, si, kb.C0)
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, siSafe))
		ch := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		kb.If(isTokLeader, func() {
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c96, tokJ), kb.Select(kb.TF32, jValid, kb.LoadF32(kScBuf, ch), kb.CF0))
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c160, tokJ), kb.Select(kb.TF32, jValid, kb.LoadF32(vScBuf, ch), kb.CF0))
		})
		cV4Base := kb.Shl(ch, kb.C4)
		kb.ForU32(kb.C0, kb.C8, kb.C1, func(v4i uint32) {
			kv4 := kb.LoadVec4U32(kCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, v4i)))
			dstB := kb.IAdd(smKVBase, kb.Shl(v4i, kb.C2))
			for wi := uint32(0); wi < 4; wi++ {
				kw := kb.Extract(kb.TU32, kv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(dstB, kb.M.ConstantU32(kb.TU32, wi)), kb.Select(kb.TU32, jValid, kw, kb.C0))
			}
		})
		kb.WorkgroupBarrier() // Barrier #1

		// 2. Full D=256 Q.K (ZERO D-split, ZERO smemC!) -> direct OpCompositeExtract to smemLog!
		acc := cNullCS32
		for ks := uint32(0); ks < 16; ks++ {
			kOff := kb.M.ConstantU32(kb.TU32, ks*4)
			pQ := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQ, pQ, smemQ, kOff)
			pK := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pK, smemKV, kb.IAdd(subKVRowOff, kOff))
			mA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mA, pQ, cRowMajor, c68)
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pK, cColMajor, c68)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nxt, mA, mB, acc, opsS8S8)
			acc = nxt
		}
		kScW := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c96, j64Wave))
		jOkW := kb.ULt(kb.IAdd(b0, j64Wave), width)
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			kb.If(kb.ULt(h, c12), func() {
				s32v := kb.Extract(kb.TS32, acc, e)
				qScH := kb.LoadSharedF32(smemSc, ptrSSc, h)
				logit := kb.FMul(kb.S32ToF32(s32v), kb.FMul(qScH, kScW))
				kb.StoreSharedF32(smemLog, ptrSLog, kb.IAdd(kb.Shl(h, kb.C6), j64Wave), kb.Select(kb.TF32, jOkW, logit, cfNegInf))
			})
		}
		kb.WorkgroupBarrier() // Barrier #2

		// 3. 100%-active 4-wave Softmax (3 heads/wave, native Exp2!) -> smemP + load V into smemKV!
		vSc0 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c160, lane))
		vSc1 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c160, kb.IAdd(lane, c32)))
		ok0 := kb.ULt(kb.IAdd(b0, lane), width)
		ok1 := kb.ULt(kb.IAdd(b0, kb.IAdd(lane, c32)), width)
		kb.ForU32(kb.C0, kb.C3, kb.C1, func(hi uint32) {
			h := kb.IAdd(kb.IMul(subID, kb.C3), hi)
			hLogBase := kb.Shl(h, kb.C6)
			lv0 := kb.LoadSharedF32(smemLog, ptrSLog, kb.IAdd(hLogBase, lane))
			lv1 := kb.LoadSharedF32(smemLog, ptrSLog, kb.IAdd(hLogBase, kb.IAdd(lane, c32)))
			oldM := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
			oldL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h))
			newM := kb.FMax(oldM, kb.SubgroupFMax(kb.FMax(lv0, lv1)))
			alpha := kb.Exp2(kb.FSub(oldM, newM))
			p0 := kb.Select(kb.TF32, ok0, kb.Exp2(kb.FSub(lv0, newM)), kb.CF0)
			p1 := kb.Select(kb.TF32, ok1, kb.Exp2(kb.FSub(lv1, newM)), kb.CF0)
			newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(kb.FAdd(p0, p1)))
			pv0 := kb.FMul(p0, vSc0)
			pv1 := kb.FMul(p1, vSc1)
			pvMax := kb.SubgroupFMax(kb.FMax(pv0, pv1))
			pvScale := kb.FMul(pvMax, cfInv255)
			invPV := kb.Select(kb.TF32, kb.FGt(pvMax, cfTiny), kb.FDiv(cf255, pvMax), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h), newM)
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h), newL)
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h), alpha)
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h), pvScale)
			})
			hPBase := kb.IMul(h, c20)
			packPV := func(pv uint32, pColOff uint32) {
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(pv, invPV)), kb.CF0, cf255)
				qu := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, qu, qf)
				q0 := kb.BitAnd(qu, cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
				)
				kb.If(isPackLeader, func() {
					kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(hPBase, kb.IAdd(pColOff, packCol)), pk)
				})
			}
			packPV(pv0, kb.C0)
			packPV(pv1, kb.C8)
		})
		kb.ForU32(kb.C0, kb.C8, kb.C1, func(v4i uint32) {
			vv4 := kb.LoadVec4U32(vCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, v4i)))
			dstB := kb.IAdd(smKVBase, kb.Shl(v4i, kb.C2))
			for wi := uint32(0); wi < 4; wi++ {
				vw := kb.Extract(kb.TU32, vv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(dstB, kb.M.ConstantU32(kb.TU32, wi)), kb.Select(kb.TU32, jValid, vw, kb.C0))
			}
		})
		kb.WorkgroupBarrier() // Barrier #3

		// 4. P.V via U8xS8->S32 CoopMatrix + direct OpCompositeExtract (ZERO smemC!)
		var mA [4]uint32
		for ks := uint32(0); ks < 4; ks++ {
			pP := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSP, pP, smemP, kb.M.ConstantU32(kb.TU32, ks*4))
			mA[ks] = kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAU8, mA[ks], pP, cRowMajor, c20)
		}
		for g := uint32(0); g < 4; g++ {
			dU32Off := kb.IAdd(kb.Shl(subID, kb.C4), kb.M.ConstantU32(kb.TU32, g*4))
			pvAcc := cNullCS32
			for ks := uint32(0); ks < 4; ks++ {
				pV := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSKV, pV, smemKV, kb.IAdd(kb.M.ConstantU32(kb.TU32, ks*16*68), dU32Off))
				mB := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pV, cRowMajor, c68)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nxt, mA[ks], mB, pvAcc, opsU8S8)
				pvAcc = nxt
			}
			for e := uint32(0); e < 8; e++ {
				h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
				hSafe := kb.Select(kb.TU32, kb.ULt(h, c12), h, kb.C0)
				al := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c48, hSafe))
				pvSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c64, hSafe))
				s32v := kb.Extract(kb.TS32, pvAcc, e)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				kb.M.Op(OpStore, vAcc[g][e], kb.FMA(kb.S32ToF32(s32v), pvSc, kb.FMul(curA, al)))
			}
		}
		kb.WorkgroupBarrier() // Barrier #4
	})

	// Epilogue: normalize by L[h] and apply QSA sigmoid(gate[h, d]) -> F32 or packed FP16 QSAOut!
	outTokBase := kb.IMul(tok, c6144)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	for g := uint32(0); g < 4; g++ {
		dTileBase := kb.IAdd(kb.Shl(subID, kb.C6), kb.M.ConstantU32(kb.TU32, g*16))
		d := kb.IAdd(dTileBase, rnLane)
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			kb.If(kb.ULt(h, c12), func() {
				qh := kb.IAdd(kvhQStart, h)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				invL := kb.FDiv(kb.CF1, kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h)))
				gate := kb.LoadF32(qFullBuf, kb.IAdd(qTokBase, kb.IAdd(kb.IMul(qh, c512), kb.IAdd(c256, d))))
				outVal := kb.FMul(kb.FMul(curA, invL), kb.Sigmoid(gate))
				outIdx := kb.IAdd(outTokBase, kb.IAdd(kb.IMul(qh, c256), d))
				kb.IfElse(outIsF16, func() {
					partner := kb.SubgroupShuffleXorF32(outVal, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreU32(outU32Buf, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
					})
				}, func() {
					kb.StoreF32(outBuf, outIdx, outVal)
				})
			})
		}
	}
	return kb.EndMain()
}

// QSAPrefillAttnV5Shader is an 8-wave (256-thread) B_kv=64 register-Q, bank-conflict-free, zero-smemC QSA Attention kernel!
// Combines V4's bank-conflict-free LDS (stride 68/20), register Q (mQ[0..7]), direct OpCompositeExtract (ZERO smemC!),
// and native Exp2 WITH 8 waves/WG -> 2 WGs/CU = 16 waves/CU (8 W/SM = 2x occupancy of 4-wave V4!) and only 4 LoadVec4/thread!
// Grid = (NHeadKV=2, T, 1), local_size_x = 256 (8 Wave32s).
func QSAPrefillAttnV5Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapInt8)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tS8 := kb.TS8
	tU8 := kb.TU8
	c16 := kb.C16
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c68 := kb.M.ConstantU32(kb.TU32, 68)
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	opsS8S8 := uint32(CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned)
	opsU8S8 := uint32(CoopOpBSigned | CoopOpCSigned | CoopOpRSigned)

	tMatAS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseA)
	tMatAU8 := kb.M.TypeCoopMatrix(tU8, kb.CScopeSub, c16, c16, cUseA)
	tMatBS8 := kb.M.TypeCoopMatrix(tS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullCS32 := kb.M.ConstantNull(tMatCS32)

	// LDS = 17,408 (KV, also stages Q during init!) + 6,144 (dual smemLog 2x12x64 -> eliminates Barrier #2 & 50% idle waves!) + 1,280 (P) + 896 (Sc) = 25,728 B (< 32 KB -> 2 WGs/CU = 16 waves/CU = 8 W/SM!)
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(64 * 68)
	smemLog, ptrSLog := kb.DeclareWorkgroupU32(2 * 12 * 64)
	smemP, ptrSP := kb.DeclareWorkgroupU32(16 * 20)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(224)

	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vCV4Base := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vCV4Base, StorageFunction)
	vJValid := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vJValid, StorageFunction)
	vIsSys := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vIsSys, StorageFunction)
	vVPageTmp := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPageTmp, StorageFunction)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAcc [2][8]uint32 // ONLY 16 VGPRs!
	for g := 0; g < 2; g++ {
		for k := 0; k < 8; k++ {
			vAcc[g][k] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAcc[g][k], StorageFunction)
		}
	}
	for g := 0; g < 2; g++ {
		for k := 0; k < 8; k++ {
			kb.M.Op(OpStore, vAcc[g][k], kb.CF0)
		}
	}

	kvh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	selStride := kb.LoadPC(8, kb.TU32)
	outIsF16 := kb.INe(kb.LoadPC(9, kb.TU32), kb.C0)
	p2sAddr := kb.LoadPC(10, kb.TU64)
	kvFlags := kb.LoadPC(11, kb.TU32)
	sysKAddr := kb.LoadPC(13, kb.TU64)
	sysVAddr := kb.LoadPC(14, kb.TU64)
	sysKScAddr := kb.LoadPC(15, kb.TU64)
	sysVScAddr := kb.LoadPC(16, kb.TU64)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cInvalidSlot := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysKAddr, cU64Zero)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
	isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)
	resolveCellHead := func(slot uint32) (uint32, uint32) {
		logPage := kb.Shr(slot, kb.C2)
		kb.M.Op(OpStore, vVPageTmp, logPage)
		kb.If(hasP2S, func() {
			kb.M.Op(OpStore, vVPageTmp, kb.LoadU32(p2sBuf, logPage))
		})
		vp := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vp, vVPageTmp)
		isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
		effPage := kb.Select(kb.TU32, isSys, logPage, vp)
		pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))
		flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		return kb.Select(kb.TU32, isPaged, pagedCH, flatCH), isSys
	}

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c80 := kb.M.ConstantU32(kb.TU32, 80)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c160 := kb.M.ConstantU32(kb.TU32, 160)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c768 := kb.M.ConstantU32(kb.TU32, 768)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c12288 := kb.M.ConstantU32(kb.TU32, 12288)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cf254 := kb.M.ConstantF32(kb.TF32, 254.0)
	cfInv254 := kb.M.ConstantF32(kb.TF32, 1.0/254.0)
	cf255 := kb.M.ConstantF32(kb.TF32, 255.0)
	cfInv255 := kb.M.ConstantF32(kb.TF32, 1.0/255.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	cfScaleLog2 := kb.M.ConstantF32(kb.TF32, float32(math.Log2E/math.Sqrt(256.0)))
	cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreSharedF32(smemSc, ptrSSc, lid, kb.CF0)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, lid), cfNegInf)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, lid), kb.CF0)
	})
	kb.If(kb.ULt(lid, c80), func() {
		kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*20), lid), kb.C0)
	})
	// Zero-pad Q rows 12..15 inside smemKV
	kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*68), lid), kb.C0)

	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	_ = cf254
	_ = cfInv254
	kb.If(kb.ULt(subID, kb.C6), func() {
		for hi := uint32(0); hi < 2; hi++ {
			hLocal := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
			qh := kb.IAdd(kvhQStart, hLocal)
			qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
			var qVals [8]uint32
			maxPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(kb.Shl(lane, kb.C3), kb.M.ConstantU32(kb.TU32, j))
				v := kb.LoadF32(qFullBuf, kb.IAdd(qHeadBase, d))
				qVals[j] = v
				maxPart = kb.FMax(maxPart, kb.FAbs(v))
			}
			maxAbs := kb.SubgroupFMax(maxPart)
			qSc := kb.FMul(kb.FMul(maxAbs, cfInv127), cfScaleLog2)
			invQSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedF32(smemSc, ptrSSc, hLocal, qSc)
			})
			pack4 := func(v0, v1, v2, v3 uint32) uint32 {
				toByte := func(vf uint32) uint32 {
					qF := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invQSc)), cfNeg127, cf127)
					s := kb.M.NewID()
					kb.M.Op(OpConvertFToS, kb.TS32, s, qF)
					return kb.BitAnd(kb.BitcastU32(s), cFF)
				}
				return kb.BitOr(
					kb.BitOr(toByte(v0), kb.Shl(toByte(v1), kb.C8)),
					kb.BitOr(kb.Shl(toByte(v2), kb.C16), kb.Shl(toByte(v3), kb.M.ConstantU32(kb.TU32, 24))),
				)
			}
			dstU32 := kb.IAdd(kb.IMul(hLocal, c68), kb.Shl(lane, kb.C1))
			kb.StoreSharedU32(smemKV, ptrSKV, dstU32, pack4(qVals[0], qVals[1], qVals[2], qVals[3]))
			kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(dstU32, kb.C1), pack4(qVals[4], qVals[5], qVals[6], qVals[7]))
		}
	})
	kb.WorkgroupBarrier()

	// Each wave loads 8 1-term S8 Q matrices (32 VGPRs vs 64 -> halves Q.K WMMAs & frees 40 VGPRs -> VGPR<=144!)
	subKV := kb.Shr(subID, kb.C1)      // 0..3
	subHalf := kb.BitAnd(subID, kb.C1) // 0..1
	subKOff := kb.Shl(subHalf, kb.C5)  // 0 or 32 u32s
	subLogHalfOff := kb.IMul(subHalf, c768)
	var mQHi [8]uint32
	for ks := uint32(0); ks < 8; ks++ {
		off := kb.IAdd(subKOff, kb.M.ConstantU32(kb.TU32, ks*4))
		pQHi := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSKV, pQHi, smemKV, off)
		mQHi[ks] = kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mQHi[ks], pQHi, cRowMajor, c68)
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	// 4x Cache-Line Coalesced KV load mapping: adjacent lanes colPart=0..3 read ONE exact 64B cache line (v4i*4 + colPart)!
	tokJ := kb.Shr(lid, kb.C2)           // 0..63
	colPart := kb.BitAnd(lid, kb.C3)     // 0..3
	colU32Base := kb.Shl(colPart, kb.C2) // 0, 4, 8, 12
	smKVBase := kb.IAdd(kb.IMul(tokJ, c68), colU32Base)
	isTokLeader := kb.IEq(colPart, kb.C0)

	subKVRowOff := kb.IMul(kb.Shl(subKV, kb.C4), c68)
	rnLane := kb.BitAnd(lane, c15)
	rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // RDNA4 extract layout: 0 or 8!
	isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
	packCol := kb.Shr(lane, kb.C2)
	j64Wave := kb.IAdd(kb.Shl(subKV, kb.C4), rnLane)

	// Preload b0 = 0 K + scales ONCE before the double-pumped K<->V pipeline loop!
	kb.If(kb.UGt(width, kb.C0), func() {
		jValid0 := kb.ULt(tokJ, width)
		siSafe0 := kb.Select(kb.TU32, jValid0, tokJ, kb.C0)
		slot0 := kb.LoadU32(selBuf, kb.IAdd(selBase, siSafe0))
		ch0, isSys0 := resolveCellHead(slot0)
		kCacheV40 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.Select(kb.TU64, isSys0, sysKAddr, kCacheAddr))
		kScBuf0 := kb.U64ToBuf(kb.PtrBufF32, kb.Select(kb.TU64, isSys0, sysKScAddr, kScAddr))
		vScBuf0 := kb.U64ToBuf(kb.PtrBufF32, kb.Select(kb.TU64, isSys0, sysVScAddr, vScAddr))
		kb.If(isTokLeader, func() {
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c96, tokJ), kb.Select(kb.TF32, jValid0, kb.LoadF32(kScBuf0, ch0), kb.CF0))
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c160, tokJ), kb.Select(kb.TF32, jValid0, kb.LoadF32(vScBuf0, ch0), kb.CF0))
		})
		cV40 := kb.IAdd(kb.Shl(ch0, kb.C4), colPart)
		kb.M.Op(OpStore, vCV4Base, cV40)
		kb.M.Op(OpStore, vJValid, kb.Select(kb.TU32, jValid0, kb.C1, kb.C0))
		kb.M.Op(OpStore, vIsSys, kb.Select(kb.TU32, isSys0, kb.C1, kb.C0))
		for v4i := uint32(0); v4i < 4; v4i++ {
			kv4 := kb.LoadVec4U32(kCacheV40, kb.IAdd(cV40, kb.M.ConstantU32(kb.TU32, v4i*4)))
			for wi := uint32(0); wi < 4; wi++ {
				kw := kb.Extract(kb.TU32, kv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*16+wi)), kb.Select(kb.TU32, jValid0, kw, kb.C0))
			}
		}
		kb.WorkgroupBarrier()
	})

	kb.ForU32(kb.C0, width, c64, func(b0 uint32) {
		cV4Base := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, cV4Base, vCV4Base)
		jvU32 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, jvU32, vJValid)
		jValid := kb.INe(jvU32, kb.C0)
		isSysU32 := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, isSysU32, vIsSys)
		vCacheV4Cur := kb.U64ToBuf(kb.PtrBufVec4U32, kb.Select(kb.TU64, kb.INe(isSysU32, kb.C0), sysVAddr, vCacheAddr))

		// 1. Overlap 4x coalesced V prefetch from L3 WITH 8 Q.K WMMAs (1-term S8 Q: 2x fewer WMMAs, -40 VGPRs!)
		var vPref [4]uint32
		for v4i := uint32(0); v4i < 4; v4i++ {
			vPref[v4i] = kb.LoadVec4U32(vCacheV4Cur, kb.IAdd(cV4Base, kb.M.ConstantU32(kb.TU32, v4i*4)))
		}
		accHi := cNullCS32
		for ks := uint32(0); ks < 8; ks++ {
			pK := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pK, smemKV, kb.IAdd(subKVRowOff, kb.IAdd(subKOff, kb.M.ConstantU32(kb.TU32, ks*4))))
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pK, cColMajor, c68)
			nH := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nH, mQHi[ks], mB, accHi, opsS8S8)
			accHi = nH
		}
		// ALL 8 waves write their half-dot IN PARALLEL into dual smemLog (eliminates Barrier #2 & 50% idle waves!)
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			kb.If(kb.ULt(h, c12), func() {
				v := kb.S32ToF32(kb.Extract(kb.TS32, accHi, e))
				kb.StoreSharedU32(smemLog, ptrSLog, kb.IAdd(subLogHalfOff, kb.IAdd(kb.Shl(h, kb.C6), j64Wave)), kb.F32ToU32Bits(v))
			})
		}
		kb.WorkgroupBarrier() // Barrier #1 (smemKV dead, both halves of smemLog ready!)

		// 2. Commit prefetched V into smemKV + overlap NEXT slotN (selBuf!) prefetch with Softmax!
		for v4i := uint32(0); v4i < 4; v4i++ {
			for wi := uint32(0); wi < 4; wi++ {
				vw := kb.Extract(kb.TU32, vPref[v4i], wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*16+wi)), kb.Select(kb.TU32, jValid, vw, kb.C0))
			}
		}
		bNext := kb.IAdd(b0, c64)
		hasNext := kb.ULt(bNext, width)
		siN := kb.IAdd(bNext, tokJ)
		jValidN := kb.ULt(siN, width)
		siSafeN := kb.Select(kb.TU32, jValidN, siN, kb.C0)
		slotN := kb.LoadU32(selBuf, kb.IAdd(selBase, siSafeN))
		kb.If(kb.ULt(subID, kb.C6), func() {
			kSc0 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c96, lane))
			kSc1 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c96, kb.IAdd(lane, c32)))
			vSc0 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c160, lane))
			vSc1 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c160, kb.IAdd(lane, c32)))
			ok0 := kb.ULt(kb.IAdd(b0, lane), width)
			ok1 := kb.ULt(kb.IAdd(b0, kb.IAdd(lane, c32)), width)
			for hi := uint32(0); hi < 2; hi++ {
				h := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, hi))
				qScH := kb.LoadSharedF32(smemSc, ptrSSc, h)
				hLogBase := kb.Shl(h, kb.C6)
				idx0 := kb.IAdd(hLogBase, lane)
				idx1 := kb.IAdd(hLogBase, kb.IAdd(lane, c32))
				s0A := kb.U32BitsToF32(kb.LoadSharedU32(smemLog, ptrSLog, idx0))
				s0B := kb.U32BitsToF32(kb.LoadSharedU32(smemLog, ptrSLog, kb.IAdd(c768, idx0)))
				s1A := kb.U32BitsToF32(kb.LoadSharedU32(smemLog, ptrSLog, idx1))
				s1B := kb.U32BitsToF32(kb.LoadSharedU32(smemLog, ptrSLog, kb.IAdd(c768, idx1)))
				lv0 := kb.Select(kb.TF32, ok0, kb.FMul(kb.FAdd(s0A, s0B), kb.FMul(qScH, kSc0)), cfNegInf)
				lv1 := kb.Select(kb.TF32, ok1, kb.FMul(kb.FAdd(s1A, s1B), kb.FMul(qScH, kSc1)), cfNegInf)
				oldM := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h))
				oldL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h))
				newM := kb.FMax(oldM, kb.SubgroupFMax(kb.FMax(lv0, lv1)))
				alpha := kb.Exp2(kb.FSub(oldM, newM))
				p0 := kb.Select(kb.TF32, ok0, kb.Exp2(kb.FSub(lv0, newM)), kb.CF0)
				p1 := kb.Select(kb.TF32, ok1, kb.Exp2(kb.FSub(lv1, newM)), kb.CF0)
				newL := kb.FAdd(kb.FMul(oldL, alpha), kb.SubgroupFAdd(kb.FAdd(p0, p1)))
				pv0 := kb.FMul(p0, vSc0)
				pv1 := kb.FMul(p1, vSc1)
				pvMax0 := kb.SubgroupFMax(pv0)
				pvMax1 := kb.SubgroupFMax(pv1)
				pvScale0 := kb.FMul(pvMax0, cfInv255)
				pvScale1 := kb.FMul(pvMax1, cfInv255)
				invPV0 := kb.Select(kb.TF32, kb.FGt(pvMax0, cfTiny), kb.FDiv(cf255, pvMax0), kb.CF0)
				invPV1 := kb.Select(kb.TF32, kb.FGt(pvMax1, cfTiny), kb.FDiv(cf255, pvMax1), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, h), newM)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h), newL)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h), alpha)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h), pvScale0)
					kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c80, h), pvScale1)
				})
				hPBase := kb.IMul(h, c20)
				packPV := func(pv, invPV, pColOff uint32) {
					qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(pv, invPV)), kb.CF0, cf255)
					qu := kb.M.NewID()
					kb.M.Op(OpConvertFToU, kb.TU32, qu, qf)
					q0 := kb.BitAnd(qu, cFF)
					pk := kb.BitOr(
						kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
						kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
					)
					kb.If(isPackLeader, func() {
						kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(hPBase, kb.IAdd(pColOff, packCol)), pk)
					})
				}
				packPV(pv0, invPV0, kb.C0)
				packPV(pv1, invPV1, kb.C8)
			}
		})
		kb.WorkgroupBarrier() // Barrier #2

		// 3. Overlap NEXT b0+64 K prefetch (slotN ALREADY loaded during Softmax -> ZERO pointer-chase stall!) WITH P.V WMMAs!
		chN, isSysN := resolveCellHead(slotN)
		kCacheV4N := kb.U64ToBuf(kb.PtrBufVec4U32, kb.Select(kb.TU64, isSysN, sysKAddr, kCacheAddr))
		kScBufN := kb.U64ToBuf(kb.PtrBufF32, kb.Select(kb.TU64, isSysN, sysKScAddr, kScAddr))
		vScBufN := kb.U64ToBuf(kb.PtrBufF32, kb.Select(kb.TU64, isSysN, sysVScAddr, vScAddr))
		cV4N := kb.IAdd(kb.Shl(chN, kb.C4), colPart)
		var kScN, vScN uint32
		kScN = kb.Select(kb.TF32, kb.LogAnd(isTokLeader, jValidN), kb.LoadF32(kScBufN, kb.Select(kb.TU32, isTokLeader, chN, kb.C0)), kb.CF0)
		vScN = kb.Select(kb.TF32, kb.LogAnd(isTokLeader, jValidN), kb.LoadF32(vScBufN, kb.Select(kb.TU32, isTokLeader, chN, kb.C0)), kb.CF0)
		var kPref [4]uint32
		for v4i := uint32(0); v4i < 4; v4i++ {
			kPref[v4i] = kb.LoadVec4U32(kCacheV4N, kb.IAdd(cV4N, kb.M.ConstantU32(kb.TU32, v4i*4)))
		}

		// P.V: 8 waves x 2 tiles (32 dims/wave!) with hoisted al/pvSc0/pvSc1 (overlapped with NEXT K L3 loads!)
		var mA [4]uint32
		for ks := uint32(0); ks < 4; ks++ {
			pP := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSP, pP, smemP, kb.M.ConstantU32(kb.TU32, ks*4))
			mA[ks] = kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAU8, mA[ks], pP, cRowMajor, c20)
		}
		var alArr [8]uint32
		var pv0Arr [8]uint32
		var pv1Arr [8]uint32
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			hSafe := kb.Select(kb.TU32, kb.ULt(h, c12), h, kb.C0)
			alArr[e] = kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c48, hSafe))
			pv0Arr[e] = kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c64, hSafe))
			pv1Arr[e] = kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c80, hSafe))
		}
		for g := uint32(0); g < 2; g++ {
			dU32Off := kb.IAdd(kb.Shl(subID, kb.C3), kb.M.ConstantU32(kb.TU32, g*4))
			pvAcc0 := cNullCS32
			for ks := uint32(0); ks < 2; ks++ {
				pV := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSKV, pV, smemKV, kb.IAdd(kb.M.ConstantU32(kb.TU32, ks*16*68), dU32Off))
				mB := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pV, cRowMajor, c68)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nxt, mA[ks], mB, pvAcc0, opsU8S8)
				pvAcc0 = nxt
			}
			pvAcc1 := cNullCS32
			for ks := uint32(2); ks < 4; ks++ {
				pV := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSKV, pV, smemKV, kb.IAdd(kb.M.ConstantU32(kb.TU32, ks*16*68), dU32Off))
				mB := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pV, cRowMajor, c68)
				nxt := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nxt, mA[ks], mB, pvAcc1, opsU8S8)
				pvAcc1 = nxt
			}
			for e := uint32(0); e < 8; e++ {
				s0 := kb.Extract(kb.TS32, pvAcc0, e)
				s1 := kb.Extract(kb.TS32, pvAcc1, e)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				upd := kb.FMA(kb.S32ToF32(s0), pv0Arr[e], kb.FMul(curA, alArr[e]))
				upd = kb.FMA(kb.S32ToF32(s1), pv1Arr[e], upd)
				kb.M.Op(OpStore, vAcc[g][e], upd)
			}
		}

		// Commit ALREADY-PREFETCHED next K + scales into smemKV/smemSc!
		kb.If(hasNext, func() {
			kb.WorkgroupBarrier() // Barrier #3 (P.V done reading smemKV!)
			kb.If(isTokLeader, func() {
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c96, tokJ), kScN)
				kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c160, tokJ), vScN)
			})
			for v4i := uint32(0); v4i < 4; v4i++ {
				for wi := uint32(0); wi < 4; wi++ {
					kw := kb.Extract(kb.TU32, kPref[v4i], wi)
					kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*16+wi)), kb.Select(kb.TU32, jValidN, kw, kb.C0))
				}
			}
			kb.M.Op(OpStore, vCV4Base, cV4N)
			kb.M.Op(OpStore, vJValid, kb.Select(kb.TU32, jValidN, kb.C1, kb.C0))
			kb.M.Op(OpStore, vIsSys, kb.Select(kb.TU32, isSysN, kb.C1, kb.C0))
			kb.WorkgroupBarrier() // Barrier #4 (next K ready!)
		})
	})

	outTokBase := kb.IMul(tok, c6144)
	isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
	for g := uint32(0); g < 2; g++ {
		dTileBase := kb.IAdd(kb.Shl(subID, kb.C5), kb.M.ConstantU32(kb.TU32, g*16))
		d := kb.IAdd(dTileBase, rnLane)
		for e := uint32(0); e < 8; e++ {
			h := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e))
			kb.If(kb.ULt(h, c12), func() {
				qh := kb.IAdd(kvhQStart, h)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][e])
				invL := kb.FDiv(kb.CF1, kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c32, h)))
				gate := kb.LoadF32(qFullBuf, kb.IAdd(qTokBase, kb.IAdd(kb.IMul(qh, c512), kb.IAdd(c256, d))))
				outVal := kb.FMul(kb.FMul(curA, invL), kb.Sigmoid(gate))
				outIdx := kb.IAdd(outTokBase, kb.IAdd(kb.IMul(qh, c256), d))
				kb.IfElse(outIsF16, func() {
					partner := kb.SubgroupShuffleXorF32(outVal, kb.C1)
					kb.If(isEvenLane, func() {
						kb.StoreU32(outU32Buf, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
					})
				}, func() {
					kb.StoreF32(outBuf, outIdx, outVal)
				})
			})
		}
	}
	return kb.EndMain()
}

// QSABlockScorerCoopV2Shader computes 128x128 FP16-output QSA Indexer Block Scores using:
//   - 128x128 tile (2x less Q traffic, 2x less K traffic, 4x fewer WGs, 4x more WMMAs per barrier vs V1 64x64!),
//   - Packed u32 smemK[128x68] (34.8 KB) + smemQ[128x20] (10.2 KB) = 45.0 KB LDS (ZERO smemC!),
//   - Direct RDNA4 OpCompositeExtract ReLU accumulation across all 4 heads in VGPRs,
//   - Packed FP16 QSAScores output (2x less GDDR6 write+read traffic, 8-block aligned stride = nGroups*8) + bit-exact F32 QSAGroupMax!
// Grid = (ceil(nBlocks/128), ceil(T/128), 1), local_size_x = 256 (8 Wave32s, 4x2 waves -> 32x64 = 2x4 tiles/wave).
// Uses QSAScorerPushConst.
func QSABlockScorerCoopV2Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c32 := kb.C32
	c68 := kb.M.ConstantU32(kb.TU32, 68)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cV4Zero := kb.M.ConstantNull(kb.TVec4F32)

	// LDS: smemK[128 x 68 u32] (34.8 KB) + smemQ[128 x 20 u32] (10.2 KB) = 45.0 KB (< 64 KB), ZERO smemC!
	smemK, ptrSK := kb.DeclareWorkgroupU32(128 * 68)
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(128 * 20)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var accSc [2][4][8]uint32
	var vC [2][4]uint32
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 4; tn++ {
			vC[tm][tn] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnMatC, vC[tm][tn], StorageFunction)
			for e := 0; e < 8; e++ {
				accSc[tm][tn][e] = kb.M.NewID()
				kb.M.Op(OpVariable, tPtrFnF32, accSc[tm][tn][e], StorageFunction)
			}
		}
	}
	for tm := 0; tm < 2; tm++ {
		for tn := 0; tn < 4; tn++ {
			for e := 0; e < 8; e++ {
				kb.M.Op(OpStore, accSc[tm][tn][e], kb.CF0)
			}
		}
	}

	wgB := kb.WGIdX()
	wgT := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C1)    // 0..3 (32 queries each = 2 M-tiles)
	subN := kb.BitAnd(subID, kb.C1) // 0..1 (64 blocks each = 4 N-tiles)

	basePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	nBlocks := kb.LoadPC(8, kb.TU32)

	t0 := kb.IMul(wgT, c128)
	b0 := kb.IMul(wgB, c128)

	// Causal early-exit: max valid block for this tile's last query is (basePos + t0 + 127 + 1) / 4!
	lastT := kb.IAdd(t0, kb.M.ConstantU32(kb.TU32, 127))
	maxValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, lastT), kb.C1), kb.C2)
	kb.If(kb.LogAnd(kb.ULt(t0, T), kb.ULt(b0, maxValidB)), func() {
		qV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		kV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
		scU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)
		cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

		// 1. Stage ALL K[b0..b0+127, 0..127] ONCE into packed-u32 smemK[128 x 68]!
		// 128 rows x 32 vec4_f32 = 4096 vec4 / 256 threads = 16 vec4/thread (rolled loop keeps ISA compact!)
		kRow0 := kb.Shr(lid, kb.C5)                            // 0..7
		kColV4 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31)) // 0..31
		kColU32 := kb.Shl(kColV4, kb.C1)                       // 0, 2, ..., 62
		kb.ForU32DontUnroll(kb.C0, c128, kb.C8, func(rStep uint32) {
			rLoc := kb.IAdd(kRow0, rStep)
			bGlob := kb.IAdd(b0, rLoc)
			bOk := kb.ULt(bGlob, nBlocks)
			bSafe := kb.Select(kb.TU32, bOk, bGlob, kb.C0)
			kv := kb.Select(kb.TVec4F32, bOk, kb.LoadVec4F32(kV4Buf, kb.IAdd(kb.Shl(bSafe, kb.C5), kColV4)), cV4Zero)
			smBase := kb.IAdd(kb.IMul(rLoc, c68), kColU32)
			kb.StoreSharedU32(smemK, ptrSK, smBase, kb.PackHalf2x16(kb.Extract(kb.TF32, kv, 0), kb.Extract(kb.TF32, kv, 1)))
			kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(smBase, kb.C1), kb.PackHalf2x16(kb.Extract(kb.TF32, kv, 2), kb.Extract(kb.TF32, kv, 3)))
		})

		// Q load mapping for K_step=32: 128 rows x 8 vec4 = 1024 vec4 / 256 threads = 4 vec4/thread!
		qRow0 := kb.Shr(lid, kb.C3)      // 0..31
		qColV4 := kb.BitAnd(lid, kb.C7)  // 0..7
		qColU32 := kb.Shl(qColV4, kb.C1) // 0, 2, ..., 14

		subMInWG := kb.Shl(subM, kb.C5) // 0, 32, 64, 96
		subNInWG := kb.Shl(subN, kb.C6) // 0, 64

		var ptrQ [2][2]uint32
		for tm := uint32(0); tm < 2; tm++ {
			for ks := uint32(0); ks < 2; ks++ {
				ptrQ[tm][ks] = kb.M.NewID()
				rowM := kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16))
				kb.M.Op(OpAccessChain, ptrSQ, ptrQ[tm][ks], smemQ, kb.IAdd(kb.IMul(rowM, c20), kb.M.ConstantU32(kb.TU32, ks*8)))
			}
		}

		// 2. Rolled loop over 4 Indexer query heads h = 0..3 (compact ISA!)
		kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(h uint32) {
			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 4; tn++ {
					kb.M.Op(OpStore, vC[tm][tn], cNullC)
				}
			}
			hV4Off := kb.Shl(h, kb.C5) // h * 32

			kb.ForU32DontUnroll(kb.C0, c128, c32, func(kBase uint32) {
				kV4 := kb.Shr(kBase, kb.C2)
				kU32 := kb.Shr(kBase, kb.C1)
				for rStep := uint32(0); rStep < 128; rStep += 32 {
					rLoc := kb.IAdd(qRow0, kb.M.ConstantU32(kb.TU32, rStep))
					tGlob := kb.IAdd(t0, rLoc)
					tOk := kb.ULt(tGlob, T)
					tSafe := kb.Select(kb.TU32, tOk, tGlob, kb.C0)
					qv := kb.Select(kb.TVec4F32, tOk, kb.LoadVec4F32(qV4Buf, kb.IAdd(kb.IAdd(kb.IMul(tSafe, c128), hV4Off), kb.IAdd(kV4, qColV4))), cV4Zero)
					smBase := kb.IAdd(kb.IMul(rLoc, c20), qColU32)
					kb.StoreSharedU32(smemQ, ptrSQ, smBase, kb.PackHalf2x16(kb.Extract(kb.TF32, qv, 0), kb.Extract(kb.TF32, qv, 1)))
					kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(smBase, kb.C1), kb.PackHalf2x16(kb.Extract(kb.TF32, qv, 2), kb.Extract(kb.TF32, qv, 3)))
				}
				kb.WorkgroupBarrier()

				var curC [2][4]uint32
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 4; tn++ {
						curC[tm][tn] = kb.M.NewID()
						kb.M.Op(OpLoad, tMatC, curC[tm][tn], vC[tm][tn])
					}
				}
				for ks := uint32(0); ks < 2; ks++ {
					var mA [2]uint32
					for tm := 0; tm < 2; tm++ {
						mA[tm] = kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, mA[tm], ptrQ[tm][ks], cRowMajor, c20)
					}
					kColOffU32 := kb.IAdd(kU32, kb.M.ConstantU32(kb.TU32, ks*8))
					var mB [4]uint32
					for tn := uint32(0); tn < 4; tn++ {
						pK := kb.M.NewID()
						rowN := kb.IAdd(subNInWG, kb.M.ConstantU32(kb.TU32, tn*16))
						kb.M.Op(OpAccessChain, ptrSK, pK, smemK, kb.IAdd(kb.IMul(rowN, c68), kColOffU32))
						mB[tn] = kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, mB[tn], pK, cColMajor, c68)
					}
					for tm := 0; tm < 2; tm++ {
						for tn := 0; tn < 4; tn++ {
							nxt := kb.M.NewID()
							kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, mA[tm], mB[tn], curC[tm][tn])
							curC[tm][tn] = nxt
						}
					}
				}
				for tm := 0; tm < 2; tm++ {
					for tn := 0; tn < 4; tn++ {
						kb.M.Op(OpStore, vC[tm][tn], curC[tm][tn])
					}
				}
				kb.WorkgroupBarrier()
			})

			// Direct RDNA4 OpCompositeExtract ReLU accumulation purely in VGPRs (ZERO smemC!)
			for tm := 0; tm < 2; tm++ {
				for tn := 0; tn < 4; tn++ {
					cMat := kb.M.NewID()
					kb.M.Op(OpLoad, tMatC, cMat, vC[tm][tn])
					for e := uint32(0); e < 8; e++ {
						dot := kb.Extract(kb.TF32, cMat, e)
						prev := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, prev, accSc[tm][tn][e])
						kb.M.Op(OpStore, accSc[tm][tn][e], kb.FAdd(prev, kb.FMax(dot, kb.CF0)))
					}
				}
			}
		})

		// 3. Epilogue: Direct RDNA4 OpCompositeExtract -> packed FP16 QSAScores (StoreU32) + bit-exact F32 QSAGroupMax!
		// RDNA4 16x16 tMatC layout: col (block) = lane & 15, row (query) = (lane >> 4)*8 + e!
		nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
		scoreStride := kb.Shl(nGroups, kb.C3)    // multiple of 8 blocks
		scoreStrideU32 := kb.Shl(nGroups, kb.C2) // multiple of 4 u32s (= 1 vec4_u32 per group)
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		isGrpLeader := kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)

		for tm := uint32(0); tm < 2; tm++ {
			tTileBase := kb.IAdd(t0, kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, tm*16)))
			for tn := uint32(0); tn < 4; tn++ {
				bGlob := kb.IAdd(b0, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, tn*16), rnLane)))
				bOk := kb.ULt(bGlob, nBlocks)
				bInStride := kb.ULt(bGlob, scoreStride)
				grpGlob := kb.Shr(bGlob, kb.C3)
				bHalf := kb.Shr(bGlob, kb.C1)
				for e := uint32(0); e < 8; e++ {
					tGlob := kb.IAdd(tTileBase, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, e)))
					tOk := kb.ULt(tGlob, T)
					nValidB := kb.Shr(kb.IAdd(kb.IAdd(basePos, tGlob), kb.C1), kb.C2)
					sc := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, sc, accSc[tm][tn][e])
					causalOk := kb.LogAnd(bOk, kb.ULt(bGlob, nValidB))
					clampedSc := kb.Select(kb.TF32, causalOk, kb.ExtF32(GLSLFClamp, sc, kb.CF0, cfClampHi), kb.CF0)
					// Exact FP16 round-trip so GroupMax matches stored FP16 scores bit-for-bit!
					sF16 := kb.M.NewID()
					kb.M.Op(OpFConvert, tF16, sF16, clampedSc)
					sF32 := kb.M.NewID()
					kb.M.Op(OpFConvert, kb.TF32, sF32, sF16)

					partner := kb.SubgroupShuffleXorF32(sF32, kb.C1)
					kb.If(kb.LogAnd(kb.LogAnd(tOk, isEvenLane), bInStride), func() {
						kb.StoreU32(scU32Buf, kb.IAdd(kb.IMul(tGlob, scoreStrideU32), bHalf), kb.PackHalf2x16(sF32, partner))
					})

					gmIn := kb.Select(kb.TF32, causalOk, sF32, cfNegInf)
					gMax := kb.FMax(gmIn, kb.SubgroupShuffleXorF32(gmIn, kb.C1))
					gMax = kb.FMax(gMax, kb.SubgroupShuffleXorF32(gMax, kb.C2))
					gMax = kb.FMax(gMax, kb.SubgroupShuffleXorF32(gMax, kb.C4))
					kb.If(kb.LogAnd(kb.LogAnd(tOk, isGrpLeader), kb.ULt(grpGlob, nGroups)), func() {
						kb.StoreF32(gmBuf, kb.IAdd(kb.IMul(tGlob, nGroups), grpGlob), gMax)
					})
				}
			}
		}
	})
	return kb.EndMain()
}

// QSATopKSelectV2Shader selects exact Top-K blocks (K=512 -> 2048 KV tokens) from packed FP16 QSAScores:
//   - 128-bit coalesced LoadVec4U32 (8 FP16 blocks = 1 Group per load!) matching QSABlockScorerCoopV2Shader,
//   - GroupMax gmBkt==0 early-skip + bkt==0 zero-atomic skip in Pass 1 (eliminates bucket-0 LDS atomic contention!),
//   - Fused single-pass Pass 2 using strictCount disjoint cursors (eliminates Pass 2B scan + 1 barrier!),
//   - Parallel 48-step hierarchical threshold scan + Bitonic Sort.
// Grid = (T, 1, 1), local_size_x = 256. Uses QSAScorerPushConst.
func QSATopKSelectV2Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	smemHist, ptrHist := kb.DeclareWorkgroupU32(2048)    // 8 KB LDS
	smemChosen, ptrChosen := kb.DeclareWorkgroupU32(512) // 2 KB LDS
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(16)      // [0]=threshBkt, [1]=strictCount, [2]=gtCursor, [3]=eqLimit, [4]=eqCursor, [8..15]=8 wave sums
	smemMaxRed, ptrMaxRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vAcc, StorageFunction)
	vFound := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vFound, StorageFunction)
	vEqCnt := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqCnt, StorageFunction)
	vEqMask := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqMask, StorageFunction)
	vEqRank := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vEqRank, StorageFunction)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	basePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	nBlocks := kb.LoadPC(8, kb.TU32)
	resCells := kb.LoadPC(9, kb.TU32)
	selStride := kb.LoadPC(10, kb.TU32)
	topKB := kb.LoadPC(11, kb.TU32) // 512
	usedBitsAddr := kb.LoadPC(12, kb.TU64)
	chosenBlocksAddr := kb.LoadPC(13, kb.TU64)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	hasUsedBits := kb.INeU64(usedBitsAddr, cU64Zero)
	hasChosenBlocks := kb.INeU64(chosenBlocksAddr, cU64Zero)
	usedBitsBuf := kb.U64ToBuf(kb.PtrBufU32, usedBitsAddr)
	chosenBlocksBuf := kb.U64ToBuf(kb.PtrBufU32, chosenBlocksAddr)
	useRawLogical := kb.IEq(resCells, kb.C0)
	resSafe := kb.Select(kb.TU32, useRawLogical, kb.C1, resCells)
	mapCell := func(p uint32) uint32 {
		return kb.Select(kb.TU32, useRawLogical, p, kb.UMod(p, resSafe))
	}
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	markPageUsed := func(pg uint32) {
		kb.If(hasUsedBits, func() {
			wordIdx := kb.Shr(pg, kb.C5)
			bitMask := kb.Shl(kb.C1, kb.BitAnd(pg, c31))
			kb.AtomicOrGlobalU32(usedBitsBuf, wordIdx, bitMask)
		})
	}

	kb.If(kb.ULt(t, T), func() {
		scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
		gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
		widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))

		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c2048 := kb.M.ConstantU32(kb.TU32, 2048)
		c2051 := kb.M.ConstantU32(kb.TU32, 2051)
		c2047 := kb.M.ConstantU32(kb.TU32, 2047)

		nKV := kb.IAdd(kb.IAdd(basePos, t), kb.C1)
		selBase := kb.IMul(t, selStride)

		// Fast path: 0-ULP short-circuit when nKV <= 2051!
		isShort := kb.ULt(nKV, kb.IAdd(c2051, kb.C1))
		kb.If(isShort, func() {
			kb.ForU32(lid, nKV, c256, func(p uint32) {
				kb.StoreU32(selBuf, kb.IAdd(selBase, p), mapCell(p))
			})
			nPagesShort := kb.Shr(kb.IAdd(nKV, kb.C3), kb.C2)
			kb.ForU32(lid, nPagesShort, c256, func(pg uint32) {
				markPageUsed(pg)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsBuf, t, nKV)
			})
		})

		// Long-context path: nKV > 2051
		kb.If(kb.UGt(nKV, c2051), func() {
			nValid := kb.Shr(nKV, kb.C2) // nKV / 4
			nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
			gmBase := kb.IMul(t, nGroups) // same index for gmBuf (F32) and scV4Buf (Vec4U32 = 8 FP16s)!
			nValidGroups := kb.Shr(kb.IAdd(nValid, kb.C7), kb.C3)

			lane := kb.SubLane()
			subID := kb.Shr(lid, kb.C5)
			cf2047 := kb.M.ConstantF32(kb.TF32, 2047.0)
			cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

			// 1. Find maxScore over the 8x-smaller GroupMax array!
			maxPart := kb.ForU32Accum(lid, nValidGroups, c256, kb.CF0, func(g, curM uint32) uint32 {
				return kb.FMax(curM, kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemMaxRed, ptrMaxRed, subID, subM) })
			kb.WorkgroupBarrier()
			maxSc := kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxSc = kb.FMax(maxSc, kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.M.ConstantU32(kb.TU32, s)))
			}
			bktScale := kb.Select(kb.TF32, kb.FGt(maxSc, cfTiny), kb.FDiv(cf2047, maxSc), kb.CF0)

			scoreToBkt := func(vF32 uint32) uint32 {
				cl := kb.ExtF32(GLSLFClamp, kb.FMul(kb.FMax(vF32, kb.CF0), bktScale), kb.CF0, cf2047)
				u := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, u, cl)
				return u
			}

			// Zero 2048-bucket histogram in LDS (8 stores/thread)
			kb.ForU32(lid, c2048, c256, func(i uint32) {
				kb.StoreSharedU32(smemHist, ptrHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, kb.C8), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, lid, kb.C0)
			})
			kb.WorkgroupBarrier()

			// Pass 1: GroupMax-pruned vectorized 8-block FP16 histogram (ZERO bucket-0 LDS atomics!)
			kb.ForU32(lid, nValidGroups, c256, func(g uint32) {
				gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
				kb.If(kb.UGt(gmBkt, kb.C0), func() {
					sv4 := kb.LoadVec4U32(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						p := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, sv4, wi))
						for pair := uint32(0); pair < 2; pair++ {
							b := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2+pair))
							kb.If(kb.ULt(b, nValid), func() {
								bkt := scoreToBkt(kb.Extract(kb.TF32, p, pair))
								kb.If(kb.UGt(bkt, kb.C0), func() {
									kb.AtomicAddSharedU32(smemHist, ptrHist, bkt, kb.C1)
								})
							})
						}
					}
				})
			})
			kb.WorkgroupBarrier()

			// Parallel 256-thread hierarchical scan of 2048 descending buckets (48 steps)
			revBase := kb.Shl(lid, kb.C3)
			cSum := kb.C0
			for k := uint32(0); k < 8; k++ {
				bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.M.ConstantU32(kb.TU32, k)))
				cSum = kb.IAdd(cSum, kb.LoadSharedU32(smemHist, ptrHist, bkt))
			}
			kb.StoreSharedU32(smemChosen, ptrChosen, lid, cSum)
			wSum := kb.SubgroupUAdd(cSum)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, subID), wSum)
			})
			kb.WorkgroupBarrier()

			// Thread 0 pinpoints exact threshBkt + strictCount and initializes Pass 2 disjoint cursors!
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.M.Op(OpStore, vAcc, kb.C0)
				kb.M.Op(OpStore, vFound, kb.C0)
				kb.ForU32(kb.C0, kb.C8, kb.C1, func(w uint32) {
					found := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, found, vFound)
					kb.If(kb.IEq(found, kb.C0), func() {
						ws := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, w))
						cur := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, cur, vAcc)
						nxt := kb.IAdd(cur, ws)
						kb.IfElse(kb.UGe(nxt, topKB), func() {
							wBase := kb.Shl(w, kb.C5)
							kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci uint32) {
								f2 := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TU32, f2, vFound)
								kb.If(kb.IEq(f2, kb.C0), func() {
									chIdx := kb.IAdd(wBase, ci)
									cs := kb.LoadSharedU32(smemChosen, ptrChosen, chIdx)
									cCur := kb.M.NewID()
									kb.M.Op(OpLoad, kb.TU32, cCur, vAcc)
									cNxt := kb.IAdd(cCur, cs)
									kb.IfElse(kb.UGe(cNxt, topKB), func() {
										chRevBase := kb.Shl(chIdx, kb.C3)
										kb.ForU32(kb.C0, kb.C8, kb.C1, func(k uint32) {
											f3 := kb.M.NewID()
											kb.M.Op(OpLoad, kb.TU32, f3, vFound)
											kb.If(kb.IEq(f3, kb.C0), func() {
												bkt := kb.ISub(c2047, kb.IAdd(chRevBase, k))
												cnt := kb.LoadSharedU32(smemHist, ptrHist, bkt)
												bCur := kb.M.NewID()
												kb.M.Op(OpLoad, kb.TU32, bCur, vAcc)
												bNxt := kb.IAdd(bCur, cnt)
												kb.If(kb.UGe(bNxt, topKB), func() {
													kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, bkt)
													kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, bCur)
													kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.ISub(topKB, bCur))
													kb.M.Op(OpStore, vFound, kb.C1)
												})
												kb.M.Op(OpStore, vAcc, bNxt)
											})
										})
									}, func() {
										kb.M.Op(OpStore, vAcc, cNxt)
									})
								})
							})
						}, func() {
							kb.M.Op(OpStore, vAcc, nxt)
						})
					})
				})
				// Fallback when total non-zero blocks < topKB: threshBkt = 0, strictCount = totalNonZero!
				fEnd := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, fEnd, vFound)
				kb.If(kb.IEq(fEnd, kb.C0), func() {
					totNZ := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, totNZ, vAcc)
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, totNZ)
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.ISub(topKB, totNZ))
				})
				// Pass 2A cursor [0..strictCount-1] for bkt > threshBkt; Pass 2B deterministic counter [4] = 0..eqLimit
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.C0)
			})
			kb.WorkgroupBarrier()

			// Pass 2A: Collect ALL blocks strictly above threshBkt (strictCount < topKB -> all fit, sorted by bitonic sort!)
			threshBkt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
			strictCount := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C1)
			eqLimit := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C3)
			kb.ForU32(lid, nValidGroups, c256, func(g uint32) {
				gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
				kb.If(kb.UGt(gmBkt, threshBkt), func() {
					sv4 := kb.LoadVec4U32(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						p := kb.M.NewID()
						kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, sv4, wi))
						for pair := uint32(0); pair < 2; pair++ {
							b := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2+pair))
							kb.If(kb.ULt(b, nValid), func() {
								bkt := scoreToBkt(kb.Extract(kb.TF32, p, pair))
								kb.If(kb.UGt(bkt, threshBkt), func() {
									slot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C1)
									kb.If(kb.ULt(slot, topKB), func() {
										kb.StoreSharedU32(smemChosen, ptrChosen, slot, b)
									})
								})
							})
						}
					}
				})
			})
			kb.WorkgroupBarrier()

			// Pass 2B: 100% DETERMINISTIC lower-block-ID tie-breaking for bkt == threshBkt (Spec §2.4(D) Trap 8)!
			// Uses wave exclusive prefix sums over ascending 256-group chunks -> zero atomic race, identical across runs!
			kb.If(kb.UGt(eqLimit, kb.C0), func() {
				kb.ForU32(kb.C0, nValidGroups, c256, func(gBase uint32) {
					curEq := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C4)
					kb.If(kb.ULt(curEq, eqLimit), func() {
						kb.M.Op(OpStore, vEqCnt, kb.C0)
						kb.M.Op(OpStore, vEqMask, kb.C0)
						g := kb.IAdd(gBase, lid)
						kb.If(kb.ULt(g, nValidGroups), func() {
							gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
							kb.If(kb.UGe(gmBkt, threshBkt), func() {
								sv4 := kb.LoadVec4U32(scV4Buf, kb.IAdd(gmBase, g))
								bStart := kb.Shl(g, kb.C3)
								for wi := uint32(0); wi < 4; wi++ {
									p := kb.M.NewID()
									kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, sv4, wi))
									for pair := uint32(0); pair < 2; pair++ {
										bitIdx := wi*2 + pair
										b := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, bitIdx))
										kb.If(kb.ULt(b, nValid), func() {
											bkt := scoreToBkt(kb.Extract(kb.TF32, p, pair))
											kb.If(kb.IEq(bkt, threshBkt), func() {
												c := kb.M.NewID()
												kb.M.Op(OpLoad, kb.TU32, c, vEqCnt)
												kb.M.Op(OpStore, vEqCnt, kb.IAdd(c, kb.C1))
												m := kb.M.NewID()
												kb.M.Op(OpLoad, kb.TU32, m, vEqMask)
												kb.M.Op(OpStore, vEqMask, kb.BitOr(m, kb.M.ConstantU32(kb.TU32, 1<<bitIdx)))
											})
										})
									}
								}
							})
						})
						eqCnt := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, eqCnt, vEqCnt)
						inWave := kb.SubgroupExclusiveAddU32(eqCnt)
						waveTot := kb.SubgroupUAdd(eqCnt)
						kb.If(kb.IEq(lane, kb.C0), func() {
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, subID), waveTot)
						})
						kb.WorkgroupBarrier()
						// Compute exact ascending wave prefix (0..7) + total chunk matches
						wavePref := kb.C0
						chunkTot := kb.C0
						for w := uint32(0); w < 8; w++ {
							cw := kb.M.ConstantU32(kb.TU32, w)
							wv := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, cw))
							wavePref = kb.IAdd(wavePref, kb.Select(kb.TU32, kb.ULt(cw, subID), wv, kb.C0))
							chunkTot = kb.IAdd(chunkTot, wv)
						}
						kb.If(kb.UGt(eqCnt, kb.C0), func() {
							eqMask := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, eqMask, vEqMask)
							kb.M.Op(OpStore, vEqRank, kb.IAdd(curEq, kb.IAdd(wavePref, inWave)))
							bStart := kb.Shl(g, kb.C3)
							for bitIdx := uint32(0); bitIdx < 8; bitIdx++ {
								kb.If(kb.INe(kb.BitAnd(eqMask, kb.M.ConstantU32(kb.TU32, 1<<bitIdx)), kb.C0), func() {
									rk := kb.M.NewID()
									kb.M.Op(OpLoad, kb.TU32, rk, vEqRank)
									kb.If(kb.ULt(rk, eqLimit), func() {
										kb.StoreSharedU32(smemChosen, ptrChosen, kb.IAdd(strictCount, rk), kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, bitIdx)))
									})
									kb.M.Op(OpStore, vEqRank, kb.IAdd(rk, kb.C1))
								})
							}
						})
						kb.WorkgroupBarrier()
						kb.If(kb.IEq(lid, kb.C0), func() {
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.IAdd(curEq, chunkTot))
						})
						kb.WorkgroupBarrier()
					})
				})
			})

			// Parallel Bitonic Sort of smemChosen[0..511] ascending
			for stage := uint32(1); stage <= 9; stage++ {
				kSize := uint32(1) << stage
				for sub := stage; sub >= 1; sub-- {
					jDist := uint32(1) << (sub - 1)
					cJ := kb.M.ConstantU32(kb.TU32, jDist)
					cK := kb.M.ConstantU32(kb.TU32, kSize)
					lo := kb.BitOr(kb.Shl(kb.Shr(lid, kb.M.ConstantU32(kb.TU32, sub-1)), kb.M.ConstantU32(kb.TU32, sub)), kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, jDist-1)))
					hi := kb.IAdd(lo, cJ)
					asc := kb.IEq(kb.BitAnd(lo, cK), kb.C0)
					vLo := kb.LoadSharedU32(smemChosen, ptrChosen, lo)
					vHi := kb.LoadSharedU32(smemChosen, ptrChosen, hi)
					swap := kb.Select(kb.TBool, asc, kb.UGt(vLo, vHi), kb.ULt(vLo, vHi))
					kb.StoreSharedU32(smemChosen, ptrChosen, lo, kb.Select(kb.TU32, swap, vHi, vLo))
					kb.StoreSharedU32(smemChosen, ptrChosen, hi, kb.Select(kb.TU32, swap, vLo, vHi))
					if sub <= 5 && !(sub == 1 && stage >= 5) {
						kb.SubgroupBarrier()
					} else {
						kb.WorkgroupBarrier()
					}
				}
			}

			// Expand 512 sorted blocks -> 2048 KV cell indices + trailing unpooled 0..3 tokens!
			chosenBase := kb.IMul(t, c512)
			kb.ForU32(lid, c512, c256, func(i uint32) {
				b := kb.LoadSharedU32(smemChosen, ptrChosen, i)
				markPageUsed(b)
				kb.If(hasChosenBlocks, func() {
					kb.StoreU32(chosenBlocksBuf, kb.IAdd(chosenBase, i), b)
				})
				baseP := kb.Shl(b, kb.C2)
				outBase := kb.IAdd(selBase, kb.Shl(i, kb.C2))
				for j := uint32(0); j < 4; j++ {
					cj := kb.M.ConstantU32(kb.TU32, j)
					kb.StoreU32(selBuf, kb.IAdd(outBase, cj), mapCell(kb.IAdd(baseP, cj)))
				}
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				pooledEnd := kb.Shl(nValid, kb.C2)
				rem := kb.ISub(nKV, pooledEnd)
				kb.If(kb.UGt(rem, kb.C0), func() {
					markPageUsed(nValid)
				})
				kb.ForU32(kb.C0, rem, kb.C1, func(r uint32) {
					kb.StoreU32(selBuf, kb.IAdd(selBase, kb.IAdd(c2048, r)), mapCell(kb.IAdd(pooledEnd, r)))
				})
				kb.StoreU32(widthsBuf, t, kb.IAdd(c2048, rem))
			})
		})
	})
	return kb.EndMain()
}
