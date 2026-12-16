package spirv

// QSADecodeIdxNormQPushConst is the push constant block for QSADecodeIdxNormQShader (64 bytes).
type QSADecodeIdxNormQPushConst struct {
	QAddr           uint64  // [T, 4, 128] f32 (in-place RMSNorm + NeoX Partial YaRN M-RoPE)
	NormWAddr       uint64  // [128] f32 (idxQNorm)
	RoPEInvFreqAddr uint64  // [32] f32 YaRN inv_freq
	LiveBasePosAddr uint64  // optional BDA to [1] u32 live basePos (overrides BasePos when != 0)
	Pos3DAddr       uint64  // optional BDA to [T*3] u32 3D M-RoPE (0 = 1D RoPE)
	BasePos         uint32  // fallback basePos when LiveBasePosAddr == 0
	T               uint32  // batch tokens (1..MaxBatchT)
	Eps             float32 // RMSNorm eps
	RoPEMScale      float32 // YaRN mscale (0 = 1.0)
	Pad0            uint32
	Pad1            uint32
}

// QSADecodeIdxNormQShader computes in-place RMSNorm + NeoX partial RoPE(64) (with YaRN & optional live basePos)
// on Decode IdxQ[T, 4, 128] f32.
// Zero-LDS, zero-barrier 4-wave-per-token design: Grid = (1, T, 1), local_size_x = 128.
func QSADecodeIdxNormQShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeF32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)

	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	h := kb.Shr(lid, kb.C5) // 0..3 (1 Wave32 per head)

	T := kb.LoadPC(6, kb.TU32)
	kb.If(kb.ULt(t, T), func() {
		qBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		invFreqBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		liveBPAddr := kb.LoadPC(3, kb.TU64)
		pos3DAddr := kb.LoadPC(4, kb.TU64)
		pcBasePos := kb.LoadPC(5, kb.TU32)
		eps := kb.LoadPC(7, kb.TF32)
		mscalePC := kb.LoadPC(8, kb.TF32)

		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		kb.M.Op(OpStore, vBasePos, pcBasePos)
		kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
			lbBuf := kb.U64ToBuf(kb.PtrBufU32, liveBPAddr)
			kb.M.Op(OpStore, vBasePos, kb.LoadU32(lbBuf, kb.C0))
		})
		basePos := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)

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
		freq := kb.LoadF32(invFreqBuf, lane)
		mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, t, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		r0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		r1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		kb.StoreF32(qBuf, kb.IAdd(qBase, d0), r0)
		kb.StoreF32(qBuf, kb.IAdd(qBase, d1), r1)
		kb.StoreF32(qBuf, kb.IAdd(qBase, d2), x2)
		kb.StoreF32(qBuf, kb.IAdd(qBase, d3), x3)
	})
	return kb.EndMain()
}

// QSADecodePoolTailPushConst is the push constant block for QSADecodePoolTailS8Shader (72 bytes).
type QSADecodePoolTailPushConst struct {
	TailKAddr       uint64  // [3, 128] f32 unpooled trailing raw K rows from prior steps (indexed by pos&3)
	CurKAddr        uint64  // [T, 128] f32 newly projected raw K rows for [basePos .. basePos+T-1]
	NormWAddr       uint64  // [128] f32 (idxKNorm)
	DstS8Addr       uint64  // [capBlocks, 36] u32 packed S8 + f32 scale at word 32
	RoPEInvFreqAddr uint64  // [32] f32 YaRN inv_freq
	LiveBasePosAddr uint64  // optional BDA to [1] u32 live basePos (overrides BasePos when != 0)
	BasePos         uint32  // fallback basePos when LiveBasePosAddr == 0
	T               uint32  // batch tokens (1..16)
	Eps             float32 // RMSNorm eps
	RoPEMScale      float32 // YaRN mscale (0 = 1.0)
	RingBlocks      uint32  // 0 = linear DstS8[b]; >0 = ring DstS8[b % RingBlocks]
	Pad0            uint32
}

// QSADecodePoolTailS8Shader mean-pools, RMSNorms, NeoX YaRN RoPEs, and symmetric-INT8 quantizes
// any newly completed 4-token blocks in [basePos/4 .. (basePos+T)/4 - 1] directly into DstS8Addr!
// Zero-LDS, zero-barrier 1-Wave32-per-block design: Grid = (4, 1, 1), local_size_x = 32.
func QSADecodePoolTailS8Shader() []uint32 {
	const localX = 32
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeF32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	var vSum [4]uint32
	for j := 0; j < 4; j++ {
		vSum[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vSum[j], StorageFunction)
	}

	wgX := kb.WGIdX()
	lane := kb.SubLane()

	liveBPAddr := kb.LoadPC(5, kb.TU64)
	pcBasePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vBasePos, pcBasePos)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		lbBuf := kb.U64ToBuf(kb.PtrBufU32, liveBPAddr)
		kb.M.Op(OpStore, vBasePos, kb.LoadU32(lbBuf, kb.C0))
	})
	basePos := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)

	oldBlocks := kb.Shr(basePos, kb.C2)
	newBlocks := kb.Shr(kb.IAdd(basePos, T), kb.C2)
	b := kb.IAdd(oldBlocks, wgX)

	kb.If(kb.ULt(b, newBlocks), func() {
		tailBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		curBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		dstAddr := kb.LoadPC(3, kb.TU64)
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, dstAddr)
		dstF32 := kb.U64ToBuf(kb.PtrBufF32, dstAddr)
		invFreqBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
		eps := kb.LoadPC(8, kb.TF32)
		mscalePC := kb.LoadPC(9, kb.TF32)
		ringBlocks := kb.LoadPC(10, kb.TU32)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c32 := kb.C32
		c36 := kb.M.ConstantU32(kb.TU32, 36)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c96 := kb.M.ConstantU32(kb.TU32, 96)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		cfQuarter := kb.M.ConstantF32(kb.TF32, 0.25)
		cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		d0 := lane
		d1 := kb.IAdd(lane, c32)
		d2 := kb.IAdd(lane, c64)
		d3 := kb.IAdd(lane, c96)
		ds := [4]uint32{d0, d1, d2, d3}
		for k := 0; k < 4; k++ {
			kb.M.Op(OpStore, vSum[k], kb.CF0)
		}

		blkStartPos := kb.Shl(b, kb.C2)
		for j := uint32(0); j < 4; j++ {
			p := kb.IAdd(blkStartPos, kb.M.ConstantU32(kb.TU32, j))
			kb.IfElse(kb.ULt(p, basePos), func() {
				rowOff := kb.IMul(kb.BitAnd(p, kb.C3), c128)
				for k := 0; k < 4; k++ {
					prev := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev, vSum[k])
					kb.M.Op(OpStore, vSum[k], kb.FAdd(prev, kb.LoadF32(tailBuf, kb.IAdd(rowOff, ds[k]))))
				}
			}, func() {
				rowOff := kb.IMul(kb.ISub(p, basePos), c128)
				for k := 0; k < 4; k++ {
					prev := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, prev, vSum[k])
					kb.M.Op(OpStore, vSum[k], kb.FAdd(prev, kb.LoadF32(curBuf, kb.IAdd(rowOff, ds[k]))))
				}
			})
		}

		var m [4]uint32
		for k := 0; k < 4; k++ {
			ld := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, ld, vSum[k])
			m[k] = kb.FMul(ld, cfQuarter)
		}
		sq := kb.FMA(m[0], m[0], kb.FMA(m[1], m[1], kb.FMA(m[2], m[2], kb.FMul(m[3], m[3]))))
		totSq := kb.SubgroupFAdd(sq)
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), eps)))

		x0 := kb.FMul(kb.FMul(m[0], invRMS), kb.LoadF32(normWBuf, d0))
		x1 := kb.FMul(kb.FMul(m[1], invRMS), kb.LoadF32(normWBuf, d1))
		x2 := kb.FMul(kb.FMul(m[2], invRMS), kb.LoadF32(normWBuf, d2))
		x3 := kb.FMul(kb.FMul(m[3], invRMS), kb.LoadF32(normWBuf, d3))

		freq := kb.LoadF32(invFreqBuf, lane)
		mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		theta := kb.FMul(kb.U32ToF32(blkStartPos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		r0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		r1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))

		// Symmetric INT8 quantize + pack 4 contiguous elements via SubgroupShuffleXorU32 (0 LDS, 0 barrier!)
		maxLocal := kb.FMax(kb.FMax(kb.FAbs(r0), kb.FAbs(r1)), kb.FMax(kb.FAbs(x2), kb.FAbs(x3)))
		maxAbs := kb.SubgroupFMax(maxLocal)
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)

		useRing := kb.UGt(ringBlocks, kb.C0)
		ringSafe := kb.Select(kb.TU32, useRing, ringBlocks, kb.C1)
		dstBlk := kb.Select(kb.TU32, useRing, kb.UMod(b, ringSafe), b)
		dstBase := kb.IMul(dstBlk, c36)

		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(dstF32, kb.IAdd(dstBase, c32), sc)
		})
		packLane4 := func(vf uint32) uint32 {
			qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
			s := kb.M.NewID()
			kb.M.Op(OpConvertFToS, kb.TS32, s, qf)
			b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
			return kb.BitOr(
				kb.BitOr(b0, kb.Shl(kb.SubgroupShuffleXorU32(b0, kb.C1), kb.C8)),
				kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(b0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(b0, kb.C3), c24)),
			)
		}
		p0 := packLane4(r0)
		p1 := packLane4(r1)
		p2 := packLane4(x2)
		p3 := packLane4(x3)
		kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
			qLane := kb.Shr(lane, kb.C2) // 0..7
			kb.StoreU32(dstU32, kb.IAdd(dstBase, qLane), p0)
			kb.StoreU32(dstU32, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C8)), p1)
			kb.StoreU32(dstU32, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C16)), p2)
			kb.StoreU32(dstU32, kb.IAdd(dstBase, kb.IAdd(qLane, c24)), p3)
		})
	})
	return kb.EndMain()
}

// QSADecodeScorerS8PushConst is the push constant block for QSADecodeScorerS8Shader (64 bytes).
type QSADecodeScorerS8PushConst struct {
	IdxQAddr        uint64 // [T, 4, 128] f32 (normed + YaRN RoPE'd)
	PoolS8Addr      uint64 // [NBlocks, 36] u32 packed S8 + f32 scale at word 32
	ScoresAddr      uint64 // [T, nGroups] Vec4U32 (packed 8 FP16 scores per group, QSATopKSelectV2 format!)
	GroupMaxAddr    uint64 // [T, nGroups] f32 (max of 8 blocks per group)
	LiveBasePosAddr uint64 // optional BDA to [1] u32 live basePos (when != 0, NBlocks = (liveBasePos+T)/4)
	BasePos         uint32 // fallback basePos when LiveBasePosAddr == 0
	T               uint32 // total batch tokens (1..MaxBatchT)
	NBlocks         uint32 // fallback nBlocks when LiveBasePosAddr == 0
	GridStride      uint32 // number of X workgroups (0 defaults to 512)
	RingBlocks      uint32 // 0 = linear PoolS8[b]; >0 = ring PoolS8[b % RingBlocks]
	Pad0            uint32
}

// QSADecodeScorerS8Shader computes Decode Block Indexer scores for T=1..16 across up to 1M tokens (262,144 blocks):
//   - Fixed grid-stride Grid = (512, ceil(T/8), 1), local_size_x = 256 (8 Wave32s/WG, 8 blocks = 1 group per iter!)
//   - Loads up to 8 tokens of Q[bt, 4, 128] ONCE into zero-bank-conflict LDS smemQ[bt][h][4][32] (16 KB <= 32 KB)
//   - Streams PoolS8 [NBlocks, 36 u32] ONCE via 100%-coalesced 128B loads (1 Wave32 = 1 block, 4 S8/lane -> 4 VGPRs)
//   - Reuses the 4 K VGPRs across all bt tokens (1..8) -> T=1..8 all run at near-pure GDDR6 K-streaming speed!
//   - Emits packed FP16 Scores (StoreVec4U32) + F32 GroupMax directly for QSATopKSelectV2Shader!
func QSADecodeScorerS8Shader() []uint32 {
	const localX = 256 // 8 Wave32s
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	// LDS: smemQ[8*4*4*32] (16,384 B, 0 bank conflict) + smemSc[8*8] (256 B) = 16,640 B <= 32 KB!
	smemQ, ptrSQ := kb.DeclareWorkgroupF32(8 * 4 * 4 * 32)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(8 * 8)

	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vNBlocks := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNBlocks, StorageFunction)

	wgX := kb.WGIdX()
	wgY := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	waveID := kb.Shr(lid, kb.C5) // 0..7

	qV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	poolAddr := kb.LoadPC(1, kb.TU64)
	poolU32 := kb.U64ToBuf(kb.PtrBufU32, poolAddr)
	poolF32 := kb.U64ToBuf(kb.PtrBufF32, poolAddr)
	scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	liveBPAddr := kb.LoadPC(4, kb.TU64)
	T := kb.LoadPC(6, kb.TU32)
	pcNBlocks := kb.LoadPC(7, kb.TU32)
	pcStride := kb.LoadPC(8, kb.TU32)
	ringBlocks := kb.LoadPC(9, kb.TU32)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		lbBuf := kb.U64ToBuf(kb.PtrBufU32, liveBPAddr)
		lb := kb.LoadU32(lbBuf, kb.C0)
		kb.M.Op(OpStore, vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	nBlocks := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, nBlocks, vNBlocks)
	nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)

	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	c32 := kb.C32
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)

	tOff := kb.Shl(wgY, kb.C3) // wgY * 8
	remT := kb.Select(kb.TU32, kb.ULt(tOff, T), kb.ISub(T, tOff), kb.C0)
	bt := kb.Select(kb.TU32, kb.UGt(remT, kb.C8), kb.C8, remT)
	stride := kb.Select(kb.TU32, kb.UGt(pcStride, kb.C0), pcStride, c512)

	// Uniform early exit for inactive WGs (e.g., short 4K context with 128 groups < 512 WGs)
	kb.If(kb.LogAnd(kb.UGt(bt, kb.C0), kb.ULt(wgX, nGroups)), func() {
		// 1. Collaboratively load Q[tOff..tOff+bt-1, 4, 128] ONCE into zero-bank-conflict LDS smemQ[ti][h][j][lane]!
		// Total vec4s = bt * 4 * 32 = bt * 128 (at most 1024 vec4s -> 4 iterations across 256 threads!).
		totV4 := kb.Shl(bt, kb.C7) // bt * 128
		qBaseV4 := kb.Shl(tOff, kb.C7)
		kb.ForU32(lid, totV4, c256, func(idx uint32) {
			qv := kb.LoadVec4F32(qV4Buf, kb.IAdd(qBaseV4, idx))
			th := kb.Shr(idx, kb.C5)   // ti*4 + h (0..31)
			ql := kb.BitAnd(idx, c31)  // lane (0..31)
			base := kb.Shl(th, kb.C7)    // (ti*4 + h) * 128
			kb.StoreSharedF32(smemQ, ptrSQ, kb.IAdd(base, ql), kb.Extract(kb.TF32, qv, 0))
			kb.StoreSharedF32(smemQ, ptrSQ, kb.IAdd(base, kb.IAdd(c32, ql)), kb.Extract(kb.TF32, qv, 1))
			kb.StoreSharedF32(smemQ, ptrSQ, kb.IAdd(base, kb.IAdd(c64, ql)), kb.Extract(kb.TF32, qv, 2))
			kb.StoreSharedF32(smemQ, ptrSQ, kb.IAdd(base, kb.IAdd(c96, ql)), kb.Extract(kb.TF32, qv, 3))
		})
		kb.WorkgroupBarrier()

		useRing := kb.UGt(ringBlocks, kb.C0)
		ringSafe := kb.Select(kb.TU32, useRing, ringBlocks, kb.C1)

		// 2. Grid-stride loop over 8-block groups!
		kb.ForU32DontUnroll(wgX, nGroups, stride, func(g uint32) {
			b := kb.IAdd(kb.Shl(g, kb.C3), waveID)
			validB := kb.ULt(b, nBlocks)
			kb.IfElse(validB, func() {
				effB := kb.Select(kb.TU32, useRing, kb.UMod(b, ringSafe), b)
				kBase := kb.IMul(effB, c36)
				kWord := kb.LoadU32(poolU32, kb.IAdd(kBase, lane))
				kScLane := kb.LoadF32(poolF32, kb.IAdd(kBase, c32))

				k0 := kb.S32ToF32(kb.BitFieldSExtract(kWord, kb.C0, kb.C8))
				k1 := kb.S32ToF32(kb.BitFieldSExtract(kWord, kb.C8, kb.C8))
				k2 := kb.S32ToF32(kb.BitFieldSExtract(kWord, kb.C16, kb.C8))
				k3 := kb.S32ToF32(kb.BitFieldSExtract(kWord, c24, kb.C8))

				// Reuse the 4 K VGPRs across all bt tokens (1..8)!
				kb.ForU32(kb.C0, bt, kb.C1, func(ti uint32) {
					tBase := kb.Shl(ti, c9) // ti * 512 (4 heads * 128)
					accScore := kb.CF0
					for h := uint32(0); h < 4; h++ {
						hBase := kb.IAdd(tBase, kb.M.ConstantU32(kb.TU32, h*128))
						q0 := kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hBase, lane))
						q1 := kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hBase, kb.IAdd(c32, lane)))
						q2 := kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hBase, kb.IAdd(c64, lane)))
						q3 := kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hBase, kb.IAdd(c96, lane)))
						dp := kb.FMA(q0, k0, kb.FMA(q1, k1, kb.FMA(q2, k2, kb.FMul(q3, k3))))
						hDot := kb.SubgroupFAdd(dp)
						accScore = kb.FAdd(accScore, kb.FMax(hDot, kb.CF0))
					}
					sc := kb.FMul(accScore, kScLane)
					kb.If(kb.IEq(lane, kb.C0), func() {
						kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(kb.Shl(ti, kb.C3), waveID), sc)
					})
				})
			}, func() {
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.ForU32(kb.C0, bt, kb.C1, func(ti uint32) {
						kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(kb.Shl(ti, kb.C3), waveID), kb.CF0)
					})
				})
			})
			kb.WorkgroupBarrier()

			// 3. Emit GroupMax (F32) and packed 8xFP16 Scores (Vec4U32) for each token in this 8-token tile!
			kb.If(kb.ULt(lid, bt), func() {
				sBase := kb.Shl(lid, kb.C3)
				s0 := kb.LoadSharedF32(smemSc, ptrSSc, sBase)
				s1 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(sBase, kb.C1))
				s2 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(sBase, kb.C2))
				s3 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(sBase, kb.C3))
				s4 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(sBase, kb.C4))
				s5 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(sBase, kb.C5))
				s6 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(sBase, kb.C6))
				s7 := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(sBase, kb.C7))
				m01 := kb.FMax(s0, s1)
				m23 := kb.FMax(s2, s3)
				m45 := kb.FMax(s4, s5)
				m67 := kb.FMax(s6, s7)
				gm := kb.FMax(kb.FMax(m01, m23), kb.FMax(m45, m67))

				outIdx := kb.IAdd(kb.IMul(kb.IAdd(tOff, lid), nGroups), g)
				kb.StoreF32(gmBuf, outIdx, gm)
				p0 := kb.PackHalf2x16(s0, s1)
				p1 := kb.PackHalf2x16(s2, s3)
				p2 := kb.PackHalf2x16(s4, s5)
				p3 := kb.PackHalf2x16(s6, s7)
				pv4 := kb.M.NewID()
				kb.M.Op(OpCompositeConstruct, kb.TVec4U32, pv4, p0, p1, p2, p3)
				kb.StoreVec4U32(scV4Buf, outIdx, pv4)
			})
			kb.WorkgroupBarrier()
		})
	})
	return kb.EndMain()
}
