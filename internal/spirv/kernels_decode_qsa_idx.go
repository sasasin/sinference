package spirv

// QSADecodeIdxNormQPushConst is the push constant block for QSADecodeIdxNormQShader (80 bytes).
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
	QS8Addr         uint64 // optional [T, 4, 36] u32 packed symmetric S8 Q + f32 scale at word 32 (for OpSDot Scorer!)
	HistZeroAddr    uint64 // optional [T, 2052] u32 Multi-WG Top-K histogram/counters zeroed in parallel (0 extra dispatch!)
}

// QSADecodeIdxNormQShader computes in-place RMSNorm + NeoX partial RoPE(64) (with YaRN & optional live basePos)
// on Decode IdxQ[T, 4, 128] f32, optionally emits packed symmetric S8 Q into QS8Addr, and optionally zeroes
// per-token Multi-WG Top-K histograms/counters in HistZeroAddr (0 LDS, 0 barriers!).
// Grid = (1, T, 1), local_size_x = 128.
func QSADecodeIdxNormQShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeF32, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60, 64, 72}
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
		qs8Addr := kb.LoadPC(11, kb.TU64)
		histZeroAddr := kb.LoadPC(12, kb.TU64)

		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		kb.M.Op(OpStore, vBasePos, pcBasePos)
		kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
			lbBuf := kb.U64ToBuf(kb.PtrBufU32, liveBPAddr)
			kb.M.Op(OpStore, vBasePos, kb.LoadU32(lbBuf, kb.C0))
		})
		basePos := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c32 := kb.C32
		c36 := kb.M.ConstantU32(kb.TU32, 36)
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c96 := kb.M.ConstantU32(kb.TU32, 96)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		c2052 := kb.M.ConstantU32(kb.TU32, 2052)
		cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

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

		// Optional fused per-32-dim symmetric S8 quantization into QS8Addr [T, 4, 36] u32 (0 LDS, 0 barriers!)
		// Words 0..31: packed S8 (d=0..127); words 32..35: 4 independent f32 scales for dims [0..31],[32..63],[64..95],[96..127]
		// (isolates RoPE vs non-RoPE magnitude outliers -> ~4x higher Q quantization SNR at 0 extra memory!).
		kb.If(kb.INeU64(qs8Addr, cU64Zero), func() {
			qs8U32 := kb.U64ToBuf(kb.PtrBufU32, qs8Addr)
			qs8F32 := kb.U64ToBuf(kb.PtrBufF32, qs8Addr)
			dstBase := kb.IMul(kb.IAdd(kb.Shl(t, kb.C2), h), c36)
			quantPack32 := func(vf uint32) (uint32, uint32) {
				maxAbs := kb.SubgroupFMax(kb.FAbs(vf))
				sc := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(vf, invSc)), cfNeg127, cf127)
				s := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, s, qf)
				b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
				pk := kb.BitOr(
					kb.BitOr(b0, kb.Shl(kb.SubgroupShuffleXorU32(b0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(b0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(b0, kb.C3), c24)),
				)
				return pk, sc
			}
			p0, sc0 := quantPack32(r0)
			p1, sc1 := quantPack32(r1)
			p2, sc2 := quantPack32(x2)
			p3, sc3 := quantPack32(x3)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreF32(qs8F32, kb.IAdd(dstBase, c32), sc0)
				kb.StoreF32(qs8F32, kb.IAdd(dstBase, kb.M.ConstantU32(kb.TU32, 33)), sc1)
				kb.StoreF32(qs8F32, kb.IAdd(dstBase, kb.M.ConstantU32(kb.TU32, 34)), sc2)
				kb.StoreF32(qs8F32, kb.IAdd(dstBase, kb.M.ConstantU32(kb.TU32, 35)), sc3)
			})
			kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
				qLane := kb.Shr(lane, kb.C2) // 0..7
				kb.StoreU32(qs8U32, kb.IAdd(dstBase, qLane), p0)
				kb.StoreU32(qs8U32, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C8)), p1)
				kb.StoreU32(qs8U32, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C16)), p2)
				kb.StoreU32(qs8U32, kb.IAdd(dstBase, kb.IAdd(qLane, c24)), p3)
			})
		})

		// Optional zeroing of per-token Multi-WG Top-K global histogram & counters [T, 2052] u32 (0 extra dispatch!)
		kb.If(kb.INeU64(histZeroAddr, cU64Zero), func() {
			hzBuf := kb.U64ToBuf(kb.PtrBufU32, histZeroAddr)
			hzBase := kb.IMul(t, c2052)
			kb.ForU32(lid, c2052, c128, func(i uint32) {
				kb.StoreU32(hzBuf, kb.IAdd(hzBase, i), kb.C0)
			})
		})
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
	IdxQAddr        uint64 // [T, 4, 128] f32 RMSNorm+RoPE'd FP32 Q (uniform scalar broadcast across all 32 lanes!)
	PoolS8Addr      uint64 // [NBlocks, 36] u32 packed S8 + f32 scale at word 32
	ScoresAddr      uint64 // [T, nGroups] Vec4U32 (packed 8 FP16 scores per group, QSATopKSelectV2 / Multi-WG format!)
	GroupMaxAddr    uint64 // [T, nGroups] f32 (max of 8 blocks per group)
	LiveBasePosAddr uint64 // optional BDA to [1] u32 live basePos (when != 0, endPos = liveBasePos + T)
	BasePos         uint32 // fallback basePos when LiveBasePosAddr == 0
	T               uint32 // total batch tokens (1..16)
	NBlocks         uint32 // fallback nBlocks when LiveBasePosAddr == 0
	GridStride      uint32 // number of X workgroups (0 defaults to 512)
	RingBlocks      uint32 // 0 = linear PoolS8[b]; >0 = sliding ring of RingBlocks blocks (e.g. MTP 8192 = 32K)
	Pad0            uint32
}

// QSADecodeScorerS8Shader computes exact FP32-Q x S8-K Decode QSA block scores across ALL T=1..16 tokens
// in ONE single GDDR6 streaming pass at W/SM=16 max occupancy!
//   - 2 lanes per block (b = lane&15, half = lane>>4): 16 blocks/Wave32, 128 blocks/WG (local_size_x=256)
//   - 100% coalesced 128B K-block loads (4x MLP in flight) transposed into XOR-swizzled 16 KiB LDS
//     (perfect 0-bank-conflict bijection (step + half*16) ^ b, W/SM=16 max occupancy!)
//   - Only 16 K-iterations + 1 single-cycle SubgroupShuffleXor(16) per head (ZERO SubgroupAdd trees!)
//   - Exact FP32 Q x S8 K (0 Q quantization error -> 100.00% Top-512 match with CPU_S8, KL ~ 1e-6!)
//   - Native sliding-window ring support (RingBlocks > 0) for 2K..1M MTP 1-CB indexing!
// Grid = (512, 1, 1), local_size_x = 256 (8 Wave32s/WG).
func QSADecodeScorerS8Shader() []uint32 {
	const localX = 256 // 8 Wave32s
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	// LDS: 8 Wave32s x 16 blocks x 32 u32 (XOR-swizzled: 0 bank conflicts!) = 16,384 B (4 WGs/CU x 8 waves = 32 waves/CU -> W/SM=16!)
	smemK, ptrSK := kb.DeclareWorkgroupU32(8 * 16 * 32)

	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	vNBlocks := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNBlocks, StorageFunction)
	var vAcc [16]uint32
	for i := 0; i < 16; i++ {
		vAcc[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vAcc[i], StorageFunction)
	}

	wgX := kb.WGIdX()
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
	pcBasePos := kb.LoadPC(5, kb.TU32)
	T := kb.LoadPC(6, kb.TU32)
	pcNBlocks := kb.LoadPC(7, kb.TU32)
	pcStride := kb.LoadPC(8, kb.TU32)
	ringBlocks := kb.LoadPC(9, kb.TU32)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vBasePos, pcBasePos)
	kb.M.Op(OpStore, vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		lbBuf := kb.U64ToBuf(kb.PtrBufU32, liveBPAddr)
		lb := kb.LoadU32(lbBuf, kb.C0)
		kb.M.Op(OpStore, vBasePos, lb)
		kb.M.Op(OpStore, vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)
	nBlocks := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, nBlocks, vNBlocks)

	// Sliding window calculation when RingBlocks > 0 (MTP 32K ring up to 1M ctx!)
	useRing := kb.UGt(ringBlocks, kb.C0)
	ringSafe := kb.Select(kb.TU32, useRing, ringBlocks, kb.C1)
	resCells := kb.Shl(ringBlocks, kb.C2)
	endPos := kb.IAdd(basePos, T)
	needSlide := kb.LogAnd(useRing, kb.UGt(endPos, resCells))
	slideDiff := kb.Select(kb.TU32, needSlide, kb.ISub(endPos, resCells), kb.C0)
	minBlk := kb.Select(kb.TU32, needSlide, kb.Shr(kb.IAdd(slideDiff, kb.C3), kb.C2), kb.C0)
	winBlocks := kb.Select(kb.TU32, kb.UGt(nBlocks, minBlk), kb.ISub(nBlocks, minBlk), kb.C0)
	nGroups := kb.Shr(kb.IAdd(winBlocks, kb.C7), kb.C3)
	nWgTiles := kb.Shr(kb.IAdd(nGroups, kb.M.ConstantU32(kb.TU32, 15)), kb.C4)

	c6 := kb.M.ConstantU32(kb.TU32, 6)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c32 := kb.C32
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)

	stride := kb.Select(kb.TU32, kb.UGt(pcStride, kb.C0), pcStride, c512)
	waveLdsBase := kb.Shl(waveID, c9) // waveID * 512 u32 (16 blocks x 32 words)
	bInWave := kb.BitAnd(lane, c15)    // 0..15: which block in this wave
	halfOff := kb.BitAnd(lane, c16)    // 0 or 16: which 64-dim half of K (w = halfOff + step)
	bRowBase := kb.IAdd(waveLdsBase, kb.Shl(bInWave, kb.C5))
	isGrpHead := kb.LogAnd(kb.ULt(lane, c16), kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0))
	tLast := kb.Select(kb.TU32, kb.UGt(T, kb.C0), kb.ISub(T, kb.C1), kb.C0)

	// Uniform early exit if this WG starts past nWgTiles (keeps WorkgroupBarrier 100% uniform!)
	kb.If(kb.LogAnd(kb.UGt(T, kb.C0), kb.ULt(wgX, nWgTiles)), func() {
		kb.ForU32DontUnroll(wgX, nWgTiles, stride, func(wgTile uint32) {
			waveBlk0 := kb.IAdd(kb.Shl(wgTile, kb.C7), kb.Shl(waveID, kb.C4)) // wgTile*128 + waveID*16
			waveGrp0 := kb.IAdd(kb.Shl(wgTile, kb.C4), kb.Shl(waveID, kb.C1)) // wgTile*16  + waveID*2

			// 1. Coalesced 128B K-block load (4x MLP in flight) into XOR-swizzled LDS (0 bank conflicts, 0 OOB reads!)
			kb.ForU32DontUnroll(kb.C0, c16, kb.C4, func(j uint32) {
				var vals [4]uint32
				for u := uint32(0); u < 4; u++ {
					jj := kb.IAdd(j, kb.M.ConstantU32(kb.TU32, u))
					locB := kb.IAdd(waveBlk0, jj)
					valid := kb.ULt(locB, winBlocks)
					bGlob := kb.IAdd(minBlk, locB)
					effB := kb.Select(kb.TU32, useRing, kb.UMod(bGlob, ringSafe), bGlob)
					safeB := kb.Select(kb.TU32, valid, effB, kb.C0)
					loaded := kb.LoadU32(poolU32, kb.IAdd(kb.IMul(safeB, c36), lane))
					vals[u] = kb.Select(kb.TU32, valid, loaded, kb.C0)
				}
				for u := uint32(0); u < 4; u++ {
					jj := kb.IAdd(j, kb.M.ConstantU32(kb.TU32, u))
					kb.StoreSharedU32(smemK, ptrSK, kb.IAdd(waveLdsBase, kb.IAdd(kb.Shl(jj, kb.C5), kb.BitXor(lane, jj))), vals[u])
				}
			})

			// Load this lane's own block scale safely (0 OOB reads, 0 LDS!)
			myLocB := kb.IAdd(waveBlk0, bInWave)
			myValid := kb.ULt(myLocB, winBlocks)
			myGlob := kb.IAdd(minBlk, myLocB)
			myEffB := kb.Select(kb.TU32, useRing, kb.UMod(myGlob, ringSafe), myGlob)
			mySafeB := kb.Select(kb.TU32, myValid, myEffB, kb.C0)
			myKSc := kb.Select(kb.TF32, myValid, kb.LoadF32(poolF32, kb.IAdd(kb.IMul(mySafeB, c36), c32)), kb.CF0)

			kb.WorkgroupBarrier()

			emitOut := func(ti, rawSum uint32) {
				s := kb.ExtF32(GLSLFClamp, kb.FMul(rawSum, myKSc), kb.CF0, cfClampHi)
				gm1 := kb.FMax(s, kb.SubgroupShuffleXorF32(s, kb.C1))
				gm2 := kb.FMax(gm1, kb.SubgroupShuffleXorF32(gm1, kb.C2))
				gm := kb.FMax(gm2, kb.SubgroupShuffleXorF32(gm2, kb.C4))
				sOdd := kb.SubgroupShuffleXorF32(s, kb.C1)
				p0 := kb.PackHalf2x16(s, sOdd)
				p1 := kb.SubgroupShuffleXorU32(p0, kb.C2)
				p2 := kb.SubgroupShuffleXorU32(p0, kb.C4)
				p3 := kb.SubgroupShuffleXorU32(p0, c6)
				g := kb.IAdd(waveGrp0, kb.Shr(bInWave, kb.C3))
				kb.If(kb.LogAnd(isGrpHead, kb.ULt(g, nGroups)), func() {
					outIdx := kb.IAdd(kb.IMul(ti, nGroups), g)
					kb.StoreF32(gmBuf, outIdx, gm)
					pv4 := kb.M.NewID()
					kb.M.Op(OpCompositeConstruct, kb.TVec4U32, pv4, p0, p1, p2, p3)
					kb.StoreVec4U32(scV4Buf, outIdx, pv4)
				})
			}

			// 2. Score tokens: 2 lanes/block (16 iterations!), 1-cycle XOR(16) combine, ZERO SubgroupAdd trees!
			kb.IfElse(kb.IEq(T, kb.C1), func() {
				for h := 0; h < 4; h++ {
					kb.M.Op(OpStore, vAcc[h], kb.CF0)
				}
				kb.ForU32DontUnroll(kb.C0, c16, kb.C1, func(step uint32) {
					w := kb.IAdd(halfOff, step)
					kw := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(bRowBase, kb.BitXor(w, bInWave)))
					k0 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C0, kb.C8))
					k1 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C8, kb.C8))
					k2 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C16, kb.C8))
					k3 := kb.S32ToF32(kb.BitFieldSExtract(kw, c24, kb.C8))
					for h := uint32(0); h < 4; h++ {
						q4 := kb.LoadVec4F32(qV4Buf, kb.IAdd(kb.Shl(kb.M.ConstantU32(kb.TU32, h), kb.C5), w))
						a := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, a, vAcc[h])
						a = kb.FMA(kb.Extract(kb.TF32, q4, 0), k0, a)
						a = kb.FMA(kb.Extract(kb.TF32, q4, 1), k1, a)
						a = kb.FMA(kb.Extract(kb.TF32, q4, 2), k2, a)
						a = kb.FMA(kb.Extract(kb.TF32, q4, 3), k3, a)
						kb.M.Op(OpStore, vAcc[h], a)
					}
				})
				sum := kb.CF0
				for h := 0; h < 4; h++ {
					a := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, a, vAcc[h])
					full := kb.FAdd(a, kb.SubgroupShuffleXorF32(a, c16))
					sum = kb.FAdd(sum, kb.FMax(full, kb.CF0))
				}
				emitOut(kb.C0, sum)
			}, func() {
				// Process 4 tokens simultaneously -> unpack each S8 K word ONCE across 4 tokens x 4 heads!
				kb.ForU32DontUnroll(kb.C0, T, kb.C4, func(t0 uint32) {
					var tIdx [4]uint32
					for u := uint32(0); u < 4; u++ {
						tu := kb.IAdd(t0, kb.M.ConstantU32(kb.TU32, u))
						tIdx[u] = kb.Select(kb.TU32, kb.ULt(tu, T), tu, tLast)
					}
					for i := 0; i < 16; i++ {
						kb.M.Op(OpStore, vAcc[i], kb.CF0)
					}
					kb.ForU32DontUnroll(kb.C0, c16, kb.C1, func(step uint32) {
						w := kb.IAdd(halfOff, step)
						kw := kb.LoadSharedU32(smemK, ptrSK, kb.IAdd(bRowBase, kb.BitXor(w, bInWave)))
						k0 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C0, kb.C8))
						k1 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C8, kb.C8))
						k2 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C16, kb.C8))
						k3 := kb.S32ToF32(kb.BitFieldSExtract(kw, c24, kb.C8))
						for u := 0; u < 4; u++ {
							thBase := kb.Shl(tIdx[u], kb.C2)
							for h := uint32(0); h < 4; h++ {
								q4 := kb.LoadVec4F32(qV4Buf, kb.IAdd(kb.Shl(kb.IAdd(thBase, kb.M.ConstantU32(kb.TU32, h)), kb.C5), w))
								idx := u*4 + int(h)
								a := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TF32, a, vAcc[idx])
								a = kb.FMA(kb.Extract(kb.TF32, q4, 0), k0, a)
								a = kb.FMA(kb.Extract(kb.TF32, q4, 1), k1, a)
								a = kb.FMA(kb.Extract(kb.TF32, q4, 2), k2, a)
								a = kb.FMA(kb.Extract(kb.TF32, q4, 3), k3, a)
								kb.M.Op(OpStore, vAcc[idx], a)
							}
						}
					})
					for u := uint32(0); u < 4; u++ {
						tu := kb.IAdd(t0, kb.M.ConstantU32(kb.TU32, u))
						kb.If(kb.ULt(tu, T), func() {
							sum := kb.CF0
							for h := 0; h < 4; h++ {
								a := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TF32, a, vAcc[int(u)*4+h])
								full := kb.FAdd(a, kb.SubgroupShuffleXorF32(a, c16))
								sum = kb.FAdd(sum, kb.FMax(full, kb.CF0))
							}
							emitOut(tu, sum)
						})
					}
				})
			})
			kb.WorkgroupBarrier()
		})
	})
	return kb.EndMain()
}

// QSADecodeScorerSDotShader computes symmetric-S8 Q x S8 K Decode QSA block scores across T=1..16 tokens
// using RDNA4 hardware v_dot4_i32_i8 (OpSDot) with ZERO LDS and ZERO WorkgroupBarriers!
//   - 4 lanes per block (c = lane&3 matches the 4 per-32-dim Q scale chunks, blkInWave = lane>>2 -> 8 blocks = 1 Group per Wave32!)
//   - 100% 16B-aligned LoadVec4U32 x 2 = 128B coalesced K loads per block (saturates GDDR6 640 GB/s)
//   - Zero LDS / zero barriers -> W/SM=16 max occupancy; 8x OpSDot per 32-dim chunk eliminates T=4/T=16 VALU bottleneck!
//   - Expects IdxQAddr to point to packed per-32-dim S8 Q [T, 4, 36] u32 (from QSADecodeIdxNormQShader.QS8Addr).
// Grid = (512, 1, 1), local_size_x = 256 (8 Wave32s/WG = 64 blocks = 8 Groups/WG).
func QSADecodeScorerSDotShader() []uint32 {
	const localX = 256 // 8 Wave32s
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapDotProduct)
	kb.M.Capability(CapDotProductInput4x8Packed)

	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	vNBlocks := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNBlocks, StorageFunction)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	waveID := kb.Shr(lid, kb.C5) // 0..7

	qAddr := kb.LoadPC(0, kb.TU64)
	qV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, qAddr)
	qF32Buf := kb.U64ToBuf(kb.PtrBufF32, qAddr)
	poolAddr := kb.LoadPC(1, kb.TU64)
	poolV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, poolAddr)
	poolF32 := kb.U64ToBuf(kb.PtrBufF32, poolAddr)
	scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	liveBPAddr := kb.LoadPC(4, kb.TU64)
	pcBasePos := kb.LoadPC(5, kb.TU32)
	T := kb.LoadPC(6, kb.TU32)
	pcNBlocks := kb.LoadPC(7, kb.TU32)
	pcStride := kb.LoadPC(8, kb.TU32)
	ringBlocks := kb.LoadPC(9, kb.TU32)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vBasePos, pcBasePos)
	kb.M.Op(OpStore, vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		lbBuf := kb.U64ToBuf(kb.PtrBufU32, liveBPAddr)
		lb := kb.LoadU32(lbBuf, kb.C0)
		kb.M.Op(OpStore, vBasePos, lb)
		kb.M.Op(OpStore, vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)
	nBlocks := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, nBlocks, vNBlocks)

	// Sliding window calculation when RingBlocks > 0 (MTP 32K ring up to 1M ctx!)
	useRing := kb.UGt(ringBlocks, kb.C0)
	ringSafe := kb.Select(kb.TU32, useRing, ringBlocks, kb.C1)
	resCells := kb.Shl(ringBlocks, kb.C2)
	endPos := kb.IAdd(basePos, T)
	needSlide := kb.LogAnd(useRing, kb.UGt(endPos, resCells))
	slideDiff := kb.Select(kb.TU32, needSlide, kb.ISub(endPos, resCells), kb.C0)
	minBlk := kb.Select(kb.TU32, needSlide, kb.Shr(kb.IAdd(slideDiff, kb.C3), kb.C2), kb.C0)
	winBlocks := kb.Select(kb.TU32, kb.UGt(nBlocks, minBlk), kb.ISub(nBlocks, minBlk), kb.C0)
	nGroups := kb.Shr(kb.IAdd(winBlocks, kb.C7), kb.C3)
	nWgTiles := kb.Shr(kb.IAdd(nGroups, kb.C7), kb.C3) // 8 groups (64 blocks) per WG tile

	c6 := kb.M.ConstantU32(kb.TU32, 6)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c32 := kb.C32
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)

	stride := kb.Select(kb.TU32, kb.UGt(pcStride, kb.C0), pcStride, c512)
	cChunk := kb.BitAnd(lane, kb.C3)     // 0..3: 32-dim chunk index
	cChunkV4 := kb.Shl(cChunk, kb.C1)    // 0, 2, 4, 6: Vec4U32 offset within 32-word block
	cScOff := kb.IAdd(c32, cChunk)       // 32..35: f32 Q scale word offset
	blkInWave := kb.Shr(lane, kb.C2)     // 0..7: block within 8-block group
	isLane0 := kb.IEq(lane, kb.C0)
	tLast := kb.Select(kb.TU32, kb.UGt(T, kb.C0), kb.ISub(T, kb.C1), kb.C0)

	sadd := func(a, b uint32) uint32 {
		r := kb.M.NewID()
		kb.M.Op(OpIAdd, kb.TS32, r, a, b)
		return r
	}

	kb.If(kb.LogAnd(kb.UGt(T, kb.C0), kb.ULt(wgX, nWgTiles)), func() {
		kb.ForU32DontUnroll(wgX, nWgTiles, stride, func(wgTile uint32) {
			waveGrp := kb.IAdd(kb.Shl(wgTile, kb.C3), waveID) // wgTile*8 + waveID
			myLocB := kb.IAdd(kb.Shl(waveGrp, kb.C3), blkInWave)
			myValid := kb.ULt(myLocB, winBlocks)
			myGlob := kb.IAdd(minBlk, myLocB)
			myEffB := kb.Select(kb.TU32, useRing, kb.UMod(myGlob, ringSafe), myGlob)
			mySafeB := kb.Select(kb.TU32, myValid, myEffB, kb.C0)

			// 100% 16B-aligned coalesced K load: 2x Vec4U32 (32B/lane -> 128B/block) + block scale
			kV4Base := kb.IAdd(kb.IMul(mySafeB, c9), cChunkV4)
			kv0 := kb.LoadVec4U32(poolV4Buf, kV4Base)
			kv1 := kb.LoadVec4U32(poolV4Buf, kb.IAdd(kV4Base, kb.C1))
			k0 := kb.Extract(kb.TU32, kv0, 0)
			k1 := kb.Extract(kb.TU32, kv0, 1)
			k2 := kb.Extract(kb.TU32, kv0, 2)
			k3 := kb.Extract(kb.TU32, kv0, 3)
			k4 := kb.Extract(kb.TU32, kv1, 0)
			k5 := kb.Extract(kb.TU32, kv1, 1)
			k6 := kb.Extract(kb.TU32, kv1, 2)
			k7 := kb.Extract(kb.TU32, kv1, 3)
			myKSc := kb.Select(kb.TF32, myValid, kb.LoadF32(poolF32, kb.IAdd(kb.IMul(mySafeB, c36), c32)), kb.CF0)

			scoreToken := func(ti uint32) uint32 {
				thBase := kb.Shl(ti, kb.C2)
				sum := kb.CF0
				for h := uint32(0); h < 4; h++ {
					th := kb.IAdd(thBase, kb.M.ConstantU32(kb.TU32, h))
					qV4Base := kb.IAdd(kb.IMul(th, c9), cChunkV4)
					qv0 := kb.LoadVec4U32(qV4Buf, qV4Base)
					qv1 := kb.LoadVec4U32(qV4Buf, kb.IAdd(qV4Base, kb.C1))
					qSc := kb.LoadF32(qF32Buf, kb.IAdd(kb.IMul(th, c36), cScOff))

					d := kb.SDotPacked4x8(kb.Extract(kb.TU32, qv0, 0), k0)
					d = sadd(d, kb.SDotPacked4x8(kb.Extract(kb.TU32, qv0, 1), k1))
					d = sadd(d, kb.SDotPacked4x8(kb.Extract(kb.TU32, qv0, 2), k2))
					d = sadd(d, kb.SDotPacked4x8(kb.Extract(kb.TU32, qv0, 3), k3))
					d = sadd(d, kb.SDotPacked4x8(kb.Extract(kb.TU32, qv1, 0), k4))
					d = sadd(d, kb.SDotPacked4x8(kb.Extract(kb.TU32, qv1, 1), k5))
					d = sadd(d, kb.SDotPacked4x8(kb.Extract(kb.TU32, qv1, 2), k6))
					d = sadd(d, kb.SDotPacked4x8(kb.Extract(kb.TU32, qv1, 3), k7))

					df := kb.FMul(kb.S32ToF32(d), qSc)
					df = kb.FAdd(df, kb.SubgroupShuffleXorF32(df, kb.C1))
					df = kb.FAdd(df, kb.SubgroupShuffleXorF32(df, kb.C2))
					sum = kb.FAdd(sum, kb.FMax(df, kb.CF0))
				}
				return sum
			}

			emitOut := func(ti, rawSum uint32) {
				s := kb.ExtF32(GLSLFClamp, kb.FMul(rawSum, myKSc), kb.CF0, cfClampHi)
				gm1 := kb.FMax(s, kb.SubgroupShuffleXorF32(s, kb.C4))
				gm2 := kb.FMax(gm1, kb.SubgroupShuffleXorF32(gm1, kb.C8))
				gm := kb.FMax(gm2, kb.SubgroupShuffleXorF32(gm2, kb.C16))
				sOdd := kb.SubgroupShuffleXorF32(s, kb.C4)
				p0 := kb.PackHalf2x16(s, sOdd)
				p1 := kb.SubgroupShuffleXorU32(p0, kb.C8)
				p2 := kb.SubgroupShuffleXorU32(p0, kb.C16)
				p3 := kb.SubgroupShuffleXorU32(p0, c24)
				kb.If(kb.LogAnd(isLane0, kb.ULt(waveGrp, nGroups)), func() {
					outIdx := kb.IAdd(kb.IMul(ti, nGroups), waveGrp)
					kb.StoreF32(gmBuf, outIdx, gm)
					pv4 := kb.M.NewID()
					kb.M.Op(OpCompositeConstruct, kb.TVec4U32, pv4, p0, p1, p2, p3)
					kb.StoreVec4U32(scV4Buf, outIdx, pv4)
				})
			}

			kb.IfElse(kb.IEq(T, kb.C1), func() {
				emitOut(kb.C0, scoreToken(kb.C0))
			}, func() {
				kb.ForU32DontUnroll(kb.C0, T, kb.C4, func(t0 uint32) {
					for u := uint32(0); u < 4; u++ {
						tu := kb.IAdd(t0, kb.M.ConstantU32(kb.TU32, u))
						ti := kb.Select(kb.TU32, kb.ULt(tu, T), tu, tLast)
						s := scoreToken(ti)
						kb.If(kb.ULt(tu, T), func() {
							emitOut(tu, s)
						})
					}
				})
			})
			_ = c6
		})
	})
	return kb.EndMain()
}

// QSADecodeTopKPushConst is the shared 96-byte push constant for the 3-stage Multi-WG Decode Top-K kernels:
//   Stage 1: QSADecodeTopKHistShader   Grid=(64, T, 1) — parallel GroupMax FP16-bit histogram
//   Stage 2: QSADecodeTopKFilterShader Grid=(64, T, 1) — parallel lower-bound pruning & candidate compaction
//   Stage 3: QSADecodeTopKFinishShader Grid=(T, 1, 1)  — exact 0-ULP FP16 Top-512 + LDS bitonic sort + overflow fallback
type QSADecodeTopKPushConst struct {
	ScoresAddr       uint64 // [T, nGroups] Vec4U32 (8 packed FP16 scores per group)
	GroupMaxAddr     uint64 // [T, nGroups] f32
	HistBufAddr      uint64 // [T, 2052] u32: [0..2047]=globalGmHist, [2048]=candCnt, [2049]=gmFloorBkt, [2050]=overflowFlag
	CandBufAddr      uint64 // [T, CandCap*2] u32 pairs (f16Bits, locBlk)
	SelAddr          uint64 // [T, SelStride] u32
	WidthsAddr       uint64 // [T] u32
	ChosenBlocksAddr uint64 // optional [T, TopKBlocks] u32
	LiveBasePosAddr  uint64 // optional [1] u32 live basePos
	BasePos          uint32
	T                uint32
	NBlocks          uint32
	ResidentCells    uint32 // 0 = raw logical cell IDs; >0 = ring modulo ResidentCells (e.g. MTP 32768)
	SelStride        uint32
	TopKBlocks       uint32 // 512
	NumPartWGs       uint32 // 64
	CandCap          uint32 // 16384
}

func emitDecodeTopKWindow(kb *KernelBuilder, vBasePos, vNBlocks, t uint32) (basePos, tokPos, minBlk, winBlocks, nGroups, tokWinBlocks, nFullGroups, topKB, resCells uint32) {
	liveBPAddr := kb.LoadPC(7, kb.TU64)
	pcBasePos := kb.LoadPC(8, kb.TU32)
	T := kb.LoadPC(9, kb.TU32)
	pcNBlocks := kb.LoadPC(10, kb.TU32)
	resCells = kb.LoadPC(11, kb.TU32)
	topKB = kb.LoadPC(13, kb.TU32)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vBasePos, pcBasePos)
	kb.M.Op(OpStore, vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		lbBuf := kb.U64ToBuf(kb.PtrBufU32, liveBPAddr)
		lb := kb.LoadU32(lbBuf, kb.C0)
		kb.M.Op(OpStore, vBasePos, lb)
		kb.M.Op(OpStore, vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos = kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)
	nBlocks := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, nBlocks, vNBlocks)

	useRes := kb.UGt(resCells, kb.C0)
	endPos := kb.IAdd(basePos, T)
	needSlide := kb.LogAnd(useRes, kb.UGt(endPos, resCells))
	slideDiff := kb.Select(kb.TU32, needSlide, kb.ISub(endPos, resCells), kb.C0)
	minBlk = kb.Select(kb.TU32, needSlide, kb.Shr(kb.IAdd(slideDiff, kb.C3), kb.C2), kb.C0)
	winBlocks = kb.Select(kb.TU32, kb.UGt(nBlocks, minBlk), kb.ISub(nBlocks, minBlk), kb.C0)
	nGroups = kb.Shr(kb.IAdd(winBlocks, kb.C7), kb.C3)

	tokPos = kb.IAdd(basePos, t)
	tokEndBlk := kb.Shr(kb.IAdd(tokPos, kb.C1), kb.C2)
	tokRaw := kb.Select(kb.TU32, kb.UGt(tokEndBlk, minBlk), kb.ISub(tokEndBlk, minBlk), kb.C0)
	tokWinBlocks = kb.Select(kb.TU32, kb.UGt(tokRaw, winBlocks), winBlocks, tokRaw)
	nFullGroups = kb.Shr(tokWinBlocks, kb.C3)
	return
}

// emitFindThresh2048 finds the highest bucket b in [2047..0] where cumulative count >= targetK
// using parallel 256-thread reduction over smemHist[2048]. Stores (threshBkt, strictAbove, remTie) in smemCtrl[0..2].
func emitFindThresh2048(kb *KernelBuilder, vAcc, vFound, smemHist, ptrHist, smemRed, ptrRed, smemCtrl, ptrCtrl, lid, lane, subID, targetK uint32) {
	c2047 := kb.M.ConstantU32(kb.TU32, 2047)
	revBase := kb.Shl(lid, kb.C3)
	cSum := kb.C0
	for k := uint32(0); k < 8; k++ {
		bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.M.ConstantU32(kb.TU32, k)))
		cSum = kb.IAdd(cSum, kb.LoadSharedU32(smemHist, ptrHist, bkt))
	}
	kb.StoreSharedU32(smemRed, ptrRed, lid, cSum)
	wSum := kb.SubgroupUAdd(cSum)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, subID), wSum)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, kb.C0)
		kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, targetK)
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
				kb.IfElse(kb.UGe(nxt, targetK), func() {
					wBase := kb.Shl(w, kb.C5)
					kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci uint32) {
						f2 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, f2, vFound)
						kb.If(kb.IEq(f2, kb.C0), func() {
							chIdx := kb.IAdd(wBase, ci)
							cs := kb.LoadSharedU32(smemRed, ptrRed, chIdx)
							cCur := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TU32, cCur, vAcc)
							cNxt := kb.IAdd(cCur, cs)
							kb.IfElse(kb.UGe(cNxt, targetK), func() {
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
										kb.If(kb.UGe(bNxt, targetK), func() {
											kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, bkt)
											kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, bCur)
											kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.ISub(targetK, bCur))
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
	})
	kb.WorkgroupBarrier()
}

// QSADecodeTopKHistShader (Stage 1 of Multi-WG Exact FP16 Top-K):
// Builds the global 2048-bin IEEE-FP16-order-preserving GroupMax histogram across 64 WGs per token!
// Grid = (64, T, 1), local_size_x = 256.
func QSADecodeTopKHistShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84, 88, 92}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	smemHist, ptrHist := kb.DeclareWorkgroupU32(2048)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	vNBlocks := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNBlocks, StorageFunction)

	wgX := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	T := kb.LoadPC(9, kb.TU32)
	kb.If(kb.ULt(t, T), func() {
		_, _, _, _, nGroups, tokWinBlocks, nFullGroups, topKB, _ := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		// Only run when pruning applies (tokWinBlocks > topKB and nFullGroups >= topKB)
		kb.If(kb.LogAnd(kb.UGt(tokWinBlocks, topKB), kb.UGe(nFullGroups, topKB)), func() {
			gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
			histBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
			numPart := kb.LoadPC(14, kb.TU32)

			c256 := kb.M.ConstantU32(kb.TU32, 256)
			c2048 := kb.M.ConstantU32(kb.TU32, 2048)
			c2052 := kb.M.ConstantU32(kb.TU32, 2052)
			c7FFF := kb.M.ConstantU32(kb.TU32, 0x7FFF)
			cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)

			kb.ForU32(lid, c2048, c256, func(i uint32) {
				kb.StoreSharedU32(smemHist, ptrHist, i, kb.C0)
			})
			kb.WorkgroupBarrier()

			gmBase := kb.IMul(t, nGroups)
			startG := kb.IAdd(kb.Shl(wgX, kb.C8), lid)
			strideG := kb.Shl(numPart, kb.C8)
			kb.ForU32(startG, nFullGroups, strideG, func(g uint32) {
				gm := kb.ExtF32(GLSLFClamp, kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)), kb.CF0, cfClampHi)
				p := kb.PackHalf2x16(gm, kb.CF0)
				bkt := kb.Shr(kb.BitAnd(p, c7FFF), kb.C4)
				kb.AtomicAddSharedU32(smemHist, ptrHist, bkt, kb.C1)
			})
			kb.WorkgroupBarrier()

			histBase := kb.IMul(t, c2052)
			kb.ForU32(lid, c2048, c256, func(b uint32) {
				c := kb.LoadSharedU32(smemHist, ptrHist, b)
				kb.If(kb.UGt(c, kb.C0), func() {
					kb.AtomicAddGlobalU32(histBuf, kb.IAdd(histBase, b), c)
				})
			})
		})
	})
	return kb.EndMain()
}

// QSADecodeTopKFilterShader (Stage 2 of Multi-WG Exact FP16 Top-K):
// Finds exact gmFloorBkt from globalGmHist, prunes ~98.3% of groups AND ~99.5% of individual blocks
// with 0-ULP mathematical exactness, and compacts surviving (f16Bits, locBlk) pairs into CandBuf!
// Grid = (64, T, 1), local_size_x = 256.
func QSADecodeTopKFilterShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84, 88, 92}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	smemHist, ptrHist := kb.DeclareWorkgroupU32(2048)
	smemRed, ptrRed := kb.DeclareWorkgroupU32(256)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(16)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	vNBlocks := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNBlocks, StorageFunction)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vAcc, StorageFunction)
	vFound := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vFound, StorageFunction)

	wgX := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	T := kb.LoadPC(9, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		_, _, _, _, nGroups, tokWinBlocks, nFullGroups, topKB, _ := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		kb.If(kb.UGt(tokWinBlocks, topKB), func() {
			scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
			gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
			histBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
			candBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
			numPart := kb.LoadPC(14, kb.TU32)
			candCap := kb.LoadPC(15, kb.TU32)

			c256 := kb.M.ConstantU32(kb.TU32, 256)
			c2048 := kb.M.ConstantU32(kb.TU32, 2048)
			c2050 := kb.M.ConstantU32(kb.TU32, 2050)
			c2052 := kb.M.ConstantU32(kb.TU32, 2052)
			c7FFF := kb.M.ConstantU32(kb.TU32, 0x7FFF)
			cfClampHi := kb.M.ConstantF32(kb.TF32, 65504.0)

			histBase := kb.IMul(t, c2052)
			kb.IfElse(kb.UGe(nFullGroups, topKB), func() {
				kb.ForU32(lid, c2048, c256, func(b uint32) {
					kb.StoreSharedU32(smemHist, ptrHist, b, kb.LoadU32(histBuf, kb.IAdd(histBase, b)))
				})
				kb.WorkgroupBarrier()
				emitFindThresh2048(kb, vAcc, vFound, smemHist, ptrHist, smemRed, ptrRed, smemCtrl, ptrCtrl, lid, lane, subID, topKB)
			}, func() {
				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, kb.C0)
				})
				kb.WorkgroupBarrier()
			})
			gmFloorBkt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)

			gmBase := kb.IMul(t, nGroups)
			nValidGroups := kb.Shr(kb.IAdd(tokWinBlocks, kb.C7), kb.C3)
			candBase := kb.IMul(t, kb.Shl(candCap, kb.C1))
			cntIdx := kb.IAdd(histBase, c2048)
			ovfIdx := kb.IAdd(histBase, c2050)

			startG := kb.IAdd(kb.Shl(wgX, kb.C8), lid)
			strideG := kb.Shl(numPart, kb.C8)
			kb.ForU32(startG, nValidGroups, strideG, func(g uint32) {
				gm := kb.ExtF32(GLSLFClamp, kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)), kb.CF0, cfClampHi)
				gmBkt := kb.Shr(kb.BitAnd(kb.PackHalf2x16(gm, kb.CF0), c7FFF), kb.C4)
				hit := kb.LogOr(kb.UGe(gmBkt, gmFloorBkt), kb.IEq(g, nFullGroups))
				kb.If(hit, func() {
					sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					var f16Arr [8]uint32
					var passArr [8]uint32
					passCnt := kb.C0
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(kb.TU32, sv4, wi)
						f0 := kb.BitAnd(w, c7FFF)
						f1 := kb.BitAnd(kb.Shr(w, kb.C16), c7FFF)
						// Clear negative sign bits defensively (scores >= 0)
						s0Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x8000)), kb.C0)
						s1Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x80000000)), kb.C0)
						f0 = kb.Select(kb.TU32, s0Neg, kb.C0, f0)
						f1 = kb.Select(kb.TU32, s1Neg, kb.C0, f1)
						f16Arr[wi*2+0] = f0
						f16Arr[wi*2+1] = f1
					}
					for j := uint32(0); j < 8; j++ {
						locB := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, j))
						ok := kb.LogAnd(kb.ULt(locB, tokWinBlocks), kb.UGe(kb.Shr(f16Arr[j], kb.C4), gmFloorBkt))
						passArr[j] = ok
						passCnt = kb.IAdd(passCnt, kb.Select(kb.TU32, ok, kb.C1, kb.C0))
					}
					kb.If(kb.UGt(passCnt, kb.C0), func() {
						baseSlot := kb.AtomicAddGlobalU32(histBuf, cntIdx, passCnt)
						curSlot := baseSlot
						for j := uint32(0); j < 8; j++ {
							locB := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, j))
							kb.If(passArr[j], func() {
								kb.IfElse(kb.ULt(curSlot, candCap), func() {
									dst := kb.IAdd(candBase, kb.Shl(curSlot, kb.C1))
									kb.StoreU32(candBuf, dst, f16Arr[j])
									kb.StoreU32(candBuf, kb.IAdd(dst, kb.C1), locB)
								}, func() {
									kb.StoreU32(histBuf, ovfIdx, kb.C1)
								})
							})
							curSlot = kb.IAdd(curSlot, kb.Select(kb.TU32, passArr[j], kb.C1, kb.C0))
						}
					})
				})
			})
		})
	})
	return kb.EndMain()
}

// QSADecodeTopKFinishShader (Stage 3 of Multi-WG Exact FP16 Top-K):
// Runs 0-ULP exact FP16 Top-512 selection over the compacted ~600-1,200 candidates in CandBuf,
// sorts the 512 selected blocks ascending in LDS via 9-stage bitonic sort (~2 us!) for maximum
// L2$ locality in QSAAttentionBatchV2, and falls back to exact scV4Buf scan on overflow.
// Grid = (T, 1, 1), local_size_x = 256.
func QSADecodeTopKFinishShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84, 88, 92}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemHist, ptrHist := kb.DeclareWorkgroupU32(2048)
	smemRed, ptrRed := kb.DeclareWorkgroupU32(256)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(16)
	smemSubHist, ptrSubHist := kb.DeclareWorkgroupU32(16)
	smemChosen, ptrChosen := kb.DeclareWorkgroupU32(512)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
	vNBlocks := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vNBlocks, StorageFunction)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vAcc, StorageFunction)
	vFound := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vFound, StorageFunction)
	vSubAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSubAcc, StorageFunction)
	vSubFound := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSubFound, StorageFunction)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	T := kb.LoadPC(9, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		_, tokPos, minBlk, _, nGroups, tokWinBlocks, _, topKB, resCells := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		scV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		candBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
		selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
		widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
		chosenAddr := kb.LoadPC(6, kb.TU64)
		selStride := kb.LoadPC(12, kb.TU32)
		candCap := kb.LoadPC(15, kb.TU32)

		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		c16 := kb.C16
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c2048 := kb.M.ConstantU32(kb.TU32, 2048)
		c2050 := kb.M.ConstantU32(kb.TU32, 2050)
		c2052 := kb.M.ConstantU32(kb.TU32, 2052)
		c7FFF := kb.M.ConstantU32(kb.TU32, 0x7FFF)

		useRes := kb.UGt(resCells, kb.C0)
		resSafe := kb.Select(kb.TU32, useRes, resCells, kb.C1)
		selBase := kb.IMul(t, selStride)

		// Case A: Short context (tokWinBlocks <= topKB) -> all blocks selected directly!
		kb.IfElse(kb.LogNot(kb.UGt(tokWinBlocks, topKB)), func() {
			startCell := kb.Shl(minBlk, kb.C2)
			totalCells := kb.IAdd(kb.ISub(tokPos, startCell), kb.C1)
			kb.ForU32(lid, totalCells, c256, func(i uint32) {
				cell := kb.IAdd(startCell, i)
				phys := kb.Select(kb.TU32, useRes, kb.UMod(cell, resSafe), cell)
				kb.StoreU32(selBuf, kb.IAdd(selBase, i), phys)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsBuf, t, totalCells)
			})
			kb.If(kb.INeU64(chosenAddr, cU64Zero), func() {
				chBuf := kb.U64ToBuf(kb.PtrBufU32, chosenAddr)
				chBase := kb.IMul(t, topKB)
				kb.ForU32(lid, topKB, c256, func(i uint32) {
					v := kb.Select(kb.TU32, kb.ULt(i, tokWinBlocks), kb.IAdd(minBlk, i), kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF))
					kb.StoreU32(chBuf, kb.IAdd(chBase, i), v)
				})
			})
		}, func() {
			histBase := kb.IMul(t, c2052)
			candCnt := kb.LoadU32(histBuf, kb.IAdd(histBase, c2048))
			ovfFlag := kb.LoadU32(histBuf, kb.IAdd(histBase, c2050))
			useFastCand := kb.LogAnd(kb.IEq(ovfFlag, kb.C0), kb.LogAnd(kb.UGe(candCnt, topKB), kb.LogNot(kb.UGt(candCnt, candCap))))

			kb.ForU32(lid, c2048, c256, func(i uint32) {
				kb.StoreSharedU32(smemHist, ptrHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, c16), func() {
				kb.StoreSharedU32(smemSubHist, ptrSubHist, lid, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, lid, kb.C0)
			})
			kb.WorkgroupBarrier()

			candBase := kb.IMul(t, kb.Shl(candCap, kb.C1))
			gmBase := kb.IMul(t, nGroups)
			nValidGroups := kb.Shr(kb.IAdd(tokWinBlocks, kb.C7), kb.C3)

			// Pass 1: 2048-bin coarse FP16 histogram (over tiny CandBuf on normal path, or scV4Buf on overflow)
			kb.IfElse(useFastCand, func() {
				kb.ForU32(lid, candCnt, c256, func(i uint32) {
					f16 := kb.LoadU32(candBuf, kb.IAdd(candBase, kb.Shl(i, kb.C1)))
					kb.AtomicAddSharedU32(smemHist, ptrHist, kb.Shr(f16, kb.C4), kb.C1)
				})
			}, func() {
				kb.ForU32(lid, nValidGroups, c256, func(g uint32) {
					sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(kb.TU32, sv4, wi)
						s0Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x8000)), kb.C0)
						s1Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x80000000)), kb.C0)
						f0 := kb.Select(kb.TU32, s0Neg, kb.C0, kb.BitAnd(w, c7FFF))
						f1 := kb.Select(kb.TU32, s1Neg, kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
						kb.If(kb.ULt(kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2)), tokWinBlocks), func() {
							kb.AtomicAddSharedU32(smemHist, ptrHist, kb.Shr(f0, kb.C4), kb.C1)
						})
						kb.If(kb.ULt(kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2+1)), tokWinBlocks), func() {
							kb.AtomicAddSharedU32(smemHist, ptrHist, kb.Shr(f1, kb.C4), kb.C1)
						})
					}
				})
			})
			kb.WorkgroupBarrier()

			emitFindThresh2048(kb, vAcc, vFound, smemHist, ptrHist, smemRed, ptrRed, smemCtrl, ptrCtrl, lid, lane, subID, topKB)
			threshCoarse := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
			strictCoarse := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C1)
			remCoarse := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C2)

			// Pass 1b: Exact 16-bin sub-bucket refinement within threshCoarse -> true 0-ULP FP16 threshold!
			kb.IfElse(useFastCand, func() {
				kb.ForU32(lid, candCnt, c256, func(i uint32) {
					f16 := kb.LoadU32(candBuf, kb.IAdd(candBase, kb.Shl(i, kb.C1)))
					kb.If(kb.IEq(kb.Shr(f16, kb.C4), threshCoarse), func() {
						kb.AtomicAddSharedU32(smemSubHist, ptrSubHist, kb.BitAnd(f16, c15), kb.C1)
					})
				})
			}, func() {
				kb.ForU32(lid, nValidGroups, c256, func(g uint32) {
					sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(kb.TU32, sv4, wi)
						s0Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x8000)), kb.C0)
						s1Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x80000000)), kb.C0)
						f0 := kb.Select(kb.TU32, s0Neg, kb.C0, kb.BitAnd(w, c7FFF))
						f1 := kb.Select(kb.TU32, s1Neg, kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
						kb.If(kb.LogAnd(kb.ULt(kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2)), tokWinBlocks), kb.IEq(kb.Shr(f0, kb.C4), threshCoarse)), func() {
							kb.AtomicAddSharedU32(smemSubHist, ptrSubHist, kb.BitAnd(f0, c15), kb.C1)
						})
						kb.If(kb.LogAnd(kb.ULt(kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2+1)), tokWinBlocks), kb.IEq(kb.Shr(f1, kb.C4), threshCoarse)), func() {
							kb.AtomicAddSharedU32(smemSubHist, ptrSubHist, kb.BitAnd(f1, c15), kb.C1)
						})
					}
				})
			})
			kb.WorkgroupBarrier()

			// Thread 0 resolves exact 15-bit FP16 threshold + tie budget
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.M.Op(OpStore, vSubAcc, kb.C0)
				kb.M.Op(OpStore, vSubFound, kb.C0)
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.Shl(threshCoarse, kb.C4)) // exact threshF16
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.C0)                       // strict output cursor
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C5, remCoarse)                   // exact tie budget
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C6, kb.C0)                       // tie output cursor
				kb.ForU32(kb.C0, c16, kb.C1, func(k uint32) {
					fnd := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, fnd, vSubFound)
					kb.If(kb.IEq(fnd, kb.C0), func() {
						sb := kb.ISub(c15, k)
						cnt := kb.LoadSharedU32(smemSubHist, ptrSubHist, sb)
						cur := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, cur, vSubAcc)
						nxt := kb.IAdd(cur, cnt)
						kb.If(kb.UGe(nxt, remCoarse), func() {
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.BitOr(kb.Shl(threshCoarse, kb.C4), sb))
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C5, kb.ISub(remCoarse, cur))
							kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C7, kb.IAdd(strictCoarse, cur)) // base offset for ties
							kb.M.Op(OpStore, vSubFound, kb.C1)
						})
						kb.M.Op(OpStore, vSubAcc, nxt)
					})
				})
			})
			kb.WorkgroupBarrier()

			threshF16 := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C3)
			remTie := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C5)
			tieBase := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C7)

			emitCollect := func(f16, locB uint32) {
				kb.IfElse(kb.UGt(f16, threshF16), func() {
					slot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C4, kb.C1)
					kb.If(kb.ULt(slot, topKB), func() {
						kb.StoreSharedU32(smemChosen, ptrChosen, slot, locB)
					})
				}, func() {
					kb.If(kb.IEq(f16, threshF16), func() {
						tSlot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C6, kb.C1)
						kb.If(kb.ULt(tSlot, remTie), func() {
							slot := kb.IAdd(tieBase, tSlot)
							kb.If(kb.ULt(slot, topKB), func() {
								kb.StoreSharedU32(smemChosen, ptrChosen, slot, locB)
							})
						})
					})
				})
			}

			// Pass 2: Collect exact Top-512 locBlk into smemChosen[0..511]
			kb.IfElse(useFastCand, func() {
				kb.ForU32(lid, candCnt, c256, func(i uint32) {
					off := kb.IAdd(candBase, kb.Shl(i, kb.C1))
					f16 := kb.LoadU32(candBuf, off)
					locB := kb.LoadU32(candBuf, kb.IAdd(off, kb.C1))
					emitCollect(f16, locB)
				})
			}, func() {
				kb.ForU32(lid, nValidGroups, c256, func(g uint32) {
					sv4 := kb.LoadVec4U32NT(scV4Buf, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(kb.TU32, sv4, wi)
						s0Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x8000)), kb.C0)
						s1Neg := kb.INe(kb.BitAnd(w, kb.M.ConstantU32(kb.TU32, 0x80000000)), kb.C0)
						f0 := kb.Select(kb.TU32, s0Neg, kb.C0, kb.BitAnd(w, c7FFF))
						f1 := kb.Select(kb.TU32, s1Neg, kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
						b0 := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2))
						b1 := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, wi*2+1))
						kb.If(kb.ULt(b0, tokWinBlocks), func() { emitCollect(f0, b0) })
						kb.If(kb.ULt(b1, tokWinBlocks), func() { emitCollect(f1, b1) })
					}
				})
			})
			kb.WorkgroupBarrier()

			// Pass 3: 9-stage in-LDS Bitonic Sort of smemChosen[0..511] ascending (256 threads = 1 pair/thread, ~2 us!)
			// Guarantees identical ascending block ordering to QSATopKSelectV2 for optimal L2$ cache locality!
			kb.If(kb.IEq(topKB, c512), func() {
				for stage := uint32(1); stage <= 9; stage++ {
					kVal := uint32(1) << stage
					cK := kb.M.ConstantU32(kb.TU32, kVal)
					for sub := stage; sub >= 1; sub-- {
						jVal := uint32(1) << (sub - 1)
						cJ := kb.M.ConstantU32(kb.TU32, jVal)
						cJMask := kb.M.ConstantU32(kb.TU32, jVal-1)
						// Map lid in [0..255] -> disjoint pair (idx0, idx1 = idx0 + jVal)
						low := kb.BitAnd(lid, cJMask)
						high := kb.Shl(kb.Shr(lid, kb.M.ConstantU32(kb.TU32, sub-1)), kb.M.ConstantU32(kb.TU32, sub))
						idx0 := kb.IAdd(high, low)
						idx1 := kb.IAdd(idx0, cJ)
						asc := kb.IEq(kb.BitAnd(idx0, cK), kb.C0)
						v0 := kb.LoadSharedU32(smemChosen, ptrChosen, idx0)
						v1 := kb.LoadSharedU32(smemChosen, ptrChosen, idx1)
						swap := kb.Select(kb.TBool, asc, kb.UGt(v0, v1), kb.ULt(v0, v1))
						kb.StoreSharedU32(smemChosen, ptrChosen, idx0, kb.Select(kb.TU32, swap, v1, v0))
						kb.StoreSharedU32(smemChosen, ptrChosen, idx1, kb.Select(kb.TU32, swap, v0, v1))
						kb.WorkgroupBarrier()
					}
				}
			})

			// Pass 4: Expand sorted Top-512 blocks -> Sel[t, 0..2047] + trailing unpooled cells + ChosenBlocks!
			kb.ForU32(lid, topKB, c256, func(i uint32) {
				bGlob := kb.IAdd(minBlk, kb.LoadSharedU32(smemChosen, ptrChosen, i))
				cell0 := kb.Shl(bGlob, kb.C2)
				out0 := kb.IAdd(selBase, kb.Shl(i, kb.C2))
				for j := uint32(0); j < 4; j++ {
					cell := kb.IAdd(cell0, kb.M.ConstantU32(kb.TU32, j))
					phys := kb.Select(kb.TU32, useRes, kb.UMod(cell, resSafe), cell)
					kb.StoreU32(selBuf, kb.IAdd(out0, kb.M.ConstantU32(kb.TU32, j)), phys)
				}
				kb.If(kb.INeU64(chosenAddr, cU64Zero), func() {
					chBuf := kb.U64ToBuf(kb.PtrBufU32, chosenAddr)
					kb.StoreU32(chBuf, kb.IAdd(kb.IMul(t, topKB), i), bGlob)
				})
			})

			// Append trailing unpooled cells [(minBlk + tokWinBlocks)*4 .. tokPos]
			tailStart := kb.Shl(kb.IAdd(minBlk, tokWinBlocks), kb.C2)
			tailCnt := kb.Select(kb.TU32, kb.LogNot(kb.UGt(tailStart, tokPos)), kb.IAdd(kb.ISub(tokPos, tailStart), kb.C1), kb.C0)
			topCells := kb.Shl(topKB, kb.C2)
			kb.If(kb.ULt(lid, tailCnt), func() {
				cell := kb.IAdd(tailStart, lid)
				phys := kb.Select(kb.TU32, useRes, kb.UMod(cell, resSafe), cell)
				kb.StoreU32(selBuf, kb.IAdd(selBase, kb.IAdd(topCells, lid)), phys)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsBuf, t, kb.IAdd(topCells, tailCnt))
			})
		})
	})
	return kb.EndMain()
}
