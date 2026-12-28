package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QSADecodeIdxNormQPushConst is the 80-byte kernarg block for QSADecodeIdxNormQSpec.
type QSADecodeIdxNormQPushConst struct {
	QAddr           uint64  // [T, 4, 128] f32
	NormWAddr       uint64  // [128] f32
	RoPEInvFreqAddr uint64  // [32] f32 YaRN inv_freq
	LiveBasePosAddr uint64  // optional [1] u32 live basePos
	Pos3DAddr       uint64  // optional [T*3] u32 3D M-RoPE
	BasePos         uint32
	T               uint32
	Eps             float32
	RoPEMScale      float32
	Pad0            uint32
	Pad1            uint32
	QS8Addr         uint64 // optional [T, 4, 36] u32 packed symmetric S8 Q + 4 f32 scales
	HistZeroAddr    uint64 // optional [T, 2052] u32 Multi-WG Top-K histogram/counters
}

// QSADecodeIdxNormQSpec computes in-place RMSNorm + NeoX partial RoPE(64) on Decode IdxQ[T, 4, 128],
// optionally emits packed symmetric S8 Q into QS8Addr, and optionally zeroes HistZeroAddr.
// Grid = (1, T, 1), localX = 128.
func QSADecodeIdxNormQSpec() rdna4.KernelSpec {
	const localX = 128
	kb := NewKB("qsa_decode_idx_norm_q", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeF32, ArgTypeU32, ArgTypeU32,
			ArgTypeU64, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60, 64, 72})

	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)

	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	h := kb.Shr(lid, kb.C5)

	T := kb.ArgU32(6)
	kb.If(kb.ULt(t, T), func() {
		qAddr := kb.ArgU64(0)
		normWAddr := kb.ArgU64(1)
		invFreqAddr := kb.ArgU64(2)
		liveBPAddr := kb.ArgU64(3)
		pos3DAddr := kb.ArgU64(4)
		pcBasePos := kb.ArgU32(5)
		eps := kb.ArgF32(7)
		mscalePC := kb.ArgF32(8)
		qs8Addr := kb.ArgU64(11)
		histZeroAddr := kb.ArgU64(12)

		cU64Zero := kb.U64(0)
		kb.StoreLocal(vBasePos, pcBasePos)
		kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
			kb.StoreLocal(vBasePos, kb.LoadU32(liveBPAddr, kb.C0))
		})
		basePos := kb.LoadLocal(vBasePos)

		c24 := kb.U32(24)
		c36 := kb.U32(36)
		c64 := kb.U32(64)
		c96 := kb.U32(96)
		c128 := kb.U32(128)
		c512 := kb.U32(512)
		cFF := kb.U32(0xFF)
		c2052 := kb.U32(2052)
		cfInv128 := kb.F32(1.0 / 128.0)
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfInv127 := kb.F32(1.0 / 127.0)
		cfTiny := kb.F32(1e-30)

		qBase := kb.IAdd(kb.IMul(t, c512), kb.IMul(h, c128))
		d0 := lane
		d1 := kb.IAdd(lane, kb.C32)
		d2 := kb.IAdd(lane, c64)
		d3 := kb.IAdd(lane, c96)
		v0 := kb.LoadF32(qAddr, kb.IAdd(qBase, d0))
		v1 := kb.LoadF32(qAddr, kb.IAdd(qBase, d1))
		v2 := kb.LoadF32(qAddr, kb.IAdd(qBase, d2))
		v3 := kb.LoadF32(qAddr, kb.IAdd(qBase, d3))

		sq := kb.FMA(v0, v0, kb.FMA(v1, v1, kb.FMA(v2, v2, kb.FMul(v3, v3))))
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv128), eps)))

		x0 := kb.FMul(kb.FMul(v0, invRMS), kb.LoadF32(normWAddr, d0))
		x1 := kb.FMul(kb.FMul(v1, invRMS), kb.LoadF32(normWAddr, d1))
		x2 := kb.FMul(kb.FMul(v2, invRMS), kb.LoadF32(normWAddr, d2))
		x3 := kb.FMul(kb.FMul(v3, invRMS), kb.LoadF32(normWAddr, d3))

		pos := kb.IAdd(basePos, t)
		freq := kb.LoadF32(invFreqAddr, lane)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, t, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		r0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		r1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
		kb.StoreF32(qAddr, kb.IAdd(qBase, d0), r0)
		kb.StoreF32(qAddr, kb.IAdd(qBase, d1), r1)
		kb.StoreF32(qAddr, kb.IAdd(qBase, d2), x2)
		kb.StoreF32(qAddr, kb.IAdd(qBase, d3), x3)

		kb.If(kb.INeU64(qs8Addr, cU64Zero), func() {
			dstBase := kb.IMul(kb.IAdd(kb.Shl(t, kb.C2), h), c36)
			quantPack32 := func(vf ir.Val) (ir.Val, ir.Val) {
				maxAbs := kb.SubgroupFMax(kb.FAbs(vf))
				sc := kb.FMul(maxAbs, cfInv127)
				invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
				s := kb.F32ToClampedS8(kb.FMul(vf, invSc), cfNeg127, cf127)
				b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
				pk := kb.BitOr(
					kb.BitOr(b0, kb.Shl(kb.SubgroupShuffleXor(b0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(b0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(b0, kb.C3), c24)),
				)
				return pk, sc
			}
			p0, sc0 := quantPack32(r0)
			p1, sc1 := quantPack32(r1)
			p2, sc2 := quantPack32(x2)
			p3, sc3 := quantPack32(x3)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.C32), sc0)
				kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.U32(33)), sc1)
				kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.U32(34)), sc2)
				kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.U32(35)), sc3)
			})
			kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
				qLane := kb.Shr(lane, kb.C2)
				kb.StoreU32(qs8Addr, kb.IAdd(dstBase, qLane), p0)
				kb.StoreU32(qs8Addr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C8)), p1)
				kb.StoreU32(qs8Addr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C16)), p2)
				kb.StoreU32(qs8Addr, kb.IAdd(dstBase, kb.IAdd(qLane, c24)), p3)
			})
		})

		kb.If(kb.INeU64(histZeroAddr, cU64Zero), func() {
			hzBase := kb.IMul(t, c2052)
			kb.ForU32(lid, c2052, c128, func(i ir.Val) {
				kb.StoreU32(histZeroAddr, kb.IAdd(hzBase, i), kb.C0)
			})
		})
	})
	return kb.Build()
}

// QSADecodePoolTailPushConst is the 72-byte kernarg block for QSADecodePoolTailS8Spec.
type QSADecodePoolTailPushConst struct {
	TailKAddr       uint64  // [3, 128] f32
	CurKAddr        uint64  // [T, 128] f32
	NormWAddr       uint64  // [128] f32
	DstS8Addr       uint64  // [capBlocks, 36] u32
	RoPEInvFreqAddr uint64  // [32] f32
	LiveBasePosAddr uint64  // optional [1] u32
	BasePos         uint32
	T               uint32
	Eps             float32
	RoPEMScale      float32
	RingBlocks      uint32
	Pad0            uint32
}

// QSADecodePoolTailS8Spec mean-pools, RMSNorms, NeoX YaRN RoPEs, and symmetric-INT8 quantizes
// newly completed 4-token blocks in [basePos/4 .. (basePos+T)/4 - 1] directly into DstS8Addr.
// Grid = (4, 1, 1), localX = 32.
func QSADecodePoolTailS8Spec() rdna4.KernelSpec {
	const localX = 32
	kb := NewKB("qsa_decode_pool_tail_s8", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeF32, ArgTypeF32, ArgTypeU32, ArgTypeU32,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68})

	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	var vSum [4]ir.LocalVar
	for j := 0; j < 4; j++ {
		vSum[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	wgX := kb.WGIdX()
	lane := kb.SubLane()

	liveBPAddr := kb.ArgU64(5)
	pcBasePos := kb.ArgU32(6)
	T := kb.ArgU32(7)
	cU64Zero := kb.U64(0)
	kb.StoreLocal(vBasePos, pcBasePos)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		kb.StoreLocal(vBasePos, kb.LoadU32(liveBPAddr, kb.C0))
	})
	basePos := kb.LoadLocal(vBasePos)

	oldBlocks := kb.Shr(basePos, kb.C2)
	newBlocks := kb.Shr(kb.IAdd(basePos, T), kb.C2)
	b := kb.IAdd(oldBlocks, wgX)

	kb.If(kb.ULt(b, newBlocks), func() {
		tailAddr := kb.ArgU64(0)
		curAddr := kb.ArgU64(1)
		normWAddr := kb.ArgU64(2)
		dstAddr := kb.ArgU64(3)
		invFreqAddr := kb.ArgU64(4)
		eps := kb.ArgF32(8)
		mscalePC := kb.ArgF32(9)
		ringBlocks := kb.ArgU32(10)

		c24 := kb.U32(24)
		c36 := kb.U32(36)
		c64 := kb.U32(64)
		c96 := kb.U32(96)
		c128 := kb.U32(128)
		cFF := kb.U32(0xFF)
		cfInv128 := kb.F32(1.0 / 128.0)
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cfInv127 := kb.F32(1.0 / 127.0)
		cfTiny := kb.F32(1e-30)

		ds := [4]ir.Val{lane, kb.IAdd(lane, kb.C32), kb.IAdd(lane, c64), kb.IAdd(lane, c96)}
		blkStartPos := kb.Shl(b, kb.C2)
		for j := uint32(0); j < 4; j++ {
			p := kb.IAdd(blkStartPos, kb.U32(j))
			kb.IfElse(kb.ULt(p, basePos), func() {
				rowOff := kb.IMul(kb.BitAnd(p, kb.C3), c128)
				for k := 0; k < 4; k++ {
					kb.StoreLocal(vSum[k], kb.FAdd(kb.LoadLocal(vSum[k]), kb.LoadF32(tailAddr, kb.IAdd(rowOff, ds[k]))))
				}
			}, func() {
				rowOff := kb.IMul(kb.ISub(p, basePos), c128)
				for k := 0; k < 4; k++ {
					kb.StoreLocal(vSum[k], kb.FAdd(kb.LoadLocal(vSum[k]), kb.LoadF32(curAddr, kb.IAdd(rowOff, ds[k]))))
				}
			})
		}

		var m [4]ir.Val
		for k := 0; k < 4; k++ {
			m[k] = kb.FMul(kb.LoadLocal(vSum[k]), kb.CFQuarter)
		}
		sq := kb.FMA(m[0], m[0], kb.FMA(m[1], m[1], kb.FMA(m[2], m[2], kb.FMul(m[3], m[3]))))
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv128), eps)))

		x0 := kb.FMul(kb.FMul(m[0], invRMS), kb.LoadF32(normWAddr, ds[0]))
		x1 := kb.FMul(kb.FMul(m[1], invRMS), kb.LoadF32(normWAddr, ds[1]))
		x2 := kb.FMul(kb.FMul(m[2], invRMS), kb.LoadF32(normWAddr, ds[2]))
		x3 := kb.FMul(kb.FMul(m[3], invRMS), kb.LoadF32(normWAddr, ds[3]))

		freq := kb.LoadF32(invFreqAddr, lane)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		theta := kb.FMul(kb.U32ToF32(blkStartPos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		r0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
		r1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))

		maxAbs := kb.SubgroupFMax(kb.FMax(kb.FMax(kb.FAbs(r0), kb.FAbs(r1)), kb.FMax(kb.FAbs(x2), kb.FAbs(x3))))
		sc := kb.FMul(maxAbs, cfInv127)
		invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)

		useRing := kb.UGt(ringBlocks, kb.C0)
		ringSafe := kb.Select(useRing, ringBlocks, kb.C1)
		dstBlk := kb.Select(useRing, kb.UMod(b, ringSafe), b)
		dstBase := kb.IMul(dstBlk, c36)

		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(dstAddr, kb.IAdd(dstBase, kb.C32), sc)
		})
		packLane4 := func(vf ir.Val) ir.Val {
			s := kb.F32ToClampedS8(kb.FMul(vf, invSc), cfNeg127, cf127)
			b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
			return kb.BitOr(
				kb.BitOr(b0, kb.Shl(kb.SubgroupShuffleXor(b0, kb.C1), kb.C8)),
				kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(b0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(b0, kb.C3), c24)),
			)
		}
		p0 := packLane4(r0)
		p1 := packLane4(r1)
		p2 := packLane4(x2)
		p3 := packLane4(x3)
		kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
			qLane := kb.Shr(lane, kb.C2)
			kb.StoreU32(dstAddr, kb.IAdd(dstBase, qLane), p0)
			kb.StoreU32(dstAddr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C8)), p1)
			kb.StoreU32(dstAddr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C16)), p2)
			kb.StoreU32(dstAddr, kb.IAdd(dstBase, kb.IAdd(qLane, c24)), p3)
		})
	})
	return kb.Build()
}

// QSADecodeScorerS8PushConst is the 64-byte kernarg block for QSADecodeScorerS8Spec and QSADecodeScorerSDotSpec.
type QSADecodeScorerS8PushConst struct {
	IdxQAddr        uint64
	PoolS8Addr      uint64
	ScoresAddr      uint64
	GroupMaxAddr    uint64
	LiveBasePosAddr uint64
	BasePos         uint32
	T               uint32
	NBlocks         uint32
	GridStride      uint32
	RingBlocks      uint32
	Pad0            uint32
}

var (
	qsaDecScorerArgTypes = []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	qsaDecScorerArgOffs = []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
)

// QSADecodeScorerS8Spec computes FP32-Q x S8-K Decode QSA block scores across T=1..16 tokens.
// Grid = (512, 1, 1), localX = 256.
func QSADecodeScorerS8Spec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_scorer_s8", localX, qsaDecScorerArgTypes, qsaDecScorerArgOffs)

	smemK := kb.DeclareSharedU32(8 * 16 * 32)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)
	var vAcc [16]ir.LocalVar
	for i := 0; i < 16; i++ {
		vAcc[i] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	waveID := kb.Shr(lid, kb.C5)

	qAddr := kb.ArgU64(0)
	poolAddr := kb.ArgU64(1)
	scAddr := kb.ArgU64(2)
	gmAddr := kb.ArgU64(3)
	liveBPAddr := kb.ArgU64(4)
	pcBasePos := kb.ArgU32(5)
	T := kb.ArgU32(6)
	pcNBlocks := kb.ArgU32(7)
	pcStride := kb.ArgU32(8)
	ringBlocks := kb.ArgU32(9)

	kb.StoreLocal(vBasePos, pcBasePos)
	kb.StoreLocal(vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, kb.U64(0)), func() {
		lb := kb.LoadU32(liveBPAddr, kb.C0)
		kb.StoreLocal(vBasePos, lb)
		kb.StoreLocal(vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos := kb.LoadLocal(vBasePos)
	nBlocks := kb.LoadLocal(vNBlocks)

	useRing := kb.UGt(ringBlocks, kb.C0)
	ringSafe := kb.Select(useRing, ringBlocks, kb.C1)
	resCells := kb.Shl(ringBlocks, kb.C2)
	endPos := kb.IAdd(basePos, T)
	needSlide := kb.LogAnd(useRing, kb.UGt(endPos, resCells))
	slideDiff := kb.Select(needSlide, kb.ISub(endPos, resCells), kb.C0)
	minBlk := kb.Select(needSlide, kb.Shr(kb.IAdd(slideDiff, kb.C3), kb.C2), kb.C0)
	winBlocks := kb.Select(kb.UGt(nBlocks, minBlk), kb.ISub(nBlocks, minBlk), kb.C0)
	nGroups := kb.Shr(kb.IAdd(winBlocks, kb.C7), kb.C3)
	nWgTiles := kb.Shr(kb.IAdd(nGroups, kb.U32(15)), kb.C4)

	c6 := kb.C6
	c9 := kb.U32(9)
	c15 := kb.U32(15)
	c24 := kb.U32(24)
	c36 := kb.U32(36)
	c512 := kb.U32(512)
	cfClampHi := kb.F32(65504.0)

	stride := kb.Select(kb.UGt(pcStride, kb.C0), pcStride, c512)
	waveLdsBase := kb.Shl(waveID, c9)
	bInWave := kb.BitAnd(lane, c15)
	halfOff := kb.BitAnd(lane, kb.C16)
	bRowBase := kb.IAdd(waveLdsBase, kb.Shl(bInWave, kb.C5))
	isGrpHead := kb.LogAnd(kb.ULt(lane, kb.C16), kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0))
	tLast := kb.Select(kb.UGt(T, kb.C0), kb.ISub(T, kb.C1), kb.C0)

	kb.If(kb.LogAnd(kb.UGt(T, kb.C0), kb.ULt(wgX, nWgTiles)), func() {
		kb.ForU32(wgX, nWgTiles, stride, func(wgTile ir.Val) {
			waveBlk0 := kb.IAdd(kb.Shl(wgTile, kb.C7), kb.Shl(waveID, kb.C4))
			waveGrp0 := kb.IAdd(kb.Shl(wgTile, kb.C4), kb.Shl(waveID, kb.C1))

			kb.ForU32(kb.C0, kb.C16, kb.C4, func(j ir.Val) {
				var vals [4]ir.Val
				for u := uint32(0); u < 4; u++ {
					jj := kb.IAdd(j, kb.U32(u))
					locB := kb.IAdd(waveBlk0, jj)
					valid := kb.ULt(locB, winBlocks)
					bGlob := kb.IAdd(minBlk, locB)
					effB := kb.Select(useRing, kb.UMod(bGlob, ringSafe), bGlob)
					safeB := kb.Select(valid, effB, kb.C0)
					vals[u] = kb.Select(valid, kb.LoadU32(poolAddr, kb.IAdd(kb.IMul(safeB, c36), lane)), kb.C0)
				}
				for u := uint32(0); u < 4; u++ {
					jj := kb.IAdd(j, kb.U32(u))
					kb.StoreShared(smemK, kb.IAdd(waveLdsBase, kb.IAdd(kb.Shl(jj, kb.C5), kb.BitXor(lane, jj))), vals[u])
				}
			})

			myLocB := kb.IAdd(waveBlk0, bInWave)
			myValid := kb.ULt(myLocB, winBlocks)
			myGlob := kb.IAdd(minBlk, myLocB)
			myEffB := kb.Select(useRing, kb.UMod(myGlob, ringSafe), myGlob)
			mySafeB := kb.Select(myValid, myEffB, kb.C0)
			myKSc := kb.Select(myValid, kb.LoadF32(poolAddr, kb.IAdd(kb.IMul(mySafeB, c36), kb.C32)), kb.CF0)

			kb.WorkgroupBarrier()

			emitOut := func(ti, rawSum ir.Val) {
				s := kb.FClamp(kb.FMul(rawSum, myKSc), kb.CF0, cfClampHi)
				gm1 := kb.FMax(s, kb.SubgroupShuffleXor(s, kb.C1))
				gm2 := kb.FMax(gm1, kb.SubgroupShuffleXor(gm1, kb.C2))
				gm := kb.FMax(gm2, kb.SubgroupShuffleXor(gm2, kb.C4))
				sOdd := kb.SubgroupShuffleXor(s, kb.C1)
				p0 := kb.PackHalf2x16(s, sOdd)
				p1 := kb.SubgroupShuffleXor(p0, kb.C2)
				p2 := kb.SubgroupShuffleXor(p0, kb.C4)
				p3 := kb.SubgroupShuffleXor(p0, c6)
				g := kb.IAdd(waveGrp0, kb.Shr(bInWave, kb.C3))
				kb.If(kb.LogAnd(isGrpHead, kb.ULt(g, nGroups)), func() {
					outIdx := kb.IAdd(kb.IMul(ti, nGroups), g)
					kb.StoreF32(gmAddr, outIdx, gm)
					kb.StoreVec4U32(scAddr, outIdx, kb.ConstructVec4U32(p0, p1, p2, p3))
				})
			}

			kb.IfElse(kb.IEq(T, kb.C1), func() {
				for h := 0; h < 4; h++ {
					kb.StoreLocal(vAcc[h], kb.CF0)
				}
				kb.ForU32(kb.C0, kb.C16, kb.C1, func(step ir.Val) {
					w := kb.IAdd(halfOff, step)
					kw := kb.LoadShared(smemK, kb.IAdd(bRowBase, kb.BitXor(w, bInWave)))
					k0 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C0, kb.C8))
					k1 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C8, kb.C8))
					k2 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C16, kb.C8))
					k3 := kb.S32ToF32(kb.BitFieldSExtract(kw, c24, kb.C8))
					for h := uint32(0); h < 4; h++ {
						q4 := kb.LoadVec4F32(qAddr, kb.IAdd(kb.U32(h*32), w))
						a := kb.FMA(kb.Extract(q4, 0), k0, kb.LoadLocal(vAcc[h]))
						a = kb.FMA(kb.Extract(q4, 1), k1, a)
						a = kb.FMA(kb.Extract(q4, 2), k2, a)
						kb.StoreLocal(vAcc[h], kb.FMA(kb.Extract(q4, 3), k3, a))
					}
				})
				sum := kb.CF0
				for h := 0; h < 4; h++ {
					a := kb.LoadLocal(vAcc[h])
					full := kb.FAdd(a, kb.SubgroupShuffleXor(a, kb.C16))
					sum = kb.FAdd(sum, kb.FMax(full, kb.CF0))
				}
				emitOut(kb.C0, sum)
			}, func() {
				kb.ForU32(kb.C0, T, kb.C4, func(t0 ir.Val) {
					var tIdx [4]ir.Val
					for u := uint32(0); u < 4; u++ {
						tu := kb.IAdd(t0, kb.U32(u))
						tIdx[u] = kb.Select(kb.ULt(tu, T), tu, tLast)
					}
					for i := 0; i < 16; i++ {
						kb.StoreLocal(vAcc[i], kb.CF0)
					}
					kb.ForU32(kb.C0, kb.C16, kb.C1, func(step ir.Val) {
						w := kb.IAdd(halfOff, step)
						kw := kb.LoadShared(smemK, kb.IAdd(bRowBase, kb.BitXor(w, bInWave)))
						k0 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C0, kb.C8))
						k1 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C8, kb.C8))
						k2 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C16, kb.C8))
						k3 := kb.S32ToF32(kb.BitFieldSExtract(kw, c24, kb.C8))
						for u := 0; u < 4; u++ {
							thBase := kb.Shl(tIdx[u], kb.C2)
							for h := uint32(0); h < 4; h++ {
								q4 := kb.LoadVec4F32(qAddr, kb.IAdd(kb.Shl(kb.IAdd(thBase, kb.U32(h)), kb.C5), w))
								idx := u*4 + int(h)
								a := kb.FMA(kb.Extract(q4, 0), k0, kb.LoadLocal(vAcc[idx]))
								a = kb.FMA(kb.Extract(q4, 1), k1, a)
								a = kb.FMA(kb.Extract(q4, 2), k2, a)
								kb.StoreLocal(vAcc[idx], kb.FMA(kb.Extract(q4, 3), k3, a))
							}
						}
					})
					for u := uint32(0); u < 4; u++ {
						tu := kb.IAdd(t0, kb.U32(u))
						kb.If(kb.ULt(tu, T), func() {
							sum := kb.CF0
							for h := 0; h < 4; h++ {
								a := kb.LoadLocal(vAcc[int(u)*4+h])
								full := kb.FAdd(a, kb.SubgroupShuffleXor(a, kb.C16))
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
	return kb.Build()
}

// QSADecodeScorerSDotSpec computes symmetric-S8 Q x S8 K Decode QSA block scores using hardware v_dot4_i32_i8.
// Grid = (512, 1, 1), localX = 256.
func QSADecodeScorerSDotSpec() rdna4.KernelSpec {
	return BuildQSADecodeScorerSDotRawSpec()
}

func qsaDecodeScorerSDotIRSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_scorer_sdot", localX, qsaDecScorerArgTypes, qsaDecScorerArgOffs)

	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	waveID := kb.Shr(lid, kb.C5)

	qAddr := kb.ArgU64(0)
	poolAddr := kb.ArgU64(1)
	scAddr := kb.ArgU64(2)
	gmAddr := kb.ArgU64(3)
	liveBPAddr := kb.ArgU64(4)
	pcBasePos := kb.ArgU32(5)
	T := kb.ArgU32(6)
	pcNBlocks := kb.ArgU32(7)
	pcStride := kb.ArgU32(8)
	ringBlocks := kb.ArgU32(9)

	kb.StoreLocal(vBasePos, pcBasePos)
	kb.StoreLocal(vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, kb.U64(0)), func() {
		lb := kb.LoadU32(liveBPAddr, kb.C0)
		kb.StoreLocal(vBasePos, lb)
		kb.StoreLocal(vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos := kb.LoadLocal(vBasePos)
	nBlocks := kb.LoadLocal(vNBlocks)

	useRing := kb.UGt(ringBlocks, kb.C0)
	ringSafe := kb.Select(useRing, ringBlocks, kb.C1)
	resCells := kb.Shl(ringBlocks, kb.C2)
	endPos := kb.IAdd(basePos, T)
	needSlide := kb.LogAnd(useRing, kb.UGt(endPos, resCells))
	slideDiff := kb.Select(needSlide, kb.ISub(endPos, resCells), kb.C0)
	minBlk := kb.Select(needSlide, kb.Shr(kb.IAdd(slideDiff, kb.C3), kb.C2), kb.C0)
	winBlocks := kb.Select(kb.UGt(nBlocks, minBlk), kb.ISub(nBlocks, minBlk), kb.C0)
	nGroups := kb.Shr(kb.IAdd(winBlocks, kb.C7), kb.C3)
	nWgTiles := kb.Shr(kb.IAdd(nGroups, kb.C7), kb.C3)

	c9 := kb.U32(9)
	c24 := kb.U32(24)
	c36 := kb.U32(36)
	c512 := kb.U32(512)
	cfClampHi := kb.F32(65504.0)

	stride := kb.Select(kb.UGt(pcStride, kb.C0), pcStride, c512)
	cChunk := kb.BitAnd(lane, kb.C3)
	cChunkV4 := kb.Shl(cChunk, kb.C1)
	cScOff := kb.IAdd(kb.C32, cChunk)
	blkInWave := kb.Shr(lane, kb.C2)
	isLane0 := kb.IEq(lane, kb.C0)
	tLast := kb.Select(kb.UGt(T, kb.C0), kb.ISub(T, kb.C1), kb.C0)

	kb.If(kb.LogAnd(kb.UGt(T, kb.C0), kb.ULt(wgX, nWgTiles)), func() {
		kb.ForU32(wgX, nWgTiles, stride, func(wgTile ir.Val) {
			waveGrp := kb.IAdd(kb.Shl(wgTile, kb.C3), waveID)
			myLocB := kb.IAdd(kb.Shl(waveGrp, kb.C3), blkInWave)
			myValid := kb.ULt(myLocB, winBlocks)
			myGlob := kb.IAdd(minBlk, myLocB)
			myEffB := kb.Select(useRing, kb.UMod(myGlob, ringSafe), myGlob)
			mySafeB := kb.Select(myValid, myEffB, kb.C0)

			kV4Base := kb.IAdd(kb.IMul(mySafeB, c9), cChunkV4)
			kv0 := kb.LoadVec4U32(poolAddr, kV4Base)
			kv1 := kb.LoadVec4U32(poolAddr, kb.IAdd(kV4Base, kb.C1))
			k0, k1, k2, k3 := kb.Extract(kv0, 0), kb.Extract(kv0, 1), kb.Extract(kv0, 2), kb.Extract(kv0, 3)
			k4, k5, k6, k7 := kb.Extract(kv1, 0), kb.Extract(kv1, 1), kb.Extract(kv1, 2), kb.Extract(kv1, 3)
			myKSc := kb.Select(myValid, kb.LoadF32(poolAddr, kb.IAdd(kb.IMul(mySafeB, c36), kb.C32)), kb.CF0)

			scoreToken := func(ti ir.Val) ir.Val {
				thBase := kb.Shl(ti, kb.C2)
				sum := kb.CF0
				for h := uint32(0); h < 4; h++ {
					th := kb.IAdd(thBase, kb.U32(h))
					qV4Base := kb.IAdd(kb.IMul(th, c9), cChunkV4)
					qv0 := kb.LoadVec4U32(qAddr, qV4Base)
					qv1 := kb.LoadVec4U32(qAddr, kb.IAdd(qV4Base, kb.C1))
					qSc := kb.LoadF32(qAddr, kb.IAdd(kb.IMul(th, c36), cScOff))

					d := kb.SDotPacked4x8(kb.Extract(qv0, 0), k0)
					d = kb.SDotPacked4x8Acc(kb.Extract(qv0, 1), k1, d)
					d = kb.SDotPacked4x8Acc(kb.Extract(qv0, 2), k2, d)
					d = kb.SDotPacked4x8Acc(kb.Extract(qv0, 3), k3, d)
					d = kb.SDotPacked4x8Acc(kb.Extract(qv1, 0), k4, d)
					d = kb.SDotPacked4x8Acc(kb.Extract(qv1, 1), k5, d)
					d = kb.SDotPacked4x8Acc(kb.Extract(qv1, 2), k6, d)
					d = kb.SDotPacked4x8Acc(kb.Extract(qv1, 3), k7, d)

					df := kb.FMul(kb.S32ToF32(d), qSc)
					df = kb.FAdd(df, kb.SubgroupShuffleXor(df, kb.C1))
					df = kb.FAdd(df, kb.SubgroupShuffleXor(df, kb.C2))
					sum = kb.FAdd(sum, kb.FMax(df, kb.CF0))
				}
				return sum
			}

			emitOut := func(ti, rawSum ir.Val) {
				s := kb.FClamp(kb.FMul(rawSum, myKSc), kb.CF0, cfClampHi)
				gm1 := kb.FMax(s, kb.SubgroupShuffleXor(s, kb.C4))
				gm2 := kb.FMax(gm1, kb.SubgroupShuffleXor(gm1, kb.C8))
				gm := kb.FMax(gm2, kb.SubgroupShuffleXor(gm2, kb.C16))
				sOdd := kb.SubgroupShuffleXor(s, kb.C4)
				p0 := kb.PackHalf2x16(s, sOdd)
				p1 := kb.SubgroupShuffleXor(p0, kb.C8)
				p2 := kb.SubgroupShuffleXor(p0, kb.C16)
				p3 := kb.SubgroupShuffleXor(p0, c24)
				kb.If(kb.LogAnd(isLane0, kb.ULt(waveGrp, nGroups)), func() {
					outIdx := kb.IAdd(kb.IMul(ti, nGroups), waveGrp)
					kb.StoreF32(gmAddr, outIdx, gm)
					kb.StoreVec4U32(scAddr, outIdx, kb.ConstructVec4U32(p0, p1, p2, p3))
				})
			}

			kb.IfElse(kb.IEq(T, kb.C1), func() {
				emitOut(kb.C0, scoreToken(kb.C0))
			}, func() {
				kb.ForU32(kb.C0, T, kb.C4, func(t0 ir.Val) {
					for u := uint32(0); u < 4; u++ {
						tu := kb.IAdd(t0, kb.U32(u))
						ti := kb.Select(kb.ULt(tu, T), tu, tLast)
						s := scoreToken(ti)
						kb.If(kb.ULt(tu, T), func() {
							emitOut(tu, s)
						})
					}
				})
			})
		})
	})
	return kb.Build()
}

// QSADecodeTopKPushConst is the shared 96-byte kernarg block for the 3-stage Multi-WG Decode Top-K kernels.
type QSADecodeTopKPushConst struct {
	ScoresAddr       uint64
	GroupMaxAddr     uint64
	HistBufAddr      uint64
	CandBufAddr      uint64
	SelAddr          uint64
	WidthsAddr       uint64
	ChosenBlocksAddr uint64
	LiveBasePosAddr  uint64
	BasePos          uint32
	T                uint32
	NBlocks          uint32
	ResidentCells    uint32
	SelStride        uint32
	TopKBlocks       uint32
	NumPartWGs       uint32
	CandCap          uint32
}

var (
	qsaDecTopKArgTypes = []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	qsaDecTopKArgOffs = []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84, 88, 92}
)

func emitDecodeTopKWindow(kb *KB, vBasePos, vNBlocks ir.LocalVar, t ir.Val) (basePos, tokPos, minBlk, winBlocks, nGroups, tokWinBlocks, nFullGroups, topKB, resCells ir.Val) {
	liveBPAddr := kb.ArgU64(7)
	pcBasePos := kb.ArgU32(8)
	T := kb.ArgU32(9)
	pcNBlocks := kb.ArgU32(10)
	resCells = kb.ArgU32(11)
	topKB = kb.ArgU32(13)

	kb.StoreLocal(vBasePos, pcBasePos)
	kb.StoreLocal(vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, kb.U64(0)), func() {
		lb := kb.LoadU32(liveBPAddr, kb.C0)
		kb.StoreLocal(vBasePos, lb)
		kb.StoreLocal(vNBlocks, kb.Shr(kb.IAdd(lb, T), kb.C2))
	})
	basePos = kb.LoadLocal(vBasePos)
	nBlocks := kb.LoadLocal(vNBlocks)

	useRes := kb.UGt(resCells, kb.C0)
	endPos := kb.IAdd(basePos, T)
	needSlide := kb.LogAnd(useRes, kb.UGt(endPos, resCells))
	slideDiff := kb.Select(needSlide, kb.ISub(endPos, resCells), kb.C0)
	minBlk = kb.Select(needSlide, kb.Shr(kb.IAdd(slideDiff, kb.C3), kb.C2), kb.C0)
	winBlocks = kb.Select(kb.UGt(nBlocks, minBlk), kb.ISub(nBlocks, minBlk), kb.C0)
	nGroups = kb.Shr(kb.IAdd(winBlocks, kb.C7), kb.C3)

	tokPos = kb.IAdd(basePos, t)
	tokEndBlk := kb.Shr(kb.IAdd(tokPos, kb.C1), kb.C2)
	tokRaw := kb.Select(kb.UGt(tokEndBlk, minBlk), kb.ISub(tokEndBlk, minBlk), kb.C0)
	tokWinBlocks = kb.Select(kb.UGt(tokRaw, winBlocks), winBlocks, tokRaw)
	nFullGroups = kb.Shr(tokWinBlocks, kb.C3)
	return
}

func emitFindThresh2048(kb *KB, vAcc, vFound ir.LocalVar, smemHist, smemRed, smemCtrl ir.SharedArray, lid, lane, subID, targetK ir.Val) {
	c2047 := kb.U32(2047)
	revBase := kb.Shl(lid, kb.C3)
	cSum := kb.C0
	for k := uint32(0); k < 8; k++ {
		bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.U32(k)))
		cSum = kb.IAdd(cSum, kb.LoadShared(smemHist, bkt))
	}
	kb.StoreShared(smemRed, lid, cSum)
	wSum := kb.SubgroupUAdd(cSum)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreShared(smemCtrl, kb.IAdd(kb.C8, subID), wSum)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreShared(smemCtrl, kb.C0, kb.C0)
		kb.StoreShared(smemCtrl, kb.C1, kb.C0)
		kb.StoreShared(smemCtrl, kb.C2, targetK)
		kb.StoreLocal(vAcc, kb.C0)
		kb.StoreLocal(vFound, kb.C0)
		kb.ForU32(kb.C0, kb.C8, kb.C1, func(w ir.Val) {
			kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
				ws := kb.LoadShared(smemCtrl, kb.IAdd(kb.C8, w))
				cur := kb.LoadLocal(vAcc)
				nxt := kb.IAdd(cur, ws)
				kb.IfElse(kb.UGe(nxt, targetK), func() {
					wBase := kb.Shl(w, kb.C5)
					kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci ir.Val) {
						kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
							chIdx := kb.IAdd(wBase, ci)
							cs := kb.LoadShared(smemRed, chIdx)
							cCur := kb.LoadLocal(vAcc)
							cNxt := kb.IAdd(cCur, cs)
							kb.IfElse(kb.UGe(cNxt, targetK), func() {
								chRevBase := kb.Shl(chIdx, kb.C3)
								kb.ForU32(kb.C0, kb.C8, kb.C1, func(k ir.Val) {
									kb.If(kb.IEq(kb.LoadLocal(vFound), kb.C0), func() {
										bkt := kb.ISub(c2047, kb.IAdd(chRevBase, k))
										cnt := kb.LoadShared(smemHist, bkt)
										bCur := kb.LoadLocal(vAcc)
										bNxt := kb.IAdd(bCur, cnt)
										kb.If(kb.UGe(bNxt, targetK), func() {
											kb.StoreShared(smemCtrl, kb.C0, bkt)
											kb.StoreShared(smemCtrl, kb.C1, bCur)
											kb.StoreShared(smemCtrl, kb.C2, kb.ISub(targetK, bCur))
											kb.StoreLocal(vFound, kb.C1)
										})
										kb.StoreLocal(vAcc, bNxt)
									})
								})
							}, func() {
								kb.StoreLocal(vAcc, cNxt)
							})
						})
					})
				}, func() {
					kb.StoreLocal(vAcc, nxt)
				})
			})
		})
	})
	kb.WorkgroupBarrier()
}

// QSADecodeTopKHistSpec (Stage 1 of Multi-WG Exact FP16 Top-K). Grid = (64, T, 1), localX = 256.
func QSADecodeTopKHistSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_topk_hist", localX, qsaDecTopKArgTypes, qsaDecTopKArgOffs)
	smemHist := kb.DeclareSharedU32(2048)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)

	wgX := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	T := kb.ArgU32(9)
	kb.If(kb.ULt(t, T), func() {
		_, _, _, _, nGroups, tokWinBlocks, nFullGroups, topKB, _ := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		kb.If(kb.LogAnd(kb.UGt(tokWinBlocks, topKB), kb.UGe(nFullGroups, topKB)), func() {
			gmAddr := kb.ArgU64(1)
			histAddr := kb.ArgU64(2)
			numPart := kb.ArgU32(14)

			c256 := kb.U32(256)
			c2048 := kb.U32(2048)
			c2052 := kb.U32(2052)
			c7FFF := kb.U32(0x7FFF)
			cfClampHi := kb.F32(65504.0)

			kb.ForU32(lid, c2048, c256, func(i ir.Val) {
				kb.StoreShared(smemHist, i, kb.C0)
			})
			kb.WorkgroupBarrier()

			gmBase := kb.IMul(t, nGroups)
			startG := kb.IAdd(kb.Shl(wgX, kb.C8), lid)
			strideG := kb.Shl(numPart, kb.C8)
			kb.ForU32(startG, nFullGroups, strideG, func(g ir.Val) {
				gm := kb.FClamp(kb.LoadF32(gmAddr, kb.IAdd(gmBase, g)), kb.CF0, cfClampHi)
				bkt := kb.Shr(kb.BitAnd(kb.F32ToFP16Bits(gm), c7FFF), kb.C4)
				_ = kb.AtomicAddSharedU32(smemHist, bkt, kb.C1)
			})
			kb.WorkgroupBarrier()

			histBase := kb.IMul(t, c2052)
			kb.ForU32(lid, c2048, c256, func(b ir.Val) {
				c := kb.LoadShared(smemHist, b)
				kb.If(kb.UGt(c, kb.C0), func() {
					_ = kb.AtomicAddGlobalU32(histAddr, kb.IAdd(histBase, b), c, ir.MemDeviceScope)
				})
			})
		})
	})
	return kb.Build()
}

// QSADecodeTopKFilterSpec (Stage 2 of Multi-WG Exact FP16 Top-K). Grid = (64, T, 1), localX = 256.
func QSADecodeTopKFilterSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_topk_filter", localX, qsaDecTopKArgTypes, qsaDecTopKArgOffs)
	smemHist := kb.DeclareSharedU32(2048)
	smemRed := kb.DeclareSharedU32(256)
	smemCtrl := kb.DeclareSharedU32(16)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)
	vAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)

	wgX := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	T := kb.ArgU32(9)

	kb.If(kb.ULt(t, T), func() {
		_, _, _, _, nGroups, tokWinBlocks, nFullGroups, topKB, _ := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		kb.If(kb.UGt(tokWinBlocks, topKB), func() {
			scAddr := kb.ArgU64(0)
			gmAddr := kb.ArgU64(1)
			histAddr := kb.ArgU64(2)
			candAddr := kb.ArgU64(3)
			numPart := kb.ArgU32(14)
			candCap := kb.ArgU32(15)

			c256 := kb.U32(256)
			c2048 := kb.U32(2048)
			c2050 := kb.U32(2050)
			c2052 := kb.U32(2052)
			c7FFF := kb.U32(0x7FFF)
			cfClampHi := kb.F32(65504.0)

			histBase := kb.IMul(t, c2052)
			kb.IfElse(kb.UGe(nFullGroups, topKB), func() {
				kb.ForU32(lid, c2048, c256, func(b ir.Val) {
					kb.StoreShared(smemHist, b, kb.LoadU32(histAddr, kb.IAdd(histBase, b)))
				})
				kb.WorkgroupBarrier()
				emitFindThresh2048(kb, vAcc, vFound, smemHist, smemRed, smemCtrl, lid, lane, subID, topKB)
			}, func() {
				kb.If(kb.IEq(lid, kb.C0), func() {
					kb.StoreShared(smemCtrl, kb.C0, kb.C0)
				})
				kb.WorkgroupBarrier()
			})
			gmFloorBkt := kb.LoadShared(smemCtrl, kb.C0)

			gmBase := kb.IMul(t, nGroups)
			nValidGroups := kb.Shr(kb.IAdd(tokWinBlocks, kb.C7), kb.C3)
			candBase := kb.IMul(t, kb.Shl(candCap, kb.C1))
			cntIdx := kb.IAdd(histBase, c2048)
			ovfIdx := kb.IAdd(histBase, c2050)

			startG := kb.IAdd(kb.Shl(wgX, kb.C8), lid)
			strideG := kb.Shl(numPart, kb.C8)
			kb.ForU32(startG, nValidGroups, strideG, func(g ir.Val) {
				gm := kb.FClamp(kb.LoadF32(gmAddr, kb.IAdd(gmBase, g)), kb.CF0, cfClampHi)
				gmBkt := kb.Shr(kb.BitAnd(kb.F32ToFP16Bits(gm), c7FFF), kb.C4)
				hit := kb.LogOr(kb.UGe(gmBkt, gmFloorBkt), kb.IEq(g, nFullGroups))
				kb.If(hit, func() {
					sv4 := kb.LoadVec4U32NT(scAddr, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					var f16Arr [8]ir.Val
					var passArr [8]ir.Val
					passCnt := kb.C0
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(sv4, wi)
						f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, c7FFF))
						f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
						f16Arr[wi*2+0] = f0
						f16Arr[wi*2+1] = f1
					}
					for j := uint32(0); j < 8; j++ {
						locB := kb.IAdd(bStart, kb.U32(j))
						ok := kb.LogAnd(kb.ULt(locB, tokWinBlocks), kb.UGe(kb.Shr(f16Arr[j], kb.C4), gmFloorBkt))
						passArr[j] = ok
						passCnt = kb.IAdd(passCnt, kb.Select(ok, kb.C1, kb.C0))
					}
					kb.If(kb.UGt(passCnt, kb.C0), func() {
						curSlot := kb.AtomicAddGlobalU32(histAddr, cntIdx, passCnt, ir.MemDeviceScope)
						for j := uint32(0); j < 8; j++ {
							locB := kb.IAdd(bStart, kb.U32(j))
							kb.If(passArr[j], func() {
								kb.IfElse(kb.ULt(curSlot, candCap), func() {
									dst := kb.IAdd(candBase, kb.Shl(curSlot, kb.C1))
									kb.StoreU32(candAddr, dst, f16Arr[j])
									kb.StoreU32(candAddr, kb.IAdd(dst, kb.C1), locB)
								}, func() {
									kb.StoreU32(histAddr, ovfIdx, kb.C1)
								})
							})
							curSlot = kb.IAdd(curSlot, kb.Select(passArr[j], kb.C1, kb.C0))
						}
					})
				})
			})
		})
	})
	return kb.Build()
}

// QSADecodeTopKFinishSpec (Stage 3 of Multi-WG Exact FP16 Top-K). Grid = (T, 1, 1), localX = 256.
func QSADecodeTopKFinishSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_topk_finish", localX, qsaDecTopKArgTypes, qsaDecTopKArgOffs)

	smemHist := kb.DeclareSharedU32(2048)
	smemRed := kb.DeclareSharedU32(256)
	smemCtrl := kb.DeclareSharedU32(16)
	smemSubHist := kb.DeclareSharedU32(16)
	smemChosen := kb.DeclareSharedU32(512)

	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)
	vAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)
	vSubAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vSubFound := kb.DeclareLocal(ir.TU32, kb.C0)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	T := kb.ArgU32(9)

	kb.If(kb.ULt(t, T), func() {
		_, tokPos, minBlk, _, nGroups, tokWinBlocks, _, topKB, resCells := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		scAddr := kb.ArgU64(0)
		histAddr := kb.ArgU64(2)
		candAddr := kb.ArgU64(3)
		selAddr := kb.ArgU64(4)
		widthsAddr := kb.ArgU64(5)
		chosenAddr := kb.ArgU64(6)
		selStride := kb.ArgU32(12)
		candCap := kb.ArgU32(15)

		cU64Zero := kb.U64(0)
		c15 := kb.U32(15)
		c256 := kb.U32(256)
		c512 := kb.U32(512)
		c2048 := kb.U32(2048)
		c2050 := kb.U32(2050)
		c2052 := kb.U32(2052)
		c7FFF := kb.U32(0x7FFF)

		useRes := kb.UGt(resCells, kb.C0)
		resSafe := kb.Select(useRes, resCells, kb.C1)
		selBase := kb.IMul(t, selStride)

		kb.IfElse(kb.LogNot(kb.UGt(tokWinBlocks, topKB)), func() {
			startCell := kb.Shl(minBlk, kb.C2)
			totalCells := kb.IAdd(kb.ISub(tokPos, startCell), kb.C1)
			kb.ForU32(lid, totalCells, c256, func(i ir.Val) {
				cell := kb.IAdd(startCell, i)
				phys := kb.Select(useRes, kb.UMod(cell, resSafe), cell)
				kb.StoreU32(selAddr, kb.IAdd(selBase, i), phys)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsAddr, t, totalCells)
			})
			kb.If(kb.INeU64(chosenAddr, cU64Zero), func() {
				chBase := kb.IMul(t, topKB)
				kb.ForU32(lid, topKB, c256, func(i ir.Val) {
					v := kb.Select(kb.ULt(i, tokWinBlocks), kb.IAdd(minBlk, i), kb.U32(0xFFFFFFFF))
					kb.StoreU32(chosenAddr, kb.IAdd(chBase, i), v)
				})
			})
		}, func() {
			histBase := kb.IMul(t, c2052)
			candCnt := kb.LoadU32(histAddr, kb.IAdd(histBase, c2048))
			ovfFlag := kb.LoadU32(histAddr, kb.IAdd(histBase, c2050))
			useFastCand := kb.LogAnd(kb.IEq(ovfFlag, kb.C0), kb.LogAnd(kb.UGe(candCnt, topKB), kb.LogNot(kb.UGt(candCnt, candCap))))

			kb.ForU32(lid, c2048, c256, func(i ir.Val) {
				kb.StoreShared(smemHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, kb.C16), func() {
				kb.StoreShared(smemSubHist, lid, kb.C0)
				kb.StoreShared(smemCtrl, lid, kb.C0)
			})
			kb.WorkgroupBarrier()

			candBase := kb.IMul(t, kb.Shl(candCap, kb.C1))
			gmBase := kb.IMul(t, nGroups)
			nValidGroups := kb.Shr(kb.IAdd(tokWinBlocks, kb.C7), kb.C3)

			kb.IfElse(useFastCand, func() {
				kb.ForU32(lid, candCnt, c256, func(i ir.Val) {
					f16 := kb.LoadU32(candAddr, kb.IAdd(candBase, kb.Shl(i, kb.C1)))
					_ = kb.AtomicAddSharedU32(smemHist, kb.Shr(f16, kb.C4), kb.C1)
				})
			}, func() {
				kb.ForU32(lid, nValidGroups, c256, func(g ir.Val) {
					sv4 := kb.LoadVec4U32NT(scAddr, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(sv4, wi)
						f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, c7FFF))
						f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
						kb.If(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2)), tokWinBlocks), func() {
							_ = kb.AtomicAddSharedU32(smemHist, kb.Shr(f0, kb.C4), kb.C1)
						})
						kb.If(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2+1)), tokWinBlocks), func() {
							_ = kb.AtomicAddSharedU32(smemHist, kb.Shr(f1, kb.C4), kb.C1)
						})
					}
				})
			})
			kb.WorkgroupBarrier()

			emitFindThresh2048(kb, vAcc, vFound, smemHist, smemRed, smemCtrl, lid, lane, subID, topKB)
			threshCoarse := kb.LoadShared(smemCtrl, kb.C0)
			strictCoarse := kb.LoadShared(smemCtrl, kb.C1)
			remCoarse := kb.LoadShared(smemCtrl, kb.C2)

			kb.IfElse(useFastCand, func() {
				kb.ForU32(lid, candCnt, c256, func(i ir.Val) {
					f16 := kb.LoadU32(candAddr, kb.IAdd(candBase, kb.Shl(i, kb.C1)))
					kb.If(kb.IEq(kb.Shr(f16, kb.C4), threshCoarse), func() {
						_ = kb.AtomicAddSharedU32(smemSubHist, kb.BitAnd(f16, c15), kb.C1)
					})
				})
			}, func() {
				kb.ForU32(lid, nValidGroups, c256, func(g ir.Val) {
					sv4 := kb.LoadVec4U32NT(scAddr, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(sv4, wi)
						f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, c7FFF))
						f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
						kb.If(kb.LogAnd(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2)), tokWinBlocks), kb.IEq(kb.Shr(f0, kb.C4), threshCoarse)), func() {
							_ = kb.AtomicAddSharedU32(smemSubHist, kb.BitAnd(f0, c15), kb.C1)
						})
						kb.If(kb.LogAnd(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2+1)), tokWinBlocks), kb.IEq(kb.Shr(f1, kb.C4), threshCoarse)), func() {
							_ = kb.AtomicAddSharedU32(smemSubHist, kb.BitAnd(f1, c15), kb.C1)
						})
					}
				})
			})
			kb.WorkgroupBarrier()

			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreLocal(vSubAcc, kb.C0)
				kb.StoreLocal(vSubFound, kb.C0)
				kb.StoreShared(smemCtrl, kb.C3, kb.Shl(threshCoarse, kb.C4))
				kb.StoreShared(smemCtrl, kb.C4, kb.C0)
				kb.StoreShared(smemCtrl, kb.C5, remCoarse)
				kb.StoreShared(smemCtrl, kb.C6, kb.C0)
				kb.ForU32(kb.C0, kb.C16, kb.C1, func(k ir.Val) {
					kb.If(kb.IEq(kb.LoadLocal(vSubFound), kb.C0), func() {
						sb := kb.ISub(c15, k)
						cnt := kb.LoadShared(smemSubHist, sb)
						cur := kb.LoadLocal(vSubAcc)
						nxt := kb.IAdd(cur, cnt)
						kb.If(kb.UGe(nxt, remCoarse), func() {
							kb.StoreShared(smemCtrl, kb.C3, kb.BitOr(kb.Shl(threshCoarse, kb.C4), sb))
							kb.StoreShared(smemCtrl, kb.C5, kb.ISub(remCoarse, cur))
							kb.StoreShared(smemCtrl, kb.C7, kb.IAdd(strictCoarse, cur))
							kb.StoreLocal(vSubFound, kb.C1)
						})
						kb.StoreLocal(vSubAcc, nxt)
					})
				})
			})
			kb.WorkgroupBarrier()

			threshF16 := kb.LoadShared(smemCtrl, kb.C3)
			remTie := kb.LoadShared(smemCtrl, kb.C5)
			tieBase := kb.LoadShared(smemCtrl, kb.C7)

			emitCollect := func(f16, locB ir.Val) {
				kb.IfElse(kb.UGt(f16, threshF16), func() {
					slot := kb.AtomicAddSharedU32(smemCtrl, kb.C4, kb.C1)
					kb.If(kb.ULt(slot, topKB), func() {
						kb.StoreShared(smemChosen, slot, locB)
					})
				}, func() {
					kb.If(kb.IEq(f16, threshF16), func() {
						tSlot := kb.AtomicAddSharedU32(smemCtrl, kb.C6, kb.C1)
						kb.If(kb.ULt(tSlot, remTie), func() {
							slot := kb.IAdd(tieBase, tSlot)
							kb.If(kb.ULt(slot, topKB), func() {
								kb.StoreShared(smemChosen, slot, locB)
							})
						})
					})
				})
			}

			kb.IfElse(useFastCand, func() {
				kb.ForU32(lid, candCnt, c256, func(i ir.Val) {
					off := kb.IAdd(candBase, kb.Shl(i, kb.C1))
					emitCollect(kb.LoadU32(candAddr, off), kb.LoadU32(candAddr, kb.IAdd(off, kb.C1)))
				})
			}, func() {
				kb.ForU32(lid, nValidGroups, c256, func(g ir.Val) {
					sv4 := kb.LoadVec4U32NT(scAddr, kb.IAdd(gmBase, g))
					bStart := kb.Shl(g, kb.C3)
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(sv4, wi)
						f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, c7FFF))
						f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
						b0 := kb.IAdd(bStart, kb.U32(wi*2))
						b1 := kb.IAdd(bStart, kb.U32(wi*2+1))
						kb.If(kb.ULt(b0, tokWinBlocks), func() { emitCollect(f0, b0) })
						kb.If(kb.ULt(b1, tokWinBlocks), func() { emitCollect(f1, b1) })
					}
				})
			})
			kb.WorkgroupBarrier()

			kb.If(kb.IEq(topKB, c512), func() {
				for stage := uint32(1); stage <= 9; stage++ {
					cK := kb.U32(uint32(1) << stage)
					for sub := stage; sub >= 1; sub-- {
						jVal := uint32(1) << (sub - 1)
						cJ := kb.U32(jVal)
						low := kb.BitAnd(lid, kb.U32(jVal-1))
						high := kb.Shl(kb.Shr(lid, kb.U32(sub-1)), kb.U32(sub))
						idx0 := kb.IAdd(high, low)
						idx1 := kb.IAdd(idx0, cJ)
						asc := kb.IEq(kb.BitAnd(idx0, cK), kb.C0)
						v0 := kb.LoadShared(smemChosen, idx0)
						v1 := kb.LoadShared(smemChosen, idx1)
						swap := kb.Select(asc, kb.UGt(v0, v1), kb.ULt(v0, v1))
						kb.StoreShared(smemChosen, idx0, kb.Select(swap, v1, v0))
						kb.StoreShared(smemChosen, idx1, kb.Select(swap, v0, v1))
						kb.WorkgroupBarrier()
					}
				}
			})

			kb.ForU32(lid, topKB, c256, func(i ir.Val) {
				bGlob := kb.IAdd(minBlk, kb.LoadShared(smemChosen, i))
				cell0 := kb.Shl(bGlob, kb.C2)
				out0 := kb.IAdd(selBase, kb.Shl(i, kb.C2))
				for j := uint32(0); j < 4; j++ {
					cell := kb.IAdd(cell0, kb.U32(j))
					phys := kb.Select(useRes, kb.UMod(cell, resSafe), cell)
					kb.StoreU32(selAddr, kb.IAdd(out0, kb.U32(j)), phys)
				}
				kb.If(kb.INeU64(chosenAddr, cU64Zero), func() {
					kb.StoreU32(chosenAddr, kb.IAdd(kb.IMul(t, topKB), i), bGlob)
				})
			})

			tailStart := kb.Shl(kb.IAdd(minBlk, tokWinBlocks), kb.C2)
			tailCnt := kb.Select(kb.LogNot(kb.UGt(tailStart, tokPos)), kb.IAdd(kb.ISub(tokPos, tailStart), kb.C1), kb.C0)
			topCells := kb.Shl(topKB, kb.C2)
			kb.If(kb.ULt(lid, tailCnt), func() {
				cell := kb.IAdd(tailStart, lid)
				phys := kb.Select(useRes, kb.UMod(cell, resSafe), cell)
				kb.StoreU32(selAddr, kb.IAdd(selBase, kb.IAdd(topCells, lid)), phys)
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsAddr, t, kb.IAdd(topCells, tailCnt))
			})
		})
	})
	return kb.Build()
}
