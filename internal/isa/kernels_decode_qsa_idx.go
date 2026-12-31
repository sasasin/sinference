package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QSADecodeIdxNormQPushConst is the 80-byte kernarg block for QSADecodeIdxNormQSpec.
type QSADecodeIdxNormQPushConst struct {
	QAddr           uint64 // [T, 4, 128] f32
	NormWAddr       uint64 // [128] f32
	RoPEInvFreqAddr uint64 // [32] f32 YaRN inv_freq
	LiveBasePosAddr uint64 // optional [1] u32 live basePos
	Pos3DAddr       uint64 // optional [T*3] u32 3D M-RoPE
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
	b := newQSADecodeIdxNormQBuilder(kb)
	kb.If(kb.ULt(b.t, b.tokCount), b.emit)
	return kb.Build()
}

type qsaDecodeIdxNormQBuilder struct {
	kb                 *KB
	vBasePos, vRopePos ir.LocalVar
	t, lid, lane, h    ir.Val
	tokCount           ir.Val
}

func newQSADecodeIdxNormQBuilder(kb *KB) *qsaDecodeIdxNormQBuilder {
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	return &qsaDecodeIdxNormQBuilder{
		kb: kb, vBasePos: vBasePos, vRopePos: vRopePos,
		t: t, lid: lid, lane: lane, h: kb.Shr(lid, kb.C5), tokCount: kb.ArgU32(6),
	}
}

func (b *qsaDecodeIdxNormQBuilder) emit() {
	kb := b.kb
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
	kb.StoreLocal(b.vBasePos, pcBasePos)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		kb.StoreLocal(b.vBasePos, kb.LoadU32(liveBPAddr, kb.C0))
	})
	basePos := kb.LoadLocal(b.vBasePos)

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

	qBase := kb.IAdd(kb.IMul(b.t, c512), kb.IMul(b.h, c128))
	d0, d1, d2, d3 := b.lane, kb.IAdd(b.lane, kb.C32), kb.IAdd(b.lane, c64), kb.IAdd(b.lane, c96)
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

	pos := kb.IAdd(basePos, b.t)
	freq := kb.LoadF32(invFreqAddr, b.lane)
	mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
	ropePos := emitMRoPEPos(kb, b.vRopePos, pos3DAddr, b.t, b.lane, pos)
	theta := kb.FMul(kb.U32ToF32(ropePos), freq)
	cRaw, sRaw := emitCosSinHighPrec(kb, theta)
	cv, sv := kb.FMul(cRaw, mscale), kb.FMul(sRaw, mscale)

	r0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
	r1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
	kb.StoreF32(qAddr, kb.IAdd(qBase, d0), r0)
	kb.StoreF32(qAddr, kb.IAdd(qBase, d1), r1)
	kb.StoreF32(qAddr, kb.IAdd(qBase, d2), x2)
	kb.StoreF32(qAddr, kb.IAdd(qBase, d3), x3)

	b.emitQuantS8(qs8Addr, cU64Zero, qsaIdxNormQConsts{c24: c24, c36: c36, cFF: cFF, cf127: cf127, cfNeg127: cfNeg127, cfInv127: cfInv127, cfTiny: cfTiny}, [4]ir.Val{r0, r1, x2, x3})

	kb.If(kb.INeU64(histZeroAddr, cU64Zero), func() {
		hzBase := kb.IMul(b.t, c2052)
		kb.ForU32(b.lid, c2052, c128, func(i ir.Val) {
			kb.StoreU32(histZeroAddr, kb.IAdd(hzBase, i), kb.C0)
		})
	})
}

type qsaIdxNormQConsts struct {
	c24, c36, cFF, cf127, cfNeg127, cfInv127, cfTiny ir.Val
}

func (b *qsaDecodeIdxNormQBuilder) emitQuantS8(qs8Addr, cU64Zero ir.Val, c qsaIdxNormQConsts, vals [4]ir.Val) {
	kb := b.kb
	kb.If(kb.INeU64(qs8Addr, cU64Zero), func() {
		dstBase := kb.IMul(kb.IAdd(kb.Shl(b.t, kb.C2), b.h), c.c36)
		quantPack32 := func(vf ir.Val) (ir.Val, ir.Val) {
			maxAbs := kb.SubgroupFMax(kb.FAbs(vf))
			sc := kb.FMul(maxAbs, c.cfInv127)
			invSc := kb.Select(kb.FGt(maxAbs, c.cfTiny), kb.FDiv(c.cf127, maxAbs), kb.CF0)
			s := kb.F32ToClampedS8(kb.FMul(vf, invSc), c.cfNeg127, c.cf127)
			b0 := kb.BitAnd(kb.BitcastU32(s), c.cFF)
			pk := kb.BitOr(
				kb.BitOr(b0, kb.Shl(kb.SubgroupShuffleXor(b0, kb.C1), kb.C8)),
				kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(b0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(b0, kb.C3), c.c24)),
			)
			return pk, sc
		}
		p0, sc0 := quantPack32(vals[0])
		p1, sc1 := quantPack32(vals[1])
		p2, sc2 := quantPack32(vals[2])
		p3, sc3 := quantPack32(vals[3])
		kb.If(kb.IEq(b.lane, kb.C0), func() {
			kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.C32), sc0)
			kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.U32(33)), sc1)
			kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.U32(34)), sc2)
			kb.StoreF32(qs8Addr, kb.IAdd(dstBase, kb.U32(35)), sc3)
		})
		kb.If(kb.IEq(kb.BitAnd(b.lane, kb.C3), kb.C0), func() {
			qLane := kb.Shr(b.lane, kb.C2)
			kb.StoreU32(qs8Addr, kb.IAdd(dstBase, qLane), p0)
			kb.StoreU32(qs8Addr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C8)), p1)
			kb.StoreU32(qs8Addr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C16)), p2)
			kb.StoreU32(qs8Addr, kb.IAdd(dstBase, kb.IAdd(qLane, c.c24)), p3)
		})
	})
}

// QSADecodePoolTailPushConst is the 72-byte kernarg block for QSADecodePoolTailS8Spec.
type QSADecodePoolTailPushConst struct {
	TailKAddr       uint64 // [3, 128] f32
	CurKAddr        uint64 // [T, 128] f32
	NormWAddr       uint64 // [128] f32
	DstS8Addr       uint64 // [capBlocks, 36] u32
	RoPEInvFreqAddr uint64 // [32] f32
	LiveBasePosAddr uint64 // optional [1] u32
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
	for j := range 4 {
		vSum[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}
	wgX := kb.WGIdX()
	lane := kb.SubLane()
	liveBPAddr := kb.ArgU64(5)
	pcBasePos := kb.ArgU32(6)
	tokCount := kb.ArgU32(7)
	cU64Zero := kb.U64(0)
	kb.StoreLocal(vBasePos, pcBasePos)
	kb.If(kb.INeU64(liveBPAddr, cU64Zero), func() {
		kb.StoreLocal(vBasePos, kb.LoadU32(liveBPAddr, kb.C0))
	})
	basePos := kb.LoadLocal(vBasePos)
	oldBlocks := kb.Shr(basePos, kb.C2)
	newBlocks := kb.Shr(kb.IAdd(basePos, tokCount), kb.C2)
	blk := kb.IAdd(oldBlocks, wgX)
	kb.If(kb.ULt(blk, newBlocks), func() {
		emitQSADecodePoolTailBody(kb, vSum, lane, basePos, blk)
	})
	return kb.Build()
}

func emitQSADecodePoolTailBody(kb *KB, vSum [4]ir.LocalVar, lane, basePos, blk ir.Val) {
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
	blkStartPos := kb.Shl(blk, kb.C2)
	for j := range uint32(4) {
		p := kb.IAdd(blkStartPos, kb.U32(j))
		kb.IfElse(kb.ULt(p, basePos), func() {
			rowOff := kb.IMul(kb.BitAnd(p, kb.C3), c128)
			for k := range 4 {
				kb.StoreLocal(vSum[k], kb.FAdd(kb.LoadLocal(vSum[k]), kb.LoadF32(tailAddr, kb.IAdd(rowOff, ds[k]))))
			}
		}, func() {
			rowOff := kb.IMul(kb.ISub(p, basePos), c128)
			for k := range 4 {
				kb.StoreLocal(vSum[k], kb.FAdd(kb.LoadLocal(vSum[k]), kb.LoadF32(curAddr, kb.IAdd(rowOff, ds[k]))))
			}
		})
	}
	var m [4]ir.Val
	for k := range 4 {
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
	cv, sv := kb.FMul(cRaw, mscale), kb.FMul(sRaw, mscale)
	r0 := kb.FSub(kb.FMul(x0, cv), kb.FMul(x1, sv))
	r1 := kb.FAdd(kb.FMul(x0, sv), kb.FMul(x1, cv))
	maxAbs := kb.SubgroupFMax(kb.FMax(kb.FMax(kb.FAbs(r0), kb.FAbs(r1)), kb.FMax(kb.FAbs(x2), kb.FAbs(x3))))
	sc := kb.FMul(maxAbs, cfInv127)
	invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
	useRing := kb.UGt(ringBlocks, kb.C0)
	ringSafe := kb.Select(useRing, ringBlocks, kb.C1)
	dstBlk := kb.Select(useRing, kb.UMod(blk, ringSafe), blk)
	dstBase := kb.IMul(dstBlk, c36)
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(dstAddr, kb.IAdd(dstBase, kb.C32), sc) })
	packLane4 := func(vf ir.Val) ir.Val {
		s := kb.F32ToClampedS8(kb.FMul(vf, invSc), cfNeg127, cf127)
		b0 := kb.BitAnd(kb.BitcastU32(s), cFF)
		return kb.BitOr(
			kb.BitOr(b0, kb.Shl(kb.SubgroupShuffleXor(b0, kb.C1), kb.C8)),
			kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(b0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(b0, kb.C3), c24)),
		)
	}
	p0, p1, p2, p3 := packLane4(r0), packLane4(r1), packLane4(x2), packLane4(x3)
	kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
		qLane := kb.Shr(lane, kb.C2)
		kb.StoreU32(dstAddr, kb.IAdd(dstBase, qLane), p0)
		kb.StoreU32(dstAddr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C8)), p1)
		kb.StoreU32(dstAddr, kb.IAdd(dstBase, kb.IAdd(qLane, kb.C16)), p2)
		kb.StoreU32(dstAddr, kb.IAdd(dstBase, kb.IAdd(qLane, c24)), p3)
	})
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
	b := newQSADecodeScorerS8Builder(kb)
	b.emit()
	return kb.Build()
}

type qsaDecodeScorerS8Builder struct {
	kb                                      *KB
	smemK                                   ir.SharedArray
	vAcc                                    [16]ir.LocalVar
	wgX, lane, waveID                       ir.Val
	qAddr, poolAddr, scAddr, gmAddr         ir.Val
	tokCount, useRing, ringSafe             ir.Val
	minBlk, winBlocks, nGroups, nWgTiles    ir.Val
	c6, c24, c36, cfClampHi, stride         ir.Val
	waveLdsBase, bInWave, halfOff, bRowBase ir.Val
	isGrpHead, tLast                        ir.Val
}

func newQSADecodeScorerS8Builder(kb *KB) *qsaDecodeScorerS8Builder {
	smemK := kb.DeclareSharedU32(8 * 16 * 32)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)
	var vAcc [16]ir.LocalVar
	for i := range 16 {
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
	tokCount := kb.ArgU32(6)
	pcNBlocks := kb.ArgU32(7)
	pcStride := kb.ArgU32(8)
	ringBlocks := kb.ArgU32(9)

	kb.StoreLocal(vBasePos, pcBasePos)
	kb.StoreLocal(vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, kb.U64(0)), func() {
		lb := kb.LoadU32(liveBPAddr, kb.C0)
		kb.StoreLocal(vBasePos, lb)
		kb.StoreLocal(vNBlocks, kb.Shr(kb.IAdd(lb, tokCount), kb.C2))
	})
	basePos := kb.LoadLocal(vBasePos)
	nBlocks := kb.LoadLocal(vNBlocks)

	useRing := kb.UGt(ringBlocks, kb.C0)
	ringSafe := kb.Select(useRing, ringBlocks, kb.C1)
	resCells := kb.Shl(ringBlocks, kb.C2)
	endPos := kb.IAdd(basePos, tokCount)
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
	return &qsaDecodeScorerS8Builder{
		kb: kb, smemK: smemK, vAcc: vAcc,
		wgX: wgX, lane: lane, waveID: waveID,
		qAddr: qAddr, poolAddr: poolAddr, scAddr: scAddr, gmAddr: gmAddr,
		tokCount: tokCount, useRing: useRing, ringSafe: ringSafe,
		minBlk: minBlk, winBlocks: winBlocks, nGroups: nGroups, nWgTiles: nWgTiles,
		c6: c6, c24: c24, c36: c36, cfClampHi: cfClampHi, stride: stride,
		waveLdsBase: waveLdsBase, bInWave: bInWave,
		halfOff:   kb.BitAnd(lane, kb.C16),
		bRowBase:  kb.IAdd(waveLdsBase, kb.Shl(bInWave, kb.C5)),
		isGrpHead: kb.LogAnd(kb.ULt(lane, kb.C16), kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)),
		tLast:     kb.Select(kb.UGt(tokCount, kb.C0), kb.ISub(tokCount, kb.C1), kb.C0),
	}
}

func (b *qsaDecodeScorerS8Builder) emit() {
	kb := b.kb
	kb.If(kb.LogAnd(kb.UGt(b.tokCount, kb.C0), kb.ULt(b.wgX, b.nWgTiles)), func() {
		kb.ForU32(b.wgX, b.nWgTiles, b.stride, b.emitTile)
	})
}

func (b *qsaDecodeScorerS8Builder) emitTile(wgTile ir.Val) {
	kb := b.kb
	waveBlk0 := kb.IAdd(kb.Shl(wgTile, kb.C7), kb.Shl(b.waveID, kb.C4))
	waveGrp0 := kb.IAdd(kb.Shl(wgTile, kb.C4), kb.Shl(b.waveID, kb.C1))
	kb.ForU32(kb.C0, kb.C16, kb.C4, func(j ir.Val) {
		var vals [4]ir.Val
		for u := range uint32(4) {
			jj := kb.IAdd(j, kb.U32(u))
			locB := kb.IAdd(waveBlk0, jj)
			valid := kb.ULt(locB, b.winBlocks)
			bGlob := kb.IAdd(b.minBlk, locB)
			effB := kb.Select(b.useRing, kb.UMod(bGlob, b.ringSafe), bGlob)
			safeB := kb.Select(valid, effB, kb.C0)
			vals[u] = kb.Select(valid, kb.LoadU32(b.poolAddr, kb.IAdd(kb.IMul(safeB, b.c36), b.lane)), kb.C0)
		}
		for u := range uint32(4) {
			jj := kb.IAdd(j, kb.U32(u))
			kb.StoreShared(b.smemK, kb.IAdd(b.waveLdsBase, kb.IAdd(kb.Shl(jj, kb.C5), kb.BitXor(b.lane, jj))), vals[u])
		}
	})
	myLocB := kb.IAdd(waveBlk0, b.bInWave)
	myValid := kb.ULt(myLocB, b.winBlocks)
	myGlob := kb.IAdd(b.minBlk, myLocB)
	myEffB := kb.Select(b.useRing, kb.UMod(myGlob, b.ringSafe), myGlob)
	mySafeB := kb.Select(myValid, myEffB, kb.C0)
	myKSc := kb.Select(myValid, kb.LoadF32(b.poolAddr, kb.IAdd(kb.IMul(mySafeB, b.c36), kb.C32)), kb.CF0)
	kb.WorkgroupBarrier()

	emitOut := func(ti, rawSum ir.Val) {
		s := kb.FClamp(kb.FMul(rawSum, myKSc), kb.CF0, b.cfClampHi)
		gm1 := kb.FMax(s, kb.SubgroupShuffleXor(s, kb.C1))
		gm2 := kb.FMax(gm1, kb.SubgroupShuffleXor(gm1, kb.C2))
		gm := kb.FMax(gm2, kb.SubgroupShuffleXor(gm2, kb.C4))
		p0 := kb.PackHalf2x16(s, kb.SubgroupShuffleXor(s, kb.C1))
		p1 := kb.SubgroupShuffleXor(p0, kb.C2)
		p2 := kb.SubgroupShuffleXor(p0, kb.C4)
		p3 := kb.SubgroupShuffleXor(p0, b.c6)
		g := kb.IAdd(waveGrp0, kb.Shr(b.bInWave, kb.C3))
		kb.If(kb.LogAnd(b.isGrpHead, kb.ULt(g, b.nGroups)), func() {
			outIdx := kb.IAdd(kb.IMul(ti, b.nGroups), g)
			kb.StoreF32(b.gmAddr, outIdx, gm)
			kb.StoreVec4U32(b.scAddr, outIdx, kb.ConstructVec4U32(p0, p1, p2, p3))
		})
	}
	kb.IfElse(kb.IEq(b.tokCount, kb.C1), func() {
		b.emitTileT1(emitOut)
	}, func() {
		b.emitTileBatch(emitOut)
	})
	kb.WorkgroupBarrier()
}

func (b *qsaDecodeScorerS8Builder) emitTileT1(emitOut func(ti, rawSum ir.Val)) {
	kb := b.kb
	for h := range 4 {
		kb.StoreLocal(b.vAcc[h], kb.CF0)
	}
	kb.ForU32(kb.C0, kb.C16, kb.C1, func(step ir.Val) {
		w := kb.IAdd(b.halfOff, step)
		kw := kb.LoadShared(b.smemK, kb.IAdd(b.bRowBase, kb.BitXor(w, b.bInWave)))
		k0 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C0, kb.C8))
		k1 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C8, kb.C8))
		k2 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C16, kb.C8))
		k3 := kb.S32ToF32(kb.BitFieldSExtract(kw, b.c24, kb.C8))
		for h := range uint32(4) {
			q4 := kb.LoadVec4F32(b.qAddr, kb.IAdd(kb.U32(h*32), w))
			a := kb.FMA(kb.Extract(q4, 0), k0, kb.LoadLocal(b.vAcc[h]))
			a = kb.FMA(kb.Extract(q4, 1), k1, a)
			a = kb.FMA(kb.Extract(q4, 2), k2, a)
			kb.StoreLocal(b.vAcc[h], kb.FMA(kb.Extract(q4, 3), k3, a))
		}
	})
	sum := kb.CF0
	for h := range 4 {
		a := kb.LoadLocal(b.vAcc[h])
		sum = kb.FAdd(sum, kb.FMax(kb.FAdd(a, kb.SubgroupShuffleXor(a, kb.C16)), kb.CF0))
	}
	emitOut(kb.C0, sum)
}

func (b *qsaDecodeScorerS8Builder) emitTileBatch(emitOut func(ti, rawSum ir.Val)) {
	kb := b.kb
	kb.ForU32(kb.C0, b.tokCount, kb.C4, func(t0 ir.Val) {
		var tIdx [4]ir.Val
		for u := range uint32(4) {
			tu := kb.IAdd(t0, kb.U32(u))
			tIdx[u] = kb.Select(kb.ULt(tu, b.tokCount), tu, b.tLast)
		}
		for i := range 16 {
			kb.StoreLocal(b.vAcc[i], kb.CF0)
		}
		kb.ForU32(kb.C0, kb.C16, kb.C1, func(step ir.Val) {
			w := kb.IAdd(b.halfOff, step)
			kw := kb.LoadShared(b.smemK, kb.IAdd(b.bRowBase, kb.BitXor(w, b.bInWave)))
			k0 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C0, kb.C8))
			k1 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C8, kb.C8))
			k2 := kb.S32ToF32(kb.BitFieldSExtract(kw, kb.C16, kb.C8))
			k3 := kb.S32ToF32(kb.BitFieldSExtract(kw, b.c24, kb.C8))
			for u := range 4 {
				thBase := kb.Shl(tIdx[u], kb.C2)
				for h := range uint32(4) {
					q4 := kb.LoadVec4F32(b.qAddr, kb.IAdd(kb.Shl(kb.IAdd(thBase, kb.U32(h)), kb.C5), w))
					idx := u*4 + int(h)
					a := kb.FMA(kb.Extract(q4, 0), k0, kb.LoadLocal(b.vAcc[idx]))
					a = kb.FMA(kb.Extract(q4, 1), k1, a)
					a = kb.FMA(kb.Extract(q4, 2), k2, a)
					kb.StoreLocal(b.vAcc[idx], kb.FMA(kb.Extract(q4, 3), k3, a))
				}
			}
		})
		for u := range uint32(4) {
			tu := kb.IAdd(t0, kb.U32(u))
			kb.If(kb.ULt(tu, b.tokCount), func() {
				sum := kb.CF0
				for h := range 4 {
					a := kb.LoadLocal(b.vAcc[int(u)*4+h])
					sum = kb.FAdd(sum, kb.FMax(kb.FAdd(a, kb.SubgroupShuffleXor(a, kb.C16)), kb.CF0))
				}
				emitOut(tu, sum)
			})
		}
	})
}

// QSADecodeScorerSDotSpec computes symmetric-S8 Q x S8 K Decode QSA block scores using hardware v_dot4_i32_i8.
// Grid = (512, 1, 1), localX = 256.
func QSADecodeScorerSDotSpec() rdna4.KernelSpec {
	return BuildQSADecodeScorerSDotRawSpec()
}
