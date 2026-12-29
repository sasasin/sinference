package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// NoopComputeSpec builds a minimal empty compute kernel (for dispatch-gap benchmarking).
func NoopComputeSpec(localX uint32) rdna4.KernelSpec {
	kb := NewKB(fmt.Sprintf("noop_compute_%d", localX), localX, nil, nil)
	return kb.Build()
}

// FillU32PushConst matches the kernarg layout of FillU32Spec.
type FillU32PushConst struct {
	DstAddr uint64
	Seed    uint32
	Count   uint32
}

// FillU32Spec writes dst[gid] = gid ^ seed for gid < count.
func FillU32Spec(localX uint32) rdna4.KernelSpec {
	kb := NewKB(fmt.Sprintf("fill_u32_%d", localX), localX,
		[]uint32{ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 12})
	kb.EnableDirectUserSGPR()
	gid := kb.GIdX()
	cnt := kb.ArgU32(2)
	kb.If(kb.ULt(gid, cnt), func() {
		dst := kb.ArgU64(0)
		seed := kb.ArgU32(1)
		kb.StoreU32(dst, gid, kb.BitXor(gid, seed))
	})
	return kb.Build()
}

// CopyVec4PushConst matches the kernarg layout of CopyVec4Spec.
type CopyVec4PushConst struct {
	SrcAddr uint64
	DstAddr uint64
	Count   uint32 // number of uvec4 (16-byte) elements
	Stride  uint32 // total grid threads (gridX * localX)
}

// CopyVec4Spec copies Count 16-byte uvec4 elements from SrcAddr to DstAddr using a grid-stride loop.
func CopyVec4Spec(localX uint32) rdna4.KernelSpec {
	kb := NewKB(fmt.Sprintf("copy_vec4_%d", localX), localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 16, 20})
	kb.EnableDirectUserSGPR()
	gid := kb.GIdX()
	src := kb.ArgU64(0)
	dst := kb.ArgU64(1)
	cnt := kb.ArgU32(2)
	stride := kb.ArgU32(3)
	kb.ForU32(gid, cnt, stride, func(i ir.Val) {
		kb.StoreVec4U32NT(dst, i, kb.LoadVec4U32NT(src, i))
	})
	return kb.Build()
}

// DGCCommitStride / DGCCommit* define the indirect commit record layout (also usable for GPU-driven CommitBatch patching).
const (
	DGCCommitStride    = 96 // 24 uint32s
	DGCCommitMaxSeqs   = 73 // 1 PLE + 36 GDNConv + 36 GDNState
	DGCCommitPipePLE   = 0
	DGCCommitPipeConv  = 1
	DGCCommitPipeState = 2
	DGCCommitOffPLEK   = 19 // (4 + 72) / 4 -> PLEBatchPushConst.BatchT
	DGCCommitOffConvK  = 10 // (4 + 36) / 4 -> GDNConvBatchPushConst.BatchT
	DGCCommitOffStateK = 5  // (4 + 16) / 4 -> GDNStateCommit.AcceptedK
)

// DGCPatchCommitKPushConst is the 32-byte kernarg for DGCPatchCommitKSpec.
type DGCPatchCommitKPushConst struct {
	CmdBufAddr uint64
	SeqCntAddr uint64
	KAddr      uint64
	NumSeqs    uint32
	Pad        uint32
}

// DGCPatchCommitKSpec patches the BatchT / AcceptedK field inside NumSeqs commit records on GPU.
// Grid = (1, 1, 1), local_size_x = 128.
func DGCPatchCommitKSpec() rdna4.KernelSpec {
	kb := NewKB("dgc_patch_commit_k", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	lid := kb.LocalIdx()
	cmdU32 := kb.ArgU64(0)
	cntU32 := kb.ArgU64(1)
	kU32 := kb.ArgU64(2)
	numSeqs := kb.ArgU32(3)

	kVal := kb.LoadU32(kU32, kb.C0)
	kb.If(kb.IEq(lid, kb.C0), func() {
		outCnt := kb.Select(kb.UGt(kVal, kb.C0), numSeqs, kb.C0)
		kb.StoreU32(cntU32, kb.C0, outCnt)
	})
	kb.If(kb.ULt(lid, numSeqs), func() {
		c24 := kb.U32(DGCCommitStride / 4)
		cOffPLE := kb.U32(DGCCommitOffPLEK)
		cOffConv := kb.U32(DGCCommitOffConvK)
		cOffState := kb.U32(DGCCommitOffStateK)
		base := kb.IMul(lid, c24)
		pipeIdx := kb.LoadU32(cmdU32, base)
		isPLE := kb.IEq(pipeIdx, kb.C0)
		isConv := kb.IEq(pipeIdx, kb.C1)
		kOff := kb.Select(isPLE, cOffPLE, kb.Select(isConv, cOffConv, cOffState))
		kb.StoreU32(cmdU32, kb.IAdd(base, kOff), kVal)
	})
	return kb.Build()
}

// HCWriteNormPushConst is the kernarg struct for HCWriteNormSpec (64 bytes).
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

// HCWriteNormSpec runs 4 workgroups (1 per HC stream c in 0..3), 256 threads/WG.
func HCWriteNormSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeF32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
	kb := NewKB("hc_write_norm", 256, pcTypes, pcOffs)
	kb.EnableDirectUserSGPR()
	smem := kb.DeclareSharedF32(8)

	c := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	rBuf := kb.ArgU64(0)
	xnBuf := kb.ArgU64(1)
	nwBuf := kb.ArgU64(2)
	prevOutBuf := kb.ArgU64(3)
	prevInjBuf := kb.ArgU64(4)
	espBuf := kb.ArgU64(5)
	D := kb.ArgU32(6)
	hasPrev := kb.ArgU32(7)
	doNorm := kb.ArgU32(8)
	espScale := kb.ArgF32(9)

	c256 := kb.U32(256)
	cf2 := kb.F32(2.0)
	cfEps := kb.F32(1e-6)
	streamOff := kb.IMul(c, D)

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

	kb.If(kb.INe(hasPrev, kb.C0), func() {
		inj := kb.LoadF32(prevInjBuf, c)
		sc := kb.FMul(cf2, kb.Sigmoid(kb.FMul(inj, kb.CFQuarter)))
		kb.ForU32(lid, D, c256, func(d ir.Val) {
			idx := kb.IAdd(streamOff, d)
			rv := kb.LoadF32(rBuf, idx)
			pv := kb.LoadF32(prevOutBuf, d)
			kb.StoreF32(rBuf, idx, kb.FAdd(rv, kb.FMul(pv, sc)))
		})
	})

	kb.If(kb.FGt(espScale, kb.CF0), func() {
		partDot := kb.ForU32Accum(lid, D, c256, kb.CF0, func(d, acc ir.Val) ir.Val {
			return kb.FAdd(acc, kb.FMul(kb.LoadF32(rBuf, kb.IAdd(streamOff, d)), kb.LoadF32(espBuf, d)))
		})
		coeff := kb.FMul(espScale, wgSum(partDot))
		kb.ForU32(lid, D, c256, func(d ir.Val) {
			idx := kb.IAdd(streamOff, d)
			kb.StoreF32(rBuf, idx, kb.FSub(kb.LoadF32(rBuf, idx), kb.FMul(coeff, kb.LoadF32(espBuf, d))))
		})
	})

	kb.If(kb.INe(doNorm, kb.C0), func() {
		partSq := kb.ForU32Accum(lid, D, c256, kb.CF0, func(d, acc ir.Val) ir.Val {
			rv := kb.LoadF32(rBuf, kb.IAdd(streamOff, d))
			return kb.FAdd(acc, kb.FMul(rv, rv))
		})
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(wgSum(partSq), kb.U32ToF32(D)), cfEps)))
		kb.ForU32(lid, D, c256, func(d ir.Val) {
			idx := kb.IAdd(streamOff, d)
			kb.StoreF32(xnBuf, idx, kb.FMul(kb.FMul(kb.LoadF32(rBuf, idx), kb.LoadF32(nwBuf, idx)), rs))
		})
	})
	return kb.Build()
}

// ElemPushConst is shared by SiLUDiv4, HCMixUp, SwiGLU, VecAddScaled, ZeroBuf, and MTPFuseR.
type ElemPushConst struct {
	AAddr uint64
	BAddr uint64
	CAddr uint64
	Count uint32
	Scale float32
}

// SiLUDiv4Spec computes A[i] = silu(A[i] * 0.25) in-place (local_size_x = 64).
func SiLUDiv4Spec() rdna4.KernelSpec {
	kb := NewKB("silu_div4", 64,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeF32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	gid := kb.GIdX()
	cnt := kb.ArgU32(3)
	kb.If(kb.ULt(gid, cnt), func() {
		buf := kb.ArgU64(0)
		kb.StoreF32(buf, gid, kb.SiLU(kb.FMul(kb.LoadF32(buf, gid), kb.CFQuarter)))
	})
	return kb.Build()
}

// HCMixUpSpec computes C[d] = 0.25 * sum_{c=0..3} A[c*Count+d] * sigmoid(B[c*Count+d]) (local_size_x = 128).
func HCMixUpSpec() rdna4.KernelSpec {
	kb := NewKB("hc_mix_up", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeF32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	d := kb.GIdX()
	D := kb.ArgU32(3)
	kb.If(kb.ULt(d, D), func() {
		xnBuf := kb.ArgU64(0)
		upBuf := kb.ArgU64(1)
		xBuf := kb.ArgU64(2)
		acc := kb.CF0
		for c := uint32(0); c < 4; c++ {
			idx := kb.IAdd(kb.IMul(kb.U32(c), D), d)
			acc = kb.FAdd(acc, kb.FMul(kb.LoadF32(xnBuf, idx), kb.Sigmoid(kb.LoadF32(upBuf, idx))))
		}
		kb.StoreF32(xBuf, d, kb.FMul(acc, kb.CFQuarter))
	})
	return kb.Build()
}

// SwiGLUSpec computes C[i] = silu(A[i]) * B[i] (local_size_x = 64).
func SwiGLUSpec() rdna4.KernelSpec {
	kb := NewKB("swiglu", 64,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeF32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	i := kb.GIdX()
	cnt := kb.ArgU32(3)
	kb.If(kb.ULt(i, cnt), func() {
		kb.StoreF32(kb.ArgU64(2), i, kb.FMul(kb.SiLU(kb.LoadF32(kb.ArgU64(0), i)), kb.LoadF32(kb.ArgU64(1), i)))
	})
	return kb.Build()
}

// VecAddScaledSpec computes B[i] += Scale * A[i] (local_size_x = 128).
func VecAddScaledSpec() rdna4.KernelSpec {
	kb := NewKB("vec_add_scaled", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeF32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	i := kb.GIdX()
	cnt := kb.ArgU32(3)
	kb.If(kb.ULt(i, cnt), func() {
		aBuf := kb.ArgU64(0)
		bBuf := kb.ArgU64(1)
		sc := kb.ArgF32(4)
		kb.StoreF32(bBuf, i, kb.FAdd(kb.LoadF32(bBuf, i), kb.FMul(sc, kb.LoadF32(aBuf, i))))
	})
	return kb.Build()
}

// ZeroBufSpec zeroes Count float32s at AAddr (ElemPushConst: AAddr, Count). LocalX = 256.
func ZeroBufSpec() rdna4.KernelSpec {
	kb := NewKB("zero_buf", 256,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeF32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	i := kb.GIdX()
	cnt := kb.ArgU32(3)
	kb.If(kb.ULt(i, cnt), func() {
		kb.StoreF32(kb.ArgU64(0), i, kb.CF0)
	})
	return kb.Build()
}

// MTPFuseRSpec computes C[tok*4*D + idx] = A[tok*D + idx%D] + B[tok*4*D + idx].
// Grid = (ceil(4*D/128), T, 1), local_size_x = 128.
func MTPFuseRSpec() rdna4.KernelSpec {
	kb := NewKB("mtp_fuse_r", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeF32}, []uint32{0, 8, 16, 24, 28})
	kb.EnableDirectUserSGPR()
	idx := kb.GIdX()
	tok := kb.WGIdY()
	D := kb.ArgU32(3)
	hcd := kb.Shl(D, kb.C2)
	kb.If(kb.ULt(idx, hcd), func() {
		embBuf := kb.ArgU64(0)
		hidBuf := kb.ArgU64(1)
		rBuf := kb.ArgU64(2)
		d := kb.UMod(idx, D)
		embIdx := kb.IAdd(kb.IMul(tok, D), d)
		rIdx := kb.IAdd(kb.IMul(tok, hcd), idx)
		kb.StoreF32(rBuf, rIdx, kb.FAdd(kb.LoadF32(embBuf, embIdx), kb.LoadF32(hidBuf, rIdx)))
	})
	return kb.Build()
}

// GDNConvPushConst is for GDNConvSpec (causal 4-tap Conv1D + SiLU + history shift).
type GDNConvPushConst struct {
	QKVInAddr  uint64 // [10240] F32 raw qkv
	QKVOutAddr uint64 // [10240] F32 conv+silu output
	HistAddr   uint64 // [3 * 10240] F32 history [t-3, t-2, t-1]
	WeightAddr uint64 // [10240 * 4] F32 ssm_conv1d
	Channels   uint32 // 10240
	Pad        uint32
}

// GDNConvSpec computes causal 4-tap depthwise Conv1D + SiLU and shifts 3-row history in-place.
func GDNConvSpec() rdna4.KernelSpec {
	kb := NewKB("gdn_conv", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 16, 24, 32, 36})
	kb.EnableDirectUserSGPR()
	ch := kb.GIdX()
	C := kb.ArgU32(4)
	kb.If(kb.ULt(ch, C), func() {
		inBuf := kb.ArgU64(0)
		outBuf := kb.ArgU64(1)
		histBuf := kb.ArgU64(2)
		wBuf := kb.ArgU64(3)

		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		h0 := kb.LoadF32(histBuf, i0)
		h1 := kb.LoadF32(histBuf, i1)
		h2 := kb.LoadF32(histBuf, i2)
		x := kb.LoadF32(inBuf, ch)

		wb := kb.Shl(ch, kb.C2)
		v := kb.FMul(kb.LoadF32(wBuf, wb), h0)
		v = kb.FAdd(v, kb.FMul(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1)), h1))
		v = kb.FAdd(v, kb.FMul(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2)), h2))
		v = kb.FAdd(v, kb.FMul(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3)), x))
		kb.StoreF32(outBuf, ch, kb.SiLU(v))

		kb.StoreF32(histBuf, i0, h1)
		kb.StoreF32(histBuf, i1, h2)
		kb.StoreF32(histBuf, i2, x)
	})
	return kb.Build()
}

// GDNL2NormSpec normalizes 32 heads (16 Q + 16 K, each 128 dims) in-place at QKVOutAddr[0..4096).
// Grid = (32, 1, 1), local_size_x = 128.
func GDNL2NormSpec() rdna4.KernelSpec {
	kb := NewKB("gdn_l2_norm", 128,
		[]uint32{ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 12})
	kb.EnableDirectUserSGPR()
	smem := kb.DeclareSharedF32(4)

	h := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	buf := kb.ArgU64(0)
	idx := kb.IAdd(kb.Shl(h, kb.C7), lid)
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

// GDNRecurrencePushConst is for GDNRecurrenceSpec (48 WGs x 128 threads).
type GDNRecurrencePushConst struct {
	QKVAddr    uint64 // [10240] F32
	ZAddr      uint64 // [6144] F32
	AlphaAddr  uint64 // [48] F32
	BetaAddr   uint64 // [48] F32
	DtBiasAddr uint64 // [48] F32
	SSMAAdr    uint64 // [48] F32
	NormWAddr  uint64 // [128] F32
	StateAddr  uint64 // [48 * 128 * 128] F32
	OutAddr    uint64 // [6144] F32
}

// GDNRecurrenceSpec executes all 48 value heads in parallel (48 WGs x 128 threads).
func GDNRecurrenceSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64}
	kb := NewKB("gdn_recurrence", 128, pcTypes, pcOffs)
	smemQ := kb.DeclareSharedF32(128)
	smemK := kb.DeclareSharedF32(128)
	smemRed := kb.DeclareSharedF32(4)

	vh := kb.WGIdX()
	vi := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(vi, kb.C5)

	qkvBuf := kb.ArgU64(0)
	zBuf := kb.ArgU64(1)
	alphaBuf := kb.ArgU64(2)
	betaBuf := kb.ArgU64(3)
	dtBuf := kb.ArgU64(4)
	aBuf := kb.ArgU64(5)
	normBuf := kb.ArgU64(6)
	stateBuf := kb.ArgU64(7)
	outBuf := kb.ArgU64(8)

	c128 := kb.U32(128)
	c2048 := kb.U32(2048)
	c4096 := kb.U32(4096)
	c16384 := kb.U32(16384)
	c15 := kb.U32(15)

	qh := kb.BitAnd(vh, c15)
	qhBase := kb.Shl(qh, kb.C7)
	kb.StoreShared(smemQ, vi, kb.LoadF32(qkvBuf, kb.IAdd(qhBase, vi)))
	kb.StoreShared(smemK, vi, kb.LoadF32(qkvBuf, kb.IAdd(c2048, kb.IAdd(qhBase, vi))))
	kb.WorkgroupBarrier()

	u := kb.FAdd(kb.LoadF32(alphaBuf, vh), kb.LoadF32(dtBuf, vh))
	sp := kb.Select(kb.FGt(u, kb.F32(20.0)), u, kb.Log(kb.FAdd(kb.CF1, kb.Exp(u))))
	gt := kb.Exp(kb.FMul(sp, kb.LoadF32(aBuf, vh)))
	bt := kb.Sigmoid(kb.LoadF32(betaBuf, vh))

	vhOff := kb.Shl(vh, kb.C7)
	vVal := kb.LoadF32(qkvBuf, kb.IAdd(c4096, kb.IAdd(vhOff, vi)))
	sBase := kb.IMul(vh, c16384)

	kv := kb.ForU32Accum(kb.C0, c128, kb.C1, kb.CF0, func(ki, acc ir.Val) ir.Val {
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		return kb.FMA(kb.LoadF32(stateBuf, sIdx), kb.LoadShared(smemK, ki), acc)
	})
	delta := kb.FMul(kb.FSub(vVal, kb.FMul(gt, kv)), bt)

	oRaw := kb.ForU32Accum(kb.C0, c128, kb.C1, kb.CF0, func(ki, acc ir.Val) ir.Val {
		sIdx := kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi))
		sv := kb.LoadF32(stateBuf, sIdx)
		nv := kb.FMA(kb.LoadShared(smemK, ki), delta, kb.FMul(gt, sv))
		kb.StoreF32(stateBuf, sIdx, nv)
		return kb.FMA(nv, kb.LoadShared(smemQ, ki), acc)
	})

	oScaled := kb.FMul(oRaw, kb.F32(float32(1.0/math.Sqrt(128.0))))
	sq := kb.SubgroupFAdd(kb.FMul(oScaled, oScaled))
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemRed, subID, sq) })
	kb.WorkgroupBarrier()
	totSq := kb.FAdd(
		kb.FAdd(kb.LoadShared(smemRed, kb.C0), kb.LoadShared(smemRed, kb.C1)),
		kb.FAdd(kb.LoadShared(smemRed, kb.C2), kb.LoadShared(smemRed, kb.C3)),
	)
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, kb.F32(128.0)), kb.F32(1e-6))))
	oNorm := kb.FMul(kb.FMul(oScaled, kb.LoadF32(normBuf, vi)), invRMS)

	outIdx := kb.IAdd(vhOff, vi)
	kb.StoreF32(outBuf, outIdx, kb.FMul(oNorm, kb.Sigmoid(kb.LoadF32(zBuf, outIdx))))
	return kb.Build()
}

// MTPRouterTop10PushConst is the kernarg block for MTPRouterTop10Spec.
type MTPRouterTop10PushConst struct {
	RouterAddr   uint64 // [512] f32 router logits
	XAddr        uint64 // [D] f32 input x
	ShGateWAddr  uint64 // [D] f32 ffn_gate_inp_shexp
	PlanAddr     uint64 // [10] BatchHitPlanEntry (32 B each)
	RangesAddr   uint64 // [1] BatchTokenRange (16 B)
	ExpGateUpBDA uint64 // base BDA of MTP 512 Q2_0 gate_up_proj
	ExpDownBDA   uint64 // base BDA of MTP 512 Q2_0 down_proj
	ExpGUStride  uint64 // bytes per expert in gate_up_proj
	ExpUpOff     uint64 // byte offset of up within gate_up_proj
	ExpDnStride  uint64 // bytes per expert in down_proj
	D            uint32
	Pad          uint32
}

// MTPRouterTop10Spec returns the hand-scheduled raw RDNA4 ISA kernel.
func MTPRouterTop10Spec() rdna4.KernelSpec {
	return BuildMTPRouterTop10RawSpec()
}

// MTPRouterTop10IRSpec computes Top-10 experts (exact lower-ID tie-break), renormalized softmax weights,
// shared expert sigmoid gate, and populates BatchHitPlanEntry[0..9] + BatchTokenRange[0] on GPU.
// Grid = (1, 1, 1), local_size_x = 256.
func MTPRouterTop10IRSpec() rdna4.KernelSpec {
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84}
	kb := NewKB("mtp_router_top10", 256, pcTypes, pcOffs)

	smemLogits := kb.DeclareSharedF32(512)
	smemMaxV := kb.DeclareSharedF32(256)
	smemMaxI := kb.DeclareSharedU32(256)
	smemTopV := kb.DeclareSharedF32(10)
	smemTopI := kb.DeclareSharedU32(10)
	smemDot := kb.DeclareSharedF32(8)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	routerBuf := kb.ArgU64(0)
	xBuf := kb.ArgU64(1)
	shWBuf := kb.ArgU64(2)
	planAddr := kb.ArgU64(3)
	rangesAddr := kb.ArgU64(4)
	expGUBDA := kb.ArgU64(5)
	expDnBDA := kb.ArgU64(6)
	expGUStride := kb.ArgU64(7)
	expUpOff := kb.ArgU64(8)
	expDnStride := kb.ArgU64(9)
	D := kb.ArgU32(10)

	c256 := kb.U32(256)
	c10 := kb.U32(10)
	cNegInf := kb.F32(-3.4028234e38)

	kb.StoreShared(smemLogits, lid, kb.LoadF32(routerBuf, lid))
	lid256 := kb.IAdd(lid, c256)
	kb.StoreShared(smemLogits, lid256, kb.LoadF32(routerBuf, lid256))

	dotPart := kb.ForU32Accum(lid, D, c256, kb.CF0, func(i, acc ir.Val) ir.Val {
		return kb.FMA(kb.LoadF32(shWBuf, i), kb.LoadF32(xBuf, i), acc)
	})
	dotSub := kb.SubgroupFAdd(dotPart)
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemDot, subID, dotSub) })
	kb.WorkgroupBarrier()

	kb.ForU32(kb.C0, c10, kb.C1, func(k ir.Val) {
		v0 := kb.LoadShared(smemLogits, lid)
		v1 := kb.LoadShared(smemLogits, lid256)
		take1 := kb.FGt(v1, v0)
		kb.StoreShared(smemMaxV, lid, kb.Select(take1, v1, v0))
		kb.StoreShared(smemMaxI, lid, kb.Select(take1, lid256, lid))
		kb.WorkgroupBarrier()

		for stride := uint32(128); stride >= 1; stride >>= 1 {
			cS := kb.U32(stride)
			kb.If(kb.ULt(lid, cS), func() {
				aV := kb.LoadShared(smemMaxV, lid)
				aI := kb.LoadShared(smemMaxI, lid)
				oIdx := kb.IAdd(lid, cS)
				bV := kb.LoadShared(smemMaxV, oIdx)
				bI := kb.LoadShared(smemMaxI, oIdx)
				bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
				kb.StoreShared(smemMaxV, lid, kb.Select(bWins, bV, aV))
				kb.StoreShared(smemMaxI, lid, kb.Select(bWins, bI, aI))
			})
			kb.WorkgroupBarrier()
		}
		kb.If(kb.IEq(lid, kb.C0), func() {
			winV := kb.LoadShared(smemMaxV, kb.C0)
			winI := kb.LoadShared(smemMaxI, kb.C0)
			kb.StoreShared(smemTopV, k, winV)
			kb.StoreShared(smemTopI, k, winI)
			kb.StoreShared(smemLogits, winI, cNegInf)
		})
		kb.WorkgroupBarrier()
	})

	kb.If(kb.IEq(lid, kb.C0), func() {
		maxR := kb.LoadShared(smemTopV, kb.C0)
		var exps [10]ir.Val
		sumExp := kb.CF0
		for k := uint32(0); k < 10; k++ {
			ev := kb.Exp(kb.FSub(kb.LoadShared(smemTopV, kb.U32(k)), maxR))
			exps[k] = ev
			sumExp = kb.FAdd(sumExp, ev)
		}
		invSum := kb.FDiv(kb.CF1, sumExp)
		for k := uint32(0); k < 10; k++ {
			eid := kb.U32ToU64(kb.LoadShared(smemTopI, kb.U32(k)))
			gBase := kb.IAddU64(expGUBDA, kb.IMulU64(eid, expGUStride))
			uBase := kb.IAddU64(gBase, expUpOff)
			dBase := kb.IAddU64(expDnBDA, kb.IMulU64(eid, expDnStride))
			p64 := kb.U32(k * 4)
			p32 := kb.U32(k * 8)
			kb.StoreU64(planAddr, p64, gBase)
			kb.StoreU64(planAddr, kb.IAdd(p64, kb.C1), uBase)
			kb.StoreU64(planAddr, kb.IAdd(p64, kb.C2), dBase)
			kb.StoreF32(planAddr, kb.IAdd(p32, kb.C6), kb.FMul(exps[k], invSum))
			kb.StoreU32(planAddr, kb.IAdd(p32, kb.C7), kb.C0)
		}
		sgDot := kb.LoadShared(smemDot, kb.C0)
		for s := uint32(1); s < 8; s++ {
			sgDot = kb.FAdd(sgDot, kb.LoadShared(smemDot, kb.U32(s)))
		}
		kb.StoreU32(rangesAddr, kb.C0, kb.C0)
		kb.StoreU32(rangesAddr, kb.C1, c10)
		kb.StoreF32(rangesAddr, kb.C2, kb.Sigmoid(sgDot))
		kb.StoreU32(rangesAddr, kb.C3, kb.C0)
	})
	return kb.Build()
}

// ArgmaxTop1ProbPushConst is the kernarg block for ArgmaxTop1Prob* kernels.
type ArgmaxTop1ProbPushConst struct {
	LogitsAddr uint64 // [Count] f32 logits
	OutAddr    uint64 // [2] u32/f32: [0]=bestIdx, [1]=top1Prob (or [64*4] partials in Stage1)
	Count      uint32
	Pad        uint32
}

// ArgmaxTop1ProbSpec finds argmax and softmax top-1 probability over Count logits on GPU.
// Grid = (1, 1, 1), local_size_x = 256.
func ArgmaxTop1ProbSpec() rdna4.KernelSpec {
	kb := NewKB("argmax_top1_prob", 256,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 16, 20})
	kb.EnableDirectUserSGPR()
	smemV := kb.DeclareSharedF32(256)
	smemI := kb.DeclareSharedU32(256)
	smemSum := kb.DeclareSharedF32(8)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	logitsBuf := kb.ArgU64(0)
	outAddr := kb.ArgU64(1)
	count := kb.ArgU32(2)
	c256 := kb.U32(256)
	cNegInf := kb.F32(-3.4028234e38)
	cNeg20 := kb.F32(-20.0)

	bestV, bestI := kb.ForU32AccumPairF32U32(lid, count, c256, cNegInf, kb.C0, func(i, curV, curI ir.Val) (ir.Val, ir.Val) {
		v := kb.LoadF32(logitsBuf, i)
		better := kb.FGt(v, curV)
		return kb.Select(better, v, curV), kb.Select(better, i, curI)
	})
	kb.StoreShared(smemV, lid, bestV)
	kb.StoreShared(smemI, lid, bestI)
	kb.WorkgroupBarrier()

	for stride := uint32(128); stride >= 1; stride >>= 1 {
		cS := kb.U32(stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadShared(smemV, lid)
			aI := kb.LoadShared(smemI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadShared(smemV, oIdx)
			bI := kb.LoadShared(smemI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreShared(smemV, lid, kb.Select(bWins, bV, aV))
			kb.StoreShared(smemI, lid, kb.Select(bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	maxVal := kb.LoadShared(smemV, kb.C0)
	partSum := kb.ForU32Accum(lid, count, c256, kb.CF0, func(i, acc ir.Val) ir.Val {
		diff := kb.FSub(kb.LoadF32(logitsBuf, i), maxVal)
		return kb.FAdd(acc, kb.Select(kb.FGt(diff, cNeg20), kb.Exp(diff), kb.CF0))
	})
	subSum := kb.SubgroupFAdd(partSum)
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemSum, subID, subSum) })
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.LoadShared(smemSum, kb.C0)
		for s := uint32(1); s < 8; s++ {
			tot = kb.FAdd(tot, kb.LoadShared(smemSum, kb.U32(s)))
		}
		kb.StoreU32(outAddr, kb.C0, kb.LoadShared(smemI, kb.C0), ir.MemSystemScope)
		kb.StoreF32(outAddr, kb.C1, kb.FDiv(kb.CF1, tot), ir.MemSystemScope)
	})
	return kb.Build()
}

// ArgmaxTop1ProbStage1Spec computes per-WG (maxVal, bestIdx, sumExp) across 64 WGs x 256 threads.
// Grid = (64, 1, 1), local_size_x = 256. Uses ArgmaxTop1ProbPushConst.
func ArgmaxTop1ProbStage1Spec() rdna4.KernelSpec {
	const numWGs = 64
	kb := NewKB("argmax_top1_prob_stage1", 256,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 16, 20})
	kb.EnableDirectUserSGPR()
	smemV := kb.DeclareSharedF32(256)
	smemI := kb.DeclareSharedU32(256)
	smemSum := kb.DeclareSharedF32(8)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	logitsBuf := kb.ArgU64(0)
	outAddr := kb.ArgU64(1)
	count := kb.ArgU32(2)
	cStride := kb.U32(numWGs * 256)
	cNegInf := kb.F32(-3.4028234e38)
	cNeg20 := kb.F32(-20.0)
	startIdx := kb.IAdd(kb.Shl(wg, kb.C8), lid)

	bestV, bestI := kb.ForU32AccumPairF32U32(startIdx, count, cStride, cNegInf, kb.C0, func(i, curV, curI ir.Val) (ir.Val, ir.Val) {
		v := kb.LoadF32(logitsBuf, i)
		better := kb.FGt(v, curV)
		return kb.Select(better, v, curV), kb.Select(better, i, curI)
	})
	kb.StoreShared(smemV, lid, bestV)
	kb.StoreShared(smemI, lid, bestI)
	kb.WorkgroupBarrier()

	for stride := uint32(128); stride >= 1; stride >>= 1 {
		cS := kb.U32(stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadShared(smemV, lid)
			aI := kb.LoadShared(smemI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadShared(smemV, oIdx)
			bI := kb.LoadShared(smemI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreShared(smemV, lid, kb.Select(bWins, bV, aV))
			kb.StoreShared(smemI, lid, kb.Select(bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	maxVal := kb.LoadShared(smemV, kb.C0)
	partSum := kb.ForU32Accum(startIdx, count, cStride, kb.CF0, func(i, acc ir.Val) ir.Val {
		diff := kb.FSub(kb.LoadF32(logitsBuf, i), maxVal)
		return kb.FAdd(acc, kb.Select(kb.FGt(diff, cNeg20), kb.Exp(diff), kb.CF0))
	})
	subSum := kb.SubgroupFAdd(partSum)
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemSum, subID, subSum) })
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.LoadShared(smemSum, kb.C0)
		for s := uint32(1); s < 8; s++ {
			tot = kb.FAdd(tot, kb.LoadShared(smemSum, kb.U32(s)))
		}
		base := kb.Shl(wg, kb.C2)
		kb.StoreF32(outAddr, base, maxVal)
		kb.StoreU32(outAddr, kb.IAdd(base, kb.C1), kb.LoadShared(smemI, kb.C0))
		kb.StoreF32(outAddr, kb.IAdd(base, kb.C2), tot)
	})
	return kb.Build()
}

// ArgmaxTop1ProbStage2Spec merges 64 Stage-1 partials into final (bestIdx, top1Prob).
// Grid = (1, 1, 1), local_size_x = 64. Uses ArgmaxTop1ProbPushConst.
func ArgmaxTop1ProbStage2Spec() rdna4.KernelSpec {
	kb := NewKB("argmax_top1_prob_stage2", 64,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}, []uint32{0, 8, 16, 20})
	kb.EnableDirectUserSGPR()
	smemV := kb.DeclareSharedF32(64)
	smemI := kb.DeclareSharedU32(64)
	smemSum := kb.DeclareSharedF32(2)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	partAddr := kb.ArgU64(0)
	outAddr := kb.ArgU64(1)
	cNeg20 := kb.F32(-20.0)

	base := kb.Shl(lid, kb.C2)
	myMax := kb.LoadF32(partAddr, base)
	myIdx := kb.LoadU32(partAddr, kb.IAdd(base, kb.C1))
	mySum := kb.LoadF32(partAddr, kb.IAdd(base, kb.C2))

	kb.StoreShared(smemV, lid, myMax)
	kb.StoreShared(smemI, lid, myIdx)
	kb.WorkgroupBarrier()

	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cS := kb.U32(stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadShared(smemV, lid)
			aI := kb.LoadShared(smemI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadShared(smemV, oIdx)
			bI := kb.LoadShared(smemI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreShared(smemV, lid, kb.Select(bWins, bV, aV))
			kb.StoreShared(smemI, lid, kb.Select(bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	gMax := kb.LoadShared(smemV, kb.C0)
	diff := kb.FSub(myMax, gMax)
	scaled := kb.Select(kb.LogAnd(kb.FGt(mySum, kb.CF0), kb.FGt(diff, cNeg20)), kb.FMul(mySum, kb.Exp(diff)), kb.CF0)
	subS := kb.SubgroupFAdd(scaled)
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemSum, subID, subS) })
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.FAdd(kb.LoadShared(smemSum, kb.C0), kb.LoadShared(smemSum, kb.C1))
		kb.StoreU32(outAddr, kb.C0, kb.LoadShared(smemI, kb.C0), ir.MemSystemScope)
		kb.StoreF32(outAddr, kb.C1, kb.FDiv(kb.CF1, tot), ir.MemSystemScope)
	})
	return kb.Build()
}

// ArgmaxTop1GatePushConst is for ArgmaxTop1ProbStage2GateSpec (48 bytes).
type ArgmaxTop1GatePushConst struct {
	PartAddr   uint64 // [64 * 4 u32] Stage-1 partials
	OutAddr    uint64 // [2 u32] scTop1Out + step*8
	OutHdrAddr uint64 // [2 u32] scTop1Out + 56
	CtrlAddr   uint64 // scDraftCtrl: u32[0]=cumProb(f32), u32[1]=activeSteps, u32[2]=stopped, u32[4+slot*3..+2]=indirect {gx,gy,gz}
	CfgAddr    uint64 // scDraftCfg: f32[0]=minCumProb, u32[1]=numSlots, u32[4+slot*3..+2]=template {gx,gy,gz}
	StepIdx    uint32
	IsLast     uint32
}

// ArgmaxTop1ProbStage2GateSpec is the fused Stage-2 Argmax + GPU MTP early-stop gate controller.
// Grid = (1, 1, 1), local_size_x = 64.
func ArgmaxTop1ProbStage2GateSpec() rdna4.KernelSpec {
	pcTypes := []uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44}
	kb := NewKB("argmax_top1_prob_stage2_gate", 64, pcTypes, pcOffs)
	kb.EnableDirectUserSGPR()
	smemV := kb.DeclareSharedF32(64)
	smemI := kb.DeclareSharedU32(64)
	smemSum := kb.DeclareSharedF32(2)
	smemStop := kb.DeclareSharedU32(1)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	partAddr := kb.ArgU64(0)
	outAddr := kb.ArgU64(1)
	outHdrAddr := kb.ArgU64(2)
	ctrlAddr := kb.ArgU64(3)
	cfgAddr := kb.ArgU64(4)
	stepIdx := kb.ArgU32(5)
	isLast := kb.ArgU32(6)
	cNeg20 := kb.F32(-20.0)

	base := kb.Shl(lid, kb.C2)
	myMax := kb.LoadF32(partAddr, base)
	myIdx := kb.LoadU32(partAddr, kb.IAdd(base, kb.C1))
	mySum := kb.LoadF32(partAddr, kb.IAdd(base, kb.C2))

	kb.StoreShared(smemV, lid, myMax)
	kb.StoreShared(smemI, lid, myIdx)
	kb.WorkgroupBarrier()

	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cS := kb.U32(stride)
		kb.If(kb.ULt(lid, cS), func() {
			aV := kb.LoadShared(smemV, lid)
			aI := kb.LoadShared(smemI, lid)
			oIdx := kb.IAdd(lid, cS)
			bV := kb.LoadShared(smemV, oIdx)
			bI := kb.LoadShared(smemI, oIdx)
			bWins := kb.LogOr(kb.FGt(bV, aV), kb.LogAnd(kb.FEq(bV, aV), kb.ULt(bI, aI)))
			kb.StoreShared(smemV, lid, kb.Select(bWins, bV, aV))
			kb.StoreShared(smemI, lid, kb.Select(bWins, bI, aI))
		})
		kb.WorkgroupBarrier()
	}

	gMax := kb.LoadShared(smemV, kb.C0)
	diff := kb.FSub(myMax, gMax)
	scaled := kb.Select(kb.LogAnd(kb.FGt(mySum, kb.CF0), kb.FGt(diff, cNeg20)), kb.FMul(mySum, kb.Exp(diff)), kb.CF0)
	subS := kb.SubgroupFAdd(scaled)
	kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smemSum, subID, subS) })
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.FAdd(kb.LoadShared(smemSum, kb.C0), kb.LoadShared(smemSum, kb.C1))
		topProb := kb.FDiv(kb.CF1, tot)
		bestIdx := kb.LoadShared(smemI, kb.C0)

		kb.StoreU32(outAddr, kb.C0, bestIdx, ir.MemSystemScope)
		kb.StoreF32(outAddr, kb.C1, topProb, ir.MemSystemScope)

		prevCum := kb.Select(kb.IEq(stepIdx, kb.C0), kb.CF1, kb.LoadF32(ctrlAddr, kb.C0))
		newCum := kb.FMul(prevCum, topProb)
		minCum := kb.LoadF32(cfgAddr, kb.C0)
		stopU32 := kb.Select(kb.FLt(newCum, minCum), kb.C1, kb.C0)
		activeSteps := kb.IAdd(stepIdx, kb.C1)

		kb.StoreF32(ctrlAddr, kb.C0, newCum)
		kb.StoreU32(ctrlAddr, kb.C1, activeSteps)
		kb.StoreU32(ctrlAddr, kb.C2, stopU32)
		kb.StoreU32(ctrlAddr, kb.U32(255), kb.Select(kb.IEq(stopU32, kb.C0), kb.C1, kb.C0), ir.MemSystemScope)

		kb.StoreU32(outHdrAddr, kb.C0, activeSteps, ir.MemSystemScope)
		kb.StoreF32(outHdrAddr, kb.C1, newCum, ir.MemSystemScope)

		kb.StoreShared(smemStop, kb.C0, stopU32)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(isLast, kb.C0), func() {
		numSlots := kb.LoadU32(cfgAddr, kb.C1)
		stopFlag := kb.LoadShared(smemStop, kb.C0)
		kb.If(kb.ULt(lid, numSlots), func() {
			slotOff := kb.IAdd(kb.C4, kb.IMul(lid, kb.C3))
			isStep0 := kb.IEq(stepIdx, kb.C0)
			kb.If(kb.INe(stopFlag, kb.C0), func() {
				kb.StoreU32(ctrlAddr, slotOff, kb.C0)
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C1), kb.C0)
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C2), kb.C0)
			})
			kb.If(kb.LogAnd(isStep0, kb.IEq(stopFlag, kb.C0)), func() {
				kb.StoreU32(ctrlAddr, slotOff, kb.LoadU32(cfgAddr, slotOff))
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C1), kb.LoadU32(cfgAddr, kb.IAdd(slotOff, kb.C1)))
				kb.StoreU32(ctrlAddr, kb.IAdd(slotOff, kb.C2), kb.LoadU32(cfgAddr, kb.IAdd(slotOff, kb.C2)))
			})
		})
	})
	return kb.Build()
}
