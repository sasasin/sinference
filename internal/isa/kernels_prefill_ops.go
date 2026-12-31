package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// PLEDecodePushConst is the kernarg block for PLEDecode{IQ4NL,Q8_0,BF16}Spec (40 bytes).
type PLEDecodePushConst struct {
	UniqRawAddr uint64 // [uniqCount * rowBytes] raw bytes (IQ4_NL: 90 B, Q8_0: 170 B, BF16: 320 B)
	MapIdxAddr  uint64 // Flags==0: [T * 16] u32; Flags==1: [T * 2] u32 (8-row set)
	LutAddr     uint64 // [16] s8 kvalues_iq4nl (IQ4_NL only)
	OutAddr     uint64 // [T, 2560] f32 pleEmb
	T           uint32
	Flags       uint32
}

// Q16PushConst is the kernarg block for per-32-col signed 15-bit Q16 compression (32 bytes).
type Q16PushConst struct {
	F32Addr   uint64
	Q16Addr   uint64
	ScaleAddr uint64
	Rows      uint32
	Cols      uint32
}

// PrefillMTPEmbNormPushConst is the kernarg block for PrefillMTPEmbNormF16Spec (40 bytes).
type PrefillMTPEmbNormPushConst struct {
	RawAddr    uint64 // [T, 10*136 B] raw IQ4_XS embedding rows
	LutAddr    uint64 // [16] int8 IQ4_NL LUT
	NormWAddr  uint64 // [D] F32 pre_fc_norm_embedding
	OutF16Addr uint64 // [T, D] packed FP16
	T          uint32
	D          uint32
}

// PrefillHCWriteNormPushConst is the kernarg block for PrefillHCWriteNormQ16Spec (84 bytes -> 88 aligned).
type PrefillHCWriteNormPushConst struct {
	RFullAddr     uint64
	RQ16Addr      uint64
	RQ16ScaleAddr uint64
	PrevOutAddr   uint64
	PrevScAddr    uint64
	PrevInjAddr   uint64
	NormWAddr     uint64
	XNOutAddr     uint64
	ESPDirAddr    uint64
	ESPScale      float32
	T             uint32
	Flags         uint32
}

// PrefillGDNConvPushConst is the kernarg block for PrefillGDNConvL2* and PrefillGDNConvHistUpdateSpec (40 bytes).
type PrefillGDNConvPushConst struct {
	QKVInAddr  uint64
	QKVOutAddr uint64
	HistAddr   uint64
	WeightAddr uint64
	T          uint32
	Pad        uint32
}

// PrefillBroadcastEmbPushConst is the kernarg block for PrefillBroadcastEmbSpec (24 bytes).
type PrefillBroadcastEmbPushConst struct {
	SrcAddr uint64
	DstAddr uint64
	T       uint32
	D       uint32
}

// PrefillBroadcastEmbIQ4XSPushConst is the kernarg block for PrefillBroadcastEmbIQ4XSSpec (32 bytes).
type PrefillBroadcastEmbIQ4XSPushConst struct {
	RawAddr uint64
	LutAddr uint64
	DstAddr uint64
	T       uint32
	D       uint32
}

func pleDecodeRowIdx(kb *KB, mapAddr, t, head, flags ir.Val) ir.Val {
	isSetMap := kb.INe(flags, kb.C0)
	rowPos := kb.IAdd(kb.Shl(t, kb.C4), head)
	setPos := kb.IAdd(kb.Shl(t, kb.C1), kb.Shr(head, kb.C3))
	rawIdx := kb.LoadU32(mapAddr, kb.Select(isSetMap, setPos, rowPos))
	setRowIdx := kb.IAdd(kb.Shl(rawIdx, kb.C3), kb.BitAnd(head, kb.C7))
	return kb.Select(isSetMap, setRowIdx, rawIdx)
}

// PLEDecodeIQ4NLSpec decodes compact deduplicated raw IQ4_NL rows directly into pleEmb[T, 2560].
// Grid = (T, 1, 1), localX = 256.
func PLEDecodeIQ4NLSpec() rdna4.KernelSpec {
	kb := NewKB("PLEDecodeIQ4NL", 256,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36})
	smemLut := kb.DeclareSharedF32(16)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	T := kb.ArgU32(4)

	lutAddr := kb.ArgU64(2)
	kb.If(kb.ULt(lid, kb.C16), func() {
		kb.StoreShared(smemLut, lid, kb.LoadS8AsF32(lutAddr, lid))
	})
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(t, T), func() {
		rawAddr := kb.ArgU64(0)
		mapAddr := kb.ArgU64(1)
		outAddr := kb.ArgU64(3)

		head := kb.Shr(lid, kb.C4)
		el16 := kb.BitAnd(lid, kb.U32(15))
		c18 := kb.U32(18)
		c90 := kb.U32(90)
		c160 := kb.U32(160)
		c2560 := kb.U32(2560)
		c0F := kb.U32(0x0F)

		uIdx := pleDecodeRowIdx(kb, mapAddr, t, head, kb.ArgU32(5))
		rowByteOff := kb.IMul(uIdx, c90)
		outHeadBase := kb.IAdd(kb.IMul(t, c2560), kb.IMul(head, c160))

		for b := range uint32(5) {
			bOff := kb.IAdd(rowByteOff, kb.IMul(kb.U32(b), c18))
			d := kb.UnpackFP16Low(kb.LoadUnalignedU16(rawAddr, bOff))
			qb := kb.LoadU8(rawAddr, kb.IAdd(bOff, kb.IAdd(kb.C2, el16)))
			vLo := kb.FMul(d, kb.LoadShared(smemLut, kb.BitAnd(qb, c0F)))
			vHi := kb.FMul(d, kb.LoadShared(smemLut, kb.Shr(qb, kb.C4)))
			bOut := kb.IAdd(outHeadBase, kb.U32(b*32))
			kb.StoreF32(outAddr, kb.IAdd(bOut, el16), vLo)
			kb.StoreF32(outAddr, kb.IAdd(bOut, kb.IAdd(el16, kb.C16)), vHi)
		}
	})
	return kb.Build()
}

// PLEDecodeQ8_0Spec decodes compact deduplicated raw Q8_0 rows (170 B/row) into pleEmb[T, 2560].
// Grid = (T, 1, 1), localX = 256.
func PLEDecodeQ8_0Spec() rdna4.KernelSpec {
	kb := NewKB("PLEDecodeQ8_0", 256,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36})

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	T := kb.ArgU32(4)

	kb.If(kb.ULt(t, T), func() {
		rawAddr := kb.ArgU64(0)
		mapAddr := kb.ArgU64(1)
		outAddr := kb.ArgU64(3)

		head := kb.Shr(lid, kb.C4)
		el16 := kb.BitAnd(lid, kb.U32(15))
		c18 := kb.U32(18)
		c170 := kb.U32(170)
		c160 := kb.U32(160)
		c2560 := kb.U32(2560)

		uIdx := pleDecodeRowIdx(kb, mapAddr, t, head, kb.ArgU32(5))
		rowByteOff := kb.IMul(uIdx, c170)
		outHeadBase := kb.IAdd(kb.IMul(t, c2560), kb.IMul(head, c160))

		for b := range uint32(5) {
			bOff := kb.IAdd(rowByteOff, kb.U32(b*34))
			d := kb.UnpackFP16Low(kb.LoadUnalignedU16(rawAddr, bOff))
			qLo := kb.LoadS8AsF32(rawAddr, kb.IAdd(bOff, kb.IAdd(kb.C2, el16)))
			qHi := kb.LoadS8AsF32(rawAddr, kb.IAdd(bOff, kb.IAdd(c18, el16)))
			bOut := kb.IAdd(outHeadBase, kb.U32(b*32))
			kb.StoreF32(outAddr, kb.IAdd(bOut, el16), kb.FMul(d, qLo))
			kb.StoreF32(outAddr, kb.IAdd(bOut, kb.IAdd(el16, kb.C16)), kb.FMul(d, qHi))
		}
	})
	return kb.Build()
}

// PLEDecodeBF16Spec decodes compact deduplicated raw BF16 rows (320 B/row) into pleEmb[T, 2560].
// Grid = (T, 1, 1), localX = 256.
func PLEDecodeBF16Spec() rdna4.KernelSpec {
	kb := NewKB("PLEDecodeBF16", 256,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36})

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	T := kb.ArgU32(4)

	kb.If(kb.ULt(t, T), func() {
		rawAddr := kb.ArgU64(0)
		mapAddr := kb.ArgU64(1)
		outAddr := kb.ArgU64(3)

		head := kb.Shr(lid, kb.C4)
		el16 := kb.BitAnd(lid, kb.U32(15))
		c80 := kb.U32(80)
		c160 := kb.U32(160)
		c2560 := kb.U32(2560)

		uIdx := pleDecodeRowIdx(kb, mapAddr, t, head, kb.ArgU32(5))
		rowU32Off := kb.IMul(uIdx, c80)
		outHeadBase := kb.IAdd(kb.IMul(t, c2560), kb.IMul(head, c160))
		el16x2 := kb.Shl(el16, kb.C1)

		for b := range uint32(5) {
			w := kb.LoadU32(rawAddr, kb.IAdd(rowU32Off, kb.IAdd(kb.U32(b*16), el16)))
			v0 := kb.UnpackBF16Low(w)
			v1 := kb.UnpackBF16High(w)
			pairOut := kb.IAdd(outHeadBase, kb.IAdd(kb.U32(b*32), el16x2))
			kb.StoreF32(outAddr, pairOut, v0)
			kb.StoreF32(outAddr, kb.IAdd(pairOut, kb.C1), v1)
		}
	})
	return kb.Build()
}

// CompressQ16Spec compresses F32[Rows, Cols] -> per-32-col signed 15-bit Q16 + FP32 scale.
// Grid = (Cols/32, Rows, 1), localX = 32.
func CompressQ16Spec() rdna4.KernelSpec {
	kb := NewKB("CompressQ16", 32,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 28})

	g := kb.WGIdX()
	row := kb.WGIdY()
	lane := kb.SubLane()
	rows := kb.ArgU32(3)
	cols := kb.ArgU32(4)
	nGroups := kb.Shr(cols, kb.C5)

	kb.If(kb.LogAnd(kb.ULt(row, rows), kb.ULt(g, nGroups)), func() {
		f32Addr := kb.ArgU64(0)
		q16Addr := kb.ArgU64(1)
		scAddr := kb.ArgU64(2)

		cfMax := kb.F32(32767.0)
		cfMin := kb.F32(-32767.0)
		cfInvMax := kb.F32(1.0 / 32767.0)
		cfTiny := kb.F32(1e-30)

		idx := kb.IAdd(kb.IMul(row, cols), kb.IAdd(kb.Shl(g, kb.C5), lane))
		v := kb.LoadF32(f32Addr, idx)
		maxAbs := kb.SubgroupFMax(kb.FAbs(v))
		sc := kb.FMul(maxAbs, cfInvMax)
		invSc := kb.Select(kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax, maxAbs), kb.CF0)

		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scAddr, kb.IAdd(kb.IMul(row, nGroups), g), sc)
		})
		qf := kb.FClamp(kb.Rndne(kb.FMul(v, invSc)), cfMin, cfMax)
		qs16 := kb.BitAnd(kb.BitcastU32(kb.F32ToS32(qf)), kb.U32(0xFFFF))
		kb.StoreU16(q16Addr, idx, qs16)
	})
	return kb.Build()
}

// PrefillMTPEmbNormF16Spec decodes raw IQ4_XS embeddings, applies RMSNorm, and stores packed FP16 [T, D].
// Grid = (T, 1, 1), localX = 320.
func PrefillMTPEmbNormF16Spec() rdna4.KernelSpec {
	kb := NewKB("PrefillMTPEmbNormF16", 320,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36})
	smemLut := kb.DeclareSharedF32(16)
	smemSq := kb.DeclareSharedF32(10)

	tok := kb.WGIdX()
	lid := kb.LocalIdx()
	blkIdx := kb.Shr(lid, kb.C5)
	lane := kb.SubLane()
	T := kb.ArgU32(4)
	D := kb.ArgU32(5)

	kb.If(kb.ULt(tok, T), func() {
		rawAddr := kb.ArgU64(0)
		lutAddr := kb.ArgU64(1)
		normWAddr := kb.ArgU64(2)
		outAddr := kb.ArgU64(3)

		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreShared(smemLut, lid, kb.LoadS8AsF32(lutAddr, lid))
		})
		kb.WorkgroupBarrier()

		nBlks := kb.Shr(D, kb.C8)
		c34 := kb.U32(34)
		c0F := kb.U32(0x0F)
		cf32 := kb.F32(32.0)
		cfEps := kb.F32(1e-6)

		bU32Off := kb.IMul(kb.IAdd(kb.IMul(tok, nBlks), blkIdx), c34)
		w0 := kb.LoadU32(rawAddr, bU32Off)
		d := kb.UnpackFP16Low(w0)
		scalesH := kb.Shr(w0, kb.C16)
		w1 := kb.LoadU32(rawAddr, kb.IAdd(bU32Off, kb.C1))

		ib := kb.Shr(lane, kb.C2)
		j4 := kb.BitAnd(lane, kb.C3)
		lo4 := kb.BitAnd(kb.Shr(w1, kb.Shl(ib, kb.C2)), c0F)
		hi2 := kb.BitAnd(kb.Shr(scalesH, kb.Shl(ib, kb.C1)), kb.C3)
		ls := kb.BitOr(lo4, kb.Shl(hi2, kb.C4))
		dl := kb.FMul(d, kb.FSub(kb.U32ToF32(ls), cf32))

		qWord := kb.LoadU32(rawAddr, kb.IAdd(bU32Off, kb.IAdd(kb.C2, lane)))
		var loVals [4]ir.Val
		var hiVals [4]ir.Val
		sq := kb.CF0
		for bi := range uint32(4) {
			qByte := kb.Shr(qWord, kb.U32(bi*8))
			lv := kb.FMul(dl, kb.LoadShared(smemLut, kb.BitAnd(qByte, c0F)))
			hv := kb.FMul(dl, kb.LoadShared(smemLut, kb.BitAnd(kb.Shr(qByte, kb.C4), c0F)))
			loVals[bi] = lv
			hiVals[bi] = hv
			sq = kb.FMA(lv, lv, sq)
			sq = kb.FMA(hv, hv, sq)
		}
		wSq := kb.SubgroupFAdd(sq)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreShared(smemSq, blkIdx, wSq)
		})
		kb.WorkgroupBarrier()

		totSq := kb.LoadShared(smemSq, kb.C0)
		for i := uint32(1); i < 10; i++ {
			totSq = kb.FAdd(totSq, kb.LoadShared(smemSq, kb.U32(i)))
		}
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, kb.U32ToF32(D)), cfEps)))

		colLoV4 := kb.IAdd(kb.Shl(blkIdx, kb.C6), kb.IAdd(kb.Shl(ib, kb.C3), j4))
		colHiV4 := kb.IAdd(colLoV4, kb.C4)
		nwLo := kb.LoadVec4F32(normWAddr, colLoV4)
		nwHi := kb.LoadVec4F32(normWAddr, colHiV4)
		outTokBase := kb.IMul(tok, kb.Shr(D, kb.C1))
		outLoOff := kb.IAdd(outTokBase, kb.Shl(colLoV4, kb.C1))
		outHiOff := kb.IAdd(outTokBase, kb.Shl(colHiV4, kb.C1))
		var oLo [4]ir.Val
		var oHi [4]ir.Val
		for bi := range uint32(4) {
			oLo[bi] = kb.FMul(kb.FMul(loVals[bi], kb.Extract(nwLo, bi)), rs)
			oHi[bi] = kb.FMul(kb.FMul(hiVals[bi], kb.Extract(nwHi, bi)), rs)
		}
		kb.StoreU32(outAddr, outLoOff, kb.PackHalf2x16(oLo[0], oLo[1]))
		kb.StoreU32(outAddr, kb.IAdd(outLoOff, kb.C1), kb.PackHalf2x16(oLo[2], oLo[3]))
		kb.StoreU32(outAddr, outHiOff, kb.PackHalf2x16(oHi[0], oHi[1]))
		kb.StoreU32(outAddr, kb.IAdd(outHiOff, kb.C1), kb.PackHalf2x16(oHi[2], oHi[3]))
	})
	return kb.Build()
}

// PrefillHCWriteNormQ16Spec fuses HC residual write + in-register ESP + Q16 compression + RMSNorm across all 4 streams.
// Grid = (T, 1, 1), localX = 160.
func PrefillHCWriteNormQ16Spec() rdna4.KernelSpec {
	return BuildPrefillHCWriteNormQ16RawSpec()
}

type hcWriteNormQ16IRCtx struct {
	kb            *KB
	smemRed       ir.SharedArray
	regH, regP    [2][8]ir.LocalVar
	rFullAddr     ir.Val
	rQ16Addr      ir.Val
	rQ16ScAddr    ir.Val
	prevAddr      ir.Val
	prevScAddr    ir.Val
	prevInjAddr   ir.Val
	normWAddr     ir.Val
	xnOutAddr     ir.Val
	espAddr       ir.Val
	espScale      ir.Val
	flags         ir.Val
	hasPrev       ir.Val
	doNorm        ir.Val
	useQ16In      ir.Val
	useQ16Out     ir.Val
	prevIsQ16     ir.Val
	espOn, espAdd ir.Val
	xnOutF16      ir.Val
	isGrpLeader   ir.Val
	t, lane       ir.Val
	subID         ir.Val
	cFFFF         ir.Val
	c80, c160     ir.Val
	c320, c640    ir.Val
	c1280, c2560  ir.Val
	cf2, cfInv    ir.Val
	cfEps         ir.Val
	cfMax15       ir.Val
	cfMin15       ir.Val
	cfInv15       ir.Val
	cfTiny        ir.Val
	t80, t320     ir.Val
	t640, t1280   ir.Val
	t2560, t4     ir.Val
	blk8, grp     [2]ir.Val
	dV4           [2]ir.Val
}

func (x *hcWriteNormQ16IRCtx) loadPrevOut() {
	kb := x.kb
	kb.If(x.hasPrev, func() {
		kb.IfElse(x.prevIsQ16, func() {
			for it := range 2 {
				psc := kb.LoadF32(x.prevScAddr, kb.IAdd(x.t80, x.grp[it]))
				uv := kb.LoadVec4U32NT(x.prevAddr, kb.IAdd(x.t320, x.blk8[it]))
				for wi := range uint32(4) {
					w := kb.Extract(uv, wi)
					v0 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C0, kb.C16)), psc)
					v1 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C16, kb.C16)), psc)
					kb.StoreLocal(x.regP[it][wi*2+0], v0)
					kb.StoreLocal(x.regP[it][wi*2+1], v1)
				}
			}
		}, func() {
			for it := range 2 {
				v0 := kb.LoadVec4F32(x.prevAddr, kb.IAdd(x.t640, x.dV4[it]))
				v1 := kb.LoadVec4F32(x.prevAddr, kb.IAdd(x.t640, kb.IAdd(x.dV4[it], kb.C1)))
				for j := range uint32(4) {
					kb.StoreLocal(x.regP[it][j], kb.Extract(v0, j))
					kb.StoreLocal(x.regP[it][j+4], kb.Extract(v1, j))
				}
			}
		})
	})
}

func (x *hcWriteNormQ16IRCtx) applyESP() {
	kb := x.kb
	dotPart := kb.CF0
	var ev0 [2]ir.Val
	var ev1 [2]ir.Val
	for it := range 2 {
		ev0[it] = kb.LoadVec4F32(x.espAddr, x.dV4[it])
		ev1[it] = kb.LoadVec4F32(x.espAddr, kb.IAdd(x.dV4[it], kb.C1))
		for j := range uint32(4) {
			dotPart = kb.FMA(kb.LoadLocal(x.regH[it][j]), kb.Extract(ev0[it], j), dotPart)
			dotPart = kb.FMA(kb.LoadLocal(x.regH[it][j+4]), kb.Extract(ev1[it], j), dotPart)
		}
	}
	subD := kb.SubgroupFAdd(dotPart)
	kb.If(kb.IEq(x.lane, kb.C0), func() { kb.StoreShared(x.smemRed, x.subID, subD) })
	kb.WorkgroupBarrier()
	proj := kb.LoadShared(x.smemRed, kb.C0)
	for s := uint32(1); s < 5; s++ {
		proj = kb.FAdd(proj, kb.LoadShared(x.smemRed, kb.U32(s)))
	}
	kb.WorkgroupBarrier()
	coeff := kb.Select(x.espAdd, kb.FNeg(x.espScale), kb.FMul(x.espScale, proj))
	for it := range 2 {
		for j := range uint32(4) {
			kb.StoreLocal(x.regH[it][j], kb.FSub(kb.LoadLocal(x.regH[it][j]), kb.FMul(coeff, kb.Extract(ev0[it], j))))
			kb.StoreLocal(x.regH[it][j+4], kb.FSub(kb.LoadLocal(x.regH[it][j+4]), kb.FMul(coeff, kb.Extract(ev1[it], j))))
		}
	}
}

func (x *hcWriteNormQ16IRCtx) writeBackR(hv [8]ir.Val, it int, tcV8Base, tcV4Base, tcGrpBase ir.Val) {
	kb := x.kb
	kb.IfElse(x.useQ16Out, func() {
		m0 := kb.FMax(kb.FMax(kb.FAbs(hv[0]), kb.FAbs(hv[1])), kb.FMax(kb.FAbs(hv[2]), kb.FAbs(hv[3])))
		m1 := kb.FMax(kb.FMax(kb.FAbs(hv[4]), kb.FAbs(hv[5])), kb.FMax(kb.FAbs(hv[6]), kb.FAbs(hv[7])))
		maxAbs := kb.FMax(m0, m1)
		maxAbs = kb.FMax(maxAbs, kb.SubgroupShuffleXor(maxAbs, kb.C1))
		maxAbs = kb.FMax(maxAbs, kb.SubgroupShuffleXor(maxAbs, kb.C2))
		sc := kb.FMul(maxAbs, x.cfInv15)
		invSc := kb.Select(kb.FGt(maxAbs, x.cfTiny), kb.FDiv(x.cfMax15, maxAbs), kb.CF0)
		kb.If(x.isGrpLeader, func() {
			kb.StoreF32(x.rQ16ScAddr, kb.IAdd(tcGrpBase, x.grp[it]), sc)
		})
		var pk [4]ir.Val
		for wi := range 4 {
			q0 := kb.F32ToS32(kb.FClamp(kb.Rndne(kb.FMul(hv[wi*2+0], invSc)), x.cfMin15, x.cfMax15))
			q1 := kb.F32ToS32(kb.FClamp(kb.Rndne(kb.FMul(hv[wi*2+1], invSc)), x.cfMin15, x.cfMax15))
			pk[wi] = kb.BitOr(kb.BitAnd(kb.BitcastU32(q0), x.cFFFF), kb.Shl(kb.BitAnd(kb.BitcastU32(q1), x.cFFFF), kb.C16))
		}
		kb.StoreVec4U32NT(x.rQ16Addr, kb.IAdd(tcV8Base, x.blk8[it]), kb.ConstructVec4U32(pk[0], pk[1], pk[2], pk[3]))
	}, func() {
		kb.StoreVec4F32(x.rFullAddr, kb.IAdd(tcV4Base, x.dV4[it]), kb.ConstructVec4F32(hv[0], hv[1], hv[2], hv[3]))
		kb.StoreVec4F32(x.rFullAddr, kb.IAdd(tcV4Base, kb.IAdd(x.dV4[it], kb.C1)), kb.ConstructVec4F32(hv[4], hv[5], hv[6], hv[7]))
	})
}

func (x *hcWriteNormQ16IRCtx) emitNorm(c, sumSqPart, c640Off, tcV8Base, tcV4Base ir.Val) {
	kb := x.kb
	redBase := kb.IMul(c, kb.C5)
	subS := kb.SubgroupFAdd(sumSqPart)
	kb.If(kb.IEq(x.lane, kb.C0), func() { kb.StoreShared(x.smemRed, kb.IAdd(redBase, x.subID), subS) })
	kb.WorkgroupBarrier()
	totSq := kb.LoadShared(x.smemRed, redBase)
	for s := uint32(1); s < 5; s++ {
		totSq = kb.FAdd(totSq, kb.LoadShared(x.smemRed, kb.IAdd(redBase, kb.U32(s))))
	}
	invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, x.cfInv), x.cfEps)))
	for it := range 2 {
		nw0 := kb.LoadVec4F32(x.normWAddr, kb.IAdd(c640Off, x.dV4[it]))
		nw1 := kb.LoadVec4F32(x.normWAddr, kb.IAdd(c640Off, kb.IAdd(x.dV4[it], kb.C1)))
		var xv [8]ir.Val
		for j := range uint32(4) {
			xv[j] = kb.FMul(kb.FMul(kb.LoadLocal(x.regH[it][j]), invRMS), kb.Extract(nw0, j))
			xv[j+4] = kb.FMul(kb.FMul(kb.LoadLocal(x.regH[it][j+4]), invRMS), kb.Extract(nw1, j))
		}
		kb.IfElse(x.xnOutF16, func() {
			v4 := kb.ConstructVec4U32(
				kb.PackHalf2x16(xv[0], xv[1]),
				kb.PackHalf2x16(xv[2], xv[3]),
				kb.PackHalf2x16(xv[4], xv[5]),
				kb.PackHalf2x16(xv[6], xv[7]),
			)
			kb.StoreVec4U32NT(x.xnOutAddr, kb.IAdd(tcV8Base, x.blk8[it]), v4)
		}, func() {
			kb.StoreVec4F32(x.xnOutAddr, kb.IAdd(tcV4Base, x.dV4[it]), kb.ConstructVec4F32(xv[0], xv[1], xv[2], xv[3]))
			kb.StoreVec4F32(x.xnOutAddr, kb.IAdd(tcV4Base, kb.IAdd(x.dV4[it], kb.C1)), kb.ConstructVec4F32(xv[4], xv[5], xv[6], xv[7]))
		})
	}
}

func (x *hcWriteNormQ16IRCtx) emitComponent(c ir.Val) {
	kb := x.kb
	c320Off := kb.IMul(c, x.c320)
	c640Off := kb.IMul(c, x.c640)
	tcV8Base := kb.IAdd(x.t1280, c320Off)
	tcV4Base := kb.IAdd(x.t2560, c640Off)
	tcGrpBase := kb.IAdd(x.t320, kb.IMul(c, x.c80))
	rawInj := kb.LoadF32(x.prevInjAddr, kb.IAdd(x.t4, c))
	gain := kb.Select(x.hasPrev, kb.FMul(x.cf2, kb.Sigmoid(kb.FMul(rawInj, kb.CFQuarter))), kb.CF0)

	kb.IfElse(x.useQ16In, func() {
		for it := range 2 {
			sc := kb.LoadF32(x.rQ16ScAddr, kb.IAdd(tcGrpBase, x.grp[it]))
			uv := kb.LoadVec4U32NT(x.rQ16Addr, kb.IAdd(tcV8Base, x.blk8[it]))
			for wi := range uint32(4) {
				w := kb.Extract(uv, wi)
				v0 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C0, kb.C16)), sc)
				v1 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C16, kb.C16)), sc)
				kb.StoreLocal(x.regH[it][wi*2+0], v0)
				kb.StoreLocal(x.regH[it][wi*2+1], v1)
			}
		}
	}, func() {
		for it := range 2 {
			v0 := kb.LoadVec4F32(x.rFullAddr, kb.IAdd(tcV4Base, x.dV4[it]))
			v1 := kb.LoadVec4F32(x.rFullAddr, kb.IAdd(tcV4Base, kb.IAdd(x.dV4[it], kb.C1)))
			for j := range uint32(4) {
				kb.StoreLocal(x.regH[it][j], kb.Extract(v0, j))
				kb.StoreLocal(x.regH[it][j+4], kb.Extract(v1, j))
			}
		}
	})
	kb.If(x.hasPrev, func() {
		for it := range 2 {
			for j := range 8 {
				kb.StoreLocal(x.regH[it][j], kb.FMA(kb.LoadLocal(x.regP[it][j]), gain, kb.LoadLocal(x.regH[it][j])))
			}
		}
	})
	kb.If(x.espOn, func() { x.applyESP() })
	q16FormatDiff := kb.INe(kb.BitAnd(x.flags, kb.C4), kb.Shr(kb.BitAnd(x.flags, kb.C8), kb.C1))
	needWriteBack := kb.LogOr(x.hasPrev, kb.LogOr(x.espOn, q16FormatDiff))
	sumSqPart := kb.CF0
	for it := range 2 {
		var hv [8]ir.Val
		for j := range 8 {
			hv[j] = kb.LoadLocal(x.regH[it][j])
			sumSqPart = kb.FMA(hv[j], hv[j], sumSqPart)
		}
		kb.If(needWriteBack, func() {
			x.writeBackR(hv, it, tcV8Base, tcV4Base, tcGrpBase)
		})
	}
	kb.If(x.doNorm, func() {
		x.emitNorm(c, sumSqPart, c640Off, tcV8Base, tcV4Base)
	})
}

func prefillHCWriteNormQ16IRSpec() rdna4.KernelSpec {
	const localX = 160
	pcTypes := []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeF32, ArgTypeU32, ArgTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKB("PrefillHCWriteNormQ16", localX, pcTypes, pcOffs)

	var x hcWriteNormQ16IRCtx
	x.kb = kb
	x.smemRed = kb.DeclareSharedF32(20)
	for it := range 2 {
		for j := range 8 {
			x.regH[it][j] = kb.DeclareLocal(ir.TF32, kb.CF0)
			x.regP[it][j] = kb.DeclareLocal(ir.TF32, kb.CF0)
		}
	}
	x.t = kb.WGIdX()
	lid := kb.LocalIdx()
	x.lane = kb.SubLane()
	x.subID = kb.Shr(lid, kb.C5)
	T := kb.ArgU32(10)

	kb.If(kb.ULt(x.t, T), func() {
		x.rFullAddr = kb.ArgU64(0)
		x.rQ16Addr = kb.ArgU64(1)
		x.rQ16ScAddr = kb.ArgU64(2)
		x.prevAddr = kb.ArgU64(3)
		x.prevScAddr = kb.ArgU64(4)
		x.prevInjAddr = kb.ArgU64(5)
		x.normWAddr = kb.ArgU64(6)
		x.xnOutAddr = kb.ArgU64(7)
		x.espAddr = kb.ArgU64(8)
		x.espScale = kb.ArgF32(9)
		x.flags = kb.ArgU32(11)

		x.hasPrev = kb.INe(kb.BitAnd(x.flags, kb.C1), kb.C0)
		x.doNorm = kb.INe(kb.BitAnd(x.flags, kb.C2), kb.C0)
		x.useQ16In = kb.INe(kb.BitAnd(x.flags, kb.C4), kb.C0)
		x.useQ16Out = kb.INe(kb.BitAnd(x.flags, kb.C8), kb.C0)
		x.prevIsQ16 = kb.INe(kb.BitAnd(x.flags, kb.C16), kb.C0)
		espNonZero := kb.INeU64(x.espAddr, kb.U64(0))
		x.espOn = kb.LogAnd(kb.INe(kb.BitAnd(x.flags, kb.C32), kb.C0), espNonZero)
		x.espAdd = kb.INe(kb.BitAnd(x.flags, kb.U32(128)), kb.C0)
		x.xnOutF16 = kb.INe(kb.BitAnd(x.flags, kb.U32(64)), kb.C0)
		x.isGrpLeader = kb.IEq(kb.BitAnd(x.lane, kb.C3), kb.C0)

		x.cFFFF = kb.U32(0xFFFF)
		x.c80 = kb.U32(80)
		x.c160 = kb.U32(160)
		x.c320 = kb.U32(320)
		x.c640 = kb.U32(640)
		x.c1280 = kb.U32(1280)
		x.c2560 = kb.U32(2560)
		x.cf2 = kb.F32(2.0)
		x.cfInv = kb.F32(1.0 / 2560.0)
		x.cfEps = kb.F32(1e-6)
		x.cfMax15 = kb.F32(32767.0)
		x.cfMin15 = kb.F32(-32767.0)
		x.cfInv15 = kb.F32(1.0 / 32767.0)
		x.cfTiny = kb.F32(1e-30)

		x.t80 = kb.IMul(x.t, x.c80)
		x.t320 = kb.IMul(x.t, x.c320)
		x.t640 = kb.IMul(x.t, x.c640)
		x.t1280 = kb.IMul(x.t, x.c1280)
		x.t2560 = kb.IMul(x.t, x.c2560)
		x.t4 = kb.Shl(x.t, kb.C2)
		x.blk8[0] = lid
		x.blk8[1] = kb.IAdd(lid, x.c160)
		for it := range 2 {
			x.grp[it] = kb.Shr(x.blk8[it], kb.C2)
			x.dV4[it] = kb.Shl(x.blk8[it], kb.C1)
		}
		x.loadPrevOut()
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(c ir.Val) { x.emitComponent(c) })
	})
	return kb.Build()
}

// PrefillGDNConvHistUpdateSpec updates HistAddr[0..2, ch] after PrefillGDNConvL2 completes.
// Grid = (10240/128, 1, 1), localX = 128.
func PrefillGDNConvHistUpdateSpec() rdna4.KernelSpec {
	kb := NewKB("PrefillGDNConvHistUpdate", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 36})

	var ivVar [3]ir.LocalVar
	for j := range 3 {
		ivVar[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	ch := kb.GIdX()
	c10240 := kb.U32(10240)
	c5120 := kb.U32(5120)
	T := kb.ArgU32(4)
	inIsF16 := kb.INe(kb.BitAnd(kb.ArgU32(5), kb.C1), kb.C0)
	isOddCh := kb.INe(kb.BitAnd(ch, kb.C1), kb.C0)
	chPair := kb.Shr(ch, kb.C1)

	kb.If(kb.ULt(ch, c10240), func() {
		inAddr := kb.ArgU64(0)
		histAddr := kb.ArgU64(2)
		var newH [3]ir.Val
		for j := range uint32(3) {
			idx := kb.IAdd(T, kb.U32(j))
			isHist := kb.ULt(idx, kb.C3)
			hSlot := kb.Select(isHist, idx, kb.C0)
			inSlot := kb.Select(isHist, kb.C0, kb.ISub(idx, kb.C3))
			hv := kb.LoadF32(histAddr, kb.IAdd(kb.IMul(hSlot, c10240), ch))
			kb.IfElse(inIsF16, func() {
				pk := kb.LoadU32(inAddr, kb.IAdd(kb.IMul(inSlot, c5120), chPair))
				kb.StoreLocal(ivVar[j], kb.Select(isOddCh, kb.UnpackFP16High(pk), kb.UnpackFP16Low(pk)))
			}, func() {
				kb.StoreLocal(ivVar[j], kb.LoadF32(inAddr, kb.IAdd(kb.IMul(inSlot, c10240), ch)))
			})
			newH[j] = kb.Select(isHist, hv, kb.LoadLocal(ivVar[j]))
		}
		for j := range uint32(3) {
			kb.StoreF32(histAddr, kb.IAdd(kb.IMul(kb.U32(j), c10240), ch), newH[j])
		}
	})
	return kb.Build()
}

// PrefillBroadcastEmbSpec broadcasts single-copy embeddings [T, D] to all 4 HC streams [T, 4, D].
// Grid = (ceil((D/4)/128) = 5, T, 1), localX = 128.
func PrefillBroadcastEmbSpec() rdna4.KernelSpec {
	kb := NewKB("PrefillBroadcastEmb", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 20})

	d4 := kb.GIdX()
	t := kb.WGIdY()
	T := kb.ArgU32(2)
	D := kb.ArgU32(3)
	dV4 := kb.Shr(D, kb.C2)

	kb.If(kb.LogAnd(kb.ULt(t, T), kb.ULt(d4, dV4)), func() {
		srcAddr := kb.ArgU64(0)
		dstAddr := kb.ArgU64(1)
		v := kb.LoadVec4F32(srcAddr, kb.IAdd(kb.IMul(t, dV4), d4))
		dstBase := kb.IAdd(kb.IMul(t, kb.Shl(dV4, kb.C2)), d4)
		for c := range uint32(4) {
			kb.StoreVec4F32(dstAddr, kb.IAdd(dstBase, kb.IMul(kb.U32(c), dV4)), v)
		}
	})
	return kb.Build()
}

// PrefillBroadcastEmbIQ4XSSpec decodes raw IQ4_XS embeddings [T, D] and broadcasts to [T, 4, D].
// Grid = (D/256, T, 1), localX = 32.
func PrefillBroadcastEmbIQ4XSSpec() rdna4.KernelSpec {
	kb := NewKB("PrefillBroadcastEmbIQ4XS", 32,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 28})
	smemLut := kb.DeclareSharedF32(16)

	blkIdx := kb.WGIdX()
	t := kb.WGIdY()
	lane := kb.LocalIdx()
	T := kb.ArgU32(3)
	D := kb.ArgU32(4)
	nBlks := kb.Shr(D, kb.C8)

	lutAddr := kb.ArgU64(1)
	kb.If(kb.ULt(lane, kb.C16), func() {
		kb.StoreShared(smemLut, lane, kb.LoadS8AsF32(lutAddr, lane))
	})
	kb.WorkgroupBarrier()

	kb.If(kb.LogAnd(kb.ULt(t, T), kb.ULt(blkIdx, nBlks)), func() {
		rawAddr := kb.ArgU64(0)
		dstAddr := kb.ArgU64(2)

		c34 := kb.U32(34)
		c0F := kb.U32(0x0F)
		cf32 := kb.F32(32.0)

		bU32Off := kb.IMul(kb.IAdd(kb.IMul(t, nBlks), blkIdx), c34)
		w0 := kb.LoadU32(rawAddr, bU32Off)
		d := kb.UnpackFP16Low(w0)
		scalesH := kb.Shr(w0, kb.C16)
		w1 := kb.LoadU32(rawAddr, kb.IAdd(bU32Off, kb.C1))

		ib := kb.Shr(lane, kb.C2)
		j4 := kb.BitAnd(lane, kb.C3)
		lo4 := kb.BitAnd(kb.Shr(w1, kb.Shl(ib, kb.C2)), c0F)
		hi2 := kb.BitAnd(kb.Shr(scalesH, kb.Shl(ib, kb.C1)), kb.C3)
		ls := kb.BitOr(lo4, kb.Shl(hi2, kb.C4))
		dl := kb.FMul(d, kb.FSub(kb.U32ToF32(ls), cf32))

		qWord := kb.LoadU32(rawAddr, kb.IAdd(bU32Off, kb.IAdd(kb.C2, lane)))
		var loVals [4]ir.Val
		var hiVals [4]ir.Val
		for bi := range uint32(4) {
			qByte := kb.Shr(qWord, kb.U32(bi*8))
			loVals[bi] = kb.FMul(dl, kb.LoadShared(smemLut, kb.BitAnd(qByte, c0F)))
			hiVals[bi] = kb.FMul(dl, kb.LoadShared(smemLut, kb.BitAnd(kb.Shr(qByte, kb.C4), c0F)))
		}
		vLo := kb.ConstructVec4F32(loVals[0], loVals[1], loVals[2], loVals[3])
		vHi := kb.ConstructVec4F32(hiVals[0], hiVals[1], hiVals[2], hiVals[3])

		dV4 := kb.Shr(D, kb.C2)
		colV4Lo := kb.IAdd(kb.Shl(blkIdx, kb.C6), kb.IAdd(kb.Shl(ib, kb.C3), j4))
		colV4Hi := kb.IAdd(colV4Lo, kb.C4)
		tBaseV4 := kb.IMul(t, kb.Shl(dV4, kb.C2))
		for c := range uint32(4) {
			cBase := kb.IAdd(tBaseV4, kb.IMul(kb.U32(c), dV4))
			kb.StoreVec4F32(dstAddr, kb.IAdd(cBase, colV4Lo), vLo)
			kb.StoreVec4F32(dstAddr, kb.IAdd(cBase, colV4Hi), vHi)
		}
	})
	return kb.Build()
}

// PrefillDotRowF16XSigmoidSpec computes Dst[t] = Sigmoid(dot(X_FP16[t, :], W_F32[:])).
// Grid = (T, 1, 1), localX = 128. Uses MoEBucketOpPushConst.
func PrefillDotRowF16XSigmoidSpec() rdna4.KernelSpec {
	const localX = 128
	kb := NewKB("PrefillDotRowF16XSigmoid", localX,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 32, 40, 44})
	smem := kb.DeclareSharedF32(4)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	count := kb.ArgU32(5)
	cols := kb.ArgU32(6)

	kb.If(kb.ULt(row, count), func() {
		xAddr := kb.ArgU64(0)
		wAddr := kb.ArgU64(1)
		dstAddr := kb.ArgU64(2)

		colsV8 := kb.Shr(cols, kb.C3)
		rowBaseV8 := kb.IMul(row, colsV8)

		acc := kb.ForU32Accum(lid, colsV8, kb.U32(localX), kb.CF0, func(i8, cur ir.Val) ir.Val {
			xv := kb.LoadVec4U32(xAddr, kb.IAdd(rowBaseV8, i8))
			wIdx0 := kb.Shl(i8, kb.C1)
			w0 := kb.LoadVec4F32(wAddr, wIdx0)
			w1 := kb.LoadVec4F32(wAddr, kb.IAdd(wIdx0, kb.C1))
			s := cur
			for wi := range uint32(2) {
				p := kb.Extract(xv, wi)
				s = kb.FMA(kb.UnpackFP16Low(p), kb.Extract(w0, wi*2), s)
				s = kb.FMA(kb.UnpackFP16High(p), kb.Extract(w0, wi*2+1), s)
			}
			for wi := range uint32(2) {
				p := kb.Extract(xv, wi+2)
				s = kb.FMA(kb.UnpackFP16Low(p), kb.Extract(w1, wi*2), s)
				s = kb.FMA(kb.UnpackFP16High(p), kb.Extract(w1, wi*2+1), s)
			}
			return s
		})
		sSub := kb.SubgroupFAdd(acc)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreShared(smem, subID, sSub) })
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			tot := kb.FAdd(
				kb.FAdd(kb.LoadShared(smem, kb.C0), kb.LoadShared(smem, kb.C1)),
				kb.FAdd(kb.LoadShared(smem, kb.C2), kb.LoadShared(smem, kb.C3)),
			)
			kb.StoreF32(dstAddr, row, kb.Sigmoid(tot))
		})
	})
	return kb.Build()
}

// PrefillSwiGLUF16Spec computes C_FP16[i] = SiLU(A_F32[i]) * B_F32[i].
// Grid = (ceil((Count/4)/128), 1, 1), localX = 128. Uses ElemPushConst.
func PrefillSwiGLUF16Spec() rdna4.KernelSpec {
	kb := NewKB("PrefillSwiGLUF16", 128,
		[]uint32{ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32},
		[]uint32{0, 8, 16, 24, 28})

	i4 := kb.GIdX()
	n4 := kb.Shr(kb.ArgU32(3), kb.C2)

	kb.If(kb.ULt(i4, n4), func() {
		aAddr := kb.ArgU64(0)
		bAddr := kb.ArgU64(1)
		cAddr := kb.ArgU64(2)

		av := kb.LoadVec4F32(aAddr, i4)
		bv := kb.LoadVec4F32(bAddr, i4)
		var o [4]ir.Val
		for j := range uint32(4) {
			o[j] = kb.FMul(kb.SiLU(kb.Extract(av, j)), kb.Extract(bv, j))
		}
		cBase := kb.Shl(i4, kb.C1)
		kb.StoreU32(cAddr, cBase, kb.PackHalf2x16(o[0], o[1]))
		kb.StoreU32(cAddr, kb.IAdd(cBase, kb.C1), kb.PackHalf2x16(o[2], o[3]))
	})
	return kb.Build()
}
