package spirv

import "math"

// PLEDecodePushConst is the push constant block for PLEDecode{IQ4NL,Q8_0,BF16}Shader (compact PCIe -> GPU PLE decode, Section 5.3 #4).
type PLEDecodePushConst struct {
	UniqRawAddr uint64 // [uniqCount * rowBytes] raw bytes (IQ4_NL: 90 B, Q8_0: 170 B, BF16: 320 B)
	MapIdxAddr  uint64 // Flags==0: [T * 16] uint32 (t, head) -> row; Flags==1: [T * 2] uint32 (t, is3g) -> 8-row set!
	LutAddr     uint64 // [16] s8 kvalues_iq4nl (used by IQ4_NL only)
	OutAddr     uint64 // [T, 2560] f32 pleEmb
	T           uint32
	Flags       uint32 // 0 = legacy [T*16] row map, 1 = compact [T*2] 8-row set map
}

// pleDecodeRowIdx resolves the unique row index inside UniqRaw for (t, head) supporting both
// legacy row-level MapIdx[T*16] (Flags==0) and compact 8-row set MapIdx[T*2] (Flags!=0).
func pleDecodeRowIdx(kb *KernelBuilder, mapU32, t, head, flags uint32) uint32 {
	isSetMap := kb.INe(flags, kb.C0)
	rowPos := kb.IAdd(kb.Shl(t, kb.C4), head)
	setPos := kb.IAdd(kb.Shl(t, kb.C1), kb.Shr(head, kb.C3))
	rawIdx := kb.LoadU32(mapU32, kb.Select(kb.TU32, isSetMap, setPos, rowPos))
	setRowIdx := kb.IAdd(kb.Shl(rawIdx, kb.C3), kb.BitAnd(head, kb.C7))
	return kb.Select(kb.TU32, isSetMap, setRowIdx, rawIdx)
}

// PLEDecodeIQ4NLShader decodes compact deduplicated raw IQ4_NL rows directly into pleEmb[T, 2560] on GPU!
// Grid = (T, 1, 1), local_size_x = 256 (16 heads x 16 threads/head; each thread decodes 10 elements across 5 blocks).
func PLEDecodeIQ4NLShader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, false)
	smemLut, ptrSLut := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	T := kb.LoadPC(4, kb.TU32)

	lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(2, kb.TU64))
	kb.If(kb.ULt(lid, kb.C16), func() {
		kb.StoreSharedF32(smemLut, ptrSLut, lid, kb.LoadS8AsF32(lutS8, lid))
	})
	kb.WorkgroupBarrier()

	kb.If(kb.ULt(t, T), func() {
		rawU8 := kb.U64ToBuf(kb.PtrBufU8, kb.LoadPC(0, kb.TU64))
		mapU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		head := kb.Shr(lid, kb.C4)  // 0..15
		el16 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 15)) // 0..15 (splits each 32-elem IQ4_NL block into lo [0..15] and hi [16..31]!)
		c18 := kb.M.ConstantU32(kb.TU32, 18)
		c90 := kb.M.ConstantU32(kb.TU32, 90)
		c160 := kb.M.ConstantU32(kb.TU32, 160)
		c2560 := kb.M.ConstantU32(kb.TU32, 2560)
		c0F := kb.M.ConstantU32(kb.TU32, 0x0F)

		uIdx := pleDecodeRowIdx(kb, mapU32, t, head, kb.LoadPC(5, kb.TU32))
		rowByteOff := kb.IMul(uIdx, c90)
		outHeadBase := kb.IAdd(kb.IMul(t, c2560), kb.IMul(head, c160))

		for b := uint32(0); b < 5; b++ {
			bOff := kb.IAdd(rowByteOff, kb.IMul(kb.M.ConstantU32(kb.TU32, b), c18))
			d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(rawU8, bOff))
			qb := kb.LoadU8AsU32(rawU8, kb.IAdd(bOff, kb.IAdd(kb.C2, el16)))
			vLo := kb.FMul(d, kb.LoadSharedF32(smemLut, ptrSLut, kb.BitAnd(qb, c0F)))
			vHi := kb.FMul(d, kb.LoadSharedF32(smemLut, ptrSLut, kb.Shr(qb, kb.C4)))
			bOut := kb.IAdd(outHeadBase, kb.M.ConstantU32(kb.TU32, b*32))
			kb.StoreF32(outBuf, kb.IAdd(bOut, el16), vLo)
			kb.StoreF32(outBuf, kb.IAdd(bOut, kb.IAdd(el16, kb.C16)), vHi)
		}
	})
	return kb.EndMain()
}

// PLEDecodeQ8_0Shader decodes compact deduplicated raw Q8_0 rows (170 B/row = 5 blocks x 34 B) directly into pleEmb[T, 2560] on GPU.
// Zero LDS, zero barriers. Grid = (T, 1, 1), local_size_x = 256 (16 heads x 16 threads/head).
func PLEDecodeQ8_0Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, false)
	kb.BeginMain(localX)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	T := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		rawAddr := kb.LoadPC(0, kb.TU64)
		rawU8 := kb.U64ToBuf(kb.PtrBufU8, rawAddr)
		rawS8 := kb.U64ToBuf(kb.PtrBufS8, rawAddr)
		mapU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		head := kb.Shr(lid, kb.C4)                            // 0..15
		el16 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 15)) // 0..15
		c18 := kb.M.ConstantU32(kb.TU32, 18)
		c170 := kb.M.ConstantU32(kb.TU32, 170)
		c160 := kb.M.ConstantU32(kb.TU32, 160)
		c2560 := kb.M.ConstantU32(kb.TU32, 2560)

		uIdx := pleDecodeRowIdx(kb, mapU32, t, head, kb.LoadPC(5, kb.TU32))
		rowByteOff := kb.IMul(uIdx, c170)
		outHeadBase := kb.IAdd(kb.IMul(t, c2560), kb.IMul(head, c160))

		for b := uint32(0); b < 5; b++ {
			bOff := kb.IAdd(rowByteOff, kb.M.ConstantU32(kb.TU32, b*34))
			d := kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(rawU8, bOff))
			qLo := kb.LoadS8AsF32(rawS8, kb.IAdd(bOff, kb.IAdd(kb.C2, el16)))
			qHi := kb.LoadS8AsF32(rawS8, kb.IAdd(bOff, kb.IAdd(c18, el16)))
			bOut := kb.IAdd(outHeadBase, kb.M.ConstantU32(kb.TU32, b*32))
			kb.StoreF32(outBuf, kb.IAdd(bOut, el16), kb.FMul(d, qLo))
			kb.StoreF32(outBuf, kb.IAdd(bOut, kb.IAdd(el16, kb.C16)), kb.FMul(d, qHi))
		}
	})
	return kb.EndMain()
}

// PLEDecodeBF16Shader decodes compact deduplicated raw BF16 rows (320 B/row = 80 u32 pairs) directly into pleEmb[T, 2560] on GPU.
// Zero LDS, zero barriers. Grid = (T, 1, 1), local_size_x = 256 (16 heads x 16 threads/head).
func PLEDecodeBF16Shader() []uint32 {
	const localX = 256
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, false)
	kb.BeginMain(localX)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	T := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		rawU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		mapU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		head := kb.Shr(lid, kb.C4)                            // 0..15
		el16 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 15)) // 0..15 (each thread unpacks 5 pairs = 10 elems)
		c80 := kb.M.ConstantU32(kb.TU32, 80)
		c160 := kb.M.ConstantU32(kb.TU32, 160)
		c2560 := kb.M.ConstantU32(kb.TU32, 2560)

		uIdx := pleDecodeRowIdx(kb, mapU32, t, head, kb.LoadPC(5, kb.TU32))
		rowU32Off := kb.IMul(uIdx, c80)
		outHeadBase := kb.IAdd(kb.IMul(t, c2560), kb.IMul(head, c160))
		el16x2 := kb.Shl(el16, kb.C1)

		for b := uint32(0); b < 5; b++ {
			w := kb.LoadU32(rawU32, kb.IAdd(rowU32Off, kb.IAdd(kb.M.ConstantU32(kb.TU32, b*16), el16)))
			v0 := kb.UnpackBF16Low(w)
			v1 := kb.UnpackBF16Low(kb.Shr(w, kb.C16))
			pairOut := kb.IAdd(outHeadBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, b*32), el16x2))
			kb.StoreF32(outBuf, pairOut, v0)
			kb.StoreF32(outBuf, kb.IAdd(pairOut, kb.C1), v1)
		}
	})
	return kb.EndMain()
}

// Q16PushConst is the push constant block for per-32-col signed 15-bit Q16 compression / decompression (Section 5.2).
// Layout: values [Rows, Cols] S16 (stored in U16/S16), scales [Rows, Cols/32] F32 -> 5,440 B/row for Cols=2560!
type Q16PushConst struct {
	F32Addr   uint64
	Q16Addr   uint64
	ScaleAddr uint64
	Rows      uint32
	Cols      uint32
}

// CompressQ16Shader compresses F32[Rows, Cols] -> per-32-col signed 15-bit Q16 ([-32767, +32767]) + FP32 scale!
// Zero LDS, zero workgroup barriers: 1 Wave32 subgroup = 1 exact 32-col Q16 group!
// Grid = (Cols/32, Rows, 1), local_size_x = 32.
func CompressQ16Shader() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	tS16 := kb.M.TypeInt(16, 1)
	tArrS16 := kb.M.TypeRuntimeArray(tS16, 2)
	tBufS16 := kb.M.TypeStruct(tArrS16)
	kb.M.Decorate(tBufS16, DecBlock)
	kb.M.MemberDecorate(tBufS16, 0, DecOffset, 0)
	ptrBufS16 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tBufS16)
	ptrS16 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tS16)

	kb.BeginMain(localX)
	g := kb.WGIdX()
	row := kb.WGIdY()
	lane := kb.SubLane()
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	nGroups := kb.Shr(cols, kb.C5)

	kb.If(kb.LogAnd(kb.ULt(row, rows), kb.ULt(g, nGroups)), func() {
		f32Buf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		q16Buf := kb.U64ToBuf(ptrBufS16, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		cfMax := kb.M.ConstantF32(kb.TF32, 32767.0)
		cfMin := kb.M.ConstantF32(kb.TF32, -32767.0)
		cfInvMax := kb.M.ConstantF32(kb.TF32, 1.0/32767.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		idx := kb.IAdd(kb.IMul(row, cols), kb.IAdd(kb.Shl(g, kb.C5), lane))
		v := kb.LoadF32(f32Buf, idx)
		maxAbs := kb.SubgroupFMax(kb.FAbs(v))
		sc := kb.FMul(maxAbs, cfInvMax)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax, maxAbs), kb.CF0)

		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scBuf, kb.IAdd(kb.IMul(row, nGroups), g), sc)
		})
		qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(v, invSc)), cfMin, cfMax)
		qs32 := kb.M.NewID()
		kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
		qs16 := kb.M.NewID()
		kb.M.Op(OpSConvert, tS16, qs16, qs32)
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrS16, p, q16Buf, kb.C0, idx)
		kb.M.Op(OpStore, p, qs16, MemAccessAligned, 2)
	})
	return kb.EndMain()
}

// PrefillMTPEmbNormPushConst is for PrefillMTPEmbNormF16Shader (40 bytes).
// Decodes compact raw IQ4_XS token embedding rows [T, D/256 * 136 B] directly on GPU,
// applies RMSNorm(emb, preFcNormEmb), and stores packed FP16 [T, D] to OutF16Addr!
type PrefillMTPEmbNormPushConst struct {
	RawAddr    uint64 // [T, 10*136 B] raw IQ4_XS embedding rows in HOST_CACHED ws.HostR
	LutAddr    uint64 // [16] int8 IQ4_NL LUT in VRAM
	NormWAddr  uint64 // [D] F32 pre_fc_norm_embedding in VRAM
	OutF16Addr uint64 // [T, D] packed FP16 -> ws.XFP16
	T          uint32
	D          uint32 // 2560
}

// PrefillMTPEmbNormF16Shader runs Grid=(T, 1, 1), local_size_x=320 (10 Wave32s = 1 wave per 256-elem IQ4_XS block).
func PrefillMTPEmbNormF16Shader() []uint32 {
	const localX = 320
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemLut, ptrSLut := kb.DeclareWorkgroupF32(16)
	smemSq, ptrSSq := kb.DeclareWorkgroupF32(10)
	kb.BeginMain(localX)

	tok := kb.WGIdX()
	lid := kb.LocalIdx()
	blkIdx := kb.Shr(lid, kb.C5) // 0..9
	lane := kb.SubLane()         // 0..31
	T := kb.LoadPC(4, kb.TU32)
	D := kb.LoadPC(5, kb.TU32)

	kb.If(kb.ULt(tok, T), func() {
		rawU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
		normWV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
		outU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))

		kb.If(kb.ULt(lid, kb.C16), func() {
			kb.StoreSharedF32(smemLut, ptrSLut, lid, kb.LoadS8AsF32(lutS8, lid))
		})
		kb.WorkgroupBarrier()

		nBlks := kb.Shr(D, kb.C8) // 10
		c34 := kb.M.ConstantU32(kb.TU32, 34)
		c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
		cf32 := kb.M.ConstantF32(kb.TF32, 32.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

		bU32Off := kb.IMul(kb.IAdd(kb.IMul(tok, nBlks), blkIdx), c34)
		w0 := kb.LoadU32(rawU32, bU32Off)
		d := kb.UnpackFP16Low(w0)
		scalesH := kb.Shr(w0, kb.C16)
		w1 := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.C1))

		ib := kb.Shr(lane, kb.C2)    // 0..7
		j4 := kb.BitAnd(lane, kb.C3) // 0..3
		lo4 := kb.BitAnd(kb.Shr(w1, kb.Shl(ib, kb.C2)), c0F)
		hi2 := kb.BitAnd(kb.Shr(scalesH, kb.Shl(ib, kb.C1)), kb.C3)
		ls := kb.BitOr(lo4, kb.Shl(hi2, kb.C4))
		dl := kb.FMul(d, kb.FSub(kb.U32ToF32(ls), cf32))

		qWord := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.IAdd(kb.C2, lane)))
		var loVals [4]uint32
		var hiVals [4]uint32
		sq := kb.CF0
		for bi := uint32(0); bi < 4; bi++ {
			qByte := kb.Shr(qWord, kb.M.ConstantU32(kb.TU32, bi*8))
			lv := kb.FMul(dl, kb.LoadSharedF32(smemLut, ptrSLut, kb.BitAnd(qByte, c0F)))
			hv := kb.FMul(dl, kb.LoadSharedF32(smemLut, ptrSLut, kb.BitAnd(kb.Shr(qByte, kb.C4), c0F)))
			loVals[bi] = lv
			hiVals[bi] = hv
			sq = kb.FMA(lv, lv, sq)
			sq = kb.FMA(hv, hv, sq)
		}
		wSq := kb.SubgroupFAdd(sq)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemSq, ptrSSq, blkIdx, wSq)
		})
		kb.WorkgroupBarrier()

		totSq := kb.LoadSharedF32(smemSq, ptrSSq, kb.C0)
		for i := uint32(1); i < 10; i++ {
			totSq = kb.FAdd(totSq, kb.LoadSharedF32(smemSq, ptrSSq, kb.M.ConstantU32(kb.TU32, i)))
		}
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(totSq, kb.U32ToF32(D)), cfEps)))

		colLoV4 := kb.IAdd(kb.Shl(blkIdx, kb.C6), kb.IAdd(kb.Shl(ib, kb.C3), j4)) // colLoBase / 4
		colHiV4 := kb.IAdd(colLoV4, kb.C4)                                       // colHiBase / 4
		nwLo := kb.LoadVec4F32(normWV4, colLoV4)
		nwHi := kb.LoadVec4F32(normWV4, colHiV4)
		outTokBase := kb.IMul(tok, kb.Shr(D, kb.C1))
		outLoOff := kb.IAdd(outTokBase, kb.Shl(colLoV4, kb.C1))
		outHiOff := kb.IAdd(outTokBase, kb.Shl(colHiV4, kb.C1))
		var oLo [4]uint32
		var oHi [4]uint32
		for bi := uint32(0); bi < 4; bi++ {
			oLo[bi] = kb.FMul(kb.FMul(loVals[bi], kb.Extract(kb.TF32, nwLo, bi)), rs)
			oHi[bi] = kb.FMul(kb.FMul(hiVals[bi], kb.Extract(kb.TF32, nwHi, bi)), rs)
		}
		kb.StoreU32(outU32, outLoOff, kb.PackHalf2x16(oLo[0], oLo[1]))
		kb.StoreU32(outU32, kb.IAdd(outLoOff, kb.C1), kb.PackHalf2x16(oLo[2], oLo[3]))
		kb.StoreU32(outU32, outHiOff, kb.PackHalf2x16(oHi[0], oHi[1]))
		kb.StoreU32(outU32, kb.IAdd(outHiOff, kb.C1), kb.PackHalf2x16(oHi[2], oHi[3]))
	})
	return kb.EndMain()
}

// PrefillHCWriteNormPushConst is the push constant block for PrefillHCWriteNormQ16Shader:
// Fuses (1) Q16/F32 residual load, (2) Q16/F32 prevOut * 2*sigmoid(inj/4) update,
// (3) IN-REGISTER ESP steering h -= s * (h . v) * v (0 extra VRAM traffic, compatible with Q16!),
// (4) Q16/F32 residual writeback, and (5) RMSNorm -> XN output!
type PrefillHCWriteNormPushConst struct {
	RFullAddr     uint64  // [T, 4, 2560] f32
	RQ16Addr      uint64  // [T, 4, 2560] s16
	RQ16ScaleAddr uint64  // [T, 4, 80] f32
	PrevOutAddr   uint64  // [T, 2560] f32 (or DmQ16 s16 when PrevIsQ16=1)
	PrevScAddr    uint64  // [T, 80] f32 (DmQ16Scale when PrevIsQ16=1)
	PrevInjAddr   uint64  // [T, 4] f32
	NormWAddr     uint64  // [4, 2560] f32
	XNOutAddr     uint64  // [T, 4, 2560] f32
	ESPDirAddr    uint64  // [2560] f32 (0 if disabled)
	ESPScale      float32 // scalar norm
	T             uint32
	// Flags bitmask:
	//   bit 0: HasPrev
	//   bit 1: DoNorm
	//   bit 2: UseQ16In
	//   bit 3: UseQ16Out
	//   bit 4: PrevIsQ16
	//   bit 5: ESPOn
	Flags uint32
}

// PrefillHCWriteNormQ16Shader fuses HC residual write + in-register ESP + Q16 compression + RMSNorm across ALL 4 streams
// of token t in ONE WG! Loads PrevOut[t, 0..2559] ONCE into VGPRs instead of 4x across 4 CUs (-41 GB DRAM traffic at 18K!).
// Phase 10.6e 128-bit vectorized rewrite (local_size_x = 160 = 5 Wave32s, 2 iters x 8 elems/thread = 2560 exact):
//   - 100% coalesced 128-bit LoadVec4U32 / StoreVec4U32 for Q16 & FP16 (512B GDDR6 bursts, ZERO scalar 16-bit loads!)
//   - 100% coalesced 128-bit LoadVec4F32 / StoreVec4F32 for F32 RFull / PrevOut / NormW / ESPDir!
//   - 4 consecutive lanes = 1 exact 32-elem Q16 group -> 2x SubgroupShuffleXorF32 (ZERO LDS/barriers for Q16!)
// Grid = (T, 1, 1), local_size_x = 160.
func PrefillHCWriteNormQ16Shader() []uint32 {
	const localX = 160
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeF32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemRed, ptrSRed := kb.DeclareWorkgroupF32(20) // 4 streams x 5 waves (eliminates 4 WG barriers!)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var regH [2][8]uint32 // 16 elements/thread (160 * 16 = 2560) stay 100% in VGPRs!
	var regP [2][8]uint32 // PrevOut[t, d] loaded ONCE and reused across all 4 HC streams!
	for it := 0; it < 2; it++ {
		for j := 0; j < 8; j++ {
			regH[it][j] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, regH[it][j], StorageFunction)
			regP[it][j] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, regP[it][j], StorageFunction)
		}
	}

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..4
	T := kb.LoadPC(10, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		rFullV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		rQ16V4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
		rQ16ScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		prevAddr := kb.LoadPC(3, kb.TU64)
		prevF32V4 := kb.U64ToBuf(kb.PtrBufVec4F32, prevAddr)
		prevQ16V4 := kb.U64ToBuf(kb.PtrBufVec4U32, prevAddr)
		prevScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
		prevInjBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
		normWV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(6, kb.TU64))
		xnOutAddr := kb.LoadPC(7, kb.TU64)
		xnOutF32V4 := kb.U64ToBuf(kb.PtrBufVec4F32, xnOutAddr)
		xnOutF16V4 := kb.U64ToBuf(kb.PtrBufVec4U32, xnOutAddr)
		espAddr := kb.LoadPC(8, kb.TU64)
		espScale := kb.LoadPC(9, kb.TF32)
		flags := kb.LoadPC(11, kb.TU32)

		hasPrev := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
		doNorm := kb.INe(kb.BitAnd(flags, kb.C2), kb.C0)
		useQ16In := kb.INe(kb.BitAnd(flags, kb.C4), kb.C0)
		useQ16Out := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)
		prevIsQ16 := kb.INe(kb.BitAnd(flags, kb.C16), kb.C0)
		espNonZero := kb.INe(kb.BitOr(kb.U64ToU32(espAddr), kb.U64ToU32(kb.ShrU64(espAddr, kb.C32))), kb.C0)
		espOn := kb.LogAnd(kb.INe(kb.BitAnd(flags, kb.C32), kb.C0), espNonZero)
		espAdd := kb.INe(kb.BitAnd(flags, kb.M.ConstantU32(kb.TU32, 128)), kb.C0)
		xnOutF16 := kb.INe(kb.BitAnd(flags, kb.M.ConstantU32(kb.TU32, 64)), kb.C0)
		isGrpLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)

		cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)
		c80 := kb.M.ConstantU32(kb.TU32, 80)
		c160 := kb.M.ConstantU32(kb.TU32, 160)
		c320 := kb.M.ConstantU32(kb.TU32, 320)
		c640 := kb.M.ConstantU32(kb.TU32, 640)
		c1280 := kb.M.ConstantU32(kb.TU32, 1280)
		c2560 := kb.M.ConstantU32(kb.TU32, 2560)
		cf2 := kb.M.ConstantF32(kb.TF32, 2.0)
		cfInv2560 := kb.M.ConstantF32(kb.TF32, 1.0/2560.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
		cfMax15 := kb.M.ConstantF32(kb.TF32, 32767.0)
		cfMin15 := kb.M.ConstantF32(kb.TF32, -32767.0)
		cfInv15 := kb.M.ConstantF32(kb.TF32, 1.0/32767.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		t80 := kb.IMul(t, c80)
		t320 := kb.IMul(t, c320)
		t640 := kb.IMul(t, c640)
		t1280 := kb.IMul(t, c1280)
		t2560 := kb.IMul(t, c2560)
		t4 := kb.Shl(t, kb.C2)

		var blk8 [2]uint32
		var grp [2]uint32
		var dV4 [2]uint32
		blk8[0] = lid
		blk8[1] = kb.IAdd(lid, c160)
		for it := 0; it < 2; it++ {
			grp[it] = kb.Shr(blk8[it], kb.C2) // 0..79
			dV4[it] = kb.Shl(blk8[it], kb.C1) // 0..638 (step 2)
		}

		// Step 0: Load PrevOut[t, 0..2559] ONCE via 128-bit LoadVec4 into regP[0..1][0..7]!
		kb.If(hasPrev, func() {
			kb.IfElse(prevIsQ16, func() {
				for it := 0; it < 2; it++ {
					psc := kb.LoadF32(prevScBuf, kb.IAdd(t80, grp[it]))
					uv := kb.LoadVec4U32NT(prevQ16V4, kb.IAdd(t320, blk8[it]))
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(kb.TU32, uv, wi)
						v0 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C0, kb.C16)), psc)
						v1 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C16, kb.C16)), psc)
						kb.M.Op(OpStore, regP[it][wi*2+0], v0)
						kb.M.Op(OpStore, regP[it][wi*2+1], v1)
					}
				}
			}, func() {
				for it := 0; it < 2; it++ {
					v0 := kb.LoadVec4F32(prevF32V4, kb.IAdd(t640, dV4[it]))
					v1 := kb.LoadVec4F32(prevF32V4, kb.IAdd(t640, kb.IAdd(dV4[it], kb.C1)))
					for j := uint32(0); j < 4; j++ {
						kb.M.Op(OpStore, regP[it][j], kb.Extract(kb.TF32, v0, j))
						kb.M.Op(OpStore, regP[it][j+4], kb.Extract(kb.TF32, v1, j))
					}
				}
			})
		})

		// Loop across all 4 HC streams c = 0..3!
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(c uint32) {
			c320Off := kb.IMul(c, c320)
			c640Off := kb.IMul(c, c640)
			tcV8Base := kb.IAdd(t1280, c320Off)
			tcV4Base := kb.IAdd(t2560, c640Off)
			tcGrpBase := kb.IAdd(t320, kb.IMul(c, c80))

			rawInj := kb.LoadF32(prevInjBuf, kb.IAdd(t4, c))
			gain := kb.Select(kb.TF32, hasPrev, kb.FMul(cf2, kb.Sigmoid(kb.FMul(rawInj, kb.CFQuarter))), kb.CF0)

			// Step 1: Load R[t, c, d] via 128-bit LoadVec4 -> regH[0..1][0..7]
			kb.IfElse(useQ16In, func() {
				for it := 0; it < 2; it++ {
					sc := kb.LoadF32(rQ16ScBuf, kb.IAdd(tcGrpBase, grp[it]))
					uv := kb.LoadVec4U32NT(rQ16V4, kb.IAdd(tcV8Base, blk8[it]))
					for wi := uint32(0); wi < 4; wi++ {
						w := kb.Extract(kb.TU32, uv, wi)
						v0 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C0, kb.C16)), sc)
						v1 := kb.FMul(kb.S32ToF32(kb.BitFieldSExtract(w, kb.C16, kb.C16)), sc)
						kb.M.Op(OpStore, regH[it][wi*2+0], v0)
						kb.M.Op(OpStore, regH[it][wi*2+1], v1)
					}
				}
			}, func() {
				for it := 0; it < 2; it++ {
					v0 := kb.LoadVec4F32(rFullV4, kb.IAdd(tcV4Base, dV4[it]))
					v1 := kb.LoadVec4F32(rFullV4, kb.IAdd(tcV4Base, kb.IAdd(dV4[it], kb.C1)))
					for j := uint32(0); j < 4; j++ {
						kb.M.Op(OpStore, regH[it][j], kb.Extract(kb.TF32, v0, j))
						kb.M.Op(OpStore, regH[it][j+4], kb.Extract(kb.TF32, v1, j))
					}
				}
			})
			kb.If(hasPrev, func() {
				for it := 0; it < 2; it++ {
					for j := 0; j < 8; j++ {
						hv := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, hv, regH[it][j])
						pv := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, pv, regP[it][j])
						kb.M.Op(OpStore, regH[it][j], kb.FMA(pv, gain, hv))
					}
				}
			})

			// Step 2: IN-REGISTER ESP steering h -= espScale * (h . v) * v (128-bit LoadVec4F32!)
			kb.If(espOn, func() {
				espV4 := kb.U64ToBuf(kb.PtrBufVec4F32, espAddr)
				dotPart := kb.CF0
				var ev0 [2]uint32
				var ev1 [2]uint32
				for it := 0; it < 2; it++ {
					ev0[it] = kb.LoadVec4F32(espV4, dV4[it])
					ev1[it] = kb.LoadVec4F32(espV4, kb.IAdd(dV4[it], kb.C1))
					for j := uint32(0); j < 4; j++ {
						h0 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, h0, regH[it][j])
						h1 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, h1, regH[it][j+4])
						dotPart = kb.FMA(h0, kb.Extract(kb.TF32, ev0[it], j), dotPart)
						dotPart = kb.FMA(h1, kb.Extract(kb.TF32, ev1[it], j), dotPart)
					}
				}
				subD := kb.SubgroupFAdd(dotPart)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subD) })
				kb.WorkgroupBarrier()
				proj := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
				for s := uint32(1); s < 5; s++ {
					proj = kb.FAdd(proj, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, s)))
				}
				kb.WorkgroupBarrier()
				projCoeff := kb.FMul(espScale, proj)
				addCoeff := kb.FSub(kb.CF0, espScale)
				coeff := kb.Select(kb.TF32, espAdd, addCoeff, projCoeff)
				for it := 0; it < 2; it++ {
					for j := uint32(0); j < 4; j++ {
						h0 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, h0, regH[it][j])
						h1 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, h1, regH[it][j+4])
						kb.M.Op(OpStore, regH[it][j], kb.FSub(h0, kb.FMul(coeff, kb.Extract(kb.TF32, ev0[it], j))))
						kb.M.Op(OpStore, regH[it][j+4], kb.FSub(h1, kb.FMul(coeff, kb.Extract(kb.TF32, ev1[it], j))))
					}
				}
			})

			// Step 3: Write back updated R via 128-bit StoreVec4 while accumulating sumSq!
			// Skip identity writeback when !hasPrev && !espOn && useQ16In == useQ16Out (saves 671 MB GDDR6 on L0 & MTP!).
			q16FormatDiff := kb.INe(kb.BitAnd(flags, kb.C4), kb.Shr(kb.BitAnd(flags, kb.C8), kb.C1))
			needWriteBack := kb.LogOr(hasPrev, kb.LogOr(espOn, q16FormatDiff))
			sumSqPart := kb.CF0
			for it := 0; it < 2; it++ {
				var hv [8]uint32
				for j := 0; j < 8; j++ {
					hv[j] = kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, hv[j], regH[it][j])
					sumSqPart = kb.FMA(hv[j], hv[j], sumSqPart)
				}
				kb.If(needWriteBack, func() {
					kb.IfElse(useQ16Out, func() {
						m0 := kb.FMax(kb.FMax(kb.FAbs(hv[0]), kb.FAbs(hv[1])), kb.FMax(kb.FAbs(hv[2]), kb.FAbs(hv[3])))
						m1 := kb.FMax(kb.FMax(kb.FAbs(hv[4]), kb.FAbs(hv[5])), kb.FMax(kb.FAbs(hv[6]), kb.FAbs(hv[7])))
						maxAbs := kb.FMax(m0, m1)
						maxAbs = kb.FMax(maxAbs, kb.SubgroupShuffleXorF32(maxAbs, kb.C1))
						maxAbs = kb.FMax(maxAbs, kb.SubgroupShuffleXorF32(maxAbs, kb.C2))
						sc := kb.FMul(maxAbs, cfInv15)
						invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax15, maxAbs), kb.CF0)
						kb.If(isGrpLeader, func() {
							kb.StoreF32(rQ16ScBuf, kb.IAdd(tcGrpBase, grp[it]), sc)
						})
						var pk [4]uint32
						for wi := 0; wi < 4; wi++ {
							qf0 := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(hv[wi*2+0], invSc)), cfMin15, cfMax15)
							qf1 := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(hv[wi*2+1], invSc)), cfMin15, cfMax15)
							q0 := kb.M.NewID()
							kb.M.Op(OpConvertFToS, kb.TS32, q0, qf0)
							q1 := kb.M.NewID()
							kb.M.Op(OpConvertFToS, kb.TS32, q1, qf1)
							pk[wi] = kb.BitOr(kb.BitAnd(kb.BitcastU32(q0), cFFFF), kb.Shl(kb.BitAnd(kb.BitcastU32(q1), cFFFF), kb.C16))
						}
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, pk[0], pk[1], pk[2], pk[3])
						kb.StoreVec4U32NT(rQ16V4, kb.IAdd(tcV8Base, blk8[it]), v4)
					}, func() {
						v0 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4F32, v0, hv[0], hv[1], hv[2], hv[3])
						v1 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4F32, v1, hv[4], hv[5], hv[6], hv[7])
						kb.StoreVec4F32(rFullV4, kb.IAdd(tcV4Base, dV4[it]), v0)
						kb.StoreVec4F32(rFullV4, kb.IAdd(tcV4Base, kb.IAdd(dV4[it], kb.C1)), v1)
					})
				})
			}

			// Step 4: Optional RMSNorm directly from registers regH -> 128-bit StoreVec4 XNOut!
			kb.If(doNorm, func() {
				c5 := kb.M.ConstantU32(kb.TU32, 5)
				redBase := kb.IMul(c, c5)
				subS := kb.SubgroupFAdd(sumSqPart)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, kb.IAdd(redBase, subID), subS) })
				kb.WorkgroupBarrier()
				totSq := kb.LoadSharedF32(smemRed, ptrSRed, redBase)
				for s := uint32(1); s < 5; s++ {
					totSq = kb.FAdd(totSq, kb.LoadSharedF32(smemRed, ptrSRed, kb.IAdd(redBase, kb.M.ConstantU32(kb.TU32, s))))
				}
				invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv2560), cfEps)))
				for it := 0; it < 2; it++ {
					nw0 := kb.LoadVec4F32(normWV4, kb.IAdd(c640Off, dV4[it]))
					nw1 := kb.LoadVec4F32(normWV4, kb.IAdd(c640Off, kb.IAdd(dV4[it], kb.C1)))
					var xv [8]uint32
					for j := uint32(0); j < 4; j++ {
						h0 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, h0, regH[it][j])
						h1 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, h1, regH[it][j+4])
						xv[j] = kb.FMul(kb.FMul(h0, invRMS), kb.Extract(kb.TF32, nw0, j))
						xv[j+4] = kb.FMul(kb.FMul(h1, invRMS), kb.Extract(kb.TF32, nw1, j))
					}
					kb.IfElse(xnOutF16, func() {
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.PackHalf2x16(xv[0], xv[1]),
							kb.PackHalf2x16(xv[2], xv[3]),
							kb.PackHalf2x16(xv[4], xv[5]),
							kb.PackHalf2x16(xv[6], xv[7]),
						)
						kb.StoreVec4U32NT(xnOutF16V4, kb.IAdd(tcV8Base, blk8[it]), v4)
					}, func() {
						v0 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4F32, v0, xv[0], xv[1], xv[2], xv[3])
						v1 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4F32, v1, xv[4], xv[5], xv[6], xv[7])
						kb.StoreVec4F32(xnOutF32V4, kb.IAdd(tcV4Base, dV4[it]), v0)
						kb.StoreVec4F32(xnOutF32V4, kb.IAdd(tcV4Base, kb.IAdd(dV4[it], kb.C1)), v1)
					})
				}
			})
		})
	})
	return kb.EndMain()
}

// PrefillGDNConvPushConst is the push constant block for PrefillGDNConvShader (parallel across T tokens!).
type PrefillGDNConvPushConst struct {
	QKVInAddr  uint64 // [T, 10240] f32
	QKVOutAddr uint64 // [T, 10240] f32
	HistAddr   uint64 // [3, 10240] f32 (in: pre-chunk hist; out: last 3 tokens of chunk!)
	WeightAddr uint64 // [10240, 4] f32
	T          uint32
	Pad        uint32
}

// PrefillGDNConvShader computes causal depthwise Conv1D (kernel=4) + SiLU in parallel across all T chunk tokens!
// Grid = (10240/128, T, 1), local_size_x = 128. (Separate 1-WG-per-128-ch pass updates HistAddr after!)
func PrefillGDNConvShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, false)
	kb.BeginMain(localX)

	ch := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	t := kb.WGIdY()
	T := kb.LoadPC(4, kb.TU32)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)

	kb.If(kb.LogAnd(kb.ULt(ch, c10240), kb.ULt(t, T)), func() {
		inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		wb := kb.Shl(ch, kb.C2)
		loadTap := func(tap uint32) uint32 {
			// Window [hist[0], hist[1], hist[2], in[0..T-1]] -> position (t + tap)
			pos := kb.IAdd(t, kb.M.ConstantU32(kb.TU32, tap))
			isHist := kb.ULt(pos, kb.C3)
			hSlot := kb.Select(kb.TU32, isHist, pos, kb.C0)
			inSlot := kb.Select(kb.TU32, isHist, kb.C0, kb.ISub(pos, kb.C3))
			hv := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hSlot, c10240), ch))
			iv := kb.LoadF32(inBuf, kb.IAdd(kb.IMul(inSlot, c10240), ch))
			return kb.Select(kb.TF32, isHist, hv, iv)
		}
		acc := kb.FMul(kb.LoadF32(wBuf, wb), loadTap(0))
		acc = kb.FMA(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1)), loadTap(1), acc)
		acc = kb.FMA(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2)), loadTap(2), acc)
		acc = kb.FMA(kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3)), loadTap(3), acc)
		kb.StoreF32(outBuf, kb.IAdd(kb.IMul(t, c10240), ch), kb.SiLU(acc))
	})
	return kb.EndMain()
}

// PrefillGDNConvHistUpdateShader updates HistAddr[0..2, ch] after PrefillGDNConvShader completes (race-free!).
// Supports Pad&1: QKVInAddr is packed FP16 (unpacks to F32 HistAddr for Decode compatibility!).
// Grid = (10240/128, 1, 1), local_size_x = 128.
func PrefillGDNConvHistUpdateShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, false)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var ivVar [3]uint32
	for j := 0; j < 3; j++ {
		ivVar[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, ivVar[j], StorageFunction)
	}

	ch := kb.GIdX()
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	c5120 := kb.M.ConstantU32(kb.TU32, 5120)
	T := kb.LoadPC(4, kb.TU32)
	inIsF16 := kb.INe(kb.BitAnd(kb.LoadPC(5, kb.TU32), kb.C1), kb.C0)
	isOddCh := kb.INe(kb.BitAnd(ch, kb.C1), kb.C0)
	chPair := kb.Shr(ch, kb.C1)
	kb.If(kb.ULt(ch, c10240), func() {
		inAddr := kb.LoadPC(0, kb.TU64)
		inBuf := kb.U64ToBuf(kb.PtrBufF32, inAddr)
		inU32Buf := kb.U64ToBuf(kb.PtrBufU32, inAddr)
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		var newH [3]uint32
		for j := uint32(0); j < 3; j++ {
			idx := kb.IAdd(T, kb.M.ConstantU32(kb.TU32, j))
			isHist := kb.ULt(idx, kb.C3)
			hSlot := kb.Select(kb.TU32, isHist, idx, kb.C0)
			inSlot := kb.Select(kb.TU32, isHist, kb.C0, kb.ISub(idx, kb.C3))
			hv := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hSlot, c10240), ch))
			kb.IfElse(inIsF16, func() {
				pk := kb.LoadU32(inU32Buf, kb.IAdd(kb.IMul(inSlot, c5120), chPair))
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, pk)
				kb.M.Op(OpStore, ivVar[j], kb.Select(kb.TF32, isOddCh, kb.Extract(kb.TF32, p2, 1), kb.Extract(kb.TF32, p2, 0)))
			}, func() {
				kb.M.Op(OpStore, ivVar[j], kb.LoadF32(inBuf, kb.IAdd(kb.IMul(inSlot, c10240), ch)))
			})
			iv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, iv, ivVar[j])
			newH[j] = kb.Select(kb.TF32, isHist, hv, iv)
		}
		for j := uint32(0); j < 3; j++ {
			kb.StoreF32(histBuf, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, j), c10240), ch), newH[j])
		}
	})
	return kb.EndMain()
}

// PrefillGDNScanShader runs the 192-WG (48 heads x 4 vi-blocks) zero-barrier register-resident GDN recurrence scan!
// Each WG has local_size_x = 128 (4 Wave32s, 32 vi cols x 4 ki-strips = 32 VGPRs/thread, 0 scratch spills!).
// The 4 ki-strips for each vi sit in adjacent lanes (lane & 3), reducing kv and out via 2 SubgroupShuffleXor ops
// (0 LDS traffic, 0 inner WorkgroupBarriers!). Q/K/decay/beta are prefetched in 16-token chunks into 16 KB LDS
// (40x fewer barriers: 0.125 barriers/tok vs 5.0 barriers/tok; 4x WG occupancy: 192 WGs across 64 CUs!).
// Follow with PrefillGDNOutNormShader (Grid = (48, T, 1)) for parallel per-head RMSNorm + sigmoid(z).
// Grid = (48, 4, 1), local_size_x = 128. Uses GDNRecurrenceBatchPushConst.
func PrefillGDNScanShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemQ, ptrSQ := kb.DeclareWorkgroupF32(16 * 128) // 8 KB
	smemK, ptrSK := kb.DeclareWorkgroupF32(16 * 128) // 8 KB
	smemDec, ptrSDec := kb.DeclareWorkgroupF32(16)
	smemBet, ptrSBet := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var regS [32]uint32
	for j := 0; j < 32; j++ {
		regS[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, regS[j], StorageFunction)
	}

	h := kb.WGIdX()    // 0..47
	vBlk := kb.WGIdY() // 0..3 (each block handles 32 vi cols!)
	lid := kb.LocalIdx()

	vLocal := kb.Shr(lid, kb.C2)    // 0..31
	kiStrip := kb.BitAnd(lid, kb.C3) // 0..3 (adjacent 4 lanes in same Wave32!)
	vi := kb.IAdd(kb.Shl(vBlk, kb.C5), vLocal)
	kiBase := kb.Shl(kiStrip, kb.C5)

	qkvBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	alphaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	betaBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	dtBiasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	ssmABuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	stateBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(10, kb.TU64))
	batchT := kb.LoadPC(11, kb.TU32)

	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c2048 := kb.M.ConstantU32(kb.TU32, 2048)
	c4096 := kb.M.ConstantU32(kb.TU32, 4096)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	c16384 := kb.M.ConstantU32(kb.TU32, 16384)
	cfInvSqrt128 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(128.0)))
	cf20 := kb.M.ConstantF32(kb.TF32, 20.0)

	gIdx := kb.BitAnd(h, kb.M.ConstantU32(kb.TU32, 15)) // Tiled grouping: vh % 16 (Section 2.1!)
	gOff := kb.Shl(gIdx, kb.C7)
	hOff := kb.Shl(h, kb.C7)
	sBase := kb.IMul(h, c16384)
	dtBias := kb.LoadF32(dtBiasBuf, h)
	ssmA := kb.LoadF32(ssmABuf, h)

	// Load state S[h, kiBase..kiBase+31, vi] ONCE into 32 flat VGPRs!
	for j := uint32(0); j < 32; j++ {
		ki := kb.IAdd(kiBase, kb.M.ConstantU32(kb.TU32, j))
		sv := kb.LoadF32(stateBuf, kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi)))
		kb.M.Op(OpStore, regS[j], sv)
	}

	// Outer loop: 16-token LDS prefetch blocks (only 2 barriers per 16 tokens = 40x reduction!)
	kb.ForU32(kb.C0, batchT, kb.C16, func(t0 uint32) {
		// 1. Coalesced 128-thread prefetch of Q & K for up to 16 tokens into LDS (lid = dim 0..127!)
		for dt := uint32(0); dt < 16; dt++ {
			step := kb.IAdd(t0, kb.M.ConstantU32(kb.TU32, dt))
			ok := kb.ULt(step, batchT)
			sSafe := kb.Select(kb.TU32, ok, step, kb.C0)
			qkvBase := kb.IMul(sSafe, c10240)
			smIdx := kb.IAdd(kb.M.ConstantU32(kb.TU32, dt*128), lid)
			qv := kb.FMul(kb.LoadF32(qkvBuf, kb.IAdd(qkvBase, kb.IAdd(gOff, lid))), cfInvSqrt128)
			kv := kb.LoadF32(qkvBuf, kb.IAdd(qkvBase, kb.IAdd(c2048, kb.IAdd(gOff, lid))))
			kb.StoreSharedF32(smemQ, ptrSQ, smIdx, kb.Select(kb.TF32, ok, qv, kb.CF0))
			kb.StoreSharedF32(smemK, ptrSK, smIdx, kb.Select(kb.TF32, ok, kv, kb.CF0))
		}
		// Threads 0..15 compute decay & beta for the 16 tokens in parallel!
		kb.If(kb.ULt(lid, kb.C16), func() {
			step := kb.IAdd(t0, lid)
			ok := kb.ULt(step, batchT)
			sSafe := kb.Select(kb.TU32, ok, step, kb.C0)
			abIdx := kb.IAdd(kb.IMul(sSafe, c48), h)
			aRaw := kb.FAdd(kb.LoadF32(alphaBuf, abIdx), dtBias)
			sp := kb.Select(kb.TF32, kb.FGt(aRaw, cf20), aRaw, kb.Log(kb.FAdd(kb.CF1, kb.Exp(aRaw))))
			dec := kb.Exp(kb.FMul(ssmA, sp))
			bet := kb.Sigmoid(kb.LoadF32(betaBuf, abIdx))
			kb.StoreSharedF32(smemDec, ptrSDec, lid, kb.Select(kb.TF32, ok, dec, kb.CF1))
			kb.StoreSharedF32(smemBet, ptrSBet, lid, kb.Select(kb.TF32, ok, bet, kb.CF0))
		})
		kb.WorkgroupBarrier()

		// 2. Inner 16-token scan with ZERO WorkgroupBarriers (pure VGPR + LDS + 2-op ShuffleXor)!
		rem := kb.ISub(batchT, t0)
		nStep := kb.Select(kb.TU32, kb.ULt(rem, kb.C16), rem, kb.C16)
		kb.ForU32(kb.C0, nStep, kb.C1, func(dt uint32) {
			step := kb.IAdd(t0, dt)
			smOff := kb.IAdd(kb.Shl(dt, kb.C7), kiBase)
			decay := kb.LoadSharedF32(smemDec, ptrSDec, dt)
			beta := kb.LoadSharedF32(smemBet, ptrSBet, dt)
			vVal := kb.LoadF32(qkvBuf, kb.IAdd(kb.IMul(step, c10240), kb.IAdd(c4096, kb.IAdd(hOff, vi))))

			kvPart := kb.CF0
			for j := uint32(0); j < 32; j++ {
				sv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, sv, regS[j])
				decS := kb.FMul(sv, decay)
				kb.M.Op(OpStore, regS[j], decS)
				kvPart = kb.FMA(decS, kb.LoadSharedF32(smemK, ptrSK, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, j))), kvPart)
			}
			// 4-way intra-wave ShuffleXor reduction across the 4 ki-strips (0 LDS, 0 Barriers!)
			kvSum := kb.FAdd(kvPart, kb.SubgroupShuffleXorF32(kvPart, kb.C1))
			kvSum = kb.FAdd(kvSum, kb.SubgroupShuffleXorF32(kvSum, kb.C2))
			delta := kb.FMul(kb.FSub(vVal, kvSum), beta)

			outPart := kb.CF0
			for j := uint32(0); j < 32; j++ {
				sv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, sv, regS[j])
				cj := kb.M.ConstantU32(kb.TU32, j)
				updS := kb.FMA(kb.LoadSharedF32(smemK, ptrSK, kb.IAdd(smOff, cj)), delta, sv)
				kb.M.Op(OpStore, regS[j], updS)
				outPart = kb.FMA(updS, kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(smOff, cj)), outPart)
			}
			oVal := kb.FAdd(outPart, kb.SubgroupShuffleXorF32(outPart, kb.C1))
			oVal = kb.FAdd(oVal, kb.SubgroupShuffleXorF32(oVal, kb.C2))

			kb.If(kb.IEq(kiStrip, kb.C0), func() {
				outIdx := kb.IAdd(kb.IMul(step, c6144), kb.IAdd(hOff, vi))
				kb.StoreF32(outBuf, outIdx, oVal)
			})
		})
		kb.WorkgroupBarrier()
	})

	// Store final recurrent state S[h] ONCE back to VRAM!
	for j := uint32(0); j < 32; j++ {
		ki := kb.IAdd(kiBase, kb.M.ConstantU32(kb.TU32, j))
		sv := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, sv, regS[j])
		kb.StoreF32(stateBuf, kb.IAdd(sBase, kb.IAdd(kb.Shl(ki, kb.C7), vi)), sv)
	}
	return kb.EndMain()
}

// PrefillGDNOutNormShader applies parallel per-head RMSNorm + sigmoid(z) gating in-place on GDNOut [T, 48, 128]!
// Grid = (48, T, 1), local_size_x = 128 (4 Wave32s). Uses GDNRecurrenceBatchPushConst (ZAddr, NormWAddr, OutAddr, BatchT).
func PrefillGDNOutNormShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 92}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	h := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	batchT := kb.LoadPC(11, kb.TU32)

	kb.If(kb.ULt(t, batchT), func() {
		zBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(10, kb.TU64))

		c6144 := kb.M.ConstantU32(kb.TU32, 6144)
		cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

		idx := kb.IAdd(kb.IMul(t, c6144), kb.IAdd(kb.Shl(h, kb.C7), lid))
		oVal := kb.LoadF32(outBuf, idx)
		subSq := kb.SubgroupFAdd(kb.FMul(oVal, oVal))
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subSq) })
		kb.WorkgroupBarrier()
		totSq := kb.FAdd(
			kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C0), kb.LoadSharedF32(smemRed, ptrSRed, kb.C1)),
			kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C2), kb.LoadSharedF32(smemRed, ptrSRed, kb.C3)),
		)
		invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv128), cfEps)))
		normW := kb.LoadF32(normWBuf, lid)
		outVal := kb.FMul(kb.FMul(kb.FMul(oVal, invRMS), normW), kb.Sigmoid(kb.LoadF32(zBuf, idx)))
		kb.StoreF32(outBuf, idx, outVal)
	})
	return kb.EndMain()
}

// PrefillBroadcastEmbPushConst is the push constant block for PrefillBroadcastEmbShader (24 bytes).
type PrefillBroadcastEmbPushConst struct {
	SrcAddr uint64 // [T, D] f32 in HOST_CACHED ws.HostR (1 copy = 4x less CPU & PCIe!)
	DstAddr uint64 // [T, 4, D] f32 in DEVICE_LOCAL ws.RFull
	T       uint32
	D       uint32
}

// PrefillBroadcastEmbShader reads single-copy embeddings [T, D] over PCIe once and broadcasts
// to all 4 Hyper-Connection streams [T, 4, D] in pure GDDR6 via 128-bit Vec4F32 loads/stores!
// Grid = (ceil((D/4)/128) = 5, T, 1), local_size_x = 128.
func PrefillBroadcastEmbShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 20}, false)
	kb.BeginMain(localX)

	d4 := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	t := kb.WGIdY()
	T := kb.LoadPC(2, kb.TU32)
	D := kb.LoadPC(3, kb.TU32)
	dV4 := kb.Shr(D, kb.C2)

	kb.If(kb.LogAnd(kb.ULt(t, T), kb.ULt(d4, dV4)), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		dstV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
		v := kb.LoadVec4F32(srcV4, kb.IAdd(kb.IMul(t, dV4), d4))
		dstBase := kb.IAdd(kb.IMul(t, kb.Shl(dV4, kb.C2)), d4)
		for c := uint32(0); c < 4; c++ {
			kb.StoreVec4F32(dstV4, kb.IAdd(dstBase, kb.IMul(kb.M.ConstantU32(kb.TU32, c), dV4)), v)
		}
	})
	return kb.EndMain()
}

// PrefillBroadcastEmbIQ4XSPushConst is the push constant block for PrefillBroadcastEmbIQ4XSShader (32 bytes).
type PrefillBroadcastEmbIQ4XSPushConst struct {
	RawAddr uint64 // [T, (D/256)*136] raw IQ4_XS bytes in HOST_CACHED ws.HostR (7.5x less PCIe & 0 CPU dequant!)
	LutAddr uint64 // [16] s8 kvalues_iq4nl
	DstAddr uint64 // [T, 4, D] f32 in DEVICE_LOCAL ws.RFull
	T       uint32
	D       uint32 // multiple of 256
}

// PrefillBroadcastEmbIQ4XSShader decodes raw IQ4_XS embeddings [T, D] directly on GPU (bit-exact with CPU)
// and broadcasts to all 4 Hyper-Connection streams [T, 4, D] via 128-bit coalesced StoreVec4F32!
// Eliminates ~14 ms CPU dequant + cuts PCIe upload 7.5x (189 MB -> 25 MB at 18K -> ~-19 ms wall time!).
// Grid = (D/256, T, 1), local_size_x = 32 (1 Wave32 = 1 exact 256-elem IQ4_XS block).
func PrefillBroadcastEmbIQ4XSShader() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, false)
	smemLut, ptrSLut := kb.DeclareWorkgroupF32(16)
	kb.BeginMain(localX)

	blkIdx := kb.WGIdX()
	t := kb.WGIdY()
	lane := kb.LocalIdx()
	T := kb.LoadPC(3, kb.TU32)
	D := kb.LoadPC(4, kb.TU32)
	nBlks := kb.Shr(D, kb.C8)

	lutS8 := kb.U64ToBuf(kb.PtrBufS8, kb.LoadPC(1, kb.TU64))
	kb.If(kb.ULt(lane, kb.C16), func() {
		kb.StoreSharedF32(smemLut, ptrSLut, lane, kb.LoadS8AsF32(lutS8, lane))
	})
	kb.WorkgroupBarrier()

	kb.If(kb.LogAnd(kb.ULt(t, T), kb.ULt(blkIdx, nBlks)), func() {
		rawU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		dstV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))

		c34 := kb.M.ConstantU32(kb.TU32, 34) // 136 bytes / 4 = 34 u32s per IQ4_XS block
		c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
		cf32 := kb.M.ConstantF32(kb.TF32, 32.0)

		bU32Off := kb.IMul(kb.IAdd(kb.IMul(t, nBlks), blkIdx), c34)
		w0 := kb.LoadU32(rawU32, bU32Off)
		d := kb.UnpackFP16Low(w0)
		scalesH := kb.Shr(w0, kb.C16)
		w1 := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.C1))

		ib := kb.Shr(lane, kb.C2)    // 0..7
		j4 := kb.BitAnd(lane, kb.C3) // 0..3
		lo4 := kb.BitAnd(kb.Shr(w1, kb.Shl(ib, kb.C2)), c0F)
		hi2 := kb.BitAnd(kb.Shr(scalesH, kb.Shl(ib, kb.C1)), kb.C3)
		ls := kb.BitOr(lo4, kb.Shl(hi2, kb.C4))
		dl := kb.FMul(d, kb.FSub(kb.U32ToF32(ls), cf32))

		qWord := kb.LoadU32(rawU32, kb.IAdd(bU32Off, kb.IAdd(kb.C2, lane)))
		var loVals [4]uint32
		var hiVals [4]uint32
		for bi := uint32(0); bi < 4; bi++ {
			qByte := kb.Shr(qWord, kb.M.ConstantU32(kb.TU32, bi*8))
			loVals[bi] = kb.FMul(dl, kb.LoadSharedF32(smemLut, ptrSLut, kb.BitAnd(qByte, c0F)))
			hiVals[bi] = kb.FMul(dl, kb.LoadSharedF32(smemLut, ptrSLut, kb.BitAnd(kb.Shr(qByte, kb.C4), c0F)))
		}
		vLo := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, vLo, loVals[0], loVals[1], loVals[2], loVals[3])
		vHi := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, vHi, hiVals[0], hiVals[1], hiVals[2], hiVals[3])

		dV4 := kb.Shr(D, kb.C2)
		colV4Lo := kb.IAdd(kb.Shl(blkIdx, kb.C6), kb.IAdd(kb.Shl(ib, kb.C3), j4))
		colV4Hi := kb.IAdd(colV4Lo, kb.C4)
		tBaseV4 := kb.IMul(t, kb.Shl(dV4, kb.C2))
		for c := uint32(0); c < 4; c++ {
			cBase := kb.IAdd(tBaseV4, kb.IMul(kb.M.ConstantU32(kb.TU32, c), dV4))
			kb.StoreVec4F32(dstV4, kb.IAdd(cBase, colV4Lo), vLo)
			kb.StoreVec4F32(dstV4, kb.IAdd(cBase, colV4Hi), vHi)
		}
	})
	return kb.EndMain()
}

// PrefillDotRowF16XSigmoidShader computes Dst[t] = Sigmoid(dot(X_FP16[t, :], W_F32[:])) using 128-bit loads!
// Halves ws.X DRAM traffic and pre-computes Sigmoid so ffnDownShexp can fuse ScaleSh directly!
// Grid = (T, 1, 1), local_size_x = 128 (4 Wave32s; 20 FP16s/thread for Cols=2560). Uses MoEBucketOpPushConst.
func PrefillDotRowF16XSigmoidShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, true)
	smem, ptrS := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	row := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	count := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)

	kb.If(kb.ULt(row, count), func() {
		xV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64)) // 8 FP16s per uvec4
		wV4F32 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64)) // 4 F32s per vec4
		dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		colsV8 := kb.Shr(cols, kb.C3)
		rowBaseV8 := kb.IMul(row, colsV8)
		c128 := kb.M.ConstantU32(kb.TU32, localX)

		acc := kb.ForU32Accum(lid, colsV8, c128, kb.CF0, func(i8, cur uint32) uint32 {
			xv := kb.LoadVec4U32(xV4U32, kb.IAdd(rowBaseV8, i8))
			wIdx0 := kb.Shl(i8, kb.C1)
			w0 := kb.LoadVec4F32(wV4F32, wIdx0)
			w1 := kb.LoadVec4F32(wV4F32, kb.IAdd(wIdx0, kb.C1))
			s := cur
			for wi := uint32(0); wi < 2; wi++ {
				p := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, xv, wi))
				s = kb.FMA(kb.Extract(kb.TF32, p, 0), kb.Extract(kb.TF32, w0, wi*2), s)
				s = kb.FMA(kb.Extract(kb.TF32, p, 1), kb.Extract(kb.TF32, w0, wi*2+1), s)
			}
			for wi := uint32(0); wi < 2; wi++ {
				p := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, xv, wi+2))
				s = kb.FMA(kb.Extract(kb.TF32, p, 0), kb.Extract(kb.TF32, w1, wi*2), s)
				s = kb.FMA(kb.Extract(kb.TF32, p, 1), kb.Extract(kb.TF32, w1, wi*2+1), s)
			}
			return s
		})
		sSub := kb.SubgroupFAdd(acc)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrS, subID, sSub) })
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			tot := kb.FAdd(
				kb.FAdd(kb.LoadSharedF32(smem, ptrS, kb.C0), kb.LoadSharedF32(smem, ptrS, kb.C1)),
				kb.FAdd(kb.LoadSharedF32(smem, ptrS, kb.C2), kb.LoadSharedF32(smem, ptrS, kb.C3)),
			)
			kb.StoreF32(dstBuf, row, kb.Sigmoid(tot))
		})
	})
	return kb.EndMain()
}

// PrefillSwiGLUF16Shader computes C_FP16[i] = SiLU(A_F32[i]) * B_F32[i] via 128-bit Vec4 loads & packed FP16 stores!
// Feeds directly into GemmFP16F16XF32Out (ffnDownShexp) at 2x less DRAM traffic!
// Grid = (ceil((Count/4)/128), 1, 1), local_size_x = 128. Uses ElemPushConst (Count = total float elements, multiple of 4).
func PrefillSwiGLUF16Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, false)
	kb.BeginMain(localX)

	i4 := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	n4 := kb.Shr(kb.LoadPC(3, kb.TU32), kb.C2)

	kb.If(kb.ULt(i4, n4), func() {
		aV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		bV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
		cU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))

		av := kb.LoadVec4F32(aV4, i4)
		bv := kb.LoadVec4F32(bV4, i4)
		var o [4]uint32
		for j := uint32(0); j < 4; j++ {
			o[j] = kb.FMul(kb.SiLU(kb.Extract(kb.TF32, av, j)), kb.Extract(kb.TF32, bv, j))
		}
		cBase := kb.Shl(i4, kb.C1)
		kb.StoreU32(cU32, cBase, kb.PackHalf2x16(o[0], o[1]))
		kb.StoreU32(cU32, kb.IAdd(cBase, kb.C1), kb.PackHalf2x16(o[2], o[3]))
	})
	return kb.EndMain()
}
