package spirv

import "math"

// PLEDecodePushConst is the push constant block for PLEDecodeIQ4NLShader (compact PCIe -> GPU IQ4_NL decode, Section 5.3 #4).
type PLEDecodePushConst struct {
	UniqRawAddr uint64 // [uniqCount * 90] raw IQ4_NL bytes (90 B/row = 5 blocks x 18 B = 160 elems)
	MapIdxAddr  uint64 // [T * 16] uint32 mapping (t, head) -> unique row index
	LutAddr     uint64 // [16] s8 kvalues_iq4nl
	OutAddr     uint64 // [T, 2560] f32 pleEmb
	T           uint32
	Pad         uint32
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

		uIdx := kb.LoadU32(mapU32, kb.IAdd(kb.Shl(t, kb.C4), head))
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

// PrefillHCWriteNormQ16Shader fuses HC residual write + in-register ESP + Q16 compression + RMSNorm in ONE pass!
// Grid = (4, T, 1), local_size_x = 256 (each WG handles 1 HC stream of D=2560 = 80 Q16 groups, 10 elems/thread!).
// Note: Maps 32 lanes of each Wave32 directly onto 1 exact 32-col Q16 group -> 0 extra barriers for Q16!
func PrefillHCWriteNormQ16Shader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeF32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	tS16 := kb.M.TypeInt(16, 1)
	tArrS16 := kb.M.TypeRuntimeArray(tS16, 2)
	tBufS16 := kb.M.TypeStruct(tArrS16)
	kb.M.Decorate(tBufS16, DecBlock)
	kb.M.MemberDecorate(tBufS16, 0, DecOffset, 0)
	ptrBufS16 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tBufS16)
	ptrS16 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tS16)

	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var regH [10]uint32 // 10 elements per thread (256 * 10 = 2560) stay 100% in VGPR registers!
	for i := 0; i < 10; i++ {
		regH[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, regH[i], StorageFunction)
	}
	rVPtr := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, rVPtr, StorageFunction)
	pVPtr := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, pVPtr, StorageFunction)

	c := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7
	T := kb.LoadPC(10, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		rFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		rQ16Buf := kb.U64ToBuf(ptrBufS16, kb.LoadPC(1, kb.TU64))
		rQ16ScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		prevAddr := kb.LoadPC(3, kb.TU64)
		prevF32Buf := kb.U64ToBuf(kb.PtrBufF32, prevAddr)
		prevQ16Buf := kb.U64ToBuf(ptrBufS16, prevAddr)
		prevScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
		prevInjBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
		normWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
		xnOutBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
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

		c80 := kb.M.ConstantU32(kb.TU32, 80)
		c320 := kb.M.ConstantU32(kb.TU32, 320)
		c2560 := kb.M.ConstantU32(kb.TU32, 2560)
		c10240 := kb.M.ConstantU32(kb.TU32, 10240)
		cf2 := kb.M.ConstantF32(kb.TF32, 2.0)
		cfInv2560 := kb.M.ConstantF32(kb.TF32, 1.0/2560.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
		cfMax15 := kb.M.ConstantF32(kb.TF32, 32767.0)
		cfMin15 := kb.M.ConstantF32(kb.TF32, -32767.0)
		cfInv15 := kb.M.ConstantF32(kb.TF32, 1.0/32767.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		tcElemBase := kb.IAdd(kb.IMul(t, c10240), kb.IMul(c, c2560))
		tcGrpBase := kb.IAdd(kb.IMul(t, c320), kb.IMul(c, c80))
		t2560 := kb.IMul(t, c2560)
		t80 := kb.IMul(t, c80)
		cOff := kb.IMul(c, c2560)

		rawInj := kb.LoadF32(prevInjBuf, kb.IAdd(kb.Shl(t, kb.C2), c))
		gain := kb.Select(kb.TF32, hasPrev, kb.FMul(cf2, kb.Sigmoid(kb.FMul(rawInj, kb.CFQuarter))), kb.CF0)

		loadS16AsF32 := func(buf, idx uint32) uint32 {
			p := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrS16, p, buf, kb.C0, idx)
			v16 := kb.M.NewID()
			kb.M.Op(OpLoad, tS16, v16, p, MemAccessAligned, 2)
			v32 := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS32, v32, v16)
			return kb.S32ToF32(v32)
		}

		// Step 1: Load 10 groups (each Wave32 = 1 exact 32-col group!) into regH[0..9] + apply prevOut*gain
		for iter := uint32(0); iter < 10; iter++ {
			g := kb.IAdd(kb.M.ConstantU32(kb.TU32, iter*8), subID) // 0..79
			d := kb.IAdd(kb.Shl(g, kb.C5), lane)                   // 0..2559
			rIdx := kb.IAdd(tcElemBase, d)

			kb.If(useQ16In, func() {
				sc := kb.LoadF32(rQ16ScBuf, kb.IAdd(tcGrpBase, g))
				kb.M.Op(OpStore, rVPtr, kb.FMul(loadS16AsF32(rQ16Buf, rIdx), sc))
			})
			kb.If(kb.IEq(kb.BitAnd(flags, kb.C4), kb.C0), func() {
				kb.M.Op(OpStore, rVPtr, kb.LoadF32(rFullBuf, rIdx))
			})
			rVal := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, rVal, rVPtr)

			kb.If(hasPrev, func() {
				pIdx := kb.IAdd(t2560, d)
				kb.If(prevIsQ16, func() {
					psc := kb.LoadF32(prevScBuf, kb.IAdd(t80, g))
					kb.M.Op(OpStore, pVPtr, kb.FMul(loadS16AsF32(prevQ16Buf, pIdx), psc))
				})
				kb.If(kb.IEq(kb.BitAnd(flags, kb.C16), kb.C0), func() {
					kb.M.Op(OpStore, pVPtr, kb.LoadF32(prevF32Buf, pIdx))
				})
				pv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, pv, pVPtr)
				kb.M.Op(OpStore, rVPtr, kb.FMA(pv, gain, rVal))
			})
			finalR := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, finalR, rVPtr)
			kb.M.Op(OpStore, regH[iter], finalR)
		}

		// Step 2: IN-REGISTER ESP steering h -= espScale * (h . v) * v (0 extra VRAM traffic, compatible with Q16!)
		kb.If(espOn, func() {
			espBuf := kb.U64ToBuf(kb.PtrBufF32, espAddr)
			dotPart := kb.CF0
			for iter := uint32(0); iter < 10; iter++ {
				g := kb.IAdd(kb.M.ConstantU32(kb.TU32, iter*8), subID)
				d := kb.IAdd(kb.Shl(g, kb.C5), lane)
				hv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, hv, regH[iter])
				dotPart = kb.FMA(hv, kb.LoadF32(espBuf, d), dotPart)
			}
			subD := kb.SubgroupFAdd(dotPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subD) })
			kb.WorkgroupBarrier()
			proj := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				proj = kb.FAdd(proj, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, s)))
			}
			kb.WorkgroupBarrier()
			coeff := kb.FMul(espScale, proj)
			for iter := uint32(0); iter < 10; iter++ {
				g := kb.IAdd(kb.M.ConstantU32(kb.TU32, iter*8), subID)
				d := kb.IAdd(kb.Shl(g, kb.C5), lane)
				hv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, hv, regH[iter])
				kb.M.Op(OpStore, regH[iter], kb.FSub(hv, kb.FMul(coeff, kb.LoadF32(espBuf, d))))
			}
		})

		// Step 3: Write back updated R as either Q16 (per-32-col subgroup max, 0 barriers!) or F32, while accumulating sumSq for RMSNorm!
		sumSqPart := kb.CF0
		for iter := uint32(0); iter < 10; iter++ {
			g := kb.IAdd(kb.M.ConstantU32(kb.TU32, iter*8), subID)
			d := kb.IAdd(kb.Shl(g, kb.C5), lane)
			rIdx := kb.IAdd(tcElemBase, d)
			hv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, hv, regH[iter])
			sumSqPart = kb.FMA(hv, hv, sumSqPart)

			kb.If(useQ16Out, func() {
				maxAbs := kb.SubgroupFMax(kb.FAbs(hv))
				sc := kb.FMul(maxAbs, cfInv15)
				invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax15, maxAbs), kb.CF0)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreF32(rQ16ScBuf, kb.IAdd(tcGrpBase, g), sc)
				})
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(hv, invSc)), cfMin15, cfMax15)
				qs32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
				qs16 := kb.M.NewID()
				kb.M.Op(OpSConvert, tS16, qs16, qs32)
				p := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrS16, p, rQ16Buf, kb.C0, rIdx)
				kb.M.Op(OpStore, p, qs16, MemAccessAligned, 2)
			})
			kb.If(kb.IEq(kb.BitAnd(flags, kb.C8), kb.C0), func() {
				kb.StoreF32(rFullBuf, rIdx, hv)
			})
		}

		// Step 4: Optional RMSNorm directly from registers regH[0..9] -> XNOut!
		kb.If(doNorm, func() {
			subS := kb.SubgroupFAdd(sumSqPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, subS) })
			kb.WorkgroupBarrier()
			totSq := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				totSq = kb.FAdd(totSq, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, s)))
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(totSq, cfInv2560), cfEps)))
			for iter := uint32(0); iter < 10; iter++ {
				g := kb.IAdd(kb.M.ConstantU32(kb.TU32, iter*8), subID)
				d := kb.IAdd(kb.Shl(g, kb.C5), lane)
				hv := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, hv, regH[iter])
				wn := kb.LoadF32(normWBuf, kb.IAdd(cOff, d))
				kb.StoreF32(xnOutBuf, kb.IAdd(tcElemBase, d), kb.FMul(kb.FMul(hv, invRMS), wn))
			}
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
// Grid = (10240/128, 1, 1), local_size_x = 128.
func PrefillGDNConvHistUpdateShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 36}, false)
	kb.BeginMain(localX)

	ch := kb.GIdX()
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	T := kb.LoadPC(4, kb.TU32)
	kb.If(kb.ULt(ch, c10240), func() {
		inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		var newH [3]uint32
		for j := uint32(0); j < 3; j++ {
			idx := kb.IAdd(T, kb.M.ConstantU32(kb.TU32, j))
			isHist := kb.ULt(idx, kb.C3)
			hSlot := kb.Select(kb.TU32, isHist, idx, kb.C0)
			inSlot := kb.Select(kb.TU32, isHist, kb.C0, kb.ISub(idx, kb.C3))
			hv := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hSlot, c10240), ch))
			iv := kb.LoadF32(inBuf, kb.IAdd(kb.IMul(inSlot, c10240), ch))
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
