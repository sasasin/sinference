package spirv

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
)

// MoEGroupJob describes one expert's work slice inside a single Grouped Fused FP8 MoE dispatch (48 bytes).
type MoEGroupJob struct {
	BDAGate uint64 // byte 0
	BDAUp   uint64 // byte 8
	BDADown uint64 // byte 16
	TokOff  uint32 // byte 24: start offset in BucketIdx[]
	TokCnt  uint32 // byte 28: number of tokens routed to this expert
	OutOff  uint32 // byte 32: start row in compact MoEHidden / MoEOut buffers
	Pad0    uint32 // byte 36
	Pad1    uint64 // byte 40 (total 48 bytes)
}

// MoETileMapEntry maps one Workgroup Y index to (JobIdx, MLocalBase) (8 bytes).
type MoETileMapEntry struct {
	JobIdx     uint32 // byte 0
	MLocalBase uint32 // byte 4 (multiple of 64)
}

// GroupedFusedMoEPushConst is the 80-byte push constant block for GroupedFusedMoEGateUpFP8 and GroupedFusedMoEDownFP8.
type GroupedFusedMoEPushConst struct {
	JobsAddr      uint64  // 0:  MoEGroupJob[]
	TileMapAddr   uint64  // 8:  MoETileMapEntry[]
	XFP8Addr      uint64  // 16: GateUp: XFP8[T, 2560]; Down: MoEHiddenFP8[TotalTok, 640]
	XScaleAddr    uint64  // 24: GateUp: XFP8Scale[T];  Down: MoEHiddenScale[TotalTok]
	BucketIdxAddr uint64  // 32: GateUp: BucketIdx[] (maps TokOff+m -> srcTok); Down: unused
	OutAddr       uint64  // 40: GateUp: MoEHiddenF32[TotalTok, 640]; Down: MoEOutF32[TotalTok, 2560]
	LutAddr       uint64  // 48: IQ2 grid / IQ4_NL lut
	Lut2Addr      uint64  // 56: IQ2_XXS signs
	N             uint32  // 64: GateUp: 640; Down: 2560
	K             uint32  // 68: GateUp: 2560; Down: 640
	WScale        float32 // 72: 128.0 (folded into FP32 block scale before FP8 conversion)
	TotalMTiles   uint32  // 76: number of entries in TileMap
}

// pack4F32ToFP8U32 clamps 4 F32 values to [-448, 448], converts each to FP8_E4M3 (hardware v_cvt_pk_fp8_f32),
// and bitcasts the 4-byte vector into a single uint32 for bank-conflict-free LDS / VRAM stores.
func pack4F32ToFP8U32(kb *KernelBuilder, tFP8, tVec4FP8 uint32, cfNeg448, cf448 uint32, f0, f1, f2, f3 uint32) uint32 {
	fs := [4]uint32{f0, f1, f2, f3}
	var e [4]uint32
	for i := 0; i < 4; i++ {
		cl := kb.ExtF32(GLSLFClamp, fs[i], cfNeg448, cf448)
		v8 := kb.M.NewID()
		kb.M.Op(OpFConvert, tFP8, v8, cl)
		e[i] = v8
	}
	v4 := kb.M.NewID()
	kb.M.Op(OpCompositeConstruct, tVec4FP8, v4, e[0], e[1], e[2], e[3])
	u32 := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TU32, u32, v4)
	return u32
}

// QuantizePerTokenFP8FastShader quantizes X[row, 0..Cols-1] F32 -> Dst FP8_E4M3 (u32 packed) + Scale[row] F32 (maxAbs/448).
// Uses 2D grid (min(Rows, 65535), ceil(Rows/65535), 1) and vec4 F32 loads + u32 FP8 stores (~600 GB/s on R9700!).
// Requires Cols % 4 == 0 (D=2560, ExpertFFNDim=640). local_size_x = 128 (4 Wave32s).
func QuantizePerTokenFP8FastShader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	kb.M.Capability(CapFloat8EXT)
	kb.M.Extension("SPV_EXT_float8")

	tFP8 := kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
	tVec4FP8 := kb.M.TypeVector(tFP8, 4)

	smem, ptrSmem := kb.DeclareWorkgroupF32(4)
	kb.BeginMain(localX)

	cGridX := kb.M.ConstantU32(kb.TU32, 32768)
	row := kb.IAdd(kb.IMul(kb.WGIdY(), cGridX), kb.WGIdX())
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)

	kb.If(kb.ULt(row, rows), func() {
		srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		colsV4 := kb.Shr(cols, kb.C2)
		rowV4 := kb.IMul(row, colsV4)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		cf448 := kb.M.ConstantF32(kb.TF32, 448.0)
		cfNeg448 := kb.M.ConstantF32(kb.TF32, -448.0)
		cfInv448 := kb.M.ConstantF32(kb.TF32, 1.0/448.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

		maxPart := kb.ForU32Accum(lid, colsV4, c128, kb.CF0, func(c, curMax uint32) uint32 {
			v := kb.LoadVec4F32(srcV4, kb.IAdd(rowV4, c))
			m0 := kb.FMax(kb.FAbs(kb.Extract(kb.TF32, v, 0)), kb.FAbs(kb.Extract(kb.TF32, v, 1)))
			m1 := kb.FMax(kb.FAbs(kb.Extract(kb.TF32, v, 2)), kb.FAbs(kb.Extract(kb.TF32, v, 3)))
			return kb.FMax(curMax, kb.FMax(m0, m1))
		})
		subM := kb.SubgroupFMax(maxPart)
		kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smem, ptrSmem, subID, subM) })
		kb.WorkgroupBarrier()
		maxAbs := kb.FMax(
			kb.FMax(kb.LoadSharedF32(smem, ptrSmem, kb.C0), kb.LoadSharedF32(smem, ptrSmem, kb.C1)),
			kb.FMax(kb.LoadSharedF32(smem, ptrSmem, kb.C2), kb.LoadSharedF32(smem, ptrSmem, kb.C3)),
		)
		sc := kb.FMul(maxAbs, cfInv448)
		invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf448, maxAbs), kb.CF0)
		kb.If(kb.IEq(lid, kb.C0), func() {
			kb.StoreF32(scBuf, row, sc)
		})

		kb.ForU32(lid, colsV4, c128, func(c uint32) {
			idx := kb.IAdd(rowV4, c)
			v := kb.LoadVec4F32(srcV4, idx)
			f0 := kb.FMul(kb.Extract(kb.TF32, v, 0), invSc)
			f1 := kb.FMul(kb.Extract(kb.TF32, v, 1), invSc)
			f2 := kb.FMul(kb.Extract(kb.TF32, v, 2), invSc)
			f3 := kb.FMul(kb.Extract(kb.TF32, v, 3), invSc)
			packed := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, f0, f1, f2, f3)
			kb.StoreU32(dstU32, idx, packed)
		})
	})
	return kb.EndMain()
}

// emitDequant16ToFP8Store decodes 16 consecutive elements at (row, colBase) of a quantized matrix (IQ2_S, IQ2_XXS, Q2_0)
// with wScale folded in FP32 into the block scale, packs them into 4 uint32 FP8_E4M3 words, and stores to smem[smOff..smOff+3].
func emitDequant16ToFP8Store(
	kb *KernelBuilder,
	typ gguf.TensorType,
	matAddr, lutAddr, lut2Addr uint32,
	row, colBase, cols, wScale uint32,
	smem, ptrSmem, smOff uint32,
	tFP8, tVec4FP8, cfNeg448, cf448 uint32,
	rowValid uint32,
) {
	cSignBit := kb.M.ConstantU32(kb.TU32, 0x80000000)
	kb.IfElse(rowValid, func() {
		switch typ {
		case gguf.TypeIQ2_S:
			// 256 elems/block = 82 bytes: [d:fp16(2), qs:u8[32], signs:u8[32], qh:u8[8], scales:u8[8]]
			// colBase is a multiple of 16 -> 2 consecutive 8-elem groups (qIdx = group0, group0+1) inside one 32-elem sub-block!
			c82 := kb.M.ConstantU32(kb.TU32, 82)
			nb := kb.Shr(cols, kb.C8)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c82))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)

			b := kb.Shr(colBase, kb.C8)
			inBlk := kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 255))
			ib32 := kb.Shr(inBlk, kb.C5)               // 0..7
			l0 := kb.BitAnd(kb.Shr(inBlk, kb.C3), kb.C3) // 0 or 2 (always even since colBase%16==0!)
			qIdx0 := kb.Shr(inBlk, kb.C3)              // 0..30 (even)

			bOff := kb.IMul(b, c82)
			d := kb.FMul(kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)), wScale)
			qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 66), ib32)))
			scB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 74), ib32)))
			isHi := kb.INe(kb.BitAnd(l0, kb.C2), kb.C0)
			scNib := kb.Select(kb.TU32, isHi, kb.Shr(scB, kb.C4), kb.BitAnd(scB, kb.M.ConstantU32(kb.TU32, 0x0F)))
			db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(scNib))), kb.CFQuarter)

			for grp := uint32(0); grp < 2; grp++ {
				qIdx := kb.IAdd(qIdx0, kb.M.ConstantU32(kb.TU32, grp))
				l := kb.IAdd(l0, kb.M.ConstantU32(kb.TU32, grp))
				qsB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, qIdx)))
				sgn := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 34), qIdx)))
				qhShift := kb.ISub(kb.C8, kb.Shl(l, kb.C1))
				gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), kb.M.ConstantU32(kb.TU32, 0x300)))
				gw0 := kb.LoadU32(gridU32, kb.Shl(gIdx, kb.C1))
				gw1 := kb.LoadU32(gridU32, kb.IAdd(kb.Shl(gIdx, kb.C1), kb.C1))

				for half := uint32(0); half < 2; half++ {
					gw := gw0
					if half == 1 {
						gw = gw1
					}
					var vals [4]uint32
					for j := uint32(0); j < 4; j++ {
						magF := kb.U32ToF32(kb.BitFieldUExtract(gw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8))
						bitPos := half*4 + j
						sBit := kb.BitAnd(kb.Shl(sgn, kb.M.ConstantU32(kb.TU32, 31-bitPos)), cSignBit)
						vals[j] = kb.FMul(db, kb.U32BitsToF32(kb.BitXor(kb.F32ToU32Bits(magF), sBit)))
					}
					p := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, vals[0], vals[1], vals[2], vals[3])
					kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2+half)), p)
				}
			}

		case gguf.TypeIQ2_XXS:
			// 256 elems/block = 66 bytes: [d:fp16(2), 8 sub-blocks of 8 bytes (qs[4], aux1:u32)]
			c66 := kb.M.ConstantU32(kb.TU32, 66)
			nb := kb.Shr(cols, kb.C8)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c66))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
			signsU8 := kb.U64ToBuf(kb.PtrBufU8, lut2Addr)

			b := kb.Shr(colBase, kb.C8)
			inBlk := kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 255))
			ib32 := kb.Shr(inBlk, kb.C5)               // 0..7
			l0 := kb.BitAnd(kb.Shr(inBlk, kb.C3), kb.C3) // 0 or 2

			bOff := kb.IMul(b, c66)
			d := kb.FMul(kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)), wScale)
			subOff := kb.IAdd(bOff, kb.IAdd(kb.C2, kb.Shl(ib32, kb.C3)))
			aux1 := kb.LoadUnalignedU32(wU8, kb.IAdd(subOff, kb.C4))
			db := kb.FMul(kb.FMul(d, kb.FAdd(kb.CFHalf, kb.U32ToF32(kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))))), kb.CFQuarter)

			for grp := uint32(0); grp < 2; grp++ {
				l := kb.IAdd(l0, kb.M.ConstantU32(kb.TU32, grp))
				gIdx := kb.LoadU8AsU32(wU8, kb.IAdd(subOff, l))
				sgn := kb.LoadU8AsU32(signsU8, kb.BitAnd(kb.Shr(aux1, kb.IMul(l, kb.C7)), kb.M.ConstantU32(kb.TU32, 127)))
				gw0 := kb.LoadU32(gridU32, kb.Shl(gIdx, kb.C1))
				gw1 := kb.LoadU32(gridU32, kb.IAdd(kb.Shl(gIdx, kb.C1), kb.C1))

				for half := uint32(0); half < 2; half++ {
					gw := gw0
					if half == 1 {
						gw = gw1
					}
					var vals [4]uint32
					for j := uint32(0); j < 4; j++ {
						magF := kb.U32ToF32(kb.BitFieldUExtract(gw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8))
						bitPos := half*4 + j
						sBit := kb.BitAnd(kb.Shl(sgn, kb.M.ConstantU32(kb.TU32, 31-bitPos)), cSignBit)
						vals[j] = kb.FMul(db, kb.U32BitsToF32(kb.BitXor(kb.F32ToU32Bits(magF), sBit)))
					}
					p := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, vals[0], vals[1], vals[2], vals[3])
					kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2+half)), p)
				}
			}

		case gguf.TypeQ2_0:
			// 64 elems/block = 18 bytes: [d:fp16(2), qs:u8[16]] (4 elems/byte, 2-bit q -> (q-1)*d)
			// colBase%16==0 -> 4 consecutive bytes!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(colBase, kb.C6)
			byteOff := kb.Shr(kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 63)), kb.C2) // 0, 4, 8, 12
			bOff := kb.IMul(b, c18)
			d := kb.FMul(kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)), wScale)
			qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.C2, byteOff)))

			for bi := uint32(0); bi < 4; bi++ {
				var vals [4]uint32
				for k := uint32(0); k < 4; k++ {
					q := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8+k*2), kb.C2)
					vals[k] = kb.FMul(d, kb.FSub(kb.U32ToF32(q), kb.CF1))
				}
				p := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, vals[0], vals[1], vals[2], vals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, bi)), p)
			}

		default:
			panic(fmt.Sprintf("emitDequant16ToFP8Store: unsupported gate/up type %s", typ))
		}
	}, func() {
		for wi := uint32(0); wi < 4; wi++ {
			kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), kb.C0)
		}
	})
}

// emitDequant32DownToFP8Store decodes 32 consecutive elements at (row, colBase) of a Down matrix (IQ4_NL, Q2_0, Q5_0)
// with wScale folded in FP32 into the block scale, packs into 8 uint32 FP8_E4M3 words, and stores to smem[smOff..smOff+7].
func emitDequant32DownToFP8Store(
	kb *KernelBuilder,
	typ gguf.TensorType,
	matAddr uint32,
	smemLut, ptrSLut uint32,
	row, colBase, cols, wScale uint32,
	smem, ptrSmem, smOff uint32,
	tFP8, tVec4FP8, cfNeg448, cf448 uint32,
	rowValid uint32,
) {
	kb.IfElse(rowValid, func() {
		switch typ {
		case gguf.TypeIQ4_NL:
			// 32 elems/block = 18 bytes: [d:fp16(2), qs:u8[16]] (split-half: el 0..15 = lo nib, el 16..31 = hi nib!)
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(colBase, kb.C5)
			bOff := kb.IMul(b, c18)
			d := kb.FMul(kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)), wScale)

			for wi := uint32(0); wi < 4; wi++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.M.ConstantU32(kb.TU32, 2+wi*4)))
				var loVals, hiVals [4]uint32
				for j := uint32(0); j < 4; j++ {
					loNib := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8), kb.C4)
					hiNib := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8+4), kb.C4)
					loVals[j] = kb.FMul(d, kb.LoadSharedF32(smemLut, ptrSLut, loNib))
					hiVals[j] = kb.FMul(d, kb.LoadSharedF32(smemLut, ptrSLut, hiNib))
				}
				pLo := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, loVals[0], loVals[1], loVals[2], loVals[3])
				pHi := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, hiVals[0], hiVals[1], hiVals[2], hiVals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), pLo)
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, 4+wi)), pHi)
			}

		case gguf.TypeQ2_0:
			// 64 elems/block = 18 bytes: [d:fp16(2), qs:u8[16]] -> 32 elems = 8 bytes (2 x u32)
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			nb := kb.Shr(cols, kb.C6)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(colBase, kb.C6)
			isSecondHalf := kb.INe(kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 32)), kb.C0)
			byteStart := kb.Select(kb.TU32, isSecondHalf, kb.C8, kb.C0)
			bOff := kb.IMul(b, c18)
			d := kb.FMul(kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)), wScale)

			for half := uint32(0); half < 2; half++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 2+half*4), byteStart)))
				for bi := uint32(0); bi < 4; bi++ {
					var vals [4]uint32
					for k := uint32(0); k < 4; k++ {
						q := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8+k*2), kb.C2)
						vals[k] = kb.FMul(d, kb.FSub(kb.U32ToF32(q), kb.CF1))
					}
					p := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, vals[0], vals[1], vals[2], vals[3])
					kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, half*4+bi)), p)
				}
			}

		case gguf.TypeQ5_0:
			// 32 elems/block = 22 bytes: [d:fp16(2), qh:u32(4), qs:u8[16]] (split-half!)
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			cf16 := kb.M.ConstantF32(kb.TF32, 16.0)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c22))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(colBase, kb.C5)
			bOff := kb.IMul(b, c22)
			d := kb.FMul(kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)), wScale)
			qh := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.C2))

			for wi := uint32(0); wi < 4; wi++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.M.ConstantU32(kb.TU32, 6+wi*4)))
				var loVals, hiVals [4]uint32
				for j := uint32(0); j < 4; j++ {
					elLo := wi*4 + j
					elHi := 16 + elLo
					loNib := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8), kb.C4)
					hiNib := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8+4), kb.C4)
					bLo := kb.Shl(kb.BitFieldUExtract(qh, kb.M.ConstantU32(kb.TU32, elLo), kb.C1), kb.C4)
					bHi := kb.Shl(kb.BitFieldUExtract(qh, kb.M.ConstantU32(kb.TU32, elHi), kb.C1), kb.C4)
					loVals[j] = kb.FMul(d, kb.FSub(kb.U32ToF32(kb.BitOr(loNib, bLo)), cf16))
					hiVals[j] = kb.FMul(d, kb.FSub(kb.U32ToF32(kb.BitOr(hiNib, bHi)), cf16))
				}
				pLo := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, loVals[0], loVals[1], loVals[2], loVals[3])
				pHi := pack4F32ToFP8U32(kb, tFP8, tVec4FP8, cfNeg448, cf448, hiVals[0], hiVals[1], hiVals[2], hiVals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), pLo)
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, 4+wi)), pHi)
			}

		default:
			panic(fmt.Sprintf("emitDequant32DownToFP8Store: unsupported down type %s", typ))
		}
	}, func() {
		for wi := uint32(0); wi < 8; wi++ {
			kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), kb.C0)
		}
	})
}

// GroupedFusedMoEGateUpFP8Shader is the Phase 9 single-dispatch Grouped On-The-Fly Fused FP8_E4M3 CoopMatrix MoE Gate+Up+SwiGLU kernel!
// Eliminates separate Gather, DequantExpF16, Gate GEMM, Up GEMM, and SwiGLU dispatches (~150K dispatches -> ~100/prefill!).
// Tile: M=64, N=32 (Gate 32 + Up 32), K_step=64. Single-buffer 14.5 KB LDS -> 4 WG/CU occupancy on R9700 (382 TFLOPS FP8 WMMA)!
// Grid = (N/32 = 20, TotalMTiles, 1), local_size_x = 128 (4 Wave32s).
func GroupedFusedMoEGateUpFP8Shader(gType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapFloat8EXT)
	kb.M.Capability(CapFloat8CooperativeMatrixEXT)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_EXT_float8")
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tFP8 := kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
	tVec4FP8 := kb.M.TypeVector(tFP8, 4)
	c16 := kb.C16
	c32 := kb.M.ConstantU32(kb.TU32, 32)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// 14.5 KB single-buffer LDS (< 16 KB -> 4 WG/CU!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(64 * 20)  // 5,120 B: XFP8 [64 x 64] (stride 20 u32 = 80 B)
	smemBG, ptrSBG := kb.DeclareWorkgroupU32(32 * 20) // 2,560 B: Gate FP8 [32 x 64]
	smemBU, ptrSBU := kb.DeclareWorkgroupU32(32 * 20) // 2,560 B: Up FP8 [32 x 64]
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)   // 4,096 B: Epilogue Gate+Up SwiGLU exchange
	smemTok, ptrSTok := kb.DeclareWorkgroupU32(64)    // 256 B: cached gathered token indices
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(64)    // 256 B: cached xScale[tok] / WScale

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32
	for i := 0; i < 4; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
	}
	for i := 0; i < 4; i++ {
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	jobsAddr := kb.LoadPC(0, kb.TU64)
	tileMapAddr := kb.LoadPC(1, kb.TU64)
	xFP8Addr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	bucketIdxAddr := kb.LoadPC(4, kb.TU64)
	outAddr := kb.LoadPC(5, kb.TU64)
	lutAddr := kb.LoadPC(6, kb.TU64)
	lut2Addr := kb.LoadPC(7, kb.TU64)
	N := kb.LoadPC(8, kb.TU32)
	K := kb.LoadPC(9, kb.TU32)
	wScale := kb.LoadPC(10, kb.TF32)
	totalMTiles := kb.LoadPC(11, kb.TU32)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	subID := kb.Shr(lid, kb.C5) // 0..3
	subM := kb.Shr(subID, kb.C1) // 0 (m=0..31), 1 (m=32..63)
	subIsUp := kb.BitAnd(subID, kb.C1) // 0 = Gate, 1 = Up

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		tileMapU32 := kb.U64ToBuf(kb.PtrBufU32, tileMapAddr)
		jobIdx := kb.LoadU32(tileMapU32, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapU32, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		// Load MoEGroupJob (48 bytes = 12 uint32s / 6 uint64s)
		c48 := kb.M.ConstantU64(kb.TU64, 48)
		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), c48))
		jobU64 := kb.U64ToBuf(kb.PtrBufU64, jobBase)
		jobU32 := kb.U64ToBuf(kb.PtrBufU32, jobBase)
		bdaGate := kb.LoadU64(jobU64, kb.C0)
		bdaUp := kb.LoadU64(jobU64, kb.C1)
		tokOff := kb.LoadU32(jobU32, kb.C6)
		tokCnt := kb.LoadU32(jobU32, kb.C7)
		outOff := kb.LoadU32(jobU32, kb.C8)

		bucketU32 := kb.U64ToBuf(kb.PtrBufU32, bucketIdxAddr)
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
		invWScale := kb.FDiv(kb.CF1, wScale)

		// Preload 64 gathered token indices and (xScale[tok] / WScale) into LDS once!
		kb.If(kb.ULt(lid, c64), func() {
			mLoc := kb.IAdd(mLocalBase, lid)
			ok := kb.ULt(mLoc, tokCnt)
			mSafe := kb.Select(kb.TU32, ok, mLoc, kb.C0)
			srcTok := kb.LoadU32(bucketU32, kb.IAdd(tokOff, mSafe))
			kb.StoreSharedU32(smemTok, ptrSTok, lid, srcTok)
			sc := kb.Select(kb.TF32, ok, kb.FMul(kb.LoadF32(xScBuf, srcTok), invWScale), kb.CF0)
			kb.StoreSharedF32(smemXSc, ptrSXSc, lid, sc)
		})
		kb.WorkgroupBarrier()

		tileNBase := kb.IMul(wgN, c32)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xFP8Addr)
		kDiv16 := kb.Shr(K, kb.C4)
		c20 := kb.M.ConstantU32(kb.TU32, 20)
		cf448 := kb.M.ConstantF32(kb.TF32, 448.0)
		cfNeg448 := kb.M.ConstantF32(kb.TF32, -448.0)

		// Thread mapping for XFP8 load (64 rows x 4 vec4 = 256 vec4 -> 2 steps of 32 rows)
		ldRow0 := kb.Shr(lid, kb.C2)           // 0..31
		ldColV4 := kb.BitAnd(lid, kb.C3)       // 0..3
		ldColU32 := kb.Shl(ldColV4, kb.C2)     // 0, 4, 8, 12

		// Thread mapping for on-the-fly weight decode (32 rows x 4 groups of 16 elems = 128 threads -> 16 elems/thread!)
		wRowLoc := ldRow0                      // 0..31
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wColInTile := kb.Shl(ldColV4, kb.C4)   // 0, 16, 32, 48
		wSmOff := kb.IAdd(kb.IMul(wRowLoc, c20), ldColU32)

		// Precompute CoopMatrix LDS pointers
		var ptrA [2][4]uint32
		var ptrBG [2][4]uint32
		var ptrBU [2][4]uint32
		for h := uint32(0); h < 2; h++ {
			mOff := kb.IMul(kb.IAdd(kb.Shl(subM, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c20)
			nOff := kb.IMul(kb.M.ConstantU32(kb.TU32, h*16), c20)
			for ks := uint32(0); ks < 4; ks++ {
				kOff := kb.M.ConstantU32(kb.TU32, ks*4)
				ptrA[h][ks] = kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSA, ptrA[h][ks], smemA, kb.IAdd(mOff, kOff))
				ptrBG[h][ks] = kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSBG, ptrBG[h][ks], smemBG, kb.IAdd(nOff, kOff))
				ptrBU[h][ks] = kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSBU, ptrBU[h][ks], smemBU, kb.IAdd(nOff, kOff))
			}
		}

		// Main K loop: K_step = 64 (40 iterations for K=2560)
		kb.ForU32(kb.C0, K, c64, func(kBase uint32) {
			kBaseV4 := kb.Shr(kBase, kb.C4)

			// 1. Direct Gather XFP8 [64 x 64] -> smemA
			for rStep := uint32(0); rStep < 64; rStep += 32 {
				rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, rStep))
				smBase := kb.IAdd(kb.IMul(rLoc, c20), ldColU32)
				mLoc := kb.IAdd(mLocalBase, rLoc)
				mOk := kb.ULt(mLoc, tokCnt)
				srcTok := kb.LoadSharedU32(smemTok, ptrSTok, rLoc)
				xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(srcTok, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
				for wi := uint32(0); wi < 4; wi++ {
					w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
					kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
				}
			}

			// 2. On-the-fly decode Gate [32 x 64] -> smemBG and Up [32 x 64] -> smemBU (FP8_E4M3 with WScale in FP32!)
			colGlob := kb.IAdd(kBase, wColInTile)
			emitDequant16ToFP8Store(kb, gType, bdaGate, lutAddr, lut2Addr, wRowGlob, colGlob, K, wScale,
				smemBG, ptrSBG, wSmOff, tFP8, tVec4FP8, cfNeg448, cf448, wRowOk)
			emitDequant16ToFP8Store(kb, gType, bdaUp, lutAddr, lut2Addr, wRowGlob, colGlob, K, wScale,
				smemBU, ptrSBU, wSmOff, tFP8, tVec4FP8, cfNeg448, cf448, wRowOk)

			kb.WorkgroupBarrier()

			// 3. 4x FP8_E4M3 CoopMatrix MulAdd (subIsUp==0 computes Gate 32x32, subIsUp==1 computes Up 32x32!)
			var cReg [4]uint32
			for i := 0; i < 4; i++ {
				cReg[i] = kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
			}
			isUp := kb.INe(subIsUp, kb.C0)
			kb.IfElse(isUp, func() {
				cCur := cReg
				for ks := uint32(0); ks < 4; ks++ {
					a0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, c20)
					a1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, c20)
					b0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrBU[0][ks], cColMajor, c20)
					b1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrBU[1][ks], cColMajor, c20)
					n00 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n00, a0, b0, cCur[0])
					n01 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n01, a0, b1, cCur[1])
					n10 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n10, a1, b0, cCur[2])
					n11 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n11, a1, b1, cCur[3])
					cCur[0], cCur[1], cCur[2], cCur[3] = n00, n01, n10, n11
				}
				for i := 0; i < 4; i++ {
					kb.M.Op(OpStore, vC[i], cCur[i])
				}
			}, func() {
				cCur := cReg
				for ks := uint32(0); ks < 4; ks++ {
					a0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, c20)
					a1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, c20)
					b0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrBG[0][ks], cColMajor, c20)
					b1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrBG[1][ks], cColMajor, c20)
					n00 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n00, a0, b0, cCur[0])
					n01 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n01, a0, b1, cCur[1])
					n10 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n10, a1, b0, cCur[2])
					n11 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n11, a1, b1, cCur[3])
					cCur[0], cCur[1], cCur[2], cCur[3] = n00, n01, n10, n11
				}
				for i := 0; i < 4; i++ {
					kb.M.Op(OpStore, vC[i], cCur[i])
				}
			})
			kb.WorkgroupBarrier()
		})

		// Epilogue: 4 tiles (hm in 0..1, hn in 0..1).
		// Each tile: all 4 waves store their 16x16 matrix to smemC[subID*256], then 128 threads compute SwiGLU(Gate, Up) -> OutH!
		outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		subCBase := kb.IMul(subID, c256)
		ptrC := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

		for hm := uint32(0); hm < 2; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				mat := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat, vC[ci])
				kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, mat, cRowMajor, c16)
				kb.WorkgroupBarrier()

				// 2 subM halves x 256 elems = 512 elems across 128 threads -> 4 elems/thread!
				for p := uint32(0); p < 4; p++ {
					flat := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, p*128)) // 0..511
					halfM := kb.Shr(flat, kb.C8)                           // 0 (subM=0) or 1 (subM=1)
					inTile := kb.BitAnd(flat, kb.M.ConstantU32(kb.TU32, 255))
					rm := kb.Shr(inTile, kb.C4)                            // 0..15
					rn := kb.BitAnd(inTile, c15)                           // 0..15

					mInWG := kb.IAdd(kb.Shl(halfM, kb.C5), kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					mLoc := kb.IAdd(mLocalBase, mInWG)
					nGlob := kb.IAdd(tileNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rn))

					kb.If(kb.LogAnd(kb.ULt(mLoc, tokCnt), kb.ULt(nGlob, N)), func() {
						sc := kb.LoadSharedF32(smemXSc, ptrSXSc, mInWG)
						gIdx := kb.IAdd(kb.IMul(halfM, c512), inTile)
						uIdx := kb.IAdd(gIdx, c256)
						gv := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, gIdx), sc)
						uv := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, uIdx), sc)
						sig := kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.ExtF32(GLSLExp, kb.FNeg(gv))))
						swi := kb.FMul(kb.FMul(gv, sig), uv)
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreF32(outBuf, kb.IAdd(kb.IMul(outRow, N), nGlob), swi)
					})
				}
				kb.WorkgroupBarrier()
			}
		}
	})
	return kb.EndMain()
}

// GroupedFusedMoEDownFP8Shader is the Phase 9 single-dispatch Grouped On-The-Fly Fused FP8_E4M3 CoopMatrix MoE Down kernel!
// Reads MoEHiddenFP8[OutOff+m, 640] directly, decodes Down weights (IQ4_NL, Q2_0, Q5_0) on-the-fly into 14.5 KB single-buffer LDS,
// and writes MoEOutF32[OutOff+m, 2560] for a single deterministic MoEWaveReduce!
// Tile: M=64, N=64, K_step=64 (10 iterations for K=640). Grid = (N/64 = 40, TotalMTiles, 1), local_size_x = 128.
func GroupedFusedMoEDownFP8Shader(dType gguf.TensorType) []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapFloat8EXT)
	kb.M.Capability(CapFloat8CooperativeMatrixEXT)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_EXT_float8")
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tFP8 := kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
	tVec4FP8 := kb.M.TypeVector(tFP8, 4)
	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// 14.6 KB single-buffer LDS (< 16 KB -> 4 WG/CU!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(64 * 20)   // 5,120 B: HidFP8 [64 x 64]
	smemB, ptrSB := kb.DeclareWorkgroupU32(64 * 20)   // 5,120 B: Down FP8 [64 x 64]
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)   // 4,096 B: Epilogue
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(64)    // 256 B: cached hidScale[outOff+m] / WScale
	smemLut, ptrSLut := kb.DeclareWorkgroupF32(16)    // 64 B: IQ4_NL LUT

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	var vC [4]uint32
	for i := 0; i < 4; i++ {
		vC[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatC, vC[i], StorageFunction)
	}
	for i := 0; i < 4; i++ {
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	jobsAddr := kb.LoadPC(0, kb.TU64)
	tileMapAddr := kb.LoadPC(1, kb.TU64)
	xFP8Addr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	outAddr := kb.LoadPC(5, kb.TU64)
	lutAddr := kb.LoadPC(6, kb.TU64)
	N := kb.LoadPC(8, kb.TU32)
	K := kb.LoadPC(9, kb.TU32)
	wScale := kb.LoadPC(10, kb.TF32)
	totalMTiles := kb.LoadPC(11, kb.TU32)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	subM := kb.Shr(subID, kb.C1)
	subN := kb.BitAnd(subID, kb.C1)

	if dType == gguf.TypeIQ4_NL {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, lutAddr)
		kb.If(kb.ULt(lid, c16), func() {
			kb.StoreSharedF32(smemLut, ptrSLut, lid, kb.LoadS8AsF32(lutS8, lid))
		})
	}

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		tileMapU32 := kb.U64ToBuf(kb.PtrBufU32, tileMapAddr)
		jobIdx := kb.LoadU32(tileMapU32, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapU32, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

		c48 := kb.M.ConstantU64(kb.TU64, 48)
		jobBase := kb.IAddU64(jobsAddr, kb.IMulU64(kb.U32ToU64(jobIdx), c48))
		jobU64 := kb.U64ToBuf(kb.PtrBufU64, jobBase)
		jobU32 := kb.U64ToBuf(kb.PtrBufU32, jobBase)
		bdaDown := kb.LoadU64(jobU64, kb.C2)
		tokCnt := kb.LoadU32(jobU32, kb.C7)
		outOff := kb.LoadU32(jobU32, kb.C8)

		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
		invWScale := kb.FDiv(kb.CF1, wScale)
		kb.If(kb.ULt(lid, c64), func() {
			mLoc := kb.IAdd(mLocalBase, lid)
			ok := kb.ULt(mLoc, tokCnt)
			mSafe := kb.Select(kb.TU32, ok, kb.IAdd(outOff, mLoc), kb.C0)
			sc := kb.Select(kb.TF32, ok, kb.FMul(kb.LoadF32(xScBuf, mSafe), invWScale), kb.CF0)
			kb.StoreSharedF32(smemXSc, ptrSXSc, lid, sc)
		})
		kb.WorkgroupBarrier()

		tileNBase := kb.IMul(wgN, c64)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xFP8Addr)
		kDiv16 := kb.Shr(K, kb.C4)
		c20 := kb.M.ConstantU32(kb.TU32, 20)
		cf448 := kb.M.ConstantF32(kb.TF32, 448.0)
		cfNeg448 := kb.M.ConstantF32(kb.TF32, -448.0)

		ldRow0 := kb.Shr(lid, kb.C2)       // 0..31
		ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
		ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12

		// Weight decode mapping: 64 rows x 2 blocks of 32 elems = 128 threads -> 1 thread = 32 elems (exact 1 IQ4_NL/Q5_0 block!)
		wRowLoc := kb.Shr(lid, kb.C1)          // 0..63
		wBlk := kb.BitAnd(lid, kb.C1)          // 0 or 1
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wColInTile := kb.Shl(wBlk, kb.C5)      // 0 or 32
		wSmOff := kb.IAdd(kb.IMul(wRowLoc, c20), kb.Shl(wBlk, kb.C3)) // 0 or 8 u32s

		var ptrA [2][4]uint32
		var ptrB [2][4]uint32
		for h := uint32(0); h < 2; h++ {
			mOff := kb.IMul(kb.IAdd(kb.Shl(subM, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c20)
			nOff := kb.IMul(kb.IAdd(kb.Shl(subN, kb.C5), kb.M.ConstantU32(kb.TU32, h*16)), c20)
			for ks := uint32(0); ks < 4; ks++ {
				kOff := kb.M.ConstantU32(kb.TU32, ks*4)
				ptrA[h][ks] = kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSA, ptrA[h][ks], smemA, kb.IAdd(mOff, kOff))
				ptrB[h][ks] = kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSB, ptrB[h][ks], smemB, kb.IAdd(nOff, kOff))
			}
		}

		// Main K loop: K_step = 64 (10 iterations for K=640)
		kb.ForU32(kb.C0, K, c64, func(kBase uint32) {
			kBaseV4 := kb.Shr(kBase, kb.C4)
			for rStep := uint32(0); rStep < 64; rStep += 32 {
				rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, rStep))
				smBase := kb.IAdd(kb.IMul(rLoc, c20), ldColU32)
				mLoc := kb.IAdd(mLocalBase, rLoc)
				mOk := kb.ULt(mLoc, tokCnt)
				rowSafe := kb.Select(kb.TU32, mOk, kb.IAdd(outOff, mLoc), kb.C0)
				xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(rowSafe, kDiv16), kb.IAdd(kBaseV4, ldColV4)))
				for wi := uint32(0); wi < 4; wi++ {
					w := kb.Select(kb.TU32, mOk, kb.Extract(kb.TU32, xv, wi), kb.C0)
					kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), w)
				}
			}

			colGlob := kb.IAdd(kBase, wColInTile)
			emitDequant32DownToFP8Store(kb, dType, bdaDown, smemLut, ptrSLut, wRowGlob, colGlob, K, wScale,
				smemB, ptrSB, wSmOff, tFP8, tVec4FP8, cfNeg448, cf448, wRowOk)

			kb.WorkgroupBarrier()

			var cReg [4]uint32
			for i := 0; i < 4; i++ {
				cReg[i] = kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
			}
			for ks := uint32(0); ks < 4; ks++ {
				a0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, ptrA[0][ks], cRowMajor, c20)
				a1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a1, ptrA[1][ks], cRowMajor, c20)
				b0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cColMajor, c20)
				b1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cColMajor, c20)

				n00 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n00, a0, b0, cReg[0])
				n01 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n01, a0, b1, cReg[1])
				n10 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n10, a1, b0, cReg[2])
				n11 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n11, a1, b1, cReg[3])
				cReg[0], cReg[1], cReg[2], cReg[3] = n00, n01, n10, n11
			}
			for i := 0; i < 4; i++ {
				kb.M.Op(OpStore, vC[i], cReg[i])
			}
			kb.WorkgroupBarrier()
		})

		// Epilogue: store 2x2 tiles -> smemC -> scaled FP32 write to OutAddr[outOff+m, n]
		outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		subMBase := kb.Shl(subM, kb.C5)
		subNBase := kb.IAdd(tileNBase, kb.Shl(subN, kb.C5))
		subCBase := kb.IMul(subID, c256)
		ptrC := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)

		for hm := uint32(0); hm < 2; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				mat := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, mat, vC[ci])
				kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, mat, cRowMajor, c16)
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					flat := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, eIdx*32))
					rm := kb.Shr(flat, kb.C4)
					rn := kb.BitAnd(flat, c15)
					mInWG := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					mLoc := kb.IAdd(mLocalBase, mInWG)
					nGlob := kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rn))
					kb.If(kb.LogAnd(kb.ULt(mLoc, tokCnt), kb.ULt(nGlob, N)), func() {
						val := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, flat)), kb.LoadSharedF32(smemXSc, ptrSXSc, mInWG))
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreF32(outBuf, kb.IAdd(kb.IMul(outRow, N), nGlob), val)
					})
				}
			}
		}
	})
	return kb.EndMain()
}
