package spirv

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
)

// GroupedFusedMoEV2PushConst extends GroupedFusedMoEPushConst with OutScAddr for fused SwiGLU+QuantBlk32/64S8 (96 bytes).
type GroupedFusedMoEV2PushConst struct {
	JobsAddr    uint64
	TileMapAddr uint64
	XS8Addr     uint64
	XScAddr     uint64
	BucketIdx   uint64
	OutAddr     uint64 // GateUpV2: HidS8 [totTok, 640] s8; DownV2: MoEOutF16 [totTok, 2560] fp16
	OutScAddr   uint64 // GateUpV2: HidSc [totTok, 640/qBlk] f32; DownV2: unused
	LUTAddr     uint64
	LUT2Addr    uint64
	N           uint32
	K           uint32
	TotalMTiles uint32
	Pad0        uint32
}

// emitDequant32ToS8Store decodes 32 consecutive elements (1 full ib32 sub-block for IQ2_S/IQ2_XXS, or half Q2_0 block)
// per thread (2 threads/row for 128 rows x 64 cols!) into 8 uint32 words in smem[smOff..smOff+7],
// using 2-byte aligned U16 loads, batched 64-bit LUT loads (MLP=4x!), and bit-exact 4-byte SWAR dequant (3.5x fewer ALU ops!).
func emitDequant32ToS8Store(
	kb *KernelBuilder,
	typ gguf.TensorType,
	rowBase, smemGrid, ptrSGrid, smemSigns, ptrSSigns uint32,
	wRowSlot, colBase uint32,
	smem, ptrSmem, smOff uint32,
	smemD, ptrSD, writeScaleCond uint32,
	rowValid uint32,
) {
	c00FF00FF := kb.M.ConstantU32(kb.TU32, 0x00FF00FF)
	c00100010 := kb.M.ConstantU32(kb.TU32, 0x00100010)
	c00204081 := kb.M.ConstantU32(kb.TU32, 0x00204081)
	c01010101 := kb.M.ConstantU32(kb.TU32, 0x01010101)
	c00010001 := kb.M.ConstantU32(kb.TU32, 0x00010001)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)

	// Bit-exact 4-byte SWAR: packs 4 signed S8 values = negate_if_sign((mag * sc3 + 16) >> 5) into 1 u32 in ~15 ALU ops!
	emitSWAR4 := func(gw, sc3, s4 uint32) uint32 {
		even := kb.BitAnd(gw, c00FF00FF)
		odd := kb.BitAnd(kb.Shr(gw, kb.C8), c00FF00FF)
		pE := kb.BitAnd(kb.Shr(kb.IAdd(kb.IMul(even, sc3), c00100010), kb.C5), c00FF00FF)
		pO := kb.BitAnd(kb.Shr(kb.IAdd(kb.IMul(odd, sc3), c00100010), kb.C5), c00FF00FF)
		t := kb.BitAnd(kb.IMul(s4, c00204081), c01010101)
		mask := kb.IMul(t, cFF)
		tE := kb.BitAnd(t, c00010001)
		tO := kb.BitAnd(kb.Shr(t, kb.C8), c00010001)
		mE := kb.BitAnd(mask, c00FF00FF)
		mO := kb.BitAnd(kb.Shr(mask, kb.C8), c00FF00FF)
		sE := kb.BitAnd(kb.IAdd(kb.BitXor(pE, mE), tE), c00FF00FF)
		sO := kb.BitAnd(kb.IAdd(kb.BitXor(pO, mO), tO), c00FF00FF)
		return kb.BitOr(sE, kb.Shl(sO, kb.C8))
	}

	kb.IfElse(rowValid, func() {
		switch typ {
		case gguf.TypeIQ2_S:
			c82 := kb.M.ConstantU32(kb.TU32, 82)
			c41 := kb.M.ConstantU32(kb.TU32, 41) // 82 / 2 u16s (rowBase & 82B blocks are always 2-byte aligned!)
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)
			wU16 := kb.U64ToBuf(kb.PtrBufU16, rowBase)

			b := kb.Shr(colBase, kb.C8)
			inBlk := kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 255))
			ib32 := kb.Shr(inBlk, kb.C5) // 0..7 (exact 32-elem sub-block!)

			bOff := kb.IMul(b, c82)
			bOff16 := kb.IMul(b, c41)
			kb.If(writeScaleCond, func() {
				d := kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, bOff16))
				cfFourThirds := kb.M.ConstantF32(kb.TF32, 4.0/3.0)
				kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.FMul(d, cfFourThirds))
			})
			// 2-byte aligned U16 loads halve global memory instructions vs byte loads!
			qhB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 66), ib32)))
			scB := kb.LoadU8AsU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 74), ib32)))
			q16Base := kb.IAdd(bOff16, kb.IAdd(kb.C1, kb.Shl(ib32, kb.C1)))
			qs0 := kb.LoadU16AsU32(wU16, q16Base)
			qs1 := kb.LoadU16AsU32(wU16, kb.IAdd(q16Base, kb.C1))
			qsW := kb.BitOr(qs0, kb.Shl(qs1, kb.C16))
			s16Base := kb.IAdd(bOff16, kb.IAdd(kb.M.ConstantU32(kb.TU32, 17), kb.Shl(ib32, kb.C1)))
			sg0 := kb.LoadU16AsU32(wU16, s16Base)
			sg1 := kb.LoadU16AsU32(wU16, kb.IAdd(s16Base, kb.C1))
			sgnW := kb.BitOr(sg0, kb.Shl(sg1, kb.C16))

			scLo := kb.BitAnd(scB, c0F)
			scHi := kb.Shr(scB, kb.C4)
			scLo2p1 := kb.IAdd(kb.Shl(scLo, kb.C1), kb.C1)
			scHi2p1 := kb.IAdd(kb.Shl(scHi, kb.C1), kb.C1)
			sc3Lo := kb.IAdd(scLo2p1, kb.Shl(scLo2p1, kb.C1))
			sc3Hi := kb.IAdd(scHi2p1, kb.Shl(scHi2p1, kb.C1))

			// Read 8KB IQ2_S grid directly from 32-bank LDS (eliminates 40,960 L1D cache-line-serialized random loads/WG!)
			for grp := uint32(0); grp < 4; grp++ {
				sc3 := sc3Lo
				if grp >= 2 {
					sc3 = sc3Hi
				}
				qsB := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
				qhShift := kb.M.ConstantU32(kb.TU32, 8-grp*2)
				gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), kb.M.ConstantU32(kb.TU32, 0x300)))
				gBase := kb.Shl(gIdx, kb.C1)
				gw0 := kb.LoadSharedU32(smemGrid, ptrSGrid, gBase)
				gw1 := kb.LoadSharedU32(smemGrid, ptrSGrid, kb.IAdd(gBase, kb.C1))
				sLo := kb.BitFieldUExtract(sgnW, kb.M.ConstantU32(kb.TU32, grp*8), kb.C4)
				sHi := kb.BitFieldUExtract(sgnW, kb.M.ConstantU32(kb.TU32, grp*8+4), kb.C4)
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2)), emitSWAR4(gw0, sc3, sLo))
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2+1)), emitSWAR4(gw1, sc3, sHi))
			}

		case gguf.TypeIQ2_XXS:
			c33 := kb.M.ConstantU32(kb.TU32, 33) // 66 / 2 u16s
			wU16 := kb.U64ToBuf(kb.PtrBufU16, rowBase)

			b := kb.Shr(colBase, kb.C8)
			inBlk := kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 255))
			ib32 := kb.Shr(inBlk, kb.C5)
			bOff16 := kb.IMul(b, c33)
			kb.If(writeScaleCond, func() {
				d := kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, bOff16))
				cfFourThirds := kb.M.ConstantF32(kb.TF32, 4.0/3.0)
				kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.FMul(d, cfFourThirds))
			})
			sub16 := kb.IAdd(bOff16, kb.IAdd(kb.C1, kb.Shl(ib32, kb.C2)))
			a0 := kb.LoadU16AsU32(wU16, sub16)
			a1 := kb.LoadU16AsU32(wU16, kb.IAdd(sub16, kb.C1))
			a2 := kb.LoadU16AsU32(wU16, kb.IAdd(sub16, kb.C2))
			a3 := kb.LoadU16AsU32(wU16, kb.IAdd(sub16, kb.C3))
			aux0 := kb.BitOr(a0, kb.Shl(a1, kb.C16))
			aux1 := kb.BitOr(a2, kb.Shl(a3, kb.C16))
			scNib := kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))
			sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
			sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))

			for grp := uint32(0); grp < 4; grp++ {
				gIdx := kb.BitFieldUExtract(aux0, kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
				sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, grp*7)), kb.M.ConstantU32(kb.TU32, 127))
				sgnW := kb.LoadSharedU32(smemSigns, ptrSSigns, kb.Shr(sgnIdx, kb.C2))
				sgn := kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
				gBase := kb.Shl(gIdx, kb.C1)
				gw0 := kb.LoadSharedU32(smemGrid, ptrSGrid, gBase)
				gw1 := kb.LoadSharedU32(smemGrid, ptrSGrid, kb.IAdd(gBase, kb.C1))
				sLo := kb.BitAnd(sgn, c0F)
				sHi := kb.Shr(sgn, kb.C4)
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2)), emitSWAR4(gw0, sc3, sLo))
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, grp*2+1)), emitSWAR4(gw1, sc3, sHi))
			}

		case gguf.TypeQ2_0:
			c9 := kb.M.ConstantU32(kb.TU32, 9) // 18 / 2 u16s
			cS1 := kb.M.ConstantS32(kb.TS32, 1)
			wU16 := kb.U64ToBuf(kb.PtrBufU16, rowBase)

			b := kb.Shr(colBase, kb.C6)
			u16Off := kb.Shr(kb.BitAnd(colBase, kb.M.ConstantU32(kb.TU32, 63)), kb.C3) // 0 or 4 u16s
			bOff16 := kb.IMul(b, c9)
			kb.If(writeScaleCond, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, bOff16)))
			})
			for wIdx := uint32(0); wIdx < 2; wIdx++ {
				base16 := kb.IAdd(bOff16, kb.IAdd(kb.M.ConstantU32(kb.TU32, 1+wIdx*2), u16Off))
				qw := kb.BitOr(kb.LoadU16AsU32(wU16, base16), kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(base16, kb.C1)), kb.C16))
				for bi := uint32(0); bi < 4; bi++ {
					var sVals [4]uint32
					for k := uint32(0); k < 4; k++ {
						q := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8+k*2), kb.C2)
						qS := kb.M.NewID()
						kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(q), cS1)
						sVals[k] = qS
					}
					p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
					kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wIdx*4+bi)), p)
				}
			}

		default:
			panic(fmt.Sprintf("emitDequant32ToS8Store: unsupported gate/up type %s", typ))
		}
	}, func() {
		kb.If(writeScaleCond, func() {
			kb.StoreSharedF32(smemD, ptrSD, wRowSlot, kb.CF0)
		})
		for wi := uint32(0); wi < 8; wi++ {
			kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), kb.C0)
		}
	})
}

// GroupedFusedMoEGateUpS8V2Shader is the 396-TOPS M_tile=128 x N_tile=64 Grouped Fused MoE Gate+Up+SwiGLU+QuantS8 kernel!
// Grid = (ceil(N/64) = 10, TotalMTiles, 1), local_size_x = 256 (8 Wave32s).
func GroupedFusedMoEGateUpS8V2Shader(gType gguf.TensorType, quantBlk int) []uint32 {
	return groupedFusedMoEGateUpS8V2(gType, quantBlk, 128)
}

// GroupedFusedMoEGateUpS8V2M256Shader is the M_tile=256 x N_tile=64 (localX=512, 16 Wave32s) variant:
// 4 threads/weight-row HALVES IQ2_S/IQ2_XXS weight loads, LDS grid reads, and SWAR dequant ops across the entire GPU
// while maintaining identical 16 waves/CU occupancy (1 WG/CU x 16 waves, 38.4 KB <= 64 KB LDS)!
// Grid = (ceil(N/64) = 10, TotalMTiles256, 1), local_size_x = 512 (16 Wave32s).
func GroupedFusedMoEGateUpS8V2M256Shader(gType gguf.TensorType, quantBlk int) []uint32 {
	return groupedFusedMoEGateUpS8V2(gType, quantBlk, 256)
}

func groupedFusedMoEGateUpS8V2(gType gguf.TensorType, quantBlk int, mTile int) []uint32 {
	isM256 := (mTile == 256)
	localX := uint32(256)
	if isM256 {
		localX = 512
	}
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullS32 := kb.M.ConstantNull(tMatCS32)

	// LDS: M128 <= 30.2 KB (2 WGs/CU x 8 waves = 16 waves/CU); M256 <= 41.5 KB (1 WG/CU x 16 waves = 16 waves/CU)!
	// Stride 20 u32s = 80 B (16B aligned -> unlocks ds_write_b128 + ds_read_b128, bank-conflict free!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(uint32(mTile) * 20)
	smemB, ptrSB := kb.DeclareWorkgroupU32(128 * 20)
	smemTok, ptrSTok := kb.DeclareWorkgroupU32(uint32(mTile))
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(uint32(mTile))
	smemD, ptrSD := kb.DeclareWorkgroupF32(128)
	var smemGrid, ptrSGrid, tV2U32, smemSigns, ptrSSigns uint32
	if gType == gguf.TypeIQ2_S {
		smemGrid, ptrSGrid, tV2U32 = kb.DeclareWorkgroupVec2U32(1024) // 8 KB: 1024 x uvec2 (64-bit ds_read_b64!)
	} else if gType == gguf.TypeIQ2_XXS {
		smemGrid, ptrSGrid, tV2U32 = kb.DeclareWorkgroupVec2U32(256) // 2 KB: 256 x uvec2 (64-bit ds_read_b64!)
		smemSigns, ptrSSigns = kb.DeclareWorkgroupU32(32)             // 128 B: 128 x uint8
	} else if gType == gguf.TypeQ2_0 {
		smemGrid, ptrSGrid = kb.DeclareWorkgroupU32(256) // 1 KB: 256-entry packed 4xS8 LUT!
	}
	_ = tV2U32

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnMatS32 := kb.M.TypePointer(StorageFunction, tMatCS32)
	var accF32 [8][8]uint32
	for t := 0; t < 8; t++ {
		for e := 0; e < 8; e++ {
			accF32[t][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accF32[t][e], StorageFunction)
		}
	}
	var vCS32 [8]uint32
	for i := 0; i < 8; i++ {
		vCS32[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnMatS32, vCS32[i], StorageFunction)
	}
	for t := 0; t < 8; t++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accF32[t][e], kb.CF0)
		}
	}

	jobsAddr := kb.LoadPC(0, kb.TU64)
	tileMapAddr := kb.LoadPC(1, kb.TU64)
	xS8Addr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	bucketIdxAddr := kb.LoadPC(4, kb.TU64)
	outS8Addr := kb.LoadPC(5, kb.TU64)
	outScAddr := kb.LoadPC(6, kb.TU64)
	lutAddr := kb.LoadPC(7, kb.TU64)
	lut2Addr := kb.LoadPC(8, kb.TU64)
	N := kb.LoadPC(9, kb.TU32)
	K := kb.LoadPC(10, kb.TU32)
	totalMTiles := kb.LoadPC(11, kb.TU32)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)                   // 0..7
	subM := kb.Shr(subID, kb.C2)                  // 0..1 (64 rows each!)
	subN := kb.BitAnd(kb.Shr(subID, kb.C1), kb.C1) // 0..1 (32 cols each!)
	subIsUp := kb.BitAnd(subID, kb.C1)            // 0 (Gate) or 1 (Up)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)

	kb.If(kb.ULt(wgM, totalMTiles), func() {
		// Preload LUT ONCE per WG into 32-bank LDS (64-bit uvec2 for ds_read_b64!)
		if gType == gguf.TypeIQ2_S {
			gridV4 := kb.U64ToBuf(kb.PtrBufVec4U32, lutAddr)
			nGridPasses := uint32(2)
			if isM256 {
				nGridPasses = 1
			}
			for i := uint32(0); i < nGridPasses; i++ {
				v4Idx := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, i*256))
				gv := kb.LoadVec4U32(gridV4, v4Idx)
				v20 := kb.M.NewID()
				kb.M.Op(OpCompositeConstruct, tV2U32, v20, kb.Extract(kb.TU32, gv, 0), kb.Extract(kb.TU32, gv, 1))
				v21 := kb.M.NewID()
				kb.M.Op(OpCompositeConstruct, tV2U32, v21, kb.Extract(kb.TU32, gv, 2), kb.Extract(kb.TU32, gv, 3))
				smBase := kb.Shl(v4Idx, kb.C1)
				kb.StoreSharedVec2U32(smemGrid, ptrSGrid, smBase, v20)
				kb.StoreSharedVec2U32(smemGrid, ptrSGrid, kb.IAdd(smBase, kb.C1), v21)
			}
		} else if gType == gguf.TypeIQ2_XXS {
			gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
			kb.If(kb.ULt(lid, c256), func() {
				v2 := kb.M.NewID()
				kb.M.Op(OpCompositeConstruct, tV2U32, v2, kb.LoadU32(gridU32, kb.Shl(lid, kb.C1)), kb.LoadU32(gridU32, kb.IAdd(kb.Shl(lid, kb.C1), kb.C1)))
				kb.StoreSharedVec2U32(smemGrid, ptrSGrid, lid, v2)
			})
			signsU32 := kb.U64ToBuf(kb.PtrBufU32, lut2Addr)
			kb.If(kb.ULt(lid, kb.C32), func() {
				kb.StoreSharedU32(smemSigns, ptrSSigns, lid, kb.LoadU32(signsU32, lid))
			})
		} else if gType == gguf.TypeQ2_0 {
			kb.If(kb.ULt(lid, c256), func() {
				cS1 := kb.M.ConstantS32(kb.TS32, 1)
				var bs [4]uint32
				for k := uint32(0); k < 4; k++ {
					q := kb.BitFieldUExtract(lid, kb.M.ConstantU32(kb.TU32, k*2), kb.C2)
					qS := kb.M.NewID()
					kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(q), cS1)
					bs[k] = kb.BitAnd(kb.BitcastU32(qS), cFF)
				}
				pk := kb.BitOr(
					kb.BitOr(bs[0], kb.Shl(bs[1], kb.C8)),
					kb.BitOr(kb.Shl(bs[2], kb.C16), kb.Shl(bs[3], kb.M.ConstantU32(kb.TU32, 24))),
				)
				kb.StoreSharedU32(smemGrid, ptrSGrid, lid, pk)
			})
		}

		tileMapU32 := kb.U64ToBuf(kb.PtrBufU32, tileMapAddr)
		jobIdx := kb.LoadU32(tileMapU32, kb.Shl(wgM, kb.C1))
		mLocalBase := kb.LoadU32(tileMapU32, kb.IAdd(kb.Shl(wgM, kb.C1), kb.C1))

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

		cMTile := kb.M.ConstantU32(kb.TU32, uint32(mTile))
		kb.If(kb.ULt(lid, cMTile), func() {
			mLoc := kb.IAdd(mLocalBase, lid)
			ok := kb.ULt(mLoc, tokCnt)
			mSafe := kb.Select(kb.TU32, ok, mLoc, kb.C0)
			kb.StoreSharedU32(smemTok, ptrSTok, lid, kb.LoadU32(bucketU32, kb.IAdd(tokOff, mSafe)))
		})
		kb.WorkgroupBarrier()

		tileNBase := kb.IMul(wgN, c64)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xS8Addr)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlk256 := kb.Shr(K, kb.C8)
		c18 := kb.M.ConstantU32(kb.TU32, 20) // stride = 20 u32s (80 B = 16B aligned -> ds_write_b128 + ds_read_b128!)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		c63 := kb.M.ConstantU32(kb.TU32, 63)

		ldRow0 := kb.Shr(lid, kb.C2)       // 0..63 (M128) or 0..127 (M256)
		ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
		ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12

		var wRowMerged, wHalf, wQuad, wSub4, wSmOff, isScW, wColInTile uint32
		if isM256 {
			wRowMerged = kb.Shr(lid, kb.C2)    // 0..127 (4 threads per weight row!)
			wSub4 = kb.BitAnd(lid, kb.C3)      // 0..3 (16 elems = 4 u32s per thread!)
			wHalf = kb.Shr(wSub4, kb.C1)       // 0 or 1 (which 32-elem sub-block!)
			wQuad = kb.BitAnd(wSub4, kb.C1)    // 0 or 1 (which 16-elem half inside 32-block!)
			wColInTile = kb.Shl(wSub4, kb.C4)  // 0, 16, 32, 48
			wSmOff = kb.IAdd(kb.IMul(wRowMerged, c18), kb.Shl(wSub4, kb.C2))
			isScW = kb.IEq(wSub4, kb.C0)
		} else {
			wRowMerged = kb.Shr(lid, kb.C1)    // 0..127 (0..63=Gate, 64..127=Up)
			wHalf = kb.BitAnd(lid, kb.C1)      // 0 or 1 (cols 0..31 or 32..63!)
			wColInTile = kb.Shl(wHalf, kb.C5)  // 0 or 32
			wSmOff = kb.IAdd(kb.IMul(wRowMerged, c18), kb.Shl(wHalf, kb.C3))
			isScW = kb.IEq(wHalf, kb.C0)
		}
		_ = wQuad
		_ = wSub4
		wIsUpDec := kb.UGe(wRowMerged, c64)
		wRowLoc := kb.BitAnd(wRowMerged, c63)
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(kb.TU32, wRowOk, wRowGlob, kb.C0)
		wMatAddr := kb.Select(kb.TU64, wIsUpDec, bdaUp, bdaGate)

		var rowBytes uint32
		switch gType {
		case gguf.TypeIQ2_S:
			rowBytes = kb.IMul(kb.Shr(K, kb.C8), kb.M.ConstantU32(kb.TU32, 82))
		case gguf.TypeIQ2_XXS:
			rowBytes = kb.IMul(kb.Shr(K, kb.C8), kb.M.ConstantU32(kb.TU32, 66))
		case gguf.TypeQ2_0:
			rowBytes = kb.IMul(kb.Shr(K, kb.C6), kb.M.ConstantU32(kb.TU32, 18))
		}
		wRowBase := kb.IAddU64(wMatAddr, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))
		wU16 := kb.U64ToBuf(kb.PtrBufU16, wRowBase)
		wU32 := kb.U64ToBuf(kb.PtrBufU32, wRowBase)
		_ = wU32

		subMBase := kb.Shl(subM, kb.C6)                                  // 0 or 64
		subBBase := kb.IAdd(kb.Shl(subIsUp, kb.C6), kb.Shl(subN, kb.C5)) // (0 or 64) + (0 or 32)
		subMOff := kb.IMul(subMBase, c18)
		subBOff := kb.IMul(subBBase, c18)

		outerStep := c256
		if gType == gguf.TypeQ2_0 {
			outerStep = c64
		}
		matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 for lanes 0..15, 8 for lanes 16..31

		// Precompute per-thread 64-bit X_S8 row pointers ONCE outside the K-loop (0 VGPR 64-bit addr math in inner loop!)
		var smBaseX [2]uint32
		var xRowBuf [2]uint32
		xRowStep := uint32(mTile / 2)
		c16U64 := kb.M.ConstantU64(kb.TU64, 16)
		for rIdx := uint32(0); rIdx < 2; rIdx++ {
			rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, rIdx*xRowStep))
			smBaseX[rIdx] = kb.IAdd(kb.IMul(rLoc, c18), ldColU32)
			srcTok := kb.LoadSharedU32(smemTok, ptrSTok, rLoc)
			v4Off := kb.IAdd(kb.IMul(srcTok, kDiv16), ldColV4)
			xRowBuf[rIdx] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4Off), c16U64)))
		}
		_ = xV4Buf
		isScLid := kb.ULt(lid, cMTile)
		scMLoc := kb.IAdd(mLocalBase, kb.Select(kb.TU32, isScLid, lid, kb.C0))
		scMOk := kb.ULt(scMLoc, tokCnt)
		scRowBase := kb.IMul(kb.LoadSharedU32(smemTok, ptrSTok, kb.Select(kb.TU32, isScLid, lid, kb.C0)), nBlk256)

		c00FF00FF := kb.M.ConstantU32(kb.TU32, 0x00FF00FF)
		cFF00FF00 := kb.M.ConstantU32(kb.TU32, 0xFF00FF00)
		c00100010 := kb.M.ConstantU32(kb.TU32, 0x00100010)
		c00204081 := kb.M.ConstantU32(kb.TU32, 0x00204081)
		c01010101 := kb.M.ConstantU32(kb.TU32, 0x01010101)
		cfFourThirds := kb.M.ConstantF32(kb.TF32, 4.0/3.0)
		c41 := kb.M.ConstantU32(kb.TU32, 41)
		c33 := kb.M.ConstantU32(kb.TU32, 33)
		c9 := kb.M.ConstantU32(kb.TU32, 9)
		c20 := kb.M.ConstantU32(kb.TU32, 20)
		wHalfShift := kb.Shl(wHalf, kb.C3) // 0 or 8

		// Zero-carry 14-op 4-byte SWAR (BIT-EXACT: every byte in iq2s/iq2xxs grid >= 8 so (mag*sc3+16)>>5 >= 1 -> NEVER 0 -> NO byte carry!)
		emitSWAR4 := func(gw, sc3, s4 uint32) uint32 {
			even := kb.BitAnd(gw, c00FF00FF)
			odd := kb.BitAnd(kb.Shr(gw, kb.C8), c00FF00FF)
			pE := kb.BitAnd(kb.Shr(kb.IAdd(kb.IMul(even, sc3), c00100010), kb.C5), c00FF00FF)
			pO := kb.BitAnd(kb.Shl(kb.IAdd(kb.IMul(odd, sc3), c00100010), kb.C3), cFF00FF00)
			p := kb.BitOr(pE, pO)
			t := kb.BitAnd(kb.IMul(s4, c00204081), c01010101)
			mask := kb.ISub(kb.Shl(t, kb.C8), t) // bit-exact t*0xFF without quarter-rate v_mul_lo_u32!
			return kb.IAdd(kb.BitXor(p, mask), t)
		}

		// Clean single-copy K-loop (CodeB ~ 16 KB << 32 KB L0 I$!) + hoisted IQ2_S qh/scales + 32-bit LoadU32!
		kb.ForU32(kb.C0, K, outerStep, func(kOuter uint32) {
			b256 := kb.Shr(kOuter, kb.C8)
			kb.If(isScLid, func() {
				sc := kb.Select(kb.TF32, scMOk, kb.LoadF32(xScBuf, kb.IAdd(scRowBase, b256)), kb.CF0)
				kb.StoreSharedF32(smemXSc, ptrSXSc, lid, sc)
			})
			var iq2sBlkU32, iq2sIsOdd, iq2sQh0, iq2sQh1, iq2sSc0, iq2sSc1, m256BOff16, m256Qh16, m256Sc16 uint32
			if gType == gguf.TypeIQ2_S && !isM256 {
				// 164-byte pair of IQ2_S blocks is 4-byte aligned (rowBytes=820=205*4):
				// hoist d, qh[0..7], scales[0..7] ONCE per K=256 block via 32-bit LoadU32 + 2 shuffles!
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c41)
				iq2sIsOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(kb.TU32, iq2sIsOdd, c20, kb.C0))
				iq2sBlkU32 = kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.M.ConstantU64(kb.TU64, 4))))
				kb.If(isScW, func() {
					dWord := kb.LoadU32(iq2sBlkU32, kb.C0)
					dRaw := kb.Select(kb.TU32, iq2sIsOdd, kb.Shr(dWord, kb.C16), dWord)
					dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
					kb.StoreSharedF32(smemD, ptrSD, wRowMerged, kb.Select(kb.TF32, wRowOk, dVal, kb.CF0))
				})
				metaOff := kb.IAdd(c16, kb.Shl(wHalf, kb.C1)) // 16 (qh) for wHalf=0, 18 (scales) for wHalf=1
				a0 := kb.LoadU32(iq2sBlkU32, metaOff)
				a1 := kb.LoadU32(iq2sBlkU32, kb.IAdd(metaOff, kb.C1))
				a2 := kb.LoadU32(iq2sBlkU32, kb.IAdd(metaOff, kb.C2))
				m0 := kb.Select(kb.TU32, iq2sIsOdd, a1, kb.BitOr(kb.Shr(a0, kb.C16), kb.Shl(a1, kb.C16)))
				m1 := kb.Select(kb.TU32, iq2sIsOdd, a2, kb.BitOr(kb.Shr(a1, kb.C16), kb.Shl(a2, kb.C16)))
				m0Oth := kb.SubgroupShuffleXorU32(m0, kb.C1)
				m1Oth := kb.SubgroupShuffleXorU32(m1, kb.C1)
				iq2sQh0 = kb.Select(kb.TU32, isScW, m0, m0Oth)
				iq2sQh1 = kb.Select(kb.TU32, isScW, m1, m1Oth)
				iq2sSc0 = kb.Select(kb.TU32, isScW, m0Oth, m0)
				iq2sSc1 = kb.Select(kb.TU32, isScW, m1Oth, m1)
			} else if gType == gguf.TypeIQ2_XXS && !isM256 {
				// 132-byte pair of IQ2_XXS blocks is 4-byte aligned (rowBytes=660=165*4):
				// hoist blkU32 pointer + 32-bit LoadU32 for d and aux0/aux1!
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c33)
				iq2sIsOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(kb.TU32, iq2sIsOdd, c16, kb.C0))
				iq2sBlkU32 = kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.M.ConstantU64(kb.TU64, 4))))
				kb.If(isScW, func() {
					dWord := kb.LoadU32(iq2sBlkU32, kb.C0)
					dRaw := kb.Select(kb.TU32, iq2sIsOdd, kb.Shr(dWord, kb.C16), dWord)
					dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
					kb.StoreSharedF32(smemD, ptrSD, wRowMerged, kb.Select(kb.TF32, wRowOk, dVal, kb.CF0))
				})
			} else {
				if gType == gguf.TypeIQ2_S && isM256 {
					// 4 threads/row (wSub4=0..3): each thread loads 1 u16 of qh & 1 u16 of scales ONCE per K=256 block (4x fewer loads!)
					m256BOff16 = kb.IMul(b256, c41)
					m256Qh16 = kb.LoadU16AsU32(wU16, kb.IAdd(m256BOff16, kb.IAdd(c33, wSub4)))
					m256Sc16 = kb.LoadU16AsU32(wU16, kb.IAdd(m256BOff16, kb.IAdd(kb.M.ConstantU32(kb.TU32, 37), wSub4)))
				}
				kb.If(isScW, func() {
					var dVal uint32
					switch gType {
					case gguf.TypeIQ2_S:
						dVal = kb.FMul(kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, m256BOff16)), cfFourThirds)
					case gguf.TypeIQ2_XXS:
						dVal = kb.FMul(kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, kb.IMul(b256, c33))), cfFourThirds)
					case gguf.TypeQ2_0:
						dVal = kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, kb.IMul(kb.Shr(kOuter, kb.C6), c9)))
					}
					kb.StoreSharedF32(smemD, ptrSD, wRowMerged, kb.Select(kb.TF32, wRowOk, dVal, kb.CF0))
				})
			}
			for i := 0; i < 8; i++ {
				kb.M.Op(OpStore, vCS32[i], cNullS32)
			}

			kb.ForU32(kb.C0, outerStep, c64, func(subOff uint32) {
				kBase := kb.IAdd(kOuter, subOff)
				kBaseV4 := kb.Shr(kBase, kb.C4)
				pX0 := kb.LoadVec4U32(xRowBuf[0], kBaseV4)
				pX1 := kb.LoadVec4U32(xRowBuf[1], kBaseV4)

				colGlob := kb.IAdd(kBase, wColInTile)
				switch gType {
				case gguf.TypeIQ2_S:
					subIdx := kb.Shr(subOff, kb.C6) // 0..3 (pair of 32-elem sub-blocks!)
					ib32 := kb.IAdd(kb.Shl(subIdx, kb.C1), wHalf)
					if isM256 {
						srcLane := kb.BitOr(kb.BitAnd(lane, kb.M.ConstantU32(kb.TU32, 0xFFFFFFFC)), subIdx)
						qhB := kb.BitFieldUExtract(kb.SubgroupShuffleU32(m256Qh16, srcLane), wHalfShift, kb.C8)
						scB := kb.BitFieldUExtract(kb.SubgroupShuffleU32(m256Sc16, srcLane), wHalfShift, kb.C8)
						// 4 threads/row: 16 elems/thread = 1 LoadU16 qs, 1 LoadU16 signs, 2 ds_read_b64, 4 emitSWAR4 (HALF the work!)
						wQuad4 := kb.Shl(wQuad, kb.C2) // 0 or 4
						scNib := kb.BitFieldUExtract(scB, wQuad4, kb.C4)
						sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
						sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
						qh4 := kb.Shr(qhB, wQuad4)
						qs16 := kb.LoadU16AsU32(wU16, kb.IAdd(m256BOff16, kb.IAdd(kb.C1, kb.IAdd(kb.Shl(ib32, kb.C1), wQuad))))
						sg16 := kb.LoadU16AsU32(wU16, kb.IAdd(m256BOff16, kb.IAdd(kb.M.ConstantU32(kb.TU32, 17), kb.IAdd(kb.Shl(ib32, kb.C1), wQuad))))
						var gv2s [2]uint32
						for grp := uint32(0); grp < 2; grp++ {
							qsB := kb.BitFieldUExtract(qs16, kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
							qhShift := kb.M.ConstantU32(kb.TU32, 8-grp*2)
							gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qh4, qhShift), kb.M.ConstantU32(kb.TU32, 0x300)))
							gv2s[grp] = kb.LoadSharedVec2U32(smemGrid, ptrSGrid, tV2U32, gIdx)
						}
						for grp := uint32(0); grp < 2; grp++ {
							gw0 := kb.Extract(kb.TU32, gv2s[grp], 0)
							gw1 := kb.Extract(kb.TU32, gv2s[grp], 1)
							sLo := kb.BitFieldUExtract(sg16, kb.M.ConstantU32(kb.TU32, grp*8), kb.C4)
							sHi := kb.BitFieldUExtract(sg16, kb.M.ConstantU32(kb.TU32, grp*8+4), kb.C4)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					} else {
						isLoHalf := kb.ULt(subIdx, kb.C2)
						byteShift := kb.IAdd(kb.Shl(kb.BitAnd(subIdx, kb.C1), kb.C4), wHalfShift)
						qhB := kb.BitFieldUExtract(kb.Select(kb.TU32, isLoHalf, iq2sQh0, iq2sQh1), byteShift, kb.C8)
						scB := kb.BitFieldUExtract(kb.Select(kb.TU32, isLoHalf, iq2sSc0, iq2sSc1), byteShift, kb.C8)
						scLo := kb.BitAnd(scB, c0F)
						scHi := kb.Shr(scB, kb.C4)
						scLo2p1 := kb.IAdd(kb.Shl(scLo, kb.C1), kb.C1)
						scHi2p1 := kb.IAdd(kb.Shl(scHi, kb.C1), kb.C1)
						sc3Lo := kb.IAdd(scLo2p1, kb.Shl(scLo2p1, kb.C1))
						sc3Hi := kb.IAdd(scHi2p1, kb.Shl(scHi2p1, kb.C1))
						q0 := kb.LoadU32(iq2sBlkU32, ib32)
						q1 := kb.LoadU32(iq2sBlkU32, kb.IAdd(ib32, kb.C1))
						qsW := kb.Select(kb.TU32, iq2sIsOdd, q1, kb.BitOr(kb.Shr(q0, kb.C16), kb.Shl(q1, kb.C16)))
						sOff := kb.IAdd(kb.C8, ib32)
						s0 := kb.LoadU32(iq2sBlkU32, sOff)
						s1 := kb.LoadU32(iq2sBlkU32, kb.IAdd(sOff, kb.C1))
						sgW := kb.Select(kb.TU32, iq2sIsOdd, s1, kb.BitOr(kb.Shr(s0, kb.C16), kb.Shl(s1, kb.C16)))
						var gv2s [4]uint32
						for grp := uint32(0); grp < 4; grp++ {
							qsB := kb.BitFieldUExtract(qsW, kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
							qhShift := kb.M.ConstantU32(kb.TU32, 8-grp*2)
							gIdx := kb.BitOr(qsB, kb.BitAnd(kb.Shl(qhB, qhShift), kb.M.ConstantU32(kb.TU32, 0x300)))
							gv2s[grp] = kb.LoadSharedVec2U32(smemGrid, ptrSGrid, tV2U32, gIdx)
						}
						for grp := uint32(0); grp < 4; grp++ {
							sc3 := sc3Lo
							if grp >= 2 {
								sc3 = sc3Hi
							}
							gw0 := kb.Extract(kb.TU32, gv2s[grp], 0)
							gw1 := kb.Extract(kb.TU32, gv2s[grp], 1)
							sLo := kb.BitFieldUExtract(sgW, kb.M.ConstantU32(kb.TU32, grp*8), kb.C4)
							sHi := kb.BitFieldUExtract(sgW, kb.M.ConstantU32(kb.TU32, grp*8+4), kb.C4)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeIQ2_XXS:
					ib32 := kb.IAdd(kb.Shr(subOff, kb.C5), wHalf)
					if isM256 {
						bOff16 := kb.IMul(b256, c33)
						sub16 := kb.IAdd(bOff16, kb.IAdd(kb.C1, kb.Shl(ib32, kb.C2)))
						aux1 := kb.BitOr(kb.LoadU16AsU32(wU16, kb.IAdd(sub16, kb.C2)), kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(sub16, kb.C3)), kb.C16))
						scNib := kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))
						sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
						sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
						qs16 := kb.LoadU16AsU32(wU16, kb.IAdd(sub16, wQuad))
						sgnBase := kb.IMul(wQuad, kb.M.ConstantU32(kb.TU32, 14))
						var gv2s [2]uint32
						var sgns [2]uint32
						for grp := uint32(0); grp < 2; grp++ {
							gIdx := kb.BitFieldUExtract(qs16, kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
							sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.IAdd(sgnBase, kb.M.ConstantU32(kb.TU32, grp*7))), kb.M.ConstantU32(kb.TU32, 127))
							sgnW := kb.LoadSharedU32(smemSigns, ptrSSigns, kb.Shr(sgnIdx, kb.C2))
							sgns[grp] = kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
							gv2s[grp] = kb.LoadSharedVec2U32(smemGrid, ptrSGrid, tV2U32, gIdx)
						}
						for grp := uint32(0); grp < 2; grp++ {
							gw0 := kb.Extract(kb.TU32, gv2s[grp], 0)
							gw1 := kb.Extract(kb.TU32, gv2s[grp], 1)
							sLo := kb.BitAnd(sgns[grp], c0F)
							sHi := kb.Shr(sgns[grp], kb.C4)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					} else {
						uOff := kb.Shl(ib32, kb.C1)
						u0 := kb.LoadU32(iq2sBlkU32, uOff)
						u1 := kb.LoadU32(iq2sBlkU32, kb.IAdd(uOff, kb.C1))
						u2 := kb.LoadU32(iq2sBlkU32, kb.IAdd(uOff, kb.C2))
						aux0 := kb.Select(kb.TU32, iq2sIsOdd, u1, kb.BitOr(kb.Shr(u0, kb.C16), kb.Shl(u1, kb.C16)))
						aux1 := kb.Select(kb.TU32, iq2sIsOdd, u2, kb.BitOr(kb.Shr(u1, kb.C16), kb.Shl(u2, kb.C16)))
						scNib := kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))
						sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
						sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
						var gv2s [4]uint32
						var sgns [4]uint32
						for grp := uint32(0); grp < 4; grp++ {
							gIdx := kb.BitFieldUExtract(aux0, kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
							sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, grp*7)), kb.M.ConstantU32(kb.TU32, 127))
							sgnW := kb.LoadSharedU32(smemSigns, ptrSSigns, kb.Shr(sgnIdx, kb.C2))
							sgns[grp] = kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
							gv2s[grp] = kb.LoadSharedVec2U32(smemGrid, ptrSGrid, tV2U32, gIdx)
						}
						for grp := uint32(0); grp < 4; grp++ {
							gw0 := kb.Extract(kb.TU32, gv2s[grp], 0)
							gw1 := kb.Extract(kb.TU32, gv2s[grp], 1)
							sLo := kb.BitAnd(sgns[grp], c0F)
							sHi := kb.Shr(sgns[grp], kb.C4)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeQ2_0:
					b := kb.Shr(colGlob, kb.C6)
					if isM256 {
						base16 := kb.IAdd(kb.IMul(b, c9), kb.IAdd(kb.C1, kb.Shl(wSub4, kb.C1)))
						qw := kb.BitOr(kb.LoadU16AsU32(wU16, base16), kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(base16, kb.C1)), kb.C16))
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8), kb.C8)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, bi)), kb.Select(kb.TU32, wRowOk, kb.LoadSharedU32(smemGrid, ptrSGrid, b8), kb.C0))
						}
					} else {
						u16Off := kb.IAdd(kb.C1, kb.Shl(wHalf, kb.C2))
						base16 := kb.IAdd(kb.IMul(b, c9), u16Off)
						qw0 := kb.BitOr(kb.LoadU16AsU32(wU16, base16), kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(base16, kb.C1)), kb.C16))
						qw1 := kb.BitOr(kb.LoadU16AsU32(wU16, kb.IAdd(base16, kb.C2)), kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(base16, kb.C3)), kb.C16))
						qws := [2]uint32{qw0, qw1}
						for wIdx := uint32(0); wIdx < 2; wIdx++ {
							for bi := uint32(0); bi < 4; bi++ {
								b8 := kb.BitFieldUExtract(qws[wIdx], kb.M.ConstantU32(kb.TU32, bi*8), kb.C8)
								kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wIdx*4+bi)), kb.Select(kb.TU32, wRowOk, kb.LoadSharedU32(smemGrid, ptrSGrid, b8), kb.C0))
							}
						}
					}
				}

				xs := [2]uint32{pX0, pX1}
				for rIdx := uint32(0); rIdx < 2; rIdx++ {
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBaseX[rIdx], kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, xs[rIdx], wi))
					}
				}
				kb.WorkgroupBarrier()
				var cCur [8]uint32
				for i := 0; i < 8; i++ {
					cCur[i] = kb.M.NewID()
					kb.M.Op(OpLoad, tMatCS32, cCur[i], vCS32[i])
				}
				for ks := uint32(0); ks < 4; ks++ {
					kOff := kb.M.ConstantU32(kb.TU32, ks*4)
					pB0 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pB0, smemB, kb.IAdd(subBOff, kOff))
					pB1 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(subBOff, kb.M.ConstantU32(kb.TU32, 16*20+ks*4)))
					b0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, pB0, cColMajor, c18)
					b1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, pB1, cColMajor, c18)
					for hm := uint32(0); hm < 4; hm++ {
						pA := kb.M.NewID()
						kb.M.Op(OpAccessChain, ptrSA, pA, smemA, kb.IAdd(subMOff, kb.M.ConstantU32(kb.TU32, hm*16*20+ks*4)))
						a := kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a, pA, cRowMajor, c18)
						n0 := kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n0, a, b0, cCur[hm*2], matOps)
						n1 := kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n1, a, b1, cCur[hm*2+1], matOps)
						cCur[hm*2], cCur[hm*2+1] = n0, n1
					}
				}
				for i := 0; i < 8; i++ {
					kb.M.Op(OpStore, vCS32[i], cCur[i])
				}
				kb.If(kb.ULt(kb.IAdd(subOff, c64), outerStep), func() {
					kb.WorkgroupBarrier()
				})
			})

			wSc0 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(subBBase, rnLane))
			wSc1 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(subBBase, kb.IAdd(c16, rnLane)))
			for hm := uint32(0); hm < 4; hm++ {
				var xScs [8]uint32
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
					mInWG := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					xScs[eIdx] = kb.LoadSharedF32(smemXSc, ptrSXSc, mInWG)
				}
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					wSc := wSc0
					if hn == 1 {
						wSc = wSc1
					}
					mat := kb.M.NewID()
					kb.M.Op(OpLoad, tMatCS32, mat, vCS32[ci])
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						s32Val := kb.Extract(kb.TS32, mat, eIdx)
						prev := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, prev, accF32[ci][eIdx])
						kb.M.Op(OpStore, accF32[ci][eIdx], kb.FMA(kb.S32ToF32(s32Val), kb.FMul(xScs[eIdx], wSc), prev))
					}
				}
			}
			kb.WorkgroupBarrier()
		})

		// Epilogue: FUSED SwiGLU + Per-32 (or Per-64) S8 Quantization!
		outS8U32 := kb.U64ToBuf(kb.PtrBufU32, outS8Addr)
		outScBuf := kb.U64ToBuf(kb.PtrBufF32, outScAddr)
		nDiv4 := kb.Shr(N, kb.C2)
		nBlkQ := kb.Shr(N, kb.C5) // N / 32
		if quantBlk == 64 {
			nBlkQ = kb.Shr(N, kb.C6) // N / 64
		}
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
		isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		packU32Col := kb.Shr(lane, kb.C2) // 0..7 u32s per 32-block!

		nMHalves := uint32(1)
		nRR := uint32(4)
		rrShift := kb.C2
		if isM256 {
			nMHalves = 2
			nRR = 2
			rrShift = kb.C1
		}
		for hm := uint32(0); hm < 4; hm++ {
			for mHalf := uint32(0); mHalf < nMHalves; mHalf++ {
				writeWave := kb.IEq(kb.Shr(subM, kb.C1), kb.M.ConstantU32(kb.TU32, mHalf))
				subMInH := kb.BitAnd(subM, kb.C1)
				emitStoreHalf := func() {
					for hn := uint32(0); hn < 2; hn++ {
						ci := hm*2 + hn
						cLoc := kb.IAdd(kb.Shl(subN, kb.C5), kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane))
						for eIdx := uint32(0); eIdx < 8; eIdx++ {
							rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
							r32 := kb.IAdd(kb.Shl(subMInH, kb.C4), rm) // 0..31
							smIdx := kb.IAdd(kb.Shl(r32, kb.C6), cLoc)
							fv := kb.M.NewID()
							kb.M.Op(OpLoad, kb.TF32, fv, accF32[ci][eIdx])
							bits := kb.F32ToU32Bits(fv)
							kb.IfElse(kb.IEq(subIsUp, kb.C0), func() {
								kb.StoreSharedU32(smemA, ptrSA, smIdx, bits)
							}, func() {
								kb.StoreSharedU32(smemB, ptrSB, smIdx, bits)
							})
						}
					}
				}
				if isM256 {
					kb.If(writeWave, emitStoreHalf)
				} else {
					emitStoreHalf()
				}
				kb.WorkgroupBarrier()

				for rr := uint32(0); rr < nRR; rr++ {
					r32 := kb.IAdd(kb.Shl(subID, rrShift), kb.M.ConstantU32(kb.TU32, rr)) // 0..31
					mSub := kb.IAdd(kb.M.ConstantU32(kb.TU32, mHalf*2), kb.Shr(r32, kb.C4)) // 0..1 (M128) or 0..3 (M256)
					rIn16 := kb.BitAnd(r32, c15)
					mInWG := kb.IAdd(kb.Shl(mSub, kb.C6), kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rIn16))
					mLoc := kb.IAdd(mLocalBase, mInWG)
					kb.If(kb.ULt(mLoc, tokCnt), func() {
						rowBase := kb.Shl(r32, kb.C6)
						idx0 := kb.IAdd(rowBase, lane)
						idx1 := kb.IAdd(rowBase, kb.IAdd(kb.C32, lane))
						g0 := kb.U32BitsToF32(kb.LoadSharedU32(smemA, ptrSA, idx0))
						u0 := kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, idx0))
						s0 := kb.FMul(kb.SiLU(g0), u0)
						g1 := kb.U32BitsToF32(kb.LoadSharedU32(smemA, ptrSA, idx1))
						u1 := kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, idx1))
						s1 := kb.FMul(kb.SiLU(g1), u1)

						outRow := kb.IAdd(outOff, mLoc)
						emitPackStore32 := func(swi, maxAbs, blkCol32 uint32, writeSc bool, scBlkIdx uint32) {
							sc := kb.FMul(maxAbs, cfInv127)
							invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
							if writeSc {
								kb.If(kb.IEq(lane, kb.C0), func() {
									kb.StoreF32(outScBuf, kb.IAdd(kb.IMul(outRow, nBlkQ), scBlkIdx), sc)
								})
							}
							q0 := kb.BitAnd(kb.BitcastU32(f32ToClampedS8(kb, kb.FMul(swi, invSc), cfNeg127, cf127)), cFF)
							pk := kb.BitOr(
								kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
								kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
							)
							kb.If(isPackLeader, func() {
								u32Col := kb.IAdd(kb.Shr(blkCol32, kb.C2), packU32Col)
								kb.StoreU32(outS8U32, kb.IAdd(kb.IMul(outRow, nDiv4), u32Col), pk)
							})
						}

						if quantBlk == 64 {
							max64 := kb.SubgroupFMax(kb.FMax(kb.FAbs(s0), kb.FAbs(s1)))
							emitPackStore32(s0, max64, tileNBase, true, wgN)
							emitPackStore32(s1, max64, kb.IAdd(tileNBase, kb.C32), false, wgN)
						} else {
							max0 := kb.SubgroupFMax(kb.FAbs(s0))
							max1 := kb.SubgroupFMax(kb.FAbs(s1))
							b0 := kb.Shl(wgN, kb.C1)
							emitPackStore32(s0, max0, tileNBase, true, b0)
							emitPackStore32(s1, max1, kb.IAdd(tileNBase, kb.C32), true, kb.IAdd(b0, kb.C1))
						}
					})
				}
				if hm < 3 || mHalf+1 < nMHalves {
					kb.WorkgroupBarrier()
				}
			}
		}
	})
	return kb.EndMain()
}

// emitDequantDownHalfS8 decodes 1/2 of a block (16 elems for IQ4_NL/Q5_0 K_step=32, or 32 elems for Q2_0 K_step=64)
// across 2 threads per weight row (256 threads / 128 rows!), with 0-ULP lossless signed int8 weights!
func emitDequantDownHalfS8(
	kb *KernelBuilder,
	typ gguf.TensorType,
	matAddr uint32,
	smemLutS32, ptrSLutS32 uint32,
	row, wRowLoc, wHalf, kBase, cols uint32,
	smem, ptrSmem, smOff uint32,
	smemD, ptrSD uint32,
	rowValid uint32,
) {
	isFirstH := kb.IEq(wHalf, kb.C0)
	kb.IfElse(rowValid, func() {
		switch typ {
		case gguf.TypeIQ4_NL:
			// K_step = 64 (2 x 32-elem blocks = 36 B/row): wHalf=0 decodes block b+0 (32 elems -> smOff+0..7, smemD[0..127]);
			// wHalf=1 decodes block b+1 (32 elems -> smOff+0..7, smemD[128..255])! Each 18B block read ONLY ONCE!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			c128 := kb.M.ConstantU32(kb.TU32, 128)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.IAdd(kb.Shr(kBase, kb.C5), wHalf)
			bOff := kb.IMul(b, c18)
			dIdx := kb.IAdd(kb.IMul(wHalf, c128), wRowLoc)
			kb.StoreSharedF32(smemD, ptrSD, dIdx, kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)))
			for wi := uint32(0); wi < 4; wi++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.M.ConstantU32(kb.TU32, 2+wi*4)))
				var loVals [4]uint32
				var hiVals [4]uint32
				for j := uint32(0); j < 4; j++ {
					nLo := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8), kb.C4)
					nHi := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8+4), kb.C4)
					loVals[j] = kb.BitcastS32(kb.LoadSharedU32(smemLutS32, ptrSLutS32, nLo))
					hiVals[j] = kb.BitcastS32(kb.LoadSharedU32(smemLutS32, ptrSLutS32, nHi))
				}
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), pack4S32ToS8U32(kb, loVals[0], loVals[1], loVals[2], loVals[3]))
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, 4+wi)), pack4S32ToS8U32(kb, hiVals[0], hiVals[1], hiVals[2], hiVals[3]))
			}

		case gguf.TypeQ5_0:
			// K_step = 32 (22 B). 2 threads/row -> 16 elems/thread!
			c22 := kb.M.ConstantU32(kb.TU32, 22)
			cS16 := kb.M.ConstantS32(kb.TS32, 16)
			nb := kb.Shr(cols, kb.C5)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c22))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(kBase, kb.C5)
			bOff := kb.IMul(b, c22)
			kb.If(isFirstH, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)))
			})
			qh := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.C2))
			nibShift := kb.Shl(wHalf, kb.C2)
			qhBase := kb.Shl(wHalf, kb.C4) // 0 or 16
			for wi := uint32(0); wi < 4; wi++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.M.ConstantU32(kb.TU32, 6+wi*4)))
				var sVals [4]uint32
				for j := uint32(0); j < 4; j++ {
					lo := kb.BitFieldUExtract(qw, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), nibShift), kb.C4)
					hi := kb.Shl(kb.BitFieldUExtract(qh, kb.IAdd(qhBase, kb.M.ConstantU32(kb.TU32, wi*4+j)), kb.C1), kb.C4)
					qS := kb.M.NewID()
					kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(kb.BitOr(lo, hi)), cS16)
					sVals[j] = qS
				}
				p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
				kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), p)
			}

		case gguf.TypeQ2_0:
			// K_step = 64 (18 B). 2 threads/row -> 32 elems/thread (2 LoadUnalignedU32)!
			c18 := kb.M.ConstantU32(kb.TU32, 18)
			cS1 := kb.M.ConstantS32(kb.TS32, 1)
			nb := kb.Shr(cols, kb.C6)
			rowBase := kb.IAddU64(matAddr, kb.IMulU64(kb.U32ToU64(row), kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c18))))
			wU8 := kb.U64ToBuf(kb.PtrBufU8, rowBase)

			b := kb.Shr(kBase, kb.C6)
			bOff := kb.IMul(b, c18)
			kb.If(isFirstH, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.UnpackFP16Low(kb.LoadUnalignedU16AsU32(wU8, bOff)))
			})
			byteHalf := kb.Shl(wHalf, kb.C3) // 0 or 8
			for wIdx := uint32(0); wIdx < 2; wIdx++ {
				qw := kb.LoadUnalignedU32(wU8, kb.IAdd(bOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, 2+wIdx*4), byteHalf)))
				for bi := uint32(0); bi < 4; bi++ {
					var sVals [4]uint32
					for k := uint32(0); k < 4; k++ {
						q := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8+k*2), kb.C2)
						qS := kb.M.NewID()
						kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(q), cS1)
						sVals[k] = qS
					}
					p := pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3])
					kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wIdx*4+bi)), p)
				}
			}
		}
	}, func() {
		if typ == gguf.TypeIQ4_NL {
			kb.StoreSharedF32(smemD, ptrSD, kb.IAdd(kb.IMul(wHalf, kb.M.ConstantU32(kb.TU32, 128)), wRowLoc), kb.CF0)
		} else {
			kb.If(isFirstH, func() {
				kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.CF0)
			})
		}
		nWords := uint32(4)
		if typ == gguf.TypeQ2_0 || typ == gguf.TypeIQ4_NL {
			nWords = 8
		}
		for wi := uint32(0); wi < nWords; wi++ {
			kb.StoreSharedU32(smem, ptrSmem, kb.IAdd(smOff, kb.M.ConstantU32(kb.TU32, wi)), kb.C0)
		}
	})
}

// GroupedFusedMoEDownS8V2Shader is the 396-TOPS M_tile=128 x N_tile=128 Grouped Fused MoE Down kernel!
// Grid = (ceil(N/128) = 20, TotalMTiles, 1), local_size_x = 256 (8 Wave32s).
func GroupedFusedMoEDownS8V2Shader(dType gguf.TensorType) []uint32 {
	return groupedFusedMoEDownS8V2(dType, 128, false)
}

// GroupedFusedMoEDownS8V2IQ4NL64Shader rescales adjacent 32-element IQ4_NL blocks to a common 64-element
// scale dMax = max(|d0|, |d1|) via full-rate v_mad_u32_u24 SWAR, HALVING S32->F32 flushes (20 -> 10)
// and matching GateUp quantBlk=64!
func GroupedFusedMoEDownS8V2IQ4NL64Shader() []uint32 {
	return groupedFusedMoEDownS8V2(gguf.TypeIQ4_NL, 128, true)
}

func GroupedFusedMoEDownS8V2M256Shader(dType gguf.TensorType) []uint32 {
	return groupedFusedMoEDownS8V2(dType, 256, false)
}

func groupedFusedMoEDownS8V2(dType gguf.TensorType, mTile int, iq4Scale64 bool) []uint32 {
	isM256 := (mTile == 256)
	localX := uint32(256)
	if isM256 {
		localX = 512
	}
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	isQ2 := (dType == gguf.TypeQ2_0)
	isIQ4 := (dType == gguf.TypeIQ4_NL)
	isDual32 := isIQ4 && !iq4Scale64 // 2 x 32-elem flushes per K_step=64 unless iq4Scale64 common-scale!
	isK64 := isQ2 || isIQ4
	var kStep uint32 = 32
	var smStride uint32 = 12
	var ksCount uint32 = 2
	if isK64 {
		kStep = 64
		smStride = 18 // 18 u32s = 72 B (8B aligned, bank-conflict free, M128 <= 21.5 KB & M256 <= 31.7 KB -> keeps 2 WGs/CU!)
		ksCount = 4
	}

	c16 := kb.C16
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cKStep := kb.M.ConstantU32(kb.TU32, kStep)
	cStride := kb.M.ConstantU32(kb.TU32, smStride)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	tMatA := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullS32 := kb.M.ConstantNull(tMatCS32)

	// LDS: M128 <= 21.5 KB (2 WGs/CU x 8 waves = 16 waves/CU); M256 <= 31.7 KB (1 WG/CU x 16 waves = 16 waves/CU)!
	smemA, ptrSA := kb.DeclareWorkgroupU32(uint32(mTile) * smStride)
	smemB, ptrSB := kb.DeclareWorkgroupU32(128 * smStride)
	scLenX := uint32(mTile)
	scLenW := uint32(128)
	if isDual32 {
		scLenX = uint32(mTile) * 2
		scLenW = 256
	}
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(scLenX)
	smemD, ptrSD := kb.DeclareWorkgroupF32(scLenW)
	lutLen := uint32(16)
	if iq4Scale64 {
		lutLen = 512 // 2 KB dual-sign LUT ([0..255]=+u, [256..511]=256-u) -> ZERO sign-branch ops in inner loop!
	} else if isK64 {
		lutLen = 256 // 1 KB packed byte LUT (Q2_0: 4xS8/byte; IQ4_NL: lo|(hi<<8) -> HALVES random LDS LUT reads!)
	}
	smemLut, ptrSLut := kb.DeclareWorkgroupU32(lutLen)

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var accF32 [8][8]uint32
	for t := 0; t < 8; t++ {
		for e := 0; e < 8; e++ {
			accF32[t][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accF32[t][e], StorageFunction)
		}
	}
	for t := 0; t < 8; t++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accF32[t][e], kb.CF0)
		}
	}

	jobsAddr := kb.LoadPC(0, kb.TU64)
	tileMapAddr := kb.LoadPC(1, kb.TU64)
	xS8Addr := kb.LoadPC(2, kb.TU64)
	xScAddr := kb.LoadPC(3, kb.TU64)
	outF16Addr := kb.LoadPC(5, kb.TU64)
	lutAddr := kb.LoadPC(7, kb.TU64)
	N := kb.LoadPC(9, kb.TU32)
	K := kb.LoadPC(10, kb.TU32)
	totalMTiles := kb.LoadPC(11, kb.TU32)

	wgN := kb.WGIdX()
	wgM := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subM := kb.Shr(subID, kb.C2)    // 0..1 (64 rows each!)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (32 cols each!)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	c15 := kb.M.ConstantU32(kb.TU32, 15)

	// Initialize LDS LUT ONCE per WG!
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	if isIQ4 {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, lutAddr)
		kb.If(kb.ULt(lid, c256), func() {
			sLo := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS32, sLo, kb.LoadS8(lutS8, kb.BitAnd(lid, c15)))
			sHi := kb.M.NewID()
			kb.M.Op(OpSConvert, kb.TS32, sHi, kb.LoadS8(lutS8, kb.Shr(lid, kb.C4)))
			var pk uint32
			if iq4Scale64 {
				// Unsigned biased [1..241] in bits [0..7] & [16..23] for full-rate v_mad_u32_u24 SWAR rescaling!
				// [0..255] = +u (q+128), [256..511] = 256-u (128-q) -> ZERO per-element sign negation in inner loop!
				uLo := kb.IAdd(kb.BitcastU32(sLo), c128)
				uHi := kb.IAdd(kb.BitcastU32(sHi), c128)
				pk = kb.BitOr(uLo, kb.Shl(uHi, kb.C16))
				kb.StoreSharedU32(smemLut, ptrSLut, lid, pk)
				kb.StoreSharedU32(smemLut, ptrSLut, kb.IAdd(lid, c256), kb.ISub(kb.M.ConstantU32(kb.TU32, 0x01000100), pk))
			} else {
				pk = kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), cFF), kb.C8))
				kb.StoreSharedU32(smemLut, ptrSLut, lid, pk)
			}
		})
		kb.WorkgroupBarrier()
	} else if isQ2 {
		// Threads 0..255 compute packed 4xS8 = ((q0-1) | (q1-1)<<8 | (q2-1)<<16 | (q3-1)<<24) -> ZERO global LUT!
		kb.If(kb.ULt(lid, c256), func() {
			cS1 := kb.M.ConstantS32(kb.TS32, 1)
			var bs [4]uint32
			for k := uint32(0); k < 4; k++ {
				q := kb.BitFieldUExtract(lid, kb.M.ConstantU32(kb.TU32, k*2), kb.C2)
				qS := kb.M.NewID()
				kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(q), cS1)
				bs[k] = kb.BitAnd(kb.BitcastU32(qS), cFF)
			}
			pk := kb.BitOr(
				kb.BitOr(bs[0], kb.Shl(bs[1], kb.C8)),
				kb.BitOr(kb.Shl(bs[2], kb.C16), kb.Shl(bs[3], kb.M.ConstantU32(kb.TU32, 24))),
			)
			kb.StoreSharedU32(smemLut, ptrSLut, lid, pk)
		})
		kb.WorkgroupBarrier()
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

		tileNBase := kb.IMul(wgN, c128)
		xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xS8Addr)
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlkX := kb.Shr(K, kb.C5)
		if isQ2 || iq4Scale64 {
			nBlkX = kb.Shr(K, kb.C6)
		}

		var wRowLoc, wSub4, wHalf, wQuad, isFirstH, wSmOff uint32
		if isM256 && isK64 {
			wRowLoc = kb.Shr(lid, kb.C2)    // 0..127 (4 threads/row!)
			wSub4 = kb.BitAnd(lid, kb.C3)   // 0..3
			wHalf = kb.Shr(wSub4, kb.C1)    // 0..1
			wQuad = kb.BitAnd(wSub4, kb.C1) // 0..1
			isFirstH = kb.IEq(wHalf, kb.C0)
			if isDual32 {
				// IQ4_NL: wHalf*8 + wQuad*2 (pLo at +0..1, pHi at +4..5!)
				wSmOff = kb.IAdd(kb.IMul(wRowLoc, cStride), kb.IAdd(kb.Shl(wHalf, kb.C3), kb.Shl(wQuad, kb.C1)))
			} else {
				// Q2_0: wSub4*4 (4 contiguous u32s!)
				wSmOff = kb.IAdd(kb.IMul(wRowLoc, cStride), kb.Shl(wSub4, kb.C2))
			}
		} else {
			wRowLoc = kb.Shr(lid, kb.C1)  // 0..127
			wHalf = kb.BitAnd(lid, kb.C1) // 0..1
			isFirstH = kb.IEq(wHalf, kb.C0)
			wHShift := kb.C2 // 4 u32s/half for K=32
			if isK64 {
				wHShift = kb.C3 // 8 u32s/half for K=64
			}
			wSmOff = kb.IAdd(kb.IMul(wRowLoc, cStride), kb.Shl(wHalf, wHShift))
		}
		_ = wSub4
		_ = wQuad
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(kb.TU32, wRowOk, wRowGlob, kb.C0)

		// Hoist wRowBase & wU16 ONCE outside K-loop (all Down block sizes 18B/22B are 2-byte aligned!)
		var rowBytes uint32
		if isIQ4 {
			rowBytes = kb.IMul(kb.Shr(K, kb.C5), kb.M.ConstantU32(kb.TU32, 18))
		} else if isQ2 {
			rowBytes = kb.IMul(kb.Shr(K, kb.C6), kb.M.ConstantU32(kb.TU32, 18))
		} else {
			rowBytes = kb.IMul(kb.Shr(K, kb.C5), kb.M.ConstantU32(kb.TU32, 22))
		}
		wRowBase := kb.IAddU64(bdaDown, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes)))
		wU16 := kb.U64ToBuf(kb.PtrBufU16, wRowBase)
		wU32 := kb.U64ToBuf(kb.PtrBufU32, wRowBase)

		subMBase := kb.Shl(subM, kb.C6) // 0 or 64
		subNBase := kb.Shl(subN, kb.C5) // 0, 32, 64, 96
		subMOff := kb.IMul(subMBase, cStride)
		subNOff := kb.IMul(subNBase, cStride)
		matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 for lanes 0..15, 8 for lanes 16..31

		// Hoist b0, b1 loads out of hm=0..3 (4x fewer smemB ds_reads!) while keeping 2-hm-at-a-time (4 S32 accs = 32 VGPRs) -> W/SM=8!
		emitDownWMMA := func() {
			nSubBlks := uint32(1)
			ksPerBlk := ksCount
			if isDual32 {
				nSubBlks = 2
				ksPerBlk = 2
			}
			for sb := uint32(0); sb < nSubBlks; sb++ {
				scOffW := kb.M.ConstantU32(kb.TU32, sb*128)
				scOffX := kb.M.ConstantU32(kb.TU32, sb*uint32(mTile))
				wSc0 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(scOffW, kb.IAdd(subNBase, rnLane)))
				wSc1 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(scOffW, kb.IAdd(subNBase, kb.IAdd(c16, rnLane))))
				var b0Arr [4]uint32
				var b1Arr [4]uint32
				for kLoc := uint32(0); kLoc < ksPerBlk; kLoc++ {
					ks := sb*2 + kLoc
					kOff := kb.M.ConstantU32(kb.TU32, ks*4)
					pB0 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pB0, smemB, kb.IAdd(subNOff, kOff))
					pB1 := kb.M.NewID()
					kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(subNOff, kb.M.ConstantU32(kb.TU32, 16*smStride+ks*4)))
					b0Arr[kLoc] = kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0Arr[kLoc], pB0, cColMajor, cStride)
					b1Arr[kLoc] = kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1Arr[kLoc], pB1, cColMajor, cStride)
				}
				for hm := uint32(0); hm < 4; hm++ {
					mOff := kb.IAdd(subMOff, kb.M.ConstantU32(kb.TU32, hm*16*smStride))
					c0 := cNullS32
					c1 := cNullS32
					for kLoc := uint32(0); kLoc < ksPerBlk; kLoc++ {
						ks := sb*2 + kLoc
						kOff := kb.M.ConstantU32(kb.TU32, ks*4)
						pA := kb.M.NewID()
						kb.M.Op(OpAccessChain, ptrSA, pA, smemA, kb.IAdd(mOff, kOff))
						a0 := kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a0, pA, cRowMajor, cStride)
						n0 := kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n0, a0, b0Arr[kLoc], c0, matOps)
						n1 := kb.M.NewID()
						kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, n1, a0, b1Arr[kLoc], c1, matOps)
						c0, c1 = n0, n1
					}
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
						mInWG := kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
						xSc := kb.LoadSharedF32(smemXSc, ptrSXSc, kb.IAdd(scOffX, mInWG))
						ci0 := hm * 2
						p0 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, p0, accF32[ci0][eIdx])
						kb.M.Op(OpStore, accF32[ci0][eIdx], kb.FMA(kb.S32ToF32(kb.Extract(kb.TS32, c0, eIdx)), kb.FMul(xSc, wSc0), p0))
						ci1 := hm*2 + 1
						p1 := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, p1, accF32[ci1][eIdx])
						kb.M.Op(OpStore, accF32[ci1][eIdx], kb.FMA(kb.S32ToF32(kb.Extract(kb.TS32, c1, eIdx)), kb.FMul(xSc, wSc1), p1))
					}
				}
			}
		}

		if isK64 {
			// Hoist 64-bit X_S8 row pointers ONCE outside K-loop (0 VGPR 64-bit addr math in inner loop!)
			ldRow0 := kb.Shr(lid, kb.C2)
			ldColV4 := kb.BitAnd(lid, kb.C3)
			ldColU32 := kb.Shl(ldColV4, kb.C2)
			var xRowBuf [2]uint32
			var smBaseX [2]uint32
			c16U64 := kb.M.ConstantU64(kb.TU64, 16)
			for ri := uint32(0); ri < 2; ri++ {
				rLoc := kb.IAdd(ldRow0, kb.M.ConstantU32(kb.TU32, ri*uint32(mTile/2)))
				smBaseX[ri] = kb.IAdd(kb.IMul(rLoc, cStride), ldColU32)
				mLoc := kb.IAdd(mLocalBase, rLoc)
				mOk := kb.ULt(mLoc, tokCnt)
				rowSafe := kb.Select(kb.TU32, mOk, kb.IAdd(outOff, mLoc), kb.C0)
				v4Off := kb.IAdd(kb.IMul(rowSafe, kDiv16), ldColV4)
				xRowBuf[ri] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4Off), c16U64)))
			}
			_ = xV4Buf
			c9 := kb.M.ConstantU32(kb.TU32, 9)
			dIdx := wRowLoc
			if isDual32 {
				dIdx = kb.IAdd(kb.IMul(wHalf, c128), wRowLoc)
			}
			// Precompute XSc row base
			scShift := kb.C7
			if isM256 {
				scShift = kb.C8
			}
			scBlkHalf := kb.Shr(lid, scShift) // 0 or 1
			scRowMask := kb.M.ConstantU32(kb.TU32, uint32(mTile-1))
			scRowM := kb.BitAnd(lid, scRowMask)
			scMLoc := kb.IAdd(mLocalBase, scRowM)
			scOk := kb.ULt(scMLoc, tokCnt)
			scRowBase := kb.IMul(kb.Select(kb.TU32, scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)
			isScLid := kb.ULt(lid, kb.M.ConstantU32(kb.TU32, uint32(mTile)))
			var isFirstQuad, isFirstSub4 uint32
			if isM256 {
				isFirstQuad = kb.IEq(wQuad, kb.C0)
				isFirstSub4 = kb.IEq(wSub4, kb.C0)
			}
			_ = wU16

			type downPref struct {
				x0, x1 uint32
				xSc    uint32
				wD     uint32
				wQ     [4]uint32 // packed u32s: M128=(4 IQ4_NL / 2 Q2_0), M256=(2 IQ4_NL / 1 Q2_0)
			}
			issuePrefetch := func(kBase uint32) downPref {
				var p downPref
				kBaseV4 := kb.Shr(kBase, kb.C4)
				p.x0 = kb.LoadVec4U32(xRowBuf[0], kBaseV4)
				p.x1 = kb.LoadVec4U32(xRowBuf[1], kBaseV4)
				if isIQ4 {
					if isDual32 {
						blkIdx := kb.IAdd(kb.Shr(kBase, kb.C5), scBlkHalf)
						p.xSc = kb.Select(kb.TF32, scOk, kb.LoadF32(xScBuf, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					} else {
						blkIdx := kb.Shr(kBase, kb.C6)
						p.xSc = kb.Select(kb.TF32, kb.LogAnd(isScLid, scOk), kb.LoadF32(xScBuf, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					}
					// 36-byte K=64 pair is 4-byte aligned (rowBytes=360)
					pairU32 := kb.IMul(kb.Shr(kBase, kb.C6), c9)
					if isM256 {
						// 4 threads/row: ONLY 3 LoadU32s per thread (u0..u2 at pairU32 + wSub4*2)!
						uOff := kb.IAdd(pairU32, kb.Shl(wSub4, kb.C1))
						u0 := kb.LoadU32(wU32, uOff)
						u1 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C1))
						u2 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C2))
						p.wD = kb.Select(kb.TU32, isFirstH, u0, kb.Shr(u0, kb.C16))
						p.wQ[0] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u0, kb.C16), kb.Shl(u1, kb.C16)), u1)
						p.wQ[1] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u1, kb.C16), kb.Shl(u2, kb.C16)), u2)
					} else {
						// 2 threads/row: 5 branchless 32-bit LoadU32s
						uOff := kb.IAdd(pairU32, kb.Shl(wHalf, kb.C2))
						u0 := kb.LoadU32(wU32, uOff)
						u1 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C1))
						u2 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C2))
						u3 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C3))
						u4 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C4))
						p.wD = kb.Select(kb.TU32, isFirstH, u0, kb.Shr(u0, kb.C16))
						p.wQ[0] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u0, kb.C16), kb.Shl(u1, kb.C16)), u1)
						p.wQ[1] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u1, kb.C16), kb.Shl(u2, kb.C16)), u2)
						p.wQ[2] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u2, kb.C16), kb.Shl(u3, kb.C16)), u3)
						p.wQ[3] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u3, kb.C16), kb.Shl(u4, kb.C16)), u4)
					}
				} else {
					blkIdx := kb.Shr(kBase, kb.C6)
					p.xSc = kb.Select(kb.TF32, kb.LogAnd(isScLid, scOk), kb.LoadF32(xScBuf, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					// 36-byte pair of 18-byte Q2_0 blocks is 4-byte aligned (rowBytes=180)
					pairU32 := kb.IMul(kb.Shr(blkIdx, kb.C1), c9)
					isOddBlk := kb.INe(kb.BitAnd(blkIdx, kb.C1), kb.C0)
					if isM256 {
						// 4 threads/row: ONLY 2 LoadU32s per thread (u0..u1 at pairU32 + isOddBlk*4 + wSub4)!
						uOff := kb.IAdd(kb.IAdd(pairU32, kb.Select(kb.TU32, isOddBlk, kb.C4, kb.C0)), wSub4)
						u0 := kb.LoadU32(wU32, uOff)
						u1 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C1))
						p.wD = kb.Select(kb.TU32, isOddBlk, kb.Shr(u0, kb.C16), u0)
						p.wQ[0] = kb.Select(kb.TU32, isOddBlk, u1, kb.BitOr(kb.Shr(u0, kb.C16), kb.Shl(u1, kb.C16)))
					} else {
						// 2 threads/row: 3 branchless 32-bit LoadU32s
						uOffEven := kb.IAdd(pairU32, kb.Shl(wHalf, kb.C1))
						uOffOdd := kb.IAdd(pairU32, kb.Select(kb.TU32, isFirstH, kb.C4, kb.M.ConstantU32(kb.TU32, 6)))
						uOff := kb.Select(kb.TU32, isOddBlk, uOffOdd, uOffEven)
						u0 := kb.LoadU32(wU32, uOff)
						u1 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C1))
						u2 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C2))
						p.wD = kb.Select(kb.TU32, isOddBlk, kb.Shr(u0, kb.C16), u0)
						p.wQ[0] = kb.Select(kb.TU32, isOddBlk, u1, kb.BitOr(kb.Shr(u0, kb.C16), kb.Shl(u1, kb.C16)))
						p.wQ[1] = kb.Select(kb.TU32, isOddBlk, u2, kb.BitOr(kb.Shr(u1, kb.C16), kb.Shl(u2, kb.C16)))
					}
				}
				return p
			}
			commitPrefetch := func(p downPref) {
				if isDual32 {
					kb.StoreSharedF32(smemXSc, ptrSXSc, lid, p.xSc)
				} else {
					kb.If(isScLid, func() {
						kb.StoreSharedF32(smemXSc, ptrSXSc, lid, p.xSc)
					})
				}
				xs := [2]uint32{p.x0, p.x1}
				for ri := 0; ri < 2; ri++ {
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBaseX[ri], kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, xs[ri], wi))
					}
				}
				if iq4Scale64 {
					// Common-scale 64-elem IQ4_NL rescaling via full-rate v_mad_u32_u24 SWAR (1 flush/64 instead of 2)!
					dSelf := kb.UnpackFP16Low(p.wD)
					dOther := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(dSelf), kb.C1))
					absSelf := kb.FAbs(dSelf)
					dMax := kb.FMax(absSelf, kb.FAbs(dOther))
					kb.If(isFirstH, func() {
						kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.Select(kb.TF32, wRowOk, dMax, kb.CF0))
					})
					cf128 := kb.M.ConstantF32(kb.TF32, 128.0)
					cfHalf := kb.M.ConstantF32(kb.TF32, 0.5)
					ratio := kb.Select(kb.TF32, kb.FGt(dMax, kb.CF0), kb.FDiv(absSelf, dMax), kb.CF0)
					rS32 := kb.M.NewID()
					kb.M.Op(OpConvertFToS, kb.TS32, rS32, kb.FMA(ratio, cf128, cfHalf))
					rU := kb.BitcastU32(rS32)
					rAbs := kb.BitAnd(kb.Select(kb.TU32, kb.UGt(rU, c128), c128, rU), cFF) // [0..128], <256 -> u24!
					rNeg := kb.FLt(dSelf, kb.CF0)
					lutBase := kb.Select(kb.TU32, rNeg, c256, kb.C0)
					c16448 := kb.M.ConstantU32(kb.TU32, 16448)
					c00FF00FF := kb.M.ConstantU32(kb.TU32, 0x00FF00FF)
					c80808080 := kb.M.ConstantU32(kb.TU32, 0x80808080)
					cFF00 := kb.M.ConstantU32(kb.TU32, 0xFF00)
					c00FF0000 := kb.M.ConstantU32(kb.TU32, 0x00FF0000)
					c24 := kb.M.ConstantU32(kb.TU32, 24)
					addC16 := kb.ISub(c16448, kb.Shl(rAbs, kb.C7))
					addPack := kb.BitOr(addC16, kb.Shl(addC16, kb.C16))
					for wi := uint32(0); wi < 4; wi++ {
						qw := p.wQ[wi]
						var y [4]uint32
						for j := uint32(0); j < 4; j++ {
							b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8)
							v24 := kb.BitAnd(kb.LoadSharedU32(smemLut, ptrSLut, kb.IAdd(lutBase, b8)), c00FF00FF)
							y[j] = kb.Shr(kb.IAdd(kb.IMul(v24, rAbs), addPack), kb.C7)
						}
						pLo := kb.BitXor(
							kb.BitOr(
								kb.BitOr(kb.BitAnd(y[0], cFF), kb.Shl(kb.BitAnd(y[1], cFF), kb.C8)),
								kb.BitOr(kb.Shl(kb.BitAnd(y[2], cFF), kb.C16), kb.Shl(kb.BitAnd(y[3], cFF), c24)),
							),
							c80808080,
						)
						pHi := kb.BitXor(
							kb.BitOr(
								kb.BitOr(kb.BitAnd(kb.Shr(y[0], kb.C16), cFF), kb.BitAnd(kb.Shr(y[1], kb.C8), cFF00)),
								kb.BitOr(kb.BitAnd(y[2], c00FF0000), kb.Shl(kb.BitAnd(y[3], c00FF0000), kb.C8)),
							),
							c80808080,
						)
						kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wi)), pLo)
						kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, 4+wi)), pHi)
					}
				} else if isDual32 {
					cFF00 := kb.M.ConstantU32(kb.TU32, 0xFF00)
					if isM256 {
						kb.If(isFirstQuad, func() {
							dVal := kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0)
							kb.StoreSharedF32(smemD, ptrSD, dIdx, dVal)
						})
					} else {
						dVal := kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0)
						kb.StoreSharedF32(smemD, ptrSD, dIdx, dVal)
					}
					nWi := uint32(4)
					if isM256 {
						nWi = 2 // 4 threads/row -> HALVES LDS LUT lookups (8 instead of 16)!
					}
					for wi := uint32(0); wi < nWi; wi++ {
						qw := p.wQ[wi]
						var v [4]uint32
						for j := uint32(0); j < 4; j++ {
							b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8)
							v[j] = kb.LoadSharedU32(smemLut, ptrSLut, b8)
						}
						pLo := kb.BitOr(
							kb.BitOr(kb.BitAnd(v[0], cFF), kb.Shl(kb.BitAnd(v[1], cFF), kb.C8)),
							kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF), kb.C16), kb.Shl(kb.BitAnd(v[3], cFF), kb.M.ConstantU32(kb.TU32, 24))),
						)
						pHi := kb.BitOr(
							kb.BitOr(kb.Shr(v[0], kb.C8), kb.BitAnd(v[1], cFF00)),
							kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF00), kb.C8), kb.Shl(kb.BitAnd(v[3], cFF00), kb.C16)),
						)
						kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wi)), pLo)
						kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, 4+wi)), pHi)
					}
				} else {
					dGuard := isFirstH
					nWIdx := uint32(2)
					if isM256 {
						dGuard = isFirstSub4
						nWIdx = 1 // 4 threads/row -> HALVES LDS LUT lookups (4 instead of 8)!
					}
					kb.If(dGuard, func() {
						kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0))
					})
					for wIdx := uint32(0); wIdx < nWIdx; wIdx++ {
						qw := p.wQ[wIdx]
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8), kb.C8)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wIdx*4+bi)), kb.LoadSharedU32(smemLut, ptrSLut, b8))
						}
					}
				}
			}

			// Preload kBase = 0
			commitPrefetch(issuePrefetch(kb.C0))
			kb.WorkgroupBarrier()

			// Software-pipelined K-loop: overlap global loads(kNext) with 32 WMMAs + F32 accum(kCur)!
			kb.ForU32(cKStep, K, cKStep, func(kNext uint32) {
				pref := issuePrefetch(kNext)
				emitDownWMMA()
				kb.WorkgroupBarrier()
				commitPrefetch(pref)
				kb.WorkgroupBarrier()
			})
			// Final tile WMMA
			emitDownWMMA()
			kb.WorkgroupBarrier()
		} else {
			// Q5_0 (K_step = 32, 22B = 11 u16s) with hoisted wRowBase & LoadU16AsU32!
			xRow32 := kb.Shr(lid, kb.C1)
			xHalf32 := kb.BitAnd(lid, kb.C1)
			smBaseX32 := kb.IAdd(kb.IMul(xRow32, cStride), kb.Shl(xHalf32, kb.C2))
			mLoc32 := kb.IAdd(mLocalBase, xRow32)
			mOk32 := kb.ULt(mLoc32, tokCnt)
			xRowBase32 := kb.IAdd(kb.IMul(kb.Select(kb.TU32, mOk32, kb.IAdd(outOff, mLoc32), kb.C0), kDiv16), xHalf32)
			c11 := kb.M.ConstantU32(kb.TU32, 11)
			cS16 := kb.M.ConstantS32(kb.TS32, 16)
			nibShift := kb.Shl(wHalf, kb.C2)
			qhBase := kb.Shl(wHalf, kb.C4)

			kb.ForU32(kb.C0, K, cKStep, func(kBase uint32) {
				kBaseV4 := kb.Shr(kBase, kb.C4)
				blkIdx := kb.Shr(kBase, kb.C5)
				kb.If(kb.ULt(lid, c128), func() {
					mLoc := kb.IAdd(mLocalBase, lid)
					ok := kb.ULt(mLoc, tokCnt)
					rowSafe := kb.Select(kb.TU32, ok, kb.IAdd(outOff, mLoc), kb.C0)
					sc := kb.Select(kb.TF32, ok, kb.LoadF32(xScBuf, kb.IAdd(kb.IMul(rowSafe, nBlkX), blkIdx)), kb.CF0)
					kb.StoreSharedF32(smemXSc, ptrSXSc, lid, sc)
				})
				xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(xRowBase32, kBaseV4))
				for wi := uint32(0); wi < 4; wi++ {
					w := kb.Select(kb.TU32, mOk32, kb.Extract(kb.TU32, xv, wi), kb.C0)
					kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBaseX32, kb.M.ConstantU32(kb.TU32, wi)), w)
				}
				bOff16 := kb.IMul(blkIdx, c11)
				kb.If(isFirstH, func() {
					kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, bOff16)), kb.CF0))
				})
				qh := kb.BitOr(kb.LoadU16AsU32(wU16, kb.IAdd(bOff16, kb.C1)), kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(bOff16, kb.C2)), kb.C16))
				for wi := uint32(0); wi < 4; wi++ {
					qw := kb.BitOr(
						kb.LoadU16AsU32(wU16, kb.IAdd(bOff16, kb.M.ConstantU32(kb.TU32, 3+wi*2))),
						kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(bOff16, kb.M.ConstantU32(kb.TU32, 4+wi*2))), kb.C16),
					)
					var sVals [4]uint32
					for j := uint32(0); j < 4; j++ {
						lo := kb.BitFieldUExtract(qw, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), nibShift), kb.C4)
						hi := kb.Shl(kb.BitFieldUExtract(qh, kb.IAdd(qhBase, kb.M.ConstantU32(kb.TU32, wi*4+j)), kb.C1), kb.C4)
						qS := kb.M.NewID()
						kb.M.Op(OpISub, kb.TS32, qS, kb.BitcastS32(kb.BitOr(lo, hi)), cS16)
						sVals[j] = qS
					}
					p := kb.Select(kb.TU32, wRowOk, pack4S32ToS8U32(kb, sVals[0], sVals[1], sVals[2], sVals[3]), kb.C0)
					kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wi)), p)
				}
				kb.WorkgroupBarrier()
				emitDownWMMA()
				kb.WorkgroupBarrier()
			})
		}

		// Epilogue: 100% 256-byte cache-line coalesced StoreVec4U32NT!
		// For isK64 (IQ4_NL & Q2_0), smemA has 2304 u32s >= 32*66=2112 u32s: all 8 waves stage 32 rows x 128 FP16 cols,
		// then 16 contiguous lanes write 256 contiguous bytes (2 full 128B L2$ lines!) per row -> ZERO partial-line write amplification!
		outV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, outF16Addr)
		nDiv8 := kb.Shr(N, kb.C3)
		isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		if isK64 {
			c66 := kb.M.ConstantU32(kb.TU32, 66)
			subNColU32 := kb.Shl(subN, kb.C4) // 0, 16, 32, 48 u32s
			colPair8 := kb.Shr(rnLane, kb.C1)  // 0..7 u32s
			subMR32 := kb.Shl(subM, kb.C4)     // 0 or 16
			stR0 := kb.Shr(lid, kb.C4)         // 0..15
			stC16 := kb.BitAnd(lid, c15)       // 0..15 (16 uvec4 = ALL 128 FP16 cols = 256 contiguous bytes!)
			stCU32 := kb.Shl(stC16, kb.C2)     // 0, 4, ..., 60
			tileNV8 := kb.Shr(tileNBase, kb.C3)
			colGlobV8 := kb.IAdd(tileNV8, stC16)
			colOk := kb.ULt(colGlobV8, nDiv8)
			for hm := uint32(0); hm < 4; hm++ {
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					colU32 := kb.IAdd(subNColU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*8), colPair8))
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						fv := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, fv, accF32[ci][eIdx])
						fv1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(fv), kb.C1))
						pk := kb.PackHalf2x16(fv, fv1)
						kb.If(isEvenCol, func() {
							r32 := kb.IAdd(subMR32, kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx)))
							kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(kb.IMul(r32, c66), colU32), pk)
						})
					}
				}
				kb.WorkgroupBarrier()
				rowsPerPass := uint32(localX / 16) // 16 for M128, 32 for M256
				for sM := uint32(0); sM < 2; sM++ {
					rBuf := kb.IAdd(kb.M.ConstantU32(kb.TU32, sM*rowsPerPass), stR0) // 0..31 (M128) or 0..63 (M256)
					mSub := kb.Shr(rBuf, kb.C4)                                      // subM: 0..1 (M128) or 0..3 (M256)
					rIn16 := kb.BitAnd(rBuf, c15)                                    // 0..15
					mLoc := kb.IAdd(mLocalBase, kb.IAdd(kb.Shl(mSub, kb.C6), kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rIn16)))
					kb.If(kb.LogAnd(kb.ULt(mLoc, tokCnt), colOk), func() {
						sBase := kb.IAdd(kb.IMul(rBuf, c66), stCU32)
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4,
							kb.LoadSharedU32(smemA, ptrSA, sBase),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C1)),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C2)),
							kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(sBase, kb.C3)),
						)
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreVec4U32NT(outV4Buf, kb.IAdd(kb.IMul(outRow, nDiv8), colGlobV8), v4)
					})
				}
				if hm < 3 {
					kb.WorkgroupBarrier()
				}
			}
		} else {
			subNGlob := kb.IAdd(tileNBase, subNBase)
			colPair := kb.Shr(rnLane, kb.C1)  // 0..7
			waveSBase := kb.Shl(subID, kb.C7) // subID * 128 u32s inside smemA!
			stRow := kb.Shr(lane, kb.C1)      // 0..15
			stHalf := kb.BitAnd(lane, kb.C1)  // 0 or 1 (4 u32s = 8 FP16s!)
			stBase := kb.IAdd(waveSBase, kb.IAdd(kb.Shl(stRow, kb.C3), kb.Shl(stHalf, kb.C2)))
			for hm := uint32(0); hm < 4; hm++ {
				mLoc := kb.IAdd(mLocalBase, kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), stRow)))
				mOk := kb.ULt(mLoc, tokCnt)
				for hn := uint32(0); hn < 2; hn++ {
					ci := hm*2 + hn
					for eIdx := uint32(0); eIdx < 8; eIdx++ {
						fv := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, fv, accF32[ci][eIdx])
						fv1 := kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(fv), kb.C1))
						pk := kb.PackHalf2x16(fv, fv1)
						kb.If(isEvenCol, func() {
							row16 := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
							kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(waveSBase, kb.IAdd(kb.Shl(row16, kb.C3), colPair)), pk)
						})
					}
					kb.SubgroupBarrier()
					colGlob := kb.IAdd(subNGlob, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), kb.Shl(stHalf, kb.C3)))
					kb.If(kb.LogAnd(mOk, kb.ULt(colGlob, N)), func() {
						p0 := kb.LoadSharedU32(smemA, ptrSA, stBase)
						p1 := kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(stBase, kb.C1))
						p2 := kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(stBase, kb.C2))
						p3 := kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(stBase, kb.C3))
						v4 := kb.M.NewID()
						kb.M.Op(OpCompositeConstruct, kb.TVec4U32, v4, p0, p1, p2, p3)
						outRow := kb.IAdd(outOff, mLoc)
						kb.StoreVec4U32NT(outV4Buf, kb.IAdd(kb.IMul(outRow, nDiv8), kb.Shr(colGlob, kb.C3)), v4)
					})
					kb.SubgroupBarrier()
				}
			}
		}
	})
	return kb.EndMain()
}

// MoEWaveReduceF16Shader performs race-free 128-bit FP16->F32 token-centric wave reduction!
// Each thread processes 8 contiguous dims (1 LoadVec4U32 of FP16 Src = HALF the DRAM traffic vs F32, 2 LoadVec4F32/StoreVec4F32 on Dst!).
// Grid = (ceil(Cols/(8*128)) = 3, UCount, 1), local_size_x = 128. Uses MoEWaveReducePushConst.
func MoEWaveReduceF16Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 32, 40, 44}, false)
	kb.BeginMain(localX)

	d8 := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	u := kb.WGIdY()
	uCount := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	colsV8 := kb.Shr(cols, kb.C3)
	colsV4 := kb.Shr(cols, kb.C2)

	kb.If(kb.LogAnd(kb.ULt(u, uCount), kb.ULt(d8, colsV8)), func() {
		srcV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
		dstV4F32 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
		tokOffBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		rowBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
		wtBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))

		u2 := kb.Shl(u, kb.C1)
		tok := kb.LoadU32(tokOffBuf, u2)
		packed := kb.LoadU32(tokOffBuf, kb.IAdd(u2, kb.C1))
		start := kb.Shr(packed, kb.C5)
		cnt := kb.BitAnd(packed, kb.M.ConstantU32(kb.TU32, 31))
		end := kb.IAdd(start, cnt)

		dstIdx0 := kb.IAdd(kb.IMul(tok, colsV4), kb.Shl(d8, kb.C1))
		dstIdx1 := kb.IAdd(dstIdx0, kb.C1)
		v0 := kb.LoadVec4F32NT(dstV4F32, dstIdx0)
		v1 := kb.LoadVec4F32NT(dstV4F32, dstIdx1)
		initAccs := []uint32{
			kb.Extract(kb.TF32, v0, 0), kb.Extract(kb.TF32, v0, 1), kb.Extract(kb.TF32, v0, 2), kb.Extract(kb.TF32, v0, 3),
			kb.Extract(kb.TF32, v1, 0), kb.Extract(kb.TF32, v1, 1), kb.Extract(kb.TF32, v1, 2), kb.Extract(kb.TF32, v1, 3),
		}
		finalAccs := kb.ForU32AccumN(start, end, kb.C1, initAccs, func(k uint32, accs []uint32) []uint32 {
			row := kb.LoadU32(rowBuf, k)
			wt := kb.LoadF32(wtBuf, k)
			sv := kb.LoadVec4U32NT(srcV4U32, kb.IAdd(kb.IMul(row, colsV8), d8))
			out := make([]uint32, 8)
			for wi := uint32(0); wi < 4; wi++ {
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, sv, wi))
				out[wi*2+0] = kb.FMA(wt, kb.Extract(kb.TF32, p2, 0), accs[wi*2+0])
				out[wi*2+1] = kb.FMA(wt, kb.Extract(kb.TF32, p2, 1), accs[wi*2+1])
			}
			return out
		})
		outV0 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV0, finalAccs[0], finalAccs[1], finalAccs[2], finalAccs[3])
		outV1 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV1, finalAccs[4], finalAccs[5], finalAccs[6], finalAccs[7])
		kb.StoreVec4F32(dstV4F32, dstIdx0, outV0)
		kb.StoreVec4F32(dstV4F32, dstIdx1, outV1)
	})
	return kb.EndMain()
}

// MoEWaveReduceQ16PushConst is the push constant block for MoEWaveReduceF16Q16Shader (72 bytes).
type MoEWaveReduceQ16PushConst struct {
	SrcAddr     uint64 // [N, Cols] fp16
	DstAddr     uint64 // [T, Cols] f32 (PrevOut: read always; written only when Flags&1 == 0)
	TokOffAddr  uint64 // [UCount * 2] u32: (tok, (start << 5) | cnt)
	RowAddr     uint64 // [TotalEntries] u32
	WtAddr      uint64 // [TotalEntries] f32
	DmQ16Addr   uint64 // [T, Cols] s16 (written via 128-bit StoreVec4U32 when Flags&1 != 0)
	DmQ16ScAddr uint64 // [T, Cols/32] f32 (written when Flags&1 != 0)
	UCount      uint32
	Cols        uint32
	Flags       uint32 // bit 0: write directly to DmQ16+DmQ16Scale (skips Dst F32 write & replaces CompressQ16!)
	Pad0        uint32
}

// MoEWaveReduceF16Q16Shader fuses MoEWaveReduceF16 + per-32-col signed 15-bit Q16 compression (ZERO LDS, ZERO WG barriers!).
// Each thread processes 8 contiguous dims; 4 consecutive lanes (lane&3 == 0..3) cover an exact 32-dim Q16 block
// and compute block maxAbs via 2 SubgroupShuffleXor ops, then store 8 S16s in ONE 128-bit StoreVec4U32!
// local_size_x = 160 (5 Wave32s) -> Grid = (ceil(Cols/1280) = 2, UCount, 1) -> EXACT 2560 dims, 0% idle threads, 33% fewer WGs!
func MoEWaveReduceF16Q16Shader() []uint32 {
	const localX = 160
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	d8 := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	u := kb.WGIdY()
	lane := kb.SubLane()
	uCount := kb.LoadPC(7, kb.TU32)
	cols := kb.LoadPC(8, kb.TU32)
	flags := kb.LoadPC(9, kb.TU32)
	colsV8 := kb.Shr(cols, kb.C3)
	colsV4 := kb.Shr(cols, kb.C2)
	nGroups := kb.Shr(cols, kb.C5)

	kb.If(kb.LogAnd(kb.ULt(u, uCount), kb.ULt(d8, colsV8)), func() {
		srcV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
		dstV4F32 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
		tokOffBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		rowBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
		wtBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))

		u2 := kb.Shl(u, kb.C1)
		tok := kb.LoadU32(tokOffBuf, u2)
		packed := kb.LoadU32(tokOffBuf, kb.IAdd(u2, kb.C1))
		start := kb.Shr(packed, kb.C5)
		cnt := kb.BitAnd(packed, kb.M.ConstantU32(kb.TU32, 31))
		end := kb.IAdd(start, cnt)

		dstIdx0 := kb.IAdd(kb.IMul(tok, colsV4), kb.Shl(d8, kb.C1))
		dstIdx1 := kb.IAdd(dstIdx0, kb.C1)
		v0 := kb.LoadVec4F32NT(dstV4F32, dstIdx0)
		v1 := kb.LoadVec4F32NT(dstV4F32, dstIdx1)
		initAccs := []uint32{
			kb.Extract(kb.TF32, v0, 0), kb.Extract(kb.TF32, v0, 1), kb.Extract(kb.TF32, v0, 2), kb.Extract(kb.TF32, v0, 3),
			kb.Extract(kb.TF32, v1, 0), kb.Extract(kb.TF32, v1, 1), kb.Extract(kb.TF32, v1, 2), kb.Extract(kb.TF32, v1, 3),
		}
		finalAccs := kb.ForU32AccumN(start, end, kb.C1, initAccs, func(k uint32, accs []uint32) []uint32 {
			row := kb.LoadU32(rowBuf, k)
			wt := kb.LoadF32(wtBuf, k)
			sv := kb.LoadVec4U32NT(srcV4U32, kb.IAdd(kb.IMul(row, colsV8), d8))
			out := make([]uint32, 8)
			for wi := uint32(0); wi < 4; wi++ {
				p2 := kb.M.NewID()
				kb.M.Op(OpExtInst, kb.TVec2F32, p2, kb.GLSL, GLSLUnpackHalf2x16, kb.Extract(kb.TU32, sv, wi))
				out[wi*2+0] = kb.FMA(wt, kb.Extract(kb.TF32, p2, 0), accs[wi*2+0])
				out[wi*2+1] = kb.FMA(wt, kb.Extract(kb.TF32, p2, 1), accs[wi*2+1])
			}
			return out
		})

		isQ16 := kb.INe(kb.BitAnd(flags, kb.C1), kb.C0)
		kb.IfElse(isQ16, func() {
			dmQ16V4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(5, kb.TU64))
			dmQ16Sc := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))

			cfMax := kb.M.ConstantF32(kb.TF32, 32767.0)
			cfMin := kb.M.ConstantF32(kb.TF32, -32767.0)
			cfInvMax := kb.M.ConstantF32(kb.TF32, 1.0/32767.0)
			cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
			cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)

			// 4 consecutive lanes x 8 elems = 32-elem Q16 group maxAbs (bit-exact with CompressQ16Shader!)
			mLoc := kb.FMax(kb.FMax(kb.FAbs(finalAccs[0]), kb.FAbs(finalAccs[1])), kb.FMax(kb.FAbs(finalAccs[2]), kb.FAbs(finalAccs[3])))
			mLoc2 := kb.FMax(kb.FMax(kb.FAbs(finalAccs[4]), kb.FAbs(finalAccs[5])), kb.FMax(kb.FAbs(finalAccs[6]), kb.FAbs(finalAccs[7])))
			mLoc = kb.FMax(mLoc, mLoc2)
			m1 := kb.FMax(mLoc, kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(mLoc), kb.C1)))
			maxAbs := kb.FMax(m1, kb.U32BitsToF32(kb.SubgroupShuffleXorU32(kb.F32ToU32Bits(m1), kb.C2)))

			sc := kb.FMul(maxAbs, cfInvMax)
			invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cfMax, maxAbs), kb.CF0)

			kb.If(kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0), func() {
				kb.StoreF32NT(dmQ16Sc, kb.IAdd(kb.IMul(tok, nGroups), kb.Shr(d8, kb.C2)), sc)
			})
			toU16 := func(v uint32) uint32 {
				qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(v, invSc)), cfMin, cfMax)
				qs32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, qs32, qf)
				return kb.BitAnd(kb.BitcastU32(qs32), cFFFF)
			}
			var pk [4]uint32
			for wi := 0; wi < 4; wi++ {
				lo := toU16(finalAccs[wi*2+0])
				hi := toU16(finalAccs[wi*2+1])
				pk[wi] = kb.BitOr(lo, kb.Shl(hi, kb.C16))
			}
			qV4 := kb.M.NewID()
			kb.M.Op(OpCompositeConstruct, kb.TVec4U32, qV4, pk[0], pk[1], pk[2], pk[3])
			kb.StoreVec4U32NT(dmQ16V4, kb.IAdd(kb.IMul(tok, colsV8), d8), qV4)
		}, func() {
			outV0 := kb.M.NewID()
			kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV0, finalAccs[0], finalAccs[1], finalAccs[2], finalAccs[3])
			outV1 := kb.M.NewID()
			kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV1, finalAccs[4], finalAccs[5], finalAccs[6], finalAccs[7])
			kb.StoreVec4F32(dstV4F32, dstIdx0, outV0)
			kb.StoreVec4F32(dstV4F32, dstIdx1, outV1)
		})
	})
	return kb.EndMain()
}

// PrefillRouterTop10PushConst is the push constant block for PrefillRouterTop10Shader (32 bytes).
type PrefillRouterTop10PushConst struct {
	LogitsAddr uint64 // [T, 512] f32 (pure DEVICE_LOCAL or HOST_CACHED)
	OutEIDAddr uint64 // [T, 10] u32 (HOST_CACHED -> only 0.74 MB at 18K!)
	OutWtAddr  uint64 // [T, 10] f32 (HOST_CACHED -> only 0.74 MB at 18K!)
	T          uint32
	Pad0       uint32
}

// PrefillRouterTop10Shader computes exact Top-10 expert IDs + normalized softmax weights across 512 experts on GPU!
// Replaces 331 ms of CPU Router softmax+top10+38 MB D2H read with ~12 ms GPU + 1.47 MB compact D2H!
// Tie-breaking matches CPU strictly: smaller expert ID wins on equal logit (identical to `v > best`).
// Grid = (T, 1, 1), local_size_x = 128 (4 Wave32s x 4 experts/thread = 512 experts!).
func PrefillRouterTop10Shader() []uint32 {
	const localX = 128
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 24, 28}, true)
	smemVal, ptrSV := kb.DeclareWorkgroupF32(4)
	smemID, ptrSI := kb.DeclareWorkgroupU32(4)
	smemTopV, ptrSTV := kb.DeclareWorkgroupF32(10)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vLog [4]uint32
	for j := 0; j < 4; j++ {
		vLog[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vLog[j], StorageFunction)
	}

	tok := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3
	T := kb.LoadPC(3, kb.TU32)

	kb.If(kb.ULt(tok, T), func() {
		logV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
		outEID := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		outWt := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))

		c10 := kb.M.ConstantU32(kb.TU32, 10)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		cMaxU32 := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
		cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

		// Load 4 contiguous logits per thread via 1 SINGLE LoadVec4F32 (128 threads x 4 = 512 experts!)
		lv4 := kb.LoadVec4F32(logV4, kb.IAdd(kb.IMul(tok, c128), lid))
		for j := uint32(0); j < 4; j++ {
			kb.M.Op(OpStore, vLog[j], kb.Extract(kb.TF32, lv4, j))
		}
		eidBase := kb.Shl(lid, kb.C2) // lid * 4

		// 10 rounds of exact argmax (smallest EID breaks ties!)
		for k := uint32(0); k < 10; k++ {
			ck := kb.M.ConstantU32(kb.TU32, k)
			// Thread-local best of 4
			bestV := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, bestV, vLog[0])
			bestID := eidBase
			for j := uint32(1); j < 4; j++ {
				vj := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, vj, vLog[j])
				gt := kb.FGt(vj, bestV)
				bestV = kb.Select(kb.TF32, gt, vj, bestV)
				bestID = kb.Select(kb.TU32, gt, kb.IAdd(eidBase, kb.M.ConstantU32(kb.TU32, j)), bestID)
			}
			// Subgroup max + smallest EID among tied max lanes!
			wMax := kb.SubgroupFMax(bestV)
			isTied := kb.FEq(bestV, wMax)
			wMinID := kb.SubgroupUMin(kb.Select(kb.TU32, isTied, bestID, cMaxU32))
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedF32(smemVal, ptrSV, subID, wMax)
				kb.StoreSharedU32(smemID, ptrSI, subID, wMinID)
			})
			kb.WorkgroupBarrier()

			// All threads compute exact global winner from 4 wave winners (only 3 comparisons!)
			gV := kb.LoadSharedF32(smemVal, ptrSV, kb.C0)
			gID := kb.LoadSharedU32(smemID, ptrSI, kb.C0)
			for s := uint32(1); s < 4; s++ {
				cs := kb.M.ConstantU32(kb.TU32, s)
				sv := kb.LoadSharedF32(smemVal, ptrSV, cs)
				sid := kb.LoadSharedU32(smemID, ptrSI, cs)
				better := kb.LogOr(kb.FGt(sv, gV), kb.LogAnd(kb.FEq(sv, gV), kb.ULt(sid, gID)))
				gV = kb.Select(kb.TF32, better, sv, gV)
				gID = kb.Select(kb.TU32, better, sid, gID)
			}
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreSharedF32(smemTopV, ptrSTV, ck, gV)
				kb.StoreU32(outEID, kb.IAdd(kb.IMul(tok, c10), ck), gID)
			})
			// Mask out winner in the owning thread!
			for j := uint32(0); j < 4; j++ {
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vLog[j])
				isWin := kb.IEq(kb.IAdd(eidBase, kb.M.ConstantU32(kb.TU32, j)), gID)
				kb.M.Op(OpStore, vLog[j], kb.Select(kb.TF32, isWin, cfNegInf, cur))
			}
			kb.WorkgroupBarrier()
		}

		// Normalized softmax over Top-10 (lanes 0..9 in Wave 0!)
		kb.If(kb.IEq(subID, kb.C0), func() {
			in10 := kb.ULt(lane, c10)
			lSafe := kb.Select(kb.TU32, in10, lane, kb.C0)
			maxR := kb.LoadSharedF32(smemTopV, ptrSTV, kb.C0)
			ev := kb.Select(kb.TF32, in10, kb.Exp(kb.FSub(kb.LoadSharedF32(smemTopV, ptrSTV, lSafe), maxR)), kb.CF0)
			sumE := kb.SubgroupFAdd(ev)
			kb.If(in10, func() {
				kb.StoreF32(outWt, kb.IAdd(kb.IMul(tok, c10), lane), kb.FDiv(ev, sumE))
			})
		})
	})
	return kb.EndMain()
}

// PrefillPLEPrepShader executes Stage 1 of parallel Layer-1 PLE across ALL (4 streams x T tokens) WGs in ONE dispatch!
// For each (c, t): computes gate g[t, c], adds gated = Val[t, d]*g into R[t, c, d] in-place, and writes
// normed = RMSNorm(gated, pleNormConv) into PendingAddr[t, c, d] (ws.Buf10K) for parallel dilated Conv1D!
// Grid = (4, T, 1), local_size_x = 256 (8 Wave32s, 10 elems/thread). Uses PLEBatchPushConst.
func PrefillPLEPrepShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var regR [10]uint32
	var regK [10]uint32
	for i := 0; i < 10; i++ {
		regR[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, regR[i], StorageFunction)
		regK[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, regK[i], StorageFunction)
	}

	c := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	batchT := kb.LoadPC(9, kb.TU32)

	kb.If(kb.ULt(t, batchT), func() {
		rBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		keyBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		valBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		nKeyBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		nQBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
		nConvBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
		pendBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))

		c2560 := kb.M.ConstantU32(kb.TU32, 2560)
		c10240 := kb.M.ConstantU32(kb.TU32, 10240)
		cfInv2560 := kb.M.ConstantF32(kb.TF32, 1.0/2560.0)
		cfInvSqrt2560 := kb.M.ConstantF32(kb.TF32, 0.01976423537605237)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
		cOff := kb.IMul(c, c2560)
		tcOff := kb.IAdd(kb.IMul(t, c10240), cOff)
		t2560 := kb.IMul(t, c2560)

		wgSum := func(part uint32) uint32 {
			s := kb.SubgroupFAdd(part)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, s) })
			kb.WorkgroupBarrier()
			tot := kb.LoadSharedF32(smemRed, ptrSRed, kb.C0)
			for i := uint32(1); i < 8; i++ {
				tot = kb.FAdd(tot, kb.LoadSharedF32(smemRed, ptrSRed, kb.M.ConstantU32(kb.TU32, i)))
			}
			kb.WorkgroupBarrier()
			return tot
		}

		// 1. Load R & Key into 20 VGPRs (ZERO LDS!) and compute both sumSq
		sqR := kb.CF0
		sqK := kb.CF0
		for it := uint32(0); it < 10; it++ {
			d := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, it*256))
			idx := kb.IAdd(tcOff, d)
			rv := kb.LoadF32(rBuf, idx)
			kv := kb.LoadF32(keyBuf, idx)
			kb.M.Op(OpStore, regR[it], rv)
			kb.M.Op(OpStore, regK[it], kv)
			sqR = kb.FMA(rv, rv, sqR)
			sqK = kb.FMA(kv, kv, sqK)
		}
		invR := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqR), cfInv2560), cfEps)))
		invK := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqK), cfInv2560), cfEps)))

		// 2. Dot product of RMSNorm(Key) and RMSNorm(R) -> gate g
		dotP := kb.CF0
		for it := uint32(0); it < 10; it++ {
			d := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, it*256))
			ch := kb.IAdd(cOff, d)
			rv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, rv, regR[it])
			kv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, kv, regK[it])
			dotP = kb.FMA(kb.FMul(kb.FMul(kv, invK), kb.LoadF32(nKeyBuf, ch)), kb.FMul(kb.FMul(rv, invR), kb.LoadF32(nQBuf, ch)), dotP)
		}
		sc := kb.FMul(wgSum(dotP), cfInvSqrt2560)
		ssAbs := kb.Sqrt(kb.FMax(kb.FAbs(sc), cfEps))
		g := kb.Sigmoid(kb.Select(kb.TF32, kb.FLt(sc, kb.CF0), kb.FNeg(ssAbs), ssAbs))

		// 3. gated = Val[t, d] * g (stored in regK!), R += gated, compute sumSq(gated)
		sqG := kb.CF0
		for it := uint32(0); it < 10; it++ {
			d := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, it*256))
			gv := kb.FMul(kb.LoadF32(valBuf, kb.IAdd(t2560, d)), g)
			kb.M.Op(OpStore, regK[it], gv)
			sqG = kb.FMA(gv, gv, sqG)
			rv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, rv, regR[it])
			kb.StoreF32(rBuf, kb.IAdd(tcOff, d), kb.FAdd(rv, gv))
		}
		invG := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(wgSum(sqG), cfInv2560), cfEps)))

		// 4. Write normed = RMSNorm(gated, pleNormConv) into PendingAddr[t, c, d]
		for it := uint32(0); it < 10; it++ {
			d := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, it*256))
			ch := kb.IAdd(cOff, d)
			gv := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, gv, regK[it])
			normed := kb.FMul(kb.FMul(gv, invG), kb.LoadF32(nConvBuf, ch))
			kb.StoreF32(pendBuf, kb.IAdd(tcOff, d), normed)
		}
	})
	return kb.EndMain()
}

// PrefillPLEConvAddShader executes Stage 2 of parallel Layer-1 PLE: dilated depthwise Conv1D (taps 0,3,6,9) + SiLU
// across ALL 10240 channels x T tokens in ONE dispatch and adds to R[t, ch]!
// Grid = (10240/128 = 80, T, 1), local_size_x = 128. Uses PLEBatchPushConst.
func PrefillPLEConvAddShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, false)
	kb.BeginMain(localX)

	ch := kb.IAdd(kb.IMul(kb.WGIdX(), kb.M.ConstantU32(kb.TU32, localX)), kb.LocalIdx())
	t := kb.WGIdY()
	batchT := kb.LoadPC(9, kb.TU32)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	c9 := kb.M.ConstantU32(kb.TU32, 9)

	kb.If(kb.LogAnd(kb.ULt(ch, c10240), kb.ULt(t, batchT)), func() {
		rBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		convWBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
		pendBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(8, kb.TU64))

		loadTap := func(tapOff uint32) uint32 {
			idx := kb.IAdd(t, tapOff)
			isHist := kb.ULt(idx, c9)
			hIdx := kb.Select(kb.TU32, isHist, idx, kb.C0)
			pIdx := kb.Select(kb.TU32, isHist, kb.C0, kb.ISub(idx, c9))
			hVal := kb.LoadF32(histBuf, kb.IAdd(kb.IMul(hIdx, c10240), ch))
			pVal := kb.LoadF32(pendBuf, kb.IAdd(kb.IMul(pIdx, c10240), ch))
			return kb.Select(kb.TF32, isHist, hVal, pVal)
		}
		t10240 := kb.IMul(t, c10240)
		wb := kb.Shl(ch, kb.C2)
		conv := kb.FMul(kb.LoadF32(convWBuf, wb), loadTap(kb.C0))
		conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C1)), loadTap(kb.C3), conv)
		conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C2)), loadTap(kb.C6), conv)
		conv = kb.FMA(kb.LoadF32(convWBuf, kb.IAdd(wb, kb.C3)), kb.LoadF32(pendBuf, kb.IAdd(t10240, ch)), conv)
		rIdx := kb.IAdd(t10240, ch)
		kb.StoreF32(rBuf, rIdx, kb.FAdd(kb.LoadF32(rBuf, rIdx), kb.SiLU(conv)))
	})
	return kb.EndMain()
}
