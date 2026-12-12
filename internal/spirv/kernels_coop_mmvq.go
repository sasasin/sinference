package spirv

// MatVecCoopPushConst is the push constant block for Wave32 16x16x16 CoopMatrix MMVQ shaders (T=1..16 in ONE pass!).
type MatVecCoopPushConst struct {
	WAddr    uint64  // off 0
	XAddr    uint64  // off 8  ([BatchT, Cols] F32)
	YAddr    uint64  // off 16 ([BatchT, Rows] F32)
	LutAddr  uint64  // off 24
	Lut2Addr uint64  // off 32
	Rows     uint32  // off 40
	Cols     uint32  // off 44
	Scale    float32 // off 48
	Accum    uint32  // off 52
	BatchT   uint32  // off 56 (1..16)
	Pad      uint32  // off 60
}

const OpFConvert uint16 = 115

// MatVecQ8_0_SoA_CoopFP16Shader computes Y[0..BatchT-1, 0..Rows-1] = scale * (W_q8_0_soa @ X^T)
// for ANY BatchT in 1..16 in ONE SINGLE pass over W using RDNA4 Wave32 16x16x16 FP16->FP32 Cooperative Matrix WMMA!
// Processes K=128 cols (4 contiguous Q8_0 blocks = 128 B cache line per LoadU32 across Wave32!) per outer iteration
// with 8 back-to-back WMMA instructions per subgroup and only ONE WorkgroupBarrier per 128 columns!
// Grid = (ceil(Rows/32), 1, 1), local_size_x = 64 (2 Wave32 subgroups x 16 rows = 32 rows/WG, 14 KB LDS -> 4 WG/CU!).
func MatVecQ8_0_SoA_CoopFP16Shader() []uint32 {
	const localX = 64
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cF16Zero := kb.M.ConstantNull(tF16)

	declSharedF16 := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(tF16, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, tF16)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	// LDS:
	//   smemX[128 * 16] f16     = 4,096 B
	//   smemW[2 * 16 * 128] f16 = 8,192 B (2 subgroups x 16 rows x 128 cols)
	//   smemC[2 * 256] f32      = 2,048 B (epilogue)
	// Total = 14 KB -> 4 WG/CU = 8 Wave32/CU & 2x more WGs (zero tail wave on 64 CUs!)
	smemX, ptrSX := declSharedF16(128 * 16)
	smemW, ptrSW := declSharedF16(2 * 16 * 128)
	smemC, ptrSC := kb.DeclareWorkgroupF32(2 * 256)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vAccC := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnMatC, vAccC, StorageFunction)
	kb.M.Op(OpStore, vAccC, cNullC)

	wAddr := kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	rows := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	scale := kb.LoadPC(7, kb.TF32)
	accum := kb.LoadPC(8, kb.TU32)
	batchT := kb.LoadPC(9, kb.TU32)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..1

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c2048 := kb.M.ConstantU32(kb.TU32, 2048)

	nb := kb.Shr(cols, kb.C5)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	wgRowBase := kb.IMul(wgX, kb.C32)
	subRowBase := kb.IAdd(wgRowBase, kb.Shl(subID, kb.C4)) // wgX*32 + subID*16
	subWBase := kb.IMul(subID, c2048)                      // subID * (16 * 128)

	// 100% 128B-coalesced Wave32 mapping:
	//   32 lanes read 32 contiguous uint32 words = 128 bytes = 4 contiguous Q8_0 blocks of ONE row!
	bOff := kb.Shr(lane, kb.C3) // 0..3 (which of the 4 blocks)
	laneK4 := kb.Shl(lane, kb.C2) // 0, 4, 8, ..., 124 (column offset inside the 128-col tile)

	var ptrA [8]uint32
	var ptrB [8]uint32
	for s := uint32(0); s < 8; s++ {
		ptrA[s] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSW, ptrA[s], smemW, kb.IAdd(subWBase, kb.M.ConstantU32(kb.TU32, s*16)))
		ptrB[s] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSX, ptrB[s], smemX, kb.M.ConstantU32(kb.TU32, s*256))
	}

	storeSX := func(idx, valF16 uint32) {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSX, p, smemX, idx)
		kb.M.Op(OpStore, p, valF16)
	}
	storeSW := func(idx, valF16 uint32) {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSW, p, smemW, idx)
		kb.M.Op(OpStore, p, valF16)
	}
	f32ToF16 := func(v uint32) uint32 {
		r := kb.M.NewID()
		kb.M.Op(OpFConvert, tF16, r, v)
		return r
	}

	// Main K loop: 4 Q8_0 blocks (128 columns) per iteration -> 8x back-to-back 16x16x16 FP16 WMMA ops!
	kb.ForU32(kb.C0, nb, kb.C4, func(b0 uint32) {
		kBase := kb.Shl(b0, kb.C5)

		// 1. Collaboratively stage X[0..15, kBase..kBase+127] into smemX[k*16 + t] (64 threads x 2 k-cols each!)
		kLo := kb.IAdd(kBase, lid)
		kHi := kb.IAdd(kLo, c64)
		sxLo := kb.Shl(lid, kb.C4)
		sxHi := kb.Shl(kb.IAdd(lid, c64), kb.C4)
		kb.ForU32(kb.C0, batchT, kb.C1, func(t uint32) {
			tCols := kb.IMul(t, cols)
			storeSX(kb.IAdd(sxLo, t), f32ToF16(kb.LoadF32(xBuf, kb.IAdd(tCols, kLo))))
			storeSX(kb.IAdd(sxHi, t), f32ToF16(kb.LoadF32(xBuf, kb.IAdd(tCols, kHi))))
		})
		kb.ForU32(batchT, c16, kb.C1, func(t uint32) {
			storeSX(kb.IAdd(sxLo, t), cF16Zero)
			storeSX(kb.IAdd(sxHi, t), cF16Zero)
		})

		// 2. Each subgroup loads 16 rows x 4 contiguous Q8_0 blocks (100% 128B cache-line coalesced!)
		qIdx := kb.IAdd(kb.Shl(b0, kb.C3), lane) // b0*8 + lane -> 32 contiguous u32s = 128 B!
		scIdx := kb.IAdd(b0, bOff)
		for r := uint32(0); r < 16; r++ {
			cR := kb.M.ConstantU32(kb.TU32, r)
			row := kb.IAdd(subRowBase, cR)
			rowIn := kb.ULt(row, rows)
			rowSafe := kb.Select(kb.TU32, rowIn, row, kb.C0)
			rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rowSafe), rowBytes))
			scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
			qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))

			d := kb.Select(kb.TF32, rowIn, kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, scIdx)), kb.CF0)
			qWord := kb.LoadU32(qsU32Buf, qIdx)
			w0 := f32ToF16(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))))
			w1 := f32ToF16(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))))
			w2 := f32ToF16(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))))
			w3 := f32ToF16(kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))))

			dstBase := kb.IAdd(subWBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, r*128), laneK4))
			storeSW(dstBase, w0)
			storeSW(kb.IAdd(dstBase, kb.C1), w1)
			storeSW(kb.IAdd(dstBase, kb.C2), w2)
			storeSW(kb.IAdd(dstBase, kb.C3), w3)
		}

		kb.WorkgroupBarrier()

		// 3. Execute 8x back-to-back 16x16x16 FP16->FP32 WMMA ops (32,768 FMAs per subgroup per barrier!)
		acc := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, acc, vAccC)
		for s := uint32(0); s < 8; s++ {
			matA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA, ptrA[s], cRowMajor, c128)
			matB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB, ptrB[s], cRowMajor, c16)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, matA, matB, acc)
			acc = nxt
		}
		kb.M.Op(OpStore, vAccC, acc)

		kb.WorkgroupBarrier()
	})

	// Epilogue: ONE CoopStore per subgroup into smemC[subID*256], then write Y[t, row]!
	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, tMatC, finalC, vAccC)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalC, cRowMajor, c16)
	kb.SubgroupBarrier()

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	for k := uint32(0); k < 8; k++ {
		idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		rLocal := kb.Shr(idx, kb.C4)
		t := kb.BitAnd(idx, c15)
		row := kb.IAdd(subRowBase, rLocal)
		kb.If(kb.LogAnd(kb.ULt(row, rows), kb.ULt(t, batchT)), func() {
			val := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, idx)), scale)
			yIdx := kb.IAdd(kb.IMul(t, rows), row)
			kb.If(kb.INe(accum, kb.C0), func() {
				kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
			})
			kb.If(kb.IEq(accum, kb.C0), func() {
				kb.StoreF32(yBuf, yIdx, val)
			})
		})
	}
	return kb.EndMain()
}

// MatVecQ6_K_CoopFP16Shader computes Y[0..BatchT-1, 0..Rows-1] = scale * (W_q6_k @ X^T)
// for ANY BatchT in 1..16 in ONE SINGLE pass over W using RDNA4 Wave32 16x16x16 FP16->FP32 Cooperative Matrix WMMA!
// Uses 16-bit aligned ql/qh loads (210 B blocks are strictly 2-byte aligned!) and processes 1 Q6_K superblock
// (256 cols = 16 WMMA ops!) per outer WorkgroupBarrier.
// Grid = (ceil(Rows/64), 1, 1), local_size_x = 128 (4 Wave32 subgroups x 16 rows = 64 rows/WG, 16 KB LDS).
func MatVecQ6_K_CoopFP16Shader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56, 60}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c32 := kb.C32
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cF16Zero := kb.M.ConstantNull(tF16)

	declSharedF16 := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(tF16, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, tF16)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	smemX, ptrSX := declSharedF16(256 * 16)
	smemW, ptrSW := declSharedF16(64 * 32)
	smemC, ptrSC := kb.DeclareWorkgroupF32(4 * 256)

	kb.BeginMain(localX)

	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vAccC := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnMatC, vAccC, StorageFunction)
	kb.M.Op(OpStore, vAccC, cNullC)

	wAddr := kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	yAddr := kb.LoadPC(2, kb.TU64)
	rows := kb.LoadPC(5, kb.TU32)
	cols := kb.LoadPC(6, kb.TU32)
	scale := kb.LoadPC(7, kb.TF32)
	accum := kb.LoadPC(8, kb.TU32)
	batchT := kb.LoadPC(9, kb.TU32)

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c104 := kb.M.ConstantU32(kb.TU32, 104) // 208 / 2 (u16 index of fp16 d)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c210 := kb.M.ConstantU32(kb.TU32, 210)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cf32 := kb.M.ConstantF32(kb.TF32, 32.0)

	nb := kb.Shr(cols, kb.C8) // cols / 256
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c210))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	wgRowBase := kb.IMul(wgX, c64)
	subRowBase := kb.IAdd(wgRowBase, kb.Shl(subID, kb.C4))
	subWBase := kb.IMul(subID, c512)

	ptrA0 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSW, ptrA0, smemW, subWBase)
	ptrA1 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSW, ptrA1, smemW, kb.IAdd(subWBase, c16))

	storeSX := func(idx, valF16 uint32) {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSX, p, smemX, idx)
		kb.M.Op(OpStore, p, valF16)
	}
	storeSW := func(idx, valF16 uint32) {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSW, p, smemW, idx)
		kb.M.Op(OpStore, p, valF16)
	}
	f32ToF16 := func(v uint32) uint32 {
		r := kb.M.NewID()
		kb.M.Op(OpFConvert, tF16, r, v)
		return r
	}

	rLocal := kb.Shr(lane, kb.C1)
	gHalf := kb.BitAnd(lane, kb.C1)
	row := kb.IAdd(subRowBase, rLocal)
	rowIn := kb.ULt(row, rows)
	rowSafe := kb.Select(kb.TU32, rowIn, row, kb.C0)
	rowBaseAddr := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rowSafe), rowBytes))

	kb.ForU32(kb.C0, nb, kb.C1, func(b uint32) {
		kBase := kb.Shl(b, kb.C8)

		// 1. Collaboratively stage X[0..15, kBase..kBase+255] into smemX[k*16 + t] (skip loads for t >= batchT!)
		kLo := kb.IAdd(kBase, lid)
		kHi := kb.IAdd(kLo, c128)
		sxLo := kb.Shl(lid, kb.C4)
		sxHi := kb.Shl(kb.IAdd(lid, c128), kb.C4)
		kb.ForU32(kb.C0, batchT, kb.C1, func(t uint32) {
			tCols := kb.IMul(t, cols)
			storeSX(kb.IAdd(sxLo, t), f32ToF16(kb.LoadF32(xBuf, kb.IAdd(tCols, kLo))))
			storeSX(kb.IAdd(sxHi, t), f32ToF16(kb.LoadF32(xBuf, kb.IAdd(tCols, kHi))))
		})
		kb.ForU32(batchT, c16, kb.C1, func(t uint32) {
			storeSX(kb.IAdd(sxLo, t), cF16Zero)
			storeSX(kb.IAdd(sxHi, t), cF16Zero)
		})
		kb.WorkgroupBarrier()

		blkAddr := kb.IAddU64(rowBaseAddr, kb.IMulU64(kb.U32ToU64(b), kb.U32ToU64(c210)))
		blkU16 := kb.U64ToBuf(kb.PtrBufU16, blkAddr)
		blkS8 := kb.U64ToBuf(kb.PtrBufS8, blkAddr)
		d := kb.Select(kb.TF32, rowIn, kb.UnpackFP16Low(kb.LoadU16AsU32(blkU16, c104)), kb.CF0)

		for half := uint32(0); half < 2; half++ {
			qlHalfU16 := kb.M.ConstantU32(kb.TU32, half*32)     // byte offset half*64 / 2
			qhHalfU16 := kb.M.ConstantU32(kb.TU32, 64+half*16)  // byte offset (128+half*32) / 2
			scHalfOff := kb.M.ConstantU32(kb.TU32, 192+half*8)

			for quad := uint32(0); quad < 4; quad++ {
				qlOffU16 := qlHalfU16
				if quad == 1 || quad == 3 {
					qlOffU16 = kb.IAdd(qlHalfU16, c16) // +32 bytes = +16 u16s
				}
				scIdx := kb.IAdd(scHalfOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, quad*2), gHalf))
				dsc := kb.FMul(d, kb.LoadS8AsF32(blkS8, scIdx))

				lStartU16 := kb.Shl(gHalf, kb.C3) // 0 or 8 u16s (= 0 or 16 bytes)
				dstRowBase := kb.IAdd(subWBase, kb.IAdd(kb.Shl(rLocal, kb.C5), kb.Shl(gHalf, kb.C4)))
				qhShift := kb.M.ConstantU32(kb.TU32, quad*2)
				hiNib := (quad >= 2)

				// Load 2 bytes per LoadU16AsU32 (8 loads = 16 elements, 100% 2-byte aligned!)
				for p := uint32(0); p < 8; p++ {
					u16Idx := kb.IAdd(lStartU16, kb.M.ConstantU32(kb.TU32, p))
					qlPair := kb.LoadU16AsU32(blkU16, kb.IAdd(qlOffU16, u16Idx))
					qhPair := kb.LoadU16AsU32(blkU16, kb.IAdd(qhHalfU16, u16Idx))

					ql0 := kb.BitFieldUExtract(qlPair, kb.C0, kb.C8)
					ql1 := kb.BitFieldUExtract(qlPair, kb.C8, kb.C8)
					qh0 := kb.BitFieldUExtract(qhPair, kb.C0, kb.C8)
					qh1 := kb.BitFieldUExtract(qhPair, kb.C8, kb.C8)

					var lo0, lo1 uint32
					if hiNib {
						lo0 = kb.Shr(ql0, kb.C4)
						lo1 = kb.Shr(ql1, kb.C4)
					} else {
						lo0 = kb.BitAnd(ql0, c0F)
						lo1 = kb.BitAnd(ql1, c0F)
					}
					hi0 := kb.Shl(kb.BitAnd(kb.Shr(qh0, qhShift), kb.C3), kb.C4)
					hi1 := kb.Shl(kb.BitAnd(kb.Shr(qh1, qhShift), kb.C3), kb.C4)
					q0 := kb.FSub(kb.U32ToF32(kb.BitOr(lo0, hi0)), cf32)
					q1 := kb.FSub(kb.U32ToF32(kb.BitOr(lo1, hi1)), cf32)

					storeSW(kb.IAdd(dstRowBase, kb.M.ConstantU32(kb.TU32, p*2)), f32ToF16(kb.FMul(dsc, q0)))
					storeSW(kb.IAdd(dstRowBase, kb.M.ConstantU32(kb.TU32, p*2+1)), f32ToF16(kb.FMul(dsc, q1)))
				}
				kb.SubgroupBarrier()

				kOff0 := kb.M.ConstantU32(kb.TU32, (half*128+quad*32)*16)
				kOff1 := kb.M.ConstantU32(kb.TU32, (half*128+quad*32+16)*16)
				ptrB0 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSX, ptrB0, smemX, kOff0)
				ptrB1 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSX, ptrB1, smemX, kOff1)

				matA0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA0, ptrA0, cRowMajor, c32)
				matB0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB0, ptrB0, cRowMajor, c16)
				curC := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, curC, vAccC)
				midC := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, midC, matA0, matB0, curC)

				matA1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA1, ptrA1, cRowMajor, c32)
				matB1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB1, ptrB1, cRowMajor, c16)
				nxtC := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxtC, matA1, matB1, midC)
				kb.M.Op(OpStore, vAccC, nxtC)
				kb.SubgroupBarrier()
			}
		}
		kb.WorkgroupBarrier()
	})

	// Epilogue: ONE CoopStore per subgroup into smemC[subID*256], then write Y[t, row]!
	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, tMatC, finalC, vAccC)
	kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, finalC, cRowMajor, c16)
	kb.SubgroupBarrier()

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	for k := uint32(0); k < 8; k++ {
		idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		rl := kb.Shr(idx, kb.C4)
		t := kb.BitAnd(idx, c15)
		rOut := kb.IAdd(subRowBase, rl)
		kb.If(kb.LogAnd(kb.ULt(rOut, rows), kb.ULt(t, batchT)), func() {
			val := kb.FMul(kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, idx)), scale)
			yIdx := kb.IAdd(kb.IMul(t, rows), rOut)
			kb.If(kb.INe(accum, kb.C0), func() {
				kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
			})
			kb.If(kb.IEq(accum, kb.C0), func() {
				kb.StoreF32(yBuf, yIdx, val)
			})
		})
	}
	return kb.EndMain()
}
