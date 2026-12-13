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


// MatVecQ8_0_SoA_CoopFP16V2Shader is a low-VGPR, high-occupancy Wave32 16x16x16 FP16->FP32 CoopMatrix MMVQ
// for Q8_0 Row-SoA weights across ANY BatchT in 1..16!
// Key fixes over V1 (VGPR=168 / 4 W/SM / 95-174 GB/s -> target VGPR<=80 / 16 W/SM / 500+ GB/s):
//   - K=128 (4 Q8_0 blocks = 128B full cache-line per Wave32 LoadU32!) with 4-row ILP rolled loop (512B in-flight bursts!)
//   - ColMajor packed-u32 smemX[16 x 66 u32]: 100% coalesced 128-bit LoadVec4F32 + PackHalf2x16, ZERO runtime loops!
//   - Direct RDNA4 OpCompositeExtract epilogue (ZERO smemC!) -> only 12.4 KB LDS total!
// Grid = (ceil(Rows/32), 1, 1), local_size_x = 64 (2 Wave32 subgroups x 16 rows = 32 rows/WG).
func MatVecQ8_0_SoA_CoopFP16V2Shader() []uint32 {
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
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c66 := kb.M.ConstantU32(kb.TU32, 66)     // 66 u32s = 132 f16s (bank-conflict free stride for K=128!)
	c1056 := kb.M.ConstantU32(kb.TU32, 1056) // 16 * 66 u32s per subgroup
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cV4Zero := kb.M.ConstantNull(kb.TVec4F32)

	// LDS: smemX (16*66 u32 = 4,224 B) + smemW (2*16*66 u32 = 8,448 B) = 12,672 B!
	smemX, ptrSX := kb.DeclareWorkgroupU32(16 * 66)
	smemW, ptrSW := kb.DeclareWorkgroupU32(2 * 16 * 66)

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

	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))
	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	wgRowBase := kb.IMul(wgX, kb.C32)
	subRowBase := kb.IAdd(wgRowBase, kb.Shl(subID, kb.C4)) // wgX*32 + subID*16
	subWBase := kb.IMul(subID, c1056)                      // subID * (16 * 66)

	// Coalesced smemX loader: 64 threads = 16 tokens x 4 threads/token (each loads 8 Vec4F32 = 32 floats = 16 u32s!)
	tLd := kb.Shr(lid, kb.C2)    // 0..15
	kLd := kb.BitAnd(lid, kb.C3) // 0..3
	tOk := kb.ULt(tLd, batchT)
	tSafe := kb.Select(kb.TU32, tOk, tLd, kb.C0)
	xLdBaseV4 := kb.IAdd(kb.IMul(tSafe, colsV4), kb.Shl(kLd, kb.C3)) // kLd * 8 vec4 = kLd * 32 floats
	sxLdBase := kb.IAdd(kb.IMul(tLd, c66), kb.Shl(kLd, kb.C4))       // tLd*66 + kLd*16 u32s

	// Wave32 smemW loader: 1 full row x 32 lanes = 128 cols = 4 Q8_0 blocks (exact 128B full cache line!)
	bOff := kb.Shr(lane, kb.C3)    // 0..3
	lane2 := kb.Shl(lane, kb.C1)   // 0, 2, ..., 62 (u32 offset within 66-u32 row)

	var ptrA [8]uint32
	var ptrB [8]uint32
	for s := uint32(0); s < 8; s++ {
		ptrA[s] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSW, ptrA[s], smemW, kb.IAdd(subWBase, kb.M.ConstantU32(kb.TU32, s*8)))
		ptrB[s] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSX, ptrB[s], smemX, kb.M.ConstantU32(kb.TU32, s*8))
	}

	// Main K loop: 4 Q8_0 blocks (128 cols) per iteration -> 8x back-to-back 16x16x16 FP16 WMMA ops!
	kb.ForU32DontUnroll(kb.C0, nb, kb.C4, func(b0 uint32) {
		// 1. Load X[0..15, kBase..kBase+127] via 8 coalesced 128-bit LoadVec4F32 -> packed u32 smemX!
		xBaseV4 := kb.IAdd(xLdBaseV4, kb.Shl(b0, kb.C3)) // b0*32/4 = b0*8
		for j := uint32(0); j < 8; j++ {
			v := kb.Select(kb.TVec4F32, tOk, kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, j))), cV4Zero)
			p0 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 0), kb.Extract(kb.TF32, v, 1))
			p1 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 2), kb.Extract(kb.TF32, v, 3))
			kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2)), p0)
			kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2+1)), p1)
		}

		// 2. Load 16 rows x 4 Q8_0 blocks (128 cols = 128B full cache line!) in 4 rolled iterations (4 rows in flight = 512B burst!)
		qIdx := kb.IAdd(kb.Shl(b0, kb.C3), lane)
		scIdx := kb.IAdd(b0, bOff)
		kb.ForU32DontUnroll(kb.C0, kb.C16, kb.C4, func(rBase uint32) {
			var dVal [4]uint32
			var qVal [4]uint32
			for u := uint32(0); u < 4; u++ {
				rLocal := kb.IAdd(rBase, kb.M.ConstantU32(kb.TU32, u))
				row := kb.IAdd(subRowBase, rLocal)
				rowIn := kb.ULt(row, rows)
				rowSafe := kb.Select(kb.TU32, rowIn, row, kb.C0)
				rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rowSafe), rowBytes))
				scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
				qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))
				dVal[u] = kb.Select(kb.TF32, rowIn, kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, scIdx)), kb.CF0)
				qVal[u] = kb.LoadU32(qsU32Buf, qIdx)
			}
			for u := uint32(0); u < 4; u++ {
				rLocal := kb.IAdd(rBase, kb.M.ConstantU32(kb.TU32, u))
				d := dVal[u]
				qWord := qVal[u]
				w0 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8)))
				w1 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8)))
				w2 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8)))
				w3 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8)))
				dst := kb.IAdd(subWBase, kb.IAdd(kb.IMul(rLocal, c66), lane2))
				kb.StoreSharedU32(smemW, ptrSW, dst, kb.PackHalf2x16(w0, w1))
				kb.StoreSharedU32(smemW, ptrSW, kb.IAdd(dst, kb.C1), kb.PackHalf2x16(w2, w3))
			}
		})

		kb.WorkgroupBarrier()

		// 3. 8x back-to-back 16x16x16 FP16->FP32 WMMA ops!
		acc := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, acc, vAccC)
		for s := uint32(0); s < 8; s++ {
			matA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA, ptrA[s], cRowMajor, c66)
			matB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB, ptrB[s], cColMajor, c66)
			nxt := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxt, matA, matB, acc)
			acc = nxt
		}
		kb.M.Op(OpStore, vAccC, acc)

		kb.WorkgroupBarrier()
	})

	// Direct RDNA4 OpCompositeExtract epilogue (ZERO smemC!): t = lane & 15, row = subRowBase + (lane>>4)*8 + eIdx!
	tCol := kb.BitAnd(lane, c15)
	rmBase := kb.IAdd(subRowBase, kb.Shl(kb.Shr(lane, kb.C4), kb.C3))
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, tMatC, finalC, vAccC)
	kb.If(kb.ULt(tCol, batchT), func() {
		tOff := kb.IMul(tCol, rows)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			row := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
			kb.If(kb.ULt(row, rows), func() {
				val := kb.FMul(kb.Extract(kb.TF32, finalC, eIdx), scale)
				yIdx := kb.IAdd(tOff, row)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
				}, func() {
					kb.StoreF32(yBuf, yIdx, val)
				})
			})
		}
	})
	return kb.EndMain()
}


// MatVecQ6_K_CoopFP16V2Shader is a low-VGPR, high-occupancy Wave32 16x16x16 FP16->FP32 CoopMatrix MMVQ
// for Q6_K weights across ANY BatchT in 1..16!
// Key upgrades over V1 (VGPR=192 / 8 W/SM / 429 GB/s -> target VGPR<=96 / 16 W/SM / 550+ GB/s):
//   - ColMajor packed-u32 smemX[16 x 130 u32]: 100% coalesced 128-bit LoadVec4F32 + PackHalf2x16, ZERO runtime loops!
//   - Packed u32 smemW[4 x 16 x 18 u32] (PackHalf2x16 halves LDS writes & removes bank conflicts!)
//   - Rolled ForU32DontUnroll over half=0..1 + direct RDNA4 OpCompositeExtract epilogue (ZERO smemC!)
// Grid = (ceil(Rows/64), 1, 1), local_size_x = 128 (4 Wave32 subgroups x 16 rows = 64 rows/WG, 12.6 KB LDS).
func MatVecQ6_K_CoopFP16V2Shader() []uint32 {
	return matVecQ6KCoopFP16V2Core(4)
}

// MatVecQ6_K_CoopFP16V2_32RShader is the 2-wave (32 rows/WG) variant for medium-row Q6_K matrices
// (rows=2560: attn_output, ssm_out -> 80 WGs lighting up all 64 CUs instead of 40 WGs!).
func MatVecQ6_K_CoopFP16V2_32RShader() []uint32 {
	return matVecQ6KCoopFP16V2Core(2)
}

func matVecQ6KCoopFP16V2Core(numWaves uint32) []uint32 {
	localX := numWaves * 32
	rowsPerWG := numWaves * 16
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
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c18 := kb.M.ConstantU32(kb.TU32, 18)   // 18 u32s = 36 f16s (bank-conflict free stride for 32 cols!)
	c130 := kb.M.ConstantU32(kb.TU32, 130) // 130 u32s = 260 f16s (bank-conflict free stride for K=256!)
	c288 := kb.M.ConstantU32(kb.TU32, 288) // 16 * 18 u32s per subgroup
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	cU32Zero := kb.C0

	// LDS: smemX (16*130 u32 = 8,320 B) + smemW (numWaves*16*18 u32 = 2,304..4,608 B)!
	smemX, ptrSX := kb.DeclareWorkgroupU32(16 * 130)
	smemW, ptrSW := kb.DeclareWorkgroupU32(numWaves * 16 * 18)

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
	c104 := kb.M.ConstantU32(kb.TU32, 104)
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	c210 := kb.M.ConstantU32(kb.TU32, 210)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cf32 := kb.M.ConstantF32(kb.TF32, 32.0)

	nb := kb.Shr(cols, kb.C8)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c210))
	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	wgRowBase := kb.IMul(wgX, kb.M.ConstantU32(kb.TU32, rowsPerWG))
	subRowBase := kb.IAdd(wgRowBase, kb.Shl(subID, kb.C4))
	subWBase := kb.IMul(subID, c288)

	ptrA0 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSW, ptrA0, smemW, subWBase)
	ptrA1 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSW, ptrA1, smemW, kb.IAdd(subWBase, kb.C8))

	// Coalesced smemX loader: skips redundant global loads for inactive tokens t >= batchT!
	// numWaves=4 (128 threads): 16 tokens x 8 threads/tok (8 Vec4/thread).
	// numWaves=2 ( 64 threads): 16 tokens x 4 threads/tok (16 Vec4/thread).
	var tLd, kLd, xLdBaseV4, sxLdBase uint32
	var nVec4PerThread uint32
	if numWaves == 4 {
		tLd = kb.Shr(lid, kb.C3)    // 0..15
		kLd = kb.BitAnd(lid, kb.C7) // 0..7
		nVec4PerThread = 8
		xLdBaseV4 = kb.IAdd(kb.IMul(tLd, colsV4), kb.Shl(kLd, kb.C3))
		sxLdBase = kb.IAdd(kb.IMul(tLd, c130), kb.Shl(kLd, kb.C4))
	} else {
		tLd = kb.Shr(lid, kb.C2)    // 0..15
		kLd = kb.BitAnd(lid, kb.C3) // 0..3
		nVec4PerThread = 16
		xLdBaseV4 = kb.IAdd(kb.IMul(tLd, colsV4), kb.Shl(kLd, kb.C4))
		sxLdBase = kb.IAdd(kb.IMul(tLd, c130), kb.Shl(kLd, kb.C5))
	}
	tOk := kb.ULt(tLd, batchT)

	rLocal := kb.Shr(lane, kb.C1)
	gHalf := kb.BitAnd(lane, kb.C1)
	row := kb.IAdd(subRowBase, rLocal)
	rowIn := kb.ULt(row, rows)
	rowSafe := kb.Select(kb.TU32, rowIn, row, kb.C0)
	rowBaseAddr := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rowSafe), rowBytes))
	lStartU16 := kb.Shl(gHalf, kb.C3)                                                    // 0 or 8 u16s
	dstRowBase := kb.IAdd(subWBase, kb.IAdd(kb.IMul(rLocal, c18), kb.Shl(gHalf, kb.C3))) // +0 or +8 u32s

	kb.ForU32DontUnroll(kb.C0, nb, kb.C1, func(b uint32) {
		// 1. Load X[0..batchT-1, b*256..b*256+255] via coalesced 128-bit LoadVec4F32; zero-pad inactive tokens with 0 global loads!
		kb.IfElse(tOk, func() {
			xBaseV4 := kb.IAdd(xLdBaseV4, kb.Shl(b, kb.C6)) // b * 64 vec4
			for j := uint32(0); j < nVec4PerThread; j++ {
				v := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, j)))
				p0 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 0), kb.Extract(kb.TF32, v, 1))
				p1 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 2), kb.Extract(kb.TF32, v, 3))
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2)), p0)
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2+1)), p1)
			}
		}, func() {
			for j := uint32(0); j < nVec4PerThread*2; j++ {
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j)), cU32Zero)
			}
		})
		kb.WorkgroupBarrier()

		blkAddr := kb.IAddU64(rowBaseAddr, kb.IMulU64(kb.U32ToU64(b), kb.U32ToU64(c210)))
		blkU16 := kb.U64ToBuf(kb.PtrBufU16, blkAddr)
		blkS8 := kb.U64ToBuf(kb.PtrBufS8, blkAddr)
		d := kb.Select(kb.TF32, rowIn, kb.UnpackFP16Low(kb.LoadU16AsU32(blkU16, c104)), kb.CF0)

		kb.ForU32DontUnroll(kb.C0, kb.C2, kb.C1, func(half uint32) {
			qlHalfU16 := kb.Shl(half, kb.C5)             // half * 32 u16s
			qhHalfU16 := kb.IAdd(c64, kb.Shl(half, kb.C4)) // 64 + half * 16 u16s
			scHalfOff := kb.IAdd(c192, kb.Shl(half, kb.C3))
			xHalfU32 := kb.Shl(half, kb.C6) // half * 64 u32s (= 128 f16s)

			for quad := uint32(0); quad < 4; quad++ {
				qlOffU16 := qlHalfU16
				if quad == 1 || quad == 3 {
					qlOffU16 = kb.IAdd(qlHalfU16, c16)
				}
				scIdx := kb.IAdd(scHalfOff, kb.IAdd(kb.M.ConstantU32(kb.TU32, quad*2), gHalf))
				dsc := kb.FMul(d, kb.LoadS8AsF32(blkS8, scIdx))
				qhShift := kb.M.ConstantU32(kb.TU32, quad*2)
				hiNib := (quad >= 2)

				// Load 2x 16-bit pairs -> 1x packed u32 LDS store per pair (8 u32 stores vs 16 f16 stores!)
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

					kb.StoreSharedU32(smemW, ptrSW, kb.IAdd(dstRowBase, kb.M.ConstantU32(kb.TU32, p)), kb.PackHalf2x16(kb.FMul(dsc, q0), kb.FMul(dsc, q1)))
				}
				kb.SubgroupBarrier()

				kU32Off0 := kb.IAdd(xHalfU32, kb.M.ConstantU32(kb.TU32, quad*16))
				kU32Off1 := kb.IAdd(kU32Off0, kb.C8)
				ptrB0 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSX, ptrB0, smemX, kU32Off0)
				ptrB1 := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSX, ptrB1, smemX, kU32Off1)

				matA0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA0, ptrA0, cRowMajor, c18)
				matB0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB0, ptrB0, cColMajor, c130)
				curC := kb.M.NewID()
				kb.M.Op(OpLoad, tMatC, curC, vAccC)
				midC := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, midC, matA0, matB0, curC)

				matA1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA1, ptrA1, cRowMajor, c18)
				matB1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB1, ptrB1, cColMajor, c130)
				nxtC := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxtC, matA1, matB1, midC)
				kb.M.Op(OpStore, vAccC, nxtC)
				kb.SubgroupBarrier()
			}
		})
		kb.WorkgroupBarrier()
	})

	// Direct RDNA4 OpCompositeExtract epilogue (ZERO smemC!)
	tCol := kb.BitAnd(lane, c15)
	rmBase := kb.IAdd(subRowBase, kb.Shl(kb.Shr(lane, kb.C4), kb.C3))
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, tMatC, finalC, vAccC)
	kb.If(kb.ULt(tCol, batchT), func() {
		tOff := kb.IMul(tCol, rows)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			rOut := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
			kb.If(kb.ULt(rOut, rows), func() {
				val := kb.FMul(kb.Extract(kb.TF32, finalC, eIdx), scale)
				yIdx := kb.IAdd(tOff, rOut)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
				}, func() {
					kb.StoreF32(yBuf, yIdx, val)
				})
			})
		}
	})
	return kb.EndMain()
}


// MatVecQ8_0_SoA_CoopFP16V3Shader is a 4-way In-WG Split-K Wave32 16x16x16 FP16->FP32 CoopMatrix MMVQ
// for Q8_0 Row-SoA weights across ANY BatchT in 1..16!
// Designed specifically for COLD GDDR6 live decode across 48 layers:
//   - 16 rows/WG (Grid = ceil(Rows/16)): lights up ALL 64 CUs even on 1024-row matrices (64 WGs vs 32 WGs in V2)!
//   - Cooperative shared smemW[16 x 66 u32] (4,224 B): each of the 4 Wave32s loads 4 wave-uniform rows x 128 cols
//     (exact 128-byte full cache-line per row, SGPR row pointers -> low VGPR, 4x512B full-line burst in flight!).
//   - Only 8,448 B LDS total (smemX 4,224 B + smemW 4,224 B; smemX reused for 4-wave reduction)!
//   - All 4 Wave32s then split K=128 (32 cols = 2 WMMA ops each) across the shared 16x128 tile and reduce in LDS.
// Grid = (ceil(Rows/16), 1, 1), local_size_x = 128.
func MatVecQ8_0_SoA_CoopFP16V3Shader() []uint32 {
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
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c66 := kb.M.ConstantU32(kb.TU32, 66) // 66 u32s = 132 f16s (bank-conflict free stride for K=128!)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS: smemX (16*66 u32 = 4,224 B, reused for 3*256 f32 reduction) + smemW (16*66 u32 = 4,224 B) = 8,448 B total!
	smemX, ptrSX := kb.DeclareWorkgroupU32(16 * 66)
	smemW, ptrSW := kb.DeclareWorkgroupU32(16 * 66)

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
	subID := kb.Shr(lid, kb.C5) // 0..3

	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))
	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	wgRowBase := kb.Shl(wgX, kb.C4) // wgX * 16

	// Coalesced smemX loader: 128 threads = 16 tokens x 8 threads/token (each loads 4 Vec4F32 = 16 floats = 8 u32s!)
	tLd := kb.Shr(lid, kb.C3)    // 0..15
	kLd := kb.BitAnd(lid, kb.C7) // 0..7
	tOk := kb.ULt(tLd, batchT)
	tSafe := kb.Select(kb.TU32, tOk, tLd, kb.C0)
	xLdBaseV4 := kb.IAdd(kb.IMul(tSafe, colsV4), kb.Shl(kLd, kb.C2)) // kLd * 4 vec4 = kLd * 16 floats
	sxLdBase := kb.IAdd(kb.IMul(tLd, c66), kb.Shl(kLd, kb.C3))       // tLd * 66 + kLd * 8 u32s

	// Wave-uniform cooperative smemW loader: Wave subID loads rows (wgRowBase + subID*4 + 0..3), all 32 lanes = 128B full cache line!
	bOff := kb.Shr(lane, kb.C3)  // 0..3 Q8_0 block offset
	lane2 := kb.Shl(lane, kb.C1) // 0, 2, ..., 62 u32 offset within 66-u32 row
	waveRowLocal0 := kb.Shl(subID, kb.C2)
	waveRow0 := kb.IAdd(wgRowBase, waveRowLocal0)
	dstW0 := kb.IAdd(kb.IMul(waveRowLocal0, c66), lane2)

	// Wave-uniform (SGPR!) row pointers for this wave's 4 rows!
	var rowIn [4]uint32
	var scalesBuf [4]uint32
	var qsU32Buf [4]uint32
	for u := uint32(0); u < 4; u++ {
		row := kb.IAdd(waveRow0, kb.M.ConstantU32(kb.TU32, u))
		rowIn[u] = kb.ULt(row, rows)
		rSafe := kb.Select(kb.TU32, rowIn[u], row, kb.C0)
		rAddr := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe), rowBytes))
		scalesBuf[u] = kb.U64ToBuf(kb.PtrBufU16, rAddr)
		qsU32Buf[u] = kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rAddr, scaleBytes))
	}

	// Each wave subID computes K-slice [subID*32 .. subID*32+31] = u32 offsets [subID*16 .. subID*16+15]!
	kSubOff := kb.Shl(subID, kb.C4)
	ptrA0 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSW, ptrA0, smemW, kSubOff)
	ptrA1 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSW, ptrA1, smemW, kb.IAdd(kSubOff, kb.C8))

	ptrB0 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSX, ptrB0, smemX, kSubOff)
	ptrB1 := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSX, ptrB1, smemX, kb.IAdd(kSubOff, kb.C8))

	// Main K loop: 4 Q8_0 blocks (128 cols) per iteration!
	kb.ForU32DontUnroll(kb.C0, nb, kb.C4, func(b0 uint32) {
		// 1. Load X[0..batchT-1, b0*32..b0*32+127] via 4 coalesced 128-bit LoadVec4F32; zero-pad inactive tokens with 0 global loads!
		kb.IfElse(tOk, func() {
			xBaseV4 := kb.IAdd(xLdBaseV4, kb.Shl(b0, kb.C3)) // b0*32/4 = b0*8
			for j := uint32(0); j < 4; j++ {
				v := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, j)))
				p0 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 0), kb.Extract(kb.TF32, v, 1))
				p1 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 2), kb.Extract(kb.TF32, v, 3))
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2)), p0)
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2+1)), p1)
			}
		}, func() {
			for j := uint32(0); j < 8; j++ {
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j)), kb.C0)
			}
		})

		// 2. Cooperatively load 16 rows x 128 cols via nontemporal LoadU32NT (keeps X hot in vL1$!)
		qIdx := kb.IAdd(kb.Shl(b0, kb.C3), lane)
		scIdx := kb.IAdd(b0, bOff)
		var dVal [4]uint32
		var qVal [4]uint32
		for u := uint32(0); u < 4; u++ {
			dVal[u] = kb.Select(kb.TF32, rowIn[u], kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf[u], scIdx)), kb.CF0)
			qVal[u] = kb.LoadU32NT(qsU32Buf[u], qIdx)
		}
		for u := uint32(0); u < 4; u++ {
			d := dVal[u]
			qWord := qVal[u]
			w0 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8)))
			w1 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8)))
			w2 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8)))
			w3 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8)))
			dst := kb.IAdd(dstW0, kb.M.ConstantU32(kb.TU32, u*66))
			kb.StoreSharedU32(smemW, ptrSW, dst, kb.PackHalf2x16(w0, w1))
			kb.StoreSharedU32(smemW, ptrSW, kb.IAdd(dst, kb.C1), kb.PackHalf2x16(w2, w3))
		}

		kb.WorkgroupBarrier()

		// 3. 2x back-to-back 16x16x16 FP16->FP32 WMMA ops per wave (K-split across 4 waves)!
		curC := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, curC, vAccC)
		matA0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA0, ptrA0, cRowMajor, c66)
		matB0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB0, ptrB0, cColMajor, c66)
		midC := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, midC, matA0, matB0, curC)

		matA1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA1, ptrA1, cRowMajor, c66)
		matB1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB1, ptrB1, cColMajor, c66)
		nxtC := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxtC, matA1, matB1, midC)
		kb.M.Op(OpStore, vAccC, nxtC)

		kb.WorkgroupBarrier()
	})

	// 4. In-WG 4-wave FP32 reduction reusing smemX[0..767] (ZERO extra LDS!) + Direct RDNA4 epilogue!
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, tMatC, finalC, vAccC)
	lane8 := kb.Shl(lane, kb.C3)
	kb.If(kb.INe(subID, kb.C0), func() {
		redBase := kb.IAdd(kb.IMul(kb.ISub(subID, kb.C1), c256), lane8)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			vBits := kb.BitcastU32(kb.Extract(kb.TF32, finalC, eIdx))
			kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(redBase, kb.M.ConstantU32(kb.TU32, eIdx)), vBits)
		}
	})
	kb.WorkgroupBarrier()

	tCol := kb.BitAnd(lane, c15)
	rmBase := kb.IAdd(wgRowBase, kb.Shl(kb.Shr(lane, kb.C4), kb.C3))
	kb.If(kb.LogAnd(kb.IEq(subID, kb.C0), kb.ULt(tCol, batchT)), func() {
		tOff := kb.IMul(tCol, rows)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			row := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
			kb.If(kb.ULt(row, rows), func() {
				cE := kb.M.ConstantU32(kb.TU32, eIdx)
				off0 := kb.IAdd(lane8, cE)
				s0 := kb.Extract(kb.TF32, finalC, eIdx)
				s1 := kb.U32BitsToF32(kb.LoadSharedU32(smemX, ptrSX, off0))
				s2 := kb.U32BitsToF32(kb.LoadSharedU32(smemX, ptrSX, kb.IAdd(off0, c256)))
				s3 := kb.U32BitsToF32(kb.LoadSharedU32(smemX, ptrSX, kb.IAdd(off0, c512)))
				sum := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
				val := kb.FMul(sum, scale)
				yIdx := kb.IAdd(tOff, row)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
				}, func() {
					kb.StoreF32(yBuf, yIdx, val)
				})
			})
		}
	})
	return kb.EndMain()
}

// MatVecQ8_0_SoA_CoopFP16V4Shader upgrades V3 with 256-col (8-block) K-tiling + 64-bit LoadVec2U32NT (256B/row in 1 load!)
// + hoisted smemX zero-padding + 4x back-to-back WMMAs per barrier pair (HALVES WorkgroupBarriers: 40->20 on attnQKV, 64->32 on ssmOut!).
// Requires cols % 256 == 0 (exact for 2560, 4096, 6144, 10240). Grid = (ceil(Rows/16), 1, 1), local_size_x = 128.
func MatVecQ8_0_SoA_CoopFP16V4Shader() []uint32 {
	const localX = 128
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52, 56}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Extension("SPV_KHR_cooperative_matrix")
	kb.M.Capability(CapFloat16)
	kb.M.Capability(CapCooperativeMatrixKHR)

	tF16 := kb.M.TypeFloat(16)
	tVec2U32 := kb.M.TypeVector(kb.TU32, 2)
	tArrVec2U32 := kb.M.TypeRuntimeArray(tVec2U32, 8)
	tBufVec2U32 := kb.M.TypeStruct(tArrVec2U32)
	kb.M.Decorate(tBufVec2U32, DecBlock)
	kb.M.MemberDecorate(tBufVec2U32, 0, DecOffset, 0)
	ptrBufVec2U32 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tBufVec2U32)
	ptrVec2U32 := kb.M.TypePointer(StoragePhysicalStorageBuffer, tVec2U32)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.M.ConstantU32(kb.TU32, 16)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c34 := kb.M.ConstantU32(kb.TU32, 34)
	c130 := kb.M.ConstantU32(kb.TU32, 130) // 128 u32 (256 FP16) + 2 u32 padding
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)

	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS: smemX (16*130 u32 = 8,320 B) + smemW (16*130 u32 = 8,320 B) = 16,640 B total (3 WGs/CU = 12 waves/CU!)
	smemX, ptrSX := kb.DeclareWorkgroupU32(16 * 130)
	smemW, ptrSW := kb.DeclareWorkgroupU32(16 * 130)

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
	subID := kb.Shr(lid, kb.C5) // 0..3

	nb := kb.Shr(cols, kb.C5)
	colsV4 := kb.Shr(cols, kb.C2)
	rowBytes := kb.IMulU64(kb.U32ToU64(nb), kb.U32ToU64(c34))
	scaleBytes := kb.U32ToU64(kb.Shl(nb, kb.C1))
	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	wgRowBase := kb.Shl(wgX, kb.C4) // wgX * 16

	// Coalesced smemX loader: 128 threads = 16 tokens x 8 threads/token (each loads 8 Vec4F32 = 32 floats = 16 u32s!)
	tLd := kb.Shr(lid, kb.C3)    // 0..15
	kLd := kb.BitAnd(lid, kb.C7) // 0..7
	tOk := kb.ULt(tLd, batchT)
	tSafe := kb.Select(kb.TU32, tOk, tLd, kb.C0)
	xLdBaseV4 := kb.IAdd(kb.IMul(tSafe, colsV4), kb.Shl(kLd, kb.C3)) // kLd * 8 vec4 = kLd * 32 floats
	sxLdBase := kb.IAdd(kb.IMul(tLd, c130), kb.Shl(kLd, kb.C4))      // tLd * 130 + kLd * 16 u32s

	// Zero-pad inactive smemX rows ONCE before K-loop (0 LDS waste inside loop!)
	kb.If(kb.UGe(tLd, batchT), func() {
		for j := uint32(0); j < 16; j++ {
			kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j)), kb.C0)
		}
	})

	// Wave-uniform cooperative smemW loader: all 32 lanes read 1 full 256-col row (256B = 32 x uvec2) per LoadVec2U32NT!
	bOff := kb.Shr(lane, kb.C2)  // 0..7 Q8_0 block offset
	lane4 := kb.Shl(lane, kb.C2) // 0, 4, ..., 124 u32 offset within 130-u32 row
	waveRowLocal0 := kb.Shl(subID, kb.C2)
	waveRow0 := kb.IAdd(wgRowBase, waveRowLocal0)
	dstW0 := kb.IAdd(kb.IMul(waveRowLocal0, c130), lane4)

	var rowIn [4]uint32
	var scalesBuf [4]uint32
	var qsV2Buf [4]uint32
	for u := uint32(0); u < 4; u++ {
		row := kb.IAdd(waveRow0, kb.M.ConstantU32(kb.TU32, u))
		rowIn[u] = kb.ULt(row, rows)
		rSafe := kb.Select(kb.TU32, rowIn[u], row, kb.C0)
		rAddr := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(rSafe), rowBytes))
		scalesBuf[u] = kb.U64ToBuf(kb.PtrBufU16, rAddr)
		qsV2Buf[u] = kb.U64ToBuf(ptrBufVec2U32, kb.IAddU64(rAddr, scaleBytes))
	}

	// Each wave subID computes K-slice [subID*64 .. subID*64+63] = u32 offsets [subID*32 .. subID*32+31] (4 WMMAs!)
	kSubOff := kb.Shl(subID, kb.C5)
	var ptrA, ptrB [4]uint32
	for k := uint32(0); k < 4; k++ {
		off := kb.IAdd(kSubOff, kb.M.ConstantU32(kb.TU32, k*8))
		ptrA[k] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSW, ptrA[k], smemW, off)
		ptrB[k] = kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrSX, ptrB[k], smemX, off)
	}

	loadVec2NT := func(buf, idx uint32) uint32 {
		p := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrVec2U32, p, buf, kb.C0, idx)
		v := kb.M.NewID()
		kb.M.Op(OpLoad, tVec2U32, v, p, MemAccessAligned|MemAccessNontemporal, 8)
		return v
	}

	// Main K loop: 8 Q8_0 blocks (256 cols) per iteration!
	kb.ForU32DontUnroll(kb.C0, nb, kb.C8, func(b0 uint32) {
		kb.If(tOk, func() {
			xBaseV4 := kb.IAdd(xLdBaseV4, kb.Shl(b0, kb.C3)) // b0*32/4 = b0*8
			for j := uint32(0); j < 8; j++ {
				v := kb.LoadVec4F32(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, j)))
				p0 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 0), kb.Extract(kb.TF32, v, 1))
				p1 := kb.PackHalf2x16(kb.Extract(kb.TF32, v, 2), kb.Extract(kb.TF32, v, 3))
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2)), p0)
				kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(sxLdBase, kb.M.ConstantU32(kb.TU32, j*2+1)), p1)
			}
		})

		// Issue ALL 4 rows x 256 cols (1,024B/wave) via 4 x 64-bit nontemporal LoadVec2U32NT!
		qIdx := kb.IAdd(kb.Shl(b0, kb.C2), lane) // b0*4 + lane (4 uvec2 = 32 bytes per block!)
		scIdx := kb.IAdd(b0, bOff)
		var dVal [4]uint32
		var qVal [4]uint32
		for u := uint32(0); u < 4; u++ {
			dVal[u] = kb.Select(kb.TF32, rowIn[u], kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf[u], scIdx)), kb.CF0)
			qVal[u] = loadVec2NT(qsV2Buf[u], qIdx)
		}
		for u := uint32(0); u < 4; u++ {
			d := dVal[u]
			qw0 := kb.Extract(kb.TU32, qVal[u], 0)
			qw1 := kb.Extract(kb.TU32, qVal[u], 1)
			dst := kb.IAdd(dstW0, kb.M.ConstantU32(kb.TU32, u*130))
			w0 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C0, kb.C8)))
			w1 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C8, kb.C8)))
			w2 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, kb.C16, kb.C8)))
			w3 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw0, c24, kb.C8)))
			kb.StoreSharedU32(smemW, ptrSW, dst, kb.PackHalf2x16(w0, w1))
			kb.StoreSharedU32(smemW, ptrSW, kb.IAdd(dst, kb.C1), kb.PackHalf2x16(w2, w3))
			w4 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C0, kb.C8)))
			w5 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C8, kb.C8)))
			w6 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, kb.C16, kb.C8)))
			w7 := kb.FMul(d, kb.S32ToF32(kb.BitFieldSExtract(qw1, c24, kb.C8)))
			kb.StoreSharedU32(smemW, ptrSW, kb.IAdd(dst, kb.C2), kb.PackHalf2x16(w4, w5))
			kb.StoreSharedU32(smemW, ptrSW, kb.IAdd(dst, kb.C3), kb.PackHalf2x16(w6, w7))
		}

		kb.WorkgroupBarrier()

		// 4x back-to-back 16x16x16 FP16->FP32 WMMA ops per wave!
		curC := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, curC, vAccC)
		for k := 0; k < 4; k++ {
			matA := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, matA, ptrA[k], cRowMajor, c130)
			matB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, matB, ptrB[k], cColMajor, c130)
			nxtC := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, nxtC, matA, matB, curC)
			curC = nxtC
		}
		kb.M.Op(OpStore, vAccC, curC)

		kb.WorkgroupBarrier()
	})

	// In-WG 4-wave FP32 reduction reusing smemX[0..767] + Direct RDNA4 epilogue!
	finalC := kb.M.NewID()
	kb.M.Op(OpLoad, tMatC, finalC, vAccC)
	lane8 := kb.Shl(lane, kb.C3)
	kb.If(kb.INe(subID, kb.C0), func() {
		redBase := kb.IAdd(kb.IMul(kb.ISub(subID, kb.C1), c256), lane8)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			vBits := kb.BitcastU32(kb.Extract(kb.TF32, finalC, eIdx))
			kb.StoreSharedU32(smemX, ptrSX, kb.IAdd(redBase, kb.M.ConstantU32(kb.TU32, eIdx)), vBits)
		}
	})
	kb.WorkgroupBarrier()

	tCol := kb.BitAnd(lane, c15)
	rmBase := kb.IAdd(wgRowBase, kb.Shl(kb.Shr(lane, kb.C4), kb.C3))
	kb.If(kb.LogAnd(kb.IEq(subID, kb.C0), kb.ULt(tCol, batchT)), func() {
		tOff := kb.IMul(tCol, rows)
		for eIdx := uint32(0); eIdx < 8; eIdx++ {
			row := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
			kb.If(kb.ULt(row, rows), func() {
				cE := kb.M.ConstantU32(kb.TU32, eIdx)
				off0 := kb.IAdd(lane8, cE)
				s0 := kb.Extract(kb.TF32, finalC, eIdx)
				s1 := kb.U32BitsToF32(kb.LoadSharedU32(smemX, ptrSX, off0))
				s2 := kb.U32BitsToF32(kb.LoadSharedU32(smemX, ptrSX, kb.IAdd(off0, c256)))
				s3 := kb.U32BitsToF32(kb.LoadSharedU32(smemX, ptrSX, kb.IAdd(off0, c512)))
				sum := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
				val := kb.FMul(sum, scale)
				yIdx := kb.IAdd(tOff, row)
				kb.IfElse(kb.INe(accum, kb.C0), func() {
					kb.StoreF32(yBuf, yIdx, kb.FAdd(kb.LoadF32(yBuf, yIdx), val))
				}, func() {
					kb.StoreF32(yBuf, yIdx, val)
				})
			})
		}
	})
	return kb.EndMain()
}
