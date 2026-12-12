package spirv

// MegaLayerPushConst is the 24-byte push constant block for Resident Megakernel dispatches.
type MegaLayerPushConst struct {
	DescAddr uint64 // BDA of MegaGDNDesc or MegaQSAHCDesc in DEVICE_LOCAL VRAM
	BarAddr  uint64 // BDA of u32[2] global barrier state in DEVICE_LOCAL VRAM
	NumWGs   uint32 // resident workgroup count (192 on R9700 64-CU = 3 WGs/CU)
	Flags    uint32 // runtime flag override OR'd into desc.LayerFlags (e.g. MegaFlagAddCPUMiss)
}

// Bit flags in MegaGDNDesc.LayerFlags / MegaLayerPushConst.Flags.
const (
	MegaFlagHasPrev    uint32 = 1 << 0
	MegaFlagCopyR      uint32 = 1 << 1
	MegaFlagCommitMode uint32 = 1 << 2
	MegaFlagAddCPUMiss uint32 = 1 << 3
	MegaFlagWriteHostX uint32 = 1 << 4
	MegaFlagWithInj    uint32 = 1 << 5
)

// MegaGDNDesc is the 368-byte (46 x u64) GPU-resident descriptor for one GDN layer's Resident Megakernels
// (MegaGDNPre + GDNRecurrenceBatch + MegaGDNPost: 27 dispatches + 17 CP barriers -> 3 dispatches + 2 CP barriers!).
type MegaGDNDesc struct {
	// 0..18: Scratch & session buffers
	RAddr         uint64 // 0
	RHostAddr     uint64 // 1
	XNAddr        uint64 // 2
	LoAddr        uint64 // 3
	XAddr         uint64 // 4
	XHostAddr     uint64 // 5
	PrevOutAddr   uint64 // 6
	PrevInjAddr   uint64 // 7
	CPUMissAddr   uint64 // 8
	QKVInAddr     uint64 // 9
	QKVOutAddr    uint64 // 10
	ZAddr         uint64 // 11
	AlphaAddr     uint64 // 12
	BetaAddr      uint64 // 13
	GDNOutAddr    uint64 // 14
	RouterAddr    uint64 // 15
	ShGateDotAddr uint64 // 16
	ShHidAddr     uint64 // 17
	ESPFlagAddr   uint64 // 18

	// 19..44: Layer weights & recurrent state
	HCAttnNorm       uint64 // 19
	HCAttnDown       uint64 // 20 (320 x 10240 Q8_0 SoA)
	HCAttnUp         uint64 // 21 (10240 x 320 Q8_0 SoA)
	HCAttnInj        uint64 // 22 (4 x 10240 BF16)
	AttnQKV          uint64 // 23 (10240 x 2560 Q8_0 SoA)
	AttnGate         uint64 // 24 (6144 x 2560 Q6_K)
	SSMAlpha         uint64 // 25 (48 x 2560 BF16)
	SSMBeta          uint64 // 26 (48 x 2560 BF16)
	SSMConv1D        uint64 // 27 ([10240, 4] F32)
	SSMDtBias        uint64 // 28 ([48] F32)
	SSMA             uint64 // 29 ([48] F32)
	SSMNorm          uint64 // 30 ([128] F32)
	SSMOut           uint64 // 31 (2560 x 6144 Q8_0 SoA)
	GDNHistAddr      uint64 // 32 ([3, 10240] F32)
	GDNStateAddr     uint64 // 33 ([48, 128, 128] F32)
	GDNWorkStateAddr uint64 // 34 ([48, 128, 128] F32)
	GDNLogAddr       uint64 // 35 ([T, 48, 257] F32)
	HCFFNNorm        uint64 // 36
	HCFFNDown        uint64 // 37 (320 x 10240 Q8_0 SoA)
	HCFFNUp          uint64 // 38 (10240 x 320 Q8_0 SoA)
	HCFFNInj         uint64 // 39 (4 x 10240 BF16)
	FFNGateInp       uint64 // 40 (512 x 2560 F32)
	FFNGateInpShexp  uint64 // 41 (1 x 2560 F32)
	FFNGateShexp     uint64 // 42 (640 x 2560 Q8_0 SoA)
	FFNUpShexp       uint64 // 43 (640 x 2560 Q8_0 SoA)
	ESPDirAddr       uint64 // 44 ([2560] F32 or 0)

	// 45 (u32[90..91]): scalars
	ESPScaleBits uint32 // u32[90]
	LayerFlags   uint32 // u32[91]
}

// MegaQSAHCDesc is the 176-byte (22 x u64) descriptor for MegaQSAHCShader / MegaQSAFFNPrepShader / output HC.
type MegaQSAHCDesc struct {
	RAddr           uint64 // 0
	XNAddr          uint64 // 1
	LoAddr          uint64 // 2
	XAddr           uint64 // 3
	XHostAddr       uint64 // 4
	PrevOutAddr     uint64 // 5
	PrevInjAddr     uint64 // 6
	CPUMissAddr     uint64 // 7
	ESPFlagAddr     uint64 // 8
	ESPDirAddr      uint64 // 9
	HCNorm          uint64 // 10
	HCDown          uint64 // 11 (320 x 10240 Q8_0 SoA)
	HCUp            uint64 // 12 (10240 x 320 Q8_0 SoA)
	HCInj           uint64 // 13 (4 x 10240 BF16)
	RouterAddr      uint64 // 14 (FFNPrep only)
	ShGateDotAddr   uint64 // 15 (FFNPrep only)
	ShHidAddr       uint64 // 16 (FFNPrep only)
	FFNGateInp      uint64 // 17 (FFNPrep only)
	FFNGateInpShexp uint64 // 18 (FFNPrep only)
	FFNGateShexp    uint64 // 19 (FFNPrep only)
	FFNUpShexp      uint64 // 20 (FFNPrep only)
	ESPScaleBits    uint32 // u32[42]
	LayerFlags      uint32 // u32[43]
}

// --- Shared resident-megakernel building blocks (all local_size_x = 128 = 4 Wave32s/WG, low VGPR / 0 spills!) ---

// emitMegaQ8MatVec computes Y[t, row] = W_q8_soa[row] . X[t] using 4 rows/WG across all NumWGs resident workgroups.
func emitMegaQ8MatVec(kb *KernelBuilder, wAddr, xAddr, yAddr uint32, rows, cols uint32, batchT int, wg, numWGs, subID, lane uint32) {
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	cRows := kb.M.ConstantU32(kb.TU32, rows)
	nb := kb.M.ConstantU32(kb.TU32, cols/32)
	colsV4 := kb.M.ConstantU32(kb.TU32, cols/4)
	rowBytes := kb.M.ConstantU64(kb.TU64, uint64(cols/32)*34)
	scaleBytes := kb.M.ConstantU64(kb.TU64, uint64(cols/32)*2)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	bLane := kb.Shr(lane, kb.C3)    // 0..3
	wInBlk := kb.BitAnd(lane, kb.C7) // 0..7

	startRow := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	stride := kb.Shl(numWGs, kb.C2)

	kb.ForU32(startRow, cRows, stride, func(row uint32) {
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
		qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumN(bLane, nb, kb.C4, initAccs, func(b uint32, accs []uint32) []uint32 {
			d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b))
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			qWord := kb.LoadU32(qsU32Buf, idx)
			q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
			q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
			q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
			q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32NP(xV4Buf, xIdx)
				bs := kb.FMul(q0, kb.Extract(kb.TF32, xv, 0))
				bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
				bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
				bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
				outAccs[t] = kb.FMA(d, bs, accs[t])
			}
			return outAccs
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*rows))
				}
				kb.StoreF32NP(yBuf, yIdx, sum)
			})
		}
	})
}

// emitMegaQ8SmallRows computes small-row high-K Q8_0 SoA matrices (hc_*_down [320 x 10240]) using
// multi-row-per-WG (2 rows/WG across 160 WGs for T=1; 4 rows/WG across 80 WGs for T>=2) + fused SiLU(x * 0.25) epilogue!
// Eliminates Wave-2 tail AND cuts scXN (160 KB at T=4 > 32 KB vL1$) global reads by 2x-4x while staying 0-ULP bit-exact!
func emitMegaQ8SmallRows(kb *KernelBuilder, wAddr, xAddr, yAddr uint32, rows, cols uint32, batchT int, wg, wgCount, lid, subID, lane uint32, smemF32, ptrSmemF32 uint32, postSiLUDiv4 bool) {
	rowsPerWG := 2
	if batchT >= 2 && rows%4 == 0 {
		rowsPerWG = 4
	}
	activeWGs := rows / uint32(rowsPerWG)
	cActiveWGs := kb.M.ConstantU32(kb.TU32, activeWGs)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	nb := kb.M.ConstantU32(kb.TU32, cols/32)
	colsV4 := kb.M.ConstantU32(kb.TU32, cols/4)
	rowBytes := kb.M.ConstantU64(kb.TU64, uint64(cols/32)*34)
	scaleBytes := kb.M.ConstantU64(kb.TU64, uint64(cols/32)*2)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	bStart := kb.Shr(lid, kb.C3)    // 0..15
	wInBlk := kb.BitAnd(lid, kb.C7) // 0..7

	kb.If(kb.ULt(wg, cActiveWGs), func() {
		scalesBufs := make([]uint32, rowsPerWG)
		qsU32Bufs := make([]uint32, rowsPerWG)
		rowIDs := make([]uint32, rowsPerWG)
		for r := 0; r < rowsPerWG; r++ {
			row := wg
			if r > 0 {
				row = kb.IAdd(wg, kb.M.ConstantU32(kb.TU32, uint32(r)*activeWGs))
			}
			rowIDs[r] = row
			rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			scalesBufs[r] = kb.U64ToBuf(kb.PtrBufU16, rowBase)
			qsU32Bufs[r] = kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))
		}

		initAccs := make([]uint32, rowsPerWG*batchT)
		for i := range initAccs {
			initAccs[i] = kb.CF0
		}
		partials := kb.ForU32AccumNDontUnroll(bStart, nb, kb.C16, initAccs, func(b uint32, accs []uint32) []uint32 {
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			// Load xv[0..batchT-1] ONCE into registers and reuse across all rowsPerWG rows!
			x0 := make([]uint32, batchT)
			x1 := make([]uint32, batchT)
			x2 := make([]uint32, batchT)
			x3 := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32NP(xV4Buf, xIdx)
				x0[t] = kb.Extract(kb.TF32, xv, 0)
				x1[t] = kb.Extract(kb.TF32, xv, 1)
				x2[t] = kb.Extract(kb.TF32, xv, 2)
				x3[t] = kb.Extract(kb.TF32, xv, 3)
			}

			outAccs := make([]uint32, rowsPerWG*batchT)
			for r := 0; r < rowsPerWG; r++ {
				d := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBufs[r], b))
				qWord := kb.LoadU32(qsU32Bufs[r], idx)
				q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
				q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
				q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
				q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

				for t := 0; t < batchT; t++ {
					bs := kb.FMul(q0, x0[t])
					bs = kb.FMA(q1, x1[t], bs)
					bs = kb.FMA(q2, x2[t], bs)
					bs = kb.FMA(q3, x3[t], bs)
					outAccs[r*batchT+t] = kb.FMA(d, bs, accs[r*batchT+t])
				}
			}
			return outAccs
		})

		for r := 0; r < rowsPerWG; r++ {
			for t := 0; t < batchT; t++ {
				subS := kb.SubgroupFAdd(partials[r*batchT+t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemF32, ptrSmemF32, kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t*4)), subID), subS)
				})
			}
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				for t := 0; t < batchT; t++ {
					base := uint32(t * 4)
					s0 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base))
					s1 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base+1))
					s2 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base+2))
					s3 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base+3))
					tot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
					if postSiLUDiv4 {
						tot = kb.SiLU(kb.FMul(tot, kb.CFQuarter))
					}
					yIdx := rowIDs[r]
					if t > 0 {
						yIdx = kb.IAdd(yIdx, kb.M.ConstantU32(kb.TU32, uint32(t)*rows))
					}
					kb.StoreF32NP(yBuf, yIdx, tot)
				}
			})
			kb.WorkgroupBarrier()
		}
	})
}

// emitMegaBF16MatVec computes Y[t, row] = W_bf16[row] . X[t] using 1 WG (4 Wave32s = 128 threads) per row.
func emitMegaBF16MatVec(kb *KernelBuilder, wAddr, xAddr, yAddr uint32, rows, cols uint32, batchT int, wg, wgStart, wgCount, lid, subID, lane uint32, smemF32, ptrSmemF32 uint32) {
	cRows := kb.M.ConstantU32(kb.TU32, rows)
	colsV4 := kb.M.ConstantU32(kb.TU32, cols/4)
	rowBytes := kb.M.ConstantU64(kb.TU64, uint64(cols)*2)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)

	relWG := kb.ISub(wg, wgStart)
	kb.If(kb.LogAnd(kb.UGe(wg, wgStart), kb.ULt(relWG, wgCount)), func() {
		kb.ForU32(relWG, cRows, wgCount, func(row uint32) {
			rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			wU32 := kb.U64ToBuf(kb.PtrBufU32, rowBase)

			initAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				initAccs[t] = kb.CF0
			}
			partials := kb.ForU32AccumN(lid, colsV4, c128, initAccs, func(v4Idx uint32, accs []uint32) []uint32 {
				wIdx := kb.Shl(v4Idx, kb.C1)
				w01 := kb.LoadU32(wU32, wIdx)
				w23 := kb.LoadU32(wU32, kb.IAdd(wIdx, kb.C1))
				f0 := kb.UnpackBF16Low(kb.BitAnd(w01, cFFFF))
				f1 := kb.UnpackBF16Low(kb.Shr(w01, kb.C16))
				f2 := kb.UnpackBF16Low(kb.BitAnd(w23, cFFFF))
				f3 := kb.UnpackBF16Low(kb.Shr(w23, kb.C16))

				outAccs := make([]uint32, batchT)
				for t := 0; t < batchT; t++ {
					xIdx := v4Idx
					if t > 0 {
						xIdx = kb.IAdd(v4Idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
					}
					xv := kb.LoadVec4F32NP(xV4Buf, xIdx)
					a := kb.FMA(f0, kb.Extract(kb.TF32, xv, 0), accs[t])
					a = kb.FMA(f1, kb.Extract(kb.TF32, xv, 1), a)
					a = kb.FMA(f2, kb.Extract(kb.TF32, xv, 2), a)
					outAccs[t] = kb.FMA(f3, kb.Extract(kb.TF32, xv, 3), a)
				}
				return outAccs
			})
			for t := 0; t < batchT; t++ {
				subS := kb.SubgroupFAdd(partials[t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemF32, ptrSmemF32, kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t*4)), subID), subS)
				})
			}
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(lid, kb.C0), func() {
				for t := 0; t < batchT; t++ {
					base := uint32(t * 4)
					s0 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base))
					s1 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base+1))
					s2 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base+2))
					s3 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.M.ConstantU32(kb.TU32, base+3))
					tot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
					yIdx := row
					if t > 0 {
						yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*rows))
					}
					kb.StoreF32NP(yBuf, yIdx, tot)
				}
			})
			kb.WorkgroupBarrier()
		})
	})
}

// emitMegaQ6KMatVec computes Y[t, row] = W_q6k[row] . X[t] using LDS-staged coalesced 2-block loads across all resident WGs.
func emitMegaQ6KMatVec(kb *KernelBuilder, wAddr, xAddr, yAddr uint32, rows, cols uint32, batchT int, wg, numWGs, subID, lane uint32, smemW, ptrSmemW uint32) {
	cRows := kb.M.ConstantU32(kb.TU32, rows)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c105 := kb.M.ConstantU32(kb.TU32, 105)
	c108 := kb.M.ConstantU32(kb.TU32, 108)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c210 := kb.M.ConstantU32(kb.TU32, 210)
	c52 := kb.M.ConstantU32(kb.TU32, 52)
	c104 := kb.M.ConstantU32(kb.TU32, 104)
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c0F := kb.M.ConstantU32(kb.TU32, 0x0F)
	cFFFF := kb.M.ConstantU32(kb.TU32, 0xFFFF)
	cf32 := kb.M.ConstantF32(kb.TF32, 32.0)

	nb := cols / 256
	nPairs := kb.M.ConstantU32(kb.TU32, nb/2)
	rowBytes := kb.M.ConstantU64(kb.TU64, uint64(nb)*210)
	colsV4 := kb.M.ConstantU32(kb.TU32, cols/4)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	subBase := kb.IMul(subID, c108)

	bLane := kb.Shr(lane, kb.C4)
	isOdd := kb.INe(bLane, kb.C0)
	half := kb.BitAnd(kb.Shr(lane, kb.C3), kb.C1)
	g4 := kb.BitAnd(lane, kb.C7)
	is := kb.Shr(g4, kb.C2)
	qlByteOff := kb.IAdd(kb.Shl(half, kb.C6), kb.Shl(g4, kb.C2))
	qhByteOff := kb.IAdd(c128, kb.IAdd(kb.Shl(half, kb.C5), kb.Shl(g4, kb.C2)))
	scByteOff := kb.IAdd(c192, kb.IAdd(kb.Shl(half, kb.C3), is))
	xV4Half := kb.IAdd(kb.Shl(half, kb.C5), g4)

	readPairU32 := func(byteOff uint32) uint32 {
		effByte := kb.IAdd(kb.IMul(bLane, c210), byteOff)
		wIdx := kb.IAdd(subBase, kb.Shr(effByte, kb.C2))
		w0 := kb.LoadSharedU32(smemW, ptrSmemW, wIdx)
		w1 := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(wIdx, kb.C1))
		oddVal := kb.BitOr(kb.Shr(w0, kb.C16), kb.Shl(w1, kb.C16))
		return kb.Select(kb.TU32, isOdd, oddVal, w0)
	}
	readPairS8F32 := func(byteOff uint32) uint32 {
		effByte := kb.IAdd(kb.IMul(bLane, c210), byteOff)
		w := kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.Shr(effByte, kb.C2)))
		bitOff := kb.Shl(kb.BitAnd(effByte, kb.C3), kb.C3)
		return kb.S32ToF32(kb.BitFieldSExtract(w, bitOff, kb.C8))
	}

	startRow := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	stride := kb.Shl(numWGs, kb.C2)

	kb.ForU32(startRow, cRows, stride, func(row uint32) {
		rowBase := kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
		wRowU32 := kb.U64ToBuf(kb.PtrBufU32, rowBase)

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumN(kb.C0, nPairs, kb.C1, initAccs, func(p uint32, accs []uint32) []uint32 {
			pBase := kb.IMul(p, c105)
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, lane), kb.LoadU32(wRowU32, kb.IAdd(pBase, lane)))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, kb.C32)), kb.LoadU32(wRowU32, kb.IAdd(pBase, kb.IAdd(lane, kb.C32))))
			kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, c64)), kb.LoadU32(wRowU32, kb.IAdd(pBase, kb.IAdd(lane, c64))))
			kb.If(kb.ULt(lane, c9), func() {
				kb.StoreSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, kb.IAdd(lane, c96)), kb.LoadU32(wRowU32, kb.IAdd(pBase, kb.IAdd(lane, c96))))
			})
			kb.SubgroupBarrier()

			dEven := kb.BitAnd(kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, c52)), cFFFF)
			dOdd := kb.Shr(kb.LoadSharedU32(smemW, ptrSmemW, kb.IAdd(subBase, c104)), kb.C16)
			d := kb.UnpackFP16Low(kb.Select(kb.TU32, isOdd, dOdd, dEven))

			sc0 := kb.FMul(d, readPairS8F32(scByteOff))
			sc2 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C2)))
			sc4 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C4)))
			sc6 := kb.FMul(d, readPairS8F32(kb.IAdd(scByteOff, kb.C6)))

			ql0W := readPairU32(qlByteOff)
			ql32W := readPairU32(kb.IAdd(qlByteOff, kb.C32))
			qhW := readPairU32(qhByteOff)

			var q1, q2, q3, q4 [4]uint32
			for k := uint32(0); k < 4; k++ {
				sh := kb.M.ConstantU32(kb.TU32, k*8)
				ql0 := kb.BitFieldUExtract(ql0W, sh, kb.C8)
				ql32 := kb.BitFieldUExtract(ql32W, sh, kb.C8)
				qhB := kb.BitFieldUExtract(qhW, sh, kb.C8)
				q1[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql0, c0F), kb.Shl(kb.BitAnd(qhB, kb.C3), kb.C4))), cf32)
				q2[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.BitAnd(ql32, c0F), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C2), kb.C3), kb.C4))), cf32)
				q3[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql0, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C4), kb.C3), kb.C4))), cf32)
				q4[k] = kb.FSub(kb.U32ToF32(kb.BitOr(kb.Shr(ql32, kb.C4), kb.Shl(kb.BitAnd(kb.Shr(qhB, kb.C6), kb.C3), kb.C4))), cf32)
			}

			b := kb.IAdd(kb.Shl(p, kb.C1), bLane)
			xBlockV4 := kb.IAdd(kb.Shl(b, kb.C6), xV4Half)

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xBaseV4 := xBlockV4
				if t > 0 {
					xBaseV4 = kb.IAdd(xBlockV4, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv0 := kb.LoadVec4F32NP(xV4Buf, xBaseV4)
				xv2 := kb.LoadVec4F32NP(xV4Buf, kb.IAdd(xBaseV4, kb.C8))
				xv4 := kb.LoadVec4F32NP(xV4Buf, kb.IAdd(xBaseV4, kb.C16))
				xv6 := kb.LoadVec4F32NP(xV4Buf, kb.IAdd(xBaseV4, kb.M.ConstantU32(kb.TU32, 24)))

				var s0, s2, s4, s6 uint32 = kb.CF0, kb.CF0, kb.CF0, kb.CF0
				for k := uint32(0); k < 4; k++ {
					s0 = kb.FMA(q1[k], kb.Extract(kb.TF32, xv0, k), s0)
					s2 = kb.FMA(q2[k], kb.Extract(kb.TF32, xv2, k), s2)
					s4 = kb.FMA(q3[k], kb.Extract(kb.TF32, xv4, k), s4)
					s6 = kb.FMA(q4[k], kb.Extract(kb.TF32, xv6, k), s6)
				}
				acc := kb.FMA(sc0, s0, accs[t])
				acc = kb.FMA(sc2, s2, acc)
				acc = kb.FMA(sc4, s4, acc)
				outAccs[t] = kb.FMA(sc6, s6, acc)
			}
			return outAccs
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*rows))
				}
				kb.StoreF32NP(yBuf, yIdx, sum)
			})
		}
	})
}

// emitMegaHCWriteNorm runs HCWriteNorm (optional PrevOut*2*sigmoid(PrevInj*0.25) flush, optional ESP, RMSNorm -> XN)
// using 4*batchT WGs (wg = tok*4 + c).
func emitMegaHCWriteNorm(kb *KernelBuilder, rAddr, xnAddr, nwAddr, prevOutAddr, prevInjAddr, espDirAddr, espFlagAddr, espScale, hasPrev uint32, batchT int, wg, lid, subID, lane uint32, smemF32, ptrSmemF32 uint32) {
	cStreams := kb.M.ConstantU32(kb.TU32, uint32(4*batchT))
	kb.If(kb.ULt(wg, cStreams), func() {
		tok := kb.Shr(wg, kb.C2)
		c := kb.BitAnd(wg, kb.C3)

		rBuf := kb.U64ToBuf(kb.PtrBufF32, rAddr)
		xnBuf := kb.U64ToBuf(kb.PtrBufF32, xnAddr)
		nwBuf := kb.U64ToBuf(kb.PtrBufF32, nwAddr)
		prevOutBuf := kb.U64ToBuf(kb.PtrBufF32, prevOutAddr)
		prevInjBuf := kb.U64ToBuf(kb.PtrBufF32, prevInjAddr)
		espBuf := kb.U64ToBuf(kb.PtrBufF32, espDirAddr)

		cD := kb.M.ConstantU32(kb.TU32, 2560)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		cHCD := kb.M.ConstantU32(kb.TU32, 10240)
		cf2 := kb.M.ConstantF32(kb.TF32, 2.0)
		cfD := kb.M.ConstantF32(kb.TF32, 2560.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

		nwOff := kb.IMul(c, cD)
		tokROff := kb.IAdd(kb.IMul(tok, cHCD), nwOff)
		tokPOff := kb.IMul(tok, cD)
		tokInjIdx := kb.IAdd(kb.Shl(tok, kb.C2), c)

		wgSum := func(val uint32) uint32 {
			s := kb.SubgroupFAdd(val)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemF32, ptrSmemF32, subID, s) })
			kb.WorkgroupBarrier()
			s0 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.C0)
			s1 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.C1)
			s2 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.C2)
			s3 := kb.LoadSharedF32(smemF32, ptrSmemF32, kb.C3)
			tot := kb.FAdd(kb.FAdd(s0, s1), kb.FAdd(s2, s3))
			kb.WorkgroupBarrier()
			return tot
		}

		kb.If(kb.INe(hasPrev, kb.C0), func() {
			inj := kb.LoadF32NP(prevInjBuf, tokInjIdx)
			sc := kb.FMul(cf2, kb.Sigmoid(kb.FMul(inj, kb.CFQuarter)))
			kb.ForU32(lid, cD, c128, func(d uint32) {
				idx := kb.IAdd(tokROff, d)
				rv := kb.LoadF32NP(rBuf, idx)
				pv := kb.LoadF32NP(prevOutBuf, kb.IAdd(tokPOff, d))
				kb.StoreF32NP(rBuf, idx, kb.FMA(pv, sc, rv))
			})
		})

		kb.If(kb.INe(kb.F32ToU32Bits(espScale), kb.C0), func() {
			espFlag := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, espFlagAddr), kb.C0)
			kb.If(kb.INe(espFlag, kb.C0), func() {
				partDot := kb.ForU32Accum(lid, cD, c128, kb.CF0, func(d, acc uint32) uint32 {
					rv := kb.LoadF32NP(rBuf, kb.IAdd(tokROff, d))
					vv := kb.LoadF32(espBuf, d)
					return kb.FMA(rv, vv, acc)
				})
				dot := wgSum(partDot)
				projCoeff := kb.FMul(espScale, dot)
				addCoeff := kb.FSub(kb.CF0, espScale)
				coeff := kb.Select(kb.TF32, kb.IEq(espFlag, kb.C2), addCoeff, projCoeff)
				kb.ForU32(lid, cD, c128, func(d uint32) {
					idx := kb.IAdd(tokROff, d)
					rv := kb.LoadF32NP(rBuf, idx)
					vv := kb.LoadF32(espBuf, d)
					kb.StoreF32NP(rBuf, idx, kb.FSub(rv, kb.FMul(coeff, vv)))
				})
			})
		})

		partSq := kb.ForU32Accum(lid, cD, c128, kb.CF0, func(d, acc uint32) uint32 {
			rv := kb.LoadF32NP(rBuf, kb.IAdd(tokROff, d))
			return kb.FMA(rv, rv, acc)
		})
		sumSq := wgSum(partSq)
		rs := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(sumSq, cfD), cfEps)))
		kb.ForU32(lid, cD, c128, func(d uint32) {
			idx := kb.IAdd(tokROff, d)
			rv := kb.LoadF32NP(rBuf, idx)
			wv := kb.LoadF32(nwBuf, kb.IAdd(nwOff, d))
			kb.StoreF32NP(xnBuf, idx, kb.FMul(kb.FMul(rv, wv), rs))
		})
	})
}

// emitMegaHCUpMixLDS stages lo[0..batchT*320-1] into 5 KB LDS (ds_read_b128!) and fuses
// hc_*_up (10240 x 320 Q8_0 SoA) + HCMixUp directly into X[t, d] (and optionally XHost[t, d]),
// performing xnBuf loads & Sigmoid ONLY on lane 0 (eliminating 97% of xnBuf reads & Sigmoid ops!).
func emitMegaHCUpMixLDS(kb *KernelBuilder, wUpAddr, loAddr, xnAddr, xAddr, xHostAddr uint32, writeHostX bool, batchT int, wg, numWGs, lid, subID, lane uint32, smemV4, ptrSV4 uint32, vMix []uint32) {
	const D = 2560
	const K = 320
	cD := kb.M.ConstantU32(kb.TU32, D)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	nb := kb.M.ConstantU32(kb.TU32, K/32)
	colsV4 := kb.M.ConstantU32(kb.TU32, K/4)
	totalLoV4 := kb.M.ConstantU32(kb.TU32, uint32(batchT*(K/4)))
	rowBytes := kb.M.ConstantU64(kb.TU64, uint64(K/32)*34)
	scaleBytes := kb.M.ConstantU64(kb.TU64, uint64(K/32)*2)

	loV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, loAddr)
	xnBuf := kb.U64ToBuf(kb.PtrBufF32, xnAddr)
	xBuf := kb.U64ToBuf(kb.PtrBufF32, xAddr)
	var xHostBuf uint32
	if writeHostX {
		xHostBuf = kb.U64ToBuf(kb.PtrBufF32, xHostAddr)
	}

	// Cooperatively stage entire lo[batchT, 320] (1.28..5.12 KB) into LDS ONCE per WG!
	kb.ForU32(lid, totalLoV4, c128, func(i uint32) {
		kb.StoreSharedVec4F32(smemV4, ptrSV4, i, kb.LoadVec4F32NP(loV4Buf, i))
	})
	kb.WorkgroupBarrier()

	bLane := kb.Shr(lane, kb.C3)    // 0..3
	wInBlk := kb.BitAnd(lane, kb.C7) // 0..7

	startD := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	stride := kb.Shl(numWGs, kb.C2)

	kb.ForU32(startD, cD, stride, func(d uint32) {
		for t := 0; t < batchT; t++ {
			kb.M.Op(OpStore, vMix[t], kb.CF0)
		}
		kb.ForU32(kb.C0, kb.C4, kb.C1, func(c uint32) {
			cOff := kb.IMul(c, cD)
			row := kb.IAdd(cOff, d)
			rowBase := kb.IAddU64(wUpAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
			qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))

			initAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				initAccs[t] = kb.CF0
			}
			partials := kb.ForU32AccumNDontUnroll(bLane, nb, kb.C4, initAccs, func(b uint32, accs []uint32) []uint32 {
				sc := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b))
				idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
				qWord := kb.LoadU32(qsU32Buf, idx)
				q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
				q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
				q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
				q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

				outAccs := make([]uint32, batchT)
				for t := 0; t < batchT; t++ {
					xIdx := idx
					if t > 0 {
						xIdx = kb.IAdd(idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
					}
					xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, xIdx)
					bs := kb.FMul(q0, kb.Extract(kb.TF32, xv, 0))
					bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
					bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
					bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
					outAccs[t] = kb.FMA(sc, bs, accs[t])
				}
				return outAccs
			})
			for t := 0; t < batchT; t++ {
				upVal := kb.SubgroupFAdd(partials[t])
				kb.If(kb.IEq(lane, kb.C0), func() {
					xnIdx := kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t)*10240), row)
					xnVal := kb.LoadF32NP(xnBuf, xnIdx)
					cur := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, cur, vMix[t])
					kb.M.Op(OpStore, vMix[t], kb.FMA(xnVal, kb.Sigmoid(upVal), cur))
				})
			}
		})
		kb.If(kb.IEq(lane, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				xIdx := d
				if t > 0 {
					xIdx = kb.IAdd(d, kb.M.ConstantU32(kb.TU32, uint32(t)*D))
				}
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vMix[t])
				res := kb.FMul(cur, kb.CFQuarter)
				kb.StoreF32NP(xBuf, xIdx, res)
				if writeHostX {
					kb.StoreF32NP(xHostBuf, xIdx, res)
				}
			}
		})
	})
}

// emitMegaRouterAndSharedTiled runs Router (512x2560 F32 + ShDot 1x2560 F32 on WGs 0..127) AND
// FUSED SharedGate + SharedUp + SwiGLU (640x2560 Q8_0 SoA on WGs 128..191) SIMULTANEOUSLY across all 192 WGs!
// Reuses smemV4 (4 KB K-tile of 256 floats x batchT tokens) -> cuts scX global reads 6x (46.1 MB -> 7.68 MB)!
func emitMegaRouterAndSharedTiled(kb *KernelBuilder, xAddr, wRouterAddr, routerOutAddr, wShDotAddr, shDotOutAddr, wShGateAddr, wShUpAddr, shHidOutAddr uint32, batchT int, wg, lid, subID, lane uint32, smemV4, ptrSV4 uint32, vShAcc []uint32) {
	const D = 2560
	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c63 := kb.M.ConstantU32(kb.TU32, 63)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c192 := kb.M.ConstantU32(kb.TU32, 192)
	colsV4 := kb.M.ConstantU32(kb.TU32, D/4)
	tileV4Total := kb.M.ConstantU32(kb.TU32, uint32(batchT*64))
	rowBytesF32 := kb.M.ConstantU64(kb.TU64, uint64(D)*4)
	rowBytesQ8 := kb.M.ConstantU64(kb.TU64, uint64(D/32)*34)
	scaleBytesQ8 := kb.M.ConstantU64(kb.TU64, uint64(D/32)*2)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	routerBuf := kb.U64ToBuf(kb.PtrBufF32, routerOutAddr)
	shDotBuf := kb.U64ToBuf(kb.PtrBufF32, shDotOutAddr)
	shHidBuf := kb.U64ToBuf(kb.PtrBufF32, shHidOutAddr)

	loadTileX := func(tileBaseV4 uint32) {
		kb.ForU32(lid, tileV4Total, c128, func(idx uint32) {
			t := kb.Shr(idx, kb.C6)
			j := kb.BitAnd(idx, c63)
			gIdx := kb.IAdd(kb.IAdd(kb.IMul(t, colsV4), tileBaseV4), j)
			kb.StoreSharedVec4F32(smemV4, ptrSV4, idx, kb.LoadVec4F32NP(xV4Buf, gIdx))
		})
		kb.WorkgroupBarrier()
	}

	// Half A: WGs 0..127 -> 512 waves = EXACTLY 512 Router rows (1 row/wave, 41 KB/WG) + ShDot on (wg=0, subID=0)!
	kb.IfElse(kb.ULt(wg, c128), func() {
		row := kb.IAdd(kb.Shl(wg, kb.C2), subID)
		wV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, kb.IAddU64(wRouterAddr, kb.IMulU64(kb.U32ToU64(row), rowBytesF32)))
		wShV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, wShDotAddr)
		isShWave := kb.IEq(row, kb.C0)

		for t := 0; t < batchT; t++ {
			kb.M.Op(OpStore, vShAcc[t], kb.CF0)
		}
		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumNDontUnroll(kb.C0, c10, kb.C1, initAccs, func(tile uint32, accs []uint32) []uint32 {
			tileBaseV4 := kb.Shl(tile, kb.C6) // tile * 64 vec4s = tile * 256 floats
			loadTileX(tileBaseV4)

			curAccs := make([]uint32, batchT)
			copy(curAccs, accs)
			for half := uint32(0); half < 2; half++ {
				locV4 := lane
				if half == 1 {
					locV4 = kb.IAdd(lane, kb.C32)
				}
				wv := kb.LoadVec4F32NP(wV4Buf, kb.IAdd(tileBaseV4, locV4))
				f0 := kb.Extract(kb.TF32, wv, 0)
				f1 := kb.Extract(kb.TF32, wv, 1)
				f2 := kb.Extract(kb.TF32, wv, 2)
				f3 := kb.Extract(kb.TF32, wv, 3)

				for t := 0; t < batchT; t++ {
					sIdx := locV4
					if t > 0 {
						sIdx = kb.IAdd(locV4, kb.M.ConstantU32(kb.TU32, uint32(t*64)))
					}
					xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, sIdx)
					a := kb.FMA(f0, kb.Extract(kb.TF32, xv, 0), curAccs[t])
					a = kb.FMA(f1, kb.Extract(kb.TF32, xv, 1), a)
					a = kb.FMA(f2, kb.Extract(kb.TF32, xv, 2), a)
					curAccs[t] = kb.FMA(f3, kb.Extract(kb.TF32, xv, 3), a)
				}
				kb.If(isShWave, func() {
					wsh := kb.LoadVec4F32NP(wShV4Buf, kb.IAdd(tileBaseV4, locV4))
					s0 := kb.Extract(kb.TF32, wsh, 0)
					s1 := kb.Extract(kb.TF32, wsh, 1)
					s2 := kb.Extract(kb.TF32, wsh, 2)
					s3 := kb.Extract(kb.TF32, wsh, 3)
					for t := 0; t < batchT; t++ {
						sIdx := locV4
						if t > 0 {
							sIdx = kb.IAdd(locV4, kb.M.ConstantU32(kb.TU32, uint32(t*64)))
						}
						xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, sIdx)
						cur := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, cur, vShAcc[t])
						a := kb.FMA(s0, kb.Extract(kb.TF32, xv, 0), cur)
						a = kb.FMA(s1, kb.Extract(kb.TF32, xv, 1), a)
						a = kb.FMA(s2, kb.Extract(kb.TF32, xv, 2), a)
						a = kb.FMA(s3, kb.Extract(kb.TF32, xv, 3), a)
						kb.M.Op(OpStore, vShAcc[t], a)
					}
				})
			}
			kb.WorkgroupBarrier()
			return curAccs
		})

		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*512))
				}
				kb.StoreF32(routerBuf, yIdx, sum)
			})
		}
		kb.If(isShWave, func() {
			for t := 0; t < batchT; t++ {
				cur := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, cur, vShAcc[t])
				sum := kb.SubgroupFAdd(cur)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreF32(shDotBuf, kb.M.ConstantU32(kb.TU32, uint32(t)), sum)
				})
			}
		})
	}, func() {
		// Half B: WGs 128..191 -> 64 WGs x 10 rows/WG = EXACTLY 640 SharedGate+Up rows (54 KB/WG, 10x scX reuse!)
		kb.If(kb.ULt(wg, c192), func() {
			relWG := kb.ISub(wg, c128)
			wgRowBase := kb.IMul(relWG, c10)
			r0 := kb.IAdd(wgRowBase, subID)
			r1 := kb.IAdd(r0, kb.C4)
			r2 := kb.IAdd(r0, kb.C8)
			hasR2 := kb.ULt(subID, kb.C2)

			makeQ8Pair := func(row uint32) (uint32, uint32, uint32, uint32) {
				rOff := kb.IMulU64(kb.U32ToU64(row), rowBytesQ8)
				gB := kb.IAddU64(wShGateAddr, rOff)
				uB := kb.IAddU64(wShUpAddr, rOff)
				return kb.U64ToBuf(kb.PtrBufU16, gB),
					kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gB, scaleBytesQ8)),
					kb.U64ToBuf(kb.PtrBufU16, uB),
					kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uB, scaleBytesQ8))
			}
			gSc0, gQs0, uSc0, uQs0 := makeQ8Pair(r0)
			gSc1, gQs1, uSc1, uQs1 := makeQ8Pair(r1)
			safeR2 := kb.Select(kb.TU32, hasR2, r2, r0)
			gSc2, gQs2, uSc2, uQs2 := makeQ8Pair(safeR2)

			bLane := kb.Shr(lane, kb.C3)    // 0..3
			wInBlk := kb.BitAnd(lane, kb.C7) // 0..7

			// Accumulate 3 rows x 2 (gate,up) x batchT tokens across 10 K-tiles (256 floats = 8 Q8 blocks/tile)
			// Store row 2 in vShAcc[0..2*batchT-1] (already declared!) and rows 0,1 in SSA loop accumulators.
			for i := 0; i < 2*batchT; i++ {
				kb.M.Op(OpStore, vShAcc[i], kb.CF0)
			}
			initAccs := make([]uint32, 4*batchT)
			for i := range initAccs {
				initAccs[i] = kb.CF0
			}
			partials := kb.ForU32AccumNDontUnroll(kb.C0, c10, kb.C1, initAccs, func(tile uint32, accs []uint32) []uint32 {
				tileBaseV4 := kb.Shl(tile, kb.C6)
				tileBaseB := kb.Shl(tile, kb.C3) // tile * 8 Q8 blocks
				loadTileX(tileBaseV4)

				cur := make([]uint32, 4*batchT)
				copy(cur, accs)

				// 2 steps of 4 Q8 blocks each cover the 8 blocks (256 floats) in this LDS tile!
				for bStep := uint32(0); bStep < 2; bStep++ {
					locB := bLane
					if bStep == 1 {
						locB = kb.IAdd(bLane, kb.C4)
					}
					b := kb.IAdd(tileBaseB, locB)
					locIdx := kb.IAdd(kb.Shl(locB, kb.C3), wInBlk) // 0..63 vec4 index in tile!
					gIdx := kb.IAdd(tileBaseV4, locIdx)

					x0 := make([]uint32, batchT)
					x1 := make([]uint32, batchT)
					x2 := make([]uint32, batchT)
					x3 := make([]uint32, batchT)
					for t := 0; t < batchT; t++ {
						sIdx := locIdx
						if t > 0 {
							sIdx = kb.IAdd(locIdx, kb.M.ConstantU32(kb.TU32, uint32(t*64)))
						}
						xv := kb.LoadSharedVec4F32(smemV4, ptrSV4, sIdx)
						x0[t] = kb.Extract(kb.TF32, xv, 0)
						x1[t] = kb.Extract(kb.TF32, xv, 1)
						x2[t] = kb.Extract(kb.TF32, xv, 2)
						x3[t] = kb.Extract(kb.TF32, xv, 3)
					}

					stepRow := func(gSc, gQs, uSc, uQs uint32, gIn, uIn []uint32) ([]uint32, []uint32) {
						dg := kb.UnpackFP16Low(kb.LoadU16AsU32(gSc, b))
						du := kb.UnpackFP16Low(kb.LoadU16AsU32(uSc, b))
						gw := kb.LoadU32(gQs, gIdx)
						uw := kb.LoadU32(uQs, gIdx)
						gq0 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C0, kb.C8))
						gq1 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C8, kb.C8))
						gq2 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C16, kb.C8))
						gq3 := kb.S32ToF32(kb.BitFieldSExtract(gw, c24, kb.C8))
						uq0 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C0, kb.C8))
						uq1 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C8, kb.C8))
						uq2 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C16, kb.C8))
						uq3 := kb.S32ToF32(kb.BitFieldSExtract(uw, c24, kb.C8))

						gOut := make([]uint32, batchT)
						uOut := make([]uint32, batchT)
						for t := 0; t < batchT; t++ {
							gs := kb.FMul(gq0, x0[t])
							gs = kb.FMA(gq1, x1[t], gs)
							gs = kb.FMA(gq2, x2[t], gs)
							gs = kb.FMA(gq3, x3[t], gs)
							gOut[t] = kb.FMA(dg, gs, gIn[t])

							us := kb.FMul(uq0, x0[t])
							us = kb.FMA(uq1, x1[t], us)
							us = kb.FMA(uq2, x2[t], us)
							us = kb.FMA(uq3, x3[t], us)
							uOut[t] = kb.FMA(du, us, uIn[t])
						}
						return gOut, uOut
					}

					g0, u0 := stepRow(gSc0, gQs0, uSc0, uQs0, cur[0:batchT], cur[batchT:2*batchT])
					copy(cur[0:batchT], g0)
					copy(cur[batchT:2*batchT], u0)

					g1, u1 := stepRow(gSc1, gQs1, uSc1, uQs1, cur[2*batchT:3*batchT], cur[3*batchT:4*batchT])
					copy(cur[2*batchT:3*batchT], g1)
					copy(cur[3*batchT:4*batchT], u1)

					kb.If(hasR2, func() {
						gIn2 := make([]uint32, batchT)
						uIn2 := make([]uint32, batchT)
						for t := 0; t < batchT; t++ {
							gIn2[t] = kb.M.NewID()
							kb.M.Op(OpLoad, kb.TF32, gIn2[t], vShAcc[t])
							uIn2[t] = kb.M.NewID()
							kb.M.Op(OpLoad, kb.TF32, uIn2[t], vShAcc[batchT+t])
						}
						g2, u2 := stepRow(gSc2, gQs2, uSc2, uQs2, gIn2, uIn2)
						for t := 0; t < batchT; t++ {
							kb.M.Op(OpStore, vShAcc[t], g2[t])
							kb.M.Op(OpStore, vShAcc[batchT+t], u2[t])
						}
					})
				}
				kb.WorkgroupBarrier()
				return cur
			})

			emitWriteRow := func(row uint32, gParts, uParts []uint32) {
				for t := 0; t < batchT; t++ {
					gSum := kb.SubgroupFAdd(gParts[t])
					uSum := kb.SubgroupFAdd(uParts[t])
					kb.If(kb.IEq(lane, kb.C0), func() {
						yIdx := row
						if t > 0 {
							yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*640))
						}
						kb.StoreF32NP(shHidBuf, yIdx, kb.FMul(kb.SiLU(gSum), uSum))
					})
				}
			}
			emitWriteRow(r0, partials[0:batchT], partials[batchT:2*batchT])
			emitWriteRow(r1, partials[2*batchT:3*batchT], partials[3*batchT:4*batchT])
			kb.If(hasR2, func() {
				g2 := make([]uint32, batchT)
				u2 := make([]uint32, batchT)
				for t := 0; t < batchT; t++ {
					g2[t] = kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, g2[t], vShAcc[t])
					u2[t] = kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, u2[t], vShAcc[batchT+t])
				}
				emitWriteRow(r2, g2, u2)
			})
		})
	})
}

// emitMegaHCUpMix fuses hc_*_up (10240 x 320 Q8_0 SoA) + HCMixUp directly into X[t, d] (and optionally XHost[t, d]),
// using a compact runtime c=0..3 loop (zero 4x code duplication, low VGPR, ZERO scUp VRAM traffic!).
func emitMegaHCUpMix(kb *KernelBuilder, wUpAddr, loAddr, xnAddr, xAddr, xHostAddr uint32, writeHostX bool, batchT int, wg, numWGs, subID, lane uint32) {
	const D = 2560
	const K = 320
	cD := kb.M.ConstantU32(kb.TU32, D)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	nb := kb.M.ConstantU32(kb.TU32, K/32)
	colsV4 := kb.M.ConstantU32(kb.TU32, K/4)
	rowBytes := kb.M.ConstantU64(kb.TU64, uint64(K/32)*34)
	scaleBytes := kb.M.ConstantU64(kb.TU64, uint64(K/32)*2)

	loV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, loAddr)
	xnBuf := kb.U64ToBuf(kb.PtrBufF32, xnAddr)
	xBuf := kb.U64ToBuf(kb.PtrBufF32, xAddr)
	var xHostBuf uint32
	if writeHostX {
		xHostBuf = kb.U64ToBuf(kb.PtrBufF32, xHostAddr)
	}

	bLane := kb.Shr(lane, kb.C3)    // 0..3
	wInBlk := kb.BitAnd(lane, kb.C7) // 0..7

	startD := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	stride := kb.Shl(numWGs, kb.C2)

	kb.ForU32(startD, cD, stride, func(d uint32) {
		initMix := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initMix[t] = kb.CF0
		}
		mix := kb.ForU32AccumN(kb.C0, kb.C4, kb.C1, initMix, func(c uint32, curMix []uint32) []uint32 {
			cOff := kb.IMul(c, cD)
			row := kb.IAdd(cOff, d)
			rowBase := kb.IAddU64(wUpAddr, kb.IMulU64(kb.U32ToU64(row), rowBytes))
			scalesBuf := kb.U64ToBuf(kb.PtrBufU16, rowBase)
			qsU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(rowBase, scaleBytes))

			initAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				initAccs[t] = kb.CF0
			}
			partials := kb.ForU32AccumN(bLane, nb, kb.C4, initAccs, func(b uint32, accs []uint32) []uint32 {
				sc := kb.UnpackFP16Low(kb.LoadU16AsU32(scalesBuf, b))
				idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
				qWord := kb.LoadU32(qsU32Buf, idx)
				q0 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C0, kb.C8))
				q1 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C8, kb.C8))
				q2 := kb.S32ToF32(kb.BitFieldSExtract(qWord, kb.C16, kb.C8))
				q3 := kb.S32ToF32(kb.BitFieldSExtract(qWord, c24, kb.C8))

				outAccs := make([]uint32, batchT)
				for t := 0; t < batchT; t++ {
					xIdx := idx
					if t > 0 {
						xIdx = kb.IAdd(idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
					}
					xv := kb.LoadVec4F32NP(loV4Buf, xIdx)
					bs := kb.FMul(q0, kb.Extract(kb.TF32, xv, 0))
					bs = kb.FMA(q1, kb.Extract(kb.TF32, xv, 1), bs)
					bs = kb.FMA(q2, kb.Extract(kb.TF32, xv, 2), bs)
					bs = kb.FMA(q3, kb.Extract(kb.TF32, xv, 3), bs)
					outAccs[t] = kb.FMA(sc, bs, accs[t])
				}
				return outAccs
			})
			nextMix := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				upVal := kb.SubgroupFAdd(partials[t])
				xnIdx := kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t)*10240), row)
				xnVal := kb.LoadF32NP(xnBuf, xnIdx)
				nextMix[t] = kb.FMA(xnVal, kb.Sigmoid(upVal), curMix[t])
			}
			return nextMix
		})
		kb.If(kb.IEq(lane, kb.C0), func() {
			for t := 0; t < batchT; t++ {
				xIdx := d
				if t > 0 {
					xIdx = kb.IAdd(d, kb.M.ConstantU32(kb.TU32, uint32(t)*D))
				}
				res := kb.FMul(mix[t], kb.CFQuarter)
				kb.StoreF32NP(xBuf, xIdx, res)
				if writeHostX {
					kb.StoreF32NP(xHostBuf, xIdx, res)
				}
			}
		})
	})
}

// emitMegaRouterAndShared runs Router (512x2560 F32), SharedGateDot (1x2560 F32), AND
// FUSED SharedGate + SharedUp + SwiGLU (640x2560 Q8_0 SoA -> scShHid directly!) in ONE parallel pass!
func emitMegaRouterAndShared(kb *KernelBuilder, xAddr, wRouterAddr, routerOutAddr, wShDotAddr, shDotOutAddr, wShGateAddr, wShUpAddr, shHidOutAddr uint32, batchT int, wg, numWGs, subID, lane uint32) {
	const D = 2560
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c513 := kb.M.ConstantU32(kb.TU32, 513)
	c640 := kb.M.ConstantU32(kb.TU32, 640)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	colsV4 := kb.M.ConstantU32(kb.TU32, D/4)
	rowBytesF32 := kb.M.ConstantU64(kb.TU64, uint64(D)*4)
	nbQ8 := kb.M.ConstantU32(kb.TU32, D/32)
	rowBytesQ8 := kb.M.ConstantU64(kb.TU64, uint64(D/32)*34)
	scaleBytesQ8 := kb.M.ConstantU64(kb.TU64, uint64(D/32)*2)

	xV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, xAddr)
	routerBuf := kb.U64ToBuf(kb.PtrBufF32, routerOutAddr)
	shDotBuf := kb.U64ToBuf(kb.PtrBufF32, shDotOutAddr)
	shHidBuf := kb.U64ToBuf(kb.PtrBufF32, shHidOutAddr)

	startRow := kb.IAdd(kb.Shl(wg, kb.C2), subID)
	stride := kb.Shl(numWGs, kb.C2)

	// 1. Router (512 rows F32) + SharedGateDot (row 512, F32)
	kb.ForU32(startRow, c513, stride, func(row uint32) {
		isShDot := kb.IEq(row, c512)
		rowBase := kb.Select(kb.TU64, isShDot, wShDotAddr, kb.IAddU64(wRouterAddr, kb.IMulU64(kb.U32ToU64(row), rowBytesF32)))
		wV4Buf := kb.U64ToBuf(kb.PtrBufVec4F32, rowBase)

		initAccs := make([]uint32, batchT)
		for t := 0; t < batchT; t++ {
			initAccs[t] = kb.CF0
		}
		partials := kb.ForU32AccumNDontUnroll(lane, colsV4, kb.C32, initAccs, func(v4Idx uint32, accs []uint32) []uint32 {
			wv := kb.LoadVec4F32NP(wV4Buf, v4Idx)
			f0 := kb.Extract(kb.TF32, wv, 0)
			f1 := kb.Extract(kb.TF32, wv, 1)
			f2 := kb.Extract(kb.TF32, wv, 2)
			f3 := kb.Extract(kb.TF32, wv, 3)

			outAccs := make([]uint32, batchT)
			for t := 0; t < batchT; t++ {
				xIdx := v4Idx
				if t > 0 {
					xIdx = kb.IAdd(v4Idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32NP(xV4Buf, xIdx)
				a := kb.FMA(f0, kb.Extract(kb.TF32, xv, 0), accs[t])
				a = kb.FMA(f1, kb.Extract(kb.TF32, xv, 1), a)
				a = kb.FMA(f2, kb.Extract(kb.TF32, xv, 2), a)
				outAccs[t] = kb.FMA(f3, kb.Extract(kb.TF32, xv, 3), a)
			}
			return outAccs
		})
		for t := 0; t < batchT; t++ {
			sum := kb.SubgroupFAdd(partials[t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.IfElse(isShDot, func() {
					kb.StoreF32(shDotBuf, kb.M.ConstantU32(kb.TU32, uint32(t)), sum)
				}, func() {
					yIdx := row
					if t > 0 {
						yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*512))
					}
					kb.StoreF32(routerBuf, yIdx, sum)
				})
			})
		}
	})

	// 2. FUSED SharedGate + SharedUp + SwiGLU (640 rows Q8_0 SoA): reads X ONCE per row -> scShHid directly!
	bLane := kb.Shr(lane, kb.C3)
	wInBlk := kb.BitAnd(lane, kb.C7)
	kb.ForU32(startRow, c640, stride, func(row uint32) {
		rOff := kb.IMulU64(kb.U32ToU64(row), rowBytesQ8)
		gBase := kb.IAddU64(wShGateAddr, rOff)
		uBase := kb.IAddU64(wShUpAddr, rOff)
		gSc := kb.U64ToBuf(kb.PtrBufU16, gBase)
		gQs := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(gBase, scaleBytesQ8))
		uSc := kb.U64ToBuf(kb.PtrBufU16, uBase)
		uQs := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(uBase, scaleBytesQ8))

		initAccs := make([]uint32, batchT*2)
		for i := range initAccs {
			initAccs[i] = kb.CF0
		}
		partials := kb.ForU32AccumNDontUnroll(bLane, nbQ8, kb.C4, initAccs, func(b uint32, accs []uint32) []uint32 {
			dg := kb.UnpackFP16Low(kb.LoadU16AsU32(gSc, b))
			du := kb.UnpackFP16Low(kb.LoadU16AsU32(uSc, b))
			idx := kb.IAdd(kb.Shl(b, kb.C3), wInBlk)
			gw := kb.LoadU32(gQs, idx)
			uw := kb.LoadU32(uQs, idx)

			gq0 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C0, kb.C8))
			gq1 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C8, kb.C8))
			gq2 := kb.S32ToF32(kb.BitFieldSExtract(gw, kb.C16, kb.C8))
			gq3 := kb.S32ToF32(kb.BitFieldSExtract(gw, c24, kb.C8))

			uq0 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C0, kb.C8))
			uq1 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C8, kb.C8))
			uq2 := kb.S32ToF32(kb.BitFieldSExtract(uw, kb.C16, kb.C8))
			uq3 := kb.S32ToF32(kb.BitFieldSExtract(uw, c24, kb.C8))

			outAccs := make([]uint32, batchT*2)
			for t := 0; t < batchT; t++ {
				xIdx := idx
				if t > 0 {
					xIdx = kb.IAdd(idx, kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(t)), colsV4))
				}
				xv := kb.LoadVec4F32NP(xV4Buf, xIdx)
				x0 := kb.Extract(kb.TF32, xv, 0)
				x1 := kb.Extract(kb.TF32, xv, 1)
				x2 := kb.Extract(kb.TF32, xv, 2)
				x3 := kb.Extract(kb.TF32, xv, 3)

				gs := kb.FMul(gq0, x0)
				gs = kb.FMA(gq1, x1, gs)
				gs = kb.FMA(gq2, x2, gs)
				gs = kb.FMA(gq3, x3, gs)
				outAccs[t] = kb.FMA(dg, gs, accs[t])

				us := kb.FMul(uq0, x0)
				us = kb.FMA(uq1, x1, us)
				us = kb.FMA(uq2, x2, us)
				us = kb.FMA(uq3, x3, us)
				outAccs[batchT+t] = kb.FMA(du, us, accs[batchT+t])
			}
			return outAccs
		})

		for t := 0; t < batchT; t++ {
			gSum := kb.SubgroupFAdd(partials[t])
			uSum := kb.SubgroupFAdd(partials[batchT+t])
			kb.If(kb.IEq(lane, kb.C0), func() {
				yIdx := row
				if t > 0 {
					yIdx = kb.IAdd(row, kb.M.ConstantU32(kb.TU32, uint32(t)*640))
				}
				kb.StoreF32NP(shHidBuf, yIdx, kb.FMul(kb.SiLU(gSum), uSum))
			})
		}
	})
}

// MegaGDNPreShader fuses the entire pre-recurrence half of a GDN layer (14 dispatches + 9 CP barriers -> 1 dispatch!):
//   [opt CopyR] -> [opt CPUMiss+=PrevOut] -> HC_attn WriteNorm+ESP -> (hcAttnDown+SiLU [1-WG/row] || hcAttnInj)
//   -> FUSED (hcAttnUp+HCMixUp -> scX) -> (attnQKV || attnGate || ssmAlpha || ssmBeta) -> FUSED (GDNConv + L2Norm).
// Grid = (NumWGs, 1, 1) [192 WGs on R9700 = 3 WGs/CU], local_size_x = 128, ultra-low VGPR (0 spills!).
func MegaGDNPreShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	gbar := DeclareGlobalBarrier(kb)
	smemW, ptrSmemW := kb.DeclareWorkgroupU32(4 * 108) // Q6_K 2-block staging (1,728 B)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(16)     // Reductions (64 B)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)

	kb.BeginMain(localX)

	vH0 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH0, StorageFunction)
	vH1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH1, StorageFunction)
	vH2 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH2, StorageFunction)

	descAddr := kb.LoadPC(0, kb.TU64)
	barAddr := kb.LoadPC(1, kb.TU64)
	numWGs := kb.LoadPC(2, kb.TU32)
	extraFlags := kb.LoadPC(3, kb.TU32)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	gbar.Init(kb.U64ToBuf(kb.PtrBufU32, barAddr), numWGs, lid)

	descU64 := kb.U64ToBuf(kb.PtrBufU64, descAddr)
	descU32 := kb.U64ToBuf(kb.PtrBufU32, descAddr)
	// Load descriptor fields ON DEMAND inside each stage (zero hoisted live pointers -> 0 VGPR spills!)
	ldU64 := func(idx uint32) uint32 { return kb.LoadU64(descU64, kb.M.ConstantU32(kb.TU32, idx)) }

	flags := kb.BitOr(kb.LoadU32(descU32, kb.M.ConstantU32(kb.TU32, 91)), extraFlags)
	hasFlag := func(mask uint32) uint32 {
		return kb.INe(kb.BitAnd(flags, kb.M.ConstantU32(kb.TU32, mask)), kb.C0)
	}

	cTotalR := kb.M.ConstantU32(kb.TU32, uint32(batchT*10240))
	cTotalD := kb.M.ConstantU32(kb.TU32, uint32(batchT*2560))
	gThr := kb.IAdd(kb.Shl(wg, kb.C7), lid)
	gStride := kb.Shl(numWGs, kb.C7)

	// Stage 0a: Optional Layer-0 scRHost -> scR copy & optional CPUMiss += PrevOut
	kb.If(hasFlag(MegaFlagCopyR), func() {
		src := kb.U64ToBuf(kb.PtrBufF32, ldU64(1))
		dst := kb.U64ToBuf(kb.PtrBufF32, ldU64(0))
		kb.ForU32(gThr, cTotalR, gStride, func(i uint32) {
			kb.StoreF32NP(dst, i, kb.LoadF32(src, i))
		})
		gbar.Sync()
	})
	kb.If(hasFlag(MegaFlagAddCPUMiss), func() {
		missBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(8))
		prevBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(6))
		kb.ForU32(gThr, cTotalD, gStride, func(i uint32) {
			kb.StoreF32NP(prevBuf, i, kb.FAdd(kb.LoadF32NP(prevBuf, i), kb.LoadF32(missBuf, i)))
		})
		gbar.Sync()
	})

	// Stage 0b: HC_attn WriteNorm + optional ESP
	espScale := kb.U32BitsToF32(kb.LoadU32(descU32, kb.M.ConstantU32(kb.TU32, 90)))
	emitMegaHCWriteNorm(kb, ldU64(0), ldU64(2), ldU64(19), ldU64(6), ldU64(7), ldU64(44), ldU64(18), espScale, kb.BitAnd(flags, kb.C1), batchT, wg, lid, subID, lane, smemRed, ptrSRed)
	gbar.Sync()

	// Stage 1: hcAttnDown (320x10240 Q8_0 SoA, 1-WG/row + FUSED SiLU(x*0.25)) || hcAttnInject (4x10240 BF16)
	downWGs := kb.ISub(numWGs, kb.C4)
	emitMegaQ8SmallRows(kb, ldU64(20), ldU64(2), ldU64(3), 320, 10240, batchT, wg, downWGs, lid, subID, lane, smemRed, ptrSRed, true)
	emitMegaBF16MatVec(kb, ldU64(22), ldU64(2), ldU64(7), 4, 10240, batchT, wg, downWGs, kb.C4, lid, subID, lane, smemRed, ptrSRed)
	gbar.Sync()

	// Stage 2: FUSED hcAttnUp (10240x320 Q8_0 SoA) + HCMixUp -> scX directly! (0 scUp VRAM traffic!)
	emitMegaHCUpMix(kb, ldU64(21), ldU64(3), ldU64(2), ldU64(4), ldU64(5), false, batchT, wg, numWGs, subID, lane)
	gbar.Sync()

	// Stage 3: attnQKV (10240x2560 Q8) + attnGate (6144x2560 Q6_K) + ssmAlpha/Beta (2x48x2560 BF16)
	emitMegaQ8MatVec(kb, ldU64(23), ldU64(4), ldU64(9), 10240, 2560, batchT, wg, numWGs, subID, lane)
	emitMegaQ6KMatVec(kb, ldU64(24), ldU64(4), ldU64(11), 6144, 2560, batchT, wg, numWGs, subID, lane, smemW, ptrSmemW)
	emitMegaBF16MatVec(kb, ldU64(25), ldU64(4), ldU64(12), 48, 2560, batchT, wg, kb.C0, kb.M.ConstantU32(kb.TU32, 48), lid, subID, lane, smemRed, ptrSRed)
	emitMegaBF16MatVec(kb, ldU64(26), ldU64(4), ldU64(13), 48, 2560, batchT, wg, kb.M.ConstantU32(kb.TU32, 48), kb.M.ConstantU32(kb.TU32, 48), lid, subID, lane, smemRed, ptrSRed)
	gbar.Sync()

	// Stage 4: GDNConv (10240 ch = 80 WGs) + FUSED GDNL2Norm (32 Q/K heads, 0 L2 VRAM roundtrip!)
	c80 := kb.M.ConstantU32(kb.TU32, 80)
	c10240 := kb.M.ConstantU32(kb.TU32, 10240)
	c20480 := kb.M.ConstantU32(kb.TU32, 20480)
	cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
	commitFlag := hasFlag(MegaFlagCommitMode)

	kb.If(kb.ULt(wg, c80), func() {
		ch := kb.IAdd(kb.Shl(wg, kb.C7), lid)
		inBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(9))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(10))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(32))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(27))

		i0 := ch
		i1 := kb.IAdd(c10240, ch)
		i2 := kb.IAdd(c20480, ch)
		kb.M.Op(OpStore, vH0, kb.LoadF32(histBuf, i0))
		kb.M.Op(OpStore, vH1, kb.LoadF32(histBuf, i1))
		kb.M.Op(OpStore, vH2, kb.LoadF32(histBuf, i2))

		wb := kb.Shl(ch, kb.C2)
		w0 := kb.LoadF32(wBuf, wb)
		w1 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1))
		w2 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2))
		w3 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3))
		isQK := kb.ULt(wg, kb.C32)

		for t := 0; t < batchT; t++ {
			idx := kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(t)*10240), ch)
			x := kb.LoadF32NP(inBuf, idx)
			h0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h0, vH0)
			h1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h1, vH1)
			h2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h2, vH2)

			v := kb.FMul(w0, h0)
			v = kb.FMA(w1, h1, v)
			v = kb.FMA(w2, h2, v)
			v = kb.FMA(w3, x, v)
			sv := kb.SiLU(v)

			kb.IfElse(isQK, func() {
				sq := kb.SubgroupFAdd(kb.FMul(sv, sv))
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, sq) })
				kb.WorkgroupBarrier()
				tot := kb.FAdd(
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C0), kb.LoadSharedF32(smemRed, ptrSRed, kb.C1)),
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C2), kb.LoadSharedF32(smemRed, ptrSRed, kb.C3)),
				)
				inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(tot, cfEps)))
				kb.StoreF32NP(outBuf, idx, kb.FMul(sv, inv))
				kb.WorkgroupBarrier()
			}, func() {
				kb.StoreF32NP(outBuf, idx, sv)
			})

			kb.M.Op(OpStore, vH0, h1)
			kb.M.Op(OpStore, vH1, h2)
			kb.M.Op(OpStore, vH2, x)
		}

		kb.If(commitFlag, func() {
			h0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h0, vH0)
			h1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h1, vH1)
			h2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h2, vH2)
			kb.StoreF32(histBuf, i0, h0)
			kb.StoreF32(histBuf, i1, h1)
			kb.StoreF32(histBuf, i2, h2)
		})
	})

	return kb.EndMain()
}

// MegaGDNPostShader fuses the entire post-recurrence half of a GDN layer (12 dispatches + 7 CP barriers -> 1 dispatch!):
//   ssmOut (2560x6144 Q8_0 SoA) -> HC_FFN WriteNorm -> (hcFFNDown+SiLU [1-WG/row] || hcFFNInj)
//   -> FUSED (hcFFNUp+HCMixUp -> scX + scXHost) -> (Router || ShGateDot || FUSED SharedGate+Up+SwiGLU).
// Zero Q6_K / zero GDNRecurrence code -> ultra-low VGPR, 0 spills, max 192-WG occupancy!
func MegaGDNPostShader(batchT int) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	gbar := DeclareGlobalBarrier(kb)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(16) // 64 B LDS total!
	kb.BeginMain(localX)

	descAddr := kb.LoadPC(0, kb.TU64)
	barAddr := kb.LoadPC(1, kb.TU64)
	numWGs := kb.LoadPC(2, kb.TU32)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	gbar.Init(kb.U64ToBuf(kb.PtrBufU32, barAddr), numWGs, lid)

	descU64 := kb.U64ToBuf(kb.PtrBufU64, descAddr)
	ldU64 := func(idx uint32) uint32 { return kb.LoadU64(descU64, kb.M.ConstantU32(kb.TU32, idx)) }

	// Stage 0: ssmOut (2560 x 6144 Q8_0 SoA -> scPrevOut)
	emitMegaQ8MatVec(kb, ldU64(31), ldU64(14), ldU64(6), 2560, 6144, batchT, wg, numWGs, subID, lane)
	gbar.Sync()

	// Stage 1: HC_FFN WriteNorm (no ESP at FFN, hasPrev=1!)
	emitMegaHCWriteNorm(kb, ldU64(0), ldU64(2), ldU64(36), ldU64(6), ldU64(7), kb.U32ToU64(kb.C0), ldU64(18), kb.CF0, kb.C1, batchT, wg, lid, subID, lane, smemRed, ptrSRed)
	gbar.Sync()

	// Stage 2: hcFFNDown (320x10240 Q8_0 SoA, 1-WG/row + FUSED SiLU) || hcFFNInject (4x10240 BF16)
	downWGs := kb.ISub(numWGs, kb.C4)
	emitMegaQ8SmallRows(kb, ldU64(37), ldU64(2), ldU64(3), 320, 10240, batchT, wg, downWGs, lid, subID, lane, smemRed, ptrSRed, true)
	emitMegaBF16MatVec(kb, ldU64(39), ldU64(2), ldU64(7), 4, 10240, batchT, wg, downWGs, kb.C4, lid, subID, lane, smemRed, ptrSRed)
	gbar.Sync()

	// Stage 3: FUSED hcFFNUp (10240x320 Q8_0 SoA) + HCMixUp -> scX AND scXHost directly!
	emitMegaHCUpMix(kb, ldU64(38), ldU64(3), ldU64(2), ldU64(4), ldU64(5), true, batchT, wg, numWGs, subID, lane)
	gbar.Sync()

	// Stage 4: Router (512x2560 F32) || ShGateDot (1x2560 F32) || FUSED SharedGate+Up+SwiGLU (640x2560 Q8_0 SoA)
	emitMegaRouterAndShared(kb, ldU64(4), ldU64(40), ldU64(15), ldU64(41), ldU64(16), ldU64(42), ldU64(43), ldU64(17), batchT, wg, numWGs, subID, lane)

	return kb.EndMain()
}

// MegaQSAHCShader fuses HC_attn Read (or HC_FFN + Router + SharedGate+Up+SwiGLU) for QSA layers & output_hc
// into ONE resident dispatch (replaces 6 or 12 dispatches + 5..7 CP barriers).
func MegaQSAHCShader(batchT int, withRouterShared bool) []uint32 {
	if batchT < 1 {
		batchT = 1
	}
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	gbar := DeclareGlobalBarrier(kb)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(16)
	// 1.28..5.12 KB LDS reused for BOTH lo[batchT, 320] (emitMegaHCUpMixLDS) AND 256-float K-tile of scX (emitMegaRouterAndSharedTiled)!
	smemV4, ptrSV4 := kb.DeclareWorkgroupVec4F32(uint32(batchT * 80))
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vMix := make([]uint32, batchT)
	for t := 0; t < batchT; t++ {
		vMix[t] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vMix[t], StorageFunction)
	}
	var vShAcc []uint32
	if withRouterShared {
		vShAcc = make([]uint32, 2*batchT)
		for i := range vShAcc {
			vShAcc[i] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vShAcc[i], StorageFunction)
		}
	}

	descAddr := kb.LoadPC(0, kb.TU64)
	barAddr := kb.LoadPC(1, kb.TU64)
	numWGs := kb.LoadPC(2, kb.TU32)
	extraFlags := kb.LoadPC(3, kb.TU32)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	gbar.Init(kb.U64ToBuf(kb.PtrBufU32, barAddr), numWGs, lid)

	descU64 := kb.U64ToBuf(kb.PtrBufU64, descAddr)
	descU32 := kb.U64ToBuf(kb.PtrBufU32, descAddr)
	ldU64 := func(idx uint32) uint32 { return kb.LoadU64(descU64, kb.M.ConstantU32(kb.TU32, idx)) }

	flags := kb.BitOr(kb.LoadU32(descU32, kb.M.ConstantU32(kb.TU32, 43)), extraFlags)
	hasFlag := func(mask uint32) uint32 {
		return kb.INe(kb.BitAnd(flags, kb.M.ConstantU32(kb.TU32, mask)), kb.C0)
	}

	cTotalR := kb.M.ConstantU32(kb.TU32, uint32(batchT*10240))
	cTotalD := kb.M.ConstantU32(kb.TU32, uint32(batchT*2560))
	gThr := kb.IAdd(kb.Shl(wg, kb.C7), lid)
	gStride := kb.Shl(numWGs, kb.C7)

	if !withRouterShared {
		kb.If(hasFlag(MegaFlagCopyR), func() {
			src := kb.U64ToBuf(kb.PtrBufF32, ldU64(4)) // XHostAddr reused as RHostAddr when CopyR=1 (output_hc/layer0)
			dst := kb.U64ToBuf(kb.PtrBufF32, ldU64(0))
			kb.ForU32(gThr, cTotalR, gStride, func(i uint32) {
				kb.StoreF32NP(dst, i, kb.LoadF32(src, i))
			})
			gbar.Sync()
		})

		kb.If(hasFlag(MegaFlagAddCPUMiss), func() {
			missBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(7))
			prevBuf := kb.U64ToBuf(kb.PtrBufF32, ldU64(5))
			kb.ForU32(gThr, cTotalD, gStride, func(i uint32) {
				kb.StoreF32NP(prevBuf, i, kb.FAdd(kb.LoadF32NP(prevBuf, i), kb.LoadF32(missBuf, i)))
			})
			gbar.Sync()
		})
	}

	espScale := kb.U32BitsToF32(kb.LoadU32(descU32, kb.M.ConstantU32(kb.TU32, 42)))
	emitMegaHCWriteNorm(kb, ldU64(0), ldU64(1), ldU64(10), ldU64(5), ldU64(6), ldU64(9), ldU64(8), espScale, kb.BitAnd(flags, kb.C1), batchT, wg, lid, subID, lane, smemRed, ptrSRed)
	gbar.Sync()

	// Stage 1: hcDown (320x10240 Q8_0 SoA, 2 or 4 rows/WG -> 160 or 80 WGs) || hcInject (4x10240 BF16 on trailing 4 WGs!)
	downWGs := kb.M.ConstantU32(kb.TU32, 160)
	if batchT >= 2 {
		downWGs = kb.M.ConstantU32(kb.TU32, 80)
	}
	emitMegaQ8SmallRows(kb, ldU64(11), ldU64(1), ldU64(2), 320, 10240, batchT, wg, downWGs, lid, subID, lane, smemRed, ptrSRed, true)
	kb.If(hasFlag(MegaFlagWithInj), func() {
		emitMegaBF16MatVec(kb, ldU64(13), ldU64(1), ldU64(6), 4, 10240, batchT, wg, downWGs, kb.C4, lid, subID, lane, smemRed, ptrSRed)
	})
	gbar.Sync()

	emitMegaHCUpMixLDS(kb, ldU64(12), ldU64(2), ldU64(1), ldU64(3), ldU64(4), withRouterShared, batchT, wg, numWGs, lid, subID, lane, smemV4, ptrSV4, vMix)
	if withRouterShared {
		gbar.Sync()
		emitMegaRouterAndSharedTiled(kb, ldU64(3), ldU64(17), ldU64(14), ldU64(18), ldU64(15), ldU64(19), ldU64(20), ldU64(16), batchT, wg, lid, subID, lane, smemV4, ptrSV4, vShAcc)
		// Flush NonPrivatePointer writes (including scXHost in HOST_COHERENT SysRAM) to Device/Host visibility!
		kb.M.Op(OpMemoryBarrier, gbar.CScopeDev, gbar.CSemRelMake)
	}

	return kb.EndMain()
}

// GDNConvL2BatchShader fuses GDNConvBatch (10240 ch) + GDNL2NormBatch (32 Q/K heads) into ONE zero-global-barrier dispatch!
// Grid = (80, 1, 1), local_size_x = 128 (each WG owns 128 contiguous channels = 1 exact Q/K head).
func GDNConvL2BatchShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemRed, ptrSRed := kb.DeclareWorkgroupF32(4)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vH0 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH0, StorageFunction)
	vH1 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH1, StorageFunction)
	vH2 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vH2, StorageFunction)

	wg := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	ch := kb.IAdd(kb.Shl(wg, kb.C7), lid)

	C := kb.LoadPC(4, kb.TU32)
	T := kb.LoadPC(5, kb.TU32)
	upd := kb.LoadPC(6, kb.TU32)

	kb.If(kb.ULt(ch, C), func() {
		inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		histBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)

		i0 := ch
		i1 := kb.IAdd(C, ch)
		i2 := kb.IAdd(kb.IMul(kb.C2, C), ch)
		kb.M.Op(OpStore, vH0, kb.LoadF32(histBuf, i0))
		kb.M.Op(OpStore, vH1, kb.LoadF32(histBuf, i1))
		kb.M.Op(OpStore, vH2, kb.LoadF32(histBuf, i2))

		wb := kb.Shl(ch, kb.C2)
		w0 := kb.LoadF32(wBuf, wb)
		w1 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C1))
		w2 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C2))
		w3 := kb.LoadF32(wBuf, kb.IAdd(wb, kb.C3))
		isQK := kb.ULt(wg, kb.C32)

		kb.ForU32(kb.C0, T, kb.C1, func(t uint32) {
			idx := kb.IAdd(kb.IMul(t, C), ch)
			x := kb.LoadF32(inBuf, idx)
			h0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h0, vH0)
			h1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h1, vH1)
			h2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h2, vH2)

			v := kb.FMul(w0, h0)
			v = kb.FMA(w1, h1, v)
			v = kb.FMA(w2, h2, v)
			v = kb.FMA(w3, x, v)
			sv := kb.SiLU(v)

			kb.IfElse(isQK, func() {
				sq := kb.SubgroupFAdd(kb.FMul(sv, sv))
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemRed, ptrSRed, subID, sq) })
				kb.WorkgroupBarrier()
				tot := kb.FAdd(
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C0), kb.LoadSharedF32(smemRed, ptrSRed, kb.C1)),
					kb.FAdd(kb.LoadSharedF32(smemRed, ptrSRed, kb.C2), kb.LoadSharedF32(smemRed, ptrSRed, kb.C3)),
				)
				inv := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(tot, cfEps)))
				kb.StoreF32(outBuf, idx, kb.FMul(sv, inv))
				kb.WorkgroupBarrier()
			}, func() {
				kb.StoreF32(outBuf, idx, sv)
			})

			kb.M.Op(OpStore, vH0, h1)
			kb.M.Op(OpStore, vH1, h2)
			kb.M.Op(OpStore, vH2, x)
		})

		kb.If(kb.INe(upd, kb.C0), func() {
			h0 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h0, vH0)
			h1 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h1, vH1)
			h2 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, h2, vH2)
			kb.StoreF32(histBuf, i0, h0)
			kb.StoreF32(histBuf, i1, h1)
			kb.StoreF32(histBuf, i2, h2)
		})
	})
	return kb.EndMain()
}
