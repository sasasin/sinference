package spirv

import "github.com/sasasin/sinference/internal/gguf"

// GroupedFusedMoEGateUpS8V2TailShader is the M64 x N128 tail-tile sibling of GroupedFusedMoEGateUpS8V2Shader
// for expert tiles with 1..64 tokens (eliminates 50% dead subM=1 compute & halves WG count: 5 WGs instead of 10!).
// Tile = 64M x 128N (128 Gate + 128 Up), local_size_x = 256 (8 Wave32s: 1M x 4N x 2(Gate/Up), 4M x 2N = 8 tiles/wave).
// LDS = 32,768 B exact for IQ2_S (2 WGs/CU = 16 waves/CU!). 100% 0-ULP bit-exact vs M128xN64!
// Grid = (N/128, TotalMTiles, 1), local_size_x = 256. Uses GroupedFusedMoEV2PushConst.
func GroupedFusedMoEGateUpS8V2TailShader(gType gguf.TensorType, quantBlk int) []uint32 {
	const localX = 256
	const mTile = 64
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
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

	// LDS: smemA(4,608) + smemB(18,432) + smemTok(256) + smemXSc(256) + smemD(1,024) + smemGrid(8,192 for IQ2_S) = 32,768 B exact!
	smemA, ptrSA := kb.DeclareWorkgroupU32(mTile * 18)
	smemB, ptrSB := kb.DeclareWorkgroupU32(256 * 18)
	smemTok, ptrSTok := kb.DeclareWorkgroupU32(mTile)
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(mTile)
	smemD, ptrSD := kb.DeclareWorkgroupF32(256)

	var smemGrid, ptrSGrid, smemSigns, ptrSSigns, tV2U32 uint32
	switch gType {
	case gguf.TypeIQ2_S:
		smemGrid, ptrSGrid, tV2U32 = kb.DeclareWorkgroupVec2U32(1024) // 8 KB: 1024 x uvec2
	case gguf.TypeIQ2_XXS:
		smemGrid, ptrSGrid, tV2U32 = kb.DeclareWorkgroupVec2U32(256) // 2 KB: 256 x uvec2
		smemSigns, ptrSSigns = kb.DeclareWorkgroupU32(32)
	case gguf.TypeQ2_0:
		smemGrid, ptrSGrid = kb.DeclareWorkgroupU32(256)
	}
	_ = tV2U32

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var accF32 [8][8]uint32
	for ti := 0; ti < 8; ti++ {
		for e := 0; e < 8; e++ {
			accF32[ti][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accF32[ti][e], StorageFunction)
		}
	}
	tPtrFnS32 := kb.M.TypePointer(StorageFunction, tMatCS32)
	var vCS32 [8]uint32
	for ti := 0; ti < 8; ti++ {
		vCS32[ti] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnS32, vCS32[ti], StorageFunction)
	}
	for ti := 0; ti < 8; ti++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accF32[ti][e], kb.CF0)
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
	subID := kb.Shr(lid, kb.C5)     // 0..7
	subIsUp := kb.Shr(subID, kb.C2) // 0=Gate, 1=Up
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (32 cols each -> 128 cols!)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	c0F := kb.M.ConstantU32(kb.TU32, 0xF)

	// Load LUT into LDS ONCE per WG!
	switch gType {
	case gguf.TypeIQ2_S:
		gridV4 := kb.U64ToBuf(kb.PtrBufVec4U32, lutAddr)
		for i := uint32(0); i < 2; i++ {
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
		kb.WorkgroupBarrier()
	case gguf.TypeIQ2_XXS:
		gridU32 := kb.U64ToBuf(kb.PtrBufU32, lutAddr)
		v2 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, tV2U32, v2, kb.LoadU32(gridU32, kb.Shl(lid, kb.C1)), kb.LoadU32(gridU32, kb.IAdd(kb.Shl(lid, kb.C1), kb.C1)))
		kb.StoreSharedVec2U32(smemGrid, ptrSGrid, lid, v2)
		sgnU32 := kb.U64ToBuf(kb.PtrBufU32, lut2Addr)
		kb.If(kb.ULt(lid, kb.C32), func() {
			kb.StoreSharedU32(smemSigns, ptrSSigns, lid, kb.LoadU32(sgnU32, lid))
		})
		kb.WorkgroupBarrier()
	case gguf.TypeQ2_0:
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
		bdaGate := kb.LoadU64(jobU64, kb.C0)
		bdaUp := kb.LoadU64(jobU64, kb.C1)
		tokOff := kb.LoadU32(jobU32, kb.C6)
		tokCnt := kb.LoadU32(jobU32, kb.C7)
		outOff := kb.LoadU32(jobU32, kb.C8)

		bucketU32 := kb.U64ToBuf(kb.PtrBufU32, bucketIdxAddr)
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)

		kb.If(kb.ULt(lid, c64), func() {
			mLoc := kb.IAdd(mLocalBase, lid)
			ok := kb.ULt(mLoc, tokCnt)
			mSafe := kb.Select(kb.TU32, ok, mLoc, kb.C0)
			kb.StoreSharedU32(smemTok, ptrSTok, lid, kb.LoadU32(bucketU32, kb.IAdd(tokOff, mSafe)))
		})
		kb.WorkgroupBarrier()

		tileNBase := kb.IMul(wgN, c128)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlk256 := kb.Shr(K, kb.C8)
		c18 := kb.M.ConstantU32(kb.TU32, 18)
		c15 := kb.M.ConstantU32(kb.TU32, 15)
		c127 := kb.M.ConstantU32(kb.TU32, 127)

		// X_S8: 64 rows x 4 uvec4 = 256 uvec4 -> EXACT 1 LoadVec4U32 per thread!
		ldRow0 := kb.Shr(lid, kb.C2)       // 0..63
		ldColV4 := kb.BitAnd(lid, kb.C3)   // 0..3
		ldColU32 := kb.Shl(ldColV4, kb.C2) // 0, 4, 8, 12
		smBaseX := kb.IAdd(kb.IMul(ldRow0, c18), ldColU32)
		srcTokX := kb.LoadSharedU32(smemTok, ptrSTok, ldRow0)
		v4OffX := kb.IAdd(kb.IMul(srcTokX, kDiv16), ldColV4)
		xRowBuf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4OffX), kb.M.ConstantU64(kb.TU64, 16))))

		// W: 256 rows (0..127 Gate, 128..255 Up) -> EXACT 1 thread per row!
		wRowMerged := lid
		wIsUpDec := kb.UGe(wRowMerged, c128)
		wRowLoc := kb.BitAnd(wRowMerged, c127)
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(kb.TU32, wRowOk, wRowGlob, kb.C0)
		wMatAddr := kb.Select(kb.TU64, wIsUpDec, bdaUp, bdaGate)
		wSmOff := kb.IMul(wRowMerged, c18)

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

		subBBase := kb.IAdd(kb.Shl(subIsUp, kb.C7), kb.Shl(subN, kb.C5)) // (0 or 128) + (0, 32, 64, 96)
		subBOff := kb.IMul(subBBase, c18)

		outerStep := c256
		if gType == gguf.TypeQ2_0 {
			outerStep = c64
		}
		matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		isScLid := kb.ULt(lid, c64)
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
		c17 := kb.M.ConstantU32(kb.TU32, 17)
		c19 := kb.M.ConstantU32(kb.TU32, 19)

		emitSWAR4 := func(gw, sc3, s4 uint32) uint32 {
			even := kb.BitAnd(gw, c00FF00FF)
			odd := kb.BitAnd(kb.Shr(gw, kb.C8), c00FF00FF)
			pE := kb.BitAnd(kb.Shr(kb.IAdd(kb.IMul(even, sc3), c00100010), kb.C5), c00FF00FF)
			pO := kb.BitAnd(kb.Shl(kb.IAdd(kb.IMul(odd, sc3), c00100010), kb.C3), cFF00FF00)
			p := kb.BitOr(pE, pO)
			t := kb.BitAnd(kb.IMul(s4, c00204081), c01010101)
			mask := kb.ISub(kb.Shl(t, kb.C8), t)
			return kb.IAdd(kb.BitXor(p, mask), t)
		}

		kb.ForU32(kb.C0, K, outerStep, func(kOuter uint32) {
			b256 := kb.Shr(kOuter, kb.C8)
			kb.If(isScLid, func() {
				sc := kb.Select(kb.TF32, scMOk, kb.LoadF32(xScBuf, kb.IAdd(scRowBase, b256)), kb.CF0)
				kb.StoreSharedF32(smemXSc, ptrSXSc, lid, sc)
			})
			var blkU32, isOdd, iq2sQh0, iq2sQh1, iq2sSc0, iq2sSc1 uint32
			switch gType {
			case gguf.TypeIQ2_S:
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c41)
				isOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(kb.TU32, isOdd, c20, kb.C0))
				blkU32 = kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.M.ConstantU64(kb.TU64, 4))))
				dWord := kb.LoadU32(blkU32, kb.C0)
				dRaw := kb.Select(kb.TU32, isOdd, kb.Shr(dWord, kb.C16), dWord)
				dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
				kb.StoreSharedF32(smemD, ptrSD, wRowMerged, kb.Select(kb.TF32, wRowOk, dVal, kb.CF0))
				// Load all 5 meta u32s (u[16..20]) once per K=256 block: ZERO shuffles!
				a16 := kb.LoadU32(blkU32, c16)
				a17 := kb.LoadU32(blkU32, c17)
				a18 := kb.LoadU32(blkU32, c18)
				a19 := kb.LoadU32(blkU32, c19)
				a20 := kb.LoadU32(blkU32, c20)
				iq2sQh0 = kb.Select(kb.TU32, isOdd, a17, kb.BitOr(kb.Shr(a16, kb.C16), kb.Shl(a17, kb.C16)))
				iq2sQh1 = kb.Select(kb.TU32, isOdd, a18, kb.BitOr(kb.Shr(a17, kb.C16), kb.Shl(a18, kb.C16)))
				iq2sSc0 = kb.Select(kb.TU32, isOdd, a19, kb.BitOr(kb.Shr(a18, kb.C16), kb.Shl(a19, kb.C16)))
				iq2sSc1 = kb.Select(kb.TU32, isOdd, a20, kb.BitOr(kb.Shr(a19, kb.C16), kb.Shl(a20, kb.C16)))
			case gguf.TypeIQ2_XXS:
				pairU32 := kb.IMul(kb.Shr(b256, kb.C1), c33)
				isOdd = kb.INe(kb.BitAnd(b256, kb.C1), kb.C0)
				uOffBase := kb.IAdd(pairU32, kb.Select(kb.TU32, isOdd, c16, kb.C0))
				blkU32 = kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(wRowBase, kb.IMulU64(kb.U32ToU64(uOffBase), kb.M.ConstantU64(kb.TU64, 4))))
				dWord := kb.LoadU32(blkU32, kb.C0)
				dRaw := kb.Select(kb.TU32, isOdd, kb.Shr(dWord, kb.C16), dWord)
				dVal := kb.FMul(kb.UnpackFP16Low(dRaw), cfFourThirds)
				kb.StoreSharedF32(smemD, ptrSD, wRowMerged, kb.Select(kb.TF32, wRowOk, dVal, kb.CF0))
			case gguf.TypeQ2_0:
				dVal := kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, kb.IMul(kb.Shr(kOuter, kb.C6), c9)))
				kb.StoreSharedF32(smemD, ptrSD, wRowMerged, kb.Select(kb.TF32, wRowOk, dVal, kb.CF0))
			}

			for i := 0; i < 8; i++ {
				kb.M.Op(OpStore, vCS32[i], cNullS32)
			}

			kb.ForU32DontUnroll(kb.C0, outerStep, c64, func(subOff uint32) {
				kBase := kb.IAdd(kOuter, subOff)
				pX := kb.LoadVec4U32(xRowBuf, kb.Shr(kBase, kb.C4))

				switch gType {
				case gguf.TypeIQ2_S:
					subIdx := kb.Shr(subOff, kb.C6) // 0..3
					isLoHalf := kb.ULt(subIdx, kb.C2)
					sh16 := kb.Shl(kb.BitAnd(subIdx, kb.C1), kb.C4) // 0 or 16
					qh16 := kb.BitFieldUExtract(kb.Select(kb.TU32, isLoHalf, iq2sQh0, iq2sQh1), sh16, c16)
					sc16 := kb.BitFieldUExtract(kb.Select(kb.TU32, isLoHalf, iq2sSc0, iq2sSc1), sh16, c16)
					ibBase := kb.Shl(subIdx, kb.C1) // 0, 2, 4, 6
					// 3 LoadU32s for qs (8 bytes) + 3 LoadU32s for signs (8 bytes) — 25% fewer loads per row!
					q0 := kb.LoadU32(blkU32, ibBase)
					q1 := kb.LoadU32(blkU32, kb.IAdd(ibBase, kb.C1))
					q2 := kb.LoadU32(blkU32, kb.IAdd(ibBase, kb.C2))
					qs0 := kb.Select(kb.TU32, isOdd, q1, kb.BitOr(kb.Shr(q0, c16), kb.Shl(q1, c16)))
					qs1 := kb.Select(kb.TU32, isOdd, q2, kb.BitOr(kb.Shr(q1, c16), kb.Shl(q2, c16)))
					sBase := kb.IAdd(kb.C8, ibBase)
					s0 := kb.LoadU32(blkU32, sBase)
					s1 := kb.LoadU32(blkU32, kb.IAdd(sBase, kb.C1))
					s2 := kb.LoadU32(blkU32, kb.IAdd(sBase, kb.C2))
					sg0 := kb.Select(kb.TU32, isOdd, s1, kb.BitOr(kb.Shr(s0, c16), kb.Shl(s1, c16)))
					sg1 := kb.Select(kb.TU32, isOdd, s2, kb.BitOr(kb.Shr(s1, c16), kb.Shl(s2, c16)))
					qss := [2]uint32{qs0, qs1}
					sgs := [2]uint32{sg0, sg1}
					for h := uint32(0); h < 2; h++ {
						qhB := kb.BitFieldUExtract(qh16, kb.M.ConstantU32(kb.TU32, h*8), kb.C8)
						scB := kb.BitFieldUExtract(sc16, kb.M.ConstantU32(kb.TU32, h*8), kb.C8)
						scLo := kb.BitAnd(scB, c0F)
						scHi := kb.Shr(scB, kb.C4)
						scLo2p1 := kb.IAdd(kb.Shl(scLo, kb.C1), kb.C1)
						scHi2p1 := kb.IAdd(kb.Shl(scHi, kb.C1), kb.C1)
						sc3Lo := kb.IAdd(scLo2p1, kb.Shl(scLo2p1, kb.C1))
						sc3Hi := kb.IAdd(scHi2p1, kb.Shl(scHi2p1, kb.C1))
						var gv2s [4]uint32
						for grp := uint32(0); grp < 4; grp++ {
							qsB := kb.BitFieldUExtract(qss[h], kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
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
							sLo := kb.BitFieldUExtract(sgs[h], kb.M.ConstantU32(kb.TU32, grp*8), kb.C4)
							sHi := kb.BitFieldUExtract(sgs[h], kb.M.ConstantU32(kb.TU32, grp*8+4), kb.C4)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, h*8+grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, h*8+grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeIQ2_XXS:
					uOff := kb.Shr(subOff, kb.C4) // subIdx*4: 0, 4, 8, 12
					var u [5]uint32
					for j := uint32(0); j < 5; j++ {
						u[j] = kb.LoadU32(blkU32, kb.IAdd(uOff, kb.M.ConstantU32(kb.TU32, j)))
					}
					for h := uint32(0); h < 2; h++ {
						aux0 := kb.Select(kb.TU32, isOdd, u[h*2+1], kb.BitOr(kb.Shr(u[h*2], c16), kb.Shl(u[h*2+1], c16)))
						aux1 := kb.Select(kb.TU32, isOdd, u[h*2+2], kb.BitOr(kb.Shr(u[h*2+1], c16), kb.Shl(u[h*2+2], c16)))
						scNib := kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, 28))
						sc2p1 := kb.IAdd(kb.Shl(scNib, kb.C1), kb.C1)
						sc3 := kb.IAdd(sc2p1, kb.Shl(sc2p1, kb.C1))
						var gv2s [4]uint32
						var sgns [4]uint32
						for grp := uint32(0); grp < 4; grp++ {
							gIdx := kb.BitFieldUExtract(aux0, kb.M.ConstantU32(kb.TU32, grp*8), kb.C8)
							sgnIdx := kb.BitAnd(kb.Shr(aux1, kb.M.ConstantU32(kb.TU32, grp*7)), c127)
							sgnW := kb.LoadSharedU32(smemSigns, ptrSSigns, kb.Shr(sgnIdx, kb.C2))
							sgns[grp] = kb.BitFieldUExtract(sgnW, kb.Shl(kb.BitAnd(sgnIdx, kb.C3), kb.C3), kb.C8)
							gv2s[grp] = kb.LoadSharedVec2U32(smemGrid, ptrSGrid, tV2U32, gIdx)
						}
						for grp := uint32(0); grp < 4; grp++ {
							gw0 := kb.Extract(kb.TU32, gv2s[grp], 0)
							gw1 := kb.Extract(kb.TU32, gv2s[grp], 1)
							sLo := kb.BitAnd(sgns[grp], c0F)
							sHi := kb.Shr(sgns[grp], kb.C4)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, h*8+grp*2)), emitSWAR4(gw0, sc3, sLo))
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, h*8+grp*2+1)), emitSWAR4(gw1, sc3, sHi))
						}
					}
				case gguf.TypeQ2_0:
					b := kb.Shr(kBase, kb.C6)
					base16 := kb.IAdd(kb.IMul(b, c9), kb.C1)
					for wIdx := uint32(0); wIdx < 4; wIdx++ {
						qw := kb.BitOr(
							kb.LoadU16AsU32(wU16, kb.IAdd(base16, kb.M.ConstantU32(kb.TU32, wIdx*2))),
							kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(base16, kb.M.ConstantU32(kb.TU32, wIdx*2+1))), c16),
						)
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8), kb.C8)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wIdx*4+bi)), kb.Select(kb.TU32, wRowOk, kb.LoadSharedU32(smemGrid, ptrSGrid, b8), kb.C0))
						}
					}
				}

				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBaseX, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, pX, wi))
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
					kb.M.Op(OpAccessChain, ptrSB, pB1, smemB, kb.IAdd(subBOff, kb.M.ConstantU32(kb.TU32, 16*18+ks*4)))
					b0 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, pB0, cColMajor, c18)
					b1 := kb.M.NewID()
					kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, pB1, cColMajor, c18)
					for hm := uint32(0); hm < 4; hm++ {
						pA := kb.M.NewID()
						kb.M.Op(OpAccessChain, ptrSA, pA, smemA, kb.M.ConstantU32(kb.TU32, hm*16*18+ks*4))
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
					mInWG := kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm)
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

		// Epilogue: FUSED SwiGLU + Per-32 (or Per-64) S8 Quantization through free smemB (4,608 u32s >= 4,096 u32s)!
		// smemB[0..2047] = Gate[16, 128], smemB[2048..4095] = Up[16, 128]
		outS8U32 := kb.U64ToBuf(kb.PtrBufU32, outS8Addr)
		outScBuf := kb.U64ToBuf(kb.PtrBufF32, outScAddr)
		nDiv4 := kb.Shr(N, kb.C2)
		nBlkQ := kb.Shr(N, kb.C5)
		if quantBlk == 64 {
			nBlkQ = kb.Shr(N, kb.C6)
		}
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
		cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
		isPackLeader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		packU32Col := kb.Shr(lane, kb.C2)
		c2048 := kb.M.ConstantU32(kb.TU32, 2048)
		upSmOff := kb.Select(kb.TU32, kb.IEq(subIsUp, kb.C0), kb.C0, c2048)

		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				cLoc := kb.IAdd(kb.Shl(subN, kb.C5), kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane)) // 0..127
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx)) // 0..15
					smIdx := kb.IAdd(upSmOff, kb.IAdd(kb.Shl(rm, kb.C7), cLoc))
					fv := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, fv, accF32[ci][eIdx])
					kb.StoreSharedU32(smemB, ptrSB, smIdx, kb.F32ToU32Bits(fv))
				}
			}
			kb.WorkgroupBarrier()

			// 8 waves x 2 rows/wave = 16 rows! Each wave quantizes all 128 cols (4x32 or 2x64)!
			for rr := uint32(0); rr < 2; rr++ {
				r16 := kb.IAdd(kb.Shl(subID, kb.C1), kb.M.ConstantU32(kb.TU32, rr))
				mInWG := kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), r16)
				mLoc := kb.IAdd(mLocalBase, mInWG)
				kb.If(kb.ULt(mLoc, tokCnt), func() {
					rowBase := kb.Shl(r16, kb.C7) // r16 * 128
					outRow := kb.IAdd(outOff, mLoc)
					outRowV4 := kb.IMul(outRow, nDiv4)
					outRowSc := kb.IMul(outRow, nBlkQ)
					for pair := uint32(0); pair < 2; pair++ {
						colBase := kb.M.ConstantU32(kb.TU32, pair*64)
						idx0 := kb.IAdd(rowBase, kb.IAdd(colBase, lane))
						idx1 := kb.IAdd(idx0, kb.C32)
						g0 := kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, idx0))
						u0 := kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(c2048, idx0)))
						s0 := kb.FMul(kb.SiLU(g0), u0)
						g1 := kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, idx1))
						u1 := kb.U32BitsToF32(kb.LoadSharedU32(smemB, ptrSB, kb.IAdd(c2048, idx1)))
						s1 := kb.FMul(kb.SiLU(g1), u1)

						if quantBlk == 64 {
							maxAbs := kb.SubgroupFMax(kb.FMax(kb.FAbs(s0), kb.FAbs(s1)))
							sc := kb.FMul(maxAbs, cfInv127)
							invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
							blkGlob := kb.IAdd(kb.Shr(tileNBase, kb.C6), kb.M.ConstantU32(kb.TU32, pair))
							kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.ULt(blkGlob, nBlkQ)), func() {
								kb.StoreF32(outScBuf, kb.IAdd(outRowSc, blkGlob), sc)
							})
							for h := uint32(0); h < 2; h++ {
								sv := s0
								if h == 1 {
									sv = s1
								}
								q0 := kb.BitAnd(kb.BitcastU32(f32ToClampedS8(kb, kb.FMul(sv, invSc), cfNeg127, cf127)), cFF)
								pk := kb.BitOr(
									kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
									kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
								)
								u32Col := kb.IAdd(kb.Shr(kb.IAdd(tileNBase, colBase), kb.C2), kb.IAdd(kb.M.ConstantU32(kb.TU32, h*8), packU32Col))
								kb.If(kb.LogAnd(isPackLeader, kb.ULt(u32Col, nDiv4)), func() {
									kb.StoreU32(outS8U32, kb.IAdd(outRowV4, u32Col), pk)
								})
							}
						} else {
							for h := uint32(0); h < 2; h++ {
								sv := s0
								if h == 1 {
									sv = s1
								}
								maxAbs := kb.SubgroupFMax(kb.FAbs(sv))
								sc := kb.FMul(maxAbs, cfInv127)
								invSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
								blkGlob := kb.IAdd(kb.Shr(tileNBase, kb.C5), kb.M.ConstantU32(kb.TU32, pair*2+h))
								kb.If(kb.LogAnd(kb.IEq(lane, kb.C0), kb.ULt(blkGlob, nBlkQ)), func() {
									kb.StoreF32(outScBuf, kb.IAdd(outRowSc, blkGlob), sc)
								})
								q0 := kb.BitAnd(kb.BitcastU32(f32ToClampedS8(kb, kb.FMul(sv, invSc), cfNeg127, cf127)), cFF)
								pk := kb.BitOr(
									kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
									kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
								)
								u32Col := kb.IAdd(kb.Shr(kb.IAdd(tileNBase, colBase), kb.C2), kb.IAdd(kb.M.ConstantU32(kb.TU32, h*8), packU32Col))
								kb.If(kb.LogAnd(isPackLeader, kb.ULt(u32Col, nDiv4)), func() {
									kb.StoreU32(outS8U32, kb.IAdd(outRowV4, u32Col), pk)
								})
							}
						}
					}
				})
			}
			if hm < 3 {
				kb.WorkgroupBarrier()
			}
		}
		_ = wU16
	})
	_ = smemSigns
	_ = ptrSSigns
	return kb.EndMain()
}

// GroupedFusedMoEDownS8V2TailShader dispatches the fastest M64 tail-tile Down kernel per dtype:
// - IQ4_NL: M64 x N128 (2M x 4N, 2 threads/row, ONLY 4 tiles/wave -> VGPR<=120, W/SM=12, LDS=16 KB!)
// - Q2_0 / Q5_0: M64 x N256 (1M x 8N, 1 thread/row, 10 WGs instead of 20 -> 1.54x faster!)
func GroupedFusedMoEDownS8V2TailShader(dType gguf.TensorType) []uint32 {
	if dType == gguf.TypeIQ4_NL {
		return groupedFusedMoEDownS8V2TailIQ4M64N128()
	}
	return groupedFusedMoEDownS8V2TailM64N256(dType)
}

// MoEDownTailNTile returns the N-tile width for GroupedFusedMoEDownS8V2TailShader(dType).
func MoEDownTailNTile(dType gguf.TensorType) uint32 {
	if dType == gguf.TypeIQ4_NL {
		return 128
	}
	return 256
}

func groupedFusedMoEDownS8V2TailIQ4M64N128() []uint32 {
	const localX = 256
	const mTile = 64
	const smStride = 18
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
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

	// LDS: smemA(4,608) + smemB(9,216) + smemLut(1,024) + smemD(1,024) + smemXSc(512) = 16,384 B (4 WGs/CU ready!)
	smemA, ptrSA := kb.DeclareWorkgroupU32(mTile * smStride)
	smemB, ptrSB := kb.DeclareWorkgroupU32(128 * smStride)
	smemD, ptrSD := kb.DeclareWorkgroupF32(256)
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(mTile * 2)
	smemLut, ptrSLut := kb.DeclareWorkgroupU32(256)

	kb.BeginMain(localX)

	// ONLY 4 tiles/wave (2M x 2N = 32 VGPRs instead of 64!) -> VGPR <= 120, W/SM = 12 (3 WGs/CU = 24 waves/CU!)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var accF32 [4][8]uint32
	for ti := 0; ti < 4; ti++ {
		for e := 0; e < 8; e++ {
			accF32[ti][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accF32[ti][e], StorageFunction)
		}
	}
	for ti := 0; ti < 4; ti++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accF32[ti][e], kb.CF0)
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
	subM := kb.Shr(subID, kb.C2)    // 0..1 (32 rows each -> 64 rows!)
	subN := kb.BitAnd(subID, kb.C3) // 0..3 (32 cols each -> 128 cols!)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cFF00 := kb.M.ConstantU32(kb.TU32, 0xFF00)
	c15 := kb.M.ConstantU32(kb.TU32, 15)

	lutS8 := kb.U64ToBuf(kb.PtrBufS8, lutAddr)
	sLo := kb.M.NewID()
	kb.M.Op(OpSConvert, kb.TS32, sLo, kb.LoadS8(lutS8, kb.BitAnd(lid, c15)))
	sHi := kb.M.NewID()
	kb.M.Op(OpSConvert, kb.TS32, sHi, kb.LoadS8(lutS8, kb.Shr(lid, kb.C4)))
	kb.StoreSharedU32(smemLut, ptrSLut, lid, kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), cFF), kb.C8)))
	kb.WorkgroupBarrier()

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
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlkX := kb.Shr(K, kb.C5)

		// 2 threads/row for 128 weight rows (EXACT same 5 LoadU32s + 16 LUT lookups as M128!)
		wRowLoc := kb.Shr(lid, kb.C1)  // 0..127
		wHalf := kb.BitAnd(lid, kb.C1) // 0..1
		isFirstH := kb.IEq(wHalf, kb.C0)
		wSmOff := kb.IAdd(kb.IMul(wRowLoc, cStride), kb.Shl(wHalf, kb.C3))
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(kb.TU32, wRowOk, wRowGlob, kb.C0)
		rowBytes := kb.IMul(kb.Shr(K, kb.C5), kb.M.ConstantU32(kb.TU32, 18))
		wU32 := kb.U64ToBuf(kb.PtrBufU32, kb.IAddU64(bdaDown, kb.IMulU64(kb.U32ToU64(wRowSafe), kb.U32ToU64(rowBytes))))
		dIdx := kb.IAdd(kb.IMul(wHalf, c128), wRowLoc)

		// 1 LoadVec4U32 per thread for 64 X_S8 rows!
		ldRow0 := kb.Shr(lid, kb.C2)
		ldColV4 := kb.BitAnd(lid, kb.C3)
		ldColU32 := kb.Shl(ldColV4, kb.C2)
		smBaseX := kb.IAdd(kb.IMul(ldRow0, cStride), ldColU32)
		mLocX := kb.IAdd(mLocalBase, ldRow0)
		rowSafeX := kb.Select(kb.TU32, kb.ULt(mLocX, tokCnt), kb.IAdd(outOff, mLocX), kb.C0)
		v4OffX := kb.IAdd(kb.IMul(rowSafeX, kDiv16), ldColV4)
		xRowBuf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4OffX), kb.M.ConstantU64(kb.TU64, 16))))

		c9 := kb.M.ConstantU32(kb.TU32, 9)
		c63 := kb.M.ConstantU32(kb.TU32, 63)
		scBlkHalf := kb.BitAnd(kb.Shr(lid, kb.C6), kb.C1)
		scRowM := kb.BitAnd(lid, c63)
		scMLoc := kb.IAdd(mLocalBase, scRowM)
		isScLid := kb.ULt(lid, c128)
		scOk := kb.LogAnd(isScLid, kb.ULt(scMLoc, tokCnt))
		scRowBase := kb.IMul(kb.Select(kb.TU32, scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)

		subMBase := kb.Shl(subM, kb.C5) // 0 or 32
		subNBase := kb.Shl(subN, kb.C5) // 0, 32, 64, 96
		subMOff := kb.IMul(subMBase, cStride)
		subNOff := kb.IMul(subNBase, cStride)
		matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		emitWMMA := func() {
			for sb := uint32(0); sb < 2; sb++ {
				scOffW := kb.M.ConstantU32(kb.TU32, sb*128)
				scOffX := kb.M.ConstantU32(kb.TU32, sb*mTile)
				wSc0 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(scOffW, kb.IAdd(subNBase, rnLane)))
				wSc1 := kb.LoadSharedF32(smemD, ptrSD, kb.IAdd(scOffW, kb.IAdd(subNBase, kb.IAdd(c16, rnLane))))
				var b0Arr [2]uint32
				var b1Arr [2]uint32
				for kLoc := uint32(0); kLoc < 2; kLoc++ {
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
				for hm := uint32(0); hm < 2; hm++ {
					mOff := kb.IAdd(subMOff, kb.M.ConstantU32(kb.TU32, hm*16*smStride))
					c0 := cNullS32
					c1 := cNullS32
					for kLoc := uint32(0); kLoc < 2; kLoc++ {
						ks := sb*2 + kLoc
						pA := kb.M.NewID()
						kb.M.Op(OpAccessChain, ptrSA, pA, smemA, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*4)))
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

		type iq4Pref struct {
			x0, xSc, wD uint32
			wQ          [4]uint32
		}
		issuePref := func(kBase uint32) iq4Pref {
			var p iq4Pref
			p.x0 = kb.LoadVec4U32(xRowBuf, kb.Shr(kBase, kb.C4))
			blkIdx := kb.IAdd(kb.Shr(kBase, kb.C5), scBlkHalf)
			p.xSc = kb.Select(kb.TF32, scOk, kb.LoadF32(xScBuf, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
			pairU32 := kb.IMul(kb.Shr(kBase, kb.C6), c9)
			uOff := kb.IAdd(pairU32, kb.Shl(wHalf, kb.C2))
			u0 := kb.LoadU32(wU32, uOff)
			u1 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C1))
			u2 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C2))
			u3 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C3))
			u4 := kb.LoadU32(wU32, kb.IAdd(uOff, kb.C4))
			p.wD = kb.Select(kb.TU32, isFirstH, u0, kb.Shr(u0, c16))
			p.wQ[0] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u0, c16), kb.Shl(u1, c16)), u1)
			p.wQ[1] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u1, c16), kb.Shl(u2, c16)), u2)
			p.wQ[2] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u2, c16), kb.Shl(u3, c16)), u3)
			p.wQ[3] = kb.Select(kb.TU32, isFirstH, kb.BitOr(kb.Shr(u3, c16), kb.Shl(u4, c16)), u4)
			return p
		}
		commitPref := func(p iq4Pref) {
			kb.If(isScLid, func() {
				kb.StoreSharedF32(smemXSc, ptrSXSc, lid, p.xSc)
			})
			for wi := uint32(0); wi < 4; wi++ {
				kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBaseX, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, p.x0, wi))
			}
			kb.StoreSharedF32(smemD, ptrSD, dIdx, kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(p.wD), kb.CF0))
			for wi := uint32(0); wi < 4; wi++ {
				qw := p.wQ[wi]
				var v [4]uint32
				for j := uint32(0); j < 4; j++ {
					b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8)
					v[j] = kb.LoadSharedU32(smemLut, ptrSLut, b8)
				}
				pLo := kb.BitOr(
					kb.BitOr(kb.BitAnd(v[0], cFF), kb.Shl(kb.BitAnd(v[1], cFF), kb.C8)),
					kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF), c16), kb.Shl(kb.BitAnd(v[3], cFF), kb.M.ConstantU32(kb.TU32, 24))),
				)
				pHi := kb.BitOr(
					kb.BitOr(kb.Shr(v[0], kb.C8), kb.BitAnd(v[1], cFF00)),
					kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF00), kb.C8), kb.Shl(kb.BitAnd(v[3], cFF00), c16)),
				)
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wi)), pLo)
				kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, 4+wi)), pHi)
			}
		}

		commitPref(issuePref(kb.C0))
		kb.WorkgroupBarrier()
		kb.ForU32(c64, K, c64, func(kNext uint32) {
			pref := issuePref(kNext)
			emitWMMA()
			kb.WorkgroupBarrier()
			commitPref(pref)
			kb.WorkgroupBarrier()
		})
		emitWMMA()
		kb.WorkgroupBarrier()

		outU32 := kb.U64ToBuf(kb.PtrBufU32, outF16Addr)
		nDiv2 := kb.Shr(N, kb.C1)
		isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for hm := uint32(0); hm < 2; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				nGlob := kb.IAdd(tileNBase, kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane)))
				nOk := kb.ULt(nGlob, N)
				nPair := kb.Shr(nGlob, kb.C1)
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
					mLoc := kb.IAdd(mLocalBase, kb.IAdd(subMBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm)))
					v := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, v, accF32[ci][eIdx])
					v1 := kb.SubgroupShuffleXorF32(v, kb.C1)
					pk := kb.PackHalf2x16(v, v1)
					kb.If(kb.LogAnd(kb.LogAnd(kb.ULt(mLoc, tokCnt), nOk), isEvenCol), func() {
						kb.StoreU32(outU32, kb.IAdd(kb.IMul(kb.IAdd(outOff, mLoc), nDiv2), nPair), pk)
					})
				}
			}
		}
	})
	return kb.EndMain()
}

func groupedFusedMoEDownS8V2TailM64N256(dType gguf.TensorType) []uint32 {
	const localX = 256
	const mTile = 64
	isIQ4 := dType == gguf.TypeIQ4_NL
	isQ2 := dType == gguf.TypeQ2_0
	isK64 := isIQ4 || isQ2
	isDual32 := isIQ4

	kStep := uint32(32)
	smStride := uint32(10)
	ksCount := uint32(2)
	if isK64 {
		kStep = 64
		smStride = 18
		ksCount = 4
	}

	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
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

	// LDS: smemA(4,608) + smemB(18,432) + smemLut(1,024) + smemD(2,048) + smemXSc(512) = 26,624 B <= 32 KB!
	smemA, ptrSA := kb.DeclareWorkgroupU32(mTile * smStride)
	smemB, ptrSB := kb.DeclareWorkgroupU32(256 * smStride)
	nScD := uint32(256)
	nScX := uint32(mTile)
	if isDual32 {
		nScD = 512
		nScX = mTile * 2
	}
	smemD, ptrSD := kb.DeclareWorkgroupF32(nScD)
	smemXSc, ptrSXSc := kb.DeclareWorkgroupF32(nScX)
	var smemLut, ptrSLut uint32
	if isIQ4 || isQ2 {
		smemLut, ptrSLut = kb.DeclareWorkgroupU32(256)
	}

	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var accF32 [8][8]uint32
	for ti := 0; ti < 8; ti++ {
		for e := 0; e < 8; e++ {
			accF32[ti][e] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, accF32[ti][e], StorageFunction)
		}
	}
	for ti := 0; ti < 8; ti++ {
		for e := 0; e < 8; e++ {
			kb.M.Op(OpStore, accF32[ti][e], kb.CF0)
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
	subID := kb.Shr(lid, kb.C5) // 0..7 (1M x 8N: each wave covers 64M x 32N!)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	c15 := kb.M.ConstantU32(kb.TU32, 15)

	// Initialize LDS LUT ONCE per WG!
	if isIQ4 {
		lutS8 := kb.U64ToBuf(kb.PtrBufS8, lutAddr)
		sLo := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS32, sLo, kb.LoadS8(lutS8, kb.BitAnd(lid, c15)))
		sHi := kb.M.NewID()
		kb.M.Op(OpSConvert, kb.TS32, sHi, kb.LoadS8(lutS8, kb.Shr(lid, kb.C4)))
		pk := kb.BitOr(kb.BitAnd(kb.BitcastU32(sLo), cFF), kb.Shl(kb.BitAnd(kb.BitcastU32(sHi), cFF), kb.C8))
		kb.StoreSharedU32(smemLut, ptrSLut, lid, pk)
		kb.WorkgroupBarrier()
	} else if isQ2 {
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

		tileNBase := kb.IMul(wgN, c256)
		xScBuf := kb.U64ToBuf(kb.PtrBufF32, xScAddr)
		kDiv16 := kb.Shr(K, kb.C4)
		nBlkX := kb.Shr(K, kb.C5)
		if isQ2 {
			nBlkX = kb.Shr(K, kb.C6)
		}

		// 1 thread per weight row (lid = 0..255)!
		wRowLoc := lid
		wRowGlob := kb.IAdd(tileNBase, wRowLoc)
		wRowOk := kb.ULt(wRowGlob, N)
		wRowSafe := kb.Select(kb.TU32, wRowOk, wRowGlob, kb.C0)
		wSmOff := kb.IMul(wRowLoc, cStride)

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

		subNBase := kb.Shl(subID, kb.C5) // 0, 32, 64, ..., 224
		subNOff := kb.IMul(subNBase, cStride)
		matOps := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
		rnLane := kb.BitAnd(lane, c15)
		rmBase := kb.Shl(kb.Shr(lane, kb.C4), kb.C3)

		emitDownWMMA := func() {
			nSubBlks := uint32(1)
			ksPerBlk := ksCount
			if isDual32 {
				nSubBlks = 2
				ksPerBlk = 2
			}
			for sb := uint32(0); sb < nSubBlks; sb++ {
				scOffW := kb.M.ConstantU32(kb.TU32, sb*256)
				scOffX := kb.M.ConstantU32(kb.TU32, sb*mTile)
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
					c0 := cNullS32
					c1 := cNullS32
					for kLoc := uint32(0); kLoc < ksPerBlk; kLoc++ {
						ks := sb*2 + kLoc
						pA := kb.M.NewID()
						kb.M.Op(OpAccessChain, ptrSA, pA, smemA, kb.M.ConstantU32(kb.TU32, hm*16*smStride+ks*4))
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
						mInWG := kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm)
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
			// X_S8: 64 rows x 4 uvec4 = 256 uvec4 -> EXACT 1 LoadVec4U32 per thread!
			ldRow0 := kb.Shr(lid, kb.C2)
			ldColV4 := kb.BitAnd(lid, kb.C3)
			ldColU32 := kb.Shl(ldColV4, kb.C2)
			smBaseX := kb.IAdd(kb.IMul(ldRow0, cStride), ldColU32)
			mLocX := kb.IAdd(mLocalBase, ldRow0)
			rowSafeX := kb.Select(kb.TU32, kb.ULt(mLocX, tokCnt), kb.IAdd(outOff, mLocX), kb.C0)
			v4OffX := kb.IAdd(kb.IMul(rowSafeX, kDiv16), ldColV4)
			xRowBuf := kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(xS8Addr, kb.IMulU64(kb.U32ToU64(v4OffX), kb.M.ConstantU64(kb.TU64, 16))))

			c9 := kb.M.ConstantU32(kb.TU32, 9)
			c63 := kb.M.ConstantU32(kb.TU32, 63)
			c128 := kb.M.ConstantU32(kb.TU32, 128)
			scBlkHalf := kb.BitAnd(kb.Shr(lid, kb.C6), kb.C1) // 0 for lid 0..63, 1 for lid 64..127 (clamped to 0/1 for safe OOB load!)
			scRowM := kb.BitAnd(lid, c63)
			scMLoc := kb.IAdd(mLocalBase, scRowM)
			isScLid := kb.ULt(lid, c64)
			if isDual32 {
				isScLid = kb.ULt(lid, c128)
			}
			scOk := kb.LogAnd(isScLid, kb.ULt(scMLoc, tokCnt))
			scRowBase := kb.IMul(kb.Select(kb.TU32, scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)
			cFF00 := kb.M.ConstantU32(kb.TU32, 0xFF00)

			type tailPref struct {
				x0  uint32
				xSc uint32
				u   [9]uint32
				odd uint32
			}
			issuePref := func(kBase uint32) tailPref {
				var p tailPref
				p.x0 = kb.LoadVec4U32(xRowBuf, kb.Shr(kBase, kb.C4))
				if isIQ4 {
					blkIdx := kb.IAdd(kb.Shr(kBase, kb.C5), scBlkHalf)
					p.xSc = kb.Select(kb.TF32, kb.LogAnd(isScLid, scOk), kb.LoadF32(xScBuf, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					pairU32 := kb.IMul(kb.Shr(kBase, kb.C6), c9)
					for j := uint32(0); j < 9; j++ {
						p.u[j] = kb.LoadU32(wU32, kb.IAdd(pairU32, kb.M.ConstantU32(kb.TU32, j)))
					}
				} else {
					blkIdx := kb.Shr(kBase, kb.C6)
					p.xSc = kb.Select(kb.TF32, kb.LogAnd(isScLid, scOk), kb.LoadF32(xScBuf, kb.IAdd(scRowBase, blkIdx)), kb.CF0)
					pairU32 := kb.IMul(kb.Shr(blkIdx, kb.C1), c9)
					p.odd = kb.INe(kb.BitAnd(blkIdx, kb.C1), kb.C0)
					uBase := kb.IAdd(pairU32, kb.Select(kb.TU32, p.odd, kb.C4, kb.C0))
					for j := uint32(0); j < 5; j++ {
						p.u[j] = kb.LoadU32(wU32, kb.IAdd(uBase, kb.M.ConstantU32(kb.TU32, j)))
					}
				}
				return p
			}
			commitPref := func(p tailPref) {
				kb.If(isScLid, func() {
					kb.StoreSharedF32(smemXSc, ptrSXSc, lid, p.xSc)
				})
				for wi := uint32(0); wi < 4; wi++ {
					kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBaseX, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, p.x0, wi))
				}
				if isIQ4 {
					// Block 0 (cols 0..31): d in u[0] lo16, qs in (u[0]>>16 | u[1]<<16) .. (u[3]>>16 | u[4]<<16)
					kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(p.u[0]), kb.CF0))
					// Block 1 (cols 32..63): d in u[4] hi16, qs in u[5]..u[8]
					kb.StoreSharedF32(smemD, ptrSD, kb.IAdd(c256, wRowLoc), kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(kb.Shr(p.u[4], c16)), kb.CF0))
					for h := uint32(0); h < 2; h++ {
						for wi := uint32(0); wi < 4; wi++ {
							var qw uint32
							if h == 0 {
								qw = kb.BitOr(kb.Shr(p.u[wi], c16), kb.Shl(p.u[wi+1], c16))
							} else {
								qw = p.u[5+wi]
							}
							var v [4]uint32
							for j := uint32(0); j < 4; j++ {
								b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, j*8), kb.C8)
								v[j] = kb.LoadSharedU32(smemLut, ptrSLut, b8)
							}
							pLo := kb.BitOr(
								kb.BitOr(kb.BitAnd(v[0], cFF), kb.Shl(kb.BitAnd(v[1], cFF), kb.C8)),
								kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF), c16), kb.Shl(kb.BitAnd(v[3], cFF), kb.M.ConstantU32(kb.TU32, 24))),
							)
							pHi := kb.BitOr(
								kb.BitOr(kb.Shr(v[0], kb.C8), kb.BitAnd(v[1], cFF00)),
								kb.BitOr(kb.Shl(kb.BitAnd(v[2], cFF00), kb.C8), kb.Shl(kb.BitAnd(v[3], cFF00), c16)),
							)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, h*8+wi)), pLo)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, h*8+4+wi)), pHi)
						}
					}
				} else {
					dRaw := kb.Select(kb.TU32, p.odd, kb.Shr(p.u[0], c16), p.u[0])
					kb.StoreSharedF32(smemD, ptrSD, wRowLoc, kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(dRaw), kb.CF0))
					for wIdx := uint32(0); wIdx < 4; wIdx++ {
						qw := kb.Select(kb.TU32, p.odd, p.u[wIdx+1], kb.BitOr(kb.Shr(p.u[wIdx], c16), kb.Shl(p.u[wIdx+1], c16)))
						for bi := uint32(0); bi < 4; bi++ {
							b8 := kb.BitFieldUExtract(qw, kb.M.ConstantU32(kb.TU32, bi*8), kb.C8)
							kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wIdx*4+bi)), kb.LoadSharedU32(smemLut, ptrSLut, b8))
						}
					}
				}
			}

			commitPref(issuePref(kb.C0))
			kb.WorkgroupBarrier()
			kb.ForU32(cKStep, K, cKStep, func(kNext uint32) {
				pref := issuePref(kNext)
				emitDownWMMA()
				kb.WorkgroupBarrier()
				commitPref(pref)
				kb.WorkgroupBarrier()
			})
			emitDownWMMA()
			kb.WorkgroupBarrier()
		} else {
			// Q5_0 (K_step = 32, 22B = 11 u16s)
			xV4Buf := kb.U64ToBuf(kb.PtrBufVec4U32, xS8Addr)
			xRow32 := kb.Shr(lid, kb.C1) // 0..127 -> only lid < 128 loads 64 rows x 2 uvec4
			xHalf32 := kb.BitAnd(lid, kb.C1)
			isXLd32 := kb.ULt(xRow32, c64)
			smBaseX32 := kb.IAdd(kb.IMul(xRow32, cStride), kb.Shl(xHalf32, kb.C2))
			mLoc32 := kb.IAdd(mLocalBase, xRow32)
			mOk32 := kb.LogAnd(isXLd32, kb.ULt(mLoc32, tokCnt))
			rowSafe32 := kb.Select(kb.TU32, mOk32, kb.IAdd(outOff, mLoc32), kb.C0)
			c11 := kb.M.ConstantU32(kb.TU32, 11)
			cS16 := kb.M.ConstantS32(kb.TS32, 16)
			c24 := kb.M.ConstantU32(kb.TU32, 24)
			isScLid := kb.ULt(lid, c64)
			scMLoc := kb.IAdd(mLocalBase, kb.Select(kb.TU32, isScLid, lid, kb.C0))
			scOk := kb.ULt(scMLoc, tokCnt)
			scRowBase := kb.IMul(kb.Select(kb.TU32, scOk, kb.IAdd(outOff, scMLoc), kb.C0), nBlkX)

			kb.ForU32(kb.C0, K, cKStep, func(kBase uint32) {
				blkIdx := kb.Shr(kBase, kb.C5)
				kb.If(isScLid, func() {
					kb.StoreSharedF32(smemXSc, ptrSXSc, lid, kb.Select(kb.TF32, scOk, kb.LoadF32(xScBuf, kb.IAdd(scRowBase, blkIdx)), kb.CF0))
				})
				kb.If(isXLd32, func() {
					xv := kb.LoadVec4U32(xV4Buf, kb.IAdd(kb.IMul(rowSafe32, kDiv16), kb.IAdd(kb.Shr(kBase, kb.C4), xHalf32)))
					for wi := uint32(0); wi < 4; wi++ {
						kb.StoreSharedU32(smemA, ptrSA, kb.IAdd(smBaseX32, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, xv, wi))
					}
				})
				b16 := kb.IMul(blkIdx, c11)
				dVal := kb.Select(kb.TF32, wRowOk, kb.UnpackFP16Low(kb.LoadU16AsU32(wU16, b16)), kb.CF0)
				kb.StoreSharedF32(smemD, ptrSD, wRowLoc, dVal)
				qh := kb.BitOr(kb.LoadU16AsU32(wU16, kb.IAdd(b16, kb.C1)), kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(b16, kb.C2)), c16))
				for wi := uint32(0); wi < 4; wi++ {
					qs32 := kb.BitOr(
						kb.LoadU16AsU32(wU16, kb.IAdd(b16, kb.M.ConstantU32(kb.TU32, 3+wi*2))),
						kb.Shl(kb.LoadU16AsU32(wU16, kb.IAdd(b16, kb.M.ConstantU32(kb.TU32, 4+wi*2))), c16),
					)
					var loB [4]uint32
					var hiB [4]uint32
					for j := uint32(0); j < 4; j++ {
						b8 := kb.BitFieldUExtract(qs32, kb.M.ConstantU32(kb.TU32, j*8), kb.C8)
						lo4 := kb.BitAnd(b8, c15)
						hi4 := kb.Shr(b8, kb.C4)
						hbLo := kb.BitFieldUExtract(qh, kb.M.ConstantU32(kb.TU32, wi*4+j), kb.C1)
						hbHi := kb.BitFieldUExtract(qh, kb.M.ConstantU32(kb.TU32, 16+wi*4+j), kb.C1)
						vLoS := kb.M.NewID()
						kb.M.Op(OpISub, kb.TS32, vLoS, kb.BitcastS32(kb.BitOr(lo4, kb.Shl(hbLo, kb.C4))), cS16)
						vHiS := kb.M.NewID()
						kb.M.Op(OpISub, kb.TS32, vHiS, kb.BitcastS32(kb.BitOr(hi4, kb.Shl(hbHi, kb.C4))), cS16)
						loB[j] = kb.BitAnd(kb.BitcastU32(vLoS), cFF)
						hiB[j] = kb.BitAnd(kb.BitcastU32(vHiS), cFF)
					}
					pLo := kb.BitOr(kb.BitOr(loB[0], kb.Shl(loB[1], kb.C8)), kb.BitOr(kb.Shl(loB[2], c16), kb.Shl(loB[3], c24)))
					pHi := kb.BitOr(kb.BitOr(hiB[0], kb.Shl(hiB[1], kb.C8)), kb.BitOr(kb.Shl(hiB[2], c16), kb.Shl(hiB[3], c24)))
					kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, wi)), pLo)
					kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(wSmOff, kb.M.ConstantU32(kb.TU32, 4+wi)), pHi)
				}
				kb.WorkgroupBarrier()
				emitDownWMMA()
				kb.WorkgroupBarrier()
			})
		}

		// Epilogue: store packed FP16 directly to outF16Addr[outOff + mLoc, nGlob]
		outU32 := kb.U64ToBuf(kb.PtrBufU32, outF16Addr)
		nDiv2 := kb.Shr(N, kb.C1)
		isEvenCol := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				ci := hm*2 + hn
				nGlob := kb.IAdd(tileNBase, kb.IAdd(subNBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), rnLane)))
				nOk := kb.ULt(nGlob, N)
				nPair := kb.Shr(nGlob, kb.C1)
				for eIdx := uint32(0); eIdx < 8; eIdx++ {
					rm := kb.IAdd(rmBase, kb.M.ConstantU32(kb.TU32, eIdx))
					mLoc := kb.IAdd(mLocalBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), rm))
					v := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, v, accF32[ci][eIdx])
					v1 := kb.SubgroupShuffleXorF32(v, kb.C1)
					pk := kb.PackHalf2x16(v, v1)
					kb.If(kb.LogAnd(kb.LogAnd(kb.ULt(mLoc, tokCnt), nOk), isEvenCol), func() {
						kb.StoreU32(outU32, kb.IAdd(kb.IMul(kb.IAdd(outOff, mLoc), nDiv2), nPair), pk)
					})
				}
			}
		}
		_ = wU16
		_ = wU32
	})
	_ = smemLut
	_ = ptrSLut
	return kb.EndMain()
}
