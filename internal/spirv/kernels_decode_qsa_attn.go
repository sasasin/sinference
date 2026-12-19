package spirv

// QSAAttentionSplitReducePushConst is the 32-byte push constant for QSAAttentionGQASplitKVReduceShader.
type QSAAttentionSplitReducePushConst struct {
	PartAddr  uint64 // [T, 24, NumSplits, 260] F32 (256 acc + m + l + 2 pad; 65 vec4f32 per split)
	QFullAddr uint64 // [T, 24 * 512] F32 (for gate [256..511])
	OutAddr   uint64 // [T, 24 * 256] F32
	NumSplits uint32 // 1..32
	Pad       uint32
}

// QSAAttentionSplitPartStrideF32 is the per-(tok, qh, split) stride in float32 elements (16B-aligned).
const QSAAttentionSplitPartStrideF32 = 260

// QSAAttentionGQASplitKVStage1Shader is a GQA-grouped (12 Q heads per 1 KV head) Split-KV FlashDecoding
// Stage-1 kernel for INT8 QSA KV caches (NHead=24, NHeadKV=2, HeadDim=256).
//
// Key improvements over QSAAttentionBatchV2Shader:
//   - Grid = (2, T, NumSplits) instead of (24, T, 1): saturates all 64 RDNA4 CUs even at T=1 (NumSplits=32 -> 64 WGs).
//   - local_size_x = 384 (12 Wave32s = 1 wave per Q head of the KV head): all 12 Q heads cooperatively load
//     12 KV tokens (K + V + scales) ONCE into 6,240 B LDS (0 bank conflicts) and share them across all 12 Q heads,
//     cutting KV cache bandwidth, page-table lookups, and SysRAM GTT miss PCIe traffic by 12x!
//   - Reuses QSAAttentionBatchPushConst (OutAddr = PartAddr, Pad = NumSplits [1..32]).
//   - Pure FP32 Q math (0-ULP equivalent to QSAAttentionBatchV2Shader; no Q quantization error on softmax logits).
func QSAAttentionGQASplitKVStage1Shader() []uint32 {
	const localX = 384 // 12 Wave32s (1 wave per Q head in the 12:1 GQA group)
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	// LDS: 12 KV tokens x (64 u32 K + 64 u32 V + 1 f32 kSc + 1 f32 vSc) = 6,240 bytes (0 bank conflicts).
	smemK, ptrSK := kb.DeclareWorkgroupU32(12 * 64)
	smemV, ptrSV := kb.DeclareWorkgroupU32(12 * 64)
	smemKSc, ptrSKSc := kb.DeclareWorkgroupF32(12)
	smemVSc, ptrSVSc := kb.DeclareWorkgroupF32(12)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
	vEffPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEffPage, StorageFunction)
	vEffK := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffK, StorageFunction)
	vEffV := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffV, StorageFunction)
	vEffKSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffKSc, StorageFunction)
	vEffVSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffVSc, StorageFunction)
	var vAcc [8]uint32
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vAcc[j], StorageFunction)
	}
	for j := 0; j < 8; j++ {
		kb.M.Op(OpStore, vAcc[j], kb.CF0)
	}
	cNegHuge := kb.M.ConstantF32(kb.TF32, -1e30)
	kb.M.Op(OpStore, vMax, cNegHuge)
	kb.M.Op(OpStore, vSum, kb.CF0)

	kvh := kb.WGIdX()   // 0 or 1
	tok := kb.WGIdY()   // 0..T-1
	split := kb.WGIdZ() // 0..numSplits-1
	lid := kb.LocalIdx()
	lane := kb.SubLane()        // 0..31
	subID := kb.Shr(lid, kb.C5) // 0..11

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c65 := kb.M.ConstantU32(kb.TU32, 65)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c257 := kb.M.ConstantU32(kb.TU32, 257)
	c260 := kb.M.ConstantU32(kb.TU32, QSAAttentionSplitPartStrideF32)
	c3072 := kb.M.ConstantU32(kb.TU32, 24*128) // 12288 / 4 vec4s
	cNot3 := kb.M.ConstantU32(kb.TU32, ^uint32(3))
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	qh := kb.IAdd(kb.IMul(kvh, c12), subID) // 0..23

	qAddr := kb.LoadPC(0, kb.TU64)
	qFullV4 := kb.U64ToBuf(kb.PtrBufVec4F32, qAddr)
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	partAddr := kb.LoadPC(7, kb.TU64)
	partV4 := kb.U64ToBuf(kb.PtrBufVec4F32, partAddr)
	partF32 := kb.U64ToBuf(kb.PtrBufF32, partAddr)
	selStride := kb.LoadPC(8, kb.TU32)
	numSplits := kb.LoadPC(9, kb.TU32)
	p2sAddr := kb.LoadPC(10, kb.TU64)
	kvFlags := kb.LoadPC(11, kb.TU32)
	sysKAddr := kb.LoadPC(13, kb.TU64)
	sysVAddr := kb.LoadPC(14, kb.TU64)
	sysKScAddr := kb.LoadPC(15, kb.TU64)
	sysVScAddr := kb.LoadPC(16, kb.TU64)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cInvalidSlot := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
	cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysKAddr, cU64Zero)
	isSysSeg := kb.INe(kb.BitAnd(kvFlags, kb.C8), kb.C0)
	sysDirU64 := kb.U64ToBuf(kb.PtrBufU64, sysKAddr)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
	isPaged := kb.INe(kb.BitAnd(kvFlags, kb.C1), kb.C0)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	// Contiguous 4-token-aligned split partitioning so 4-token KV pages stay cohesive within each split:
	//   chunk = ceil(width / numSplits) rounded up to multiple of 4.
	rawChunk := kb.UDiv(kb.IAdd(width, kb.ISub(numSplits, kb.C1)), numSplits)
	chunk := kb.BitAnd(kb.IAdd(rawChunk, kb.C3), cNot3)
	splitStart := kb.IMul(split, chunk)

	slotIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits), split)
	hasWork := kb.ULt(splitStart, width)

	// Workgroup-uniform guard: empty splits skip Q loads, KV loads, barriers, and PartAcc stores completely!
	kb.If(hasWork, func() {
		candEnd := kb.IAdd(splitStart, chunk)
		splitEnd := kb.Select(kb.TU32, kb.ULt(candEnd, width), candEnd, width)

		// Load Q[0..255] via 2x 100%-coalesced 128-bit LoadVec4F32 per lane:
		//   half 0 = cols [lane*4 .. lane*4+3], half 1 = cols [(lane+32)*4 .. (lane+32)*4+3]
		qBaseV4 := kb.IAdd(kb.IMul(tok, c3072), kb.IMul(qh, c128))
		qv0 := kb.LoadVec4F32(qFullV4, kb.IAdd(qBaseV4, lane))
		qv1 := kb.LoadVec4F32(qFullV4, kb.IAdd(qBaseV4, kb.IAdd(lane, kb.C32)))
		var q8 [8]uint32
		for j := uint32(0); j < 4; j++ {
			q8[j] = kb.Extract(kb.TF32, qv0, j)
			q8[j+4] = kb.Extract(kb.TF32, qv1, j)
		}

		smDstBase := kb.Shl(subID, kb.C6) // subID * 64
		smDst0 := kb.IAdd(smDstBase, lane)
		smDst1 := kb.IAdd(smDst0, kb.C32)

		// Process 12 KV tokens per cooperative tile (all 12 waves load 1 token each in parallel!).
		kb.ForU32DontUnroll(splitStart, splitEnd, c12, func(tileBase uint32) {
			ti := kb.IAdd(tileBase, subID)
			kb.If(kb.ULt(ti, splitEnd), func() {
				slot := kb.LoadU32(selBuf, kb.IAdd(selBase, ti))
				logPage := kb.Shr(slot, kb.C2)
				kb.M.Op(OpStore, vVPage, logPage)
				kb.If(hasP2S, func() {
					kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, logPage))
				})
				vp := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, vp, vVPage)
				isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
				kb.M.Op(OpStore, vEffPage, kb.Select(kb.TU32, isSys, logPage, vp))
				kb.M.Op(OpStore, vEffK, kb.Select(kb.TU64, isSys, sysKAddr, kCacheAddr))
				kb.M.Op(OpStore, vEffV, kb.Select(kb.TU64, isSys, sysVAddr, vCacheAddr))
				kb.M.Op(OpStore, vEffKSc, kb.Select(kb.TU64, isSys, sysKScAddr, kScAddr))
				kb.M.Op(OpStore, vEffVSc, kb.Select(kb.TU64, isSys, sysVScAddr, vScAddr))
				kb.If(kb.LogAnd(isSys, isSysSeg), func() {
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.M.Op(OpStore, vEffK, kb.LoadU64(sysDirU64, dirBase))
					kb.M.Op(OpStore, vEffV, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C1)))
					kb.M.Op(OpStore, vEffKSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C2)))
					kb.M.Op(OpStore, vEffVSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C3)))
				})
				effPage := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, effPage, vEffPage)
				effK := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU64, effK, vEffK)
				effV := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU64, effV, vEffV)
				effKSc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU64, effKSc, vEffKSc)
				effVSc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU64, effVSc, vEffVSc)

				pagedCH := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))
				flatCH := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
				cellHead := kb.Select(kb.TU32, isPaged, pagedCH, flatCH)
				cU32Base := kb.IMul(cellHead, c64)

				kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, effK)
				vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, effV)
				kScBuf := kb.U64ToBuf(kb.PtrBufF32, effKSc)
				vScBuf := kb.U64ToBuf(kb.PtrBufF32, effVSc)

				kSc := kb.LoadF32(kScBuf, cellHead)
				vSc := kb.LoadF32(vScBuf, cellHead)
				idx0 := kb.IAdd(cU32Base, lane)
				idx1 := kb.IAdd(idx0, kb.C32)
				kW0 := kb.LoadU32(kCacheU32, idx0)
				kW1 := kb.LoadU32(kCacheU32, idx1)
				vW0 := kb.LoadU32(vCacheU32, idx0)
				vW1 := kb.LoadU32(vCacheU32, idx1)

				kb.StoreSharedU32(smemK, ptrSK, smDst0, kW0)
				kb.StoreSharedU32(smemK, ptrSK, smDst1, kW1)
				kb.StoreSharedU32(smemV, ptrSV, smDst0, vW0)
				kb.StoreSharedU32(smemV, ptrSV, smDst1, vW1)
				kb.If(kb.IEq(lane, kb.C0), func() {
					kb.StoreSharedF32(smemKSc, ptrSKSc, subID, kSc)
					kb.StoreSharedF32(smemVSc, ptrSVSc, subID, vSc)
				})
			})
			kb.WorkgroupBarrier()

			// All 12 Q-head waves consume the cached tile of up to 12 KV tokens from LDS!
			rem := kb.ISub(splitEnd, tileBase)
			tileCnt := kb.Select(kb.TU32, kb.ULt(rem, c12), rem, c12)
			kb.ForU32DontUnroll(kb.C0, tileCnt, kb.C1, func(j uint32) {
				kSc := kb.LoadSharedF32(smemKSc, ptrSKSc, j)
				vSc := kb.LoadSharedF32(smemVSc, ptrSVSc, j)
				smBase := kb.Shl(j, kb.C6)
				smIdx0 := kb.IAdd(smBase, lane)
				smIdx1 := kb.IAdd(smIdx0, kb.C32)
				kW0 := kb.LoadSharedU32(smemK, ptrSK, smIdx0)
				kW1 := kb.LoadSharedU32(smemK, ptrSK, smIdx1)
				vW0 := kb.LoadSharedU32(smemV, ptrSV, smIdx0)
				vW1 := kb.LoadSharedU32(smemV, ptrSV, smIdx1)

				dotPart := kb.FMul(q8[0], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C0, kb.C8)))
				dotPart = kb.FMA(q8[1], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C8, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[2], kb.S32ToF32(kb.BitFieldSExtract(kW0, kb.C16, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[3], kb.S32ToF32(kb.BitFieldSExtract(kW0, c24, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[4], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C0, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[5], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C8, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[6], kb.S32ToF32(kb.BitFieldSExtract(kW1, kb.C16, kb.C8)), dotPart)
				dotPart = kb.FMA(q8[7], kb.S32ToF32(kb.BitFieldSExtract(kW1, c24, kb.C8)), dotPart)
				logit := kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), cfInvSqrt256)

				curM := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curM, vMax)
				curL := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curL, vSum)

				newM := kb.FMax(curM, logit)
				alpha := kb.Exp(kb.FSub(curM, newM))
				p := kb.Exp(kb.FSub(logit, newM))
				newL := kb.FMA(curL, alpha, p)
				kb.M.Op(OpStore, vMax, newM)
				kb.M.Op(OpStore, vSum, newL)

				pv := kb.FMul(p, vSc)
				vWords := [2]uint32{vW0, vW1}
				shifts := [4]uint32{kb.C0, kb.C8, kb.C16, c24}
				for h := 0; h < 2; h++ {
					for k := 0; k < 4; k++ {
						curA := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TF32, curA, vAcc[h*4+k])
						vv := kb.S32ToF32(kb.BitFieldSExtract(vWords[h], shifts[k], kb.C8))
						kb.M.Op(OpStore, vAcc[h*4+k], kb.FMA(pv, vv, kb.FMul(curA, alpha)))
					}
				}
			})
			kb.WorkgroupBarrier()
		})

		// Coalesced 128-bit stores of acc[0..255] into PartBuf[slotIdx * 65 + lane / lane+32].
		slotBaseV4 := kb.IMul(slotIdx, c65)
		var aVals [8]uint32
		for k := 0; k < 8; k++ {
			aVals[k] = kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, aVals[k], vAcc[k])
		}
		outV0 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV0, aVals[0], aVals[1], aVals[2], aVals[3])
		outV1 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV1, aVals[4], aVals[5], aVals[6], aVals[7])
		kb.StoreVec4F32(partV4, kb.IAdd(slotBaseV4, lane), outV0)
		kb.StoreVec4F32(partV4, kb.IAdd(slotBaseV4, kb.IAdd(lane, kb.C32)), outV1)
	})

	// Store (m, l) for all splits (including empty splits where l=0.0 so Stage 2 skips them).
	kb.If(kb.IEq(lane, kb.C0), func() {
		slotBaseF32 := kb.IMul(slotIdx, c260)
		fM := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, fM, vMax)
		fL := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, fL, vSum)
		kb.StoreF32(partF32, kb.IAdd(slotBaseF32, c256), fM)
		kb.StoreF32(partF32, kb.IAdd(slotBaseF32, c257), fL)
	})
	return kb.EndMain()
}

// QSAAttentionGQASplitKVReduceShader is Stage 2 of GQA Split-KV Decode Attention.
// Grid = (24, T, 1), local_size_x = 256 (1 thread per HeadDim element).
// Supports NumSplits in [1..32] using a single Wave32 subgroup reduction for (m, l) -> normalized weights,
// followed by coalesced accumulation across active splits and fused sigmoid attention gate.
func QSAAttentionGQASplitKVReduceShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemW, ptrSW := kb.DeclareWorkgroupF32(32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	kb.BeginMain(localX)

	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vAcc, StorageFunction)
	kb.M.Op(OpStore, vAcc, kb.CF0)

	qh := kb.WGIdX()  // 0..23
	tok := kb.WGIdY() // 0..T-1
	lid := kb.LocalIdx()

	partF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	numSplits := kb.LoadPC(3, kb.TU32)

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c257 := kb.M.ConstantU32(kb.TU32, 257)
	c260 := kb.M.ConstantU32(kb.TU32, QSAAttentionSplitPartStrideF32)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cNegHuge := kb.M.ConstantF32(kb.TF32, -1e30)

	headBase := kb.IMul(kb.IAdd(kb.IMul(tok, c24), qh), numSplits)

	// Wave 0 computes normalized softmax merge weights wNorm[s] = exp(m[s] - mMax) / sum(l[k] * exp(m[k] - mMax)).
	kb.If(kb.ULt(lid, kb.C32), func() {
		hasSplit := kb.ULt(lid, numSplits)
		safeS := kb.Select(kb.TU32, hasSplit, lid, kb.C0)
		slotBase := kb.IMul(kb.IAdd(headBase, safeS), c260)
		mVal := kb.Select(kb.TF32, hasSplit, kb.LoadF32(partF32, kb.IAdd(slotBase, c256)), cNegHuge)
		lVal := kb.Select(kb.TF32, hasSplit, kb.LoadF32(partF32, kb.IAdd(slotBase, c257)), kb.CF0)
		isActive := kb.FGt(lVal, kb.CF0)
		mAct := kb.Select(kb.TF32, isActive, mVal, cNegHuge)
		mMax := kb.SubgroupFMax(mAct)
		wVal := kb.Select(kb.TF32, isActive, kb.Exp(kb.FSub(mVal, mMax)), kb.CF0)
		totL := kb.SubgroupFAdd(kb.FMul(lVal, wVal))
		invL := kb.Select(kb.TF32, kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)
		kb.StoreSharedF32(smemW, ptrSW, lid, kb.FMul(wVal, invL))
	})
	kb.WorkgroupBarrier()

	// All 256 threads accumulate active splits for dim d = lid (uniform skip for empty/underflow splits!).
	kb.ForU32DontUnroll(kb.C0, numSplits, kb.C1, func(s uint32) {
		ws := kb.LoadSharedF32(smemW, ptrSW, s)
		kb.If(kb.FGt(ws, kb.CF0), func() {
			a := kb.LoadF32(partF32, kb.IAdd(kb.IMul(kb.IAdd(headBase, s), c260), lid))
			curA := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, curA, vAcc)
			kb.M.Op(OpStore, vAcc, kb.FMA(a, ws, curA))
		})
	})

	finalA := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, finalA, vAcc)
	qBaseF32 := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	gateVal := kb.LoadF32(qFullF32, kb.IAdd(kb.IAdd(qBaseF32, c256), lid))
	gated := kb.FMul(finalA, kb.Sigmoid(gateVal))
	kb.StoreF32(outBuf, kb.IAdd(kb.IMul(tok, c6144), kb.IAdd(kb.IMul(qh, c256), lid)), gated)
	return kb.EndMain()
}
