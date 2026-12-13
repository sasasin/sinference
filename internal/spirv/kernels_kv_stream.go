package spirv

import "math"

// KVPageTransferPushConst is the push constant block for KVPageScatterShader and KVPageGatherShader (104 bytes).
// Supports all 3 KV quantization modes (INT8, K8V4, Q4_0) via per-page u32 counts,
// and direct zero-copy indexing into SysRAM GTT backing stores via StageBasePage or LogPageMapAddr.
type KVPageTransferPushConst struct {
	StageKAddr     uint64 // [*, KU32PerPage] u32 (staging or SysRAM GTT backing store)
	StageVAddr     uint64 // [*, VU32PerPage] u32
	StageKScAddr   uint64 // [*, KScU32PerPage] u32
	StageVScAddr   uint64 // [*, VScU32PerPage] u32
	CacheKAddr     uint64 // [residentPages, KU32PerPage] u32 (VRAM)
	CacheVAddr     uint64 // [residentPages, VU32PerPage] u32
	CacheKScAddr   uint64 // [residentPages, KScU32PerPage] u32
	CacheVScAddr   uint64 // [residentPages, VScU32PerPage] u32
	SlotMapAddr    uint64 // [Count] u32 -> destination (Scatter) or source (Gather) VRAM vPage index
	Count          uint32
	KU32PerPage    uint32 // INT8: 512 (2048 B), Q4_0: 256 (1024 B)
	VU32PerPage    uint32 // INT8: 512 (2048 B), K8V4/Q4_0: 256 (1024 B)
	KScU32PerPage  uint32 // INT8: 8 (32 B), Q4_0: 32 (128 B)
	VScU32PerPage  uint32 // INT8: 8 (32 B), K8V4/Q4_0: 32 (128 B)
	StageBasePage  uint32 // base page index in Stage* when LogPageMapAddr==0 (0 = contiguous 0..Count-1)
	LogPageMapAddr uint64 // optional [Count] u32 -> page index in Stage* (overrides StageBasePage+idx when !=0)
	BasePosPtr     uint64 // optional live uint32 BasePos BDA for pre-recorded Gather (Count=T, SlotMapAddr=pageToSlotBuf!)
}

func kvPageTransferShader(isScatter bool) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84, 88, 92, 96, 104}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vStPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vStPage, StorageFunction)
	vSlotVar := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vSlotVar, StorageFunction)
	vLim := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vLim, StorageFunction)

	idx := kb.WGIdX()
	lid := kb.LocalIdx()
	count := kb.LoadPC(9, kb.TU32)
	basePosPtr := kb.LoadPC(16, kb.TU64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)

	kb.M.Op(OpStore, vLim, count)
	kb.If(kb.INeU64(basePosPtr, cU64Zero), func() {
		bp := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, basePosPtr), kb.C0)
		pStart := kb.Shr(bp, kb.C2)
		pEnd := kb.Shr(kb.ISub(kb.IAdd(bp, count), kb.C1), kb.C2)
		nWriteP := kb.IAdd(kb.ISub(pEnd, pStart), kb.C1)
		kb.M.Op(OpStore, vLim, nWriteP)
	})
	lim := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, lim, vLim)

	kb.If(kb.ULt(idx, lim), func() {
		stageK := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
		stageV := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
		stageKSc := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
		stageVSc := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
		cacheK := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
		cacheV := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
		cacheKSc := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
		cacheVSc := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(7, kb.TU64))
		slotMap := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(8, kb.TU64))

		kU32 := kb.LoadPC(10, kb.TU32)
		vU32 := kb.LoadPC(11, kb.TU32)
		kScU32 := kb.LoadPC(12, kb.TU32)
		vScU32 := kb.LoadPC(13, kb.TU32)
		stageBasePage := kb.LoadPC(14, kb.TU32)
		logMapAddr := kb.LoadPC(15, kb.TU64)

		kb.IfElse(kb.INeU64(basePosPtr, cU64Zero), func() {
			bp := kb.LoadU32(kb.U64ToBuf(kb.PtrBufU32, basePosPtr), kb.C0)
			lp := kb.IAdd(kb.Shr(bp, kb.C2), idx)
			kb.M.Op(OpStore, vStPage, lp)
			kb.M.Op(OpStore, vSlotVar, kb.LoadU32(slotMap, lp))
		}, func() {
			kb.M.Op(OpStore, vStPage, kb.IAdd(stageBasePage, idx))
			kb.If(kb.INeU64(logMapAddr, cU64Zero), func() {
				logMap := kb.U64ToBuf(kb.PtrBufU32, logMapAddr)
				kb.M.Op(OpStore, vStPage, kb.LoadU32(logMap, idx))
			})
			kb.M.Op(OpStore, vSlotVar, kb.LoadU32(slotMap, idx))
		})
		stPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, stPage, vStPage)
		vSlot := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vSlot, vSlotVar)

		copyBuf := func(stBuf, caBuf, nU32 uint32) {
			stBase := kb.IMul(stPage, nU32)
			caBase := kb.IMul(vSlot, nU32)
			kb.ForU32(lid, nU32, c256, func(j uint32) {
				if isScatter {
					kb.StoreU32(caBuf, kb.IAdd(caBase, j), kb.LoadU32(stBuf, kb.IAdd(stBase, j)))
				} else {
					kb.StoreU32(stBuf, kb.IAdd(stBase, j), kb.LoadU32(caBuf, kb.IAdd(caBase, j)))
				}
			})
		}

		copyBuf(stageK, cacheK, kU32)
		copyBuf(stageV, cacheV, vU32)
		copyBuf(stageKSc, cacheKSc, kScU32)
		copyBuf(stageVSc, cacheVSc, vScU32)
	})
	return kb.EndMain()
}

// KVPageScatterShader scatters Count staged KV pages from contiguous staging buffers into target VRAM vSlot pages.
// Grid = (Count, 1, 1), local_size_x = 256.
func KVPageScatterShader() []uint32 { return kvPageTransferShader(true) }

// KVPageGatherShader gathers Count newly written KV pages from VRAM vSlot pages into contiguous host-visible staging buffers.
// Grid = (Count, 1, 1), local_size_x = 256.
func KVPageGatherShader() []uint32 { return kvPageTransferShader(false) }

// emitFWHT256Strided performs an exact orthonormal 256-point Walsh-Hadamard Transform (H_256 / 16)
// in registers on a Wave32 where lane owns elements d = lane + j*32 (j = 0..7). Zero LDS, zero barriers.
func emitFWHT256Strided(kb *KernelBuilder, lane uint32, v [8]uint32) [8]uint32 {
	// 1. Inter-lane butterflies for bits 0..4 (strides 1, 2, 4, 8, 16)
	for b := uint32(0); b < 5; b++ {
		mask := kb.M.ConstantU32(kb.TU32, 1<<b)
		isHi := kb.INe(kb.BitAnd(lane, mask), kb.C0)
		for j := 0; j < 8; j++ {
			other := kb.SubgroupShuffleXorF32(v[j], mask)
			add := kb.FAdd(other, v[j])
			sub := kb.FSub(other, v[j])
			v[j] = kb.Select(kb.TF32, isHi, sub, add)
		}
	}
	// 2. Intra-lane butterflies for bits 5, 6, 7 (strides 32, 64, 128 -> j ^ 1, j ^ 2, j ^ 4)
	for step := 1; step <= 4; step <<= 1 {
		var nxt [8]uint32
		for j := 0; j < 8; j++ {
			if (j & step) == 0 {
				a, bVal := v[j], v[j|step]
				nxt[j] = kb.FAdd(a, bVal)
				nxt[j|step] = kb.FSub(a, bVal)
			}
		}
		v = nxt
	}
	cfInv16 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)
	for j := 0; j < 8; j++ {
		v[j] = kb.FMul(v[j], cfInv16)
	}
	return v
}

// emitFWHT256Block4 performs the exact same orthonormal 256-point Walsh-Hadamard Transform (H_256 / 16)
// in registers on a Wave32 where lane owns elements:
//   q8[0..3] = d = lane*4 + 0..3,  q8[4..7] = d = (lane+32)*4 + 0..3.
// Zero LDS, zero barriers!
func emitFWHT256Block4(kb *KernelBuilder, lane uint32, v [8]uint32) [8]uint32 {
	// 1. Intra-lane butterflies for bit 0 (stride 1: pairs (0,1),(2,3),(4,5),(6,7))
	for base := 0; base < 8; base += 2 {
		a, b := v[base], v[base+1]
		v[base] = kb.FAdd(a, b)
		v[base+1] = kb.FSub(a, b)
	}
	// 2. Intra-lane butterflies for bit 1 (stride 2: pairs (0,2),(1,3),(4,6),(5,7))
	for _, base := range []int{0, 4} {
		a0, b0 := v[base], v[base+2]
		a1, b1 := v[base+1], v[base+3]
		v[base], v[base+2] = kb.FAdd(a0, b0), kb.FSub(a0, b0)
		v[base+1], v[base+3] = kb.FAdd(a1, b1), kb.FSub(a1, b1)
	}
	// 3. Inter-lane butterflies for bits 2..6 (strides 4, 8, 16, 32, 64 -> lane ^ 1,2,4,8,16)
	for b := uint32(0); b < 5; b++ {
		mask := kb.M.ConstantU32(kb.TU32, 1<<b)
		isHi := kb.INe(kb.BitAnd(lane, mask), kb.C0)
		for j := 0; j < 8; j++ {
			other := kb.SubgroupShuffleXorF32(v[j], mask)
			add := kb.FAdd(other, v[j])
			sub := kb.FSub(other, v[j])
			v[j] = kb.Select(kb.TF32, isHi, sub, add)
		}
	}
	// 4. Intra-lane butterfly for bit 7 (stride 128: pairs (0,4),(1,5),(2,6),(3,7))
	for j := 0; j < 4; j++ {
		a, b := v[j], v[j+4]
		v[j] = kb.FAdd(a, b)
		v[j+4] = kb.FSub(a, b)
	}
	cfInv16 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)
	for j := 0; j < 8; j++ {
		v[j] = kb.FMul(v[j], cfInv16)
	}
	return v
}

// emitCosSinHighPrec computes (cos(theta), sin(theta)) using 3-term Cody-Waite 2*pi range reduction
// so FP32 GPU RoPE stays accurate (< 1e-5) against FP64 even at 300K–1M+ context positions!
func emitCosSinHighPrec(kb *KernelBuilder, theta uint32) (uint32, uint32) {
	cfInv2Pi := kb.M.ConstantF32(kb.TF32, float32(1.0/(2.0*math.Pi)))
	// 2*pi = 6.25 (5 sig bits) + 0.033203125 (5 sig bits) - 1.78178204135231e-5 -> exact multiply up to k = 524,288 (pos > 3M)!
	cf2Pi0 := kb.M.ConstantF32(kb.TF32, -6.25)
	cf2Pi1 := kb.M.ConstantF32(kb.TF32, -0.033203125)
	cf2Pi2 := kb.M.ConstantF32(kb.TF32, float32(-(2.0*math.Pi - 6.25 - 0.033203125)))
	k := kb.ExtF32(GLSLRoundEven, kb.FMul(theta, cfInv2Pi))
	r := kb.FMA(k, cf2Pi2, kb.FMA(k, cf2Pi1, kb.FMA(k, cf2Pi0, theta)))
	return kb.Cos(r), kb.Sin(r)
}

// emitMRoPEPos resolves the 3D Interleaved M-RoPE [11, 11, 10, 0] position for (tokIdx, pairIdx in 0..31):
//   - If pos3DAddr == 0: returns fallbackPos (1D RoPE, zero overhead).
//   - If pos3DAddr != 0: loads pos3D[tokIdx*3 + (pairIdx % 3)] (0=T: 11 pairs, 1=H: 11 pairs, 2=W: 10 pairs).
func emitMRoPEPos(kb *KernelBuilder, vPos, pos3DAddr, tokIdx, pairIdx, fallbackPos uint32) uint32 {
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	kb.M.Op(OpStore, vPos, fallbackPos)
	kb.If(kb.INeU64(pos3DAddr, cU64Zero), func() {
		p3Buf := kb.U64ToBuf(kb.PtrBufU32, pos3DAddr)
		axis := kb.UMod(pairIdx, kb.C3)
		kb.M.Op(OpStore, vPos, kb.LoadU32(p3Buf, kb.IAdd(kb.IMul(tokIdx, kb.C3), axis)))
	})
	res := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, res, vPos)
	return res
}

// QSANormRoPEKVQuantShader applies Q/K RMSNorm + partial NEOX RoPE(64) (with optional YaRN invFreq + mscale)
// + Paged [vPage][kvh][4][...] KV cache write with Hadamard-rotated Q4_0 for K8V4 or Q4_0 modes!
//   - KVFlags bits 1..2: 1 = K8V4 (K=INT8, V=FWHT256+Q4_0), 2 = Q4_0 (K=FWHT256+Q4_0, V=FWHT256+Q4_0).
//   - Q4_0 layout per cellHead: 8 sub-blocks x 32 elems -> 32 u32 data (128 B) + 4 u32 packed FP16 scales (16 B).
//   - Grid = (4, T, 1) [8 heads/WG], local_size_x = 256. Uses QSANormRoPEKVBatchPushConst.
func QSANormRoPEKVQuantShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeF32, PCTypeU32, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vBP := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBP, StorageFunction)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)
	vFreq := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vFreq, StorageFunction)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7
	h := kb.IAdd(kb.Shl(wg, kb.C3), subID)
	c26 := kb.M.ConstantU32(kb.TU32, 26)

	kb.If(kb.ULt(h, c26), func() {
		qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		kInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		vInBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		qNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		kNormBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
		kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
		vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
		kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
		kScU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(7, kb.TU64))
		vScU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(8, kb.TU64))
		basePosPC := kb.LoadPC(9, kb.TU32)
		resCells := kb.LoadPC(10, kb.TU32)
		basePosPtrAddr := kb.LoadPC(11, kb.TU64)
		p2sAddr := kb.LoadPC(12, kb.TU64)
		invFreqAddr := kb.LoadPC(13, kb.TU64)
		mscalePC := kb.LoadPC(14, kb.TF32)
		kvFlags := kb.LoadPC(15, kb.TU32)
		pos3DAddr := kb.LoadPC(16, kb.TU64)

		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		basePos := basePosPC
		kb.M.Op(OpStore, vBP, basePos)
		kb.If(kb.INeU64(basePosPtrAddr, cU64Zero), func() {
			bpBuf := kb.U64ToBuf(kb.PtrBufU32, basePosPtrAddr)
			kb.M.Op(OpStore, vBP, kb.LoadU32(bpBuf, kb.C0))
		})
		bpVal := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, bpVal, vBP)
		pos := kb.IAdd(bpVal, tok)

		// Resolve VRAM physical page via pageToSlot table when provided, else pos % resCells
		kb.M.Op(OpStore, vVPage, kb.Shr(kb.UMod(pos, resCells), kb.C2))
		kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
			p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
			kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, kb.Shr(pos, kb.C2)))
		})
		vPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vPage, vVPage)
		subCell := kb.BitAnd(pos, kb.C3)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c32 := kb.C32
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
		cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
		cF := kb.M.ConstantU32(kb.TU32, 0xF)
		cfInv256 := kb.M.ConstantF32(kb.TF32, 1.0/256.0)
		cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
		cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
		cf7 := kb.M.ConstantF32(kb.TF32, 7.0)
		cfNeg8 := kb.M.ConstantF32(kb.TF32, -8.0)
		cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
		cfMinSc := kb.M.ConstantF32(kb.TF32, 1e-12)
		cfLogFreqStep := kb.M.ConstantF32(kb.TF32, float32(math.Log(1e7)*(-2.0/64.0)))

		// YaRN frequency + mscale
		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			ifBuf := kb.U64ToBuf(kb.PtrBufF32, invFreqAddr)
			kb.M.Op(OpStore, vFreq, kb.LoadF32(ifBuf, lane))
		}, func() {
			kb.M.Op(OpStore, vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), cfLogFreqStep)))
		})
		freq := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, freq, vFreq)
		mscale := kb.Select(kb.TF32, kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		isPack4Leader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		pack4Col := kb.Shr(lane, kb.C2) // 0..7
		isPack8Leader := kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)
		pack8Col := kb.Shr(lane, kb.C3) // 0..3

		// Q4_0 Hadamard pack+store: applies FWHT256, quantizes each 32-elem sub-block j=0..7 into 4-bit [-8..7] (+8 offset),
		// writes 32 u32 data + 4 u32 packed FP16 scales!
		quantQ4Store := func(dstDataU32, dstScU32, cellHead uint32, vals [8]uint32) {
			rot := emitFWHT256Strided(kb, lane, vals)
			dataBase := kb.IMul(cellHead, c32)
			scBase := kb.Shl(cellHead, kb.C2)
			var sc [8]uint32
			for j := uint32(0); j < 8; j++ {
				mx := kb.SubgroupFMax(kb.FAbs(rot[j]))
				s := kb.FMax(kb.FDiv(mx, cf7), cfMinSc)
				sc[j] = s
				scaled := kb.FMul(rot[j], kb.FDiv(kb.CF1, s))
				adj := kb.FAdd(kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, scaled), cfNeg8, cf7), cf8) // [0..15]
				u32q := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, u32q, adj)
				q0 := kb.BitAnd(u32q, cF)
				// Pack 8 consecutive lanes (lane&7 == 0..7) into 1 u32!
				q1 := kb.SubgroupShuffleXorU32(q0, kb.C1)
				p2 := kb.BitOr(q0, kb.Shl(q1, kb.C4)) // valid at even lanes
				p2n := kb.SubgroupShuffleXorU32(p2, kb.C2)
				p4 := kb.BitOr(p2, kb.Shl(p2n, kb.C8)) // valid at lane%4==0
				p4n := kb.SubgroupShuffleXorU32(p4, kb.C4)
				p8 := kb.BitOr(p4, kb.Shl(p4n, kb.C16)) // valid at lane%8==0
				kb.If(isPack8Leader, func() {
					kb.StoreU32(dstDataU32, kb.IAdd(dataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*4), pack8Col)), p8)
				})
			}
			kb.If(kb.IEq(lane, kb.C0), func() {
				for p := uint32(0); p < 4; p++ {
					kb.StoreU32(dstScU32, kb.IAdd(scBase, kb.M.ConstantU32(kb.TU32, p)), kb.PackHalf2x16(sc[p*2], sc[p*2+1]))
				}
			})
		}

		quantS8Store := func(dstU32, baseU32, invSc uint32, vals [8]uint32) {
			for j := uint32(0); j < 8; j++ {
				scaled := kb.FMul(vals[j], invSc)
				adj := kb.Select(kb.TF32, kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
				adj = kb.ExtF32(GLSLFClamp, adj, cfNeg127, cf127)
				s32 := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, s32, adj)
				q0 := kb.BitAnd(kb.BitcastU32(s32), cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXorU32(q0, kb.C3), kb.M.ConstantU32(kb.TU32, 24))),
				)
				kb.If(isPack4Leader, func() {
					kb.StoreU32(dstU32, kb.IAdd(baseU32, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), pack4Col)), pk)
				})
			}
		}

		kb.IfElse(kb.ULt(h, c24), func() {
			qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(h, c512))
			var v [8]uint32
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				v[j] = kb.LoadF32(qFullBuf, kb.IAdd(qBase, d))
				sq = kb.FMA(v[j], v[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(qNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(v[0], cv), kb.FMul(v[1], sv))
			r1 := kb.FAdd(kb.FMul(v[0], sv), kb.FMul(v[1], cv))
			v[0], v[1] = r0, r1
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), v[j])
			}
		}, func() {
			kvh := kb.ISub(h, c24)
			kvBase := kb.IAdd(kb.IMul(tok, c512), kb.IMul(kvh, c256))
			// Paged layout: [vPage][kvh][4][...] -> cellHead = ((vPage*2 + kvh)*4 + subCell)
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(vPage, kb.C1), kvh), kb.C2), subCell)

			// K: RMSNorm + RoPE (+ YaRN mscale)
			var kv [8]uint32
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kv[j] = kb.LoadF32(kInBuf, kb.IAdd(kvBase, d))
				sq = kb.FMA(kv[j], kv[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(kNormBuf, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(kv[0], cv), kb.FMul(kv[1], sv))
			r1 := kb.FAdd(kb.FMul(kv[0], sv), kb.FMul(kv[1], cv))
			kv[0], kv[1] = r0, r1

			isKQ4 := kb.INe(kb.BitAnd(kvFlags, kb.C4), kb.C0) // quant mode 2 (Q4_0) -> bit 2 set
			kb.IfElse(isKQ4, func() {
				quantQ4Store(kCacheU32, kScU32Buf, cellHead, kv)
			}, func() {
				kMax := kb.CF0
				for j := 0; j < 8; j++ {
					kMax = kb.FMax(kMax, kb.FAbs(kv[j]))
				}
				kScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(kMax), cf127), cfMinSc)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(kScBuf, cellHead, kScale) })
				quantS8Store(kCacheU32, kb.IMul(cellHead, c64), kb.FDiv(kb.CF1, kScale), kv)
			})

			// V: always Hadamard Q4_0 in this kernel (both K8V4 and Q4_0 modes!)
			var vv [8]uint32
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				vv[j] = kb.LoadF32(vInBuf, kb.IAdd(kvBase, d))
			}
			quantQ4Store(vCacheU32, vScU32Buf, cellHead, vv)
		})
	})
	return kb.EndMain()
}

// QSAAttentionQuantShader computes causal 12:1 GQA attention over Paged Hadamard Q4_0 / K8V4 KV caches!
//   - 8-Wave Split-KV design (same Grid=(24, T, 1), local_size_x=256 as QSAAttentionBatchV2Shader),
//   - Supports both K8V4 (KVFlags bit 1=1, bit 2=0: INT8 K + FWHT256 Q4_0 V) and Q4_0 (bit 2=1: FWHT256 Q4_0 K + V),
//   - Supports PageToSlotAddr indirection (SysRAM KV Streaming) and Pad=1 packed FP16 output (Prefill) / Pad=0 FP32 output (Decode)!
//   - Inverse FWHT256 on V is applied ONCE at epilogue after online-softmax reduction (zero cost inside KV loop!).
func QSAAttentionQuantShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU64, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemM, ptrSM := kb.DeclareWorkgroupF32(8)
	smemL, ptrSL := kb.DeclareWorkgroupF32(8)
	smemAcc, ptrSAcc := kb.DeclareWorkgroupF32(8 * 256)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vLogit := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vLogit, StorageFunction)
	vVPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vVPage, StorageFunction)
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

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7

	qAddr := kb.LoadPC(0, kb.TU64)
	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, qAddr)
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	selStride := kb.LoadPC(8, kb.TU32)
	padOutF16 := kb.LoadPC(9, kb.TU32)
	p2sAddr := kb.LoadPC(10, kb.TU64)
	kvFlags := kb.LoadPC(11, kb.TU32)
	sysKAddr := kb.LoadPC(13, kb.TU64)
	sysVAddr := kb.LoadPC(14, kb.TU64)
	sysKScAddr := kb.LoadPC(15, kb.TU64)
	sysVScAddr := kb.LoadPC(16, kb.TU64)

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cInvalidSlot := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysKAddr, cU64Zero)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
	isKQ4 := kb.INe(kb.BitAnd(kvFlags, kb.C4), kb.C0)
	outIsF16 := kb.INe(padOutF16, kb.C0)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c32 := kb.C32
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cF := kb.M.ConstantU32(kb.TU32, 0xF)
	cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	kvh := kb.UDiv(qh, c12)
	// Load Q[0..255] in strided layout d = lane + j*32 (matches Q4_0 sub-blocks j=0..7 directly!)
	qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	var q8 [8]uint32
	for j := uint32(0); j < 8; j++ {
		q8[j] = kb.LoadF32(qFullF32, kb.IAdd(qBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))))
	}
	// If K is Hadamard Q4_0, rotate Q once outside the KV loop: (H Q).(H K) == Q.K!
	qRot := emitFWHT256Strided(kb, lane, q8)
	for j := 0; j < 8; j++ {
		q8[j] = kb.Select(kb.TF32, isKQ4, qRot[j], q8[j])
	}

	// Lane mapping for Q4_0 unpack (32 elems per sub-block j -> 4 u32s = 8 nibbles/u32):
	q4WordInBlk := kb.Shr(lane, kb.C3)              // 0..3
	q4Shift := kb.Shl(kb.BitAnd(lane, kb.C7), kb.C2) // 0,4,8,12,16,20,24,28
	// Lane mapping for INT8 K unpack (strided d = lane + j*32 -> u32 = j*8 + (lane>>2), byte = (lane&3)*8):
	s8WordInBlk := kb.Shr(lane, kb.C2)              // 0..7
	s8Shift := kb.Shl(kb.BitAnd(lane, kb.C3), kb.C3) // 0,8,16,24

	unpackQ4SubBlockSc := func(scBufU32, scBase uint32) [8]uint32 {
		var sc [8]uint32
		for p := uint32(0); p < 4; p++ {
			w := kb.LoadU32(scBufU32, kb.IAdd(scBase, kb.M.ConstantU32(kb.TU32, p)))
			v2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, w)
			sc[p*2] = kb.Extract(kb.TF32, v2, 0)
			sc[p*2+1] = kb.Extract(kb.TF32, v2, 1)
		}
		return sc
	}

	kb.ForU32DontUnroll(subID, width, kb.C8, func(si uint32) {
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, si))
		logPage := kb.Shr(slot, kb.C2)
		kb.M.Op(OpStore, vVPage, logPage)
		kb.If(hasP2S, func() {
			kb.M.Op(OpStore, vVPage, kb.LoadU32(p2sBuf, logPage))
		})
		vp := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, vp, vVPage)
		isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
		effPage := kb.Select(kb.TU32, isSys, logPage, vp)
		cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))

		kCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.Select(kb.TU64, isSys, sysKAddr, kCacheAddr))
		vCacheU32 := kb.U64ToBuf(kb.PtrBufU32, kb.Select(kb.TU64, isSys, sysVAddr, vCacheAddr))
		effKScAddr := kb.Select(kb.TU64, isSys, sysKScAddr, kScAddr)
		kScF32 := kb.U64ToBuf(kb.PtrBufF32, effKScAddr)
		kScU32 := kb.U64ToBuf(kb.PtrBufU32, effKScAddr)
		vScU32 := kb.U64ToBuf(kb.PtrBufU32, kb.Select(kb.TU64, isSys, sysVScAddr, vScAddr))

		// Compute Q.K logit (Q4_0 or INT8)
		kb.IfElse(isKQ4, func() {
			kDataBase := kb.IMul(cellHead, c32)
			kSc := unpackQ4SubBlockSc(kScU32, kb.Shl(cellHead, kb.C2))
			dotPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				w := kb.LoadU32(kCacheU32, kb.IAdd(kDataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*4), q4WordInBlk)))
				qVal := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, q4Shift), cF)), cf8)
				dotPart = kb.FMA(q8[j], kb.FMul(qVal, kSc[j]), dotPart)
			}
			kb.M.Op(OpStore, vLogit, kb.FMul(kb.SubgroupFAdd(dotPart), cfInvSqrt256))
		}, func() {
			kDataBase := kb.IMul(cellHead, c64)
			kSc := kb.LoadF32(kScF32, cellHead)
			dotPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				w := kb.LoadU32(kCacheU32, kb.IAdd(kDataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*8), s8WordInBlk)))
				qVal := kb.S32ToF32(kb.BitFieldSExtract(w, s8Shift, kb.C8))
				dotPart = kb.FMA(q8[j], qVal, dotPart)
			}
			kb.M.Op(OpStore, vLogit, kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), cfInvSqrt256))
		})
		logit := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, logit, vLogit)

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

		// Accumulate Hadamard-rotated Q4_0 V
		vDataBase := kb.IMul(cellHead, c32)
		vSc := unpackQ4SubBlockSc(vScU32, kb.Shl(cellHead, kb.C2))
		for j := uint32(0); j < 8; j++ {
			w := kb.LoadU32(vCacheU32, kb.IAdd(vDataBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*4), q4WordInBlk)))
			vVal := kb.FMul(kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, q4Shift), cF)), cf8), vSc[j])
			curA := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, curA, vAcc[j])
			kb.M.Op(OpStore, vAcc[j], kb.FMA(p, vVal, kb.FMul(curA, alpha)))
		}
	})

	// Merge 8 Wave32 online-softmax partials in LDS (1 barrier total!)
	kb.If(kb.IEq(lane, kb.C0), func() {
		mW := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, mW, vMax)
		lW := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, lW, vSum)
		kb.StoreSharedF32(smemM, ptrSM, subID, mW)
		kb.StoreSharedF32(smemL, ptrSL, subID, lW)
	})
	subAccBase := kb.IMul(subID, c256)
	for j := uint32(0); j < 8; j++ {
		a := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, a, vAcc[j])
		kb.StoreSharedF32(smemAcc, ptrSAcc, kb.IAdd(subAccBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))), a)
	}
	kb.WorkgroupBarrier()

	// Wave 0 owns all 256 dims (lane + j*32), merges all 8 waves, applies inverse FWHT256 ONCE, gates & stores!
	kb.If(kb.IEq(subID, kb.C0), func() {
		var mArr [8]uint32
		var lArr [8]uint32
		mGlob := cNegHuge
		for w := uint32(0); w < 8; w++ {
			cw := kb.M.ConstantU32(kb.TU32, w)
			mArr[w] = kb.LoadSharedF32(smemM, ptrSM, cw)
			lArr[w] = kb.LoadSharedF32(smemL, ptrSL, cw)
			mGlob = kb.FMax(mGlob, mArr[w])
		}
		var scaleW [8]uint32
		totL := kb.CF0
		for w := uint32(0); w < 8; w++ {
			sw := kb.Select(kb.TF32, kb.FGt(lArr[w], kb.CF0), kb.Exp(kb.FSub(mArr[w], mGlob)), kb.CF0)
			scaleW[w] = sw
			totL = kb.FMA(lArr[w], sw, totL)
		}
		invL := kb.Select(kb.TF32, kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)

		var merged [8]uint32
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
			sumA := kb.CF0
			for w := uint32(0); w < 8; w++ {
				a := kb.LoadSharedF32(smemAcc, ptrSAcc, kb.IAdd(kb.M.ConstantU32(kb.TU32, w*256), d))
				sumA = kb.FMA(a, scaleW[w], sumA)
			}
			merged[j] = kb.FMul(sumA, invL)
		}
		// Single inverse Walsh-Hadamard Transform across all 256 dims!
		unrot := emitFWHT256Strided(kb, lane, merged)

		outTokBase := kb.IAdd(kb.IMul(tok, c6144), kb.IMul(qh, c256))
		gateBase := kb.IAdd(qBase, c256)
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
			gateVal := kb.LoadF32(qFullF32, kb.IAdd(gateBase, d))
			outVal := kb.FMul(unrot[j], kb.Sigmoid(gateVal))
			outIdx := kb.IAdd(outTokBase, d)
			kb.IfElse(outIsF16, func() {
				partner := kb.SubgroupShuffleXorF32(outVal, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreU32(outU32Buf, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
				})
			}, func() {
				kb.StoreF32(outBuf, outIdx, outVal)
			})
		}
	})
	return kb.EndMain()
}
