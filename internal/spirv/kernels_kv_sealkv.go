package spirv

import "math"

// Balanced 256-bit random sign mask (exact 128 +1s and 128 -1s) for SealKV Randomized Hadamard Transform:
//   - Forward:  x' = FWHT256(x) * s   (matches sealkv/rotation.py: (x @ Hw) * s)
//   - Inverse:  x  = FWHT256(x' * s)  (exact orthonormal inverse!)
var sealSignMask = [8]uint32{
	0x9E3779B9, 0x61C88646, 0x7F4A7C15, 0x80B583EA,
	0xBF58476D, 0x40A7B892, 0x1CE4E5B9, 0xE31B1A46,
}

const (
	SealKVSinkTokens   = 128 // first 128 tokens stay exact FP16
	SealKVWindowTokens = 256 // trailing 256 tokens stay exact FP16
	SealKVRingTokens   = 512 // power-of-2 FP16 ring buffer (>= WindowTokens + max decode batch)
	SealKVBlockTokens  = 16  // 16 tokens per sealed block (= 4 QSA pages)
	SealKVMeanU32PerH  = 68  // [32 kMu u32 | 32 vMu u32 | kMuSc f32 | vMuSc f32 | 2 pad] = 272 B/head = 544 B/block
)

func emitSealFlipSigns256(kb *KernelBuilder, lane uint32, v [8]uint32) [8]uint32 {
	for j := 0; j < 8; j++ {
		m := kb.M.ConstantU32(kb.TU32, sealSignMask[j])
		bit := kb.BitAnd(kb.Shr(m, lane), kb.C1)
		v[j] = kb.Select(kb.TF32, kb.INe(bit, kb.C0), kb.FNeg(v[j]), v[j])
	}
	return v
}

func emitSealRHT256Fwd(kb *KernelBuilder, lane uint32, v [8]uint32) [8]uint32 {
	return emitSealFlipSigns256(kb, lane, emitFWHT256Strided(kb, lane, v))
}

func emitSealRHT256Inv(kb *KernelBuilder, lane uint32, v [8]uint32) [8]uint32 {
	return emitFWHT256Strided(kb, lane, emitSealFlipSigns256(kb, lane, v))
}

// SealKVPrepPushConst (96 bytes <= 128 B) for QSANormRoPEKVSealPrepShader.
type SealKVPrepPushConst struct {
	QFullAddr       uint64 // [T, 24*512] f32 (in-place RMSNorm + YaRN RoPE on Q[0..255])
	KInAddr         uint64 // [T, 2*256] f32
	VInAddr         uint64 // [T, 2*256] f32
	QNormWAddr      uint64 // [256] f32
	KNormWAddr      uint64 // [256] f32
	SinkKVAddr      uint64 // [128, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V'
	WinKVAddr       uint64 // [512, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V' ring (pos & 511)
	StageKVAddr     uint64 // optional [T, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V' (for Prefill)
	RoPEInvFreqAddr uint64
	Pos3DAddr       uint64
	BasePos         uint32
	T               uint32
	RoPEMScale      float32
	Flags           uint32 // bit 0 = also apply RHT256 forward rotation to Q in-place (for fast V5Rot / SplitKV!)
	BasePosPtr      uint64 // optional ReBAR [1] u32 live basePos for 1-CB Megakernel (0 = use BasePos)
}

// QSANormRoPEKVSealPrepShader applies Q/K RMSNorm + partial YaRN RoPE(64) + RHT256 rotation on K & V,
// storing exact FP16x2 rotated K'/V' into SinkKV (pos < 128), WinKV ring (pos & 511), and optional StageKV.
// Grid = (4, T, 1) [8 heads/WG], local_size_x = 256.
func QSANormRoPEKVSealPrepShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32, PCTypeU64,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 84, 88, 92, 96}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	vRopePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vRopePos, StorageFunction)
	vBasePos := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBasePos, StorageFunction)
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
		sinkU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
		winU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
		stageAddr := kb.LoadPC(7, kb.TU64)
		stageU32 := kb.U64ToBuf(kb.PtrBufU32, stageAddr)
		invFreqAddr := kb.LoadPC(8, kb.TU64)
		pos3DAddr := kb.LoadPC(9, kb.TU64)
		basePosPC := kb.LoadPC(10, kb.TU32)
		tokCount := kb.LoadPC(11, kb.TU32)
		mscalePC := kb.LoadPC(12, kb.TF32)
		prepFlags := kb.LoadPC(13, kb.TU32)
		basePosPtr := kb.LoadPC(14, kb.TU64)
		rotQInPlace := kb.INe(kb.BitAnd(prepFlags, kb.C1), kb.C0)

		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		kb.M.Op(OpStore, vBasePos, basePosPC)
		kb.If(kb.INeU64(basePosPtr, cU64Zero), func() {
			bpBuf := kb.U64ToBuf(kb.PtrBufU32, basePosPtr)
			kb.M.Op(OpStore, vBasePos, kb.LoadU32(bpBuf, kb.C0))
		})
		basePos := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, basePos, vBasePos)

		pos := kb.IAdd(basePos, tok)
		hasStage := kb.INeU64(stageAddr, cU64Zero)

		c24 := kb.M.ConstantU32(kb.TU32, 24)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c511 := kb.M.ConstantU32(kb.TU32, 511)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
		cfInv256 := kb.M.ConstantF32(kb.TF32, 1.0/256.0)
		cfEps := kb.M.ConstantF32(kb.TF32, 1e-6)
		cfLogFreqStep := kb.M.ConstantF32(kb.TF32, float32(math.Log(1e7)*(-2.0/64.0)))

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
			kb.IfElse(rotQInPlace, func() {
				qRot := emitSealRHT256Fwd(kb, lane, v)
				for j := uint32(0); j < 8; j++ {
					d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
					kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), qRot[j])
				}
			}, func() {
				for j := uint32(0); j < 8; j++ {
					d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
					kb.StoreF32(qFullBuf, kb.IAdd(qBase, d), v[j])
				}
			})
		}, func() {
			kvh := kb.ISub(h, c24)
			kvBase := kb.IAdd(kb.IMul(tok, c512), kb.IMul(kvh, c256))

			// K: RMSNorm + RoPE + RHT256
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
			kRot := emitSealRHT256Fwd(kb, lane, kv)

			// V: RHT256
			var vv [8]uint32
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
				vv[j] = kb.LoadF32(vInBuf, kb.IAdd(kvBase, d))
			}
			vRot := emitSealRHT256Fwd(kb, lane, vv)

			// Pack FP16x2 contiguously by d (word = j*16 + (lane>>1) == d>>1)
			isEven := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
			halfLane := kb.Shr(lane, kb.C1) // 0..15
			isSink := kb.ULt(pos, c128)
			// Only the trailing <=512 tokens of a batch write WinKV so no two workgroups race on (pos & 511).
			writeWin := kb.UGe(kb.IAdd(tok, c512), tokCount)
			winSlot := kb.BitAnd(pos, c511)

			storeSide := func(rot [8]uint32, side uint32) {
				cSide := kb.M.ConstantU32(kb.TU32, side)
				sinkBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(pos, kb.C1), kvh), kb.C1), cSide), c128)
				winBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(winSlot, kb.C1), kvh), kb.C1), cSide), c128)
				stgBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tok, kb.C1), kvh), kb.C1), cSide), c128)
				for j := uint32(0); j < 8; j++ {
					partner := kb.SubgroupShuffleXorF32(rot[j], kb.C1)
					kb.If(isEven, func() {
						pk := kb.PackHalf2x16(rot[j], partner)
						wOff := kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)
						kb.If(isSink, func() {
							kb.StoreU32(sinkU32, kb.IAdd(sinkBase, wOff), pk)
						})
						kb.If(writeWin, func() {
							kb.StoreU32(winU32, kb.IAdd(winBase, wOff), pk)
						})
						kb.If(hasStage, func() {
							kb.StoreU32(stageU32, kb.IAdd(stgBase, wOff), pk)
						})
					})
				}
			}
			storeSide(kRot, 0)
			storeSide(vRot, 1)
		})
	})
	return kb.EndMain()
}

// SealKVBlockMeanPushConst (72 bytes <= 128 B) for SealKVBlockMeanShader.
type SealKVBlockMeanPushConst struct {
	WinKVAddr    uint64 // [512, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V' ring
	StageKVAddr  uint64 // optional [T, 2 kvh, 2 side, 128 u32] packed FP16x2 rotated K', V'
	MeanAddr     uint64 // [maxBlocks, 2 kvh, 68 u32] INT4 block means + FP32 scales
	ResNormAddr  uint64 // [numBlocks*16, 2 kvh, 2 side, 256 f32] normalized residual (x - mu_hat) * (2/sd)
	ResScaleAddr uint64 // [numBlocks*16, 2 kvh, 2 side] u32 packed FP16x2 {sd0*0.5, sd1*0.5}
	StartBlock   uint32 // first 16-token block index to seal (tok0 = StartBlock * 16)
	StageBasePos uint32 // logical token position of StageKV[0] (used when StageKVAddr != 0)
	StageT       uint32 // valid token count in StageKV
	Pad          uint32
}

// SealKVBlockMeanShader computes INT4 Block-Mean Subtraction (BMS) + per-128-half residual std normalization
// for sealed 16-token blocks (exact match to sealkv/codec.py + sealkv/csrc/rocm/seal.hip).
// Grid = (numBlocks, 2 kvh, 2 sides [0=K, 1=V]), local_size_x = 256 (1 thread per dim d=0..255).
func SealKVBlockMeanShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 44, 48, 52}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemPeak, ptrSPeak := kb.DeclareWorkgroupF32(8)
	smemSum, ptrSSum := kb.DeclareWorkgroupF32(8)
	smemSq, ptrSSq := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vTok [16]uint32
	for i := 0; i < 16; i++ {
		vTok[i] = kb.M.NewID()
		kb.M.Op(OpVariable, tPtrFnF32, vTok[i], StorageFunction)
	}
	vVal := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vVal, StorageFunction)

	winU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	stageAddr := kb.LoadPC(1, kb.TU64)
	stageU32 := kb.U64ToBuf(kb.PtrBufU32, stageAddr)
	meanU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(2, kb.TU64))
	meanF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	resNormF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	resScU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	startBlk := kb.LoadPC(5, kb.TU32)
	stageBase := kb.LoadPC(6, kb.TU32)
	stageT := kb.LoadPC(7, kb.TU32)

	blkLocal := kb.WGIdX()
	kvh := kb.WGIdY()
	side := kb.WGIdZ()
	d := kb.LocalIdx() // 0..255
	lane := kb.SubLane()
	subID := kb.Shr(d, kb.C5) // 0..7

	blk := kb.IAdd(startBlk, blkLocal)
	tok0 := kb.Shl(blk, kb.C4) // blk * 16
	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	hasStage := kb.INeU64(stageAddr, cU64Zero)
	stageEnd := kb.IAdd(stageBase, stageT)

	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c68 := kb.M.ConstantU32(kb.TU32, SealKVMeanU32PerH)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c511 := kb.M.ConstantU32(kb.TU32, 511)
	cF := kb.M.ConstantU32(kb.TU32, 0xF)
	cfInv16 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)
	cfInv7 := kb.M.ConstantF32(kb.TF32, 1.0/7.0)
	cfInv128 := kb.M.ConstantF32(kb.TF32, 1.0/128.0)
	cf2 := kb.M.ConstantF32(kb.TF32, 2.0)
	cfHalf := kb.M.ConstantF32(kb.TF32, 0.5)
	cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
	cf15 := kb.M.ConstantF32(kb.TF32, 15.0)
	cfMinSc := kb.M.ConstantF32(kb.TF32, 1e-30)
	cfMinSD := kb.M.ConstantF32(kb.TF32, 1e-12)

	wordInVec := kb.Shr(d, kb.C1) // 0..127
	isOddD := kb.INe(kb.BitAnd(d, kb.C1), kb.C0)

	// 1. Load all 16 tokens for dim d
	for i := uint32(0); i < 16; i++ {
		tPos := kb.IAdd(tok0, kb.M.ConstantU32(kb.TU32, i))
		inStage := kb.LogAnd(hasStage, kb.LogAnd(kb.UGe(tPos, stageBase), kb.ULt(tPos, stageEnd)))
		kb.IfElse(inStage, func() {
			sTok := kb.ISub(tPos, stageBase)
			base := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(sTok, kb.C1), kvh), kb.C1), side), c128)
			pk := kb.LoadU32(stageU32, kb.IAdd(base, wordInVec))
			v2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, pk)
			val := kb.Select(kb.TF32, isOddD, kb.Extract(kb.TF32, v2, 1), kb.Extract(kb.TF32, v2, 0))
			kb.M.Op(OpStore, vVal, val)
		}, func() {
			wSlot := kb.BitAnd(tPos, c511)
			base := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), side), c128)
			pk := kb.LoadU32(winU32, kb.IAdd(base, wordInVec))
			v2 := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, pk)
			val := kb.Select(kb.TF32, isOddD, kb.Extract(kb.TF32, v2, 1), kb.Extract(kb.TF32, v2, 0))
			kb.M.Op(OpStore, vVal, val)
		})
		loaded := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, loaded, vVal)
		kb.M.Op(OpStore, vTok[i], loaded)
	}

	// 2. Pairwise tree sum for exact block mean
	var tr [16]uint32
	for i := 0; i < 16; i++ {
		tr[i] = kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, tr[i], vTok[i])
	}
	for stride := 1; stride < 16; stride <<= 1 {
		for i := 0; i < 16; i += stride * 2 {
			tr[i] = kb.FAdd(tr[i], tr[i+stride])
		}
	}
	mean := kb.FMul(tr[0], cfInv16)

	// 3. Max-abs across all 256 dims -> INT4 block mean scale
	wMax := kb.SubgroupFMax(kb.FAbs(mean))
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smemPeak, ptrSPeak, subID, wMax)
	})
	kb.WorkgroupBarrier()
	hi := kb.LoadSharedF32(smemPeak, ptrSPeak, kb.C0)
	for w := uint32(1); w < 8; w++ {
		hi = kb.FMax(hi, kb.LoadSharedF32(smemPeak, ptrSPeak, kb.M.ConstantU32(kb.TU32, w)))
	}
	muScale := kb.FMul(hi, cfInv7)
	safeMuSc := kb.FMax(muScale, cfMinSc)
	qF := kb.ExtF32(GLSLFClamp, kb.FAdd(kb.ExtF32(GLSLRoundEven, kb.FDiv(mean, safeMuSc)), cf8), kb.CF0, cf15)
	nibU := kb.M.NewID()
	kb.M.Op(OpConvertFToU, kb.TU32, nibU, qF)
	nib := kb.BitAnd(nibU, cF)
	deqMu := kb.FMul(kb.FSub(kb.U32ToF32(nib), cf8), muScale)

	// Pack 8 consecutive lanes' INT4 nibbles into 1 u32 -> store in meanBuf[(blk*2+kvh)*68 + side*32 + (d>>3)]
	n1 := kb.SubgroupShuffleXorU32(nib, kb.C1)
	p2 := kb.BitOr(nib, kb.Shl(n1, kb.C4))
	p2n := kb.SubgroupShuffleXorU32(p2, kb.C2)
	p4 := kb.BitOr(p2, kb.Shl(p2n, kb.C8))
	p4n := kb.SubgroupShuffleXorU32(p4, kb.C4)
	p8 := kb.BitOr(p4, kb.Shl(p4n, kb.C16))
	recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)
	kb.If(kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0), func() {
		dstWord := kb.IAdd(recBase, kb.IAdd(kb.Shl(side, kb.C5), kb.Shr(d, kb.C3)))
		kb.StoreU32(meanU32, dstWord, p8)
	})
	kb.If(kb.IEq(d, kb.C0), func() {
		kb.StoreF32(meanF32, kb.IAdd(recBase, kb.IAdd(c64, side)), muScale)
	})

	// 4. For each of the 16 tokens: subtract deqMu, compute per-128-dim-half std, write normRes & scale
	isHiHalf := kb.UGe(d, c128)
	for i := uint32(0); i < 16; i++ {
		raw := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TF32, raw, vTok[i])
		res := kb.FSub(raw, deqMu)
		sW := kb.SubgroupFAdd(res)
		sqW := kb.SubgroupFAdd(kb.FMul(res, res))
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemSum, ptrSSum, subID, sW)
			kb.StoreSharedF32(smemSq, ptrSSq, subID, sqW)
		})
		kb.WorkgroupBarrier()
		// Half 0 = waves 0..3, Half 1 = waves 4..7
		sum0 := kb.FAdd(kb.FAdd(kb.LoadSharedF32(smemSum, ptrSSum, kb.C0), kb.LoadSharedF32(smemSum, ptrSSum, kb.C1)),
			kb.FAdd(kb.LoadSharedF32(smemSum, ptrSSum, kb.C2), kb.LoadSharedF32(smemSum, ptrSSum, kb.C3)))
		sq0 := kb.FAdd(kb.FAdd(kb.LoadSharedF32(smemSq, ptrSSq, kb.C0), kb.LoadSharedF32(smemSq, ptrSSq, kb.C1)),
			kb.FAdd(kb.LoadSharedF32(smemSq, ptrSSq, kb.C2), kb.LoadSharedF32(smemSq, ptrSSq, kb.C3)))
		m0 := kb.FMul(sum0, cfInv128)
		sd0 := kb.FMax(kb.Sqrt(kb.FMax(kb.FSub(kb.FMul(sq0, cfInv128), kb.FMul(m0, m0)), kb.CF0)), cfMinSD)

		sum1 := kb.FAdd(kb.FAdd(kb.LoadSharedF32(smemSum, ptrSSum, kb.C4), kb.LoadSharedF32(smemSum, ptrSSum, kb.C5)),
			kb.FAdd(kb.LoadSharedF32(smemSum, ptrSSum, kb.C6), kb.LoadSharedF32(smemSum, ptrSSum, kb.C7)))
		sq1 := kb.FAdd(kb.FAdd(kb.LoadSharedF32(smemSq, ptrSSq, kb.C4), kb.LoadSharedF32(smemSq, ptrSSq, kb.C5)),
			kb.FAdd(kb.LoadSharedF32(smemSq, ptrSSq, kb.C6), kb.LoadSharedF32(smemSq, ptrSSq, kb.C7)))
		m1 := kb.FMul(sum1, cfInv128)
		sd1 := kb.FMax(kb.Sqrt(kb.FMax(kb.FSub(kb.FMul(sq1, cfInv128), kb.FMul(m1, m1)), kb.CF0)), cfMinSD)

		mySD := kb.Select(kb.TF32, isHiHalf, sd1, sd0)
		normVal := kb.FMul(res, kb.FDiv(cf2, mySD))

		tokLocal := kb.IAdd(kb.Shl(blkLocal, kb.C4), kb.M.ConstantU32(kb.TU32, i))
		rowIdx := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tokLocal, kb.C1), kvh), kb.C1), side)
		kb.StoreF32(resNormF32, kb.IAdd(kb.IMul(rowIdx, c256), d), normVal)
		kb.If(kb.IEq(d, kb.C0), func() {
			kb.StoreU32(resScU32, rowIdx, kb.PackHalf2x16(kb.FMul(sd0, cfHalf), kb.FMul(sd1, cfHalf)))
		})
		kb.WorkgroupBarrier()
	}
	return kb.EndMain()
}

// SealKVViterbiPushConst (72 bytes <= 128 B) for SealKVViterbiEncodeShader.
type SealKVViterbiPushConst struct {
	ResNormAddr    uint64 // [numTokens, 2 kvh, 2 side, 256 f32] normalized residual
	ResScaleAddr   uint64 // [numTokens, 2 kvh, 2 side] u32 FP16x2 {sc0, sc1}
	CodebookAddr   uint64 // [1024] f32 exact L=10 CPTC codebook
	CacheCodeAddr  uint64 // VRAM paged cache K or V codes
	CacheScaleAddr uint64 // VRAM paged cache K or V scales
	PageToSlotAddr uint64 // [maxPages] u32 logicalPage -> VRAM vSlot (0xFFFFFFFF -> SysRAM fallback)
	SysDirAddr     uint64 // [KVSysMaxSegs*4] u64 segmented SysRAM directory (optional)
	StartTok       uint32 // first logical token index (= StartBlock * 16)
	Side           uint32 // 0 = K, 1 = V
	TotalJobs      uint32 // optional persistent grid-stride total jobs (0 = 1 job per WG)
	GridStride     uint32 // optional persistent grid-stride step (= launched gridX)
}

// SealKVViterbiEncodeShader implements exact two-pass tail-biting Viterbi L=10 CPTC encoding
// (matching sealkv/csrc/rocm/encode.hip) for Bits=4 (P=16, S=64 threads) or Bits=2 (P=4, S=256 threads).
// Each workgroup encodes one 128-dim half of (tokLocal, kvh, Side) and writes packed codes + scale directly
// into paged VRAM (or SysRAM GTT if evicted).
// Grid = (numTokens * 2 kvh * 2 halves, 1, 1), local_size_x = 1024 / (1<<Bits).
func SealKVViterbiEncodeShader(bits int) []uint32 {
	P := 1 << bits
	S := 1024 / P
	localX := uint32(S)
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemW, ptrSW := kb.DeclareWorkgroupF32(128)
	smemCost, ptrSCost := kb.DeclareWorkgroupF32(uint32(2 * S))
	// Pack 4 consecutive time steps (bytes) per u32: 32 * S u32s (8 KiB for 4-bit, 32 KiB for 2-bit)
	smemHist, ptrSHist := kb.DeclareWorkgroupU32(uint32(32 * S))
	smemSym, ptrSSym := kb.DeclareWorkgroupU32(128)
	smemWinCost, ptrSWinCost := kb.DeclareWorkgroupF32(uint32(S / 32))
	smemWinSt, ptrSWinSt := kb.DeclareWorkgroupU32(uint32(S / 32))
	smemSel, ptrSSel := kb.DeclareWorkgroupU32(1)
	kb.BeginMain(localX)

	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
	vBestC := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vBestC, StorageFunction)
	vBestP := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vBestP, StorageFunction)
	vH4 := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vH4, StorageFunction)
	vCurS := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vCurS, StorageFunction)
	vMinC := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMinC, StorageFunction)
	vMinS := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vMinS, StorageFunction)
	vEffPage := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU32, vEffPage, StorageFunction)
	vEffCode := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffCode, StorageFunction)
	vEffSc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnU64, vEffSc, StorageFunction)

	resNormF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	resScU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	cbF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cacheCodeAddr := kb.LoadPC(3, kb.TU64)
	cacheScAddr := kb.LoadPC(4, kb.TU64)
	p2sAddr := kb.LoadPC(5, kb.TU64)
	sysDirAddr := kb.LoadPC(6, kb.TU64)
	startTok := kb.LoadPC(7, kb.TU32)
	side := kb.LoadPC(8, kb.TU32)

	wg := kb.WGIdX()
	state := kb.LocalIdx() // 0..S-1
	lane := kb.SubLane()
	subID := kb.Shr(state, kb.C5)

	half := kb.BitAnd(wg, kb.C1)
	kvh := kb.BitAnd(kb.Shr(wg, kb.C1), kb.C1)
	tokLocal := kb.Shr(wg, kb.C2)
	pos := kb.IAdd(startTok, tokLocal)
	rowIdx := kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(tokLocal, kb.C1), kvh), kb.C1), side)

	cBits := kb.M.ConstantU32(kb.TU32, uint32(bits))
	cPMask := kb.M.ConstantU32(kb.TU32, uint32(P-1))
	cS := kb.M.ConstantU32(kb.TU32, uint32(S))
	c127 := kb.M.ConstantU32(kb.TU32, 127)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c63 := kb.M.ConstantU32(kb.TU32, 63)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cfInf := kb.M.ConstantF32(kb.TF32, 1e30)

	// Load this thread's P codebook values into registers: cb[p] = codebook[p*S + state]
	cbReg := make([]uint32, P)
	for p := 0; p < P; p++ {
		cbReg[p] = kb.LoadF32(cbF32, kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(p*S)), state))
	}

	// Load 128 normalized residual elements for this half into smemW[0..127]
	srcBase := kb.IAdd(kb.IMul(rowIdx, c256), kb.IMul(half, c128))
	if S == 64 {
		kb.StoreSharedF32(smemW, ptrSW, state, kb.LoadF32(resNormF32, kb.IAdd(srcBase, state)))
		s64 := kb.IAdd(state, c64)
		kb.StoreSharedF32(smemW, ptrSW, s64, kb.LoadF32(resNormF32, kb.IAdd(srcBase, s64)))
	} else {
		kb.If(kb.ULt(state, c128), func() {
			kb.StoreSharedF32(smemW, ptrSW, state, kb.LoadF32(resNormF32, kb.IAdd(srcBase, state)))
		})
	}
	kb.WorkgroupBarrier()

	// Two-pass tail-biting Viterbi (pass 0 finds best cut state at midpoint; pass 1 runs closed loop)
	for pass := 0; pass < 2; pass++ {
		if pass == 0 {
			kb.StoreSharedF32(smemCost, ptrSCost, state, kb.CF0)
		} else {
			selSt := kb.LoadSharedU32(smemSel, ptrSSel, kb.C0)
			initC := kb.Select(kb.TF32, kb.IEq(state, selSt), kb.CF0, cfInf)
			kb.StoreSharedF32(smemCost, ptrSCost, state, initC)
		}
		kb.WorkgroupBarrier()

		kb.M.Op(OpStore, vH4, kb.C0)
		kb.ForU32DontUnroll(kb.C0, c128, kb.C1, func(t uint32) {
			var col uint32
			if pass == 0 {
				col = kb.BitAnd(kb.ISub(c63, t), c127)
			} else {
				col = kb.ISub(c127, t)
			}
			x := kb.LoadSharedF32(smemW, ptrSW, col)
			curRowOff := kb.Select(kb.TU32, kb.INe(kb.BitAnd(t, kb.C1), kb.C0), cS, kb.C0)
			nxtRowOff := kb.Select(kb.TU32, kb.INe(kb.BitAnd(t, kb.C1), kb.C0), kb.C0, cS)

			kb.M.Op(OpStore, vBestC, cfInf)
			kb.M.Op(OpStore, vBestP, kb.C0)
			for p := 0; p < P; p++ {
				delta := kb.FSub(x, cbReg[p])
				prevState := kb.Shr(kb.IAdd(kb.M.ConstantU32(kb.TU32, uint32(p*S)), state), cBits)
				cand := kb.FMA(delta, delta, kb.LoadSharedF32(smemCost, ptrSCost, kb.IAdd(curRowOff, prevState)))
				curBest := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curBest, vBestC)
				curP := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, curP, vBestP)
				better := kb.FLt(cand, curBest)
				kb.M.Op(OpStore, vBestC, kb.Select(kb.TF32, better, cand, curBest))
				kb.M.Op(OpStore, vBestP, kb.Select(kb.TU32, better, kb.M.ConstantU32(kb.TU32, uint32(p)), curP))
			}
			finC := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TF32, finC, vBestC)
			finP := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, finP, vBestP)
			kb.StoreSharedF32(smemCost, ptrSCost, kb.IAdd(nxtRowOff, state), finC)

			// Pack 4 consecutive steps into vH4 and store every 4th step (t&3 == 3)
			tMod4 := kb.BitAnd(t, kb.C3)
			prevH4 := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TU32, prevH4, vH4)
			baseH4 := kb.Select(kb.TU32, kb.IEq(tMod4, kb.C0), kb.C0, prevH4)
			newH4 := kb.BitOr(baseH4, kb.Shl(finP, kb.Shl(tMod4, kb.C3)))
			kb.M.Op(OpStore, vH4, newH4)
			kb.If(kb.IEq(tMod4, kb.C3), func() {
				kb.StoreSharedU32(smemHist, ptrSHist, kb.IAdd(kb.IMul(kb.Shr(t, kb.C2), cS), state), newH4)
			})
			kb.WorkgroupBarrier()
		})

		if pass == 0 {
			// Find global argmin state of smemCost[0..S-1]
			kb.M.Op(OpStore, vMinC, kb.LoadSharedF32(smemCost, ptrSCost, state))
			kb.M.Op(OpStore, vMinS, state)
			for _, sh := range []uint32{16, 8, 4, 2, 1} {
				cSh := kb.M.ConstantU32(kb.TU32, sh)
				mc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, mc, vMinC)
				ms := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, ms, vMinS)
				oc := kb.SubgroupShuffleXorF32(mc, cSh)
				os := kb.SubgroupShuffleXorU32(ms, cSh)
				take := kb.LogOr(kb.FLt(oc, mc), kb.LogAnd(kb.FEq(oc, mc), kb.ULt(os, ms)))
				kb.M.Op(OpStore, vMinC, kb.Select(kb.TF32, take, oc, mc))
				kb.M.Op(OpStore, vMinS, kb.Select(kb.TU32, take, os, ms))
			}
			kb.If(kb.IEq(lane, kb.C0), func() {
				mc := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, mc, vMinC)
				ms := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, ms, vMinS)
				kb.StoreSharedF32(smemWinCost, ptrSWinCost, subID, mc)
				kb.StoreSharedU32(smemWinSt, ptrSWinSt, subID, ms)
			})
			kb.WorkgroupBarrier()
			kb.If(kb.IEq(state, kb.C0), func() {
				kb.M.Op(OpStore, vMinC, kb.LoadSharedF32(smemWinCost, ptrSWinCost, kb.C0))
				kb.M.Op(OpStore, vMinS, kb.LoadSharedU32(smemWinSt, ptrSWinSt, kb.C0))
				for w := uint32(1); w < uint32(S/32); w++ {
					cw := kb.M.ConstantU32(kb.TU32, w)
					oc := kb.LoadSharedF32(smemWinCost, ptrSWinCost, cw)
					os := kb.LoadSharedU32(smemWinSt, ptrSWinSt, cw)
					mc := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, mc, vMinC)
					ms := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, ms, vMinS)
					take := kb.LogOr(kb.FLt(oc, mc), kb.LogAnd(kb.FEq(oc, mc), kb.ULt(os, ms)))
					kb.M.Op(OpStore, vMinC, kb.Select(kb.TF32, take, oc, mc))
					kb.M.Op(OpStore, vMinS, kb.Select(kb.TU32, take, os, ms))
				}
				// Trace back from t=127 down to 64 to get cut state at midpoint (matching encode.hip!)
				ms := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, ms, vMinS)
				kb.M.Op(OpStore, vCurS, ms)
				kb.ForU32DontUnroll(kb.C0, c64, kb.C1, func(step uint32) {
					tIdx := kb.ISub(c127, step)
					s := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, s, vCurS)
					hWord := kb.LoadSharedU32(smemHist, ptrSHist, kb.IAdd(kb.IMul(kb.Shr(tIdx, kb.C2), cS), s))
					hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, kb.C3), kb.C3)), cFF)
					nextS := kb.Shr(kb.IAdd(kb.IMul(hp, cS), s), cBits)
					kb.M.Op(OpStore, vCurS, nextS)
				})
				selFin := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TU32, selFin, vCurS)
				kb.StoreSharedU32(smemSel, ptrSSel, kb.C0, selFin)
			})
			kb.WorkgroupBarrier()
		} else {
			// Pass 1 traceback: emit symbols[0..127]
			kb.If(kb.IEq(state, kb.C0), func() {
				kb.M.Op(OpStore, vCurS, kb.LoadSharedU32(smemSel, ptrSSel, kb.C0))
				kb.ForU32DontUnroll(kb.C0, c128, kb.C1, func(dIdx uint32) {
					tIdx := kb.ISub(c127, dIdx)
					s := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, s, vCurS)
					kb.StoreSharedU32(smemSym, ptrSSym, dIdx, kb.BitAnd(s, cPMask))
					hWord := kb.LoadSharedU32(smemHist, ptrSHist, kb.IAdd(kb.IMul(kb.Shr(tIdx, kb.C2), cS), s))
					hp := kb.BitAnd(kb.Shr(hWord, kb.Shl(kb.BitAnd(tIdx, kb.C3), kb.C3)), cFF)
					nextS := kb.Shr(kb.IAdd(kb.IMul(hp, cS), s), cBits)
					kb.M.Op(OpStore, vCurS, nextS)
				})
			})
			kb.WorkgroupBarrier()
		}
	}

	// Resolve destination VRAM page or segmented SysRAM GTT page
	nWordsHalf := uint32(4 * bits) // 16 u32 for 4-bit, 8 u32 for 2-bit
	cNWordsHalf := kb.M.ConstantU32(kb.TU32, nWordsHalf)
	kb.If(kb.ULt(state, cNWordsHalf), func() {
		logPage := kb.Shr(pos, kb.C2)
		subCell := kb.BitAnd(pos, kb.C3)
		cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
		cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
		cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
		cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)

		p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
		vp := kb.LoadU32(p2sBuf, logPage)
		kb.M.Op(OpStore, vEffPage, vp)
		kb.M.Op(OpStore, vEffCode, cacheCodeAddr)
		kb.M.Op(OpStore, vEffSc, cacheScAddr)
		kb.If(kb.LogAnd(kb.IEq(vp, cInvalid), kb.INeU64(sysDirAddr, cU64Zero)), func() {
			dirU64 := kb.U64ToBuf(kb.PtrBufU64, sysDirAddr)
			dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
			kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
			// dir[0]=K, [1]=V, [2]=KSc, [3]=VSc
			kb.M.Op(OpStore, vEffCode, kb.LoadU64(dirU64, kb.IAdd(dirBase, side)))
			kb.M.Op(OpStore, vEffSc, kb.LoadU64(dirU64, kb.IAdd(dirBase, kb.IAdd(kb.C2, side))))
		})
		effPage := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU32, effPage, vEffPage)
		effCode := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effCode, vEffCode)
		effSc := kb.M.NewID()
		kb.M.Op(OpLoad, kb.TU64, effSc, vEffSc)

		cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), subCell)
		codeU32 := kb.U64ToBuf(kb.PtrBufU32, effCode)
		scU32 := kb.U64ToBuf(kb.PtrBufU32, effSc)

		// Pack symbols into 1 u32: symsPerWord = 32 / bits (8 for 4-bit, 16 for 2-bit)
		symsPerWord := 32 / bits
		wordVal := kb.C0
		baseSym := kb.IMul(state, kb.M.ConstantU32(kb.TU32, uint32(symsPerWord)))
		for e := 0; e < symsPerWord; e++ {
			sym := kb.LoadSharedU32(smemSym, ptrSSym, kb.IAdd(baseSym, kb.M.ConstantU32(kb.TU32, uint32(e))))
			if e == 0 {
				wordVal = sym
			} else {
				wordVal = kb.BitOr(wordVal, kb.Shl(sym, kb.M.ConstantU32(kb.TU32, uint32(e*bits))))
			}
		}
		dstOff := kb.IAdd(kb.IAdd(kb.IMul(cellHead, kb.M.ConstantU32(kb.TU32, nWordsHalf*2)), kb.IMul(half, cNWordsHalf)), state)
		kb.StoreU32(codeU32, dstOff, wordVal)

		// Half 0, state 0 writes the per-cellHead packed FP16x2 scale {sc0, sc1}
		kb.If(kb.LogAnd(kb.IEq(half, kb.C0), kb.IEq(state, kb.C0)), func() {
			kb.StoreU32(scU32, cellHead, kb.LoadU32(resScU32, rowIdx))
		})
	})
	return kb.EndMain()
}

// SealKVAttnPushConst (128 bytes <= 128 B) for QSAAttentionSealKVShader.
type SealKVAttnPushConst struct {
	QFullAddr      uint64 // 0:  [T, 24*512] f32
	KCacheAddr     uint64 // 8:  VRAM sealed K codes
	VCacheAddr     uint64 // 16: VRAM sealed V codes
	KScaleAddr     uint64 // 24: VRAM sealed K FP16x2 scales
	VScaleAddr     uint64 // 32: VRAM sealed V FP16x2 scales
	SelAddr        uint64 // 40: [T, SelStride] u32 logical cell IDs
	WidthsAddr     uint64 // 48: [T] u32
	OutAddr        uint64 // 56: [T, 24*256] f32 or f16
	PageToSlotAddr uint64 // 64: [maxPages] u32
	SysDirAddr     uint64 // 72: [KVSysMaxSegs*4] u64 (segmented SysRAM GTT)
	SinkKVAddr     uint64 // 80: [128, 2, 2, 128 u32] exact FP16 rotated K'/V'
	WinKVAddr      uint64 // 88: [512, 2, 2, 128 u32] exact FP16 rotated K'/V' ring
	MeanAddr       uint64 // 96: [maxBlocks, 2, 68 u32] INT4 block means + FP32 scales
	CodebookAddr   uint64 // 104: [1024] f32 L=10 CPTC codebook
	SelStride      uint32 // 112
	SealedEnd      uint32 // 116: tokens in [128 .. SealedEnd) are sealed; <128 in Sink, >=SealedEnd in Win
	PadOutF16      uint32 // 120: 0=F32 out, 1=FP16 out
	Pad            uint32 // 124
}

// QSAAttentionSealKVShader computes causal 12:1 GQA attention over 3-region SealKV caches
// (exact FP16 Sink + exact FP16 Recent Window + sealed L=10 CPTC + INT4 BMS middle).
// Grid = (24, T, 1), local_size_x = 256.
func QSAAttentionSealKVShader(kBits, vBits int) []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 116, 120, 124}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)

	smemCB, ptrSCB := kb.DeclareWorkgroupF32(1024)
	smemM, ptrSM := kb.DeclareWorkgroupF32(8)
	smemL, ptrSL := kb.DeclareWorkgroupF32(8)
	smemAcc, ptrSAcc := kb.DeclareWorkgroupF32(8 * 256)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	tPtrFnU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	tPtrFnU64 := kb.M.TypePointer(StorageFunction, kb.TU64)
	kb.BeginMain(localX)

	vMax := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vMax, StorageFunction)
	vSum := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vSum, StorageFunction)
	vLogit := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrFnF32, vLogit, StorageFunction)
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
		kb.M.Op(OpStore, vAcc[j], kb.CF0)
	}
	cNegHuge := kb.M.ConstantF32(kb.TF32, -1e30)
	kb.M.Op(OpStore, vMax, cNegHuge)
	kb.M.Op(OpStore, vSum, kb.CF0)

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	qFullF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheAddr := kb.LoadPC(1, kb.TU64)
	vCacheAddr := kb.LoadPC(2, kb.TU64)
	kScAddr := kb.LoadPC(3, kb.TU64)
	vScAddr := kb.LoadPC(4, kb.TU64)
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outAddr := kb.LoadPC(7, kb.TU64)
	outBuf := kb.U64ToBuf(kb.PtrBufF32, outAddr)
	outU32Buf := kb.U64ToBuf(kb.PtrBufU32, outAddr)
	p2sAddr := kb.LoadPC(8, kb.TU64)
	sysDirAddr := kb.LoadPC(9, kb.TU64)
	sinkU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(10, kb.TU64))
	winU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(11, kb.TU64))
	meanAddr := kb.LoadPC(12, kb.TU64)
	meanU32 := kb.U64ToBuf(kb.PtrBufU32, meanAddr)
	meanF32 := kb.U64ToBuf(kb.PtrBufF32, meanAddr)
	cbF32 := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(13, kb.TU64))
	selStride := kb.LoadPC(14, kb.TU32)
	sealedEnd := kb.LoadPC(15, kb.TU32)
	padOutF16 := kb.LoadPC(16, kb.TU32)

	// Load 1,024-entry L=10 CPTC codebook into LDS once per workgroup (4 loads/thread)
	for c := uint32(0); c < 4; c++ {
		idx := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, c*256))
		kb.StoreSharedF32(smemCB, ptrSCB, idx, kb.LoadF32(cbF32, idx))
	}
	kb.WorkgroupBarrier()

	cU64Zero := kb.M.ConstantU64(kb.TU64, 0)
	cInvalid := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	cSegShift := kb.M.ConstantU32(kb.TU32, KVSysSegShift)
	cSegMask := kb.M.ConstantU32(kb.TU32, KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysDirAddr, cU64Zero)
	p2sBuf := kb.U64ToBuf(kb.PtrBufU32, p2sAddr)
	sysDirU64 := kb.U64ToBuf(kb.PtrBufU64, sysDirAddr)
	outIsF16 := kb.INe(padOutF16, kb.C0)

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c65 := kb.M.ConstantU32(kb.TU32, 65)
	c68 := kb.M.ConstantU32(kb.TU32, SealKVMeanU32PerH)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c511 := kb.M.ConstantU32(kb.TU32, 511)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c1023 := kb.M.ConstantU32(kb.TU32, 1023)
	c6144 := kb.M.ConstantU32(kb.TU32, 24*256)
	c12288 := kb.M.ConstantU32(kb.TU32, 24*512)
	cF := kb.M.ConstantU32(kb.TU32, 0xF)
	cf8 := kb.M.ConstantF32(kb.TF32, 8.0)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, 1.0/16.0)

	kvh := kb.UDiv(qh, c12)
	qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	var q8 [8]uint32
	for j := uint32(0); j < 8; j++ {
		q8[j] = kb.LoadF32(qFullF32, kb.IAdd(qBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))))
	}
	qRot := emitSealRHT256Fwd(kb, lane, q8)

	isOddLane := kb.INe(kb.BitAnd(lane, kb.C1), kb.C0)
	halfLane := kb.Shr(lane, kb.C1) // 0..15 (for FP16x2 word indexing)
	muWordInSub := kb.Shr(lane, kb.C3)              // 0..3
	muShift := kb.Shl(kb.BitAnd(lane, kb.C7), kb.C2) // 0,4,...,28

	// Helper to decode a 10-bit circular CPTC window at dLocal = lane + (j&3)*32 inside a 128-dim half
	decodeCPTC := func(bufU32, halfBaseU32 uint32, jLocal uint32, bits int) uint32 {
		nWords := uint32(4 * bits) // 16 for 4-bit, 8 for 2-bit
		cNWMask := kb.M.ConstantU32(kb.TU32, nWords-1)
		cBits := kb.M.ConstantU32(kb.TU32, uint32(bits))
		dLocal := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, jLocal*32))
		bitPos := kb.IMul(dLocal, cBits)
		wIdx := kb.Shr(bitPos, kb.C5)
		wNxt := kb.BitAnd(kb.IAdd(wIdx, kb.C1), cNWMask)
		sh := kb.BitAnd(bitPos, kb.M.ConstantU32(kb.TU32, 31))
		w0 := kb.LoadU32(bufU32, kb.IAdd(halfBaseU32, wIdx))
		lo := kb.Shr(w0, sh)
		// Only cross word boundary when sh > 22 (max bit 22+9=31)
		needHi := kb.UGt(sh, kb.M.ConstantU32(kb.TU32, 22))
		safeShHi := kb.Select(kb.TU32, needHi, kb.ISub(kb.C32, sh), kb.C0)
		w1 := kb.LoadU32(bufU32, kb.IAdd(halfBaseU32, wNxt))
		hi := kb.Select(kb.TU32, needHi, kb.Shl(w1, safeShHi), kb.C0)
		win := kb.BitAnd(kb.BitOr(lo, hi), c1023)
		return kb.LoadSharedF32(smemCB, ptrSCB, win)
	}

	kWordsHalf := kb.M.ConstantU32(kb.TU32, uint32(4*kBits))
	kWordsCell := kb.M.ConstantU32(kb.TU32, uint32(8*kBits))
	vWordsHalf := kb.M.ConstantU32(kb.TU32, uint32(4*vBits))
	vWordsCell := kb.M.ConstantU32(kb.TU32, uint32(8*vBits))

	kb.ForU32DontUnroll(subID, width, kb.C8, func(si uint32) {
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, si))
		isSink := kb.ULt(slot, c128)
		isWin := kb.UGe(slot, sealedEnd)
		isUnsealed := kb.LogOr(isSink, isWin)

		kb.IfElse(isUnsealed, func() {
			// Exact FP16 Sink (<128) or Recent Window (>=sealedEnd)
			var kVals [8]uint32
			var vVals [8]uint32
			dotPart := kb.CF0
			kb.IfElse(isSink, func() {
				kBase := kb.IMul(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), c128)
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(sinkU32, kb.IAdd(kBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)))
					v2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, pk)
					kVals[j] = kb.Select(kb.TF32, isOddLane, kb.Extract(kb.TF32, v2, 1), kb.Extract(kb.TF32, v2, 0))
					dotPart = kb.FMA(qRot[j], kVals[j], dotPart)
				}
				kb.M.Op(OpStore, vLogit, kb.FMul(kb.SubgroupFAdd(dotPart), cfInvSqrt256))
			}, func() {
				wSlot := kb.BitAnd(slot, c511)
				kBase := kb.IMul(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), c128)
				dotW := kb.CF0
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(winU32, kb.IAdd(kBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)))
					v2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, pk)
					kv := kb.Select(kb.TF32, isOddLane, kb.Extract(kb.TF32, v2, 1), kb.Extract(kb.TF32, v2, 0))
					dotW = kb.FMA(qRot[j], kv, dotW)
				}
				kb.M.Op(OpStore, vLogit, kb.FMul(kb.SubgroupFAdd(dotW), cfInvSqrt256))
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

			kb.IfElse(isSink, func() {
				vBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(slot, kb.C1), kvh), kb.C1), kb.C1), c128)
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(sinkU32, kb.IAdd(vBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)))
					v2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, pk)
					vVals[j] = kb.Select(kb.TF32, isOddLane, kb.Extract(kb.TF32, v2, 1), kb.Extract(kb.TF32, v2, 0))
					curA := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, curA, vAcc[j])
					kb.M.Op(OpStore, vAcc[j], kb.FMA(p, vVals[j], kb.FMul(curA, alpha)))
				}
			}, func() {
				wSlot := kb.BitAnd(slot, c511)
				vBase := kb.IMul(kb.IAdd(kb.Shl(kb.IAdd(kb.Shl(wSlot, kb.C1), kvh), kb.C1), kb.C1), c128)
				for j := uint32(0); j < 8; j++ {
					pk := kb.LoadU32(winU32, kb.IAdd(vBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*16), halfLane)))
					v2 := kb.M.NewID()
					kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, pk)
					vv := kb.Select(kb.TF32, isOddLane, kb.Extract(kb.TF32, v2, 1), kb.Extract(kb.TF32, v2, 0))
					curA := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TF32, curA, vAcc[j])
					kb.M.Op(OpStore, vAcc[j], kb.FMA(p, vv, kb.FMul(curA, alpha)))
				}
			})
		}, func() {
			// Sealed middle [128 .. sealedEnd): L=10 CPTC + INT4 BMS
			logPage := kb.Shr(slot, kb.C2)
			kb.M.Op(OpStore, vEffPage, logPage)
			kb.M.Op(OpStore, vEffK, kCacheAddr)
			kb.M.Op(OpStore, vEffV, vCacheAddr)
			kb.M.Op(OpStore, vEffKSc, kScAddr)
			kb.M.Op(OpStore, vEffVSc, vScAddr)
			kb.If(hasP2S, func() {
				vp := kb.LoadU32(p2sBuf, logPage)
				isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalid))
				kb.IfElse(isSys, func() {
					dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
					kb.M.Op(OpStore, vEffPage, kb.BitAnd(logPage, cSegMask))
					kb.M.Op(OpStore, vEffK, kb.LoadU64(sysDirU64, dirBase))
					kb.M.Op(OpStore, vEffV, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C1)))
					kb.M.Op(OpStore, vEffKSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C2)))
					kb.M.Op(OpStore, vEffVSc, kb.LoadU64(sysDirU64, kb.IAdd(dirBase, kb.C3)))
				}, func() {
					kb.M.Op(OpStore, vEffPage, vp)
				})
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
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))

			kU32 := kb.U64ToBuf(kb.PtrBufU32, effK)
			vU32 := kb.U64ToBuf(kb.PtrBufU32, effV)
			kScU32 := kb.U64ToBuf(kb.PtrBufU32, effKSc)
			vScU32 := kb.U64ToBuf(kb.PtrBufU32, effVSc)

			blk := kb.Shr(slot, kb.C4)
			recBase := kb.IMul(kb.IAdd(kb.Shl(blk, kb.C1), kvh), c68)

			// K decode + dot
			kScPack := kb.LoadU32(kScU32, cellHead)
			kScV := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, kScV, kb.GLSL, GLSLUnpackHalf2x16, kScPack)
			kSc0 := kb.Extract(kb.TF32, kScV, 0)
			kSc1 := kb.Extract(kb.TF32, kScV, 1)
			kMuSc := kb.LoadF32(meanF32, kb.IAdd(recBase, c64))
			kBase0 := kb.IMul(cellHead, kWordsCell)
			kBase1 := kb.IAdd(kBase0, kWordsHalf)

			dotK := kb.CF0
			for j := uint32(0); j < 8; j++ {
				hBase := kBase0
				sc := kSc0
				jLoc := j
				if j >= 4 {
					hBase = kBase1
					sc = kSc1
					jLoc = j - 4
				}
				cbVal := decodeCPTC(kU32, hBase, jLoc, kBits)
				mw := kb.LoadU32(meanU32, kb.IAdd(recBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, j*4), muWordInSub)))
				muNib := kb.BitAnd(kb.Shr(mw, muShift), cF)
				muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), kMuSc)
				kVal := kb.FMA(cbVal, sc, muVal)
				dotK = kb.FMA(qRot[j], kVal, dotK)
			}
			logit := kb.FMul(kb.SubgroupFAdd(dotK), cfInvSqrt256)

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

			// V decode + accumulate
			vScPack := kb.LoadU32(vScU32, cellHead)
			vScV := kb.M.NewID()
			kb.M.Op(OpExtInst, kb.TVec2F32, vScV, kb.GLSL, GLSLUnpackHalf2x16, vScPack)
			vSc0 := kb.Extract(kb.TF32, vScV, 0)
			vSc1 := kb.Extract(kb.TF32, vScV, 1)
			vMuSc := kb.LoadF32(meanF32, kb.IAdd(recBase, c65))
			vBase0 := kb.IMul(cellHead, vWordsCell)
			vBase1 := kb.IAdd(vBase0, vWordsHalf)

			for j := uint32(0); j < 8; j++ {
				hBase := vBase0
				sc := vSc0
				jLoc := j
				if j >= 4 {
					hBase = vBase1
					sc = vSc1
					jLoc = j - 4
				}
				cbVal := decodeCPTC(vU32, hBase, jLoc, vBits)
				mw := kb.LoadU32(meanU32, kb.IAdd(recBase, kb.IAdd(kb.M.ConstantU32(kb.TU32, 32+j*4), muWordInSub)))
				muNib := kb.BitAnd(kb.Shr(mw, muShift), cF)
				muVal := kb.FMul(kb.FSub(kb.U32ToF32(muNib), cf8), vMuSc)
				vVal := kb.FMA(cbVal, sc, muVal)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[j])
				kb.M.Op(OpStore, vAcc[j], kb.FMA(p, vVal, kb.FMul(curA, alpha)))
			}
		})
	})

	// Merge 8 Wave32 online-softmax partials in LDS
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

	// Wave 0 merges all 8 waves, applies inverse RHT256 ONCE, gates & stores!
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
		unrot := emitSealRHT256Inv(kb, lane, merged)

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
