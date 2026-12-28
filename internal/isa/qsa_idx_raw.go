package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildQSADecodeScorerSDotRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSADecodeScorerSDot (symmetric-S8 Q x S8 K Decode QSA block scorer using v_dot4_i32_i8).
//
// ABI: QSADecodeScorerS8PushConst (64 B), Grid = (512, 1, 1), localX = 256 (8 waves/WG).
// Optimizations vs IR:
//   - T==1 fast path: preloads all 4 heads of Q into VGPRs ONCE before tile loop (zero LDS, zero barriers, zero per-tile Q loads).
//   - T>=2 path: cooperatively stages Q[0..T-1] into LDS (<= 9,216 B) ONCE before tile loop (zero per-tile global Q loads).
//   - Double-buffered software-pipelined K pool loads (THLoadNT, ScopeCU) overlapping v_dot4_i32_i8 + DPP reductions + stores.
//   - 1-cycle DPPQuadPerm xor-1 / xor-2 reductions for chunk sums.
func BuildQSADecodeScorerSDotRawSpec() rdna4.KernelSpec {
	const (
		sQLo, sQHi       = 4, 5
		sPoolLo, sPoolHi = 6, 7
		sScLo, sScHi     = 8, 9
		sGMLo, sGMHi     = 10, 11
		sLiveLo, sLiveHi = 12, 13
		sBasePos         = 14
		sT               = 15
		sNBlocks         = 16
		sStride          = 17
		sRingBlocks      = 18
		sPad             = 19 // reused as sWgX? no, keep sWgX at 2

		sWgX         = 2
		sWaveID      = 3
		sMinBlk      = 20
		sWinBlocks   = 21
		sNGroups     = 22
		sNWgTiles    = 23
		sEffStride   = 24
		sTile        = 25
		sWaveGrp     = 26
		sNextTile    = 27
		sNextWaveGrp = 28
		sHasNext     = 29
		sTmp0        = 30
		sTmp1        = 31
		sTmp2        = 32
		sSaveExec    = 33
		sUseRing     = 34
		sClampHi     = 35
		sTI          = 36
		sCurWaveGrp  = 37
		sRingPow2    = 38
		sRingMask    = 39
		sTotalQ      = 40
		sIdx         = 41
		sOutOff      = 42
		s144         = 43
	)

	// VGPR map (80 VGPRs -> 12 waves/SIMD = 6 WGs/CU = 48 waves/CU):
	//   vQ[0..31]  : T==1 preloaded Q (4 heads x 8 u32)
	//   vQSc[0..3] : T==1 preloaded Q scales (4 heads x 1 f32)
	//   (T>=2 reuses vQ[0..7] & vQSc[0] for per-head LDS loads!)
	const (
		vQ         = 0  // 0..31  (4-aligned for B128)
		vQSc       = 32 // 32..35
		vPrefK     = 36 // 36..43 (4-aligned)
		vCurK      = 44 // 44..51 (4-aligned)
		vPrefKSc   = 52
		vCurKSc    = 53
		vValidMask = 54
		vNextValid = 55
		vOut       = 56 // 56..59 (4-aligned for GlobalStoreB128!)
		vGm        = 60
		vSum       = 61
		vDf        = 62
		vDot       = 63
		vKByteOff  = 64 // mySafeB*144 + cChunk*32
		vKScOff    = 65 // mySafeB*144 + 128
		vLane      = 66
		vChunk     = 67
		vBlkInWave = 68
		vZero      = 69
		vT0        = 70
		vT1        = 71
		vT2        = 72
		vT3        = 73
		vLid       = 74
		vQChunkOff = 75 // cChunk * 32 (for T>=2 LDS reads)
	)
	const vQScOff = vZero // cChunk * 4 (vZero unused)
	const ldsQBase uint16 = 0 // 16 * 4 * 36 * 4 = 9,216 B <= 10,240 B

	a := rdna4.NewAsm()

	// 1. Save lid, wgX, load 64-byte kernarg block
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWgX, rdna4.RegTTmp9)
	a.SLoadB256(sQLo, 0, 0x00)
	a.SLoadB256(sLiveLo, 0, 0x20)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	// LiveBasePosAddr override
	a.SOrB32(sTmp0, sLiveLo, sLiveHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_live_bp")
	a.SLoadB32(sBasePos, sLiveLo, 0)
	a.SWaitKMCnt(0)
	a.SAddCoU32(sNBlocks, sBasePos, sT)
	a.SLshrB32(sNBlocks, sNBlocks, rdna4.SImm(2))
	a.Label("no_live_bp")

	// Window / ring math (exact match to QSADecodeScorerSDotSpec IR)
	a.SCmpGtU32(sRingBlocks, rdna4.SImm(0))
	a.SCSelectB32(sUseRing, rdna4.SImm(1), rdna4.SImm(0))
	a.SSubCoU32(sRingMask, sRingBlocks, rdna4.SImm(1))
	a.SAndB32(sTmp0, sRingBlocks, sRingMask)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sRingPow2, rdna4.SImm(1), rdna4.SImm(0))

	a.SMovB32(sMinBlk, rdna4.SImm(0))
	a.SCmpEqU32(sUseRing, rdna4.SImm(0))
	a.SCBranchSCC1("win_calc")
	a.SLshlB32(sTmp0, sRingBlocks, rdna4.SImm(2)) // resCells
	a.SAddCoU32(sTmp1, sBasePos, sT)              // endPos
	a.SCmpGtU32(sTmp1, sTmp0)
	a.SCBranchSCC0("win_calc")
	a.SSubCoU32(sTmp2, sTmp1, sTmp0)
	a.SAddCoU32(sTmp2, sTmp2, rdna4.SImm(3))
	a.SLshrB32(sMinBlk, sTmp2, rdna4.SImm(2))

	a.Label("win_calc")
	a.SCmpGtU32(sNBlocks, sMinBlk)
	a.SCBranchSCC0("early_exit")
	a.SSubCoU32(sWinBlocks, sNBlocks, sMinBlk)
	a.SAddCoU32(sTmp0, sWinBlocks, rdna4.SImm(7))
	a.SLshrB32(sNGroups, sTmp0, rdna4.SImm(3))
	a.SAddCoU32(sTmp0, sNGroups, rdna4.SImm(7))
	a.SLshrB32(sNWgTiles, sTmp0, rdna4.SImm(3))

	a.SCmpGeU32(sWgX, sNWgTiles)
	a.SCBranchSCC1("early_exit")

	a.SMovB32(sEffStride, sStride)
	a.SCmpEqU32(sStride, rdna4.SImm(0))
	a.SCBranchSCC0("have_stride")
	a.SMovB32Lit(sEffStride, 512)
	a.Label("have_stride")

	a.SMovB32Lit(sClampHi, 0x477FE000) // 65504.0f
	a.SMovB32Lit(s144, 144)

	// Thread / lane coordinates
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sWaveID, vT0)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VAndB32(vChunk, rdna4.SImm(3), vLane)
	a.VLshrrevB32(vBlkInWave, rdna4.SImm(2), vLane)
	a.VLshlrevB32(vQChunkOff, rdna4.SImm(5), vChunk) // cChunk * 32 B
	a.VLshlrevB32(vQScOff, rdna4.SImm(2), vChunk)    // cChunk * 4 B

	// Helper: compute vKByteOff, vKScOff, vValidMaskOut for sWGGrp
	emitCalcKAddr := func(sWGGrp, vValidOut uint32, tag string) {
		a.SLshlB32(sTmp0, sWGGrp, rdna4.SImm(3))
		a.VAddNcU32(vT0, sTmp0, vBlkInWave) // myLocB
		a.VCmpGtU32(sWinBlocks, vT0)
		a.VCndMaskB32E64(vValidOut, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
		a.VAddNcU32(vT1, sMinBlk, vT0) // myGlob

		a.SCmpEqU32(sUseRing, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_nomod")
		a.SCmpEqU32(sRingPow2, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_genmod")
		a.VAndB32(vT1, sRingMask, vT1)
		a.SBranch(tag + "_nomod")
		a.Label(tag + "_genmod")
		// Exact unsigned modulo vT1 %= sRingBlocks via restoring bit-by-bit loop (rare non-pow2 ring fallback)
		a.VMovB32(vT2, rdna4.VReg(vT1))
		a.VMovB32(vT1, rdna4.SImm(0))
		a.SMovB32(sTmp1, rdna4.SImm(32))
		a.Label(tag + "_modloop")
		a.VLshrrevB32(vT3, rdna4.SImm(31), vT2)
		a.VLshlrevB32(vT2, rdna4.SImm(1), vT2)
		a.VLshlrevB32(vT1, rdna4.SImm(1), vT1)
		a.VOrB32(vT1, rdna4.VReg(vT1), vT3)
		a.VCmpLeU32(sRingBlocks, vT1)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.VSubRevNcU32(vT1, sRingBlocks, vT1)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SSubCoU32(sTmp1, sTmp1, rdna4.SImm(1))
		a.SCmpGtU32(sTmp1, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_modloop")

		a.Label(tag + "_nomod")
		a.VAndB32(vT1, rdna4.VReg(vValidOut), vT1) // mySafeB = myValid ? myEffB : 0
		a.VMulLoU32(vT1, rdna4.VReg(vT1), s144)
		a.VAddNcU32(vKByteOff, rdna4.VReg(vT1), vQChunkOff)
		a.VAddNcU32Lit(vKScOff, 128, vT1)
	}

	emitLoadK := func() {
		a.SClause(2)
		a.GlobalLoadB128Ex(vPrefK+0, vKByteOff, sPoolLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrefK+4, vKByteOff, sPoolLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(vPrefKSc, vKScOff, sPoolLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	}

	emitScoreHead := func(qBase, qScReg uint32, first bool) {
		a.VDot4I32I8(vDot, rdna4.VReg(qBase+0), rdna4.VReg(vCurK+0), rdna4.SImm(0))
		for k := uint32(1); k < 8; k++ {
			a.VDot4I32I8(vDot, rdna4.VReg(qBase+k), rdna4.VReg(vCurK+k), rdna4.VReg(vDot))
		}
		a.VCvtF32I32(vDf, rdna4.VReg(vDot))
		a.VMulF32(vDf, rdna4.VReg(qScReg), vDf)
		// Exact chunk-sum reduction across 4 lanes via 1-cycle DPPQuadPerm (xor-1, xor-2)!
		a.VAddF32DPP(vDf, vDf, vDf, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32DPP(vDf, vDf, vDf, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VMaxNumF32(vDf, rdna4.SImm(0), vDf)
		if first {
			a.VMovB32(vSum, rdna4.VReg(vDf))
		} else {
			a.VAddF32(vSum, rdna4.VReg(vSum), vDf)
		}
	}

	emitReduceAndStore := func(sTIVal, sWGGrp uint32, tag string) {
		a.VMulF32(vSum, rdna4.VReg(vSum), vCurKSc)
		a.VMaxNumF32(vSum, rdna4.SImm(0), vSum)
		a.VMinNumF32(vSum, sClampHi, vSum)

		// GroupMax across 8 blocks (lanes 0,4,8,12,16,20,24,28) + pack 8 FP16 scores on lane 0
		a.DSSwizzleB32(vT0, vSum, 0x101F) // xor 4
		a.SWaitDSCnt(0)
		a.VMaxNumF32(vGm, rdna4.VReg(vSum), vT0)
		a.VCvtPkRtzF16F32(vOut+0, rdna4.VReg(vSum), vT0)

		a.DSSwizzleB32(vT0, vGm, 0x201F)     // xor 8
		a.DSSwizzleB32(vOut+1, vOut+0, 0x201F) // xor 8
		a.SWaitDSCnt(0)
		a.VMaxNumF32(vGm, rdna4.VReg(vGm), vT0)

		// 1-cycle VALU xor-16 / xor-24 cross-half swap (ZERO DS wait!)
		a.VPermLaneX16B32(vT0, vGm, rdna4.SImm(0), rdna4.SImm(0))
		a.VMaxNumF32(vGm, rdna4.VReg(vGm), vT0)
		a.VPermLaneX16B32(vOut+2, vOut+0, rdna4.SImm(0), rdna4.SImm(0))
		a.VPermLaneX16B32(vOut+3, vOut+1, rdna4.SImm(0), rdna4.SImm(0))

		skipLbl := "skip_st_" + tag
		a.SCmpLtU32(sWGGrp, sNGroups)
		a.SCBranchSCC0(skipLbl)
		a.SMulI32(sOutOff, sTIVal, sNGroups)
		a.SAddCoU32(sOutOff, sOutOff, sWGGrp)
		a.SLshlB32(sTmp0, sOutOff, rdna4.SImm(2))
		a.SLshlB32(sTmp1, sOutOff, rdna4.SImm(4))

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(vT0, sTmp0)
		a.GlobalStoreB32(vT0, vGm, sGMLo, 0)
		a.VMovB32(vT1, sTmp1)
		a.GlobalStoreB128(vT1, vOut, sScLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(skipLbl)
	}

	// =========================================================================
	// 2. Dispatch T == 1 fast path (VGPR Q, ZERO LDS, ZERO barriers!)
	// =========================================================================
	a.SCmpEqU32(sT, rdna4.SImm(1))
	a.SCBranchSCC0("path_t_gt1")

	// Preload Q[0..3] ONCE
	for h := uint32(0); h < 4; h++ {
		off := int32(h * 144)
		a.SClause(2)
		a.GlobalLoadB128(vQ+h*8+0, vQChunkOff, sQLo, off+0)
		a.GlobalLoadB128(vQ+h*8+4, vQChunkOff, sQLo, off+16)
		a.GlobalLoadB32(vQSc+h, vQScOff, sQLo, off+128)
	}
	// Issue tile 0 K load immediately alongside Q!
	a.SMovB32(sTile, sWgX)
	a.SLshlB32(sWaveGrp, sTile, rdna4.SImm(3))
	a.SAddCoU32(sWaveGrp, sWaveGrp, sWaveID)
	emitCalcKAddr(sWaveGrp, vNextValid, "t1p")
	emitLoadK()
	a.SWaitLoadCnt(0)

	a.Label("t1_loop")
	// Commit K & mask KSc by valid
	for i := uint32(0); i < 8; i++ {
		a.VMovB32(vCurK+i, rdna4.VReg(vPrefK+i))
	}
	a.VAndB32(vCurKSc, rdna4.VReg(vNextValid), vPrefKSc)
	a.SMovB32(sCurWaveGrp, sWaveGrp)

	// Prefetch next tile's K BEFORE computing current tile!
	a.SAddCoU32(sNextTile, sTile, sEffStride)
	a.SCmpLtU32(sNextTile, sNWgTiles)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("t1_nopref")
	a.SLshlB32(sNextWaveGrp, sNextTile, rdna4.SImm(3))
	a.SAddCoU32(sNextWaveGrp, sNextWaveGrp, sWaveID)
	emitCalcKAddr(sNextWaveGrp, vNextValid, "t1n")
	emitLoadK()
	a.Label("t1_nopref")

	emitScoreHead(vQ+0, vQSc+0, true)
	emitScoreHead(vQ+8, vQSc+1, false)
	emitScoreHead(vQ+16, vQSc+2, false)
	emitScoreHead(vQ+24, vQSc+3, false)
	a.SMovB32(sTI, rdna4.SImm(0))
	emitReduceAndStore(sTI, sCurWaveGrp, "t1")

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("all_done")
	a.SMovB32(sTile, sNextTile)
	a.SMovB32(sWaveGrp, sNextWaveGrp)
	a.SWaitLoadCnt(0)
	a.SBranch("t1_loop")

	// =========================================================================
	// 3. T >= 2 path (cooperative Q -> LDS ONCE, double-buffered K!)
	// =========================================================================
	a.Label("path_t_gt1")
	a.SMulI32Lit(sTotalQ, sT, 144) // T * 4 heads * 36 u32
	a.SMovB32(sIdx, rdna4.SImm(0))
	a.Label("q_ld_loop")
	a.VAddNcU32(vT0, sIdx, vLid)
	a.VCmpGtU32(sTotalQ, vT0)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("q_ld_skip")
	a.VLshlrevB32(vT1, rdna4.SImm(2), vT0) // byte off
	a.GlobalLoadB32(vT2, vT1, sQLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB32(vT1, vT2, ldsQBase)
	a.Label("q_ld_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sIdx, sIdx, 256)
	a.SCmpLtU32(sIdx, sTotalQ)
	a.SCBranchSCC1("q_ld_loop")

	// Issue tile 0 K load BEFORE waiting on Q barrier so GDDR6 overlaps LDS staging!
	a.SMovB32(sTile, sWgX)
	a.SLshlB32(sWaveGrp, sTile, rdna4.SImm(3))
	a.SAddCoU32(sWaveGrp, sWaveGrp, sWaveID)
	emitCalcKAddr(sWaveGrp, vNextValid, "tnp")
	emitLoadK()

	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SWaitLoadCnt(0)

	a.Label("tn_loop")
	for i := uint32(0); i < 8; i++ {
		a.VMovB32(vCurK+i, rdna4.VReg(vPrefK+i))
	}
	a.VAndB32(vCurKSc, rdna4.VReg(vNextValid), vPrefKSc)
	a.SMovB32(sCurWaveGrp, sWaveGrp)

	// Prefetch next tile's K!
	a.SAddCoU32(sNextTile, sTile, sEffStride)
	a.SCmpLtU32(sNextTile, sNWgTiles)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("tn_nopref")
	a.SLshlB32(sNextWaveGrp, sNextTile, rdna4.SImm(3))
	a.SAddCoU32(sNextWaveGrp, sNextWaveGrp, sWaveID)
	emitCalcKAddr(sNextWaveGrp, vNextValid, "tnn")
	emitLoadK()
	a.Label("tn_nopref")

	a.SMovB32(sTI, rdna4.SImm(0))
	a.Label("tn_tok_loop")
	// Load all 4 heads for token sTI from LDS into vQ[0..31], vQSc[0..3]
	a.SMulI32Lit(sTmp0, sTI, 4*144)
	a.VAddNcU32(vT0, sTmp0, vQChunkOff)
	a.VAddNcU32(vT1, sTmp0, vQScOff)
	for h := uint32(0); h < 4; h++ {
		off := ldsQBase + uint16(h*144)
		a.SClause(2)
		a.DSLoadB128(vQ+h*8+0, vT0, off+0)
		a.DSLoadB128(vQ+h*8+4, vT0, off+16)
		a.DSLoadB32(vQSc+h, vT1, off+128)
	}
	a.SWaitDSCnt(0)
	emitScoreHead(vQ+0, vQSc+0, true)
	emitScoreHead(vQ+8, vQSc+1, false)
	emitScoreHead(vQ+16, vQSc+2, false)
	emitScoreHead(vQ+24, vQSc+3, false)
	emitReduceAndStore(sTI, sCurWaveGrp, "tn")

	a.SAddCoU32(sTI, sTI, rdna4.SImm(1))
	a.SCmpLtU32(sTI, sT)
	a.SCBranchSCC1("tn_tok_loop")

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("all_done")
	a.SMovB32(sTile, sNextTile)
	a.SMovB32(sWaveGrp, sNextWaveGrp)
	a.SWaitLoadCnt(0)
	a.SBranch("tn_loop")

	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSADecodeScorerSDotRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_decode_scorer_sdot",
		VGPRCount:   80,
		SGPRCount:   48,
		LDSBytes:    10240,
		KernargSize: 64,
		MaxWGSize:   256,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_decode_scorer_sdot): %v", err))
	}
	return spec
}
