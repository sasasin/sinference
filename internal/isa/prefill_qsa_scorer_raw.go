package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// QSAScorerMode selects which of the 3 S8 WMMA QSA block scorers to build.
const (
	QSAScorerModeCoarse   = 0 // QSACoarseScorerS8 (QSACoarseScorerPushConst, 64 B)
	QSAScorerModeFine     = 1 // QSABlockScorerS8CoopV4 (QSAScorerPushConst, 128 B)
	QSAScorerModeIndirect = 2 // QSABlockScorerS8IndirectV4 (QSAScorerPushConst, 128 B)
)

// BuildQSAScorerS8RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8 WMMA QSA Indexer Block Scorer for all 3 modes (Coarse, Fine, Indirect).
//
// Key optimizations vs IR:
//   - CU mode (WGPModeZero: true) -> 2 WGs/CU (16 waves/CU), zero cross-CU barrier latency.
//   - 16-B-aligned LDS stride 36 u32 (144 B) -> single DSStoreB128 for K & Q loads (4x fewer LDS stores).
//   - 16-B-aligned Stage-1 FP16 epilogue stride 68 u32 (272 B) -> single DSLoadB128 per 8 FP16 scores.
//   - 0-ULP bit-exact parity with IR (RN PackHalf2x16, integer SMax(c,0), exact scale factoring).
//   - Zero-LDS 1-cycle DPPQuadPerm even/odd FP16 lane pairing in Stage-1 epilogue.
//   - Software-pipelined 4-head S8 WMMA loop with SGPR base advancing (zero 64-bit VGPR adds).
//   - 112 VGPRs (<= 128) and compact code fitting cleanly in 32 KB L0 I$.
func BuildQSAScorerS8RawSpec(mode int) rdna4.KernelSpec {
	name := "qsa_coarse_scorer_s8"
	kernargSize := uint32(64)
	if mode == QSAScorerModeFine {
		name = "qsa_block_scorer_s8_coop_v4"
		kernargSize = 128
	} else if mode == QSAScorerModeIndirect {
		name = "qsa_block_scorer_s8_indirect_v4"
		kernargSize = 128
	}

	const (
		// LDS layout (bytes):
		//   smemK    : 128 * 36 * 4 = 18,432 B (reused in epilogue as [64][68] u32 = 17,408 B)
		//   smemQ    :  64 * 36 * 4 =  9,216 B
		//   smemSc   : 192 * 4      =    768 B (0..127 = kSc, 128..191 = qSc)
		//   smemCand : 128 * 4      =    512 B (Indirect only)
		// Total: 28,416 B (Coarse/Fine), 28,928 B (Indirect) <= 32,768 B (2 WGs/CU!)
		ldsK      uint16 = 0
		ldsQ      uint16 = 18432
		ldsSc     uint16 = 27648
		ldsScQ    uint16 = 27648 + 512
		ldsCand   uint16 = 28416
		smStrideB uint32 = 144 // 36 u32
		epStrideB uint32 = 272 // 68 u32 (reusing ldsK)
	)
	ldsBytes := uint32(28416)
	if mode == QSAScorerModeIndirect {
		ldsBytes = 28928
	}

	// SGPR map (aligned for SLoadB128/B256):
	const (
		sWgB               = 2
		sWgT               = 3
		sQLo, sQHi         = 4, 5   // 0x00 (CoarseQ / IdxQ)
		sKLo, sKHi         = 6, 7   // 0x08 (PooledK)
		sScV4Lo, sScV4Hi   = 8, 9   // 0x10 (ScoresAddr)
		sGMLo, sGMHi       = 10, 11 // 0x18 (Coarse: SGMaxAddr; Fine/Ind: GroupMaxAddr)
		sSGLo, sSGHi       = 12, 13 // SGMaxAddr (Fine/Ind)
		sCandLo, sCandHi   = 14, 15 // CandBlocksAddr (Ind)
		sBasePos           = 16
		sT                 = 17
		sNTiles            = 18
		sNBlocks           = 19
		sSinkBlocks        = 20
		sRecentBlocks      = 21
		sSubQ              = 22
		sIsSubQ32          = 23
		sTilesPerWG        = 24
		sCandCount         = 25
		sTileBase          = 26
		sNBlocksEff        = 27
		sM0                = 28 // tileBase (Coarse) or t0 (Fine/Ind)
		sQ0                = 29 // q0 (Coarse) or t0 (Fine/Ind)
		sNQLimit           = 30 // nCoarseQ (Coarse) or T (Fine/Ind)
		sB0                = 31 // b0 (Coarse/Fine) or c0 (Ind)
		sNGroups           = 32
		sNSuperGroups      = 33
		sNGMV4Stride       = 34
		sFClampHi          = 35 // 65504.0f
		sEvenMask          = 36 // 0x55555555
		sPermX4Lo          = 37
		sPermX4Hi          = 38
		sPermX8Lo          = 39
		sPermX8Hi          = 40
		sH                 = 41
		sPass              = 42
		sNPasses           = 43
		sSaveExec          = 44
		sSaveExec2         = 45
		sTmp0              = 46
		sTmp1              = 47
		sTmp2              = 48
		sTmp3              = 49
		sQCurLo, sQCurHi   = 50, 51 // current head Q base ptr (+128/head)
		sQSCurLo, sQSCurHi = 52, 53 // current head qSc base ptr (+4/head)
		sQOkMask           = 54     // per-wave bitmask of valid Q loads
		sQOkScMask         = 55     // per-wave bitmask of valid qSc loads
		sPtrLo, sPtrHi     = 56, 57
		sPtr2Lo, sPtr2Hi   = 58, 59
		sLoadTmp0          = 60 // 60..63 (4-SGPR aligned temp for SLoadB128)
		sLoadTmp1          = 61
		sLoadTmp2          = 62
		sLoadTmp3          = 63
		sScRowStrideB      = 64 // nGroups * 16
		sGMRowStrideB      = 65 // nGMV4Stride * 16
		sSGRowStrideB      = 66 // nSuperGroups * 4
		sGGlobBase         = 67 // wgB * 16
		sGMV4BaseB         = 68 // wgB * 32
		sSGByteOff         = 69 // wgB * 4
		sGMLeaderMask      = 70 // 0x01010101
		sSGLeaderMask      = 71 // 0x00010001
	)

	// VGPR layout (112 VGPRs -> W/SM=13):
	const (
		vAcc      = 0  // 0..31: accSc[tm][tn][e] = ((tm*2+tn)*8 + e)
		vCurC     = 32 // 32..63: curC[tm][tn][e] = ((tm*2+tn)*8 + e)
		vNextQ0   = 64 // 64..67
		vNextQ1   = 68 // 68..71
		vNextQSc  = 72
		vA0       = 73 // 73..74
		vA1       = 75 // 75..76
		vB0       = 77 // 77..78
		vB1       = 79 // 79..80
		vLid      = 81
		vLane     = 82
		vSubMInWG = 83
		vSubNInWG = 84
		vRnLane   = 85
		vRmBase   = 86
		vSmRdQ    = 87
		vSmRdK    = 88
		vQRowOffB = 89
		vQScOffB  = 90
		vSmQWr    = 91
		vKSc0     = 92
		vKSc1     = 93
		vBGlob0   = 94
		vBGlob1   = 95
		vBOk0     = 96
		vBOk1     = 97
		vBPair0B  = 98
		vBPair1B  = 99
		vT0       = 100
		vT1       = 101
		vT2       = 102
		vT3       = 103
		vT4       = 104
		vT5       = 105
		vT6       = 106
		vT7       = 107
		vTmpA     = 108
		vTmpB     = 109
		vTmpC     = 110
		vTmpD     = 111
		// Stage-2 epilogue reuses dead vCurC..vNextQSc (32..72):
		vW0      = 32 // 32..35 (DSLoadB128 / GlobalStoreB128NT)
		vOutW    = 36 // 36..39 (GlobalStoreB128NT)
		vR0      = 40 // 40..43 (Coarse row 0)
		vR1      = 44 // 44..47 (Coarse row 1)
		vR2      = 48 // 48..51 (Coarse row 2)
		vR3      = 52 // 52..55 (Coarse row 3)
		vGMV4    = 56 // 56..59
		vGMVal   = 60
		vSGMax   = 61
		vGMPair  = 62
		vStR     = 63
		vStC16   = 64
		vStCU32B = 65
		vGGlob   = 66
		vTLoc    = 67
		vTGlob   = 68
		vRowOffB = 69
		vRStart  = 70 // recentStart (Coarse)
		vTValB   = 71 // tileValidB (Coarse)
		vZero    = 72
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWgB, rdna4.RegTTmp9)
	a.SMovB32(sWgT, rdna4.RegTTmp7)

	a.SMovB32Lit(sFClampHi, 0x477FE000) // 65504.0f
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sGMLeaderMask, 0x01010101)
	a.SMovB32Lit(sSGLeaderMask, 0x00010001)

	// 1. Load kernargs & early exit
	if mode == QSAScorerModeCoarse {
		a.SLoadB256(sQLo, 0, 0x00)     // CoarseQ(4:5), PooledK(6:7), CoarseScores(8:9), CoarseSGMax(10:11)
		a.SLoadB256(sBasePos, 0, 0x20) // BasePos(16), T(17), NTiles(18), NBlocks(19), Sink(20), Recent(21), SubQ(22), Pad(23)
		a.SWaitKMCnt(0)

		a.SMovB32(sIsSubQ32, rdna4.SImm(0))
		a.SMovB32(sTilesPerWG, rdna4.SImm(16))
		a.SMovB32(sNPasses, rdna4.SImm(1))
		a.SCmpEqU32(sSubQ, rdna4.SImm(32))
		a.SCBranchSCC0("coarse_subq16")
		a.SMovB32(sIsSubQ32, rdna4.SImm(1))
		a.SMovB32(sTilesPerWG, rdna4.SImm(32))
		a.SMovB32(sNPasses, rdna4.SImm(2))
		a.Label("coarse_subq16")

		a.SMulI32(sM0, sWgT, sTilesPerWG) // tileBase
		a.SLshlB32(sQ0, sWgT, rdna4.SImm(6))
		a.SCmpEqU32(sIsSubQ32, rdna4.SImm(0))
		a.SCBranchSCC1("coarse_nq4")
		a.SLshlB32(sNQLimit, sNTiles, rdna4.SImm(1))
		a.SBranch("coarse_nq_done")
		a.Label("coarse_nq4")
		a.SLshlB32(sNQLimit, sNTiles, rdna4.SImm(2))
		a.Label("coarse_nq_done")

		a.SLshlB32(sB0, sWgB, rdna4.SImm(7))
		a.SAddCoU32(sTmp0, sM0, sTilesPerWG)
		a.SMinU32(sTmp0, sTmp0, sNTiles)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(6))
		a.SMinU32(sTmp0, sTmp0, sT)
		a.SAddCoU32(sTmp0, sBasePos, sTmp0)
		a.SLshrB32(sTmp0, sTmp0, rdna4.SImm(2)) // maxValidB

		a.SCmpLtU32(sM0, sNTiles)
		a.SCBranchSCC0("done")
		a.SCmpLtU32(sB0, sTmp0)
		a.SCBranchSCC0("done")
		a.SMovB32(sNBlocksEff, sNBlocks)
	} else {
		a.SLoadB256(sQLo, 0, 0x00)      // IdxQ(4:5), PooledK(6:7), Scores(8:9), GM(10:11)
		a.SLoadB128(sLoadTmp0, 0, 0x30) // BasePos(60), T(61), NBlocks(62), ResCells(63)
		a.SLoadB64(sSGLo, 0, 0x68)      // SuperGroupMaxAddr(12:13)
		a.SWaitKMCnt(0)
		a.SMovB32(sBasePos, sLoadTmp0)
		a.SMovB32(sT, sLoadTmp1)
		a.SMovB32(sNBlocks, sLoadTmp2)
		a.SLoadB128(sLoadTmp0, 0, 0x70) // CandBlocks(60:61), CandCount(62), TileBase(63)
		a.SWaitKMCnt(0)

		a.SMovB32(sCandLo, sLoadTmp0)
		a.SMovB32(sCandHi, sLoadTmp1)
		a.SMovB32(sCandCount, sLoadTmp2)
		a.SMovB32(sTileBase, sLoadTmp3)
		a.SMovB32(sNPasses, rdna4.SImm(4))

		a.SLshlB32(sM0, sWgT, rdna4.SImm(6)) // t0 = wgT * 64
		a.SMovB32(sQ0, sM0)
		a.SMovB32(sNQLimit, sT)
		a.SLshlB32(sB0, sWgB, rdna4.SImm(7)) // b0 / c0 = wgB * 128

		if mode == QSAScorerModeFine {
			// maxValidB = (basePos + (t0 + 63) + 1) >> 2 = (basePos + t0 + 64) >> 2
			a.SAddCoU32(sTmp0, sM0, rdna4.SImm(64))
			a.SAddCoU32(sTmp0, sBasePos, sTmp0)
			a.SLshrB32(sTmp0, sTmp0, rdna4.SImm(2))
			a.SCmpLtU32(sM0, sT)
			a.SCBranchSCC0("done")
			a.SCmpLtU32(sB0, sTmp0)
			a.SCBranchSCC0("done")
			a.SMovB32(sNBlocksEff, sNBlocks)
		} else {
			a.SCmpLtU32(sM0, sT)
			a.SCBranchSCC0("done")
			a.SCmpLtU32(sB0, sCandCount)
			a.SCBranchSCC0("done")
			a.SMovB32(sNBlocksEff, sCandCount)
		}
	}

	// Zero accSc[0..31]
	for r := uint32(0); r < 32; r++ {
		a.VMovB32(vAcc+r, rdna4.SImm(0))
	}

	// 2. Indirect mode: load 128 candidate block IDs into smemCand[0..127]
	if mode == QSAScorerModeIndirect {
		a.SAddCoU32(sTmp0, sTileBase, sWgT) // tileIdx
		a.SMulI32(sTmp1, sTmp0, sCandCount)
		a.SMulHiU32(sTmp2, sTmp0, sCandCount)
		// * 4
		a.SLshrB32(sTmp3, sTmp1, rdna4.SImm(30))
		a.SLshlB32(sTmp2, sTmp2, rdna4.SImm(2))
		a.SOrB32(sTmp2, sTmp2, sTmp3)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
		a.SAddCoU32(sPtrLo, sCandLo, sTmp1)
		a.SAddCoCiU32(sPtrHi, sCandHi, sTmp2)

		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.SMovB32Lit(sTmp0, 128)
		a.VCmpGtU32(sTmp0, vLid) // lid < 128
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("ind_cand_skip")
		a.VAddNcU32(vT0, sB0, vLid) // cGlob
		a.VMovB32Lit(vT1, 0xFFFFFFFF)
		a.VCmpGtU32(sCandCount, vT0) // cGlob < candCount
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.VLshlrevB32(vT2, rdna4.SImm(2), vT0)
		a.GlobalLoadB32(vT1, vT2, sPtrLo, 0)
		a.SWaitLoadCnt(0)
		a.Label("ind_cand_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.VCmpGtU32(sTmp0, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("ind_cand_st_skip")
		a.VLshlrevB32(vT2, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT2, vT1, ldsCand)
		a.Label("ind_cand_st_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	// 3. Load K[0..127] (4 x 32 rows) + kSc[0..127] into LDS (144 B stride, DSStoreB128!)
	// kRow0 = lid >> 3 (0..31), kColB = (lid & 7) << 4 (0..112)
	a.VLshrrevB32(vT0, rdna4.SImm(3), vLid)
	a.VAndB32(vT1, rdna4.SImm(7), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	// smBase = kRow0 * 144 + kColB
	a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT1))

	for rStep := uint32(0); rStep < 128; rStep += 32 {
		if mode == QSAScorerModeIndirect {
			if rStep <= 64 {
				a.VAddNcU32(vT3, rdna4.SImm(rStep), vT0)
			} else {
				a.VAddNcU32Lit(vT3, rStep, vT0)
			}
			a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
			a.DSLoadB32(vT4, vT3, ldsCand)
			a.SWaitDSCnt(0)
		} else {
			if rStep <= 64 {
				a.VAddNcU32(vT4, rdna4.SImm(rStep), vT0)
			} else {
				a.VAddNcU32Lit(vT4, rStep, vT0)
			}
			a.VAddNcU32(vT4, sB0, vT4) // bGlob
		}
		// Zero destination regs so OOB rows become 0
		a.VMovB32(vNextQ0+0, rdna4.SImm(0))
		a.VMovB32(vNextQ0+1, rdna4.SImm(0))
		a.VMovB32(vNextQ0+2, rdna4.SImm(0))
		a.VMovB32(vNextQ0+3, rdna4.SImm(0))

		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpGtU32(sNBlocks, vT4) // bGlob < nBlocks
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("k_ld_skip_%d", rStep))
		a.VMulLoU32Lit(vT5, rdna4.VReg(vT4), 144)
		a.VAddNcU32(vT5, rdna4.VReg(vT5), vT1)
		a.GlobalLoadB128(vNextQ0, vT5, sKLo, 0)
		a.SWaitLoadCnt(0)
		a.Label(fmt.Sprintf("k_ld_skip_%d", rStep))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.DSStoreB128(vT2, vNextQ0, ldsK+uint16(rStep*smStrideB))
	}

	// Load kSc[0..127] (lid < 128)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.SMovB32Lit(sTmp0, 128)
	a.VCmpGtU32(sTmp0, vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("ksc_skip")
	if mode == QSAScorerModeIndirect {
		a.VLshlrevB32(vT3, rdna4.SImm(2), vLid)
		a.DSLoadB32(vT4, vT3, ldsCand)
		a.SWaitDSCnt(0)
	} else {
		a.VAddNcU32(vT4, sB0, vLid)
	}
	a.VMovB32(vT6, rdna4.SImm(0))
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegExecLo)
	a.VCmpGtU32(sNBlocks, vT4) // bGlob < nBlocks
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("ksc_ld_skip")
	a.VMulLoU32Lit(vT5, rdna4.VReg(vT4), 144)
	a.GlobalLoadB32(vT6, vT5, sKLo, 128)
	a.SWaitLoadCnt(0)
	a.Label("ksc_ld_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	a.VLshlrevB32(vT3, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT3, vT6, ldsSc)
	a.Label("ksc_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// 4. Precompute Q addresses, wave masks, and load head h=0 Q + qSc
	// qRow = lid >> 2 (0..63), qColB = (lid & 3) << 4 (0, 16, 32, 48)
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid)
	a.VAndB32(vT1, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	a.VMadU32U24Lit(vSmQWr, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT1))

	a.VAddNcU32(vT2, sQ0, vT0) // qGlob
	a.VCmpGtU32(sNQLimit, vT2)
	a.SMovB32(sQOkMask, rdna4.RegVccLo)
	a.VMulLoU32Lit(vQRowOffB, rdna4.VReg(vT2), 528)
	a.VAddNcU32(vQRowOffB, rdna4.VReg(vQRowOffB), vT1)

	a.SMovB32Lit(sTmp0, 64)
	a.VAddNcU32(vT3, sQ0, vLid)
	a.VCmpGtU32(sTmp0, vLid)
	a.SAndB32(sQOkScMask, rdna4.RegVccLo, rdna4.RegExecLo)
	a.VCmpGtU32(sNQLimit, vT3)
	a.SAndB32(sQOkScMask, sQOkScMask, rdna4.RegVccLo)
	a.VMulLoU32Lit(vQScOffB, rdna4.VReg(vT3), 528)

	// Head 0 base pointers (sQCur = qAddr, sQSCur = qAddr + 512)
	a.SMovB32(sQCurLo, sQLo)
	a.SMovB32(sQCurHi, sQHi)
	a.SAddCoU32Lit(sQSCurLo, sQLo, 512)
	a.SAddCoCiU32(sQSCurHi, sQHi, rdna4.SImm(0))

	emitPrefetchQHead := func(label string, headOffB int32, scOffB int32) {
		for r := uint32(0); r < 8; r++ {
			a.VMovB32(vNextQ0+r, rdna4.SImm(0))
		}
		a.VMovB32(vNextQSc, rdna4.SImm(0))

		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.SAndSaveExecB32(sSaveExec, sQOkMask)
		a.SCBranchExecZ(label + "_q_skip")
		a.SClause(1)
		a.GlobalLoadB128(vNextQ0, vQRowOffB, sQCurLo, headOffB)
		a.GlobalLoadB128(vNextQ1, vQRowOffB, sQCurLo, headOffB+64)
		a.Label(label + "_q_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SAndSaveExecB32(sSaveExec, sQOkScMask)
		a.SCBranchExecZ(label + "_sc_skip")
		a.GlobalLoadB32(vNextQSc, vQScOffB, sQSCurLo, scOffB)
		a.Label(label + "_sc_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	emitStoreQToLDS := func(label string) {
		a.SClause(1)
		a.DSStoreB128(vSmQWr, vNextQ0, ldsQ)
		a.DSStoreB128(vSmQWr, vNextQ1, ldsQ+64)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.SMovB32Lit(sTmp0, 64)
		a.VCmpGtU32(sTmp0, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(label + "_sc_st_skip")
		a.VLshlrevB32(vT3, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT3, vNextQSc, ldsScQ)
		a.Label(label + "_sc_st_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// Prefetch head 0 and wait + store Q/qSc into LDS
	emitPrefetchQHead("h0", 0, 0)
	a.SWaitLoadCnt(0)
	emitStoreQToLDS("h0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Precompute per-lane WMMA offsets
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)  // subID 0..7
	a.VLshrrevB32(vT1, rdna4.SImm(2), vT0)   // subM 0..1
	a.VLshlrevB32(vSubMInWG, rdna4.SImm(5), vT1)
	a.VAndB32(vT2, rdna4.SImm(3), vT0)       // subN 0..3
	a.VLshlrevB32(vSubNInWG, rdna4.SImm(5), vT2)
	a.VAndB32(vRnLane, rdna4.SImm(15), vLane)
	a.VLshrrevB32(vT3, rdna4.SImm(4), vLane) // 0 or 1
	a.VLshlrevB32(vRmBase, rdna4.SImm(3), vT3) // 0 or 8

	// smRdQ = (subMInWG + rnLane) * 144 + rmBase
	a.VAddNcU32(vT4, rdna4.VReg(vSubMInWG), vRnLane)
	a.VMadU32U24Lit(vSmRdQ, rdna4.VReg(vT4), smStrideB, rdna4.VReg(vRmBase))
	// smRdK = (subNInWG + rnLane) * 144 + rmBase
	a.VAddNcU32(vT4, rdna4.VReg(vSubNInWG), vRnLane)
	a.VMadU32U24Lit(vSmRdK, rdna4.VReg(vT4), smStrideB, rdna4.VReg(vRmBase))

	// 5. Software-pipelined 4-head S8 WMMA loop
	a.SMovB32(sH, rdna4.SImm(0))
	a.Label("head_loop")
	// Prefetch next head (h+1 < 4) overlapped with current head's 32 WMMAs!
	a.SCmpLtU32(sH, rdna4.SImm(3))
	a.SCBranchSCC0("no_next_q")
	emitPrefetchQHead("hn", 128, 4)
	a.Label("no_next_q")

	// Zero curC[0..31] via 16x VDualMovB32
	for r := uint32(0); r < 32; r += 2 {
		a.VDualMovB32(vCurC+r, rdna4.SImm(0), vCurC+r+1, rdna4.SImm(0))
	}

	// Software-pipelined ks = 0..7: double-buffer LDS loads (vA0..vB1 <-> vT0..vT7)
	// so every 4x DSLoadB64 overlaps completely with the previous ks's 4x VWmmaS8!
	fragBuf := [2][4]uint32{
		{vA0, vA1, vB0, vB1},
		{vT0, vT2, vT4, vT6},
	}
	issueKS := func(ks uint16) {
		f := fragBuf[ks&1]
		kOff := ks * 16
		a.SClause(3)
		a.DSLoadB64(f[0], vSmRdQ, ldsQ+kOff)
		a.DSLoadB64(f[1], vSmRdQ, ldsQ+uint16(16*smStrideB)+kOff)
		a.DSLoadB64(f[2], vSmRdK, ldsK+kOff)
		a.DSLoadB64(f[3], vSmRdK, ldsK+uint16(16*smStrideB)+kOff)
	}
	issueKS(0)
	for ks := uint16(0); ks < 8; ks++ {
		if ks < 7 {
			issueKS(ks + 1)
			a.SWaitDSCnt(4)
		} else {
			a.SWaitDSCnt(0)
		}
		f := fragBuf[ks&1]
		a.VWmmaS8(vCurC+0, f[0], f[2], vCurC+0)
		a.VWmmaS8(vCurC+8, f[0], f[3], vCurC+8)
		a.VWmmaS8(vCurC+16, f[1], f[2], vCurC+16)
		a.VWmmaS8(vCurC+24, f[1], f[3], vCurC+24)
	}

	// Scale-accumulate ReLU(curC) * qSc into accSc using 4-way temps + VOPD VDualFmacF32 (100% bit-exact!)
	a.VAddNcU32(vT0, rdna4.VReg(vSubMInWG), vRmBase)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0) // byte offset into smemScQ
	for tm := uint32(0); tm < 2; tm++ {
		tmBaseOff := uint16(tm * 16 * 4)
		// Load all 8 qSc values for this tm upfront
		a.SClause(7)
		for e := uint32(0); e < 8; e++ {
			a.DSLoadB32(vA0+e, vT0, ldsScQ+tmBaseOff+uint16(e*4))
		}
		a.SWaitDSCnt(0)
		for e := uint32(0); e < 8; e += 2 {
			qSc0, qSc1 := vA0+e, vA0+e+1
			idx00 := (tm*2+0)*8 + e
			idx01 := (tm*2+1)*8 + e
			a.VMaxI32(vTmpA, rdna4.SImm(0), vCurC+idx00)
			a.VMaxI32(vTmpB, rdna4.SImm(0), vCurC+idx00+1)
			a.VMaxI32(vTmpC, rdna4.SImm(0), vCurC+idx01)
			a.VMaxI32(vTmpD, rdna4.SImm(0), vCurC+idx01+1)
			a.VCvtF32I32(vTmpA, rdna4.VReg(vTmpA))
			a.VCvtF32I32(vTmpB, rdna4.VReg(vTmpB))
			a.VCvtF32I32(vTmpC, rdna4.VReg(vTmpC))
			a.VCvtF32I32(vTmpD, rdna4.VReg(vTmpD))
			a.VDualFmacF32(vAcc+idx00, rdna4.VReg(qSc0), vTmpA, vAcc+idx00+1, rdna4.VReg(qSc1), vTmpB)
			a.VDualFmacF32(vAcc+idx01, rdna4.VReg(qSc0), vTmpC, vAcc+idx01+1, rdna4.VReg(qSc1), vTmpD)
		}
	}

	// Commit prefetched head h+1 into LDS
	a.SCmpLtU32(sH, rdna4.SImm(3))
	a.SCBranchSCC0("head_done")
	a.SWaitLoadCnt(0)
	a.SBarrier()
	emitStoreQToLDS("h_commit")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32Lit(sQCurLo, sQCurLo, 128)
	a.SAddCoCiU32(sQCurHi, sQCurHi, rdna4.SImm(0))
	a.SAddCoU32(sQSCurLo, sQSCurLo, rdna4.SImm(4))
	a.SAddCoCiU32(sQSCurHi, sQSCurHi, rdna4.SImm(0))
	a.SAddCoU32(sH, sH, rdna4.SImm(1))
	a.SBranch("head_loop")

	a.Label("head_done")
	// 6. Stage 1 Epilogue: pack 64 rows x 128 FP16 cols into smemK[64 x 68 u32] (epStrideB = 272)
	a.SBarrier()

	// Load kSc for tn=0,1 and compute bGlob/bOk/bPairB
	for tn := uint32(0); tn < 2; tn++ {
		bLoc := uint32(vT0)
		a.VAddNcU32(bLoc, rdna4.VReg(vSubNInWG), vRnLane)
		if tn == 1 {
			a.VAddNcU32(bLoc, rdna4.SImm(16), bLoc)
		}
		a.VLshlrevB32(vT1, rdna4.SImm(2), bLoc)
		if tn == 0 {
			a.DSLoadB32(vKSc0, vT1, ldsSc)
			a.VLshrrevB32(vBPair0B, rdna4.SImm(1), bLoc)
			a.VLshlrevB32(vBPair0B, rdna4.SImm(2), vBPair0B)
			if mode == QSAScorerModeIndirect {
				a.DSLoadB32(vBGlob0, vT1, ldsCand)
			} else {
				a.VAddNcU32(vBGlob0, sB0, bLoc)
			}
		} else {
			a.DSLoadB32(vKSc1, vT1, ldsSc)
			a.VLshrrevB32(vBPair1B, rdna4.SImm(1), bLoc)
			a.VLshlrevB32(vBPair1B, rdna4.SImm(2), vBPair1B)
			if mode == QSAScorerModeIndirect {
				a.DSLoadB32(vBGlob1, vT1, ldsCand)
			} else {
				a.VAddNcU32(vBGlob1, sB0, bLoc)
			}
		}
	}
	a.SWaitDSCnt(0)

	// Precompute bOk0/bOk1 = (bGlob < nBlocks) as 0/1 mask
	a.VMovB32(vTmpA, rdna4.SImm(1))
	a.VCmpGtU32(sNBlocks, vBGlob0)
	a.VCndMaskB32(vBOk0, rdna4.SImm(0), vTmpA)
	a.VCmpGtU32(sNBlocks, vBGlob1)
	a.VCndMaskB32(vBOk1, rdna4.SImm(0), vTmpA)

	for tm := uint32(0); tm < 2; tm++ {
		for e := uint32(0); e < 8; e++ {
			// tLoc = subMInWG + tm*16 + rmBase + e
			a.VAddNcU32(vT0, rdna4.VReg(vSubMInWG), vRmBase)
			a.VAddNcU32(vT0, rdna4.SImm(tm*16+e), vT0)
			// tRowK = tLoc * epStrideB (272)
			a.VMulLoU32Lit(vT1, rdna4.VReg(vT0), epStrideB)

			if mode != QSAScorerModeCoarse {
				// nValidB = (basePos + t0 + tLoc + 1) >> 2
				a.VAddNcU32(vT2, sM0, vT0)
				a.VAddNcU32(vT2, sBasePos, vT2)
				a.VAddNcU32(vT2, rdna4.SImm(1), vT2)
				a.VLshrrevB32(vT2, rdna4.SImm(2), vT2)
			}

			for tn := uint32(0); tn < 2; tn++ {
				idx := (tm*2+tn)*8 + e
				kScReg := uint32(vKSc0)
				bGlobReg := uint32(vBGlob0)
				bOkReg := uint32(vBOk0)
				bPairReg := uint32(vBPair0B)
				if tn == 1 {
					kScReg = vKSc1
					bGlobReg = vBGlob1
					bOkReg = vBOk1
					bPairReg = vBPair1B
				}
				a.VMulF32(vTmpA, rdna4.VReg(vAcc+idx), kScReg)
				a.VMed3NumF32(vTmpA, rdna4.VReg(vTmpA), rdna4.SImm(0), sFClampHi)
				if mode != QSAScorerModeCoarse {
					// causalOk = (bOk != 0) && (bGlob < nValidB)
					a.VCmpLtU32(rdna4.VReg(bGlobReg), vT2) // vcc = bGlob < nValidB
					a.VCndMaskB32(vTmpC, rdna4.SImm(0), bOkReg) // 1 iff both true
					a.VCmpNeU32(rdna4.SImm(0), vTmpC)
					a.VCndMaskB32(vTmpA, rdna4.SImm(0), vTmpA)
				}
				// Swap adjacent even/odd lane via 1-cycle DPPQuadPerm and pack RN FP16 pair!
				a.VMovB32DPP(vTmpB, vTmpA, rdna4.DPPQuadPerm(1, 0, 3, 2))
				a.VCvtF16F32E64(vTmpC, rdna4.VReg(vTmpA))
				a.VCvtF16F32E64(vTmpD, rdna4.VReg(vTmpB))
				a.VPackB32F16(vTmpC, rdna4.VReg(vTmpC), rdna4.VReg(vTmpD))

				a.SMovB32(sSaveExec, rdna4.RegExecLo)
				a.SAndSaveExecB32(sSaveExec, sEvenMask)
				a.VAddNcU32(vT3, rdna4.VReg(vT1), bPairReg)
				a.DSStoreB32(vT3, vTmpC, ldsK)
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 7. Stage 2 Epilogue: burst-read [64][68 u32] via DSLoadB128 and write streaming NT outputs
	a.SAddCoU32(sNGroups, sNBlocksEff, rdna4.SImm(7))
	a.SLshrB32(sNGroups, sNGroups, rdna4.SImm(3))
	a.SAddCoU32Lit(sNSuperGroups, sNBlocksEff, 127)
	a.SLshrB32(sNSuperGroups, sNSuperGroups, rdna4.SImm(7))
	a.SLshlB32(sNGMV4Stride, sNSuperGroups, rdna4.SImm(1))
	a.SLshlB32(sScRowStrideB, sNGroups, rdna4.SImm(4))
	a.SLshlB32(sGMRowStrideB, sNGMV4Stride, rdna4.SImm(4))
	a.SLshlB32(sSGRowStrideB, sNSuperGroups, rdna4.SImm(2))
	a.SLshlB32(sGGlobBase, sWgB, rdna4.SImm(4))
	a.SLshlB32(sGMV4BaseB, sWgB, rdna4.SImm(5))
	a.SLshlB32(sSGByteOff, sWgB, rdna4.SImm(2))

	a.VMovB32(vZero, rdna4.SImm(0))
	a.VLshrrevB32(vStR, rdna4.SImm(4), vLid)      // 0..15
	a.VAndB32(vStC16, rdna4.SImm(15), vLid)       // 0..15
	a.VLshlrevB32(vStCU32B, rdna4.SImm(4), vStC16) // byte offset within row (0..240)
	a.VAddNcU32(vGGlob, sGGlobBase, vStC16)

	emitHalfWaveMax := func(vVal, vTmp uint32) {
		a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vTmp, vVal, sPermX4Lo, sPermX4Hi)
		a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
		a.VPermLane16B32(vTmp, vVal, sPermX8Lo, sPermX8Hi)
		a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	}

	a.SMovB32(sPass, rdna4.SImm(0))
	a.Label("ep2_loop")

	if mode == QSAScorerModeCoarse {
		// tileLoc = (pass << 4) + stR, tileGlob = tileBase + tileLoc
		a.SLshlB32(sTmp0, sPass, rdna4.SImm(4))
		a.VAddNcU32(vTLoc, sTmp0, vStR)
		a.VAddNcU32(vTGlob, sM0, vTLoc)

		// tileTokEnd = min((tileGlob+1)*64, T), tileValidB = min((basePos+tileTokEnd)>>2, nBlocks)
		a.VAddNcU32(vT0, rdna4.SImm(1), vTGlob)
		a.VLshlrevB32(vT0, rdna4.SImm(6), vT0)
		a.VMinU32(vT0, sT, vT0)
		a.VAddNcU32(vT0, sBasePos, vT0)
		a.VLshrrevB32(vT0, rdna4.SImm(2), vT0)
		a.VMinU32(vTValB, sNBlocks, vT0)
		// recentStart = (tileValidB > recentBlocks) ? (tileValidB - recentBlocks) : 0
		a.VSubRevNcU32(vRStart, sRecentBlocks, vTValB)
		a.VCmpLtU32(sRecentBlocks, vTValB)
		a.VCndMaskB32(vRStart, rdna4.SImm(0), vRStart)

		// Load 4 coarse-query rows (for SubQ=32: row2=row0, row3=row1)
		a.SCmpEqU32(sIsSubQ32, rdna4.SImm(0))
		a.SCBranchSCC1("c_m0_4")
		a.VLshlrevB32(vT0, rdna4.SImm(1), vTLoc)
		a.VMadU32U24Lit(vRowOffB, rdna4.VReg(vT0), epStrideB, rdna4.VReg(vStCU32B))
		a.SClause(1)
		a.DSLoadB128(vR0, vRowOffB, ldsK)
		a.DSLoadB128(vR1, vRowOffB, ldsK+uint16(epStrideB))
		a.SWaitDSCnt(0)
		for wi := uint32(0); wi < 4; wi++ {
			a.VMovB32(vR2+wi, rdna4.VReg(vR0+wi))
			a.VMovB32(vR3+wi, rdna4.VReg(vR1+wi))
		}
		a.SBranch("c_rows_ready")

		a.Label("c_m0_4")
		a.VLshlrevB32(vT0, rdna4.SImm(2), vTLoc)
		a.VMadU32U24Lit(vRowOffB, rdna4.VReg(vT0), epStrideB, rdna4.VReg(vStCU32B))
		a.SClause(3)
		a.DSLoadB128(vR0, vRowOffB, ldsK)
		a.DSLoadB128(vR1, vRowOffB, ldsK+uint16(epStrideB))
		a.DSLoadB128(vR2, vRowOffB, ldsK+uint16(2*epStrideB))
		a.DSLoadB128(vR3, vRowOffB, ldsK+uint16(3*epStrideB))
		a.SWaitDSCnt(0)

		a.Label("c_rows_ready")
		// bGrpStart = gGlob << 3
		a.VLshlrevB32(vT6, rdna4.SImm(3), vGGlob)
		a.VMovB32(vGMVal, rdna4.SImm(0))
		for wi := uint32(0); wi < 4; wi++ {
			// Max across 4 rows for low & high FP16
			a.VCvtF32F16E64(vT0, rdna4.VReg(vR0+wi), false)
			a.VCvtF32F16E64(vT1, rdna4.VReg(vR1+wi), false)
			a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
			a.VCvtF32F16E64(vT1, rdna4.VReg(vR2+wi), false)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vR3+wi), false)
			a.VMaxNumF32(vT1, rdna4.VReg(vT1), vT2)
			a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1) // mxLo

			a.VCvtF32F16E64(vT1, rdna4.VReg(vR0+wi), true)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vR1+wi), true)
			a.VMaxNumF32(vT1, rdna4.VReg(vT1), vT2)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vR2+wi), true)
			a.VCvtF32F16E64(vT3, rdna4.VReg(vR3+wi), true)
			a.VMaxNumF32(vT2, rdna4.VReg(vT2), vT3)
			a.VMaxNumF32(vT1, rdna4.VReg(vT1), vT2) // mxHi

			// Pin sink/recent & causal mask for blkLo, blkHi
			for bp := uint32(0); bp < 2; bp++ {
				mxReg := uint32(vT0)
				if bp == 1 {
					mxReg = vT1
				}
				a.VAddNcU32(vT4, rdna4.SImm(wi*2+bp), vT6) // blk
				// isPin = (blk < sinkBlocks) || (blk >= recentStart)
				a.VCmpGtU32(sSinkBlocks, vT4) // blk < sink
				a.SOrB32(sTmp0, rdna4.RegVccLo, rdna4.SImm(0))
				a.VCmpGeU32(rdna4.VReg(vT4), vRStart) // blk >= recentStart
				a.SOrB32(sTmp0, sTmp0, rdna4.RegVccLo)
				a.VCndMaskB32E64(mxReg, rdna4.VReg(mxReg), sFClampHi, sTmp0)
				// inR = (blk < tileValidB)
				a.VCmpLtU32(rdna4.VReg(vT4), vTValB)
				a.VCndMaskB32(mxReg, rdna4.SImm(0), mxReg)
			}
			a.VCvtF16F32E64(vT2, rdna4.VReg(vT0))
			a.VCvtF16F32E64(vT3, rdna4.VReg(vT1))
			a.VPackB32F16(vOutW+wi, rdna4.VReg(vT2), rdna4.VReg(vT3))
			a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
			a.VMaxNumF32(vGMVal, rdna4.VReg(vGMVal), vT0)
		}

		// sgMax = max across 16 lanes in half-wave
		a.VMovB32(vSGMax, rdna4.VReg(vGMVal))
		emitHalfWaveMax(vSGMax, vT0)

		// Store Scores & SGMax if tileGlob < nTiles
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpGtU32(sNTiles, vTGlob)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("c_ep_skip")

		a.VCmpGtU32(sNGroups, vGGlob) // gGlob < nGroups
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("c_sc_skip")
		a.VMulLoU32(vT0, rdna4.VReg(vTGlob), sScRowStrideB)
		a.VLshlAddU32(vT0, rdna4.VReg(vGGlob), rdna4.SImm(4), rdna4.VReg(vT0))
		a.GlobalStoreB128NT(vT0, vOutW, sScV4Lo, 0)
		a.Label("c_sc_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)

		a.SAndSaveExecB32(sSaveExec2, sSGLeaderMask) // stC16 == 0 (lanes 0, 16)
		a.SCBranchExecZ("c_sg_skip")
		a.VMulLoU32(vT0, rdna4.VReg(vTGlob), sSGRowStrideB)
		a.VAddNcU32(vT0, sSGByteOff, vT0)
		a.GlobalStoreB32NT(vT0, vSGMax, sGMLo, 0)
		a.Label("c_sg_skip")
		a.Label("c_ep_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	} else {
		// Fine & Indirect modes: 4 passes, tLoc = pass*16 + stR
		a.SLshlB32(sTmp0, sPass, rdna4.SImm(4))
		a.VAddNcU32(vTLoc, sTmp0, vStR)
		a.VAddNcU32(vTGlob, sM0, vTLoc)
		a.VMadU32U24Lit(vRowOffB, rdna4.VReg(vTLoc), epStrideB, rdna4.VReg(vStCU32B))
		a.DSLoadB128(vW0, vRowOffB, ldsK)
		a.SWaitDSCnt(0)

		// gmVal = max of 8 FP16 scores in vW0..vW3
		a.VMovB32(vGMVal, rdna4.SImm(0))
		for wi := uint32(0); wi < 4; wi++ {
			a.VCvtF32F16E64(vT0, rdna4.VReg(vW0+wi), false)
			a.VCvtF32F16E64(vT1, rdna4.VReg(vW0+wi), true)
			a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
			a.VMaxNumF32(vGMVal, rdna4.VReg(vGMVal), vT0)
		}

		// sgMax = max over 16 lanes in half-wave
		a.VMovB32(vSGMax, rdna4.VReg(vGMVal))
		emitHalfWaveMax(vSGMax, vT0)

		// Pack 8 group maxima across lanes 0..7 / 8..15 into vGMV4[0..3]
		a.VMovB32DPP(vT0, vGMVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VCvtF16F32E64(vT1, rdna4.VReg(vGMVal))
		a.VCvtF16F32E64(vT2, rdna4.VReg(vT0))
		a.VPackB32F16(vGMV4+0, rdna4.VReg(vT1), rdna4.VReg(vT2))
		a.VMovB32DPP(vGMV4+1, vGMV4+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vGMV4+2, vGMV4+0, sPermX4Lo, sPermX4Hi)
		a.VPermLane16B32(vGMV4+3, vGMV4+1, sPermX4Lo, sPermX4Hi)

		// Store outputs if tGlob < T
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpGtU32(sT, vTGlob)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("f_ep_skip")

		// Scores: gGlob < nGroups && gmVal > 0.0f
		a.VCmpGtU32(sNGroups, vGGlob)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.VCmpLtF32(rdna4.SImm(0), vGMVal)
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ("f_sc_skip")
		a.VMulLoU32(vT0, rdna4.VReg(vTGlob), sScRowStrideB)
		a.VLshlAddU32(vT0, rdna4.VReg(vGGlob), rdna4.SImm(4), rdna4.VReg(vT0))
		a.GlobalStoreB128NT(vT0, vW0, sScV4Lo, 0)
		a.Label("f_sc_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)

		// GroupMax: stC16 & 7 == 0 (lanes 0, 8, 16, 24)
		a.SAndSaveExecB32(sSaveExec2, sGMLeaderMask)
		a.SCBranchExecZ("f_gm_skip")
		a.VMulLoU32(vT0, rdna4.VReg(vTGlob), sGMRowStrideB)
		a.VLshrrevB32(vT1, rdna4.SImm(3), vStC16) // 0 or 1
		a.VLshlAddU32(vT1, rdna4.VReg(vT1), rdna4.SImm(4), sGMV4BaseB)
		a.VAddNcU32(vT0, rdna4.VReg(vT0), vT1)
		a.GlobalStoreB128NT(vT0, vGMV4, sGMLo, 0)
		a.Label("f_gm_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)

		// SuperGroupMax: stC16 == 0 (lanes 0, 16)
		a.SAndSaveExecB32(sSaveExec2, sSGLeaderMask)
		a.SCBranchExecZ("f_sg_skip")
		a.VMulLoU32(vT0, rdna4.VReg(vTGlob), sSGRowStrideB)
		a.VAddNcU32(vT0, sSGByteOff, vT0)
		a.GlobalStoreB32NT(vT0, vSGMax, sSGLo, 0)
		a.Label("f_sg_skip")
		a.Label("f_ep_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	a.SAddCoU32(sPass, sPass, rdna4.SImm(1))
	a.SCmpLtU32(sPass, sNPasses)
	a.SCBranchSCC1("ep2_loop")

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSAScorerS8RawSpec(%d): %v", mode, err))
	}
	var kFields []rdna4.KernargField
	if mode == 0 {
		kFields = []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		}
	} else {
		kFields = []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
			{Offset: 0x68, Size: 8, Kind: 1},
		}
		if mode == 2 {
			kFields = append(kFields,
				rdna4.KernargField{Offset: 0x70, Size: 8, Kind: 1},
				rdna4.KernargField{Offset: 0x78, Size: 4, Kind: 2},
				rdna4.KernargField{Offset: 0x7C, Size: 4, Kind: 2},
			)
		}
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		Code:          code,
		VGPRCount:     112,
		SGPRCount:     80,
		LDSBytes:      ldsBytes,
		MaxWGSize:     256,
		EnableWGIdY:   true,
		KernargSize:   kernargSize,
		WGPModeZero:   true,
		KernargFields: kFields,
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
