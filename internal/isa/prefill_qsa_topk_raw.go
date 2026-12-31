package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildQSATopKSelectV3RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSATopKSelectV3 (exact 0-ULP Top-K blocks with SuperGroup pruning,
// coalesced FP16 GroupMax reads, fused Pass 2A+2B, and Coarse-to-Fine remapping).
// Grid = (T, 1, 1), localX = 256. Uses QSAScorerPushConst (128 bytes).
//
// Key optimizations vs IR:
//   - Vectorized 128-bit LDS zeroing & 2x DSLoadB128 histogram threshold scan
//   - Zero-LDS DPP + VPermLane16 Wave32 max reduction and U32 prefix sums
//   - Fully unrolled 4-word (8 FP16 scores) processing in Pass 1 / Fast-Eq / Fallback
//   - Barrier-reduced bitonic sort (45 barriers -> 7 for 512 elements)
//   - Scalarized 64-bit row base pointers and L2-coherent liveBasePos load
func BuildQSATopKSelectV3RawSpec() rdna4.KernelSpec {
	const (
		// Hardware IDs
		sTIdx  = 2 // wgIdX (t)
		sSubID = 3 // uniform per Wave32 (0..7)

		// Kernarg QSAScorerPushConst (128 B = 32 SGPRs, s4..s35)
		// 0x00: qAddr (s4:5), 0x08: kAddr (s6:7)
		sScLo, sScHi     = 8, 9   // 0x10: scV4Buf
		sGmLo, sGmHi     = 10, 11 // 0x18: gmU32Buf
		sSelLo, sSelHi   = 12, 13 // 0x20: selAddr
		sWidLo, sWidHi   = 14, 15 // 0x28: widthsBuf
		sPCBasePos       = 16     // 0x30
		sT               = 17     // 0x34
		sPCNBlocks       = 18     // 0x38
		sResCells        = 19     // 0x3C
		sSelStride       = 20     // 0x40
		sTopKB           = 21     // 0x44
		sUsedLo, sUsedHi = 22, 23 // 0x48: usedBitsAddr
		sChosLo, sChosHi = 24, 25 // 0x50: chosenBlocksAddr
		sFlagsPC         = 26     // 0x58
		// 0x5C pad (s27)
		sLiveLo, sLiveHi = 28, 29 // 0x60: liveBasePosAddr
		sSgLo, sSgHi     = 30, 31 // 0x68: sgAddr
		sCandLo, sCandHi = 32, 33 // 0x70: candBlocksAddr
		sCandCount       = 34     // 0x78
		sTileBase        = 35     // 0x7C

		// Computed scalars (all 64-bit sbase pairs strictly EVEN!)
		sBasePos               = 36
		sNBlocks               = 37
		sNKV                   = 38
		sNValidKV              = 39
		sNValid                = 40
		sNBlocksEff            = 41
		sNGroups               = 42
		sNSuperGroups          = 43
		sNValidGroups          = 44
		sNValidSG              = 45
		sNFullGroups           = 46
		sNFullSG               = 47
		sSelRowLo, sSelRowHi   = 48, 49
		sScRowLo, sScRowHi     = 50, 51
		sGmRowLo, sGmRowHi     = 52, 53
		sSgRowLo, sSgRowHi     = 54, 55
		sChosRowLo, sChosRowHi = 56, 57
		sCandRowLo, sCandRowHi = 58, 59
		sIsRefCount            = 60
		sHasUsedBits           = 61
		sHasChosen             = 62
		sHasCand               = 63
		sBktScale              = 64
		sSgFloorBkt            = 65
		sGmFloorBkt            = 66
		sNSurv                 = 67
		sOvFlag                = 68
		sThreshBkt             = 69
		sStrictCnt             = 70
		sEqLimit               = 71
		sCntEq                 = 72
		sCurEq                 = 73
		sStage                 = 74
		sSi                    = 75
		sSub                   = 76
		sMaxStageEnd           = 77
		sLoopI                 = 78
		sSaveExec              = 79
		sSaveExec2             = 80
		sSaveExec3             = 81
		sTmp0                  = 82
		sTmp1                  = 83
		sTmp2                  = 84
		sTmp3                  = 85
		sPermX4Lo              = 86
		sPermX4Hi              = 87
		sPermX8Lo              = 88
		sPermX8Hi              = 89
		sHi16Mask              = 90
		sF2047                 = 91
		sFTiny                 = 92
		sWaveTot               = 93
		sLo16Sum               = 94
		sArrOff                = 95
		sKSize                 = 96
		sSubM1                 = 97
		sJDist                 = 98
		sMaxU32                = 99
		sSaveExec4             = 100
		sSaveExec5             = 101
		sRem                   = 102
		sHasMin                = 103
		// s4..s7 (unused qAddr/kAddr) are free after SLoadB256(4, 0, 0x00)
		sNeedBar = 4
		sTmp4    = 5
		sTmp5    = 6
	)

	const (
		// Persistent thread constants
		vLid       = 0
		vSubID     = 1 // lid >> 5
		vLane      = 2 // lid & 31
		vSgInChunk = 3 // lid >> 4 (0..15)
		vInSG      = 4 // lid & 15 (0..15)
		vInSGWord  = 5 // inSG >> 1 (0..7)
		vInSGOdd   = 6 // inSG & 1
		vSmWOff    = 7 // subID << 2

		// 128-bit load/store buffers (4-aligned); also used for zero/max LDS fills
		vW0 = 8 // 8..11
		vW1 = 9
		vW2 = 10
		vW3 = 11
		vZ0 = 8 // materialized to 0 right before emitZeroHist
		vO0 = 8 // materialized to 0xFFFFFFFF right before fast-eq init

		// 8 histogram buckets (emitFindThresh) / FP64 UMod scratch (emitMapCell, disjoint!)
		vH0  = 12 // 12..19
		vH1  = 13
		vH2  = 14
		vH3  = 15
		vH4  = 16
		vH5  = 17
		vH6  = 18
		vH7  = 19
		vD0  = 12 // 12..23 (12 VGPRs, 2-aligned pairs!)
		vD2  = 14
		vD4  = 16
		vD6  = 18
		vD8  = 20
		vD10 = 22

		// Pass 0b/1/2 coords (disjoint from emitBitonicSort and emitMapCell!)
		vSG     = 20
		vG      = 21
		vBStart = 22
		vGMVal  = 23
		vLo     = 20
		vHi     = 21
		vVLo    = 22
		vVHi    = 23

		// Disjoint wave-local working regs (packed into v24..v47)
		vGMBkt   = 24
		vEqCnt   = 25
		vMaxP    = 25
		vEqMask  = 26
		vIdx     = 26
		vEqRank  = 27
		vCur     = 27
		vVal     = 28
		vBkt     = 29
		vPG      = 30
		vSIdx    = 30
		vZero    = 31
		vOne     = 32
		vCSum    = 33
		vInc     = 34
		vExcl    = 35
		vT0      = 36 // 36..43 (8 consecutive for SClause(7) DSLoadB32!)
		vT1      = 37
		vT2      = 38
		vT3      = 39
		vT4      = 40
		vT5      = 41
		vT6      = 42
		vT7      = 43
		vTmpA    = 40 // emitMapCell scratch (disjoint from vT0..vT3 and vW0..vW3)
		vTmpB    = 41
		vTmpC    = 42
		vTmpD    = 43
		vB       = 44
		vSlot    = 45
		vWordOff = 45 // emitMarkPageUsed (vSlot is dead)
		vBitMask = 46
		vOld     = 46 // emitMarkPageUsed (disjoint from vBitMask)
		vSct     = 47 // emitScoreToBkt scratch (keeps vT0..vT7 intact!)
	)
	_ = vD8
	const (
		ldsHist   = 0     // 2048 * 4 = 8192 B
		ldsChosen = 8192  // 512 * 4 = 2048 B
		ldsSurv   = 10240 // 1024 * 4 = 4096 B
		ldsCtrl   = 14336 // 20 * 4 = 80 B
		ldsMaxRed = 14416 // 8 * 4 = 32 B
	)

	a := rdna4.NewAsm()
	lblCounter := 0
	uniq := func(prefix string) string {
		lblCounter++
		return fmt.Sprintf("%s_%d", prefix, lblCounter)
	}

	// Helper: 64-bit row base = baseLo:Hi + uint64(rowIdx * rowStride) << elemShift
	// Clobbers sTmp0, sTmp1, sTmp2, sTmp3.
	emitRowBase64 := func(sDstLo, sBaseLo, sRowIdx, sRowStride uint32, elemShift uint32) {
		a.SMulI32(sTmp0, sRowIdx, sRowStride)
		a.SMulHiU32(sTmp1, sRowIdx, sRowStride)
		if elemShift > 0 {
			a.SLshrB32(sTmp2, sTmp0, rdna4.SImm(32-elemShift))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(elemShift))
			a.SOrB32(sTmp1, sTmp1, sTmp2)
			a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(elemShift))
		}
		a.SAddCoU32(sDstLo, sBaseLo, sTmp0)
		a.SAddCoCiU32(sDstLo+1, sBaseLo+1, sTmp1)
	}

	// Helper: vDst = mapCell(vP) = (sResCells == 0) ? vP : (vP % sResCells)
	// Exact FP64-reciprocal UMod matching internal/rdna4/ir/compile.go:emitUDivMod.
	emitMapCell := func(vDst, vP uint32) {
		lblSkip := uniq("mc_skip")
		a.VMovB32(vDst, rdna4.VReg(vP))
		a.SCmpEqU32(sResCells, rdna4.SImm(0))
		a.SCBranchSCC1(lblSkip)

		a.VMovB32(vD10, rdna4.SImm(0))
		a.VMovB32Lit(vD10+1, 0x3FF00000)
		a.VCvtF64U32(vD0, rdna4.VReg(vP))
		a.VCvtF64U32(vD2, sResCells)
		a.VRcpF64(vD4, rdna4.VReg(vD2))
		a.VFmaF64Mod(vD6, rdna4.VReg(vD2), rdna4.VReg(vD4), rdna4.VReg(vD10), rdna4.NegSrc0)
		a.VFmaF64(vD4, rdna4.VReg(vD6), rdna4.VReg(vD4), rdna4.VReg(vD4))
		a.VMulF64(vD6, rdna4.VReg(vD0), vD4)
		a.VCvtU32F64(vTmpA, rdna4.VReg(vD6)) // q

		a.VMulLoU32(vD0, rdna4.VReg(vTmpA), sResCells)   // pLo
		a.VMulHiU32(vD0+1, rdna4.VReg(vTmpA), sResCells) // pHi

		a.VCmpE64(0x4D, sTmp0, rdna4.VReg(vD0+1), rdna4.SImm(0)) // pHi != 0
		a.VCmpE64(0x4C, sTmp1, rdna4.VReg(vD0), rdna4.VReg(vP))  // pLo > p
		a.SOrB32(sTmp0, sTmp0, sTmp1)
		a.VSubRevNcU32(vTmpB, sResCells, vD0) // pLo - resCells
		a.VCndMaskB32E64(vD0, rdna4.VReg(vD0), rdna4.VReg(vTmpB), sTmp0)

		a.VSubNcU32(vTmpC, rdna4.VReg(vP), vD0)              // rem = p - pLo
		a.VCmpE64(0x4E, sTmp0, rdna4.VReg(vTmpC), sResCells) // rem >= resCells
		a.VSubRevNcU32(vTmpD, sResCells, vTmpC)              // rem - resCells
		a.VCndMaskB32E64(vDst, rdna4.VReg(vTmpC), rdna4.VReg(vTmpD), sTmp0)
		a.Label(lblSkip)
	}

	// Helper: vBkt = uint32(clamp(max(vF32, 0.0) * sBktScale, 0.0, 2047.0))
	emitScoreToBkt := func(vDstBkt, vSrcF32 uint32) {
		a.VMaxNumF32(vSct, rdna4.SImm(0), vSrcF32)
		a.VMulF32(vSct, sBktScale, vSct)
		a.VMed3NumF32(vSct, rdna4.VReg(vSct), rdna4.SImm(0), sF2047)
		a.VCvtU32F32(vDstBkt, rdna4.VReg(vSct))
	}

	// Helper: markPageUsed(vPage) preserving current EXEC (uses vWordOff, vBitMask, vT0, vOld, sSaveExec3).
	emitMarkPageUsed := func(vPage, sExecSave uint32) {
		lblRC := uniq("mpu_rc")
		lblBits := uniq("mpu_bits")
		lblDone := uniq("mpu_done")

		a.SCmpEqU32(sIsRefCount, rdna4.SImm(0))
		a.SCBranchSCC1(lblBits)

		// isRefCount path
		a.Label(lblRC)
		a.VLshlrevB32(vWordOff, rdna4.SImm(2), vPage)
		a.GlobalLoadB32(vT0, vWordOff, sChosLo, 0)
		a.SWaitLoadCnt(0)
		a.SMovB32(sExecSave, rdna4.RegExecLo)
		a.VCmpGtU32(rdna4.SImm(8), vT0) // count < 8
		a.SAndSaveExecB32(sExecSave, rdna4.RegVccLo)
		a.SCBranchExecZ(lblDone)
		a.GlobalAtomicAddU32(vOld, vWordOff, vOne, sChosLo, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: rdna4.ScopeDEV})
		a.SWaitLoadCnt(0)
		a.SCmpEqU32(sHasUsedBits, rdna4.SImm(0))
		a.SCBranchSCC1(lblDone)
		a.VCmpEqU32(rdna4.SImm(0), vOld)
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(lblDone)
		a.VLshrrevB32(vWordOff, rdna4.SImm(5), vPage)
		a.VLshlrevB32(vWordOff, rdna4.SImm(2), vWordOff)
		a.VAndB32(vBitMask, rdna4.SImm(31), vPage)
		a.VLshlrevB32(vBitMask, rdna4.VReg(vBitMask), vOne)
		a.GlobalAtomicOrB32(0, vWordOff, vBitMask, sUsedLo, rdna4.AtomicOpts{Off: 0, Ret: false, Scope: rdna4.ScopeDEV})
		a.SBranch(lblDone)

		// Non-refcount usedBits path
		a.Label(lblBits)
		a.SMovB32(sExecSave, rdna4.RegExecLo)
		a.SCmpEqU32(sHasUsedBits, rdna4.SImm(0))
		a.SCBranchSCC1(lblDone)
		a.VLshrrevB32(vWordOff, rdna4.SImm(5), vPage)
		a.VLshlrevB32(vWordOff, rdna4.SImm(2), vWordOff)
		a.VAndB32(vBitMask, rdna4.SImm(31), vPage)
		a.VLshlrevB32(vBitMask, rdna4.VReg(vBitMask), vOne)
		a.GlobalLoadB32(vT0, vWordOff, sUsedLo, 0)
		a.SWaitLoadCnt(0)
		a.VAndB32(vT0, rdna4.VReg(vT0), vBitMask)
		a.VCmpEqU32(rdna4.SImm(0), vT0)
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(lblDone)
		a.GlobalAtomicOrB32(0, vWordOff, vBitMask, sUsedLo, rdna4.AtomicOpts{Off: 0, Ret: false, Scope: rdna4.ScopeDEV})

		a.Label(lblDone)
		a.SMovB32(rdna4.RegExecLo, sExecSave)
	}

	// Helper: zero smemHist[0..2047] (8192 B / 256 = 32 B/thread = 2x DSStoreB128)
	emitZeroHist := func() {
		for i := range uint32(4) {
			a.VMovB32(vZ0+i, rdna4.SImm(0))
		}
		a.VLshlrevB32(vT0, rdna4.SImm(4), vLid)
		a.DSStoreB128(vT0, vZ0, ldsHist)
		a.DSStoreB128(vT0, vZ0, ldsHist+4096)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	// Helper: load GroupMax coalesced for current vSG (matching IR)
	emitLoadGMCoalesced := func(vDstGM, vCurSG uint32) {
		a.VLshlrevB32(vT0, rdna4.SImm(3), vCurSG)
		a.VAddNcU32(vT0, rdna4.VReg(vT0), vInSGWord)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.GlobalLoadB32(vT1, vT0, sGmRowLo, 0)
		a.SWaitLoadCnt(0)
		a.VCvtF32F16E64(vT2, rdna4.VReg(vT1), false)
		a.VCvtF32F16E64(vT3, rdna4.VReg(vT1), true)
		a.VCmpE64(0x4D, sTmp0, rdna4.VReg(vInSGOdd), rdna4.SImm(0))
		a.VCndMaskB32E64(vDstGM, rdna4.VReg(vT2), rdna4.VReg(vT3), sTmp0)
	}

	// Helper: compact surviving SuperGroups with bkt >= sMinBkt into smemSurv.
	emitCompactSurvSG := func(sMinBkt uint32, includeTail bool) {
		lblSkip := uniq("csg_skip")
		lblLoop := uniq("csg_loop")
		lblAfter := uniq("csg_after")
		lblDone := uniq("csg_done")

		a.SMovB32(sHasMin, rdna4.SImm(0))
		a.SCmpGtU32(sMinBkt, rdna4.SImm(0))
		a.SCBranchSCC0(lblSkip)
		a.SMovB32(sHasMin, rdna4.SImm(1))

		// Reset ctrl[7] and ctrl[17]
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0(lblLoop)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.DSStoreB32(vZero, vZero, ldsCtrl+7*4)
		a.DSStoreB32(vZero, vZero, ldsCtrl+17*4)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)

		a.Label(lblLoop)
		a.SBarrier()
		emitStoreHit := func(vCurSG, vCurVal, sExecFull uint32) {
			lblNoH := uniq("csg_noh")
			lblO := uniq("csg_ov")
			lblH := uniq("csg_hit")
			emitScoreToBkt(vBkt, vCurVal)
			// hit = (bkt >= minBkt) (since minBkt > 0) || (includeTail && sg == nFullSG)
			a.VCmpE64(0x4E, sTmp0, rdna4.VReg(vBkt), sMinBkt)
			if includeTail {
				a.VCmpE64(0x4A, sTmp2, rdna4.VReg(vCurSG), sNFullSG)
				a.SOrB32(sTmp0, sTmp0, sTmp2)
			}
			a.SAndSaveExecB32(sSaveExec2, sTmp0)
			a.SCBranchExecZ(lblNoH)
			a.DSAddRtnU32(vIdx, vZero, vOne, ldsCtrl+7*4)
			a.SWaitDSCnt(0)
			a.SMovB32(sSaveExec3, rdna4.RegExecLo)
			a.VMovB32Lit(vT0, 1024)
			a.VCmpGtU32(rdna4.VReg(vT0), vIdx) // idx < 1024
			a.SAndSaveExecB32(sSaveExec3, rdna4.RegVccLo)
			a.SCBranchExecZ(lblO)
			a.VLshlrevB32(vT0, rdna4.SImm(2), vIdx)
			a.DSStoreB32(vT0, vCurSG, ldsSurv)
			a.SBranch(lblH)
			a.Label(lblO)
			a.Label(lblH)
			a.SMovB32(rdna4.RegExecLo, sSaveExec3)
			a.VMovB32Lit(vT0, 1024)
			a.VCmpLeU32(rdna4.VReg(vT0), vIdx) // idx >= 1024
			a.SAndSaveExecB32(sTmp3, rdna4.RegVccLo)
			a.SCBranchExecZ(lblNoH)
			a.DSStoreB32(vZero, vOne, ldsCtrl+17*4)
			a.Label(lblNoH)
			a.SMovB32(rdna4.RegExecLo, sExecFull)
		}

		a.SMovB32(sLoopI, rdna4.SImm(0))
		lbl2x := uniq("csg_2x")
		lblTailChk := uniq("csg_tchk")
		lblIter := uniq("csg_iter")
		lblIterNext := uniq("csg_inext")
		a.SCmpGeU32Lit(sNValidSG, 512)
		a.SCBranchSCC0(lblTailChk)
		a.SSubCoU32Lit(sTmp4, sNValidSG, 512)
		a.Label(lbl2x)
		a.VAddNcU32(vSG, sLoopI, vLid)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vSG)
		a.SClause(1)
		a.GlobalLoadB32(vVal, vT0, sSgRowLo, 0)
		a.GlobalLoadB32(vT2, vT0, sSgRowLo, 1024)
		a.SWaitLoadCnt(0)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		emitStoreHit(vSG, vVal, sSaveExec)
		a.VAddNcU32Lit(vSG, 256, vSG)
		emitStoreHit(vSG, vT2, sSaveExec)
		a.SAddCoU32Lit(sLoopI, sLoopI, 512)
		a.SCmpLeU32(sLoopI, sTmp4)
		a.SCBranchSCC1(lbl2x)

		a.Label(lblTailChk)
		a.SCmpLtU32(sLoopI, sNValidSG)
		a.SCBranchSCC0(lblAfter)
		a.Label(lblIter)
		a.VAddNcU32(vSG, sLoopI, vLid)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpGtU32(sNValidSG, vSG)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(lblIterNext)

		a.VLshlrevB32(vT0, rdna4.SImm(2), vSG)
		a.GlobalLoadB32(vVal, vT0, sSgRowLo, 0)
		a.SWaitLoadCnt(0)
		a.SMovB32(sSaveExec4, rdna4.RegExecLo)
		emitStoreHit(vSG, vVal, sSaveExec4)

		a.Label(lblIterNext)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SAddCoU32Lit(sLoopI, sLoopI, 256)
		a.SCmpLtU32(sLoopI, sNValidSG)
		a.SCBranchSCC1(lblIter)

		a.Label(lblAfter)
		a.SWaitDSCnt(0)
		a.SBarrier()

		a.Label(lblSkip)
		a.DSLoadB32(vT0, vZero, ldsCtrl+7*4)
		a.DSLoadB32(vT1, vZero, ldsCtrl+17*4)
		a.SWaitDSCnt(0)
		a.VReadFirstLaneB32(sNSurv, vT0)
		a.VReadFirstLaneB32(sOvFlag, vT1)
		a.SCmpEqU32(sHasMin, rdna4.SImm(0))
		a.SCBranchSCC1(lblDone)
		a.SCmpEqU32(sOvFlag, rdna4.SImm(0))
		a.SCBranchSCC1(lblDone)
		a.Label(lblDone)
		// ov = (!hasMin) || (ctrl[17] != 0)
		a.SXorB32(sTmp0, sHasMin, rdna4.SImm(1))
		a.SCmpLgU32(sOvFlag, rdna4.SImm(0))
		a.SCSelectB32(sTmp1, rdna4.SImm(1), rdna4.SImm(0))
		a.SOrB32(sOvFlag, sTmp0, sTmp1)
		a.SCmpEqU32(sOvFlag, rdna4.SImm(0))
		a.SCSelectB32(sNSurv, sNSurv, sNValidSG)
	}

	// Helper: findThreshParallel(floorCtrlSlot) using 2x DSLoadB128 + zero-LDS DPP prefix sum
	emitFindThresh := func(floorCtrlSlot uint32) {
		lblNoWin := uniq("ft_nowin")
		lblFound := uniq("ft_found")
		lblNotShort := uniq("ft_nshort")
		lblSkipZero := uniq("ft_skz")

		// Descending base: revBase = 2040 - lid * 8 (byte offset = revBase << 2)
		a.VMovB32Lit(vT1, 2040)
		a.VLshlrevB32(vT0, rdna4.SImm(3), vLid)
		a.VSubNcU32(vT0, rdna4.VReg(vT1), vT0)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.SClause(1)
		a.DSLoadB128(vH0, vT0, ldsHist)    // buckets [revBase+0..+3] = k=7,6,5,4
		a.DSLoadB128(vH4, vT0, ldsHist+16) // buckets [revBase+4..+7] = k=3,2,1,0
		a.SWaitDSCnt(0)

		// Sum all 8 buckets (order-independent integer add)
		a.VAddNcU32(vT0, rdna4.VReg(vH0), vH1)
		a.VAddNcU32(vT1, rdna4.VReg(vH2), vH3)
		a.VAddNcU32(vT2, rdna4.VReg(vH4), vH5)
		a.VAddNcU32(vT3, rdna4.VReg(vH6), vH7)
		a.VAddNcU32(vT0, rdna4.VReg(vT0), vT1)
		a.VAddNcU32(vT2, rdna4.VReg(vT2), vT3)
		a.VAddNcU32(vCSum, rdna4.VReg(vT0), vT2)

		emitWave32PrefixSumU32(a, wave32PrefixArgs{vInc, vExcl, vCSum, vT0, sLo16Sum, sWaveTot, sHi16Mask})

		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.VMovB32(vT0, sWaveTot)
		a.DSStoreB32(vSmWOff, vT0, ldsCtrl+8*4)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
		a.SBarrier()

		// Load all 8 wave totals & compute scalar wavePref for this subID + totAll
		a.SClause(7)
		for w := range uint32(8) {
			a.DSLoadB32(vT0+w, vZero, uint16(ldsCtrl+(8+w)*4))
		}
		a.SWaitDSCnt(0)
		a.SMovB32(sTmp0, rdna4.SImm(0)) // wavePref
		a.SMovB32(sTmp1, rdna4.SImm(0)) // totAll
		for w := range uint32(8) {
			a.VReadFirstLaneB32(sTmp2, vT0+w)
			a.SAddCoU32(sTmp1, sTmp1, sTmp2)
			a.SCmpLtU32(rdna4.SImm(w), sSubID)
			a.SCSelectB32(sTmp3, sTmp2, rdna4.SImm(0))
			a.SAddCoU32(sTmp0, sTmp0, sTmp3)
		}

		// tPref = wavePref + inWave, tEnd = tPref + cSum
		a.VAddNcU32(vT0, sTmp0, vExcl)
		a.VAddNcU32(vT1, rdna4.VReg(vT0), vCSum)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpE64(0x49, sTmp2, rdna4.VReg(vT0), sTopKB) // tPref < topKB
		a.VCmpE64(0x4E, sTmp3, rdna4.VReg(vT1), sTopKB) // tEnd >= topKB
		a.SAndB32(sTmp2, sTmp2, sTmp3)
		a.SAndSaveExecB32(sSaveExec, sTmp2)
		a.SCBranchExecZ(lblNoWin)

		// Winner thread scans descending buckets in registers: vH7 (k=0) -> vH0 (k=7)
		a.VMovB32(vCur, rdna4.VReg(vT0))
		// revBase = 2047 - lid*8 - k => descending bucket = 2047 - (lid*8 + k)
		a.VLshlrevB32(vT2, rdna4.SImm(3), vLid)
		a.VMovB32Lit(vT3, 2047)
		a.VSubNcU32(vT2, rdna4.VReg(vT3), vT2) // bkt for k=0 (which is in vH7!)
		regs := [8]uint32{vH7, vH6, vH5, vH4, vH3, vH2, vH1, vH0}
		for k := range uint32(8) {
			lblNextK := uniq("ft_nk")
			a.VAddNcU32(vT4, rdna4.VReg(vCur), regs[k]) // nxt = cur + cnt
			a.VCmpE64(0x4E, sTmp2, rdna4.VReg(vT4), sTopKB)
			a.SAndSaveExecB32(sSaveExec2, sTmp2)
			a.SCBranchExecZ(lblNextK)
			a.VSubRevNcU32(vBkt, rdna4.SImm(k), vT2) // bkt = 2047 - lid*8 - k
			if floorCtrlSlot != 0 {
				a.DSStoreB32(vZero, vBkt, uint16(ldsCtrl+floorCtrlSlot*4))
			} else {
				a.DSStoreB32(vZero, vBkt, ldsCtrl+0*4)
				a.DSStoreB32(vZero, vCur, ldsCtrl+1*4)
				a.VSubNcU32(vT3, sTopKB, vCur)
				a.DSStoreB32(vZero, vT3, ldsCtrl+3*4)
				a.DSStoreB32(vZero, regs[k], ldsCtrl+16*4)
			}
			a.SBranch(lblFound)
			a.Label(lblNextK)
			a.SMovB32(rdna4.RegExecLo, sSaveExec2)
			a.VMovB32(vCur, rdna4.VReg(vT4))
		}
		a.Label(lblFound)
		a.Label(lblNoWin)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// lid == 0 handles totAll < topKB and zeroes ctrl[2], ctrl[4] when floorCtrlSlot == 0
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0(lblSkipZero)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCmpLtU32(sTmp1, sTopKB)
		a.SCBranchSCC0(lblNotShort)
		if floorCtrlSlot != 0 {
			a.DSStoreB32(vZero, vZero, uint16(ldsCtrl+floorCtrlSlot*4))
		} else {
			a.VMovB32(vT0, sTmp1)
			a.VSubNcU32(vT1, sTopKB, vT0)
			a.VMovB32(vT2, sMaxU32)
			a.DSStoreB32(vZero, vZero, ldsCtrl+0*4)
			a.DSStoreB32(vZero, vT0, ldsCtrl+1*4)
			a.DSStoreB32(vZero, vT1, ldsCtrl+3*4)
			a.DSStoreB32(vZero, vT2, ldsCtrl+16*4)
		}
		a.Label(lblNotShort)
		if floorCtrlSlot == 0 {
			a.DSStoreB32(vZero, vZero, ldsCtrl+2*4)
			a.DSStoreB32(vZero, vZero, ldsCtrl+4*4)
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.Label(lblSkipZero)
		a.SWaitDSCnt(0)
		a.SBarrier()
		if floorCtrlSlot != 0 {
			emitZeroHist()
		}
	}

	// Helper: barrier-reduced bitonicSortN(sArrOff, sMaxStageEnd) over 512 elements (256 threads).
	// Wave-local steps (sub <= 6, jDist <= 32) skip SBarrier and only SWaitDSCnt(0)!
	emitBitonicSort := func() {
		lblStage := uniq("bs_stg")
		lblSub := uniq("bs_sub")
		lblNoBar := uniq("bs_nb")
		lblDone := uniq("bs_done")
		lblNextSub := uniq("bs_ns")

		a.SMovB32(sStage, rdna4.SImm(1))
		a.SCmpLtU32(sStage, sMaxStageEnd)
		a.SCBranchSCC0(lblDone)

		a.Label(lblStage)
		a.SLshlB32(sKSize, rdna4.SImm(1), sStage)
		a.SMovB32(sSi, rdna4.SImm(0))
		a.Label(lblSub)
		a.SSubCoU32(sSub, sStage, sSi)
		a.SSubCoU32(sSubM1, sSub, rdna4.SImm(1))
		a.SLshlB32(sJDist, rdna4.SImm(1), sSubM1)

		// lo = ((lid >> subM1) << sub) | (lid & (jDist - 1)); hi = lo + jDist
		a.SSubCoU32(sTmp0, sJDist, rdna4.SImm(1))
		a.VLshrrevB32(vLo, sSubM1, vLid)
		a.VLshlrevB32(vLo, sSub, vLo)
		a.VAndB32(vT0, sTmp0, vLid)
		a.VOrB32(vLo, rdna4.VReg(vLo), vT0)
		a.VAddNcU32(vHi, sJDist, vLo)

		// asc = (lo & kSize) == 0
		a.VAndB32(vT0, sKSize, vLo)
		a.VCmpE64(0x4A, sTmp1, rdna4.VReg(vT0), rdna4.SImm(0)) // asc mask

		// byte offsets relative to sArrOff
		a.VLshlrevB32(vT2, rdna4.SImm(2), vLo)
		a.VAddNcU32(vT2, sArrOff, vT2)
		a.VLshlrevB32(vT3, rdna4.SImm(2), vHi)
		a.VAddNcU32(vT3, sArrOff, vT3)
		a.SClause(1)
		a.DSLoadB32(vVLo, vT2, 0)
		a.DSLoadB32(vVHi, vT3, 0)
		a.SWaitDSCnt(0)

		// swap = asc ? (vLo > vHi) : (vLo < vHi)
		a.VCmpE64(0x4C, sTmp2, rdna4.VReg(vVLo), rdna4.VReg(vVHi)) // vLo > vHi
		a.VCmpE64(0x49, sTmp3, rdna4.VReg(vVLo), rdna4.VReg(vVHi)) // vLo < vHi
		a.SAndB32(sTmp2, sTmp2, sTmp1)
		a.SNotB32(sTmp1, sTmp1)
		a.SAndB32(sTmp3, sTmp3, sTmp1)
		a.SOrB32(sTmp2, sTmp2, sTmp3)

		a.VCndMaskB32E64(vT0, rdna4.VReg(vVLo), rdna4.VReg(vVHi), sTmp2)
		a.VCndMaskB32E64(vT1, rdna4.VReg(vVHi), rdna4.VReg(vVLo), sTmp2)
		a.DSStoreB32(vT2, vT0, 0)
		a.DSStoreB32(vT3, vT1, 0)
		a.SWaitDSCnt(0)

		// Issue SBarrier after every cross-wave step (sub >= 7, jDist >= 64)
		a.SCmpGeU32(sSub, rdna4.SImm(7))
		a.SCBranchSCC0(lblNoBar)
		a.SBarrier()
		a.Label(lblNoBar)

		a.Label(lblNextSub)
		a.SAddCoU32(sSi, sSi, rdna4.SImm(1))
		a.SCmpLtU32(sSi, sStage)
		a.SCBranchSCC1(lblSub)

		// Finish wave-local sub=6..1 writes of stage >= 6 before next stage's cross-wave sub >= 7 reads
		lblNoEndBar := uniq("bs_neb")
		a.SCmpGeU32(sStage, rdna4.SImm(6))
		a.SCBranchSCC0(lblNoEndBar)
		a.SBarrier()
		a.Label(lblNoEndBar)

		a.SAddCoU32(sStage, sStage, rdna4.SImm(1))
		a.SCmpLtU32(sStage, sMaxStageEnd)
		a.SCBranchSCC1(lblStage)

		// One final barrier so all waves observe the completed sort
		a.SBarrier()
		a.Label(lblDone)
	}

	// =====================================================================
	// Prologue
	// =====================================================================
	a.VMovB32(vLid, rdna4.VReg(0))
	a.VMovB32(vZero, rdna4.SImm(0))
	a.VMovB32(vOne, rdna4.SImm(1))
	a.SMovB32(sTIdx, rdna4.RegTTmp9)

	// Load 128 B kernarg (4x 256-bit)
	a.SLoadB256(4, 0, 0x00)
	a.SLoadB256(12, 0, 0x20)
	a.SLoadB256(20, 0, 0x40)
	a.SLoadB256(28, 0, 0x60)

	// Persistent thread IDs
	a.VLshrrevB32(vSubID, rdna4.SImm(5), vLid)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vSgInChunk, rdna4.SImm(4), vLid)
	a.VAndB32(vInSG, rdna4.SImm(15), vLid)
	a.VLshrrevB32(vInSGWord, rdna4.SImm(1), vInSG)
	a.VAndB32(vInSGOdd, rdna4.SImm(1), vInSG)
	a.VLshlrevB32(vSmWOff, rdna4.SImm(2), vSubID)
	a.VReadFirstLaneB32(sSubID, vSubID)

	// Constants
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sHi16Mask, 0xFFFF0000)
	a.SMovB32Lit(sF2047, math.Float32bits(2047.0))
	a.SMovB32Lit(sFTiny, math.Float32bits(1e-30))
	a.SMovB32Lit(sMaxU32, 0xFFFFFFFF)

	a.SWaitKMCnt(0)

	a.SCmpLtU32(sTIdx, sT)
	a.SCBranchSCC0("tk_done")

	// Resolve liveBasePosAddr (L2-coherent!)
	a.SMovB32(sBasePos, sPCBasePos)
	a.SMovB32(sNBlocks, sPCNBlocks)
	a.SOrB32(sTmp0, sLiveLo, sLiveHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("tk_live_done")
	a.GlobalLoadB32(vT0, vZero, sLiveLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sBasePos, vT0)
	a.SAddCoU32(sTmp0, sBasePos, sT)
	a.SLshrB32(sNBlocks, sTmp0, rdna4.SImm(2))
	a.Label("tk_live_done")

	// Flags
	a.SOrB32(sTmp0, sUsedLo, sUsedHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasUsedBits, rdna4.SImm(1), rdna4.SImm(0))

	a.SOrB32(sTmp0, sCandLo, sCandHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasCand, rdna4.SImm(1), rdna4.SImm(0))

	a.SOrB32(sTmp0, sChosLo, sChosHi)
	a.SAndB32(sTmp1, sFlagsPC, rdna4.SImm(8))
	a.SMovB32(sIsRefCount, rdna4.SImm(0))
	a.SMovB32(sHasChosen, rdna4.SImm(0))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("tk_flags_done")
	a.SCmpLgU32(sTmp1, rdna4.SImm(0))
	a.SCSelectB32(sIsRefCount, rdna4.SImm(1), rdna4.SImm(0))
	a.SCSelectB32(sHasChosen, rdna4.SImm(0), rdna4.SImm(1))
	a.Label("tk_flags_done")

	// nKV = basePos + t + 1; selRowBase = selAddr + uint64(t * selStride) * 4
	a.SAddCoU32(sNKV, sBasePos, sTIdx)
	a.SAddCoU32(sNKV, sNKV, rdna4.SImm(1))
	emitRowBase64(sSelRowLo, sSelLo, sTIdx, sSelStride, 2)

	// Short-context fast path (nKV <= 2051)
	a.SCmpGeU32Lit(sNKV, 2052)
	a.SCBranchSCC1("tk_long")

	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("tk_sh_sel")
	a.VAddNcU32(vPG, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNKV, vPG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_sh_sel_skip")
	emitMapCell(vT0, vPG)
	a.VLshlrevB32(vT1, rdna4.SImm(2), vPG)
	a.GlobalStoreB32(vT1, vT0, sSelRowLo, 0)
	a.Label("tk_sh_sel_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sNKV)
	a.SCBranchSCC1("tk_sh_sel")

	a.SAddCoU32(sTmp0, sNKV, rdna4.SImm(3))
	a.SLshrB32(sTmp4, sTmp0, rdna4.SImm(2)) // nPagesShort
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("tk_sh_pg")
	a.VAddNcU32(vPG, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sTmp4, vPG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_sh_pg_skip")
	emitMarkPageUsed(vPG, sSaveExec2)
	a.Label("tk_sh_pg_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sTmp4)
	a.SCBranchSCC1("tk_sh_pg")

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("tk_done")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(sTmp0, sTIdx, rdna4.SImm(2))
	a.VMovB32(vT0, sTmp0)
	a.VMovB32(vT1, sNKV)
	a.GlobalStoreB32(vT0, vT1, sWidLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("tk_done")

	// =====================================================================
	// Long-context path (nKV > 2051)
	// =====================================================================
	a.Label("tk_long")
	a.SLshrB32(sNValidKV, sNKV, rdna4.SImm(2))
	a.SCmpEqU32(sHasCand, rdna4.SImm(0))
	a.SCSelectB32(sNValid, sNValidKV, sCandCount)
	a.SCSelectB32(sNBlocksEff, sNBlocks, sCandCount)

	a.SAddCoU32(sTmp0, sNBlocksEff, rdna4.SImm(7))
	a.SLshrB32(sNGroups, sTmp0, rdna4.SImm(3))
	a.SAddCoU32Lit(sTmp0, sNBlocksEff, 127)
	a.SLshrB32(sNSuperGroups, sTmp0, rdna4.SImm(7))

	a.SAddCoU32(sTmp0, sNValid, rdna4.SImm(7))
	a.SLshrB32(sNValidGroups, sTmp0, rdna4.SImm(3))
	a.SAddCoU32Lit(sTmp0, sNValid, 127)
	a.SLshrB32(sNValidSG, sTmp0, rdna4.SImm(7))
	a.SLshrB32(sNFullGroups, sNValid, rdna4.SImm(3))
	a.SLshrB32(sNFullSG, sNValid, rdna4.SImm(7))

	// Precompute 64-bit row base pointers
	emitRowBase64(sScRowLo, sScLo, sTIdx, sNGroups, 4) // vec4 u32 = 16 B
	a.SLshlB32(sTmp5, sNSuperGroups, rdna4.SImm(3))
	emitRowBase64(sGmRowLo, sGmLo, sTIdx, sTmp5, 2)         // u32 = 4 B
	emitRowBase64(sSgRowLo, sSgLo, sTIdx, sNSuperGroups, 2) // f32 = 4 B
	a.SMovB32Lit(sTmp5, 512)
	emitRowBase64(sChosRowLo, sChosLo, sTIdx, sTmp5, 2)
	a.SLshrB32(sTmp5, sTIdx, rdna4.SImm(6))
	a.SAddCoU32(sTmp5, sTileBase, sTmp5)
	emitRowBase64(sCandRowLo, sCandLo, sTmp5, sCandCount, 2)

	// 1. Find maxScore over SuperGroupMax (2x load pipelining on full 512-SG chunks)
	a.VMovB32(vMaxP, rdna4.SImm(0))
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.SCmpGeU32Lit(sNValidSG, 512)
	a.SCBranchSCC0("tk_max_tail_chk")
	a.SSubCoU32Lit(sTmp4, sNValidSG, 512)
	a.Label("tk_max_2x")
	a.VAddNcU32(vSG, sLoopI, vLid)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vSG)
	a.SClause(1)
	a.GlobalLoadB32(vVal, vT0, sSgRowLo, 0)
	a.GlobalLoadB32(vT2, vT0, sSgRowLo, 1024)
	a.SWaitLoadCnt(0)
	a.VMaxNumF32(vMaxP, rdna4.VReg(vMaxP), vVal)
	a.VMaxNumF32(vMaxP, rdna4.VReg(vMaxP), vT2)
	a.SAddCoU32Lit(sLoopI, sLoopI, 512)
	a.SCmpLeU32(sLoopI, sTmp4)
	a.SCBranchSCC1("tk_max_2x")

	a.Label("tk_max_tail_chk")
	a.SCmpLtU32(sLoopI, sNValidSG)
	a.SCBranchSCC0("tk_max_red")
	a.Label("tk_max_loop")
	a.VAddNcU32(vSG, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNValidSG, vSG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_max_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vSG)
	a.GlobalLoadB32(vVal, vT0, sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	a.VMaxNumF32(vMaxP, rdna4.VReg(vMaxP), vVal)
	a.Label("tk_max_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sNValidSG)
	a.SCBranchSCC1("tk_max_loop")

	a.Label("tk_max_red")
	emitWave32MaxF32(a, vMaxP, vT0, wave32PermRegs{sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi})
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.DSStoreB32(vSmWOff, vMaxP, ldsMaxRed)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(7)
	for w := range uint32(8) {
		a.DSLoadB32(vT0+w, vZero, uint16(ldsMaxRed+w*4))
	}
	a.SWaitDSCnt(0)
	for w := uint32(1); w < 8; w++ {
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT0+w)
	}
	// bktScale = (maxSc > 1e-30) ? (2047.0 / maxSc) : 0.0
	a.SMovB32(sBktScale, rdna4.SImm(0))
	a.VCmpLtF32E64(sTmp0, sFTiny, rdna4.VReg(vT0))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("tk_bkt_sc_done")
	emitExactFDiv32(a, exactFDivArgs{vT1, sF2047, vT0, vT2, vT3, vT4})
	a.VReadFirstLaneB32(sBktScale, vT1)
	a.Label("tk_bkt_sc_done")

	// Zero histogram (2x DSStoreB128) & ctrl[0..19]
	for i := range uint32(4) {
		a.VMovB32(vZ0+i, rdna4.SImm(0))
	}
	a.VLshlrevB32(vT0, rdna4.SImm(4), vLid)
	a.DSStoreB128(vT0, vZ0, ldsHist)
	a.DSStoreB128(vT0, vZ0, ldsHist+4096)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(20), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT1, vZero, ldsCtrl)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Pass 0a: SuperGroupMax lower-bound pruning (2x load pipelining on full 512-SG chunks)
	a.SCmpGeU32(sNFullSG, sTopKB)
	a.SCBranchSCC0("tk_p0a_done")
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.SCmpGeU32Lit(sNFullSG, 512)
	a.SCBranchSCC0("tk_p0a_tail_chk")
	a.SSubCoU32Lit(sTmp4, sNFullSG, 512)
	a.Label("tk_p0a_2x")
	a.VAddNcU32(vSG, sLoopI, vLid)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vSG)
	a.SClause(1)
	a.GlobalLoadB32(vVal, vT0, sSgRowLo, 0)
	a.GlobalLoadB32(vT2, vT0, sSgRowLo, 1024)
	a.SWaitLoadCnt(0)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	emitScoreToBkt(vBkt, vVal)
	a.VCmpLtU32(rdna4.SImm(0), vBkt)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p0a_2x_s1")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vBkt)
	a.DSAddU32(vT0, vOne, ldsHist)
	a.Label("tk_p0a_2x_s1")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	emitScoreToBkt(vBkt, vT2)
	a.VCmpLtU32(rdna4.SImm(0), vBkt)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p0a_2x_s2")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vBkt)
	a.DSAddU32(vT0, vOne, ldsHist)
	a.Label("tk_p0a_2x_s2")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 512)
	a.SCmpLeU32(sLoopI, sTmp4)
	a.SCBranchSCC1("tk_p0a_2x")

	a.Label("tk_p0a_tail_chk")
	a.SCmpLtU32(sLoopI, sNFullSG)
	a.SCBranchSCC0("tk_p0a_after")
	a.Label("tk_p0a_loop")
	a.VAddNcU32(vSG, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNFullSG, vSG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p0a_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vSG)
	a.GlobalLoadB32(vVal, vT0, sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	emitScoreToBkt(vBkt, vVal)
	a.VCmpLtU32(rdna4.SImm(0), vBkt)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p0a_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vBkt)
	a.DSAddU32(vT0, vOne, ldsHist)
	a.Label("tk_p0a_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sNFullSG)
	a.SCBranchSCC1("tk_p0a_loop")
	a.Label("tk_p0a_after")
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitFindThresh(6)
	a.Label("tk_p0a_done")

	a.DSLoadB32(vT0, vZero, ldsCtrl+6*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sSgFloorBkt, vT0)

	// Pass 0b: GroupMax lower-bound pruning
	a.SCmpGeU32(sNFullGroups, sTopKB)
	a.SCBranchSCC0("tk_p0b_done")
	emitCompactSurvSG(sSgFloorBkt, false)
	// Clamp sSgFloorBkt = max(sSgFloorBkt, 1) so bkt>0 && bkt>=sgFloorBkt is 1 compare
	a.SCmpGtU32(sSgFloorBkt, rdna4.SImm(1))
	a.SCSelectB32(sSgFloorBkt, sSgFloorBkt, rdna4.SImm(1))
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC0("tk_p0b_after")
	a.Label("tk_p0b_loop")
	a.VAddNcU32(vSIdx, sLoopI, vSgInChunk)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNSurv, vSIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p0b_skip")
	a.SCmpEqU32(sOvFlag, rdna4.SImm(0))
	a.SCBranchSCC1("tk_p0b_surv")
	a.VMovB32(vSG, rdna4.VReg(vSIdx))
	a.SBranch("tk_p0b_have_sg")
	a.Label("tk_p0b_surv")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vSIdx)
	a.DSLoadB32(vSG, vT0, ldsSurv)
	a.SWaitDSCnt(0)
	a.Label("tk_p0b_have_sg")
	a.VLshlrevB32(vG, rdna4.SImm(4), vSG)
	a.VAddNcU32(vG, rdna4.VReg(vG), vInSG)
	a.VCmpGtU32(sNFullGroups, vG)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p0b_skip")
	emitLoadGMCoalesced(vGMVal, vSG)
	emitScoreToBkt(vGMBkt, vGMVal)
	a.VCmpE64(0x4E, sTmp0, rdna4.VReg(vGMBkt), sSgFloorBkt)
	a.SAndSaveExecB32(sSaveExec3, sTmp0)
	a.SCBranchExecZ("tk_p0b_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vGMBkt)
	a.DSAddU32(vT0, vOne, ldsHist)
	a.Label("tk_p0b_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32(sLoopI, sLoopI, rdna4.SImm(16))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC1("tk_p0b_loop")
	a.Label("tk_p0b_after")
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitFindThresh(5)
	a.Label("tk_p0b_done")

	a.DSLoadB32(vT0, vZero, ldsCtrl+5*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sGmFloorBkt, vT0)

	// Compact surviving SuperGroups for Pass 1 & Pass 2
	emitCompactSurvSG(sGmFloorBkt, true)
	// Clamp sGmFloorBkt = max(sGmFloorBkt, 1) so (bkt>0 && bkt>=gmFloorBkt) is 1 compare
	a.SCmpGtU32(sGmFloorBkt, rdna4.SImm(1))
	a.SCSelectB32(sGmFloorBkt, sGmFloorBkt, rdna4.SImm(1))

	// Helper: load vSG from sIdx (or ov ? sIdx : smemSurv[sIdx])
	emitLoadSurvSG := func(lblPrefix string) {
		lblSurv := uniq(lblPrefix + "_surv")
		lblHave := uniq(lblPrefix + "_have")
		a.SCmpEqU32(sOvFlag, rdna4.SImm(0))
		a.SCBranchSCC1(lblSurv)
		a.VMovB32(vSG, rdna4.VReg(vSIdx))
		a.SBranch(lblHave)
		a.Label(lblSurv)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vSIdx)
		a.DSLoadB32(vSG, vT0, ldsSurv)
		a.SWaitDSCnt(0)
		a.Label(lblHave)
	}

	// Helper: unrolled 8-block score loop over loaded vW0..vW3.
	// Fast-skips per-block b < nValid checks for full groups (99.9%+ of waves) by
	// clamping out-of-range tail blocks to bkt=0 (which fails bkt>=minBkt, bkt>threshBkt, and bkt==threshBkt>0).
	emitUnroll8Scores := func(fn func(vBlock, vScoreBkt uint32)) {
		a.VLshlrevB32(vBStart, rdna4.SImm(3), vG)
		a.VCmpE64(0x49, sTmp4, rdna4.VReg(vG), sNFullGroups)
		a.SNotB32(sTmp5, sTmp4)
		a.SAndB32(sTmp5, sTmp5, rdna4.RegExecLo) // non-zero iff any active lane is a tail group
		for wi := range uint32(4) {
			for bp := range uint32(2) {
				bOff := wi*2 + bp
				lblNoTail := uniq("u8_nt")
				a.VAddNcU32(vB, rdna4.SImm(bOff), vBStart)
				a.VCvtF32F16E64(vVal, rdna4.VReg(vW0+wi), bp == 1)
				emitScoreToBkt(vBkt, vVal)
				a.SCmpEqU32(sTmp5, rdna4.SImm(0))
				a.SCBranchSCC1(lblNoTail)
				a.VCmpE64(0x49, sTmp0, rdna4.VReg(vB), sNValid) // b < nValid
				a.VCndMaskB32E64(vBkt, rdna4.SImm(0), rdna4.VReg(vBkt), sTmp0)
				a.Label(lblNoTail)
				fn(vB, vBkt)
			}
		}
	}

	// Pass 1: Exact block histogram
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC0("tk_p1_after")
	a.Label("tk_p1_loop")
	a.VAddNcU32(vSIdx, sLoopI, vSgInChunk)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNSurv, vSIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p1_skip")
	emitLoadSurvSG("p1")
	a.VLshlrevB32(vG, rdna4.SImm(4), vSG)
	a.VAddNcU32(vG, rdna4.VReg(vG), vInSG)
	a.VCmpGtU32(sNValidGroups, vG)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_p1_skip")
	emitLoadGMCoalesced(vGMVal, vSG)
	emitScoreToBkt(vGMBkt, vGMVal)
	// gHit = (gmVal > 0) && (gmBkt >= max(gmFloorBkt,1) || g == nFullGroups)
	a.VCmpE64(0x4E, sTmp0, rdna4.VReg(vGMBkt), sGmFloorBkt)
	a.VCmpE64(0x4A, sTmp2, rdna4.VReg(vG), sNFullGroups)
	a.SOrB32(sTmp0, sTmp0, sTmp2)
	a.VCmpLtF32E64(sTmp1, rdna4.SImm(0), rdna4.VReg(vGMVal))
	a.SAndB32(sTmp0, sTmp0, sTmp1)
	a.SAndSaveExecB32(sSaveExec3, sTmp0)
	a.SCBranchExecZ("tk_p1_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(4), vG)
	a.GlobalLoadB128Ex(vW0, vT0, sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	emitUnroll8Scores(func(vBlk, vScoreBkt uint32) {
		lblSkip := uniq("p1h_sk")
		a.VCmpE64(0x4E, sTmp0, rdna4.VReg(vScoreBkt), sGmFloorBkt)
		a.SAndSaveExecB32(sSaveExec5, sTmp0)
		a.SCBranchExecZ(lblSkip)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vScoreBkt)
		a.DSAddU32(vT0, vOne, ldsHist)
		a.Label(lblSkip)
		a.SMovB32(rdna4.RegExecLo, sSaveExec5)
	})
	a.Label("tk_p1_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32(sLoopI, sLoopI, rdna4.SImm(16))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC1("tk_p1_loop")
	a.Label("tk_p1_after")
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitFindThresh(0)

	// Load threshold state
	a.SClause(3)
	a.DSLoadB32(vT0, vZero, ldsCtrl+0*4)
	a.DSLoadB32(vT1, vZero, ldsCtrl+1*4)
	a.DSLoadB32(vT2, vZero, ldsCtrl+3*4)
	a.DSLoadB32(vT3, vZero, ldsCtrl+16*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sThreshBkt, vT0)
	a.VReadFirstLaneB32(sStrictCnt, vT1)
	a.VReadFirstLaneB32(sEqLimit, vT2)
	a.VReadFirstLaneB32(sCntEq, vT3)

	// useFastEq = (threshBkt > 0) && (cntEq <= 512)
	a.SCmpGtU32(sThreshBkt, rdna4.SImm(0))
	a.SCBranchSCC0("tk_fallback")
	a.SCmpGeU32Lit(sCntEq, 513)
	a.SCBranchSCC1("tk_fallback")

	// =====================================================================
	// Fast-Eq Fused Pass 2A+2B
	// =====================================================================
	a.VMovB32Lit(vO0, 0xFFFFFFFF)
	a.VMovB32Lit(vO0+1, 0xFFFFFFFF)
	a.VLshlrevB32(vT0, rdna4.SImm(3), vLid) // 256 * 8 B = 2048 B = 512 u32
	a.DSStoreB64(vT0, vO0, ldsHist)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC0("tk_fe_after")
	a.Label("tk_fe_loop")
	a.VAddNcU32(vSIdx, sLoopI, vSgInChunk)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNSurv, vSIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fe_skip")
	emitLoadSurvSG("fe")
	a.VLshlrevB32(vG, rdna4.SImm(4), vSG)
	a.VAddNcU32(vG, rdna4.VReg(vG), vInSG)
	a.VCmpGtU32(sNValidGroups, vG)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fe_skip")
	emitLoadGMCoalesced(vGMVal, vSG)
	emitScoreToBkt(vGMBkt, vGMVal)
	a.VCmpLtF32E64(sTmp0, rdna4.SImm(0), rdna4.VReg(vGMVal))
	a.VCmpE64(0x4E, sTmp1, rdna4.VReg(vGMBkt), sThreshBkt)
	a.SAndB32(sTmp0, sTmp0, sTmp1)
	a.SAndSaveExecB32(sSaveExec3, sTmp0)
	a.SCBranchExecZ("tk_fe_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(4), vG)
	a.GlobalLoadB128Ex(vW0, vT0, sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	emitUnroll8Scores(func(vBlk, vScoreBkt uint32) {
		lblNotGt := uniq("fe_ngt")
		lblNotEq := uniq("fe_neq")
		lblStoreGt := uniq("fe_sgt")
		lblStoreEq := uniq("fe_seq")

		// bkt > threshBkt
		a.VCmpE64(0x4C, sTmp0, rdna4.VReg(vScoreBkt), sThreshBkt)
		a.SAndSaveExecB32(sSaveExec5, sTmp0)
		a.SCBranchExecZ(lblNotGt)
		a.DSAddRtnU32(vSlot, vZero, vOne, ldsCtrl+2*4)
		a.SWaitDSCnt(0)
		a.VCmpE64(0x49, sTmp1, rdna4.VReg(vSlot), sTopKB)
		a.SAndSaveExecB32(sTmp2, sTmp1)
		a.SCBranchExecZ(lblStoreGt)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vSlot)
		a.DSStoreB32(vT0, vBlk, ldsChosen)
		a.Label(lblStoreGt)
		a.Label(lblNotGt)
		a.SMovB32(rdna4.RegExecLo, sSaveExec5)

		// bkt == threshBkt
		a.VCmpE64(0x4A, sTmp0, rdna4.VReg(vScoreBkt), sThreshBkt)
		a.SAndSaveExecB32(sSaveExec5, sTmp0)
		a.SCBranchExecZ(lblNotEq)
		a.DSAddRtnU32(vSlot, vZero, vOne, ldsCtrl+4*4)
		a.SWaitDSCnt(0)
		a.VMovB32Lit(vT0, 512)
		a.VCmpGtU32(rdna4.VReg(vT0), vSlot) // 512 > slot <=> slot < 512
		a.SAndSaveExecB32(sTmp2, rdna4.RegVccLo)
		a.SCBranchExecZ(lblStoreEq)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vSlot)
		a.DSStoreB32(vT0, vBlk, ldsHist)
		a.Label(lblStoreEq)
		a.Label(lblNotEq)
		a.SMovB32(rdna4.RegExecLo, sSaveExec5)
	})
	a.Label("tk_fe_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32(sLoopI, sLoopI, rdna4.SImm(16))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC1("tk_fe_loop")
	a.Label("tk_fe_after")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpGtU32(sEqLimit, rdna4.SImm(0))
	a.SCBranchSCC0("tk_post_p2")
	// Choose smallest power-of-2 stage end >= cntEq (5..10)
	a.SMovB32(sMaxStageEnd, rdna4.SImm(10))
	a.SCmpLtU32Lit(sCntEq, 257)
	a.SCSelectB32(sMaxStageEnd, rdna4.SImm(9), sMaxStageEnd)
	a.SCmpLtU32Lit(sCntEq, 129)
	a.SCSelectB32(sMaxStageEnd, rdna4.SImm(8), sMaxStageEnd)
	a.SCmpLtU32Lit(sCntEq, 65)
	a.SCSelectB32(sMaxStageEnd, rdna4.SImm(7), sMaxStageEnd)
	a.SCmpLtU32Lit(sCntEq, 33)
	a.SCSelectB32(sMaxStageEnd, rdna4.SImm(6), sMaxStageEnd)
	a.SCmpLtU32Lit(sCntEq, 17)
	a.SCSelectB32(sMaxStageEnd, rdna4.SImm(5), sMaxStageEnd)
	a.SMovB32(sArrOff, rdna4.SImm(ldsHist))
	emitBitonicSort()

	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("tk_fe_copy")
	a.VAddNcU32(vIdx, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sEqLimit, vIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fe_copy_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(2), vIdx)
	a.DSLoadB32(vT1, vT0, ldsHist)
	a.SWaitDSCnt(0)
	a.VAddNcU32(vT2, sStrictCnt, vIdx)
	a.VLshlrevB32(vT2, rdna4.SImm(2), vT2)
	a.DSStoreB32(vT2, vT1, ldsChosen)
	a.Label("tk_fe_copy_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sEqLimit)
	a.SCBranchSCC1("tk_fe_copy")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SBranch("tk_post_p2")

	// =====================================================================
	// Fallback Path (threshBkt == 0 || cntEq > 512)
	// =====================================================================
	a.Label("tk_fallback")
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC0("tk_fb_2a_after")
	a.Label("tk_fb_2a_loop")
	a.VAddNcU32(vSIdx, sLoopI, vSgInChunk)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNSurv, vSIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fb_2a_skip")
	emitLoadSurvSG("fb2a")
	a.VLshlrevB32(vG, rdna4.SImm(4), vSG)
	a.VAddNcU32(vG, rdna4.VReg(vG), vInSG)
	a.VCmpGtU32(sNValidGroups, vG)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fb_2a_skip")
	emitLoadGMCoalesced(vGMVal, vSG)
	emitScoreToBkt(vGMBkt, vGMVal)
	a.VCmpLtF32E64(sTmp0, rdna4.SImm(0), rdna4.VReg(vGMVal))
	a.VCmpE64(0x4C, sTmp1, rdna4.VReg(vGMBkt), sThreshBkt)
	a.SAndB32(sTmp0, sTmp0, sTmp1)
	a.SAndSaveExecB32(sSaveExec3, sTmp0)
	a.SCBranchExecZ("tk_fb_2a_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(4), vG)
	a.GlobalLoadB128Ex(vW0, vT0, sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	emitUnroll8Scores(func(vBlk, vScoreBkt uint32) {
		lblSkip := uniq("fb2a_s")
		a.VCmpE64(0x4C, sTmp0, rdna4.VReg(vScoreBkt), sThreshBkt)
		a.SAndSaveExecB32(sSaveExec5, sTmp0)
		a.SCBranchExecZ(lblSkip)
		a.DSAddRtnU32(vSlot, vZero, vOne, ldsCtrl+2*4)
		a.SWaitDSCnt(0)
		a.VCmpE64(0x49, sTmp1, rdna4.VReg(vSlot), sTopKB)
		a.SAndSaveExecB32(sTmp2, sTmp1)
		a.SCBranchExecZ(lblSkip)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vSlot)
		a.DSStoreB32(vT0, vBlk, ldsChosen)
		a.Label(lblSkip)
		a.SMovB32(rdna4.RegExecLo, sSaveExec5)
	})
	a.Label("tk_fb_2a_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32(sLoopI, sLoopI, rdna4.SImm(16))
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC1("tk_fb_2a_loop")
	a.Label("tk_fb_2a_after")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Fallback Pass 2B: scan in ascending order for exact eqLimit ties
	a.SCmpGtU32(sEqLimit, rdna4.SImm(0))
	a.SCBranchSCC0("tk_post_p2")
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.SCmpLtU32(sLoopI, sNValidSG)
	a.SCBranchSCC0("tk_post_p2")
	a.Label("tk_fb_2b_loop")
	a.DSLoadB32(vT0, vZero, ldsCtrl+4*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sCurEq, vT0)
	a.SCmpLtU32(sCurEq, sEqLimit)
	a.SCBranchSCC0("tk_post_p2")

	a.VMovB32(vEqCnt, rdna4.SImm(0))
	a.VMovB32(vEqMask, rdna4.SImm(0))
	a.VAddNcU32(vSG, sLoopI, vSgInChunk)
	a.VLshlrevB32(vG, rdna4.SImm(4), vSG)
	a.VAddNcU32(vG, rdna4.VReg(vG), vInSG)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNValidGroups, vG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fb_2b_red")

	a.VLshlrevB32(vT0, rdna4.SImm(2), vSG)
	a.GlobalLoadB32(vVal, vT0, sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	emitScoreToBkt(vBkt, vVal)
	a.VCmpE64(0x4E, sTmp0, rdna4.VReg(vBkt), sThreshBkt)
	a.SAndSaveExecB32(sSaveExec2, sTmp0)
	a.SCBranchExecZ("tk_fb_2b_red")

	emitLoadGMCoalesced(vGMVal, vSG)
	emitScoreToBkt(vGMBkt, vGMVal)
	a.VCmpE64(0x4E, sTmp0, rdna4.VReg(vGMBkt), sThreshBkt)
	a.SAndSaveExecB32(sSaveExec3, sTmp0)
	a.SCBranchExecZ("tk_fb_2b_red")

	a.VLshlrevB32(vBStart, rdna4.SImm(3), vG)
	a.VCmpLtF32E64(sTmp0, rdna4.SImm(0), rdna4.VReg(vGMVal))
	a.SAndSaveExecB32(sSaveExec4, sTmp0)
	a.SCBranchExecZ("tk_fb_2b_zero_gm")

	// gmVal > 0: load 8 scores & count ties
	a.VLshlrevB32(vT0, rdna4.SImm(4), vG)
	a.GlobalLoadB128Ex(vW0, vT0, sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		for bp := range uint32(2) {
			bitIdx := wi*2 + bp
			lblSk := uniq("fb2b_b")
			a.VAddNcU32(vB, rdna4.SImm(bitIdx), vBStart)
			a.SMovB32(sSaveExec5, rdna4.RegExecLo)
			a.VCmpGtU32(sNValid, vB)
			a.SAndSaveExecB32(sSaveExec5, rdna4.RegVccLo)
			a.SCBranchExecZ(lblSk)
			a.VCvtF32F16E64(vVal, rdna4.VReg(vW0+wi), bp == 1)
			emitScoreToBkt(vBkt, vVal)
			a.VCmpE64(0x4A, sTmp0, rdna4.VReg(vBkt), sThreshBkt)
			a.SAndSaveExecB32(sTmp1, sTmp0)
			a.SCBranchExecZ(lblSk)
			a.VAddNcU32(vEqCnt, rdna4.SImm(1), vEqCnt)
			a.VOrB32Lit(vEqMask, uint32(1<<bitIdx), vEqMask)
			a.Label(lblSk)
			a.SMovB32(rdna4.RegExecLo, sSaveExec5)
		}
	}
	a.Label("tk_fb_2b_zero_gm")
	a.SMovB32(rdna4.RegExecLo, sSaveExec3)
	a.VCmpGeF32(rdna4.SImm(0), vGMVal) // 0 >= gmVal <=> gmVal <= 0
	a.SAndSaveExecB32(sSaveExec4, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fb_2b_red")
	// All remaining blocks in group have score 0 (== threshBkt when threshBkt == 0)
	a.VSubNcU32(vT0, sNValid, vBStart) // remB
	a.VMinU32(vEqCnt, rdna4.SImm(8), vT0)
	a.VLshlrevB32(vT1, rdna4.VReg(vEqCnt), vOne)
	a.VSubRevNcU32(vEqMask, rdna4.SImm(1), vT1)

	a.Label("tk_fb_2b_red")
	a.SMovB32(rdna4.RegExecLo, sSaveExec) // restore full wave!
	emitWave32PrefixSumU32(a, wave32PrefixArgs{vInc, vExcl, vEqCnt, vT0, sLo16Sum, sWaveTot, sHi16Mask})
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vT0, sWaveTot)
	a.DSStoreB32(vSmWOff, vT0, ldsCtrl+8*4)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(7)
	for w := range uint32(8) {
		a.DSLoadB32(vT0+w, vZero, uint16(ldsCtrl+(8+w)*4))
	}
	a.SWaitDSCnt(0)
	a.SMovB32(sTmp0, rdna4.SImm(0)) // wavePref
	a.SMovB32(sTmp1, rdna4.SImm(0)) // chunkTot
	for w := range uint32(8) {
		a.VReadFirstLaneB32(sTmp2, vT0+w)
		a.SAddCoU32(sTmp1, sTmp1, sTmp2)
		a.SCmpLtU32(rdna4.SImm(w), sSubID)
		a.SCSelectB32(sTmp3, sTmp2, rdna4.SImm(0))
		a.SAddCoU32(sTmp0, sTmp0, sTmp3)
	}
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("tk_fb_2b_nocnt")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SAddCoU32(sTmp2, sCurEq, sTmp1)
	a.VMovB32(vT0, sTmp2)
	a.DSStoreB32(vZero, vT0, ldsCtrl+4*4)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("tk_fb_2b_nocnt")

	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpLtU32(rdna4.SImm(0), vEqCnt)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tk_fb_2b_end")
	a.SAddCoU32(sTmp2, sCurEq, sTmp0)
	a.VAddNcU32(vEqRank, sTmp2, vExcl)
	for bitIdx := range uint32(8) {
		lblSkBit := uniq("fb2b_eb")
		lblSkSt := uniq("fb2b_es")
		a.VAndB32Lit(vT0, uint32(1<<bitIdx), vEqMask)
		a.VCmpE64(0x4D, sTmp3, rdna4.VReg(vT0), rdna4.SImm(0))
		a.SAndSaveExecB32(sSaveExec2, sTmp3)
		a.SCBranchExecZ(lblSkBit)
		a.VCmpE64(0x49, sTmp4, rdna4.VReg(vEqRank), sEqLimit)
		a.SAndSaveExecB32(sSaveExec3, sTmp4)
		a.SCBranchExecZ(lblSkSt)
		a.VAddNcU32(vT0, sStrictCnt, vEqRank)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.VAddNcU32(vT1, rdna4.SImm(bitIdx), vBStart)
		a.DSStoreB32(vT0, vT1, ldsChosen)
		a.Label(lblSkSt)
		a.SMovB32(rdna4.RegExecLo, sSaveExec3)
		a.VAddNcU32(vEqRank, rdna4.SImm(1), vEqRank)
		a.Label(lblSkBit)
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	}
	a.Label("tk_fb_2b_end")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32(sLoopI, sLoopI, rdna4.SImm(16))
	a.SCmpLtU32(sLoopI, sNValidSG)
	a.SCBranchSCC1("tk_fb_2b_loop")

	// =====================================================================
	// Post-Pass 2: Coarse-to-Fine remap, bitonic sort, expand to sel & widths
	// =====================================================================
	a.Label("tk_post_p2")
	a.SCmpEqU32(sHasCand, rdna4.SImm(0))
	a.SCBranchSCC1("tk_no_remap")
	for pass := range uint32(2) {
		off := uint16(ldsChosen + pass*256*4)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
		a.DSLoadB32(vT1, vT0, off)
		a.SWaitDSCnt(0)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
		a.GlobalLoadB32(vT2, vT1, sCandRowLo, 0)
		a.SWaitLoadCnt(0)
		a.DSStoreB32(vT0, vT2, off)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.Label("tk_no_remap")

	// Bitonic Sort smemChosen[0..511] ascending (10 stages)
	a.SMovB32Lit(sArrOff, ldsChosen)
	a.SMovB32(sMaxStageEnd, rdna4.SImm(10))
	emitBitonicSort()

	// Expand 512 sorted blocks -> 2048 KV cell indices (2 passes of 256 threads)
	for pass := range uint32(2) {
		off := uint16(ldsChosen + pass*256*4)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
		a.DSLoadB32(vB, vT0, off)
		a.SWaitDSCnt(0)
		emitMarkPageUsed(vB, sSaveExec)
		lblSkipCh := uniq("ex_skch")
		a.SCmpEqU32(sHasChosen, rdna4.SImm(0))
		a.SCBranchSCC1(lblSkipCh)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
		a.GlobalStoreB32(vT0, vB, sChosRowLo, int32(pass*256*4))
		a.Label(lblSkipCh)

		a.VLshlrevB32(vPG, rdna4.SImm(2), vB)
		emitMapCell(vW0, vPG)
		a.VAddNcU32(vT1, rdna4.SImm(1), vPG)
		emitMapCell(vW1, vT1)
		a.VAddNcU32(vT1, rdna4.SImm(2), vPG)
		emitMapCell(vW2, vT1)
		a.VAddNcU32(vT1, rdna4.SImm(3), vPG)
		emitMapCell(vW3, vT1)
		a.VLshlrevB32(vT0, rdna4.SImm(4), vLid)
		a.GlobalStoreB128NT(vT0, vW0, sSelRowLo, int32(pass*256*16))
	}

	// Tail remainder + widthsBuf[t] = 2048 + rem (lid == 0)
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("tk_done")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(sTmp0, sNValidKV, rdna4.SImm(2)) // pooledEnd
	a.SSubCoU32(sRem, sNKV, sTmp0)              // rem = nKV - pooledEnd
	a.SCmpGtU32(sRem, rdna4.SImm(0))
	a.SCBranchSCC0("tk_tail_w")
	a.VMovB32(vB, sNValidKV)
	emitMarkPageUsed(vB, sSaveExec2)
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("tk_tail_loop")
	a.SLshlB32(sTmp0, sNValidKV, rdna4.SImm(2)) // pooledEnd (emitMapCell clobbers sTmp0)
	a.SAddCoU32(sTmp1, sTmp0, sLoopI)           // pooledEnd + r
	a.VMovB32(vPG, sTmp1)
	emitMapCell(vT0, vPG)
	a.SAddCoU32Lit(sTmp2, sLoopI, 2048)
	a.SLshlB32(sTmp2, sTmp2, rdna4.SImm(2))
	a.VMovB32(vT1, sTmp2)
	a.GlobalStoreB32(vT1, vT0, sSelRowLo, 0)
	a.SAddCoU32(sLoopI, sLoopI, rdna4.SImm(1))
	a.SCmpLtU32(sLoopI, sRem)
	a.SCBranchSCC1("tk_tail_loop")
	a.Label("tk_tail_w")
	a.SAddCoU32Lit(sTmp1, sRem, 2048)
	a.SLshlB32(sTmp2, sTIdx, rdna4.SImm(2))
	a.VMovB32(vT0, sTmp2)
	a.VMovB32(vT1, sTmp1)
	a.GlobalStoreB32(vT0, vT1, sWidLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.Label("tk_done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSATopKSelectV3RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_topk_select_v3",
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   104,
		LDSBytes:    14464,
		MaxWGSize:   256,
		KernargSize: 128,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 2},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 4, Kind: 2},
			{Offset: 0x5C, Size: 4, Kind: 2},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 8, Kind: 1},
			{Offset: 0x78, Size: 4, Kind: 2},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_topk_select_v3): %v", err))
	}
	return spec
}
