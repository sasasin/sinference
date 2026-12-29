package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildQSACoarseTopCRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSACoarseTopC (4-bank 512-bin FP16 histogram + SuperGroupMax skipping
// + zero-barrier wave-aggregated compaction).
// Grid = (NTiles, 1, 1), localX = 256. Uses QSACoarseTopCPushConst (48 bytes).
//
// Key optimizations vs IR:
//   - CU mode (WGPModeZero: true), <= 48 VGPRs (max occupancy), 8,352 B LDS.
//   - Vectorized 128-bit LDS zeroing (DSStoreB128) & 128-bit 4-bank histogram collapse (DSLoadB128).
//   - Zero-LDS DPP + VPermLane16B32 + VPermLaneX16B32 Wave32 max reduction, sums, and prefix sums.
//   - VOPD VDualMulF32/VDualMaxNumF32/VDualMinNumF32 for 8-FP16 scoreToBkt in Pass 1 & Pass 2.
//   - Wave-uniform skip of GlobalLoadB128 when all 16 SuperGroups in a chunk are zero/pinned-skip.
func BuildQSACoarseTopCRawSpec() rdna4.KernelSpec {
	const (
		// Hardware IDs
		sTI = 2 // wgIdX (tile index)

		// Kernarg QSACoarseTopCPushConst (48 B, loaded into s4..s15)
		sScLo, sScHi     = 4, 5   // 0x00: CoarseScoresAddr
		sSgLo, sSgHi     = 6, 7   // 0x08: CoarseSGMaxAddr
		sCandLo, sCandHi = 8, 9   // 0x10: CandBlocksAddr
		sBasePos         = 10     // 0x18
		sT               = 11     // 0x1C
		sNTiles          = 12     // 0x20
		sNBlocks         = 13     // 0x24
		sCandCount       = 14     // 0x28
		// 0x2C pad (s15)

		// Computed scalars (all 64-bit pairs strictly EVEN!)
		sSubID                 = 16
		sNValid                = 17
		sNGroups               = 18
		sNSuperGroups          = 19
		sNValidGroups          = 20
		sNValidSG              = 21
		sScRowLo, sScRowHi     = 22, 23
		sSgRowLo, sSgRowHi     = 24, 25
		sCandRowLo, sCandRowHi = 26, 27
		sBktScale              = 28
		sThreshBkt             = 29
		sEqLimit               = 30
		sSurvOv                = 31
		sNSurv                 = 32
		sLoopI                 = 33
		sSaveExec              = 34
		sSaveExec2             = 35
		sSaveExec3             = 36
		sTmp0                  = 37
		sTmp1                  = 38
		sTmp2                  = 39
		sTmp3                  = 40
		sPermX4Lo              = 41
		sPermX4Hi              = 42
		sPermX8Lo              = 43
		sPermX8Hi              = 44
		sHi16Mask              = 45
		sLo16Sum               = 46
		sWaveTot               = 47
		sFPinThresh            = 48 // 65000.0f
		sF510                  = 49 // 510.0f
		sFTiny                 = 50 // 1e-30f
		sMaxU32                = 51 // 0xFFFFFFFF
		sSaveExec4             = 52
		sTotAll                = 53
	)

	const (
		// Persistent thread constants
		vLid       = 0
		vLane      = 1
		vSgInChunk = 2 // lid >> 4 (0..15)
		vInSG      = 3 // lid & 15 (0..15)
		vHistBank  = 4 // lid & 3
		vZero      = 5
		vOne       = 6
		vSubID     = 7 // lid >> 5

		// 128-bit load/store buffer (4-aligned)
		vW0 = 8 // 8..11
		vW1 = 9
		vW2 = 10
		vW3 = 11

		// 8 decoded F32 scores / working temps (4-aligned)
		vF0 = 12 // 12..19
		vF1 = 13
		vF2 = 14
		vF3 = 15
		vF4 = 16
		vF5 = 17
		vF6 = 18
		vF7 = 19

		// 8 histogram buckets (disjoint with vF) / Pass 2 state
		vBkt0 = 20 // 20..27
		vBkt1 = 21
		vBkt2 = 22
		vBkt3 = 23
		vBkt4 = 24
		vBkt5 = 25
		vBkt6 = 26
		vBkt7 = 27

		vPinCnt  = 28
		vMaxPart = 29
		vSG      = 30
		vG       = 31
		vBStart  = 32
		vSGVal   = 33
		vGtMask  = 34
		vGtCnt   = 35
		vEqMask  = 36
		vEqCnt   = 37
		vSlotPos = 38
		vEqTake  = 39
		vTmp0    = 40
		vTmp1    = 41
		vTmp2    = 42
		vTmp3    = 43
		vInc     = 44
		vExcl    = 45
		vOutBase = 46
		vEqBase  = 47
	)

	const (
		ldsHist   uint16 = 0    // 2048 * 4 = 8192 B
		ldsCtrl   uint16 = 8192 // 32 * 4 = 128 B
		ldsMaxRed uint16 = 8320 // 8 * 4 = 32 B
		ldsBytes  uint32 = 8352
	)

	a := rdna4.NewAsm()
	lblCounter := 0
	uniq := func(prefix string) string {
		lblCounter++
		return fmt.Sprintf("%s_%d", prefix, lblCounter)
	}

	// Helper: 64-bit row base = baseLo:Hi + uint64(rowIdx * rowStride) << elemShift
	emitRowBase64 := func(sDstLo, sBaseLo, sRowIdx, sRowStride, elemShift uint32) {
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

	// Helper: convert packed 4x U32 (vW0..vW3) into 8x bucket IDs (vBkt0..vBkt7) using VOPD!
	// Matches IR scoreToBkt exactly:
	//   cl = clamp(max(vF32, 0.0) * sBktScale, 0.0, 510.0)
	//   u = uint32(cl)
	//   bkt = (vF32 >= 65000.0) ? 511 : u
	emitUnpackAndScoreToBkt8 := func() {
		for wi := uint32(0); wi < 4; wi++ {
			a.VCvtF32F16E64(vF0+wi*2, rdna4.VReg(vW0+wi), false)
			a.VCvtF32F16E64(vF0+wi*2+1, rdna4.VReg(vW0+wi), true)
		}
		// VOPD: vTmp = max(vF, 0) * sBktScale (check mod-4 banks: vF0+k and vF0+k+1 differ mod 4!)
		for k := uint32(0); k < 8; k += 2 {
			a.VDualMaxNumF32(vBkt0+k, rdna4.SImm(0), vF0+k, vBkt0+k+1, rdna4.SImm(0), vF0+k+1)
		}
		for k := uint32(0); k < 8; k += 2 {
			a.VDualMulF32(vBkt0+k, sBktScale, vBkt0+k, vBkt0+k+1, sBktScale, vBkt0+k+1)
		}
		for k := uint32(0); k < 8; k += 2 {
			a.VDualMinNumF32(vBkt0+k, sF510, vBkt0+k, vBkt0+k+1, sF510, vBkt0+k+1)
		}
		for k := uint32(0); k < 8; k++ {
			a.VCvtU32F32(vBkt0+k, rdna4.VReg(vBkt0+k))
		}
		// Pin check: (vF[k] >= 65000.0) ? 511 : vBkt[k]
		a.SMovB32Lit(sTmp0, 511)
		for k := uint32(0); k < 8; k++ {
			a.VCmpLeF32(sFPinThresh, vF0+k) // vcc = (65000.0 <= vF[k])
			a.VCndMaskB32E64(vBkt0+k, rdna4.VReg(vBkt0+k), sTmp0, rdna4.RegVccLo)
		}
	}

	// Helper: scalar scoreToBkt for a single VGPR -> vDstBkt (clobbers vTmp0, sTmp0)
	emitScoreToBkt1 := func(vDstBkt, vSrcF32 uint32) {
		a.VMaxNumF32(vTmp0, rdna4.SImm(0), vSrcF32)
		a.VMulF32(vTmp0, sBktScale, vTmp0)
		a.VMed3NumF32(vTmp0, rdna4.VReg(vTmp0), rdna4.SImm(0), sF510)
		a.VCvtU32F32(vDstBkt, rdna4.VReg(vTmp0))
		a.SMovB32Lit(sTmp0, 511)
		a.VCmpLeF32(sFPinThresh, vSrcF32)
		a.VCndMaskB32E64(vDstBkt, rdna4.VReg(vDstBkt), sTmp0, rdna4.RegVccLo)
	}

	// =========================================================================
	// 0. Prologue & bounds
	// =========================================================================
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sTI, rdna4.RegTTmp9)

	a.SLoadB256(sScLo, 0, 0x00)   // sc(4:5), sg(6:7), cand(8:9), basePos(10), T(11)
	a.SLoadB128(sNTiles, 0, 0x20) // nTiles(12), nBlocks(13), candCount(14), pad(15)
	a.SWaitKMCnt(0)

	a.SCmpLtU32(sTI, sNTiles)
	a.SCBranchSCC0("done")

	// Thread constants
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vSubID, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vSubID)
	a.VLshrrevB32(vSgInChunk, rdna4.SImm(4), vLid)
	a.VAndB32(vInSG, rdna4.SImm(15), vLid)
	a.VAndB32(vHistBank, rdna4.SImm(3), vLid)
	a.VMovB32(vZero, rdna4.SImm(0))
	a.VMovB32(vOne, rdna4.SImm(1))

	// Constants
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sHi16Mask, 0xFFFF0000)
	a.SMovB32Lit(sFPinThresh, math.Float32bits(65000.0))
	a.SMovB32Lit(sF510, math.Float32bits(510.0))
	a.SMovB32Lit(sFTiny, math.Float32bits(1e-30))
	a.SMovB32Lit(sMaxU32, 0xFFFFFFFF)

	// tokEnd = min((ti + 1) * 64, T); nValid = min((basePos + tokEnd) >> 2, nBlocks)
	a.SAddCoU32(sTmp0, sTI, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(6))
	a.SMinU32(sTmp0, sTmp0, sT)
	a.SAddCoU32(sTmp0, sBasePos, sTmp0)
	a.SLshrB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.SMinU32(sNValid, sTmp0, sNBlocks)

	// candRowBase = candBuf + ti * candCount * 4
	emitRowBase64(sCandRowLo, sCandLo, sTI, sCandCount, 2)

	// Short path: if nValid <= candCount, fill [0..nValid-1] and pad 0xFFFFFFFF
	a.SCmpGtU32(sNValid, sCandCount)
	a.SCBranchSCC1("main_path")
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("short_loop")
	a.VAddNcU32(vTmp0, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sCandCount, vTmp0)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("short_skip")
	a.VCmpGtU32(sNValid, vTmp0)
	a.VCndMaskB32E64(vTmp1, sMaxU32, rdna4.VReg(vTmp0), rdna4.RegVccLo)
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vTmp0)
	a.GlobalStoreB32NT(vTmp0, vTmp1, sCandRowLo, 0)
	a.Label("short_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sCandCount)
	a.SCBranchSCC1("short_loop")
	a.SBranch("done")

	// =========================================================================
	// 1. Main path setup & maxScore over non-pinned (< 65000) SuperGroupMax
	// =========================================================================
	a.Label("main_path")
	a.SAddCoU32(sNGroups, sNBlocks, rdna4.SImm(7))
	a.SLshrB32(sNGroups, sNGroups, rdna4.SImm(3))
	a.SAddCoU32Lit(sNSuperGroups, sNBlocks, 127)
	a.SLshrB32(sNSuperGroups, sNSuperGroups, rdna4.SImm(7))
	a.SAddCoU32(sNValidGroups, sNValid, rdna4.SImm(7))
	a.SLshrB32(sNValidGroups, sNValidGroups, rdna4.SImm(3))
	a.SAddCoU32Lit(sNValidSG, sNValid, 127)
	a.SLshrB32(sNValidSG, sNValidSG, rdna4.SImm(7))

	emitRowBase64(sScRowLo, sScLo, sTI, sNGroups, 4)
	emitRowBase64(sSgRowLo, sSgLo, sTI, sNSuperGroups, 2)

	// Zero 4-bank smemHist[0..2047] (8192 B = 2x DSStoreB128/thread) + smemCtrl[0..31]
	// OVERLAPPED with maxScore global loads!
	for i := uint32(0); i < 4; i++ {
		a.VMovB32(vW0+i, rdna4.SImm(0))
	}
	a.VLshlrevB32(vTmp0, rdna4.SImm(4), vLid)
	a.SClause(1)
	a.DSStoreB128(vTmp0, vW0, ldsHist)
	a.DSStoreB128(vTmp0, vW0, ldsHist+4096)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(32), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("zero_ctrl_skip")
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vLid)
	a.DSStoreB32(vTmp0, vZero, ldsCtrl)
	a.Label("zero_ctrl_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// maxPart loop
	a.VMovB32(vMaxPart, rdna4.SImm(0))
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("max_loop")
	a.VAddNcU32(vSG, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNValidSG, vSG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("max_skip")
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vSG)
	a.GlobalLoadB32(vSGVal, vTmp0, sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	a.VCmpGtF32(sFPinThresh, vSGVal) // vSGVal < 65000.0
	a.VCndMaskB32E64(vTmp0, rdna4.SImm(0), rdna4.VReg(vSGVal), rdna4.RegVccLo)
	a.VMaxNumF32(vMaxPart, rdna4.VReg(vMaxPart), vTmp0)
	a.Label("max_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sNValidSG)
	a.SCBranchSCC1("max_loop")

	emitWave32MaxF32(a, vMaxPart, vTmp0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vSubID)
	a.DSStoreB32(vTmp0, vMaxPart, ldsMaxRed)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(7)
	for w := uint32(0); w < 8; w++ {
		a.DSLoadB32(vF0+w, vZero, ldsMaxRed+uint16(w*4))
	}
	a.SWaitDSCnt(0)
	a.VDualMaxNumF32(vF0, rdna4.VReg(vF0), vF1, vF1, rdna4.VReg(vF2), vF3)
	a.VDualMaxNumF32(vF2, rdna4.VReg(vF4), vF5, vF3, rdna4.VReg(vF6), vF7)
	a.VDualMaxNumF32(vF0, rdna4.VReg(vF0), vF1, vF1, rdna4.VReg(vF2), vF3)
	a.VMaxNumF32(vMaxPart, rdna4.VReg(vF0), vF1)

	// bktScale = (maxSc > 1e-30) ? (510.0 / maxSc) : 0.0 (exact 2-step NR FDiv!)
	a.VRcpF32(vTmp0, rdna4.VReg(vMaxPart))
	a.VFmaF32Mod(vTmp1, rdna4.VReg(vMaxPart), rdna4.VReg(vTmp0), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vTmp0, rdna4.VReg(vTmp1), rdna4.VReg(vTmp0), rdna4.VReg(vTmp0))
	a.VMulF32(vTmp2, sF510, vTmp0)
	a.VFmaF32Mod(vTmp1, rdna4.VReg(vMaxPart), rdna4.VReg(vTmp2), sF510, rdna4.NegSrc0)
	a.VFmaF32(vTmp2, rdna4.VReg(vTmp1), rdna4.VReg(vTmp0), rdna4.VReg(vTmp2))
	a.VCmpLtF32(sFTiny, vMaxPart)
	a.VCndMaskB32E64(vTmp2, rdna4.SImm(0), rdna4.VReg(vTmp2), rdna4.RegVccLo)
	a.VReadFirstLaneB32(sBktScale, vTmp2)

	// =========================================================================
	// 2. Pass 1: 4-bank 512-bin histogram
	// =========================================================================
	a.VMovB32(vPinCnt, rdna4.SImm(0))
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("p1_loop")
	a.VAddNcU32(vSG, sLoopI, vSgInChunk)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNValidSG, vSG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("p1_skip")
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vSG)
	a.GlobalLoadB32(vSGVal, vTmp0, sSgRowLo, 0)
	a.VLshlrevB32(vG, rdna4.SImm(4), vSG)
	a.VAddNcU32(vG, rdna4.VReg(vG), vInSG)
	a.SWaitLoadCnt(0)
	a.VCmpLtF32(rdna4.SImm(0), vSGVal) // sgVal > 0.0
	a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
	a.VCmpGtU32(sNValidGroups, vG) // g < nValidGroups
	a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ("p1_skip")

	a.VLshlrevB32(vTmp0, rdna4.SImm(4), vG)
	a.GlobalLoadB128Ex(vW0, vTmp0, sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.VLshlrevB32(vBStart, rdna4.SImm(3), vG)
	a.SWaitLoadCnt(0)

	emitUnpackAndScoreToBkt8()

	// Accumulate 8 buckets (fast: bkt==511 -> vPinCnt++, 0 < bkt < 511 -> DSAddU32!)
	a.SMovB32Lit(sTmp1, 511)
	for k := uint32(0); k < 8; k++ {
		lblBEnd := uniq("p1_be")
		lblBPin := uniq("p1_bp")
		a.VAddNcU32(vTmp0, rdna4.SImm(k), vBStart)
		a.SMovB32(sSaveExec2, rdna4.RegExecLo)
		a.VCmpGtU32(sNValid, vTmp0)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.VCmpLtU32(rdna4.SImm(0), vBkt0+k)
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(lblBEnd)
		a.VCmpEqU32(sTmp1, vBkt0+k)
		a.SAndSaveExecB32(sSaveExec3, rdna4.RegVccLo)
		a.SCBranchExecZ(lblBPin)
		a.VAddNcU32(vPinCnt, rdna4.SImm(1), vPinCnt)
		a.Label(lblBPin)
		a.SNotB32(sTmp0, rdna4.RegVccLo)
		a.SAndB32(rdna4.RegExecLo, sSaveExec3, sTmp0)
		a.SCBranchExecZ(lblBEnd)
		// histAddr = ((bkt << 2) | histBank) << 2
		a.VLshlrevB32(vTmp1, rdna4.SImm(2), vBkt0+k)
		a.VOrB32(vTmp1, rdna4.VReg(vTmp1), vHistBank)
		a.VLshlrevB32(vTmp1, rdna4.SImm(2), vTmp1)
		a.DSAddU32(vTmp1, vOne, ldsHist)
		a.Label(lblBEnd)
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	}
	a.Label("p1_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 16)
	a.SCmpLtU32(sLoopI, sNValidSG)
	a.SCBranchSCC1("p1_loop")

	// Flush wave-aggregated pinCnt -> smemHist[511*4]
	emitWave32SumU32(a, vPinCnt, vTmp0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VCmpLtU32(rdna4.SImm(0), vPinCnt)
	a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ("pin_flush_skip")
	a.DSAddU32(vZero, vPinCnt, ldsHist+uint16(511*4*4))
	a.Label("pin_flush_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Collapse 4-bank histogram[512*4] -> histogram[512] via 2x DSLoadB128!
	a.VLshlrevB32(vTmp0, rdna4.SImm(4), vLid) // lid * 16 B
	a.SClause(1)
	a.DSLoadB128(vW0, vTmp0, ldsHist)
	a.DSLoadB128(vF0, vTmp0, ldsHist+uint16(256*16))
	a.SWaitDSCnt(0)
	a.VAddNcU32(vTmp1, rdna4.VReg(vW0), vW1)
	a.VAddNcU32(vTmp2, rdna4.VReg(vW2), vW3)
	a.VAddNcU32(vTmp1, rdna4.VReg(vTmp1), vTmp2) // s0
	a.VAddNcU32(vTmp2, rdna4.VReg(vF0), vF1)
	a.VAddNcU32(vTmp3, rdna4.VReg(vF2), vF3)
	a.VAddNcU32(vTmp2, rdna4.VReg(vTmp2), vTmp3) // s1
	a.SBarrier()
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vLid)
	a.SClause(1)
	a.DSStoreB32(vTmp0, vTmp1, ldsHist)
	a.DSStoreB32(vTmp0, vTmp2, ldsHist+uint16(256*4))
	a.SWaitDSCnt(0)
	a.SBarrier()

	// =========================================================================
	// 3. Find threshold bucket for CandCount (descending 511 -> 1)
	// =========================================================================
	// revBase = 511 - (subID*64 + lane) for j=0, -32 for j=1
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(6)) // subID * 64
	a.VAddNcU32(vTmp0, sTmp0, vLane)
	a.SMovB32Lit(sTmp0, 511)
	a.VSubNcU32(vTmp1, sTmp0, vTmp0)           // bkt0 = 511 - (subID*64 + lane)
	a.VSubRevNcU32(vTmp2, rdna4.SImm(32), vTmp1) // bkt1 = bkt0 - 32
	a.VMaxU32(vTmp3, rdna4.SImm(0), vTmp1)     // safe load addr (>=0)
	a.VLshlrevB32(vTmp3, rdna4.SImm(2), vTmp3)
	a.DSLoadB32(vF0, vTmp3, ldsHist)
	a.SMovB32Lit(sTmp0, 479)
	a.VSubNcU32(vTmp3, sTmp0, vTmp0) // 511 - 32 - (subID*64 + lane)
	a.VLshlrevB32(vTmp3, rdna4.SImm(2), vTmp3)
	a.DSLoadB32(vF1, vTmp3, ldsHist)
	a.SWaitDSCnt(0)
	// Zero out bucket 0 (match IR: Select(bkt > 0, hist[bkt], 0))
	a.VCmpLtU32(rdna4.SImm(0), vTmp1)
	a.VCndMaskB32E64(vF0, rdna4.SImm(0), rdna4.VReg(vF0), rdna4.RegVccLo)
	a.VCmpLtU32(rdna4.SImm(0), vTmp2)
	a.VCndMaskB32E64(vF1, rdna4.SImm(0), rdna4.VReg(vF1), rdna4.RegVccLo)
	a.VAddNcU32(vTmp0, rdna4.VReg(vF0), vF1)
	emitWave32SumU32(a, vTmp0, vTmp1, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(vTmp1, rdna4.SImm(2), vSubID)
	a.DSStoreB32(vTmp1, vTmp0, ldsCtrl+8*4)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Load all 8 wave totals & find winning wave (uniform scalar loop!)
	a.SClause(7)
	for w := uint32(0); w < 8; w++ {
		a.DSLoadB32(vF0+w, vZero, ldsCtrl+uint16((8+w)*4))
	}
	a.SWaitDSCnt(0)
	a.VMovB32(vTmp0, rdna4.SImm(0)) // prefBefore
	a.VMovB32(vTmp1, rdna4.SImm(0)) // totAll
	a.VMovB32(vTmp2, rdna4.SImm(0)) // wTot
	for w := uint32(0); w < 8; w++ {
		a.VAddNcU32(vTmp1, rdna4.VReg(vTmp1), vF0+w)
		a.SCmpGtU32(sSubID, rdna4.SImm(w))
		a.SCBranchSCC0("skip_pref_" + fmt.Sprint(w))
		a.VAddNcU32(vTmp0, rdna4.VReg(vTmp0), vF0+w)
		a.Label("skip_pref_" + fmt.Sprint(w))
		a.SCmpEqU32(sSubID, rdna4.SImm(w))
		a.SCBranchSCC0("skip_wtot_" + fmt.Sprint(w))
		a.VMovB32(vTmp2, rdna4.VReg(vF0+w))
		a.Label("skip_wtot_" + fmt.Sprint(w))
	}
	a.VReadFirstLaneB32(sTmp0, vTmp0) // prefBefore
	a.VReadFirstLaneB32(sTmp1, vTmp2) // wTot
	a.VReadFirstLaneB32(sTotAll, vTmp1) // totAll

	a.SCmpLtU32(sTmp0, sCandCount)
	a.SCBranchSCC0("ft_not_win")
	a.SAddCoU32(sTmp3, sTmp0, sTmp1)
	a.SCmpGeU32(sTmp3, sCandCount)
	a.SCBranchSCC0("ft_not_win")
	// Winning wave: lane 0 walks 64 buckets descending
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vTmp0, sTmp0) // cur
	a.SLshlB32(sTmp3, sSubID, rdna4.SImm(6))
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("ft_walk")
	a.SAddCoU32(sTmp1, sTmp3, sLoopI)
	a.SMovB32Lit(sTmp2, 511)
	a.SSubCoU32(sTmp1, sTmp2, sTmp1) // bkt = 511 - (revOff + k)
	a.SCmpGtU32(sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0("ft_zero_cnt")
	a.SLshlB32(sTmp2, sTmp1, rdna4.SImm(2))
	a.VMovB32(vTmp1, sTmp2)
	a.DSLoadB32(vTmp2, vTmp1, ldsHist)
	a.SWaitDSCnt(0)
	a.SBranch("ft_have_cnt")
	a.Label("ft_zero_cnt")
	a.VMovB32(vTmp2, rdna4.SImm(0))
	a.Label("ft_have_cnt")
	a.VAddNcU32(vTmp3, rdna4.VReg(vTmp0), vTmp2) // nxt = cur + cnt
	a.VCmpLeU32(sCandCount, vTmp3)
	a.SCBranchVccZ("ft_next")
	a.VMovB32(vTmp1, sTmp1)
	a.DSStoreB32(vZero, vTmp1, ldsCtrl+0*4) // threshBkt
	a.DSStoreB32(vZero, vTmp0, ldsCtrl+1*4)
	a.VSubNcU32(vTmp2, sCandCount, vTmp0) // candCount - cur
	a.DSStoreB32(vZero, vTmp2, ldsCtrl+3*4) // eqLimit
	a.SBranch("ft_found")
	a.Label("ft_next")
	a.VMovB32(vTmp0, rdna4.VReg(vTmp3))
	a.SAddCoU32(sLoopI, sLoopI, rdna4.SImm(1))
	a.SCmpLtU32(sLoopI, rdna4.SImm(64))
	a.SCBranchSCC1("ft_walk")
	a.Label("ft_found")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("ft_not_win")

	// Wave 0 lane 0 handles totAll < candCount fallback and ensures ctrl[2,4,5,6]=0
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("ft_after_fb")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCmpLtU32(sTotAll, sCandCount)
	a.SCBranchSCC0("ft_skip_fb")
	a.DSStoreB32(vZero, vZero, ldsCtrl+0*4)
	a.VMovB32(vTmp3, sTotAll)
	a.DSStoreB32(vZero, vTmp3, ldsCtrl+1*4)
	a.VSubNcU32(vTmp3, sCandCount, vTmp3)
	a.DSStoreB32(vZero, vTmp3, ldsCtrl+3*4)
	a.Label("ft_skip_fb")
	a.DSStoreB32(vZero, vZero, ldsCtrl+2*4)
	a.DSStoreB32(vZero, vZero, ldsCtrl+4*4)
	a.DSStoreB32(vZero, vZero, ldsCtrl+5*4)
	a.DSStoreB32(vZero, vZero, ldsCtrl+6*4)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("ft_after_fb")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(1)
	a.DSLoadB32(vTmp0, vZero, ldsCtrl+0*4)
	a.DSLoadB32(vTmp1, vZero, ldsCtrl+3*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sThreshBkt, vTmp0)
	a.VReadFirstLaneB32(sEqLimit, vTmp1)

	// =========================================================================
	// 4a. Compact surviving SuperGroups (sgBkt >= threshBkt) into smemHist[0..2047]
	// =========================================================================
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("csg_loop")
	a.VAddNcU32(vSG, sLoopI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNValidSG, vSG)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("csg_skip")
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vSG)
	a.GlobalLoadB32(vSGVal, vTmp0, sSgRowLo, 0)
	a.SWaitLoadCnt(0)
	emitScoreToBkt1(vTmp1, vSGVal)
	a.VCmpLeU32(sThreshBkt, vTmp1)
	a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
	a.SCBranchExecZ("csg_skip")
	a.DSAddRtnU32(vTmp2, vZero, vOne, ldsCtrl+5*4)
	a.SWaitDSCnt(0)
	a.SMovB32Lit(sTmp0, 2048)
	a.VCmpGtU32(sTmp0, vTmp2) // slot < 2048
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("csg_ov_chk")
	a.VLshlrevB32(vTmp3, rdna4.SImm(2), vTmp2)
	a.DSStoreB32(vTmp3, vSG, ldsHist)
	a.Label("csg_ov_chk")
	a.SNotB32(sTmp0, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, sSaveExec2, sTmp0)
	a.SCBranchExecZ("csg_skip")
	a.DSStoreB32(vZero, vOne, ldsCtrl+6*4)
	a.Label("csg_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoopI, sLoopI, 256)
	a.SCmpLtU32(sLoopI, sNValidSG)
	a.SCBranchSCC1("csg_loop")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(1)
	a.DSLoadB32(vTmp0, vZero, ldsCtrl+6*4)
	a.DSLoadB32(vTmp1, vZero, ldsCtrl+5*4)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sSurvOv, vTmp0)
	a.VReadFirstLaneB32(sNSurv, vTmp1)
	a.SCmpEqU32(sSurvOv, rdna4.SImm(0))
	a.SCSelectB32(sNSurv, sNSurv, sNValidSG)

	// =========================================================================
	// 4b. Zero-barrier wave-aggregated Pass 2 over nSurv surviving SuperGroups
	// =========================================================================
	a.SCmpEqU32(sNSurv, rdna4.SImm(0))
	a.SCBranchSCC1("done")
	a.SMovB32(sLoopI, rdna4.SImm(0))
	a.Label("p2_loop")
	a.VMovB32(vGtMask, rdna4.SImm(0))
	a.VMovB32(vGtCnt, rdna4.SImm(0))
	a.VMovB32(vEqMask, rdna4.SImm(0))
	a.VMovB32(vEqCnt, rdna4.SImm(0))

	a.VAddNcU32(vTmp0, sLoopI, vSgInChunk) // sIdx
	a.VCmpGtU32(sNSurv, vTmp0)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_eval_done")

	// sg = survOv ? sIdx : smemHist[sIdx]
	a.SCmpEqU32(sSurvOv, rdna4.SImm(0))
	a.SCBranchSCC0("p2_sg_ov")
	a.VLshlrevB32(vTmp1, rdna4.SImm(2), vTmp0)
	a.DSLoadB32(vSG, vTmp1, ldsHist)
	a.SWaitDSCnt(0)
	a.SBranch("p2_sg_ready")
	a.Label("p2_sg_ov")
	a.VMovB32(vSG, rdna4.VReg(vTmp0))
	a.Label("p2_sg_ready")

	a.VLshlrevB32(vG, rdna4.SImm(4), vSG)
	a.VAddNcU32(vG, rdna4.VReg(vG), vInSG)
	a.VLshlrevB32(vBStart, rdna4.SImm(3), vG)

	a.VCmpGtU32(sNValidGroups, vG)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_eval_done")
	a.VLshlrevB32(vTmp0, rdna4.SImm(2), vSG)
	a.GlobalLoadB32(vSGVal, vTmp0, sSgRowLo, 0)
	a.SWaitLoadCnt(0)

	a.VCmpLtF32(rdna4.SImm(0), vSGVal) // sgVal > 0.0
	a.SAndSaveExecB32(sSaveExec3, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_zero_sg")

	a.VLshlrevB32(vTmp0, rdna4.SImm(4), vG)
	a.GlobalLoadB128Ex(vW0, vTmp0, sScRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	emitUnpackAndScoreToBkt8()

	for k := uint32(0); k < 8; k++ {
		a.VAddNcU32(vTmp0, rdna4.SImm(k), vBStart)
		a.VCmpGtU32(sNValid, vTmp0)
		a.SAndSaveExecB32(sSaveExec4, rdna4.RegVccLo)
		a.VCmpLtU32(sThreshBkt, vBkt0+k) // bkt > threshBkt
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.VAddNcU32(vGtCnt, rdna4.SImm(1), vGtCnt)
		a.VOrB32Lit(vGtMask, uint32(1<<k), vGtMask)
		a.SMovB32(rdna4.RegExecLo, sSaveExec4)
		a.VCmpEqU32(sThreshBkt, vBkt0+k) // bkt == threshBkt
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.VAddNcU32(vEqCnt, rdna4.SImm(1), vEqCnt)
		a.VOrB32Lit(vEqMask, uint32(1<<k), vEqMask)
		a.SMovB32(rdna4.RegExecLo, sSaveExec4)
	}

	a.Label("p2_zero_sg")
	a.SMovB32(rdna4.RegExecLo, sSaveExec3)
	a.SCmpEqU32(sThreshBkt, rdna4.SImm(0))
	a.SCBranchSCC0("p2_eval_done")
	a.VCmpLtF32(rdna4.SImm(0), vSGVal)
	a.SNotB32(sTmp0, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, sSaveExec3, sTmp0)
	a.SCBranchExecZ("p2_eval_done")
	a.VSubNcU32(vTmp0, sNValid, vBStart) // remB = nValid - bStart
	a.VMinU32(vEqCnt, rdna4.SImm(8), vTmp0)
	a.VLshlrevB32(vTmp1, rdna4.VReg(vEqCnt), vOne)
	a.VSubRevNcU32(vTmp1, rdna4.SImm(1), vTmp1)
	a.SMovB32Lit(sTmp0, 255)
	a.VCmpGtU32(rdna4.SImm(8), vEqCnt)
	a.VCndMaskB32E64(vEqMask, sTmp0, rdna4.VReg(vTmp1), rdna4.RegVccLo)
	a.Label("p2_eval_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Wave-aggregated eq & out reservations (zero barrier!)
	emitWave32PrefixSumU32(a, vInc, vExcl, vEqCnt, vTmp0, sLo16Sum, sWaveTot, sHi16Mask)
	a.VMovB32(vEqBase, rdna4.SImm(0))
	a.SCmpGtU32(sWaveTot, rdna4.SImm(0))
	a.SCBranchSCC0("p2_no_eq_res")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vTmp0, sWaveTot)
	a.DSAddRtnU32(vEqBase, vZero, vTmp0, ldsCtrl+4*4)
	a.SWaitDSCnt(0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("p2_no_eq_res")
	a.VReadFirstLaneB32(sTmp0, vEqBase)
	a.VAddNcU32(vTmp0, sTmp0, vExcl)            // eqStart
	a.VSubNcU32(vTmp1, sEqLimit, vTmp0)      // eqLimit - eqStart
	a.VCmpGtU32(sEqLimit, vTmp0)
	a.VCndMaskB32E64(vTmp1, rdna4.SImm(0), rdna4.VReg(vTmp1), rdna4.RegVccLo) // eqAvail
	a.VMinU32(vEqTake, rdna4.VReg(vEqCnt), vTmp1)

	a.VAddNcU32(vTmp2, rdna4.VReg(vGtCnt), vEqTake) // totLane
	emitWave32PrefixSumU32(a, vInc, vExcl, vTmp2, vTmp0, sLo16Sum, sWaveTot, sHi16Mask)
	a.VMovB32(vOutBase, rdna4.SImm(0))
	a.SCmpGtU32(sWaveTot, rdna4.SImm(0))
	a.SCBranchSCC0("p2_no_out_res")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vTmp0, sWaveTot)
	a.DSAddRtnU32(vOutBase, vZero, vTmp0, ldsCtrl+2*4)
	a.SWaitDSCnt(0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("p2_no_out_res")
	a.VReadFirstLaneB32(sTmp0, vOutBase)
	a.VAddNcU32(vSlotPos, sTmp0, vExcl)

	// Emit GT and EQ candidate block IDs
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpLtU32(rdna4.SImm(0), vTmp2)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_store_done")

	// GT bits
	a.VCmpLtU32(rdna4.SImm(0), vGtCnt)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_gt_done")
	for k := uint32(0); k < 8; k++ {
		lblGSkip := uniq("p2_gs")
		a.VAndB32Lit(vTmp0, uint32(1<<k), vGtMask)
		a.VCmpNeU32(rdna4.SImm(0), vTmp0)
		a.SAndSaveExecB32(sSaveExec3, rdna4.RegVccLo)
		a.SCBranchExecZ(lblGSkip)
		a.VCmpGtU32(sCandCount, vSlotPos)
		a.SAndSaveExecB32(sSaveExec4, rdna4.RegVccLo)
		a.SCBranchExecZ(lblGSkip + "_st")
		a.VLshlrevB32(vTmp0, rdna4.SImm(2), vSlotPos)
		a.VAddNcU32(vTmp1, rdna4.SImm(k), vBStart)
		a.GlobalStoreB32NT(vTmp0, vTmp1, sCandRowLo, 0)
		a.Label(lblGSkip + "_st")
		a.SMovB32(rdna4.RegExecLo, sSaveExec4)
		a.VAddNcU32(vSlotPos, rdna4.SImm(1), vSlotPos)
		a.Label(lblGSkip)
		a.SMovB32(rdna4.RegExecLo, sSaveExec3)
	}
	a.Label("p2_gt_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)

	// EQ bits (up to eqTake per lane)
	a.VCmpLtU32(rdna4.SImm(0), vEqTake)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("p2_store_done")
	a.VMovB32(vEqBase, rdna4.SImm(0)) // tk counter
	for k := uint32(0); k < 8; k++ {
		lblESkip := uniq("p2_es")
		a.VAndB32Lit(vTmp0, uint32(1<<k), vEqMask)
		a.VCmpNeU32(rdna4.SImm(0), vTmp0)
		a.SAndSaveExecB32(sSaveExec3, rdna4.RegVccLo)
		a.VCmpLtU32(rdna4.VReg(vEqBase), vEqTake)
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(lblESkip)
		a.VCmpGtU32(sCandCount, vSlotPos)
		a.SAndSaveExecB32(sSaveExec4, rdna4.RegVccLo)
		a.SCBranchExecZ(lblESkip + "_st")
		a.VLshlrevB32(vTmp0, rdna4.SImm(2), vSlotPos)
		a.VAddNcU32(vTmp1, rdna4.SImm(k), vBStart)
		a.GlobalStoreB32NT(vTmp0, vTmp1, sCandRowLo, 0)
		a.Label(lblESkip + "_st")
		a.SMovB32(rdna4.RegExecLo, sSaveExec4)
		a.VAddNcU32(vSlotPos, rdna4.SImm(1), vSlotPos)
		a.VAddNcU32(vEqBase, rdna4.SImm(1), vEqBase)
		a.Label(lblESkip)
		a.SMovB32(rdna4.RegExecLo, sSaveExec3)
	}
	a.Label("p2_store_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SAddCoU32Lit(sLoopI, sLoopI, 16)
	a.SCmpLtU32(sLoopI, sNSurv)
	a.SCBranchSCC1("p2_loop")

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSACoarseTopCRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_coarse_top_c",
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   64,
		LDSBytes:    ldsBytes,
		MaxWGSize:   256,
		KernargSize: 48,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_coarse_top_c): %v", err))
	}
	return spec
}
