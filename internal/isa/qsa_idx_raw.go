package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	qis_sQLo, qis_sQHi       = 4, 5
	qis_sPoolLo, qis_sPoolHi = 6, 7
	qis_sScLo, qis_sScHi     = 8, 9
	qis_sGMLo, qis_sGMHi     = 10, 11
	qis_sLiveLo, qis_sLiveHi = 12, 13
	qis_sBasePos             = 14
	qis_sT                   = 15
	qis_sNBlocks             = 16
	qis_sStride              = 17
	qis_sRingBlocks          = 18

	qis_sWgX         = 2
	qis_sWaveID      = 3
	qis_sMinBlk      = 20
	qis_sWinBlocks   = 21
	qis_sNGroups     = 22
	qis_sNWgTiles    = 23
	qis_sEffStride   = 24
	qis_sTile        = 25
	qis_sWaveGrp     = 26
	qis_sNextTile    = 27
	qis_sNextWaveGrp = 28
	qis_sHasNext     = 29
	qis_sTmp0        = 30
	qis_sTmp1        = 31
	qis_sTmp2        = 32
	qis_sSaveExec    = 33
	qis_sUseRing     = 34
	qis_sClampHi     = 35
	qis_sTI          = 36
	qis_sCurWaveGrp  = 37
	qis_sRingPow2    = 38
	qis_sRingMask    = 39
	qis_sTotalQ      = 40
	qis_sIdx         = 41
	qis_sOutOff      = 42
	qis_s144         = 43

	qis_vQ         = 0
	qis_vQSc       = 32
	qis_vPrefK     = 36
	qis_vCurK      = 44
	qis_vPrefKSc   = 52
	qis_vCurKSc    = 53
	qis_vNextValid = 55
	qis_vOut       = 56
	qis_vGm        = 60
	qis_vSum       = 61
	qis_vDf        = 62
	qis_vDot       = 63
	qis_vKByteOff  = 64
	qis_vKScOff    = 65
	qis_vLane      = 66
	qis_vChunk     = 67
	qis_vBlkInWave = 68
	qis_vZero      = 69
	qis_vT0        = 70
	qis_vT1        = 71
	qis_vT2        = 72
	qis_vT3        = 73
	qis_vLid       = 74
	qis_vQChunkOff = 75
	qis_vQScOff    = qis_vZero

	qis_ldsQBase uint16 = 0
)

func emitQISSetup(a *rdna4.Asm) {
	a.VMovB32(qis_vLid, rdna4.VReg(0))
	a.SMovB32(qis_sWgX, rdna4.RegTTmp9)
	a.SLoadB256(qis_sQLo, 0, 0x00)
	a.SLoadB256(qis_sLiveLo, 0, 0x20)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(qis_sT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SOrB32(qis_sTmp0, qis_sLiveLo, qis_sLiveHi)
	a.SCmpEqU32(qis_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_live_bp")
	a.SLoadB32(qis_sBasePos, qis_sLiveLo, 0)
	a.SWaitKMCnt(0)
	a.SAddCoU32(qis_sNBlocks, qis_sBasePos, qis_sT)
	a.SLshrB32(qis_sNBlocks, qis_sNBlocks, rdna4.SImm(2))
	a.Label("no_live_bp")

	a.SCmpGtU32(qis_sRingBlocks, rdna4.SImm(0))
	a.SCSelectB32(qis_sUseRing, rdna4.SImm(1), rdna4.SImm(0))
	a.SSubCoU32(qis_sRingMask, qis_sRingBlocks, rdna4.SImm(1))
	a.SAndB32(qis_sTmp0, qis_sRingBlocks, qis_sRingMask)
	a.SCmpEqU32(qis_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(qis_sRingPow2, rdna4.SImm(1), rdna4.SImm(0))

	a.SMovB32(qis_sMinBlk, rdna4.SImm(0))
	a.SCmpEqU32(qis_sUseRing, rdna4.SImm(0))
	a.SCBranchSCC1("win_calc")
	a.SLshlB32(qis_sTmp0, qis_sRingBlocks, rdna4.SImm(2))
	a.SAddCoU32(qis_sTmp1, qis_sBasePos, qis_sT)
	a.SCmpGtU32(qis_sTmp1, qis_sTmp0)
	a.SCBranchSCC0("win_calc")
	a.SSubCoU32(qis_sTmp2, qis_sTmp1, qis_sTmp0)
	a.SAddCoU32(qis_sTmp2, qis_sTmp2, rdna4.SImm(3))
	a.SLshrB32(qis_sMinBlk, qis_sTmp2, rdna4.SImm(2))

	a.Label("win_calc")
	a.SCmpGtU32(qis_sNBlocks, qis_sMinBlk)
	a.SCBranchSCC0("early_exit")
	a.SSubCoU32(qis_sWinBlocks, qis_sNBlocks, qis_sMinBlk)
	a.SAddCoU32(qis_sTmp0, qis_sWinBlocks, rdna4.SImm(7))
	a.SLshrB32(qis_sNGroups, qis_sTmp0, rdna4.SImm(3))
	a.SAddCoU32(qis_sTmp0, qis_sNGroups, rdna4.SImm(7))
	a.SLshrB32(qis_sNWgTiles, qis_sTmp0, rdna4.SImm(3))

	a.SCmpGeU32(qis_sWgX, qis_sNWgTiles)
	a.SCBranchSCC1("early_exit")

	a.SMovB32(qis_sEffStride, qis_sStride)
	a.SCmpEqU32(qis_sStride, rdna4.SImm(0))
	a.SCBranchSCC0("have_stride")
	a.SMovB32Lit(qis_sEffStride, 512)
	a.Label("have_stride")

	a.SMovB32Lit(qis_sClampHi, 0x477FE000)
	a.SMovB32Lit(qis_s144, 144)

	a.VLshrrevB32(qis_vT0, rdna4.SImm(5), qis_vLid)
	a.VReadFirstLaneB32(qis_sWaveID, qis_vT0)
	a.VAndB32(qis_vLane, rdna4.SImm(31), qis_vLid)
	a.VAndB32(qis_vChunk, rdna4.SImm(3), qis_vLane)
	a.VLshrrevB32(qis_vBlkInWave, rdna4.SImm(2), qis_vLane)
	a.VLshlrevB32(qis_vQChunkOff, rdna4.SImm(5), qis_vChunk)
	a.VLshlrevB32(qis_vQScOff, rdna4.SImm(2), qis_vChunk)
}

func emitQISCalcKAddr(a *rdna4.Asm, sWGGrp, vValidOut uint32, tag string) {
	a.SLshlB32(qis_sTmp0, sWGGrp, rdna4.SImm(3))
	a.VAddNcU32(qis_vT0, qis_sTmp0, qis_vBlkInWave)
	a.VCmpGtU32(qis_sWinBlocks, qis_vT0)
	a.VCndMaskB32E64(vValidOut, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAddNcU32(qis_vT1, qis_sMinBlk, qis_vT0)

	a.SCmpEqU32(qis_sUseRing, rdna4.SImm(0))
	a.SCBranchSCC1(tag + "_nomod")
	a.SCmpEqU32(qis_sRingPow2, rdna4.SImm(0))
	a.SCBranchSCC1(tag + "_genmod")
	a.VAndB32(qis_vT1, qis_sRingMask, qis_vT1)
	a.SBranch(tag + "_nomod")
	a.Label(tag + "_genmod")
	a.VMovB32(qis_vT2, rdna4.VReg(qis_vT1))
	a.VMovB32(qis_vT1, rdna4.SImm(0))
	a.SMovB32(qis_sTmp1, rdna4.SImm(32))
	a.Label(tag + "_modloop")
	a.VLshrrevB32(qis_vT3, rdna4.SImm(31), qis_vT2)
	a.VLshlrevB32(qis_vT2, rdna4.SImm(1), qis_vT2)
	a.VLshlrevB32(qis_vT1, rdna4.SImm(1), qis_vT1)
	a.VOrB32(qis_vT1, rdna4.VReg(qis_vT1), qis_vT3)
	a.VCmpLeU32(qis_sRingBlocks, qis_vT1)
	a.SAndSaveExecB32(qis_sSaveExec, rdna4.RegVccLo)
	a.VSubRevNcU32(qis_vT1, qis_sRingBlocks, qis_vT1)
	a.SMovB32(rdna4.RegExecLo, qis_sSaveExec)
	a.SSubCoU32(qis_sTmp1, qis_sTmp1, rdna4.SImm(1))
	a.SCmpGtU32(qis_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC1(tag + "_modloop")

	a.Label(tag + "_nomod")
	a.VAndB32(qis_vT1, rdna4.VReg(vValidOut), qis_vT1)
	a.VMulLoU32(qis_vT1, rdna4.VReg(qis_vT1), qis_s144)
	a.VAddNcU32(qis_vKByteOff, rdna4.VReg(qis_vT1), qis_vQChunkOff)
	a.VAddNcU32Lit(qis_vKScOff, 128, qis_vT1)
}

func emitQISLoadK(a *rdna4.Asm) {
	a.SClause(2)
	a.GlobalLoadB128Ex(qis_vPrefK+0, qis_vKByteOff, qis_sPoolLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(qis_vPrefK+4, qis_vKByteOff, qis_sPoolLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(qis_vPrefKSc, qis_vKScOff, qis_sPoolLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
}

func emitQISScoreHead(a *rdna4.Asm, qBase, qScReg uint32, first bool) {
	a.VDot4I32I8(qis_vDot, rdna4.VReg(qBase+0), rdna4.VReg(qis_vCurK+0), rdna4.SImm(0))
	for k := uint32(1); k < 8; k++ {
		a.VDot4I32I8(qis_vDot, rdna4.VReg(qBase+k), rdna4.VReg(qis_vCurK+k), rdna4.VReg(qis_vDot))
	}
	a.VCvtF32I32(qis_vDf, rdna4.VReg(qis_vDot))
	a.VMulF32(qis_vDf, rdna4.VReg(qScReg), qis_vDf)
	a.VAddF32DPP(qis_vDf, qis_vDf, qis_vDf, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(qis_vDf, qis_vDf, qis_vDf, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32(qis_vDf, rdna4.SImm(0), qis_vDf)
	if first {
		a.VMovB32(qis_vSum, rdna4.VReg(qis_vDf))
	} else {
		a.VAddF32(qis_vSum, rdna4.VReg(qis_vSum), qis_vDf)
	}
}

func emitQISReduceAndStore(a *rdna4.Asm, sTIVal, sWGGrp uint32, tag string) {
	a.VMulF32(qis_vSum, rdna4.VReg(qis_vSum), qis_vCurKSc)
	a.VMaxNumF32(qis_vSum, rdna4.SImm(0), qis_vSum)
	a.VMinNumF32(qis_vSum, qis_sClampHi, qis_vSum)

	a.DSSwizzleB32(qis_vT0, qis_vSum, 0x101F)
	a.SWaitDSCnt(0)
	a.VMaxNumF32(qis_vGm, rdna4.VReg(qis_vSum), qis_vT0)
	a.VCvtPkRtzF16F32(qis_vOut+0, rdna4.VReg(qis_vSum), qis_vT0)

	a.DSSwizzleB32(qis_vT0, qis_vGm, 0x201F)
	a.DSSwizzleB32(qis_vOut+1, qis_vOut+0, 0x201F)
	a.SWaitDSCnt(0)
	a.VMaxNumF32(qis_vGm, rdna4.VReg(qis_vGm), qis_vT0)

	a.VPermLaneX16B32(qis_vT0, qis_vGm, rdna4.SImm(0), rdna4.SImm(0))
	a.VMaxNumF32(qis_vGm, rdna4.VReg(qis_vGm), qis_vT0)
	a.VPermLaneX16B32(qis_vOut+2, qis_vOut+0, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(qis_vOut+3, qis_vOut+1, rdna4.SImm(0), rdna4.SImm(0))

	skipLbl := "skip_st_" + tag
	a.SCmpLtU32(sWGGrp, qis_sNGroups)
	a.SCBranchSCC0(skipLbl)
	a.SMulI32(qis_sOutOff, sTIVal, qis_sNGroups)
	a.SAddCoU32(qis_sOutOff, qis_sOutOff, sWGGrp)
	a.SLshlB32(qis_sTmp0, qis_sOutOff, rdna4.SImm(2))
	a.SLshlB32(qis_sTmp1, qis_sOutOff, rdna4.SImm(4))

	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(qis_vT0, qis_sTmp0)
	a.GlobalStoreB32(qis_vT0, qis_vGm, qis_sGMLo, 0)
	a.VMovB32(qis_vT1, qis_sTmp1)
	a.GlobalStoreB128(qis_vT1, qis_vOut, qis_sScLo, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label(skipLbl)
}

func emitQISPathT1(a *rdna4.Asm) {
	a.SCmpEqU32(qis_sT, rdna4.SImm(1))
	a.SCBranchSCC0("path_t_gt1")

	for h := range uint32(4) {
		off := int32(h * 144)
		a.SClause(2)
		a.GlobalLoadB128(qis_vQ+h*8+0, qis_vQChunkOff, qis_sQLo, off+0)
		a.GlobalLoadB128(qis_vQ+h*8+4, qis_vQChunkOff, qis_sQLo, off+16)
		a.GlobalLoadB32(qis_vQSc+h, qis_vQScOff, qis_sQLo, off+128)
	}
	a.SMovB32(qis_sTile, qis_sWgX)
	a.SLshlB32(qis_sWaveGrp, qis_sTile, rdna4.SImm(3))
	a.SAddCoU32(qis_sWaveGrp, qis_sWaveGrp, qis_sWaveID)
	emitQISCalcKAddr(a, qis_sWaveGrp, qis_vNextValid, "t1p")
	emitQISLoadK(a)
	a.SWaitLoadCnt(0)

	a.Label("t1_loop")
	for i := range uint32(8) {
		a.VMovB32(qis_vCurK+i, rdna4.VReg(qis_vPrefK+i))
	}
	a.VAndB32(qis_vCurKSc, rdna4.VReg(qis_vNextValid), qis_vPrefKSc)
	a.SMovB32(qis_sCurWaveGrp, qis_sWaveGrp)

	a.SAddCoU32(qis_sNextTile, qis_sTile, qis_sEffStride)
	a.SCmpLtU32(qis_sNextTile, qis_sNWgTiles)
	a.SCSelectB32(qis_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("t1_nopref")
	a.SLshlB32(qis_sNextWaveGrp, qis_sNextTile, rdna4.SImm(3))
	a.SAddCoU32(qis_sNextWaveGrp, qis_sNextWaveGrp, qis_sWaveID)
	emitQISCalcKAddr(a, qis_sNextWaveGrp, qis_vNextValid, "t1n")
	emitQISLoadK(a)
	a.Label("t1_nopref")

	emitQISScoreHead(a, qis_vQ+0, qis_vQSc+0, true)
	emitQISScoreHead(a, qis_vQ+8, qis_vQSc+1, false)
	emitQISScoreHead(a, qis_vQ+16, qis_vQSc+2, false)
	emitQISScoreHead(a, qis_vQ+24, qis_vQSc+3, false)
	a.SMovB32(qis_sTI, rdna4.SImm(0))
	emitQISReduceAndStore(a, qis_sTI, qis_sCurWaveGrp, "t1")

	a.SCmpEqU32(qis_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("all_done")
	a.SMovB32(qis_sTile, qis_sNextTile)
	a.SMovB32(qis_sWaveGrp, qis_sNextWaveGrp)
	a.SWaitLoadCnt(0)
	a.SBranch("t1_loop")
}

func emitQISPathTMulti(a *rdna4.Asm) {
	a.Label("path_t_gt1")
	a.SMulI32Lit(qis_sTotalQ, qis_sT, 144)
	a.SMovB32(qis_sIdx, rdna4.SImm(0))
	a.Label("q_ld_loop")
	a.VAddNcU32(qis_vT0, qis_sIdx, qis_vLid)
	a.VCmpGtU32(qis_sTotalQ, qis_vT0)
	a.SAndSaveExecB32(qis_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("q_ld_skip")
	a.VLshlrevB32(qis_vT1, rdna4.SImm(2), qis_vT0)
	a.GlobalLoadB32(qis_vT2, qis_vT1, qis_sQLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB32(qis_vT1, qis_vT2, qis_ldsQBase)
	a.Label("q_ld_skip")
	a.SMovB32(rdna4.RegExecLo, qis_sSaveExec)
	a.SAddCoU32Lit(qis_sIdx, qis_sIdx, 256)
	a.SCmpLtU32(qis_sIdx, qis_sTotalQ)
	a.SCBranchSCC1("q_ld_loop")

	a.SMovB32(qis_sTile, qis_sWgX)
	a.SLshlB32(qis_sWaveGrp, qis_sTile, rdna4.SImm(3))
	a.SAddCoU32(qis_sWaveGrp, qis_sWaveGrp, qis_sWaveID)
	emitQISCalcKAddr(a, qis_sWaveGrp, qis_vNextValid, "tnp")
	emitQISLoadK(a)

	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SWaitLoadCnt(0)

	a.Label("tn_loop")
	for i := range uint32(8) {
		a.VMovB32(qis_vCurK+i, rdna4.VReg(qis_vPrefK+i))
	}
	a.VAndB32(qis_vCurKSc, rdna4.VReg(qis_vNextValid), qis_vPrefKSc)
	a.SMovB32(qis_sCurWaveGrp, qis_sWaveGrp)

	a.SAddCoU32(qis_sNextTile, qis_sTile, qis_sEffStride)
	a.SCmpLtU32(qis_sNextTile, qis_sNWgTiles)
	a.SCSelectB32(qis_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("tn_nopref")
	a.SLshlB32(qis_sNextWaveGrp, qis_sNextTile, rdna4.SImm(3))
	a.SAddCoU32(qis_sNextWaveGrp, qis_sNextWaveGrp, qis_sWaveID)
	emitQISCalcKAddr(a, qis_sNextWaveGrp, qis_vNextValid, "tnn")
	emitQISLoadK(a)
	a.Label("tn_nopref")

	a.SMovB32(qis_sTI, rdna4.SImm(0))
	a.Label("tn_tok_loop")
	a.SMulI32Lit(qis_sTmp0, qis_sTI, 4*144)
	a.VAddNcU32(qis_vT0, qis_sTmp0, qis_vQChunkOff)
	a.VAddNcU32(qis_vT1, qis_sTmp0, qis_vQScOff)
	for h := range uint32(4) {
		off := qis_ldsQBase + uint16(h*144)
		a.SClause(2)
		a.DSLoadB128(qis_vQ+h*8+0, qis_vT0, off+0)
		a.DSLoadB128(qis_vQ+h*8+4, qis_vT0, off+16)
		a.DSLoadB32(qis_vQSc+h, qis_vT1, off+128)
	}
	a.SWaitDSCnt(0)
	emitQISScoreHead(a, qis_vQ+0, qis_vQSc+0, true)
	emitQISScoreHead(a, qis_vQ+8, qis_vQSc+1, false)
	emitQISScoreHead(a, qis_vQ+16, qis_vQSc+2, false)
	emitQISScoreHead(a, qis_vQ+24, qis_vQSc+3, false)
	emitQISReduceAndStore(a, qis_sTI, qis_sCurWaveGrp, "tn")

	a.SAddCoU32(qis_sTI, qis_sTI, rdna4.SImm(1))
	a.SCmpLtU32(qis_sTI, qis_sT)
	a.SCBranchSCC1("tn_tok_loop")

	a.SCmpEqU32(qis_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("all_done")
	a.SMovB32(qis_sTile, qis_sNextTile)
	a.SMovB32(qis_sWaveGrp, qis_sNextWaveGrp)
	a.SWaitLoadCnt(0)
	a.SBranch("tn_loop")
}

// BuildQSADecodeScorerSDotRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSADecodeScorerSDot (symmetric-S8 Q x S8 K Decode QSA block scorer using v_dot4_i32_i8).
//
// ABI: QSADecodeScorerS8PushConst (64 B), Grid = (512, 1, 1), localX = 256 (8 waves/WG).
func BuildQSADecodeScorerSDotRawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitQISSetup(a)
	emitQISPathT1(a)
	emitQISPathTMulti(a)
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
