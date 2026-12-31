package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	bm_sBlkLocal, bm_sKvh          = 2, 3
	bm_sWinLo, bm_sWinHi           = 4, 5
	bm_sStageLo, bm_sStageHi       = 6, 7
	bm_sMeanLo, bm_sMeanHi         = 8, 9
	bm_sRNLo, bm_sRNHi             = 10, 11
	bm_sRSLo, bm_sRSHi             = 12, 13
	bm_sStartBlk, bm_sStageBase    = 14, 15
	bm_sStageT                     = 16
	bm_sSide, bm_sBlk, bm_sTok0    = 18, 19, 20
	bm_sStageEnd, bm_sHasStage     = 21, 22
	bm_sSubID                      = 23
	bm_sSrcLo, bm_sSrcHi           = 24, 25
	bm_sMeanBLo, bm_sMeanBHi       = 26, 27
	bm_sRNBLo, bm_sRNBHi           = 28, 29
	bm_sTmp0, bm_sTmp1, bm_sTmp2   = 32, 33, 34
	bm_sPermX4Lo, bm_sPermX4Hi     = 36, 37
	bm_sPermX8Lo, bm_sPermX8Hi     = 38, 39
	bm_sRecBase, bm_sMuScale       = 40, 41
	bm_sFInv16, bm_sFInv7          = 42, 43
	bm_sFInv128, bm_sF8, bm_sF15   = 44, 45, 46
	bm_sFMinSc, bm_sFMinSD         = 47, 48
	bm_sSaveExec, bm_sSD0, bm_sSD1 = 49, 50, 51
	bm_sMySD, bm_sRowIdx           = 52, 54

	bm_vD, bm_vSubID, bm_vLane         = 0, 1, 2
	bm_vByteOffD, bm_vF32OffD          = 3, 4
	bm_vSmWOff, bm_vNibOff, bm_vZ      = 5, 6, 7
	bm_vTokBase                        = 8
	bm_vT0, bm_vT1, bm_vT2, bm_vT3     = 24, 25, 26, 27
	bm_vT4, bm_vT5, bm_vT6, bm_vT7     = 28, 29, 30, 31
	bm_vT8, bm_vT9, bm_vT10, bm_vT11   = 32, 33, 34, 35
	bm_vT12, bm_vT13, bm_vT14, bm_vT15 = 36, 37, 38, 39
	bm_vMean, bm_vDeqMu, bm_vNib       = 40, 41, 42
	bm_vP2, bm_vP4, bm_vP8             = 43, 44, 45

	bm_ldsPeak = 0
	bm_ldsSum  = 32
	bm_ldsSq   = 544
)

func emitBlockMeanLoadTokens(a *rdna4.Asm) {
	for i := range uint32(16) {
		lblWin := fmt.Sprintf("bm_ld_win_%d", i)
		lblGo := fmt.Sprintf("bm_ld_go_%d", i)
		a.SAddCoU32(bm_sTmp0, bm_sTok0, rdna4.SImm(i))
		a.SCmpEqU32(bm_sHasStage, rdna4.SImm(0))
		a.SCBranchSCC1(lblWin)
		a.SCmpGeU32(bm_sTmp0, bm_sStageBase)
		a.SCBranchSCC0(lblWin)
		a.SCmpLtU32(bm_sTmp0, bm_sStageEnd)
		a.SCBranchSCC0(lblWin)

		a.SSubCoU32(bm_sTmp1, bm_sTmp0, bm_sStageBase)
		a.SLshlB32(bm_sTmp1, bm_sTmp1, rdna4.SImm(1))
		a.SOrB32(bm_sTmp1, bm_sTmp1, bm_sKvh)
		a.SLshlB32(bm_sTmp1, bm_sTmp1, rdna4.SImm(1))
		a.SOrB32(bm_sTmp1, bm_sTmp1, bm_sSide)
		a.SLshrB32(bm_sTmp2, bm_sTmp1, rdna4.SImm(23))
		a.SLshlB32(bm_sTmp1, bm_sTmp1, rdna4.SImm(9))
		a.SAddCoU32(bm_sSrcLo, bm_sStageLo, bm_sTmp1)
		a.SAddCoCiU32(bm_sSrcHi, bm_sStageHi, bm_sTmp2)
		a.SBranch(lblGo)

		a.Label(lblWin)
		a.SAndB32Lit(bm_sTmp1, bm_sTmp0, 511)
		a.SLshlB32(bm_sTmp1, bm_sTmp1, rdna4.SImm(1))
		a.SOrB32(bm_sTmp1, bm_sTmp1, bm_sKvh)
		a.SLshlB32(bm_sTmp1, bm_sTmp1, rdna4.SImm(1))
		a.SOrB32(bm_sTmp1, bm_sTmp1, bm_sSide)
		a.SLshlB32(bm_sTmp1, bm_sTmp1, rdna4.SImm(9))
		a.SAddCoU32(bm_sSrcLo, bm_sWinLo, bm_sTmp1)
		a.SAddCoCiU32(bm_sSrcHi, bm_sWinHi, rdna4.SImm(0))

		a.Label(lblGo)
		a.GlobalLoadU16(bm_vTokBase+i, bm_vByteOffD, bm_sSrcLo, 0)
	}
	a.SWaitLoadCnt(0)
	for i := range uint32(16) {
		a.VCvtF32F16E64(bm_vTokBase+i, rdna4.VReg(bm_vTokBase+i), false)
	}
}

func emitBlockMeanQuantStore(a *rdna4.Asm) {
	for i := range uint32(8) {
		a.VAddF32(bm_vT0+i, rdna4.VReg(bm_vTokBase+2*i), bm_vTokBase+2*i+1)
	}
	for i := range uint32(4) {
		a.VAddF32(bm_vT0+i, rdna4.VReg(bm_vT0+2*i), bm_vT0+2*i+1)
	}
	a.VAddF32(bm_vT0, rdna4.VReg(bm_vT0), bm_vT1)
	a.VAddF32(bm_vT2, rdna4.VReg(bm_vT2), bm_vT3)
	a.VAddF32(bm_vT0, rdna4.VReg(bm_vT0), bm_vT2)
	a.VMulF32(bm_vMean, bm_sFInv16, bm_vT0)

	a.VMovB32(bm_vT0, rdna4.VReg(bm_vMean))
	a.VMaxNumF32Mod(bm_vT0, rdna4.VReg(bm_vT0), rdna4.VReg(bm_vT0), rdna4.AbsSrc0|rdna4.AbsSrc1)
	emitWave32MaxF32(a, bm_vT0, bm_vT1, wave32PermRegs{bm_sPermX4Lo, bm_sPermX4Hi, bm_sPermX8Lo, bm_sPermX8Hi})
	a.SMovB32(bm_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), bm_vLane)
	a.SAndSaveExecB32(bm_sSaveExec, rdna4.RegVccLo)
	a.DSStoreB32(bm_vSmWOff, bm_vT0, bm_ldsPeak)
	a.SMovB32(rdna4.RegExecLo, bm_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(7)
	for w := range uint32(8) {
		a.DSLoadB32(bm_vT0+w, bm_vZ, uint16(bm_ldsPeak+w*4))
	}
	a.SWaitDSCnt(0)
	for w := uint32(1); w < 8; w++ {
		a.VMaxNumF32(bm_vT0, rdna4.VReg(bm_vT0), bm_vT0+w)
	}
	a.VMulF32(bm_vT1, bm_sFInv7, bm_vT0)
	a.VReadFirstLaneB32(bm_sMuScale, bm_vT1)
	a.VMaxNumF32(bm_vT2, bm_sFMinSc, bm_vT1)
	emitExactFDiv32(a, exactFDivArgs{bm_vT3, rdna4.VReg(bm_vMean), bm_vT2, bm_vT4, bm_vT5, bm_vT6})
	a.VRndneF32(bm_vT3, rdna4.VReg(bm_vT3))
	a.VAddF32(bm_vT3, bm_sF8, bm_vT3)
	a.VMed3NumF32(bm_vT3, rdna4.VReg(bm_vT3), rdna4.SImm(0), bm_sF15)
	a.VCvtU32F32(bm_vNib, rdna4.VReg(bm_vT3))
	a.VAndB32(bm_vNib, rdna4.SImm(0xF), bm_vNib)
	a.VCvtF32U32(bm_vT4, rdna4.VReg(bm_vNib))
	a.VSubRevF32(bm_vT4, bm_sF8, bm_vT4)
	a.VMulF32(bm_vDeqMu, bm_sMuScale, bm_vT4)

	a.VMovB32DPP(bm_vT0, bm_vNib, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VLshlrevB32(bm_vT0, rdna4.SImm(4), bm_vT0)
	a.VOrB32(bm_vP2, rdna4.VReg(bm_vNib), bm_vT0)
	a.VMovB32DPP(bm_vT0, bm_vP2, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VLshlrevB32(bm_vT0, rdna4.SImm(8), bm_vT0)
	a.VOrB32(bm_vP4, rdna4.VReg(bm_vP2), bm_vT0)
	a.VPermLane16B32(bm_vT0, bm_vP4, bm_sPermX4Lo, bm_sPermX4Hi)
	a.VLshlrevB32(bm_vT0, rdna4.SImm(16), bm_vT0)
	a.VOrB32(bm_vP8, rdna4.VReg(bm_vP4), bm_vT0)

	a.SLshlB32(bm_sRecBase, bm_sBlk, rdna4.SImm(1))
	a.SOrB32(bm_sRecBase, bm_sRecBase, bm_sKvh)
	a.SMovB32Lit(bm_sTmp2, SealKVMeanU32PerH*4)
	a.SMulI32(bm_sTmp0, bm_sRecBase, bm_sTmp2)
	a.SMulHiU32(bm_sTmp1, bm_sRecBase, bm_sTmp2)
	a.SAddCoU32(bm_sMeanBLo, bm_sMeanLo, bm_sTmp0)
	a.SAddCoCiU32(bm_sMeanBHi, bm_sMeanHi, bm_sTmp1)

	a.SLshlB32(bm_sTmp0, bm_sSide, rdna4.SImm(5))
	a.VLshrrevB32(bm_vNibOff, rdna4.SImm(3), bm_vD)
	a.VAddNcU32(bm_vNibOff, bm_sTmp0, bm_vNibOff)
	a.VLshlrevB32(bm_vNibOff, rdna4.SImm(2), bm_vNibOff)
	a.SMovB32(bm_sSaveExec, rdna4.RegExecLo)
	a.VAndB32(bm_vT0, rdna4.SImm(7), bm_vLane)
	a.VCmpEqU32(rdna4.SImm(0), bm_vT0)
	a.SAndSaveExecB32(bm_sSaveExec, rdna4.RegVccLo)
	a.GlobalStoreB32(bm_vNibOff, bm_vP8, bm_sMeanBLo, 0)
	a.SMovB32(rdna4.RegExecLo, bm_sSaveExec)

	a.SCmpEqU32(bm_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("bm_skip_musc")
	a.SMovB32(bm_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), bm_vD)
	a.SAndSaveExecB32(bm_sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(bm_sTmp0, bm_sSide, rdna4.SImm(2))
	a.SAddCoU32Lit(bm_sTmp0, bm_sTmp0, 64*4)
	a.VMovB32(bm_vT0, bm_sTmp0)
	a.VMovB32(bm_vT1, bm_sMuScale)
	a.GlobalStoreB32(bm_vT0, bm_vT1, bm_sMeanBLo, 0)
	a.SMovB32(rdna4.RegExecLo, bm_sSaveExec)
	a.Label("bm_skip_musc")
}

func emitBlockMeanNormalizeWrite(a *rdna4.Asm) {
	for i := range uint32(16) {
		a.VSubF32(bm_vTokBase+i, rdna4.VReg(bm_vTokBase+i), bm_vDeqMu)
		a.VMovB32(bm_vT0, rdna4.VReg(bm_vTokBase+i))
		a.VMulF32(bm_vT1, rdna4.VReg(bm_vTokBase+i), bm_vTokBase+i)
		emitWave32SumF32(a, bm_vT0, bm_vT2, wave32PermRegs{bm_sPermX4Lo, bm_sPermX4Hi, bm_sPermX8Lo, bm_sPermX8Hi})
		emitWave32SumF32(a, bm_vT1, bm_vT2, wave32PermRegs{bm_sPermX4Lo, bm_sPermX4Hi, bm_sPermX8Lo, bm_sPermX8Hi})
		a.SMovB32(bm_sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), bm_vLane)
		a.SAndSaveExecB32(bm_sSaveExec, rdna4.RegVccLo)
		a.DSStoreB32(bm_vSmWOff, bm_vT0, uint16(bm_ldsSum+i*32))
		a.DSStoreB32(bm_vSmWOff, bm_vT1, uint16(bm_ldsSq+i*32))
		a.SMovB32(rdna4.RegExecLo, bm_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	for i := range uint32(16) {
		a.SClause(15)
		for w := range uint32(8) {
			a.DSLoadB32(bm_vT0+w, bm_vZ, uint16(bm_ldsSum+i*32+w*4))
		}
		for w := range uint32(8) {
			a.DSLoadB32(bm_vT8+w, bm_vZ, uint16(bm_ldsSq+i*32+w*4))
		}
		a.SWaitDSCnt(0)

		a.VAddF32(bm_vT0, rdna4.VReg(bm_vT0), bm_vT1)
		a.VAddF32(bm_vT2, rdna4.VReg(bm_vT2), bm_vT3)
		a.VAddF32(bm_vT0, rdna4.VReg(bm_vT0), bm_vT2)
		a.VAddF32(bm_vT8, rdna4.VReg(bm_vT8), bm_vT9)
		a.VAddF32(bm_vT10, rdna4.VReg(bm_vT10), bm_vT11)
		a.VAddF32(bm_vT8, rdna4.VReg(bm_vT8), bm_vT10)
		a.VMulF32(bm_vT0, bm_sFInv128, bm_vT0)
		a.VMulF32(bm_vT8, bm_sFInv128, bm_vT8)
		a.VMulF32(bm_vT0, rdna4.VReg(bm_vT0), bm_vT0)
		a.VSubF32(bm_vT0, rdna4.VReg(bm_vT8), bm_vT0)
		a.VMaxNumF32(bm_vT0, rdna4.SImm(0), bm_vT0)
		a.VSqrtF32(bm_vT0, rdna4.VReg(bm_vT0))
		a.VMaxNumF32(bm_vT0, bm_sFMinSD, bm_vT0)
		a.VReadFirstLaneB32(bm_sSD0, bm_vT0)

		a.VAddF32(bm_vT4, rdna4.VReg(bm_vT4), bm_vT5)
		a.VAddF32(bm_vT6, rdna4.VReg(bm_vT6), bm_vT7)
		a.VAddF32(bm_vT4, rdna4.VReg(bm_vT4), bm_vT6)
		a.VAddF32(bm_vT12, rdna4.VReg(bm_vT12), bm_vT13)
		a.VAddF32(bm_vT14, rdna4.VReg(bm_vT14), bm_vT15)
		a.VAddF32(bm_vT12, rdna4.VReg(bm_vT12), bm_vT14)
		a.VMulF32(bm_vT4, bm_sFInv128, bm_vT4)
		a.VMulF32(bm_vT12, bm_sFInv128, bm_vT12)
		a.VMulF32(bm_vT4, rdna4.VReg(bm_vT4), bm_vT4)
		a.VSubF32(bm_vT4, rdna4.VReg(bm_vT12), bm_vT4)
		a.VMaxNumF32(bm_vT4, rdna4.SImm(0), bm_vT4)
		a.VSqrtF32(bm_vT4, rdna4.VReg(bm_vT4))
		a.VMaxNumF32(bm_vT4, bm_sFMinSD, bm_vT4)
		a.VReadFirstLaneB32(bm_sSD1, bm_vT4)

		a.SCmpGeU32(bm_sSubID, rdna4.SImm(4))
		a.SCSelectB32(bm_sMySD, bm_sSD1, bm_sSD0)
		a.VMovB32(bm_vT1, bm_sMySD)
		emitExactFDiv32(a, exactFDivArgs{bm_vT2, rdna4.SFltPos2, bm_vT1, bm_vT3, bm_vT4, bm_vT5})
		a.VMulF32(bm_vT2, rdna4.VReg(bm_vTokBase+i), bm_vT2)

		a.SLshlB32(bm_sRowIdx, bm_sBlkLocal, rdna4.SImm(4))
		a.SAddCoU32(bm_sRowIdx, bm_sRowIdx, rdna4.SImm(i))
		a.SLshlB32(bm_sRowIdx, bm_sRowIdx, rdna4.SImm(1))
		a.SOrB32(bm_sRowIdx, bm_sRowIdx, bm_sKvh)
		a.SLshlB32(bm_sRowIdx, bm_sRowIdx, rdna4.SImm(1))
		a.SOrB32(bm_sRowIdx, bm_sRowIdx, bm_sSide)

		a.SLshrB32(bm_sTmp1, bm_sRowIdx, rdna4.SImm(22))
		a.SLshlB32(bm_sTmp0, bm_sRowIdx, rdna4.SImm(10))
		a.SAddCoU32(bm_sRNBLo, bm_sRNLo, bm_sTmp0)
		a.SAddCoCiU32(bm_sRNBHi, bm_sRNHi, bm_sTmp1)
		a.GlobalStoreB32(bm_vF32OffD, bm_vT2, bm_sRNBLo, 0)

		a.SCmpEqU32(bm_sSubID, rdna4.SImm(0))
		a.SCBranchSCC0(fmt.Sprintf("bm_skip_sc_%d", i))
		a.SMovB32(bm_sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), bm_vD)
		a.SAndSaveExecB32(bm_sSaveExec, rdna4.RegVccLo)
		a.VMovB32(bm_vT0, bm_sSD0)
		a.VMovB32(bm_vT1, bm_sSD1)
		a.VMulF32(bm_vT0, rdna4.SFltPos05, bm_vT0)
		a.VMulF32(bm_vT1, rdna4.SFltPos05, bm_vT1)
		a.VCvtF16F32E64(bm_vT0, rdna4.VReg(bm_vT0))
		a.VCvtF16F32E64(bm_vT1, rdna4.VReg(bm_vT1))
		a.VPackB32F16(bm_vT0, rdna4.VReg(bm_vT0), rdna4.VReg(bm_vT1))
		a.SLshlB32(bm_sTmp0, bm_sRowIdx, rdna4.SImm(2))
		a.VMovB32(bm_vT1, bm_sTmp0)
		a.GlobalStoreB32(bm_vT1, bm_vT0, bm_sRSLo, 0)
		a.SMovB32(rdna4.RegExecLo, bm_sSaveExec)
		a.Label(fmt.Sprintf("bm_skip_sc_%d", i))
	}
}

// BuildSealKVBlockMeanRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for SealKVBlockMean (INT4 Block-Mean Subtraction + per-128-half std normalization).
// Grid = (numBlocks, 2 kvh, 2 sides [0=K, 1=V]), localX = 256.
// Uses SealKVBlockMeanPushConst (56 bytes).
func BuildSealKVBlockMeanRawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.VMovB32(bm_vD, rdna4.VReg(0))
	a.VMovB32(bm_vZ, rdna4.SImm(0))
	a.SMovB32(bm_sBlkLocal, rdna4.RegTTmp9)
	a.SAndB32Lit(bm_sKvh, rdna4.RegTTmp7, 0xFFFF)
	a.SLshrB32(bm_sSide, rdna4.RegTTmp7, rdna4.SImm(16))

	a.SLoadB256(bm_sWinLo, 0, 0x00)
	a.SLoadB128(bm_sRSLo, 0, 0x20)
	a.SLoadB64(bm_sStageT, 0, 0x30)

	a.VLshrrevB32(bm_vSubID, rdna4.SImm(5), bm_vD)
	a.VAndB32(bm_vLane, rdna4.SImm(31), bm_vD)
	a.VLshlrevB32(bm_vByteOffD, rdna4.SImm(1), bm_vD)
	a.VLshlrevB32(bm_vF32OffD, rdna4.SImm(2), bm_vD)
	a.VLshlrevB32(bm_vSmWOff, rdna4.SImm(2), bm_vSubID)
	a.VReadFirstLaneB32(bm_sSubID, bm_vSubID)

	a.SMovB32Lit(bm_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(bm_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(bm_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(bm_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(bm_sFInv16, math.Float32bits(1.0/16.0))
	a.SMovB32Lit(bm_sFInv7, math.Float32bits(1.0/7.0))
	a.SMovB32Lit(bm_sFInv128, math.Float32bits(1.0/128.0))
	a.SMovB32Lit(bm_sF8, math.Float32bits(8.0))
	a.SMovB32Lit(bm_sF15, math.Float32bits(15.0))
	a.SMovB32Lit(bm_sFMinSc, math.Float32bits(1e-30))
	a.SMovB32Lit(bm_sFMinSD, math.Float32bits(1e-12))
	a.SWaitKMCnt(0)

	a.SAddCoU32(bm_sBlk, bm_sStartBlk, bm_sBlkLocal)
	a.SLshlB32(bm_sTok0, bm_sBlk, rdna4.SImm(4))
	a.SOrB32(bm_sHasStage, bm_sStageLo, bm_sStageHi)
	a.SAddCoU32(bm_sStageEnd, bm_sStageBase, bm_sStageT)

	emitBlockMeanLoadTokens(a)
	emitBlockMeanQuantStore(a)
	emitBlockMeanNormalizeWrite(a)

	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildSealKVBlockMeanRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "sealkv_block_mean",
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   64,
		LDSBytes:    1056,
		MaxWGSize:   256,
		KernargSize: 56,
		EnableWGIdY: true,
		EnableWGIdZ: true,
		WGPModeZero: true,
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
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(sealkv_block_mean): %v", err))
	}
	return spec
}
