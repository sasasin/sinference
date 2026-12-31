package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	sp_sWg, sp_sTok               = 2, 3
	sp_sQFullLo, sp_sQFullHi      = 4, 5
	sp_sKInLo, sp_sKInHi          = 6, 7
	sp_sVInLo, sp_sVInHi          = 8, 9
	sp_sQNormLo, sp_sQNormHi      = 10, 11
	sp_sKNormLo, sp_sKNormHi      = 12, 13
	sp_sSinkLo, sp_sSinkHi        = 14, 15
	sp_sWinLo, sp_sWinHi          = 16, 17
	sp_sStageLo, sp_sStageHi      = 18, 19
	sp_sInvFreqLo, sp_sInvFreqHi  = 20, 21
	sp_sPos3DLo, sp_sPos3DHi      = 22, 23
	sp_sBasePosPC, sp_sT          = 24, 25
	sp_sMScalePC, sp_sFlags       = 26, 27
	sp_sBasePosPtrLo, sp_sBasePPH = 28, 29
	sp_sSubID, sp_sH              = 30, 31
	sp_sBasePos, sp_sPos          = 32, 33
	sp_sMScale, sp_sRotQ          = 34, 35
	sp_sHasStage, sp_sIsSink      = 36, 37
	sp_sWriteWin, sp_sWinSlot     = 38, 39
	sp_sTmp0, sp_sTmp1, sp_sTmp2  = 40, 41, 42
	sp_sSaveExec, sp_sSaveExec2   = 43, 44
	sp_sKvh                       = 45
	sp_sRowLo, sp_sRowHi          = 46, 47
	sp_sPermX4Lo, sp_sPermX4Hi    = 48, 49
	sp_sPermX8Lo, sp_sPermX8Hi    = 50, 51
	sp_sDstLo, sp_sDstHi          = 52, 53
	sp_sPtrLo, sp_sPtrHi          = 54, 55
	sp_sInv256, sp_sEps           = 56, 57
	sp_sInv2Pi, sp_sF1            = 58, 59
	sp_sFInv16                    = 60

	sp_vLid, sp_vSubID, sp_vLane = 0, 1, 2
	sp_vLane4, sp_vZero          = 3, 4
	sp_vCos, sp_vSin, sp_vFreq   = 5, 6, 7
	sp_vInvRMS, sp_vHalfLane4    = 8, 9
	sp_vVBase, sp_vWBase         = 10, 18
	sp_vT0, sp_vT1               = 26, 27
	sp_vT2, sp_vT3               = 28, 29
)

func emitSealPrepFreqAndRoPE(a *rdna4.Asm) {
	a.SMovB32(sp_sBasePos, sp_sBasePosPC)
	a.SOrB32(sp_sTmp0, sp_sBasePosPtrLo, sp_sBasePPH)
	a.SCmpEqU32(sp_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("prep_basepos_done")
	a.GlobalLoadB32(sp_vT0, sp_vZero, sp_sBasePosPtrLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sp_sBasePos, sp_vT0)
	a.Label("prep_basepos_done")

	a.SAddCoU32(sp_sPos, sp_sBasePos, sp_sTok)
	a.SOrB32(sp_sHasStage, sp_sStageLo, sp_sStageHi)
	a.SAndB32(sp_sRotQ, sp_sFlags, rdna4.SImm(1))

	a.VCmpLtF32E64(sp_sTmp0, rdna4.SImm(0), sp_sMScalePC)
	a.SMovB32(sp_sMScale, sp_sF1)
	a.SCmpEqU32(sp_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sp_sMScale, sp_sF1, sp_sMScalePC)

	a.SOrB32(sp_sTmp0, sp_sInvFreqLo, sp_sInvFreqHi)
	a.SCmpEqU32(sp_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("prep_freq_fb")
	a.GlobalLoadB32(sp_vFreq, sp_vLane4, sp_sInvFreqLo, 0)
	a.SWaitLoadCnt(0)
	a.SBranch("prep_freq_done")
	a.Label("prep_freq_fb")
	a.VCvtF32U32(sp_vT0, rdna4.VReg(sp_vLane))
	a.VMulF32Lit(sp_vT0, math.Float32bits(float32(math.Log(1e7)*(-2.0/64.0))), sp_vT0)
	a.VMulF32Lit(sp_vT0, math.Float32bits(float32(math.Log2E)), sp_vT0)
	a.VExpF32(sp_vFreq, rdna4.VReg(sp_vT0))
	a.Label("prep_freq_done")

	a.VMovB32(sp_vT0, sp_sPos)
	a.SOrB32(sp_sTmp0, sp_sPos3DLo, sp_sPos3DHi)
	a.SCmpEqU32(sp_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("prep_pos3d_done")
	a.VMulU32U24(sp_vT1, rdna4.SImm(11), sp_vLane)
	a.VLshrrevB32(sp_vT1, rdna4.SImm(5), sp_vT1)
	a.VMulU32U24(sp_vT2, rdna4.SImm(3), sp_vT1)
	a.VSubNcU32(sp_vT1, rdna4.VReg(sp_vLane), sp_vT2)
	a.SMulI32Lit(sp_sTmp0, sp_sTok, 3)
	a.VAddNcU32(sp_vT1, sp_sTmp0, sp_vT1)
	a.VLshlrevB32(sp_vT1, rdna4.SImm(2), sp_vT1)
	a.GlobalLoadB32(sp_vT0, sp_vT1, sp_sPos3DLo, 0)
	a.SWaitLoadCnt(0)
	a.Label("prep_pos3d_done")

	a.VCvtF32U32(sp_vT0, rdna4.VReg(sp_vT0))
	a.VMulF32(sp_vT1, rdna4.VReg(sp_vT0), sp_vFreq)
	a.VMulF32(sp_vT2, sp_sInv2Pi, sp_vT1)
	a.VRndneF32(sp_vT2, rdna4.VReg(sp_vT2))
	a.SMovB32Lit(sp_sTmp0, math.Float32bits(float32(-6.25)))
	a.VFmaF32(sp_vT1, rdna4.VReg(sp_vT2), sp_sTmp0, rdna4.VReg(sp_vT1))
	a.SMovB32Lit(sp_sTmp0, math.Float32bits(float32(-0.033203125)))
	a.VFmaF32(sp_vT1, rdna4.VReg(sp_vT2), sp_sTmp0, rdna4.VReg(sp_vT1))
	a.SMovB32Lit(sp_sTmp0, math.Float32bits(float32(-(2.0*math.Pi - 6.25 - 0.033203125))))
	a.VFmaF32(sp_vT1, rdna4.VReg(sp_vT2), sp_sTmp0, rdna4.VReg(sp_vT1))
	a.VMulF32(sp_vT1, sp_sInv2Pi, sp_vT1)
	a.VCosF32(sp_vCos, rdna4.VReg(sp_vT1))
	a.VSinF32(sp_vSin, rdna4.VReg(sp_vT1))
	a.VMulF32(sp_vCos, sp_sMScale, sp_vCos)
	a.VMulF32(sp_vSin, sp_sMScale, sp_vSin)
}

func emitSealPrepRHTFwd(a *rdna4.Asm) {
	for _, base := range []uint32{0, 2, 4, 6} {
		a.VDualAddSubF32(sp_vWBase+base, rdna4.VReg(sp_vVBase+base), sp_vVBase+base+1, sp_vWBase+base+1, rdna4.VReg(sp_vVBase+base), sp_vVBase+base+1)
	}
	for _, base := range []uint32{0, 4} {
		a.VDualAddF32(sp_vVBase+base+0, rdna4.VReg(sp_vWBase+base+0), sp_vWBase+base+2, sp_vVBase+base+1, rdna4.VReg(sp_vWBase+base+1), sp_vWBase+base+3)
		a.VDualSubF32(sp_vVBase+base+2, rdna4.VReg(sp_vWBase+base+0), sp_vWBase+base+2, sp_vVBase+base+3, rdna4.VReg(sp_vWBase+base+1), sp_vWBase+base+3)
	}
	for b := range uint32(5) {
		mask := uint32(1) << b
		a.VAndB32(sp_vT0, rdna4.SImm(mask), sp_vLane)
		a.VCmpNeU32(rdna4.SImm(0), sp_vT0)
		a.SMovB32(sp_sSaveExec2, rdna4.RegVccLo)
		for j := range uint32(8) {
			switch b {
			case 0:
				a.VMovB32DPP(sp_vWBase+j, sp_vVBase+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
			case 1:
				a.VMovB32DPP(sp_vWBase+j, sp_vVBase+j, rdna4.DPPQuadPerm(2, 3, 0, 1))
			case 2:
				a.VPermLane16B32(sp_vWBase+j, sp_vVBase+j, sp_sPermX4Lo, sp_sPermX4Hi)
			case 3:
				a.VPermLane16B32(sp_vWBase+j, sp_vVBase+j, sp_sPermX8Lo, sp_sPermX8Hi)
			case 4:
				a.VPermLaneX16B32(sp_vWBase+j, sp_vVBase+j, sp_sPermX8Hi, sp_sPermX8Lo)
			}
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualAddSubF32(sp_vT0, rdna4.VReg(sp_vWBase+j), sp_vVBase+j, sp_vT1, rdna4.VReg(sp_vWBase+j), sp_vVBase+j)
			a.VDualAddSubF32(sp_vT2, rdna4.VReg(sp_vWBase+j+1), sp_vVBase+j+1, sp_vT3, rdna4.VReg(sp_vWBase+j+1), sp_vVBase+j+1)
			a.VCndMaskB32E64(sp_vVBase+j, rdna4.VReg(sp_vT0), rdna4.VReg(sp_vT1), sp_sSaveExec2)
			a.VCndMaskB32E64(sp_vVBase+j+1, rdna4.VReg(sp_vT2), rdna4.VReg(sp_vT3), sp_sSaveExec2)
		}
	}
	for j := uint32(0); j < 4; j += 2 {
		a.VDualAddF32(sp_vWBase+j, rdna4.VReg(sp_vVBase+j), sp_vVBase+j+4, sp_vWBase+j+1, rdna4.VReg(sp_vVBase+j+1), sp_vVBase+j+5)
		a.VDualSubF32(sp_vWBase+j+4, rdna4.VReg(sp_vVBase+j), sp_vVBase+j+4, sp_vWBase+j+5, rdna4.VReg(sp_vVBase+j+1), sp_vVBase+j+5)
	}
	for j := uint32(0); j < 8; j += 2 {
		a.VDualMulF32(sp_vVBase+j, sp_sFInv16, sp_vWBase+j, sp_vVBase+j+1, sp_sFInv16, sp_vWBase+j+1)
	}
	for j := range uint32(8) {
		a.SMovB32Lit(sp_sTmp0, sealSignMask[j])
		a.VMovB32(sp_vT0, sp_sTmp0)
		a.VLshrrevB32(sp_vT0, rdna4.VReg(sp_vLane), sp_vT0)
		a.VAndB32(sp_vT0, rdna4.SImm(1), sp_vT0)
		a.VLshlrevB32(sp_vT0, rdna4.SImm(31), sp_vT0)
		a.VXorB32(sp_vVBase+j, rdna4.VReg(sp_vT0), sp_vVBase+j)
	}
}

func emitSealPrepNormRoPE(a *rdna4.Asm) {
	a.VDualMulF32(sp_vT0, rdna4.VReg(sp_vVBase+0), sp_vVBase+0, sp_vT1, rdna4.VReg(sp_vVBase+1), sp_vVBase+1)
	a.VDualMulF32(sp_vT2, rdna4.VReg(sp_vVBase+2), sp_vVBase+2, sp_vT3, rdna4.VReg(sp_vVBase+3), sp_vVBase+3)
	a.VDualFmacF32(sp_vT0, rdna4.VReg(sp_vVBase+4), sp_vVBase+4, sp_vT1, rdna4.VReg(sp_vVBase+5), sp_vVBase+5)
	a.VDualFmacF32(sp_vT2, rdna4.VReg(sp_vVBase+6), sp_vVBase+6, sp_vT3, rdna4.VReg(sp_vVBase+7), sp_vVBase+7)
	a.VDualAddF32(sp_vT0, rdna4.VReg(sp_vT0), sp_vT1, sp_vT1, rdna4.VReg(sp_vT2), sp_vT3)
	a.VAddF32(sp_vT0, rdna4.VReg(sp_vT0), sp_vT1)
	rdna4.EmitWave32ReduceSumF32(a, sp_vT0, sp_vT1)
	a.VFmaF32(sp_vT0, rdna4.VReg(sp_vT0), sp_sInv256, sp_sEps)
	a.VSqrtF32(sp_vT0, rdna4.VReg(sp_vT0))
	emitExactFDiv32(a, exactFDivArgs{sp_vInvRMS, sp_sF1, sp_vT0, sp_vT1, sp_vT2, sp_vT3})
	for j := uint32(0); j < 8; j += 2 {
		a.VDualMulF32(sp_vVBase+j, rdna4.VReg(sp_vVBase+j), sp_vWBase+j, sp_vVBase+j+1, rdna4.VReg(sp_vVBase+j+1), sp_vWBase+j+1)
	}
	for j := uint32(0); j < 8; j += 2 {
		a.VDualMulF32(sp_vVBase+j, rdna4.VReg(sp_vVBase+j), sp_vInvRMS, sp_vVBase+j+1, rdna4.VReg(sp_vVBase+j+1), sp_vInvRMS)
	}
	a.VDualMulF32(sp_vT0, rdna4.VReg(sp_vVBase+0), sp_vCos, sp_vT1, rdna4.VReg(sp_vVBase+1), sp_vSin)
	a.VDualMulF32(sp_vT2, rdna4.VReg(sp_vVBase+0), sp_vSin, sp_vT3, rdna4.VReg(sp_vVBase+1), sp_vCos)
	a.VOPD(
		rdna4.VOPDOp{Op: rdna4.VOPDOpSubF32, Dst: sp_vVBase + 0, Src0: rdna4.VReg(sp_vT0), VSrc1: sp_vT1},
		rdna4.VOPDOp{Op: rdna4.VOPDOpAddF32, Dst: sp_vVBase + 1, Src0: rdna4.VReg(sp_vT2), VSrc1: sp_vT3},
	)
}

func emitSealPrepStoreSide(a *rdna4.Asm, side uint32) {
	for j := range uint32(8) {
		a.VMovB32DPP(sp_vWBase+j, sp_vVBase+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
	}
	for j := range uint32(8) {
		a.VCvtF16F32E64(sp_vT0, rdna4.VReg(sp_vVBase+j))
		a.VCvtF16F32E64(sp_vT1, rdna4.VReg(sp_vWBase+j))
		a.VPackB32F16(sp_vWBase+j, rdna4.VReg(sp_vT0), rdna4.VReg(sp_vT1))
	}
	a.VAndB32(sp_vT0, rdna4.SImm(1), sp_vLane)
	a.VCmpEqU32(rdna4.SImm(0), sp_vT0)
	a.SAndSaveExecB32(sp_sSaveExec, rdna4.RegVccLo)

	lblNoSink := fmt.Sprintf("prep_nosink_%d", side)
	a.SCmpEqU32(sp_sIsSink, rdna4.SImm(0))
	a.SCBranchSCC1(lblNoSink)
	emitSealPrepStoreRegion(a, sp_sPos, side, sp_sSinkLo, sp_sSinkHi, false)
	a.Label(lblNoSink)

	lblNoWin := fmt.Sprintf("prep_nowin_%d", side)
	a.SCmpEqU32(sp_sWriteWin, rdna4.SImm(0))
	a.SCBranchSCC1(lblNoWin)
	emitSealPrepStoreRegion(a, sp_sWinSlot, side, sp_sWinLo, sp_sWinHi, false)
	a.Label(lblNoWin)

	lblNoStg := fmt.Sprintf("prep_nostg_%d", side)
	a.SCmpEqU32(sp_sHasStage, rdna4.SImm(0))
	a.SCBranchSCC1(lblNoStg)
	emitSealPrepStoreRegion(a, sp_sTok, side, sp_sStageLo, sp_sStageHi, true)
	a.Label(lblNoStg)

	a.SMovB32(rdna4.RegExecLo, sp_sSaveExec)
}

func emitSealPrepStoreRegion(a *rdna4.Asm, sSlot, side, sBaseLo, sBaseHi uint32, withHiShift bool) {
	a.SLshlB32(sp_sTmp0, sSlot, rdna4.SImm(1))
	a.SOrB32(sp_sTmp0, sp_sTmp0, sp_sKvh)
	a.SLshlB32(sp_sTmp0, sp_sTmp0, rdna4.SImm(1))
	if side != 0 {
		a.SOrB32(sp_sTmp0, sp_sTmp0, rdna4.SImm(1))
	}
	if withHiShift {
		a.SLshrB32(sp_sTmp1, sp_sTmp0, rdna4.SImm(23))
	}
	a.SLshlB32(sp_sTmp0, sp_sTmp0, rdna4.SImm(9))
	a.SAddCoU32(sp_sDstLo, sBaseLo, sp_sTmp0)
	if withHiShift {
		a.SAddCoCiU32(sp_sDstHi, sBaseHi, sp_sTmp1)
	} else {
		a.SAddCoCiU32(sp_sDstHi, sBaseHi, rdna4.SImm(0))
	}
	for j := range uint32(8) {
		a.GlobalStoreB32(sp_vHalfLane4, sp_vWBase+j, sp_sDstLo, int32(j*64))
	}
}

func emitSealPrepKVPath(a *rdna4.Asm) {
	a.Label("prep_kv")
	a.SSubCoU32(sp_sKvh, sp_sH, rdna4.SImm(24))
	a.SCmpLtU32Lit(sp_sPos, 128)
	a.SCSelectB32(sp_sIsSink, rdna4.SImm(1), rdna4.SImm(0))
	a.SAddCoU32Lit(sp_sTmp0, sp_sTok, 512)
	a.SCmpGeU32(sp_sTmp0, sp_sT)
	a.SCSelectB32(sp_sWriteWin, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(sp_sWinSlot, sp_sPos, 511)

	a.SLshlB32(sp_sTmp0, sp_sTok, rdna4.SImm(11))
	a.SLshrB32(sp_sTmp1, sp_sTok, rdna4.SImm(21))
	a.SLshlB32(sp_sTmp2, sp_sKvh, rdna4.SImm(10))
	a.SAddCoU32(sp_sTmp0, sp_sTmp0, sp_sTmp2)
	a.SAddCoCiU32(sp_sTmp1, sp_sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sp_sPtrLo, sp_sKInLo, sp_sTmp0)
	a.SAddCoCiU32(sp_sPtrHi, sp_sKInHi, sp_sTmp1)
	a.SClause(15)
	for j := range uint32(8) {
		a.GlobalLoadB32(sp_vVBase+j, sp_vLane4, sp_sPtrLo, int32(j*128))
	}
	for j := range uint32(8) {
		a.GlobalLoadB32(sp_vWBase+j, sp_vLane4, sp_sKNormLo, int32(j*128))
	}
	a.SWaitLoadCnt(0)
	emitSealPrepNormRoPE(a)
	emitSealPrepRHTFwd(a)
	emitSealPrepStoreSide(a, 0)

	a.SLshlB32(sp_sTmp0, sp_sTok, rdna4.SImm(11))
	a.SLshrB32(sp_sTmp1, sp_sTok, rdna4.SImm(21))
	a.SLshlB32(sp_sTmp2, sp_sKvh, rdna4.SImm(10))
	a.SAddCoU32(sp_sTmp0, sp_sTmp0, sp_sTmp2)
	a.SAddCoCiU32(sp_sTmp1, sp_sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sp_sPtrLo, sp_sVInLo, sp_sTmp0)
	a.SAddCoCiU32(sp_sPtrHi, sp_sVInHi, sp_sTmp1)
	a.SClause(7)
	for j := range uint32(8) {
		a.GlobalLoadB32(sp_vVBase+j, sp_vLane4, sp_sPtrLo, int32(j*128))
	}
	a.SWaitLoadCnt(0)
	emitSealPrepRHTFwd(a)
	emitSealPrepStoreSide(a, 1)
}

// BuildQSANormRoPEKVSealPrepRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSANormRoPEKVSealPrep (Q/K RMSNorm + Cody-Waite partial YaRN RoPE(64) +
// zero-LDS DPP/PermLane RHT256 + FP16x2 packing into SinkKV, WinKV ring, and StageKV).
// Grid = (4, T, 1), localX = 256. Uses SealKVPrepPushConst (104 bytes).
func BuildQSANormRoPEKVSealPrepRawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.VMovB32(sp_vLid, rdna4.VReg(0))
	a.VMovB32(sp_vZero, rdna4.SImm(0))
	a.SMovB32(sp_sWg, rdna4.RegTTmp9)
	a.SAndB32Lit(sp_sTok, rdna4.RegTTmp7, 0xFFFF)

	a.SLoadB256(sp_sQFullLo, 0, 0x00)
	a.SLoadB256(sp_sKNormLo, 0, 0x20)
	a.SLoadB256(sp_sInvFreqLo, 0, 0x40)
	a.SLoadB64(sp_sBasePosPtrLo, 0, 0x60)

	a.VLshrrevB32(sp_vSubID, rdna4.SImm(5), sp_vLid)
	a.VAndB32(sp_vLane, rdna4.SImm(31), sp_vLid)
	a.VLshlrevB32(sp_vLane4, rdna4.SImm(2), sp_vLane)
	a.VLshrrevB32(sp_vHalfLane4, rdna4.SImm(1), sp_vLane)
	a.VLshlrevB32(sp_vHalfLane4, rdna4.SImm(2), sp_vHalfLane4)
	a.VReadFirstLaneB32(sp_sSubID, sp_vSubID)

	a.SLshlB32(sp_sH, sp_sWg, rdna4.SImm(3))
	a.SOrB32(sp_sH, sp_sH, sp_sSubID)
	a.SCmpLtU32Lit(sp_sH, 26)
	a.SCBranchSCC0("prep_done")

	a.SMovB32Lit(sp_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sp_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sp_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sp_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sp_sInv256, math.Float32bits(float32(1.0/256.0)))
	a.SMovB32Lit(sp_sEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(sp_sInv2Pi, math.Float32bits(float32(1.0/(2.0*math.Pi))))
	a.SMovB32Lit(sp_sF1, math.Float32bits(float32(1.0)))
	a.SMovB32Lit(sp_sFInv16, math.Float32bits(float32(1.0/16.0)))
	a.SWaitKMCnt(0)

	emitSealPrepFreqAndRoPE(a)

	a.SCmpLtU32Lit(sp_sH, 24)
	a.SCBranchSCC0("prep_kv")

	a.SMovB32Lit(sp_sTmp2, 24*512*4)
	a.SMulI32(sp_sTmp0, sp_sTok, sp_sTmp2)
	a.SMulHiU32(sp_sTmp1, sp_sTok, sp_sTmp2)
	a.SLshlB32(sp_sTmp2, sp_sH, rdna4.SImm(11))
	a.SAddCoU32(sp_sTmp0, sp_sTmp0, sp_sTmp2)
	a.SAddCoCiU32(sp_sTmp1, sp_sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sp_sRowLo, sp_sQFullLo, sp_sTmp0)
	a.SAddCoCiU32(sp_sRowHi, sp_sQFullHi, sp_sTmp1)
	a.SClause(15)
	for j := range uint32(8) {
		a.GlobalLoadB32(sp_vVBase+j, sp_vLane4, sp_sRowLo, int32(j*128))
	}
	for j := range uint32(8) {
		a.GlobalLoadB32(sp_vWBase+j, sp_vLane4, sp_sQNormLo, int32(j*128))
	}
	a.SWaitLoadCnt(0)
	emitSealPrepNormRoPE(a)
	a.SCmpEqU32(sp_sRotQ, rdna4.SImm(0))
	a.SCBranchSCC1("prep_q_store")
	emitSealPrepRHTFwd(a)
	a.Label("prep_q_store")
	a.SClause(7)
	for j := range uint32(8) {
		a.GlobalStoreB32(sp_vLane4, sp_vVBase+j, sp_sRowLo, int32(j*128))
	}
	a.SBranch("prep_done")

	emitSealPrepKVPath(a)

	a.Label("prep_done")
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSANormRoPEKVSealPrepRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_norm_rope_kv_seal_prep",
		Code:        code,
		VGPRCount:   32,
		SGPRCount:   64,
		LDSBytes:    0,
		MaxWGSize:   256,
		KernargSize: 104,
		EnableWGIdY: true,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 8, Kind: 1},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
			{Offset: 0x58, Size: 4, Kind: 3},
			{Offset: 0x5C, Size: 4, Kind: 2},
			{Offset: 0x60, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_norm_rope_kv_seal_prep): %v", err))
	}
	return spec
}
