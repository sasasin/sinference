package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// =========================================================================
// Mode B: 2 SIMULTANEOUS rows/wave, T=1 exact FP32, Row-SoA, THLoadNT QL/QH,
// 1-VGPR pre-swizzled Sc, VOPD dual-issue, zero LDS, VGPR=64, SGPR=56
// =========================================================================
func buildMatVecQ6K2RT1RawCore(name string, rowsPerWave int) rdna4.KernelSpec {
	return buildMatVecQ6K2RT1RawCoreTH(name, rowsPerWave, rdna4.THLoadRTNT, rdna4.THDefault)
}

const (
	q6kT1_sWLo, q6kT1_sWHi       = 4, 5
	q6kT1_sXLo, q6kT1_sXHi       = 6, 7
	q6kT1_sYLo, q6kT1_sYHi       = 8, 9
	q6kT1_sTmp0, q6kT1_sTmp1     = 10, 11
	q6kT1_sRows, q6kT1_sCols     = 12, 13
	q6kT1_sScale, q6kT1_sAccum   = 14, 15
	q6kT1_sSubID                 = 16
	q6kT1_sRow0, q6kT1_sRow1     = 17, 18
	q6kT1_sRowsLast              = 19
	q6kT1_sR0QLLo, q6kT1_sR0QLHi = 20, 21
	q6kT1_sR1QLLo, q6kT1_sR1QLHi = 22, 23
	q6kT1_sCurXLo, q6kT1_sCurXHi = 24, 25
	q6kT1_sNPairs, q6kT1_sNB     = 26, 27
	q6kT1_sP, q6kT1_sPairIdx     = 28, 29
	q6kT1_sNeg32, q6kT1_sHasNext = 30, 31
	q6kT1_sRowBytes              = 32
	q6kT1_sR0Clamped             = 33
	q6kT1_sR1Clamped             = 34
	q6kT1_sNextRow0              = 35
	q6kT1_sR0QHLo, q6kT1_sR0QHHi = 36, 37
	q6kT1_sR1QHLo, q6kT1_sR1QHHi = 38, 39
	q6kT1_sR0ScLo, q6kT1_sR0ScHi = 40, 41
	q6kT1_sR1ScLo, q6kT1_sR1ScHi = 42, 43
	q6kT1_sR0DLo, q6kT1_sR0DHi   = 44, 45
	q6kT1_sR1DLo, q6kT1_sR1DHi   = 46, 47
	q6kT1_sQHPlane               = 48
	q6kT1_sScPlane               = 49
	q6kT1_sDPlane                = 50
)

const (
	q6kT1_vAcc0, q6kT1_vAcc1         = 0, 1
	q6kT1_vPrefQL0, q6kT1_vPrefQL1   = 2, 4
	q6kT1_vPrefQH0, q6kT1_vPrefQH1   = 6, 7
	q6kT1_vPrefSc0, q6kT1_vPrefSc1   = 8, 9
	q6kT1_vPrefD0, q6kT1_vPrefD1     = 10, 11
	q6kT1_vCurQl0_0, q6kT1_vCurQl320 = 12, 13
	q6kT1_vCurQl0_1, q6kT1_vCurQl321 = 14, 15
	q6kT1_vCurQh_0, q6kT1_vCurQh_1   = 16, 17
	q6kT1_vCurSc0, q6kT1_vCurSc1     = 18, 19
	q6kT1_vCurD0, q6kT1_vCurD1       = 20, 21
	q6kT1_vOffQL, q6kT1_vOffQH       = 22, 23
	q6kT1_vOffSc, q6kT1_vOffD        = 24, 25
	q6kT1_vX0, q6kT1_vSc, q6kT1_vS0  = 28, 44, 48
	q6kT1_vT0, q6kT1_vT1             = 52, 53
	q6kT1_vT2, q6kT1_vT3             = 54, 55
	q6kT1_vXOff                      = 56
)

func emitQ6KT1RowPlanePtrs(a *rdna4.Asm) {
	emitQ6KRowPlanePtrs(a, q6kRowPlaneArgs{
		sWLo: q6kT1_sWLo, sWHi: q6kT1_sWHi, sRowIdx: q6kT1_sR0Clamped, sRowBytes: q6kT1_sRowBytes,
		sQHPlane: q6kT1_sQHPlane, sScPlane: q6kT1_sScPlane, sDPlane: q6kT1_sDPlane,
		sQLLo: q6kT1_sR0QLLo, sQLHi: q6kT1_sR0QLHi, sQHLo: q6kT1_sR0QHLo, sQHHi: q6kT1_sR0QHHi,
		sScLo: q6kT1_sR0ScLo, sScHi: q6kT1_sR0ScHi, sDLo: q6kT1_sR0DLo, sDHi: q6kT1_sR0DHi,
		sTmp0: q6kT1_sTmp0, sTmp1: q6kT1_sTmp1,
	})
	emitQ6KRowPlanePtrs(a, q6kRowPlaneArgs{
		sWLo: q6kT1_sWLo, sWHi: q6kT1_sWHi, sRowIdx: q6kT1_sR1Clamped, sRowBytes: q6kT1_sRowBytes,
		sQHPlane: q6kT1_sQHPlane, sScPlane: q6kT1_sScPlane, sDPlane: q6kT1_sDPlane,
		sQLLo: q6kT1_sR1QLLo, sQLHi: q6kT1_sR1QLHi, sQHLo: q6kT1_sR1QHLo, sQHHi: q6kT1_sR1QHHi,
		sScLo: q6kT1_sR1ScLo, sScHi: q6kT1_sR1ScHi, sDLo: q6kT1_sR1DLo, sDHi: q6kT1_sR1DHi,
		sTmp0: q6kT1_sTmp0, sTmp1: q6kT1_sTmp1,
	})
}

func emitQ6KT1LoadPair2R(a *rdna4.Asm, thW uint32) {
	a.SClause(3)
	a.GlobalLoadB64Ex(q6kT1_vPrefQL0, q6kT1_vOffQL, q6kT1_sR0QLLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kT1_vPrefQH0, q6kT1_vOffQH, q6kT1_sR0QHLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kT1_vPrefSc0, q6kT1_vOffSc, q6kT1_sR0ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16Ex(q6kT1_vPrefD0, q6kT1_vOffD, q6kT1_sR0DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.SClause(3)
	a.GlobalLoadB64Ex(q6kT1_vPrefQL1, q6kT1_vOffQL, q6kT1_sR1QLLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kT1_vPrefQH1, q6kT1_vOffQH, q6kT1_sR1QHLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kT1_vPrefSc1, q6kT1_vOffSc, q6kT1_sR1ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16Ex(q6kT1_vPrefD1, q6kT1_vOffD, q6kT1_sR1DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
}

func emitQ6KT1CommitPair2R(a *rdna4.Asm) {
	a.VMovB32(q6kT1_vCurQl0_0, rdna4.VReg(q6kT1_vPrefQL0+0))
	a.VMovB32(q6kT1_vCurQl320, rdna4.VReg(q6kT1_vPrefQL0+1))
	a.VMovB32(q6kT1_vCurQh_0, rdna4.VReg(q6kT1_vPrefQH0))
	a.VMovB32(q6kT1_vCurSc0, rdna4.VReg(q6kT1_vPrefSc0))
	a.VCvtF32F16E64(q6kT1_vCurD0, rdna4.VReg(q6kT1_vPrefD0), false)
	a.VMovB32(q6kT1_vCurQl0_1, rdna4.VReg(q6kT1_vPrefQL1+0))
	a.VMovB32(q6kT1_vCurQl321, rdna4.VReg(q6kT1_vPrefQL1+1))
	a.VMovB32(q6kT1_vCurQh_1, rdna4.VReg(q6kT1_vPrefQH1))
	a.VMovB32(q6kT1_vCurSc1, rdna4.VReg(q6kT1_vPrefSc1))
	a.VCvtF32F16E64(q6kT1_vCurD1, rdna4.VReg(q6kT1_vPrefD1), false)
}

func emitQ6KT1DecodeDotRow(a *rdna4.Asm, vAcc, vQl0, vQl32, vQh uint32) {
	for quad := range uint32(4) {
		qlReg := vQl0
		if quad&1 == 1 {
			qlReg = vQl32
		}
		hiNib := quad >= 2
		qhBit := quad * 2
		for k := range uint32(4) {
			sh := k * 8
			if hiNib {
				a.VBfeU32(q6kT1_vT0, rdna4.VReg(qlReg), rdna4.SImm(sh+4), rdna4.SImm(4))
			} else {
				a.VBfeU32(q6kT1_vT0, rdna4.VReg(qlReg), rdna4.SImm(sh), rdna4.SImm(4))
			}
			a.VBfeU32(q6kT1_vT1, rdna4.VReg(vQh), rdna4.SImm(sh+qhBit), rdna4.SImm(2))
			a.VLshlAddU32(q6kT1_vT0, rdna4.VReg(q6kT1_vT1), rdna4.SImm(4), rdna4.VReg(q6kT1_vT0))
			a.VCvtF32U32(q6kT1_vS0+k, rdna4.VReg(q6kT1_vT0))
		}
		a.VDualAddF32(q6kT1_vS0+0, q6kT1_sNeg32, q6kT1_vS0+0, q6kT1_vS0+1, q6kT1_sNeg32, q6kT1_vS0+1)
		a.VDualAddF32(q6kT1_vS0+2, q6kT1_sNeg32, q6kT1_vS0+2, q6kT1_vS0+3, q6kT1_sNeg32, q6kT1_vS0+3)
		a.VDualMulF32(q6kT1_vT2, rdna4.VReg(q6kT1_vS0+0), q6kT1_vX0+quad*4+0, q6kT1_vT3, rdna4.VReg(q6kT1_vS0+1), q6kT1_vX0+quad*4+1)
		a.VDualFmacF32(q6kT1_vT2, rdna4.VReg(q6kT1_vS0+2), q6kT1_vX0+quad*4+2, q6kT1_vT3, rdna4.VReg(q6kT1_vS0+3), q6kT1_vX0+quad*4+3)
		a.VAddF32(q6kT1_vT2, rdna4.VReg(q6kT1_vT2), q6kT1_vT3)
		a.VFmacF32(vAcc, rdna4.VReg(q6kT1_vSc+quad), q6kT1_vT2)
	}
}

func emitQ6KT1AdvancePtrs(a *rdna4.Asm) {
	a.SAddCoU32Lit(q6kT1_sR0QLLo, q6kT1_sR0QLLo, 256)
	a.SAddCoCiU32(q6kT1_sR0QLHi, q6kT1_sR0QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kT1_sR0QHLo, q6kT1_sR0QHLo, 128)
	a.SAddCoCiU32(q6kT1_sR0QHHi, q6kT1_sR0QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kT1_sR0ScLo, q6kT1_sR0ScLo, 32)
	a.SAddCoCiU32(q6kT1_sR0ScHi, q6kT1_sR0ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kT1_sR0DLo, q6kT1_sR0DLo, 4)
	a.SAddCoCiU32(q6kT1_sR0DHi, q6kT1_sR0DHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kT1_sR1QLLo, q6kT1_sR1QLLo, 256)
	a.SAddCoCiU32(q6kT1_sR1QLHi, q6kT1_sR1QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kT1_sR1QHLo, q6kT1_sR1QHLo, 128)
	a.SAddCoCiU32(q6kT1_sR1QHHi, q6kT1_sR1QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kT1_sR1ScLo, q6kT1_sR1ScLo, 32)
	a.SAddCoCiU32(q6kT1_sR1ScHi, q6kT1_sR1ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kT1_sR1DLo, q6kT1_sR1DLo, 4)
	a.SAddCoCiU32(q6kT1_sR1DHi, q6kT1_sR1DHi, rdna4.SImm(0))
}

func emitQ6KT1StoreRow(a *rdna4.Asm, idx int, vAcc, sRow uint32) {
	a.SCmpGeU32(sRow, q6kT1_sRows)
	a.SCBranchSCC1(fmt.Sprintf("skip_st_%d", idx))
	rdna4.EmitWave32ReduceSumF32(a, vAcc, q6kT1_vS0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMulF32(vAcc, q6kT1_sScale, vAcc)
	a.SLshlB32(q6kT1_sTmp0, sRow, rdna4.SImm(2))
	a.VMovB32(q6kT1_vS0, q6kT1_sTmp0)
	a.SCmpEqU32(q6kT1_sAccum, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("st_ow_%d", idx))
	a.GlobalLoadB32(q6kT1_vS0+1, q6kT1_vS0, q6kT1_sYLo, 0)
	a.SWaitLoadCnt(0)
	a.VAddF32(vAcc, rdna4.VReg(vAcc), q6kT1_vS0+1)
	a.Label(fmt.Sprintf("st_ow_%d", idx))
	a.GlobalStoreB32(q6kT1_vS0, vAcc, q6kT1_sYLo, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label(fmt.Sprintf("skip_st_%d", idx))
}

func emitQ6KT1Setup(a *rdna4.Asm, rowsPerWave int, thW uint32) {
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(q6kT1_sWLo, 0, 0x00)
	a.SLoadB64(q6kT1_sYLo, 0, 0x10)
	a.SLoadB128(q6kT1_sRows, 0, 0x28)
	a.SWaitKMCnt(0)

	a.SLshrB32(q6kT1_sNPairs, q6kT1_sCols, rdna4.SImm(9))
	a.SCmpEqU32(q6kT1_sNPairs, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SLshrB32(q6kT1_sNB, q6kT1_sCols, rdna4.SImm(8))
	a.SMulI32Lit(q6kT1_sRowBytes, q6kT1_sNB, 210)
	a.SLshlB32(q6kT1_sQHPlane, q6kT1_sNB, rdna4.SImm(7))
	a.SMulI32Lit(q6kT1_sScPlane, q6kT1_sNB, 192)
	a.SMulI32Lit(q6kT1_sDPlane, q6kT1_sNB, 208)
	a.SMovB32Lit(q6kT1_sNeg32, 0xC2000000)

	a.VLshrrevB32(q6kT1_vS0+1, rdna4.SImm(5), 0)
	a.VReadLaneB32(q6kT1_sSubID, q6kT1_vS0+1, rdna4.SImm(0))
	a.VAndB32(q6kT1_vS0+0, rdna4.SImm(31), 0)

	a.SMulI32Lit(q6kT1_sRow0, 2, uint32(4*rowsPerWave))
	a.SLshlB32(q6kT1_sTmp0, q6kT1_sSubID, rdna4.SImm(1))
	a.SAddCoU32(q6kT1_sRow0, q6kT1_sRow0, q6kT1_sTmp0)
	a.SCmpGeU32(q6kT1_sRow0, q6kT1_sRows)
	a.SCBranchSCC1("early_exit")
	a.SAddCoU32(q6kT1_sRow1, q6kT1_sRow0, rdna4.SImm(1))
	a.SSubCoU32(q6kT1_sRowsLast, q6kT1_sRows, rdna4.SImm(1))
	a.SMovB32(q6kT1_sPairIdx, rdna4.SImm(0))
	a.SMinU32(q6kT1_sR0Clamped, q6kT1_sRow0, q6kT1_sRowsLast)
	a.SMinU32(q6kT1_sR1Clamped, q6kT1_sRow1, q6kT1_sRowsLast)
	emitQ6KT1RowPlanePtrs(a)
	emitQ6KLaneOffsets(a, q6kLaneOffArgs{
		vLane: q6kT1_vS0 + 0, vOffQL: q6kT1_vOffQL, vOffQH: q6kT1_vOffQH,
		vOffSc: q6kT1_vOffSc, vOffD: q6kT1_vOffD, vXOff: q6kT1_vXOff,
		vT0: q6kT1_vS0 + 1, vT1: q6kT1_vS0 + 2, vT2: q6kT1_vS0 + 3,
	})

	emitQ6KT1LoadPair2R(a, thW)
	a.SWaitLoadCnt(0)
	emitQ6KT1CommitPair2R(a)
}

func buildMatVecQ6K2RT1RawCoreTH(name string, rowsPerWave int, thW, thX uint32) rdna4.KernelSpec {
	numRowPairs := uint32(rowsPerWave / 2)
	a := rdna4.NewAsm()
	emitQ6KT1Setup(a, rowsPerWave, thW)

	a.Label("row_loop")
	a.SMovB32(q6kT1_sCurXLo, q6kT1_sXLo)
	a.SMovB32(q6kT1_sCurXHi, q6kT1_sXHi)
	a.SMovB32(q6kT1_sP, rdna4.SImm(0))
	a.VDualMovB32(q6kT1_vAcc0, rdna4.SImm(0), q6kT1_vAcc1, rdna4.SImm(0))

	a.Label("pair_loop")
	a.SClause(3)
	a.GlobalLoadB128Ex(q6kT1_vX0+0, q6kT1_vXOff, q6kT1_sCurXLo, 0, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(q6kT1_vX0+4, q6kT1_vXOff, q6kT1_sCurXLo, 128, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(q6kT1_vX0+8, q6kT1_vXOff, q6kT1_sCurXLo, 256, thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(q6kT1_vX0+12, q6kT1_vXOff, q6kT1_sCurXLo, 384, thX, rdna4.ScopeCU)
	a.SAddCoU32(q6kT1_sP, q6kT1_sP, rdna4.SImm(1))
	emitQ6KT1AdvancePtrs(a)
	a.SCmpLtU32(q6kT1_sP, q6kT1_sNPairs)
	a.SCSelectB32(q6kT1_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	if numRowPairs > 1 {
		a.SCmpEqU32(q6kT1_sHasNext, rdna4.SImm(1))
		a.SCBranchSCC1("hn_done")
		a.SAddCoU32(q6kT1_sTmp0, q6kT1_sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(q6kT1_sTmp0, rdna4.SImm(numRowPairs))
		a.SCBranchSCC0("hn_done")
		a.SAddCoU32(q6kT1_sNextRow0, q6kT1_sRow0, rdna4.SImm(8))
		a.SCmpLtU32(q6kT1_sNextRow0, q6kT1_sRows)
		a.SCBranchSCC0("hn_done")
		a.SMinU32(q6kT1_sR0Clamped, q6kT1_sNextRow0, q6kT1_sRowsLast)
		a.SAddCoU32(q6kT1_sR1Clamped, q6kT1_sNextRow0, rdna4.SImm(1))
		a.SMinU32(q6kT1_sR1Clamped, q6kT1_sR1Clamped, q6kT1_sRowsLast)
		emitQ6KT1RowPlanePtrs(a)
		a.SMovB32(q6kT1_sHasNext, rdna4.SImm(2))
		a.Label("hn_done")
	}
	a.SCmpEqU32(q6kT1_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_pref")
	emitQ6KT1LoadPair2R(a, thW)
	a.Label("skip_pref")

	emitDecodeQ6KScales1Reg(a, q6kT1_vCurSc0, q6kT1_vCurD0, q6kT1_vSc)
	a.SCmpEqU32(q6kT1_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("wt_x0")
	a.SWaitLoadCnt(8)
	a.SBranch("wt_xd")
	a.Label("wt_x0")
	a.SWaitLoadCnt(0)
	a.Label("wt_xd")

	emitQ6KT1DecodeDotRow(a, q6kT1_vAcc0, q6kT1_vCurQl0_0, q6kT1_vCurQl320, q6kT1_vCurQh_0)
	emitDecodeQ6KScales1Reg(a, q6kT1_vCurSc1, q6kT1_vCurD1, q6kT1_vSc)
	emitQ6KT1DecodeDotRow(a, q6kT1_vAcc1, q6kT1_vCurQl0_1, q6kT1_vCurQl321, q6kT1_vCurQh_1)

	a.SCmpEqU32(q6kT1_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("pair_done")
	a.SWaitLoadCnt(0)
	emitQ6KT1CommitPair2R(a)
	a.SCmpEqU32(q6kT1_sHasNext, rdna4.SImm(1))
	a.SCBranchSCC0("pair_done")
	a.SAddCoU32Lit(q6kT1_sCurXLo, q6kT1_sCurXLo, 2048)
	a.SAddCoCiU32(q6kT1_sCurXHi, q6kT1_sCurXHi, rdna4.SImm(0))
	a.SBranch("pair_loop")
	a.Label("pair_done")

	emitQ6KT1StoreRow(a, 0, q6kT1_vAcc0, q6kT1_sRow0)
	emitQ6KT1StoreRow(a, 1, q6kT1_vAcc1, q6kT1_sRow1)
	if numRowPairs > 1 {
		a.SAddCoU32(q6kT1_sRow0, q6kT1_sRow0, rdna4.SImm(8))
		a.SAddCoU32(q6kT1_sRow1, q6kT1_sRow0, rdna4.SImm(1))
		a.SAddCoU32(q6kT1_sPairIdx, q6kT1_sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(q6kT1_sPairIdx, rdna4.SImm(numRowPairs))
		a.SCBranchSCC0("all_done")
		a.SCmpLtU32(q6kT1_sRow0, q6kT1_sRows)
		a.SCBranchSCC1("row_loop")
	}
	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
	return finalizeMatVecQ6KSpec(name, a, 64, 56, 0, false)
}

// =========================================================================
// Mode C: 2 SIMULTANEOUS rows/wave, dynamic BatchT in 1..8, 8 KB smemX,
// Row-SoA, THLoadNT QL/QH, 1-VGPR pre-swizzled Sc, VGPR=96, SGPR=64
// =========================================================================
func buildMatVecQ6K2RCoopRawCore(name string, rowsPerWave int) rdna4.KernelSpec {
	return buildMatVecQ6K2RCoopRawCoreTH(name, rowsPerWave, rdna4.THLoadRTNT, rdna4.THDefault)
}

const (
	q6kC_sWLo, q6kC_sWHi       = 4, 5
	q6kC_sXLo, q6kC_sXHi       = 6, 7
	q6kC_sYLo, q6kC_sYHi       = 8, 9
	q6kC_sTmp0, q6kC_sTmp1     = 10, 11
	q6kC_sRows, q6kC_sCols     = 12, 13
	q6kC_sScale, q6kC_sAccum   = 14, 15
	q6kC_sBatchT, q6kC_sSubID  = 16, 17
	q6kC_sRow0, q6kC_sRow1     = 18, 19
	q6kC_sR0QLLo, q6kC_sR0QLHi = 20, 21
	q6kC_sR1QLLo, q6kC_sR1QLHi = 22, 23
	q6kC_sCurXLo, q6kC_sCurXHi = 24, 25
	q6kC_sTokXLo, q6kC_sTokXHi = 26, 27
	q6kC_sNPairs, q6kC_sNB     = 28, 29
	q6kC_sColsBytes            = 30
	q6kC_sRowsBytes            = 31
	q6kC_sP, q6kC_sPairIdx     = 32, 33
	q6kC_sNeg32, q6kC_sHasNext = 34, 35
	q6kC_sRowBytes             = 36
	q6kC_sRowsLast             = 37
	q6kC_sR0Clamped            = 38
	q6kC_sR1Clamped            = 39
	q6kC_sNextRow0             = 40
	q6kC_sR0QHLo, q6kC_sR0QHHi = 42, 43
	q6kC_sR1QHLo, q6kC_sR1QHHi = 44, 45
	q6kC_sR0ScLo, q6kC_sR0ScHi = 46, 47
	q6kC_sR1ScLo, q6kC_sR1ScHi = 48, 49
	q6kC_sR0DLo, q6kC_sR0DHi   = 50, 51
	q6kC_sR1DLo, q6kC_sR1DHi   = 52, 53
	q6kC_sQHPlane              = 54
	q6kC_sScPlane              = 55
	q6kC_sDPlane               = 56
)

const (
	q6kC_vAcc                         = 0
	q6kC_vPrefQL0, q6kC_vPrefQ        = 16, 18
	q6kC_vPrefQH0, q6kC_vPrefH        = 20, 21
	q6kC_vPrefSc0, q6kC_vPrefS        = 22, 23
	q6kC_vPrefD0, q6kC_vPrefD1        = 24, 25
	q6kC_vCurQl0_0                    = 26
	q6kC_vCurQl320                    = 27
	q6kC_vCurQl0_1                    = 28
	q6kC_vCurQl321                    = 29
	q6kC_vCurQh_0                     = 30
	q6kC_vCurQh_1                     = 31
	q6kC_vCurSc0, q6kC_vCurSc1        = 32, 33
	q6kC_vCurD0, q6kC_vCurD1          = 34, 35
	q6kC_vW0, q6kC_vW1                = 36, 44
	q6kC_vXBufA, q6kC_vXBufB          = 52, 60
	q6kC_vOffQL, q6kC_vOffQH          = 68, 69
	q6kC_vOffSc, q6kC_vOffD           = 70, 71
	q6kC_vXGlobOff                    = 72
	q6kC_vXStoreOff                   = 73
	q6kC_vXOff                        = 74
	q6kC_vSc0, q6kC_vSc1              = 76, 82
	q6kC_vS0                          = 86
	q6kC_vT0, q6kC_vT1                = 90, 91
	q6kC_vR1S                         = 92
	q6kC_ldsXBase              uint16 = 0
)

func emitQ6KCoopRowPlanePtrs(a *rdna4.Asm) {
	emitQ6KRowPlanePtrs(a, q6kRowPlaneArgs{
		sWLo: q6kC_sWLo, sWHi: q6kC_sWHi, sRowIdx: q6kC_sR0Clamped, sRowBytes: q6kC_sRowBytes,
		sQHPlane: q6kC_sQHPlane, sScPlane: q6kC_sScPlane, sDPlane: q6kC_sDPlane,
		sQLLo: q6kC_sR0QLLo, sQLHi: q6kC_sR0QLHi, sQHLo: q6kC_sR0QHLo, sQHHi: q6kC_sR0QHHi,
		sScLo: q6kC_sR0ScLo, sScHi: q6kC_sR0ScHi, sDLo: q6kC_sR0DLo, sDHi: q6kC_sR0DHi,
		sTmp0: q6kC_sTmp0, sTmp1: q6kC_sTmp1,
	})
	emitQ6KRowPlanePtrs(a, q6kRowPlaneArgs{
		sWLo: q6kC_sWLo, sWHi: q6kC_sWHi, sRowIdx: q6kC_sR1Clamped, sRowBytes: q6kC_sRowBytes,
		sQHPlane: q6kC_sQHPlane, sScPlane: q6kC_sScPlane, sDPlane: q6kC_sDPlane,
		sQLLo: q6kC_sR1QLLo, sQLHi: q6kC_sR1QLHi, sQHLo: q6kC_sR1QHLo, sQHHi: q6kC_sR1QHHi,
		sScLo: q6kC_sR1ScLo, sScHi: q6kC_sR1ScHi, sDLo: q6kC_sR1DLo, sDHi: q6kC_sR1DHi,
		sTmp0: q6kC_sTmp0, sTmp1: q6kC_sTmp1,
	})
}

func emitQ6KCoopLoadPair2R(a *rdna4.Asm, thW uint32) {
	a.SClause(3)
	a.GlobalLoadB64Ex(q6kC_vPrefQL0, q6kC_vOffQL, q6kC_sR0QLLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kC_vPrefQH0, q6kC_vOffQH, q6kC_sR0QHLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kC_vPrefSc0, q6kC_vOffSc, q6kC_sR0ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16Ex(q6kC_vPrefD0, q6kC_vOffD, q6kC_sR0DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.SClause(3)
	a.GlobalLoadB64Ex(q6kC_vPrefQ, q6kC_vOffQL, q6kC_sR1QLLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kC_vPrefH, q6kC_vOffQH, q6kC_sR1QHLo, 0, thW, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(q6kC_vPrefS, q6kC_vOffSc, q6kC_sR1ScLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16Ex(q6kC_vPrefD1, q6kC_vOffD, q6kC_sR1DLo, 0, rdna4.THDefault, rdna4.ScopeCU)
}

func emitQ6KCoopCommitPair2R(a *rdna4.Asm) {
	a.VMovB32(q6kC_vCurQl0_0, rdna4.VReg(q6kC_vPrefQL0+0))
	a.VMovB32(q6kC_vCurQl320, rdna4.VReg(q6kC_vPrefQL0+1))
	a.VMovB32(q6kC_vCurQh_0, rdna4.VReg(q6kC_vPrefQH0))
	a.VMovB32(q6kC_vCurSc0, rdna4.VReg(q6kC_vPrefSc0))
	a.VCvtF32F16E64(q6kC_vCurD0, rdna4.VReg(q6kC_vPrefD0), false)
	a.VMovB32(q6kC_vCurQl0_1, rdna4.VReg(q6kC_vPrefQ+0))
	a.VMovB32(q6kC_vCurQl321, rdna4.VReg(q6kC_vPrefQ+1))
	a.VMovB32(q6kC_vCurQh_1, rdna4.VReg(q6kC_vPrefH))
	a.VMovB32(q6kC_vCurSc1, rdna4.VReg(q6kC_vPrefS))
	a.VCvtF32F16E64(q6kC_vCurD1, rdna4.VReg(q6kC_vPrefD1), false)
}

func emitQ6KCoopDecodeToFP16x2(a *rdna4.Asm, vWDst, vQl0, vQl32, vQh uint32) {
	for quad := range uint32(4) {
		qlReg := vQl0
		if quad&1 == 1 {
			qlReg = vQl32
		}
		hiNib := quad >= 2
		qhBit := quad * 2
		for k := range uint32(4) {
			sh := k * 8
			if hiNib {
				a.VBfeU32(q6kC_vT0, rdna4.VReg(qlReg), rdna4.SImm(sh+4), rdna4.SImm(4))
			} else {
				a.VBfeU32(q6kC_vT0, rdna4.VReg(qlReg), rdna4.SImm(sh), rdna4.SImm(4))
			}
			a.VBfeU32(q6kC_vT1, rdna4.VReg(vQh), rdna4.SImm(sh+qhBit), rdna4.SImm(2))
			a.VLshlAddU32(q6kC_vT0, rdna4.VReg(q6kC_vT1), rdna4.SImm(4), rdna4.VReg(q6kC_vT0))
			a.VCvtF32U32(q6kC_vS0+k, rdna4.VReg(q6kC_vT0))
		}
		a.VDualAddF32(q6kC_vS0+0, q6kC_sNeg32, q6kC_vS0+0, q6kC_vS0+1, q6kC_sNeg32, q6kC_vS0+1)
		a.VDualAddF32(q6kC_vS0+2, q6kC_sNeg32, q6kC_vS0+2, q6kC_vS0+3, q6kC_sNeg32, q6kC_vS0+3)
		a.VCvtPkRtzF16F32(vWDst+quad*2+0, rdna4.VReg(q6kC_vS0+0), q6kC_vS0+1)
		a.VCvtPkRtzF16F32(vWDst+quad*2+1, rdna4.VReg(q6kC_vS0+2), q6kC_vS0+3)
	}
}

func q6kCoopTokReg(dt uint32) uint32 {
	regs := [8]uint32{q6kC_vW0, q6kC_vW0 + 4, q6kC_vW1, q6kC_vW1 + 4, q6kC_vXBufA, q6kC_vXBufA + 4, q6kC_vXBufB, q6kC_vXBufB + 4}
	return regs[dt]
}

func emitQ6KCoopAdvancePtrs(a *rdna4.Asm, numRowPairs uint32) {
	a.SAddCoU32(q6kC_sP, q6kC_sP, rdna4.SImm(1))
	a.SAddCoU32Lit(q6kC_sR0QLLo, q6kC_sR0QLLo, 256)
	a.SAddCoCiU32(q6kC_sR0QLHi, q6kC_sR0QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kC_sR0QHLo, q6kC_sR0QHLo, 128)
	a.SAddCoCiU32(q6kC_sR0QHHi, q6kC_sR0QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kC_sR0ScLo, q6kC_sR0ScLo, 32)
	a.SAddCoCiU32(q6kC_sR0ScHi, q6kC_sR0ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kC_sR0DLo, q6kC_sR0DLo, 4)
	a.SAddCoCiU32(q6kC_sR0DHi, q6kC_sR0DHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kC_sR1QLLo, q6kC_sR1QLLo, 256)
	a.SAddCoCiU32(q6kC_sR1QLHi, q6kC_sR1QLHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kC_sR1QHLo, q6kC_sR1QHLo, 128)
	a.SAddCoCiU32(q6kC_sR1QHHi, q6kC_sR1QHHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kC_sR1ScLo, q6kC_sR1ScLo, 32)
	a.SAddCoCiU32(q6kC_sR1ScHi, q6kC_sR1ScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(q6kC_sR1DLo, q6kC_sR1DLo, 4)
	a.SAddCoCiU32(q6kC_sR1DHi, q6kC_sR1DHi, rdna4.SImm(0))
	a.SCmpLtU32(q6kC_sP, q6kC_sNPairs)
	a.SCSelectB32(q6kC_sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	if numRowPairs > 1 {
		a.SCmpEqU32(q6kC_sHasNext, rdna4.SImm(1))
		a.SCBranchSCC1("hn_done")
		a.SAddCoU32(q6kC_sTmp0, q6kC_sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(q6kC_sTmp0, rdna4.SImm(numRowPairs))
		a.SCBranchSCC0("hn_done")
		a.SAddCoU32(q6kC_sNextRow0, q6kC_sRow0, rdna4.SImm(8))
		a.SMinU32(q6kC_sR0Clamped, q6kC_sNextRow0, q6kC_sRowsLast)
		a.SAddCoU32(q6kC_sR1Clamped, q6kC_sNextRow0, rdna4.SImm(1))
		a.SMinU32(q6kC_sR1Clamped, q6kC_sR1Clamped, q6kC_sRowsLast)
		emitQ6KCoopRowPlanePtrs(a)
		a.SMovB32(q6kC_sHasNext, rdna4.SImm(2))
		a.Label("hn_done")
	}
}

func emitQ6KCoopStageX(a *rdna4.Asm) {
	a.SMovB32(q6kC_sTokXLo, q6kC_sCurXLo)
	a.SMovB32(q6kC_sTokXHi, q6kC_sCurXHi)
	for dt := range uint32(8) {
		if dt > 0 {
			a.SCmpLeU32(q6kC_sBatchT, rdna4.SImm(dt))
			a.SCBranchSCC1("sx_ld_done")
			a.SAddCoU32(q6kC_sTokXLo, q6kC_sTokXLo, q6kC_sColsBytes)
			a.SAddCoCiU32(q6kC_sTokXHi, q6kC_sTokXHi, rdna4.SImm(0))
		}
		a.GlobalLoadB128(q6kCoopTokReg(dt), q6kC_vXGlobOff, q6kC_sTokXLo, 0)
	}
	a.Label("sx_ld_done")
	a.SWaitLoadCnt(0)
	for dt := range uint32(8) {
		if dt > 0 {
			a.SCmpLeU32(q6kC_sBatchT, rdna4.SImm(dt))
			a.SCBranchSCC1("sx_st_done")
		}
		r := q6kCoopTokReg(dt)
		a.VCvtPkRtzF16F32(r+0, rdna4.VReg(r+0), r+1)
		a.VCvtPkRtzF16F32(r+1, rdna4.VReg(r+2), r+3)
		a.DSStoreB64(q6kC_vXStoreOff, r, q6kC_ldsXBase+uint16(dt*1024))
	}
	a.Label("sx_st_done")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitQ6KCoopDotLoop(a *rdna4.Asm) {
	a.SClause(3)
	a.DSLoadB64(q6kC_vXBufA+0, q6kC_vXOff, q6kC_ldsXBase+0)
	a.DSLoadB64(q6kC_vXBufA+2, q6kC_vXOff, q6kC_ldsXBase+64)
	a.DSLoadB64(q6kC_vXBufA+4, q6kC_vXOff, q6kC_ldsXBase+128)
	a.DSLoadB64(q6kC_vXBufA+6, q6kC_vXOff, q6kC_ldsXBase+192)
	for dt := range uint32(8) {
		curBuf, nxtBuf := uint32(q6kC_vXBufA), uint32(q6kC_vXBufB)
		if dt&1 == 1 {
			curBuf, nxtBuf = q6kC_vXBufB, q6kC_vXBufA
		}
		a.SWaitDSCnt(0)
		if dt+1 < 8 {
			a.SCmpLeU32(q6kC_sBatchT, rdna4.SImm(dt+1))
			a.SCBranchSCC1(fmt.Sprintf("nopre_%d", dt))
			offNxt := q6kC_ldsXBase + uint16((dt+1)*1024)
			a.SClause(3)
			a.DSLoadB64(nxtBuf+0, q6kC_vXOff, offNxt+0)
			a.DSLoadB64(nxtBuf+2, q6kC_vXOff, offNxt+64)
			a.DSLoadB64(nxtBuf+4, q6kC_vXOff, offNxt+128)
			a.DSLoadB64(nxtBuf+6, q6kC_vXOff, offNxt+192)
			a.Label(fmt.Sprintf("nopre_%d", dt))
		}
		a.VDualMovB32(q6kC_vS0+0, rdna4.SImm(0), q6kC_vS0+1, rdna4.SImm(0))
		a.VDualMovB32(q6kC_vS0+2, rdna4.SImm(0), q6kC_vS0+3, rdna4.SImm(0))
		a.VDualDot2AccF32F16(q6kC_vS0+0, rdna4.VReg(q6kC_vW0+0), curBuf+0, q6kC_vS0+1, rdna4.VReg(q6kC_vW0+2), curBuf+2)
		a.VDualDot2AccF32F16(q6kC_vS0+2, rdna4.VReg(q6kC_vW0+4), curBuf+4, q6kC_vS0+3, rdna4.VReg(q6kC_vW0+6), curBuf+6)
		a.VDualDot2AccF32F16(q6kC_vS0+0, rdna4.VReg(q6kC_vW0+1), curBuf+1, q6kC_vS0+1, rdna4.VReg(q6kC_vW0+3), curBuf+3)
		a.VDualDot2AccF32F16(q6kC_vS0+2, rdna4.VReg(q6kC_vW0+5), curBuf+5, q6kC_vS0+3, rdna4.VReg(q6kC_vW0+7), curBuf+7)
		a.VDualMovB32(q6kC_vR1S+0, rdna4.SImm(0), q6kC_vR1S+1, rdna4.SImm(0))
		a.VDualMovB32(q6kC_vR1S+2, rdna4.SImm(0), q6kC_vR1S+3, rdna4.SImm(0))
		a.VDualDot2AccF32F16(q6kC_vR1S+0, rdna4.VReg(q6kC_vW1+0), curBuf+0, q6kC_vR1S+1, rdna4.VReg(q6kC_vW1+2), curBuf+2)
		a.VDualDot2AccF32F16(q6kC_vR1S+2, rdna4.VReg(q6kC_vW1+4), curBuf+4, q6kC_vR1S+3, rdna4.VReg(q6kC_vW1+6), curBuf+6)
		a.VDualDot2AccF32F16(q6kC_vR1S+0, rdna4.VReg(q6kC_vW1+1), curBuf+1, q6kC_vR1S+1, rdna4.VReg(q6kC_vW1+3), curBuf+3)
		a.VDualDot2AccF32F16(q6kC_vR1S+2, rdna4.VReg(q6kC_vW1+5), curBuf+5, q6kC_vR1S+3, rdna4.VReg(q6kC_vW1+7), curBuf+7)
		for q := range uint32(4) {
			a.VDualFmacF32(q6kC_vAcc+dt*2+0, rdna4.VReg(q6kC_vSc0+q), q6kC_vS0+q, q6kC_vAcc+dt*2+1, rdna4.VReg(q6kC_vSc1+q), q6kC_vR1S+q)
		}
		if dt+1 < 8 {
			a.SCmpLeU32(q6kC_sBatchT, rdna4.SImm(dt+1))
			a.SCBranchSCC1("dot_done")
		}
	}
	a.Label("dot_done")
	a.SBarrier()
}

func emitQ6KCoopStoreRowBatch(a *rdna4.Asm, idx, sRow uint32) {
	a.SCmpGeU32(sRow, q6kC_sRows)
	a.SCBranchSCC1(fmt.Sprintf("ep_skip_%d", idx))
	a.SLshlB32(q6kC_sTmp0, sRow, rdna4.SImm(2))
	for t := range uint32(8) {
		if t > 0 {
			a.SCmpLeU32(q6kC_sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1(fmt.Sprintf("ep_done_%d", idx))
		}
		vReg := q6kC_vAcc + t*2 + idx
		rdna4.EmitWave32ReduceSumF32(a, vReg, q6kC_vS0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32(vReg, q6kC_sScale, vReg)
		a.VMovB32(q6kC_vS0, q6kC_sTmp0)
		a.SCmpEqU32(q6kC_sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("ep_ow_%d_%d", idx, t))
		a.GlobalLoadB32(q6kC_vS0+1, q6kC_vS0, q6kC_sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(vReg, rdna4.VReg(vReg), q6kC_vS0+1)
		a.Label(fmt.Sprintf("ep_ow_%d_%d", idx, t))
		a.GlobalStoreB32(q6kC_vS0, vReg, q6kC_sYLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		if t+1 < 8 {
			a.SAddCoU32(q6kC_sTmp0, q6kC_sTmp0, q6kC_sRowsBytes)
		}
	}
	a.Label(fmt.Sprintf("ep_done_%d", idx))
	a.Label(fmt.Sprintf("ep_skip_%d", idx))
}

func buildMatVecQ6K2RCoopRawCoreTH(name string, rowsPerWave int, thW, thX uint32) rdna4.KernelSpec {
	_ = thX
	numRowPairs := uint32(rowsPerWave / 2)
	a := rdna4.NewAsm()
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(q6kC_sWLo, 0, 0x00)
	a.SLoadB64(q6kC_sYLo, 0, 0x10)
	a.SLoadB128(q6kC_sRows, 0, 0x28)
	a.SLoadB32(q6kC_sBatchT, 0, 0x38)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(q6kC_sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SLshrB32(q6kC_sNPairs, q6kC_sCols, rdna4.SImm(9))
	a.SCmpEqU32(q6kC_sNPairs, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(q6kC_sRow0, 2, uint32(4*rowsPerWave))
	a.SCmpGeU32(q6kC_sRow0, q6kC_sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(q6kC_sNB, q6kC_sCols, rdna4.SImm(8))
	a.SMulI32Lit(q6kC_sRowBytes, q6kC_sNB, 210)
	a.SLshlB32(q6kC_sQHPlane, q6kC_sNB, rdna4.SImm(7))
	a.SMulI32Lit(q6kC_sScPlane, q6kC_sNB, 192)
	a.SMulI32Lit(q6kC_sDPlane, q6kC_sNB, 208)
	a.SLshlB32(q6kC_sColsBytes, q6kC_sCols, rdna4.SImm(2))
	a.SLshlB32(q6kC_sRowsBytes, q6kC_sRows, rdna4.SImm(2))
	a.SSubCoU32(q6kC_sRowsLast, q6kC_sRows, rdna4.SImm(1))
	a.SMovB32Lit(q6kC_sNeg32, 0xC2000000)

	a.VLshlrevB32(q6kC_vXGlobOff, rdna4.SImm(4), 0)
	a.VLshlrevB32(q6kC_vXStoreOff, rdna4.SImm(3), 0)
	a.VLshrrevB32(q6kC_vS0+1, rdna4.SImm(5), 0)
	a.VReadLaneB32(q6kC_sSubID, q6kC_vS0+1, rdna4.SImm(0))
	a.VAndB32(q6kC_vS0+0, rdna4.SImm(31), 0)

	a.SLshlB32(q6kC_sTmp0, q6kC_sSubID, rdna4.SImm(1))
	a.SAddCoU32(q6kC_sRow0, q6kC_sRow0, q6kC_sTmp0)
	a.SAddCoU32(q6kC_sRow1, q6kC_sRow0, rdna4.SImm(1))
	a.SMovB32(q6kC_sPairIdx, rdna4.SImm(0))
	a.SMinU32(q6kC_sR0Clamped, q6kC_sRow0, q6kC_sRowsLast)
	a.SMinU32(q6kC_sR1Clamped, q6kC_sRow1, q6kC_sRowsLast)
	emitQ6KCoopRowPlanePtrs(a)
	emitQ6KLaneOffsets(a, q6kLaneOffArgs{
		vLane: q6kC_vS0 + 0, vOffQL: q6kC_vOffQL, vOffQH: q6kC_vOffQH,
		vOffSc: q6kC_vOffSc, vOffD: q6kC_vOffD, vXOff: q6kC_vXOff,
		vT0: q6kC_vS0 + 1, vT1: q6kC_vS0 + 2, vT2: q6kC_vS0 + 3, fp16X: true,
	})

	emitQ6KCoopLoadPair2R(a, thW)
	a.SWaitLoadCnt(0)
	emitQ6KCoopCommitPair2R(a)

	a.Label("row_loop")
	a.SMovB32(q6kC_sCurXLo, q6kC_sXLo)
	a.SMovB32(q6kC_sCurXHi, q6kC_sXHi)
	a.SMovB32(q6kC_sP, rdna4.SImm(0))
	for t := range uint32(8) {
		a.VDualMovB32(q6kC_vAcc+t*2+0, rdna4.SImm(0), q6kC_vAcc+t*2+1, rdna4.SImm(0))
	}

	a.Label("pair_loop")
	emitQ6KCoopAdvancePtrs(a, numRowPairs)
	emitQ6KCoopStageX(a)
	a.SCmpEqU32(q6kC_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_pref")
	emitQ6KCoopLoadPair2R(a, thW)
	a.Label("skip_pref")
	emitDecodeQ6KScales1Reg(a, q6kC_vCurSc0, q6kC_vCurD0, q6kC_vSc0)
	emitQ6KCoopDecodeToFP16x2(a, q6kC_vW0, q6kC_vCurQl0_0, q6kC_vCurQl320, q6kC_vCurQh_0)
	emitDecodeQ6KScales1Reg(a, q6kC_vCurSc1, q6kC_vCurD1, q6kC_vSc1)
	emitQ6KCoopDecodeToFP16x2(a, q6kC_vW1, q6kC_vCurQl0_1, q6kC_vCurQl321, q6kC_vCurQh_1)
	emitQ6KCoopDotLoop(a)

	a.SCmpEqU32(q6kC_sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("pair_done")
	a.SWaitLoadCnt(0)
	emitQ6KCoopCommitPair2R(a)
	a.SCmpEqU32(q6kC_sHasNext, rdna4.SImm(1))
	a.SCBranchSCC0("pair_done")
	a.SAddCoU32Lit(q6kC_sCurXLo, q6kC_sCurXLo, 2048)
	a.SAddCoCiU32(q6kC_sCurXHi, q6kC_sCurXHi, rdna4.SImm(0))
	a.SBranch("pair_loop")
	a.Label("pair_done")

	emitQ6KCoopStoreRowBatch(a, 0, q6kC_sRow0)
	emitQ6KCoopStoreRowBatch(a, 1, q6kC_sRow1)
	if numRowPairs > 1 {
		a.SAddCoU32(q6kC_sRow0, q6kC_sRow0, rdna4.SImm(8))
		a.SAddCoU32(q6kC_sRow1, q6kC_sRow0, rdna4.SImm(1))
		a.SAddCoU32(q6kC_sPairIdx, q6kC_sPairIdx, rdna4.SImm(1))
		a.SCmpLtU32(q6kC_sPairIdx, rdna4.SImm(numRowPairs))
		a.SCBranchSCC1("row_loop")
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
	return finalizeMatVecQ6KSpec(name, a, 96, 64, 8*1024, true)
}
