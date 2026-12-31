package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

func (c *moeGateUpRawCtx) emitOuterKLoop() {
	a := c.a
	a.SMovB32(mgu_sKOuter, rdna4.SImm(0))
	a.SMovB32(mgu_sB256, rdna4.SImm(0))
	if c.isM256 {
		c.emitKLoopM256()
		return
	}
	c.emitKLoopStd()
}

func (c *moeGateUpRawCtx) emitPrefetchB256M256(tag string) {
	a := c.a
	a.SLshlB32(mgu_sTmp0, mgu_sB256, rdna4.SImm(2))
	a.SAddCoU32(mgu_sPtrLo, mgu_sXScLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sXScHi, rdna4.SImm(0))
	a.SMovB32Lit(mgu_sTmp1, uint32(c.mTile))
	a.VCmpGtU32(mgu_sTmp1, mgu_vLid)
	a.SAndSaveExecB32(mgu_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(tag + "_skip_xsc")
	a.GlobalLoadB32(mgu_vPrefW+4, mgu_vXScOff, mgu_sPtrLo, 0)
	a.Label(tag + "_skip_xsc")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)

	if c.isIQ2S {
		a.SMulI32Lit(mgu_sTmp0, mgu_sB256, 82)
		a.SAddCoU32(mgu_sPtrLo, mgu_sWGateBaseLo, mgu_sTmp0)
		a.SAddCoCiU32(mgu_sPtrHi, mgu_sWGateBaseHi, rdna4.SImm(0))
		a.VAndB32(mgu_vT0, rdna4.SImm(3), mgu_vLid)
		a.VLshlrevB32(mgu_vT1, rdna4.SImm(1), mgu_vT0)
		a.VAddNcU32(mgu_vT1, rdna4.VReg(mgu_vWOff), mgu_vT1)
		a.VLshlrevB32(mgu_vT2, rdna4.SImm(3), mgu_vT0)
		a.VAddNcU32(mgu_vT2, rdna4.VReg(mgu_vWOff), mgu_vT2)
		a.SClause(4)
		a.GlobalLoadB64(mgu_vPrefW+0, mgu_vT2, mgu_sPtrLo, 2)
		a.GlobalLoadB64(mgu_vPrefW+2, mgu_vT2, mgu_sPtrLo, 34)
		a.GlobalLoadU16(mgu_vMeta0, mgu_vT1, mgu_sPtrLo, 66)
		a.GlobalLoadU16(mgu_vMeta1, mgu_vT1, mgu_sPtrLo, 74)
		a.GlobalLoadU16(mgu_vPrefW+5, mgu_vWOff, mgu_sPtrLo, 0)
	} else {
		a.SMulI32Lit(mgu_sTmp0, mgu_sB256, 66)
		a.SAddCoU32(mgu_sPtrLo, mgu_sWGateBaseLo, mgu_sTmp0)
		a.SAddCoCiU32(mgu_sPtrHi, mgu_sWGateBaseHi, rdna4.SImm(0))
		a.VAndB32(mgu_vT0, rdna4.SImm(3), mgu_vLid)
		a.VLshlrevB32(mgu_vT2, rdna4.SImm(3), mgu_vT0)
		a.VAddNcU32(mgu_vT2, rdna4.VReg(mgu_vWOff), mgu_vT2)
		a.SClause(2)
		a.GlobalLoadB64(mgu_vPrefW+0, mgu_vT2, mgu_sPtrLo, 2)
		a.GlobalLoadB64(mgu_vPrefW+2, mgu_vT2, mgu_sPtrLo, 34)
		a.GlobalLoadU16(mgu_vPrefW+5, mgu_vWOff, mgu_sPtrLo, 0)
	}
	a.SAddCoU32(mgu_sPtrLo, mgu_sXS8Lo, mgu_sKOuter)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sXS8Hi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalLoadB128(mgu_vPrefX0, mgu_vXOff0, mgu_sPtrLo, 0)
	a.GlobalLoadB128(mgu_vPrefX1, mgu_vXOff1, mgu_sPtrLo, 0)
}

func (c *moeGateUpRawCtx) emitKLoopM256() {
	a := c.a
	c.emitPrefetchB256M256("prol")
	a.Label("kouter_loop")
	for r := range uint32(64) {
		a.VMovB32(mgu_vCS32+r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)

	a.SMovB32Lit(mgu_sTmp1, uint32(c.mTile))
	a.VCmpGtU32(mgu_sTmp1, mgu_vLid)
	a.SAndSaveExecB32(mgu_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_xsc_st")
	a.VCndMaskB32E64(mgu_vPrefW+4, rdna4.SImm(0), rdna4.VReg(mgu_vPrefW+4), mgu_sSaveExec2)
	a.VLshlrevB32(mgu_vT1, rdna4.SImm(2), mgu_vLid)
	a.DSStoreB32(mgu_vT1, mgu_vPrefW+4, c.ldsXSc)
	a.Label("skip_xsc_st")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)

	a.SMovB32Lit(mgu_sTmp0, 0x11111111)
	a.SAndSaveExecB32(mgu_sSaveExec, mgu_sTmp0)
	a.VCvtF32F16E64(mgu_vPrefW+5, rdna4.VReg(mgu_vPrefW+5), false)
	a.VMulF32(mgu_vPrefW+5, mgu_sFourThirds, mgu_vPrefW+5)
	a.VAndB32(mgu_vPrefW+5, rdna4.VReg(mgu_vWRowMask), mgu_vPrefW+5)
	a.VLshrrevB32(mgu_vT3, rdna4.SImm(2), mgu_vLid)
	a.VLshlrevB32(mgu_vT3, rdna4.SImm(2), mgu_vT3)
	a.DSStoreB32(mgu_vT3, mgu_vPrefW+5, c.ldsD)
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)

	if c.isIQ2S {
		c.emitPrepM256IQ2S(0)
		a.SClause(1)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX0, c.ldsA)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX1, c.ldsA+uint16((c.mTile/2)*int(c.smStrideB)))
		a.SWaitDSCnt(0)
		c.emitDecodeM256IQ2SSafe()
		a.DSStoreB128(mgu_vSmWrW, mgu_vPrefW+4, c.ldsB)
	} else {
		c.emitPrepM256IQ2XXS(0)
		a.SClause(1)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX0, c.ldsA)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX1, c.ldsA+uint16((c.mTile/2)*int(c.smStrideB)))
		a.SWaitDSCnt(0)
		c.emitDecodeM256IQ2XXS()
		a.DSStoreB128(mgu_vSmWrW, mgu_vPrefW+4, c.ldsB)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	for sub := uint32(1); sub < 4; sub++ {
		a.SMovB32(mgu_sSubIdx, rdna4.SImm(sub))
		c.emitPrefetchSub(mgu_sSubIdx, fmt.Sprintf("pm%d", sub))
		if c.isIQ2S {
			c.emitPrepM256IQ2S(sub)
			c.emitWMMA64(true, c.emitDecodeM256IQ2SSafe)
		} else {
			c.emitPrepM256IQ2XXS(sub)
			c.emitWMMA64(true, c.emitDecodeM256IQ2XXS)
		}
		a.SWaitLoadCnt(0)
		a.SClause(2)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX0, c.ldsA)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX1, c.ldsA+uint16((c.mTile/2)*int(c.smStrideB)))
		a.DSStoreB128(mgu_vSmWrW, mgu_vPrefW+4, c.ldsB)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	a.SAddCoU32(mgu_sB256, mgu_sB256, rdna4.SImm(1))
	a.SAddCoU32Lit(mgu_sKOuter, mgu_sKOuter, 256)
	a.SCmpLtU32(mgu_sKOuter, mgu_sK)
	a.SCBranchSCC0("skip_next_b256")
	c.emitPrefetchB256M256("nxt")
	a.Label("skip_next_b256")
	c.emitWMMA64(false, nil)
	c.emitScaleAccum256()
	a.SCmpLtU32(mgu_sKOuter, mgu_sK)
	a.SCBranchSCC1("kouter_loop")
}

func (c *moeGateUpRawCtx) emitKLoopStd() {
	a := c.a
	a.Label("kouter_loop")
	a.SLshlB32(mgu_sTmp0, mgu_sB256, rdna4.SImm(2))
	a.SAddCoU32(mgu_sPtrLo, mgu_sXScLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sXScHi, rdna4.SImm(0))
	a.SMovB32Lit(mgu_sTmp1, uint32(c.mTile))
	a.VCmpGtU32(mgu_sTmp1, mgu_vLid)
	a.SAndSaveExecB32(mgu_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_xsc_ld")
	a.GlobalLoadB32(mgu_vB0+0, mgu_vXScOff, mgu_sPtrLo, 0)
	a.Label("skip_xsc_ld")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)

	if c.isIQ2S {
		a.SLshrB32(mgu_sTmp0, mgu_sB256, rdna4.SImm(1))
		a.SMulI32Lit(mgu_sTmp0, mgu_sTmp0, 164)
		a.SAddCoU32(mgu_sPtrLo, mgu_sWGateBaseLo, mgu_sTmp0)
		a.SAddCoCiU32(mgu_sPtrHi, mgu_sWGateBaseHi, rdna4.SImm(0))
		a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
		a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
		a.SCBranchSCC0("iq2s_meta_odd")
		a.SClause(2)
		a.GlobalLoadU16(mgu_vB0+1, mgu_vWOff, mgu_sPtrLo, 0)
		a.GlobalLoadB128(mgu_vB1+0, mgu_vWOff, mgu_sPtrLo, 64)
		a.GlobalLoadU16(mgu_vB1+4, mgu_vWOff, mgu_sPtrLo, 80)
		a.SBranch("iq2s_meta_issued")
		a.Label("iq2s_meta_odd")
		a.SClause(1)
		a.GlobalLoadU16(mgu_vB0+1, mgu_vWOff, mgu_sPtrLo, 82)
		a.GlobalLoadB128(mgu_vMeta0, mgu_vWOff, mgu_sPtrLo, 148)
		a.Label("iq2s_meta_issued")
	} else {
		a.SMulI32Lit(mgu_sTmp0, mgu_sB256, 66)
		a.SAddCoU32(mgu_sPtrLo, mgu_sWGateBaseLo, mgu_sTmp0)
		a.SAddCoCiU32(mgu_sPtrHi, mgu_sWGateBaseHi, rdna4.SImm(0))
		if !c.isTail {
			a.SMovB32Lit(mgu_sTmp0, 0x55555555)
			a.SAndSaveExecB32(mgu_sSaveExec, mgu_sTmp0)
			a.GlobalLoadU16(mgu_vB0+1, mgu_vWOff, mgu_sPtrLo, 0)
			a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)
		} else {
			a.GlobalLoadU16(mgu_vB0+1, mgu_vWOff, mgu_sPtrLo, 0)
		}
	}

	a.SMovB32(mgu_sSubIdx, rdna4.SImm(0))
	c.emitPrefetchSub(mgu_sSubIdx, "p0")
	for r := range uint32(64) {
		a.VMovB32(mgu_vCS32+r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	c.emitKLoopStdCommitMetaAndSubLoop()
}

func (c *moeGateUpRawCtx) emitKLoopStdCommitMetaAndSubLoop() {
	a := c.a
	a.SMovB32Lit(mgu_sTmp1, uint32(c.mTile))
	a.VCmpGtU32(mgu_sTmp1, mgu_vLid)
	a.SAndSaveExecB32(mgu_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_xsc_st")
	a.VCndMaskB32E64(mgu_vB0+0, rdna4.SImm(0), rdna4.VReg(mgu_vB0+0), mgu_sSaveExec2)
	a.VLshlrevB32(mgu_vT1, rdna4.SImm(2), mgu_vLid)
	a.DSStoreB32(mgu_vT1, mgu_vB0+0, c.ldsXSc)
	a.Label("skip_xsc_st")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)

	if c.isIQ2S {
		a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
		a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
		a.SCBranchSCC0("iq2s_meta_done")
		a.VAlignBitB32(mgu_vMeta0, rdna4.VReg(mgu_vB1+1), rdna4.VReg(mgu_vB1+0), rdna4.SImm(16))
		a.VAlignBitB32(mgu_vMeta1, rdna4.VReg(mgu_vB1+2), rdna4.VReg(mgu_vB1+1), rdna4.SImm(16))
		a.VAlignBitB32(mgu_vMeta2, rdna4.VReg(mgu_vB1+3), rdna4.VReg(mgu_vB1+2), rdna4.SImm(16))
		a.VAlignBitB32(mgu_vMeta3, rdna4.VReg(mgu_vB1+4), rdna4.VReg(mgu_vB1+3), rdna4.SImm(16))
		a.Label("iq2s_meta_done")
	}
	if !c.isTail {
		a.SMovB32Lit(mgu_sTmp0, 0x55555555)
		a.SAndSaveExecB32(mgu_sSaveExec, mgu_sTmp0)
		a.VCvtF32F16E64(mgu_vB0+1, rdna4.VReg(mgu_vB0+1), false)
		a.VMulF32(mgu_vB0+1, mgu_sFourThirds, mgu_vB0+1)
		a.VAndB32(mgu_vB0+1, rdna4.VReg(mgu_vWRowMask), mgu_vB0+1)
		a.VLshrrevB32(mgu_vT3, rdna4.SImm(1), mgu_vLid)
		a.VLshlrevB32(mgu_vT3, rdna4.SImm(2), mgu_vT3)
		a.DSStoreB32(mgu_vT3, mgu_vB0+1, c.ldsD)
		a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)
	} else {
		a.VCvtF32F16E64(mgu_vB0+1, rdna4.VReg(mgu_vB0+1), false)
		a.VMulF32(mgu_vB0+1, mgu_sFourThirds, mgu_vB0+1)
		a.VAndB32(mgu_vB0+1, rdna4.VReg(mgu_vWRowMask), mgu_vB0+1)
		a.VLshlrevB32(mgu_vT3, rdna4.SImm(2), mgu_vLid)
		a.DSStoreB32(mgu_vT3, mgu_vB0+1, c.ldsD)
	}

	c.emitCommitSub(mgu_sSubIdx, "c0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(mgu_sSubIdx, rdna4.SImm(1))
	a.Label("sub_loop")
	c.emitPrefetchSub(mgu_sSubIdx, "pm")
	c.emitWMMA64(true, nil)
	a.SWaitLoadCnt(0)
	c.emitCommitSub(mgu_sSubIdx, "cm")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32(mgu_sSubIdx, mgu_sSubIdx, rdna4.SImm(1))
	a.SCmpLtU32(mgu_sSubIdx, rdna4.SImm(4))
	a.SCBranchSCC1("sub_loop")

	c.emitWMMA64(false, nil)
	c.emitScaleAccum256()

	a.SAddCoU32(mgu_sB256, mgu_sB256, rdna4.SImm(1))
	a.SAddCoU32Lit(mgu_sKOuter, mgu_sKOuter, 256)
	a.SCmpLtU32(mgu_sKOuter, mgu_sK)
	a.SCBranchSCC1("kouter_loop")
}

func (c *moeGateUpRawCtx) emitFastWaveMax(vVal, vTmp uint32) {
	a := c.a
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, mgu_sPermX4Lo, mgu_sPermX4Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, mgu_sPermX8Lo, mgu_sPermX8Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
}

func (c *moeGateUpRawCtx) emitFastWaveMax2(vA0, vA1, vT0, vT1 uint32) {
	a := c.a
	a.VMaxNumF32DPP(vA0, vA0, vA0, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vA1, vA1, vA1, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vA0, vA0, vA0, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(vA1, vA1, vA1, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vT0, vA0, mgu_sPermX4Lo, mgu_sPermX4Hi)
	a.VPermLane16B32(vT1, vA1, mgu_sPermX4Lo, mgu_sPermX4Hi)
	a.VMaxNumF32(vA0, rdna4.VReg(vA0), vT0)
	a.VMaxNumF32(vA1, rdna4.VReg(vA1), vT1)
	a.VPermLane16B32(vT0, vA0, mgu_sPermX8Lo, mgu_sPermX8Hi)
	a.VPermLane16B32(vT1, vA1, mgu_sPermX8Lo, mgu_sPermX8Hi)
	a.VMaxNumF32(vA0, rdna4.VReg(vA0), vT0)
	a.VMaxNumF32(vA1, rdna4.VReg(vA1), vT1)
	a.VPermLaneX16B32(vT0, vA0, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(vT1, vA1, rdna4.SImm(0), rdna4.SImm(0))
	a.VMaxNumF32(vA0, rdna4.VReg(vA0), vT0)
	a.VMaxNumF32(vA1, rdna4.VReg(vA1), vT1)
}

func (c *moeGateUpRawCtx) emitExactDiv(vDst, numSrc, vDen uint32) {
	a := c.a
	r, errV, q := uint32(mgu_vANxt+0), uint32(mgu_vANxt+1), uint32(mgu_vANxt+2)
	a.VRcpF32(r, rdna4.VReg(vDen))
	a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
	a.VMulF32(q, numSrc, r)
	a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
	a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
}

type mguPackStoreArgs struct {
	vSwi     uint32
	vMax     uint32
	vOutRow  uint32
	colOff32 uint32
	writeSc  bool
	scOff    uint32
	tag      string
}

func (c *moeGateUpRawCtx) emitPackStore32(p mguPackStoreArgs) {
	a := c.a
	a.VMulF32(mgu_vT4, mgu_sInv127, p.vMax)
	c.emitExactDiv(mgu_vT5, mgu_sF127, p.vMax)
	a.VCmpLtF32(mgu_sFTiny, p.vMax)
	a.VCndMaskB32E64(mgu_vT5, rdna4.SImm(0), rdna4.VReg(mgu_vT5), rdna4.RegVccLo)

	if p.writeSc {
		a.SAndSaveExecB32(mgu_sSaveExec, rdna4.SImm(1))
		a.SCBranchExecZ(p.tag + "_skip_sc")
		if c.quantBlk == 64 {
			a.SLshrB32(mgu_sTmp0, mgu_sTileNBase, rdna4.SImm(6))
		} else {
			a.SLshrB32(mgu_sTmp0, mgu_sTileNBase, rdna4.SImm(5))
		}
		if p.scOff > 0 {
			a.SAddCoU32(mgu_sTmp0, mgu_sTmp0, rdna4.SImm(p.scOff))
		}
		a.SCmpLtU32(mgu_sTmp0, mgu_sNBlkQ)
		a.SCBranchSCC0(p.tag + "_skip_sc")
		a.VMulLoU32(mgu_vT2, rdna4.VReg(p.vOutRow), mgu_sNBlkQ)
		a.VAddNcU32(mgu_vT2, mgu_sTmp0, mgu_vT2)
		a.VLshlrevB32(mgu_vT2, rdna4.SImm(2), mgu_vT2)
		a.GlobalStoreB32(mgu_vT2, mgu_vT4, mgu_sOutScLo, 0)
		a.Label(p.tag + "_skip_sc")
		a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)
	}

	a.VMulF32(mgu_vT4, rdna4.VReg(p.vSwi), mgu_vT5)
	a.VRndneF32(mgu_vT4, rdna4.VReg(mgu_vT4))
	a.VMaxNumF32(mgu_vT4, mgu_sFNeg127, mgu_vT4)
	a.VMinNumF32(mgu_vT4, mgu_sF127, mgu_vT4)
	a.VCvtI32F32(mgu_vT4, rdna4.VReg(mgu_vT4))
	a.VAndB32Lit(mgu_vT4, 0xFF, mgu_vT4)
	a.VMovB32DPP(mgu_vT5, mgu_vT4, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VLshlAddU32(mgu_vT4, rdna4.VReg(mgu_vT5), rdna4.SImm(8), rdna4.VReg(mgu_vT4))
	a.VMovB32DPP(mgu_vT5, mgu_vT4, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VLshlAddU32(mgu_vT4, rdna4.VReg(mgu_vT5), rdna4.SImm(16), rdna4.VReg(mgu_vT4))

	a.SMovB32Lit(mgu_sTmp1, 0x11111111)
	a.SAndSaveExecB32(mgu_sSaveExec, mgu_sTmp1)
	a.SCBranchExecZ(p.tag + "_skip_q")
	a.SLshrB32(mgu_sTmp0, mgu_sTileNBase, rdna4.SImm(2))
	if p.colOff32 > 0 {
		a.SAddCoU32(mgu_sTmp0, mgu_sTmp0, rdna4.SImm(p.colOff32/4))
	}
	a.VLshrrevB32(mgu_vT2, rdna4.SImm(2), mgu_vT1)
	a.VAddNcU32(mgu_vT2, mgu_sTmp0, mgu_vT2)
	a.VCmpGtU32(mgu_sNDiv4, mgu_vT2)
	a.SAndSaveExecB32(mgu_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ(p.tag + "_skip_q2")
	a.VMulLoU32(mgu_vT5, rdna4.VReg(p.vOutRow), mgu_sNDiv4)
	a.VAddNcU32(mgu_vT5, rdna4.VReg(mgu_vT5), mgu_vT2)
	a.VLshlrevB32(mgu_vT5, rdna4.SImm(2), mgu_vT5)
	a.GlobalStoreB32(mgu_vT5, mgu_vT4, mgu_sOutS8Lo, 0)
	a.Label(p.tag + "_skip_q2")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec2)
	a.Label(p.tag + "_skip_q")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)
}

func (c *moeGateUpRawCtx) emitEpiSwiGLUPair(colOff, scOff uint32, tag string) {
	a := c.a
	a.VMulF32(mgu_vT4, mgu_sNegLog2E, mgu_vC0+0)
	a.VMulF32(mgu_vT5, mgu_sNegLog2E, mgu_vC0+2)
	a.VMinNumF32(mgu_vT4, mgu_sFourThirds, mgu_vT4)
	a.VMinNumF32(mgu_vT5, mgu_sFourThirds, mgu_vT5)
	a.VExpF32(mgu_vT4, rdna4.VReg(mgu_vT4))
	a.VExpF32(mgu_vT5, rdna4.VReg(mgu_vT5))
	a.VAddF32(mgu_vT4, rdna4.SFltPos1, mgu_vT4)
	a.VAddF32(mgu_vT5, rdna4.SFltPos1, mgu_vT5)
	c.emitExactDiv(mgu_vT4, rdna4.SFltPos1, mgu_vT4)
	c.emitExactDiv(mgu_vT5, rdna4.SFltPos1, mgu_vT5)
	a.VMulF32(mgu_vC0+0, rdna4.VReg(mgu_vC0+0), mgu_vT4)
	a.VMulF32(mgu_vC0+2, rdna4.VReg(mgu_vC0+2), mgu_vT5)
	a.VMulF32(mgu_vC0+0, rdna4.VReg(mgu_vC0+0), mgu_vC0+1)
	a.VMulF32(mgu_vC0+2, rdna4.VReg(mgu_vC0+2), mgu_vC0+3)
	if !c.isTail {
		a.SAddCoU32(mgu_sRowBytes, mgu_sRowBytes, mgu_sOutOff)
		a.VMovB32(mgu_vC0+7, mgu_sRowBytes)
	}
	if c.quantBlk == 64 {
		a.VAndB32Lit(mgu_vC0+4, 0x7FFFFFFF, mgu_vC0+0)
		a.VAndB32Lit(mgu_vC0+5, 0x7FFFFFFF, mgu_vC0+2)
		a.VMaxNumF32(mgu_vC0+4, rdna4.VReg(mgu_vC0+4), mgu_vC0+5)
		c.emitFastWaveMax(mgu_vC0+4, mgu_vT4)
		c.emitPackStore32(mguPackStoreArgs{mgu_vC0 + 0, mgu_vC0 + 4, mgu_vC0 + 7, colOff, true, scOff, tag + "_0"})
		c.emitPackStore32(mguPackStoreArgs{mgu_vC0 + 2, mgu_vC0 + 4, mgu_vC0 + 7, colOff + 32, false, scOff, tag + "_1"})
		return
	}
	a.VAndB32Lit(mgu_vC0+4, 0x7FFFFFFF, mgu_vC0+0)
	a.VAndB32Lit(mgu_vC0+5, 0x7FFFFFFF, mgu_vC0+2)
	c.emitFastWaveMax2(mgu_vC0+4, mgu_vC0+5, mgu_vT4, mgu_vT5)
	c.emitPackStore32(mguPackStoreArgs{mgu_vC0 + 0, mgu_vC0 + 4, mgu_vC0 + 7, colOff, true, scOff * 2, tag + "_0"})
	c.emitPackStore32(mguPackStoreArgs{mgu_vC0 + 2, mgu_vC0 + 5, mgu_vC0 + 7, colOff + 32, true, scOff*2 + 1, tag + "_1"})
}

func (c *moeGateUpRawCtx) emitEpilogue() {
	a := c.a
	a.SBarrier()
	a.SMovB32Lit(mgu_sFourThirds, 0x42C80000)
	a.VLshrrevB32(mgu_vT0, rdna4.SImm(5), mgu_vLid)
	a.VAndB32(mgu_vT1, rdna4.SImm(31), mgu_vLid)
	a.VAndB32(mgu_vT2, rdna4.SImm(15), mgu_vT1)
	a.VLshrrevB32(mgu_vT3, rdna4.SImm(4), mgu_vT1)
	a.VLshlrevB32(mgu_vT3, rdna4.SImm(3), mgu_vT3)
	if !c.isTail {
		c.emitEpilogueNormal()
		return
	}
	c.emitEpilogueTail()
}

func (c *moeGateUpRawCtx) emitEpilogueNormal() {
	a := c.a
	epiUOff := mguLdsEpiU
	if c.isM256 {
		epiUOff = 16384
	}
	a.VLshrrevB32(mgu_vB0, rdna4.SImm(2), mgu_vT0)
	a.VLshlrevB32(mgu_vB1, rdna4.SImm(4), mgu_vB0)
	a.VAddNcU32(mgu_vB1, rdna4.VReg(mgu_vB1), mgu_vT3)
	a.VLshlrevB32(mgu_vB1, rdna4.SImm(8), mgu_vB1)
	a.VLshrrevB32(mgu_vA, rdna4.SImm(1), mgu_vT0)
	a.VAndB32(mgu_vA, rdna4.SImm(1), mgu_vA)
	a.VLshlrevB32(mgu_vA, rdna4.SImm(5), mgu_vA)
	a.VAddNcU32(mgu_vA, rdna4.VReg(mgu_vA), mgu_vT2)
	a.VLshlrevB32(mgu_vA, rdna4.SImm(2), mgu_vA)
	a.VAddNcU32(mgu_vSmWrW, rdna4.VReg(mgu_vB1), mgu_vA)
	a.VReadLaneB32(mgu_sB256, mgu_vT0, rdna4.SImm(0))
	a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC1("epi_is_gate")
	a.VAddNcU32Lit(mgu_vSmWrW, uint32(epiUOff), mgu_vSmWrW)
	a.Label("epi_is_gate")

	for hm := range uint32(4) {
		for hn := range uint32(2) {
			accBase := hm*16 + hn*8
			a.SClause(7)
			for e := range uint32(8) {
				a.DSStoreB32(mgu_vSmWrW, accBase+e, uint16(e*256+hn*64))
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()
		for rr := range uint32(4) {
			a.SLshlB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(2))
			if rr > 0 {
				a.SAddCoU32(mgu_sTmp1, mgu_sTmp1, rdna4.SImm(rr))
			}
			a.SLshrB32(mgu_sRowBytes, mgu_sTmp1, rdna4.SImm(4))
			a.SLshlB32(mgu_sRowBytes, mgu_sRowBytes, rdna4.SImm(6))
			a.SAndB32(mgu_sKOuter, mgu_sTmp1, rdna4.SImm(15))
			a.SAddCoU32(mgu_sRowBytes, mgu_sRowBytes, mgu_sKOuter)
			if hm > 0 {
				a.SAddCoU32(mgu_sRowBytes, mgu_sRowBytes, rdna4.SImm(hm*16))
			}
			a.SAddCoU32(mgu_sRowBytes, mgu_sRowBytes, mgu_sMLocalBase)
			a.SCmpLtU32(mgu_sRowBytes, mgu_sTokCnt)
			a.SCBranchSCC0(fmt.Sprintf("skip_row_%d_%d", hm, rr))
			a.SLshlB32(mgu_sTmp1, mgu_sTmp1, rdna4.SImm(8))
			a.VLshlAddU32(mgu_vT4, rdna4.VReg(mgu_vT1), rdna4.SImm(2), mgu_sTmp1)
			a.SClause(3)
			a.DSLoadB32(mgu_vC0+0, mgu_vT4, mguLdsEpiG)
			a.DSLoadB32(mgu_vC0+1, mgu_vT4, epiUOff)
			a.DSLoadB32(mgu_vC0+2, mgu_vT4, mguLdsEpiG+128)
			a.DSLoadB32(mgu_vC0+3, mgu_vT4, epiUOff+128)
			a.SWaitDSCnt(0)
			c.emitEpiSwiGLUPair(0, 0, fmt.Sprintf("e_%d_%d", hm, rr))
			a.Label(fmt.Sprintf("skip_row_%d_%d", hm, rr))
		}
		if hm < 3 {
			a.SBarrier()
		}
	}
}

func (c *moeGateUpRawCtx) emitEpilogueTail() {
	a := c.a
	a.VAndB32(mgu_vA, rdna4.SImm(3), mgu_vT0)
	a.VLshlrevB32(mgu_vA, rdna4.SImm(5), mgu_vA)
	a.VAddNcU32(mgu_vA, rdna4.VReg(mgu_vA), mgu_vT2)
	a.VLshlrevB32(mgu_vA, rdna4.SImm(2), mgu_vA)
	a.VLshlAddU32(mgu_vSmWrW, rdna4.VReg(mgu_vT3), rdna4.SImm(9), rdna4.VReg(mgu_vA))
	a.VReadLaneB32(mgu_sB256, mgu_vT0, rdna4.SImm(0))
	a.SLshrB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(2))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC1("tail_epi_gate")
	a.VAddNcU32Lit(mgu_vSmWrW, uint32(mguLdsEpiU), mgu_vSmWrW)
	a.Label("tail_epi_gate")

	for hm := range uint32(4) {
		for hn := range uint32(2) {
			accBase := hm*16 + hn*8
			for e := range uint32(8) {
				a.DSStoreB32(mgu_vSmWrW, accBase+e, uint16(e*512+hn*64))
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()
		for rr := range uint32(2) {
			a.SLshlB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
			if rr > 0 {
				a.SAddCoU32(mgu_sTmp1, mgu_sTmp1, rdna4.SImm(rr))
			}
			a.SAddCoU32(mgu_sRowBytes, mgu_sTmp1, rdna4.SImm(hm*16))
			a.SAddCoU32(mgu_sRowBytes, mgu_sRowBytes, mgu_sMLocalBase)
			a.SCmpLtU32(mgu_sRowBytes, mgu_sTokCnt)
			a.SCBranchSCC0(fmt.Sprintf("tskip_%d_%d", hm, rr))
			a.SAddCoU32(mgu_sRowBytes, mgu_sRowBytes, mgu_sOutOff)
			a.VMovB32(mgu_vC0+7, mgu_sRowBytes)
			a.SLshlB32(mgu_sSubIdx, mgu_sTmp1, rdna4.SImm(9))
			for pair := range uint32(2) {
				a.VLshlAddU32(mgu_vT4, rdna4.VReg(mgu_vT1), rdna4.SImm(2), mgu_sSubIdx)
				pOff := uint16(pair * 256)
				a.SClause(3)
				a.DSLoadB32(mgu_vC0+0, mgu_vT4, mguLdsEpiG+pOff)
				a.DSLoadB32(mgu_vC0+1, mgu_vT4, mguLdsEpiU+pOff)
				a.DSLoadB32(mgu_vC0+2, mgu_vT4, mguLdsEpiG+pOff+128)
				a.DSLoadB32(mgu_vC0+3, mgu_vT4, mguLdsEpiU+pOff+128)
				a.SWaitDSCnt(0)
				c.emitEpiSwiGLUPair(pair*64, pair, fmt.Sprintf("te_%d_%d_%d", hm, rr, pair))
			}
			a.Label(fmt.Sprintf("tskip_%d_%d", hm, rr))
		}
		if hm < 3 {
			a.SBarrier()
		}
	}
}
