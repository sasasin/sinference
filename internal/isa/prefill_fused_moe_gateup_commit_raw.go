package isa

import "github.com/sasasin/sinference/internal/rdna4"

func (c *moeGateUpRawCtx) emitPrefetchSub(sSubArg uint32, tag string) {
	a := c.a
	a.SLshlB32(mgu_sTmp0, sSubArg, rdna4.SImm(6))
	a.SAddCoU32(mgu_sTmp0, mgu_sKOuter, mgu_sTmp0)
	a.SAddCoU32(mgu_sPtrLo, mgu_sXS8Lo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sXS8Hi, rdna4.SImm(0))
	if !c.isTail {
		a.SClause(1)
		a.GlobalLoadB128(mgu_vPrefX0, mgu_vXOff0, mgu_sPtrLo, 0)
		a.GlobalLoadB128(mgu_vPrefX1, mgu_vXOff1, mgu_sPtrLo, 0)
	} else {
		a.GlobalLoadB128(mgu_vPrefX0, mgu_vXOff0, mgu_sPtrLo, 0)
	}
	if c.isM256 {
		return
	}
	if c.isIQ2S {
		c.emitPrefetchSubIQ2S(sSubArg, tag)
		return
	}
	c.emitPrefetchSubIQ2XXS(sSubArg, tag)
}

func (c *moeGateUpRawCtx) emitPrefetchSubIQ2S(sSubArg uint32, tag string) {
	a := c.a
	a.SLshrB32(mgu_sTmp0, mgu_sB256, rdna4.SImm(1))
	a.SMulI32Lit(mgu_sTmp0, mgu_sTmp0, 164)
	a.SLshlB32(mgu_sTmp1, sSubArg, rdna4.SImm(3))
	a.SAddCoU32(mgu_sTmp0, mgu_sTmp0, mgu_sTmp1)
	a.SAddCoU32(mgu_sPtrLo, mgu_sWGateBaseLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sWGateBaseHi, rdna4.SImm(0))
	if !c.isTail {
		a.VAndB32(mgu_vT0, rdna4.SImm(1), mgu_vLid)
		a.VLshlAddU32(mgu_vT1, rdna4.VReg(mgu_vT0), rdna4.SImm(2), rdna4.VReg(mgu_vWOff))
		a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
		a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
		a.SCBranchSCC0(tag + "_m128_odd")
		a.SClause(1)
		a.GlobalLoadB64(mgu_vPrefW+0, mgu_vT1, mgu_sPtrLo, 0)
		a.GlobalLoadB64(mgu_vPrefW+2, mgu_vT1, mgu_sPtrLo, 32)
		a.SBranch(tag + "_m128_ld")
		a.Label(tag + "_m128_odd")
		a.SClause(1)
		a.GlobalLoadB32(mgu_vPrefW+0, mgu_vT1, mgu_sPtrLo, 84)
		a.GlobalLoadB32(mgu_vPrefW+1, mgu_vT1, mgu_sPtrLo, 116)
		a.Label(tag + "_m128_ld")
		return
	}
	a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_tail_odd")
	a.SClause(1)
	a.GlobalLoadB128(mgu_vPrefW+0, mgu_vWOff, mgu_sPtrLo, 0)
	a.GlobalLoadB128(mgu_vPrefW+4, mgu_vWOff, mgu_sPtrLo, 32)
	a.SBranch(tag + "_tail_ld")
	a.Label(tag + "_tail_odd")
	a.SClause(1)
	a.GlobalLoadB64(mgu_vPrefW+0, mgu_vWOff, mgu_sPtrLo, 84)
	a.GlobalLoadB64(mgu_vPrefW+2, mgu_vWOff, mgu_sPtrLo, 116)
	a.Label(tag + "_tail_ld")
}

func (c *moeGateUpRawCtx) emitPrefetchSubIQ2XXS(sSubArg uint32, tag string) {
	a := c.a
	a.SLshrB32(mgu_sTmp0, mgu_sB256, rdna4.SImm(1))
	a.SMulI32Lit(mgu_sTmp0, mgu_sTmp0, 132)
	a.SLshlB32(mgu_sTmp1, sSubArg, rdna4.SImm(4))
	a.SAddCoU32(mgu_sTmp0, mgu_sTmp0, mgu_sTmp1)
	a.SAddCoU32(mgu_sPtrLo, mgu_sWGateBaseLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sWGateBaseHi, rdna4.SImm(0))
	if !c.isTail {
		a.VAndB32(mgu_vT0, rdna4.SImm(1), mgu_vLid)
		a.VLshlAddU32(mgu_vT1, rdna4.VReg(mgu_vT0), rdna4.SImm(3), rdna4.VReg(mgu_vWOff))
		a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
		a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
		a.SCBranchSCC0(tag + "_m128x_odd")
		a.SClause(1)
		a.GlobalLoadB64(mgu_vPrefW+0, mgu_vT1, mgu_sPtrLo, 0)
		a.GlobalLoadU16(mgu_vPrefW+2, mgu_vT1, mgu_sPtrLo, 8)
		a.SBranch(tag + "_m128x_ld")
		a.Label(tag + "_m128x_odd")
		a.GlobalLoadB64(mgu_vPrefW+0, mgu_vT1, mgu_sPtrLo, 68)
		a.Label(tag + "_m128x_ld")
		return
	}
	a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_tailx_odd")
	a.SClause(1)
	a.GlobalLoadB128(mgu_vPrefW+0, mgu_vWOff, mgu_sPtrLo, 0)
	a.GlobalLoadU16(mgu_vPrefW+4, mgu_vWOff, mgu_sPtrLo, 16)
	a.SBranch(tag + "_tailx_ld")
	a.Label(tag + "_tailx_odd")
	a.GlobalLoadB128(mgu_vPrefW+0, mgu_vWOff, mgu_sPtrLo, 68)
	a.Label(tag + "_tailx_ld")
}

func (c *moeGateUpRawCtx) emitPrepM256IQ2S(sub uint32) {
	a := c.a
	qp := rdna4.DPPQuadPerm(sub, sub, sub, sub)
	a.VMovB32DPP(mgu_vPrefW+4, mgu_vPrefW+0, qp)
	a.VMovB32DPP(mgu_vPrefW+5, mgu_vPrefW+1, qp)
	a.VMovB32DPP(mgu_vPrefW+6, mgu_vPrefW+2, qp)
	a.VMovB32DPP(mgu_vPrefW+7, mgu_vPrefW+3, qp)
	a.VMovB32DPP(mgu_vMeta2, mgu_vMeta0, qp)
	a.VMovB32DPP(mgu_vMeta3, mgu_vMeta1, qp)

	a.VCndMaskB32E64(mgu_vT0, rdna4.VReg(mgu_vPrefW+4), rdna4.VReg(mgu_vPrefW+5), mgu_sMaskHiHalf)
	a.VLshrrevB32(mgu_vT1, rdna4.SImm(16), mgu_vT0)
	a.VCndMaskB32E64(mgu_vPrefW+4, rdna4.VReg(mgu_vT0), rdna4.VReg(mgu_vT1), mgu_sMaskOdd)

	a.VCndMaskB32E64(mgu_vT0, rdna4.VReg(mgu_vPrefW+6), rdna4.VReg(mgu_vPrefW+7), mgu_sMaskHiHalf)
	a.VLshrrevB32(mgu_vT1, rdna4.SImm(16), mgu_vT0)
	a.VCndMaskB32E64(mgu_vPrefW+5, rdna4.VReg(mgu_vT0), rdna4.VReg(mgu_vT1), mgu_sMaskOdd)

	a.VAndB32(mgu_vT0, rdna4.SImm(3), mgu_vLid)
	a.VLshrrevB32(mgu_vT2, rdna4.SImm(1), mgu_vT0)
	a.VLshlrevB32(mgu_vT2, rdna4.SImm(3), mgu_vT2)
	a.VBfeU32(mgu_vMeta2, rdna4.VReg(mgu_vMeta2), rdna4.VReg(mgu_vT2), rdna4.SImm(8))
	a.VBfeU32(mgu_vMeta3, rdna4.VReg(mgu_vMeta3), rdna4.VReg(mgu_vT2), rdna4.SImm(8))

	a.VAndB32(mgu_vT2, rdna4.SImm(1), mgu_vT0)
	a.VLshlrevB32(mgu_vT2, rdna4.SImm(2), mgu_vT2)
	a.VBfeU32(mgu_vMeta3, rdna4.VReg(mgu_vMeta3), rdna4.VReg(mgu_vT2), rdna4.SImm(4))
	a.VLshlAddU32(mgu_vMeta3, rdna4.VReg(mgu_vMeta3), rdna4.SImm(1), rdna4.SImm(1))
	a.VLshlAddU32(mgu_vMeta3, rdna4.VReg(mgu_vMeta3), rdna4.SImm(1), rdna4.VReg(mgu_vMeta3))
	a.VLshrrevB32(mgu_vMeta2, rdna4.VReg(mgu_vT2), mgu_vMeta2)

	a.VBfeU32(mgu_vT0, rdna4.VReg(mgu_vPrefW+4), rdna4.SImm(0), rdna4.SImm(8))
	a.VBfeU32(mgu_vT1, rdna4.VReg(mgu_vMeta2), rdna4.SImm(0), rdna4.SImm(2))
	a.VLshlAddU32(mgu_vT0, rdna4.VReg(mgu_vT1), rdna4.SImm(8), rdna4.VReg(mgu_vT0))
	a.VLshlrevB32(mgu_vT0, rdna4.SImm(3), mgu_vT0)

	a.VBfeU32(mgu_vT2, rdna4.VReg(mgu_vPrefW+4), rdna4.SImm(8), rdna4.SImm(8))
	a.VBfeU32(mgu_vT3, rdna4.VReg(mgu_vMeta2), rdna4.SImm(2), rdna4.SImm(2))
	a.VLshlAddU32(mgu_vT2, rdna4.VReg(mgu_vT3), rdna4.SImm(8), rdna4.VReg(mgu_vT2))
	a.VLshlrevB32(mgu_vT2, rdna4.SImm(3), mgu_vT2)

	a.SClause(1)
	a.DSLoadB64(mgu_vA+0, mgu_vT0, c.ldsGrid)
	a.DSLoadB64(mgu_vA+2, mgu_vT2, c.ldsGrid)
}

func (c *moeGateUpRawCtx) emitDecodeM256IQ2SSafe() {
	a := c.a
	a.VMovB32(mgu_vT0, rdna4.VReg(mgu_vPrefW+5))
	a.VBfeU32(mgu_vPrefW+4, rdna4.VReg(mgu_vT0), rdna4.SImm(0), rdna4.SImm(4))
	a.VBfeU32(mgu_vPrefW+5, rdna4.VReg(mgu_vT0), rdna4.SImm(4), rdna4.SImm(4))
	a.VBfeU32(mgu_vPrefW+6, rdna4.VReg(mgu_vT0), rdna4.SImm(8), rdna4.SImm(4))
	a.VBfeU32(mgu_vPrefW+7, rdna4.VReg(mgu_vT0), rdna4.SImm(12), rdna4.SImm(4))
	c.emitSWAR4Quad(mguSWARQuadArgs{
		vDst: [4]uint32{mgu_vPrefW + 4, mgu_vPrefW + 5, mgu_vPrefW + 6, mgu_vPrefW + 7},
		vGw:  [4]uint32{mgu_vA + 0, mgu_vA + 1, mgu_vA + 2, mgu_vA + 3},
		vSc3: mgu_vMeta3,
		vS4:  [4]uint32{mgu_vPrefW + 4, mgu_vPrefW + 5, mgu_vPrefW + 6, mgu_vPrefW + 7},
		tmpE: [4]uint32{mgu_vANxt + 0, mgu_vANxt + 1, mgu_vANxt + 2, mgu_vANxt + 3},
		tmpO: [4]uint32{mgu_vT0, mgu_vT1, mgu_vT2, mgu_vT3},
		tmpT: [2]uint32{mgu_vT4, mgu_vT5},
	})
}

func (c *moeGateUpRawCtx) emitPrepM256IQ2XXS(sub uint32) {
	a := c.a
	srcQ, srcAux := uint32(mgu_vPrefW+0), uint32(mgu_vPrefW+1)
	if sub >= 2 {
		srcQ, srcAux = mgu_vPrefW+2, mgu_vPrefW+3
	}
	baseL := (sub & 1) * 2
	qp := rdna4.DPPQuadPerm(baseL, baseL, baseL+1, baseL+1)
	a.VMovB32DPP(mgu_vMeta2, srcQ, qp)
	a.VMovB32DPP(mgu_vMeta3, srcAux, qp)
	a.VLshrrevB32(mgu_vT0, rdna4.SImm(16), mgu_vMeta2)
	a.VCndMaskB32E64(mgu_vMeta2, rdna4.VReg(mgu_vMeta2), rdna4.VReg(mgu_vT0), mgu_sMaskOdd)
	a.VLshrrevB32(mgu_vT3, rdna4.SImm(28), mgu_vMeta3)
	a.VLshlAddU32(mgu_vT3, rdna4.VReg(mgu_vT3), rdna4.SImm(1), rdna4.SImm(1))
	a.VLshlAddU32(mgu_vT3, rdna4.VReg(mgu_vT3), rdna4.SImm(1), rdna4.VReg(mgu_vT3))
	a.VAndB32(mgu_vT2, rdna4.SImm(1), mgu_vLid)
	a.VMulLoU32Lit(mgu_vT2, rdna4.VReg(mgu_vT2), 14)

	a.VBfeU32(mgu_vT0, rdna4.VReg(mgu_vMeta2), rdna4.SImm(0), rdna4.SImm(8))
	a.VLshlrevB32(mgu_vT0, rdna4.SImm(3), mgu_vT0)
	a.VBfeU32(mgu_vT1, rdna4.VReg(mgu_vMeta2), rdna4.SImm(8), rdna4.SImm(8))
	a.VLshlrevB32(mgu_vT1, rdna4.SImm(3), mgu_vT1)
	a.VBfeU32(mgu_vT4, rdna4.VReg(mgu_vMeta3), rdna4.VReg(mgu_vT2), rdna4.SImm(7))
	a.VAddNcU32(mgu_vT5, rdna4.SImm(7), mgu_vT2)
	a.VBfeU32(mgu_vT5, rdna4.VReg(mgu_vMeta3), rdna4.VReg(mgu_vT5), rdna4.SImm(7))
	a.VMovB32(mgu_vMeta3, rdna4.VReg(mgu_vT3))

	a.SClause(3)
	a.DSLoadB64(mgu_vA+0, mgu_vT0, c.ldsGrid)
	a.DSLoadB64(mgu_vA+2, mgu_vT1, c.ldsGrid)
	a.DSLoadU8(mgu_vMeta0, mgu_vT4, c.ldsSigns)
	a.DSLoadU8(mgu_vMeta1, mgu_vT5, c.ldsSigns)
}

func (c *moeGateUpRawCtx) emitDecodeM256IQ2XXS() {
	a := c.a
	a.VAndB32(mgu_vPrefW+4, rdna4.SImm(15), mgu_vMeta0)
	a.VLshrrevB32(mgu_vPrefW+5, rdna4.SImm(4), mgu_vMeta0)
	a.VAndB32(mgu_vPrefW+6, rdna4.SImm(15), mgu_vMeta1)
	a.VLshrrevB32(mgu_vPrefW+7, rdna4.SImm(4), mgu_vMeta1)
	c.emitSWAR4Quad(mguSWARQuadArgs{
		vDst: [4]uint32{mgu_vPrefW + 4, mgu_vPrefW + 5, mgu_vPrefW + 6, mgu_vPrefW + 7},
		vGw:  [4]uint32{mgu_vA + 0, mgu_vA + 1, mgu_vA + 2, mgu_vA + 3},
		vSc3: mgu_vMeta3,
		vS4:  [4]uint32{mgu_vPrefW + 4, mgu_vPrefW + 5, mgu_vPrefW + 6, mgu_vPrefW + 7},
		tmpE: [4]uint32{mgu_vANxt + 0, mgu_vANxt + 1, mgu_vANxt + 2, mgu_vANxt + 3},
		tmpO: [4]uint32{mgu_vT0, mgu_vT1, mgu_vT2, mgu_vT3},
		tmpT: [2]uint32{mgu_vT4, mgu_vT5},
	})
}

func (c *moeGateUpRawCtx) emitCommitSub(sSubArg uint32, tag string) {
	a := c.a
	if !c.isTail {
		a.SClause(1)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX0, c.ldsA)
		a.DSStoreB128(mgu_vSmWrX0, mgu_vPrefX1, c.ldsA+uint16((c.mTile/2)*int(c.smStrideB)))
	} else {
		a.DSStore2AddrB64(mgu_vSmWrX0, mgu_vPrefX0+0, mgu_vPrefX0+2, 0, 1)
	}
	if c.isIQ2S {
		if !c.isTail {
			c.emitCommitSubIQ2SM128(sSubArg, tag)
		} else {
			c.emitCommitSubIQ2STail(sSubArg, tag)
		}
		return
	}
	if !c.isTail {
		c.emitCommitSubIQ2XXSM128(tag)
	} else {
		c.emitCommitSubIQ2XXSTail(tag)
	}
}

func (c *moeGateUpRawCtx) emitCommitSubIQ2SM128(sSubArg uint32, tag string) {
	a := c.a
	a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_m128_c_odd")
	a.VAlignBitB32(mgu_vPrefW+0, rdna4.VReg(mgu_vPrefW+1), rdna4.VReg(mgu_vPrefW+0), rdna4.SImm(16))
	a.VAlignBitB32(mgu_vPrefW+1, rdna4.VReg(mgu_vPrefW+3), rdna4.VReg(mgu_vPrefW+2), rdna4.SImm(16))
	a.Label(tag + "_m128_c_odd")

	a.VAndB32(mgu_vT0, rdna4.SImm(1), mgu_vLid)
	a.SCmpLtU32(sSubArg, rdna4.SImm(2))
	a.SCSelectB32(mgu_sTmp0, rdna4.SImm(0), rdna4.SImm(1))
	a.SAndB32(mgu_sTmp1, sSubArg, rdna4.SImm(1))
	a.SLshlB32(mgu_sTmp1, mgu_sTmp1, rdna4.SImm(4))
	a.VLshlAddU32(mgu_vT2, rdna4.VReg(mgu_vT0), rdna4.SImm(3), mgu_sTmp1)
	a.SCmpEqU32(mgu_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_m128_hi")
	a.VBfeU32(mgu_vPrefW+2, rdna4.VReg(mgu_vMeta0), rdna4.VReg(mgu_vT2), rdna4.SImm(8))
	a.VBfeU32(mgu_vPrefW+3, rdna4.VReg(mgu_vMeta2), rdna4.VReg(mgu_vT2), rdna4.SImm(8))
	a.SBranch(tag + "_m128_ms")
	a.Label(tag + "_m128_hi")
	a.VBfeU32(mgu_vPrefW+2, rdna4.VReg(mgu_vMeta1), rdna4.VReg(mgu_vT2), rdna4.SImm(8))
	a.VBfeU32(mgu_vPrefW+3, rdna4.VReg(mgu_vMeta3), rdna4.VReg(mgu_vT2), rdna4.SImm(8))
	a.Label(tag + "_m128_ms")

	a.VAndB32(mgu_vT0, rdna4.SImm(15), mgu_vPrefW+3)
	a.VLshlAddU32(mgu_vT0, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.SImm(1))
	a.VLshlAddU32(mgu_vPrefW+4, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.VReg(mgu_vT0))
	a.VLshrrevB32(mgu_vT0, rdna4.SImm(4), mgu_vPrefW+3)
	a.VLshlAddU32(mgu_vT0, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.SImm(1))
	a.VLshlAddU32(mgu_vPrefW+5, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.VReg(mgu_vT0))

	for grp := range uint32(4) {
		a.VBfeU32(mgu_vT0, rdna4.VReg(mgu_vPrefW+0), rdna4.SImm(grp*8), rdna4.SImm(8))
		a.VBfeU32(mgu_vT1, rdna4.VReg(mgu_vPrefW+2), rdna4.SImm(grp*2), rdna4.SImm(2))
		a.VLshlAddU32(mgu_vT0, rdna4.VReg(mgu_vT1), rdna4.SImm(8), rdna4.VReg(mgu_vT0))
		a.VLshlrevB32(mgu_vB1+grp, rdna4.SImm(3), mgu_vT0)
	}
	a.SClause(3)
	for grp := range uint32(4) {
		a.DSLoadB64(mgu_vB0+grp*2, mgu_vB1+grp, c.ldsGrid)
	}
	a.SWaitDSCnt(0)
	for pair := range uint32(2) {
		scReg := uint32(mgu_vPrefW + 4)
		if pair == 1 {
			scReg = mgu_vPrefW + 5
		}
		for sub := range uint32(2) {
			grp := pair*2 + sub
			a.VBfeU32(mgu_vT0+sub*2+0, rdna4.VReg(mgu_vPrefW+1), rdna4.SImm(grp*8), rdna4.SImm(4))
			a.VBfeU32(mgu_vT0+sub*2+1, rdna4.VReg(mgu_vPrefW+1), rdna4.SImm(grp*8+4), rdna4.SImm(4))
		}
		g0 := mgu_vB0 + pair*4
		c.emitSWAR4Quad(mguSWARQuadArgs{
			vDst: [4]uint32{mgu_vA + 0, mgu_vA + 1, mgu_vA + 2, mgu_vA + 3},
			vGw:  [4]uint32{g0 + 0, g0 + 1, g0 + 2, g0 + 3},
			vSc3: scReg,
			vS4:  [4]uint32{mgu_vT0 + 0, mgu_vT0 + 1, mgu_vT0 + 2, mgu_vT0 + 3},
			tmpE: [4]uint32{mgu_vB1 + 0, mgu_vB1 + 1, mgu_vB1 + 2, mgu_vB1 + 3},
			tmpO: [4]uint32{mgu_vB1 + 4, mgu_vB1 + 5, mgu_vB1 + 6, mgu_vB1 + 7},
			tmpT: [2]uint32{mgu_vT4, mgu_vT5},
		})
		a.DSStoreB128(mgu_vSmWrW, mgu_vA, c.ldsB+uint16(pair*16))
	}
}

func (c *moeGateUpRawCtx) emitCommitSubIQ2STail(sSubArg uint32, tag string) {
	a := c.a
	a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_tail_c_odd")
	a.VAlignBitB32(mgu_vPrefW+0, rdna4.VReg(mgu_vPrefW+1), rdna4.VReg(mgu_vPrefW+0), rdna4.SImm(16))
	a.VAlignBitB32(mgu_vPrefW+1, rdna4.VReg(mgu_vPrefW+2), rdna4.VReg(mgu_vPrefW+1), rdna4.SImm(16))
	a.VAlignBitB32(mgu_vPrefW+2, rdna4.VReg(mgu_vPrefW+5), rdna4.VReg(mgu_vPrefW+4), rdna4.SImm(16))
	a.VAlignBitB32(mgu_vPrefW+3, rdna4.VReg(mgu_vPrefW+6), rdna4.VReg(mgu_vPrefW+5), rdna4.SImm(16))
	a.Label(tag + "_tail_c_odd")

	a.SCmpLtU32(sSubArg, rdna4.SImm(2))
	a.SCSelectB32(mgu_sTmp0, rdna4.SImm(0), rdna4.SImm(1))
	a.SAndB32(mgu_sTmp1, sSubArg, rdna4.SImm(1))
	a.SLshlB32(mgu_sTmp1, mgu_sTmp1, rdna4.SImm(4))
	a.SCmpEqU32(mgu_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_tail_hi")
	a.VLshrrevB32(mgu_vPrefW+4, mgu_sTmp1, mgu_vMeta0)
	a.VLshrrevB32(mgu_vPrefW+5, mgu_sTmp1, mgu_vMeta2)
	a.SBranch(tag + "_tail_ms")
	a.Label(tag + "_tail_hi")
	a.VLshrrevB32(mgu_vPrefW+4, mgu_sTmp1, mgu_vMeta1)
	a.VLshrrevB32(mgu_vPrefW+5, mgu_sTmp1, mgu_vMeta3)
	a.Label(tag + "_tail_ms")

	for h := range uint32(2) {
		qsReg := mgu_vPrefW + h
		sgReg := mgu_vPrefW + 2 + h
		a.VBfeU32(mgu_vT0, rdna4.VReg(mgu_vPrefW+5), rdna4.SImm(h*8), rdna4.SImm(4))
		a.VLshlAddU32(mgu_vT0, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.SImm(1))
		a.VLshlAddU32(mgu_vPrefW+6, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.VReg(mgu_vT0))
		a.VBfeU32(mgu_vT0, rdna4.VReg(mgu_vPrefW+5), rdna4.SImm(h*8+4), rdna4.SImm(4))
		a.VLshlAddU32(mgu_vT0, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.SImm(1))
		a.VLshlAddU32(mgu_vPrefW+7, rdna4.VReg(mgu_vT0), rdna4.SImm(1), rdna4.VReg(mgu_vT0))

		for grp := range uint32(4) {
			a.VBfeU32(mgu_vT0, rdna4.VReg(qsReg), rdna4.SImm(grp*8), rdna4.SImm(8))
			a.VBfeU32(mgu_vT1, rdna4.VReg(mgu_vPrefW+4), rdna4.SImm(h*8+grp*2), rdna4.SImm(2))
			a.VLshlAddU32(mgu_vT0, rdna4.VReg(mgu_vT1), rdna4.SImm(8), rdna4.VReg(mgu_vT0))
			a.VLshlrevB32(mgu_vB1+grp, rdna4.SImm(3), mgu_vT0)
		}
		a.SClause(3)
		for grp := range uint32(4) {
			a.DSLoadB64(mgu_vB0+grp*2, mgu_vB1+grp, c.ldsGrid)
		}
		a.SWaitDSCnt(0)
		for pair := range uint32(2) {
			scReg := uint32(mgu_vPrefW + 6)
			if pair == 1 {
				scReg = mgu_vPrefW + 7
			}
			for sub := range uint32(2) {
				grp := pair*2 + sub
				a.VBfeU32(mgu_vT0+sub*2+0, rdna4.VReg(sgReg), rdna4.SImm(grp*8), rdna4.SImm(4))
				a.VBfeU32(mgu_vT0+sub*2+1, rdna4.VReg(sgReg), rdna4.SImm(grp*8+4), rdna4.SImm(4))
			}
			g0 := mgu_vB0 + pair*4
			c.emitSWAR4Quad(mguSWARQuadArgs{
				vDst: [4]uint32{mgu_vA + 0, mgu_vA + 1, mgu_vA + 2, mgu_vA + 3},
				vGw:  [4]uint32{g0 + 0, g0 + 1, g0 + 2, g0 + 3},
				vSc3: scReg,
				vS4:  [4]uint32{mgu_vT0 + 0, mgu_vT0 + 1, mgu_vT0 + 2, mgu_vT0 + 3},
				tmpE: [4]uint32{mgu_vB1 + 0, mgu_vB1 + 1, mgu_vB1 + 2, mgu_vB1 + 3},
				tmpO: [4]uint32{mgu_vB1 + 4, mgu_vB1 + 5, mgu_vB1 + 6, mgu_vB1 + 7},
				tmpT: [2]uint32{mgu_vT4, mgu_vT5},
			})
			a.SClause(1)
			a.DSStoreB64(mgu_vSmWrW, mgu_vA+0, c.ldsB+uint16(h*32+pair*16))
			a.DSStoreB64(mgu_vSmWrW, mgu_vA+2, c.ldsB+uint16(h*32+pair*16+8))
		}
	}
}

func (c *moeGateUpRawCtx) emitCommitSubIQ2XXSM128(tag string) {
	a := c.a
	a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_m128x_c_odd")
	a.VAlignBitB32(mgu_vPrefW+0, rdna4.VReg(mgu_vPrefW+1), rdna4.VReg(mgu_vPrefW+0), rdna4.SImm(16))
	a.VAlignBitB32(mgu_vPrefW+1, rdna4.VReg(mgu_vPrefW+2), rdna4.VReg(mgu_vPrefW+1), rdna4.SImm(16))
	a.Label(tag + "_m128x_c_odd")

	a.VLshrrevB32(mgu_vPrefW+3, rdna4.SImm(28), mgu_vPrefW+1)
	a.VLshlAddU32(mgu_vPrefW+3, rdna4.VReg(mgu_vPrefW+3), rdna4.SImm(1), rdna4.SImm(1))
	a.VLshlAddU32(mgu_vPrefW+3, rdna4.VReg(mgu_vPrefW+3), rdna4.SImm(1), rdna4.VReg(mgu_vPrefW+3))

	for grp := range uint32(4) {
		a.VBfeU32(mgu_vT0, rdna4.VReg(mgu_vPrefW+0), rdna4.SImm(grp*8), rdna4.SImm(8))
		a.VLshlrevB32(mgu_vT0, rdna4.SImm(3), mgu_vT0)
		a.DSLoadB64(mgu_vB0+grp*2, mgu_vT0, c.ldsGrid)
		a.VBfeU32(mgu_vT1, rdna4.VReg(mgu_vPrefW+1), rdna4.SImm(grp*7), rdna4.SImm(7))
		a.DSLoadU8(mgu_vPrefW+4+grp, mgu_vT1, c.ldsSigns)
	}
	a.SWaitDSCnt(0)
	for pair := range uint32(2) {
		for sub := range uint32(2) {
			grp := pair*2 + sub
			a.VAndB32(mgu_vT0, rdna4.SImm(15), mgu_vPrefW+4+grp)
			a.VLshrrevB32(mgu_vT1, rdna4.SImm(4), mgu_vPrefW+4+grp)
			c.emitSWAR4(mgu_vA+sub*2+0, mgu_vB0+grp*2+0, mgu_vPrefW+3, mgu_vT0)
			c.emitSWAR4(mgu_vA+sub*2+1, mgu_vB0+grp*2+1, mgu_vPrefW+3, mgu_vT1)
		}
		a.DSStoreB128(mgu_vSmWrW, mgu_vA, c.ldsB+uint16(pair*16))
	}
}

func (c *moeGateUpRawCtx) emitCommitSubIQ2XXSTail(tag string) {
	a := c.a
	a.SAndB32(mgu_sTmp1, mgu_sB256, rdna4.SImm(1))
	a.SCmpEqU32(mgu_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_tailx_c_odd")
	for k := range uint32(4) {
		a.VAlignBitB32(mgu_vPrefW+k, rdna4.VReg(mgu_vPrefW+k+1), rdna4.VReg(mgu_vPrefW+k), rdna4.SImm(16))
	}
	a.Label(tag + "_tailx_c_odd")

	for h := range uint32(2) {
		aux0 := mgu_vPrefW + h*2
		aux1 := mgu_vPrefW + h*2 + 1
		a.VLshrrevB32(mgu_vB1+0, rdna4.SImm(28), aux1)
		a.VLshlAddU32(mgu_vB1+0, rdna4.VReg(mgu_vB1+0), rdna4.SImm(1), rdna4.SImm(1))
		a.VLshlAddU32(mgu_vB1+0, rdna4.VReg(mgu_vB1+0), rdna4.SImm(1), rdna4.VReg(mgu_vB1+0))

		for grp := range uint32(4) {
			a.VBfeU32(mgu_vT0, rdna4.VReg(aux0), rdna4.SImm(grp*8), rdna4.SImm(8))
			a.VLshlrevB32(mgu_vT0, rdna4.SImm(3), mgu_vT0)
			a.DSLoadB64(mgu_vB0+grp*2, mgu_vT0, c.ldsGrid)
			a.VBfeU32(mgu_vT1, rdna4.VReg(aux1), rdna4.SImm(grp*7), rdna4.SImm(7))
			a.DSLoadU8(mgu_vB1+4+grp, mgu_vT1, c.ldsSigns)
		}
		a.SWaitDSCnt(0)
		for grp := range uint32(4) {
			a.VAndB32(mgu_vT0, rdna4.SImm(15), mgu_vB1+4+grp)
			a.VLshrrevB32(mgu_vT1, rdna4.SImm(4), mgu_vB1+4+grp)
			c.emitSWAR4(mgu_vA+0, mgu_vB0+grp*2+0, mgu_vB1+0, mgu_vT0)
			c.emitSWAR4(mgu_vA+1, mgu_vB0+grp*2+1, mgu_vB1+0, mgu_vT1)
			a.DSStoreB64(mgu_vSmWrW, mgu_vA, c.ldsB+uint16(h*32+grp*8))
		}
	}
}
