package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

func (c *moeDownRawCtx) emitCommit(sKArg uint32, tag string) {
	a := c.a
	a.VCndMaskB32E64(c.vPrefXSc, rdna4.SImm(0), rdna4.VReg(c.vPrefXSc), md_sSaveExec2)
	if c.isDual32 && c.mTile == 128 {
		a.VLshlrevB32(c.vT0, rdna4.SImm(2), c.vLid)
		a.DSStoreB32(c.vT0, c.vPrefXSc, c.ldsXSc)
	} else {
		nScActive := c.mTile
		if c.isDual32 {
			nScActive = c.mTile * 2
		}
		a.SMovB32Lit(md_sTmp0, nScActive)
		a.VCmpGtU32(md_sTmp0, c.vLid)
		a.SAndSaveExecB32(md_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(tag + "_skip_xsc")
		a.VLshlrevB32(c.vT0, rdna4.SImm(2), c.vLid)
		a.DSStoreB32(c.vT0, c.vPrefXSc, c.ldsXSc)
		a.Label(tag + "_skip_xsc")
		a.SMovB32(rdna4.RegExecLo, md_sSaveExec)
	}

	if c.mTile == 128 {
		a.SClause(1)
		a.DSStoreB128(c.vSmWrX0, c.vPrefX0, c.ldsA)
		a.DSStoreB128(c.vSmWrX0, c.vPrefX1, c.ldsA+uint16(64*mdSmStrideB))
	} else {
		a.DSStoreB128(c.vSmWrX0, c.vPrefX0, c.ldsA)
	}

	switch {
	case c.isIQ4:
		c.emitCommitIQ4()
	case c.isQ5:
		c.emitCommitQ5()
	case c.nTile == 128:
		c.emitCommitQ2Normal(sKArg, tag)
	default:
		c.emitCommitQ2Tail(sKArg, tag)
	}
}

func (c *moeDownRawCtx) emitCommitIQ4() {
	a := c.a
	a.VLshrrevB32(c.vT0, rdna4.SImm(16), c.vPrefW+0)
	a.VCndMaskB32E64(c.vT0, rdna4.VReg(c.vPrefW+0), rdna4.VReg(c.vT0), md_sHalf1Mask)
	a.VCvtF32F16E64(c.vT0, rdna4.VReg(c.vT0), false)
	a.VCndMaskB32E64(c.vT0, rdna4.SImm(0), rdna4.VReg(c.vT0), md_sWRowMask)
	a.VLshrrevB32(c.vT1, rdna4.SImm(1), c.vLid)
	a.VAndB32(c.vT2, rdna4.SImm(1), c.vLid)
	a.VLshlAddU32(c.vT1, rdna4.VReg(c.vT2), rdna4.SImm(7), rdna4.VReg(c.vT1))
	a.VLshlrevB32(c.vT1, rdna4.SImm(2), c.vT1)
	a.DSStoreB32(c.vT1, c.vT0, c.ldsD)

	for wi := range uint32(4) {
		a.VAlignBitB32(c.vC2+wi, rdna4.VReg(c.vPrefW+wi+1), rdna4.VReg(c.vPrefW+wi), rdna4.SImm(16))
		a.VCndMaskB32E64(c.vC2+wi, rdna4.VReg(c.vC2+wi), rdna4.VReg(c.vPrefW+wi+1), md_sHalf1Mask)
	}
	for wi := range uint32(4) {
		cb := c.vC0 + wi*4
		for j := range uint32(4) {
			a.VBfeU32(cb+j, rdna4.VReg(c.vC2+wi), rdna4.SImm(j*8), rdna4.SImm(8))
		}
	}
	for i := range uint32(16) {
		a.VLshlrevB32(c.vC0+i, rdna4.SImm(1), c.vC0+i)
	}
	a.SClause(15)
	for i := range uint32(16) {
		a.DSLoadU16(c.vC0+i, c.vC0+i, c.ldsLut)
	}
	a.SWaitDSCnt(0)
	for wi := range uint32(4) {
		cb := c.vC0 + wi*4
		a.VPermB32(c.vC2+wi*2+0, rdna4.VReg(cb+1), rdna4.VReg(cb+0), md_sPerm0145)
		a.VPermB32(c.vC2+wi*2+1, rdna4.VReg(cb+3), rdna4.VReg(cb+2), md_sPerm0145)
	}
	for wi := range uint32(4) {
		a.VPermB32(c.vA+wi, rdna4.VReg(c.vC2+wi*2+1), rdna4.VReg(c.vC2+wi*2+0), md_sPermEven)
		a.VPermB32(c.vANxt+wi, rdna4.VReg(c.vC2+wi*2+1), rdna4.VReg(c.vC2+wi*2+0), md_sPermOdd)
	}
	a.SClause(1)
	a.DSStoreB128(c.vSmWrW, c.vA, c.ldsB)
	a.DSStoreB128(c.vSmWrW, c.vANxt, c.ldsB+16)
}

func (c *moeDownRawCtx) emitCommitQ5() {
	a := c.a
	a.VLshrrevB32(c.vT0, rdna4.SImm(16), c.vPrefW+0)
	a.VCndMaskB32E64(c.vT0, rdna4.VReg(c.vPrefW+0), rdna4.VReg(c.vT0), md_sHalf1Mask)
	a.VCvtF32F16E64(c.vT0, rdna4.VReg(c.vT0), false)
	a.VCndMaskB32E64(c.vT0, rdna4.SImm(0), rdna4.VReg(c.vT0), md_sWRowMask)
	a.VLshrrevB32(c.vT1, rdna4.SImm(1), c.vLid)
	a.VAndB32(c.vT2, rdna4.SImm(1), c.vLid)
	a.VLshlAddU32(c.vT1, rdna4.VReg(c.vT2), rdna4.SImm(7), rdna4.VReg(c.vT1))
	a.VLshlrevB32(c.vT1, rdna4.SImm(2), c.vT1)
	a.DSStoreB32(c.vT1, c.vT0, c.ldsD)

	a.VAlignBitB32(c.vC0+0, rdna4.VReg(c.vPrefW+1), rdna4.VReg(c.vPrefW+0), rdna4.SImm(16))
	a.VCndMaskB32E64(c.vC0+0, rdna4.VReg(c.vC0+0), rdna4.VReg(c.vPrefW+1), md_sHalf1Mask)

	wReg := [6]uint32{c.vPrefW + 0, c.vPrefW + 1, c.vPrefW + 2, c.vPrefW + 3, c.vPrefW + 4, c.vPrefW5}
	for wi := range uint32(4) {
		a.VAlignBitB32(c.vT0, rdna4.VReg(wReg[wi+2]), rdna4.VReg(wReg[wi+1]), rdna4.SImm(16))
		a.VCndMaskB32E64(c.vT0, rdna4.VReg(c.vT0), rdna4.VReg(wReg[wi+2]), md_sHalf1Mask)
		c.packQ5Nibble4(c.vA+wi, wi, 0)
		c.packQ5Nibble4(c.vANxt+wi, wi, 16)
	}
	a.SClause(1)
	a.DSStoreB128(c.vSmWrW, c.vA, c.ldsB)
	a.DSStoreB128(c.vSmWrW, c.vANxt, c.ldsB+16)
}

func (c *moeDownRawCtx) packQ5Nibble4(vDst, wi, hiOff uint32) {
	a := c.a
	bitShift := uint32(0)
	if hiOff > 0 {
		bitShift = 4
	}
	for j := range uint32(4) {
		a.VBfeU32(c.vT1, rdna4.VReg(c.vT0), rdna4.SImm(j*8+bitShift), rdna4.SImm(4))
		a.VBfeU32(c.vT2, rdna4.VReg(c.vC0+0), rdna4.SImm(hiOff+wi*4+j), rdna4.SImm(1))
		a.VLshlAddU32(c.vT1, rdna4.VReg(c.vT2), rdna4.SImm(4), rdna4.VReg(c.vT1))
		a.VAddNcU32(c.vT1, rdna4.SNeg(-16), c.vT1)
		a.VAndB32Lit(c.vT1, 0xFF, c.vT1)
		if j == 0 {
			a.VMovB32(vDst, rdna4.VReg(c.vT1))
		} else {
			a.VLshlAddU32(vDst, rdna4.VReg(c.vT1), rdna4.SImm(j*8), rdna4.VReg(vDst))
		}
	}
}

func (c *moeDownRawCtx) emitCommitQ2Normal(sKArg uint32, tag string) {
	a := c.a
	a.SLshrB32(md_sTmp1, sKArg, rdna4.SImm(6))
	a.SAndB32(md_sTmp1, md_sTmp1, rdna4.SImm(1))
	a.SCmpEqU32(md_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_q2c_odd")
	a.VMovB32(c.vT0, rdna4.VReg(c.vPrefW+0))
	a.VAlignBitB32(c.vT2, rdna4.VReg(c.vPrefW+1), rdna4.VReg(c.vPrefW+0), rdna4.SImm(16))
	a.VAlignBitB32(c.vT3, rdna4.VReg(c.vPrefW+2), rdna4.VReg(c.vPrefW+1), rdna4.SImm(16))
	a.SBranch(tag + "_q2c_dec")
	a.Label(tag + "_q2c_odd")
	a.VLshrrevB32(c.vT0, rdna4.SImm(16), c.vPrefW+0)
	a.VCndMaskB32E64(c.vT2, rdna4.VReg(c.vPrefW+1), rdna4.VReg(c.vPrefW+2), md_sHalf1Mask)
	a.VCndMaskB32E64(c.vT3, rdna4.VReg(c.vPrefW+2), rdna4.VReg(c.vPrefW+3), md_sHalf1Mask)
	a.Label(tag + "_q2c_dec")

	a.SNotB32(md_sTmp0, md_sHalf1Mask)
	a.SAndSaveExecB32(md_sSaveExec, md_sTmp0)
	a.VCvtF32F16E64(c.vT0, rdna4.VReg(c.vT0), false)
	a.VCndMaskB32E64(c.vT0, rdna4.SImm(0), rdna4.VReg(c.vT0), md_sWRowMask)
	a.VLshrrevB32(c.vT1, rdna4.SImm(1), c.vLid)
	a.VLshlrevB32(c.vT1, rdna4.SImm(2), c.vT1)
	a.DSStoreB32(c.vT1, c.vT0, c.ldsD)
	a.SMovB32(rdna4.RegExecLo, md_sSaveExec)

	for bi := range uint32(4) {
		a.VBfeU32(c.vA+bi, rdna4.VReg(c.vT2), rdna4.SImm(bi*8), rdna4.SImm(8))
		a.VBfeU32(c.vANxt+bi, rdna4.VReg(c.vT3), rdna4.SImm(bi*8), rdna4.SImm(8))
	}
	for bi := range uint32(4) {
		a.VLshlrevB32(c.vA+bi, rdna4.SImm(2), c.vA+bi)
		a.VLshlrevB32(c.vANxt+bi, rdna4.SImm(2), c.vANxt+bi)
	}
	a.SClause(7)
	for bi := range uint32(4) {
		a.DSLoadB32(c.vA+bi, c.vA+bi, c.ldsLut)
	}
	for bi := range uint32(4) {
		a.DSLoadB32(c.vANxt+bi, c.vANxt+bi, c.ldsLut)
	}
	a.SWaitDSCnt(0)
	a.SClause(1)
	a.DSStoreB128(c.vSmWrW, c.vA, c.ldsB)
	a.DSStoreB128(c.vSmWrW, c.vANxt, c.ldsB+16)
}

func (c *moeDownRawCtx) emitCommitQ2Tail(sKArg uint32, tag string) {
	a := c.a
	a.SLshrB32(md_sTmp1, sKArg, rdna4.SImm(6))
	a.SAndB32(md_sTmp1, md_sTmp1, rdna4.SImm(1))
	a.SCmpEqU32(md_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_q2tc_odd")
	a.VMovB32(c.vT0, rdna4.VReg(c.vPrefW+0))
	for k := range uint32(4) {
		a.VAlignBitB32(c.vPrefW+k, rdna4.VReg(c.vPrefW+k+1), rdna4.VReg(c.vPrefW+k), rdna4.SImm(16))
	}
	a.SBranch(tag + "_q2tc_dec")
	a.Label(tag + "_q2tc_odd")
	a.VLshrrevB32(c.vT0, rdna4.SImm(16), c.vPrefW+0)
	for k := range uint32(4) {
		a.VMovB32(c.vPrefW+k, rdna4.VReg(c.vPrefW+k+1))
	}
	a.Label(tag + "_q2tc_dec")

	a.VCvtF32F16E64(c.vT0, rdna4.VReg(c.vT0), false)
	a.VCndMaskB32E64(c.vT0, rdna4.SImm(0), rdna4.VReg(c.vT0), md_sWRowMask)
	a.VLshlrevB32(c.vT1, rdna4.SImm(2), c.vLid)
	a.DSStoreB32(c.vT1, c.vT0, c.ldsD)

	for wPair := range uint32(2) {
		for bi := range uint32(4) {
			a.VBfeU32(c.vA+bi, rdna4.VReg(c.vPrefW+wPair*2+0), rdna4.SImm(bi*8), rdna4.SImm(8))
			a.VBfeU32(c.vANxt+bi, rdna4.VReg(c.vPrefW+wPair*2+1), rdna4.SImm(bi*8), rdna4.SImm(8))
		}
		for bi := range uint32(4) {
			a.VLshlrevB32(c.vA+bi, rdna4.SImm(2), c.vA+bi)
			a.VLshlrevB32(c.vANxt+bi, rdna4.SImm(2), c.vANxt+bi)
		}
		a.SClause(7)
		for bi := range uint32(4) {
			a.DSLoadB32(c.vA+bi, c.vA+bi, c.ldsLut)
		}
		for bi := range uint32(4) {
			a.DSLoadB32(c.vANxt+bi, c.vANxt+bi, c.ldsLut)
		}
		a.SWaitDSCnt(0)
		a.SClause(1)
		a.DSStoreB128(c.vSmWrW, c.vA, c.ldsB+uint16(wPair*32))
		a.DSStoreB128(c.vSmWrW, c.vANxt, c.ldsB+uint16(wPair*32+16))
	}
}

type mdScaleAccumArgs struct {
	hmBase         uint32
	xScOff         uint16
	doSplitBarrier bool
	isLastPair     bool
	prefNextAOff   uint16
	hasPrefNextA   bool
}

func (c *moeDownRawCtx) emitScaleAccumPair(p mdScaleAccumArgs) {
	a := c.a
	for pi := range uint32(2) {
		hm := p.hmBase + pi
		c0, c1 := c.vC0, c.vC1
		if pi == 1 {
			c0, c1 = c.vC2, c.vC3
		}
		xHmOff := p.xScOff + uint16(hm*64)
		a.SClause(1)
		a.DSLoadB128(c.vANxt, c.vXScRdOff, xHmOff)
		a.DSLoadB128(c.vT0, c.vXScRdOff, xHmOff+16)
		for e := range uint32(8) {
			a.VCvtF32I32(c0+e, rdna4.VReg(c0+e))
			a.VCvtF32I32(c1+e, rdna4.VReg(c1+e))
		}
		a.SWaitDSCnt(0)
		if pi == 1 && p.hasPrefNextA {
			a.SClause(1)
			a.DSLoadB64(c.vA+0, c.vSmRdA, p.prefNextAOff)
			a.DSLoadB64(c.vA+2, c.vSmRdA, p.prefNextAOff+16*uint16(mdSmStrideB))
		}
		if p.doSplitBarrier && p.isLastPair && pi == 1 {
			a.SBarrierSignal()
		}
		c.emitScaleAccumMath(hm*16, c0, c1)
		if p.doSplitBarrier && p.isLastPair && pi == 1 {
			a.SBarrierWait()
		}
	}
}

func (c *moeDownRawCtx) emitScaleAccumMath(acc0, c0, c1 uint32) {
	a := c.a
	acc1 := acc0 + 8
	if c.mTile == 64 {
		for e := uint32(0); e < 4; e += 2 {
			a.VDualMulF32(c.vPrefX1+e, rdna4.VReg(c.vANxt+e), c.vWSc0, c.vPrefX1+e+1, rdna4.VReg(c.vANxt+e+1), c.vWSc0)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualFmacF32(acc0+e, rdna4.VReg(c0+e), c.vPrefX1+e, acc0+e+1, rdna4.VReg(c0+e+1), c.vPrefX1+e+1)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualMulF32(c.vPrefX1+e, rdna4.VReg(c.vANxt+e), c.vWSc1, c.vPrefX1+e+1, rdna4.VReg(c.vANxt+e+1), c.vWSc1)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualFmacF32(acc1+e, rdna4.VReg(c1+e), c.vPrefX1+e, acc1+e+1, rdna4.VReg(c1+e+1), c.vPrefX1+e+1)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualMulF32(c.vPrefX1+e, rdna4.VReg(c.vT0+e), c.vWSc0, c.vPrefX1+e+1, rdna4.VReg(c.vT0+e+1), c.vWSc0)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualFmacF32(acc0+4+e, rdna4.VReg(c0+4+e), c.vPrefX1+e, acc0+4+e+1, rdna4.VReg(c0+4+e+1), c.vPrefX1+e+1)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualMulF32(c.vPrefX1+e, rdna4.VReg(c.vT0+e), c.vWSc1, c.vPrefX1+e+1, rdna4.VReg(c.vT0+e+1), c.vWSc1)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualFmacF32(acc1+4+e, rdna4.VReg(c1+4+e), c.vPrefX1+e, acc1+4+e+1, rdna4.VReg(c1+4+e+1), c.vPrefX1+e+1)
		}
		return
	}
	for e := uint32(0); e < 4; e += 2 {
		a.VDualMulF32(c0+e, rdna4.VReg(c0+e), c.vANxt+e, c0+e+1, rdna4.VReg(c0+e+1), c.vANxt+e+1)
		a.VDualMulF32(c1+e, rdna4.VReg(c1+e), c.vANxt+e, c1+e+1, rdna4.VReg(c1+e+1), c.vANxt+e+1)
	}
	for e := uint32(0); e < 4; e += 2 {
		a.VDualMulF32(c0+4+e, rdna4.VReg(c0+4+e), c.vT0+e, c0+4+e+1, rdna4.VReg(c0+4+e+1), c.vT0+e+1)
		a.VDualMulF32(c1+4+e, rdna4.VReg(c1+4+e), c.vT0+e, c1+4+e+1, rdna4.VReg(c1+4+e+1), c.vT0+e+1)
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(acc0+e, rdna4.VReg(c0+e), c.vWSc0, acc0+e+1, rdna4.VReg(c0+e+1), c.vWSc0)
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(acc1+e, rdna4.VReg(c1+e), c.vWSc1, acc1+e+1, rdna4.VReg(c1+e+1), c.vWSc1)
	}
}

func (c *moeDownRawCtx) emitDownWMMA(doSplitBarrier bool) {
	nPairs := c.nHM / 2
	if c.isQ2 {
		c.emitDownWMMAQ2(nPairs, doSplitBarrier)
		return
	}
	c.emitDownWMMADual32(nPairs, doSplitBarrier)
}

func (c *moeDownRawCtx) emitDownWMMAQ2(nPairs uint32, doSplitBarrier bool) {
	a := c.a
	a.SClause(1)
	a.DSLoadB32(c.vWSc0, c.vWScRdOff, 0)
	a.DSLoadB32(c.vWSc1, c.vWScRdOff, 64)

	for pair := range nPairs {
		hmBase := pair * 2
		hm0Off := uint16(hmBase * 16 * mdSmStrideB)
		hm1Off := uint16((hmBase + 1) * 16 * mdSmStrideB)
		a.SClause(3)
		a.DSLoadB64(c.vB0+0, c.vSmRdB, 0)
		a.DSLoadB64(c.vB0+2, c.vSmRdB, 16*uint16(mdSmStrideB))
		a.DSLoadB64(c.vA+0, c.vSmRdA, hm0Off)
		a.DSLoadB64(c.vA+2, c.vSmRdA, hm1Off)
		for e := range uint32(8) {
			a.VMovB32(c.vC0+e, rdna4.SImm(0))
			a.VMovB32(c.vC1+e, rdna4.SImm(0))
			a.VMovB32(c.vC2+e, rdna4.SImm(0))
			a.VMovB32(c.vC3+e, rdna4.SImm(0))
		}
		for ks := range uint16(4) {
			curB, nxtB := c.vB0, c.vB1
			curA, nxtA := c.vA, c.vANxt
			if ks&1 == 1 {
				curB, nxtB = c.vB1, c.vB0
				curA, nxtA = c.vANxt, c.vA
			}
			a.SWaitDSCnt(0)
			if ks < 3 {
				nOff := (ks + 1) * 16
				a.SClause(3)
				a.DSLoadB64(nxtB+0, c.vSmRdB, nOff)
				a.DSLoadB64(nxtB+2, c.vSmRdB, 16*uint16(mdSmStrideB)+nOff)
				a.DSLoadB64(nxtA+0, c.vSmRdA, hm0Off+nOff)
				a.DSLoadB64(nxtA+2, c.vSmRdA, hm1Off+nOff)
			}
			a.VWmmaS8(c.vC0, curA+0, curB+0, c.vC0)
			a.VWmmaS8(c.vC1, curA+0, curB+2, c.vC1)
			a.VWmmaS8(c.vC2, curA+2, curB+0, c.vC2)
			a.VWmmaS8(c.vC3, curA+2, curB+2, c.vC3)
		}
		c.emitScaleAccumPair(mdScaleAccumArgs{
			hmBase: hmBase, xScOff: 0, doSplitBarrier: doSplitBarrier, isLastPair: pair+1 == nPairs,
		})
	}
}

func (c *moeDownRawCtx) emitDownWMMADual32(nPairs uint32, doSplitBarrier bool) {
	a := c.a
	for sb := range uint16(2) {
		kBaseOff := sb * 32
		wScOff := uint16(0)
		xScOff := uint16(0)
		if c.isDual32 && sb == 1 {
			wScOff = uint16(c.nTile * 4)
			xScOff = uint16(c.mTile * 4)
		}
		a.SClause(7)
		a.DSLoadB32(c.vWSc0, c.vWScRdOff, wScOff)
		a.DSLoadB32(c.vWSc1, c.vWScRdOff, wScOff+64)
		a.DSLoadB64(c.vB0+0, c.vSmRdB, kBaseOff)
		a.DSLoadB64(c.vB0+2, c.vSmRdB, kBaseOff+16)
		a.DSLoadB64(c.vB1+0, c.vSmRdB, 16*uint16(mdSmStrideB)+kBaseOff)
		a.DSLoadB64(c.vB1+2, c.vSmRdB, 16*uint16(mdSmStrideB)+kBaseOff+16)
		a.DSLoadB64(c.vA+0, c.vSmRdA, kBaseOff)
		a.DSLoadB64(c.vA+2, c.vSmRdA, 16*uint16(mdSmStrideB)+kBaseOff)

		for pair := range nPairs {
			hmBase := pair * 2
			hm0Off := uint16(hmBase*16*mdSmStrideB) + kBaseOff
			hm1Off := uint16((hmBase+1)*16*mdSmStrideB) + kBaseOff
			for e := range uint32(8) {
				a.VMovB32(c.vC0+e, rdna4.SImm(0))
				a.VMovB32(c.vC1+e, rdna4.SImm(0))
				a.VMovB32(c.vC2+e, rdna4.SImm(0))
				a.VMovB32(c.vC3+e, rdna4.SImm(0))
			}
			a.SWaitDSCnt(0)
			a.SClause(1)
			a.DSLoadB64(c.vANxt+0, c.vSmRdA, hm0Off+16)
			a.DSLoadB64(c.vANxt+2, c.vSmRdA, hm1Off+16)
			a.VWmmaS8(c.vC0, c.vA+0, c.vB0+0, c.vC0)
			a.VWmmaS8(c.vC1, c.vA+0, c.vB1+0, c.vC1)
			a.VWmmaS8(c.vC2, c.vA+2, c.vB0+0, c.vC2)
			a.VWmmaS8(c.vC3, c.vA+2, c.vB1+0, c.vC3)
			a.SWaitDSCnt(0)
			a.VWmmaS8(c.vC0, c.vANxt+0, c.vB0+2, c.vC0)
			a.VWmmaS8(c.vC1, c.vANxt+0, c.vB1+2, c.vC1)
			a.VWmmaS8(c.vC2, c.vANxt+2, c.vB0+2, c.vC2)
			a.VWmmaS8(c.vC3, c.vANxt+2, c.vB1+2, c.vC3)

			nextAOff := uint16((pair+1)*2*16*mdSmStrideB) + kBaseOff
			c.emitScaleAccumPair(mdScaleAccumArgs{
				hmBase: hmBase, xScOff: xScOff, doSplitBarrier: doSplitBarrier && sb == 1,
				isLastPair: pair+1 == nPairs, prefNextAOff: nextAOff, hasPrefNextA: pair+1 < nPairs,
			})
		}
	}
}

func (c *moeDownRawCtx) emitEpilogue() {
	a := c.a
	epiStrideB := (c.nTile/2 + 4) * 4
	a.VLshrrevB32(c.vT0, rdna4.SImm(5), c.vLid)
	a.VAndB32(c.vT1, rdna4.SImm(15), c.vLid)
	a.VLshrrevB32(c.vT2, rdna4.SImm(4), c.vLid)
	a.VAndB32(c.vT2, rdna4.SImm(1), c.vT2)
	a.VLshlrevB32(c.vT3, rdna4.SImm(3), c.vT2)

	a.VLshrrevB32(c.vB0, rdna4.SImm(1), c.vT1)
	if c.tail && c.isQ2 {
		a.VMovB32(c.vB1, rdna4.SImm(0))
		a.VLshlrevB32(c.vT0, rdna4.SImm(4), c.vT0)
		a.VAddNcU32(c.vB0, rdna4.VReg(c.vT0), c.vB0)
	} else {
		a.VLshrrevB32(c.vB1, rdna4.SImm(2), c.vT0)
		a.VLshlrevB32(c.vB1, rdna4.SImm(4), c.vB1)
		a.VAndB32(c.vT0, rdna4.SImm(3), c.vT0)
		a.VLshlrevB32(c.vT0, rdna4.SImm(4), c.vT0)
		a.VAddNcU32(c.vB0, rdna4.VReg(c.vT0), c.vB0)
	}
	a.VAddNcU32(c.vB1, rdna4.VReg(c.vB1), c.vT3)
	a.VLshlrevB32(c.vB0, rdna4.SImm(2), c.vB0)
	a.VMadU32U24Lit(c.vSmWrW, rdna4.VReg(c.vB1), epiStrideB, rdna4.VReg(c.vB0))

	if c.nTile == 128 {
		a.VLshrrevB32(c.vXOff0, rdna4.SImm(4), c.vLid)
		a.VAndB32(c.vXOff1, rdna4.SImm(15), c.vLid)
	} else {
		a.VLshrrevB32(c.vXOff0, rdna4.SImm(5), c.vLid)
		a.VAndB32(c.vXOff1, rdna4.SImm(31), c.vLid)
	}
	a.VLshlrevB32(c.vT0, rdna4.SImm(4), c.vXOff1)
	a.VMadU32U24Lit(c.vSmRdA, rdna4.VReg(c.vXOff0), epiStrideB, rdna4.VReg(c.vT0))
	a.VAddNcU32(c.vXScOff, md_sTileNV8, c.vXOff1)
	a.VCmpGtU32(md_sNDiv8, c.vXScOff)
	a.SMovB32(md_sSaveExec2, rdna4.RegVccLo)
	a.SNotB32(md_sTmp0, md_sHalf1Mask)

	for hm := uint32(0); hm < c.nHM; hm++ {
		c.emitEpilogueStageHM(hm, epiStrideB)
		c.emitEpilogueFlushHM(hm, epiStrideB)
		if hm+1 < c.nHM {
			a.SBarrier()
		}
	}
}

func (c *moeDownRawCtx) emitEpilogueStageHM(hm, epiStrideB uint32) {
	a := c.a
	for hn := range uint32(2) {
		accBase := hm*16 + hn*8
		for e := range uint32(8) {
			a.VMovB32DPP(c.vC1+e, accBase+e, rdna4.DPPQuadPerm(1, 0, 3, 2))
		}
		for e := range uint32(8) {
			a.VCvtF16F32E64(c.vC2+e, rdna4.VReg(accBase+e))
			a.VCvtF16F32E64(c.vC3+e, rdna4.VReg(c.vC1+e))
		}
		for e := range uint32(8) {
			a.VPackB32F16(c.vC0+e, rdna4.VReg(c.vC2+e), rdna4.VReg(c.vC3+e))
		}
		a.SAndSaveExecB32(md_sSaveExec, md_sTmp0)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSStoreB32(c.vSmWrW, c.vC0+e, uint16(e*epiStrideB+hn*32))
		}
		a.SMovB32(rdna4.RegExecLo, md_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (c *moeDownRawCtx) emitEpilogueFlushHM(hm, epiStrideB uint32) {
	a := c.a
	for sM := range uint32(2) {
		rowOff := hm*16 + sM*8
		dsOff := uint16(sM * 8 * epiStrideB)
		if c.nTile == 128 {
			mSubStep := uint32(64)
			if c.mTile == 64 {
				mSubStep = 32
			}
			rowOff = sM*mSubStep + hm*16
			dsOff = uint16(sM * 16 * epiStrideB)
		}
		a.VAddNcU32Lit(c.vT0, rowOff, c.vXOff0)
		a.VAddNcU32(c.vT0, md_sMLocalBase, c.vT0)
		a.VCmpGtU32(md_sTokCnt, c.vT0)
		a.SAndB32(md_sTmp1, rdna4.RegVccLo, md_sSaveExec2)
		a.SAndSaveExecB32(md_sSaveExec, md_sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("epi_skip_%d_%d", hm, sM))
		a.DSLoadB128(c.vA, c.vSmRdA, dsOff)
		a.VAddNcU32(c.vT1, md_sOutOff, c.vT0)
		a.VMulLoU32(c.vT1, rdna4.VReg(c.vT1), md_sNDiv8)
		a.VAddNcU32(c.vT1, rdna4.VReg(c.vT1), c.vXScOff)
		a.VLshlrevB32(c.vT1, rdna4.SImm(4), c.vT1)
		a.SWaitDSCnt(0)
		a.GlobalStoreB128Ex(c.vT1, c.vA, md_sOutLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.Label(fmt.Sprintf("epi_skip_%d_%d", hm, sM))
		a.SMovB32(rdna4.RegExecLo, md_sSaveExec)
	}
}
