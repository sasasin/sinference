package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	// SGPR layout (all SLoadB128 / SLoadB64 aligned)
	mgu_sJobsLo      = 4
	mgu_sJobsHi      = 5
	mgu_sTMapLo      = 6
	mgu_sTMapHi      = 7
	mgu_sXS8Lo       = 8
	mgu_sXS8Hi       = 9
	mgu_sXScLo       = 10
	mgu_sXScHi       = 11
	mgu_sBktLo       = 12
	mgu_sOutS8Lo     = 14
	mgu_sOutScLo     = 16
	mgu_sLutLo       = 18
	mgu_sLut2Lo      = 20
	mgu_sN           = 22
	mgu_sK           = 23
	mgu_sTotalMTiles = 24
	mgu_sJobIdx      = 26
	mgu_sMLocalBase  = 27
	mgu_sGateLo      = 28
	mgu_sGateHi      = 29
	mgu_sUpLo        = 30
	mgu_sUpHi        = 31
	mgu_sTokOff      = 32
	mgu_sTokCnt      = 33
	mgu_sOutOff      = 34
	mgu_sTileNBase   = 35
	mgu_sNBlk256     = 36
	mgu_sRowBytes    = 37
	mgu_sKOuter      = 38
	mgu_sB256        = 39
	mgu_sSubIdx      = 40
	mgu_sTmp0        = 41
	mgu_sTmp1        = 42
	mgu_sTmp2        = 43
	mgu_sSaveExec    = 44
	mgu_sSaveExec2   = 45
	mgu_sPtrLo       = 46
	mgu_sPtrHi       = 47
	mgu_sWGateBaseLo = 48
	mgu_sWGateBaseHi = 49
	mgu_sWUpBaseLo   = 50
	mgu_sWUpBaseHi   = 51
	mgu_sXScStrideB  = 52
	mgu_sFourThirds  = 53
	mgu_sNegLog2E    = 54
	mgu_sInv127      = 55
	mgu_sF127        = 56
	mgu_sFNeg127     = 57
	mgu_sFTiny       = 58
	mgu_sNDiv4       = 59
	mgu_sNBlkQ       = 60
	mgu_sC00FF00FF   = 61
	mgu_sCFF00FF00   = 62
	mgu_sC00100010   = 63
	mgu_sC00204081   = 64
	mgu_sC01010101   = 65
	mgu_sMaskHiHalf  = 66
	mgu_sMaskOdd     = 67
	mgu_sPermX4Lo    = 68
	mgu_sPermX4Hi    = 69
	mgu_sPermX8Lo    = 70
	mgu_sPermX8Hi    = 71

	// VGPR layout (EXACTLY 192 VGPRs)
	mgu_vCS32     = 64
	mgu_vC0       = 64
	mgu_vB0       = 128
	mgu_vB1       = 136
	mgu_vA        = 144
	mgu_vANxt     = 148
	mgu_vPrefX0   = 152
	mgu_vPrefX1   = 156
	mgu_vPrefW    = 160
	mgu_vMeta0    = 168
	mgu_vMeta1    = 169
	mgu_vMeta2    = 170
	mgu_vMeta3    = 171
	mgu_vWSc0     = 172
	mgu_vWSc1     = 173
	mgu_vWRowMask = 174
	mgu_vLid      = 175
	mgu_vSmWrX0   = 176
	mgu_vSmWrW    = 177
	mgu_vSmRdA    = 178
	mgu_vSmRdB    = 179
	mgu_vXOff0    = 180
	mgu_vXOff1    = 181
	mgu_vWOff     = 182
	mgu_vXScOff   = 183
	mgu_vXScRdOff = 184
	mgu_vWScRdOff = 185
	mgu_vT0       = 186
	mgu_vT1       = 187
	mgu_vT2       = 188
	mgu_vT3       = 189
	mgu_vT4       = 190
	mgu_vT5       = 191

	mguLdsEpiG uint16 = 0
	mguLdsEpiU uint16 = 8192
)

type moeGateUpRawCtx struct {
	a         *rdna4.Asm
	gType     gguf.TensorType
	quantBlk  int
	mTile     int
	isIQ2S    bool
	isM256    bool
	isTail    bool
	localX    uint32
	nTile     uint32
	nMerged   uint32
	smStrideB uint32
	ldsA      uint16
	ldsB      uint16
	ldsTok    uint16
	ldsXSc    uint16
	ldsD      uint16
	ldsGrid   uint16
	ldsSigns  uint16
	ldsBytes  uint32
	name      string
}

func newMoEGateUpRawCtx(gType gguf.TensorType, quantBlk, mTile int) *moeGateUpRawCtx {
	isIQ2S := gType == gguf.TypeIQ2_S
	isIQ2XXS := gType == gguf.TypeIQ2_XXS
	if !isIQ2S && !isIQ2XXS {
		panic(fmt.Sprintf("BuildGroupedFusedMoEGateUpRawSpec: unsupported type %s", gType))
	}
	isM256 := mTile == 256
	isTail := mTile == 64
	localX, nTile := uint32(256), uint32(64)
	if isM256 {
		localX = 512
	}
	if isTail {
		nTile = 128
	}
	nMerged := nTile * 2
	name := fmt.Sprintf("GroupedFusedMoEGateUpS8V2_%s_q%d_m%d", gType.String(), quantBlk, mTile)
	if isTail {
		name = fmt.Sprintf("GroupedFusedMoEGateUpS8V2Tail_%s_q%d", gType.String(), quantBlk)
	}
	smStrideB := uint32(80)
	if isTail {
		smStrideB = 72
	}
	ldsA := uint16(0)
	ldsB := uint16(uint32(mTile) * smStrideB)
	ldsTok := ldsB + uint16(nMerged*smStrideB)
	ldsXSc := ldsTok + uint16(mTile*4)
	ldsD := ldsXSc + uint16(mTile*4)
	ldsGrid := ldsD + uint16(nMerged*4)
	var ldsSigns uint16
	var ldsBytes uint32
	if isIQ2S {
		ldsBytes = uint32(ldsGrid) + 8192
	} else {
		ldsSigns = ldsGrid + 2048
		ldsBytes = uint32(ldsSigns) + 128
	}
	return &moeGateUpRawCtx{
		a: rdna4.NewAsm(), gType: gType, quantBlk: quantBlk, mTile: mTile,
		isIQ2S: isIQ2S, isM256: isM256, isTail: isTail,
		localX: localX, nTile: nTile, nMerged: nMerged, smStrideB: smStrideB,
		ldsA: ldsA, ldsB: ldsB, ldsTok: ldsTok, ldsXSc: ldsXSc, ldsD: ldsD,
		ldsGrid: ldsGrid, ldsSigns: ldsSigns, ldsBytes: ldsBytes, name: name,
	}
}

func (c *moeGateUpRawCtx) emitLUTLoadIQ2S() {
	a := c.a
	a.VLshlrevB32(mgu_vT0, rdna4.SImm(4), mgu_vLid)
	if c.isM256 {
		a.GlobalLoadB128(mgu_vC0, mgu_vT0, mgu_sLutLo, 0)
		a.SWaitLoadCnt(0)
		a.DSStoreB128(mgu_vT0, mgu_vC0, c.ldsGrid)
		return
	}
	a.SClause(1)
	a.GlobalLoadB128(mgu_vC0, mgu_vT0, mgu_sLutLo, 0)
	a.GlobalLoadB128(mgu_vC0+4, mgu_vT0, mgu_sLutLo, 4096)
	a.SWaitLoadCnt(0)
	a.SClause(1)
	a.DSStoreB128(mgu_vT0, mgu_vC0, c.ldsGrid)
	a.DSStoreB128(mgu_vT0, mgu_vC0+4, c.ldsGrid+4096)
}

func (c *moeGateUpRawCtx) emitLUTLoadIQ2XXS() {
	a := c.a
	if c.isM256 {
		a.SMovB32Lit(mgu_sTmp0, 256)
		a.VCmpGtU32(mgu_sTmp0, mgu_vLid)
		a.SAndSaveExecB32(mgu_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("skip_xxs_grid")
	}
	a.VLshlrevB32(mgu_vT0, rdna4.SImm(3), mgu_vLid)
	a.GlobalLoadB64(mgu_vC0, mgu_vT0, mgu_sLutLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB64(mgu_vT0, mgu_vC0, c.ldsGrid)
	if c.isM256 {
		a.Label("skip_xxs_grid")
		a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)
	}
	a.VCmpGtU32(rdna4.SImm(32), mgu_vLid)
	a.SAndSaveExecB32(mgu_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_xxs_sgn")
	a.VLshlrevB32(mgu_vT0, rdna4.SImm(2), mgu_vLid)
	a.GlobalLoadB32(mgu_vC0, mgu_vT0, mgu_sLut2Lo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB32(mgu_vT0, mgu_vC0, c.ldsSigns)
	a.Label("skip_xxs_sgn")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)
}

func (c *moeGateUpRawCtx) emitPrologueAndLUT() {
	a := c.a
	a.VMovB32(mgu_vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mgu_sJobsLo, 0, 0x00)
	a.SLoadB128(mgu_sXS8Lo, 0, 0x10)
	a.SLoadB128(mgu_sBktLo, 0, 0x20)
	a.SLoadB128(mgu_sOutScLo, 0, 0x30)
	a.SLoadB128(mgu_sLut2Lo, 0, 0x40)
	a.SLoadB32(mgu_sTotalMTiles, 0, 0x50)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(3, mgu_sTotalMTiles)
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(mgu_sTmp0, 3, rdna4.SImm(3))
	a.SAddCoU32(mgu_sPtrLo, mgu_sTMapLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sTMapHi, rdna4.SImm(0))
	a.SLoadB64(mgu_sJobIdx, mgu_sPtrLo, 0)

	if c.isIQ2S {
		c.emitLUTLoadIQ2S()
	} else {
		c.emitLUTLoadIQ2XXS()
	}

	a.SWaitKMCnt(0)
	a.SMovB32(mgu_sTmp2, rdna4.SImm(48))
	a.SMulI32(mgu_sTmp0, mgu_sJobIdx, mgu_sTmp2)
	a.SMulHiU32(mgu_sTmp1, mgu_sJobIdx, mgu_sTmp2)
	a.SAddCoU32(mgu_sPtrLo, mgu_sJobsLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sPtrHi, mgu_sJobsHi, mgu_sTmp1)
	a.SLoadB128(mgu_sGateLo, mgu_sPtrLo, 0x00)
	a.SLoadB32(mgu_sTokOff, mgu_sPtrLo, 0x18)
	a.SLoadB32(mgu_sTokCnt, mgu_sPtrLo, 0x1C)
	a.SLoadB32(mgu_sOutOff, mgu_sPtrLo, 0x20)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(mgu_sTmp0, uint32(c.mTile))
	a.VCmpGtU32(mgu_sTmp0, mgu_vLid)
	a.SAndSaveExecB32(mgu_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_tok_ld")
	a.VAddNcU32(mgu_vT0, mgu_sMLocalBase, mgu_vLid)
	a.VCmpGtU32(mgu_sTokCnt, mgu_vT0)
	a.VCndMaskB32E64(mgu_vT0, rdna4.SImm(0), rdna4.VReg(mgu_vT0), rdna4.RegVccLo)
	a.VAddNcU32(mgu_vT0, mgu_sTokOff, mgu_vT0)
	a.VLshlrevB32(mgu_vT0, rdna4.SImm(2), mgu_vT0)
	a.GlobalLoadB32(mgu_vT1, mgu_vT0, mgu_sBktLo, 0)
	a.SWaitLoadCnt(0)
	a.VLshlrevB32(mgu_vT2, rdna4.SImm(2), mgu_vLid)
	a.DSStoreB32(mgu_vT2, mgu_vT1, c.ldsTok)
	a.Label("skip_tok_ld")
	a.SMovB32(rdna4.RegExecLo, mgu_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (c *moeGateUpRawCtx) emitConstantsAndCoords() {
	a := c.a
	if c.nTile == 64 {
		a.SLshlB32(mgu_sTileNBase, 2, rdna4.SImm(6))
	} else {
		a.SLshlB32(mgu_sTileNBase, 2, rdna4.SImm(7))
	}
	a.SLshrB32(mgu_sNBlk256, mgu_sK, rdna4.SImm(8))
	if c.isIQ2S {
		a.SMulI32Lit(mgu_sRowBytes, mgu_sNBlk256, 82)
	} else {
		a.SMulI32Lit(mgu_sRowBytes, mgu_sNBlk256, 66)
	}
	a.SLshlB32(mgu_sXScStrideB, mgu_sNBlk256, rdna4.SImm(2))
	a.SMovB32Lit(mgu_sFourThirds, 0x3FAAAAAB)
	a.SMovB32Lit(mgu_sNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(mgu_sInv127, 0x3C010204)
	a.SMovB32Lit(mgu_sF127, 0x42FE0000)
	a.SMovB32Lit(mgu_sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(mgu_sFTiny, 0x0DA24260)
	a.SMovB32Lit(mgu_sC00FF00FF, 0x00FF00FF)
	a.SMovB32Lit(mgu_sCFF00FF00, 0xFF00FF00)
	a.SMovB32Lit(mgu_sC00100010, 0x00100010)
	a.SMovB32Lit(mgu_sC00204081, 0x00204081)
	a.SMovB32Lit(mgu_sC01010101, 0x01010101)
	a.SMovB32Lit(mgu_sMaskHiHalf, 0xCCCCCCCC)
	a.SMovB32Lit(mgu_sMaskOdd, 0xAAAAAAAA)
	a.SMovB32Lit(mgu_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(mgu_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(mgu_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(mgu_sPermX8Hi, 0x76543210)
	a.SLshrB32(mgu_sNDiv4, mgu_sN, rdna4.SImm(2))
	if c.quantBlk == 64 {
		a.SLshrB32(mgu_sNBlkQ, mgu_sN, rdna4.SImm(6))
	} else {
		a.SLshrB32(mgu_sNBlkQ, mgu_sN, rdna4.SImm(5))
	}
	for r := range uint32(64) {
		a.VMovB32(r, rdna4.SImm(0))
	}

	c.emitLoadAndWMMACoords()
}

func (c *moeGateUpRawCtx) emitLoadAndWMMACoords() {
	a := c.a
	a.VLshrrevB32(mgu_vT0, rdna4.SImm(2), mgu_vLid)
	a.VAndB32(mgu_vT1, rdna4.SImm(3), mgu_vLid)
	a.VLshlrevB32(mgu_vT1, rdna4.SImm(4), mgu_vT1)
	a.VMadU32U24Lit(mgu_vSmWrX0, rdna4.VReg(mgu_vT0), c.smStrideB, rdna4.VReg(mgu_vT1))

	a.VLshlrevB32(mgu_vT2, rdna4.SImm(2), mgu_vT0)
	a.DSLoadB32(mgu_vT3, mgu_vT2, c.ldsTok)
	if !c.isTail {
		a.DSLoadB32(mgu_vT4, mgu_vT2, c.ldsTok+uint16((c.mTile/2)*4))
	}
	a.SWaitDSCnt(0)
	a.VMulLoU32(mgu_vXOff0, rdna4.VReg(mgu_vT3), mgu_sK)
	a.VAddNcU32(mgu_vXOff0, rdna4.VReg(mgu_vXOff0), mgu_vT1)
	if !c.isTail {
		a.VMulLoU32(mgu_vXOff1, rdna4.VReg(mgu_vT4), mgu_sK)
		a.VAddNcU32(mgu_vXOff1, rdna4.VReg(mgu_vXOff1), mgu_vT1)
	}

	a.SMovB32Lit(mgu_sTmp0, uint32(c.mTile))
	a.VCmpGtU32(mgu_sTmp0, mgu_vLid)
	a.SMovB32(mgu_sSaveExec, rdna4.RegVccLo)
	a.VAddNcU32(mgu_vT0, mgu_sMLocalBase, mgu_vLid)
	a.VCmpGtU32(mgu_sTokCnt, mgu_vT0)
	a.SAndB32(mgu_sSaveExec2, mgu_sSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(mgu_vT0, rdna4.SImm(0), rdna4.VReg(mgu_vLid), mgu_sSaveExec)
	a.VLshlrevB32(mgu_vT0, rdna4.SImm(2), mgu_vT0)
	a.DSLoadB32(mgu_vT1, mgu_vT0, c.ldsTok)
	a.SWaitDSCnt(0)
	a.VMulLoU32(mgu_vXScOff, rdna4.VReg(mgu_vT1), mgu_sXScStrideB)

	a.SMulI32(mgu_sTmp0, mgu_sTileNBase, mgu_sRowBytes)
	a.SMulHiU32(mgu_sTmp1, mgu_sTileNBase, mgu_sRowBytes)
	a.SAddCoU32(mgu_sWGateBaseLo, mgu_sGateLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sWGateBaseHi, mgu_sGateHi, mgu_sTmp1)
	a.SAddCoU32(mgu_sWUpBaseLo, mgu_sUpLo, mgu_sTmp0)
	a.SAddCoCiU32(mgu_sWUpBaseHi, mgu_sUpHi, mgu_sTmp1)

	a.VLshrrevB32(mgu_vT0, rdna4.SImm(5), mgu_vLid)
	a.VReadLaneB32(mgu_sTmp0, mgu_vT0, rdna4.SImm(0))
	halfWaves := c.localX / 64
	a.SCmpGeU32(mgu_sTmp0, rdna4.SImm(halfWaves))
	a.SCSelectB32(mgu_sWGateBaseLo, mgu_sWUpBaseLo, mgu_sWGateBaseLo)
	a.SCSelectB32(mgu_sWGateBaseHi, mgu_sWUpBaseHi, mgu_sWGateBaseHi)

	switch {
	case c.isM256:
		a.VLshrrevB32(mgu_vT0, rdna4.SImm(2), mgu_vLid)
		a.VAndB32(mgu_vT1, rdna4.SImm(3), mgu_vLid)
		a.VLshlrevB32(mgu_vT2, rdna4.SImm(4), mgu_vT1)
		a.VMadU32U24Lit(mgu_vSmWrW, rdna4.VReg(mgu_vT0), c.smStrideB, rdna4.VReg(mgu_vT2))
		a.VAndB32(mgu_vT2, rdna4.SImm(63), mgu_vT0)
	case !c.isTail:
		a.VLshrrevB32(mgu_vT0, rdna4.SImm(1), mgu_vLid)
		a.VAndB32(mgu_vT1, rdna4.SImm(1), mgu_vLid)
		a.VLshlrevB32(mgu_vT2, rdna4.SImm(5), mgu_vT1)
		a.VMadU32U24Lit(mgu_vSmWrW, rdna4.VReg(mgu_vT0), c.smStrideB, rdna4.VReg(mgu_vT2))
		a.VAndB32(mgu_vT2, rdna4.SImm(63), mgu_vT0)
	default:
		a.VMovB32(mgu_vT0, rdna4.VReg(mgu_vLid))
		a.VMulLoU32Lit(mgu_vSmWrW, rdna4.VReg(mgu_vT0), c.smStrideB)
		a.VAndB32Lit(mgu_vT2, 127, mgu_vT0)
	}
	a.VAddNcU32(mgu_vT3, mgu_sTileNBase, mgu_vT2)
	a.VCmpGtU32(mgu_sN, mgu_vT3)
	a.VCndMaskB32E64(mgu_vWRowMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(mgu_vT2, rdna4.VReg(mgu_vWRowMask), mgu_vT2)
	a.VMulLoU32(mgu_vWOff, rdna4.VReg(mgu_vT2), mgu_sRowBytes)

	a.VLshrrevB32(mgu_vT0, rdna4.SImm(5), mgu_vLid)
	a.VAndB32(mgu_vT1, rdna4.SImm(15), mgu_vLid)
	a.VLshrrevB32(mgu_vT2, rdna4.SImm(4), mgu_vLid)
	a.VAndB32(mgu_vT2, rdna4.SImm(1), mgu_vT2)
	a.VLshlrevB32(mgu_vT3, rdna4.SImm(3), mgu_vT2)

	if c.isTail {
		a.VMadU32U24Lit(mgu_vSmRdA, rdna4.VReg(mgu_vT1), c.smStrideB, rdna4.VReg(mgu_vT3))
		a.VLshrrevB32(mgu_vT4, rdna4.SImm(2), mgu_vT0)
		a.VAndB32(mgu_vT5, rdna4.SImm(3), mgu_vT0)
		a.VLshlrevB32(mgu_vT4, rdna4.SImm(7), mgu_vT4)
		a.VLshlAddU32(mgu_vT4, rdna4.VReg(mgu_vT5), rdna4.SImm(5), rdna4.VReg(mgu_vT4))
		a.VAddNcU32(mgu_vT1, rdna4.VReg(mgu_vT4), mgu_vT1)
		a.VMadU32U24Lit(mgu_vSmRdB, rdna4.VReg(mgu_vT1), c.smStrideB, rdna4.VReg(mgu_vT3))
		a.VAddNcU32Lit(mgu_vSmRdB, uint32(c.ldsB), mgu_vSmRdB)
		a.VLshlrevB32(mgu_vWScRdOff, rdna4.SImm(2), mgu_vT1)
		a.VAddNcU32Lit(mgu_vWScRdOff, uint32(c.ldsD), mgu_vWScRdOff)
		a.VLshlrevB32(mgu_vXScRdOff, rdna4.SImm(5), mgu_vT2)
		a.VAddNcU32Lit(mgu_vXScRdOff, uint32(c.ldsXSc), mgu_vXScRdOff)
		return
	}
	a.VLshrrevB32(mgu_vT4, rdna4.SImm(2), mgu_vT0)
	a.VLshlrevB32(mgu_vT4, rdna4.SImm(6), mgu_vT4)
	a.VAddNcU32(mgu_vT5, rdna4.VReg(mgu_vT4), mgu_vT1)
	a.VMadU32U24Lit(mgu_vSmRdA, rdna4.VReg(mgu_vT5), c.smStrideB, rdna4.VReg(mgu_vT3))
	a.VAddNcU32(mgu_vT2, rdna4.VReg(mgu_vT4), mgu_vT3)
	a.VLshlrevB32(mgu_vXScRdOff, rdna4.SImm(2), mgu_vT2)
	a.VAddNcU32Lit(mgu_vXScRdOff, uint32(c.ldsXSc), mgu_vXScRdOff)
	a.VAndB32(mgu_vT4, rdna4.SImm(1), mgu_vT0)
	a.VLshrrevB32(mgu_vT5, rdna4.SImm(1), mgu_vT0)
	a.VAndB32(mgu_vT5, rdna4.SImm(1), mgu_vT5)
	a.VLshlrevB32(mgu_vT4, rdna4.SImm(6), mgu_vT4)
	a.VLshlAddU32(mgu_vT4, rdna4.VReg(mgu_vT5), rdna4.SImm(5), rdna4.VReg(mgu_vT4))
	a.VAddNcU32(mgu_vT1, rdna4.VReg(mgu_vT4), mgu_vT1)
	a.VMadU32U24Lit(mgu_vSmRdB, rdna4.VReg(mgu_vT1), c.smStrideB, rdna4.VReg(mgu_vT3))
	a.VAddNcU32Lit(mgu_vSmRdB, uint32(c.ldsB), mgu_vSmRdB)
	a.VLshlrevB32(mgu_vWScRdOff, rdna4.SImm(2), mgu_vT1)
	a.VAddNcU32Lit(mgu_vWScRdOff, uint32(c.ldsD), mgu_vWScRdOff)
}

func (c *moeGateUpRawCtx) emitSWAR4(vDst, vGw, vSc3, vS4 uint32) {
	a := c.a
	a.VAndB32(mgu_vT3, mgu_sC00FF00FF, vGw)
	a.VLshrrevB32(mgu_vT4, rdna4.SImm(8), vGw)
	a.VAndB32(mgu_vT4, mgu_sC00FF00FF, mgu_vT4)
	a.VMadU32U24(mgu_vT3, rdna4.VReg(mgu_vT3), rdna4.VReg(vSc3), mgu_sC00100010)
	a.VLshrrevB32(mgu_vT3, rdna4.SImm(5), mgu_vT3)
	a.VAndB32(mgu_vT3, mgu_sC00FF00FF, mgu_vT3)
	a.VMadU32U24(mgu_vT4, rdna4.VReg(mgu_vT4), rdna4.VReg(vSc3), mgu_sC00100010)
	a.VLshlrevB32(mgu_vT4, rdna4.SImm(3), mgu_vT4)
	a.VAndOrB32(mgu_vT3, rdna4.VReg(mgu_vT4), mgu_sCFF00FF00, rdna4.VReg(mgu_vT3))
	a.VMulU32U24(mgu_vT4, mgu_sC00204081, vS4)
	a.VAndB32(mgu_vT4, mgu_sC01010101, mgu_vT4)
	a.VLshlrevB32(mgu_vT5, rdna4.SImm(8), mgu_vT4)
	a.VSubNcU32(mgu_vT5, rdna4.VReg(mgu_vT5), mgu_vT4)
	a.VXorB32(mgu_vT3, rdna4.VReg(mgu_vT3), mgu_vT5)
	a.VAddNcU32(vDst, rdna4.VReg(mgu_vT3), mgu_vT4)
}

type mguSWARQuadArgs struct {
	vDst [4]uint32
	vGw  [4]uint32
	vSc3 uint32
	vS4  [4]uint32
	tmpE [4]uint32
	tmpO [4]uint32
	tmpT [2]uint32
}

func (c *moeGateUpRawCtx) emitSWAR4Quad(p mguSWARQuadArgs) {
	a := c.a
	for i := range 4 {
		a.VAndB32(p.tmpE[i], mgu_sC00FF00FF, p.vGw[i])
	}
	for i := range 4 {
		a.VLshrrevB32(p.tmpO[i], rdna4.SImm(8), p.vGw[i])
	}
	for i := range 4 {
		a.VAndB32(p.tmpO[i], mgu_sC00FF00FF, p.tmpO[i])
	}
	for i := range 4 {
		a.VMadU32U24(p.tmpE[i], rdna4.VReg(p.tmpE[i]), rdna4.VReg(p.vSc3), mgu_sC00100010)
	}
	for i := range 4 {
		a.VMadU32U24(p.tmpO[i], rdna4.VReg(p.tmpO[i]), rdna4.VReg(p.vSc3), mgu_sC00100010)
	}
	for i := range 4 {
		a.VLshrrevB32(p.tmpE[i], rdna4.SImm(5), p.tmpE[i])
	}
	for i := range 4 {
		a.VLshlrevB32(p.tmpO[i], rdna4.SImm(3), p.tmpO[i])
	}
	for i := range 4 {
		a.VAndB32(p.tmpE[i], mgu_sC00FF00FF, p.tmpE[i])
	}
	for i := range 4 {
		a.VAndB32(p.tmpO[i], mgu_sCFF00FF00, p.tmpO[i])
	}
	for i := range 4 {
		a.VOrB32(p.tmpE[i], rdna4.VReg(p.tmpE[i]), p.tmpO[i])
	}
	for i := range 4 {
		a.VMulU32U24(p.tmpO[i], mgu_sC00204081, p.vS4[i])
	}
	for i := range 4 {
		a.VAndB32(p.tmpO[i], mgu_sC01010101, p.tmpO[i])
	}
	for half := range 2 {
		i0, i1 := half*2, half*2+1
		a.VLshlrevB32(p.tmpT[0], rdna4.SImm(8), p.tmpO[i0])
		a.VLshlrevB32(p.tmpT[1], rdna4.SImm(8), p.tmpO[i1])
		a.VSubNcU32(p.tmpT[0], rdna4.VReg(p.tmpT[0]), p.tmpO[i0])
		a.VSubNcU32(p.tmpT[1], rdna4.VReg(p.tmpT[1]), p.tmpO[i1])
		a.VXorB32(p.tmpE[i0], rdna4.VReg(p.tmpE[i0]), p.tmpT[0])
		a.VXorB32(p.tmpE[i1], rdna4.VReg(p.tmpE[i1]), p.tmpT[1])
		a.VAddNcU32(p.vDst[i0], rdna4.VReg(p.tmpE[i0]), p.tmpO[i0])
		a.VAddNcU32(p.vDst[i1], rdna4.VReg(p.tmpE[i1]), p.tmpO[i1])
	}
}

func (c *moeGateUpRawCtx) emitWMMA64(doSplitBarrier bool, midFn func()) {
	a := c.a
	s16 := uint16(16 * c.smStrideB)
	s32 := uint16(32 * c.smStrideB)
	s48 := uint16(48 * c.smStrideB)
	a.SClause(3)
	a.DSLoadB64(mgu_vB0+0, mgu_vSmRdB, 0)
	a.DSLoadB64(mgu_vB0+2, mgu_vSmRdB, s16)
	a.DSLoadB64(mgu_vB0+4, mgu_vSmRdA, 0)
	a.DSLoadB64(mgu_vB0+6, mgu_vSmRdA, s16)

	for ks := range uint16(4) {
		curB0, nxtB0 := uint32(mgu_vB0), uint32(mgu_vB1)
		if ks&1 == 1 {
			curB0, nxtB0 = mgu_vB1, mgu_vB0
		}
		curB1, curA0, curA1 := curB0+2, curB0+4, curB0+6
		nxtB1, nxtA0, nxtA1 := nxtB0+2, nxtB0+4, nxtB0+6
		kOff := ks * 16

		a.SWaitDSCnt(1)
		a.VWmmaS8(mgu_vCS32+0, curA0, curB0, mgu_vCS32+0)
		a.VWmmaS8(mgu_vCS32+8, curA0, curB1, mgu_vCS32+8)

		if ks < 3 {
			a.DSLoadB64(curA0, mgu_vSmRdA, s32+kOff)
			a.SWaitDSCnt(1)
			a.VWmmaS8(mgu_vCS32+16, curA1, curB0, mgu_vCS32+16)
			a.VWmmaS8(mgu_vCS32+24, curA1, curB1, mgu_vCS32+24)
			nOff := (ks + 1) * 16
			a.SClause(2)
			a.DSLoadB64(curA1, mgu_vSmRdA, s48+kOff)
			a.DSLoadB64(nxtB0, mgu_vSmRdB, nOff)
			a.DSLoadB64(nxtB1, mgu_vSmRdB, s16+nOff)
			a.SWaitDSCnt(3)
			a.VWmmaS8(mgu_vCS32+32, curA0, curB0, mgu_vCS32+32)
			a.VWmmaS8(mgu_vCS32+40, curA0, curB1, mgu_vCS32+40)
			a.SClause(1)
			a.DSLoadB64(nxtA0, mgu_vSmRdA, nOff)
			a.DSLoadB64(nxtA1, mgu_vSmRdA, s16+nOff)
			a.SWaitDSCnt(4)
			a.VWmmaS8(mgu_vCS32+48, curA1, curB0, mgu_vCS32+48)
			a.VWmmaS8(mgu_vCS32+56, curA1, curB1, mgu_vCS32+56)
			if ks == 1 && midFn != nil {
				midFn()
			}
			continue
		}
		a.DSLoadB64(curA0, mgu_vSmRdA, s32+kOff)
		a.SWaitDSCnt(1)
		a.VWmmaS8(mgu_vCS32+16, curA1, curB0, mgu_vCS32+16)
		a.VWmmaS8(mgu_vCS32+24, curA1, curB1, mgu_vCS32+24)
		a.DSLoadB64(curA1, mgu_vSmRdA, s48+kOff)
		a.SWaitDSCnt(1)
		a.VWmmaS8(mgu_vCS32+32, curA0, curB0, mgu_vCS32+32)
		a.VWmmaS8(mgu_vCS32+40, curA0, curB1, mgu_vCS32+40)
		a.SWaitDSCnt(0)
		if doSplitBarrier {
			a.SBarrierSignal()
		}
		a.VWmmaS8(mgu_vCS32+48, curA1, curB0, mgu_vCS32+48)
		a.VWmmaS8(mgu_vCS32+56, curA1, curB1, mgu_vCS32+56)
		if doSplitBarrier {
			a.SBarrierWait()
		}
	}
}

func (c *moeGateUpRawCtx) emitScaleAccum256() {
	a := c.a
	a.SClause(1)
	a.DSLoadB32(mgu_vWSc0, mgu_vWScRdOff, 0)
	a.DSLoadB32(mgu_vWSc1, mgu_vWScRdOff, 64)
	for hm := range uint32(4) {
		c0 := mgu_vCS32 + hm*16
		c1 := mgu_vCS32 + hm*16 + 8
		acc0 := hm * 16
		acc1 := hm*16 + 8
		xHmOff := uint16(hm * 64)
		a.SClause(1)
		a.DSLoadB128(mgu_vA, mgu_vXScRdOff, xHmOff)
		a.DSLoadB128(mgu_vANxt, mgu_vXScRdOff, xHmOff+16)
		for e := range uint32(8) {
			a.VCvtF32I32(c0+e, rdna4.VReg(c0+e))
			a.VCvtF32I32(c1+e, rdna4.VReg(c1+e))
		}
		a.SWaitDSCnt(0)
		if hm == 3 {
			a.SBarrierSignal()
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualMulF32(mgu_vB0+e, rdna4.VReg(mgu_vA+e), mgu_vWSc0, mgu_vB0+e+1, rdna4.VReg(mgu_vA+e+1), mgu_vWSc0)
			a.VDualMulF32(mgu_vB1+e, rdna4.VReg(mgu_vA+e), mgu_vWSc1, mgu_vB1+e+1, rdna4.VReg(mgu_vA+e+1), mgu_vWSc1)
		}
		for e := uint32(0); e < 4; e += 2 {
			a.VDualMulF32(mgu_vB0+4+e, rdna4.VReg(mgu_vANxt+e), mgu_vWSc0, mgu_vB0+4+e+1, rdna4.VReg(mgu_vANxt+e+1), mgu_vWSc0)
			a.VDualMulF32(mgu_vB1+4+e, rdna4.VReg(mgu_vANxt+e), mgu_vWSc1, mgu_vB1+4+e+1, rdna4.VReg(mgu_vANxt+e+1), mgu_vWSc1)
		}
		for e := uint32(0); e < 8; e += 2 {
			a.VDualFmacF32(acc0+e, rdna4.VReg(c0+e), mgu_vB0+e, acc0+e+1, rdna4.VReg(c0+e+1), mgu_vB0+e+1)
		}
		for e := uint32(0); e < 8; e += 2 {
			a.VDualFmacF32(acc1+e, rdna4.VReg(c1+e), mgu_vB1+e, acc1+e+1, rdna4.VReg(c1+e+1), mgu_vB1+e+1)
		}
		if hm == 3 {
			a.SBarrierWait()
		}
	}
}

// BuildGroupedFusedMoEGateUpRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8-WMMA Grouped Fused MoE Gate+Up+SwiGLU+QuantS8 kernel for IQ2_S and IQ2_XXS.
func BuildGroupedFusedMoEGateUpRawSpec(gType gguf.TensorType, quantBlk, mTile int) rdna4.KernelSpec {
	c := newMoEGateUpRawCtx(gType, quantBlk, mTile)
	c.emitPrologueAndLUT()
	c.emitConstantsAndCoords()
	c.emitOuterKLoop()
	c.emitEpilogue()

	rdna4.EmitDeallocVGPRsEpilogue(c.a, true)
	c.a.Label("early_exit")
	c.a.SEndPgm()

	words, err := c.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGroupedFusedMoEGateUpRawSpec(%s, q=%d, m=%d): %v", gType, quantBlk, mTile, err))
	}
	spec := rdna4.KernelSpec{
		Name:        c.name,
		VGPRCount:   192,
		SGPRCount:   80,
		LDSBytes:    c.ldsBytes,
		KernargSize: 88,
		MaxWGSize:   c.localX,
		EnableWGIdY: true,
		WGPModeZero: !c.isM256,
		Code:        words,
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
			{Offset: 0x48, Size: 4, Kind: 2},
			{Offset: 0x4C, Size: 4, Kind: 2},
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", c.name, err))
	}
	return spec
}
