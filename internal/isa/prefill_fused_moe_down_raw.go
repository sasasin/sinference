package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const mdSmStrideB uint32 = 80

// SGPR layout (all SLoadB128 / SLoadB64 destinations properly aligned)
const (
	md_sJobsLo       = 4
	md_sTMapLo       = 6
	md_sTMapHi       = 7
	md_sXS8Lo        = 8
	md_sXS8Hi        = 9
	md_sXScLo        = 10
	md_sXScHi        = 11
	md_sOutLo        = 12
	md_sLutLo        = 14
	md_sN            = 16
	md_sK            = 17
	md_sTotalMTiles  = 18
	md_sJobIdx       = 20
	md_sMLocalBase   = 21
	md_sDownLo       = 22
	md_sDownHi       = 23
	md_sTokCnt       = 24
	md_sOutOff       = 25
	md_sTileNBase    = 26
	md_sRowBytes     = 27
	md_sNBlkX        = 28
	md_sKNext        = 29
	md_sKCur         = 30
	md_sTmp0         = 31
	md_sTmp1         = 32
	md_sTmp2         = 33
	md_sSaveExec     = 34
	md_sSaveExec2    = 35
	md_sJobBaseLo    = 36
	md_sJobBaseHi    = 37
	md_sWBaseLo      = 38
	md_sWBaseHi      = 39
	md_sNDiv8        = 40
	md_sXRowStride   = 41
	md_sXScRowStride = 42
	md_sHalf1Mask    = 43
	md_sTileNV8      = 44
	md_sWRowMask     = 45
	md_sPerm0145     = 46
	md_sPermEven     = 47
	md_sPermOdd      = 48
)

type moeDownRawCtx struct {
	a         *rdna4.Asm
	isIQ4     bool
	isQ2      bool
	isQ5      bool
	isDual32  bool
	tail      bool
	mTile     uint32
	nTile     uint32
	nHM       uint32
	name      string
	ldsA      uint16
	ldsB      uint16
	ldsXSc    uint16
	ldsD      uint16
	ldsLut    uint16
	ldsBytes  uint32
	base      uint32
	vC0       uint32
	vC1       uint32
	vC2       uint32
	vC3       uint32
	vB0       uint32
	vB1       uint32
	vA        uint32
	vANxt     uint32
	vPrefX0   uint32
	vPrefX1   uint32
	vPrefW    uint32
	vPrefXSc  uint32
	vWSc0     uint32
	vWSc1     uint32
	vLid      uint32
	vSmWrX0   uint32
	vSmWrW    uint32
	vSmRdA    uint32
	vSmRdB    uint32
	vXOff0    uint32
	vXOff1    uint32
	vWOff     uint32
	vXScOff   uint32
	vPrefW5   uint32
	vXScRdOff uint32
	vWScRdOff uint32
	vT0       uint32
	vT1       uint32
	vT2       uint32
	vT3       uint32
	vgprCount uint32
}

func newMoEDownRawCtx(dType gguf.TensorType, tail bool) *moeDownRawCtx {
	isIQ4 := dType == gguf.TypeIQ4_NL
	isQ2 := dType == gguf.TypeQ2_0
	isQ5 := dType == gguf.TypeQ5_0
	isDual32 := isIQ4 || isQ5
	if !isIQ4 && !isQ2 && !isQ5 {
		panic(fmt.Sprintf("BuildGroupedFusedMoEDownRawSpec: unsupported type %s", dType))
	}
	mTile, nTile, nHM := uint32(128), uint32(128), uint32(4)
	name := fmt.Sprintf("GroupedFusedMoEDownS8V2_%s", dType.String())
	if tail {
		mTile = 64
		name = fmt.Sprintf("GroupedFusedMoEDownS8V2Tail_%s", dType.String())
		if isDual32 {
			nTile, nHM = 128, 2
		} else {
			nTile, nHM = 256, 4
		}
	}
	ldsA := uint16(0)
	ldsB := uint16(mTile * mdSmStrideB)
	ldsXSc := ldsB + uint16(nTile*mdSmStrideB)
	xScBytes := mTile * 4
	if isDual32 {
		xScBytes = mTile * 8
	}
	ldsD := ldsXSc + uint16(xScBytes)
	dBytes := nTile * 4
	if isDual32 {
		dBytes = nTile * 8
	}
	ldsLut := ldsD + uint16(dBytes)
	lutBytes := uint32(0)
	if isIQ4 {
		lutBytes = 512
	} else if isQ2 {
		lutBytes = 1024
	}
	base := nHM * 16
	const cExtra uint32 = 16
	return &moeDownRawCtx{
		a: rdna4.NewAsm(), isIQ4: isIQ4, isQ2: isQ2, isQ5: isQ5, isDual32: isDual32,
		tail: tail, mTile: mTile, nTile: nTile, nHM: nHM, name: name,
		ldsA: ldsA, ldsB: ldsB, ldsXSc: ldsXSc, ldsD: ldsD, ldsLut: ldsLut,
		ldsBytes: uint32(ldsLut) + lutBytes, base: base,
		vC0: base + 0, vC1: base + 8, vC2: base + 16, vC3: base + 24,
		vB0: base + cExtra + 16, vB1: base + cExtra + 20,
		vA: base + cExtra + 24, vANxt: base + cExtra + 28,
		vPrefX0: base + cExtra + 32, vPrefX1: base + cExtra + 36,
		vPrefW: base + cExtra + 40, vPrefXSc: base + cExtra + 45,
		vWSc0: base + cExtra + 46, vWSc1: base + cExtra + 47,
		vLid: base + cExtra + 48, vSmWrX0: base + cExtra + 49, vSmWrW: base + cExtra + 50,
		vSmRdA: base + cExtra + 51, vSmRdB: base + cExtra + 52,
		vXOff0: base + cExtra + 53, vXOff1: base + cExtra + 54,
		vWOff: base + cExtra + 55, vXScOff: base + cExtra + 56,
		vPrefW5: base + cExtra + 57, vXScRdOff: base + cExtra + 58, vWScRdOff: base + cExtra + 59,
		vT0: base + cExtra + 60, vT1: base + cExtra + 61, vT2: base + cExtra + 62, vT3: base + cExtra + 63,
		vgprCount: base + cExtra + 64,
	}
}

func (c *moeDownRawCtx) emitPrologueAndLUT() {
	a := c.a
	a.VMovB32(c.vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(md_sJobsLo, 0, 0x00)
	a.SLoadB128(md_sXS8Lo, 0, 0x10)
	a.SLoadB64(md_sOutLo, 0, 0x28)
	a.SLoadB64(md_sLutLo, 0, 0x38)
	a.SLoadB128(md_sN, 0, 0x48)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(3, md_sTotalMTiles)
	a.SCBranchSCC1("early_exit")

	switch {
	case c.isIQ4:
		a.VAndB32(c.vT0, rdna4.SImm(15), c.vLid)
		a.VLshrrevB32(c.vT1, rdna4.SImm(4), c.vLid)
		a.SClause(1)
		a.GlobalLoadU8(c.vT2, c.vT0, md_sLutLo, 0)
		a.GlobalLoadU8(c.vT3, c.vT1, md_sLutLo, 0)
		a.SLshlB32(md_sTmp0, 3, rdna4.SImm(3))
		a.SAddCoU32(md_sJobBaseLo, md_sTMapLo, md_sTmp0)
		a.SAddCoCiU32(md_sJobBaseHi, md_sTMapHi, rdna4.SImm(0))
		a.SLoadB64(md_sJobIdx, md_sJobBaseLo, 0)
		a.SWaitLoadCnt(0)
		a.VLshlAddU32(c.vT2, rdna4.VReg(c.vT3), rdna4.SImm(8), rdna4.VReg(c.vT2))
		a.VLshlrevB32(c.vT0, rdna4.SImm(1), c.vLid)
		a.DSStoreB16(c.vT0, c.vT2, c.ldsLut)
	case c.isQ2:
		a.SLshlB32(md_sTmp0, 3, rdna4.SImm(3))
		a.SAddCoU32(md_sJobBaseLo, md_sTMapLo, md_sTmp0)
		a.SAddCoCiU32(md_sJobBaseHi, md_sTMapHi, rdna4.SImm(0))
		a.SLoadB64(md_sJobIdx, md_sJobBaseLo, 0)
		a.VMovB32(c.vT2, rdna4.SImm(0))
		for k := range uint32(4) {
			a.VBfeU32(c.vT0, rdna4.VReg(c.vLid), rdna4.SImm(k*2), rdna4.SImm(2))
			a.VAddNcU32(c.vT0, rdna4.SNeg(-1), c.vT0)
			a.VAndB32Lit(c.vT0, 0xFF, c.vT0)
			if k == 0 {
				a.VMovB32(c.vT2, rdna4.VReg(c.vT0))
			} else {
				a.VLshlAddU32(c.vT2, rdna4.VReg(c.vT0), rdna4.SImm(k*8), rdna4.VReg(c.vT2))
			}
		}
		a.VLshlrevB32(c.vT0, rdna4.SImm(2), c.vLid)
		a.DSStoreB32(c.vT0, c.vT2, c.ldsLut)
	default:
		a.SLshlB32(md_sTmp0, 3, rdna4.SImm(3))
		a.SAddCoU32(md_sJobBaseLo, md_sTMapLo, md_sTmp0)
		a.SAddCoCiU32(md_sJobBaseHi, md_sTMapHi, rdna4.SImm(0))
		a.SLoadB64(md_sJobIdx, md_sJobBaseLo, 0)
	}

	a.SWaitKMCnt(0)
	a.SMovB32(md_sTmp2, rdna4.SImm(48))
	a.SMulI32(md_sTmp0, md_sJobIdx, md_sTmp2)
	a.SMulHiU32(md_sTmp1, md_sJobIdx, md_sTmp2)
	a.SAddCoU32(md_sJobBaseLo, md_sJobsLo, md_sTmp0)
	a.SAddCoCiU32(md_sJobBaseHi, md_sJobsLo+1, md_sTmp1)
	a.SLoadB64(md_sDownLo, md_sJobBaseLo, 0x10)
	a.SLoadB32(md_sTokCnt, md_sJobBaseLo, 0x1C)
	a.SLoadB32(md_sOutOff, md_sJobBaseLo, 0x20)
	a.SWaitKMCnt(0)
	if !c.isQ5 {
		a.SWaitDSCnt(0)
		a.SBarrier()
	}
}

func (c *moeDownRawCtx) emitTileAndLoadCoords() {
	a := c.a
	if c.nTile == 128 {
		a.SLshlB32(md_sTileNBase, 2, rdna4.SImm(7))
	} else {
		a.SLshlB32(md_sTileNBase, 2, rdna4.SImm(8))
	}
	if c.isDual32 {
		a.SLshrB32(md_sNBlkX, md_sK, rdna4.SImm(5))
	} else {
		a.SLshrB32(md_sNBlkX, md_sK, rdna4.SImm(6))
	}
	if c.isQ5 {
		a.SMulI32Lit(md_sRowBytes, md_sNBlkX, 22)
	} else {
		a.SMulI32Lit(md_sRowBytes, md_sNBlkX, 18)
	}
	a.SMovB32(md_sXRowStride, md_sK)
	a.SLshlB32(md_sXScRowStride, md_sNBlkX, rdna4.SImm(2))
	a.SLshrB32(md_sNDiv8, md_sN, rdna4.SImm(3))
	a.SLshrB32(md_sTileNV8, md_sTileNBase, rdna4.SImm(3))
	a.SMovB32Lit(md_sHalf1Mask, 0xAAAAAAAA)
	if c.isIQ4 {
		a.SMovB32Lit(md_sPerm0145, 0x05040100)
		a.SMovB32Lit(md_sPermEven, 0x06040200)
		a.SMovB32Lit(md_sPermOdd, 0x07050301)
	}
	for r := range c.base {
		a.VMovB32(r, rdna4.SImm(0))
	}

	a.VLshrrevB32(c.vT0, rdna4.SImm(2), c.vLid)
	a.VAndB32(c.vT1, rdna4.SImm(3), c.vLid)
	a.VLshlrevB32(c.vT1, rdna4.SImm(4), c.vT1)
	a.VMadU32U24Lit(c.vSmWrX0, rdna4.VReg(c.vT0), mdSmStrideB, rdna4.VReg(c.vT1))

	a.VAddNcU32(c.vT2, md_sMLocalBase, c.vT0)
	a.VCmpGtU32(md_sTokCnt, c.vT2)
	a.VAddNcU32(c.vT3, md_sOutOff, c.vT2)
	a.VCndMaskB32E64(c.vT2, rdna4.SImm(0), rdna4.VReg(c.vT3), rdna4.RegVccLo)
	a.VMulLoU32(c.vXOff0, rdna4.VReg(c.vT2), md_sXRowStride)
	a.VAddNcU32(c.vXOff0, rdna4.VReg(c.vXOff0), c.vT1)

	if c.mTile == 128 {
		a.VAddNcU32Lit(c.vT2, 64, c.vT0)
		a.VAddNcU32(c.vT2, md_sMLocalBase, c.vT2)
		a.VCmpGtU32(md_sTokCnt, c.vT2)
		a.VAddNcU32(c.vT3, md_sOutOff, c.vT2)
		a.VCndMaskB32E64(c.vT2, rdna4.SImm(0), rdna4.VReg(c.vT3), rdna4.RegVccLo)
		a.VMulLoU32(c.vXOff1, rdna4.VReg(c.vT2), md_sXRowStride)
		a.VAddNcU32(c.vXOff1, rdna4.VReg(c.vXOff1), c.vT1)
	}
	c.emitXScAndWCoords()
	c.emitWMMAReadCoords()
}

func (c *moeDownRawCtx) emitXScAndWCoords() {
	a := c.a
	switch {
	case c.isDual32 && c.mTile == 128:
		a.VLshrrevB32(c.vT0, rdna4.SImm(7), c.vLid)
		a.VAndB32Lit(c.vT1, 127, c.vLid)
	case c.isDual32 && c.mTile == 64:
		a.VLshrrevB32(c.vT0, rdna4.SImm(6), c.vLid)
		a.VAndB32(c.vT0, rdna4.SImm(1), c.vT0)
		a.VAndB32(c.vT1, rdna4.SImm(63), c.vLid)
	case c.mTile == 128:
		a.VMovB32(c.vT0, rdna4.SImm(0))
		a.VAndB32Lit(c.vT1, 127, c.vLid)
	default:
		a.VMovB32(c.vT0, rdna4.SImm(0))
		a.VAndB32(c.vT1, rdna4.SImm(63), c.vLid)
	}
	a.VAddNcU32(c.vT2, md_sMLocalBase, c.vT1)
	a.VCmpGtU32(md_sTokCnt, c.vT2)
	if !c.isDual32 || c.mTile == 64 {
		nScActive := c.mTile
		if c.isDual32 {
			nScActive = c.mTile * 2
		}
		a.SMovB32Lit(md_sTmp0, nScActive)
		a.SMovB32(md_sSaveExec, rdna4.RegVccLo)
		a.VCmpGtU32(md_sTmp0, c.vLid)
		a.SAndB32(md_sSaveExec, md_sSaveExec, rdna4.RegVccLo)
	} else {
		a.SMovB32(md_sSaveExec, rdna4.RegVccLo)
	}
	a.SMovB32(md_sSaveExec2, md_sSaveExec)
	a.VAddNcU32(c.vT3, md_sOutOff, c.vT2)
	a.VCndMaskB32E64(c.vT2, rdna4.SImm(0), rdna4.VReg(c.vT3), md_sSaveExec2)
	a.VMulLoU32(c.vXScOff, rdna4.VReg(c.vT2), md_sXScRowStride)
	a.VLshlrevB32(c.vT0, rdna4.SImm(2), c.vT0)
	a.VAddNcU32(c.vXScOff, rdna4.VReg(c.vXScOff), c.vT0)

	if c.nTile == 128 {
		a.VLshrrevB32(c.vT0, rdna4.SImm(1), c.vLid)
		a.VAndB32(c.vT1, rdna4.SImm(1), c.vLid)
		a.VLshlrevB32(c.vT2, rdna4.SImm(5), c.vT1)
		a.VMadU32U24Lit(c.vSmWrW, rdna4.VReg(c.vT0), mdSmStrideB, rdna4.VReg(c.vT2))
	} else {
		a.VMovB32(c.vT0, rdna4.VReg(c.vLid))
		a.VMovB32(c.vT1, rdna4.SImm(0))
		a.VMulLoU32Lit(c.vSmWrW, rdna4.VReg(c.vT0), mdSmStrideB)
	}
	a.VAddNcU32(c.vT2, md_sTileNBase, c.vT0)
	a.VCmpGtU32(md_sN, c.vT2)
	a.SMovB32(md_sWRowMask, rdna4.RegVccLo)
	a.SMulI32(md_sTmp0, md_sTileNBase, md_sRowBytes)
	a.SMulHiU32(md_sTmp1, md_sTileNBase, md_sRowBytes)
	a.SAddCoU32(md_sWBaseLo, md_sDownLo, md_sTmp0)
	a.SAddCoCiU32(md_sWBaseHi, md_sDownHi, md_sTmp1)
	a.VCndMaskB32E64(c.vT3, rdna4.SImm(0), rdna4.VReg(c.vT0), md_sWRowMask)
	a.VMulLoU32(c.vWOff, rdna4.VReg(c.vT3), md_sRowBytes)
	if c.isIQ4 {
		a.VLshlrevB32(c.vT2, rdna4.SImm(4), c.vT1)
		a.VAddNcU32(c.vWOff, rdna4.VReg(c.vWOff), c.vT2)
	} else if c.isQ5 {
		a.VMulLoU32Lit(c.vT2, rdna4.VReg(c.vT1), 20)
		a.VAddNcU32(c.vWOff, rdna4.VReg(c.vWOff), c.vT2)
	}
}

func (c *moeDownRawCtx) emitWMMAReadCoords() {
	a := c.a
	a.VLshrrevB32(c.vT0, rdna4.SImm(5), c.vLid)
	a.VAndB32(c.vT1, rdna4.SImm(15), c.vLid)
	a.VLshrrevB32(c.vT2, rdna4.SImm(4), c.vLid)
	a.VAndB32(c.vT2, rdna4.SImm(1), c.vT2)
	a.VLshlrevB32(c.vT3, rdna4.SImm(3), c.vT2)

	if c.tail && c.isQ2 {
		a.VMadU32U24Lit(c.vSmRdA, rdna4.VReg(c.vT1), mdSmStrideB, rdna4.VReg(c.vT3))
		a.VLshlrevB32(c.vT0, rdna4.SImm(5), c.vT0)
		a.VAddNcU32(c.vT1, rdna4.VReg(c.vT0), c.vT1)
		a.VMadU32U24Lit(c.vSmRdB, rdna4.VReg(c.vT1), mdSmStrideB, rdna4.VReg(c.vT3))
		a.VAddNcU32Lit(c.vSmRdB, uint32(c.ldsB), c.vSmRdB)
		a.VLshlrevB32(c.vWScRdOff, rdna4.SImm(2), c.vT1)
		a.VAddNcU32Lit(c.vWScRdOff, uint32(c.ldsD), c.vWScRdOff)
		a.VLshlrevB32(c.vXScRdOff, rdna4.SImm(5), c.vT2)
		a.VAddNcU32Lit(c.vXScRdOff, uint32(c.ldsXSc), c.vXScRdOff)
		return
	}
	a.VLshrrevB32(c.vC0, rdna4.SImm(2), c.vT0)
	if c.mTile == 128 {
		a.VLshlrevB32(c.vC0, rdna4.SImm(6), c.vC0)
	} else {
		a.VLshlrevB32(c.vC0, rdna4.SImm(5), c.vC0)
	}
	a.VAddNcU32(c.vC1, rdna4.VReg(c.vC0), c.vT1)
	a.VMadU32U24Lit(c.vSmRdA, rdna4.VReg(c.vC1), mdSmStrideB, rdna4.VReg(c.vT3))

	a.VAndB32(c.vT0, rdna4.SImm(3), c.vT0)
	a.VLshlrevB32(c.vT0, rdna4.SImm(5), c.vT0)
	a.VAddNcU32(c.vT1, rdna4.VReg(c.vT0), c.vT1)
	a.VMadU32U24Lit(c.vSmRdB, rdna4.VReg(c.vT1), mdSmStrideB, rdna4.VReg(c.vT3))
	a.VAddNcU32Lit(c.vSmRdB, uint32(c.ldsB), c.vSmRdB)

	a.VLshlrevB32(c.vWScRdOff, rdna4.SImm(2), c.vT1)
	a.VAddNcU32Lit(c.vWScRdOff, uint32(c.ldsD), c.vWScRdOff)

	a.VAddNcU32(c.vT2, rdna4.VReg(c.vC0), c.vT3)
	a.VLshlrevB32(c.vXScRdOff, rdna4.SImm(2), c.vT2)
	a.VAddNcU32Lit(c.vXScRdOff, uint32(c.ldsXSc), c.vXScRdOff)
}

func (c *moeDownRawCtx) emitPrefetch(sKArg uint32, tag string) {
	a := c.a
	a.SAddCoU32(md_sJobBaseLo, md_sXS8Lo, sKArg)
	a.SAddCoCiU32(md_sJobBaseHi, md_sXS8Hi, rdna4.SImm(0))
	if c.mTile == 128 {
		a.SClause(1)
		a.GlobalLoadB128(c.vPrefX0, c.vXOff0, md_sJobBaseLo, 0)
		a.GlobalLoadB128(c.vPrefX1, c.vXOff1, md_sJobBaseLo, 0)
	} else {
		a.GlobalLoadB128(c.vPrefX0, c.vXOff0, md_sJobBaseLo, 0)
	}
	if c.isDual32 {
		a.SLshrB32(md_sTmp0, sKArg, rdna4.SImm(3))
	} else {
		a.SLshrB32(md_sTmp0, sKArg, rdna4.SImm(4))
	}
	a.SAddCoU32(md_sJobBaseLo, md_sXScLo, md_sTmp0)
	a.SAddCoCiU32(md_sJobBaseHi, md_sXScHi, rdna4.SImm(0))
	a.GlobalLoadB32(c.vPrefXSc, c.vXScOff, md_sJobBaseLo, 0)

	switch {
	case c.isIQ4:
		a.SLshrB32(md_sTmp0, sKArg, rdna4.SImm(6))
		a.SMulI32Lit(md_sTmp0, md_sTmp0, 36)
		a.SAddCoU32(md_sJobBaseLo, md_sWBaseLo, md_sTmp0)
		a.SAddCoCiU32(md_sJobBaseHi, md_sWBaseHi, rdna4.SImm(0))
		a.SClause(1)
		a.GlobalLoadB128Ex(c.vPrefW+0, c.vWOff, md_sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(c.vPrefW+4, c.vWOff, md_sJobBaseLo, 16, rdna4.THDefault, rdna4.ScopeCU)
	case c.isQ5:
		a.SLshrB32(md_sTmp0, sKArg, rdna4.SImm(6))
		a.SMulI32Lit(md_sTmp0, md_sTmp0, 44)
		a.SAddCoU32(md_sJobBaseLo, md_sWBaseLo, md_sTmp0)
		a.SAddCoCiU32(md_sJobBaseHi, md_sWBaseHi, rdna4.SImm(0))
		a.SClause(2)
		a.GlobalLoadB128Ex(c.vPrefW+0, c.vWOff, md_sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(c.vPrefW+4, c.vWOff, md_sJobBaseLo, 16, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadB32Ex(c.vPrefW5, c.vWOff, md_sJobBaseLo, 20, rdna4.THDefault, rdna4.ScopeCU)
	case c.nTile == 128:
		c.emitPrefetchQ2Normal(sKArg, tag)
	default:
		c.emitPrefetchQ2Tail(sKArg, tag)
	}
}

func (c *moeDownRawCtx) emitPrefetchQ2Normal(sKArg uint32, tag string) {
	a := c.a
	a.SLshrB32(md_sTmp1, sKArg, rdna4.SImm(6))
	a.SLshrB32(md_sTmp0, md_sTmp1, rdna4.SImm(1))
	a.SMulI32Lit(md_sTmp0, md_sTmp0, 36)
	a.SAndB32(md_sTmp1, md_sTmp1, rdna4.SImm(1))
	a.SCmpEqU32(md_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_q2_odd")
	a.VAndB32(c.vT0, rdna4.SImm(1), c.vLid)
	a.VLshlAddU32(c.vT0, rdna4.VReg(c.vT0), rdna4.SImm(3), rdna4.VReg(c.vWOff))
	a.SAddCoU32(md_sJobBaseLo, md_sWBaseLo, md_sTmp0)
	a.SAddCoCiU32(md_sJobBaseHi, md_sWBaseHi, rdna4.SImm(0))
	a.GlobalLoadB128Ex(c.vPrefW+0, c.vT0, md_sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.SBranch(tag + "_q2_ld_done")
	a.Label(tag + "_q2_odd")
	a.VAndB32(c.vT0, rdna4.SImm(1), c.vLid)
	a.VLshlAddU32(c.vT0, rdna4.VReg(c.vT0), rdna4.SImm(2), rdna4.VReg(c.vWOff))
	a.SAddCoU32(md_sTmp0, md_sTmp0, rdna4.SImm(16))
	a.SAddCoU32(md_sJobBaseLo, md_sWBaseLo, md_sTmp0)
	a.SAddCoCiU32(md_sJobBaseHi, md_sWBaseHi, rdna4.SImm(0))
	a.GlobalLoadB128Ex(c.vPrefW+0, c.vT0, md_sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.Label(tag + "_q2_ld_done")
}

func (c *moeDownRawCtx) emitPrefetchQ2Tail(sKArg uint32, tag string) {
	a := c.a
	a.SLshrB32(md_sTmp1, sKArg, rdna4.SImm(6))
	a.SLshrB32(md_sTmp0, md_sTmp1, rdna4.SImm(1))
	a.SMulI32Lit(md_sTmp0, md_sTmp0, 36)
	a.SAndB32(md_sTmp1, md_sTmp1, rdna4.SImm(1))
	a.SCmpEqU32(md_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_q2t_odd")
	a.SAddCoU32(md_sJobBaseLo, md_sWBaseLo, md_sTmp0)
	a.SAddCoCiU32(md_sJobBaseHi, md_sWBaseHi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalLoadB128Ex(c.vPrefW+0, c.vWOff, md_sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16(c.vPrefW+4, c.vWOff, md_sJobBaseLo, 16)
	a.SBranch(tag + "_q2t_ld_done")
	a.Label(tag + "_q2t_odd")
	a.SAddCoU32(md_sTmp0, md_sTmp0, rdna4.SImm(16))
	a.SAddCoU32(md_sJobBaseLo, md_sWBaseLo, md_sTmp0)
	a.SAddCoCiU32(md_sJobBaseHi, md_sWBaseHi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalLoadB128Ex(c.vPrefW+0, c.vWOff, md_sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB32Ex(c.vPrefW+4, c.vWOff, md_sJobBaseLo, 16, rdna4.THDefault, rdna4.ScopeCU)
	a.Label(tag + "_q2t_ld_done")
}

// BuildGroupedFusedMoEDownRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8-WMMA Grouped Fused MoE Down kernel for IQ4_NL, Q5_0, and Q2_0.
func BuildGroupedFusedMoEDownRawSpec(dType gguf.TensorType, tail bool) rdna4.KernelSpec {
	c := newMoEDownRawCtx(dType, tail)
	a := c.a
	c.emitPrologueAndLUT()
	c.emitTileAndLoadCoords()

	a.SMovB32(md_sKCur, rdna4.SImm(0))
	c.emitPrefetch(md_sKCur, "prol")
	a.SWaitLoadCnt(0)
	c.emitCommit(md_sKCur, "prol")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(md_sKNext, rdna4.SImm(64))
	a.SCmpGeU32(md_sKNext, md_sK)
	a.SCBranchSCC1("k_tail")

	a.Label("k_loop")
	c.emitPrefetch(md_sKNext, "main")
	c.emitDownWMMA(true)
	a.SWaitLoadCnt(0)
	c.emitCommit(md_sKNext, "main")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32(md_sKNext, md_sKNext, rdna4.SImm(64))
	a.SCmpLtU32(md_sKNext, md_sK)
	a.SCBranchSCC1("k_loop")

	a.Label("k_tail")
	c.emitDownWMMA(false)
	a.SBarrier()

	c.emitEpilogue()
	rdna4.EmitDeallocVGPRsEpilogue(a, true)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGroupedFusedMoEDownRawSpec(%s, tail=%v): %v", dType, tail, err))
	}
	spec := rdna4.KernelSpec{
		Name:        c.name,
		VGPRCount:   c.vgprCount,
		SGPRCount:   56,
		LDSBytes:    c.ldsBytes,
		KernargSize: 88,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: true,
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
