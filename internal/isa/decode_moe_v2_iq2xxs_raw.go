package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mxxsLDSHalf uint16 = 2640
	mxxsLDSSign uint16 = 5280
	mxxsLDSGrid uint16 = 7328

	mxxsSPlanLo    = 4
	mxxsSPlanHi    = 5
	mxxsSRngLo     = 6
	mxxsSXLo       = 8
	mxxsSXHi       = 9
	mxxsSOutLo     = 10
	mxxsSLutLo     = 12
	mxxsSLut2Lo    = 14
	mxxsSTotHits   = 16
	mxxsSRows      = 17
	mxxsSCols      = 18
	mxxsSPlanPtrLo = 20
	mxxsSPlanPtrHi = 21
	mxxsSTmp0      = 22
	mxxsSTmp1      = 23
	mxxsSGAddrLo   = 24
	mxxsSGAddrHi   = 25
	mxxsSUAddrLo   = 26
	mxxsSUAddrHi   = 27
	mxxsSCount     = 28
	mxxsSSubID     = 29
	mxxsSRow       = 30
	mxxsSNb        = 31
	mxxsSTok0      = 32
	mxxsSHid0      = 36
	mxxsSXTok0     = 40
	mxxsSRowBytes  = 48
	mxxsSTotalV4   = 49
	mxxsSB         = 50
	mxxsSQuarter   = 53
	mxxsSSaveExec  = 54
	mxxsSSaveExec2 = 55

	mxxsVG        = 0
	mxxsVU        = 4
	mxxsVCurLutG  = 8
	mxxsVCurLutU  = 12
	mxxsVPrefLutG = 16
	mxxsVPrefLutU = 20
	mxxsVX        = 24
	mxxsVSmG      = 32
	mxxsVSmU      = 36
	mxxsVCurDbG   = 40
	mxxsVCurDbU   = 41
	mxxsVCurSgnG  = 42
	mxxsVCurSgnU  = 43
	mxxsVBase     = 48
	mxxsVBaseSub  = 49
	mxxsVBaseSubL = 50
	mxxsVL7       = 51
	mxxsVXOff     = 52
	mxxsVLid      = 53
	mxxsVDG       = 54
	mxxsVDU       = 55
	mxxsVGIdxG    = 56
	mxxsVGIdxU    = 57
	mxxsVAuxLoG   = 58
	mxxsVAuxHiG   = 59
	mxxsVAuxLoU   = 60
	mxxsVAuxHiU   = 61
	mxxsVT0       = 62
	mxxsVT1       = 63
	mxxsVT2       = 64
	mxxsVT3       = 65
	mxxsVT4       = 66
	mxxsVT5       = 67
	mxxsVT6       = 68
	mxxsVT7       = 69
	mxxsVX1       = mxxsVPrefLutG
)

type moeIQ2XXSRawBuilder struct {
	a          *rdna4.Asm
	uniqueMode bool
	maxK       int
}

// BuildMoEGateUpV2IQ2XXSRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// fused Gate + Up + SwiGLU MoE kernel for IQ2_XXS weights (both Unique and Multi modes).
func BuildMoEGateUpV2IQ2XXSRawSpec(uniqueMode bool) rdna4.KernelSpec {
	maxK := 1
	modeName := "Multi"
	if uniqueMode {
		maxK = 4
		modeName = "Uniq"
	}
	name := fmt.Sprintf("MoE_%sGateUpV2_%d", modeName, gguf.TypeIQ2_XXS)
	b := &moeIQ2XXSRawBuilder{
		a:          rdna4.NewAsm(),
		uniqueMode: uniqueMode,
		maxK:       maxK,
	}
	b.emitPrologue()
	b.emitPrologueLoads()
	b.emitBlkLoop()
	b.emitEpilogue()

	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEGateUpV2IQ2XXSRawSpec(%s): %v", name, err))
	}
	vgprCnt := uint32(72)
	if uniqueMode {
		vgprCnt = 88
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     vgprCnt,
		SGPRCount:     64,
		LDSBytes:      11424,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero:   true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

func (b *moeIQ2XXSRawBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mxxsVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mxxsSPlanLo, 0, 0x00)
	a.SLoadB128(mxxsSXLo, 0, 0x10)
	a.SLoadB128(mxxsSLutLo, 0, 0x20)
	a.SLoadB128(mxxsSTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mxxsSTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	cntOff := uint32(0)
	if b.uniqueMode {
		cntOff = 4
	}
	a.SLoadB32(mxxsSTotHits, mxxsSRngLo, cntOff)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mxxsSTotHits)
	a.SCBranchSCC1("early_exit")

	if b.uniqueMode {
		a.SLshlB32(mxxsSTmp0, 3, rdna4.SImm(6))
		a.SAddCoU32(mxxsSPlanPtrLo, mxxsSPlanLo, mxxsSTmp0)
		a.SAddCoCiU32(mxxsSPlanPtrHi, mxxsSPlanHi, rdna4.SImm(0))
		a.SLoadB128(mxxsSGAddrLo, mxxsSPlanPtrLo, 0x00)
		a.SLoadB32(mxxsSCount, mxxsSPlanPtrLo, 0x18)
		a.SLoadB128(mxxsSTok0, mxxsSPlanPtrLo, 0x20)
		a.SLoadB128(mxxsSHid0, mxxsSPlanPtrLo, 0x30)
		a.SWaitKMCnt(0)
	} else {
		a.SLshlB32(mxxsSTmp0, 3, rdna4.SImm(5))
		a.SAddCoU32(mxxsSPlanPtrLo, mxxsSPlanLo, mxxsSTmp0)
		a.SAddCoCiU32(mxxsSPlanPtrHi, mxxsSPlanHi, rdna4.SImm(0))
		a.SLoadB128(mxxsSGAddrLo, mxxsSPlanPtrLo, 0x00)
		a.SLoadB32(mxxsSTok0, mxxsSPlanPtrLo, 0x1C)
		a.SMovB32(mxxsSCount, rdna4.SImm(1))
		a.SMovB32(mxxsSHid0, 3)
		a.SWaitKMCnt(0)
	}

	a.SLshrB32(mxxsSNb, mxxsSCols, rdna4.SImm(8))
	a.SCmpEqU32(mxxsSNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(mxxsSRowBytes, mxxsSNb, 66)
	a.SMovB32Lit(mxxsSQuarter, 0x3E800000)

	a.SLshlB32(mxxsSTmp1, mxxsSCols, rdna4.SImm(2))
	for k := uint32(0); k < uint32(b.maxK); k++ {
		a.SMulI32(mxxsSTmp0, mxxsSTok0+k, mxxsSTmp1)
		a.SMulHiU32(mxxsSSaveExec, mxxsSTok0+k, mxxsSTmp1)
		a.SAddCoU32(mxxsSXTok0+k*2, mxxsSXLo, mxxsSTmp0)
		a.SAddCoCiU32(mxxsSXTok0+k*2+1, mxxsSXHi, mxxsSSaveExec)
	}
}

func (b *moeIQ2XXSRawBuilder) emitPrologueLoads() {
	a := b.a
	a.SLshlB32(mxxsSTmp0, 2, rdna4.SImm(2))
	a.SSubCoU32(mxxsSTmp1, mxxsSRows, mxxsSTmp0)
	a.SMinU32(mxxsSTmp1, mxxsSTmp1, rdna4.SImm(4))
	a.SMulI32(mxxsSTotalV4, mxxsSTmp1, mxxsSRowBytes)
	a.SLshrB32(mxxsSTotalV4, mxxsSTotalV4, rdna4.SImm(4))

	a.SMulI32(mxxsSTmp1, mxxsSTmp0, mxxsSRowBytes)
	a.SMulHiU32(mxxsSSaveExec, mxxsSTmp0, mxxsSRowBytes)
	a.SAddCoU32(mxxsSGAddrLo, mxxsSGAddrLo, mxxsSTmp1)
	a.SAddCoCiU32(mxxsSGAddrHi, mxxsSGAddrHi, mxxsSSaveExec)
	a.SAddCoU32(mxxsSUAddrLo, mxxsSUAddrLo, mxxsSTmp1)
	a.SAddCoCiU32(mxxsSUAddrHi, mxxsSUAddrHi, mxxsSSaveExec)

	a.VCmpGtU32(mxxsSTotalV4, mxxsVLid)
	a.SMovB32(mxxsSSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(mxxsVT0, rdna4.SImm(0), rdna4.VReg(mxxsVLid), mxxsSSaveExec)
	a.VLshlrevB32(mxxsVT0, rdna4.SImm(4), mxxsVT0)

	a.VAddNcU32Lit(mxxsVT1, 128, mxxsVLid)
	a.VCmpGtU32(mxxsSTotalV4, mxxsVT1)
	a.SMovB32(mxxsSSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(mxxsVT2, rdna4.SImm(0), rdna4.VReg(mxxsVT1), mxxsSSaveExec2)
	a.VLshlrevB32(mxxsVT2, rdna4.SImm(4), mxxsVT2)

	a.VLshlrevB32(mxxsVT7, rdna4.SImm(4), mxxsVLid)

	a.SClause(4)
	a.GlobalLoadB128Ex(mxxsVCurLutG, mxxsVT0, mxxsSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mxxsVCurLutU, mxxsVT0, mxxsSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128(mxxsVSmG, mxxsVT7, mxxsSLut2Lo, 0)
	a.GlobalLoadB128(mxxsVX+0, mxxsVT7, mxxsSLutLo, 0)
	a.GlobalLoadB128(mxxsVX+4, mxxsVT7, mxxsSLutLo, 2048)
	a.SAndSaveExecB32(mxxsSTmp1, mxxsSSaveExec2)
	a.SCBranchExecZ("xxs_skip_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(mxxsVPrefLutG, mxxsVT2, mxxsSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mxxsVPrefLutU, mxxsVT2, mxxsSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("xxs_skip_ld1")
	a.SMovB32(rdna4.RegExecLo, mxxsSTmp1)

	a.VLshrrevB32(mxxsVT3, rdna4.SImm(5), mxxsVLid)
	a.VReadLaneB32(mxxsSSubID, mxxsVT3, rdna4.SImm(0))
	a.SAddCoU32(mxxsSRow, mxxsSTmp0, mxxsSSubID)

	a.VAndB32(mxxsVT3, rdna4.SImm(31), mxxsVLid)
	a.VLshrrevB32(mxxsVT4, rdna4.SImm(2), mxxsVT3)
	a.VAndB32(mxxsVT5, rdna4.SImm(3), mxxsVT3)
	a.VMulLoU32(mxxsVL7, rdna4.SImm(7), rdna4.VReg(mxxsVT5))
	a.VLshlrevB32(mxxsVXOff, rdna4.SImm(5), mxxsVT3)

	a.SMulI32(mxxsSTmp1, mxxsSSubID, mxxsSRowBytes)
	a.VMovB32(mxxsVBase, mxxsSTmp1)
	a.VLshlrevB32(mxxsVT6, rdna4.SImm(3), mxxsVT4)
	a.VAddNcU32(mxxsVBaseSub, rdna4.VReg(mxxsVBase), mxxsVT6)
	a.VAddNcU32(mxxsVBaseSubL, rdna4.VReg(mxxsVBaseSub), mxxsVT5)

	for k := uint32(0); k < uint32(b.maxK); k++ {
		a.VMovB32(mxxsVG+k, rdna4.SImm(0))
		a.VMovB32(mxxsVU+k, rdna4.SImm(0))
	}

	a.SWaitLoadCnt(0)
	a.SClause(2)
	a.DSStoreB128(mxxsVT7, mxxsVSmG, mxxsLDSSign)
	a.DSStoreB128(mxxsVT7, mxxsVX+0, mxxsLDSGrid)
	a.DSStoreB128(mxxsVT7, mxxsVX+4, mxxsLDSGrid+2048)

	a.SAndSaveExecB32(mxxsSTmp1, mxxsSSaveExec)
	a.SCBranchExecZ("xxs_st0")
	a.SClause(1)
	a.DSStoreB128(mxxsVT0, mxxsVCurLutG, 0)
	a.DSStoreB128(mxxsVT0, mxxsVCurLutU, mxxsLDSHalf)
	a.Label("xxs_st0")
	a.SMovB32(rdna4.RegExecLo, mxxsSTmp1)

	a.SAndSaveExecB32(mxxsSTmp1, mxxsSSaveExec2)
	a.SCBranchExecZ("xxs_st1")
	a.SClause(1)
	a.DSStoreB128(mxxsVT2, mxxsVPrefLutG, 0)
	a.DSStoreB128(mxxsVT2, mxxsVPrefLutU, mxxsLDSHalf)
	a.Label("xxs_st1")
	a.SMovB32(rdna4.RegExecLo, mxxsSTmp1)

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpGeU32(mxxsSRow, mxxsSRows)
	a.SCBranchSCC1("early_exit")
}

func (b *moeIQ2XXSRawBuilder) emitDecodeMetaXXS() {
	a := b.a
	a.SClause(7)
	a.DSLoadU16(mxxsVDG, mxxsVBase, 0)
	a.DSLoadU8(mxxsVGIdxG, mxxsVBaseSubL, 2)
	a.DSLoadU16(mxxsVAuxLoG, mxxsVBaseSub, 6)
	a.DSLoadU16(mxxsVAuxHiG, mxxsVBaseSub, 8)
	a.DSLoadU16(mxxsVDU, mxxsVBase, mxxsLDSHalf)
	a.DSLoadU8(mxxsVGIdxU, mxxsVBaseSubL, mxxsLDSHalf+2)
	a.DSLoadU16(mxxsVAuxLoU, mxxsVBaseSub, mxxsLDSHalf+6)
	a.DSLoadU16(mxxsVAuxHiU, mxxsVBaseSub, mxxsLDSHalf+8)

	a.VAddNcU32Lit(mxxsVBase, 66, mxxsVBase)
	a.VAddNcU32Lit(mxxsVBaseSub, 66, mxxsVBaseSub)
	a.VAddNcU32Lit(mxxsVBaseSubL, 66, mxxsVBaseSubL)
	a.SWaitDSCnt(0)

	a.VCvtF32F16E64(mxxsVDG, rdna4.VReg(mxxsVDG), false)
	a.VCvtF32F16E64(mxxsVDU, rdna4.VReg(mxxsVDU), false)

	a.VLshlOrB32(mxxsVT2, rdna4.VReg(mxxsVAuxHiG), rdna4.SImm(16), rdna4.VReg(mxxsVAuxLoG))
	a.VLshrrevB32(mxxsVT3, rdna4.SImm(12), mxxsVAuxHiG)
	a.VCvtF32U32(mxxsVT3, rdna4.VReg(mxxsVT3))
	a.VAddF32(mxxsVT3, rdna4.SFltPos05, mxxsVT3)
	a.VMulF32(mxxsVT3, mxxsSQuarter, mxxsVT3)
	a.VMulF32(mxxsVCurDbG, rdna4.VReg(mxxsVDG), mxxsVT3)
	a.VLshrrevB32(mxxsVCurSgnG, rdna4.VReg(mxxsVL7), mxxsVT2)
	a.VAndB32Lit(mxxsVCurSgnG, 127, mxxsVCurSgnG)
	a.VLshlrevB32(mxxsVCurSgnG, rdna4.SImm(4), mxxsVCurSgnG)

	a.VLshlOrB32(mxxsVT2, rdna4.VReg(mxxsVAuxHiU), rdna4.SImm(16), rdna4.VReg(mxxsVAuxLoU))
	a.VLshrrevB32(mxxsVT3, rdna4.SImm(12), mxxsVAuxHiU)
	a.VCvtF32U32(mxxsVT3, rdna4.VReg(mxxsVT3))
	a.VAddF32(mxxsVT3, rdna4.SFltPos05, mxxsVT3)
	a.VMulF32(mxxsVT3, mxxsSQuarter, mxxsVT3)
	a.VMulF32(mxxsVCurDbU, rdna4.VReg(mxxsVDU), mxxsVT3)
	a.VLshrrevB32(mxxsVCurSgnU, rdna4.VReg(mxxsVL7), mxxsVT2)
	a.VAndB32Lit(mxxsVCurSgnU, 127, mxxsVCurSgnU)
	a.VLshlrevB32(mxxsVCurSgnU, rdna4.SImm(4), mxxsVCurSgnU)

	a.VLshlrevB32(mxxsVT0, rdna4.SImm(4), mxxsVGIdxG)
	a.VLshlrevB32(mxxsVT1, rdna4.SImm(4), mxxsVGIdxU)
}

func (b *moeIQ2XXSRawBuilder) emitDotTokXXS(t, vXSrc uint32) {
	a := b.a
	a.VMovB32(mxxsVT4, rdna4.SImm(0))
	a.VMovB32(mxxsVT5, rdna4.SImm(0))
	for wi := range uint32(4) {
		a.VFmaMixF32Lo16(mxxsVT4, rdna4.VReg(mxxsVCurLutG+wi), rdna4.VReg(vXSrc+wi*2+0), rdna4.VReg(mxxsVT4))
		a.VFmaMixF32Lo16(mxxsVT5, rdna4.VReg(mxxsVCurLutU+wi), rdna4.VReg(vXSrc+wi*2+0), rdna4.VReg(mxxsVT5))
		a.VFmaMixF32Hi16(mxxsVT4, rdna4.VReg(mxxsVCurLutG+wi), rdna4.VReg(vXSrc+wi*2+1), rdna4.VReg(mxxsVT4))
		a.VFmaMixF32Hi16(mxxsVT5, rdna4.VReg(mxxsVCurLutU+wi), rdna4.VReg(vXSrc+wi*2+1), rdna4.VReg(mxxsVT5))
	}
	a.VFmacF32(mxxsVG+t, rdna4.VReg(mxxsVCurDbG), mxxsVT4)
	a.VFmacF32(mxxsVU+t, rdna4.VReg(mxxsVCurDbU), mxxsVT5)
}

func (b *moeIQ2XXSRawBuilder) emitBlkLoop() {
	a := b.a
	a.SMovB32(mxxsSB, rdna4.SImm(0))
	a.Label("blk_loop")
	a.SClause(1)
	a.GlobalLoadB128(mxxsVX+0, mxxsVXOff, mxxsSXTok0, 0)
	a.GlobalLoadB128(mxxsVX+4, mxxsVXOff, mxxsSXTok0, 16)
	if b.uniqueMode {
		a.SCmpLtU32(mxxsSCount, rdna4.SImm(2))
		a.SCBranchSCC1("xxs_skip_x1_pre")
		a.SClause(1)
		a.GlobalLoadB128(mxxsVX1+0, mxxsVXOff, mxxsSXTok0+2, 0)
		a.GlobalLoadB128(mxxsVX1+4, mxxsVXOff, mxxsSXTok0+2, 16)
		a.Label("xxs_skip_x1_pre")
	}

	b.emitDecodeMetaXXS()
	a.SClause(3)
	a.DSLoadB128(mxxsVCurLutG, mxxsVT0, mxxsLDSGrid)
	a.DSLoadB128(mxxsVCurLutU, mxxsVT1, mxxsLDSGrid)
	a.DSLoadB128(mxxsVSmG, mxxsVCurSgnG, mxxsLDSSign)
	a.DSLoadB128(mxxsVSmU, mxxsVCurSgnU, mxxsLDSSign)
	a.SWaitDSCnt(0)

	for wi := range uint32(4) {
		a.VXorB32(mxxsVCurLutG+wi, rdna4.VReg(mxxsVCurLutG+wi), mxxsVSmG+wi)
		a.VXorB32(mxxsVCurLutU+wi, rdna4.VReg(mxxsVCurLutU+wi), mxxsVSmU+wi)
	}
	a.SWaitLoadCnt(0)
	b.emitDotTokXXS(0, mxxsVX)
	if b.uniqueMode {
		a.SCmpLtU32(mxxsSCount, rdna4.SImm(2))
		a.SCBranchSCC1("toks_done")
		a.SCmpLtU32(mxxsSCount, rdna4.SImm(3))
		a.SCBranchSCC1("xxs_tok1_only")
		a.SClause(1)
		a.GlobalLoadB128(mxxsVX+0, mxxsVXOff, mxxsSXTok0+4, 0)
		a.GlobalLoadB128(mxxsVX+4, mxxsVXOff, mxxsSXTok0+4, 16)
		b.emitDotTokXXS(1, mxxsVX1)
		a.SWaitLoadCnt(0)
		a.SCmpLtU32(mxxsSCount, rdna4.SImm(4))
		a.SCBranchSCC1("xxs_tok2_only")
		a.SClause(1)
		a.GlobalLoadB128(mxxsVX1+0, mxxsVXOff, mxxsSXTok0+6, 0)
		a.GlobalLoadB128(mxxsVX1+4, mxxsVXOff, mxxsSXTok0+6, 16)
		b.emitDotTokXXS(2, mxxsVX)
		a.SWaitLoadCnt(0)
		b.emitDotTokXXS(3, mxxsVX1)
		a.SBranch("toks_done")

		a.Label("xxs_tok1_only")
		b.emitDotTokXXS(1, mxxsVX1)
		a.SBranch("toks_done")

		a.Label("xxs_tok2_only")
		b.emitDotTokXXS(2, mxxsVX)
		a.Label("toks_done")
	}

	a.SAddCoU32(mxxsSB, mxxsSB, rdna4.SImm(1))
	a.SCmpLtU32(mxxsSB, mxxsSNb)
	a.SCBranchSCC0("blk_done")
	a.VAddNcU32Lit(mxxsVXOff, 1024, mxxsVXOff)
	a.SBranch("blk_loop")
}

func (b *moeIQ2XXSRawBuilder) emitEpilogue() {
	a := b.a
	a.Label("blk_done")
	const bitsNegLog2E uint32 = 0xBFB8AA3B
	for t := uint32(0); t < uint32(b.maxK); t++ {
		if b.uniqueMode && t > 0 {
			a.SCmpLeU32(mxxsSCount, rdna4.SImm(t))
			a.SCBranchSCC1("epilog_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, mxxsVG+t, mxxsVT0)
		rdna4.EmitWave32ReduceSumF32(a, mxxsVU+t, mxxsVT0)

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32Lit(mxxsVT0, bitsNegLog2E, mxxsVG+t)
		a.VExpF32(mxxsVT0, rdna4.VReg(mxxsVT0))
		a.VAddF32(mxxsVT0, rdna4.SFltPos1, mxxsVT0)
		a.VRcpF32(mxxsVT1, rdna4.VReg(mxxsVT0))
		a.VFmaF32Mod(mxxsVT2, rdna4.VReg(mxxsVT0), rdna4.VReg(mxxsVT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(mxxsVT1, rdna4.VReg(mxxsVT2), rdna4.VReg(mxxsVT1), rdna4.VReg(mxxsVT1))
		a.VMulF32(mxxsVT1, rdna4.VReg(mxxsVG+t), mxxsVT1)
		a.VMulF32(mxxsVT1, rdna4.VReg(mxxsVT1), mxxsVU+t)

		a.SMulI32(mxxsSTmp0, mxxsSHid0+t, mxxsSRows)
		a.SAddCoU32(mxxsSTmp0, mxxsSTmp0, mxxsSRow)
		a.SLshlB32(mxxsSTmp0, mxxsSTmp0, rdna4.SImm(2))
		a.VMovB32(mxxsVT0, mxxsSTmp0)
		a.GlobalStoreB32(mxxsVT0, mxxsVT1, mxxsSOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	if b.uniqueMode {
		a.Label("epilog_done")
	}
}
