package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

func moeV2KernargFields() []rdna4.KernargField {
	return []rdna4.KernargField{
		{Offset: 0x00, Size: 8, Kind: 1}, // PlanAddr
		{Offset: 0x08, Size: 8, Kind: 1}, // RangesAddr
		{Offset: 0x10, Size: 8, Kind: 1}, // XAddr
		{Offset: 0x18, Size: 8, Kind: 1}, // OutAddr
		{Offset: 0x20, Size: 8, Kind: 1}, // LutAddr
		{Offset: 0x28, Size: 8, Kind: 1}, // Lut2Addr
		{Offset: 0x30, Size: 4, Kind: 2}, // TotalHits
		{Offset: 0x34, Size: 4, Kind: 2}, // Rows
		{Offset: 0x38, Size: 4, Kind: 2}, // Cols
		{Offset: 0x3C, Size: 4, Kind: 2}, // Pad
	}
}

const (
	mi2sLDSHalf   uint16 = 3280
	mi2sLDSSign16 uint16 = 6560
	mi2sLDSGrid   uint16 = 6688

	mi2sSPlanLo     = 4
	mi2sSPlanHi     = 5
	mi2sSRngLo      = 6
	mi2sSXLo        = 8
	mi2sSXHi        = 9
	mi2sSOutLo      = 10
	mi2sSLutLo      = 12
	mi2sSTotHits    = 16
	mi2sSRows       = 17
	mi2sSCols       = 18
	mi2sSPlanPtrLo  = 20
	mi2sSPlanPtrHi  = 21
	mi2sSTmp0       = 22
	mi2sSTmp1       = 23
	mi2sSGAddrLo    = 24
	mi2sSGAddrHi    = 25
	mi2sSUAddrLo    = 26
	mi2sSUAddrHi    = 27
	mi2sSCount      = 28
	mi2sSSubID      = 29
	mi2sSRow        = 30
	mi2sSNb         = 31
	mi2sSTok0       = 32
	mi2sSHid0       = 36
	mi2sSXTok0      = 40
	mi2sSRowBytes   = 48
	mi2sSTotalV4    = 49
	mi2sSB          = 50
	mi2sSHiHalfMask = 52
	mi2sSQuarter    = 53
	mi2sSSaveExec   = 54
	mi2sSSaveExec2  = 55
	mi2sSRowGrp     = 56
	mi2sSWgRowCur   = 57
	mi2sSSubBase    = 58
	mi2sSGrpBytes   = 59

	mi2sVG        = 0
	mi2sVU        = 4
	mi2sVCurLutG  = 8
	mi2sVCurLutU  = 12
	mi2sVX0       = 16
	mi2sVX1       = 24
	mi2sVSmG      = 32
	mi2sVSmU      = 36
	mi2sVCurDbG   = 40
	mi2sVCurDbU   = 41
	mi2sVCurSgnG  = 42
	mi2sVCurSgnU  = 43
	mi2sVLane     = 44
	mi2sVIb32     = 45
	mi2sVSaveOff0 = 46
	mi2sVSaveOff1 = 47
	mi2sVBase     = 48
	mi2sVBaseLane = 49
	mi2sVBaseIb   = 50
	mi2sVQhShift  = 51
	mi2sVXOff     = 52
	mi2sVDG       = 53
	mi2sVDU       = 54
	mi2sVQsG      = 55
	mi2sVQsU      = 56
	mi2sVQhG      = 57
	mi2sVQhU      = 58
	mi2sVScG      = 59
	mi2sVLid      = 60
	mi2sVScU      = 61
	mi2sVT0       = 62
	mi2sVT1       = 63
	mi2sVT2       = 64
	mi2sVT3       = 65
	mi2sVT4       = 66
	mi2sVT5       = 67
	mi2sVT6       = 68
)

type moeIQ2SRawBuilder struct {
	a          *rdna4.Asm
	uniqueMode bool
	rowGroups  uint32
	maxK       int
}

// BuildMoEGateUpV2IQ2SRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// fused Gate + Up + SwiGLU MoE kernel for IQ2_S weights (both Unique and Multi modes).
func BuildMoEGateUpV2IQ2SRawSpec(uniqueMode bool) rdna4.KernelSpec {
	return buildMoEGateUpV2IQ2SRawCore(uniqueMode, 1)
}

func buildMoEGateUpV2IQ2SRawCore(uniqueMode bool, rowGroups uint32) rdna4.KernelSpec {
	maxK := 1
	modeName := "Multi"
	if uniqueMode {
		maxK = 4
		modeName = "Uniq"
	}
	name := fmt.Sprintf("MoE_%sGateUpV2_%d", modeName, gguf.TypeIQ2_S)
	if rowGroups > 1 {
		name = fmt.Sprintf("MoE_%sGateUpV2_%d_%dR", modeName, gguf.TypeIQ2_S, rowGroups*4)
	}
	b := &moeIQ2SRawBuilder{
		a:          rdna4.NewAsm(),
		uniqueMode: uniqueMode,
		rowGroups:  rowGroups,
		maxK:       maxK,
	}
	b.emitPrologue()
	b.emitPrologueLoads()
	b.emitInvariants()
	b.emitRowGroupLoop()

	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEGateUpV2IQ2SRawSpec(%s): %v", name, err))
	}
	vgprCnt := uint32(72)
	if uniqueMode {
		vgprCnt = 88
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     vgprCnt,
		SGPRCount:     64,
		LDSBytes:      23072,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero:   false,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

func (b *moeIQ2SRawBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mi2sVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mi2sSPlanLo, 0, 0x00)
	a.SLoadB128(mi2sSXLo, 0, 0x10)
	a.SLoadB128(mi2sSLutLo, 0, 0x20)
	a.SLoadB128(mi2sSTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mi2sSTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	cntOff := uint32(0)
	if b.uniqueMode {
		cntOff = 4
	}
	a.SLoadB32(mi2sSTotHits, mi2sSRngLo, cntOff)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mi2sSTotHits)
	a.SCBranchSCC1("early_exit")

	if b.uniqueMode {
		a.SLshlB32(mi2sSTmp0, 3, rdna4.SImm(6))
		a.SAddCoU32(mi2sSPlanPtrLo, mi2sSPlanLo, mi2sSTmp0)
		a.SAddCoCiU32(mi2sSPlanPtrHi, mi2sSPlanHi, rdna4.SImm(0))
		a.SLoadB128(mi2sSGAddrLo, mi2sSPlanPtrLo, 0x00)
		a.SLoadB32(mi2sSCount, mi2sSPlanPtrLo, 0x18)
		a.SLoadB128(mi2sSTok0, mi2sSPlanPtrLo, 0x20)
		a.SLoadB128(mi2sSHid0, mi2sSPlanPtrLo, 0x30)
		a.SWaitKMCnt(0)
	} else {
		a.SLshlB32(mi2sSTmp0, 3, rdna4.SImm(5))
		a.SAddCoU32(mi2sSPlanPtrLo, mi2sSPlanLo, mi2sSTmp0)
		a.SAddCoCiU32(mi2sSPlanPtrHi, mi2sSPlanHi, rdna4.SImm(0))
		a.SLoadB128(mi2sSGAddrLo, mi2sSPlanPtrLo, 0x00)
		a.SLoadB32(mi2sSTok0, mi2sSPlanPtrLo, 0x1C)
		a.SMovB32(mi2sSCount, rdna4.SImm(1))
		a.SMovB32(mi2sSHid0, 3)
		a.SWaitKMCnt(0)
	}

	a.SLshrB32(mi2sSNb, mi2sSCols, rdna4.SImm(8))
	a.SCmpEqU32(mi2sSNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(mi2sSRowBytes, mi2sSNb, 82)
	a.SMovB32Lit(mi2sSQuarter, 0x3E800000)

	a.SLshlB32(mi2sSTmp1, mi2sSCols, rdna4.SImm(2))
	for k := uint32(0); k < uint32(b.maxK); k++ {
		a.SMulI32(mi2sSTmp0, mi2sSTok0+k, mi2sSTmp1)
		a.SMulHiU32(mi2sSSaveExec, mi2sSTok0+k, mi2sSTmp1)
		a.SAddCoU32(mi2sSXTok0+k*2, mi2sSXLo, mi2sSTmp0)
		a.SAddCoCiU32(mi2sSXTok0+k*2+1, mi2sSXHi, mi2sSSaveExec)
	}
}

func (b *moeIQ2SRawBuilder) emitPrologueLoads() {
	a := b.a
	wgShift := uint32(2)
	if b.rowGroups == 4 {
		wgShift = 4
	}
	a.SLshlB32(mi2sSWgRowCur, 2, rdna4.SImm(wgShift))
	a.SCmpGeU32(mi2sSWgRowCur, mi2sSRows)
	a.SCBranchSCC1("early_exit")
	if b.rowGroups > 1 {
		a.SLshlB32(mi2sSGrpBytes, mi2sSRowBytes, rdna4.SImm(2))
	}
	a.SSubCoU32(mi2sSTmp1, mi2sSRows, mi2sSWgRowCur)
	a.SMinU32(mi2sSTmp1, mi2sSTmp1, rdna4.SImm(4))
	a.SMulI32(mi2sSTotalV4, mi2sSTmp1, mi2sSRowBytes)
	a.SLshrB32(mi2sSTotalV4, mi2sSTotalV4, rdna4.SImm(4))

	a.SMulI32(mi2sSTmp1, mi2sSWgRowCur, mi2sSRowBytes)
	a.SMulHiU32(mi2sSSaveExec, mi2sSWgRowCur, mi2sSRowBytes)
	a.SAddCoU32(mi2sSGAddrLo, mi2sSGAddrLo, mi2sSTmp1)
	a.SAddCoCiU32(mi2sSGAddrHi, mi2sSGAddrHi, mi2sSSaveExec)
	a.SAddCoU32(mi2sSUAddrLo, mi2sSUAddrLo, mi2sSTmp1)
	a.SAddCoCiU32(mi2sSUAddrHi, mi2sSUAddrHi, mi2sSSaveExec)

	const (
		vPrOff0   = mi2sVScU
		vPrOff1   = mi2sVT0
		vPrLutOff = mi2sVT1
	)
	a.VCmpGtU32(mi2sSTotalV4, mi2sVLid)
	a.SMovB32(mi2sSSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(vPrOff0, rdna4.SImm(0), rdna4.VReg(mi2sVLid), mi2sSSaveExec)
	a.VLshlrevB32(vPrOff0, rdna4.SImm(4), vPrOff0)

	a.VAddNcU32Lit(mi2sVT2, 128, mi2sVLid)
	a.VCmpGtU32(mi2sSTotalV4, mi2sVT2)
	a.SMovB32(mi2sSSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(vPrOff1, rdna4.SImm(0), rdna4.VReg(mi2sVT2), mi2sSSaveExec2)
	a.VLshlrevB32(vPrOff1, rdna4.SImm(4), vPrOff1)

	a.VLshlrevB32(vPrLutOff, rdna4.SImm(4), mi2sVLid)

	a.SClause(1)
	a.GlobalLoadB128Ex(8, vPrOff0, mi2sSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(12, vPrOff0, mi2sSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mi2sSTmp1, mi2sSSaveExec2)
	a.SCBranchExecZ("skip_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(16, vPrOff1, mi2sSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(20, vPrOff1, mi2sSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("skip_ld1")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)

	a.SClause(7)
	for g := range uint32(8) {
		a.GlobalLoadB128(24+g*4, vPrLutOff, mi2sSLutLo, int32(g*2048))
	}

	b.emitPrologueSignAndCommit(vPrOff0, vPrOff1, vPrLutOff)
}

func (b *moeIQ2SRawBuilder) emitPrologueSignAndCommit(vPrOff0, vPrOff1, vPrLutOff uint32) {
	a := b.a
	a.VCmpGtU32(rdna4.SImm(16), mi2sVLid)
	a.SAndSaveExecB32(mi2sSTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_sign16")
	a.VAndB32(mi2sVT2, rdna4.SImm(1), mi2sVLid)
	a.VLshlrevB32(mi2sVT2, rdna4.SImm(15), mi2sVT2)
	a.VAndB32(mi2sVT3, rdna4.SImm(2), mi2sVLid)
	a.VLshlOrB32(mi2sVT2, rdna4.VReg(mi2sVT3), rdna4.SImm(30), rdna4.VReg(mi2sVT2))
	a.VAndB32(mi2sVT3, rdna4.SImm(4), mi2sVLid)
	a.VLshlrevB32(mi2sVT3, rdna4.SImm(13), mi2sVT3)
	a.VAndB32(mi2sVT4, rdna4.SImm(8), mi2sVLid)
	a.VLshlOrB32(mi2sVT3, rdna4.VReg(mi2sVT4), rdna4.SImm(28), rdna4.VReg(mi2sVT3))
	a.VLshlrevB32(mi2sVT4, rdna4.SImm(3), mi2sVLid)
	a.DSStoreB64(mi2sVT4, mi2sVT2, mi2sLDSSign16)
	a.Label("skip_sign16")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)

	a.VLshrrevB32(mi2sVT2, rdna4.SImm(5), mi2sVLid)
	a.VReadLaneB32(mi2sSSubID, mi2sVT2, rdna4.SImm(0))
	a.SAddCoU32(mi2sSRow, mi2sSWgRowCur, mi2sSSubID)
	if b.rowGroups == 1 {
		for k := uint32(0); k < uint32(b.maxK); k++ {
			a.VMovB32(mi2sVG+k, rdna4.SImm(0))
			a.VMovB32(mi2sVU+k, rdna4.SImm(0))
		}
	}

	a.SWaitLoadCnt(0)
	a.SClause(7)
	for g := range uint32(8) {
		a.DSStoreB128(vPrLutOff, 24+g*4, mi2sLDSGrid+uint16(g*2048))
	}
	a.SAndSaveExecB32(mi2sSTmp1, mi2sSSaveExec)
	a.SCBranchExecZ("skip_st0")
	a.SClause(1)
	a.DSStoreB128(vPrOff0, 8, 0)
	a.DSStoreB128(vPrOff0, 12, mi2sLDSHalf)
	a.Label("skip_st0")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)

	a.SAndSaveExecB32(mi2sSTmp1, mi2sSSaveExec2)
	a.SCBranchExecZ("skip_st1")
	a.SClause(1)
	a.DSStoreB128(vPrOff1, 16, 0)
	a.DSStoreB128(vPrOff1, 20, mi2sLDSHalf)
	a.Label("skip_st1")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)
}

func (b *moeIQ2SRawBuilder) emitInvariants() {
	a := b.a
	a.VAndB32(mi2sVLane, rdna4.SImm(31), mi2sVLid)
	a.VLshrrevB32(mi2sVIb32, rdna4.SImm(2), mi2sVLane)
	a.VAndB32(mi2sVT5, rdna4.SImm(3), mi2sVLane)
	a.VLshlrevB32(mi2sVT6, rdna4.SImm(1), mi2sVT5)
	a.VSubNcU32(mi2sVQhShift, rdna4.SImm(8), mi2sVT6)
	a.VAndB32(mi2sVT6, rdna4.SImm(2), mi2sVT5)
	a.VCmpNeU32(rdna4.SImm(0), mi2sVT6)
	a.SMovB32(mi2sSHiHalfMask, rdna4.RegVccLo)
	a.SMulI32(mi2sSSubBase, mi2sSSubID, mi2sSRowBytes)
	if b.rowGroups == 1 {
		a.VLshlrevB32(mi2sVXOff, rdna4.SImm(5), mi2sVLane)
		a.VMovB32(mi2sVBase, mi2sSSubBase)
		a.VAddNcU32(mi2sVBaseLane, rdna4.VReg(mi2sVBase), mi2sVLane)
		a.VAddNcU32(mi2sVBaseIb, rdna4.VReg(mi2sVBase), mi2sVIb32)
	}

	a.SWaitDSCnt(0)
	a.SBarrier()

	if b.rowGroups == 1 {
		a.SCmpGeU32(mi2sSRow, mi2sSRows)
		a.SCBranchSCC1("early_exit")
	}
}

func (b *moeIQ2SRawBuilder) emitDecodeMeta() {
	a := b.a
	a.SClause(9)
	a.DSLoadU16(mi2sVDG, mi2sVBase, 0)
	a.DSLoadU8(mi2sVQsG, mi2sVBaseLane, 2)
	a.DSLoadU8(mi2sVCurSgnG, mi2sVBaseLane, 34)
	a.DSLoadU8(mi2sVQhG, mi2sVBaseIb, 66)
	a.DSLoadU8(mi2sVScG, mi2sVBaseIb, 74)
	a.DSLoadU16(mi2sVDU, mi2sVBase, mi2sLDSHalf)
	a.DSLoadU8(mi2sVQsU, mi2sVBaseLane, mi2sLDSHalf+2)
	a.DSLoadU8(mi2sVCurSgnU, mi2sVBaseLane, mi2sLDSHalf+34)
	a.DSLoadU8(mi2sVQhU, mi2sVBaseIb, mi2sLDSHalf+66)
	a.DSLoadU8(mi2sVScU, mi2sVBaseIb, mi2sLDSHalf+74)

	a.VAddNcU32Lit(mi2sVBase, 82, mi2sVBase)
	a.VAddNcU32Lit(mi2sVBaseLane, 82, mi2sVBaseLane)
	a.VAddNcU32Lit(mi2sVBaseIb, 82, mi2sVBaseIb)
	a.SWaitDSCnt(0)

	a.VCvtF32F16E64(mi2sVDG, rdna4.VReg(mi2sVDG), false)
	a.VCvtF32F16E64(mi2sVDU, rdna4.VReg(mi2sVDU), false)

	a.VLshrrevB32(mi2sVT2, rdna4.SImm(4), mi2sVScG)
	a.VAndB32(mi2sVT3, rdna4.SImm(15), mi2sVScG)
	a.VCndMaskB32E64(mi2sVT2, rdna4.VReg(mi2sVT3), rdna4.VReg(mi2sVT2), mi2sSHiHalfMask)
	a.VCvtF32U32(mi2sVT2, rdna4.VReg(mi2sVT2))
	a.VAddF32(mi2sVT2, rdna4.SFltPos05, mi2sVT2)
	a.VMulF32(mi2sVT2, mi2sSQuarter, mi2sVT2)
	a.VMulF32(mi2sVCurDbG, rdna4.VReg(mi2sVDG), mi2sVT2)

	a.VLshrrevB32(mi2sVT2, rdna4.SImm(4), mi2sVScU)
	a.VAndB32(mi2sVT3, rdna4.SImm(15), mi2sVScU)
	a.VCndMaskB32E64(mi2sVT2, rdna4.VReg(mi2sVT3), rdna4.VReg(mi2sVT2), mi2sSHiHalfMask)
	a.VCvtF32U32(mi2sVT2, rdna4.VReg(mi2sVT2))
	a.VAddF32(mi2sVT2, rdna4.SFltPos05, mi2sVT2)
	a.VMulF32(mi2sVT2, mi2sSQuarter, mi2sVT2)
	a.VMulF32(mi2sVCurDbU, rdna4.VReg(mi2sVDU), mi2sVT2)

	a.VLshlrevB32(mi2sVT0, rdna4.VReg(mi2sVQhShift), mi2sVQhG)
	a.VAndB32Lit(mi2sVT0, 0x300, mi2sVT0)
	a.VOrB32(mi2sVT0, rdna4.VReg(mi2sVT0), mi2sVQsG)
	a.VLshlrevB32(mi2sVT0, rdna4.SImm(4), mi2sVT0)

	a.VLshlrevB32(mi2sVT1, rdna4.VReg(mi2sVQhShift), mi2sVQhU)
	a.VAndB32Lit(mi2sVT1, 0x300, mi2sVT1)
	a.VOrB32(mi2sVT1, rdna4.VReg(mi2sVT1), mi2sVQsU)
	a.VLshlrevB32(mi2sVT1, rdna4.SImm(4), mi2sVT1)
}

func (b *moeIQ2SRawBuilder) emitDotTok(t, vXSrc uint32) {
	a := b.a
	if b.uniqueMode {
		a.VMovB32(mi2sVT4, rdna4.SImm(0))
		a.VMovB32(mi2sVT5, rdna4.SImm(0))
		for wi := range uint32(4) {
			a.VFmaMixF32Lo16(mi2sVT4, rdna4.VReg(mi2sVCurLutG+wi), rdna4.VReg(vXSrc+wi*2+0), rdna4.VReg(mi2sVT4))
			a.VFmaMixF32Lo16(mi2sVT5, rdna4.VReg(mi2sVCurLutU+wi), rdna4.VReg(vXSrc+wi*2+0), rdna4.VReg(mi2sVT5))
			a.VFmaMixF32Hi16(mi2sVT4, rdna4.VReg(mi2sVCurLutG+wi), rdna4.VReg(vXSrc+wi*2+1), rdna4.VReg(mi2sVT4))
			a.VFmaMixF32Hi16(mi2sVT5, rdna4.VReg(mi2sVCurLutU+wi), rdna4.VReg(vXSrc+wi*2+1), rdna4.VReg(mi2sVT5))
		}
		a.VFmacF32(mi2sVG+t, rdna4.VReg(mi2sVCurDbG), mi2sVT4)
		a.VFmacF32(mi2sVU+t, rdna4.VReg(mi2sVCurDbU), mi2sVT5)
		return
	}
	for wi := range uint32(4) {
		a.VCvtPkRtzF16F32(mi2sVT0+wi, rdna4.VReg(vXSrc+wi*2+0), vXSrc+wi*2+1)
	}
	a.VMovB32(mi2sVT4, rdna4.SImm(0))
	a.VMovB32(mi2sVT5, rdna4.SImm(0))
	for wi := range uint32(4) {
		a.VDot2F32F16(mi2sVT4, rdna4.VReg(mi2sVCurLutG+wi), rdna4.VReg(mi2sVT0+wi), rdna4.VReg(mi2sVT4))
		a.VDot2F32F16(mi2sVT5, rdna4.VReg(mi2sVCurLutU+wi), rdna4.VReg(mi2sVT0+wi), rdna4.VReg(mi2sVT5))
	}
	a.VFmacF32(mi2sVG+t, rdna4.VReg(mi2sVCurDbG), mi2sVT4)
	a.VFmacF32(mi2sVU+t, rdna4.VReg(mi2sVCurDbU), mi2sVT5)
}

func (b *moeIQ2SRawBuilder) emitRowGroupLoop() {
	a := b.a
	if b.rowGroups > 1 {
		a.SMovB32(mi2sSRowGrp, rdna4.SImm(0))
		a.Label("rowGrp_loop")
		for k := uint32(0); k < uint32(b.maxK); k++ {
			a.VMovB32(mi2sVG+k, rdna4.SImm(0))
			a.VMovB32(mi2sVU+k, rdna4.SImm(0))
		}
		a.VLshlrevB32(mi2sVXOff, rdna4.SImm(5), mi2sVLane)
		a.VMovB32(mi2sVBase, mi2sSSubBase)
		a.VAddNcU32(mi2sVBaseLane, rdna4.VReg(mi2sVBase), mi2sVLane)
		a.VAddNcU32(mi2sVBaseIb, rdna4.VReg(mi2sVBase), mi2sVIb32)
	}
	a.SMovB32(mi2sSB, rdna4.SImm(0))
	b.emitBlkLoop()

	a.Label("blk_done")
	if b.rowGroups > 1 {
		b.emitNextGroupPrefetch()
		a.SCmpGeU32(mi2sSRow, mi2sSRows)
		a.SCBranchSCC1("epilog_done")
	}
	b.emitEpilogueStores()
	if b.rowGroups > 1 {
		b.emitNextGroupCommit()
	}
}

func (b *moeIQ2SRawBuilder) emitBlkLoop() {
	a := b.a
	a.Label("blk_loop")
	a.SClause(1)
	a.GlobalLoadB128(mi2sVX0+0, mi2sVXOff, mi2sSXTok0, 0)
	a.GlobalLoadB128(mi2sVX0+4, mi2sVXOff, mi2sSXTok0, 16)
	if b.uniqueMode {
		a.SCmpLtU32(mi2sSCount, rdna4.SImm(2))
		a.SCBranchSCC1("skip_x1_pre")
		a.SClause(1)
		a.GlobalLoadB128(mi2sVX1+0, mi2sVXOff, mi2sSXTok0+2, 0)
		a.GlobalLoadB128(mi2sVX1+4, mi2sVXOff, mi2sSXTok0+2, 16)
		a.Label("skip_x1_pre")
	}

	b.emitDecodeMeta()
	a.VAndB32(mi2sVT2, rdna4.SImm(15), mi2sVCurSgnG)
	a.VLshlrevB32(mi2sVT2, rdna4.SImm(3), mi2sVT2)
	a.VLshrrevB32(mi2sVT3, rdna4.SImm(4), mi2sVCurSgnG)
	a.VLshlrevB32(mi2sVT3, rdna4.SImm(3), mi2sVT3)
	a.VAndB32(mi2sVT4, rdna4.SImm(15), mi2sVCurSgnU)
	a.VLshlrevB32(mi2sVT4, rdna4.SImm(3), mi2sVT4)
	a.VLshrrevB32(mi2sVT5, rdna4.SImm(4), mi2sVCurSgnU)
	a.VLshlrevB32(mi2sVT5, rdna4.SImm(3), mi2sVT5)
	a.SClause(5)
	a.DSLoadB64(mi2sVSmG+0, mi2sVT2, mi2sLDSSign16)
	a.DSLoadB64(mi2sVSmG+2, mi2sVT3, mi2sLDSSign16)
	a.DSLoadB64(mi2sVSmU+0, mi2sVT4, mi2sLDSSign16)
	a.DSLoadB64(mi2sVSmU+2, mi2sVT5, mi2sLDSSign16)
	a.DSLoadB128(mi2sVCurLutG, mi2sVT0, mi2sLDSGrid)
	a.DSLoadB128(mi2sVCurLutU, mi2sVT1, mi2sLDSGrid)
	a.SWaitDSCnt(0)

	for wi := range uint32(4) {
		a.VXorB32(mi2sVCurLutG+wi, rdna4.VReg(mi2sVCurLutG+wi), mi2sVSmG+wi)
		a.VXorB32(mi2sVCurLutU+wi, rdna4.VReg(mi2sVCurLutU+wi), mi2sVSmU+wi)
	}

	a.SWaitLoadCnt(0)
	b.emitDotTok(0, mi2sVX0)

	if b.uniqueMode {
		a.SCmpLtU32(mi2sSCount, rdna4.SImm(2))
		a.SCBranchSCC1("toks_done")
		a.SCmpLtU32(mi2sSCount, rdna4.SImm(3))
		a.SCBranchSCC1("do_tok1_only")
		a.SClause(1)
		a.GlobalLoadB128(mi2sVX0+0, mi2sVXOff, mi2sSXTok0+4, 0)
		a.GlobalLoadB128(mi2sVX0+4, mi2sVXOff, mi2sSXTok0+4, 16)
		b.emitDotTok(1, mi2sVX1)
		a.SWaitLoadCnt(0)
		a.SCmpLtU32(mi2sSCount, rdna4.SImm(4))
		a.SCBranchSCC1("do_tok2_only")
		a.SClause(1)
		a.GlobalLoadB128(mi2sVX1+0, mi2sVXOff, mi2sSXTok0+6, 0)
		a.GlobalLoadB128(mi2sVX1+4, mi2sVXOff, mi2sSXTok0+6, 16)
		b.emitDotTok(2, mi2sVX0)
		a.SWaitLoadCnt(0)
		b.emitDotTok(3, mi2sVX1)
		a.SBranch("toks_done")

		a.Label("do_tok1_only")
		b.emitDotTok(1, mi2sVX1)
		a.SBranch("toks_done")

		a.Label("do_tok2_only")
		b.emitDotTok(2, mi2sVX0)
		a.Label("toks_done")
	}

	a.SAddCoU32(mi2sSB, mi2sSB, rdna4.SImm(1))
	a.SCmpLtU32(mi2sSB, mi2sSNb)
	a.SCBranchSCC0("blk_done")
	a.VAddNcU32Lit(mi2sVXOff, 1024, mi2sVXOff)
	a.SBranch("blk_loop")
}

func (b *moeIQ2SRawBuilder) emitNextGroupPrefetch() {
	a := b.a
	a.SAddCoU32(mi2sSTmp0, mi2sSRowGrp, rdna4.SImm(1))
	a.SCmpLtU32(mi2sSTmp0, rdna4.SImm(b.rowGroups))
	a.SCBranchSCC0("skip_next_grp_pref")
	a.SAddCoU32(mi2sSWgRowCur, mi2sSWgRowCur, rdna4.SImm(4))
	a.SAddCoU32(mi2sSGAddrLo, mi2sSGAddrLo, mi2sSGrpBytes)
	a.SAddCoCiU32(mi2sSGAddrHi, mi2sSGAddrHi, rdna4.SImm(0))
	a.SAddCoU32(mi2sSUAddrLo, mi2sSUAddrLo, mi2sSGrpBytes)
	a.SAddCoCiU32(mi2sSUAddrHi, mi2sSUAddrHi, rdna4.SImm(0))
	a.SMovB32(mi2sSTotalV4, rdna4.SImm(0))
	a.SCmpLtU32(mi2sSWgRowCur, mi2sSRows)
	a.SCBranchSCC0("grp_v4_zero")
	a.SSubCoU32(mi2sSTmp1, mi2sSRows, mi2sSWgRowCur)
	a.SMinU32(mi2sSTmp1, mi2sSTmp1, rdna4.SImm(4))
	a.SMulI32(mi2sSTotalV4, mi2sSTmp1, mi2sSRowBytes)
	a.SLshrB32(mi2sSTotalV4, mi2sSTotalV4, rdna4.SImm(4))
	a.Label("grp_v4_zero")
	a.VCmpGtU32(mi2sSTotalV4, mi2sVLid)
	a.SMovB32(mi2sSSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(mi2sVSaveOff0, rdna4.SImm(0), rdna4.VReg(mi2sVLid), mi2sSSaveExec)
	a.VLshlrevB32(mi2sVSaveOff0, rdna4.SImm(4), mi2sVSaveOff0)

	a.VAddNcU32Lit(mi2sVT2, 128, mi2sVLid)
	a.VCmpGtU32(mi2sSTotalV4, mi2sVT2)
	a.SMovB32(mi2sSSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(mi2sVSaveOff1, rdna4.SImm(0), rdna4.VReg(mi2sVT2), mi2sSSaveExec2)
	a.VLshlrevB32(mi2sVSaveOff1, rdna4.SImm(4), mi2sVSaveOff1)

	a.SAndSaveExecB32(mi2sSTmp1, mi2sSSaveExec)
	a.SCBranchExecZ("skip_nxt_ld0")
	a.SClause(1)
	a.GlobalLoadB128Ex(8, mi2sVSaveOff0, mi2sSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(12, mi2sVSaveOff0, mi2sSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("skip_nxt_ld0")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)

	a.SAndSaveExecB32(mi2sSTmp1, mi2sSSaveExec2)
	a.SCBranchExecZ("skip_nxt_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(16, mi2sVSaveOff1, mi2sSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(20, mi2sVSaveOff1, mi2sSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("skip_nxt_ld1")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)
	a.Label("skip_next_grp_pref")
}

func (b *moeIQ2SRawBuilder) emitEpilogueStores() {
	a := b.a
	const bitsNegLog2E uint32 = 0xBFB8AA3B
	for t := uint32(0); t < uint32(b.maxK); t++ {
		if b.uniqueMode && t > 0 {
			a.SCmpLeU32(mi2sSCount, rdna4.SImm(t))
			a.SCBranchSCC1("epilog_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, mi2sVG+t, mi2sVT0)
		rdna4.EmitWave32ReduceSumF32(a, mi2sVU+t, mi2sVT0)

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32Lit(mi2sVT0, bitsNegLog2E, mi2sVG+t)
		a.VExpF32(mi2sVT0, rdna4.VReg(mi2sVT0))
		a.VAddF32(mi2sVT0, rdna4.SFltPos1, mi2sVT0)
		a.VRcpF32(mi2sVT1, rdna4.VReg(mi2sVT0))
		a.VFmaF32Mod(mi2sVT2, rdna4.VReg(mi2sVT0), rdna4.VReg(mi2sVT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(mi2sVT1, rdna4.VReg(mi2sVT2), rdna4.VReg(mi2sVT1), rdna4.VReg(mi2sVT1))
		a.VMulF32(mi2sVT1, rdna4.VReg(mi2sVG+t), mi2sVT1)
		a.VMulF32(mi2sVT1, rdna4.VReg(mi2sVT1), mi2sVU+t)

		a.SMulI32(mi2sSTmp0, mi2sSHid0+t, mi2sSRows)
		a.SAddCoU32(mi2sSTmp0, mi2sSTmp0, mi2sSRow)
		a.SLshlB32(mi2sSTmp0, mi2sSTmp0, rdna4.SImm(2))
		a.VMovB32(mi2sVT0, mi2sSTmp0)
		a.GlobalStoreB32(mi2sVT0, mi2sVT1, mi2sSOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	if b.uniqueMode {
		a.Label("epilog_done")
	}
}

func (b *moeIQ2SRawBuilder) emitNextGroupCommit() {
	a := b.a
	a.SAddCoU32(mi2sSRowGrp, mi2sSRowGrp, rdna4.SImm(1))
	a.SAddCoU32(mi2sSRow, mi2sSRow, rdna4.SImm(4))
	a.SCmpLtU32(mi2sSRowGrp, rdna4.SImm(b.rowGroups))
	a.SCBranchSCC0("all_grps_done")

	a.SBarrier()
	a.SWaitLoadCnt(0)
	a.SAndSaveExecB32(mi2sSTmp1, mi2sSSaveExec)
	a.SCBranchExecZ("skip_nxt_st0")
	a.SClause(1)
	a.DSStoreB128(mi2sVSaveOff0, 8, 0)
	a.DSStoreB128(mi2sVSaveOff0, 12, mi2sLDSHalf)
	a.Label("skip_nxt_st0")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)

	a.SAndSaveExecB32(mi2sSTmp1, mi2sSSaveExec2)
	a.SCBranchExecZ("skip_nxt_st1")
	a.SClause(1)
	a.DSStoreB128(mi2sVSaveOff1, 16, 0)
	a.DSStoreB128(mi2sVSaveOff1, 20, mi2sLDSHalf)
	a.Label("skip_nxt_st1")
	a.SMovB32(rdna4.RegExecLo, mi2sSTmp1)

	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SBranch("rowGrp_loop")
	a.Label("all_grps_done")
}
