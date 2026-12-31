package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mi2vLDSHalf   uint16 = 3280
	mi2vLDSSign16 uint16 = 6560
	mi2vLDSX      uint16 = 6688

	mi2vSPlanLo     = 4
	mi2vSPlanHi     = 5
	mi2vSRngLo      = 6
	mi2vSXLo        = 8
	mi2vSXHi        = 9
	mi2vSOutLo      = 10
	mi2vSLutLo      = 12
	mi2vSTotHits    = 16
	mi2vSRows       = 17
	mi2vSCols       = 18
	mi2vSPlanPtrLo  = 20
	mi2vSPlanPtrHi  = 21
	mi2vSTmp0       = 22
	mi2vSTmp1       = 23
	mi2vSGAddrLo    = 24
	mi2vSGAddrHi    = 25
	mi2vSUAddrLo    = 26
	mi2vSUAddrHi    = 27
	mi2vSCount      = 28
	mi2vSSubID      = 29
	mi2vSRow        = 30
	mi2vSNb         = 31
	mi2vSTok0       = 32
	mi2vSHid0       = 36
	mi2vSXTok0      = 40
	mi2vSRowBytes   = 48
	mi2vSTotalV4    = 49
	mi2vSB          = 50
	mi2vSXTokStride = 51
	mi2vSHiHalfMask = 52
	mi2vSQuarter    = 53
	mi2vSSaveExec   = 54
	mi2vSSaveExec2  = 55
	mi2vSRowGrp     = 56
	mi2vSWgRowCur   = 57
	mi2vSSubBase    = 58
	mi2vSGrpBytes   = 59
	mi2vSColsV4     = 60
	mi2vSLoopK      = 61

	mi2vVG        = 0
	mi2vVU        = 4
	mi2vVCurLutG  = 8
	mi2vVLid      = 12
	mi2vVCurLutU  = 13
	mi2vVXPK0     = 17
	mi2vVXPK1     = 21
	mi2vVPrBuf0   = 17
	mi2vVPrBuf1   = 21
	mi2vVSmG      = 25
	mi2vVSmU      = 29
	mi2vVCurDbG   = 33
	mi2vVCurDbU   = 34
	mi2vVCurSgnG  = 35
	mi2vVCurSgnU  = 36
	mi2vVLane     = 37
	mi2vVIb32     = 38
	mi2vVSaveOff0 = 39
	mi2vVSaveOff1 = 40
	mi2vVBase     = 41
	mi2vVBaseLane = 42
	mi2vVBaseIb   = 43
	mi2vVQhShift  = 44
	mi2vVXOff     = 45
	mi2vVXOffT    = 46
	mi2vVDG       = 47
	mi2vVDU       = 48
	mi2vVQsG      = 49
	mi2vVQsU      = 50
	mi2vVQhG      = 51
	mi2vVQhU      = 52
	mi2vVScG      = 53
	mi2vVScU      = 54
	mi2vVT0       = 55
	mi2vVT1       = 56
	mi2vVT2       = 57
	mi2vVT3       = 58
	mi2vVT4       = 59
	mi2vVT5       = 60
	mi2vVT6       = 61
	mi2vVTmpX     = 62
)

type moeIQ2SVDotBuilder struct {
	a         *rdna4.Asm
	rowGroups uint32
	wgShift   uint32
}

// BuildMoEUniqGateUpV2IQ2SVDotRawSpec emits a prologue-FP16-smemX + VDot2F32F16
// pure-Go RDNA4 (gfx1201) Wave32 Unique MoE GateUp+SwiGLU kernel for IQ2_S weights.
// Supports Cols <= 2560 (multiple of 256). Grid = (ceil(Rows/(4*rowGroups)), NumUnique, 1), localX = 128.
func BuildMoEUniqGateUpV2IQ2SVDotRawSpec(rowGroups uint32) rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqGateUpV2_%d_VX_%dR", gguf.TypeIQ2_S, rowGroups*4)
	wgShift := uint32(2)
	switch rowGroups {
	case 4:
		wgShift = 4
	case 8:
		wgShift = 5
	}
	b := &moeIQ2SVDotBuilder{
		a:         rdna4.NewAsm(),
		rowGroups: rowGroups,
		wgShift:   wgShift,
	}
	b.emitPrologue()
	b.emitPrologueWeightsAndSign()
	b.emitPrologueSmemX()
	b.emitWaveInvariants()
	b.emitRowGroupLoop()

	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqGateUpV2IQ2SVDotRawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
		SGPRCount:     64,
		LDSBytes:      27168,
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

func (b *moeIQ2SVDotBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mi2vVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mi2vSPlanLo, 0, 0x00)
	a.SLoadB128(mi2vSXLo, 0, 0x10)
	a.SLoadB128(mi2vSLutLo, 0, 0x20)
	a.SLoadB128(mi2vSTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mi2vSTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(mi2vSTotHits, mi2vSRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mi2vSTotHits)
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(mi2vSTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(mi2vSPlanPtrLo, mi2vSPlanLo, mi2vSTmp0)
	a.SAddCoCiU32(mi2vSPlanPtrHi, mi2vSPlanHi, rdna4.SImm(0))
	a.SLoadB128(mi2vSGAddrLo, mi2vSPlanPtrLo, 0x00)
	a.SLoadB32(mi2vSCount, mi2vSPlanPtrLo, 0x18)
	a.SLoadB128(mi2vSTok0, mi2vSPlanPtrLo, 0x20)
	a.SLoadB128(mi2vSHid0, mi2vSPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)

	a.SLshrB32(mi2vSNb, mi2vSCols, rdna4.SImm(8))
	a.SCmpEqU32(mi2vSNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(mi2vSRowBytes, mi2vSNb, 82)
	a.SLshlB32(mi2vSXTokStride, mi2vSCols, rdna4.SImm(1))
	a.SLshrB32(mi2vSColsV4, mi2vSCols, rdna4.SImm(2))
	a.SMovB32Lit(mi2vSQuarter, 0x3E800000)

	a.SLshlB32(mi2vSTmp1, mi2vSCols, rdna4.SImm(2))
	for k := range uint32(4) {
		a.SMulI32(mi2vSTmp0, mi2vSTok0+k, mi2vSTmp1)
		a.SMulHiU32(mi2vSSaveExec, mi2vSTok0+k, mi2vSTmp1)
		a.SAddCoU32(mi2vSXTok0+k*2, mi2vSXLo, mi2vSTmp0)
		a.SAddCoCiU32(mi2vSXTok0+k*2+1, mi2vSXHi, mi2vSSaveExec)
	}

	a.SLshlB32(mi2vSWgRowCur, 2, rdna4.SImm(b.wgShift))
	a.SCmpGeU32(mi2vSWgRowCur, mi2vSRows)
	a.SCBranchSCC1("early_exit")
	if b.rowGroups > 1 {
		a.SLshlB32(mi2vSGrpBytes, mi2vSRowBytes, rdna4.SImm(2))
	}
	a.SSubCoU32(mi2vSTmp1, mi2vSRows, mi2vSWgRowCur)
	a.SMinU32(mi2vSTmp1, mi2vSTmp1, rdna4.SImm(4))
	a.SMulI32(mi2vSTotalV4, mi2vSTmp1, mi2vSRowBytes)
	a.SLshrB32(mi2vSTotalV4, mi2vSTotalV4, rdna4.SImm(4))

	a.SMulI32(mi2vSTmp1, mi2vSWgRowCur, mi2vSRowBytes)
	a.SMulHiU32(mi2vSSaveExec, mi2vSWgRowCur, mi2vSRowBytes)
	a.SAddCoU32(mi2vSGAddrLo, mi2vSGAddrLo, mi2vSTmp1)
	a.SAddCoCiU32(mi2vSGAddrHi, mi2vSGAddrHi, mi2vSSaveExec)
	a.SAddCoU32(mi2vSUAddrLo, mi2vSUAddrLo, mi2vSTmp1)
	a.SAddCoCiU32(mi2vSUAddrHi, mi2vSUAddrHi, mi2vSSaveExec)
}

func (b *moeIQ2SVDotBuilder) emitPrologueWeightsAndSign() {
	a := b.a
	a.VCmpGtU32(mi2vSTotalV4, mi2vVLid)
	a.SMovB32(mi2vSSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(mi2vVSaveOff0, rdna4.SImm(0), rdna4.VReg(mi2vVLid), mi2vSSaveExec)
	a.VLshlrevB32(mi2vVSaveOff0, rdna4.SImm(4), mi2vVSaveOff0)

	a.VAddNcU32Lit(mi2vVT2, 128, mi2vVLid)
	a.VCmpGtU32(mi2vSTotalV4, mi2vVT2)
	a.SMovB32(mi2vSSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(mi2vVSaveOff1, rdna4.SImm(0), rdna4.VReg(mi2vVT2), mi2vSSaveExec2)
	a.VLshlrevB32(mi2vVSaveOff1, rdna4.SImm(4), mi2vVSaveOff1)

	a.SClause(1)
	a.GlobalLoadB128Ex(mi2vVCurLutG, mi2vVSaveOff0, mi2vSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mi2vVCurLutU, mi2vVSaveOff0, mi2vSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mi2vSTmp1, mi2vSSaveExec2)
	a.SCBranchExecZ("skip_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(mi2vVPrBuf0, mi2vVSaveOff1, mi2vSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mi2vVPrBuf1, mi2vVSaveOff1, mi2vSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("skip_ld1")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)

	a.VCmpGtU32(rdna4.SImm(16), mi2vVLid)
	a.SAndSaveExecB32(mi2vSTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_sign16")
	a.VAndB32(mi2vVT2, rdna4.SImm(1), mi2vVLid)
	a.VLshlrevB32(mi2vVT2, rdna4.SImm(15), mi2vVT2)
	a.VAndB32(mi2vVT3, rdna4.SImm(2), mi2vVLid)
	a.VLshlOrB32(mi2vVT2, rdna4.VReg(mi2vVT3), rdna4.SImm(30), rdna4.VReg(mi2vVT2))
	a.VAndB32(mi2vVT3, rdna4.SImm(4), mi2vVLid)
	a.VLshlrevB32(mi2vVT3, rdna4.SImm(13), mi2vVT3)
	a.VAndB32(mi2vVT4, rdna4.SImm(8), mi2vVLid)
	a.VLshlOrB32(mi2vVT3, rdna4.VReg(mi2vVT4), rdna4.SImm(28), rdna4.VReg(mi2vVT3))
	a.VLshlrevB32(mi2vVT4, rdna4.SImm(3), mi2vVLid)
	a.DSStoreB64(mi2vVT4, mi2vVT2, mi2vLDSSign16)
	a.Label("skip_sign16")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)

	a.SWaitLoadCnt(0)
	a.SAndSaveExecB32(mi2vSTmp1, mi2vSSaveExec)
	a.SCBranchExecZ("skip_st0")
	a.SClause(1)
	a.DSStoreB128(mi2vVSaveOff0, mi2vVCurLutG, 0)
	a.DSStoreB128(mi2vVSaveOff0, mi2vVCurLutU, mi2vLDSHalf)
	a.Label("skip_st0")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)
	a.SAndSaveExecB32(mi2vSTmp1, mi2vSSaveExec2)
	a.SCBranchExecZ("skip_st1")
	a.SClause(1)
	a.DSStoreB128(mi2vVSaveOff1, mi2vVPrBuf0, 0)
	a.DSStoreB128(mi2vVSaveOff1, mi2vVPrBuf1, mi2vLDSHalf)
	a.Label("skip_st1")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)
}

func (b *moeIQ2SVDotBuilder) emitPrologueSmemX() {
	a := b.a
	for t := range uint32(4) {
		if t > 0 {
			a.SCmpLeU32(mi2vSCount, rdna4.SImm(t))
			a.SCBranchSCC1("smemx_done")
		}
		a.SMovB32(mi2vSLoopK, rdna4.SImm(0))
		if t == 0 {
			a.VMovB32(mi2vVTmpX, rdna4.SImm(0))
		} else {
			a.SMulI32(mi2vSTmp0, mi2vSXTokStride, rdna4.SImm(t))
			a.VMovB32(mi2vVTmpX, mi2vSTmp0)
		}
		lbl := fmt.Sprintf("xld_loop_%d", t)
		lblDone := fmt.Sprintf("xld_done_%d", t)
		a.Label(lbl)
		a.SCmpLtU32(mi2vSLoopK, mi2vSColsV4)
		a.SCBranchSCC0(lblDone)
		a.VAddNcU32(mi2vVT0, mi2vSLoopK, mi2vVLid)
		a.VLshlrevB32(mi2vVT1, rdna4.SImm(4), mi2vVT0)
		a.GlobalLoadB128(mi2vVSmG, mi2vVT1, mi2vSXTok0+t*2, 0)
		a.SWaitLoadCnt(0)
		a.VCvtPkRtzF16F32(mi2vVSmG+0, rdna4.VReg(mi2vVSmG+0), mi2vVSmG+1)
		a.VCvtPkRtzF16F32(mi2vVSmG+1, rdna4.VReg(mi2vVSmG+2), mi2vVSmG+3)
		a.VLshlrevB32(mi2vVT1, rdna4.SImm(3), mi2vVT0)
		a.VAddNcU32(mi2vVT1, rdna4.VReg(mi2vVTmpX), mi2vVT1)
		a.DSStoreB64(mi2vVT1, mi2vVSmG, mi2vLDSX)
		a.SAddCoU32Lit(mi2vSLoopK, mi2vSLoopK, 128)
		a.SBranch(lbl)
		a.Label(lblDone)
	}
	a.Label("smemx_done")
}

func (b *moeIQ2SVDotBuilder) emitWaveInvariants() {
	a := b.a
	a.VLshrrevB32(mi2vVT2, rdna4.SImm(5), mi2vVLid)
	a.VReadLaneB32(mi2vSSubID, mi2vVT2, rdna4.SImm(0))
	a.SAddCoU32(mi2vSRow, mi2vSWgRowCur, mi2vSSubID)
	a.VAndB32(mi2vVLane, rdna4.SImm(31), mi2vVLid)
	a.VLshrrevB32(mi2vVIb32, rdna4.SImm(2), mi2vVLane)
	a.VAndB32(mi2vVT5, rdna4.SImm(3), mi2vVLane)
	a.VLshlrevB32(mi2vVT6, rdna4.SImm(1), mi2vVT5)
	a.VSubNcU32(mi2vVQhShift, rdna4.SImm(8), mi2vVT6)
	a.VAndB32(mi2vVT6, rdna4.SImm(2), mi2vVT5)
	a.VCmpNeU32(rdna4.SImm(0), mi2vVT6)
	a.SMovB32(mi2vSHiHalfMask, rdna4.RegVccLo)
	a.SMulI32(mi2vSSubBase, mi2vSSubID, mi2vSRowBytes)

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *moeIQ2SVDotBuilder) emitDecodeMeta() {
	a := b.a
	a.SClause(9)
	a.DSLoadU16(mi2vVDG, mi2vVBase, 0)
	a.DSLoadU8(mi2vVQsG, mi2vVBaseLane, 2)
	a.DSLoadU8(mi2vVCurSgnG, mi2vVBaseLane, 34)
	a.DSLoadU8(mi2vVQhG, mi2vVBaseIb, 66)
	a.DSLoadU8(mi2vVScG, mi2vVBaseIb, 74)
	a.DSLoadU16(mi2vVDU, mi2vVBase, mi2vLDSHalf)
	a.DSLoadU8(mi2vVQsU, mi2vVBaseLane, mi2vLDSHalf+2)
	a.DSLoadU8(mi2vVCurSgnU, mi2vVBaseLane, mi2vLDSHalf+34)
	a.DSLoadU8(mi2vVQhU, mi2vVBaseIb, mi2vLDSHalf+66)
	a.DSLoadU8(mi2vVScU, mi2vVBaseIb, mi2vLDSHalf+74)

	a.VAddNcU32Lit(mi2vVBase, 82, mi2vVBase)
	a.VAddNcU32Lit(mi2vVBaseLane, 82, mi2vVBaseLane)
	a.VAddNcU32Lit(mi2vVBaseIb, 82, mi2vVBaseIb)
	a.SWaitDSCnt(0)

	a.VCvtF32F16E64(mi2vVDG, rdna4.VReg(mi2vVDG), false)
	a.VCvtF32F16E64(mi2vVDU, rdna4.VReg(mi2vVDU), false)

	a.VLshrrevB32(mi2vVT2, rdna4.SImm(4), mi2vVScG)
	a.VAndB32(mi2vVT3, rdna4.SImm(15), mi2vVScG)
	a.VCndMaskB32E64(mi2vVT2, rdna4.VReg(mi2vVT3), rdna4.VReg(mi2vVT2), mi2vSHiHalfMask)
	a.VCvtF32U32(mi2vVT2, rdna4.VReg(mi2vVT2))
	a.VAddF32(mi2vVT2, rdna4.SFltPos05, mi2vVT2)
	a.VMulF32(mi2vVT2, mi2vSQuarter, mi2vVT2)
	a.VMulF32(mi2vVCurDbG, rdna4.VReg(mi2vVDG), mi2vVT2)

	a.VLshrrevB32(mi2vVT2, rdna4.SImm(4), mi2vVScU)
	a.VAndB32(mi2vVT3, rdna4.SImm(15), mi2vVScU)
	a.VCndMaskB32E64(mi2vVT2, rdna4.VReg(mi2vVT3), rdna4.VReg(mi2vVT2), mi2vSHiHalfMask)
	a.VCvtF32U32(mi2vVT2, rdna4.VReg(mi2vVT2))
	a.VAddF32(mi2vVT2, rdna4.SFltPos05, mi2vVT2)
	a.VMulF32(mi2vVT2, mi2vSQuarter, mi2vVT2)
	a.VMulF32(mi2vVCurDbU, rdna4.VReg(mi2vVDU), mi2vVT2)

	a.VLshlrevB32(mi2vVT0, rdna4.VReg(mi2vVQhShift), mi2vVQhG)
	a.VAndB32Lit(mi2vVT0, 0x300, mi2vVT0)
	a.VOrB32(mi2vVT0, rdna4.VReg(mi2vVT0), mi2vVQsG)
	a.VLshlrevB32(mi2vVT0, rdna4.SImm(4), mi2vVT0)

	a.VLshlrevB32(mi2vVT1, rdna4.VReg(mi2vVQhShift), mi2vVQhU)
	a.VAndB32Lit(mi2vVT1, 0x300, mi2vVT1)
	a.VOrB32(mi2vVT1, rdna4.VReg(mi2vVT1), mi2vVQsU)
	a.VLshlrevB32(mi2vVT1, rdna4.SImm(4), mi2vVT1)
}

func (b *moeIQ2SVDotBuilder) emitVDotTok(t, vXSrc uint32) {
	a := b.a
	a.VDualMovB32(mi2vVT4, rdna4.SImm(0), mi2vVT5, rdna4.SImm(0))
	for wi := range uint32(4) {
		a.VDualDot2AccF32F16(mi2vVT4, rdna4.VReg(mi2vVCurLutG+wi), vXSrc+wi, mi2vVT5, rdna4.VReg(mi2vVCurLutU+wi), vXSrc+wi)
	}
	a.VFmacF32(mi2vVG+t, rdna4.VReg(mi2vVCurDbG), mi2vVT4)
	a.VFmacF32(mi2vVU+t, rdna4.VReg(mi2vVCurDbU), mi2vVT5)
}

func (b *moeIQ2SVDotBuilder) emitRowGroupLoop() {
	a := b.a
	a.SMovB32(mi2vSRowGrp, rdna4.SImm(0))
	a.Label("rowGrp_loop")
	for k := range uint32(4) {
		a.VMovB32(mi2vVG+k, rdna4.SImm(0))
		a.VMovB32(mi2vVU+k, rdna4.SImm(0))
	}
	a.VLshlrevB32(mi2vVXOff, rdna4.SImm(4), mi2vVLane)
	a.VMovB32(mi2vVBase, mi2vSSubBase)
	a.VAddNcU32(mi2vVBaseLane, rdna4.VReg(mi2vVBase), mi2vVLane)
	a.VAddNcU32(mi2vVBaseIb, rdna4.VReg(mi2vVBase), mi2vVIb32)
	a.SMovB32(mi2vSB, rdna4.SImm(0))

	b.emitBlkLoop()

	a.Label("blk_done")
	if b.rowGroups > 1 {
		b.emitNextGroupPrefetch()
		a.SCmpGeU32(mi2vSRow, mi2vSRows)
		a.SCBranchSCC1("epilog_done")
	}

	b.emitEpilogueStores()

	if b.rowGroups > 1 {
		b.emitNextGroupCommit()
	}
}

func (b *moeIQ2SVDotBuilder) emitBlkLoop() {
	a := b.a
	a.Label("blk_loop")
	b.emitDecodeMeta()
	a.SClause(1)
	a.GlobalLoadB128(mi2vVCurLutG, mi2vVT0, mi2vSLutLo, 0)
	a.GlobalLoadB128(mi2vVCurLutU, mi2vVT1, mi2vSLutLo, 0)

	a.VAndB32(mi2vVT2, rdna4.SImm(15), mi2vVCurSgnG)
	a.VLshlrevB32(mi2vVT2, rdna4.SImm(3), mi2vVT2)
	a.VLshrrevB32(mi2vVT3, rdna4.SImm(4), mi2vVCurSgnG)
	a.VLshlrevB32(mi2vVT3, rdna4.SImm(3), mi2vVT3)
	a.VAndB32(mi2vVT4, rdna4.SImm(15), mi2vVCurSgnU)
	a.VLshlrevB32(mi2vVT4, rdna4.SImm(3), mi2vVT4)
	a.VLshrrevB32(mi2vVT5, rdna4.SImm(4), mi2vVCurSgnU)
	a.VLshlrevB32(mi2vVT5, rdna4.SImm(3), mi2vVT5)
	a.SClause(4)
	a.DSLoadB64(mi2vVSmG+0, mi2vVT2, mi2vLDSSign16)
	a.DSLoadB64(mi2vVSmG+2, mi2vVT3, mi2vLDSSign16)
	a.DSLoadB64(mi2vVSmU+0, mi2vVT4, mi2vLDSSign16)
	a.DSLoadB64(mi2vVSmU+2, mi2vVT5, mi2vLDSSign16)
	a.DSLoadB128(mi2vVXPK0, mi2vVXOff, mi2vLDSX)

	a.SWaitLoadCntDSCnt(0, 0)
	for wi := range uint32(4) {
		a.VXorB32(mi2vVCurLutG+wi, rdna4.VReg(mi2vVCurLutG+wi), mi2vVSmG+wi)
		a.VXorB32(mi2vVCurLutU+wi, rdna4.VReg(mi2vVCurLutU+wi), mi2vVSmU+wi)
	}

	a.SCmpLtU32(mi2vSCount, rdna4.SImm(2))
	a.SCBranchSCC1("vx_t0_only")
	a.VAddNcU32(mi2vVXOffT, mi2vSXTokStride, mi2vVXOff)
	a.DSLoadB128(mi2vVXPK1, mi2vVXOffT, mi2vLDSX)
	b.emitVDotTok(0, mi2vVXPK0)
	a.SWaitDSCnt(0)
	a.SCmpLtU32(mi2vSCount, rdna4.SImm(3))
	a.SCBranchSCC1("vx_t1_only")
	a.VAddNcU32(mi2vVXOffT, mi2vSXTokStride, mi2vVXOffT)
	a.DSLoadB128(mi2vVXPK0, mi2vVXOffT, mi2vLDSX)
	b.emitVDotTok(1, mi2vVXPK1)
	a.SWaitDSCnt(0)
	a.SCmpLtU32(mi2vSCount, rdna4.SImm(4))
	a.SCBranchSCC1("vx_t2_only")
	a.VAddNcU32(mi2vVXOffT, mi2vSXTokStride, mi2vVXOffT)
	a.DSLoadB128(mi2vVXPK1, mi2vVXOffT, mi2vLDSX)
	b.emitVDotTok(2, mi2vVXPK0)
	a.SWaitDSCnt(0)
	b.emitVDotTok(3, mi2vVXPK1)
	a.SBranch("vx_toks_done")

	a.Label("vx_t0_only")
	b.emitVDotTok(0, mi2vVXPK0)
	a.SBranch("vx_toks_done")
	a.Label("vx_t1_only")
	b.emitVDotTok(1, mi2vVXPK1)
	a.SBranch("vx_toks_done")
	a.Label("vx_t2_only")
	b.emitVDotTok(2, mi2vVXPK0)
	a.Label("vx_toks_done")

	a.SAddCoU32(mi2vSB, mi2vSB, rdna4.SImm(1))
	a.SCmpLtU32(mi2vSB, mi2vSNb)
	a.SCBranchSCC0("blk_done")
	a.VAddNcU32Lit(mi2vVXOff, 512, mi2vVXOff)
	a.SBranch("blk_loop")
}

func (b *moeIQ2SVDotBuilder) emitNextGroupPrefetch() {
	a := b.a
	a.SAddCoU32(mi2vSTmp0, mi2vSRowGrp, rdna4.SImm(1))
	a.SCmpLtU32(mi2vSTmp0, rdna4.SImm(b.rowGroups))
	a.SCBranchSCC0("skip_next_grp_pref")
	a.SAddCoU32(mi2vSWgRowCur, mi2vSWgRowCur, rdna4.SImm(4))
	a.SAddCoU32(mi2vSGAddrLo, mi2vSGAddrLo, mi2vSGrpBytes)
	a.SAddCoCiU32(mi2vSGAddrHi, mi2vSGAddrHi, rdna4.SImm(0))
	a.SAddCoU32(mi2vSUAddrLo, mi2vSUAddrLo, mi2vSGrpBytes)
	a.SAddCoCiU32(mi2vSUAddrHi, mi2vSUAddrHi, rdna4.SImm(0))
	a.SMovB32(mi2vSTotalV4, rdna4.SImm(0))
	a.SCmpLtU32(mi2vSWgRowCur, mi2vSRows)
	a.SCBranchSCC0("grp_v4_zero")
	a.SSubCoU32(mi2vSTmp1, mi2vSRows, mi2vSWgRowCur)
	a.SMinU32(mi2vSTmp1, mi2vSTmp1, rdna4.SImm(4))
	a.SMulI32(mi2vSTotalV4, mi2vSTmp1, mi2vSRowBytes)
	a.SLshrB32(mi2vSTotalV4, mi2vSTotalV4, rdna4.SImm(4))
	a.Label("grp_v4_zero")
	a.VCmpGtU32(mi2vSTotalV4, mi2vVLid)
	a.SMovB32(mi2vSSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(mi2vVSaveOff0, rdna4.SImm(0), rdna4.VReg(mi2vVLid), mi2vSSaveExec)
	a.VLshlrevB32(mi2vVSaveOff0, rdna4.SImm(4), mi2vVSaveOff0)

	a.VAddNcU32Lit(mi2vVT2, 128, mi2vVLid)
	a.VCmpGtU32(mi2vSTotalV4, mi2vVT2)
	a.SMovB32(mi2vSSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(mi2vVSaveOff1, rdna4.SImm(0), rdna4.VReg(mi2vVT2), mi2vSSaveExec2)
	a.VLshlrevB32(mi2vVSaveOff1, rdna4.SImm(4), mi2vVSaveOff1)

	a.SAndSaveExecB32(mi2vSTmp1, mi2vSSaveExec)
	a.SCBranchExecZ("skip_nxt_ld0")
	a.SClause(1)
	a.GlobalLoadB128Ex(mi2vVCurLutG, mi2vVSaveOff0, mi2vSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mi2vVCurLutU, mi2vVSaveOff0, mi2vSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("skip_nxt_ld0")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)

	a.SAndSaveExecB32(mi2vSTmp1, mi2vSSaveExec2)
	a.SCBranchExecZ("skip_nxt_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(mi2vVPrBuf0, mi2vVSaveOff1, mi2vSGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(mi2vVPrBuf1, mi2vVSaveOff1, mi2vSUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("skip_nxt_ld1")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)
	a.Label("skip_next_grp_pref")
}

func (b *moeIQ2SVDotBuilder) emitEpilogueStores() {
	a := b.a
	const bitsNegLog2E uint32 = 0xBFB8AA3B
	for t := range uint32(4) {
		if t > 0 {
			a.SCmpLeU32(mi2vSCount, rdna4.SImm(t))
			a.SCBranchSCC1("epilog_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, mi2vVG+t, mi2vVT0)
		rdna4.EmitWave32ReduceSumF32(a, mi2vVU+t, mi2vVT0)

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32Lit(mi2vVT0, bitsNegLog2E, mi2vVG+t)
		a.VExpF32(mi2vVT0, rdna4.VReg(mi2vVT0))
		a.VAddF32(mi2vVT0, rdna4.SFltPos1, mi2vVT0)
		a.VRcpF32(mi2vVT1, rdna4.VReg(mi2vVT0))
		a.VFmaF32Mod(mi2vVT2, rdna4.VReg(mi2vVT0), rdna4.VReg(mi2vVT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(mi2vVT1, rdna4.VReg(mi2vVT2), rdna4.VReg(mi2vVT1), rdna4.VReg(mi2vVT1))
		a.VMulF32(mi2vVT1, rdna4.VReg(mi2vVG+t), mi2vVT1)
		a.VMulF32(mi2vVT1, rdna4.VReg(mi2vVT1), mi2vVU+t)

		a.SMulI32(mi2vSTmp0, mi2vSHid0+t, mi2vSRows)
		a.SAddCoU32(mi2vSTmp0, mi2vSTmp0, mi2vSRow)
		a.SLshlB32(mi2vSTmp0, mi2vSTmp0, rdna4.SImm(2))
		a.VMovB32(mi2vVT0, mi2vSTmp0)
		a.GlobalStoreB32(mi2vVT0, mi2vVT1, mi2vSOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	a.Label("epilog_done")
}

func (b *moeIQ2SVDotBuilder) emitNextGroupCommit() {
	a := b.a
	a.SAddCoU32(mi2vSRowGrp, mi2vSRowGrp, rdna4.SImm(1))
	a.SAddCoU32(mi2vSRow, mi2vSRow, rdna4.SImm(4))
	a.SCmpLtU32(mi2vSRowGrp, rdna4.SImm(b.rowGroups))
	a.SCBranchSCC0("all_grps_done")

	a.SBarrier()
	a.SWaitLoadCnt(0)
	a.SAndSaveExecB32(mi2vSTmp1, mi2vSSaveExec)
	a.SCBranchExecZ("skip_nxt_st0")
	a.SClause(1)
	a.DSStoreB128(mi2vVSaveOff0, mi2vVCurLutG, 0)
	a.DSStoreB128(mi2vVSaveOff0, mi2vVCurLutU, mi2vLDSHalf)
	a.Label("skip_nxt_st0")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)

	a.SAndSaveExecB32(mi2vSTmp1, mi2vSSaveExec2)
	a.SCBranchExecZ("skip_nxt_st1")
	a.SClause(1)
	a.DSStoreB128(mi2vVSaveOff1, mi2vVPrBuf0, 0)
	a.DSStoreB128(mi2vVSaveOff1, mi2vVPrBuf1, mi2vLDSHalf)
	a.Label("skip_nxt_st1")
	a.SMovB32(rdna4.RegExecLo, mi2vSTmp1)

	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SBranch("rowGrp_loop")
	a.Label("all_grps_done")
}
