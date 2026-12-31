package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mmd2WaveBytes uint32 = 736

	mmd2SPlanLo      = 4
	mmd2SRngLo       = 6
	mmd2SRngHi       = 7
	mmd2SHidBaseLo   = 8
	mmd2SHidBaseHi   = 9
	mmd2SOutLo       = 10
	mmd2SLutLo       = 12
	mmd2SBatchT      = 16
	mmd2SRows        = 17
	mmd2SCols        = 18
	mmd2SStartHit    = 20
	mmd2SEndHit      = 21
	mmd2SShScale     = 22
	mmd2SPlanPtrLo   = 24
	mmd2SPlanPtrHi   = 25
	mmd2SDAddrLo     = 26
	mmd2SDAddrHi     = 27
	mmd2SNxtDLo      = 28
	mmd2SNxtDHi      = 29
	mmd2SXAddrLo     = 30
	mmd2SXAddrHi     = 31
	mmd2SWF32        = 32
	mmd2SNxtWF32     = 33
	mmd2SH           = 34
	mmd2SSubID       = 35
	mmd2SRowWaveBase = 36
	mmd2SNb          = 37
	mmd2SRowBytes    = 38
	mmd2SNChunks     = 39
	mmd2SRemV4       = 40
	mmd2SSubBase     = 41
	mmd2SRowOffLo    = 42
	mmd2SRowOffHi    = 43
	mmd2SColsBytes   = 44
	mmd2SHasNext     = 45
	mmd2STmp0        = 46
	mmd2SSaveExec    = 48
	mmd2SSaveExec2   = 49
	mmd2SNeg1        = 50
	mmd2SFirstChunk  = 51

	mmd2VTot    = 0
	mmd2VDot    = 1
	mmd2VP0     = 4
	mmd2VPLast  = 8
	mmd2VX      = 12
	mmd2VLid    = 28
	mmd2VLane   = 29
	mmd2VRQuad  = 30
	mmd2VLane8  = 31
	mmd2VRQuadB = 32
	mmd2VC      = 33
	mmd2VD      = 34
	mmd2VB0     = 35
	mmd2VB1     = 36
	mmd2VB2     = 37
	mmd2VB3     = 38
	mmd2VT0     = 39
	mmd2VT1     = 40
	mmd2VT2     = 41
	mmd2VT3     = 42
	mmd2VXOff   = 43
	mmd2VLdOff0 = 44
	mmd2VLdOff1 = 45
	mmd2VSmWr0  = 46
	mmd2VSmWr1  = 47
)

type moeMultiDownQ20Builder struct {
	a *rdna4.Asm
}

// BuildMoEMultiDownV2Q20RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Multi-Expert Down+Accum kernel for Q2_0 weights (T=1 & MTP decode).
func BuildMoEMultiDownV2Q20RawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_MultiDownAccumV2_%d", gguf.TypeQ2_0)
	b := &moeMultiDownQ20Builder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitHitLoop()
	b.emitEpilogue()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEMultiDownV2Q20RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     48,
		SGPRCount:     64,
		LDSBytes:      2944,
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

func (b *moeMultiDownQ20Builder) emitPrologue() {
	a := b.a
	a.VMovB32(mmd2VLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mmd2SPlanLo, 0, 0x00)
	a.SLoadB128(mmd2SHidBaseLo, 0, 0x10)
	a.SLoadB128(mmd2SLutLo, 0, 0x20)
	a.SLoadB128(mmd2SBatchT, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(3, mmd2SBatchT)
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(mmd2VT0, rdna4.SImm(5), mmd2VLid)
	a.VReadLaneB32(mmd2SSubID, mmd2VT0, rdna4.SImm(0))
	a.VAndB32(mmd2VLane, rdna4.SImm(31), mmd2VLid)
	a.VLshrrevB32(mmd2VRQuad, rdna4.SImm(3), mmd2VLane)
	a.VAndB32(mmd2VLane8, rdna4.SImm(7), mmd2VLane)

	a.SLshlB32(mmd2SRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(mmd2STmp0, mmd2SSubID, rdna4.SImm(2))
	a.SAddCoU32(mmd2SRowWaveBase, mmd2SRowWaveBase, mmd2STmp0)
	a.SCmpGeU32(mmd2SRowWaveBase, mmd2SRows)
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(mmd2STmp0, 3, rdna4.SImm(4))
	a.SAddCoU32(mmd2SPlanPtrLo, mmd2SRngLo, mmd2STmp0)
	a.SAddCoCiU32(mmd2SPlanPtrHi, mmd2SRngHi, rdna4.SImm(0))
	a.SLoadB128(mmd2SStartHit, mmd2SPlanPtrLo, 0)
	a.SWaitKMCnt(0)

	a.SLshrB32(mmd2SNb, mmd2SCols, rdna4.SImm(6))
	a.SMulI32Lit(mmd2SRowBytes, mmd2SNb, 18)
	a.SLshlB32(mmd2SNChunks, mmd2SNb, rdna4.SImm(2))
	a.SMulI32Lit(mmd2SSubBase, mmd2SSubID, mmd2WaveBytes)
	a.SLshlB32(mmd2SColsBytes, mmd2SCols, rdna4.SImm(2))
	a.SMovB32Lit(mmd2SNeg1, 0xBF800000)

	a.SLshrB32(mmd2STmp0, mmd2SRowBytes, rdna4.SImm(2))
	a.SSubCoU32(mmd2SRemV4, mmd2STmp0, rdna4.SImm(32))
	a.SCmpGeU32(mmd2STmp0, rdna4.SImm(32))
	a.SCSelectB32(mmd2SRemV4, mmd2SRemV4, rdna4.SImm(0))

	a.SMulI32(mmd2SRowOffLo, mmd2SRowWaveBase, mmd2SRowBytes)
	a.SMulHiU32(mmd2SRowOffHi, mmd2SRowWaveBase, mmd2SRowBytes)

	a.VLshlrevB32(mmd2VLdOff0, rdna4.SImm(4), mmd2VLane)
	a.VAddNcU32Lit(mmd2VLdOff1, 512, mmd2VLdOff0)
	a.VAddNcU32(mmd2VSmWr0, mmd2SSubBase, mmd2VLdOff0)
	a.VAddNcU32(mmd2VSmWr1, mmd2SSubBase, mmd2VLdOff1)
	a.VMulLoU32(mmd2VRQuadB, rdna4.VReg(mmd2VRQuad), mmd2SRowBytes)
	a.VAddNcU32(mmd2VRQuadB, mmd2SSubBase, mmd2VRQuadB)

	a.VCmpGtU32(mmd2SRemV4, mmd2VLane)
	a.SMovB32(mmd2SSaveExec2, rdna4.RegVccLo)
	a.VMovB32(mmd2VTot, rdna4.SImm(0))
}

func (b *moeMultiDownQ20Builder) emitLoadQuad(sAddrLo uint32, tag string) {
	a := b.a
	a.GlobalLoadB128Ex(mmd2VP0, mmd2VLdOff0, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mmd2SSaveExec, mmd2SSaveExec2)
	a.SCBranchExecZ(tag)
	a.GlobalLoadB128Ex(mmd2VPLast, mmd2VLdOff1, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mmd2SSaveExec)
}

func (b *moeMultiDownQ20Builder) emitCommitQuad(tag string) {
	a := b.a
	a.DSStoreB128(mmd2VSmWr0, mmd2VP0, 0)
	a.SAndSaveExecB32(mmd2SSaveExec, mmd2SSaveExec2)
	a.SCBranchExecZ(tag)
	a.DSStoreB128(mmd2VSmWr1, mmd2VPLast, 0)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mmd2SSaveExec)
	a.SWaitDSCnt(0)
}

func (b *moeMultiDownQ20Builder) emitHitLoop() {
	a := b.a
	a.SMovB32(mmd2SH, mmd2SStartHit)
	a.SCmpLtU32(mmd2SH, mmd2SEndHit)
	a.SCBranchSCC0("epilogue")

	a.SLshlB32(mmd2STmp0, mmd2SH, rdna4.SImm(5))
	a.SAddCoU32(mmd2SPlanPtrLo, mmd2SPlanLo, mmd2STmp0)
	a.SAddCoCiU32(mmd2SPlanPtrHi, mmd2SPlanLo+1, rdna4.SImm(0))
	a.SLoadB64(mmd2SDAddrLo, mmd2SPlanPtrLo, 0x10)
	a.SLoadB32(mmd2SWF32, mmd2SPlanPtrLo, 0x18)
	a.SWaitKMCnt(0)
	a.SAddCoU32(mmd2SDAddrLo, mmd2SDAddrLo, mmd2SRowOffLo)
	a.SAddCoCiU32(mmd2SDAddrHi, mmd2SDAddrHi, mmd2SRowOffHi)
	b.emitLoadQuad(mmd2SDAddrLo, "prol_ld_skip")

	a.Label("h_loop")
	a.SMulI32(mmd2STmp0, mmd2SH, mmd2SColsBytes)
	a.SMulHiU32(mmd2STmp0+1, mmd2SH, mmd2SColsBytes)
	a.SAddCoU32(mmd2SXAddrLo, mmd2SHidBaseLo, mmd2STmp0)
	a.SAddCoCiU32(mmd2SXAddrHi, mmd2SHidBaseHi, mmd2STmp0+1)

	a.SAddCoU32(mmd2SH, mmd2SH, rdna4.SImm(1))
	a.SCmpLtU32(mmd2SH, mmd2SEndHit)
	a.SCSelectB32(mmd2SHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("no_nxt_plan")
	a.SAddCoU32(mmd2SPlanPtrLo, mmd2SPlanPtrLo, rdna4.SImm(32))
	a.SAddCoCiU32(mmd2SPlanPtrHi, mmd2SPlanPtrHi, rdna4.SImm(0))
	a.SLoadB64(mmd2SNxtDLo, mmd2SPlanPtrLo, 0x10)
	a.SLoadB32(mmd2SNxtWF32, mmd2SPlanPtrLo, 0x18)
	a.Label("no_nxt_plan")

	a.SWaitLoadCnt(0)
	b.emitCommitQuad("cur_st_skip")
	a.SCmpEqU32(mmd2SHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("nxt_plan_ready")
	a.SWaitKMCnt(0)
	a.SAddCoU32(mmd2SNxtDLo, mmd2SNxtDLo, mmd2SRowOffLo)
	a.SAddCoCiU32(mmd2SNxtDHi, mmd2SNxtDHi, mmd2SRowOffHi)
	a.Label("nxt_plan_ready")

	b.emitChunkLoop()
	a.VFmacF32(mmd2VTot, mmd2SWF32, mmd2VDot)

	a.SCmpEqU32(mmd2SHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(mmd2SWF32, mmd2SNxtWF32)
	a.SBranch("h_loop")
}

func (b *moeMultiDownQ20Builder) emitChunkLoop() {
	a := b.a
	a.VMovB32(mmd2VDot, rdna4.SImm(0))
	a.VMovB32(mmd2VC, rdna4.VReg(mmd2VLane8))
	a.SMovB32(mmd2SFirstChunk, rdna4.SImm(1))

	a.Label("cloop")
	a.VCmpGtU32(mmd2SNChunks, mmd2VC)
	a.SAndSaveExecB32(mmd2SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("cdone")

	a.VLshrrevB32(mmd2VT0, rdna4.SImm(2), mmd2VC)
	a.VAndB32(mmd2VT1, rdna4.SImm(3), mmd2VC)
	a.VMadU32U24Lit(mmd2VT2, rdna4.VReg(mmd2VT0), 18, rdna4.VReg(mmd2VRQuadB))
	a.VLshlrevB32(mmd2VT3, rdna4.SImm(2), mmd2VT1)
	a.VAddNcU32(mmd2VT3, rdna4.VReg(mmd2VT2), mmd2VT3)

	a.SClause(4)
	a.DSLoadU16(mmd2VD, mmd2VT2, 0)
	a.DSLoadU8(mmd2VB0, mmd2VT3, 2)
	a.DSLoadU8(mmd2VB1, mmd2VT3, 3)
	a.DSLoadU8(mmd2VB2, mmd2VT3, 4)
	a.DSLoadU8(mmd2VB3, mmd2VT3, 5)

	a.VLshlrevB32(mmd2VXOff, rdna4.SImm(8), mmd2VT0)
	a.VLshlrevB32(mmd2VT1, rdna4.SImm(6), mmd2VT1)
	a.VAddNcU32(mmd2VXOff, rdna4.VReg(mmd2VXOff), mmd2VT1)

	a.SClause(3)
	a.GlobalLoadB128(mmd2VX+0, mmd2VXOff, mmd2SXAddrLo, 0)
	a.GlobalLoadB128(mmd2VX+4, mmd2VXOff, mmd2SXAddrLo, 16)
	a.GlobalLoadB128(mmd2VX+8, mmd2VXOff, mmd2SXAddrLo, 32)
	a.GlobalLoadB128(mmd2VX+12, mmd2VXOff, mmd2SXAddrLo, 48)

	a.SCmpEqU32(mmd2SFirstChunk, rdna4.SImm(0))
	a.SCBranchSCC1("skip_nxt_pref")
	a.SMovB32(mmd2SFirstChunk, rdna4.SImm(0))
	a.SCmpEqU32(mmd2SHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_nxt_pref")
	a.SMovB32(rdna4.RegExecLo, mmd2SSaveExec)
	b.emitLoadQuad(mmd2SNxtDLo, "nxt_ld_skip")
	a.VCmpGtU32(mmd2SNChunks, mmd2VC)
	a.SAndSaveExecB32(mmd2SSaveExec, rdna4.RegVccLo)
	a.Label("skip_nxt_pref")

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(mmd2VD, rdna4.VReg(mmd2VD), false)
	a.SWaitLoadCnt(0)

	a.VMovB32(mmd2VT0, rdna4.SImm(0))
	for k := range uint32(4) {
		vb := mmd2VB0 + k
		a.VAndB32(mmd2VT1, rdna4.SImm(3), vb)
		a.VBfeU32(mmd2VT2, rdna4.VReg(vb), rdna4.SImm(2), rdna4.SImm(2))
		a.VBfeU32(mmd2VT3, rdna4.VReg(vb), rdna4.SImm(4), rdna4.SImm(2))
		a.VLshrrevB32(vb, rdna4.SImm(6), vb)
		a.VCvtF32U32(mmd2VT1, rdna4.VReg(mmd2VT1))
		a.VCvtF32U32(mmd2VT2, rdna4.VReg(mmd2VT2))
		a.VCvtF32U32(mmd2VT3, rdna4.VReg(mmd2VT3))
		a.VCvtF32U32(vb, rdna4.VReg(vb))
		a.VAddF32(mmd2VT1, mmd2SNeg1, mmd2VT1)
		a.VAddF32(mmd2VT2, mmd2SNeg1, mmd2VT2)
		a.VAddF32(mmd2VT3, mmd2SNeg1, mmd2VT3)
		a.VAddF32(vb, mmd2SNeg1, vb)
		a.VFmacF32(mmd2VT0, rdna4.VReg(mmd2VT1), mmd2VX+k*4+0)
		a.VFmacF32(mmd2VT0, rdna4.VReg(mmd2VT2), mmd2VX+k*4+1)
		a.VFmacF32(mmd2VT0, rdna4.VReg(mmd2VT3), mmd2VX+k*4+2)
		a.VFmacF32(mmd2VT0, rdna4.VReg(vb), mmd2VX+k*4+3)
	}
	a.VFmacF32(mmd2VDot, rdna4.VReg(mmd2VD), mmd2VT0)

	a.VAddNcU32(mmd2VC, rdna4.SImm(8), mmd2VC)
	a.SMovB32(rdna4.RegExecLo, mmd2SSaveExec)
	a.SBranch("cloop")
	a.Label("cdone")
	a.SMovB32(rdna4.RegExecLo, mmd2SSaveExec)
}

func (b *moeMultiDownQ20Builder) emitEpilogue() {
	a := b.a
	a.Label("epilogue")
	a.VMovB32DPP(mmd2VT0, mmd2VTot, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32(mmd2VTot, rdna4.VReg(mmd2VTot), mmd2VT0)
	a.VMovB32DPP(mmd2VT0, mmd2VTot, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VAddF32(mmd2VTot, rdna4.VReg(mmd2VTot), mmd2VT0)
	a.DSSwizzleB32(mmd2VT0, mmd2VTot, 0x101F)
	a.SWaitDSCnt(0)
	a.VAddF32(mmd2VTot, rdna4.VReg(mmd2VTot), mmd2VT0)

	a.SMovB32Lit(rdna4.RegExecLo, 0x01010101)
	a.VAddNcU32(mmd2VT1, mmd2SRowWaveBase, mmd2VRQuad)
	a.VCmpGtU32(mmd2SRows, mmd2VT1)
	a.SAndSaveExecB32(mmd2SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_store")
	a.SMulI32(mmd2STmp0, 3, mmd2SRows)
	a.VAddNcU32(mmd2VT2, mmd2STmp0, mmd2VT1)
	a.VLshlrevB32(mmd2VT2, rdna4.SImm(2), mmd2VT2)
	a.GlobalLoadB32(mmd2VT3, mmd2VT2, mmd2SOutLo, 0)
	a.SWaitLoadCnt(0)
	a.VFmacF32(mmd2VTot, mmd2SShScale, mmd2VT3)
	a.GlobalStoreB32(mmd2VT2, mmd2VTot, mmd2SOutLo, 0)
	a.Label("skip_store")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}

const (
	mmd4WaveBytes uint32 = 736
	mmd4LDSLut    uint16 = 2944

	mmd4SPlanLo      = 4
	mmd4SPlanHi      = 5
	mmd4SRngLo       = 6
	mmd4SRngHi       = 7
	mmd4SHidBaseLo   = 8
	mmd4SHidBaseHi   = 9
	mmd4SOutLo       = 10
	mmd4SLutLo       = 12
	mmd4SBatchT      = 16
	mmd4SRows        = 17
	mmd4SCols        = 18
	mmd4SStartHit    = 20
	mmd4SEndHit      = 21
	mmd4SShScale     = 22
	mmd4SPlanPtrLo   = 24
	mmd4SPlanPtrHi   = 25
	mmd4SP0AddrLo    = 26
	mmd4SP0AddrHi    = 27
	mmd4SP1AddrLo    = 28
	mmd4SP1AddrHi    = 29
	mmd4SNxtP0Lo     = 30
	mmd4SNxtP0Hi     = 31
	mmd4SXAddrLo     = 32
	mmd4SXAddrHi     = 33
	mmd4SWF32        = 34
	mmd4SNxtWF32     = 35
	mmd4SH           = 36
	mmd4SSubID       = 37
	mmd4SRowWaveBase = 38
	mmd4SNb          = 39
	mmd4SRowBytes    = 40
	mmd4SNChunks     = 41
	mmd4SRemV4       = 42
	mmd4SSubBase     = 43
	mmd4SRowOffLo    = 44
	mmd4SRowOffHi    = 45
	mmd4SPair2Bytes  = 46
	mmd4SColsBytes   = 47
	mmd4SHasNext     = 48
	mmd4STmp0        = 49
	mmd4STmp1        = 50
	mmd4SSaveExec    = 51
	mmd4SSaveExec2   = 52
	mmd4SFirstChunk  = 53

	mmd4VTot0   = 0
	mmd4VTot1   = 1
	mmd4VDot    = 2
	mmd4VP0     = 4
	mmd4VPLast  = 8
	mmd4VXLo    = 12
	mmd4VXHi    = 16
	mmd4VLo     = 20
	mmd4VHi     = 24
	mmd4VLid    = 28
	mmd4VLane   = 29
	mmd4VRHalf  = 30
	mmd4VLane16 = 31
	mmd4VRHalfB = 32
	mmd4VC      = 33
	mmd4VD      = 34
	mmd4VB0     = 35
	mmd4VB1     = 36
	mmd4VB2     = 37
	mmd4VB3     = 38
	mmd4VT0     = 39
	mmd4VT1     = 40
	mmd4VT2     = 41
	mmd4VT3     = 42
	mmd4VXOff   = 43
	mmd4VLdOff0 = 44
	mmd4VLdOff1 = 45
	mmd4VSmWr0  = 46
	mmd4VSmWr1  = 47
)

type moeMultiDownIQ4NLBuilder struct {
	a *rdna4.Asm
}

// BuildMoEMultiDownV2IQ4NLRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Multi-Expert Down+Accum kernel for IQ4_NL weights (T=1 & MTP decode).
func BuildMoEMultiDownV2IQ4NLRawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_MultiDownAccumV2_%d", gguf.TypeIQ4_NL)
	b := &moeMultiDownIQ4NLBuilder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitHitLoop()
	b.emitEpilogue()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEMultiDownV2IQ4NLRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     48,
		SGPRCount:     64,
		LDSBytes:      3008,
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

func (b *moeMultiDownIQ4NLBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mmd4VLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mmd4SPlanLo, 0, 0x00)
	a.SLoadB128(mmd4SHidBaseLo, 0, 0x10)
	a.SLoadB128(mmd4SLutLo, 0, 0x20)
	a.SLoadB128(mmd4SBatchT, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(3, mmd4SBatchT)
	a.SCBranchSCC1("early_exit")

	a.VCmpGtU32(rdna4.SImm(16), mmd4VLid)
	a.SAndSaveExecB32(mmd4SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_lut")
	a.GlobalLoadI8(mmd4VT0, mmd4VLid, mmd4SLutLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32I32(mmd4VT0, rdna4.VReg(mmd4VT0))
	a.VLshlrevB32(mmd4VT1, rdna4.SImm(2), mmd4VLid)
	a.DSStoreB32(mmd4VT1, mmd4VT0, mmd4LDSLut)
	a.Label("skip_lut")
	a.SMovB32(rdna4.RegExecLo, mmd4SSaveExec)

	a.SLshlB32(mmd4STmp0, 3, rdna4.SImm(4))
	a.SAddCoU32(mmd4SPlanPtrLo, mmd4SRngLo, mmd4STmp0)
	a.SAddCoCiU32(mmd4SPlanPtrHi, mmd4SRngHi, rdna4.SImm(0))
	a.SLoadB128(mmd4SStartHit, mmd4SPlanPtrLo, 0)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VLshrrevB32(mmd4VT0, rdna4.SImm(5), mmd4VLid)
	a.VReadLaneB32(mmd4SSubID, mmd4VT0, rdna4.SImm(0))
	a.VAndB32(mmd4VLane, rdna4.SImm(31), mmd4VLid)
	a.VLshrrevB32(mmd4VRHalf, rdna4.SImm(4), mmd4VLane)
	a.VAndB32(mmd4VLane16, rdna4.SImm(15), mmd4VLane)

	a.SLshlB32(mmd4SRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(mmd4STmp0, mmd4SSubID, rdna4.SImm(2))
	a.SAddCoU32(mmd4SRowWaveBase, mmd4SRowWaveBase, mmd4STmp0)
	a.SCmpGeU32(mmd4SRowWaveBase, mmd4SRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(mmd4SNb, mmd4SCols, rdna4.SImm(5))
	a.SMulI32Lit(mmd4SRowBytes, mmd4SNb, 18)
	a.SLshlB32(mmd4SNChunks, mmd4SNb, rdna4.SImm(2))
	a.SMulI32Lit(mmd4SSubBase, mmd4SSubID, mmd4WaveBytes)
	a.SLshlB32(mmd4SPair2Bytes, mmd4SRowBytes, rdna4.SImm(1))
	a.SLshlB32(mmd4SColsBytes, mmd4SCols, rdna4.SImm(2))

	a.SLshrB32(mmd4STmp0, mmd4SRowBytes, rdna4.SImm(3))
	a.SSubCoU32(mmd4SRemV4, mmd4STmp0, rdna4.SImm(32))
	a.SCmpGeU32(mmd4STmp0, rdna4.SImm(32))
	a.SCSelectB32(mmd4SRemV4, mmd4SRemV4, rdna4.SImm(0))

	a.SMulI32(mmd4SRowOffLo, mmd4SRowWaveBase, mmd4SRowBytes)
	a.SMulHiU32(mmd4SRowOffHi, mmd4SRowWaveBase, mmd4SRowBytes)

	a.VLshlrevB32(mmd4VLdOff0, rdna4.SImm(4), mmd4VLane)
	a.VAddNcU32Lit(mmd4VLdOff1, 512, mmd4VLdOff0)
	a.VAddNcU32(mmd4VSmWr0, mmd4SSubBase, mmd4VLdOff0)
	a.VAddNcU32(mmd4VSmWr1, mmd4SSubBase, mmd4VLdOff1)
	a.VMulLoU32(mmd4VRHalfB, rdna4.VReg(mmd4VRHalf), mmd4SRowBytes)
	a.VAddNcU32(mmd4VRHalfB, mmd4SSubBase, mmd4VRHalfB)

	a.VCmpGtU32(mmd4SRemV4, mmd4VLane)
	a.SMovB32(mmd4SSaveExec2, rdna4.RegVccLo)
	a.VMovB32(mmd4VTot0, rdna4.SImm(0))
	a.VMovB32(mmd4VTot1, rdna4.SImm(0))
}

func (b *moeMultiDownIQ4NLBuilder) emitLoadPair(sAddrLo uint32, tag string) {
	a := b.a
	a.GlobalLoadB128Ex(mmd4VP0, mmd4VLdOff0, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mmd4SSaveExec, mmd4SSaveExec2)
	a.SCBranchExecZ(tag)
	a.GlobalLoadB128Ex(mmd4VPLast, mmd4VLdOff1, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mmd4SSaveExec)
}

func (b *moeMultiDownIQ4NLBuilder) emitCommitPair(tag string) {
	a := b.a
	a.DSStoreB128(mmd4VSmWr0, mmd4VP0, 0)
	a.SAndSaveExecB32(mmd4SSaveExec, mmd4SSaveExec2)
	a.SCBranchExecZ(tag)
	a.DSStoreB128(mmd4VSmWr1, mmd4VPLast, 0)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mmd4SSaveExec)
	a.SWaitDSCnt(0)
}

func (b *moeMultiDownIQ4NLBuilder) emitEvalHalf(tag string, vTotDst uint32, prefPair1 bool) {
	a := b.a
	a.VMovB32(mmd4VDot, rdna4.SImm(0))
	a.VMovB32(mmd4VC, rdna4.VReg(mmd4VLane16))
	a.SMovB32(mmd4SFirstChunk, rdna4.SImm(1))

	a.Label(tag + "_cloop")
	a.VCmpGtU32(mmd4SNChunks, mmd4VC)
	a.SAndSaveExecB32(mmd4SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(tag + "_cdone")

	a.VLshrrevB32(mmd4VT0, rdna4.SImm(2), mmd4VC)
	a.VAndB32(mmd4VT1, rdna4.SImm(3), mmd4VC)
	a.VMadU32U24Lit(mmd4VT2, rdna4.VReg(mmd4VT0), 18, rdna4.VReg(mmd4VRHalfB))
	a.VLshlrevB32(mmd4VT3, rdna4.SImm(2), mmd4VT1)
	a.VAddNcU32(mmd4VT3, rdna4.VReg(mmd4VT2), mmd4VT3)

	a.SClause(4)
	a.DSLoadU16(mmd4VD, mmd4VT2, 0)
	a.DSLoadU8(mmd4VB0, mmd4VT3, 2)
	a.DSLoadU8(mmd4VB1, mmd4VT3, 3)
	a.DSLoadU8(mmd4VB2, mmd4VT3, 4)
	a.DSLoadU8(mmd4VB3, mmd4VT3, 5)

	a.VLshlrevB32(mmd4VXOff, rdna4.SImm(7), mmd4VT0)
	a.VLshlrevB32(mmd4VT1, rdna4.SImm(4), mmd4VT1)
	a.VAddNcU32(mmd4VXOff, rdna4.VReg(mmd4VXOff), mmd4VT1)

	a.SClause(1)
	a.GlobalLoadB128(mmd4VXLo, mmd4VXOff, mmd4SXAddrLo, 0)
	a.GlobalLoadB128(mmd4VXHi, mmd4VXOff, mmd4SXAddrLo, 64)

	a.SCmpEqU32(mmd4SFirstChunk, rdna4.SImm(0))
	a.SCBranchSCC1(tag + "_skip_pref")
	a.SMovB32(mmd4SFirstChunk, rdna4.SImm(0))
	if prefPair1 {
		a.SAddCoU32(mmd4STmp0, mmd4SRowWaveBase, rdna4.SImm(2))
		a.SCmpLtU32(mmd4STmp0, mmd4SRows)
		a.SCBranchSCC0(tag + "_skip_pref")
		a.SMovB32(rdna4.RegExecLo, mmd4SSaveExec)
		b.emitLoadPair(mmd4SP1AddrLo, tag+"_p1_ld")
		a.VCmpGtU32(mmd4SNChunks, mmd4VC)
		a.SAndSaveExecB32(mmd4SSaveExec, rdna4.RegVccLo)
	} else {
		a.SCmpEqU32(mmd4SHasNext, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_skip_pref")
		a.SMovB32(rdna4.RegExecLo, mmd4SSaveExec)
		b.emitLoadPair(mmd4SNxtP0Lo, tag+"_nxt_ld")
		a.VCmpGtU32(mmd4SNChunks, mmd4VC)
		a.SAndSaveExecB32(mmd4SSaveExec, rdna4.RegVccLo)
	}
	a.Label(tag + "_skip_pref")

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(mmd4VD, rdna4.VReg(mmd4VD), false)
	for k := range uint32(4) {
		a.VAndB32(mmd4VT0, rdna4.SImm(15), mmd4VB0+k)
		a.VLshlrevB32(mmd4VT0, rdna4.SImm(2), mmd4VT0)
		a.VLshrrevB32(mmd4VT1, rdna4.SImm(4), mmd4VB0+k)
		a.VLshlrevB32(mmd4VT1, rdna4.SImm(2), mmd4VT1)
		a.DSLoadB32(mmd4VLo+k, mmd4VT0, mmd4LDSLut)
		a.DSLoadB32(mmd4VHi+k, mmd4VT1, mmd4LDSLut)
	}
	a.SWaitLoadCntDSCnt(0, 0)

	a.VMulF32(mmd4VT0, rdna4.VReg(mmd4VLo+0), mmd4VXLo+0)
	a.VMulF32(mmd4VT1, rdna4.VReg(mmd4VHi+0), mmd4VXHi+0)
	for k := uint32(1); k < 4; k++ {
		a.VFmacF32(mmd4VT0, rdna4.VReg(mmd4VLo+k), mmd4VXLo+k)
		a.VFmacF32(mmd4VT1, rdna4.VReg(mmd4VHi+k), mmd4VXHi+k)
	}
	a.VAddF32(mmd4VT0, rdna4.VReg(mmd4VT0), mmd4VT1)
	a.VFmacF32(mmd4VDot, rdna4.VReg(mmd4VD), mmd4VT0)

	a.VAddNcU32(mmd4VC, rdna4.SImm(16), mmd4VC)
	a.SMovB32(rdna4.RegExecLo, mmd4SSaveExec)
	a.SBranch(tag + "_cloop")
	a.Label(tag + "_cdone")
	a.SMovB32(rdna4.RegExecLo, mmd4SSaveExec)

	a.VFmacF32(vTotDst, mmd4SWF32, mmd4VDot)
}

func (b *moeMultiDownIQ4NLBuilder) emitHitLoop() {
	a := b.a
	a.SMovB32(mmd4SH, mmd4SStartHit)
	a.SCmpLtU32(mmd4SH, mmd4SEndHit)
	a.SCBranchSCC0("epilogue")

	a.SLshlB32(mmd4STmp0, mmd4SH, rdna4.SImm(5))
	a.SAddCoU32(mmd4SPlanPtrLo, mmd4SPlanLo, mmd4STmp0)
	a.SAddCoCiU32(mmd4SPlanPtrHi, mmd4SPlanHi, rdna4.SImm(0))
	a.SLoadB64(mmd4SP0AddrLo, mmd4SPlanPtrLo, 0x10)
	a.SLoadB32(mmd4SWF32, mmd4SPlanPtrLo, 0x18)
	a.SWaitKMCnt(0)
	a.SAddCoU32(mmd4SP0AddrLo, mmd4SP0AddrLo, mmd4SRowOffLo)
	a.SAddCoCiU32(mmd4SP0AddrHi, mmd4SP0AddrHi, mmd4SRowOffHi)
	b.emitLoadPair(mmd4SP0AddrLo, "prol_ld_skip")

	a.Label("h_loop")
	a.SMulI32(mmd4STmp0, mmd4SH, mmd4SColsBytes)
	a.SMulHiU32(mmd4STmp1, mmd4SH, mmd4SColsBytes)
	a.SAddCoU32(mmd4SXAddrLo, mmd4SHidBaseLo, mmd4STmp0)
	a.SAddCoCiU32(mmd4SXAddrHi, mmd4SHidBaseHi, mmd4STmp1)

	a.SAddCoU32(mmd4SP1AddrLo, mmd4SP0AddrLo, mmd4SPair2Bytes)
	a.SAddCoCiU32(mmd4SP1AddrHi, mmd4SP0AddrHi, rdna4.SImm(0))

	a.SAddCoU32(mmd4SH, mmd4SH, rdna4.SImm(1))
	a.SCmpLtU32(mmd4SH, mmd4SEndHit)
	a.SCSelectB32(mmd4SHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("no_nxt_plan")
	a.SAddCoU32(mmd4SPlanPtrLo, mmd4SPlanPtrLo, rdna4.SImm(32))
	a.SAddCoCiU32(mmd4SPlanPtrHi, mmd4SPlanPtrHi, rdna4.SImm(0))
	a.SLoadB64(mmd4SNxtP0Lo, mmd4SPlanPtrLo, 0x10)
	a.SLoadB32(mmd4SNxtWF32, mmd4SPlanPtrLo, 0x18)
	a.Label("no_nxt_plan")

	a.SWaitLoadCnt(0)
	b.emitCommitPair("p0_st_skip")
	b.emitEvalHalf("p0", mmd4VTot0, true)

	a.SCmpEqU32(mmd4SHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("nxt_plan_ready")
	a.SWaitKMCnt(0)
	a.SAddCoU32(mmd4SNxtP0Lo, mmd4SNxtP0Lo, mmd4SRowOffLo)
	a.SAddCoCiU32(mmd4SNxtP0Hi, mmd4SNxtP0Hi, mmd4SRowOffHi)
	a.Label("nxt_plan_ready")

	a.SWaitLoadCnt(0)
	b.emitCommitPair("p1_st_skip")
	b.emitEvalHalf("p1", mmd4VTot1, false)

	a.SCmpEqU32(mmd4SHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(mmd4SP0AddrLo, mmd4SNxtP0Lo)
	a.SMovB32(mmd4SP0AddrHi, mmd4SNxtP0Hi)
	a.SMovB32(mmd4SWF32, mmd4SNxtWF32)
	a.SBranch("h_loop")
}

func (b *moeMultiDownIQ4NLBuilder) emitEpilogue() {
	a := b.a
	a.Label("epilogue")
	for pairIdx := range uint32(2) {
		vT := uint32(mmd4VTot0)
		if pairIdx == 1 {
			vT = mmd4VTot1
		}
		a.VMovB32DPP(mmd4VT0, vT, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(vT, rdna4.VReg(vT), mmd4VT0)
		a.VMovB32DPP(mmd4VT0, vT, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(vT, rdna4.VReg(vT), mmd4VT0)
		a.DSSwizzleB32(mmd4VT0, vT, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(vT, rdna4.VReg(vT), mmd4VT0)
		a.DSSwizzleB32(mmd4VT0, vT, 0x201F)
		a.SWaitDSCnt(0)
		a.VAddF32(vT, rdna4.VReg(vT), mmd4VT0)

		a.SMovB32Lit(rdna4.RegExecLo, 0x00010001)
		a.SAddCoU32(mmd4STmp1, mmd4SRowWaveBase, rdna4.SImm(pairIdx*2))
		a.VAddNcU32(mmd4VT1, mmd4STmp1, mmd4VRHalf)
		a.VCmpGtU32(mmd4SRows, mmd4VT1)
		a.SAndSaveExecB32(mmd4SSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_st_%d", pairIdx))
		a.SMulI32(mmd4STmp0, 3, mmd4SRows)
		a.VAddNcU32(mmd4VT2, mmd4STmp0, mmd4VT1)
		a.VLshlrevB32(mmd4VT2, rdna4.SImm(2), mmd4VT2)
		a.GlobalLoadB32(mmd4VT3, mmd4VT2, mmd4SOutLo, 0)
		a.SWaitLoadCnt(0)
		a.VFmacF32(vT, mmd4SShScale, mmd4VT3)
		a.GlobalStoreB32(mmd4VT2, vT, mmd4SOutLo, 0)
		a.Label(fmt.Sprintf("skip_st_%d", pairIdx))
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}
