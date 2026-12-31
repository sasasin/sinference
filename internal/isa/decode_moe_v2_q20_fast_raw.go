package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mq2fWaveBytes uint32 = 736
	mq2fLDSLut    uint16 = 2944

	mq2fSPlanLo      = 4
	mq2fSPlanHi      = 5
	mq2fSRngLo       = 6
	mq2fSHidBaseLo   = 8
	mq2fSHidBaseHi   = 9
	mq2fSOutLo       = 10
	mq2fSLutLo       = 12
	mq2fSTotHits     = 16
	mq2fSRows        = 17
	mq2fSCols        = 18
	mq2fSPlanPtrLo   = 20
	mq2fSPlanPtrHi   = 21
	mq2fSTmp0        = 22
	mq2fSTmp1        = 23
	mq2fSDAddrLo     = 24
	mq2fSDAddrHi     = 25
	mq2fSQuadBytes   = 26
	mq2fSHasNextQuad = 27
	mq2fSCount       = 28
	mq2fSSubID       = 29
	mq2fSRowWaveBase = 30
	mq2fSNb          = 31
	mq2fSRowBytes    = 32
	mq2fSNChunks     = 33
	mq2fSRemV4       = 34
	mq2fSSubBase     = 35
	mq2fSHid0        = 36
	mq2fSXTok0       = 40
	mq2fSSaveExec    = 48
	mq2fSSaveExec2   = 49
	mq2fSQuadIdx     = 50
	mq2fSRowBase     = 51
	mq2fSNeg1        = 52

	mq2fVAcc    = 0
	mq2fVP0     = 4
	mq2fVPLast  = 8
	mq2fVW      = 12
	mq2fVX0     = 28
	mq2fVLid    = 44
	mq2fVLane   = 45
	mq2fVRQuad  = 46
	mq2fVLane8  = 47
	mq2fVRQuadB = 48
	mq2fVC      = 49
	mq2fVD      = 50
	mq2fVB0     = 51
	mq2fVB1     = 52
	mq2fVB2     = 53
	mq2fVB3     = 54
	mq2fVT0     = 55
	mq2fVT1     = 56
	mq2fVT2     = 57
	mq2fVT3     = 58
	mq2fVXOff   = 59
	mq2fVLdOff0 = 60
	mq2fVLdOff1 = 61
	mq2fVSmWr0  = 62
	mq2fVSmWr1  = 63
	mq2fVX1     = 64
)

type moeQ20FastBuilder struct {
	a            *rdna4.Asm
	quadsPerWave uint32
	valuUnpack   bool
	wgShift      uint32
	subShift     uint32
}

// BuildMoEUniqDownV2Q20FastRawSpec emits a multi-quad (16R/32R/64R) pure-Go RDNA4
// Unique MoE Down kernel for Q2_0 weights with ping-pong X[0..3] double-buffering
// (80 VGPRs <= 96 -> W/SM=16) and continuous cross-quad weight prefetching.
// When valuUnpack=true, drops the LDS LUT and initial SBarrier completely (2,944 B LDS!).
func BuildMoEUniqDownV2Q20FastRawSpec(quadsPerWave uint32, valuUnpack bool) rdna4.KernelSpec {
	suf := ""
	if valuUnpack {
		suf = "_VU"
	}
	name := fmt.Sprintf("MoE_UniqDownV2_%d_%dR%s", gguf.TypeQ2_0, quadsPerWave*16, suf)
	ldsBytes := uint32(3008)
	if valuUnpack {
		ldsBytes = 2944
	}
	wgShift := uint32(4)
	subShift := uint32(2)
	switch quadsPerWave {
	case 2:
		wgShift = 5
		subShift = 3
	case 4:
		wgShift = 6
		subShift = 4
	}

	b := &moeQ20FastBuilder{
		a:            rdna4.NewAsm(),
		quadsPerWave: quadsPerWave,
		valuUnpack:   valuUnpack,
		wgShift:      wgShift,
		subShift:     subShift,
	}
	b.emitPrologue()
	b.emitQuadLoop()

	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2Q20FastRawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     80,
		SGPRCount:     64,
		LDSBytes:      ldsBytes,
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

func (b *moeQ20FastBuilder) emitQ2F16(dst, qReg uint32) {
	a := b.a
	a.VCmpEqU32(rdna4.SImm(0), qReg)
	a.VMovB32Lit(mq2fVT2, 0xBC00)
	a.VCndMaskB32E64(dst, rdna4.SImm(0), rdna4.VReg(mq2fVT2), rdna4.RegVccLo)
	a.VCmpEqU32(rdna4.SImm(2), qReg)
	a.VMovB32Lit(mq2fVT2, 0x3C00)
	a.VMovB32Lit(mq2fVT3, 0x4000)
	a.VCndMaskB32E64(mq2fVT2, rdna4.VReg(mq2fVT3), rdna4.VReg(mq2fVT2), rdna4.RegVccLo)
	a.VCmpGtU32(rdna4.SImm(2), qReg)
	a.VCndMaskB32E64(dst, rdna4.VReg(mq2fVT2), rdna4.VReg(dst), rdna4.RegVccLo)
}

func (b *moeQ20FastBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mq2fVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mq2fSPlanLo, 0, 0x00)
	a.SLoadB128(mq2fSHidBaseLo, 0, 0x10)
	a.SLoadB128(mq2fSLutLo, 0, 0x20)
	a.SLoadB128(mq2fSTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mq2fSTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(mq2fSTotHits, mq2fSRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mq2fSTotHits)
	a.SCBranchSCC1("early_exit")

	if !b.valuUnpack {
		a.VCmpGtU32(rdna4.SImm(16), mq2fVLid)
		a.SAndSaveExecB32(mq2fSSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("skip_q2lut")
		a.VAndB32(mq2fVT0, rdna4.SImm(3), mq2fVLid)
		b.emitQ2F16(mq2fVB0, mq2fVT0)
		a.VLshrrevB32(mq2fVT1, rdna4.SImm(2), mq2fVLid)
		b.emitQ2F16(mq2fVB1, mq2fVT1)
		a.VLshlOrB32(mq2fVB0, rdna4.VReg(mq2fVB1), rdna4.SImm(16), rdna4.VReg(mq2fVB0))
		a.VLshlrevB32(mq2fVT0, rdna4.SImm(2), mq2fVLid)
		a.DSStoreB32(mq2fVT0, mq2fVB0, mq2fLDSLut)
		a.Label("skip_q2lut")
		a.SMovB32(rdna4.RegExecLo, mq2fSSaveExec)
	}

	a.SLshlB32(mq2fSTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(mq2fSPlanPtrLo, mq2fSPlanLo, mq2fSTmp0)
	a.SAddCoCiU32(mq2fSPlanPtrHi, mq2fSPlanHi, rdna4.SImm(0))
	a.SLoadB64(mq2fSDAddrLo, mq2fSPlanPtrLo, 0x10)
	a.SLoadB32(mq2fSCount, mq2fSPlanPtrLo, 0x18)
	a.SLoadB128(mq2fSHid0, mq2fSPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	if !b.valuUnpack {
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	a.VLshrrevB32(mq2fVT0, rdna4.SImm(5), mq2fVLid)
	a.VReadLaneB32(mq2fSSubID, mq2fVT0, rdna4.SImm(0))
	a.VAndB32(mq2fVLane, rdna4.SImm(31), mq2fVLid)
	a.VLshrrevB32(mq2fVRQuad, rdna4.SImm(3), mq2fVLane)
	a.VAndB32(mq2fVLane8, rdna4.SImm(7), mq2fVLane)

	a.SLshlB32(mq2fSRowWaveBase, 2, rdna4.SImm(b.wgShift))
	a.SLshlB32(mq2fSTmp0, mq2fSSubID, rdna4.SImm(b.subShift))
	a.SAddCoU32(mq2fSRowWaveBase, mq2fSRowWaveBase, mq2fSTmp0)
	a.SCmpGeU32(mq2fSRowWaveBase, mq2fSRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(mq2fSNb, mq2fSCols, rdna4.SImm(6))
	a.SMulI32Lit(mq2fSRowBytes, mq2fSNb, 18)
	a.SLshlB32(mq2fSQuadBytes, mq2fSRowBytes, rdna4.SImm(2))
	a.SLshlB32(mq2fSNChunks, mq2fSNb, rdna4.SImm(2))
	a.SMulI32Lit(mq2fSSubBase, mq2fSSubID, mq2fWaveBytes)
	a.SMovB32Lit(mq2fSNeg1, 0xBF800000)

	a.SLshrB32(mq2fSTmp0, mq2fSRowBytes, rdna4.SImm(2))
	a.SSubCoU32(mq2fSRemV4, mq2fSTmp0, rdna4.SImm(32))
	a.SCmpGeU32(mq2fSTmp0, rdna4.SImm(32))
	a.SCSelectB32(mq2fSRemV4, mq2fSRemV4, rdna4.SImm(0))

	a.SLshlB32(mq2fSTmp1, mq2fSCols, rdna4.SImm(2))
	for k := range uint32(4) {
		a.SMulI32(mq2fSTmp0, mq2fSHid0+k, mq2fSTmp1)
		a.SMulHiU32(mq2fSSaveExec, mq2fSHid0+k, mq2fSTmp1)
		a.SAddCoU32(mq2fSXTok0+k*2, mq2fSHidBaseLo, mq2fSTmp0)
		a.SAddCoCiU32(mq2fSXTok0+k*2+1, mq2fSHidBaseHi, mq2fSSaveExec)
	}

	a.SMulI32(mq2fSTmp0, mq2fSRowWaveBase, mq2fSRowBytes)
	a.SMulHiU32(mq2fSTmp1, mq2fSRowWaveBase, mq2fSRowBytes)
	a.SAddCoU32(mq2fSDAddrLo, mq2fSDAddrLo, mq2fSTmp0)
	a.SAddCoCiU32(mq2fSDAddrHi, mq2fSDAddrHi, mq2fSTmp1)

	a.VLshlrevB32(mq2fVLdOff0, rdna4.SImm(4), mq2fVLane)
	a.VAddNcU32Lit(mq2fVLdOff1, 512, mq2fVLdOff0)
	a.VAddNcU32(mq2fVSmWr0, mq2fSSubBase, mq2fVLdOff0)
	a.VAddNcU32(mq2fVSmWr1, mq2fSSubBase, mq2fVLdOff1)
	a.VMulLoU32(mq2fVRQuadB, rdna4.VReg(mq2fVRQuad), mq2fSRowBytes)
	a.VAddNcU32(mq2fVRQuadB, mq2fSSubBase, mq2fVRQuadB)

	a.VCmpGtU32(mq2fSRemV4, mq2fVLane)
	a.SMovB32(mq2fSSaveExec2, rdna4.RegVccLo)
}

func (b *moeQ20FastBuilder) emitLoadQuad(tag string) {
	a := b.a
	a.GlobalLoadB128Ex(mq2fVP0, mq2fVLdOff0, mq2fSDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mq2fSSaveExec, mq2fSSaveExec2)
	a.SCBranchExecZ(tag)
	a.GlobalLoadB128Ex(mq2fVPLast, mq2fVLdOff1, mq2fSDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mq2fSSaveExec)
}

func (b *moeQ20FastBuilder) emitCommitQuad(tag string) {
	a := b.a
	a.DSStoreB128(mq2fVSmWr0, mq2fVP0, 0)
	a.SAndSaveExecB32(mq2fSSaveExec, mq2fSSaveExec2)
	a.SCBranchExecZ(tag)
	a.DSStoreB128(mq2fVSmWr1, mq2fVPLast, 0)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mq2fSSaveExec)
	a.SWaitDSCnt(0)
}

func (b *moeQ20FastBuilder) emitDotQ2(t, vXSrc uint32) {
	a := b.a
	if b.valuUnpack {
		a.VDualMulF32(mq2fVT0, rdna4.VReg(mq2fVW+0), vXSrc+0, mq2fVT1, rdna4.VReg(mq2fVW+1), vXSrc+1)
		for i := uint32(2); i < 16; i += 2 {
			a.VDualFmacF32(mq2fVT0, rdna4.VReg(mq2fVW+i), vXSrc+i, mq2fVT1, rdna4.VReg(mq2fVW+i+1), vXSrc+i+1)
		}
	} else {
		a.VMovB32(mq2fVT0, rdna4.SImm(0))
		a.VMovB32(mq2fVT1, rdna4.SImm(0))
		for p := range uint32(8) {
			a.VFmaMixF32Lo16(mq2fVT0, rdna4.VReg(mq2fVW+8+p), rdna4.VReg(vXSrc+p*2+0), rdna4.VReg(mq2fVT0))
			a.VFmaMixF32Hi16(mq2fVT1, rdna4.VReg(mq2fVW+8+p), rdna4.VReg(vXSrc+p*2+1), rdna4.VReg(mq2fVT1))
		}
	}
	a.VAddF32(mq2fVT0, rdna4.VReg(mq2fVT0), mq2fVT1)
	a.VFmacF32(mq2fVAcc+t, rdna4.VReg(mq2fVD), mq2fVT0)
}

func (b *moeQ20FastBuilder) emitQuadLoop() {
	a := b.a
	a.SMovB32(mq2fSQuadIdx, rdna4.SImm(0))
	a.SMovB32(mq2fSRowBase, mq2fSRowWaveBase)
	b.emitLoadQuad("q0_ld_skip")

	a.Label("quad_loop")
	a.SWaitLoadCnt(0)
	b.emitCommitQuad("q_st_skip")

	for k := range uint32(4) {
		a.VMovB32(mq2fVAcc+k, rdna4.SImm(0))
	}

	b.emitChunkLoop()
	b.emitPrefetchNextQuad()
	b.emitReduceStore()

	a.SAddCoU32(mq2fSRowBase, mq2fSRowBase, rdna4.SImm(4))
	a.SCmpEqU32(mq2fSHasNextQuad, rdna4.SImm(1))
	a.SCBranchSCC1("quad_loop")
}

func (b *moeQ20FastBuilder) emitChunkLoop() {
	a := b.a
	a.VMovB32(mq2fVC, rdna4.VReg(mq2fVLane8))
	a.Label("q2_cloop")
	a.VCmpGtU32(mq2fSNChunks, mq2fVC)
	a.SAndSaveExecB32(mq2fSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("q2_cdone")

	a.VLshrrevB32(mq2fVT0, rdna4.SImm(2), mq2fVC)
	a.VAndB32(mq2fVT1, rdna4.SImm(3), mq2fVC)
	a.VMadU32U24Lit(mq2fVT2, rdna4.VReg(mq2fVT0), 18, rdna4.VReg(mq2fVRQuadB))
	a.VLshlrevB32(mq2fVT3, rdna4.SImm(2), mq2fVT1)
	a.VAddNcU32(mq2fVT3, rdna4.VReg(mq2fVT2), mq2fVT3)

	a.SClause(4)
	a.DSLoadU16(mq2fVD, mq2fVT2, 0)
	a.DSLoadU8(mq2fVB0, mq2fVT3, 2)
	a.DSLoadU8(mq2fVB1, mq2fVT3, 3)
	a.DSLoadU8(mq2fVB2, mq2fVT3, 4)
	a.DSLoadU8(mq2fVB3, mq2fVT3, 5)

	a.VLshlrevB32(mq2fVXOff, rdna4.SImm(8), mq2fVT0)
	a.VLshlrevB32(mq2fVT1, rdna4.SImm(6), mq2fVT1)
	a.VAddNcU32(mq2fVXOff, rdna4.VReg(mq2fVXOff), mq2fVT1)

	a.SClause(3)
	a.GlobalLoadB128(mq2fVX0+0, mq2fVXOff, mq2fSXTok0, 0)
	a.GlobalLoadB128(mq2fVX0+4, mq2fVXOff, mq2fSXTok0, 16)
	a.GlobalLoadB128(mq2fVX0+8, mq2fVXOff, mq2fSXTok0, 32)
	a.GlobalLoadB128(mq2fVX0+12, mq2fVXOff, mq2fSXTok0, 48)
	a.SCmpLtU32(mq2fSCount, rdna4.SImm(2))
	a.SCBranchSCC1("q2_no_x1")
	a.SClause(3)
	a.GlobalLoadB128(mq2fVX1+0, mq2fVXOff, mq2fSXTok0+2, 0)
	a.GlobalLoadB128(mq2fVX1+4, mq2fVXOff, mq2fSXTok0+2, 16)
	a.GlobalLoadB128(mq2fVX1+8, mq2fVXOff, mq2fSXTok0+2, 32)
	a.GlobalLoadB128(mq2fVX1+12, mq2fVXOff, mq2fSXTok0+2, 48)
	a.Label("q2_no_x1")

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(mq2fVD, rdna4.VReg(mq2fVD), false)
	b.emitUnpackWeights()
	b.emitTokenDots()

	a.VAddNcU32(mq2fVC, rdna4.SImm(8), mq2fVC)
	a.SMovB32(rdna4.RegExecLo, mq2fSSaveExec)
	a.SBranch("q2_cloop")
	a.Label("q2_cdone")
	a.SMovB32(rdna4.RegExecLo, mq2fSSaveExec)
}

func (b *moeQ20FastBuilder) emitUnpackWeights() {
	a := b.a
	if b.valuUnpack {
		for k := range uint32(4) {
			vb := mq2fVB0 + k
			a.VAndB32(mq2fVT0, rdna4.SImm(3), vb)
			a.VBfeU32(mq2fVT1, rdna4.VReg(vb), rdna4.SImm(2), rdna4.SImm(2))
			a.VBfeU32(mq2fVT2, rdna4.VReg(vb), rdna4.SImm(4), rdna4.SImm(2))
			a.VLshrrevB32(mq2fVT3, rdna4.SImm(6), vb)
			a.VCvtF32U32(mq2fVW+k*4+0, rdna4.VReg(mq2fVT0))
			a.VCvtF32U32(mq2fVW+k*4+1, rdna4.VReg(mq2fVT1))
			a.VCvtF32U32(mq2fVW+k*4+2, rdna4.VReg(mq2fVT2))
			a.VCvtF32U32(mq2fVW+k*4+3, rdna4.VReg(mq2fVT3))
			a.VAddF32(mq2fVW+k*4+0, mq2fSNeg1, mq2fVW+k*4+0)
			a.VAddF32(mq2fVW+k*4+1, mq2fSNeg1, mq2fVW+k*4+1)
			a.VAddF32(mq2fVW+k*4+2, mq2fSNeg1, mq2fVW+k*4+2)
			a.VAddF32(mq2fVW+k*4+3, mq2fSNeg1, mq2fVW+k*4+3)
		}
		return
	}
	for k := range uint32(4) {
		a.VAndB32(mq2fVT0, rdna4.SImm(15), mq2fVB0+k)
		a.VLshlrevB32(mq2fVT0, rdna4.SImm(2), mq2fVT0)
		a.VLshrrevB32(mq2fVT1, rdna4.SImm(4), mq2fVB0+k)
		a.VLshlrevB32(mq2fVT1, rdna4.SImm(2), mq2fVT1)
		a.DSLoadB32(mq2fVW+8+k*2+0, mq2fVT0, mq2fLDSLut)
		a.DSLoadB32(mq2fVW+8+k*2+1, mq2fVT1, mq2fLDSLut)
	}
	a.SWaitDSCnt(0)
}

func (b *moeQ20FastBuilder) emitTokenDots() {
	a := b.a
	a.SCmpLtU32(mq2fSCount, rdna4.SImm(2))
	a.SCBranchSCC1("q2_wait_x0")
	a.SWaitLoadCnt(4)
	b.emitDotQ2(0, mq2fVX0)
	a.SWaitLoadCnt(0)
	a.SCmpLtU32(mq2fSCount, rdna4.SImm(3))
	a.SCBranchSCC1("q2_t1_only")
	a.SClause(3)
	a.GlobalLoadB128(mq2fVX0+0, mq2fVXOff, mq2fSXTok0+4, 0)
	a.GlobalLoadB128(mq2fVX0+4, mq2fVXOff, mq2fSXTok0+4, 16)
	a.GlobalLoadB128(mq2fVX0+8, mq2fVXOff, mq2fSXTok0+4, 32)
	a.GlobalLoadB128(mq2fVX0+12, mq2fVXOff, mq2fSXTok0+4, 48)
	b.emitDotQ2(1, mq2fVX1)
	a.SWaitLoadCnt(0)
	a.SCmpLtU32(mq2fSCount, rdna4.SImm(4))
	a.SCBranchSCC1("q2_t2_only")
	a.SClause(3)
	a.GlobalLoadB128(mq2fVX1+0, mq2fVXOff, mq2fSXTok0+6, 0)
	a.GlobalLoadB128(mq2fVX1+4, mq2fVXOff, mq2fSXTok0+6, 16)
	a.GlobalLoadB128(mq2fVX1+8, mq2fVXOff, mq2fSXTok0+6, 32)
	a.GlobalLoadB128(mq2fVX1+12, mq2fVXOff, mq2fSXTok0+6, 48)
	b.emitDotQ2(2, mq2fVX0)
	a.SWaitLoadCnt(0)
	b.emitDotQ2(3, mq2fVX1)
	a.SBranch("q2_tdone")

	a.Label("q2_wait_x0")
	a.SWaitLoadCnt(0)
	b.emitDotQ2(0, mq2fVX0)
	a.SBranch("q2_tdone")
	a.Label("q2_t1_only")
	b.emitDotQ2(1, mq2fVX1)
	a.SBranch("q2_tdone")
	a.Label("q2_t2_only")
	b.emitDotQ2(2, mq2fVX0)
	a.Label("q2_tdone")
}

func (b *moeQ20FastBuilder) emitPrefetchNextQuad() {
	a := b.a
	a.SMovB32(mq2fSHasNextQuad, rdna4.SImm(0))
	a.SAddCoU32(mq2fSQuadIdx, mq2fSQuadIdx, rdna4.SImm(1))
	a.SCmpLtU32(mq2fSQuadIdx, rdna4.SImm(b.quadsPerWave))
	a.SCBranchSCC0("q2_skip_nxt_pref")
	a.SAddCoU32(mq2fSTmp0, mq2fSRowBase, rdna4.SImm(4))
	a.SCmpLtU32(mq2fSTmp0, mq2fSRows)
	a.SCBranchSCC0("q2_skip_nxt_pref")
	a.SAddCoU32(mq2fSDAddrLo, mq2fSDAddrLo, mq2fSQuadBytes)
	a.SAddCoCiU32(mq2fSDAddrHi, mq2fSDAddrHi, rdna4.SImm(0))
	a.SMovB32(mq2fSHasNextQuad, rdna4.SImm(1))
	b.emitLoadQuad("q2_nxt_ld")
	a.Label("q2_skip_nxt_pref")
}

func (b *moeQ20FastBuilder) emitReduceStore() {
	a := b.a
	a.VAddNcU32(mq2fVB0, mq2fSRowBase, mq2fVRQuad)
	a.VCmpEqU32(rdna4.SImm(0), mq2fVLane8)
	a.SMovB32(mq2fSTmp1, rdna4.RegVccLo)
	a.VCmpGtU32(mq2fSRows, mq2fVB0)
	a.SAndB32(mq2fSTmp1, mq2fSTmp1, rdna4.RegVccLo)

	for k := range uint32(4) {
		if k > 0 {
			a.SCmpLeU32(mq2fSCount, rdna4.SImm(k))
			a.SCBranchSCC1("q2_edone")
		}
		a.VMovB32DPP(mq2fVT0, mq2fVAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(mq2fVAcc+k, rdna4.VReg(mq2fVAcc+k), mq2fVT0)
		a.VMovB32DPP(mq2fVT0, mq2fVAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(mq2fVAcc+k, rdna4.VReg(mq2fVAcc+k), mq2fVT0)
		a.DSSwizzleB32(mq2fVT0, mq2fVAcc+k, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(mq2fVAcc+k, rdna4.VReg(mq2fVAcc+k), mq2fVT0)

		a.SAndSaveExecB32(mq2fSSaveExec, mq2fSTmp1)
		a.SCBranchExecZ(fmt.Sprintf("q2_sk_%d", k))
		a.SMulI32(mq2fSTmp0, mq2fSHid0+k, mq2fSRows)
		a.VAddNcU32(mq2fVT0, mq2fSTmp0, mq2fVB0)
		a.VLshlrevB32(mq2fVT0, rdna4.SImm(2), mq2fVT0)
		a.GlobalStoreB32(mq2fVT0, mq2fVAcc+k, mq2fSOutLo, 0)
		a.Label(fmt.Sprintf("q2_sk_%d", k))
		a.SMovB32(rdna4.RegExecLo, mq2fSSaveExec)
	}
	a.Label("q2_edone")
}
