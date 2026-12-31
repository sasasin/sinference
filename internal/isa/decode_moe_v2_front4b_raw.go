package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mi4fWaveBytes uint32 = 736
	mi4fLDSLut    uint16 = 2944

	mi4fSPlanLo      = 4
	mi4fSPlanHi      = 5
	mi4fSRngLo       = 6
	mi4fSHidBaseLo   = 8
	mi4fSHidBaseHi   = 9
	mi4fSOutLo       = 10
	mi4fSLutLo       = 12
	mi4fSTotHits     = 16
	mi4fSRows        = 17
	mi4fSCols        = 18
	mi4fSPlanPtrLo   = 20
	mi4fSPlanPtrHi   = 21
	mi4fSTmp0        = 22
	mi4fSTmp1        = 23
	mi4fSDAddrLo     = 24
	mi4fSDAddrHi     = 25
	mi4fSPairBytes   = 26
	mi4fSHasNextPair = 27
	mi4fSCount       = 28
	mi4fSSubID       = 29
	mi4fSRowWaveBase = 30
	mi4fSNb          = 31
	mi4fSRowBytes    = 32
	mi4fSNChunks     = 33
	mi4fSRemV4       = 34
	mi4fSSubBase     = 35
	mi4fSHid0        = 36
	mi4fSXTok0       = 40
	mi4fSSaveExec    = 48
	mi4fSSaveExec2   = 49
	mi4fSPairIdx     = 50
	mi4fSRow0        = 51
	mi4fSRow1        = 52

	mi4fVAcc    = 0
	mi4fVP0     = 4
	mi4fVPLast  = 8
	mi4fVX0Lo   = 12
	mi4fVLid    = 16
	mi4fVX0Hi   = 17
	mi4fVLo     = 21
	mi4fVLane   = 25
	mi4fVHi     = 26
	mi4fVLdOff0 = 30
	mi4fVLdOff1 = 31
	mi4fVSmWr0  = 32
	mi4fVSmWr1  = 33
	mi4fVRHalfB = 34
	mi4fVLane16 = 35
	mi4fVC      = 36
	mi4fVD      = 37
	mi4fVB0     = 38
	mi4fVB1     = 39
	mi4fVB2     = 40
	mi4fVB3     = 41
	mi4fVT0     = 42
	mi4fVT1     = 43
	mi4fVT2     = 44
	mi4fVT3     = 45
	mi4fVXOff   = 46
	mi4fVRHalf  = 47
	mi4fVX1Lo   = 48
	mi4fVX1Hi   = 53
)

type moeIQ4NLFastBuilder struct {
	a            *rdna4.Asm
	pairsPerWave uint32
	wgShift      uint32
	subShift     uint32
}

// BuildMoEUniqDownV2IQ4NLFastRawSpec emits a multi-pair (16R/32R/64R) pure-Go RDNA4
// Unique MoE Down kernel for IQ4_NL weights with ping-pong X[0..3] double-buffering.
func BuildMoEUniqDownV2IQ4NLFastRawSpec(pairsPerWave uint32) rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d_%dR", gguf.TypeIQ4_NL, pairsPerWave*8)

	wgShift := uint32(4)
	subShift := uint32(2)
	switch pairsPerWave {
	case 4:
		wgShift = 5
		subShift = 3
	case 8:
		wgShift = 6
		subShift = 4
	}
	b := &moeIQ4NLFastBuilder{
		a:            rdna4.NewAsm(),
		pairsPerWave: pairsPerWave,
		wgShift:      wgShift,
		subShift:     subShift,
	}
	b.emitPrologue()
	b.emitPairLoop()

	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2IQ4NLFastRawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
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

func (b *moeIQ4NLFastBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mi4fVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mi4fSPlanLo, 0, 0x00)
	a.SLoadB128(mi4fSHidBaseLo, 0, 0x10)
	a.SLoadB128(mi4fSLutLo, 0, 0x20)
	a.SLoadB128(mi4fSTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mi4fSTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(mi4fSTotHits, mi4fSRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mi4fSTotHits)
	a.SCBranchSCC1("early_exit")

	a.VCmpGtU32(rdna4.SImm(16), mi4fVLid)
	a.SAndSaveExecB32(mi4fSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_lut")
	a.GlobalLoadI8(mi4fVT0, mi4fVLid, mi4fSLutLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32I32(mi4fVT0, rdna4.VReg(mi4fVT0))
	a.VLshlrevB32(mi4fVT1, rdna4.SImm(2), mi4fVLid)
	a.DSStoreB32(mi4fVT1, mi4fVT0, mi4fLDSLut)
	a.Label("skip_lut")
	a.SMovB32(rdna4.RegExecLo, mi4fSSaveExec)

	a.SLshlB32(mi4fSTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(mi4fSPlanPtrLo, mi4fSPlanLo, mi4fSTmp0)
	a.SAddCoCiU32(mi4fSPlanPtrHi, mi4fSPlanHi, rdna4.SImm(0))
	a.SLoadB64(mi4fSDAddrLo, mi4fSPlanPtrLo, 0x10)
	a.SLoadB32(mi4fSCount, mi4fSPlanPtrLo, 0x18)
	a.SLoadB128(mi4fSHid0, mi4fSPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VLshrrevB32(mi4fVT0, rdna4.SImm(5), mi4fVLid)
	a.VReadLaneB32(mi4fSSubID, mi4fVT0, rdna4.SImm(0))
	a.VAndB32(mi4fVLane, rdna4.SImm(31), mi4fVLid)
	a.VLshrrevB32(mi4fVRHalf, rdna4.SImm(4), mi4fVLane)
	a.VAndB32(mi4fVLane16, rdna4.SImm(15), mi4fVLane)

	a.SLshlB32(mi4fSRowWaveBase, 2, rdna4.SImm(b.wgShift))
	a.SLshlB32(mi4fSTmp0, mi4fSSubID, rdna4.SImm(b.subShift))
	a.SAddCoU32(mi4fSRowWaveBase, mi4fSRowWaveBase, mi4fSTmp0)
	a.SCmpGeU32(mi4fSRowWaveBase, mi4fSRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(mi4fSNb, mi4fSCols, rdna4.SImm(5))
	a.SMulI32Lit(mi4fSRowBytes, mi4fSNb, 18)
	a.SLshlB32(mi4fSPairBytes, mi4fSRowBytes, rdna4.SImm(1))
	a.SLshlB32(mi4fSNChunks, mi4fSNb, rdna4.SImm(2))
	a.SMulI32Lit(mi4fSSubBase, mi4fSSubID, mi4fWaveBytes)

	a.SLshrB32(mi4fSTmp0, mi4fSRowBytes, rdna4.SImm(3))
	a.SSubCoU32(mi4fSRemV4, mi4fSTmp0, rdna4.SImm(32))
	a.SCmpGeU32(mi4fSTmp0, rdna4.SImm(32))
	a.SCSelectB32(mi4fSRemV4, mi4fSRemV4, rdna4.SImm(0))

	a.SLshlB32(mi4fSTmp1, mi4fSCols, rdna4.SImm(2))
	for k := range uint32(4) {
		a.SMulI32(mi4fSTmp0, mi4fSHid0+k, mi4fSTmp1)
		a.SMulHiU32(mi4fSSaveExec, mi4fSHid0+k, mi4fSTmp1)
		a.SAddCoU32(mi4fSXTok0+k*2, mi4fSHidBaseLo, mi4fSTmp0)
		a.SAddCoCiU32(mi4fSXTok0+k*2+1, mi4fSHidBaseHi, mi4fSSaveExec)
	}

	a.SMulI32(mi4fSTmp0, mi4fSRowWaveBase, mi4fSRowBytes)
	a.SMulHiU32(mi4fSTmp1, mi4fSRowWaveBase, mi4fSRowBytes)
	a.SAddCoU32(mi4fSDAddrLo, mi4fSDAddrLo, mi4fSTmp0)
	a.SAddCoCiU32(mi4fSDAddrHi, mi4fSDAddrHi, mi4fSTmp1)

	a.VLshlrevB32(mi4fVLdOff0, rdna4.SImm(4), mi4fVLane)
	a.VAddNcU32Lit(mi4fVLdOff1, 512, mi4fVLdOff0)
	a.VAddNcU32(mi4fVSmWr0, mi4fSSubBase, mi4fVLdOff0)
	a.VAddNcU32(mi4fVSmWr1, mi4fSSubBase, mi4fVLdOff1)
	a.VMulLoU32(mi4fVRHalfB, rdna4.VReg(mi4fVRHalf), mi4fSRowBytes)
	a.VAddNcU32(mi4fVRHalfB, mi4fSSubBase, mi4fVRHalfB)

	a.VCmpGtU32(mi4fSRemV4, mi4fVLane)
	a.SMovB32(mi4fSSaveExec2, rdna4.RegVccLo)
}

func (b *moeIQ4NLFastBuilder) emitLoadPair(tag string) {
	a := b.a
	a.GlobalLoadB128Ex(mi4fVP0, mi4fVLdOff0, mi4fSDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mi4fSSaveExec, mi4fSSaveExec2)
	a.SCBranchExecZ(tag)
	a.GlobalLoadB128Ex(mi4fVPLast, mi4fVLdOff1, mi4fSDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mi4fSSaveExec)
}

func (b *moeIQ4NLFastBuilder) emitCommitPair(tag string) {
	a := b.a
	a.DSStoreB128(mi4fVSmWr0, mi4fVP0, 0)
	a.SAndSaveExecB32(mi4fSSaveExec, mi4fSSaveExec2)
	a.SCBranchExecZ(tag)
	a.DSStoreB128(mi4fVSmWr1, mi4fVPLast, 0)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mi4fSSaveExec)
	a.SWaitDSCnt(0)
}

func (b *moeIQ4NLFastBuilder) emitDot(t, xLo, xHi uint32) {
	a := b.a
	a.VDualMulF32(mi4fVT0, rdna4.VReg(mi4fVLo+0), xLo+0, mi4fVT1, rdna4.VReg(mi4fVHi+0), xHi+0)
	for k := uint32(1); k < 4; k++ {
		a.VDualFmacF32(mi4fVT0, rdna4.VReg(mi4fVLo+k), xLo+k, mi4fVT1, rdna4.VReg(mi4fVHi+k), xHi+k)
	}
	a.VAddF32(mi4fVT0, rdna4.VReg(mi4fVT0), mi4fVT1)
	a.VFmacF32(mi4fVAcc+t, rdna4.VReg(mi4fVD), mi4fVT0)
}

func (b *moeIQ4NLFastBuilder) emitPairLoop() {
	a := b.a
	a.SMovB32(mi4fSPairIdx, rdna4.SImm(0))
	a.SMovB32(mi4fSRow0, mi4fSRowWaveBase)
	b.emitLoadPair("p0_ld_skip")

	a.Label("pair_loop")
	a.SWaitLoadCnt(0)
	b.emitCommitPair("pair_st_skip")

	for k := range uint32(4) {
		a.VMovB32(mi4fVAcc+k, rdna4.SImm(0))
	}

	b.emitChunkLoop()
	b.emitPrefetchNextPair()
	b.emitReduceStore()

	a.SAddCoU32(mi4fSRow0, mi4fSRow0, rdna4.SImm(2))
	a.SCmpEqU32(mi4fSHasNextPair, rdna4.SImm(1))
	a.SCBranchSCC1("pair_loop")
}

func (b *moeIQ4NLFastBuilder) emitChunkLoop() {
	a := b.a
	a.VMovB32(mi4fVC, rdna4.VReg(mi4fVLane16))
	a.Label("cloop")
	a.VCmpGtU32(mi4fSNChunks, mi4fVC)
	a.SAndSaveExecB32(mi4fSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("cdone")

	a.VLshrrevB32(mi4fVT0, rdna4.SImm(2), mi4fVC)
	a.VAndB32(mi4fVT1, rdna4.SImm(3), mi4fVC)
	a.VMadU32U24Lit(mi4fVT2, rdna4.VReg(mi4fVT0), 18, rdna4.VReg(mi4fVRHalfB))
	a.VLshlrevB32(mi4fVT3, rdna4.SImm(2), mi4fVT1)
	a.VAddNcU32(mi4fVT3, rdna4.VReg(mi4fVT2), mi4fVT3)

	a.SClause(4)
	a.DSLoadU16(mi4fVD, mi4fVT2, 0)
	a.DSLoadU8(mi4fVB0, mi4fVT3, 2)
	a.DSLoadU8(mi4fVB1, mi4fVT3, 3)
	a.DSLoadU8(mi4fVB2, mi4fVT3, 4)
	a.DSLoadU8(mi4fVB3, mi4fVT3, 5)

	a.VLshlrevB32(mi4fVXOff, rdna4.SImm(7), mi4fVT0)
	a.VLshlrevB32(mi4fVT1, rdna4.SImm(4), mi4fVT1)
	a.VAddNcU32(mi4fVXOff, rdna4.VReg(mi4fVXOff), mi4fVT1)

	a.SClause(1)
	a.GlobalLoadB128(mi4fVX0Lo, mi4fVXOff, mi4fSXTok0, 0)
	a.GlobalLoadB128(mi4fVX0Hi, mi4fVXOff, mi4fSXTok0, 64)
	a.SCmpLtU32(mi4fSCount, rdna4.SImm(2))
	a.SCBranchSCC1("no_x1")
	a.SClause(1)
	a.GlobalLoadB128(mi4fVX1Lo, mi4fVXOff, mi4fSXTok0+2, 0)
	a.GlobalLoadB128(mi4fVX1Hi, mi4fVXOff, mi4fSXTok0+2, 64)
	a.Label("no_x1")

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(mi4fVD, rdna4.VReg(mi4fVD), false)
	for k := range uint32(4) {
		a.VAndB32(mi4fVT0, rdna4.SImm(15), mi4fVB0+k)
		a.VLshlrevB32(mi4fVT0, rdna4.SImm(2), mi4fVT0)
		a.VLshrrevB32(mi4fVT1, rdna4.SImm(4), mi4fVB0+k)
		a.VLshlrevB32(mi4fVT1, rdna4.SImm(2), mi4fVT1)
		a.DSLoadB32(mi4fVLo+k, mi4fVT0, mi4fLDSLut)
		a.DSLoadB32(mi4fVHi+k, mi4fVT1, mi4fLDSLut)
	}
	a.SWaitDSCnt(0)

	b.emitTokenDots()

	a.VAddNcU32(mi4fVC, rdna4.SImm(16), mi4fVC)
	a.SMovB32(rdna4.RegExecLo, mi4fSSaveExec)
	a.SBranch("cloop")
	a.Label("cdone")
	a.SMovB32(rdna4.RegExecLo, mi4fSSaveExec)
}

func (b *moeIQ4NLFastBuilder) emitTokenDots() {
	a := b.a
	a.SCmpLtU32(mi4fSCount, rdna4.SImm(2))
	a.SCBranchSCC1("wait_x0_only")
	a.SWaitLoadCnt(2)
	b.emitDot(0, mi4fVX0Lo, mi4fVX0Hi)
	a.SWaitLoadCnt(0)
	a.SCmpLtU32(mi4fSCount, rdna4.SImm(3))
	a.SCBranchSCC1("do_t1_only")
	a.SClause(1)
	a.GlobalLoadB128(mi4fVX0Lo, mi4fVXOff, mi4fSXTok0+4, 0)
	a.GlobalLoadB128(mi4fVX0Hi, mi4fVXOff, mi4fSXTok0+4, 64)
	b.emitDot(1, mi4fVX1Lo, mi4fVX1Hi)
	a.SWaitLoadCnt(0)
	a.SCmpLtU32(mi4fSCount, rdna4.SImm(4))
	a.SCBranchSCC1("do_t2_only")
	a.SClause(1)
	a.GlobalLoadB128(mi4fVX1Lo, mi4fVXOff, mi4fSXTok0+6, 0)
	a.GlobalLoadB128(mi4fVX1Hi, mi4fVXOff, mi4fSXTok0+6, 64)
	b.emitDot(2, mi4fVX0Lo, mi4fVX0Hi)
	a.SWaitLoadCnt(0)
	b.emitDot(3, mi4fVX1Lo, mi4fVX1Hi)
	a.SBranch("tdone")

	a.Label("wait_x0_only")
	a.SWaitLoadCnt(0)
	b.emitDot(0, mi4fVX0Lo, mi4fVX0Hi)
	a.SBranch("tdone")
	a.Label("do_t1_only")
	b.emitDot(1, mi4fVX1Lo, mi4fVX1Hi)
	a.SBranch("tdone")
	a.Label("do_t2_only")
	b.emitDot(2, mi4fVX0Lo, mi4fVX0Hi)
	a.Label("tdone")
}

func (b *moeIQ4NLFastBuilder) emitPrefetchNextPair() {
	a := b.a
	a.SMovB32(mi4fSHasNextPair, rdna4.SImm(0))
	a.SAddCoU32(mi4fSPairIdx, mi4fSPairIdx, rdna4.SImm(1))
	a.SCmpLtU32(mi4fSPairIdx, rdna4.SImm(b.pairsPerWave))
	a.SCBranchSCC0("skip_next_pref")
	a.SAddCoU32(mi4fSTmp0, mi4fSRow0, rdna4.SImm(2))
	a.SCmpLtU32(mi4fSTmp0, mi4fSRows)
	a.SCBranchSCC0("skip_next_pref")
	a.SAddCoU32(mi4fSDAddrLo, mi4fSDAddrLo, mi4fSPairBytes)
	a.SAddCoCiU32(mi4fSDAddrHi, mi4fSDAddrHi, rdna4.SImm(0))
	a.SMovB32(mi4fSHasNextPair, rdna4.SImm(1))
	b.emitLoadPair("nxt_ld_skip")
	a.Label("skip_next_pref")
}

func (b *moeIQ4NLFastBuilder) emitReduceStore() {
	a := b.a
	a.SAddCoU32(mi4fSRow1, mi4fSRow0, rdna4.SImm(1))
	for k := range uint32(4) {
		if k > 0 {
			a.SCmpLeU32(mi4fSCount, rdna4.SImm(k))
			a.SCBranchSCC1("edone")
		}
		a.VMovB32DPP(mi4fVT0, mi4fVAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(mi4fVAcc+k, rdna4.VReg(mi4fVAcc+k), mi4fVT0)
		a.VMovB32DPP(mi4fVT0, mi4fVAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(mi4fVAcc+k, rdna4.VReg(mi4fVAcc+k), mi4fVT0)
		a.DSSwizzleB32(mi4fVT0, mi4fVAcc+k, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(mi4fVAcc+k, rdna4.VReg(mi4fVAcc+k), mi4fVT0)
		a.DSSwizzleB32(mi4fVT0, mi4fVAcc+k, 0x201F)
		a.SWaitDSCnt(0)
		a.VAddF32(mi4fVAcc+k, rdna4.VReg(mi4fVAcc+k), mi4fVT0)

		a.SMulI32(mi4fSTmp0, mi4fSHid0+k, mi4fSRows)
		a.SAddCoU32(mi4fSTmp1, mi4fSTmp0, mi4fSRow0)
		a.SLshlB32(mi4fSTmp1, mi4fSTmp1, rdna4.SImm(2))
		a.SCmpLtU32(mi4fSRow0, mi4fSRows)
		a.SCBranchSCC0(fmt.Sprintf("sk0_%d", k))
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(mi4fVT0, mi4fSTmp1)
		a.GlobalStoreB32(mi4fVT0, mi4fVAcc+k, mi4fSOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("sk0_%d", k))

		a.SCmpLtU32(mi4fSRow1, mi4fSRows)
		a.SCBranchSCC0(fmt.Sprintf("sk1_%d", k))
		a.SAddCoU32(mi4fSTmp1, mi4fSTmp0, mi4fSRow1)
		a.SLshlB32(mi4fSTmp1, mi4fSTmp1, rdna4.SImm(2))
		a.SMovB32Lit(rdna4.RegExecLo, 0x00010000)
		a.VMovB32(mi4fVT0, mi4fSTmp1)
		a.GlobalStoreB32(mi4fVT0, mi4fVAcc+k, mi4fSOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("sk1_%d", k))
	}
	a.Label("edone")
}
