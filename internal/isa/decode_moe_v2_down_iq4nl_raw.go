package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mud4WaveBytes uint32 = 736
	mud4LDSLut    uint16 = 2944

	mud4SPlanLo      = 4
	mud4SPlanHi      = 5
	mud4SRngLo       = 6
	mud4SHidBaseLo   = 8
	mud4SHidBaseHi   = 9
	mud4SOutLo       = 10
	mud4SLutLo       = 12
	mud4STotHits     = 16
	mud4SRows        = 17
	mud4SCols        = 18
	mud4SPlanPtrLo   = 20
	mud4SPlanPtrHi   = 21
	mud4STmp0        = 22
	mud4STmp1        = 23
	mud4SDAddrLo     = 24
	mud4SDAddrHi     = 25
	mud4SP1AddrLo    = 26
	mud4SP1AddrHi    = 27
	mud4SCount       = 28
	mud4SSubID       = 29
	mud4SRowWaveBase = 30
	mud4SNb          = 31
	mud4SRowBytes    = 32
	mud4SNChunks     = 33
	mud4SRemV4       = 34
	mud4SSubBase     = 35
	mud4SHid0        = 36
	mud4SXTok0       = 40
	mud4SSaveExec    = 48
	mud4SSaveExec2   = 49
	mud4SRow0        = 51
	mud4SRow1        = 52

	mud4VAcc    = 0
	mud4VP0     = 4
	mud4VPLast  = 8
	mud4VXLo    = 12
	mud4VXHi    = 16
	mud4VLo     = 20
	mud4VHi     = 24
	mud4VLid    = 28
	mud4VLane   = 29
	mud4VLdOff0 = 30
	mud4VLdOff1 = 31
	mud4VSmWr0  = 32
	mud4VSmWr1  = 33
	mud4VRHalfB = 34
	mud4VLane16 = 35
	mud4VC      = 36
	mud4VD      = 37
	mud4VB0     = 38
	mud4VB1     = 39
	mud4VB2     = 40
	mud4VB3     = 41
	mud4VT0     = 42
	mud4VT1     = 43
	mud4VT2     = 44
	mud4VT3     = 45
	mud4VXOff   = 46
	mud4VRHalf  = 47
)

type moeUniqDownIQ4NLRawBuilder struct {
	a *rdna4.Asm
}

// BuildMoEUniqDownV2IQ4NLRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Unique MoE Down kernel for IQ4_NL weights (16 rows/WG = 4 rows/wave, 2 pairs of 2 rows/wave).
func BuildMoEUniqDownV2IQ4NLRawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d", gguf.TypeIQ4_NL)
	b := &moeUniqDownIQ4NLRawBuilder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitLoadPair(mud4SDAddrLo, "p0_ld_skip")
	b.a.SWaitLoadCnt(0)
	b.emitCommitPair("p0_st_skip")
	b.emitEvalPair(0, true)
	b.emitEvalPair(1, false)

	b.a.Label("all_done")
	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2IQ4NLRawSpec: %v", err))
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

func (b *moeUniqDownIQ4NLRawBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mud4VLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mud4SPlanLo, 0, 0x00)
	a.SLoadB128(mud4SHidBaseLo, 0, 0x10)
	a.SLoadB128(mud4SLutLo, 0, 0x20)
	a.SLoadB128(mud4STotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mud4STotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(mud4STotHits, mud4SRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mud4STotHits)
	a.SCBranchSCC1("early_exit")

	a.VCmpGtU32(rdna4.SImm(16), mud4VLid)
	a.SAndSaveExecB32(mud4SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_lut")
	a.GlobalLoadI8(mud4VT0, mud4VLid, mud4SLutLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32I32(mud4VT0, rdna4.VReg(mud4VT0))
	a.VLshlrevB32(mud4VT1, rdna4.SImm(2), mud4VLid)
	a.DSStoreB32(mud4VT1, mud4VT0, mud4LDSLut)
	a.Label("skip_lut")
	a.SMovB32(rdna4.RegExecLo, mud4SSaveExec)

	a.SLshlB32(mud4STmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(mud4SPlanPtrLo, mud4SPlanLo, mud4STmp0)
	a.SAddCoCiU32(mud4SPlanPtrHi, mud4SPlanHi, rdna4.SImm(0))
	a.SLoadB64(mud4SDAddrLo, mud4SPlanPtrLo, 0x10)
	a.SLoadB32(mud4SCount, mud4SPlanPtrLo, 0x18)
	a.SLoadB128(mud4SHid0, mud4SPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VLshrrevB32(mud4VT0, rdna4.SImm(5), mud4VLid)
	a.VReadLaneB32(mud4SSubID, mud4VT0, rdna4.SImm(0))
	a.VAndB32(mud4VLane, rdna4.SImm(31), mud4VLid)
	a.VLshrrevB32(mud4VRHalf, rdna4.SImm(4), mud4VLane)
	a.VAndB32(mud4VLane16, rdna4.SImm(15), mud4VLane)

	a.SLshlB32(mud4SRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(mud4STmp0, mud4SSubID, rdna4.SImm(2))
	a.SAddCoU32(mud4SRowWaveBase, mud4SRowWaveBase, mud4STmp0)
	a.SCmpGeU32(mud4SRowWaveBase, mud4SRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(mud4SNb, mud4SCols, rdna4.SImm(5))
	a.SMulI32Lit(mud4SRowBytes, mud4SNb, 18)
	a.SLshlB32(mud4SNChunks, mud4SNb, rdna4.SImm(2))
	a.SMulI32Lit(mud4SSubBase, mud4SSubID, mud4WaveBytes)

	a.SLshrB32(mud4STmp0, mud4SRowBytes, rdna4.SImm(3))
	a.SSubCoU32(mud4SRemV4, mud4STmp0, rdna4.SImm(32))
	a.SCmpGeU32(mud4STmp0, rdna4.SImm(32))
	a.SCSelectB32(mud4SRemV4, mud4SRemV4, rdna4.SImm(0))

	a.SLshlB32(mud4STmp1, mud4SCols, rdna4.SImm(2))
	for k := range uint32(4) {
		a.SMulI32(mud4STmp0, mud4SHid0+k, mud4STmp1)
		a.SMulHiU32(mud4SSaveExec, mud4SHid0+k, mud4STmp1)
		a.SAddCoU32(mud4SXTok0+k*2, mud4SHidBaseLo, mud4STmp0)
		a.SAddCoCiU32(mud4SXTok0+k*2+1, mud4SHidBaseHi, mud4SSaveExec)
	}

	a.SMulI32(mud4STmp0, mud4SRowWaveBase, mud4SRowBytes)
	a.SMulHiU32(mud4STmp1, mud4SRowWaveBase, mud4SRowBytes)
	a.SAddCoU32(mud4SDAddrLo, mud4SDAddrLo, mud4STmp0)
	a.SAddCoCiU32(mud4SDAddrHi, mud4SDAddrHi, mud4STmp1)
	a.SLshlB32(mud4STmp0, mud4SRowBytes, rdna4.SImm(1))
	a.SAddCoU32(mud4SP1AddrLo, mud4SDAddrLo, mud4STmp0)
	a.SAddCoCiU32(mud4SP1AddrHi, mud4SDAddrHi, rdna4.SImm(0))

	a.VLshlrevB32(mud4VLdOff0, rdna4.SImm(4), mud4VLane)
	a.VAddNcU32Lit(mud4VLdOff1, 512, mud4VLdOff0)
	a.VAddNcU32(mud4VSmWr0, mud4SSubBase, mud4VLdOff0)
	a.VAddNcU32(mud4VSmWr1, mud4SSubBase, mud4VLdOff1)

	a.VMulLoU32(mud4VRHalfB, rdna4.VReg(mud4VRHalf), mud4SRowBytes)
	a.VAddNcU32(mud4VRHalfB, mud4SSubBase, mud4VRHalfB)

	a.VCmpGtU32(mud4SRemV4, mud4VLane)
	a.SMovB32(mud4SSaveExec2, rdna4.RegVccLo)
}

func (b *moeUniqDownIQ4NLRawBuilder) emitLoadPair(sAddrLo uint32, tag string) {
	a := b.a
	a.GlobalLoadB128Ex(mud4VP0, mud4VLdOff0, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mud4SSaveExec, mud4SSaveExec2)
	a.SCBranchExecZ(tag)
	a.GlobalLoadB128Ex(mud4VPLast, mud4VLdOff1, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mud4SSaveExec)
}

func (b *moeUniqDownIQ4NLRawBuilder) emitCommitPair(tag string) {
	a := b.a
	a.DSStoreB128(mud4VSmWr0, mud4VP0, 0)
	a.SAndSaveExecB32(mud4SSaveExec, mud4SSaveExec2)
	a.SCBranchExecZ(tag)
	a.DSStoreB128(mud4VSmWr1, mud4VPLast, 0)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mud4SSaveExec)
	a.SWaitDSCnt(0)
}

func (b *moeUniqDownIQ4NLRawBuilder) emitDot(t uint32) {
	a := b.a
	a.VMulF32(mud4VT0, rdna4.VReg(mud4VLo+0), mud4VXLo+0)
	a.VMulF32(mud4VT1, rdna4.VReg(mud4VHi+0), mud4VXHi+0)
	for k := uint32(1); k < 4; k++ {
		a.VFmacF32(mud4VT0, rdna4.VReg(mud4VLo+k), mud4VXLo+k)
		a.VFmacF32(mud4VT1, rdna4.VReg(mud4VHi+k), mud4VXHi+k)
	}
	a.VAddF32(mud4VT0, rdna4.VReg(mud4VT0), mud4VT1)
	a.VFmacF32(mud4VAcc+t, rdna4.VReg(mud4VD), mud4VT0)
}

func (b *moeUniqDownIQ4NLRawBuilder) emitEvalPair(pairIdx uint32, prefetchNext bool) {
	a := b.a
	for k := range uint32(4) {
		a.VMovB32(mud4VAcc+k, rdna4.SImm(0))
	}

	a.VMovB32(mud4VC, rdna4.VReg(mud4VLane16))
	a.Label(fmt.Sprintf("p%d_cloop", pairIdx))
	a.VCmpGtU32(mud4SNChunks, mud4VC)
	a.SAndSaveExecB32(mud4SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(fmt.Sprintf("p%d_cdone", pairIdx))

	a.VLshrrevB32(mud4VT0, rdna4.SImm(2), mud4VC)
	a.VAndB32(mud4VT1, rdna4.SImm(3), mud4VC)
	a.VMadU32U24Lit(mud4VT2, rdna4.VReg(mud4VT0), 18, rdna4.VReg(mud4VRHalfB))
	a.VLshlrevB32(mud4VT3, rdna4.SImm(2), mud4VT1)
	a.VAddNcU32(mud4VT3, rdna4.VReg(mud4VT2), mud4VT3)

	a.SClause(4)
	a.DSLoadU16(mud4VD, mud4VT2, 0)
	a.DSLoadU8(mud4VB0, mud4VT3, 2)
	a.DSLoadU8(mud4VB1, mud4VT3, 3)
	a.DSLoadU8(mud4VB2, mud4VT3, 4)
	a.DSLoadU8(mud4VB3, mud4VT3, 5)

	a.VLshlrevB32(mud4VXOff, rdna4.SImm(7), mud4VT0)
	a.VLshlrevB32(mud4VT1, rdna4.SImm(4), mud4VT1)
	a.VAddNcU32(mud4VXOff, rdna4.VReg(mud4VXOff), mud4VT1)

	a.SClause(1)
	a.GlobalLoadB128(mud4VXLo, mud4VXOff, mud4SXTok0, 0)
	a.GlobalLoadB128(mud4VXHi, mud4VXOff, mud4SXTok0, 64)

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(mud4VD, rdna4.VReg(mud4VD), false)

	for k := range uint32(4) {
		a.VAndB32(mud4VT0, rdna4.SImm(15), mud4VB0+k)
		a.VLshlrevB32(mud4VT0, rdna4.SImm(2), mud4VT0)
		a.VLshrrevB32(mud4VT1, rdna4.SImm(4), mud4VB0+k)
		a.VLshlrevB32(mud4VT1, rdna4.SImm(2), mud4VT1)
		a.DSLoadB32(mud4VLo+k, mud4VT0, mud4LDSLut)
		a.DSLoadB32(mud4VHi+k, mud4VT1, mud4LDSLut)
	}
	a.SWaitDSCnt(0)

	a.SWaitLoadCnt(0)
	b.emitDot(0)
	for t := uint32(1); t < 4; t++ {
		a.SCmpLeU32(mud4SCount, rdna4.SImm(t))
		a.SCBranchSCC1(fmt.Sprintf("p%d_tdone", pairIdx))
		a.SClause(1)
		a.GlobalLoadB128(mud4VXLo, mud4VXOff, mud4SXTok0+t*2, 0)
		a.GlobalLoadB128(mud4VXHi, mud4VXOff, mud4SXTok0+t*2, 64)
		a.SWaitLoadCnt(0)
		b.emitDot(t)
	}
	a.Label(fmt.Sprintf("p%d_tdone", pairIdx))

	a.VAddNcU32(mud4VC, rdna4.SImm(16), mud4VC)
	a.SMovB32(rdna4.RegExecLo, mud4SSaveExec)
	a.SBranch(fmt.Sprintf("p%d_cloop", pairIdx))
	a.Label(fmt.Sprintf("p%d_cdone", pairIdx))
	a.SMovB32(rdna4.RegExecLo, mud4SSaveExec)

	if prefetchNext {
		a.SAddCoU32(mud4STmp0, mud4SRowWaveBase, rdna4.SImm(2))
		a.SCmpLtU32(mud4STmp0, mud4SRows)
		a.SCBranchSCC0("skip_p1_pref")
		b.emitLoadPair(mud4SP1AddrLo, "p1_ld_skip")
		a.Label("skip_p1_pref")
	}

	b.emitReduceStore(pairIdx)

	if prefetchNext {
		a.SAddCoU32(mud4STmp0, mud4SRowWaveBase, rdna4.SImm(2))
		a.SCmpLtU32(mud4STmp0, mud4SRows)
		a.SCBranchSCC0("all_done")
		a.SWaitLoadCnt(0)
		b.emitCommitPair("p1_st_skip")
	}
}

func (b *moeUniqDownIQ4NLRawBuilder) emitReduceStore(pairIdx uint32) {
	a := b.a
	a.SAddCoU32(mud4SRow0, mud4SRowWaveBase, rdna4.SImm(pairIdx*2))
	a.SAddCoU32(mud4SRow1, mud4SRow0, rdna4.SImm(1))
	for k := range uint32(4) {
		if k > 0 {
			a.SCmpLeU32(mud4SCount, rdna4.SImm(k))
			a.SCBranchSCC1(fmt.Sprintf("p%d_edone", pairIdx))
		}
		a.VMovB32DPP(mud4VT0, mud4VAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(mud4VAcc+k, rdna4.VReg(mud4VAcc+k), mud4VT0)
		a.VMovB32DPP(mud4VT0, mud4VAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(mud4VAcc+k, rdna4.VReg(mud4VAcc+k), mud4VT0)
		a.DSSwizzleB32(mud4VT0, mud4VAcc+k, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(mud4VAcc+k, rdna4.VReg(mud4VAcc+k), mud4VT0)
		a.DSSwizzleB32(mud4VT0, mud4VAcc+k, 0x201F)
		a.SWaitDSCnt(0)
		a.VAddF32(mud4VAcc+k, rdna4.VReg(mud4VAcc+k), mud4VT0)

		a.SMulI32(mud4STmp0, mud4SHid0+k, mud4SRows)
		a.SAddCoU32(mud4STmp1, mud4STmp0, mud4SRow0)
		a.SLshlB32(mud4STmp1, mud4STmp1, rdna4.SImm(2))
		a.SCmpLtU32(mud4SRow0, mud4SRows)
		a.SCBranchSCC0(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(mud4VT0, mud4STmp1)
		a.GlobalStoreB32(mud4VT0, mud4VAcc+k, mud4SOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))

		a.SCmpLtU32(mud4SRow1, mud4SRows)
		a.SCBranchSCC0(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
		a.SAddCoU32(mud4STmp1, mud4STmp0, mud4SRow1)
		a.SLshlB32(mud4STmp1, mud4STmp1, rdna4.SImm(2))
		a.SMovB32Lit(rdna4.RegExecLo, 0x00010000)
		a.VMovB32(mud4VT0, mud4STmp1)
		a.GlobalStoreB32(mud4VT0, mud4VAcc+k, mud4SOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
	}
	a.Label(fmt.Sprintf("p%d_edone", pairIdx))
}
