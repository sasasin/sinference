package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mud2WaveBytes uint32 = 736
	mud2LDSLut    uint16 = 2944

	mud2SPlanLo      = 4
	mud2SPlanHi      = 5
	mud2SRngLo       = 6
	mud2SHidBaseLo   = 8
	mud2SHidBaseHi   = 9
	mud2SOutLo       = 10
	mud2SLutLo       = 12
	mud2STotHits     = 16
	mud2SRows        = 17
	mud2SCols        = 18
	mud2SPlanPtrLo   = 20
	mud2SPlanPtrHi   = 21
	mud2STmp0        = 22
	mud2STmp1        = 23
	mud2SDAddrLo     = 24
	mud2SDAddrHi     = 25
	mud2SCount       = 28
	mud2SSubID       = 29
	mud2SRowWaveBase = 30
	mud2SNb          = 31
	mud2SRowBytes    = 32
	mud2SNChunks     = 33
	mud2SRemV4       = 34
	mud2SSubBase     = 35
	mud2SHid0        = 36
	mud2SXTok0       = 40
	mud2SSaveExec    = 48
	mud2SSaveExec2   = 49

	mud2VAcc    = 0
	mud2VP0     = 4
	mud2VPLast  = 8
	mud2VW      = 12
	mud2VX      = 28
	mud2VLid    = 44
	mud2VLane   = 45
	mud2VRQuad  = 46
	mud2VLane8  = 47
	mud2VRQuadB = 48
	mud2VC      = 49
	mud2VD      = 50
	mud2VB0     = 51
	mud2VB1     = 52
	mud2VB2     = 53
	mud2VB3     = 54
	mud2VT0     = 55
	mud2VT1     = 56
	mud2VT2     = 57
	mud2VT3     = 58
	mud2VXOff   = 59
	mud2VLdOff0 = 60
	mud2VLdOff1 = 61
	mud2VSmWr0  = 62
	mud2VSmWr1  = 63
)

type moeUniqDownQ20RawBuilder struct {
	a *rdna4.Asm
}

// BuildMoEUniqDownV2Q20RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Unique MoE Down kernel for Q2_0 weights (16 rows/WG = 4 rows/wave, 8 lanes/row).
func BuildMoEUniqDownV2Q20RawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d", gguf.TypeQ2_0)
	b := &moeUniqDownQ20RawBuilder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitChunkLoop()
	b.emitReduceStore()

	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2Q20RawSpec: %v", err))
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

func (b *moeUniqDownQ20RawBuilder) emitQ2F16(dst, qReg uint32) {
	a := b.a
	a.VCmpEqU32(rdna4.SImm(0), qReg)
	a.VMovB32Lit(mud2VT2, 0xBC00)
	a.VCndMaskB32E64(dst, rdna4.SImm(0), rdna4.VReg(mud2VT2), rdna4.RegVccLo)
	a.VCmpEqU32(rdna4.SImm(2), qReg)
	a.VMovB32Lit(mud2VT2, 0x3C00)
	a.VMovB32Lit(mud2VT3, 0x4000)
	a.VCndMaskB32E64(mud2VT2, rdna4.VReg(mud2VT3), rdna4.VReg(mud2VT2), rdna4.RegVccLo)
	a.VCmpGtU32(rdna4.SImm(2), qReg)
	a.VCndMaskB32E64(dst, rdna4.VReg(mud2VT2), rdna4.VReg(dst), rdna4.RegVccLo)
}

func (b *moeUniqDownQ20RawBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mud2VLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mud2SPlanLo, 0, 0x00)
	a.SLoadB128(mud2SHidBaseLo, 0, 0x10)
	a.SLoadB128(mud2SLutLo, 0, 0x20)
	a.SLoadB128(mud2STotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mud2STotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(mud2STotHits, mud2SRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mud2STotHits)
	a.SCBranchSCC1("early_exit")

	a.VCmpGtU32(rdna4.SImm(16), mud2VLid)
	a.SAndSaveExecB32(mud2SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_q2lut")
	a.VAndB32(mud2VT0, rdna4.SImm(3), mud2VLid)
	b.emitQ2F16(mud2VB0, mud2VT0)
	a.VLshrrevB32(mud2VT1, rdna4.SImm(2), mud2VLid)
	b.emitQ2F16(mud2VB1, mud2VT1)
	a.VLshlOrB32(mud2VB0, rdna4.VReg(mud2VB1), rdna4.SImm(16), rdna4.VReg(mud2VB0))
	a.VLshlrevB32(mud2VT0, rdna4.SImm(2), mud2VLid)
	a.DSStoreB32(mud2VT0, mud2VB0, mud2LDSLut)
	a.Label("skip_q2lut")
	a.SMovB32(rdna4.RegExecLo, mud2SSaveExec)

	a.SLshlB32(mud2STmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(mud2SPlanPtrLo, mud2SPlanLo, mud2STmp0)
	a.SAddCoCiU32(mud2SPlanPtrHi, mud2SPlanHi, rdna4.SImm(0))
	a.SLoadB64(mud2SDAddrLo, mud2SPlanPtrLo, 0x10)
	a.SLoadB32(mud2SCount, mud2SPlanPtrLo, 0x18)
	a.SLoadB128(mud2SHid0, mud2SPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VLshrrevB32(mud2VT0, rdna4.SImm(5), mud2VLid)
	a.VReadLaneB32(mud2SSubID, mud2VT0, rdna4.SImm(0))
	a.VAndB32(mud2VLane, rdna4.SImm(31), mud2VLid)
	a.VLshrrevB32(mud2VRQuad, rdna4.SImm(3), mud2VLane)
	a.VAndB32(mud2VLane8, rdna4.SImm(7), mud2VLane)

	a.SLshlB32(mud2SRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(mud2STmp0, mud2SSubID, rdna4.SImm(2))
	a.SAddCoU32(mud2SRowWaveBase, mud2SRowWaveBase, mud2STmp0)
	a.SCmpGeU32(mud2SRowWaveBase, mud2SRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(mud2SNb, mud2SCols, rdna4.SImm(6))
	a.SMulI32Lit(mud2SRowBytes, mud2SNb, 18)
	a.SLshlB32(mud2SNChunks, mud2SNb, rdna4.SImm(2))
	a.SMulI32Lit(mud2SSubBase, mud2SSubID, mud2WaveBytes)

	a.SLshrB32(mud2STmp0, mud2SRowBytes, rdna4.SImm(2))
	a.SSubCoU32(mud2SRemV4, mud2STmp0, rdna4.SImm(32))
	a.SCmpGeU32(mud2STmp0, rdna4.SImm(32))
	a.SCSelectB32(mud2SRemV4, mud2SRemV4, rdna4.SImm(0))

	a.SLshlB32(mud2STmp1, mud2SCols, rdna4.SImm(2))
	for k := range uint32(4) {
		a.SMulI32(mud2STmp0, mud2SHid0+k, mud2STmp1)
		a.SMulHiU32(mud2SSaveExec, mud2SHid0+k, mud2STmp1)
		a.SAddCoU32(mud2SXTok0+k*2, mud2SHidBaseLo, mud2STmp0)
		a.SAddCoCiU32(mud2SXTok0+k*2+1, mud2SHidBaseHi, mud2SSaveExec)
	}

	a.SMulI32(mud2STmp0, mud2SRowWaveBase, mud2SRowBytes)
	a.SMulHiU32(mud2STmp1, mud2SRowWaveBase, mud2SRowBytes)
	a.SAddCoU32(mud2SDAddrLo, mud2SDAddrLo, mud2STmp0)
	a.SAddCoCiU32(mud2SDAddrHi, mud2SDAddrHi, mud2STmp1)

	a.VLshlrevB32(mud2VLdOff0, rdna4.SImm(4), mud2VLane)
	a.VAddNcU32Lit(mud2VLdOff1, 512, mud2VLdOff0)
	a.VAddNcU32(mud2VSmWr0, mud2SSubBase, mud2VLdOff0)
	a.VAddNcU32(mud2VSmWr1, mud2SSubBase, mud2VLdOff1)
	a.VMulLoU32(mud2VRQuadB, rdna4.VReg(mud2VRQuad), mud2SRowBytes)
	a.VAddNcU32(mud2VRQuadB, mud2SSubBase, mud2VRQuadB)

	a.VCmpGtU32(mud2SRemV4, mud2VLane)
	a.SMovB32(mud2SSaveExec2, rdna4.RegVccLo)
	a.GlobalLoadB128Ex(mud2VP0, mud2VLdOff0, mud2SDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mud2SSaveExec, mud2SSaveExec2)
	a.SCBranchExecZ("q2_ld_skip")
	a.GlobalLoadB128Ex(mud2VPLast, mud2VLdOff1, mud2SDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("q2_ld_skip")
	a.SMovB32(rdna4.RegExecLo, mud2SSaveExec)

	for k := range uint32(4) {
		a.VMovB32(mud2VAcc+k, rdna4.SImm(0))
	}

	a.SWaitLoadCnt(0)
	a.DSStoreB128(mud2VSmWr0, mud2VP0, 0)
	a.SAndSaveExecB32(mud2SSaveExec, mud2SSaveExec2)
	a.SCBranchExecZ("q2_st_skip")
	a.DSStoreB128(mud2VSmWr1, mud2VPLast, 0)
	a.Label("q2_st_skip")
	a.SMovB32(rdna4.RegExecLo, mud2SSaveExec)
	a.SWaitDSCnt(0)
}

func (b *moeUniqDownQ20RawBuilder) emitDotQ2(t uint32) {
	a := b.a
	a.VMovB32(mud2VT0, rdna4.SImm(0))
	a.VMovB32(mud2VT1, rdna4.SImm(0))
	for p := range uint32(8) {
		a.VFmaMixF32Lo16(mud2VT0, rdna4.VReg(mud2VW+8+p), rdna4.VReg(mud2VX+p*2+0), rdna4.VReg(mud2VT0))
		a.VFmaMixF32Hi16(mud2VT1, rdna4.VReg(mud2VW+8+p), rdna4.VReg(mud2VX+p*2+1), rdna4.VReg(mud2VT1))
	}
	a.VAddF32(mud2VT0, rdna4.VReg(mud2VT0), mud2VT1)
	a.VFmacF32(mud2VAcc+t, rdna4.VReg(mud2VD), mud2VT0)
}

func (b *moeUniqDownQ20RawBuilder) emitChunkLoop() {
	a := b.a
	a.VMovB32(mud2VC, rdna4.VReg(mud2VLane8))
	a.Label("q2_cloop")
	a.VCmpGtU32(mud2SNChunks, mud2VC)
	a.SAndSaveExecB32(mud2SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("q2_cdone")

	a.VLshrrevB32(mud2VT0, rdna4.SImm(2), mud2VC)
	a.VAndB32(mud2VT1, rdna4.SImm(3), mud2VC)
	a.VMadU32U24Lit(mud2VT2, rdna4.VReg(mud2VT0), 18, rdna4.VReg(mud2VRQuadB))
	a.VLshlrevB32(mud2VT3, rdna4.SImm(2), mud2VT1)
	a.VAddNcU32(mud2VT3, rdna4.VReg(mud2VT2), mud2VT3)

	a.SClause(4)
	a.DSLoadU16(mud2VD, mud2VT2, 0)
	a.DSLoadU8(mud2VB0, mud2VT3, 2)
	a.DSLoadU8(mud2VB1, mud2VT3, 3)
	a.DSLoadU8(mud2VB2, mud2VT3, 4)
	a.DSLoadU8(mud2VB3, mud2VT3, 5)

	a.VLshlrevB32(mud2VXOff, rdna4.SImm(8), mud2VT0)
	a.VLshlrevB32(mud2VT1, rdna4.SImm(6), mud2VT1)
	a.VAddNcU32(mud2VXOff, rdna4.VReg(mud2VXOff), mud2VT1)

	a.SClause(3)
	a.GlobalLoadB128(mud2VX+0, mud2VXOff, mud2SXTok0, 0)
	a.GlobalLoadB128(mud2VX+4, mud2VXOff, mud2SXTok0, 16)
	a.GlobalLoadB128(mud2VX+8, mud2VXOff, mud2SXTok0, 32)
	a.GlobalLoadB128(mud2VX+12, mud2VXOff, mud2SXTok0, 48)

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(mud2VD, rdna4.VReg(mud2VD), false)

	for k := range uint32(4) {
		a.VAndB32(mud2VT0, rdna4.SImm(15), mud2VB0+k)
		a.VLshlrevB32(mud2VT0, rdna4.SImm(2), mud2VT0)
		a.VLshrrevB32(mud2VT1, rdna4.SImm(4), mud2VB0+k)
		a.VLshlrevB32(mud2VT1, rdna4.SImm(2), mud2VT1)
		a.DSLoadB32(mud2VW+8+k*2+0, mud2VT0, mud2LDSLut)
		a.DSLoadB32(mud2VW+8+k*2+1, mud2VT1, mud2LDSLut)
	}
	a.SWaitDSCnt(0)

	a.SWaitLoadCnt(0)
	b.emitDotQ2(0)

	for t := uint32(1); t < 4; t++ {
		a.SCmpLeU32(mud2SCount, rdna4.SImm(t))
		a.SCBranchSCC1("q2_tdone")
		a.SClause(3)
		a.GlobalLoadB128(mud2VX+0, mud2VXOff, mud2SXTok0+t*2, 0)
		a.GlobalLoadB128(mud2VX+4, mud2VXOff, mud2SXTok0+t*2, 16)
		a.GlobalLoadB128(mud2VX+8, mud2VXOff, mud2SXTok0+t*2, 32)
		a.GlobalLoadB128(mud2VX+12, mud2VXOff, mud2SXTok0+t*2, 48)
		a.SWaitLoadCnt(0)
		b.emitDotQ2(t)
	}
	a.Label("q2_tdone")

	a.VAddNcU32(mud2VC, rdna4.SImm(8), mud2VC)
	a.SMovB32(rdna4.RegExecLo, mud2SSaveExec)
	a.SBranch("q2_cloop")
	a.Label("q2_cdone")
	a.SMovB32(rdna4.RegExecLo, mud2SSaveExec)
}

func (b *moeUniqDownQ20RawBuilder) emitReduceStore() {
	a := b.a
	a.VAddNcU32(mud2VB0, mud2SRowWaveBase, mud2VRQuad)
	a.VCmpEqU32(rdna4.SImm(0), mud2VLane8)
	a.SMovB32(mud2SSaveExec2, rdna4.RegVccLo)
	a.VCmpGtU32(mud2SRows, mud2VB0)
	a.SAndB32(mud2SSaveExec2, mud2SSaveExec2, rdna4.RegVccLo)

	for k := range uint32(4) {
		if k > 0 {
			a.SCmpLeU32(mud2SCount, rdna4.SImm(k))
			a.SCBranchSCC1("q2_edone")
		}
		a.VMovB32DPP(mud2VT0, mud2VAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(mud2VAcc+k, rdna4.VReg(mud2VAcc+k), mud2VT0)
		a.VMovB32DPP(mud2VT0, mud2VAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(mud2VAcc+k, rdna4.VReg(mud2VAcc+k), mud2VT0)
		a.DSSwizzleB32(mud2VT0, mud2VAcc+k, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(mud2VAcc+k, rdna4.VReg(mud2VAcc+k), mud2VT0)

		a.SAndSaveExecB32(mud2SSaveExec, mud2SSaveExec2)
		a.SCBranchExecZ(fmt.Sprintf("q2_sk_%d", k))
		a.SMulI32(mud2STmp0, mud2SHid0+k, mud2SRows)
		a.VAddNcU32(mud2VT0, mud2STmp0, mud2VB0)
		a.VLshlrevB32(mud2VT0, rdna4.SImm(2), mud2VT0)
		a.GlobalStoreB32(mud2VT0, mud2VAcc+k, mud2SOutLo, 0)
		a.Label(fmt.Sprintf("q2_sk_%d", k))
		a.SMovB32(rdna4.RegExecLo, mud2SSaveExec)
	}
	a.Label("q2_edone")
}
