package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mq50WaveBytes uint32 = 896

	mq50SPlanLo      = 4
	mq50SPlanHi      = 5
	mq50SRngLo       = 6
	mq50SHidBaseLo   = 8
	mq50SHidBaseHi   = 9
	mq50SOutLo       = 10
	mq50SLutLo       = 12
	mq50STotHits     = 16
	mq50SRows        = 17
	mq50SCols        = 18
	mq50SPlanPtrLo   = 20
	mq50SPlanPtrHi   = 21
	mq50STmp0        = 22
	mq50STmp1        = 23
	mq50SDAddrLo     = 24
	mq50SDAddrHi     = 25
	mq50SP1AddrLo    = 26
	mq50SP1AddrHi    = 27
	mq50SCount       = 28
	mq50SSubID       = 29
	mq50SRowWaveBase = 30
	mq50SNb          = 31
	mq50SRowBytes    = 32
	mq50SNChunks     = 33
	mq50SRemV4       = 34
	mq50SSubBase     = 35
	mq50SHid0        = 36
	mq50SXTok0       = 40
	mq50SSaveExec    = 48
	mq50SSaveExec2   = 49
	mq50SNeg16       = 50
	mq50SRow0        = 51
	mq50SRow1        = 52

	mq50VAcc    = 0
	mq50VP0     = 4
	mq50VPLast  = 8
	mq50VXLo    = 12
	mq50VXHi    = 16
	mq50VLo     = 20
	mq50VHi     = 24
	mq50VLid    = 28
	mq50VLane   = 29
	mq50VLdOff0 = 30
	mq50VLdOff1 = 31
	mq50VSmWr0  = 32
	mq50VSmWr1  = 33
	mq50VRHalfB = 34
	mq50VLane16 = 35
	mq50VC      = 36
	mq50VD      = 37
	mq50VB0     = 38
	mq50VB1     = 39
	mq50VB2     = 40
	mq50VB3     = 41
	mq50VQhLo   = 42
	mq50VQhHi   = 43
	mq50VT0     = 44
	mq50VT1     = 45
	mq50VT2     = 46
	mq50VT3     = 47
	mq50VXOff   = 48
	mq50VRHalf  = 49
	mq50VJBase  = 50
)

type moeQ50DownBuilder struct {
	a *rdna4.Asm
}

// BuildMoEUniqDownV2Q50RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Unique MoE Down kernel for Q5_0 weights (16 rows/WG = 4 rows/wave, 2 pairs of 2 rows/wave).
// 100% compatible with BatchMultiExpertPushConst (64 B) & Grid = (ceil(Rows/16), NumUnique, 1), localX = 128.
// Uses scalar early-exit, SGPR pointers, 128-bit DSStoreB128 staging (pair1 prefetched during pair0),
// hardware DSLoadU16/DSLoadU8 (zero unaligned shift/extract), and 64 VGPRs (W/SM=16!).
func BuildMoEUniqDownV2Q50RawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d", gguf.TypeQ5_0)

	b := &moeQ50DownBuilder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitLoadPair(mq50SDAddrLo, "p0_ld_skip")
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
		panic(fmt.Sprintf("BuildMoEUniqDownV2Q50RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
		SGPRCount:     64,
		LDSBytes:      3584,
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

func (b *moeQ50DownBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(mq50VLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(mq50SPlanLo, 0, 0x00)
	a.SLoadB128(mq50SHidBaseLo, 0, 0x10)
	a.SLoadB128(mq50SLutLo, 0, 0x20)
	a.SLoadB128(mq50STotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(mq50STotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(mq50STotHits, mq50SRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, mq50STotHits)
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(mq50STmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(mq50SPlanPtrLo, mq50SPlanLo, mq50STmp0)
	a.SAddCoCiU32(mq50SPlanPtrHi, mq50SPlanHi, rdna4.SImm(0))
	a.SLoadB64(mq50SDAddrLo, mq50SPlanPtrLo, 0x10)
	a.SLoadB32(mq50SCount, mq50SPlanPtrLo, 0x18)
	a.SLoadB128(mq50SHid0, mq50SPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(mq50VT0, rdna4.SImm(5), mq50VLid)
	a.VReadLaneB32(mq50SSubID, mq50VT0, rdna4.SImm(0))
	a.VAndB32(mq50VLane, rdna4.SImm(31), mq50VLid)
	a.VLshrrevB32(mq50VRHalf, rdna4.SImm(4), mq50VLane)
	a.VAndB32(mq50VLane16, rdna4.SImm(15), mq50VLane)

	a.SLshlB32(mq50SRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(mq50STmp0, mq50SSubID, rdna4.SImm(2))
	a.SAddCoU32(mq50SRowWaveBase, mq50SRowWaveBase, mq50STmp0)
	a.SCmpGeU32(mq50SRowWaveBase, mq50SRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(mq50SNb, mq50SCols, rdna4.SImm(5))
	a.SMulI32Lit(mq50SRowBytes, mq50SNb, 22)
	a.SLshlB32(mq50SNChunks, mq50SNb, rdna4.SImm(2))
	a.SMulI32Lit(mq50SSubBase, mq50SSubID, mq50WaveBytes)
	a.SMovB32Lit(mq50SNeg16, 0xC1800000)

	a.SLshrB32(mq50STmp0, mq50SRowBytes, rdna4.SImm(3))
	a.SSubCoU32(mq50SRemV4, mq50STmp0, rdna4.SImm(32))
	a.SCmpGeU32(mq50STmp0, rdna4.SImm(32))
	a.SCSelectB32(mq50SRemV4, mq50SRemV4, rdna4.SImm(0))

	a.SLshlB32(mq50STmp1, mq50SCols, rdna4.SImm(2))
	for k := range uint32(4) {
		a.SMulI32(mq50STmp0, mq50SHid0+k, mq50STmp1)
		a.SMulHiU32(mq50SSaveExec, mq50SHid0+k, mq50STmp1)
		a.SAddCoU32(mq50SXTok0+k*2, mq50SHidBaseLo, mq50STmp0)
		a.SAddCoCiU32(mq50SXTok0+k*2+1, mq50SHidBaseHi, mq50SSaveExec)
	}

	a.SMulI32(mq50STmp0, mq50SRowWaveBase, mq50SRowBytes)
	a.SMulHiU32(mq50STmp1, mq50SRowWaveBase, mq50SRowBytes)
	a.SAddCoU32(mq50SDAddrLo, mq50SDAddrLo, mq50STmp0)
	a.SAddCoCiU32(mq50SDAddrHi, mq50SDAddrHi, mq50STmp1)
	a.SLshlB32(mq50STmp0, mq50SRowBytes, rdna4.SImm(1))
	a.SAddCoU32(mq50SP1AddrLo, mq50SDAddrLo, mq50STmp0)
	a.SAddCoCiU32(mq50SP1AddrHi, mq50SDAddrHi, rdna4.SImm(0))

	a.VLshlrevB32(mq50VLdOff0, rdna4.SImm(4), mq50VLane)
	a.VAddNcU32Lit(mq50VLdOff1, 512, mq50VLdOff0)
	a.VAddNcU32(mq50VSmWr0, mq50SSubBase, mq50VLdOff0)
	a.VAddNcU32(mq50VSmWr1, mq50SSubBase, mq50VLdOff1)
	a.VMulLoU32(mq50VRHalfB, rdna4.VReg(mq50VRHalf), mq50SRowBytes)
	a.VAddNcU32(mq50VRHalfB, mq50SSubBase, mq50VRHalfB)

	a.VCmpGtU32(mq50SRemV4, mq50VLane)
	a.SMovB32(mq50SSaveExec2, rdna4.RegVccLo)
}

func (b *moeQ50DownBuilder) emitLoadPair(sAddrLo uint32, tag string) {
	a := b.a
	a.GlobalLoadB128Ex(mq50VP0, mq50VLdOff0, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(mq50SSaveExec, mq50SSaveExec2)
	a.SCBranchExecZ(tag)
	a.GlobalLoadB128Ex(mq50VPLast, mq50VLdOff1, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mq50SSaveExec)
}

func (b *moeQ50DownBuilder) emitCommitPair(tag string) {
	a := b.a
	a.DSStoreB128(mq50VSmWr0, mq50VP0, 0)
	a.SAndSaveExecB32(mq50SSaveExec, mq50SSaveExec2)
	a.SCBranchExecZ(tag)
	a.DSStoreB128(mq50VSmWr1, mq50VPLast, 0)
	a.Label(tag)
	a.SMovB32(rdna4.RegExecLo, mq50SSaveExec)
	a.SWaitDSCnt(0)
}

func (b *moeQ50DownBuilder) emitUnpackQ5Block() {
	a := b.a
	a.VLshrrevB32(mq50VT0, rdna4.SImm(2), mq50VC)
	a.VAndB32(mq50VT1, rdna4.SImm(3), mq50VC)
	a.VLshlrevB32(mq50VJBase, rdna4.SImm(2), mq50VT1)
	a.VMadU32U24Lit(mq50VT2, rdna4.VReg(mq50VT0), 22, rdna4.VReg(mq50VRHalfB))
	a.VAddNcU32(mq50VT3, rdna4.VReg(mq50VT2), mq50VJBase)

	a.SClause(6)
	a.DSLoadU16(mq50VD, mq50VT2, 0)
	a.DSLoadU16(mq50VQhLo, mq50VT2, 2)
	a.DSLoadU16(mq50VQhHi, mq50VT2, 4)
	a.DSLoadU8(mq50VB0, mq50VT3, 6)
	a.DSLoadU8(mq50VB1, mq50VT3, 7)
	a.DSLoadU8(mq50VB2, mq50VT3, 8)
	a.DSLoadU8(mq50VB3, mq50VT3, 9)

	a.VLshlrevB32(mq50VXOff, rdna4.SImm(7), mq50VT0)
	a.VLshlrevB32(mq50VT1, rdna4.SImm(4), mq50VT1)
	a.VAddNcU32(mq50VXOff, rdna4.VReg(mq50VXOff), mq50VT1)

	a.SClause(1)
	a.GlobalLoadB128(mq50VXLo, mq50VXOff, mq50SXTok0, 0)
	a.GlobalLoadB128(mq50VXHi, mq50VXOff, mq50SXTok0, 64)

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(mq50VD, rdna4.VReg(mq50VD), false)
	a.VLshrrevB32(mq50VQhLo, rdna4.VReg(mq50VJBase), mq50VQhLo)
	a.VLshrrevB32(mq50VQhHi, rdna4.VReg(mq50VJBase), mq50VQhHi)

	for k := range uint32(4) {
		a.VAndB32(mq50VT0, rdna4.SImm(15), mq50VB0+k)
		if k == 0 {
			a.VAndB32(mq50VT1, rdna4.SImm(1), mq50VQhLo)
		} else {
			a.VBfeU32(mq50VT1, rdna4.VReg(mq50VQhLo), rdna4.SImm(k), rdna4.SImm(1))
		}
		a.VLshlAddU32(mq50VT0, rdna4.VReg(mq50VT1), rdna4.SImm(4), rdna4.VReg(mq50VT0))
		a.VCvtF32U32(mq50VLo+k, rdna4.VReg(mq50VT0))
		a.VAddF32(mq50VLo+k, mq50SNeg16, mq50VLo+k)

		a.VLshrrevB32(mq50VT0, rdna4.SImm(4), mq50VB0+k)
		if k == 0 {
			a.VAndB32(mq50VT1, rdna4.SImm(1), mq50VQhHi)
		} else {
			a.VBfeU32(mq50VT1, rdna4.VReg(mq50VQhHi), rdna4.SImm(k), rdna4.SImm(1))
		}
		a.VLshlAddU32(mq50VT0, rdna4.VReg(mq50VT1), rdna4.SImm(4), rdna4.VReg(mq50VT0))
		a.VCvtF32U32(mq50VHi+k, rdna4.VReg(mq50VT0))
		a.VAddF32(mq50VHi+k, mq50SNeg16, mq50VHi+k)
	}
}

func (b *moeQ50DownBuilder) emitDot(t uint32) {
	a := b.a
	a.VMulF32(mq50VT0, rdna4.VReg(mq50VLo+0), mq50VXLo+0)
	a.VMulF32(mq50VT1, rdna4.VReg(mq50VHi+0), mq50VXHi+0)
	for k := uint32(1); k < 4; k++ {
		a.VFmacF32(mq50VT0, rdna4.VReg(mq50VLo+k), mq50VXLo+k)
		a.VFmacF32(mq50VT1, rdna4.VReg(mq50VHi+k), mq50VXHi+k)
	}
	a.VAddF32(mq50VT0, rdna4.VReg(mq50VT0), mq50VT1)
	a.VFmacF32(mq50VAcc+t, rdna4.VReg(mq50VD), mq50VT0)
}

func (b *moeQ50DownBuilder) emitEvalPair(pairIdx uint32, prefetchNext bool) {
	a := b.a
	for k := range uint32(4) {
		a.VMovB32(mq50VAcc+k, rdna4.SImm(0))
	}
	a.VMovB32(mq50VC, rdna4.VReg(mq50VLane16))
	a.Label(fmt.Sprintf("p%d_cloop", pairIdx))
	a.VCmpGtU32(mq50SNChunks, mq50VC)
	a.SAndSaveExecB32(mq50SSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(fmt.Sprintf("p%d_cdone", pairIdx))

	b.emitUnpackQ5Block()
	a.SWaitLoadCnt(0)
	b.emitDot(0)

	for t := uint32(1); t < 4; t++ {
		a.SCmpLeU32(mq50SCount, rdna4.SImm(t))
		a.SCBranchSCC1(fmt.Sprintf("p%d_tdone", pairIdx))
		a.SClause(1)
		a.GlobalLoadB128(mq50VXLo, mq50VXOff, mq50SXTok0+t*2, 0)
		a.GlobalLoadB128(mq50VXHi, mq50VXOff, mq50SXTok0+t*2, 64)
		a.SWaitLoadCnt(0)
		b.emitDot(t)
	}
	a.Label(fmt.Sprintf("p%d_tdone", pairIdx))

	a.VAddNcU32(mq50VC, rdna4.SImm(16), mq50VC)
	a.SMovB32(rdna4.RegExecLo, mq50SSaveExec)
	a.SBranch(fmt.Sprintf("p%d_cloop", pairIdx))
	a.Label(fmt.Sprintf("p%d_cdone", pairIdx))
	a.SMovB32(rdna4.RegExecLo, mq50SSaveExec)

	if prefetchNext {
		a.SAddCoU32(mq50STmp0, mq50SRowWaveBase, rdna4.SImm(2))
		a.SCmpLtU32(mq50STmp0, mq50SRows)
		a.SCBranchSCC0("skip_p1_pref")
		b.emitLoadPair(mq50SP1AddrLo, "p1_ld_skip")
		a.Label("skip_p1_pref")
	}

	b.emitReduceStorePair(pairIdx)

	if prefetchNext {
		a.SAddCoU32(mq50STmp0, mq50SRowWaveBase, rdna4.SImm(2))
		a.SCmpLtU32(mq50STmp0, mq50SRows)
		a.SCBranchSCC0("all_done")
		a.SWaitLoadCnt(0)
		b.emitCommitPair("p1_st_skip")
	}
}

func (b *moeQ50DownBuilder) emitReduceStorePair(pairIdx uint32) {
	a := b.a
	a.SAddCoU32(mq50SRow0, mq50SRowWaveBase, rdna4.SImm(pairIdx*2))
	a.SAddCoU32(mq50SRow1, mq50SRow0, rdna4.SImm(1))
	for k := range uint32(4) {
		if k > 0 {
			a.SCmpLeU32(mq50SCount, rdna4.SImm(k))
			a.SCBranchSCC1(fmt.Sprintf("p%d_edone", pairIdx))
		}
		a.VMovB32DPP(mq50VT0, mq50VAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(mq50VAcc+k, rdna4.VReg(mq50VAcc+k), mq50VT0)
		a.VMovB32DPP(mq50VT0, mq50VAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(mq50VAcc+k, rdna4.VReg(mq50VAcc+k), mq50VT0)
		a.DSSwizzleB32(mq50VT0, mq50VAcc+k, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(mq50VAcc+k, rdna4.VReg(mq50VAcc+k), mq50VT0)
		a.DSSwizzleB32(mq50VT0, mq50VAcc+k, 0x201F)
		a.SWaitDSCnt(0)
		a.VAddF32(mq50VAcc+k, rdna4.VReg(mq50VAcc+k), mq50VT0)

		a.SMulI32(mq50STmp0, mq50SHid0+k, mq50SRows)
		a.SAddCoU32(mq50STmp1, mq50STmp0, mq50SRow0)
		a.SLshlB32(mq50STmp1, mq50STmp1, rdna4.SImm(2))
		a.SCmpLtU32(mq50SRow0, mq50SRows)
		a.SCBranchSCC0(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(mq50VT0, mq50STmp1)
		a.GlobalStoreB32(mq50VT0, mq50VAcc+k, mq50SOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))

		a.SCmpLtU32(mq50SRow1, mq50SRows)
		a.SCBranchSCC0(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
		a.SAddCoU32(mq50STmp1, mq50STmp0, mq50SRow1)
		a.SLshlB32(mq50STmp1, mq50STmp1, rdna4.SImm(2))
		a.SMovB32Lit(rdna4.RegExecLo, 0x00010000)
		a.VMovB32(mq50VT0, mq50STmp1)
		a.GlobalStoreB32(mq50VT0, mq50VAcc+k, mq50SOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
	}
	a.Label(fmt.Sprintf("p%d_edone", pairIdx))
}
