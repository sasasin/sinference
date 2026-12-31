package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

type globalBarrierArgs struct {
	tag      string
	sBarLo   uint32
	sNumWGs  uint32
	sSubID   uint32
	sTmp0    uint32
	vInitGen uint32
	vT0      uint32
	vT1      uint32
	vT2      uint32
}

// emitGlobalBarrier emits a lock-free sense-reversing device-wide barrier across sNumWGs
// resident workgroups on sBarLo (64 B VRAM: [0]=arrival count, [1]=generation counter).
// Precondition: thread 0 (subID==0 && lane==0) already loaded initGen into vInitGen before
// any workgroup wrote Phase-1 data. All Phase-1 stores must use ScopeDEV.
func emitGlobalBarrier(a *rdna4.Asm, g globalBarrierArgs) {
	a.SWaitStoreCnt(0)
	a.SBarrier()

	a.SCmpEqU32(g.sSubID, rdna4.SImm(0))
	a.SCBranchSCC0(g.tag + "_wait_wg")

	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(g.vT0, rdna4.SImm(0))
	a.VMovB32(g.vT1, rdna4.SImm(1))
	a.VAddNcU32(g.vInitGen, rdna4.SImm(1), g.vInitGen)
	a.GlobalAtomicAddU32(g.vT2, g.vT0, g.vT1, g.sBarLo, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: rdna4.ScopeDEV})
	a.SWaitLoadCnt(0)

	a.SSubCoU32(g.sTmp0, g.sNumWGs, rdna4.SImm(1))
	a.VCmpEqU32(g.sTmp0, g.vT2)
	a.SCBranchVccZ(g.tag + "_spin")

	a.VMovB32(g.vT1, rdna4.SImm(0))
	a.GlobalAtomicSwapB32(g.vT2, g.vT0, g.vT1, g.sBarLo, rdna4.AtomicOpts{Off: 0, Ret: false, Scope: rdna4.ScopeDEV})
	a.SWaitStoreCnt(0)
	a.GlobalAtomicSwapB32(g.vT2, g.vT0, g.vInitGen, g.sBarLo, rdna4.AtomicOpts{Off: 4, Ret: false, Scope: rdna4.ScopeDEV})
	a.SWaitStoreCnt(0)
	a.SBranch(g.tag + "_done")

	a.Label(g.tag + "_spin")
	a.GlobalLoadB32Ex(g.vT2, g.vT0, g.sBarLo, 4, rdna4.THDefault, rdna4.ScopeDEV)
	a.SWaitLoadCnt(0)
	a.VCmpEqU32(rdna4.VReg(g.vInitGen), g.vT2)
	a.SCBranchVccNZ(g.tag + "_done")
	a.SSleep(1)
	a.SBranch(g.tag + "_spin")

	a.Label(g.tag + "_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label(g.tag + "_wait_wg")
	a.SBarrier()
}

const (
	hcwnD          = 2560
	hcwnHCD        = 10240
	hcwnRowBytesQ8 = (hcwnHCD / 32) * 34
	hcwnScBytesQ8  = (hcwnHCD / 32) * 2
	hcwnInjRowB    = hcwnHCD * 2

	hcwnLDSBytes     uint32 = 32768
	hcwnLDSRed       uint16 = 0
	hcwnBitsNegLog2E uint32 = 0xBFB8AA3B
	hcwnBitsQuarter  uint32 = 0x3E800000
	hcwnBitsEps      uint32 = 0x358637BD

	hcwnSRLo        = 4
	hcwnSRHi        = 5
	hcwnSXNLo       = 6
	hcwnSXNHi       = 7
	hcwnSNWLo       = 8
	hcwnSNWHi       = 9
	hcwnSPrevLo     = 10
	hcwnSPrevHi     = 11
	hcwnSInjLo      = 12
	hcwnSInjHi      = 13
	hcwnSEspDirLo   = 14
	hcwnSEspFlgLo   = 16
	hcwnSMissLo     = 18
	hcwnSMissHi     = 19
	hcwnSHdrLo      = 20
	hcwnSWDownLo    = 22
	hcwnSWDownHi    = 23
	hcwnSYDownLo    = 24
	hcwnSWInjLo     = 26
	hcwnSWInjHi     = 27
	hcwnSYInjLo     = 28
	hcwnSBarLo      = 30
	hcwnSBatchT     = 32
	hcwnSHasPrev    = 33
	hcwnSEspScale   = 34
	hcwnSSubID      = 36
	hcwnSRLocal     = 37
	hcwnSKHalf      = 38
	hcwnSRow        = 39
	hcwnSIsInjWave  = 40
	hcwnSScLo       = 42
	hcwnSScHi       = 43
	hcwnSQsLo       = 44
	hcwnSQsHi       = 45
	hcwnSInjWPtrLo  = 46
	hcwnSInjWPtrHi  = 47
	hcwnSIter       = 48
	hcwnSHasNext    = 49
	hcwnSSaveExec   = 50
	hcwnSTmp0       = 52
	hcwnSTmp1       = 53
	hcwnSTokXLo     = 54
	hcwnSTokXHi     = 55
	hcwnSHalfOff    = 56
	hcwnSPrefetched = 57
	hcwnSNumWGs     = 58
	hcwnSTok        = 59
	hcwnSC          = 60
	hcwnSScVal      = 61
	hcwnSAddMiss    = 62
	hcwnSEspFlag    = 63
	hcwnSM0         = 64
	hcwnSM1         = 65
	hcwnSM2         = 66
	hcwnSInjIdx     = 67
	hcwnSQuarter    = 68
	hcwnSNegLog2E   = 69
	hcwnSLim        = 70

	hcwnSRPtrLo  = 42
	hcwnSRPtrHi  = 43
	hcwnSXNPtrLo = 44
	hcwnSXNPtrHi = 45
	hcwnSNWPtrLo = 46
	hcwnSNWPtrHi = 47
	hcwnSPPtrLo  = 54
	hcwnSPPtrHi  = 55
	hcwnSMPtrLo  = 72
	hcwnSMPtrHi  = 73

	hcwnVAcc     = 0
	hcwnVPrefQ   = 16
	hcwnVCurQ    = 20
	hcwnVW       = 24
	hcwnVX0      = 40
	hcwnVX1      = 44
	hcwnVInjAcc  = 48
	hcwnVInjW    = 64
	hcwnVPrefD   = 72
	hcwnVCurD    = 73
	hcwnVLid     = 74
	hcwnVLane    = 75
	hcwnVQsOff   = 76
	hcwnVScOff   = 77
	hcwnVXOff    = 78
	hcwnVRdXOff  = 79
	hcwnVT0      = 80
	hcwnVT1      = 81
	hcwnVT2      = 82
	hcwnVT3      = 83
	hcwnVT4      = 84
	hcwnVSmXWr   = 88
	hcwnVInitGen = 89
	hcwnVInjOff  = 90

	hcwnPR0 = 0
	hcwnPP0 = 12
	hcwnPM0 = 24
)

type hcWNDownDynBuilder struct {
	a             *rdna4.Asm
	fuseWriteNorm bool
	loadScope     uint32
}

func (b *hcWNDownDynBuilder) emitLoadWDown(q, d uint32) {
	a := b.a
	a.SClause(1)
	a.GlobalLoadB128Ex(q, hcwnVQsOff, hcwnSQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16(d, hcwnVScOff, hcwnSScLo, 0)
}

func (b *hcWNDownDynBuilder) emitLoadWInj(tag string) {
	a := b.a
	a.SCmpEqU32(hcwnSIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1(tag + "_noinj")
	a.SClause(1)
	a.GlobalLoadB128Ex(hcwnVInjW+0, hcwnVInjOff, hcwnSInjWPtrLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(hcwnVInjW+4, hcwnVInjOff, hcwnSInjWPtrLo, 16, rdna4.THDefault, rdna4.ScopeCU)
	a.Label(tag + "_noinj")
}

func (b *hcWNDownDynBuilder) emitLoadW512(q, d uint32, tag string) {
	b.emitLoadWDown(q, d)
	b.emitLoadWInj(tag)
}

func (b *hcWNDownDynBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(hcwnVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)

	a.SLoadB128(hcwnSRLo, 0, 0x00)
	a.SLoadB128(hcwnSNWLo, 0, 0x10)
	a.SLoadB128(hcwnSInjLo, 0, 0x20)
	a.SLoadB128(hcwnSEspFlgLo, 0, 0x30)
	a.SLoadB128(hcwnSHdrLo, 0, 0x40)
	a.SLoadB128(hcwnSYDownLo, 0, 0x50)
	a.SLoadB128(hcwnSYInjLo, 0, 0x60)
	a.SLoadB128(hcwnSBatchT, 0, 0x70)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(hcwnSBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(hcwnVT0, rdna4.SImm(5), hcwnVLid)
	a.VReadFirstLaneB32(hcwnSSubID, hcwnVT0)
	a.VAndB32(hcwnVLane, rdna4.SImm(31), hcwnVLid)

	a.SLshrB32(hcwnSRLocal, hcwnSSubID, rdna4.SImm(1))
	a.SAndB32(hcwnSKHalf, hcwnSSubID, rdna4.SImm(1))
	a.SMulI32Lit(hcwnSRow, 2, 5)
	a.SAddCoU32(hcwnSRow, hcwnSRow, hcwnSRLocal)
	a.SLshlB32(hcwnSHalfOff, hcwnSKHalf, rdna4.SImm(14))

	a.SMovB32(hcwnSIsInjWave, rdna4.SImm(0))
	a.SCmpLtU32(2, rdna4.SImm(4))
	a.SCBranchSCC0("not_inj_w")
	a.SCmpEqU32(hcwnSRLocal, rdna4.SImm(0))
	a.SCBranchSCC0("not_inj_w")
	a.SOrB32(hcwnSTmp0, hcwnSWInjLo, hcwnSWInjHi)
	a.SCmpLgU32(hcwnSTmp0, rdna4.SImm(0))
	a.SCSelectB32(hcwnSIsInjWave, rdna4.SImm(1), rdna4.SImm(0))
	a.Label("not_inj_w")

	a.VLshlrevB32(hcwnVQsOff, rdna4.SImm(4), hcwnVLane)
	a.VLshrrevB32(hcwnVScOff, rdna4.SImm(1), hcwnVLane)
	a.VLshlrevB32(hcwnVScOff, rdna4.SImm(1), hcwnVScOff)
	a.VLshlrevB32(hcwnVInjOff, rdna4.SImm(5), hcwnVLane)
}

func (b *hcWNDownDynBuilder) emitPhase1Load3(vDst, sBaseLo, scope uint32, tag string) {
	a := b.a
	a.SAndSaveExecB32(hcwnSSaveExec, hcwnSM0)
	a.SCBranchExecZ(tag + "_sk0")
	a.GlobalLoadB128Ex(vDst+0, hcwnVXOff, sBaseLo, 0, 0, scope)
	a.Label(tag + "_sk0")
	a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)

	a.SAndSaveExecB32(hcwnSSaveExec, hcwnSM1)
	a.SCBranchExecZ(tag + "_sk1")
	a.VAddNcU32Lit(hcwnVT0, 4096, hcwnVXOff)
	a.GlobalLoadB128Ex(vDst+4, hcwnVT0, sBaseLo, 0, 0, scope)
	a.Label(tag + "_sk1")
	a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)

	a.SAndSaveExecB32(hcwnSSaveExec, hcwnSM2)
	a.SCBranchExecZ(tag + "_sk2")
	a.VAddNcU32Lit(hcwnVT1, 8192, hcwnVXOff)
	a.GlobalLoadB128Ex(vDst+8, hcwnVT1, sBaseLo, 0, 0, scope)
	a.Label(tag + "_sk2")
	a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)
}

func (b *hcWNDownDynBuilder) emitPhase1Store3Dev(vSrc, sBaseLo uint32, tag string) {
	a := b.a
	a.SAndSaveExecB32(hcwnSSaveExec, hcwnSM0)
	a.SCBranchExecZ(tag + "_sk0")
	a.GlobalStoreB128Ex(hcwnVXOff, vSrc+0, sBaseLo, 0, 0, rdna4.ScopeDEV)
	a.Label(tag + "_sk0")
	a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)

	a.SAndSaveExecB32(hcwnSSaveExec, hcwnSM1)
	a.SCBranchExecZ(tag + "_sk1")
	a.VAddNcU32Lit(hcwnVT0, 4096, hcwnVXOff)
	a.GlobalStoreB128Ex(hcwnVT0, vSrc+4, sBaseLo, 0, 0, rdna4.ScopeDEV)
	a.Label(tag + "_sk1")
	a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)

	a.SAndSaveExecB32(hcwnSSaveExec, hcwnSM2)
	a.SCBranchExecZ(tag + "_sk2")
	a.VAddNcU32Lit(hcwnVT1, 8192, hcwnVXOff)
	a.GlobalStoreB128Ex(hcwnVT1, vSrc+8, sBaseLo, 0, 0, rdna4.ScopeDEV)
	a.Label(tag + "_sk2")
	a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)
}

func (b *hcWNDownDynBuilder) emitPhase1WGSum(tag string, needPostBarrier bool) {
	a := b.a
	a.SCmpLtU32(hcwnSSubID, rdna4.SImm(8))
	a.SCBranchSCC0(tag + "_sk_wr")
	rdna4.EmitWave32ReduceSumF32(a, hcwnVT0, hcwnVT1)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(hcwnSTmp0, hcwnSSubID, rdna4.SImm(2))
	a.VMovB32(hcwnVT1, hcwnSTmp0)
	a.DSStoreB32(hcwnVT1, hcwnVT0, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label(tag + "_sk_wr")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.VMovB32(hcwnVT1, rdna4.SImm(0))
	a.SClause(1)
	a.DSLoadB128(hcwnPM0+0, hcwnVT1, 0)
	a.DSLoadB128(hcwnPM0+4, hcwnVT1, 16)
	a.SWaitDSCnt(0)
	a.VAddF32(hcwnPM0+0, rdna4.VReg(hcwnPM0+0), hcwnPM0+1)
	a.VAddF32(hcwnPM0+2, rdna4.VReg(hcwnPM0+2), hcwnPM0+3)
	a.VAddF32(hcwnPM0+4, rdna4.VReg(hcwnPM0+4), hcwnPM0+5)
	a.VAddF32(hcwnPM0+6, rdna4.VReg(hcwnPM0+6), hcwnPM0+7)
	a.VAddF32(hcwnPM0+0, rdna4.VReg(hcwnPM0+0), hcwnPM0+2)
	a.VAddF32(hcwnPM0+4, rdna4.VReg(hcwnPM0+4), hcwnPM0+6)
	a.VAddF32(hcwnVT0, rdna4.VReg(hcwnPM0+0), hcwnPM0+4)
	if needPostBarrier {
		a.SBarrier()
	}
}

func (b *hcWNDownDynBuilder) emitPhase1() {
	a := b.a
	a.SCmpEqU32(hcwnSSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_init_gen")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(hcwnVT0, rdna4.SImm(0))
	a.GlobalLoadB32Ex(hcwnVInitGen, hcwnVT0, hcwnSBarLo, 4, rdna4.THDefault, rdna4.ScopeDEV)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("skip_init_gen")

	a.SLshlB32(hcwnSTmp0, hcwnSBatchT, rdna4.SImm(2))
	a.SCmpLtU32(2, hcwnSTmp0)
	a.SCBranchSCC1("do_phase1")

	b.emitPhase1IdlePrefetch()
	a.SBranch("phase1_bar")

	a.Label("do_phase1")
	b.emitPhase1PtrSetup()
	b.emitPhase1Prev()
	b.emitPhase1ESP()
	b.emitPhase1Norm()

	a.Label("phase1_bar")
	a.SMovB32Lit(hcwnSNumWGs, 64)
	emitGlobalBarrier(a, globalBarrierArgs{
		tag:      "hc_gbar",
		sBarLo:   hcwnSBarLo,
		sNumWGs:  hcwnSNumWGs,
		sSubID:   hcwnSSubID,
		sTmp0:    hcwnSTmp0,
		vInitGen: hcwnVInitGen,
		vT0:      hcwnVT0,
		vT1:      hcwnVT1,
		vT2:      hcwnVT2,
	})
}

func (b *hcWNDownDynBuilder) emitPhase1IdlePrefetch() {
	a := b.a
	a.SMulI32Lit(hcwnSTmp0, hcwnSRow, hcwnRowBytesQ8)
	a.SAddCoU32(hcwnSScLo, hcwnSWDownLo, hcwnSTmp0)
	a.SAddCoCiU32(hcwnSScHi, hcwnSWDownHi, rdna4.SImm(0))
	a.SAddCoU32Lit(hcwnSQsLo, hcwnSScLo, hcwnScBytesQ8)
	a.SAddCoCiU32(hcwnSQsHi, hcwnSScHi, rdna4.SImm(0))
	a.SCmpEqU32(hcwnSKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("idle_kh0")
	a.SAddCoU32Lit(hcwnSQsLo, hcwnSQsLo, 512)
	a.SAddCoCiU32(hcwnSQsHi, hcwnSQsHi, rdna4.SImm(0))
	a.SAddCoU32(hcwnSScLo, hcwnSScLo, rdna4.SImm(32))
	a.SAddCoCiU32(hcwnSScHi, hcwnSScHi, rdna4.SImm(0))
	a.Label("idle_kh0")
	a.SMulI32Lit(hcwnSTmp0, 2, hcwnInjRowB)
	a.SAddCoU32(hcwnSInjWPtrLo, hcwnSWInjLo, hcwnSTmp0)
	a.SAddCoCiU32(hcwnSInjWPtrHi, hcwnSWInjHi, rdna4.SImm(0))
	a.SCmpEqU32(hcwnSKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("idle_ikh0")
	a.SAddCoU32Lit(hcwnSInjWPtrLo, hcwnSInjWPtrLo, 1024)
	a.SAddCoCiU32(hcwnSInjWPtrHi, hcwnSInjWPtrHi, rdna4.SImm(0))
	a.Label("idle_ikh0")
	b.emitLoadW512(hcwnVPrefQ, hcwnVPrefD, "idle_pref")
	a.SMovB32(hcwnSPrefetched, rdna4.SImm(1))
}

func (b *hcWNDownDynBuilder) emitPhase1PtrSetup() {
	a := b.a
	a.SMovB32(hcwnSPrefetched, rdna4.SImm(0))
	a.SAndB32(hcwnSC, 2, rdna4.SImm(3))
	a.SLshrB32(hcwnSTok, 2, rdna4.SImm(2))
	a.SMovB32Lit(hcwnSTmp0, hcwnD*4)

	a.SMulI32(hcwnSTmp1, hcwnSC, hcwnSTmp0)
	a.SAddCoU32(hcwnSNWPtrLo, hcwnSNWLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSNWPtrHi, hcwnSNWHi, rdna4.SImm(0))

	a.SMulI32(hcwnSTmp1, hcwnSTok, hcwnSTmp0)
	a.SAddCoU32(hcwnSPPtrLo, hcwnSPrevLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSPPtrHi, hcwnSPrevHi, rdna4.SImm(0))
	a.SAddCoU32(hcwnSMPtrLo, hcwnSMissLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSMPtrHi, hcwnSMissHi, rdna4.SImm(0))

	a.SLshlB32(hcwnSInjIdx, hcwnSTok, rdna4.SImm(2))
	a.SAddCoU32(hcwnSInjIdx, hcwnSInjIdx, hcwnSC)
	a.SMulI32(hcwnSScVal, hcwnSInjIdx, hcwnSTmp0)
	a.SMulHiU32(hcwnSAddMiss, hcwnSInjIdx, hcwnSTmp0)
	a.SAddCoU32(hcwnSRPtrLo, hcwnSRLo, hcwnSScVal)
	a.SAddCoCiU32(hcwnSRPtrHi, hcwnSRHi, hcwnSAddMiss)
	a.SAddCoU32(hcwnSXNPtrLo, hcwnSXNLo, hcwnSScVal)
	a.SAddCoCiU32(hcwnSXNPtrHi, hcwnSXNHi, hcwnSAddMiss)

	a.SMovB32Lit(hcwnSTmp0, hcwnD/4)
	a.VLshlrevB32(hcwnVXOff, rdna4.SImm(4), hcwnVLid)
	a.VCmpGtU32(hcwnSTmp0, hcwnVLid)
	a.SMovB32(hcwnSM0, rdna4.RegVccLo)
	a.VAddNcU32Lit(hcwnVT0, 256, hcwnVLid)
	a.VCmpGtU32(hcwnSTmp0, hcwnVT0)
	a.SMovB32(hcwnSM1, rdna4.RegVccLo)
	a.VAddNcU32Lit(hcwnVT0, 512, hcwnVLid)
	a.VCmpGtU32(hcwnSTmp0, hcwnVT0)
	a.SMovB32(hcwnSM2, rdna4.RegVccLo)
	a.SCmpLtU32(hcwnSSubID, rdna4.SImm(8))
	a.SCSelectB32(hcwnSTmp0, rdna4.SNeg(-1), rdna4.SImm(0))
	a.SAndB32(hcwnSM0, hcwnSM0, hcwnSTmp0)
	a.SAndB32(hcwnSM1, hcwnSM1, hcwnSTmp0)
	a.SAndB32(hcwnSM2, hcwnSM2, hcwnSTmp0)
}

func (b *hcWNDownDynBuilder) emitPhase1Prev() {
	a := b.a
	b.emitPhase1Load3(hcwnPR0, hcwnSRPtrLo, rdna4.ScopeDEV, "p1_ld_r")

	a.SAndB32(hcwnSTmp0, hcwnSHasPrev, rdna4.SImm(1))
	a.SCmpEqU32(hcwnSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("p1_skip_prev")

	a.SLshlB32(hcwnSTmp1, hcwnSInjIdx, rdna4.SImm(2))
	a.SAddCoU32(hcwnSTmp0, hcwnSInjLo, hcwnSTmp1)
	a.SAddCoCiU32(hcwnSTmp1, hcwnSInjHi, rdna4.SImm(0))
	a.SLoadB32(hcwnSScVal, hcwnSTmp0, 0)

	a.SAndB32(hcwnSTmp0, hcwnSHasPrev, rdna4.SImm(2))
	a.SCmpLgU32(hcwnSTmp0, rdna4.SImm(0))
	a.SCSelectB32(hcwnSAddMiss, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(hcwnSTmp0, hcwnSHasPrev, rdna4.SImm(4))
	a.SCmpEqU32(hcwnSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("p1_skip_hdr")
	a.SLoadB32(hcwnSTmp0, hcwnSHdrLo, 12)
	a.SWaitKMCnt(0)
	a.SCmpLgU32(hcwnSTmp0, rdna4.SImm(0))
	a.SCSelectB32(hcwnSAddMiss, rdna4.SImm(1), rdna4.SImm(0))
	a.Label("p1_skip_hdr")

	b.emitPhase1Load3(hcwnPP0, hcwnSPPtrLo, rdna4.ScopeDEV, "p1_ld_prev")
	a.SCmpEqU32(hcwnSAddMiss, rdna4.SImm(0))
	a.SCBranchSCC1("p1_skip_miss")
	b.emitPhase1Load3(hcwnPM0, hcwnSMPtrLo, rdna4.ScopeSYS, "p1_ld_miss")
	a.Label("p1_skip_miss")

	a.SWaitKMCnt(0)
	a.VMovB32(hcwnVT0, hcwnSScVal)
	a.VMulF32Lit(hcwnVT0, hcwnBitsQuarter, hcwnVT0)
	a.VMulF32Lit(hcwnVT0, hcwnBitsNegLog2E, hcwnVT0)
	a.VExpF32(hcwnVT0, rdna4.VReg(hcwnVT0))
	a.VAddF32(hcwnVT0, rdna4.SFltPos1, hcwnVT0)
	a.VRcpF32(hcwnVT0, rdna4.VReg(hcwnVT0))
	a.VMulF32(hcwnVT0, rdna4.SFltPos2, hcwnVT0)
	a.VReadFirstLaneB32(hcwnSScVal, hcwnVT0)

	a.SWaitLoadCnt(0)
	a.SCmpEqU32(hcwnSAddMiss, rdna4.SImm(0))
	a.SCBranchSCC1("p1_no_miss")
	for i := range uint32(12) {
		a.VAddF32(hcwnPP0+i, rdna4.VReg(hcwnPP0+i), hcwnPM0+i)
	}
	a.Label("p1_no_miss")
	for i := range uint32(12) {
		a.VFmacF32(hcwnPR0+i, hcwnSScVal, hcwnPP0+i)
	}
	a.SCmpLgU32(hcwnSEspScale, rdna4.SImm(0))
	a.SCBranchSCC1("p1_check_esp")
	b.emitPhase1Store3Dev(hcwnPR0, hcwnSRPtrLo, "p1_st_r_fast")
	a.SBranch("p1_norm")

	a.Label("p1_skip_prev")
	a.SWaitLoadCnt(0)
}

func (b *hcWNDownDynBuilder) emitPhase1ESP() {
	a := b.a
	a.Label("p1_check_esp")
	a.SCmpEqU32(hcwnSEspScale, rdna4.SImm(0))
	a.SCBranchSCC1("p1_norm")
	a.SLoadB32(hcwnSEspFlag, hcwnSEspFlgLo, 0)
	a.SWaitKMCnt(0)
	a.SCmpLgU32(hcwnSEspFlag, rdna4.SImm(0))
	a.SCBranchSCC1("p1_esp_act")
	a.SAndB32(hcwnSTmp0, hcwnSHasPrev, rdna4.SImm(1))
	a.SCmpEqU32(hcwnSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("p1_norm")
	b.emitPhase1Store3Dev(hcwnPR0, hcwnSRPtrLo, "p1_st_r_noesp")
	a.SBranch("p1_norm")

	a.Label("p1_esp_act")
	b.emitPhase1Load3(hcwnPP0, hcwnSEspDirLo, rdna4.ScopeCU, "p1_ld_esp")
	a.SWaitLoadCnt(0)
	a.VMovB32(hcwnVT0, rdna4.SImm(0))
	masks := [3]uint32{hcwnSM0, hcwnSM1, hcwnSM2}
	for ch := range uint32(3) {
		a.SAndSaveExecB32(hcwnSSaveExec, masks[ch])
		a.SCBranchExecZ(fmt.Sprintf("p1_edot_%d", ch))
		for k := range uint32(4) {
			a.VFmacF32(hcwnVT0, rdna4.VReg(hcwnPR0+ch*4+k), hcwnPP0+ch*4+k)
		}
		a.Label(fmt.Sprintf("p1_edot_%d", ch))
		a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)
	}
	b.emitPhase1WGSum("p1_esp", true)
	a.VMulF32(hcwnVT0, hcwnSEspScale, hcwnVT0)
	a.SCmpEqU32(hcwnSEspFlag, rdna4.SImm(2))
	a.SCBranchSCC0("p1_ecoeff")
	a.SMovB32Lit(hcwnSTmp1, 0x80000000)
	a.VMovB32(hcwnVT1, hcwnSEspScale)
	a.VXorB32(hcwnVT0, hcwnSTmp1, hcwnVT1)
	a.Label("p1_ecoeff")
	a.VReadFirstLaneB32(hcwnSTmp0, hcwnVT0)
	a.SMovB32Lit(hcwnSTmp1, 0x80000000)
	a.SXorB32(hcwnSTmp0, hcwnSTmp0, hcwnSTmp1)
	for i := range uint32(12) {
		a.VFmacF32(hcwnPR0+i, hcwnSTmp0, hcwnPP0+i)
	}
	b.emitPhase1Store3Dev(hcwnPR0, hcwnSRPtrLo, "p1_st_r_esp")
}

func (b *hcWNDownDynBuilder) emitPhase1Norm() {
	a := b.a
	a.Label("p1_norm")
	b.emitPhase1Load3(hcwnPP0, hcwnSNWPtrLo, rdna4.ScopeCU, "p1_ld_nw")
	a.VMovB32(hcwnVT0, rdna4.SImm(0))
	masks := [3]uint32{hcwnSM0, hcwnSM1, hcwnSM2}
	for ch := range uint32(3) {
		a.SAndSaveExecB32(hcwnSSaveExec, masks[ch])
		a.SCBranchExecZ(fmt.Sprintf("p1_sq_%d", ch))
		for k := range uint32(4) {
			a.VFmacF32(hcwnVT0, rdna4.VReg(hcwnPR0+ch*4+k), hcwnPR0+ch*4+k)
		}
		a.Label(fmt.Sprintf("p1_sq_%d", ch))
		a.SMovB32(rdna4.RegExecLo, hcwnSSaveExec)
	}
	b.emitPhase1WGSum("p1_norm", false)

	a.SMovB32Lit(hcwnSTmp0, hcwnD)
	a.VCvtF32U32(hcwnVT1, hcwnSTmp0)
	a.VRcpF32(hcwnPM0, rdna4.VReg(hcwnVT1))
	a.VFmaF32Mod(hcwnPM0+1, rdna4.VReg(hcwnVT1), rdna4.VReg(hcwnPM0), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(hcwnPM0, rdna4.VReg(hcwnPM0+1), rdna4.VReg(hcwnPM0), rdna4.VReg(hcwnPM0))
	a.VMulF32(hcwnVT0, rdna4.VReg(hcwnVT0), hcwnPM0)
	a.VAddF32Lit(hcwnVT0, hcwnBitsEps, hcwnVT0)
	a.VSqrtF32(hcwnVT0, rdna4.VReg(hcwnVT0))
	a.VRcpF32(hcwnVT1, rdna4.VReg(hcwnVT0))
	a.VFmaF32Mod(hcwnPM0+1, rdna4.VReg(hcwnVT0), rdna4.VReg(hcwnVT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(hcwnVT1, rdna4.VReg(hcwnPM0+1), rdna4.VReg(hcwnVT1), rdna4.VReg(hcwnVT1))
	a.VReadFirstLaneB32(hcwnSTmp0, hcwnVT1)

	a.SWaitLoadCnt(0)
	for i := range uint32(12) {
		a.VMulF32(hcwnPP0+i, rdna4.VReg(hcwnPR0+i), hcwnPP0+i)
		a.VMulF32(hcwnPP0+i, hcwnSTmp0, hcwnPP0+i)
	}
	b.emitPhase1Store3Dev(hcwnPP0, hcwnSXNPtrLo, "p1_st_xn")
}
