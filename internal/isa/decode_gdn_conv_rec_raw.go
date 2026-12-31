package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	gcrSQKVLo      = 4
	gcrSQKVHi      = 5
	gcrSZLo        = 6
	gcrSZHi        = 7
	gcrSAlpLo      = 8
	gcrSAlpHi      = 9
	gcrSBetLo      = 10
	gcrSBetHi      = 11
	gcrSDtLo       = 12
	gcrSDtHi       = 13
	gcrSALo        = 14
	gcrSAHi        = 15
	gcrSNWLo       = 16
	gcrSStLo       = 18
	gcrSStHi       = 19
	gcrSHistLo     = 20
	gcrSHistHi     = 21
	gcrSConvWLo    = 22
	gcrSLogLo      = 24
	gcrSLogHi      = 25
	gcrSOutLo      = 26
	gcrSOutHi      = 27
	gcrSBatchT     = 28
	gcrSCommitMode = 29
	gcrSKStrip     = 30
	gcrSSubInStrip = 31
	gcrSDtBias     = 32
	gcrSSsmA       = 33
	gcrSCurQKVLo   = 34
	gcrSCurQKVHi   = 35
	gcrSCurZLo     = 36
	gcrSCurZHi     = 37
	gcrSCurOutLo   = 38
	gcrSCurOutHi   = 39
	gcrSCurLogLo   = 40
	gcrSCurLogHi   = 41
	gcrSStPtrLo    = 42
	gcrSStPtrHi    = 43
	gcrST          = 44
	gcrSGt         = 45
	gcrSBt         = 46
	gcrSSlotOff    = 47
	gcrSTmp0       = 48
	gcrSTmp1       = 49
	gcrSNxtSlotOff = 50
	gcrSAlphaRaw   = 51
	gcrSBetaRaw    = 52
	gcrSChBase     = 53
	gcrSZBaseOff   = 54
	gcrSSaveExec   = 55
	gcrSKStripOff  = 56
	gcrSChByteOff  = 57

	gcrLDSQBase   uint16 = 0
	gcrLDSKBase   uint16 = 1024
	gcrLDSVBase   uint16 = 2048
	gcrLDSKvStrip uint16 = 3072
	gcrLDSOStrip  uint16 = 5120
	gcrLDSRed     uint16 = 7168
	gcrLDSRedQ    uint16 = 7184
	gcrLDSRedK    uint16 = 7200

	gcrVS         = 0
	gcrVK         = 32
	gcrVQ0        = 64
	gcrVQ1        = 68
	gcrVLid       = 72
	gcrVViOff     = 73
	gcrVLidOff    = 74
	gcrVNormW     = 75
	gcrVVVal      = 76
	gcrVZVal      = 77
	gcrVAcc       = 78
	gcrVT0        = 79
	gcrVT1        = 80
	gcrVT2        = 81
	gcrVT3        = 82
	gcrVKSlotOff  = 83
	gcrVH0        = 84
	gcrVH1        = 85
	gcrVH2        = 86
	gcrVSV        = 87
	gcrVW         = 88
	gcrVXIn       = 92
	gcrVChOff     = 93
	gcrVViSlotOff = 94

	gcrBitsLog2E    uint32 = 0x3FB8AA3B
	gcrBitsNegLog2E uint32 = 0xBFB8AA3B
	gcrBitsLn2      uint32 = 0x3F317218
	gcrBits20       uint32 = 0x41A00000
	gcrBits128      uint32 = 0x43000000
	gcrBitsEps      uint32 = 0x358637BD
)

type gdnConvRecBatchBuilder struct {
	a              *rdna4.Asm
	bitsInvSqrt128 uint32
}

// BuildGDNConvRecurrenceBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing GDNConvL2Batch (Conv1D + SiLU + Q/K L2Norm) + GDNRecurrenceBatch:
//   - Grid = (48, 1, 1), localX = 512 (16 waves = 4 kStrips x 128 vi).
//   - HistAddr is read-only (zero cross-WG race); commit-mode callers overlap GDNConvCommit with ssmOut.
//   - Strip 0 prepares Q (L2Norm), Strip 1 prepares K (L2Norm), Strip 2 prepares V (smemV double-buffer).
//   - Overlaps token t+1 Conv1D+SiLU+L2Norm directly inside the existing 3 barriers/token loop!
//   - Fits in 96 VGPRs, 64 SGPRs, 7216 B LDS.
func BuildGDNConvRecurrenceBatchRawSpec() rdna4.KernelSpec {
	b := &gdnConvRecBatchBuilder{
		a:              rdna4.NewAsm(),
		bitsInvSqrt128: math.Float32bits(float32(1.0 / math.Sqrt(128.0))),
	}
	b.emitPrologue()
	b.emitTokenLoop()
	b.emitEpilogue()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNConvRecurrenceBatchRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "gdn_conv_recurrence_batch",
		VGPRCount:   96,
		SGPRCount:   64,
		LDSBytes:    7216,
		KernargSize: 112,
		MaxWGSize:   512,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 8, Kind: 1},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 4, Kind: 2},
			{Offset: 0x64, Size: 4, Kind: 2},
			{Offset: 0x68, Size: 4, Kind: 2},
			{Offset: 0x6C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(gdn_conv_recurrence_batch): %v", err))
	}
	return spec
}

func (b *gdnConvRecBatchBuilder) emitInvSqrtEps(vDst, vTot, vA uint32) {
	a := b.a
	a.VAddF32Lit(vTot, gcrBitsEps, vTot)
	a.VSqrtF32(vTot, rdna4.VReg(vTot))
	a.VRcpF32(vDst, rdna4.VReg(vTot))
	a.VFmaF32Mod(vA, rdna4.VReg(vTot), rdna4.VReg(vDst), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vDst, rdna4.VReg(vA), rdna4.VReg(vDst), rdna4.VReg(vDst))
}

func (b *gdnConvRecBatchBuilder) emitConvPrepStore(tag string, vDstSlotOff uint32) {
	a := b.a
	a.SCmpLtU32(gcrSKStrip, rdna4.SImm(3))
	a.SCBranchSCC0(tag + "_done")
	a.VMulF32(gcrVSV, rdna4.VReg(gcrVW+0), gcrVH0)
	a.VFmacF32(gcrVSV, rdna4.VReg(gcrVW+1), gcrVH1)
	a.VFmacF32(gcrVSV, rdna4.VReg(gcrVW+2), gcrVH2)
	a.VFmacF32(gcrVSV, rdna4.VReg(gcrVW+3), gcrVXIn)
	a.VMovB32(gcrVH0, rdna4.VReg(gcrVH1))
	a.VMovB32(gcrVH1, rdna4.VReg(gcrVH2))
	a.VMovB32(gcrVH2, rdna4.VReg(gcrVXIn))
	a.VMulF32Lit(gcrVT0, gcrBitsNegLog2E, gcrVSV)
	a.VExpF32(gcrVT0, rdna4.VReg(gcrVT0))
	a.VAddF32(gcrVT0, rdna4.SFltPos1, gcrVT0)
	a.VRcpF32(gcrVT0, rdna4.VReg(gcrVT0))
	a.VMulF32(gcrVSV, rdna4.VReg(gcrVSV), gcrVT0)

	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(2))
	a.SCBranchSCC0(tag + "_qk")
	a.DSStoreB32(vDstSlotOff, gcrVSV, gcrLDSVBase)
	a.SBranch(tag + "_done")

	a.Label(tag + "_qk")
	a.VMulF32(gcrVT0, rdna4.VReg(gcrVSV), gcrVSV)
	rdna4.EmitWave32ReduceSumF32(a, gcrVT0, gcrVT1)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(gcrSTmp0, gcrSSubInStrip, rdna4.SImm(2))
	a.VMovB32(gcrVT1, gcrSTmp0)
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_kred")
	a.DSStoreB32(gcrVT1, gcrVT0, gcrLDSRedQ)
	a.SBranch(tag + "_rdone")
	a.Label(tag + "_kred")
	a.DSStoreB32(gcrVT1, gcrVT0, gcrLDSRedK)
	a.Label(tag + "_rdone")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label(tag + "_done")
}

func (b *gdnConvRecBatchBuilder) emitL2NormFinish(tag string, vDstSlotOff uint32) {
	a := b.a
	a.SCmpLtU32(gcrSKStrip, rdna4.SImm(2))
	a.SCBranchSCC0(tag + "_done")
	a.VMovB32(gcrVT0, rdna4.SImm(0))
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_k")
	a.DSLoadB128(gcrVQ0, gcrVT0, gcrLDSRedQ)
	a.SBranch(tag + "_wait")
	a.Label(tag + "_k")
	a.DSLoadB128(gcrVQ0, gcrVT0, gcrLDSRedK)
	a.Label(tag + "_wait")
	a.SWaitDSCnt(0)
	a.VAddF32(gcrVQ0+0, rdna4.VReg(gcrVQ0+0), gcrVQ0+1)
	a.VAddF32(gcrVQ0+2, rdna4.VReg(gcrVQ0+2), gcrVQ0+3)
	a.VAddF32(gcrVT0, rdna4.VReg(gcrVQ0+0), gcrVQ0+2)
	b.emitInvSqrtEps(gcrVT1, gcrVT0, gcrVT2)
	a.VMulF32(gcrVT0, rdna4.VReg(gcrVSV), gcrVT1)
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_kst")
	a.DSStoreB32(vDstSlotOff, gcrVT0, gcrLDSQBase)
	a.SBranch(tag + "_done")
	a.Label(tag + "_kst")
	a.DSStoreB32(vDstSlotOff, gcrVT0, gcrLDSKBase)
	a.Label(tag + "_done")
}

func (b *gdnConvRecBatchBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(gcrVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)

	a.SLoadB128(gcrSQKVLo, 0, 0x00)
	a.SLoadB128(gcrSAlpLo, 0, 0x10)
	a.SLoadB128(gcrSDtLo, 0, 0x20)
	a.SLoadB128(gcrSNWLo, 0, 0x30)
	a.SLoadB128(gcrSHistLo, 0, 0x40)
	a.SLoadB128(gcrSLogLo, 0, 0x50)
	a.SLoadB64(gcrSBatchT, 0, 0x60)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(gcrSBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(gcrVT0, rdna4.SImm(7), gcrVLid)
	a.VReadLaneB32(gcrSKStrip, gcrVT0, rdna4.SImm(0))
	a.VAndB32Lit(gcrVT0, 127, gcrVLid)
	a.VLshrrevB32(gcrVT1, rdna4.SImm(5), gcrVT0)
	a.VReadLaneB32(gcrSSubInStrip, gcrVT1, rdna4.SImm(0))
	a.VLshlrevB32(gcrVViOff, rdna4.SImm(2), gcrVT0)
	a.VLshlrevB32(gcrVLidOff, rdna4.SImm(2), gcrVLid)
	a.SLshlB32(gcrSKStripOff, gcrSKStrip, rdna4.SImm(7))

	a.SLshlB32(gcrSTmp0, 2, rdna4.SImm(2))
	a.SAddCoU32(gcrSDtLo, gcrSDtLo, gcrSTmp0)
	a.SAddCoCiU32(gcrSDtHi, gcrSDtHi, rdna4.SImm(0))
	a.SAddCoU32(gcrSALo, gcrSALo, gcrSTmp0)
	a.SAddCoCiU32(gcrSAHi, gcrSAHi, rdna4.SImm(0))
	a.SLoadB32(gcrSDtBias, gcrSDtLo, 0)
	a.SLoadB32(gcrSSsmA, gcrSALo, 0)
	a.SAddCoU32(gcrSAlpLo, gcrSAlpLo, gcrSTmp0)
	a.SAddCoCiU32(gcrSAlpHi, gcrSAlpHi, rdna4.SImm(0))
	a.SAddCoU32(gcrSBetLo, gcrSBetLo, gcrSTmp0)
	a.SAddCoCiU32(gcrSBetHi, gcrSBetHi, rdna4.SImm(0))

	a.SAndB32(gcrSTmp0, 2, rdna4.SImm(15))
	a.SLshlB32(gcrSChBase, gcrSTmp0, rdna4.SImm(7))
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(1))
	a.SCBranchSCC0("ch_not_1")
	a.SAddCoU32Lit(gcrSChBase, gcrSChBase, 2048)
	a.SBranch("ch_done")
	a.Label("ch_not_1")
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(2))
	a.SCBranchSCC0("ch_done")
	a.SLshlB32(gcrSChBase, 2, rdna4.SImm(7))
	a.SAddCoU32Lit(gcrSChBase, gcrSChBase, 4096)
	a.Label("ch_done")
	a.SLshlB32(gcrSChByteOff, gcrSChBase, rdna4.SImm(2))
	a.VAddNcU32(gcrVChOff, gcrSChByteOff, gcrVViOff)

	a.SLshlB32(gcrSZBaseOff, 2, rdna4.SImm(9))

	a.SLshlB32(gcrSTmp0, 2, rdna4.SImm(16))
	a.SLshlB32(gcrSTmp1, gcrSKStrip, rdna4.SImm(14))
	a.SAddCoU32(gcrSTmp0, gcrSTmp0, gcrSTmp1)
	a.SAddCoU32(gcrSStPtrLo, gcrSStLo, gcrSTmp0)
	a.SAddCoCiU32(gcrSStPtrHi, gcrSStHi, rdna4.SImm(0))

	a.GlobalLoadB32(gcrVNormW, gcrVViOff, gcrSNWLo, 0)
	a.SMovB32(gcrSTmp0, gcrSStPtrLo)
	a.SMovB32(gcrSTmp1, gcrSStPtrHi)
	for grp := range uint32(4) {
		a.SClause(7)
		for j := range uint32(8) {
			a.GlobalLoadB32(gcrVS+grp*8+j, gcrVViOff, gcrSTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(gcrSTmp0, gcrSTmp0, 4096)
			a.SAddCoCiU32(gcrSTmp1, gcrSTmp1, rdna4.SImm(0))
		}
	}

	b.emitPrologueConv()
}

func (b *gdnConvRecBatchBuilder) emitPrologueConv() {
	a := b.a
	a.SMovB32(gcrSCurQKVLo, gcrSQKVLo)
	a.SMovB32(gcrSCurQKVHi, gcrSQKVHi)
	a.SMovB32(gcrSCurZLo, gcrSZLo)
	a.SMovB32(gcrSCurZHi, gcrSZHi)
	a.SMovB32(gcrSCurOutLo, gcrSOutLo)
	a.SMovB32(gcrSCurOutHi, gcrSOutHi)
	a.SMulI32Lit(gcrSTmp0, 2, 257*4)
	a.SAddCoU32(gcrSCurLogLo, gcrSLogLo, gcrSTmp0)
	a.SAddCoCiU32(gcrSCurLogHi, gcrSLogHi, rdna4.SImm(0))

	a.SCmpLtU32(gcrSKStrip, rdna4.SImm(3))
	a.SCBranchSCC0("prol_skip_conv_ld")
	a.SMovB32(gcrSTmp0, gcrSHistLo)
	a.SMovB32(gcrSTmp1, gcrSHistHi)
	a.GlobalLoadB32(gcrVH0, gcrVChOff, gcrSTmp0, 0)
	a.SAddCoU32Lit(gcrSTmp0, gcrSTmp0, 10240*4)
	a.SAddCoCiU32(gcrSTmp1, gcrSTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(gcrVH1, gcrVChOff, gcrSTmp0, 0)
	a.SAddCoU32Lit(gcrSTmp0, gcrSTmp0, 10240*4)
	a.SAddCoCiU32(gcrSTmp1, gcrSTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(gcrVH2, gcrVChOff, gcrSTmp0, 0)
	a.VLshlrevB32(gcrVT0, rdna4.SImm(2), gcrVChOff)
	a.GlobalLoadB128(gcrVW, gcrVT0, gcrSConvWLo, 0)
	a.GlobalLoadB32(gcrVXIn, gcrVChOff, gcrSCurQKVLo, 0)
	a.Label("prol_skip_conv_ld")

	a.SAddCoU32Lit(gcrSCurQKVLo, gcrSCurQKVLo, 10240*4)
	a.SAddCoCiU32(gcrSCurQKVHi, gcrSCurQKVHi, rdna4.SImm(0))

	a.SWaitKMCnt(0)
	a.SWaitLoadCnt(0)
	b.emitConvPrepStore("prol_conv", gcrVViOff)
	a.SWaitDSCnt(0)
	a.SBarrier()
	b.emitL2NormFinish("prol_l2", gcrVViOff)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(gcrST, rdna4.SImm(0))
	a.SMovB32(gcrSSlotOff, rdna4.SImm(0))
}

func (b *gdnConvRecBatchBuilder) emitTokenLoop() {
	a := b.a
	a.Label("t_loop")
	b.emitKVStage()
	b.emitStateUpdateStage()
	b.emitNormOutputStage()

	a.SAddCoU32Lit(gcrSCurZLo, gcrSCurZLo, 6144*4)
	a.SAddCoCiU32(gcrSCurZHi, gcrSCurZHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gcrSCurOutLo, gcrSCurOutLo, 6144*4)
	a.SAddCoCiU32(gcrSCurOutHi, gcrSCurOutHi, rdna4.SImm(0))
	a.SMovB32(gcrSSlotOff, gcrSNxtSlotOff)
	a.SCmpLtU32(gcrST, gcrSBatchT)
	a.SCBranchSCC1("t_loop")
}

func (b *gdnConvRecBatchBuilder) emitKVStage() {
	a := b.a
	a.SMovB32Lit(gcrSTmp0, 512)
	a.SXorB32(gcrSNxtSlotOff, gcrSSlotOff, gcrSTmp0)

	a.SLoadB32(gcrSAlphaRaw, gcrSAlpLo, 0)
	a.SLoadB32(gcrSBetaRaw, gcrSBetLo, 0)
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_z_ld")
	a.SAddCoU32(gcrSTmp0, gcrSCurZLo, gcrSZBaseOff)
	a.SAddCoCiU32(gcrSTmp1, gcrSCurZHi, rdna4.SImm(0))
	a.GlobalLoadB32(gcrVZVal, gcrVViOff, gcrSTmp0, 0)
	a.Label("skip_z_ld")

	a.SAddCoU32(gcrSTmp0, gcrST, rdna4.SImm(1))
	a.SCmpLtU32(gcrSTmp0, gcrSBatchT)
	a.SCBranchSCC0("skip_nxt_x_ld")
	a.SCmpLtU32(gcrSKStrip, rdna4.SImm(3))
	a.SCBranchSCC0("skip_nxt_x_ld")
	a.GlobalLoadB32(gcrVXIn, gcrVChOff, gcrSCurQKVLo, 0)
	a.Label("skip_nxt_x_ld")

	a.SAddCoU32(gcrSTmp0, gcrSKStripOff, gcrSSlotOff)
	a.VMovB32(gcrVKSlotOff, gcrSTmp0)
	a.SClause(7)
	for g := range uint32(8) {
		a.DSLoadB128(gcrVK+g*4, gcrVKSlotOff, gcrLDSKBase+uint16(g*16))
	}
	a.SWaitDSCnt(0)

	a.VMulF32(gcrVAcc, rdna4.VReg(gcrVS+0), gcrVK+0)
	for j := uint32(1); j < 32; j++ {
		a.VFmacF32(gcrVAcc, rdna4.VReg(gcrVS+j), gcrVK+j)
	}
	a.DSStoreB32(gcrVLidOff, gcrVAcc, gcrLDSKvStrip)

	a.SWaitKMCnt(0)
	a.VMovB32(gcrVT0, gcrSAlphaRaw)
	a.VAddF32(gcrVT0, gcrSDtBias, gcrVT0)
	a.VMulF32Lit(gcrVT1, gcrBitsLog2E, gcrVT0)
	a.VExpF32(gcrVT1, rdna4.VReg(gcrVT1))
	a.VAddF32(gcrVT1, rdna4.SFltPos1, gcrVT1)
	a.VLogF32(gcrVT1, rdna4.VReg(gcrVT1))
	a.VMulF32Lit(gcrVT1, gcrBitsLn2, gcrVT1)
	a.VMovB32Lit(gcrVT2, gcrBits20)
	a.VCmpGtF32(rdna4.VReg(gcrVT0), gcrVT2)
	a.VCndMaskB32E64(gcrVT1, rdna4.VReg(gcrVT1), rdna4.VReg(gcrVT0), rdna4.RegVccLo)
	a.VMulF32(gcrVT1, gcrSSsmA, gcrVT1)
	a.VMulF32Lit(gcrVT1, gcrBitsLog2E, gcrVT1)
	a.VExpF32(gcrVT1, rdna4.VReg(gcrVT1))
	a.VReadFirstLaneB32(gcrSGt, gcrVT1)

	a.VMovB32(gcrVT0, gcrSBetaRaw)
	a.VMulF32Lit(gcrVT0, gcrBitsNegLog2E, gcrVT0)
	a.VExpF32(gcrVT0, rdna4.VReg(gcrVT0))
	a.VAddF32(gcrVT0, rdna4.SFltPos1, gcrVT0)
	a.VRcpF32(gcrVT0, rdna4.VReg(gcrVT0))
	a.VReadFirstLaneB32(gcrSBt, gcrVT0)

	a.SWaitLoadCnt(0)
	a.SAddCoU32(gcrSTmp0, gcrST, rdna4.SImm(1))
	a.SCmpLtU32(gcrSTmp0, gcrSBatchT)
	a.SCBranchSCC0("skip_nxt_conv")
	a.VAddNcU32(gcrVViSlotOff, gcrSNxtSlotOff, gcrVViOff)
	b.emitConvPrepStore("loop_conv", gcrVViSlotOff)
	a.Label("skip_nxt_conv")

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *gdnConvRecBatchBuilder) emitStateUpdateStage() {
	a := b.a
	a.VAddNcU32(gcrVViSlotOff, gcrSSlotOff, gcrVViOff)
	a.SClause(4)
	a.DSLoadB32(gcrVT0, gcrVViOff, gcrLDSKvStrip+0)
	a.DSLoadB32(gcrVT1, gcrVViOff, gcrLDSKvStrip+512)
	a.DSLoadB32(gcrVT2, gcrVViOff, gcrLDSKvStrip+1024)
	a.DSLoadB32(gcrVT3, gcrVViOff, gcrLDSKvStrip+1536)
	a.DSLoadB32(gcrVVVal, gcrVViSlotOff, gcrLDSVBase)
	a.SWaitDSCnt(0)
	a.VAddF32(gcrVT0, rdna4.VReg(gcrVT0), gcrVT1)
	a.VAddF32(gcrVT2, rdna4.VReg(gcrVT2), gcrVT3)
	a.VAddF32(gcrVT0, rdna4.VReg(gcrVT0), gcrVT2)
	a.VFmaF32Mod(gcrVT0, gcrSGt, rdna4.VReg(gcrVT0), rdna4.VReg(gcrVVVal), rdna4.NegSrc0)
	a.VMulF32(gcrVAcc, gcrSBt, gcrVT0)

	a.SCmpEqU32(gcrSCommitMode, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	a.DSLoadB32(gcrVT2, gcrVViSlotOff, gcrLDSKBase)
	a.VCmpEqU32(rdna4.SImm(0), gcrVLid)
	a.SAndSaveExecB32(gcrSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_log_gt")
	a.VMovB32(gcrVT3, gcrSGt)
	a.GlobalStoreB32(gcrVViOff, gcrVT3, gcrSCurLogLo, 0)
	a.Label("skip_log_gt")
	a.SMovB32(rdna4.RegExecLo, gcrSSaveExec)
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(gcrVViOff, gcrVT2, gcrSCurLogLo, 4)
	a.GlobalStoreB32(gcrVViOff, gcrVAcc, gcrSCurLogLo, 129*4)
	a.Label("skip_log")

	a.SAddCoU32(gcrSTmp0, gcrST, rdna4.SImm(1))
	a.SCmpLtU32(gcrSTmp0, gcrSBatchT)
	a.SCBranchSCC0("skip_nxt_l2")
	a.VAddNcU32(gcrVViSlotOff, gcrSNxtSlotOff, gcrVViOff)
	b.emitL2NormFinish("loop_l2", gcrVViSlotOff)
	a.Label("skip_nxt_l2")

	a.DSLoadB128(gcrVQ0, gcrVKSlotOff, gcrLDSQBase+0)
	a.VMovB32(gcrVT0, rdna4.SImm(0))
	for g := range uint32(8) {
		curQ, nxtQ := uint32(gcrVQ0), uint32(gcrVQ1)
		if g&1 == 1 {
			curQ, nxtQ = uint32(gcrVQ1), uint32(gcrVQ0)
		}
		if g < 7 {
			a.DSLoadB128(nxtQ, gcrVKSlotOff, gcrLDSQBase+uint16((g+1)*16))
		}
		base := gcrVS + g*4
		kBase := gcrVK + g*4
		a.VDualMulF32(base+0, gcrSGt, base+0, base+1, gcrSGt, base+1)
		a.VDualMulF32(base+2, gcrSGt, base+2, base+3, gcrSGt, base+3)
		a.VDualFmacF32(base+0, rdna4.VReg(kBase+0), gcrVAcc, base+1, rdna4.VReg(kBase+1), gcrVAcc)
		a.VDualFmacF32(base+2, rdna4.VReg(kBase+2), gcrVAcc, base+3, rdna4.VReg(kBase+3), gcrVAcc)
		if g < 7 {
			a.SWaitDSCnt(1)
		} else {
			a.SWaitDSCnt(0)
		}
		for k := range uint32(4) {
			a.VFmacF32(gcrVT0, rdna4.VReg(base+k), curQ+k)
		}
	}
	a.DSStoreB32(gcrVLidOff, gcrVT0, gcrLDSOStrip)

	a.SAddCoU32(gcrST, gcrST, rdna4.SImm(1))
	a.SAddCoU32Lit(gcrSCurQKVLo, gcrSCurQKVLo, 10240*4)
	a.SAddCoCiU32(gcrSCurQKVHi, gcrSCurQKVHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gcrSAlpLo, gcrSAlpLo, 48*4)
	a.SAddCoCiU32(gcrSAlpHi, gcrSAlpHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gcrSBetLo, gcrSBetLo, 48*4)
	a.SAddCoCiU32(gcrSBetHi, gcrSBetHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gcrSCurLogLo, gcrSCurLogLo, 48*257*4)
	a.SAddCoCiU32(gcrSCurLogHi, gcrSCurLogHi, rdna4.SImm(0))

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *gdnConvRecBatchBuilder) emitNormOutputStage() {
	a := b.a
	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_a")
	a.SClause(3)
	a.DSLoadB32(gcrVT0, gcrVViOff, gcrLDSOStrip+0)
	a.DSLoadB32(gcrVT1, gcrVViOff, gcrLDSOStrip+512)
	a.DSLoadB32(gcrVT2, gcrVViOff, gcrLDSOStrip+1024)
	a.DSLoadB32(gcrVT3, gcrVViOff, gcrLDSOStrip+1536)
	a.SWaitDSCnt(0)
	a.VAddF32(gcrVT0, rdna4.VReg(gcrVT0), gcrVT1)
	a.VAddF32(gcrVT2, rdna4.VReg(gcrVT2), gcrVT3)
	a.VAddF32(gcrVT0, rdna4.VReg(gcrVT0), gcrVT2)
	a.VMulF32Lit(gcrVAcc, b.bitsInvSqrt128, gcrVT0)

	a.VMulF32(gcrVT1, rdna4.VReg(gcrVAcc), gcrVAcc)
	rdna4.EmitWave32ReduceSumF32(a, gcrVT1, gcrVT2)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(gcrSTmp0, gcrSSubInStrip, rdna4.SImm(2))
	a.VMovB32(gcrVT2, gcrSTmp0)
	a.DSStoreB32(gcrVT2, gcrVT1, gcrLDSRed)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("skip_strip0_a")

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(gcrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_b")
	a.VMovB32(gcrVT0, rdna4.SImm(0))
	a.DSLoadB128(gcrVQ1, gcrVT0, gcrLDSRed)
	a.SWaitDSCnt(0)
	a.VAddF32(gcrVQ1+0, rdna4.VReg(gcrVQ1+0), gcrVQ1+1)
	a.VAddF32(gcrVQ1+2, rdna4.VReg(gcrVQ1+2), gcrVQ1+3)
	a.VAddF32(gcrVT0, rdna4.VReg(gcrVQ1+0), gcrVQ1+2)
	a.VMovB32Lit(gcrVT1, gcrBits128)
	a.VRcpF32(gcrVT2, rdna4.VReg(gcrVT1))
	a.VFmaF32Mod(gcrVT3, rdna4.VReg(gcrVT1), rdna4.VReg(gcrVT2), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(gcrVT2, rdna4.VReg(gcrVT3), rdna4.VReg(gcrVT2), rdna4.VReg(gcrVT2))
	a.VMulF32(gcrVT0, rdna4.VReg(gcrVT0), gcrVT2)
	b.emitInvSqrtEps(gcrVT1, gcrVT0, gcrVT3)

	a.VMulF32(gcrVAcc, rdna4.VReg(gcrVAcc), gcrVNormW)
	a.VMulF32(gcrVAcc, rdna4.VReg(gcrVAcc), gcrVT1)
	a.VMulF32Lit(gcrVT0, gcrBitsNegLog2E, gcrVZVal)
	a.VExpF32(gcrVT0, rdna4.VReg(gcrVT0))
	a.VAddF32(gcrVT0, rdna4.SFltPos1, gcrVT0)
	a.VRcpF32(gcrVT0, rdna4.VReg(gcrVT0))
	a.VMulF32(gcrVAcc, rdna4.VReg(gcrVAcc), gcrVT0)

	a.SAddCoU32(gcrSTmp0, gcrSCurOutLo, gcrSZBaseOff)
	a.SAddCoCiU32(gcrSTmp1, gcrSCurOutHi, rdna4.SImm(0))
	a.GlobalStoreB32(gcrVViOff, gcrVAcc, gcrSTmp0, 0)
	a.Label("skip_strip0_b")
}

func (b *gdnConvRecBatchBuilder) emitEpilogue() {
	a := b.a
	a.SCmpEqU32(gcrSCommitMode, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(gcrSTmp0, gcrSStPtrLo)
	a.SMovB32(gcrSTmp1, gcrSStPtrHi)
	for grp := range uint32(4) {
		a.SClause(7)
		for j := range uint32(8) {
			a.GlobalStoreB32(gcrVViOff, gcrVS+grp*8+j, gcrSTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(gcrSTmp0, gcrSTmp0, 4096)
			a.SAddCoCiU32(gcrSTmp1, gcrSTmp1, rdna4.SImm(0))
		}
	}

	a.Label("epilogue")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}
