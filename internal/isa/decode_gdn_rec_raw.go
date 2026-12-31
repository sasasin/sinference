package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	gdrSQKVLo      = 4
	gdrSQKVHi      = 5
	gdrSZLo        = 6
	gdrSZHi        = 7
	gdrSAlpLo      = 8
	gdrSAlpHi      = 9
	gdrSBetLo      = 10
	gdrSBetHi      = 11
	gdrSDtLo       = 12
	gdrSDtHi       = 13
	gdrSALo        = 14
	gdrSAHi        = 15
	gdrSNWLo       = 16
	gdrSStLo       = 18
	gdrSStHi       = 19
	gdrSLogLo      = 20
	gdrSLogHi      = 21
	gdrSOutLo      = 22
	gdrSOutHi      = 23
	gdrSBatchT     = 24
	gdrSCommitMode = 25
	gdrSKStrip     = 26
	gdrSSubInStrip = 27
	gdrSDtBias     = 28
	gdrSSsmA       = 29
	gdrSCurQKVLo   = 30
	gdrSCurQKVHi   = 31
	gdrSCurZLo     = 32
	gdrSCurZHi     = 33
	gdrSCurOutLo   = 34
	gdrSCurOutHi   = 35
	gdrSCurLogLo   = 36
	gdrSCurLogHi   = 37
	gdrSStPtrLo    = 38
	gdrSStPtrHi    = 39
	gdrST          = 40
	gdrSGt         = 41
	gdrSBt         = 42
	gdrSSlotOff    = 43
	gdrSTmp0       = 44
	gdrSTmp1       = 45
	gdrSNxtSlotOff = 46
	gdrSAlphaRaw   = 47
	gdrSBetaRaw    = 48
	gdrSQBaseOff   = 49
	gdrSVBaseOff   = 50
	gdrSZBaseOff   = 51
	gdrSSaveExec   = 52
	gdrSKStripOff  = 53

	gdrLDSQBase   uint16 = 0
	gdrLDSKBase   uint16 = 1024
	gdrLDSKvStrip uint16 = 2048
	gdrLDSOStrip  uint16 = 4096
	gdrLDSRed     uint16 = 6144

	gdrVS        = 0
	gdrVK        = 32
	gdrVQ0       = 64
	gdrVQ1       = 68
	gdrVLid      = 72
	gdrVViOff    = 73
	gdrVLidOff   = 74
	gdrVNormW    = 75
	gdrVVVal     = 76
	gdrVZVal     = 77
	gdrVAcc      = 78
	gdrVT0       = 79
	gdrVT1       = 80
	gdrVT2       = 81
	gdrVT3       = 82
	gdrVKSlotOff = 83

	gdrBitsLog2E    uint32 = 0x3FB8AA3B
	gdrBitsNegLog2E uint32 = 0xBFB8AA3B
	gdrBitsLn2      uint32 = 0x3F317218
	gdrBits20       uint32 = 0x41A00000
	gdrBits128      uint32 = 0x43000000
	gdrBitsEps      uint32 = 0x358637BD
)

type gdnRecBatchBuilder struct {
	a              *rdna4.Asm
	bitsInvSqrt128 uint32
}

// BuildGDNRecurrenceBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for GDNRecurrenceBatchSpec:
//   - Grid = (48, 1, 1), localX = 512 (16 waves = 4 kStrips x 128 vi).
//   - 4x SClause(7) SGPR-based state loads/stores (0 64-bit VGPR address adds).
//   - Caches all 32 K-values per kStrip in VGPRs via 8x SClause(7) DSLoadB128 (0 second smemK read!).
//   - Separate smemKvStrip & smemOStrip + double-buffered smemQ[2]/smemK[2] cuts barriers from 5 -> 3/tok!
//   - Scalar SLoadB32 for uniform alpha/beta/dtBias/ssmA; prefetches Z[t] during K-V recurrence!
//   - Fits in 88 VGPRs (<= 96 -> W/SM=16 max occupancy!).
func BuildGDNRecurrenceBatchRawSpec() rdna4.KernelSpec {
	b := &gdnRecBatchBuilder{
		a:              rdna4.NewAsm(),
		bitsInvSqrt128: math.Float32bits(float32(1.0 / math.Sqrt(128.0))),
	}
	b.emitPrologue()
	b.emitTokenLoop()
	b.emitEpilogue()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNRecurrenceBatchRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "gdn_recurrence_batch",
		VGPRCount:   88,
		SGPRCount:   64,
		LDSBytes:    6160,
		KernargSize: 96,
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
			{Offset: 0x58, Size: 4, Kind: 2},
			{Offset: 0x5C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(gdn_recurrence_batch): %v", err))
	}
	return spec
}

func (b *gdnRecBatchBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(gdrVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)

	a.SLoadB128(gdrSQKVLo, 0, 0x00)
	a.SLoadB128(gdrSAlpLo, 0, 0x10)
	a.SLoadB128(gdrSDtLo, 0, 0x20)
	a.SLoadB128(gdrSNWLo, 0, 0x30)
	a.SLoadB128(gdrSLogLo, 0, 0x48)
	a.SLoadB64(gdrSBatchT, 0, 0x58)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(gdrSBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(gdrVT0, rdna4.SImm(7), gdrVLid)
	a.VReadLaneB32(gdrSKStrip, gdrVT0, rdna4.SImm(0))
	a.VAndB32Lit(gdrVT0, 127, gdrVLid)
	a.VLshrrevB32(gdrVT1, rdna4.SImm(5), gdrVT0)
	a.VReadLaneB32(gdrSSubInStrip, gdrVT1, rdna4.SImm(0))
	a.VLshlrevB32(gdrVViOff, rdna4.SImm(2), gdrVT0)
	a.VLshlrevB32(gdrVLidOff, rdna4.SImm(2), gdrVLid)
	a.SLshlB32(gdrSKStripOff, gdrSKStrip, rdna4.SImm(7))

	a.SLshlB32(gdrSTmp0, 2, rdna4.SImm(2))
	a.SAddCoU32(gdrSDtLo, gdrSDtLo, gdrSTmp0)
	a.SAddCoCiU32(gdrSDtHi, gdrSDtHi, rdna4.SImm(0))
	a.SAddCoU32(gdrSALo, gdrSALo, gdrSTmp0)
	a.SAddCoCiU32(gdrSAHi, gdrSAHi, rdna4.SImm(0))
	a.SLoadB32(gdrSDtBias, gdrSDtLo, 0)
	a.SLoadB32(gdrSSsmA, gdrSALo, 0)
	a.SAddCoU32(gdrSAlpLo, gdrSAlpLo, gdrSTmp0)
	a.SAddCoCiU32(gdrSAlpHi, gdrSAlpHi, rdna4.SImm(0))
	a.SAddCoU32(gdrSBetLo, gdrSBetLo, gdrSTmp0)
	a.SAddCoCiU32(gdrSBetHi, gdrSBetHi, rdna4.SImm(0))

	a.SAndB32(gdrSTmp0, 2, rdna4.SImm(15))
	a.SLshlB32(gdrSQBaseOff, gdrSTmp0, rdna4.SImm(9))
	a.SLshlB32(gdrSZBaseOff, 2, rdna4.SImm(9))
	a.SAddCoU32Lit(gdrSVBaseOff, gdrSZBaseOff, 4096*4)

	a.SLshlB32(gdrSTmp0, 2, rdna4.SImm(16))
	a.SLshlB32(gdrSTmp1, gdrSKStrip, rdna4.SImm(14))
	a.SAddCoU32(gdrSTmp0, gdrSTmp0, gdrSTmp1)
	a.SAddCoU32(gdrSStPtrLo, gdrSStLo, gdrSTmp0)
	a.SAddCoCiU32(gdrSStPtrHi, gdrSStHi, rdna4.SImm(0))

	a.GlobalLoadB32(gdrVNormW, gdrVViOff, gdrSNWLo, 0)
	a.SMovB32(gdrSTmp0, gdrSStPtrLo)
	a.SMovB32(gdrSTmp1, gdrSStPtrHi)
	for grp := range uint32(4) {
		a.SClause(7)
		for j := range uint32(8) {
			a.GlobalLoadB32(gdrVS+grp*8+j, gdrVViOff, gdrSTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(gdrSTmp0, gdrSTmp0, 4096)
			a.SAddCoCiU32(gdrSTmp1, gdrSTmp1, rdna4.SImm(0))
		}
	}

	a.SMovB32(gdrSCurQKVLo, gdrSQKVLo)
	a.SMovB32(gdrSCurQKVHi, gdrSQKVHi)
	a.SMovB32(gdrSCurZLo, gdrSZLo)
	a.SMovB32(gdrSCurZHi, gdrSZHi)
	a.SMovB32(gdrSCurOutLo, gdrSOutLo)
	a.SMovB32(gdrSCurOutHi, gdrSOutHi)
	a.SMulI32Lit(gdrSTmp0, 2, 257*4)
	a.SAddCoU32(gdrSCurLogLo, gdrSLogLo, gdrSTmp0)
	a.SAddCoCiU32(gdrSCurLogHi, gdrSLogHi, rdna4.SImm(0))

	a.SCmpEqU32(gdrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("prol_skip_qk")
	a.SAddCoU32(gdrSTmp0, gdrSCurQKVLo, gdrSQBaseOff)
	a.SAddCoCiU32(gdrSTmp1, gdrSCurQKVHi, rdna4.SImm(0))
	a.GlobalLoadB32(gdrVT0, gdrVViOff, gdrSTmp0, 0)
	a.SAddCoU32Lit(gdrSTmp0, gdrSTmp0, 2048*4)
	a.SAddCoCiU32(gdrSTmp1, gdrSTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(gdrVT1, gdrVViOff, gdrSTmp0, 0)
	a.SWaitLoadCnt(0)
	a.SClause(1)
	a.DSStoreB32(gdrVViOff, gdrVT0, gdrLDSQBase)
	a.DSStoreB32(gdrVViOff, gdrVT1, gdrLDSKBase)
	a.Label("prol_skip_qk")

	a.SWaitKMCnt(0)
	a.SWaitLoadCntDSCnt(0, 0)
	a.SBarrier()

	a.SMovB32(gdrST, rdna4.SImm(0))
	a.SMovB32(gdrSSlotOff, rdna4.SImm(0))
}

func (b *gdnRecBatchBuilder) emitTokenLoop() {
	a := b.a
	a.Label("t_loop")
	b.emitKVStage()
	b.emitStateUpdateStage()
	b.emitNormOutputStage()

	a.SAddCoU32Lit(gdrSCurZLo, gdrSCurZLo, 6144*4)
	a.SAddCoCiU32(gdrSCurZHi, gdrSCurZHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gdrSCurOutLo, gdrSCurOutLo, 6144*4)
	a.SAddCoCiU32(gdrSCurOutHi, gdrSCurOutHi, rdna4.SImm(0))
	a.SMovB32(gdrSSlotOff, gdrSNxtSlotOff)
	a.SCmpLtU32(gdrST, gdrSBatchT)
	a.SCBranchSCC1("t_loop")
}

func (b *gdnRecBatchBuilder) emitKVStage() {
	a := b.a
	a.SLoadB32(gdrSAlphaRaw, gdrSAlpLo, 0)
	a.SLoadB32(gdrSBetaRaw, gdrSBetLo, 0)
	a.SAddCoU32(gdrSTmp0, gdrSCurQKVLo, gdrSVBaseOff)
	a.SAddCoCiU32(gdrSTmp1, gdrSCurQKVHi, rdna4.SImm(0))
	a.GlobalLoadB32(gdrVVVal, gdrVViOff, gdrSTmp0, 0)
	a.SCmpEqU32(gdrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_z_ld")
	a.SAddCoU32(gdrSTmp0, gdrSCurZLo, gdrSZBaseOff)
	a.SAddCoCiU32(gdrSTmp1, gdrSCurZHi, rdna4.SImm(0))
	a.GlobalLoadB32(gdrVZVal, gdrVViOff, gdrSTmp0, 0)
	a.Label("skip_z_ld")

	a.SAddCoU32(gdrSTmp0, gdrSKStripOff, gdrSSlotOff)
	a.VMovB32(gdrVKSlotOff, gdrSTmp0)
	a.SClause(7)
	for g := range uint32(8) {
		a.DSLoadB128(gdrVK+g*4, gdrVKSlotOff, gdrLDSKBase+uint16(g*16))
	}
	a.SWaitDSCnt(0)

	a.VMulF32(gdrVAcc, rdna4.VReg(gdrVS+0), gdrVK+0)
	for j := uint32(1); j < 32; j++ {
		a.VFmacF32(gdrVAcc, rdna4.VReg(gdrVS+j), gdrVK+j)
	}
	a.DSStoreB32(gdrVLidOff, gdrVAcc, gdrLDSKvStrip)

	a.SWaitKMCnt(0)
	a.VMovB32(gdrVT0, gdrSAlphaRaw)
	a.VAddF32(gdrVT0, gdrSDtBias, gdrVT0)
	a.VMulF32Lit(gdrVT1, gdrBitsLog2E, gdrVT0)
	a.VExpF32(gdrVT1, rdna4.VReg(gdrVT1))
	a.VAddF32(gdrVT1, rdna4.SFltPos1, gdrVT1)
	a.VLogF32(gdrVT1, rdna4.VReg(gdrVT1))
	a.VMulF32Lit(gdrVT1, gdrBitsLn2, gdrVT1)
	a.VMovB32Lit(gdrVT2, gdrBits20)
	a.VCmpGtF32(rdna4.VReg(gdrVT0), gdrVT2)
	a.VCndMaskB32E64(gdrVT1, rdna4.VReg(gdrVT1), rdna4.VReg(gdrVT0), rdna4.RegVccLo)
	a.VMulF32(gdrVT1, gdrSSsmA, gdrVT1)
	a.VMulF32Lit(gdrVT1, gdrBitsLog2E, gdrVT1)
	a.VExpF32(gdrVT1, rdna4.VReg(gdrVT1))
	a.VReadFirstLaneB32(gdrSGt, gdrVT1)

	a.VMovB32(gdrVT0, gdrSBetaRaw)
	a.VMulF32Lit(gdrVT0, gdrBitsNegLog2E, gdrVT0)
	a.VExpF32(gdrVT0, rdna4.VReg(gdrVT0))
	a.VAddF32(gdrVT0, rdna4.SFltPos1, gdrVT0)
	a.VRcpF32(gdrVT0, rdna4.VReg(gdrVT0))
	a.VReadFirstLaneB32(gdrSBt, gdrVT0)

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *gdnRecBatchBuilder) emitStateUpdateStage() {
	a := b.a
	a.SClause(3)
	a.DSLoadB32(gdrVT0, gdrVViOff, gdrLDSKvStrip+0)
	a.DSLoadB32(gdrVT1, gdrVViOff, gdrLDSKvStrip+512)
	a.DSLoadB32(gdrVT2, gdrVViOff, gdrLDSKvStrip+1024)
	a.DSLoadB32(gdrVT3, gdrVViOff, gdrLDSKvStrip+1536)
	a.SWaitDSCnt(0)
	a.VAddF32(gdrVT0, rdna4.VReg(gdrVT0), gdrVT1)
	a.VAddF32(gdrVT2, rdna4.VReg(gdrVT2), gdrVT3)
	a.VAddF32(gdrVT0, rdna4.VReg(gdrVT0), gdrVT2)
	a.SWaitLoadCnt(0)
	a.VFmaF32Mod(gdrVT0, gdrSGt, rdna4.VReg(gdrVT0), rdna4.VReg(gdrVVVal), rdna4.NegSrc0)
	a.VMulF32(gdrVAcc, gdrSBt, gdrVT0)

	a.SCmpEqU32(gdrSCommitMode, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	a.SCmpEqU32(gdrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_log")
	a.VAddNcU32(gdrVT1, gdrSSlotOff, gdrVViOff)
	a.DSLoadB32(gdrVT2, gdrVT1, gdrLDSKBase)
	a.VCmpEqU32(rdna4.SImm(0), gdrVLid)
	a.SAndSaveExecB32(gdrSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_log_gt")
	a.VMovB32(gdrVT3, gdrSGt)
	a.GlobalStoreB32(gdrVViOff, gdrVT3, gdrSCurLogLo, 0)
	a.Label("skip_log_gt")
	a.SMovB32(rdna4.RegExecLo, gdrSSaveExec)
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(gdrVViOff, gdrVT2, gdrSCurLogLo, 4)
	a.GlobalStoreB32(gdrVViOff, gdrVAcc, gdrSCurLogLo, 129*4)
	a.Label("skip_log")

	a.DSLoadB128(gdrVQ0, gdrVKSlotOff, gdrLDSQBase+0)
	a.VMovB32(gdrVT0, rdna4.SImm(0))
	for g := range uint32(8) {
		curQ, nxtQ := uint32(gdrVQ0), uint32(gdrVQ1)
		if g&1 == 1 {
			curQ, nxtQ = uint32(gdrVQ1), uint32(gdrVQ0)
		}
		if g < 7 {
			a.DSLoadB128(nxtQ, gdrVKSlotOff, gdrLDSQBase+uint16((g+1)*16))
		}
		base := gdrVS + g*4
		kBase := gdrVK + g*4
		a.VDualMulF32(base+0, gdrSGt, base+0, base+1, gdrSGt, base+1)
		a.VDualMulF32(base+2, gdrSGt, base+2, base+3, gdrSGt, base+3)
		a.VDualFmacF32(base+0, rdna4.VReg(kBase+0), gdrVAcc, base+1, rdna4.VReg(kBase+1), gdrVAcc)
		a.VDualFmacF32(base+2, rdna4.VReg(kBase+2), gdrVAcc, base+3, rdna4.VReg(kBase+3), gdrVAcc)
		if g < 7 {
			a.SWaitDSCnt(1)
		} else {
			a.SWaitDSCnt(0)
		}
		for k := range uint32(4) {
			a.VFmacF32(gdrVT0, rdna4.VReg(base+k), curQ+k)
		}
	}
	a.DSStoreB32(gdrVLidOff, gdrVT0, gdrLDSOStrip)

	a.SAddCoU32(gdrST, gdrST, rdna4.SImm(1))
	a.SAddCoU32Lit(gdrSCurQKVLo, gdrSCurQKVLo, 10240*4)
	a.SAddCoCiU32(gdrSCurQKVHi, gdrSCurQKVHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gdrSAlpLo, gdrSAlpLo, 48*4)
	a.SAddCoCiU32(gdrSAlpHi, gdrSAlpHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gdrSBetLo, gdrSBetLo, 48*4)
	a.SAddCoCiU32(gdrSBetHi, gdrSBetHi, rdna4.SImm(0))
	a.SAddCoU32Lit(gdrSCurLogLo, gdrSCurLogLo, 48*257*4)
	a.SAddCoCiU32(gdrSCurLogHi, gdrSCurLogHi, rdna4.SImm(0))
	a.SMovB32Lit(gdrSTmp0, 512)
	a.SXorB32(gdrSNxtSlotOff, gdrSSlotOff, gdrSTmp0)

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *gdnRecBatchBuilder) emitNormOutputStage() {
	a := b.a
	a.SCmpEqU32(gdrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_a")
	a.SCmpLtU32(gdrST, gdrSBatchT)
	a.SCBranchSCC0("skip_nxt_qk_ld")
	a.SAddCoU32(gdrSTmp0, gdrSCurQKVLo, gdrSQBaseOff)
	a.SAddCoCiU32(gdrSTmp1, gdrSCurQKVHi, rdna4.SImm(0))
	a.GlobalLoadB32(gdrVQ0+0, gdrVViOff, gdrSTmp0, 0)
	a.SAddCoU32Lit(gdrSTmp0, gdrSTmp0, 2048*4)
	a.SAddCoCiU32(gdrSTmp1, gdrSTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(gdrVQ0+1, gdrVViOff, gdrSTmp0, 0)
	a.Label("skip_nxt_qk_ld")

	a.SClause(3)
	a.DSLoadB32(gdrVT0, gdrVViOff, gdrLDSOStrip+0)
	a.DSLoadB32(gdrVT1, gdrVViOff, gdrLDSOStrip+512)
	a.DSLoadB32(gdrVT2, gdrVViOff, gdrLDSOStrip+1024)
	a.DSLoadB32(gdrVT3, gdrVViOff, gdrLDSOStrip+1536)
	a.SWaitDSCnt(0)
	a.VAddF32(gdrVT0, rdna4.VReg(gdrVT0), gdrVT1)
	a.VAddF32(gdrVT2, rdna4.VReg(gdrVT2), gdrVT3)
	a.VAddF32(gdrVT0, rdna4.VReg(gdrVT0), gdrVT2)
	a.VMulF32Lit(gdrVAcc, b.bitsInvSqrt128, gdrVT0)

	a.VMulF32(gdrVT1, rdna4.VReg(gdrVAcc), gdrVAcc)
	rdna4.EmitWave32ReduceSumF32(a, gdrVT1, gdrVT2)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(gdrSTmp0, gdrSSubInStrip, rdna4.SImm(2))
	a.VMovB32(gdrVT2, gdrSTmp0)
	a.DSStoreB32(gdrVT2, gdrVT1, gdrLDSRed)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SCmpLtU32(gdrST, gdrSBatchT)
	a.SCBranchSCC0("skip_strip0_a")
	a.SWaitLoadCnt(0)
	a.VAddNcU32(gdrVT2, gdrSNxtSlotOff, gdrVViOff)
	a.SClause(1)
	a.DSStoreB32(gdrVT2, gdrVQ0+0, gdrLDSQBase)
	a.DSStoreB32(gdrVT2, gdrVQ0+1, gdrLDSKBase)
	a.Label("skip_strip0_a")

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(gdrSKStrip, rdna4.SImm(0))
	a.SCBranchSCC0("skip_strip0_b")
	a.VMovB32(gdrVT0, rdna4.SImm(0))
	a.DSLoadB128(gdrVQ1, gdrVT0, gdrLDSRed)
	a.SWaitDSCnt(0)
	a.VAddF32(gdrVQ1+0, rdna4.VReg(gdrVQ1+0), gdrVQ1+1)
	a.VAddF32(gdrVQ1+2, rdna4.VReg(gdrVQ1+2), gdrVQ1+3)
	a.VAddF32(gdrVT0, rdna4.VReg(gdrVQ1+0), gdrVQ1+2)
	a.VMovB32Lit(gdrVT1, gdrBits128)
	a.VRcpF32(gdrVT2, rdna4.VReg(gdrVT1))
	a.VFmaF32Mod(gdrVT3, rdna4.VReg(gdrVT1), rdna4.VReg(gdrVT2), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(gdrVT2, rdna4.VReg(gdrVT3), rdna4.VReg(gdrVT2), rdna4.VReg(gdrVT2))
	a.VMulF32(gdrVT0, rdna4.VReg(gdrVT0), gdrVT2)
	a.VAddF32Lit(gdrVT0, gdrBitsEps, gdrVT0)
	a.VSqrtF32(gdrVT0, rdna4.VReg(gdrVT0))
	a.VRcpF32(gdrVT1, rdna4.VReg(gdrVT0))
	a.VFmaF32Mod(gdrVT3, rdna4.VReg(gdrVT0), rdna4.VReg(gdrVT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(gdrVT1, rdna4.VReg(gdrVT3), rdna4.VReg(gdrVT1), rdna4.VReg(gdrVT1))

	a.VMulF32(gdrVAcc, rdna4.VReg(gdrVAcc), gdrVNormW)
	a.VMulF32(gdrVAcc, rdna4.VReg(gdrVAcc), gdrVT1)
	a.VMulF32Lit(gdrVT0, gdrBitsNegLog2E, gdrVZVal)
	a.VExpF32(gdrVT0, rdna4.VReg(gdrVT0))
	a.VAddF32(gdrVT0, rdna4.SFltPos1, gdrVT0)
	a.VRcpF32(gdrVT0, rdna4.VReg(gdrVT0))
	a.VMulF32(gdrVAcc, rdna4.VReg(gdrVAcc), gdrVT0)

	a.SAddCoU32(gdrSTmp0, gdrSCurOutLo, gdrSZBaseOff)
	a.SAddCoCiU32(gdrSTmp1, gdrSCurOutHi, rdna4.SImm(0))
	a.GlobalStoreB32(gdrVViOff, gdrVAcc, gdrSTmp0, 0)
	a.Label("skip_strip0_b")
}

func (b *gdnRecBatchBuilder) emitEpilogue() {
	a := b.a
	a.SCmpEqU32(gdrSCommitMode, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(gdrSTmp0, gdrSStPtrLo)
	a.SMovB32(gdrSTmp1, gdrSStPtrHi)
	for grp := range uint32(4) {
		a.SClause(7)
		for j := range uint32(8) {
			a.GlobalStoreB32(gdrVViOff, gdrVS+grp*8+j, gdrSTmp0, int32(j*512))
		}
		if grp < 3 {
			a.SAddCoU32Lit(gdrSTmp0, gdrSTmp0, 4096)
			a.SAddCoCiU32(gdrSTmp1, gdrSTmp1, rdna4.SImm(0))
		}
	}

	a.Label("epilogue")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}
