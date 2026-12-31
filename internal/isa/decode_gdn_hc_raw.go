package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	hwbSRLo      = 4
	hwbSRHi      = 5
	hwbSXNLo     = 6
	hwbSXNHi     = 7
	hwbSNWLo     = 8
	hwbSNWHi     = 9
	hwbSPrevLo   = 10
	hwbSPrevHi   = 11
	hwbSInjLo    = 12
	hwbSInjHi    = 13
	hwbSEspDirLo = 14
	hwbSEspFlgLo = 16
	hwbSDV4      = 18
	hwbSSubID    = 19
	hwbSD        = 20
	hwbSHasPrev  = 21
	hwbSDoNorm   = 22
	hwbSEspScale = 23
	hwbSMissLo   = 24
	hwbSMissHi   = 25
	hwbSHdrLo    = 26
	hwbSSc       = 28
	hwbSAddMiss  = 29
	hwbSEspFlag  = 30
	hwbSSaveExec = 31
	hwbSM0       = 32
	hwbSM1       = 33
	hwbSM2       = 34
	hwbSInjIdx   = 35
	hwbSTmp0     = 36
	hwbSTmp1     = 37
	hwbSRPtrLo   = 38
	hwbSRPtrHi   = 39
	hwbSXNPtrLo  = 40
	hwbSXNPtrHi  = 41
	hwbSNWPtrLo  = 42
	hwbSNWPtrHi  = 43
	hwbSPPtrLo   = 44
	hwbSPPtrHi   = 45
	hwbSMPtrLo   = 46
	hwbSMPtrHi   = 47

	hwbVR0   = 0
	hwbVP0   = 12
	hwbVM0   = 24
	hwbVLid  = 36
	hwbVOff0 = 37
	hwbVT0   = 38
	hwbVT1   = 39

	hwbBitsNegLog2E uint32 = 0xBFB8AA3B
	hwbBitsQuarter  uint32 = 0x3E800000
	hwbBitsEps      uint32 = 0x358637BD
)

type hcWriteNormBatchBuilder struct {
	a *rdna4.Asm
}

// BuildHCWriteNormBatchRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for HCWriteNormBatchSpec:
//   - Grid = (4, T, 1), localX = 256 (8 waves), EnableWGIdY = true.
//   - Register-caches all <=3 Vec4F32s of R per thread (D <= 3072 -> 12 VGPRs!) so R is read
//     ONLY ONCE from GDDR6 instead of 3 times across HasPrev + sumSq + normWrite!
//   - Overlaps R store + NormW load with the single 8-wave sumSq LDS reduction barrier.
//   - Fits in 40 VGPRs (W/SM=16 max occupancy!).
func BuildHCWriteNormBatchRawSpec() rdna4.KernelSpec {
	b := &hcWriteNormBatchBuilder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitPrevFlush()
	b.emitESP()
	b.emitNorm()

	b.a.Label("epilogue")
	b.a.SWaitStoreCnt(0)
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildHCWriteNormBatchRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "hc_write_norm_batch",
		VGPRCount:   40,
		SGPRCount:   64,
		LDSBytes:    32,
		KernargSize: 88,
		MaxWGSize:   256,
		EnableWGIdY: true,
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
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 3},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(hc_write_norm_batch): %v", err))
	}
	return spec
}

func (b *hcWriteNormBatchBuilder) emitLoad3(vDst, sBaseLo, scope uint32, tag string) {
	a := b.a
	a.SAndSaveExecB32(hwbSSaveExec, hwbSM0)
	a.SCBranchExecZ(tag + "_sk0")
	a.GlobalLoadB128Ex(vDst+0, hwbVOff0, sBaseLo, 0, 0, scope)
	a.Label(tag + "_sk0")
	a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)

	a.SAndSaveExecB32(hwbSSaveExec, hwbSM1)
	a.SCBranchExecZ(tag + "_sk1")
	a.VAddNcU32Lit(hwbVT0, 4096, hwbVOff0)
	a.GlobalLoadB128Ex(vDst+4, hwbVT0, sBaseLo, 0, 0, scope)
	a.Label(tag + "_sk1")
	a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)

	a.SAndSaveExecB32(hwbSSaveExec, hwbSM2)
	a.SCBranchExecZ(tag + "_sk2")
	a.VAddNcU32Lit(hwbVT1, 8192, hwbVOff0)
	a.GlobalLoadB128Ex(vDst+8, hwbVT1, sBaseLo, 0, 0, scope)
	a.Label(tag + "_sk2")
	a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)
}

func (b *hcWriteNormBatchBuilder) emitStore3(vSrc, sBaseLo uint32, tag string) {
	a := b.a
	a.SAndSaveExecB32(hwbSSaveExec, hwbSM0)
	a.SCBranchExecZ(tag + "_sk0")
	a.GlobalStoreB128(hwbVOff0, vSrc+0, sBaseLo, 0)
	a.Label(tag + "_sk0")
	a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)

	a.SAndSaveExecB32(hwbSSaveExec, hwbSM1)
	a.SCBranchExecZ(tag + "_sk1")
	a.VAddNcU32Lit(hwbVT0, 4096, hwbVOff0)
	a.GlobalStoreB128(hwbVT0, vSrc+4, sBaseLo, 0)
	a.Label(tag + "_sk1")
	a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)

	a.SAndSaveExecB32(hwbSSaveExec, hwbSM2)
	a.SCBranchExecZ(tag + "_sk2")
	a.VAddNcU32Lit(hwbVT1, 8192, hwbVOff0)
	a.GlobalStoreB128(hwbVT1, vSrc+8, sBaseLo, 0)
	a.Label(tag + "_sk2")
	a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)
}

func (b *hcWriteNormBatchBuilder) emitWGSum(needPostBarrier bool) {
	a := b.a
	rdna4.EmitWave32ReduceSumF32(a, hwbVT0, hwbVT1)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(hwbSTmp0, hwbSSubID, rdna4.SImm(2))
	a.VMovB32(hwbVT1, hwbSTmp0)
	a.DSStoreB32(hwbVT1, hwbVT0, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.VMovB32(hwbVT1, rdna4.SImm(0))
	a.SClause(1)
	a.DSLoadB128(hwbVM0+0, hwbVT1, 0)
	a.DSLoadB128(hwbVM0+4, hwbVT1, 16)
	a.SWaitDSCnt(0)
	a.VAddF32(hwbVM0+0, rdna4.VReg(hwbVM0+0), hwbVM0+1)
	a.VAddF32(hwbVM0+2, rdna4.VReg(hwbVM0+2), hwbVM0+3)
	a.VAddF32(hwbVM0+4, rdna4.VReg(hwbVM0+4), hwbVM0+5)
	a.VAddF32(hwbVM0+6, rdna4.VReg(hwbVM0+6), hwbVM0+7)
	a.VAddF32(hwbVM0+0, rdna4.VReg(hwbVM0+0), hwbVM0+2)
	a.VAddF32(hwbVM0+4, rdna4.VReg(hwbVM0+4), hwbVM0+6)
	a.VAddF32(hwbVT0, rdna4.VReg(hwbVM0+0), hwbVM0+4)
	if needPostBarrier {
		a.SBarrier()
	}
}

func (b *hcWriteNormBatchBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(hwbVLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)

	a.SLoadB128(hwbSRLo, 0, 0x00)
	a.SLoadB128(hwbSNWLo, 0, 0x10)
	a.SLoadB128(hwbSInjLo, 0, 0x20)
	a.SLoadB64(hwbSEspFlgLo, 0, 0x30)
	a.SLoadB128(hwbSD, 0, 0x38)
	a.SLoadB128(hwbSMissLo, 0, 0x48)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(hwbVT0, rdna4.SImm(5), hwbVLid)
	a.VReadLaneB32(hwbSSubID, hwbVT0, rdna4.SImm(0))

	a.SLshrB32(hwbSDV4, hwbSD, rdna4.SImm(2))
	a.SLshlB32(hwbSTmp0, hwbSD, rdna4.SImm(2))

	a.SMulI32(hwbSTmp1, 2, hwbSTmp0)
	a.SAddCoU32(hwbSNWPtrLo, hwbSNWLo, hwbSTmp1)
	a.SAddCoCiU32(hwbSNWPtrHi, hwbSNWHi, rdna4.SImm(0))

	a.SMulI32(hwbSTmp1, 3, hwbSTmp0)
	a.SAddCoU32(hwbSPPtrLo, hwbSPrevLo, hwbSTmp1)
	a.SAddCoCiU32(hwbSPPtrHi, hwbSPrevHi, rdna4.SImm(0))
	a.SAddCoU32(hwbSMPtrLo, hwbSMissLo, hwbSTmp1)
	a.SAddCoCiU32(hwbSMPtrHi, hwbSMissHi, rdna4.SImm(0))

	a.SLshlB32(hwbSInjIdx, 3, rdna4.SImm(2))
	a.SAddCoU32(hwbSInjIdx, hwbSInjIdx, 2)
	a.SMulI32(hwbSSc, hwbSInjIdx, hwbSTmp0)
	a.SMulHiU32(hwbSAddMiss, hwbSInjIdx, hwbSTmp0)
	a.SAddCoU32(hwbSRPtrLo, hwbSRLo, hwbSSc)
	a.SAddCoCiU32(hwbSRPtrHi, hwbSRHi, hwbSAddMiss)
	a.SAddCoU32(hwbSXNPtrLo, hwbSXNLo, hwbSSc)
	a.SAddCoCiU32(hwbSXNPtrHi, hwbSXNHi, hwbSAddMiss)

	a.VLshlrevB32(hwbVOff0, rdna4.SImm(4), hwbVLid)
	a.VCmpGtU32(hwbSDV4, hwbVLid)
	a.SMovB32(hwbSM0, rdna4.RegVccLo)
	a.VAddNcU32Lit(hwbVT0, 256, hwbVLid)
	a.VCmpGtU32(hwbSDV4, hwbVT0)
	a.SMovB32(hwbSM1, rdna4.RegVccLo)
	a.VAddNcU32Lit(hwbVT0, 512, hwbVLid)
	a.VCmpGtU32(hwbSDV4, hwbVT0)
	a.SMovB32(hwbSM2, rdna4.RegVccLo)

	b.emitLoad3(hwbVR0, hwbSRPtrLo, rdna4.ScopeCU, "ld_r")
}

func (b *hcWriteNormBatchBuilder) emitPrevFlush() {
	a := b.a
	a.SAndB32(hwbSTmp0, hwbSHasPrev, rdna4.SImm(1))
	a.SCmpEqU32(hwbSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("skip_prev")

	a.SLshlB32(hwbSTmp1, hwbSInjIdx, rdna4.SImm(2))
	a.SAddCoU32(hwbSTmp0, hwbSInjLo, hwbSTmp1)
	a.SAddCoCiU32(hwbSTmp1, hwbSInjHi, rdna4.SImm(0))
	a.SLoadB32(hwbSSc, hwbSTmp0, 0)

	a.SAndB32(hwbSTmp0, hwbSHasPrev, rdna4.SImm(2))
	a.SCmpLgU32(hwbSTmp0, rdna4.SImm(0))
	a.SCSelectB32(hwbSAddMiss, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(hwbSTmp0, hwbSHasPrev, rdna4.SImm(4))
	a.SCmpEqU32(hwbSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("skip_hdr_chk")
	a.SLoadB32(hwbSTmp0, hwbSHdrLo, 12)
	a.SWaitKMCnt(0)
	a.SCmpLgU32(hwbSTmp0, rdna4.SImm(0))
	a.SCSelectB32(hwbSAddMiss, rdna4.SImm(1), rdna4.SImm(0))
	a.Label("skip_hdr_chk")

	b.emitLoad3(hwbVP0, hwbSPPtrLo, rdna4.ScopeCU, "ld_prev")
	a.SCmpEqU32(hwbSAddMiss, rdna4.SImm(0))
	a.SCBranchSCC1("skip_ld_miss")
	b.emitLoad3(hwbVM0, hwbSMPtrLo, rdna4.ScopeSYS, "ld_miss")
	a.Label("skip_ld_miss")

	a.SWaitKMCnt(0)
	a.VMovB32(hwbVT0, hwbSSc)
	a.VMulF32Lit(hwbVT0, hwbBitsQuarter, hwbVT0)
	a.VMulF32Lit(hwbVT0, hwbBitsNegLog2E, hwbVT0)
	a.VExpF32(hwbVT0, rdna4.VReg(hwbVT0))
	a.VAddF32(hwbVT0, rdna4.SFltPos1, hwbVT0)
	a.VRcpF32(hwbVT0, rdna4.VReg(hwbVT0))
	a.VMulF32(hwbVT0, rdna4.SFltPos2, hwbVT0)
	a.VReadFirstLaneB32(hwbSSc, hwbVT0)

	a.SWaitLoadCnt(0)
	a.SCmpEqU32(hwbSAddMiss, rdna4.SImm(0))
	a.SCBranchSCC1("prev_no_miss")
	for i := range uint32(12) {
		a.VAddF32(hwbVP0+i, rdna4.VReg(hwbVP0+i), hwbVM0+i)
	}
	a.Label("prev_no_miss")
	for i := range uint32(12) {
		a.VFmacF32(hwbVR0+i, hwbSSc, hwbVP0+i)
	}

	a.SCmpLgU32(hwbSEspScale, rdna4.SImm(0))
	a.SCBranchSCC1("check_esp")
	b.emitStore3(hwbVR0, hwbSRPtrLo, "st_r_fast")
	a.SBranch("do_norm_sec")

	a.Label("skip_prev")
	a.SWaitLoadCnt(0)
}

func (b *hcWriteNormBatchBuilder) emitESP() {
	a := b.a
	a.Label("check_esp")
	a.SCmpEqU32(hwbSEspScale, rdna4.SImm(0))
	a.SCBranchSCC1("do_norm_sec")
	a.SLoadB32(hwbSEspFlag, hwbSEspFlgLo, 0)
	a.SWaitKMCnt(0)
	a.SCmpLgU32(hwbSEspFlag, rdna4.SImm(0))
	a.SCBranchSCC1("esp_active")
	a.SAndB32(hwbSTmp0, hwbSHasPrev, rdna4.SImm(1))
	a.SCmpEqU32(hwbSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("do_norm_sec")
	b.emitStore3(hwbVR0, hwbSRPtrLo, "st_r_noesp")
	a.SBranch("do_norm_sec")

	a.Label("esp_active")
	b.emitLoad3(hwbVP0, hwbSEspDirLo, rdna4.ScopeCU, "ld_esp")
	a.SWaitLoadCnt(0)
	a.VMovB32(hwbVT0, rdna4.SImm(0))
	masks := [3]uint32{hwbSM0, hwbSM1, hwbSM2}
	for ch := range uint32(3) {
		a.SAndSaveExecB32(hwbSSaveExec, masks[ch])
		a.SCBranchExecZ(fmt.Sprintf("esp_dot_sk%d", ch))
		for k := range uint32(4) {
			a.VFmacF32(hwbVT0, rdna4.VReg(hwbVR0+ch*4+k), hwbVP0+ch*4+k)
		}
		a.Label(fmt.Sprintf("esp_dot_sk%d", ch))
		a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)
	}
	b.emitWGSum(true)
	a.VMulF32(hwbVT0, hwbSEspScale, hwbVT0)
	a.SCmpEqU32(hwbSEspFlag, rdna4.SImm(2))
	a.SCBranchSCC0("esp_have_coeff")
	a.SMovB32Lit(hwbSTmp1, 0x80000000)
	a.VMovB32(hwbVT1, hwbSEspScale)
	a.VXorB32(hwbVT0, hwbSTmp1, hwbVT1)
	a.Label("esp_have_coeff")
	a.VReadFirstLaneB32(hwbSTmp0, hwbVT0)
	a.SMovB32Lit(hwbSTmp1, 0x80000000)
	a.SXorB32(hwbSTmp0, hwbSTmp0, hwbSTmp1)
	for i := range uint32(12) {
		a.VFmacF32(hwbVR0+i, hwbSTmp0, hwbVP0+i)
	}
	b.emitStore3(hwbVR0, hwbSRPtrLo, "st_r_esp")
}

func (b *hcWriteNormBatchBuilder) emitNorm() {
	a := b.a
	a.Label("do_norm_sec")
	a.SCmpEqU32(hwbSDoNorm, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")

	b.emitLoad3(hwbVP0, hwbSNWPtrLo, rdna4.ScopeCU, "ld_nw")

	a.VMovB32(hwbVT0, rdna4.SImm(0))
	masks := [3]uint32{hwbSM0, hwbSM1, hwbSM2}
	for ch := range uint32(3) {
		a.SAndSaveExecB32(hwbSSaveExec, masks[ch])
		a.SCBranchExecZ(fmt.Sprintf("sq_sk%d", ch))
		for k := range uint32(4) {
			a.VFmacF32(hwbVT0, rdna4.VReg(hwbVR0+ch*4+k), hwbVR0+ch*4+k)
		}
		a.Label(fmt.Sprintf("sq_sk%d", ch))
		a.SMovB32(rdna4.RegExecLo, hwbSSaveExec)
	}
	b.emitWGSum(false)

	a.VCvtF32U32(hwbVT1, hwbSD)
	a.VRcpF32(hwbVM0, rdna4.VReg(hwbVT1))
	a.VFmaF32Mod(hwbVM0+1, rdna4.VReg(hwbVT1), rdna4.VReg(hwbVM0), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(hwbVM0, rdna4.VReg(hwbVM0+1), rdna4.VReg(hwbVM0), rdna4.VReg(hwbVM0))
	a.VMulF32(hwbVT0, rdna4.VReg(hwbVT0), hwbVM0)
	a.VAddF32Lit(hwbVT0, hwbBitsEps, hwbVT0)
	a.VSqrtF32(hwbVT0, rdna4.VReg(hwbVT0))
	a.VRcpF32(hwbVT1, rdna4.VReg(hwbVT0))
	a.VFmaF32Mod(hwbVM0+1, rdna4.VReg(hwbVT0), rdna4.VReg(hwbVT1), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(hwbVT1, rdna4.VReg(hwbVM0+1), rdna4.VReg(hwbVT1), rdna4.VReg(hwbVT1))
	a.VReadFirstLaneB32(hwbSTmp0, hwbVT1)

	a.SWaitLoadCnt(0)
	for i := range uint32(12) {
		a.VMulF32(hwbVP0+i, rdna4.VReg(hwbVR0+i), hwbVP0+i)
		a.VMulF32(hwbVP0+i, hwbSTmp0, hwbVP0+i)
	}
	b.emitStore3(hwbVP0, hwbSXNPtrLo, "st_xn")
}
