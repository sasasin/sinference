package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const gclLocalX uint32 = 32

const (
	gcl_sWgX       = 2
	gcl_sWgY       = 3
	gcl_sInLo      = 4
	gcl_sInHi      = 5
	gcl_sOutLo     = 6
	gcl_sOutHi     = 7
	gcl_sHistLo    = 8
	gcl_sHistHi    = 9
	gcl_sWLo       = 10
	gcl_sT         = 12
	gcl_sTBase     = 14
	gcl_sNTok      = 15
	gcl_sDt        = 16
	gcl_sCurInLo   = 18
	gcl_sCurInHi   = 19
	gcl_sCurOutLo  = 20
	gcl_sCurOutHi  = 21
	gcl_sTmp0      = 22
	gcl_sTmp1      = 23
	gcl_sFNegLog2E = 24
	gcl_sFEps      = 25
	gcl_sPermX4Lo  = 26
	gcl_sPermX4Hi  = 27
	gcl_sPermX8Lo  = 28
	gcl_sPermX8Hi  = 29
	gcl_vW         = 0
	gcl_vWin0      = 16
	gcl_vWin1      = 20
	gcl_vWin2      = 24
	gcl_vRaw       = 28
	gcl_vY         = 36
	gcl_vT3        = 40
	gcl_vS         = 44
	gcl_vLid       = 48
	gcl_vChF16B    = 49
	gcl_vChF32B    = 50
	gcl_vChWB      = 51
	gcl_vSq        = 52
	gcl_vTmp0      = 53
	gcl_vTmp1      = 54
	gcl_vTmp2      = 55
)

func emitGDNConvL2Prologue(a *rdna4.Asm) {
	a.VMovB32(gcl_vLid, rdna4.VReg(0))
	a.SMovB32(gcl_sWgX, rdna4.RegTTmp9)
	a.SMovB32(gcl_sWgY, rdna4.RegTTmp7)
	a.SLoadB128(gcl_sInLo, 0, 0x00)
	a.SLoadB128(gcl_sHistLo, 0, 0x10)
	a.SLoadB32(gcl_sT, 0, 0x20)
	a.SWaitKMCnt(0)
	a.SLshlB32(gcl_sTBase, gcl_sWgY, rdna4.SImm(6))
	a.SCmpLtU32(gcl_sTBase, gcl_sT)
	a.SCBranchSCC0("done")
	a.SSubCoU32(gcl_sNTok, gcl_sT, gcl_sTBase)
	a.SMinU32(gcl_sNTok, gcl_sNTok, rdna4.SImm(64))
	a.SMovB32Lit(gcl_sFNegLog2E, math.Float32bits(float32(-math.Log2E)))
	a.SMovB32Lit(gcl_sFEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(gcl_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(gcl_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(gcl_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(gcl_sPermX8Hi, 0x76543210)
	a.SLshlB32(gcl_sTmp0, gcl_sWgX, rdna4.SImm(7))
	a.VLshlAddU32(gcl_vTmp0, rdna4.VReg(gcl_vLid), rdna4.SImm(2), gcl_sTmp0)
	a.VLshlrevB32(gcl_vChF16B, rdna4.SImm(1), gcl_vTmp0)
	a.VLshlrevB32(gcl_vChF32B, rdna4.SImm(2), gcl_vTmp0)
	a.VLshlrevB32(gcl_vChWB, rdna4.SImm(4), gcl_vTmp0)
	a.SClause(3)
	a.GlobalLoadB128(gcl_vW+0, gcl_vChWB, gcl_sWLo, 0)
	a.GlobalLoadB128(gcl_vW+4, gcl_vChWB, gcl_sWLo, 16)
	a.GlobalLoadB128(gcl_vW+8, gcl_vChWB, gcl_sWLo, 32)
	a.GlobalLoadB128(gcl_vW+12, gcl_vChWB, gcl_sWLo, 48)
	a.SMovB32Lit(gcl_sTmp1, 20480)
	a.SMulI32(gcl_sTmp0, gcl_sTBase, gcl_sTmp1)
	a.SMulHiU32(gcl_sTmp1, gcl_sTBase, gcl_sTmp1)
	a.SAddCoU32(gcl_sCurInLo, gcl_sInLo, gcl_sTmp0)
	a.SAddCoCiU32(gcl_sCurInHi, gcl_sInHi, gcl_sTmp1)
	a.SAddCoU32(gcl_sCurOutLo, gcl_sOutLo, gcl_sTmp0)
	a.SAddCoCiU32(gcl_sCurOutHi, gcl_sOutHi, gcl_sTmp1)
}

func emitGDNConvL2LoadHist(a *rdna4.Asm) {
	a.SCmpEqU32(gcl_sTBase, rdna4.SImm(0))
	a.SCBranchSCC0("hist_from_in")
	a.SAddCoU32Lit(gcl_sTmp0, gcl_sHistLo, 40960)
	a.SAddCoCiU32(gcl_sTmp1, gcl_sHistHi, rdna4.SImm(0))
	a.GlobalLoadB128(gcl_vWin0, gcl_vChF32B, gcl_sHistLo, 0)
	a.GlobalLoadB128(gcl_vWin1, gcl_vChF32B, gcl_sTmp0, 0)
	a.SAddCoU32Lit(gcl_sTmp0, gcl_sTmp0, 40960)
	a.SAddCoCiU32(gcl_sTmp1, gcl_sTmp1, rdna4.SImm(0))
	a.GlobalLoadB128(gcl_vWin2, gcl_vChF32B, gcl_sTmp0, 0)
	a.SWaitLoadCnt(0)
	a.SBranch("hist_done")
	a.Label("hist_from_in")
	a.SSubCoU32Lit(gcl_sTmp0, gcl_sCurInLo, 61440)
	a.SSubCoCiU32(gcl_sTmp1, gcl_sCurInHi, rdna4.SImm(0))
	a.GlobalLoadB64Ex(gcl_vRaw+0, gcl_vChF16B, gcl_sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(gcl_sTmp0, gcl_sTmp0, 20480)
	a.SAddCoCiU32(gcl_sTmp1, gcl_sTmp1, rdna4.SImm(0))
	a.GlobalLoadB64Ex(gcl_vRaw+2, gcl_vChF16B, gcl_sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(gcl_sTmp0, gcl_sTmp0, 20480)
	a.SAddCoCiU32(gcl_sTmp1, gcl_sTmp1, rdna4.SImm(0))
	a.GlobalLoadB64Ex(gcl_vRaw+4, gcl_vChF16B, gcl_sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for w := range uint32(2) {
		a.VCvtF32F16E64(gcl_vWin0+w*2+0, rdna4.VReg(gcl_vRaw+0+w), false)
		a.VCvtF32F16E64(gcl_vWin0+w*2+1, rdna4.VReg(gcl_vRaw+0+w), true)
		a.VCvtF32F16E64(gcl_vWin1+w*2+0, rdna4.VReg(gcl_vRaw+2+w), false)
		a.VCvtF32F16E64(gcl_vWin1+w*2+1, rdna4.VReg(gcl_vRaw+2+w), true)
		a.VCvtF32F16E64(gcl_vWin2+w*2+0, rdna4.VReg(gcl_vRaw+4+w), false)
		a.VCvtF32F16E64(gcl_vWin2+w*2+1, rdna4.VReg(gcl_vRaw+4+w), true)
	}
	a.Label("hist_done")
}

func emitGDNConvL2Step4(a *rdna4.Asm, vRawBase uint32) {
	for w := range uint32(2) {
		a.VCvtF32F16E64(gcl_vT3+w*2+0, rdna4.VReg(vRawBase+w), false)
		a.VCvtF32F16E64(gcl_vT3+w*2+1, rdna4.VReg(vRawBase+w), true)
	}
	for c := range uint32(4) {
		a.VMulF32(gcl_vY+c, rdna4.VReg(gcl_vW+c*4+0), gcl_vWin0+c)
	}
	for c := range uint32(4) {
		a.VFmacF32(gcl_vY+c, rdna4.VReg(gcl_vW+c*4+1), gcl_vWin1+c)
	}
	for c := range uint32(4) {
		a.VFmacF32(gcl_vY+c, rdna4.VReg(gcl_vW+c*4+2), gcl_vWin2+c)
	}
	for c := range uint32(4) {
		a.VFmacF32(gcl_vY+c, rdna4.VReg(gcl_vW+c*4+3), gcl_vT3+c)
	}
	for c := range uint32(4) {
		a.VMovB32(gcl_vWin0+c, rdna4.VReg(gcl_vWin1+c))
		a.VMovB32(gcl_vWin1+c, rdna4.VReg(gcl_vWin2+c))
		a.VMovB32(gcl_vWin2+c, rdna4.VReg(gcl_vT3+c))
	}
	for c := range uint32(4) {
		a.VMulF32(gcl_vS+c, gcl_sFNegLog2E, gcl_vY+c)
	}
	for c := range uint32(4) {
		a.VExpF32(gcl_vS+c, rdna4.VReg(gcl_vS+c))
	}
	for c := range uint32(4) {
		a.VAddF32(gcl_vS+c, rdna4.SFltPos1, gcl_vS+c)
	}
	for c := range uint32(4) {
		a.VRcpF32(gcl_vS+c, rdna4.VReg(gcl_vS+c))
	}
	for c := range uint32(4) {
		a.VMulF32(gcl_vY+c, rdna4.VReg(gcl_vY+c), gcl_vS+c)
	}
}

func emitGDNConvL2Norm4(a *rdna4.Asm) {
	a.VMulF32(gcl_vSq, rdna4.VReg(gcl_vY+0), gcl_vY+0)
	a.VFmacF32(gcl_vSq, rdna4.VReg(gcl_vY+1), gcl_vY+1)
	a.VFmacF32(gcl_vSq, rdna4.VReg(gcl_vY+2), gcl_vY+2)
	a.VFmacF32(gcl_vSq, rdna4.VReg(gcl_vY+3), gcl_vY+3)
	a.VAddF32DPP(gcl_vSq, gcl_vSq, gcl_vSq, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(gcl_vSq, gcl_vSq, gcl_vSq, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(gcl_vTmp0, gcl_vSq, gcl_sPermX4Lo, gcl_sPermX4Hi)
	a.VAddF32(gcl_vSq, rdna4.VReg(gcl_vSq), gcl_vTmp0)
	a.VPermLane16B32(gcl_vTmp0, gcl_vSq, gcl_sPermX8Lo, gcl_sPermX8Hi)
	a.VAddF32(gcl_vSq, rdna4.VReg(gcl_vSq), gcl_vTmp0)
	a.VPermLaneX16B32(gcl_vTmp0, gcl_vSq, rdna4.SImm(0), rdna4.SImm(0))
	a.VAddF32(gcl_vSq, rdna4.VReg(gcl_vSq), gcl_vTmp0)
	a.VAddF32(gcl_vSq, gcl_sFEps, gcl_vSq)
	a.VSqrtF32(gcl_vSq, rdna4.VReg(gcl_vSq))
	gdnEmitExactDiv(a, exactFDivArgs{gcl_vSq, rdna4.SFltPos1, gcl_vSq, gcl_vTmp0, gcl_vTmp1, gcl_vTmp2})
	for c := range uint32(4) {
		a.VMulF32(gcl_vY+c, rdna4.VReg(gcl_vY+c), gcl_vSq)
	}
}

func emitGDNConvL2PackStore4(a *rdna4.Asm, vDstBase uint32) {
	for w := range uint32(2) {
		a.VCvtF16F32E64(gcl_vTmp0, rdna4.VReg(gcl_vY+w*2+0))
		a.VCvtF16F32E64(gcl_vTmp1, rdna4.VReg(gcl_vY+w*2+1))
		a.VPackB32F16(vDstBase+w, rdna4.VReg(gcl_vTmp0), rdna4.VReg(gcl_vTmp1))
	}
	a.GlobalStoreB64Ex(gcl_vChF16B, vDstBase, gcl_sCurOutLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(gcl_sCurOutLo, gcl_sCurOutLo, 20480)
	a.SAddCoCiU32(gcl_sCurOutHi, gcl_sCurOutHi, rdna4.SImm(0))
}

func emitGDNConvL2Path(a *rdna4.Asm, pfx string, withL2 bool) {
	a.Label(pfx + "_loop4")
	a.SAddCoU32(gcl_sTmp0, gcl_sDt, rdna4.SImm(4))
	a.SCmpLeU32(gcl_sTmp0, gcl_sNTok)
	a.SCBranchSCC0(pfx + "_tail")
	a.SMovB32(gcl_sTmp0, gcl_sCurInLo)
	a.SMovB32(gcl_sTmp1, gcl_sCurInHi)
	for k := range uint32(4) {
		if k > 0 {
			a.SAddCoU32Lit(gcl_sTmp0, gcl_sTmp0, 20480)
			a.SAddCoCiU32(gcl_sTmp1, gcl_sTmp1, rdna4.SImm(0))
		}
		a.GlobalLoadB64Ex(gcl_vRaw+k*2, gcl_vChF16B, gcl_sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	}
	a.SAddCoU32Lit(gcl_sCurInLo, gcl_sTmp0, 20480)
	a.SAddCoCiU32(gcl_sCurInHi, gcl_sTmp1, rdna4.SImm(0))
	a.SWaitLoadCnt(0)
	for k := range uint32(4) {
		emitGDNConvL2Step4(a, gcl_vRaw+k*2)
		if withL2 {
			emitGDNConvL2Norm4(a)
		}
		emitGDNConvL2PackStore4(a, gcl_vRaw+k*2)
	}
	a.SAddCoU32(gcl_sDt, gcl_sDt, rdna4.SImm(4))
	a.SBranch(pfx + "_loop4")
	a.Label(pfx + "_tail")
	a.SCmpLtU32(gcl_sDt, gcl_sNTok)
	a.SCBranchSCC0("done")
	a.GlobalLoadB64Ex(gcl_vRaw+0, gcl_vChF16B, gcl_sCurInLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(gcl_sCurInLo, gcl_sCurInLo, 20480)
	a.SAddCoCiU32(gcl_sCurInHi, gcl_sCurInHi, rdna4.SImm(0))
	a.SWaitLoadCnt(0)
	emitGDNConvL2Step4(a, gcl_vRaw+0)
	if withL2 {
		emitGDNConvL2Norm4(a)
	}
	emitGDNConvL2PackStore4(a, gcl_vRaw+0)
	a.SAddCoU32(gcl_sDt, gcl_sDt, rdna4.SImm(1))
	a.SBranch(pfx + "_tail")
}

// BuildPrefillGDNConvL2F16RawSpec emits a single-Wave32 zero-LDS pure-Go RDNA4 kernel
// for PrefillGDNConvL2F16 (Conv1D + SiLU + L2Norm for Q/K, Conv1D + SiLU for V).
// Grid = (80, ceil(T/64), 1), localX = 32 (1 Wave32; each lane owns 4 contiguous channels).
// Uses PrefillGDNConvPushConst (40 B).
func BuildPrefillGDNConvL2F16RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitGDNConvL2Prologue(a)
	emitGDNConvL2LoadHist(a)
	a.SMovB32(gcl_sDt, rdna4.SImm(0))
	a.SCmpLtU32(gcl_sWgX, rdna4.SImm(32))
	a.SCBranchSCC0("v_path")
	emitGDNConvL2Path(a, "qk", true)
	a.Label("v_path")
	emitGDNConvL2Path(a, "v", false)
	a.Label("done")
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildPrefillGDNConvL2F16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name: "PrefillGDNConvL2F16", VGPRCount: 56, SGPRCount: 40, LDSBytes: 0,
		KernargSize: 40, MaxWGSize: gclLocalX, EnableWGIdY: true, WGPModeZero: true, Code: words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1}, {Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1}, {Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2}, {Offset: 0x24, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(PrefillGDNConvL2F16): %v", err))
	}
	return spec
}
