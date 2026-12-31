package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

type exactFDivArgs struct {
	vDst, numSrc, vDen, r, errV, q uint32
}

type wave32PermRegs struct {
	sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi uint32
}

type wave32PrefixArgs struct {
	vInc, vExcl, vVal, vTmp       uint32
	sLo16Sum, sWaveTot, sHi16Mask uint32
}

// emitExactFDiv32 computes IEEE-754 exact vDst = numSrc / vDen using 3 scratch VGPRs (r, errV, q).
// Matches IR OpFDiv bit-for-bit on normalized inputs (matches prefill_qsa_v5_raw.go).
func emitExactFDiv32(a *rdna4.Asm, p exactFDivArgs) {
	a.VRcpF32(p.r, rdna4.VReg(p.vDen))
	a.VFmaF32Mod(p.errV, rdna4.VReg(p.vDen), rdna4.VReg(p.r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(p.r, rdna4.VReg(p.errV), rdna4.VReg(p.r), rdna4.VReg(p.r))
	a.VMulF32(p.q, p.numSrc, p.r)
	a.VFmaF32Mod(p.errV, rdna4.VReg(p.vDen), rdna4.VReg(p.q), p.numSrc, rdna4.NegSrc0)
	a.VFmaF32(p.vDst, rdna4.VReg(p.errV), rdna4.VReg(p.r), rdna4.VReg(p.q))
}

// emitWave32MaxF32 reduces vVal across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Requires sPermX4Lo/Hi = 0x32107654/0xBA98FEDC, sPermX8Lo/Hi = 0xFEDCBA98/0x76543210.
func emitWave32MaxF32(a *rdna4.Asm, vVal, vTmp uint32, p wave32PermRegs) {
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, p.sPermX4Lo, p.sPermX4Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, p.sPermX8Lo, p.sPermX8Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
}

// emitWave32SumF32 reduces vVal across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Exact same butterfly order as rdna4.EmitWave32ReduceSumF32 (0-ULP parity).
func emitWave32SumF32(a *rdna4.Asm, vVal, vTmp uint32, p wave32PermRegs) {
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, p.sPermX4Lo, p.sPermX4Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, p.sPermX8Lo, p.sPermX8Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VAddF32(vVal, rdna4.VReg(vVal), vTmp)
}

// emitWave32PrefixSumU32 computes a zero-LDS Wave32 inclusive & exclusive U32 prefix sum
// plus the scalar wave total (requires EXEC == 0xFFFFFFFF and sHi16Mask == 0xFFFF0000).
// Note: vVal must not alias vInc or vTmp. vExcl may alias vVal.
func emitWave32PrefixSumU32(a *rdna4.Asm, p wave32PrefixArgs) {
	a.VMovB32(p.vInc, rdna4.VReg(p.vVal))
	a.VAddNcU32DPP(p.vInc, p.vInc, p.vInc, rdna4.DPPRowShr1)
	a.VAddNcU32DPP(p.vInc, p.vInc, p.vInc, rdna4.DPPRowShr2)
	a.VAddNcU32DPP(p.vInc, p.vInc, p.vInc, rdna4.DPPRowShr4)
	a.VAddNcU32DPP(p.vInc, p.vInc, p.vInc, rdna4.DPPRowShr8)
	a.VReadLaneB32(p.sLo16Sum, p.vInc, rdna4.SImm(15))
	a.VAddNcU32(p.vTmp, p.sLo16Sum, p.vInc)
	a.VCndMaskB32E64(p.vInc, rdna4.VReg(p.vInc), rdna4.VReg(p.vTmp), p.sHi16Mask)
	a.VReadLaneB32(p.sWaveTot, p.vInc, rdna4.SImm(31))
	a.VSubNcU32(p.vExcl, rdna4.VReg(p.vInc), p.vVal)
}

// emitWave32MinU32 reduces vVal (unsigned min) across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Requires sPermX4Lo/Hi = 0x32107654/0xBA98FEDC, sPermX8Lo/Hi = 0xFEDCBA98/0x76543210.
func emitWave32MinU32(a *rdna4.Asm, vVal, vTmp uint32, p wave32PermRegs) {
	a.VMovB32DPP(vTmp, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VMovB32DPP(vTmp, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, p.sPermX4Lo, p.sPermX4Hi)
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, p.sPermX8Lo, p.sPermX8Hi)
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
}

// emitWave32SumU32 reduces vVal (unsigned sum) across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Requires sPermX4Lo/Hi = 0x32107654/0xBA98FEDC, sPermX8Lo/Hi = 0xFEDCBA98/0x76543210.
func emitWave32SumU32(a *rdna4.Asm, vVal, vTmp uint32, p wave32PermRegs) {
	a.VAddNcU32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddNcU32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, p.sPermX4Lo, p.sPermX4Hi)
	a.VAddNcU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, p.sPermX8Lo, p.sPermX8Hi)
	a.VAddNcU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VAddNcU32(vVal, rdna4.VReg(vVal), vTmp)
}

// emitSigmoidF32 computes 1 / (1 + exp(-x)) matching ir.Builder.Sigmoid lowering.
// Requires sLog2E = math.Float32bits(math.Log2E) (0x3FB8AA3B). vDst may alias vSrc.
func emitSigmoidF32(a *rdna4.Asm, vDst, vSrc, sLog2E uint32) {
	a.VSubF32(vDst, rdna4.SImm(0), vSrc)
	a.VMulF32(vDst, sLog2E, vDst)
	a.VExpF32(vDst, rdna4.VReg(vDst))
	a.VAddF32(vDst, rdna4.SFltPos1, vDst)
	a.VRcpF32(vDst, rdna4.VReg(vDst))
}

func dequantKernargFields() []rdna4.KernargField {
	return []rdna4.KernargField{
		{Offset: 0x00, Size: 8, Kind: 1},
		{Offset: 0x08, Size: 8, Kind: 1},
		{Offset: 0x10, Size: 8, Kind: 1},
		{Offset: 0x18, Size: 4, Kind: 2},
		{Offset: 0x1C, Size: 4, Kind: 2},
	}
}

func mustFinalizeDequantSpec(a *rdna4.Asm, spec rdna4.KernelSpec) rdna4.KernelSpec {
	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("Build%sRawSpec: %v", spec.Name, err))
	}
	spec.Code = code
	spec.KernargSize = 32
	spec.WGPModeZero = true
	spec.KernargFields = dequantKernargFields()
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", spec.Name, err))
	}
	return spec
}

const (
	dqQ8F_sRow        = 2
	dqQ8F_sWLo        = 4
	dqQ8F_sWHi        = 5
	dqQ8F_sDLo        = 6
	dqQ8F_sDHi        = 7
	dqQ8F_sRows       = 10
	dqQ8F_sCols       = 11
	dqQ8F_sNB32       = 12
	dqQ8F_sScaleBytes = 13
	dqQ8F_sRowBytesLo = 14
	dqQ8F_sRowBytesHi = 15
	dqQ8F_sQsLo       = 16
	dqQ8F_sDstRowLo   = 18
	dqQ8F_sDstRowHi   = 19
	dqQ8F_sColBase    = 20
	dqQ8F_sCols8      = 21
	dqQ8F_sTmp0       = 22
	dqQ8F_sTmp1       = 23
	dqQ8F_sSaveExec   = 24
	dqQ8F_vLid        = 0
	dqQ8F_vCol        = 1
	dqQ8F_vB32Off     = 2
	dqQ8F_vDstOff     = 3
	dqQ8F_vW0         = 4
	dqQ8F_vD          = 6
	dqQ8F_vOut0       = 8
	dqQ8F_vF0         = 12
	dqQ8F_vF1         = 13
	dqQ8F_vH0         = 14
	dqQ8F_vH1         = 15
	dqQ8F_vS0         = 16
	dqQ8F_vS1         = 17
	dqQ8F_vPair       = 18
)

func emitDequantQ8FP16Prologue(a *rdna4.Asm) {
	a.VMovB32(dqQ8F_vLid, rdna4.VReg(0))
	a.SMovB32(dqQ8F_sRow, rdna4.RegTTmp9)
	a.SLoadB256(dqQ8F_sWLo, 0, 0x00)
	a.SWaitKMCnt(0)
	a.SCmpLtU32(dqQ8F_sRow, dqQ8F_sRows)
	a.SCBranchSCC0("done")
	a.SLshrB32(dqQ8F_sNB32, dqQ8F_sCols, rdna4.SImm(5))
	a.SLshlB32(dqQ8F_sScaleBytes, dqQ8F_sNB32, rdna4.SImm(1))
	a.SMulI32(dqQ8F_sRowBytesLo, dqQ8F_sNB32, rdna4.SImm(34))
	a.SMulI32(dqQ8F_sTmp0, dqQ8F_sRow, dqQ8F_sRowBytesLo)
	a.SMulHiU32(dqQ8F_sTmp1, dqQ8F_sRow, dqQ8F_sRowBytesLo)
	a.SAddCoU32(dqQ8F_sWLo, dqQ8F_sWLo, dqQ8F_sTmp0)
	a.SAddCoCiU32(dqQ8F_sWHi, dqQ8F_sWHi, dqQ8F_sTmp1)
	a.SAddCoU32(dqQ8F_sQsLo, dqQ8F_sWLo, dqQ8F_sScaleBytes)
	a.SAddCoCiU32(dqQ8F_sQsLo+1, dqQ8F_sWHi, rdna4.SImm(0))
	a.SMulI32(dqQ8F_sTmp0, dqQ8F_sRow, dqQ8F_sCols)
	a.SMulHiU32(dqQ8F_sTmp1, dqQ8F_sRow, dqQ8F_sCols)
	a.SLshrB32(dqQ8F_sRowBytesHi, dqQ8F_sTmp0, rdna4.SImm(31))
	a.SLshlB32(dqQ8F_sTmp1, dqQ8F_sTmp1, rdna4.SImm(1))
	a.SOrB32(dqQ8F_sTmp1, dqQ8F_sTmp1, dqQ8F_sRowBytesHi)
	a.SLshlB32(dqQ8F_sTmp0, dqQ8F_sTmp0, rdna4.SImm(1))
	a.SAddCoU32(dqQ8F_sDstRowLo, dqQ8F_sDLo, dqQ8F_sTmp0)
	a.SAddCoCiU32(dqQ8F_sDstRowHi, dqQ8F_sDHi, dqQ8F_sTmp1)
}

func emitDequantQ8FP16VecLoop(a *rdna4.Asm) {
	a.SAndB32Lit(dqQ8F_sCols8, dqQ8F_sCols, 0xFFFFFFF8)
	a.SCmpEqU32(dqQ8F_sCols8, rdna4.SImm(0))
	a.SCBranchSCC1("tail_check")
	a.SMovB32(dqQ8F_sColBase, rdna4.SImm(0))
	a.Label("vec_loop")
	a.VLshlrevB32(dqQ8F_vCol, rdna4.SImm(3), dqQ8F_vLid)
	a.VAddNcU32(dqQ8F_vCol, dqQ8F_sColBase, dqQ8F_vCol)
	a.SMovB32(dqQ8F_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(dqQ8F_sCols8, dqQ8F_vCol)
	a.SAndSaveExecB32(dqQ8F_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("vec_skip")
	a.VLshrrevB32(dqQ8F_vB32Off, rdna4.SImm(5), dqQ8F_vCol)
	a.VLshlrevB32(dqQ8F_vB32Off, rdna4.SImm(1), dqQ8F_vB32Off)
	a.VLshlrevB32(dqQ8F_vDstOff, rdna4.SImm(1), dqQ8F_vCol)
	a.SClause(1)
	a.GlobalLoadB64(dqQ8F_vW0, dqQ8F_vCol, dqQ8F_sQsLo, 0)
	a.GlobalLoadU16(dqQ8F_vD, dqQ8F_vB32Off, dqQ8F_sWLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(dqQ8F_vD, rdna4.VReg(dqQ8F_vD), false)
	for wi := range uint32(2) {
		for p := range uint32(2) {
			b0 := p * 16
			a.VBfeI32(dqQ8F_vS0, rdna4.VReg(dqQ8F_vW0+wi), rdna4.SImm(b0), rdna4.SImm(8))
			a.VBfeI32(dqQ8F_vS1, rdna4.VReg(dqQ8F_vW0+wi), rdna4.SImm(b0+8), rdna4.SImm(8))
			a.VCvtF32I32(dqQ8F_vF0, rdna4.VReg(dqQ8F_vS0))
			a.VCvtF32I32(dqQ8F_vF1, rdna4.VReg(dqQ8F_vS1))
			a.VMulF32(dqQ8F_vF0, rdna4.VReg(dqQ8F_vD), dqQ8F_vF0)
			a.VMulF32(dqQ8F_vF1, rdna4.VReg(dqQ8F_vD), dqQ8F_vF1)
			a.VCvtF16F32E64(dqQ8F_vH0, rdna4.VReg(dqQ8F_vF0))
			a.VCvtF16F32E64(dqQ8F_vH1, rdna4.VReg(dqQ8F_vF1))
			a.VPackB32F16(dqQ8F_vOut0+wi*2+p, rdna4.VReg(dqQ8F_vH0), rdna4.VReg(dqQ8F_vH1))
		}
	}
	a.GlobalStoreB128NT(dqQ8F_vDstOff, dqQ8F_vOut0, dqQ8F_sDstRowLo, 0)
	a.Label("vec_skip")
	a.SMovB32(rdna4.RegExecLo, dqQ8F_sSaveExec)
	a.SAddCoU32Lit(dqQ8F_sColBase, dqQ8F_sColBase, 2048)
	a.SCmpLtU32(dqQ8F_sColBase, dqQ8F_sCols8)
	a.SCBranchSCC1("vec_loop")
}

func emitDequantQ8FP16Tail(a *rdna4.Asm) {
	a.Label("tail_check")
	a.SCmpEqU32(dqQ8F_sCols8, dqQ8F_sCols)
	a.SCBranchSCC1("done")
	a.SLshrB32(dqQ8F_sTmp0, dqQ8F_sCols, rdna4.SImm(1))
	a.SLshrB32(dqQ8F_sTmp1, dqQ8F_sCols8, rdna4.SImm(1))
	a.VAddNcU32(dqQ8F_vPair, dqQ8F_sTmp1, dqQ8F_vLid)
	a.VCmpGtU32(dqQ8F_sTmp0, dqQ8F_vPair)
	a.SAndSaveExecB32(dqQ8F_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("done")
	a.VLshlrevB32(dqQ8F_vCol, rdna4.SImm(1), dqQ8F_vPair)
	a.VLshrrevB32(dqQ8F_vB32Off, rdna4.SImm(5), dqQ8F_vCol)
	a.VLshlrevB32(dqQ8F_vB32Off, rdna4.SImm(1), dqQ8F_vB32Off)
	a.VLshlrevB32(dqQ8F_vDstOff, rdna4.SImm(2), dqQ8F_vPair)
	a.SClause(2)
	a.GlobalLoadI8(dqQ8F_vS0, dqQ8F_vCol, dqQ8F_sQsLo, 0)
	a.GlobalLoadI8(dqQ8F_vS1, dqQ8F_vCol, dqQ8F_sQsLo, 1)
	a.GlobalLoadU16(dqQ8F_vD, dqQ8F_vB32Off, dqQ8F_sWLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(dqQ8F_vD, rdna4.VReg(dqQ8F_vD), false)
	a.VCvtF32I32(dqQ8F_vF0, rdna4.VReg(dqQ8F_vS0))
	a.VCvtF32I32(dqQ8F_vF1, rdna4.VReg(dqQ8F_vS1))
	a.VMulF32(dqQ8F_vF0, rdna4.VReg(dqQ8F_vD), dqQ8F_vF0)
	a.VMulF32(dqQ8F_vF1, rdna4.VReg(dqQ8F_vD), dqQ8F_vF1)
	a.VCvtF16F32E64(dqQ8F_vH0, rdna4.VReg(dqQ8F_vF0))
	a.VCvtF16F32E64(dqQ8F_vH1, rdna4.VReg(dqQ8F_vF1))
	a.VPackB32F16(dqQ8F_vOut0, rdna4.VReg(dqQ8F_vH0), rdna4.VReg(dqQ8F_vH1))
	a.GlobalStoreB32NT(dqQ8F_vDstOff, dqQ8F_vOut0, dqQ8F_sDstRowLo, 0)
	a.Label("done")
	a.SEndPgm()
}

// BuildDequantQ8FP16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for DequantQ8_0SoAToFP16.
// Grid = (Rows, 1, 1), localX = 256. Uses QuantPushConst (32 bytes).
func BuildDequantQ8FP16RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitDequantQ8FP16Prologue(a)
	emitDequantQ8FP16VecLoop(a)
	emitDequantQ8FP16Tail(a)
	return mustFinalizeDequantSpec(a, rdna4.KernelSpec{
		Name: "DequantQ8FP16", VGPRCount: 24, SGPRCount: 32, LDSBytes: 0, MaxWGSize: 256,
	})
}

const (
	dqQ8S_sBlk        = 2
	dqQ8S_sRow        = 3
	dqQ8S_sWLo        = 4
	dqQ8S_sWHi        = 5
	dqQ8S_sDLo        = 6
	dqQ8S_sDHi        = 7
	dqQ8S_sScLo       = 8
	dqQ8S_sRows       = 10
	dqQ8S_sCols       = 11
	dqQ8S_sNB32       = 12
	dqQ8S_sNB256      = 13
	dqQ8S_sScaleBytes = 14
	dqQ8S_sRowBytesLo = 15
	dqQ8S_sQsLo       = 16
	dqQ8S_sTmp0       = 18
	dqQ8S_sTmp1       = 19
	dqQ8S_sDstRowLo   = 20
	dqQ8S_sDstRowHi   = 21
	dqQ8S_sPermX4Lo   = 22
	dqQ8S_sPermX4Hi   = 23
	dqQ8S_sPermX8Lo   = 24
	dqQ8S_sPermX8Hi   = 25
	dqQ8S_sF127       = 26
	dqQ8S_sFNeg127    = 27
	dqQ8S_sFInv127    = 28
	dqQ8S_sFTiny      = 29
	dqQ8S_sSaveExec   = 30
	dqQ8S_sZero       = 31
	dqQ8S_vLane       = 0
	dqQ8S_vU32Off     = 1
	dqQ8S_vB32Off     = 2
	dqQ8S_vW0         = 3
	dqQ8S_vW1         = 4
	dqQ8S_vD0         = 5
	dqQ8S_vD1         = 6
	dqQ8S_vM          = 7
	dqQ8S_vF          = 8
	dqQ8S_vT0         = 16
	dqQ8S_vT1         = 17
	dqQ8S_vT2         = 18
	dqQ8S_vInvSc      = 19
	dqQ8S_vPk         = 20
	dqQ8S_vScOff      = 21
)

func emitDequantQ8S8256Prologue(a *rdna4.Asm) {
	a.VMovB32(dqQ8S_vLane, rdna4.VReg(0))
	a.SMovB32(dqQ8S_sBlk, rdna4.RegTTmp9)
	a.SMovB32(dqQ8S_sRow, rdna4.RegTTmp7)
	a.SLoadB256(dqQ8S_sWLo, 0, 0x00)
	a.SWaitKMCnt(0)
	a.SCmpLtU32(dqQ8S_sRow, dqQ8S_sRows)
	a.SCBranchSCC0("done")
	a.SMovB32Lit(dqQ8S_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(dqQ8S_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(dqQ8S_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(dqQ8S_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(dqQ8S_sF127, 0x42FE0000)
	a.SMovB32Lit(dqQ8S_sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(dqQ8S_sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(dqQ8S_sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32(dqQ8S_sZero, rdna4.SImm(0))
	a.SLshrB32(dqQ8S_sNB32, dqQ8S_sCols, rdna4.SImm(5))
	a.SLshrB32(dqQ8S_sNB256, dqQ8S_sCols, rdna4.SImm(8))
	a.SLshlB32(dqQ8S_sScaleBytes, dqQ8S_sNB32, rdna4.SImm(1))
	a.SMulI32(dqQ8S_sRowBytesLo, dqQ8S_sNB32, rdna4.SImm(34))
	a.SMulI32(dqQ8S_sTmp0, dqQ8S_sRow, dqQ8S_sRowBytesLo)
	a.SMulHiU32(dqQ8S_sTmp1, dqQ8S_sRow, dqQ8S_sRowBytesLo)
	a.SAddCoU32(dqQ8S_sWLo, dqQ8S_sWLo, dqQ8S_sTmp0)
	a.SAddCoCiU32(dqQ8S_sWHi, dqQ8S_sWHi, dqQ8S_sTmp1)
	a.SAddCoU32(dqQ8S_sQsLo, dqQ8S_sWLo, dqQ8S_sScaleBytes)
	a.SAddCoCiU32(dqQ8S_sQsLo+1, dqQ8S_sWHi, rdna4.SImm(0))
	a.SMulI32(dqQ8S_sTmp0, dqQ8S_sRow, dqQ8S_sCols)
	a.SMulHiU32(dqQ8S_sTmp1, dqQ8S_sRow, dqQ8S_sCols)
	a.SAddCoU32(dqQ8S_sDstRowLo, dqQ8S_sDLo, dqQ8S_sTmp0)
	a.SAddCoCiU32(dqQ8S_sDstRowHi, dqQ8S_sDHi, dqQ8S_sTmp1)
}

func emitDequantQ8S8256Body(a *rdna4.Asm) {
	a.SLshlB32(dqQ8S_sTmp0, dqQ8S_sBlk, rdna4.SImm(8))
	a.VLshlrevB32(dqQ8S_vU32Off, rdna4.SImm(2), dqQ8S_vLane)
	a.VAddNcU32(dqQ8S_vU32Off, dqQ8S_sTmp0, dqQ8S_vU32Off)
	a.SLshlB32(dqQ8S_sTmp1, dqQ8S_sBlk, rdna4.SImm(4))
	a.VLshrrevB32(dqQ8S_vB32Off, rdna4.SImm(3), dqQ8S_vLane)
	a.VLshlrevB32(dqQ8S_vB32Off, rdna4.SImm(1), dqQ8S_vB32Off)
	a.VAddNcU32(dqQ8S_vB32Off, dqQ8S_sTmp1, dqQ8S_vB32Off)
	a.SClause(3)
	a.GlobalLoadB32(dqQ8S_vW0, dqQ8S_vU32Off, dqQ8S_sQsLo, 0)
	a.GlobalLoadB32(dqQ8S_vW1, dqQ8S_vU32Off, dqQ8S_sQsLo, 128)
	a.GlobalLoadU16(dqQ8S_vD0, dqQ8S_vB32Off, dqQ8S_sWLo, 0)
	a.GlobalLoadU16(dqQ8S_vD1, dqQ8S_vB32Off, dqQ8S_sWLo, 8)
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(dqQ8S_vD0, rdna4.VReg(dqQ8S_vD0), false)
	a.VCvtF32F16E64(dqQ8S_vD1, rdna4.VReg(dqQ8S_vD1), false)
	a.VMovB32(dqQ8S_vM, rdna4.SImm(0))
	for wi := range uint32(2) {
		for bi := range uint32(4) {
			fReg := dqQ8S_vF + wi*4 + bi
			a.VBfeI32(dqQ8S_vT0, rdna4.VReg(dqQ8S_vW0+wi), rdna4.SImm(bi*8), rdna4.SImm(8))
			a.VCvtF32I32(fReg, rdna4.VReg(dqQ8S_vT0))
			a.VMulF32(fReg, rdna4.VReg(dqQ8S_vD0+wi), fReg)
			a.VMaxNumF32Mod(dqQ8S_vM, rdna4.VReg(dqQ8S_vM), rdna4.VReg(fReg), rdna4.AbsSrc1)
		}
	}
	emitWave32MaxF32(a, dqQ8S_vM, dqQ8S_vT0, wave32PermRegs{dqQ8S_sPermX4Lo, dqQ8S_sPermX4Hi, dqQ8S_sPermX8Lo, dqQ8S_sPermX8Hi})
	emitExactFDiv32(a, exactFDivArgs{dqQ8S_vInvSc, dqQ8S_sF127, dqQ8S_vM, dqQ8S_vT0, dqQ8S_vT1, dqQ8S_vT2})
	a.VCmpLtF32(dqQ8S_sFTiny, dqQ8S_vM)
	a.VCndMaskB32(dqQ8S_vInvSc, dqQ8S_sZero, dqQ8S_vInvSc)
	a.SMovB32(dqQ8S_sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(dqQ8S_sSaveExec, rdna4.SImm(1))
	a.SMulI32(dqQ8S_sTmp0, dqQ8S_sRow, dqQ8S_sNB256)
	a.SAddCoU32(dqQ8S_sTmp0, dqQ8S_sTmp0, dqQ8S_sBlk)
	a.SLshlB32(dqQ8S_sTmp0, dqQ8S_sTmp0, rdna4.SImm(2))
	a.VMovB32(dqQ8S_vScOff, dqQ8S_sTmp0)
	a.VMulF32(dqQ8S_vT0, dqQ8S_sFInv127, dqQ8S_vM)
	a.GlobalStoreB32(dqQ8S_vScOff, dqQ8S_vT0, dqQ8S_sScLo, 0)
	a.SMovB32(rdna4.RegExecLo, dqQ8S_sSaveExec)
	for wi := range uint32(2) {
		a.VMovB32(dqQ8S_vPk, rdna4.SImm(0))
		for bi := range uint32(4) {
			a.VMulF32(dqQ8S_vT0, rdna4.VReg(dqQ8S_vF+wi*4+bi), dqQ8S_vInvSc)
			a.VRndneF32(dqQ8S_vT0, rdna4.VReg(dqQ8S_vT0))
			a.VMed3NumF32(dqQ8S_vT0, rdna4.VReg(dqQ8S_vT0), dqQ8S_sFNeg127, dqQ8S_sF127)
			a.VCvtI32F32(dqQ8S_vT0, rdna4.VReg(dqQ8S_vT0))
			a.VAndB32Lit(dqQ8S_vT0, 0xFF, dqQ8S_vT0)
			if bi == 0 {
				a.VMovB32(dqQ8S_vPk, rdna4.VReg(dqQ8S_vT0))
			} else {
				a.VLshlAddU32(dqQ8S_vPk, rdna4.VReg(dqQ8S_vT0), rdna4.SImm(bi*8), rdna4.VReg(dqQ8S_vPk))
			}
		}
		a.GlobalStoreB32NT(dqQ8S_vU32Off, dqQ8S_vPk, dqQ8S_sDstRowLo, int32(wi*128))
	}
	a.Label("done")
	a.SEndPgm()
}

// BuildDequantQ8S8256RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for DequantQ8_0SoAToInt8(per256=true).
// Grid = (Cols/256, Rows, 1), localX = 32. Uses QuantPushConst (32 bytes).
func BuildDequantQ8S8256RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitDequantQ8S8256Prologue(a)
	emitDequantQ8S8256Body(a)
	return mustFinalizeDequantSpec(a, rdna4.KernelSpec{
		Name: "DequantQ8S8256", VGPRCount: 24, SGPRCount: 32, LDSBytes: 0, MaxWGSize: 32, EnableWGIdY: true,
	})
}

const (
	dqQ6S_sBlk      = 2
	dqQ6S_sRow      = 3
	dqQ6S_sWLo      = 4
	dqQ6S_sWHi      = 5
	dqQ6S_sDLo      = 6
	dqQ6S_sDHi      = 7
	dqQ6S_sScLo     = 8
	dqQ6S_sRows     = 10
	dqQ6S_sCols     = 11
	dqQ6S_sNB256    = 12
	dqQ6S_sBlkQLLo  = 14
	dqQ6S_sBlkQLHi  = 15
	dqQ6S_sDstLo    = 16
	dqQ6S_sDstHi    = 17
	dqQ6S_sD        = 18
	dqQ6S_sTmp0     = 19
	dqQ6S_sTmp1     = 20
	dqQ6S_sPermX4Lo = 22
	dqQ6S_sPermX4Hi = 23
	dqQ6S_sPermX8Lo = 24
	dqQ6S_sPermX8Hi = 25
	dqQ6S_sF127     = 26
	dqQ6S_sFNeg127  = 27
	dqQ6S_sFInv127  = 28
	dqQ6S_sFTiny    = 29
	dqQ6S_sF32      = 30
	dqQ6S_sLo16Mask = 31
	dqQ6S_sSaveExec = 32
	dqQ6S_sPackMask = 33
	dqQ6S_sZero     = 34
	dqQ6S_sDScBase  = 36
	dqQ6S_sBlkQHLo  = 52
	dqQ6S_sBlkQHHi  = 53
	dqQ6S_sBlkScLo  = 54
	dqQ6S_sBlkScHi  = 55
	dqQ6S_sBlkDLo   = 56
	dqQ6S_sBlkDHi   = 57
	dqQ6S_sTmp2     = 58
	dqQ6S_sTotLo    = 59
	dqQ6S_sTotHi    = 60
	dqQ6S_sIdxLo    = 61
	dqQ6S_sIdxHi    = 62
	dqQ6S_vLane     = 0
	dqQ6S_vZero     = 1
	dqQ6S_vQl0      = 2
	dqQ6S_vQh0      = 6
	dqQ6S_vScRaw    = 8
	dqQ6S_vD        = 9
	dqQ6S_vM        = 10
	dqQ6S_vInvSc    = 11
	dqQ6S_vF        = 12
	dqQ6S_vT0       = 20
	dqQ6S_vT1       = 21
	dqQ6S_vT2       = 22
	dqQ6S_vDstOff   = 23
	dqQ6S_vPk       = 24
	dqQ6S_vQ1       = 25
	dqQ6S_vQ2       = 26
	dqQ6S_vQ3       = 27
	dqQ6S_vDSc      = 28
)

func emitDequantQ6S8256Prologue(a *rdna4.Asm) {
	a.VMovB32(dqQ6S_vLane, rdna4.VReg(0))
	a.VMovB32(dqQ6S_vZero, rdna4.SImm(0))
	a.SMovB32(dqQ6S_sBlk, rdna4.RegTTmp9)
	a.SMovB32(dqQ6S_sRow, rdna4.RegTTmp7)
	a.SLoadB256(dqQ6S_sWLo, 0, 0x00)
	a.SWaitKMCnt(0)
	a.SCmpLtU32(dqQ6S_sRow, dqQ6S_sRows)
	a.SCBranchSCC0("done")
	a.SMovB32Lit(dqQ6S_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(dqQ6S_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(dqQ6S_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(dqQ6S_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(dqQ6S_sF127, 0x42FE0000)
	a.SMovB32Lit(dqQ6S_sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(dqQ6S_sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(dqQ6S_sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(dqQ6S_sF32, 0x42000000)
	a.SMovB32Lit(dqQ6S_sLo16Mask, 0x0000FFFF)
	a.SMovB32Lit(dqQ6S_sPackMask, 0x11111111)
	a.SMovB32(dqQ6S_sZero, rdna4.SImm(0))
	a.SLshrB32(dqQ6S_sNB256, dqQ6S_sCols, rdna4.SImm(8))
	a.SMulI32(dqQ6S_sIdxLo, dqQ6S_sRow, dqQ6S_sNB256)
	a.SMulHiU32(dqQ6S_sIdxHi, dqQ6S_sRow, dqQ6S_sNB256)
	a.SMovB32Lit(dqQ6S_sTmp2, 210)
	a.SMulI32(dqQ6S_sTmp0, dqQ6S_sIdxLo, dqQ6S_sTmp2)
	a.SMulHiU32(dqQ6S_sTmp1, dqQ6S_sIdxLo, dqQ6S_sTmp2)
	a.SMulI32(dqQ6S_sIdxHi, dqQ6S_sIdxHi, dqQ6S_sTmp2)
	a.SAddCoU32(dqQ6S_sTmp1, dqQ6S_sTmp1, dqQ6S_sIdxHi)
	a.SAddCoU32(dqQ6S_sTotLo, dqQ6S_sWLo, dqQ6S_sTmp0)
	a.SAddCoCiU32(dqQ6S_sTotHi, dqQ6S_sWHi, dqQ6S_sTmp1)
	a.SLshlB32(dqQ6S_sTmp0, dqQ6S_sBlk, rdna4.SImm(7))
	a.SAddCoU32(dqQ6S_sBlkQLLo, dqQ6S_sTotLo, dqQ6S_sTmp0)
	a.SAddCoCiU32(dqQ6S_sBlkQLHi, dqQ6S_sTotHi, rdna4.SImm(0))
	a.SLshlB32(dqQ6S_sTmp1, dqQ6S_sNB256, rdna4.SImm(7))
	a.SAddCoU32(dqQ6S_sBlkQHLo, dqQ6S_sTotLo, dqQ6S_sTmp1)
	a.SAddCoCiU32(dqQ6S_sBlkQHHi, dqQ6S_sTotHi, rdna4.SImm(0))
	a.SLshlB32(dqQ6S_sTmp0, dqQ6S_sBlk, rdna4.SImm(6))
	a.SAddCoU32(dqQ6S_sBlkQHLo, dqQ6S_sBlkQHLo, dqQ6S_sTmp0)
	a.SAddCoCiU32(dqQ6S_sBlkQHHi, dqQ6S_sBlkQHHi, rdna4.SImm(0))
	a.SMulI32Lit(dqQ6S_sTmp1, dqQ6S_sNB256, 192)
	a.SAddCoU32(dqQ6S_sBlkScLo, dqQ6S_sTotLo, dqQ6S_sTmp1)
	a.SAddCoCiU32(dqQ6S_sBlkScHi, dqQ6S_sTotHi, rdna4.SImm(0))
	a.SLshlB32(dqQ6S_sTmp0, dqQ6S_sBlk, rdna4.SImm(4))
	a.SAddCoU32(dqQ6S_sBlkScLo, dqQ6S_sBlkScLo, dqQ6S_sTmp0)
	a.SAddCoCiU32(dqQ6S_sBlkScHi, dqQ6S_sBlkScHi, rdna4.SImm(0))
	a.SMulI32Lit(dqQ6S_sTmp1, dqQ6S_sNB256, 208)
	a.SAddCoU32(dqQ6S_sBlkDLo, dqQ6S_sTotLo, dqQ6S_sTmp1)
	a.SAddCoCiU32(dqQ6S_sBlkDHi, dqQ6S_sTotHi, rdna4.SImm(0))
	a.SLshlB32(dqQ6S_sTmp0, dqQ6S_sBlk, rdna4.SImm(1))
	a.SAddCoU32(dqQ6S_sBlkDLo, dqQ6S_sBlkDLo, dqQ6S_sTmp0)
	a.SAddCoCiU32(dqQ6S_sBlkDHi, dqQ6S_sBlkDHi, rdna4.SImm(0))
	a.SMulI32(dqQ6S_sTmp0, dqQ6S_sRow, dqQ6S_sCols)
	a.SMulHiU32(dqQ6S_sTmp1, dqQ6S_sRow, dqQ6S_sCols)
	a.SAddCoU32(dqQ6S_sDstLo, dqQ6S_sDLo, dqQ6S_sTmp0)
	a.SAddCoCiU32(dqQ6S_sDstHi, dqQ6S_sDHi, dqQ6S_sTmp1)
	a.SLshlB32(dqQ6S_sTmp0, dqQ6S_sBlk, rdna4.SImm(8))
	a.SAddCoU32(dqQ6S_sDstLo, dqQ6S_sDstLo, dqQ6S_sTmp0)
	a.SAddCoCiU32(dqQ6S_sDstHi, dqQ6S_sDstHi, rdna4.SImm(0))
}

func emitDequantQ6S8256LoadAndDecode(a *rdna4.Asm) {
	a.VAndB32(dqQ6S_vT0, rdna4.SImm(28), dqQ6S_vLane)
	a.VAndB32(dqQ6S_vT1, rdna4.SImm(3), dqQ6S_vLane)
	a.VLshlrevB32(dqQ6S_vDstOff, rdna4.SImm(2), dqQ6S_vT0)
	a.VOrB32(dqQ6S_vDstOff, rdna4.VReg(dqQ6S_vDstOff), dqQ6S_vT1)
	a.VLshlrevB32(dqQ6S_vT2, rdna4.SImm(1), dqQ6S_vT0)
	a.VOrB32(dqQ6S_vT2, rdna4.VReg(dqQ6S_vT2), dqQ6S_vT1)
	a.SClause(5)
	a.GlobalLoadU8(dqQ6S_vQl0+0, dqQ6S_vDstOff, dqQ6S_sBlkQLLo, 0)
	a.GlobalLoadU8(dqQ6S_vQl0+1, dqQ6S_vDstOff, dqQ6S_sBlkQLLo, 4)
	a.GlobalLoadU8(dqQ6S_vQl0+2, dqQ6S_vDstOff, dqQ6S_sBlkQLLo, 8)
	a.GlobalLoadU8(dqQ6S_vQl0+3, dqQ6S_vDstOff, dqQ6S_sBlkQLLo, 12)
	a.GlobalLoadU8(dqQ6S_vQh0+0, dqQ6S_vT2, dqQ6S_sBlkQHLo, 0)
	a.GlobalLoadU8(dqQ6S_vQh0+1, dqQ6S_vT2, dqQ6S_sBlkQHLo, 4)
	a.SMovB32(dqQ6S_sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(dqQ6S_sSaveExec, dqQ6S_sLo16Mask)
	a.GlobalLoadI8(dqQ6S_vScRaw, dqQ6S_vLane, dqQ6S_sBlkScLo, 0)
	a.SAndSaveExecB32(dqQ6S_sTmp0, rdna4.SImm(1))
	a.GlobalLoadU16(dqQ6S_vD, dqQ6S_vZero, dqQ6S_sBlkDLo, 0)
	a.SMovB32(rdna4.RegExecLo, dqQ6S_sSaveExec)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(dqQ6S_sD, dqQ6S_vD)
	a.VCvtF32F16E64(dqQ6S_vD, dqQ6S_sD, false)
	a.VReadFirstLaneB32(dqQ6S_sD, dqQ6S_vD)
	a.VCvtF32I32(dqQ6S_vScRaw, rdna4.VReg(dqQ6S_vScRaw))
	a.VMulF32(dqQ6S_vScRaw, dqQ6S_sD, dqQ6S_vScRaw)
	for i := range uint32(16) {
		a.VReadLaneB32(dqQ6S_sDScBase+i, dqQ6S_vScRaw, rdna4.SImm(i))
	}
	a.VMovB32(dqQ6S_vM, rdna4.SImm(0))
	for half := range uint32(2) {
		qlBase := dqQ6S_vQl0 + half*2
		qhReg := dqQ6S_vQh0 + half
		for q := range uint32(4) {
			fReg := dqQ6S_vF + half*4 + q
			qlReg := qlBase + (q & 1)
			if q < 2 {
				a.VAndB32(dqQ6S_vT0, rdna4.SImm(0x0F), qlReg)
			} else {
				a.VLshrrevB32(dqQ6S_vT0, rdna4.SImm(4), qlReg)
			}
			a.VBfeU32(dqQ6S_vT1, rdna4.VReg(qhReg), rdna4.SImm(q*2), rdna4.SImm(2))
			a.VLshlAddU32(dqQ6S_vT0, rdna4.VReg(dqQ6S_vT1), rdna4.SImm(4), rdna4.VReg(dqQ6S_vT0))
			a.VCvtF32U32(fReg, rdna4.VReg(dqQ6S_vT0))
			a.VSubRevF32(fReg, dqQ6S_sF32, fReg)
			scEven := dqQ6S_sDScBase + half*8 + q
			a.VMovB32(dqQ6S_vDSc, scEven+4)
			a.VCndMaskB32E64(dqQ6S_vDSc, rdna4.VReg(dqQ6S_vDSc), scEven, dqQ6S_sLo16Mask)
			a.VMulF32(fReg, rdna4.VReg(dqQ6S_vDSc), fReg)
			a.VMaxNumF32Mod(dqQ6S_vM, rdna4.VReg(dqQ6S_vM), rdna4.VReg(fReg), rdna4.AbsSrc1)
		}
	}
}

func emitDequantQ6S8256QuantStore(a *rdna4.Asm) {
	emitWave32MaxF32(a, dqQ6S_vM, dqQ6S_vT0, wave32PermRegs{dqQ6S_sPermX4Lo, dqQ6S_sPermX4Hi, dqQ6S_sPermX8Lo, dqQ6S_sPermX8Hi})
	emitExactFDiv32(a, exactFDivArgs{dqQ6S_vInvSc, dqQ6S_sF127, dqQ6S_vM, dqQ6S_vT0, dqQ6S_vT1, dqQ6S_vT2})
	a.VCmpLtF32(dqQ6S_sFTiny, dqQ6S_vM)
	a.VCndMaskB32(dqQ6S_vInvSc, dqQ6S_sZero, dqQ6S_vInvSc)
	a.SMovB32(dqQ6S_sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(dqQ6S_sSaveExec, rdna4.SImm(1))
	a.SMulI32(dqQ6S_sTmp0, dqQ6S_sRow, dqQ6S_sNB256)
	a.SAddCoU32(dqQ6S_sTmp0, dqQ6S_sTmp0, dqQ6S_sBlk)
	a.SLshlB32(dqQ6S_sTmp0, dqQ6S_sTmp0, rdna4.SImm(2))
	a.VMovB32(dqQ6S_vT1, dqQ6S_sTmp0)
	a.VMulF32(dqQ6S_vT0, dqQ6S_sFInv127, dqQ6S_vM)
	a.GlobalStoreB32(dqQ6S_vT1, dqQ6S_vT0, dqQ6S_sScLo, 0)
	a.SMovB32(rdna4.RegExecLo, dqQ6S_sSaveExec)
	a.VMovB32(dqQ6S_vDstOff, rdna4.VReg(dqQ6S_vLane))
	for idx := range uint32(8) {
		a.VMulF32(dqQ6S_vT0, rdna4.VReg(dqQ6S_vF+idx), dqQ6S_vInvSc)
		a.VRndneF32(dqQ6S_vT0, rdna4.VReg(dqQ6S_vT0))
		a.VMed3NumF32(dqQ6S_vT0, rdna4.VReg(dqQ6S_vT0), dqQ6S_sFNeg127, dqQ6S_sF127)
		a.VCvtI32F32(dqQ6S_vT0, rdna4.VReg(dqQ6S_vT0))
		a.VAndB32Lit(dqQ6S_vT0, 0xFF, dqQ6S_vT0)
		a.VMovB32DPP(dqQ6S_vQ1, dqQ6S_vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMovB32DPP(dqQ6S_vQ2, dqQ6S_vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VMovB32DPP(dqQ6S_vQ3, dqQ6S_vT0, rdna4.DPPQuadPerm(3, 2, 1, 0))
		a.VLshlAddU32(dqQ6S_vPk, rdna4.VReg(dqQ6S_vQ1), rdna4.SImm(8), rdna4.VReg(dqQ6S_vT0))
		a.VLshlAddU32(dqQ6S_vPk, rdna4.VReg(dqQ6S_vQ2), rdna4.SImm(16), rdna4.VReg(dqQ6S_vPk))
		a.VLshlAddU32(dqQ6S_vPk, rdna4.VReg(dqQ6S_vQ3), rdna4.SImm(24), rdna4.VReg(dqQ6S_vPk))
		a.SMovB32(dqQ6S_sSaveExec, rdna4.RegExecLo)
		a.SAndSaveExecB32(dqQ6S_sSaveExec, dqQ6S_sPackMask)
		a.GlobalStoreB32NT(dqQ6S_vDstOff, dqQ6S_vPk, dqQ6S_sDstLo, int32(idx*32))
		a.SMovB32(rdna4.RegExecLo, dqQ6S_sSaveExec)
	}
	a.Label("done")
	a.SEndPgm()
}

// BuildDequantQ6S8256RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for DequantQ6_KToInt8(per256=true).
// Grid = (Cols/256, Rows, 1), localX = 32. Uses QuantPushConst (32 bytes).
func BuildDequantQ6S8256RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitDequantQ6S8256Prologue(a)
	emitDequantQ6S8256LoadAndDecode(a)
	emitDequantQ6S8256QuantStore(a)
	return mustFinalizeDequantSpec(a, rdna4.KernelSpec{
		Name: "DequantQ6S8256", VGPRCount: 32, SGPRCount: 64, LDSBytes: 0, MaxWGSize: 32, EnableWGIdY: true,
	})
}
