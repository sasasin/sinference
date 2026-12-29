package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// emitExactFDiv32 computes IEEE-754 exact vDst = numSrc / vDen using 3 scratch VGPRs (r, errV, q).
// Matches IR OpFDiv bit-for-bit on normalized inputs (matches prefill_qsa_v5_raw.go).
func emitExactFDiv32(a *rdna4.Asm, vDst, numSrc, vDen, r, errV, q uint32) {
	a.VRcpF32(r, rdna4.VReg(vDen))
	a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
	a.VMulF32(q, numSrc, r)
	a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
	a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
}

// emitWave32MaxF32 reduces vVal across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Requires sPermX4Lo/Hi = 0x32107654/0xBA98FEDC, sPermX8Lo/Hi = 0xFEDCBA98/0x76543210.
func emitWave32MaxF32(a *rdna4.Asm, vVal, vTmp, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi uint32) {
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, sPermX4Lo, sPermX4Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, sPermX8Lo, sPermX8Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
}

// emitWave32SumF32 reduces vVal across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Exact same butterfly order as rdna4.EmitWave32ReduceSumF32 (0-ULP parity).
func emitWave32SumF32(a *rdna4.Asm, vVal, vTmp, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi uint32) {
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, sPermX4Lo, sPermX4Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, sPermX8Lo, sPermX8Hi)
	a.VAddF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VAddF32(vVal, rdna4.VReg(vVal), vTmp)
}

// emitWave32PrefixSumU32 computes a zero-LDS Wave32 inclusive & exclusive U32 prefix sum
// plus the scalar wave total (requires EXEC == 0xFFFFFFFF and sHi16Mask == 0xFFFF0000).
// Note: vVal must not alias vInc or vTmp. vExcl may alias vVal.
func emitWave32PrefixSumU32(a *rdna4.Asm, vInc, vExcl, vVal, vTmp, sLo16Sum, sWaveTot, sHi16Mask uint32) {
	a.VMovB32(vInc, rdna4.VReg(vVal))
	a.VAddNcU32DPP(vInc, vInc, vInc, rdna4.DPPRowShr1)
	a.VAddNcU32DPP(vInc, vInc, vInc, rdna4.DPPRowShr2)
	a.VAddNcU32DPP(vInc, vInc, vInc, rdna4.DPPRowShr4)
	a.VAddNcU32DPP(vInc, vInc, vInc, rdna4.DPPRowShr8)
	a.VReadLaneB32(sLo16Sum, vInc, rdna4.SImm(15))
	a.VAddNcU32(vTmp, sLo16Sum, vInc)
	a.VCndMaskB32E64(vInc, rdna4.VReg(vInc), rdna4.VReg(vTmp), sHi16Mask)
	a.VReadLaneB32(sWaveTot, vInc, rdna4.SImm(31))
	a.VSubNcU32(vExcl, rdna4.VReg(vInc), vVal)
}

// emitWave32MinU32 reduces vVal (unsigned min) across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Requires sPermX4Lo/Hi = 0x32107654/0xBA98FEDC, sPermX8Lo/Hi = 0xFEDCBA98/0x76543210.
func emitWave32MinU32(a *rdna4.Asm, vVal, vTmp, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi uint32) {
	a.VMovB32DPP(vTmp, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VMovB32DPP(vTmp, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, sPermX4Lo, sPermX4Hi)
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, sPermX8Lo, sPermX8Hi)
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VMinU32(vVal, rdna4.VReg(vVal), vTmp)
}

// emitWave32SumU32 reduces vVal (unsigned sum) across all 32 lanes via zero-LDS DPP + VPermLane16/X16.
// Requires sPermX4Lo/Hi = 0x32107654/0xBA98FEDC, sPermX8Lo/Hi = 0xFEDCBA98/0x76543210.
func emitWave32SumU32(a *rdna4.Asm, vVal, vTmp, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi uint32) {
	a.VAddNcU32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddNcU32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, sPermX4Lo, sPermX4Hi)
	a.VAddNcU32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, sPermX8Lo, sPermX8Hi)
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

// BuildDequantQ8FP16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for DequantQ8_0SoAToFP16.
// Grid = (Rows, 1, 1), localX = 256. Uses QuantPushConst (32 bytes).
//
// Each thread processes 8 consecutive S8 elements per iteration:
//   - 1x GlobalLoadB64 (8 S8 weights) + 1x GlobalLoadU16 (FP16 block scale, 4x fewer vs IR)
//   - 8x VBfeI32 + VCvtF32I32 + VMulF32 + 4x PackHalf2x16 (RN, exact IR parity)
//   - 1x GlobalStoreB128NT (16 B streaming store)
// Clean fallback handles any cols not divisible by 8 (pair-wise).
func BuildDequantQ8FP16RawSpec() rdna4.KernelSpec {
	const (
		sRow         = 2
		sWLo, sWHi   = 4, 5   // SrcAddr (0x00)
		sDLo, sDHi   = 6, 7   // DstAddr (0x08)
		sScLo, sScHi = 8, 9   // ScaleAddr (0x10)
		sRows        = 10     // Rows (0x18)
		sCols        = 11     // Cols (0x1C)
		sNB32        = 12     // cols >> 5
		sScaleBytes  = 13     // nb32 << 1
		sRowBytesLo  = 14     // nb32 * 34 (lo)
		sRowBytesHi  = 15     // (hi)
		sQsLo, sQsHi = 16, 17 // rowBase + scaleBytes
		sDstRowLo    = 18
		sDstRowHi    = 19
		sColBase     = 20
		sCols8       = 21 // cols & ~7
		sTmp0        = 22
		sTmp1        = 23
		sSaveExec    = 24
	)
	const (
		vLid    = 0
		vCol    = 1
		vB32Off = 2
		vDstOff = 3
		vW0     = 4 // 4..5 (64-bit load)
		vW1     = 5
		vD      = 6
		vOut0   = 8 // 8..11 (128-bit store)
		vOut1   = 9
		vOut2   = 10
		vOut3   = 11
		vF0     = 12
		vF1     = 13
		vH0     = 14
		vH1     = 15
		vS0     = 16
		vS1     = 17
		vPair   = 18
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sRow, rdna4.RegTTmp9)

	a.SLoadB256(sWLo, 0, 0x00)
	a.SWaitKMCnt(0)

	a.SCmpLtU32(sRow, sRows)
	a.SCBranchSCC0("done")

	// nb32 = cols >> 5, scaleBytes = nb32 << 1, rowBytes = nb32 * 34
	a.SLshrB32(sNB32, sCols, rdna4.SImm(5))
	a.SLshlB32(sScaleBytes, sNB32, rdna4.SImm(1))
	a.SMulI32(sRowBytesLo, sNB32, rdna4.SImm(34))

	// rowBase = wAddr + row * rowBytes (64-bit)
	a.SMulI32(sTmp0, sRow, sRowBytesLo)
	a.SMulHiU32(sTmp1, sRow, sRowBytesLo)
	a.SAddCoU32(sWLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWHi, sWHi, sTmp1)
	// qsBase = rowBase + scaleBytes
	a.SAddCoU32(sQsLo, sWLo, sScaleBytes)
	a.SAddCoCiU32(sQsHi, sWHi, rdna4.SImm(0))

	// dstRow = dstAddr + row * cols * 2 (64-bit)
	a.SMulI32(sTmp0, sRow, sCols)
	a.SMulHiU32(sTmp1, sRow, sCols)
	a.SLshrB32(sRowBytesHi, sTmp0, rdna4.SImm(31))
	a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(1))
	a.SOrB32(sTmp1, sTmp1, sRowBytesHi)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
	a.SAddCoU32(sDstRowLo, sDLo, sTmp0)
	a.SAddCoCiU32(sDstRowHi, sDHi, sTmp1)

	// Main 8-element vectorized loop: stride = 256 * 8 = 2048 elements
	a.SAndB32Lit(sCols8, sCols, 0xFFFFFFF8)
	a.SCmpEqU32(sCols8, rdna4.SImm(0))
	a.SCBranchSCC1("tail_check")

	a.SMovB32(sColBase, rdna4.SImm(0))
	a.Label("vec_loop")
	a.VLshlrevB32(vCol, rdna4.SImm(3), vLid)
	a.VAddNcU32(vCol, sColBase, vCol) // col0 = colBase + lid * 8

	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sCols8, vCol) // col0 < cols8
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("vec_skip")

	// b32 byte offset = (col0 >> 5) << 1
	a.VLshrrevB32(vB32Off, rdna4.SImm(5), vCol)
	a.VLshlrevB32(vB32Off, rdna4.SImm(1), vB32Off)
	a.VLshlrevB32(vDstOff, rdna4.SImm(1), vCol) // FP16 byte offset = col0 * 2

	a.SClause(1)
	a.GlobalLoadB64(vW0, vCol, sQsLo, 0)
	a.GlobalLoadU16(vD, vB32Off, sWLo, 0)
	a.SWaitLoadCnt(0)

	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)

	// Unpack 8 S8 -> F32 * d -> pack 4x half2x16 (RN, exact IR parity)
	for wi := uint32(0); wi < 2; wi++ {
		wReg := vW0 + wi
		for p := uint32(0); p < 2; p++ {
			b0 := p * 16
			b1 := b0 + 8
			a.VBfeI32(vS0, rdna4.VReg(wReg), rdna4.SImm(b0), rdna4.SImm(8))
			a.VBfeI32(vS1, rdna4.VReg(wReg), rdna4.SImm(b1), rdna4.SImm(8))
			a.VCvtF32I32(vF0, rdna4.VReg(vS0))
			a.VCvtF32I32(vF1, rdna4.VReg(vS1))
			a.VMulF32(vF0, rdna4.VReg(vD), vF0)
			a.VMulF32(vF1, rdna4.VReg(vD), vF1)
			a.VCvtF16F32E64(vH0, rdna4.VReg(vF0))
			a.VCvtF16F32E64(vH1, rdna4.VReg(vF1))
			a.VPackB32F16(vOut0+wi*2+p, rdna4.VReg(vH0), rdna4.VReg(vH1))
		}
	}
	a.GlobalStoreB128NT(vDstOff, vOut0, sDstRowLo, 0)

	a.Label("vec_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sColBase, sColBase, 2048)
	a.SCmpLtU32(sColBase, sCols8)
	a.SCBranchSCC1("vec_loop")

	// Tail (if cols not divisible by 8)
	a.Label("tail_check")
	a.SCmpEqU32(sCols8, sCols)
	a.SCBranchSCC1("done")
	a.SLshrB32(sTmp0, sCols, rdna4.SImm(1)) // colsPairs
	a.SLshrB32(sTmp1, sCols8, rdna4.SImm(1))
	a.VAddNcU32(vPair, sTmp1, vLid)
	a.VCmpGtU32(sTmp0, vPair)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("done")
	a.VLshlrevB32(vCol, rdna4.SImm(1), vPair)
	a.VLshrrevB32(vB32Off, rdna4.SImm(5), vCol)
	a.VLshlrevB32(vB32Off, rdna4.SImm(1), vB32Off)
	a.VLshlrevB32(vDstOff, rdna4.SImm(2), vPair)
	a.SClause(2)
	a.GlobalLoadI8(vS0, vCol, sQsLo, 0)
	a.GlobalLoadI8(vS1, vCol, sQsLo, 1)
	a.GlobalLoadU16(vD, vB32Off, sWLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
	a.VCvtF32I32(vF0, rdna4.VReg(vS0))
	a.VCvtF32I32(vF1, rdna4.VReg(vS1))
	a.VMulF32(vF0, rdna4.VReg(vD), vF0)
	a.VMulF32(vF1, rdna4.VReg(vD), vF1)
	a.VCvtF16F32E64(vH0, rdna4.VReg(vF0))
	a.VCvtF16F32E64(vH1, rdna4.VReg(vF1))
	a.VPackB32F16(vOut0, rdna4.VReg(vH0), rdna4.VReg(vH1))
	a.GlobalStoreB32NT(vDstOff, vOut0, sDstRowLo, 0)

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDequantQ8FP16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "DequantQ8FP16",
		Code:        code,
		VGPRCount:   24,
		SGPRCount:   32,
		LDSBytes:    0,
		MaxWGSize:   256,
		KernargSize: 32,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(DequantQ8FP16): %v", err))
	}
	return spec
}

// BuildDequantQ8S8256RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for DequantQ8_0SoAToInt8(per256=true).
// Grid = (Cols/256, Rows, 1), localX = 32. Uses QuantPushConst (32 bytes).
func BuildDequantQ8S8256RawSpec() rdna4.KernelSpec {
	const (
		sBlk         = 2
		sRow         = 3
		sWLo, sWHi   = 4, 5
		sDLo, sDHi   = 6, 7
		sScLo, sScHi = 8, 9
		sRows        = 10
		sCols        = 11
		sNB32        = 12
		sNB256       = 13
		sScaleBytes  = 14
		sRowBytesLo  = 15
		sQsLo, sQsHi = 16, 17
		sTmp0        = 18
		sTmp1        = 19
		sDstRowLo    = 20
		sDstRowHi    = 21
		sPermX4Lo    = 22
		sPermX4Hi    = 23
		sPermX8Lo    = 24
		sPermX8Hi    = 25
		sF127        = 26
		sFNeg127     = 27
		sFInv127     = 28
		sFTiny       = 29
		sSaveExec    = 30
		sZero        = 31
	)
	const (
		vLane   = 0
		vU32Off = 1
		vB32Off = 2
		vW0     = 3
		vW1     = 4
		vD0     = 5
		vD1     = 6
		vM      = 7
		vF      = 8 // 8..15 (8 F32 values)
		vT0     = 16
		vT1     = 17
		vT2     = 18
		vInvSc  = 19
		vPk     = 20
		vScOff  = 21
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLane, rdna4.VReg(0))
	a.SMovB32(sBlk, rdna4.RegTTmp9)
	a.SMovB32(sRow, rdna4.RegTTmp7)

	a.SLoadB256(sWLo, 0, 0x00)
	a.SWaitKMCnt(0)

	a.SCmpLtU32(sRow, sRows)
	a.SCBranchSCC0("done")

	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sF127, 0x42FE0000)
	a.SMovB32Lit(sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32(sZero, rdna4.SImm(0))

	// nb32 = cols >> 5, nb256 = cols >> 8, scaleBytes = nb32 << 1, rowBytes = nb32 * 34
	a.SLshrB32(sNB32, sCols, rdna4.SImm(5))
	a.SLshrB32(sNB256, sCols, rdna4.SImm(8))
	a.SLshlB32(sScaleBytes, sNB32, rdna4.SImm(1))
	a.SMulI32(sRowBytesLo, sNB32, rdna4.SImm(34))

	// rowBase = wAddr + row * rowBytes
	a.SMulI32(sTmp0, sRow, sRowBytesLo)
	a.SMulHiU32(sTmp1, sRow, sRowBytesLo)
	a.SAddCoU32(sWLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWHi, sWHi, sTmp1)
	// qsBase = rowBase + scaleBytes
	a.SAddCoU32(sQsLo, sWLo, sScaleBytes)
	a.SAddCoCiU32(sQsHi, sWHi, rdna4.SImm(0))

	// dstRow = dstAddr + row * cols (S8, 1 B/elem)
	a.SMulI32(sTmp0, sRow, sCols)
	a.SMulHiU32(sTmp1, sRow, sCols)
	a.SAddCoU32(sDstRowLo, sDLo, sTmp0)
	a.SAddCoCiU32(sDstRowHi, sDHi, sTmp1)

	// u32Base byte offset = ((blk << 6) + lane) << 2 = (blk << 8) + (lane << 2)
	a.SLshlB32(sTmp0, sBlk, rdna4.SImm(8))
	a.VLshlrevB32(vU32Off, rdna4.SImm(2), vLane)
	a.VAddNcU32(vU32Off, sTmp0, vU32Off)

	// b32 byte offset = ((blk << 3) + (lane >> 3)) << 1 = (blk << 4) + ((lane >> 3) << 1)
	a.SLshlB32(sTmp1, sBlk, rdna4.SImm(4))
	a.VLshrrevB32(vB32Off, rdna4.SImm(3), vLane)
	a.VLshlrevB32(vB32Off, rdna4.SImm(1), vB32Off)
	a.VAddNcU32(vB32Off, sTmp1, vB32Off)

	// Issue all 4 loads together!
	a.SClause(3)
	a.GlobalLoadB32(vW0, vU32Off, sQsLo, 0)
	a.GlobalLoadB32(vW1, vU32Off, sQsLo, 128)
	a.GlobalLoadU16(vD0, vB32Off, sWLo, 0)
	a.GlobalLoadU16(vD1, vB32Off, sWLo, 8)
	a.SWaitLoadCnt(0)

	a.VCvtF32F16E64(vD0, rdna4.VReg(vD0), false)
	a.VCvtF32F16E64(vD1, rdna4.VReg(vD1), false)

	a.VMovB32(vM, rdna4.SImm(0))
	for wi := uint32(0); wi < 2; wi++ {
		wReg := vW0 + wi
		dReg := vD0 + wi
		for bi := uint32(0); bi < 4; bi++ {
			fReg := vF + wi*4 + bi
			a.VBfeI32(vT0, rdna4.VReg(wReg), rdna4.SImm(bi*8), rdna4.SImm(8))
			a.VCvtF32I32(fReg, rdna4.VReg(vT0))
			a.VMulF32(fReg, rdna4.VReg(dReg), fReg)
			a.VMaxNumF32Mod(vM, rdna4.VReg(vM), rdna4.VReg(fReg), rdna4.AbsSrc1)
		}
	}

	// Zero-LDS Wave32 maxAbs reduction
	emitWave32MaxF32(a, vM, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)

	// invSc = (maxAbs > 1e-30) ? (127.0 / maxAbs) : 0
	emitExactFDiv32(a, vInvSc, sF127, vM, vT0, vT1, vT2)
	a.VCmpLtF32(sFTiny, vM)
	a.VCndMaskB32(vInvSc, sZero, vInvSc)

	// Lane 0 stores per-256 scale
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.SMulI32(sTmp0, sRow, sNB256)
	a.SAddCoU32(sTmp0, sTmp0, sBlk)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.VMovB32(vScOff, sTmp0)
	a.VMulF32(vT0, sFInv127, vM)
	a.GlobalStoreB32(vScOff, vT0, sScLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Quantize & pack 2x 4-S8 u32s -> 2x GlobalStoreB32NT
	for wi := uint32(0); wi < 2; wi++ {
		a.VMovB32(vPk, rdna4.SImm(0))
		for bi := uint32(0); bi < 4; bi++ {
			fReg := vF + wi*4 + bi
			a.VMulF32(vT0, rdna4.VReg(fReg), vInvSc)
			a.VRndneF32(vT0, rdna4.VReg(vT0))
			a.VMed3NumF32(vT0, rdna4.VReg(vT0), sFNeg127, sF127)
			a.VCvtI32F32(vT0, rdna4.VReg(vT0))
			a.VAndB32Lit(vT0, 0xFF, vT0)
			if bi == 0 {
				a.VMovB32(vPk, rdna4.VReg(vT0))
			} else {
				a.VLshlAddU32(vPk, rdna4.VReg(vT0), rdna4.SImm(bi*8), rdna4.VReg(vPk))
			}
		}
		a.GlobalStoreB32NT(vU32Off, vPk, sDstRowLo, int32(wi*128))
	}

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDequantQ8S8256RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "DequantQ8S8256",
		Code:        code,
		VGPRCount:   24,
		SGPRCount:   32,
		LDSBytes:    0,
		MaxWGSize:   32,
		EnableWGIdY: true,
		KernargSize: 32,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(DequantQ8S8256): %v", err))
	}
	return spec
}

// BuildDequantQ6S8256RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for DequantQ6_KToInt8(per256=true).
// Grid = (Cols/256, Rows, 1), localX = 32. Uses QuantPushConst (32 bytes).
//
// Key optimizations vs IR:
//   - Single SClause batch issuing all 6 ql/qh byte loads + 1x scales load (lanes 0..15)
//     + 1x FP16 d load (lane 0) -> single SWaitLoadCnt(0).
//   - Pre-multiplies d * scales[0..15] on lanes 0..15 and broadcasts via VReadLaneB32
//     to SGPRs (zero LDS, zero redundant global loads).
//   - Zero-LDS Wave32 maxAbs reduction + 1-cycle DPPQuadPerm 4-lane S8 byte packing
//     + 8x GlobalStoreB32NT streaming stores.
func BuildDequantQ6S8256RawSpec() rdna4.KernelSpec {
	const (
		sBlk         = 2
		sRow         = 3
		sWLo, sWHi   = 4, 5
		sDLo, sDHi   = 6, 7
		sScLo, sScHi = 8, 9
		sRows        = 10
		sCols        = 11
		sNB256          = 12
		sBlkQLLo        = 14 // even-aligned for GlobalLoadU8
		sBlkQLHi        = 15
		sDstLo          = 16
		sDstHi          = 17
		sD              = 18
		sTmp0           = 19
		sTmp1           = 20
		sPermX4Lo       = 22
		sPermX4Hi       = 23
		sPermX8Lo       = 24
		sPermX8Hi       = 25
		sF127           = 26
		sFNeg127        = 27
		sFInv127        = 28
		sFTiny          = 29
		sF32            = 30 // 32.0f
		sLo16Mask       = 31
		sSaveExec       = 32
		sPackMask       = 33 // 0x11111111 (lane & 3 == 0)
		sZero           = 34
		sDScBase        = 36 // 36..51 (16 pre-multiplied F32 d*scale[0..15])
		sBlkQHLo        = 52
		sBlkQHHi        = 53
		sBlkScLo        = 54
		sBlkScHi        = 55
		sBlkDLo         = 56
		sBlkDHi         = 57
		sTmp2           = 58
		sTotLo          = 59
		sTotHi          = 60
		sIdxLo          = 61
		sIdxHi          = 62
	)
	const (
		vLane   = 0
		vZero   = 1
		vQl0    = 2
		vQl1    = 3
		vQl2    = 4
		vQl3    = 5
		vQh0    = 6
		vQh1    = 7
		vScRaw  = 8
		vD      = 9
		vM      = 10
		vInvSc  = 11
		vF      = 12 // 12..19 (8 F32 values)
		vT0     = 20
		vT1     = 21
		vT2     = 22
		vDstOff = 23
		vPk     = 24
		vQ1     = 25
		vQ2     = 26
		vQ3     = 27
		vDSc    = 28
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLane, rdna4.VReg(0))
	a.VMovB32(vZero, rdna4.SImm(0))
	a.SMovB32(sBlk, rdna4.RegTTmp9)
	a.SMovB32(sRow, rdna4.RegTTmp7)

	a.SLoadB256(sWLo, 0, 0x00)
	a.SWaitKMCnt(0)

	a.SCmpLtU32(sRow, sRows)
	a.SCBranchSCC0("done")

	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sF127, 0x42FE0000)
	a.SMovB32Lit(sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(sF32, 0x42000000) // 32.0f
	a.SMovB32Lit(sLo16Mask, 0x0000FFFF)
	a.SMovB32Lit(sPackMask, 0x11111111)
	a.SMovB32(sZero, rdna4.SImm(0))

	// nb256 = cols >> 8
	// Row-SoA Q6_K (210 B/blk, 0 extra bytes):
	//   rowBase = wAddr + row * nb256 * 210 (64-bit)
	//   QL: rowBase + blk*128, QH: rowBase + nb256*128 + blk*64,
	//   Sc: rowBase + nb256*192 + blk*16 (pre-swizzled by (half,is)), D: rowBase + nb256*208 + blk*2
	a.SLshrB32(sNB256, sCols, rdna4.SImm(8))
	a.SMulI32(sIdxLo, sRow, sNB256)
	a.SMulHiU32(sIdxHi, sRow, sNB256)
	a.SMovB32Lit(sTmp2, 210)
	a.SMulI32(sTmp0, sIdxLo, sTmp2)
	a.SMulHiU32(sTmp1, sIdxLo, sTmp2)
	a.SMulI32(sIdxHi, sIdxHi, sTmp2)
	a.SAddCoU32(sTmp1, sTmp1, sIdxHi)
	a.SAddCoU32(sTotLo, sWLo, sTmp0) // rowBase lo
	a.SAddCoCiU32(sTotHi, sWHi, sTmp1)

	a.SLshlB32(sTmp0, sBlk, rdna4.SImm(7)) // blk * 128
	a.SAddCoU32(sBlkQLLo, sTotLo, sTmp0)
	a.SAddCoCiU32(sBlkQLHi, sTotHi, rdna4.SImm(0))

	a.SLshlB32(sTmp1, sNB256, rdna4.SImm(7)) // nb256 * 128
	a.SAddCoU32(sBlkQHLo, sTotLo, sTmp1)
	a.SAddCoCiU32(sBlkQHHi, sTotHi, rdna4.SImm(0))
	a.SLshlB32(sTmp0, sBlk, rdna4.SImm(6)) // blk * 64
	a.SAddCoU32(sBlkQHLo, sBlkQHLo, sTmp0)
	a.SAddCoCiU32(sBlkQHHi, sBlkQHHi, rdna4.SImm(0))

	a.SMulI32Lit(sTmp1, sNB256, 192)
	a.SAddCoU32(sBlkScLo, sTotLo, sTmp1)
	a.SAddCoCiU32(sBlkScHi, sTotHi, rdna4.SImm(0))
	a.SLshlB32(sTmp0, sBlk, rdna4.SImm(4)) // blk * 16
	a.SAddCoU32(sBlkScLo, sBlkScLo, sTmp0)
	a.SAddCoCiU32(sBlkScHi, sBlkScHi, rdna4.SImm(0))

	a.SMulI32Lit(sTmp1, sNB256, 208)
	a.SAddCoU32(sBlkDLo, sTotLo, sTmp1)
	a.SAddCoCiU32(sBlkDHi, sTotHi, rdna4.SImm(0))
	a.SLshlB32(sTmp0, sBlk, rdna4.SImm(1)) // blk * 2
	a.SAddCoU32(sBlkDLo, sBlkDLo, sTmp0)
	a.SAddCoCiU32(sBlkDHi, sBlkDHi, rdna4.SImm(0))

	// dstBase = dstAddr + row * cols + blk * 256 (64-bit)
	a.SMulI32(sTmp0, sRow, sCols)
	a.SMulHiU32(sTmp1, sRow, sCols)
	a.SAddCoU32(sDstLo, sDLo, sTmp0)
	a.SAddCoCiU32(sDstHi, sDHi, sTmp1)
	a.SLshlB32(sTmp0, sBlk, rdna4.SImm(8))
	a.SAddCoU32(sDstLo, sDstLo, sTmp0)
	a.SAddCoCiU32(sDstHi, sDstHi, rdna4.SImm(0))

	// Row-SoA Q6_K per-lane offsets (g4 = lane>>2, rem = lane&3):
	//   vQlOff (vDstOff) = (g4<<4) | rem = ((lane & 28) << 2) | (lane & 3)
	//   vQhOff (vT2)     = (g4<<3) | rem = ((lane & 28) << 1) | (lane & 3)
	a.VAndB32(vT0, rdna4.SImm(28), vLane)
	a.VAndB32(vT1, rdna4.SImm(3), vLane)
	a.VLshlrevB32(vDstOff, rdna4.SImm(2), vT0)
	a.VOrB32(vDstOff, rdna4.VReg(vDstOff), vT1)
	a.VLshlrevB32(vT2, rdna4.SImm(1), vT0)
	a.VOrB32(vT2, rdna4.VReg(vT2), vT1)

	// Issue ALL Row-SoA block loads in flight together!
	a.SClause(5)
	a.GlobalLoadU8(vQl0, vDstOff, sBlkQLLo, 0)
	a.GlobalLoadU8(vQl1, vDstOff, sBlkQLLo, 4)
	a.GlobalLoadU8(vQl2, vDstOff, sBlkQLLo, 8)
	a.GlobalLoadU8(vQl3, vDstOff, sBlkQLLo, 12)
	a.GlobalLoadU8(vQh0, vT2, sBlkQHLo, 0)
	a.GlobalLoadU8(vQh1, vT2, sBlkQHLo, 4)

	// Load pre-swizzled scales[0..15] on lanes 0..15
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(sSaveExec, sLo16Mask)
	a.GlobalLoadI8(vScRaw, vLane, sBlkScLo, 0)
	// Load FP16 d on lane 0
	a.SAndSaveExecB32(sTmp0, rdna4.SImm(1))
	a.GlobalLoadU16(vD, vZero, sBlkDLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SWaitLoadCnt(0)

	// Broadcast FP16 d -> F32 in sD, then pre-multiply d * scales[0..15] into sDScBase[0..15]
	a.VReadFirstLaneB32(sD, vD)
	a.VCvtF32F16E64(vD, sD, false)
	a.VReadFirstLaneB32(sD, vD)

	a.VCvtF32I32(vScRaw, rdna4.VReg(vScRaw))
	a.VMulF32(vScRaw, sD, vScRaw)
	for i := uint32(0); i < 16; i++ {
		a.VReadLaneB32(sDScBase+i, vScRaw, rdna4.SImm(i))
	}

	// Decode 8 elements/lane and accumulate maxAbs
	a.VMovB32(vM, rdna4.SImm(0))
	for half := uint32(0); half < 2; half++ {
		qlBase := vQl0 + half*2
		qhReg := vQh0 + half
		for q := uint32(0); q < 4; q++ {
			idx := half*4 + q
			qlReg := qlBase + (q & 1)
			fReg := vF + idx
			if q < 2 {
				a.VAndB32(vT0, rdna4.SImm(0x0F), qlReg)
			} else {
				a.VLshrrevB32(vT0, rdna4.SImm(4), qlReg)
			}
			a.VBfeU32(vT1, rdna4.VReg(qhReg), rdna4.SImm(q*2), rdna4.SImm(2))
			a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(4), rdna4.VReg(vT0))
			a.VCvtF32U32(fReg, rdna4.VReg(vT0))
			a.VSubRevF32(fReg, sF32, fReg) // qVal - 32.0
			scEven := sDScBase + half*8 + q
			scOdd := scEven + 4
			// sLo16Mask has bits 0..15 set -> lane < 16 picks scEven, lane >= 16 picks scOdd.
			// Move scOdd to VGPR first to respect RDNA4's 2-SGPR-per-VALU constant-bus limit!
			a.VMovB32(vDSc, scOdd)
			a.VCndMaskB32E64(vDSc, rdna4.VReg(vDSc), scEven, sLo16Mask)
			a.VMulF32(fReg, rdna4.VReg(vDSc), fReg)
			a.VMaxNumF32Mod(vM, rdna4.VReg(vM), rdna4.VReg(fReg), rdna4.AbsSrc1)
		}
	}

	emitWave32MaxF32(a, vM, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)

	emitExactFDiv32(a, vInvSc, sF127, vM, vT0, vT1, vT2)
	a.VCmpLtF32(sFTiny, vM)
	a.VCndMaskB32(vInvSc, sZero, vInvSc)

	// Lane 0 stores per-256 scale
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.SMulI32(sTmp0, sRow, sNB256)
	a.SAddCoU32(sTmp0, sTmp0, sBlk)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.VMovB32(vT1, sTmp0)
	a.VMulF32(vT0, sFInv127, vM)
	a.GlobalStoreB32(vT1, vT0, sScLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Pack col byte offset for leaders (lane & 3 == 0): (lane >> 2) << 2 == lane
	a.VMovB32(vDstOff, rdna4.VReg(vLane))
	for idx := uint32(0); idx < 8; idx++ {
		fReg := vF + idx
		a.VMulF32(vT0, rdna4.VReg(fReg), vInvSc)
		a.VRndneF32(vT0, rdna4.VReg(vT0))
		a.VMed3NumF32(vT0, rdna4.VReg(vT0), sFNeg127, sF127)
		a.VCvtI32F32(vT0, rdna4.VReg(vT0))
		a.VAndB32Lit(vT0, 0xFF, vT0)
		// Gather 4 bytes across quad lanes (XOR 1, 2, 3)
		a.VMovB32DPP(vQ1, vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMovB32DPP(vQ2, vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VMovB32DPP(vQ3, vT0, rdna4.DPPQuadPerm(3, 2, 1, 0))
		a.VLshlAddU32(vPk, rdna4.VReg(vQ1), rdna4.SImm(8), rdna4.VReg(vT0))
		a.VLshlAddU32(vPk, rdna4.VReg(vQ2), rdna4.SImm(16), rdna4.VReg(vPk))
		a.VLshlAddU32(vPk, rdna4.VReg(vQ3), rdna4.SImm(24), rdna4.VReg(vPk))
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.SAndSaveExecB32(sSaveExec, sPackMask)
		a.GlobalStoreB32NT(vDstOff, vPk, sDstLo, int32(idx*32))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDequantQ6S8256RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "DequantQ6S8256",
		Code:        code,
		VGPRCount:   32,
		SGPRCount:   64,
		LDSBytes:    0,
		MaxWGSize:   32,
		EnableWGIdY: true,
		KernargSize: 32,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(DequantQ6S8256): %v", err))
	}
	return spec
}
