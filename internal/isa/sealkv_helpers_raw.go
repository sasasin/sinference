package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildSealKVBlockMeanRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for SealKVBlockMean (INT4 Block-Mean Subtraction + per-128-half std normalization).
// Grid = (numBlocks, 2 kvh, 2 sides [0=K, 1=V]), localX = 256.
// Uses SealKVBlockMeanPushConst (56 bytes).
//
// Key optimizations vs IR:
//   - Scalarized per-token Stage/Win pointer selection -> 16 pipelined GlobalLoadU16 in flight
//   - Zero-LDS DPP + VPermLane16 Wave32 max/sum reductions and INT4 nibble packing
//   - Single-barrier fusion of all 16 tokens' (sum, sumSq) statistics (32 barriers -> 1)
func BuildSealKVBlockMeanRawSpec() rdna4.KernelSpec {
	const (
		// Hardware IDs
		sBlkLocal = 2
		sKvh      = 3

		// Kernarg SealKVBlockMeanPushConst (56 B = 14 SGPRs, s4..s17)
		sWinLo, sWinHi     = 4, 5
		sStageLo, sStageHi = 6, 7
		sMeanLo, sMeanHi   = 8, 9
		sRNLo, sRNHi       = 10, 11
		sRSLo, sRSHi       = 12, 13
		sStartBlk          = 14
		sStageBase         = 15
		sStageT            = 16
		// s17 = Pad

		sSide              = 18
		sBlk               = 19
		sTok0              = 20
		sStageEnd          = 21
		sHasStage          = 22
		sSubID             = 23 // uniform per Wave32 (0..7)
		sSrcLo, sSrcHi     = 24, 25
		sMeanBLo, sMeanBHi = 26, 27
		sRNBLo, sRNBHi     = 28, 29
		sTmp0              = 32
		sTmp1              = 33
		sTmp2              = 34
		sPermX4Lo          = 36
		sPermX4Hi          = 37
		sPermX8Lo          = 38
		sPermX8Hi          = 39
		sRecBase           = 40
		sMuScale           = 41
		sFInv16            = 42
		sFInv7             = 43
		sFInv128           = 44
		sF8                = 45
		sF15               = 46
		sFMinSc            = 47
		sFMinSD            = 48
		sSaveExec          = 49
		sSD0               = 50
		sSD1               = 51
		sMySD              = 52
		sRowIdx            = 54
	)
	const (
		vD        = 0
		vSubID    = 1
		vLane     = 2
		vByteOffD = 3
		vF32OffD  = 4
		vSmWOff   = 5 // subID << 2
		vNibOff   = 6 // (side*32 + (d>>3)) << 2
		vZero     = 7 // 0 (constant for zero-offset DS broadcasts)
		vTokBase  = 8 // 8..23 (16 tokens)
		vT0       = 24
		vT1       = 25
		vT2       = 26
		vT3       = 27
		vT4       = 28
		vT5       = 29
		vT6       = 30
		vT7       = 31
		vT8       = 32
		vT9       = 33
		vT10      = 34
		vT11      = 35
		vT12      = 36
		vT13      = 37
		vT14      = 38
		vT15      = 39
		vMean     = 40
		vDeqMu    = 41
		vNib      = 42
		vP2       = 43
		vP4       = 44
		vP8       = 45
	)
	const (
		ldsPeak = 0   // 8 * 4 = 32 B
		ldsSum  = 32  // 16 * 8 * 4 = 512 B
		ldsSq   = 544 // 16 * 8 * 4 = 512 B
	)

	a := rdna4.NewAsm()
	a.VMovB32(vD, rdna4.VReg(0))
	a.VMovB32(vZero, rdna4.SImm(0))
	a.SMovB32(sBlkLocal, rdna4.RegTTmp9)
	a.SAndB32Lit(sKvh, rdna4.RegTTmp7, 0xFFFF)
	a.SLshrB32(sSide, rdna4.RegTTmp7, rdna4.SImm(16))

	// Load exact 56 bytes of kernarg (32 + 16 + 8)
	a.SLoadB256(sWinLo, 0, 0x00)
	a.SLoadB128(sRSLo, 0, 0x20)
	a.SLoadB64(sStageT, 0, 0x30)

	// Per-thread constants
	a.VLshrrevB32(vSubID, rdna4.SImm(5), vD)
	a.VAndB32(vLane, rdna4.SImm(31), vD)
	a.VLshlrevB32(vByteOffD, rdna4.SImm(1), vD)
	a.VLshlrevB32(vF32OffD, rdna4.SImm(2), vD)
	a.VLshlrevB32(vSmWOff, rdna4.SImm(2), vSubID)
	a.VReadFirstLaneB32(sSubID, vSubID)

	// Scalar constants
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sFInv16, math.Float32bits(1.0/16.0))
	a.SMovB32Lit(sFInv7, math.Float32bits(1.0/7.0))
	a.SMovB32Lit(sFInv128, math.Float32bits(1.0/128.0))
	a.SMovB32Lit(sF8, math.Float32bits(8.0))
	a.SMovB32Lit(sF15, math.Float32bits(15.0))
	a.SMovB32Lit(sFMinSc, math.Float32bits(1e-30))
	a.SMovB32Lit(sFMinSD, math.Float32bits(1e-12))

	a.SWaitKMCnt(0)

	// blk = startBlk + blkLocal; tok0 = blk << 4
	a.SAddCoU32(sBlk, sStartBlk, sBlkLocal)
	a.SLshlB32(sTok0, sBlk, rdna4.SImm(4))
	a.SOrB32(sHasStage, sStageLo, sStageHi)
	a.SAddCoU32(sStageEnd, sStageBase, sStageT)

	// 1. Issue all 16 FP16 loads back-to-back with scalarized Stage/Win source selection
	for i := uint32(0); i < 16; i++ {
		lblWin := fmt.Sprintf("bm_ld_win_%d", i)
		lblGo := fmt.Sprintf("bm_ld_go_%d", i)
		a.SAddCoU32(sTmp0, sTok0, rdna4.SImm(i)) // tPos
		a.SCmpEqU32(sHasStage, rdna4.SImm(0))
		a.SCBranchSCC1(lblWin)
		a.SCmpGeU32(sTmp0, sStageBase)
		a.SCBranchSCC0(lblWin)
		a.SCmpLtU32(sTmp0, sStageEnd)
		a.SCBranchSCC0(lblWin)

		// StageKV source: (((tPos - stageBase) << 1 | kvh) << 1 | side) << 9
		a.SSubCoU32(sTmp1, sTmp0, sStageBase)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(1))
		a.SOrB32(sTmp1, sTmp1, sKvh)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(1))
		a.SOrB32(sTmp1, sTmp1, sSide)
		a.SLshrB32(sTmp2, sTmp1, rdna4.SImm(23))
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(9))
		a.SAddCoU32(sSrcLo, sStageLo, sTmp1)
		a.SAddCoCiU32(sSrcHi, sStageHi, sTmp2)
		a.SBranch(lblGo)

		a.Label(lblWin)
		// WinKV source: (((tPos & 511) << 1 | kvh) << 1 | side) << 9
		a.SAndB32Lit(sTmp1, sTmp0, 511)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(1))
		a.SOrB32(sTmp1, sTmp1, sKvh)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(1))
		a.SOrB32(sTmp1, sTmp1, sSide)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(9))
		a.SAddCoU32(sSrcLo, sWinLo, sTmp1)
		a.SAddCoCiU32(sSrcHi, sWinHi, rdna4.SImm(0))

		a.Label(lblGo)
		a.GlobalLoadU16(vTokBase+i, vByteOffD, sSrcLo, 0)
	}
	a.SWaitLoadCnt(0)

	// Convert all 16 FP16 tokens -> F32
	for i := uint32(0); i < 16; i++ {
		a.VCvtF32F16E64(vTokBase+i, rdna4.VReg(vTokBase+i), false)
	}

	// 2. Exact pairwise tree sum for block mean (matches IR)
	for i := uint32(0); i < 8; i++ {
		a.VAddF32(vT0+i, rdna4.VReg(vTokBase+2*i), vTokBase+2*i+1)
	}
	for i := uint32(0); i < 4; i++ {
		a.VAddF32(vT0+i, rdna4.VReg(vT0+2*i), vT0+2*i+1)
	}
	a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
	a.VAddF32(vT2, rdna4.VReg(vT2), vT3)
	a.VAddF32(vT0, rdna4.VReg(vT0), vT2)
	a.VMulF32(vMean, sFInv16, vT0)

	// 3. Max-abs across all 256 dims -> INT4 block mean scale
	a.VMovB32(vT0, rdna4.VReg(vMean))
	a.VMaxNumF32Mod(vT0, rdna4.VReg(vT0), rdna4.VReg(vT0), rdna4.AbsSrc0|rdna4.AbsSrc1)
	emitWave32MaxF32(a, vT0, vT1, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.DSStoreB32(vSmWOff, vT0, ldsPeak)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Load all 8 wave maxes into vT0..vT7 (zero-offset broadcast)
	a.SClause(7)
	for w := uint32(0); w < 8; w++ {
		a.DSLoadB32(vT0+w, vZero, uint16(ldsPeak+w*4))
	}
	a.SWaitDSCnt(0)
	for w := uint32(1); w < 8; w++ {
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT0+w)
	}
	a.VMulF32(vT1, sFInv7, vT0)        // muScale
	a.VReadFirstLaneB32(sMuScale, vT1) // uniform across WG
	a.VMaxNumF32(vT2, sFMinSc, vT1)    // safeMuSc
	emitExactFDiv32(a, vT3, rdna4.VReg(vMean), vT2, vT4, vT5, vT6)
	a.VRndneF32(vT3, rdna4.VReg(vT3))
	a.VAddF32(vT3, sF8, vT3)
	a.VMed3NumF32(vT3, rdna4.VReg(vT3), rdna4.SImm(0), sF15)
	a.VCvtU32F32(vNib, rdna4.VReg(vT3))
	a.VAndB32(vNib, rdna4.SImm(0xF), vNib)
	a.VCvtF32U32(vT4, rdna4.VReg(vNib))
	a.VSubRevF32(vT4, sF8, vT4) // float(nib) - 8.0
	a.VMulF32(vDeqMu, sMuScale, vT4)

	// Pack 8 consecutive lanes' INT4 nibbles via zero-LDS DPP + VPermLane16(X4)
	a.VMovB32DPP(vT0, vNib, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VLshlrevB32(vT0, rdna4.SImm(4), vT0)
	a.VOrB32(vP2, rdna4.VReg(vNib), vT0)
	a.VMovB32DPP(vT0, vP2, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VLshlrevB32(vT0, rdna4.SImm(8), vT0)
	a.VOrB32(vP4, rdna4.VReg(vP2), vT0)
	a.VPermLane16B32(vT0, vP4, sPermX4Lo, sPermX4Hi)
	a.VLshlrevB32(vT0, rdna4.SImm(16), vT0)
	a.VOrB32(vP8, rdna4.VReg(vP4), vT0)

	// meanBLo:Hi = meanAddr + ((blk << 1) | kvh) * (SealKVMeanU32PerH * 4)
	a.SLshlB32(sRecBase, sBlk, rdna4.SImm(1))
	a.SOrB32(sRecBase, sRecBase, sKvh)
	a.SMovB32Lit(sTmp2, SealKVMeanU32PerH*4)
	a.SMulI32(sTmp0, sRecBase, sTmp2)
	a.SMulHiU32(sTmp1, sRecBase, sTmp2)
	a.SAddCoU32(sMeanBLo, sMeanLo, sTmp0)
	a.SAddCoCiU32(sMeanBHi, sMeanHi, sTmp1)

	// Store packed INT4 nibbles from lanes (lane & 7) == 0 -> meanBuf[recBase + side*32 + (d>>3)]
	a.SLshlB32(sTmp0, sSide, rdna4.SImm(5))
	a.VLshrrevB32(vNibOff, rdna4.SImm(3), vD)
	a.VAddNcU32(vNibOff, sTmp0, vNibOff)
	a.VLshlrevB32(vNibOff, rdna4.SImm(2), vNibOff)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VAndB32(vT0, rdna4.SImm(7), vLane)
	a.VCmpEqU32(rdna4.SImm(0), vT0)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.GlobalStoreB32(vNibOff, vP8, sMeanBLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Store muScale at recBase + 64 + side (from d == 0)
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("bm_skip_musc")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vD)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(sTmp0, sSide, rdna4.SImm(2))
	a.SAddCoU32Lit(sTmp0, sTmp0, 64*4)
	a.VMovB32(vT0, sTmp0)
	a.VMovB32(vT1, sMuScale)
	a.GlobalStoreB32(vT0, vT1, sMeanBLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("bm_skip_musc")

	// 4. Phase A: Subtract deqMu and compute Wave32 (sum, sumSq) for all 16 tokens with ONE barrier
	for i := uint32(0); i < 16; i++ {
		a.VSubF32(vTokBase+i, rdna4.VReg(vTokBase+i), vDeqMu)
		a.VMovB32(vT0, rdna4.VReg(vTokBase+i))
		a.VMulF32(vT1, rdna4.VReg(vTokBase+i), vTokBase+i)
		emitWave32SumF32(a, vT0, vT2, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
		emitWave32SumF32(a, vT1, vT2, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.DSStoreB32(vSmWOff, vT0, uint16(ldsSum+i*32))
		a.DSStoreB32(vSmWOff, vT1, uint16(ldsSq+i*32))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Phase B: Compute exact sd0/sd1 per token and write ResNorm & ResScale
	// Determine whether this wave handles high half (d >= 128 <=> subID >= 4)
	for i := uint32(0); i < 16; i++ {
		a.SClause(15)
		for w := uint32(0); w < 8; w++ {
			a.DSLoadB32(vT0+w, vZero, uint16(ldsSum+i*32+w*4))
		}
		for w := uint32(0); w < 8; w++ {
			a.DSLoadB32(vT8+w, vZero, uint16(ldsSq+i*32+w*4))
		}
		a.SWaitDSCnt(0)

		// Half 0 (waves 0..3)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		a.VAddF32(vT2, rdna4.VReg(vT2), vT3)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT2)
		a.VAddF32(vT8, rdna4.VReg(vT8), vT9)
		a.VAddF32(vT10, rdna4.VReg(vT10), vT11)
		a.VAddF32(vT8, rdna4.VReg(vT8), vT10)
		a.VMulF32(vT0, sFInv128, vT0) // m0
		a.VMulF32(vT8, sFInv128, vT8) // sq0 * inv128
		a.VMulF32(vT0, rdna4.VReg(vT0), vT0)
		a.VSubF32(vT0, rdna4.VReg(vT8), vT0)
		a.VMaxNumF32(vT0, rdna4.SImm(0), vT0)
		a.VSqrtF32(vT0, rdna4.VReg(vT0))
		a.VMaxNumF32(vT0, sFMinSD, vT0) // sd0
		a.VReadFirstLaneB32(sSD0, vT0)

		// Half 1 (waves 4..7)
		a.VAddF32(vT4, rdna4.VReg(vT4), vT5)
		a.VAddF32(vT6, rdna4.VReg(vT6), vT7)
		a.VAddF32(vT4, rdna4.VReg(vT4), vT6)
		a.VAddF32(vT12, rdna4.VReg(vT12), vT13)
		a.VAddF32(vT14, rdna4.VReg(vT14), vT15)
		a.VAddF32(vT12, rdna4.VReg(vT12), vT14)
		a.VMulF32(vT4, sFInv128, vT4)   // m1
		a.VMulF32(vT12, sFInv128, vT12) // sq1 * inv128
		a.VMulF32(vT4, rdna4.VReg(vT4), vT4)
		a.VSubF32(vT4, rdna4.VReg(vT12), vT4)
		a.VMaxNumF32(vT4, rdna4.SImm(0), vT4)
		a.VSqrtF32(vT4, rdna4.VReg(vT4))
		a.VMaxNumF32(vT4, sFMinSD, vT4) // sd1
		a.VReadFirstLaneB32(sSD1, vT4)

		// Scalar wave selection: d >= 128 <=> subID >= 4
		a.SCmpGeU32(sSubID, rdna4.SImm(4))
		a.SCSelectB32(sMySD, sSD1, sSD0)
		a.VMovB32(vT1, sMySD)
		emitExactFDiv32(a, vT2, rdna4.SFltPos2, vT1, vT3, vT4, vT5)
		a.VMulF32(vT2, rdna4.VReg(vTokBase+i), vT2)

		// rowIdx = ((((blkLocal << 4) + i) << 1 | kvh) << 1) | side
		a.SLshlB32(sRowIdx, sBlkLocal, rdna4.SImm(4))
		a.SAddCoU32(sRowIdx, sRowIdx, rdna4.SImm(i))
		a.SLshlB32(sRowIdx, sRowIdx, rdna4.SImm(1))
		a.SOrB32(sRowIdx, sRowIdx, sKvh)
		a.SLshlB32(sRowIdx, sRowIdx, rdna4.SImm(1))
		a.SOrB32(sRowIdx, sRowIdx, sSide)

		// ResNorm row = resNormAddr + (uint64(rowIdx) << 10)
		a.SLshrB32(sTmp1, sRowIdx, rdna4.SImm(22))
		a.SLshlB32(sTmp0, sRowIdx, rdna4.SImm(10))
		a.SAddCoU32(sRNBLo, sRNLo, sTmp0)
		a.SAddCoCiU32(sRNBHi, sRNHi, sTmp1)
		a.GlobalStoreB32(vF32OffD, vT2, sRNBLo, 0)

		// Store PackHalf2x16(sd0*0.5, sd1*0.5) (RN) at resScAddr[rowIdx] from d == 0
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0(fmt.Sprintf("bm_skip_sc_%d", i))
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), vD)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.VMovB32(vT0, sSD0)
		a.VMovB32(vT1, sSD1)
		a.VMulF32(vT0, rdna4.SFltPos05, vT0)
		a.VMulF32(vT1, rdna4.SFltPos05, vT1)
		a.VCvtF16F32E64(vT0, rdna4.VReg(vT0))
		a.VCvtF16F32E64(vT1, rdna4.VReg(vT1))
		a.VPackB32F16(vT0, rdna4.VReg(vT0), rdna4.VReg(vT1))
		a.SLshlB32(sTmp0, sRowIdx, rdna4.SImm(2))
		a.VMovB32(vT1, sTmp0)
		a.GlobalStoreB32(vT1, vT0, sRSLo, 0)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.Label(fmt.Sprintf("bm_skip_sc_%d", i))
	}

	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildSealKVBlockMeanRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "sealkv_block_mean",
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   64,
		LDSBytes:    1056,
		MaxWGSize:   256,
		KernargSize: 56,
		EnableWGIdY: true,
		EnableWGIdZ: true,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(sealkv_block_mean): %v", err))
	}
	return spec
}

// BuildSealStageToINT8RotRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for SealStageToINT8Rot(kBits, vBits).
// Grid = (numPages, 1, 1), localX = 256 (8 Wave32s).
// Uses SealStageToFP16RotPushConst (128 bytes).
//
// Key optimizations vs IR:
//   - L2-coherent GlobalLoad* for countPtr, logPages, dstDesc, p2s, and sysDir (never SLoad!)
//   - Skip codebook LDS load + barrier completely on unsealed (Sink/Win/StageKV) pages
//   - Batched SClause GlobalLoadB128 for unsealed K/V and batched codebook DSLoadB32 for sealed K/V
//   - Zero-LDS DPP + VPermLane16 Wave32 max-abs reduction and exact IEEE-754 FDiv32
func BuildSealStageToINT8RotRawSpec(kBits, vBits int) rdna4.KernelSpec {
	const (
		sWg    = 2
		sSubID = 3 // uniform per Wave32 (0..7)

		// Kernarg SealStageToFP16RotPushConst (128 B = 32 SGPRs, s4..s35)
		sKCacheLo, sKCacheHi = 4, 5   // 0x00
		sVCacheLo, sVCacheHi = 6, 7   // 0x08
		sKScLo, sKScHi       = 8, 9   // 0x10
		sVScLo, sVScHi       = 10, 11 // 0x18
		sP2SLo, sP2SHi       = 12, 13 // 0x20
		sSysDirLo, sSysDirHi = 14, 15 // 0x28
		sSinkLo, sSinkHi     = 16, 17 // 0x30
		sWinLo, sWinHi       = 18, 19 // 0x38
		sMeanLo, sMeanHi     = 20, 21 // 0x40
		sCBLo, sCBHi         = 22, 23 // 0x48
		sDstDescLo, sDstDescHi = 24, 25 // 0x50
		sLogPLo, sLogPHi     = 26, 27 // 0x58
		sP2StgLo, sP2StgHi   = 28, 29 // 0x60
		sCntLo, sCntHi       = 30, 31 // 0x68
		sStartOrDst          = 32     // 0x70
		sPageCountPC         = 33     // 0x74
		sSealedEnd           = 34     // 0x78
		sFlags               = 35     // 0x7C

		// Active dst descriptors (even pairs!)
		sDstKLo, sDstKHi     = 40, 41
		sDstVLo, sDstVHi     = 42, 43
		sDstKScLo, sDstKScHi = 44, 45
		sDstVScLo, sDstVScHi = 46, 47
		sStgKVLo, sStgKVHi   = 48, 49
		sStageBase           = 50
		sStage1CapP          = 51

		// Stg2 temp descriptors
		sStg2KLo, sStg2KHi     = 52, 53
		sStg2VLo, sStg2VHi     = 54, 55
		sStg2KScLo, sStg2KScHi = 56, 57
		sStg2VScLo, sStg2VScHi = 58, 59

		// Effective sealed buffers (even pairs!)
		sEffKLo, sEffKHi     = 60, 61
		sEffVLo, sEffVHi     = 62, 63
		sEffKScLo, sEffKScHi = 64, 65
		sEffVScLo, sEffVScHi = 66, 67

		// Row pointers (even pairs!)
		sDstKRowLo, sDstKRowHi = 68, 69
		sDstVRowLo, sDstVRowHi = 70, 71
		sSrcRowLo, sSrcRowHi   = 72, 73
		sMeanRowLo, sMeanRowHi = 74, 75
		sCodeRowLo, sCodeRowHi = 76, 77
		sPtrLo, sPtrHi         = 78, 79

		// Scalar state & constants
		sTotalCnt  = 80
		sLogPage   = 81
		sDstSlot   = 82
		sEffDstSlot = 83
		sTaggedSlot = 84
		sSubCell   = 85
		sKvh       = 86
		sSlot      = 87
		sDstCH     = 88
		sEffPage   = 89
		sCellHead  = 90
		sBlk       = 91
		sRecBase   = 92
		sTmp0      = 93
		sTmp1      = 94
		sTmp2      = 95
		sTmp3      = 96
		sPermX4Lo  = 36
		sPermX4Hi  = 37
		sPermX8Lo  = 38
		sPermX8Hi  = 39
		sHi16Mask  = 97
		sF127      = 98
		sFNeg127   = 99
		sFInv127   = 100
		sFTiny     = 101
		sF8        = 102
		sSaveExec  = 103
	)
	const (
		vLid     = 0
		vSubID   = 1
		vLane    = 2
		vLane4   = 3 // lane << 2
		vLane8   = 4 // lane << 3
		vLane16  = 5 // lane << 4
		vLid16   = 6 // lid << 4
		vHalf    = 7 // lane >> 4 (0 or 1)
		vLInHalf = 8 // lane & 15 (0..15)
		vZero    = 9

		// 128-bit load buffers (4-aligned); aliased as vWinBase (overwritten in-place by DSLoadB32) in sealed path
		vK0      = 12 // 12..15
		vV0      = 16 // 16..19
		vWinBase = 12 // 12..19

		// Decoded 8 float values (also used as scratch)
		vValBase = 20 // 20..27

		// Misc temps (vT0..vT3 are 4-aligned for GlobalLoadB128 of dstDesc/sysDir)
		vT0    = 28
		vT1    = 29
		vT2    = 30
		vT3    = 31
		vT7    = 32
		vPk0   = 36 // 36..37 consecutive for GlobalStoreB64!
		vPk1   = 37
		vSc    = 38
		vMuSc  = 39
		vMW    = 40
		vWCur  = 41
		vWNxt  = 42
		vCur32 = 43
		vOff0  = 44
		vOff1  = 45
		vInvSc = 46
		vMaxA  = 47
	)

	a := rdna4.NewAsm()
	lblCounter := 0
	uniq := func(prefix string) string {
		lblCounter++
		return fmt.Sprintf("%s_%d", prefix, lblCounter)
	}

	a.VMovB32(vLid, rdna4.VReg(0))
	a.VMovB32(vZero, rdna4.SImm(0))
	a.SMovB32(sWg, rdna4.RegTTmp9)

	// Load all 128 B kernarg (4x 256-bit -> s4..s11, s12..s19, s20..s27, s28..s35)
	a.SLoadB256(sKCacheLo, 0, 0x00)
	a.SLoadB256(sP2SLo, 0, 0x20)
	a.SLoadB256(sMeanLo, 0, 0x40)
	a.SLoadB256(sP2StgLo, 0, 0x60)

	// Per-thread constants
	a.VLshrrevB32(vSubID, rdna4.SImm(5), vLid)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vLane4, rdna4.SImm(2), vLane)
	a.VLshlrevB32(vLane8, rdna4.SImm(3), vLane)
	a.VLshlrevB32(vLane16, rdna4.SImm(4), vLane)
	a.VLshlrevB32(vLid16, rdna4.SImm(4), vLid)
	a.VLshrrevB32(vHalf, rdna4.SImm(4), vLane)
	a.VAndB32(vLInHalf, rdna4.SImm(15), vLane)
	a.VReadFirstLaneB32(sSubID, vSubID)

	// Scalar constants
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sHi16Mask, 0xFFFF0000)
	a.SMovB32Lit(sF127, math.Float32bits(127.0))
	a.SMovB32Lit(sFNeg127, math.Float32bits(-127.0))
	a.SMovB32Lit(sFInv127, math.Float32bits(1.0/127.0))
	a.SMovB32Lit(sFTiny, math.Float32bits(1e-30))
	a.SMovB32Lit(sF8, math.Float32bits(8.0))

	a.SWaitKMCnt(0)

	// 1. L2-coherent countPtrAddr[3] load (never SLoad for GPU-written metadata!)
	a.SMovB32(sTotalCnt, sPageCountPC)
	a.SOrB32(sTmp0, sCntLo, sCntHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_cnt_done")
	a.GlobalLoadB32(vT0, vZero, sCntLo, 12)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sTotalCnt, vT0)
	a.Label("ss_cnt_done")

	a.SCmpLtU32(sWg, sTotalCnt)
	a.SCBranchSCC0("ss_done")

	// 2. L2-coherent logPagesAddr[wg] load (or contiguous startOrDst + wg)
	a.SOrB32(sTmp0, sLogPLo, sLogPHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_log_contig")
	a.SLshlB32(sTmp1, sWg, rdna4.SImm(2))
	a.VMovB32(vT1, sTmp1)
	a.GlobalLoadB32(vT0, vT1, sLogPLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sLogPage, vT0)
	// dstSlot = (flags & 1) != 0 ? logPage : (startOrDst + wg)
	a.SAndB32(sTmp2, sFlags, rdna4.SImm(1))
	a.SAddCoU32(sDstSlot, sStartOrDst, sWg)
	a.SCmpEqU32(sTmp2, rdna4.SImm(0))
	a.SCSelectB32(sDstSlot, sDstSlot, sLogPage)
	a.SBranch("ss_log_done")

	a.Label("ss_log_contig")
	a.SAddCoU32(sLogPage, sStartOrDst, sWg)
	// dstSlot = (flags & 1) != 0 ? logPage : ((flags >> 1) + wg)
	a.SAndB32(sTmp2, sFlags, rdna4.SImm(1))
	a.SLshrB32(sTmp3, sFlags, rdna4.SImm(1))
	a.SAddCoU32(sDstSlot, sTmp3, sWg)
	a.SCmpEqU32(sTmp2, rdna4.SImm(0))
	a.SCSelectB32(sDstSlot, sDstSlot, sLogPage)
	a.Label("ss_log_done")

	// 3. Load dstDesc[0..9] (80 bytes = 5 x 128-bit) L2-coherently across lanes 0..4
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(5), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.GlobalLoadB128(vT0, vLane16, sDstDescLo, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Extract desc[0..9] into SGPRs
	a.VReadLaneB32(sDstKLo, vT0, rdna4.SImm(0))
	a.VReadLaneB32(sDstKHi, vT1, rdna4.SImm(0))
	a.VReadLaneB32(sDstVLo, vT2, rdna4.SImm(0))
	a.VReadLaneB32(sDstVHi, vT3, rdna4.SImm(0))
	a.VReadLaneB32(sDstKScLo, vT0, rdna4.SImm(1))
	a.VReadLaneB32(sDstKScHi, vT1, rdna4.SImm(1))
	a.VReadLaneB32(sDstVScLo, vT2, rdna4.SImm(1))
	a.VReadLaneB32(sDstVScHi, vT3, rdna4.SImm(1))
	a.VReadLaneB32(sStg2KLo, vT0, rdna4.SImm(2))
	a.VReadLaneB32(sStg2KHi, vT1, rdna4.SImm(2))
	a.VReadLaneB32(sStg2VLo, vT2, rdna4.SImm(2))
	a.VReadLaneB32(sStg2VHi, vT3, rdna4.SImm(2))
	a.VReadLaneB32(sStg2KScLo, vT0, rdna4.SImm(3))
	a.VReadLaneB32(sStg2KScHi, vT1, rdna4.SImm(3))
	a.VReadLaneB32(sStg2VScLo, vT2, rdna4.SImm(3))
	a.VReadLaneB32(sStg2VScHi, vT3, rdna4.SImm(3))
	a.VReadLaneB32(sStgKVLo, vT0, rdna4.SImm(4))
	a.VReadLaneB32(sStgKVHi, vT1, rdna4.SImm(4))
	a.VReadLaneB32(sStageBase, vT2, rdna4.SImm(4))
	a.VReadLaneB32(sStage1CapP, vT3, rdna4.SImm(4))

	// Check stage-2 spillover: useStg2 = (stg2K != 0) && (stage1CapP > 0) && (dstSlot >= stage1CapP)
	a.SMovB32(sEffDstSlot, sDstSlot)
	a.SMovB32(sTaggedSlot, sDstSlot)
	a.SOrB32(sTmp0, sStg2KLo, sStg2KHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_stg1")
	a.SCmpGtU32(sStage1CapP, rdna4.SImm(0))
	a.SCBranchSCC0("ss_stg1")
	a.SCmpGeU32(sDstSlot, sStage1CapP)
	a.SCBranchSCC0("ss_stg1")

	a.SSubCoU32(sEffDstSlot, sDstSlot, sStage1CapP)
	a.SMovB32Lit(sTmp1, 0x80000000)
	a.SOrB32(sTaggedSlot, sEffDstSlot, sTmp1)
	a.SMovB32(sDstKLo, sStg2KLo)
	a.SMovB32(sDstKHi, sStg2KHi)
	a.SMovB32(sDstVLo, sStg2VLo)
	a.SMovB32(sDstVHi, sStg2VHi)
	a.SMovB32(sDstKScLo, sStg2KScLo)
	a.SMovB32(sDstKScHi, sStg2KScHi)
	a.SMovB32(sDstVScLo, sStg2VScLo)
	a.SMovB32(sDstVScHi, sStg2VScHi)
	a.Label("ss_stg1")

	// If lid == 0 && p2StageAddr != 0: store taggedSlot at p2StageAddr[logPage]
	a.SOrB32(sTmp0, sP2StgLo, sP2StgHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_no_p2stg")
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("ss_no_p2stg")
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(sTmp1, sLogPage, rdna4.SImm(2))
	a.VMovB32(vT0, sTmp1)
	a.VMovB32(vT1, sTaggedSlot)
	a.GlobalStoreB32(vT0, vT1, sP2StgLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("ss_no_p2stg")

	// 4. Only load codebook into LDS + barrier if ANY cell in this page is sealed:
	//    pageStart = logPage << 2; sealed iff (pageStart + 3 >= 128) && (pageStart < sealedEnd)
	a.SLshlB32(sTmp0, sLogPage, rdna4.SImm(2))
	a.SAddCoU32(sTmp1, sTmp0, rdna4.SImm(3))
	a.SCmpGeU32Lit(sTmp1, 128)
	a.SCBranchSCC0("ss_skip_cb")
	a.SCmpLtU32(sTmp0, sSealedEnd)
	a.SCBranchSCC0("ss_skip_cb")
	// 256 threads * 16 B = 4096 B = 1024 floats (1x GlobalLoadB128 + 1x DSStoreB128)
	a.GlobalLoadB128(vK0, vLid16, sCBLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(vLid16, vK0, 0)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.Label("ss_skip_cb")

	// Compute uniform wave coordinates
	a.SLshrB32(sSubCell, sSubID, rdna4.SImm(1))
	a.SAndB32(sKvh, sSubID, rdna4.SImm(1))
	a.SLshlB32(sSlot, sLogPage, rdna4.SImm(2))
	a.SOrB32(sSlot, sSlot, sSubCell)

	// dstCH = (((effDstSlot << 1) + kvh) << 2) | subCell
	a.SLshlB32(sDstCH, sEffDstSlot, rdna4.SImm(1))
	a.SAddCoU32(sDstCH, sDstCH, sKvh)
	a.SLshlB32(sDstCH, sDstCH, rdna4.SImm(2))
	a.SOrB32(sDstCH, sDstCH, sSubCell)

	// Precompute 64-bit dstKRow = dstK + uint64(dstCH) * 256, dstVRow = dstV + uint64(dstCH) * 256
	a.SLshrB32(sTmp1, sDstCH, rdna4.SImm(24))
	a.SLshlB32(sTmp0, sDstCH, rdna4.SImm(8))
	a.SAddCoU32(sDstKRowLo, sDstKLo, sTmp0)
	a.SAddCoCiU32(sDstKRowHi, sDstKHi, sTmp1)
	a.SAddCoU32(sDstVRowLo, sDstVLo, sTmp0)
	a.SAddCoCiU32(sDstVRowHi, sDstVHi, sTmp1)

	// Helper: quant8Store(vVal[0..7], sDstRowLo, sDstScLo)
	// Exact IR parity: maxAbs -> sc=maxAbs/127 -> invSc=(maxAbs>1e-30?127/maxAbs:0) -> rndne+clamp[-127,127] -> pack4xS8
	emitQuant8Store := func(sDstRowPair, sDstScPair uint32) {
		// Pairwise |vVal[0..7]| max matching IR
		a.VMaxNumF32Mod(vT0, rdna4.VReg(vValBase+0), rdna4.VReg(vValBase+1), rdna4.AbsSrc0|rdna4.AbsSrc1)
		a.VMaxNumF32Mod(vT1, rdna4.VReg(vValBase+2), rdna4.VReg(vValBase+3), rdna4.AbsSrc0|rdna4.AbsSrc1)
		a.VMaxNumF32Mod(vT2, rdna4.VReg(vValBase+4), rdna4.VReg(vValBase+5), rdna4.AbsSrc0|rdna4.AbsSrc1)
		a.VMaxNumF32Mod(vT3, rdna4.VReg(vValBase+6), rdna4.VReg(vValBase+7), rdna4.AbsSrc0|rdna4.AbsSrc1)
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
		a.VMaxNumF32(vT2, rdna4.VReg(vT2), vT3)
		a.VMaxNumF32(vMaxA, rdna4.VReg(vT0), vT2)
		emitWave32MaxF32(a, vMaxA, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)

		// sc = maxAbs * (1/127); lane 0 stores sc to dstSc[dstCH]
		a.VMulF32(vT0, sFInv127, vMaxA)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SLshlB32(sTmp0, sDstCH, rdna4.SImm(2))
		a.VMovB32(vT1, sTmp0)
		a.GlobalStoreB32(vT1, vT0, sDstScPair, 0)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// invSc = (maxAbs > 1e-30) ? (127.0 / maxAbs) : 0.0
		a.VReadFirstLaneB32(sTmp0, vMaxA)
		lblInvZero := uniq("ss_inv0")
		lblInvDone := uniq("ss_invd")
		a.VMovB32(vInvSc, rdna4.SImm(0))
		a.VCmpLtF32E64(sTmp1, sFTiny, rdna4.VReg(vMaxA))
		a.SCmpEqU32(sTmp1, rdna4.SImm(0))
		a.SCBranchSCC1(lblInvZero)
		emitExactFDiv32(a, vInvSc, sF127, vMaxA, vT0, vT1, vT2)
		a.SBranch(lblInvDone)
		a.Label(lblInvZero)
		a.VMovB32(vInvSc, rdna4.SImm(0))
		a.Label(lblInvDone)
		_ = sTmp0

		// Quantize & pack 8 elements into vPk0 (0..3) and vPk1 (4..7) — 4-way pipelined across vT0..vT3
		for g := uint32(0); g < 2; g++ {
			dstPk := vPk0 + g
			for k := uint32(0); k < 4; k++ {
				a.VMulF32(vT0+k, rdna4.VReg(vInvSc), vValBase+g*4+k)
			}
			for k := uint32(0); k < 4; k++ {
				a.VRndneF32(vT0+k, rdna4.VReg(vT0+k))
			}
			for k := uint32(0); k < 4; k++ {
				a.VMed3NumF32(vT0+k, rdna4.VReg(vT0+k), sFNeg127, sF127)
			}
			for k := uint32(0); k < 4; k++ {
				a.VCvtI32F32(vT0+k, rdna4.VReg(vT0+k))
			}
			for k := uint32(0); k < 4; k++ {
				a.VAndB32Lit(vT0+k, 0xFF, vT0+k)
			}
			a.VLshlrevB32(vT1, rdna4.SImm(8), vT1)
			a.VLshlrevB32(vT2, rdna4.SImm(16), vT2)
			a.VLshlrevB32(vT3, rdna4.SImm(24), vT3)
			a.VOrB32(vT0, rdna4.VReg(vT0), vT1)
			a.VOrB32(vT2, rdna4.VReg(vT2), vT3)
			a.VOrB32(dstPk, rdna4.VReg(vT0), vT2)
		}
		a.GlobalStoreB64(vLane8, vPk0, sDstRowPair, 0)
	}

	// Branch: unsealed (slot < 128 || slot >= sealedEnd) vs sealed
	a.SCmpLtU32Lit(sSlot, 128)
	a.SCBranchSCC1("ss_unsealed_sink")
	a.SCmpGeU32(sSlot, sSealedEnd)
	a.SCBranchSCC1("ss_unsealed_win")
	a.SBranch("ss_sealed")

	// --- Unsealed: Sink (< 128) ---
	a.Label("ss_unsealed_sink")
	a.SLshlB32(sTmp0, sSlot, rdna4.SImm(1))
	a.SOrB32(sTmp0, sTmp0, sKvh)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10)) // * 1024 B (2 sides * 512 B)
	a.SAddCoU32(sSrcRowLo, sSinkLo, sTmp0)
	a.SAddCoCiU32(sSrcRowHi, sSinkHi, rdna4.SImm(0))
	a.SBranch("ss_unsealed_go")

	// --- Unsealed: StageKV or WinKV (>= sealedEnd) ---
	a.Label("ss_unsealed_win")
	a.SOrB32(sTmp0, sStgKVLo, sStgKVHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_use_win")
	a.SCmpGeU32(sSlot, sStageBase)
	a.SCBranchSCC0("ss_use_win")
	// StageKV: (((slot - stageBase) << 1) | kvh) << 10
	a.SSubCoU32(sTmp0, sSlot, sStageBase)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
	a.SOrB32(sTmp0, sTmp0, sKvh)
	a.SLshrB32(sTmp1, sTmp0, rdna4.SImm(22))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10))
	a.SAddCoU32(sSrcRowLo, sStgKVLo, sTmp0)
	a.SAddCoCiU32(sSrcRowHi, sStgKVHi, sTmp1)
	a.SBranch("ss_unsealed_go")

	a.Label("ss_use_win")
	a.SAndB32Lit(sTmp0, sSlot, 511)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
	a.SOrB32(sTmp0, sTmp0, sKvh)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10))
	a.SAddCoU32(sSrcRowLo, sWinLo, sTmp0)
	a.SAddCoCiU32(sSrcRowHi, sWinHi, rdna4.SImm(0))

	a.Label("ss_unsealed_go")
	a.SClause(1)
	a.GlobalLoadB128(vK0, vLane16, sSrcRowLo, 0)
	a.GlobalLoadB128(vV0, vLane16, sSrcRowLo, 512)
	a.SWaitLoadCnt(0)

	// Unpack K -> vVal[0..7] -> quant8Store
	for wi := uint32(0); wi < 4; wi++ {
		a.VCvtF32F16E64(vValBase+wi*2+0, rdna4.VReg(vK0+wi), false)
		a.VCvtF32F16E64(vValBase+wi*2+1, rdna4.VReg(vK0+wi), true)
	}
	emitQuant8Store(sDstKRowLo, sDstKScLo)

	// Unpack V -> vVal[0..7] -> quant8Store
	for wi := uint32(0); wi < 4; wi++ {
		a.VCvtF32F16E64(vValBase+wi*2+0, rdna4.VReg(vV0+wi), false)
		a.VCvtF32F16E64(vValBase+wi*2+1, rdna4.VReg(vV0+wi), true)
	}
	emitQuant8Store(sDstVRowLo, sDstVScLo)
	a.SBranch("ss_done")

	// --- Sealed path (128 <= slot < sealedEnd) ---
	a.Label("ss_sealed")
	a.SMovB32(sEffPage, sLogPage)
	a.SMovB32(sEffKLo, sKCacheLo)
	a.SMovB32(sEffKHi, sKCacheHi)
	a.SMovB32(sEffVLo, sVCacheLo)
	a.SMovB32(sEffVHi, sVCacheHi)
	a.SMovB32(sEffKScLo, sKScLo)
	a.SMovB32(sEffKScHi, sKScHi)
	a.SMovB32(sEffVScLo, sVScLo)
	a.SMovB32(sEffVScHi, sVScHi)

	a.SOrB32(sTmp0, sP2SLo, sP2SHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_p2s_done")
	a.SLshlB32(sTmp1, sLogPage, rdna4.SImm(2))
	a.VMovB32(vT1, sTmp1)
	a.GlobalLoadB32(vT0, vT1, sP2SLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sTmp2, vT0) // vp
	a.SOrB32(sTmp0, sSysDirLo, sSysDirHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_p2s_vram")
	a.SMovB32Lit(sTmp3, 0xFFFFFFFF)
	a.SCmpEqU32(sTmp2, sTmp3)
	a.SCBranchSCC0("ss_p2s_vram")

	// SysRAM segment lookup: dirBase = (logPage >> KVSysSegShift) << 2 (u64) => byte off = << 5
	a.SAndB32Lit(sEffPage, sLogPage, KVSysSegMask)
	a.SLshrB32(sTmp0, sLogPage, rdna4.SImm(KVSysSegShift))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(5))
	a.SAddCoU32(sPtrLo, sSysDirLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sSysDirHi, rdna4.SImm(0))
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(2), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.GlobalLoadB128(vT0, vLane16, sPtrLo, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.VReadLaneB32(sEffKLo, vT0, rdna4.SImm(0))
	a.VReadLaneB32(sEffKHi, vT1, rdna4.SImm(0))
	a.VReadLaneB32(sEffVLo, vT2, rdna4.SImm(0))
	a.VReadLaneB32(sEffVHi, vT3, rdna4.SImm(0))
	a.VReadLaneB32(sEffKScLo, vT0, rdna4.SImm(1))
	a.VReadLaneB32(sEffKScHi, vT1, rdna4.SImm(1))
	a.VReadLaneB32(sEffVScLo, vT2, rdna4.SImm(1))
	a.VReadLaneB32(sEffVScHi, vT3, rdna4.SImm(1))
	a.SBranch("ss_p2s_done")

	a.Label("ss_p2s_vram")
	a.SMovB32(sEffPage, sTmp2)
	a.Label("ss_p2s_done")

	// cellHead = (((effPage << 1) + kvh) << 2) | subCell
	a.SLshlB32(sCellHead, sEffPage, rdna4.SImm(1))
	a.SAddCoU32(sCellHead, sCellHead, sKvh)
	a.SLshlB32(sCellHead, sCellHead, rdna4.SImm(2))
	a.SOrB32(sCellHead, sCellHead, sSubCell)

	// meanRow = meanAddr + (((slot >> 4) << 1) | kvh) * (SealKVMeanU32PerH * 4)
	a.SLshrB32(sBlk, sSlot, rdna4.SImm(4))
	a.SLshlB32(sRecBase, sBlk, rdna4.SImm(1))
	a.SOrB32(sRecBase, sRecBase, sKvh)
	a.SMovB32Lit(sTmp2, SealKVMeanU32PerH*4)
	a.SMulI32(sTmp0, sRecBase, sTmp2)
	a.SMulHiU32(sTmp1, sRecBase, sTmp2)
	a.SAddCoU32(sMeanRowLo, sMeanLo, sTmp0)
	a.SAddCoCiU32(sMeanRowHi, sMeanHi, sTmp1)

	decodeSide := func(sCodePair, sScPair uint32, bits int, muWordOff, muScOff int32, sDstRowPair, sDstScPair uint32) {
		nWords := uint32(4 * bits) // 16 for 4-bit, 8 for 2-bit
		// codeRow = codeAddr + uint64(cellHead) * (nWords * 8)
		shift := uint32(7) // 128 B
		if bits == 2 {
			shift = 6 // 64 B
		}
		a.SLshrB32(sTmp1, sCellHead, rdna4.SImm(32-shift))
		a.SLshlB32(sTmp0, sCellHead, rdna4.SImm(shift))
		a.SAddCoU32(sCodeRowLo, sCodePair, sTmp0)
		a.SAddCoCiU32(sCodeRowHi, sCodePair+1, sTmp1)

		// Compute code word byte offsets per lane
		if bits == 4 {
			a.VLshlrevB32(vT0, rdna4.SImm(6), vHalf)     // half * 64 B
			a.VLshlrevB32(vOff0, rdna4.SImm(2), vLInHalf)
			a.VAddNcU32(vOff0, rdna4.VReg(vT0), vOff0)
			a.VAddNcU32(vT1, rdna4.SImm(1), vLInHalf)
			a.VAndB32(vT1, rdna4.SImm(15), vT1)
			a.VLshlrevB32(vOff1, rdna4.SImm(2), vT1)
			a.VAddNcU32(vOff1, rdna4.VReg(vT0), vOff1)
		} else {
			a.VLshlrevB32(vT0, rdna4.SImm(5), vHalf) // half * 32 B
			a.VLshrrevB32(vT1, rdna4.SImm(1), vLInHalf)
			a.VLshlrevB32(vOff0, rdna4.SImm(2), vT1)
			a.VAddNcU32(vOff0, rdna4.VReg(vT0), vOff0)
			a.VAddNcU32(vT1, rdna4.SImm(1), vT1)
			a.VAndB32(vT1, rdna4.SImm(7), vT1)
			a.VLshlrevB32(vOff1, rdna4.SImm(2), vT1)
			a.VAddNcU32(vOff1, rdna4.VReg(vT0), vOff1)
		}
		_ = nWords

		// Batch all 5 global loads for this side in one clause
		a.SLshlB32(sTmp0, sCellHead, rdna4.SImm(2))
		a.VMovB32(vT7, sTmp0)
		a.SClause(4)
		a.GlobalLoadB32(vSc, vT7, sScPair, 0)
		a.GlobalLoadB32(vMuSc, vZero, sMeanRowLo, muScOff*4)
		a.GlobalLoadB32(vMW, vLane4, sMeanRowLo, muWordOff*4)
		a.GlobalLoadB32(vWCur, vOff0, sCodeRowLo, 0)
		a.GlobalLoadB32(vWNxt, vOff1, sCodeRowLo, 0)
		a.SWaitLoadCnt(0)

		// sc = isHiHalf ? unpackHi(scPack) : unpackLo(scPack)
		a.VCvtF32F16E64(vT0, rdna4.VReg(vSc), false)
		a.VCvtF32F16E64(vT1, rdna4.VReg(vSc), true)
		a.VCndMaskB32E64(vSc, rdna4.VReg(vT0), rdna4.VReg(vT1), sHi16Mask)

		// Extract 8 codebook indices (nibbles decoded on-the-fly in FMA loop to save 8 VGPRs)
		if bits == 4 {
			for k := uint32(0); k < 8; k++ {
				bitOff := k * 4
				if bitOff <= 22 {
					a.VBfeU32(vWinBase+k, rdna4.VReg(vWCur), rdna4.SImm(bitOff), rdna4.SImm(10))
				} else {
					a.VLshrrevB32(vT0, rdna4.SImm(bitOff), vWCur)
					a.VLshlrevB32(vT1, rdna4.SImm(32-bitOff), vWNxt)
					a.VOrB32(vWinBase+k, rdna4.VReg(vT0), vT1)
					a.VAndB32Lit(vWinBase+k, 1023, vWinBase+k)
				}
				a.VLshlrevB32(vWinBase+k, rdna4.SImm(2), vWinBase+k) // byte offset into smemCB
			}
		} else {
			// bits == 2: cur32 = isHi16 ? ((w0 >> 16) | (w1 << 16)) : w0
			a.VLshrrevB32(vT0, rdna4.SImm(16), vWCur)
			a.VLshlrevB32(vT1, rdna4.SImm(16), vWNxt)
			a.VOrB32(vT0, rdna4.VReg(vT0), vT1)
			a.VAndB32(vT2, rdna4.SImm(1), vLInHalf)
			a.VCmpE64(0x4D, sTmp0, rdna4.VReg(vT2), rdna4.SImm(0))
			a.VCndMaskB32E64(vCur32, rdna4.VReg(vWCur), rdna4.VReg(vT0), sTmp0)
			for k := uint32(0); k < 8; k++ {
				a.VBfeU32(vWinBase+k, rdna4.VReg(vCur32), rdna4.SImm(k*2), rdna4.SImm(10))
				a.VLshlrevB32(vWinBase+k, rdna4.SImm(2), vWinBase+k)
			}
		}

		// Batch all 8 LDS codebook loads in-place into vWinBase -> single wait!
		a.SClause(7)
		for k := uint32(0); k < 8; k++ {
			a.DSLoadB32(vWinBase+k, vWinBase+k, 0)
		}
		a.SWaitDSCnt(0)

		// val[k] = fma(cb[k], sc, (float(muNib[k]) - 8.0) * muSc) — 8-way pipelined + VOPD dual-issue!
		for k := uint32(0); k < 8; k++ {
			a.VBfeU32(vValBase+k, rdna4.VReg(vMW), rdna4.SImm(k*4), rdna4.SImm(4))
		}
		for k := uint32(0); k < 8; k++ {
			a.VCvtF32U32(vValBase+k, rdna4.VReg(vValBase+k))
		}
		for k := uint32(0); k < 8; k++ {
			a.VSubRevF32(vValBase+k, sF8, vValBase+k)
		}
		for k := uint32(0); k < 8; k++ {
			a.VMulF32(vValBase+k, rdna4.VReg(vMuSc), vValBase+k)
		}
		for k := uint32(0); k < 8; k += 2 {
			a.VDualFmacF32(vValBase+k, rdna4.VReg(vWinBase+k), vSc, vValBase+k+1, rdna4.VReg(vWinBase+k+1), vSc)
		}
		emitQuant8Store(sDstRowPair, sDstScPair)
	}

	decodeSide(sEffKLo, sEffKScLo, kBits, 0, 64, sDstKRowLo, sDstKScLo)
	decodeSide(sEffVLo, sEffVScLo, vBits, 32, 65, sDstVRowLo, sDstVScLo)

	a.Label("ss_done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildSealStageToINT8RotRawSpec(%d,%d): %v", kBits, vBits, err))
	}
	spec := rdna4.KernelSpec{
		Name:        fmt.Sprintf("seal_stage_to_int8_rot_k%dv%d", kBits, vBits),
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   104,
		LDSBytes:    4096,
		MaxWGSize:   256,
		KernargSize: 128,
		WGPModeZero: true,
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
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 4, Kind: 2},
			{Offset: 0x74, Size: 4, Kind: 2},
			{Offset: 0x78, Size: 4, Kind: 2},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(seal_stage_to_int8_rot_k%dv%d): %v", kBits, vBits, err))
	}
	return spec
}
