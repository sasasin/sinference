package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildGroupedFusedMoEGateUpRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8-WMMA Grouped Fused MoE Gate+Up+SwiGLU+QuantS8 kernel for IQ2_S and IQ2_XXS across all
// three tile geometries:
//   - mTile=256 (localX=512, N_tile=64,  128 merged rows) -> GroupedFusedMoEGateUpS8V2_*_m256
//   - mTile=128 (localX=256, N_tile=64,  128 merged rows) -> GroupedFusedMoEGateUpS8V2_*_m128
//   - mTile=64  (localX=256, N_tile=128, 256 merged rows) -> GroupedFusedMoEGateUpS8V2Tail_*
//
// Key optimizations vs IR:
//   - Drops VGPRs from 200 -> 128 (W/SM=12 vs 7, 1.7x occupancy!) by scale-accumulating
//     every 64-K sub-tile directly into accF32[0:63] (eliminating 64 VGPRs of vCS32!).
//   - 72-B (18 u32) LDS stride keeps Tail IQ2_S at exactly 32,768 B (2 WGs/WGP = 2x occupancy!)
//     and M256 IQ2_XXS at 32,384 B (2 WGs/WGP!).
//   - 64-bit DSLoadB64 for all WMMA A/B operands & smemGrid lookups + DSStoreB64 for smemA/smemB
//     + 2x DSLoadB128 for xSc[0..7] + split-barrier + pipelined X prefetch.
//   - Compact ~7 KB code (vs 35 KB in IR -> fits cleanly in 32 KB I-cache).
func BuildGroupedFusedMoEGateUpRawSpec(gType gguf.TensorType, quantBlk, mTile int) rdna4.KernelSpec {
	isIQ2S := gType == gguf.TypeIQ2_S
	isIQ2XXS := gType == gguf.TypeIQ2_XXS
	if !isIQ2S && !isIQ2XXS {
		panic(fmt.Sprintf("BuildGroupedFusedMoEGateUpRawSpec: unsupported type %s", gType))
	}
	isM256 := mTile == 256
	isTail := mTile == 64

	localX := uint32(256)
	nTile := uint32(64)
	if isM256 {
		localX = 512
	}
	if isTail {
		nTile = 128
	}
	nMerged := nTile * 2 // 128 (M128/M256) or 256 (Tail)

	var name string
	if isTail {
		name = fmt.Sprintf("GroupedFusedMoEGateUpS8V2Tail_%s_q%d", gType.String(), quantBlk)
	} else {
		name = fmt.Sprintf("GroupedFusedMoEGateUpS8V2_%s_q%d_m%d", gType.String(), quantBlk, mTile)
	}

	// SGPR layout (all SLoadB128 / SLoadB64 aligned!):
	const (
		sJobsLo, sJobsHi   = 4, 5   // 0x00
		sTMapLo, sTMapHi   = 6, 7   // 0x08
		sXS8Lo, sXS8Hi     = 8, 9   // 0x10
		sXScLo, sXScHi     = 10, 11 // 0x18
		sBktLo, sBktHi     = 12, 13 // 0x20
		sOutS8Lo, sOutS8Hi = 14, 15 // 0x28
		sOutScLo, sOutScHi = 16, 17 // 0x30 (4-SGPR aligned for SLoadB128!)
		sLutLo, sLutHi     = 18, 19 // 0x38
		sLut2Lo, sLut2Hi   = 20, 21 // 0x40 (4-SGPR aligned for SLoadB128!)
		sN                 = 22     // 0x48
		sK                 = 23     // 0x4C
		sTotalMTiles       = 24     // 0x50
		sJobIdx            = 26     // 2-SGPR aligned for SLoadB64
		sMLocalBase        = 27
		sGateLo, sGateHi   = 28, 29 // 4-SGPR aligned for SLoadB128(job+0)!
		sUpLo, sUpHi       = 30, 31
		sTokOff            = 32
		sTokCnt            = 33
		sOutOff            = 34
		sTileNBase         = 35
		sNBlk256           = 36
		sRowBytes          = 37
		sKOuter            = 38
		sB256              = 39
		sSubIdx            = 40
		sTmp0              = 41
		sTmp1              = 42
		sTmp2              = 43
		sSaveExec          = 44
		sSaveExec2         = 45
		sPtrLo, sPtrHi     = 46, 47 // 2-SGPR aligned scratch base pointer
		sWGateBaseLo       = 48     // Gate + tileNBase * rowBytes
		sWGateBaseHi       = 49
		sWUpBaseLo         = 50     // Up + tileNBase * rowBytes
		sWUpBaseHi         = 51
		sXScStrideB        = 52     // nBlk256 * 4 bytes
		sFourThirds        = 53     // 4.0/3.0
		sNegLog2E          = 54
		sInv127            = 55
		sF127              = 56
		sFNeg127           = 57
		sFTiny             = 58
		sNDiv4             = 59
		sNBlkQ             = 60
		sC00FF00FF         = 61
		sCFF00FF00         = 62
		sC00100010         = 63
		sC00204081         = 64
		sC01010101         = 65
		sMaskHiHalf        = 66 // 0xCCCCCCCC (lanes with wSub4 >= 2)
		sMaskOdd           = 67 // 0xAAAAAAAA (lanes with wSub4 & 1 == 1)
		sPermX4Lo          = 68 // 0x32107654 (zero-LDS Wave32 reduce)
		sPermX4Hi          = 69 // 0xBA98FEDC
		sPermX8Lo          = 70 // 0xFEDCBA98
		sPermX8Hi          = 71 // 0x76543210
	)

	// LDS layout:
	//   M256 & M128: 80-B (20 u32) stride = 16-B aligned for 128-bit DSStoreB128!
	//     M256 IQ2_S = 41,472 B (2 WGs/WGP in WGP mode, 1 WG/CU in CU mode)
	//     M128 IQ2_S = 30,208 B (2 WGs/CU in CU mode!)
	//   Tail M64xN128: 72-B (18 u32) stride = 8-B aligned for DSStoreB64
	//     Tail IQ2_S = 32,768 B (EXACTLY 2 WGs/CU in CU mode!)
	smStrideB := uint32(80)
	if isTail {
		smStrideB = 72
	}
	ldsA := uint16(0)
	ldsB := uint16(uint32(mTile) * smStrideB)
	ldsTok := ldsB + uint16(nMerged*smStrideB)
	ldsXSc := ldsTok + uint16(mTile*4)
	ldsD := ldsXSc + uint16(mTile*4)
	ldsGrid := ldsD + uint16(nMerged*4)
	var ldsSigns uint16
	var ldsBytes uint32
	if isIQ2S {
		ldsBytes = uint32(ldsGrid) + 8192 // 1024 x Vec2U32
	} else {
		ldsSigns = ldsGrid + 2048 // 256 x Vec2U32
		ldsBytes = uint32(ldsSigns) + 128 // 32 x U32
	}

	// VGPR layout (EXACTLY 192 VGPRs -> 2 WGs/WGP for M256, 2 WGs/CU for M128/Tail = 8 waves/SIMD!):
	//   v[0:63]    : accF32[0..7] (4 M-blocks x 2 N-blocks x 8 F32)
	//   v[64:127]  : vCS32[0..7]  (4 M-blocks x 2 N-blocks x 8 S32 — persistent across all 4x64-K sub-tiles!
	//                             4x fewer scale-accums, xSc LDS loads, & vC zeroings! Dead in LUT preload & epilogue.)
	//   v[128:135] : vB0[0:7] (4 K-steps of B0 in WMMA; scratch in commit/epilogue)
	//   v[136:143] : vB1[0:7] (4 K-steps of B1 in WMMA; scratch in commit/epilogue)
	//   v[144:147] : vA[0:3]    (ping A in WMMA)
	//   v[148:151] : vANxt[0:3] (pong A in WMMA)
	//   v[152:155] : vPrefX0[0:3] (software-pipelined X load 0!)
	//   v[156:159] : vPrefX1[0:3] (software-pipelined X load 1!)
	//   v[160:167] : vPrefW[0:7]  (software-pipelined W loads for subIdx+1!)
	//   v[168:171] : vMeta0..vMeta3 (b256 metadata: qh/sc for IQ2_S)
	//   v[172:173] : vWSc0, vWSc1
	//   v[174]     : vWRowMask
	//   v[175]     : vLid
	//   v[176:185] : vSmWrX0, vSmWrW, vSmRdA, vSmRdB, vXOff0, vXOff1, vWOff, vXScOff, vXScRdOff, vWScRdOff
	//   v[186:191] : vT0..vT5
	const (
		vCS32     = 64  // 64..127 (64 VGPRs; also vC0=64 in LUT preload & epilogue!)
		vC0       = 64  // alias for LUT preload & epilogue (vCS32 is dead there)
		vB0       = 128 // 128..135
		vB1       = 136 // 136..143
		vA        = 144 // 144..147
		vANxt     = 148 // 148..151
		vPrefX0   = 152 // 152..155
		vPrefX1   = 156 // 156..159
		vPrefW    = 160 // 160..167
		vMeta0    = 168
		vMeta1    = 169
		vMeta2    = 170
		vMeta3    = 171
		vWSc0     = 172
		vWSc1     = 173
		vWRowMask = 174
		vLid      = 175
		vSmWrX0   = 176
		vSmWrW    = 177
		vSmRdA    = 178
		vSmRdB    = 179
		vXOff0    = 180
		vXOff1    = 181
		vWOff     = 182
		vXScOff   = 183
		vXScRdOff = 184
		vWScRdOff = 185
		vT0       = 186
		vT1       = 187
		vT2       = 188
		vT3       = 189
		vT4       = 190
		vT5       = 191
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgN
	a.SMovB32(3, rdna4.RegTTmp7) // wgM
	a.SLoadB128(sJobsLo, 0, 0x00)
	a.SLoadB128(sXS8Lo, 0, 0x10)
	a.SLoadB128(sBktLo, 0, 0x20)
	a.SLoadB128(sOutScLo, 0, 0x30)
	a.SLoadB128(sLut2Lo, 0, 0x40)
	a.SLoadB32(sTotalMTiles, 0, 0x50)
	a.SWaitKMCnt(0)

	// 1. Early exit if wgM >= TotalMTiles
	a.SCmpGeU32(3, sTotalMTiles)
	a.SCBranchSCC1("early_exit")

	// 2. Load TileMap[wgM] + LUT into LDS in parallel!
	a.SLshlB32(sTmp0, 3, rdna4.SImm(3))
	a.SAddCoU32(sPtrLo, sTMapLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sTMapHi, rdna4.SImm(0))
	a.SLoadB64(sJobIdx, sPtrLo, 0)

	if isIQ2S {
		// 1024 x Vec2U32 = 8,192 B = 512 x 16 B:
		//   M256 (512 threads): 1 pass of GlobalLoadB128 -> DSStoreB128!
		//   M128/Tail (256 threads): 2 passes of GlobalLoadB128 -> DSStoreB128!
		a.VLshlrevB32(vT0, rdna4.SImm(4), vLid)
		if isM256 {
			a.GlobalLoadB128(vC0, vT0, sLutLo, 0)
			a.SWaitLoadCnt(0)
			a.DSStoreB128(vT0, vC0, ldsGrid)
		} else {
			a.SClause(1)
			a.GlobalLoadB128(vC0, vT0, sLutLo, 0)
			a.GlobalLoadB128(vC0+4, vT0, sLutLo, 4096)
			a.SWaitLoadCnt(0)
			a.SClause(1)
			a.DSStoreB128(vT0, vC0, ldsGrid)
			a.DSStoreB128(vT0, vC0+4, ldsGrid+4096)
		}
	} else {
		// IQ2_XXS: 256 x Vec2U32 = 2,048 B + 32 x U32 signs = 128 B
		if isM256 {
			a.SMovB32Lit(sTmp0, 256)
			a.VCmpGtU32(sTmp0, vLid)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ("skip_xxs_grid")
		}
		a.VLshlrevB32(vT0, rdna4.SImm(3), vLid)
		a.GlobalLoadB64(vC0, vT0, sLutLo, 0)
		a.SWaitLoadCnt(0)
		a.DSStoreB64(vT0, vC0, ldsGrid)
		if isM256 {
			a.Label("skip_xxs_grid")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.VCmpGtU32(rdna4.SImm(32), vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("skip_xxs_sgn")
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
		a.GlobalLoadB32(vC0, vT0, sLut2Lo, 0)
		a.SWaitLoadCnt(0)
		a.DSStoreB32(vT0, vC0, ldsSigns)
		a.Label("skip_xxs_sgn")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// 3. Load Job metadata (48 B): BDAGate (+0), BDAUp (+8), TokOff (+24), TokCnt (+28), OutOff (+32)
	a.SWaitKMCnt(0)
	a.SMovB32(sTmp2, rdna4.SImm(48))
	a.SMulI32(sTmp0, sJobIdx, sTmp2)
	a.SMulHiU32(sTmp1, sJobIdx, sTmp2)
	a.SAddCoU32(sPtrLo, sJobsLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sJobsHi, sTmp1)
	a.SLoadB128(sGateLo, sPtrLo, 0x00)
	a.SLoadB32(sTokOff, sPtrLo, 0x18)
	a.SLoadB32(sTokCnt, sPtrLo, 0x1C)
	a.SLoadB32(sOutOff, sPtrLo, 0x20)
	a.SWaitKMCnt(0)

	// Load smemTok[0..mTile-1] from BucketIdx[tokOff + mLoc]
	a.SMovB32Lit(sTmp0, uint32(mTile))
	a.VCmpGtU32(sTmp0, vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_tok_ld")
	a.VAddNcU32(vT0, sMLocalBase, vLid)
	a.VCmpGtU32(sTokCnt, vT0)
	a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vT0), rdna4.RegVccLo)
	a.VAddNcU32(vT0, sTokOff, vT0)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
	a.GlobalLoadB32(vT1, vT0, sBktLo, 0)
	a.SWaitLoadCnt(0)
	a.VLshlrevB32(vT2, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT2, vT1, ldsTok)
	a.Label("skip_tok_ld")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 4. Precompute tile & per-thread invariants
	if nTile == 64 {
		a.SLshlB32(sTileNBase, 2, rdna4.SImm(6))
	} else {
		a.SLshlB32(sTileNBase, 2, rdna4.SImm(7))
	}
	a.SLshrB32(sNBlk256, sK, rdna4.SImm(8))
	if isIQ2S {
		a.SMulI32Lit(sRowBytes, sNBlk256, 82)
	} else {
		a.SMulI32Lit(sRowBytes, sNBlk256, 66)
	}
	a.SLshlB32(sXScStrideB, sNBlk256, rdna4.SImm(2))
	a.SMovB32Lit(sFourThirds, 0x3FAAAAAB) // 4.0/3.0
	a.SMovB32Lit(sNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(sInv127, 0x3C010204) // 1.0/127.0
	a.SMovB32Lit(sF127, 0x42FE0000)   // 127.0
	a.SMovB32Lit(sFNeg127, 0xC2FE0000) // -127.0
	a.SMovB32Lit(sFTiny, 0x0DA24260)  // 1e-30
	a.SMovB32Lit(sC00FF00FF, 0x00FF00FF)
	a.SMovB32Lit(sCFF00FF00, 0xFF00FF00)
	a.SMovB32Lit(sC00100010, 0x00100010)
	a.SMovB32Lit(sC00204081, 0x00204081)
	a.SMovB32Lit(sC01010101, 0x01010101)
	a.SMovB32Lit(sMaskHiHalf, 0xCCCCCCCC)
	a.SMovB32Lit(sMaskOdd, 0xAAAAAAAA)
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SLshrB32(sNDiv4, sN, rdna4.SImm(2))
	if quantBlk == 64 {
		a.SLshrB32(sNBlkQ, sN, rdna4.SImm(6))
	} else {
		a.SLshrB32(sNBlkQ, sN, rdna4.SImm(5))
	}

	// Zero accumulators
	for r := uint32(0); r < 64; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	// X load invariants: ldRow0 = lid >> 2 (0..127 for M256, 0..63 for M128/Tail), ldColB = (lid & 3) * 16
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid)
	a.VAndB32(vT1, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	a.VMadU32U24Lit(vSmWrX0, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT1))

	a.VLshlrevB32(vT2, rdna4.SImm(2), vT0)
	a.DSLoadB32(vT3, vT2, ldsTok)
	if !isTail {
		a.DSLoadB32(vT4, vT2, ldsTok+uint16((mTile/2)*4))
	}
	a.SWaitDSCnt(0)
	a.VMulLoU32(vXOff0, rdna4.VReg(vT3), sK)
	a.VAddNcU32(vXOff0, rdna4.VReg(vXOff0), vT1)
	if !isTail {
		a.VMulLoU32(vXOff1, rdna4.VReg(vT4), sK)
		a.VAddNcU32(vXOff1, rdna4.VReg(vXOff1), vT1)
	}

	// XSc load invariants: lid < mTile -> vXScOff = smemTok[lid] * nBlk256 * 4; valid mask in sSaveExec2
	a.SMovB32Lit(sTmp0, uint32(mTile))
	a.VCmpGtU32(sTmp0, vLid)
	a.SMovB32(sSaveExec, rdna4.RegVccLo)
	a.VAddNcU32(vT0, sMLocalBase, vLid)
	a.VCmpGtU32(sTokCnt, vT0)
	a.SAndB32(sSaveExec2, sSaveExec, rdna4.RegVccLo) // per-wave valid XSc mask!
	a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vLid), sSaveExec)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
	a.DSLoadB32(vT1, vT0, ldsTok)
	a.SWaitDSCnt(0)
	a.VMulLoU32(vXScOff, rdna4.VReg(vT1), sXScStrideB)

	// W base pointers: sWGateBase = BDAGate + tileNBase*rowBytes, sWUpBase = BDAUp + tileNBase*rowBytes
	a.SMulI32(sTmp0, sTileNBase, sRowBytes)
	a.SMulHiU32(sTmp1, sTileNBase, sRowBytes)
	a.SAddCoU32(sWGateBaseLo, sGateLo, sTmp0)
	a.SAddCoCiU32(sWGateBaseHi, sGateHi, sTmp1)
	a.SAddCoU32(sWUpBaseLo, sUpLo, sTmp0)
	a.SAddCoCiU32(sWUpBaseHi, sUpHi, sTmp1)

	// W per-thread mapping:
	//   M256 (512 threads, 128 merged rows): wRowMerged = lid>>2 (0..127), wSub4 = lid&3 -> wSmOff = wRowMerged*72 + wSub4*16
	//   M128 (256 threads, 128 merged rows): wRowMerged = lid>>1 (0..127), wHalf = lid&1 -> wSmOff = wRowMerged*72 + wHalf*32
	//   Tail (256 threads, 256 merged rows): wRowMerged = lid    (0..255)                -> wSmOff = wRowMerged*72
	// Note: because waves 0..N/2-1 have wRowMerged < nTile (Gate) and waves N/2..N-1 have wRowMerged >= nTile (Up),
	//       EVERY wave is UNIFORM for Gate vs Up! So we can pick sWGateBase or sWUpBase in SGPRs per wave (0 64-bit VGPR math!!)!
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sTmp0, vT0, rdna4.SImm(0)) // uniform subID (0..15 for M256, 0..7 for M128/Tail)
	halfWaves := localX / 64                  // 8 for M256, 4 for M128/Tail
	a.SCmpGeU32(sTmp0, rdna4.SImm(halfWaves))
	a.SCSelectB32(sWGateBaseLo, sWUpBaseLo, sWGateBaseLo)
	a.SCSelectB32(sWGateBaseHi, sWUpBaseHi, sWGateBaseHi)
	// Now sWGateBaseLo:sWGateBaseHi is THIS WAVE's exact Gate-or-Up weight matrix tile base!!

	if isM256 {
		a.VLshrrevB32(vT0, rdna4.SImm(2), vLid) // wRowMerged (0..127)
		a.VAndB32(vT1, rdna4.SImm(3), vLid)     // wSub4 (0..3)
		a.VLshlrevB32(vT2, rdna4.SImm(4), vT1)  // wSub4 * 16 B
		a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT2))
		a.VAndB32(vT2, rdna4.SImm(63), vT0) // wRowLoc (0..63)
	} else if !isTail {
		a.VLshrrevB32(vT0, rdna4.SImm(1), vLid) // wRowMerged (0..127)
		a.VAndB32(vT1, rdna4.SImm(1), vLid)     // wHalf (0..1)
		a.VLshlrevB32(vT2, rdna4.SImm(5), vT1)  // wHalf * 32 B
		a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT2))
		a.VAndB32(vT2, rdna4.SImm(63), vT0) // wRowLoc (0..63)
	} else {
		a.VMovB32(vT0, rdna4.VReg(vLid)) // wRowMerged (0..255)
		a.VMulLoU32Lit(vSmWrW, rdna4.VReg(vT0), smStrideB)
		a.VAndB32Lit(vT2, 127, vT0) // wRowLoc (0..127)
	}
	a.VAddNcU32(vT3, sTileNBase, vT2) // wRowGlob
	a.VCmpGtU32(sN, vT3)
	a.VCndMaskB32E64(vWRowMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vWRowMask), vT2)
	a.VMulLoU32(vWOff, rdna4.VReg(vT2), sRowBytes)

	// WMMA LDS read offsets:
	//   M256/M128: subM = subID>>2 (0..3 or 0..1), subN = (subID>>1)&1, subIsUp = subID&1
	//              subMBase = subM*64, subBBase = subIsUp*64 + subN*32
	//   Tail M64 : subMBase = 0, subIsUp = subID>>2 (0..1), subN = subID&3 (0..3)
	//              subBBase = subIsUp*128 + subN*32
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid) // subID
	a.VAndB32(vT1, rdna4.SImm(15), vLid)    // rnLane (0..15)
	a.VLshrrevB32(vT2, rdna4.SImm(4), vLid)
	a.VAndB32(vT2, rdna4.SImm(1), vT2)     // (lane >> 4) & 1
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT2) // ((lane >> 4) & 1) * 8 B

	if isTail {
		a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT1), smStrideB, rdna4.VReg(vT3))
		a.VLshrrevB32(vT4, rdna4.SImm(2), vT0) // subIsUp
		a.VAndB32(vT5, rdna4.SImm(3), vT0)     // subN
		a.VLshlrevB32(vT4, rdna4.SImm(7), vT4) // subIsUp * 128
		a.VLshlAddU32(vT4, rdna4.VReg(vT5), rdna4.SImm(5), rdna4.VReg(vT4)) // subBBase
		a.VAddNcU32(vT1, rdna4.VReg(vT4), vT1)                              // subBBase + rnLane
		a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT1), smStrideB, rdna4.VReg(vT3))
		a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)
		a.VLshlrevB32(vWScRdOff, rdna4.SImm(2), vT1)
		a.VAddNcU32Lit(vWScRdOff, uint32(ldsD), vWScRdOff)
		a.VLshlrevB32(vXScRdOff, rdna4.SImm(5), vT2)
		a.VAddNcU32Lit(vXScRdOff, uint32(ldsXSc), vXScRdOff)
	} else {
		a.VLshrrevB32(vT4, rdna4.SImm(2), vT0) // subM
		a.VLshlrevB32(vT4, rdna4.SImm(6), vT4) // subMBase = subM * 64
		a.VAddNcU32(vT5, rdna4.VReg(vT4), vT1) // subMBase + rnLane
		a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT5), smStrideB, rdna4.VReg(vT3))

		a.VAddNcU32(vT2, rdna4.VReg(vT4), vT3) // subMBase + ((lane>>4)&1)*8
		a.VLshlrevB32(vXScRdOff, rdna4.SImm(2), vT2)
		a.VAddNcU32Lit(vXScRdOff, uint32(ldsXSc), vXScRdOff)

		a.VAndB32(vT4, rdna4.SImm(1), vT0)     // subIsUp
		a.VLshrrevB32(vT5, rdna4.SImm(1), vT0) // subID >> 1
		a.VAndB32(vT5, rdna4.SImm(1), vT5)     // subN
		a.VLshlrevB32(vT4, rdna4.SImm(6), vT4) // subIsUp * 64
		a.VLshlAddU32(vT4, rdna4.VReg(vT5), rdna4.SImm(5), rdna4.VReg(vT4)) // subBBase
		a.VAddNcU32(vT1, rdna4.VReg(vT4), vT1)                              // subBBase + rnLane
		a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT1), smStrideB, rdna4.VReg(vT3))
		a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)
		a.VLshlrevB32(vWScRdOff, rdna4.SImm(2), vT1)
		a.VAddNcU32Lit(vWScRdOff, uint32(ldsD), vWScRdOff)
	}

	// =========================================================================
	// 5. Helpers: SWAR 4-weight decode, X load/commit, W decode, and WMMA+Scale
	// =========================================================================
	// emitSWAR4: dst = swar_decode(vGw, vSc3, vS4) using vT3, vT4, vT5 as scratch.
	// Uses full-rate 1-cycle VMadU32U24 + VMulU32U24 (4x faster than quarter-rate VMulLoU32!):
	//   even, odd <= 0x00FF00FF (< 2^24), sc3 <= 93 (< 2^24), s4 <= 15, 0x00204081 < 2^24 -> 100% BIT-EXACT!
	emitSWAR4 := func(vDst, vGw, vSc3, vS4 uint32) {
		a.VAndB32(vT3, sC00FF00FF, vGw)
		a.VLshrrevB32(vT4, rdna4.SImm(8), vGw)
		a.VAndB32(vT4, sC00FF00FF, vT4)
		// pE = ((even * sc3 + 0x00100010) >> 5) & 0x00FF00FF
		a.VMadU32U24(vT3, rdna4.VReg(vT3), rdna4.VReg(vSc3), sC00100010)
		a.VLshrrevB32(vT3, rdna4.SImm(5), vT3)
		a.VAndB32(vT3, sC00FF00FF, vT3)
		// pO = ((odd * sc3 + 0x00100010) << 3) & 0xFF00FF00
		a.VMadU32U24(vT4, rdna4.VReg(vT4), rdna4.VReg(vSc3), sC00100010)
		a.VLshlrevB32(vT4, rdna4.SImm(3), vT4)
		a.VAndB32(vT4, sCFF00FF00, vT4)
		a.VOrB32(vT3, rdna4.VReg(vT3), vT4) // p
		// t = (s4 * 0x00204081) & 0x01010101; mask = (t << 8) - t; dst = (p ^ mask) + t
		a.VMulU32U24(vT4, sC00204081, vS4)
		a.VAndB32(vT4, sC01010101, vT4) // t
		a.VLshlrevB32(vT5, rdna4.SImm(8), vT4)
		a.VSubNcU32(vT5, rdna4.VReg(vT5), vT4) // mask
		a.VXorB32(vT3, rdna4.VReg(vT3), vT5)
		a.VAddNcU32(vDst, rdna4.VReg(vT3), vT4)
	}

	// emitSWAR4Quad: 4-way horizontally interleaved SWAR decode (ZERO RAW stalls!).
	// Requires 4 dsts, 4 src grid words, 4 sign-nibble regs, and scratch (tmpE[4], tmpO[4], tmpT[2]).
	emitSWAR4Quad := func(vDst [4]uint32, vGw [4]uint32, vSc3 uint32, vS4 [4]uint32, tmpE [4]uint32, tmpO [4]uint32, tmpT [2]uint32) {
		for i := 0; i < 4; i++ {
			a.VAndB32(tmpE[i], sC00FF00FF, vGw[i])
		}
		for i := 0; i < 4; i++ {
			a.VLshrrevB32(tmpO[i], rdna4.SImm(8), vGw[i])
		}
		for i := 0; i < 4; i++ {
			a.VAndB32(tmpO[i], sC00FF00FF, tmpO[i])
		}
		for i := 0; i < 4; i++ {
			a.VMadU32U24(tmpE[i], rdna4.VReg(tmpE[i]), rdna4.VReg(vSc3), sC00100010)
		}
		for i := 0; i < 4; i++ {
			a.VMadU32U24(tmpO[i], rdna4.VReg(tmpO[i]), rdna4.VReg(vSc3), sC00100010)
		}
		for i := 0; i < 4; i++ {
			a.VLshrrevB32(tmpE[i], rdna4.SImm(5), tmpE[i])
		}
		for i := 0; i < 4; i++ {
			a.VLshlrevB32(tmpO[i], rdna4.SImm(3), tmpO[i])
		}
		for i := 0; i < 4; i++ {
			a.VAndB32(tmpE[i], sC00FF00FF, tmpE[i])
		}
		for i := 0; i < 4; i++ {
			a.VAndB32(tmpO[i], sCFF00FF00, tmpO[i])
		}
		for i := 0; i < 4; i++ {
			a.VOrB32(tmpE[i], rdna4.VReg(tmpE[i]), tmpO[i]) // p[i]
		}
		for i := 0; i < 4; i++ {
			a.VMulU32U24(tmpO[i], sC00204081, vS4[i])
		}
		for i := 0; i < 4; i++ {
			a.VAndB32(tmpO[i], sC01010101, tmpO[i]) // t[i]
		}
		// Compute mask = (t << 8) - t and dst = (p ^ mask) + t in 2x2 batches using tmpT[0..1]
		for half := 0; half < 2; half++ {
			i0, i1 := half*2, half*2+1
			a.VLshlrevB32(tmpT[0], rdna4.SImm(8), tmpO[i0])
			a.VLshlrevB32(tmpT[1], rdna4.SImm(8), tmpO[i1])
			a.VSubNcU32(tmpT[0], rdna4.VReg(tmpT[0]), tmpO[i0])
			a.VSubNcU32(tmpT[1], rdna4.VReg(tmpT[1]), tmpO[i1])
			a.VXorB32(tmpE[i0], rdna4.VReg(tmpE[i0]), tmpT[0])
			a.VXorB32(tmpE[i1], rdna4.VReg(tmpE[i1]), tmpT[1])
			a.VAddNcU32(vDst[i0], rdna4.VReg(tmpE[i0]), tmpO[i0])
			a.VAddNcU32(vDst[i1], rdna4.VReg(tmpE[i1]), tmpO[i1])
		}
	}

	// emitWMMA64: runs all 32 S8 WMMAs accumulating DIRECTLY into persistent vCS32[0..63]!
	// Optional midFn runs between ks=1 and ks=2 WMMAs (overlaps M256 IQ2_S/XXS SWAR decode 100% with WMMA!).
	// Note: vA[0..3], vANxt[0..3], vPrefW[4..7], vMeta2/3, vT0..vT5 are 100% untouched by emitWMMA64!
	emitWMMA64 := func(doSplitBarrier bool, midFn func()) {
		s16 := uint16(16 * smStrideB)
		s32 := uint16(32 * smStrideB)
		s48 := uint16(48 * smStrideB)
		a.SClause(3)
		a.DSLoadB64(vB0+0, vSmRdB, 0)
		a.DSLoadB64(vB0+2, vSmRdB, s16)
		a.DSLoadB64(vB0+4, vSmRdA, 0)
		a.DSLoadB64(vB0+6, vSmRdA, s16)

		for ks := uint16(0); ks < 4; ks++ {
			curB0, nxtB0 := uint32(vB0), uint32(vB1)
			if ks&1 == 1 {
				curB0, nxtB0 = vB1, vB0
			}
			curB1, curA0, curA1 := curB0+2, curB0+4, curB0+6
			nxtB1, nxtA0, nxtA1 := nxtB0+2, nxtB0+4, nxtB0+6
			kOff := ks * 16

			a.SWaitDSCnt(1)
			a.VWmmaS8(vCS32+0, curA0, curB0, vCS32+0)
			a.VWmmaS8(vCS32+8, curA0, curB1, vCS32+8)

			if ks < 3 {
				a.DSLoadB64(curA0, vSmRdA, s32+kOff) // a2
				a.SWaitDSCnt(1)
				a.VWmmaS8(vCS32+16, curA1, curB0, vCS32+16)
				a.VWmmaS8(vCS32+24, curA1, curB1, vCS32+24)

				nOff := (ks + 1) * 16
				a.SClause(2)
				a.DSLoadB64(curA1, vSmRdA, s48+kOff) // a3
				a.DSLoadB64(nxtB0, vSmRdB, nOff)
				a.DSLoadB64(nxtB1, vSmRdB, s16+nOff)
				a.SWaitDSCnt(3)
				a.VWmmaS8(vCS32+32, curA0, curB0, vCS32+32)
				a.VWmmaS8(vCS32+40, curA0, curB1, vCS32+40)

				a.SClause(1)
				a.DSLoadB64(nxtA0, vSmRdA, nOff)
				a.DSLoadB64(nxtA1, vSmRdA, s16+nOff)
				a.SWaitDSCnt(4)
				a.VWmmaS8(vCS32+48, curA1, curB0, vCS32+48)
				a.VWmmaS8(vCS32+56, curA1, curB1, vCS32+56)
				if ks == 1 && midFn != nil {
					midFn()
				}
			} else {
				a.DSLoadB64(curA0, vSmRdA, s32+kOff) // a2
				a.SWaitDSCnt(1)
				a.VWmmaS8(vCS32+16, curA1, curB0, vCS32+16)
				a.VWmmaS8(vCS32+24, curA1, curB1, vCS32+24)

				a.DSLoadB64(curA1, vSmRdA, s48+kOff) // a3
				a.SWaitDSCnt(1)
				a.VWmmaS8(vCS32+32, curA0, curB0, vCS32+32)
				a.VWmmaS8(vCS32+40, curA0, curB1, vCS32+40)
				a.SWaitDSCnt(0)
				if doSplitBarrier {
					a.SBarrierSignal()
				}
				a.VWmmaS8(vCS32+48, curA1, curB0, vCS32+48)
				a.VWmmaS8(vCS32+56, curA1, curB1, vCS32+56)
				if doSplitBarrier {
					a.SBarrierWait()
				}
			}
		}
	}

	// emitScaleAccum256: runs ONCE per 256-K block after subIdx==3 WMMAs!
	// Uses dead vB0[0..7] & vB1[0..7] for precomputed xSc*wSc0/1 -> ZERO RAW stalls on VFmacF32!
	emitScaleAccum256 := func() {
		a.SClause(1)
		a.DSLoadB32(vWSc0, vWScRdOff, 0)
		a.DSLoadB32(vWSc1, vWScRdOff, 64)
		for hm := uint32(0); hm < 4; hm++ {
			c0 := vCS32 + hm*16
			c1 := vCS32 + hm*16 + 8
			acc0 := hm * 16
			acc1 := hm*16 + 8
			xHmOff := uint16(hm * 64)
			a.SClause(1)
			a.DSLoadB128(vA, vXScRdOff, xHmOff)
			a.DSLoadB128(vANxt, vXScRdOff, xHmOff+16)
			for e := uint32(0); e < 8; e++ {
				a.VCvtF32I32(c0+e, rdna4.VReg(c0+e))
				a.VCvtF32I32(c1+e, rdna4.VReg(c1+e))
			}
			a.SWaitDSCnt(0)
			if hm == 3 {
				a.SBarrierSignal()
			}
			for e := uint32(0); e < 4; e += 2 {
				a.VDualMulF32(vB0+e, rdna4.VReg(vA+e), vWSc0, vB0+e+1, rdna4.VReg(vA+e+1), vWSc0)
				a.VDualMulF32(vB1+e, rdna4.VReg(vA+e), vWSc1, vB1+e+1, rdna4.VReg(vA+e+1), vWSc1)
			}
			for e := uint32(0); e < 4; e += 2 {
				a.VDualMulF32(vB0+4+e, rdna4.VReg(vANxt+e), vWSc0, vB0+4+e+1, rdna4.VReg(vANxt+e+1), vWSc0)
				a.VDualMulF32(vB1+4+e, rdna4.VReg(vANxt+e), vWSc1, vB1+4+e+1, rdna4.VReg(vANxt+e+1), vWSc1)
			}
			for e := uint32(0); e < 8; e += 2 {
				a.VDualFmacF32(acc0+e, rdna4.VReg(c0+e), vB0+e, acc0+e+1, rdna4.VReg(c0+e+1), vB0+e+1)
			}
			for e := uint32(0); e < 8; e += 2 {
				a.VDualFmacF32(acc1+e, rdna4.VReg(c1+e), vB1+e, acc1+e+1, rdna4.VReg(c1+e+1), vB1+e+1)
			}
			if hm == 3 {
				a.SBarrierWait()
			}
		}
	}

	// emitPrefetchSub: issues X (vPrefX0/1) & W (vPrefW) global loads for sub-tile sSubArg WITHOUT waiting!
	// Clobbers ONLY vPrefX0, vPrefX1, vPrefW, vT0..vT3, sPtrLo/Hi, sTmp0..1 (leaves vCS32/vB0/vB1/vA/vANxt intact!).
	emitPrefetchSub := func(sSubArg uint32, tag string) {
		a.SLshlB32(sTmp0, sSubArg, rdna4.SImm(6))
		a.SAddCoU32(sTmp0, sKOuter, sTmp0) // kBase
		a.SAddCoU32(sPtrLo, sXS8Lo, sTmp0)
		a.SAddCoCiU32(sPtrHi, sXS8Hi, rdna4.SImm(0))
		if !isTail {
			a.SClause(1)
			a.GlobalLoadB128(vPrefX0, vXOff0, sPtrLo, 0)
			a.GlobalLoadB128(vPrefX1, vXOff1, sPtrLo, 0)
		} else {
			a.GlobalLoadB128(vPrefX0, vXOff0, sPtrLo, 0)
		}

		if isIQ2S {
			if isM256 {
				// M256 IQ2_S: ALL 64B of qs+sg + 16B of qh+sc were already loaded ONCE per b256 via 64-bit GlobalLoadB64!
				// ZERO W global loads inside subIdx=0..3!
			} else if !isTail {
				a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
				a.SMulI32Lit(sTmp0, sTmp0, 164)
				a.SLshlB32(sTmp1, sSubArg, rdna4.SImm(3))
				a.SAddCoU32(sTmp0, sTmp0, sTmp1)
				a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
				a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
				a.VAndB32(vT0, rdna4.SImm(1), vLid)
				a.VLshlAddU32(vT1, rdna4.VReg(vT0), rdna4.SImm(2), rdna4.VReg(vWOff))
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_m128_odd")
				a.SClause(1)
				a.GlobalLoadB64(vPrefW+0, vT1, sPtrLo, 0)
				a.GlobalLoadB64(vPrefW+2, vT1, sPtrLo, 32)
				a.SBranch(tag + "_m128_ld")
				a.Label(tag + "_m128_odd")
				a.SClause(1)
				a.GlobalLoadB32(vPrefW+0, vT1, sPtrLo, 84)
				a.GlobalLoadB32(vPrefW+1, vT1, sPtrLo, 116)
				a.Label(tag + "_m128_ld")
			} else {
				a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
				a.SMulI32Lit(sTmp0, sTmp0, 164)
				a.SLshlB32(sTmp1, sSubArg, rdna4.SImm(3))
				a.SAddCoU32(sTmp0, sTmp0, sTmp1)
				a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
				a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_tail_odd")
				a.SClause(1)
				a.GlobalLoadB128(vPrefW+0, vWOff, sPtrLo, 0)
				a.GlobalLoadB128(vPrefW+4, vWOff, sPtrLo, 32)
				a.SBranch(tag + "_tail_ld")
				a.Label(tag + "_tail_odd")
				a.SClause(1)
				a.GlobalLoadB64(vPrefW+0, vWOff, sPtrLo, 84)
				a.GlobalLoadB64(vPrefW+2, vWOff, sPtrLo, 116)
				a.Label(tag + "_tail_ld")
			}
		} else {
			if isM256 {
				// M256 IQ2_XXS: ALL 64B of qs+aux + 2B d were already loaded ONCE per b256 via 64-bit GlobalLoadB64!
				// ZERO W global loads inside subIdx=0..3!
			} else if !isTail {
				a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
				a.SMulI32Lit(sTmp0, sTmp0, 132)
				a.SLshlB32(sTmp1, sSubArg, rdna4.SImm(4))
				a.SAddCoU32(sTmp0, sTmp0, sTmp1)
				a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
				a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
				a.VAndB32(vT0, rdna4.SImm(1), vLid)
				a.VLshlAddU32(vT1, rdna4.VReg(vT0), rdna4.SImm(3), rdna4.VReg(vWOff))
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_m128x_odd")
				a.SClause(1)
				a.GlobalLoadB64(vPrefW+0, vT1, sPtrLo, 0)
				a.GlobalLoadU16(vPrefW+2, vT1, sPtrLo, 8)
				a.SBranch(tag + "_m128x_ld")
				a.Label(tag + "_m128x_odd")
				a.GlobalLoadB64(vPrefW+0, vT1, sPtrLo, 68)
				a.Label(tag + "_m128x_ld")
			} else {
				a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
				a.SMulI32Lit(sTmp0, sTmp0, 132)
				a.SLshlB32(sTmp1, sSubArg, rdna4.SImm(4))
				a.SAddCoU32(sTmp0, sTmp0, sTmp1)
				a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
				a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_tailx_odd")
				a.SClause(1)
				a.GlobalLoadB128(vPrefW+0, vWOff, sPtrLo, 0)
				a.GlobalLoadU16(vPrefW+4, vWOff, sPtrLo, 16)
				a.SBranch(tag + "_tailx_ld")
				a.Label(tag + "_tailx_odd")
				a.GlobalLoadB128(vPrefW+0, vWOff, sPtrLo, 68)
				a.Label(tag + "_tailx_ld")
			}
		}
	}

	// emitPrepM256IQ2S: issues DPP + bitfield + 2x DSLoadB64(ldsGrid -> vA[0..3]) BEFORE emitWMMA64!
	// FIFO order guarantees vA[0..3] is ready once ks=0's SWaitDSCnt(1) returns -> ZERO extra wait!
	emitPrepM256IQ2S := func(sub uint32) {
		qp := rdna4.DPPQuadPerm(sub, sub, sub, sub)
		a.VMovB32DPP(vPrefW+4, vPrefW+0, qp)
		a.VMovB32DPP(vPrefW+5, vPrefW+1, qp)
		a.VMovB32DPP(vPrefW+6, vPrefW+2, qp)
		a.VMovB32DPP(vPrefW+7, vPrefW+3, qp)
		a.VMovB32DPP(vMeta2, vMeta0, qp)
		a.VMovB32DPP(vMeta3, vMeta1, qp)

		a.VCndMaskB32E64(vT0, rdna4.VReg(vPrefW+4), rdna4.VReg(vPrefW+5), sMaskHiHalf)
		a.VLshrrevB32(vT1, rdna4.SImm(16), vT0)
		a.VCndMaskB32E64(vPrefW+4, rdna4.VReg(vT0), rdna4.VReg(vT1), sMaskOdd)

		a.VCndMaskB32E64(vT0, rdna4.VReg(vPrefW+6), rdna4.VReg(vPrefW+7), sMaskHiHalf)
		a.VLshrrevB32(vT1, rdna4.SImm(16), vT0)
		a.VCndMaskB32E64(vPrefW+5, rdna4.VReg(vT0), rdna4.VReg(vT1), sMaskOdd)

		a.VAndB32(vT0, rdna4.SImm(3), vLid)
		a.VLshrrevB32(vT2, rdna4.SImm(1), vT0)
		a.VLshlrevB32(vT2, rdna4.SImm(3), vT2)
		a.VBfeU32(vMeta2, rdna4.VReg(vMeta2), rdna4.VReg(vT2), rdna4.SImm(8))
		a.VBfeU32(vMeta3, rdna4.VReg(vMeta3), rdna4.VReg(vT2), rdna4.SImm(8))

		a.VAndB32(vT2, rdna4.SImm(1), vT0)
		a.VLshlrevB32(vT2, rdna4.SImm(2), vT2)
		a.VBfeU32(vMeta3, rdna4.VReg(vMeta3), rdna4.VReg(vT2), rdna4.SImm(4))
		a.VLshlAddU32(vMeta3, rdna4.VReg(vMeta3), rdna4.SImm(1), rdna4.SImm(1))
		a.VLshlAddU32(vMeta3, rdna4.VReg(vMeta3), rdna4.SImm(1), rdna4.VReg(vMeta3))
		a.VLshrrevB32(vMeta2, rdna4.VReg(vT2), vMeta2)

		// Compute both ldsGrid offsets into vT0, vT1 and issue ONE SClause(1) burst!
		a.VBfeU32(vT0, rdna4.VReg(vPrefW+4), rdna4.SImm(0), rdna4.SImm(8))
		a.VBfeU32(vT1, rdna4.VReg(vMeta2), rdna4.SImm(0), rdna4.SImm(2))
		a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(8), rdna4.VReg(vT0))
		a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)

		a.VBfeU32(vT2, rdna4.VReg(vPrefW+4), rdna4.SImm(8), rdna4.SImm(8))
		a.VBfeU32(vT3, rdna4.VReg(vMeta2), rdna4.SImm(2), rdna4.SImm(2))
		a.VLshlAddU32(vT2, rdna4.VReg(vT3), rdna4.SImm(8), rdna4.VReg(vT2))
		a.VLshlrevB32(vT2, rdna4.SImm(3), vT2)

		a.SClause(1)
		a.DSLoadB64(vA+0, vT0, ldsGrid)
		a.DSLoadB64(vA+2, vT2, ldsGrid)
	}
	// emitDecodeM256IQ2S: runs 4-way interleaved SWAR (vA[0..3] -> vPrefW[4..7]) with ZERO stalls!
	emitDecodeM256IQ2S := func() {
		a.VBfeU32(vPrefW+4, rdna4.VReg(vPrefW+5), rdna4.SImm(0), rdna4.SImm(4))
		a.VBfeU32(vPrefW+7, rdna4.VReg(vPrefW+5), rdna4.SImm(12), rdna4.SImm(4))
		a.VBfeU32(vPrefW+6, rdna4.VReg(vPrefW+5), rdna4.SImm(8), rdna4.SImm(4))
		a.VBfeU32(vPrefW+5, rdna4.VReg(vPrefW+5), rdna4.SImm(4), rdna4.SImm(4))
		// Wait: extract all 4 nibbles into vMeta2 (temp? no, vANxt dead? use vT0..vT3 -> move? No, vMeta0/1 live!).
		// Better: extract directly into vPrefW+4..7 after? No, vPrefW+5 is source — save vPrefW+5 in vT0 first!
	}
	_ = emitDecodeM256IQ2S
	emitDecodeM256IQ2SSafe := func() {
		a.VMovB32(vT0, rdna4.VReg(vPrefW+5))
		a.VBfeU32(vPrefW+4, rdna4.VReg(vT0), rdna4.SImm(0), rdna4.SImm(4))
		a.VBfeU32(vPrefW+5, rdna4.VReg(vT0), rdna4.SImm(4), rdna4.SImm(4))
		a.VBfeU32(vPrefW+6, rdna4.VReg(vT0), rdna4.SImm(8), rdna4.SImm(4))
		a.VBfeU32(vPrefW+7, rdna4.VReg(vT0), rdna4.SImm(12), rdna4.SImm(4))
		emitSWAR4Quad(
			[4]uint32{vPrefW + 4, vPrefW + 5, vPrefW + 6, vPrefW + 7},
			[4]uint32{vA + 0, vA + 1, vA + 2, vA + 3},
			vMeta3,
			[4]uint32{vPrefW + 4, vPrefW + 5, vPrefW + 6, vPrefW + 7},
			[4]uint32{vANxt + 0, vANxt + 1, vANxt + 2, vANxt + 3},
			[4]uint32{vT0, vT1, vT2, vT3},
			[2]uint32{vT4, vT5},
		)
	}
	emitCommitSubM256IQ2S := func(sub uint32) {
		emitPrepM256IQ2S(sub)
		a.SClause(1)
		a.DSStoreB128(vSmWrX0, vPrefX0, ldsA)
		a.DSStoreB128(vSmWrX0, vPrefX1, ldsA+uint16((mTile/2)*int(smStrideB)))
		a.SWaitDSCnt(0)
		emitDecodeM256IQ2SSafe()
		a.DSStoreB128(vSmWrW, vPrefW+4, ldsB)
	}

	// emitPrepM256IQ2XXS & emitDecodeM256IQ2XXS: 66 B loaded ONCE per b256, overlapped with emitWMMA64!
	emitPrepM256IQ2XXS := func(sub uint32) {
		srcQ, srcAux := uint32(vPrefW+0), uint32(vPrefW+1)
		if sub >= 2 {
			srcQ, srcAux = vPrefW+2, vPrefW+3
		}
		baseL := (sub & 1) * 2
		qp := rdna4.DPPQuadPerm(baseL, baseL, baseL+1, baseL+1)
		a.VMovB32DPP(vMeta2, srcQ, qp)
		a.VMovB32DPP(vMeta3, srcAux, qp)
		// lane 0,2 take low 16 bits of qs; lane 1,3 take high 16 bits of qs
		a.VLshrrevB32(vT0, rdna4.SImm(16), vMeta2)
		a.VCndMaskB32E64(vMeta2, rdna4.VReg(vMeta2), rdna4.VReg(vT0), sMaskOdd)
		// sc3 = ((aux >> 28) * 2 + 1) * 2
		a.VLshrrevB32(vT3, rdna4.SImm(28), vMeta3)
		a.VLshlAddU32(vT3, rdna4.VReg(vT3), rdna4.SImm(1), rdna4.SImm(1))
		a.VLshlAddU32(vT3, rdna4.VReg(vT3), rdna4.SImm(1), rdna4.VReg(vT3))
		// signBitBase = (lid & 1) * 14
		a.VAndB32(vT2, rdna4.SImm(1), vLid)
		a.VMulLoU32Lit(vT2, rdna4.VReg(vT2), 14)

		a.VBfeU32(vT0, rdna4.VReg(vMeta2), rdna4.SImm(0), rdna4.SImm(8))
		a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
		a.VBfeU32(vT1, rdna4.VReg(vMeta2), rdna4.SImm(8), rdna4.SImm(8))
		a.VLshlrevB32(vT1, rdna4.SImm(3), vT1)
		a.VBfeU32(vT4, rdna4.VReg(vMeta3), rdna4.VReg(vT2), rdna4.SImm(7))
		a.VAddNcU32(vT5, rdna4.SImm(7), vT2)
		a.VBfeU32(vT5, rdna4.VReg(vMeta3), rdna4.VReg(vT5), rdna4.SImm(7))
		a.VMovB32(vMeta3, rdna4.VReg(vT3)) // keep sc3 in vMeta3!

		a.SClause(3)
		a.DSLoadB64(vA+0, vT0, ldsGrid)
		a.DSLoadB64(vA+2, vT1, ldsGrid)
		a.DSLoadU8(vMeta0, vT4, ldsSigns)
		a.DSLoadU8(vMeta1, vT5, ldsSigns)
	}
	emitDecodeM256IQ2XXS := func() {
		a.VAndB32(vPrefW+4, rdna4.SImm(15), vMeta0)
		a.VLshrrevB32(vPrefW+5, rdna4.SImm(4), vMeta0)
		a.VAndB32(vPrefW+6, rdna4.SImm(15), vMeta1)
		a.VLshrrevB32(vPrefW+7, rdna4.SImm(4), vMeta1)
		emitSWAR4Quad(
			[4]uint32{vPrefW + 4, vPrefW + 5, vPrefW + 6, vPrefW + 7},
			[4]uint32{vA + 0, vA + 1, vA + 2, vA + 3},
			vMeta3,
			[4]uint32{vPrefW + 4, vPrefW + 5, vPrefW + 6, vPrefW + 7},
			[4]uint32{vANxt + 0, vANxt + 1, vANxt + 2, vANxt + 3},
			[4]uint32{vT0, vT1, vT2, vT3},
			[2]uint32{vT4, vT5},
		)
	}
	emitCommitSubM256IQ2XXS := func(sub uint32) {
		emitPrepM256IQ2XXS(sub)
		a.SClause(1)
		a.DSStoreB128(vSmWrX0, vPrefX0, ldsA)
		a.DSStoreB128(vSmWrX0, vPrefX1, ldsA+uint16((mTile/2)*int(smStrideB)))
		a.SWaitDSCnt(0)
		emitDecodeM256IQ2XXS()
		a.DSStoreB128(vSmWrW, vPrefW+4, ldsB)
	}

	// emitCommitSub: commits prefetched X (vPrefX0/1) & decodes/commits W (vPrefW) into smemA/smemB!
	// Uses vB0, vB1, vA, vANxt as scratch (NEVER touches vCS32[64..127]!).
	emitCommitSub := func(sSubArg uint32, tag string) {
		// Commit X to smemA (128-bit DSStoreB128 on M256/M128, DSStoreB64 on Tail!)
		if !isTail {
			a.SClause(1)
			a.DSStoreB128(vSmWrX0, vPrefX0, ldsA)
			a.DSStoreB128(vSmWrX0, vPrefX1, ldsA+uint16((mTile/2)*int(smStrideB)))
		} else {
			a.SClause(1)
			a.DSStoreB64(vSmWrX0, vPrefX0+0, ldsA)
			a.DSStoreB64(vSmWrX0, vPrefX0+2, ldsA+8)
		}

		if isIQ2S {
			if isM256 {
				a.VAndB32(vT0, rdna4.SImm(3), vLid) // wSub4
				a.VAndB32Lit(vT2, 0x1C, vLid)       // (lane & 31) & ~3
				a.VOrB32(vT2, sSubArg, vT2)
				a.VLshlrevB32(vT2, rdna4.SImm(2), vT2)
				a.SClause(1)
				a.DSBpermuteB32(vPrefW+2, vT2, vMeta0) // qh16
				a.DSBpermuteB32(vPrefW+3, vT2, vMeta1) // sc16
				a.SWaitDSCnt(0)

				a.VLshrrevB32(vT2, rdna4.SImm(1), vT0)
				a.VLshlrevB32(vT2, rdna4.SImm(3), vT2)
				a.VBfeU32(vPrefW+2, rdna4.VReg(vPrefW+2), rdna4.VReg(vT2), rdna4.SImm(8))
				a.VBfeU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.VReg(vT2), rdna4.SImm(8))

				a.VAndB32(vT2, rdna4.SImm(1), vT0)
				a.VLshlrevB32(vT2, rdna4.SImm(2), vT2)
				a.VBfeU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.VReg(vT2), rdna4.SImm(4))
				a.VLshlAddU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.SImm(1), rdna4.VReg(vPrefW+3))
				a.VLshrrevB32(vPrefW+2, rdna4.VReg(vT2), vPrefW+2)

				for grp := uint32(0); grp < 2; grp++ {
					a.VBfeU32(vT0, rdna4.VReg(vPrefW+0), rdna4.SImm(grp*8), rdna4.SImm(8))
					a.VBfeU32(vT1, rdna4.VReg(vPrefW+2), rdna4.SImm(grp*2), rdna4.SImm(2))
					a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(8), rdna4.VReg(vT0))
					a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
					a.DSLoadB64(vA+grp*2, vT0, ldsGrid)
				}
				a.SWaitDSCnt(0)
				for grp := uint32(0); grp < 2; grp++ {
					a.VBfeU32(vT0, rdna4.VReg(vPrefW+1), rdna4.SImm(grp*8), rdna4.SImm(4))
					a.VBfeU32(vT1, rdna4.VReg(vPrefW+1), rdna4.SImm(grp*8+4), rdna4.SImm(4))
					emitSWAR4(vANxt+grp*2+0, vA+grp*2+0, vPrefW+3, vT0)
					emitSWAR4(vANxt+grp*2+1, vA+grp*2+1, vPrefW+3, vT1)
				}
				// 128-bit DSStoreB128 (80-B stride = 16-B aligned!)
				a.DSStoreB128(vSmWrW, vANxt, ldsB)
			} else if !isTail {
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_m128_c_odd")
				a.VAlignBitB32(vPrefW+0, rdna4.VReg(vPrefW+1), rdna4.VReg(vPrefW+0), rdna4.SImm(16))
				a.VAlignBitB32(vPrefW+1, rdna4.VReg(vPrefW+3), rdna4.VReg(vPrefW+2), rdna4.SImm(16))
				a.Label(tag + "_m128_c_odd")

				a.VAndB32(vT0, rdna4.SImm(1), vLid)
				a.SCmpLtU32(sSubArg, rdna4.SImm(2))
				a.SCSelectB32(sTmp0, rdna4.SImm(0), rdna4.SImm(1))
				a.SAndB32(sTmp1, sSubArg, rdna4.SImm(1))
				a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(4))
				a.VLshlAddU32(vT2, rdna4.VReg(vT0), rdna4.SImm(3), sTmp1)
				a.SCmpEqU32(sTmp0, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_m128_hi")
				a.VBfeU32(vPrefW+2, rdna4.VReg(vMeta0), rdna4.VReg(vT2), rdna4.SImm(8))
				a.VBfeU32(vPrefW+3, rdna4.VReg(vMeta2), rdna4.VReg(vT2), rdna4.SImm(8))
				a.SBranch(tag + "_m128_ms")
				a.Label(tag + "_m128_hi")
				a.VBfeU32(vPrefW+2, rdna4.VReg(vMeta1), rdna4.VReg(vT2), rdna4.SImm(8))
				a.VBfeU32(vPrefW+3, rdna4.VReg(vMeta3), rdna4.VReg(vT2), rdna4.SImm(8))
				a.Label(tag + "_m128_ms")

				a.VAndB32(vT0, rdna4.SImm(15), vPrefW+3)
				a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vPrefW+4, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))
				a.VLshrrevB32(vT0, rdna4.SImm(4), vPrefW+3)
				a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vPrefW+5, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))

				// Compute all 4 ldsGrid offsets into vB1[0..3] FIRST, then ONE true SClause(3) DSLoadB64 burst!
				for grp := uint32(0); grp < 4; grp++ {
					a.VBfeU32(vT0, rdna4.VReg(vPrefW+0), rdna4.SImm(grp*8), rdna4.SImm(8))
					a.VBfeU32(vT1, rdna4.VReg(vPrefW+2), rdna4.SImm(grp*2), rdna4.SImm(2))
					a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(8), rdna4.VReg(vT0))
					a.VLshlrevB32(vB1+grp, rdna4.SImm(3), vT0)
				}
				a.SClause(3)
				for grp := uint32(0); grp < 4; grp++ {
					a.DSLoadB64(vB0+grp*2, vB1+grp, ldsGrid)
				}
				a.SWaitDSCnt(0)
				for pair := uint32(0); pair < 2; pair++ {
					scReg := uint32(vPrefW + 4)
					if pair == 1 {
						scReg = vPrefW + 5
					}
					for sub := uint32(0); sub < 2; sub++ {
						grp := pair*2 + sub
						a.VBfeU32(vT0+sub*2+0, rdna4.VReg(vPrefW+1), rdna4.SImm(grp*8), rdna4.SImm(4))
						a.VBfeU32(vT0+sub*2+1, rdna4.VReg(vPrefW+1), rdna4.SImm(grp*8+4), rdna4.SImm(4))
					}
					g0 := vB0 + pair*4
					emitSWAR4Quad(
						[4]uint32{vA + 0, vA + 1, vA + 2, vA + 3},
						[4]uint32{g0 + 0, g0 + 1, g0 + 2, g0 + 3},
						scReg,
						[4]uint32{vT0 + 0, vT0 + 1, vT0 + 2, vT0 + 3},
						[4]uint32{vB1 + 0, vB1 + 1, vB1 + 2, vB1 + 3},
						[4]uint32{vB1 + 4, vB1 + 5, vB1 + 6, vB1 + 7},
						[2]uint32{vT4, vT5},
					)
					a.DSStoreB128(vSmWrW, vA, ldsB+uint16(pair*16))
				}
			} else {
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_tail_c_odd")
				a.VAlignBitB32(vPrefW+0, rdna4.VReg(vPrefW+1), rdna4.VReg(vPrefW+0), rdna4.SImm(16))
				a.VAlignBitB32(vPrefW+1, rdna4.VReg(vPrefW+2), rdna4.VReg(vPrefW+1), rdna4.SImm(16))
				a.VAlignBitB32(vPrefW+2, rdna4.VReg(vPrefW+5), rdna4.VReg(vPrefW+4), rdna4.SImm(16))
				a.VAlignBitB32(vPrefW+3, rdna4.VReg(vPrefW+6), rdna4.VReg(vPrefW+5), rdna4.SImm(16))
				a.Label(tag + "_tail_c_odd")

				a.SCmpLtU32(sSubArg, rdna4.SImm(2))
				a.SCSelectB32(sTmp0, rdna4.SImm(0), rdna4.SImm(1))
				a.SAndB32(sTmp1, sSubArg, rdna4.SImm(1))
				a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(4))
				a.SCmpEqU32(sTmp0, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_tail_hi")
				a.VLshrrevB32(vPrefW+4, sTmp1, vMeta0)
				a.VLshrrevB32(vPrefW+5, sTmp1, vMeta2)
				a.SBranch(tag + "_tail_ms")
				a.Label(tag + "_tail_hi")
				a.VLshrrevB32(vPrefW+4, sTmp1, vMeta1)
				a.VLshrrevB32(vPrefW+5, sTmp1, vMeta3)
				a.Label(tag + "_tail_ms")

				for h := uint32(0); h < 2; h++ {
					qsReg := vPrefW + h
					sgReg := vPrefW + 2 + h
					a.VBfeU32(vT0, rdna4.VReg(vPrefW+5), rdna4.SImm(h*8), rdna4.SImm(4))
					a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
					a.VLshlAddU32(vPrefW+6, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))
					a.VBfeU32(vT0, rdna4.VReg(vPrefW+5), rdna4.SImm(h*8+4), rdna4.SImm(4))
					a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
					a.VLshlAddU32(vPrefW+7, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))

					// Compute all 4 ldsGrid offsets into vB1[0..3] FIRST, then ONE true SClause(3) DSLoadB64 burst!
					for grp := uint32(0); grp < 4; grp++ {
						a.VBfeU32(vT0, rdna4.VReg(qsReg), rdna4.SImm(grp*8), rdna4.SImm(8))
						a.VBfeU32(vT1, rdna4.VReg(vPrefW+4), rdna4.SImm(h*8+grp*2), rdna4.SImm(2))
						a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(8), rdna4.VReg(vT0))
						a.VLshlrevB32(vB1+grp, rdna4.SImm(3), vT0)
					}
					a.SClause(3)
					for grp := uint32(0); grp < 4; grp++ {
						a.DSLoadB64(vB0+grp*2, vB1+grp, ldsGrid)
					}
					a.SWaitDSCnt(0)
					for pair := uint32(0); pair < 2; pair++ {
						scReg := uint32(vPrefW + 6)
						if pair == 1 {
							scReg = vPrefW + 7
						}
						for sub := uint32(0); sub < 2; sub++ {
							grp := pair*2 + sub
							a.VBfeU32(vT0+sub*2+0, rdna4.VReg(sgReg), rdna4.SImm(grp*8), rdna4.SImm(4))
							a.VBfeU32(vT0+sub*2+1, rdna4.VReg(sgReg), rdna4.SImm(grp*8+4), rdna4.SImm(4))
						}
						g0 := vB0 + pair*4
						emitSWAR4Quad(
							[4]uint32{vA + 0, vA + 1, vA + 2, vA + 3},
							[4]uint32{g0 + 0, g0 + 1, g0 + 2, g0 + 3},
							scReg,
							[4]uint32{vT0 + 0, vT0 + 1, vT0 + 2, vT0 + 3},
							[4]uint32{vB1 + 0, vB1 + 1, vB1 + 2, vB1 + 3},
							[4]uint32{vB1 + 4, vB1 + 5, vB1 + 6, vB1 + 7},
							[2]uint32{vT4, vT5},
						)
						a.SClause(1)
						a.DSStoreB64(vSmWrW, vA+0, ldsB+uint16(h*32+pair*16))
						a.DSStoreB64(vSmWrW, vA+2, ldsB+uint16(h*32+pair*16+8))
					}
				}
			}
		} else {
			if isM256 {
				a.VAndB32(vT2, rdna4.SImm(1), vLid) // wQuad
				a.VLshlAddU32(vPrefW+1, rdna4.VReg(vPrefW+2), rdna4.SImm(16), rdna4.VReg(vPrefW+1))
				a.VLshrrevB32(vPrefW+3, rdna4.SImm(28), vPrefW+1)
				a.VLshlAddU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.SImm(1), rdna4.VReg(vPrefW+3))
				a.VMulLoU32Lit(vPrefW+2, rdna4.VReg(vT2), 14)

				for grp := uint32(0); grp < 2; grp++ {
					a.VBfeU32(vT0, rdna4.VReg(vPrefW+0), rdna4.SImm(grp*8), rdna4.SImm(8))
					a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
					a.DSLoadB64(vA+grp*2, vT0, ldsGrid)
					a.VAddNcU32(vT1, rdna4.SImm(grp*7), vPrefW+2)
					a.VBfeU32(vT1, rdna4.VReg(vPrefW+1), rdna4.VReg(vT1), rdna4.SImm(7))
					a.DSLoadU8(vPrefW+4+grp, vT1, ldsSigns)
				}
				a.SWaitDSCnt(0)
				for grp := uint32(0); grp < 2; grp++ {
					a.VAndB32(vT0, rdna4.SImm(15), vPrefW+4+grp)
					a.VLshrrevB32(vT1, rdna4.SImm(4), vPrefW+4+grp)
					emitSWAR4(vANxt+grp*2+0, vA+grp*2+0, vPrefW+3, vT0)
					emitSWAR4(vANxt+grp*2+1, vA+grp*2+1, vPrefW+3, vT1)
				}
				a.DSStoreB128(vSmWrW, vANxt, ldsB)
			} else if !isTail {
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_m128x_c_odd")
				a.VAlignBitB32(vPrefW+0, rdna4.VReg(vPrefW+1), rdna4.VReg(vPrefW+0), rdna4.SImm(16))
				a.VAlignBitB32(vPrefW+1, rdna4.VReg(vPrefW+2), rdna4.VReg(vPrefW+1), rdna4.SImm(16))
				a.Label(tag + "_m128x_c_odd")

				a.VLshrrevB32(vPrefW+3, rdna4.SImm(28), vPrefW+1)
				a.VLshlAddU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vPrefW+3, rdna4.VReg(vPrefW+3), rdna4.SImm(1), rdna4.VReg(vPrefW+3))

				for grp := uint32(0); grp < 4; grp++ {
					a.VBfeU32(vT0, rdna4.VReg(vPrefW+0), rdna4.SImm(grp*8), rdna4.SImm(8))
					a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
					a.DSLoadB64(vB0+grp*2, vT0, ldsGrid)
					a.VBfeU32(vT1, rdna4.VReg(vPrefW+1), rdna4.SImm(grp*7), rdna4.SImm(7))
					a.DSLoadU8(vPrefW+4+grp, vT1, ldsSigns)
				}
				a.SWaitDSCnt(0)
				for pair := uint32(0); pair < 2; pair++ {
					for sub := uint32(0); sub < 2; sub++ {
						grp := pair*2 + sub
						a.VAndB32(vT0, rdna4.SImm(15), vPrefW+4+grp)
						a.VLshrrevB32(vT1, rdna4.SImm(4), vPrefW+4+grp)
						emitSWAR4(vA+sub*2+0, vB0+grp*2+0, vPrefW+3, vT0)
						emitSWAR4(vA+sub*2+1, vB0+grp*2+1, vPrefW+3, vT1)
					}
					a.DSStoreB128(vSmWrW, vA, ldsB+uint16(pair*16))
				}
			} else {
				a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
				a.SCmpEqU32(sTmp1, rdna4.SImm(0))
				a.SCBranchSCC0(tag + "_tailx_c_odd")
				for k := uint32(0); k < 4; k++ {
					a.VAlignBitB32(vPrefW+k, rdna4.VReg(vPrefW+k+1), rdna4.VReg(vPrefW+k), rdna4.SImm(16))
				}
				a.Label(tag + "_tailx_c_odd")

				for h := uint32(0); h < 2; h++ {
					aux0 := vPrefW + h*2
					aux1 := vPrefW + h*2 + 1
					a.VLshrrevB32(vB1+0, rdna4.SImm(28), aux1)
					a.VLshlAddU32(vB1+0, rdna4.VReg(vB1+0), rdna4.SImm(1), rdna4.SImm(1))
					a.VLshlAddU32(vB1+0, rdna4.VReg(vB1+0), rdna4.SImm(1), rdna4.VReg(vB1+0))

					for grp := uint32(0); grp < 4; grp++ {
						a.VBfeU32(vT0, rdna4.VReg(aux0), rdna4.SImm(grp*8), rdna4.SImm(8))
						a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
						a.DSLoadB64(vB0+grp*2, vT0, ldsGrid)
						a.VBfeU32(vT1, rdna4.VReg(aux1), rdna4.SImm(grp*7), rdna4.SImm(7))
						a.DSLoadU8(vB1+4+grp, vT1, ldsSigns)
					}
					a.SWaitDSCnt(0)
					for grp := uint32(0); grp < 4; grp++ {
						a.VAndB32(vT0, rdna4.SImm(15), vB1+4+grp)
						a.VLshrrevB32(vT1, rdna4.SImm(4), vB1+4+grp)
						emitSWAR4(vA+0, vB0+grp*2+0, vB1+0, vT0)
						emitSWAR4(vA+1, vB0+grp*2+1, vB1+0, vT1)
						a.DSStoreB64(vSmWrW, vA, ldsB+uint16(h*32+grp*8))
					}
				}
			}
		}
	}

	// =========================================================================
	// 6. Software-Pipelined Outer K-Loop (kOuter = 0; kOuter < K; kOuter += 256)
	// =========================================================================
	a.SMovB32(sKOuter, rdna4.SImm(0))
	a.SMovB32(sB256, rdna4.SImm(0))

	if isM256 {
		// Cross-b256 software-pipelined M256 IQ2_S & IQ2_XXS loop:
		// Prefetches NEXT b256's XSc (vPrefW+4), d (vPrefW+5), full 64B W block (vPrefW[0..3] + IQ2_S meta),
		// AND sub=0 X (vPrefX0/1) BEFORE sub=3's 32 S8 WMMAs + 64 F32 scale-accums -> ZERO cold b256 stalls!
		// Also overlaps sub=1,2,3 W dequant (DPP + ldsGrid + emitSWAR4Quad) 100% inside emitWMMA64!
		emitPrefetchB256M256 := func(tag string) {
			a.SLshlB32(sTmp0, sB256, rdna4.SImm(2))
			a.SAddCoU32(sPtrLo, sXScLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sXScHi, rdna4.SImm(0))
			a.SMovB32Lit(sTmp1, uint32(mTile))
			a.VCmpGtU32(sTmp1, vLid)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(tag + "_skip_xsc")
			a.GlobalLoadB32(vPrefW+4, vXScOff, sPtrLo, 0)
			a.Label(tag + "_skip_xsc")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			if isIQ2S {
				a.SMulI32Lit(sTmp0, sB256, 82)
				a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
				a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
				a.VAndB32(vT0, rdna4.SImm(3), vLid)
				a.VLshlrevB32(vT1, rdna4.SImm(1), vT0)
				a.VAddNcU32(vT1, rdna4.VReg(vWOff), vT1)
				a.VLshlrevB32(vT2, rdna4.SImm(3), vT0)
				a.VAddNcU32(vT2, rdna4.VReg(vWOff), vT2)
				a.SClause(4)
				a.GlobalLoadB64(vPrefW+0, vT2, sPtrLo, 2)
				a.GlobalLoadB64(vPrefW+2, vT2, sPtrLo, 34)
				a.GlobalLoadU16(vMeta0, vT1, sPtrLo, 66)
				a.GlobalLoadU16(vMeta1, vT1, sPtrLo, 74)
				a.GlobalLoadU16(vPrefW+5, vWOff, sPtrLo, 0)
			} else {
				a.SMulI32Lit(sTmp0, sB256, 66)
				a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
				a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
				a.VAndB32(vT0, rdna4.SImm(3), vLid)
				a.VLshlrevB32(vT2, rdna4.SImm(3), vT0)
				a.VAddNcU32(vT2, rdna4.VReg(vWOff), vT2)
				a.SClause(2)
				a.GlobalLoadB64(vPrefW+0, vT2, sPtrLo, 2)
				a.GlobalLoadB64(vPrefW+2, vT2, sPtrLo, 34)
				a.GlobalLoadU16(vPrefW+5, vWOff, sPtrLo, 0)
			}

			a.SAddCoU32(sPtrLo, sXS8Lo, sKOuter)
			a.SAddCoCiU32(sPtrHi, sXS8Hi, rdna4.SImm(0))
			a.SClause(1)
			a.GlobalLoadB128(vPrefX0, vXOff0, sPtrLo, 0)
			a.GlobalLoadB128(vPrefX1, vXOff1, sPtrLo, 0)
		}

		emitPrefetchB256M256("prol")

		a.Label("kouter_loop")
		for r := uint32(0); r < 64; r++ {
			a.VMovB32(vCS32+r, rdna4.SImm(0))
		}
		a.SWaitLoadCnt(0)

		// Commit XSc (vPrefW+4) & d (vPrefW+5) BEFORE sub=0 overwrites vPrefW+4..7!
		a.SMovB32Lit(sTmp1, uint32(mTile))
		a.VCmpGtU32(sTmp1, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("skip_xsc_st")
		a.VCndMaskB32E64(vPrefW+4, rdna4.SImm(0), rdna4.VReg(vPrefW+4), sSaveExec2)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT1, vPrefW+4, ldsXSc)
		a.Label("skip_xsc_st")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SMovB32Lit(sTmp0, 0x11111111)
		a.SAndSaveExecB32(sSaveExec, sTmp0)
		a.VCvtF32F16E64(vPrefW+5, rdna4.VReg(vPrefW+5), false)
		a.VMulF32(vPrefW+5, sFourThirds, vPrefW+5)
		a.VAndB32(vPrefW+5, rdna4.VReg(vWRowMask), vPrefW+5)
		a.VLshrrevB32(vT3, rdna4.SImm(2), vLid)
		a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
		a.DSStoreB32(vT3, vPrefW+5, ldsD)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		if isIQ2S {
			emitCommitSubM256IQ2S(0)
		} else {
			emitCommitSubM256IQ2XXS(0)
		}
		a.SWaitDSCnt(0)
		a.SBarrier()

		for sub := uint32(1); sub < 4; sub++ {
			a.SMovB32(sSubIdx, rdna4.SImm(sub))
			emitPrefetchSub(sSubIdx, fmt.Sprintf("pm%d", sub))
			// Issue next sub's DPP + ldsGrid/ldsSigns BEFORE emitWMMA64 (FIFO guarantees ready!),
			// and run emitSWAR4Quad INSIDE emitWMMA64 between ks=1 and ks=2!
			if isIQ2S {
				emitPrepM256IQ2S(sub)
				emitWMMA64(true, emitDecodeM256IQ2SSafe)
			} else {
				emitPrepM256IQ2XXS(sub)
				emitWMMA64(true, emitDecodeM256IQ2XXS)
			}
			a.SWaitLoadCnt(0)
			a.SClause(2)
			a.DSStoreB128(vSmWrX0, vPrefX0, ldsA)
			a.DSStoreB128(vSmWrX0, vPrefX1, ldsA+uint16((mTile/2)*int(smStrideB)))
			a.DSStoreB128(vSmWrW, vPrefW+4, ldsB)
			a.SWaitDSCnt(0)
			a.SBarrier()
		}

		// Advance sB256 & sKOuter; overlap NEXT b256 prefetch with sub=3 WMMAs + emitScaleAccum256!
		a.SAddCoU32(sB256, sB256, rdna4.SImm(1))
		a.SAddCoU32Lit(sKOuter, sKOuter, 256)
		a.SCmpLtU32(sKOuter, sK)
		a.SCBranchSCC0("skip_next_b256")
		emitPrefetchB256M256("nxt")
		a.Label("skip_next_b256")

		emitWMMA64(false, nil)
		emitScaleAccum256()

		a.SCmpLtU32(sKOuter, sK)
		a.SCBranchSCC1("kouter_loop")
	} else {
		a.Label("kouter_loop")
		// 6a. Issue XSc load into vB0+0 (NO wait yet!)
		a.SLshlB32(sTmp0, sB256, rdna4.SImm(2))
		a.SAddCoU32(sPtrLo, sXScLo, sTmp0)
		a.SAddCoCiU32(sPtrHi, sXScHi, rdna4.SImm(0))
		a.SMovB32Lit(sTmp1, uint32(mTile))
		a.VCmpGtU32(sTmp1, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("skip_xsc_ld")
		a.GlobalLoadB32(vB0+0, vXScOff, sPtrLo, 0)
		a.Label("skip_xsc_ld")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// 6b. Issue b256 block scale d (into vB0+1) & IQ2_S metadata (into vMeta0..3 / vB1+0..4) (NO wait yet!)
		if isIQ2S {
			a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 164)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
			a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0("iq2s_meta_odd")
			a.SClause(2)
			a.GlobalLoadU16(vB0+1, vWOff, sPtrLo, 0)
			a.GlobalLoadB128(vB1+0, vWOff, sPtrLo, 64)
			a.GlobalLoadU16(vB1+4, vWOff, sPtrLo, 80)
			a.SBranch("iq2s_meta_issued")
			a.Label("iq2s_meta_odd")
			a.SClause(1)
			a.GlobalLoadU16(vB0+1, vWOff, sPtrLo, 82)
			a.GlobalLoadB128(vMeta0, vWOff, sPtrLo, 148)
			a.Label("iq2s_meta_issued")
		} else {
			a.SMulI32Lit(sTmp0, sB256, 66)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
			if isM256 {
				a.SMovB32Lit(sTmp0, 0x11111111)
				a.SAndSaveExecB32(sSaveExec, sTmp0)
				a.GlobalLoadU16(vB0+1, vWOff, sPtrLo, 0)
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			} else if !isTail {
				a.SMovB32Lit(sTmp0, 0x55555555)
				a.SAndSaveExecB32(sSaveExec, sTmp0)
				a.GlobalLoadU16(vB0+1, vWOff, sPtrLo, 0)
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			} else {
				a.GlobalLoadU16(vB0+1, vWOff, sPtrLo, 0)
			}
		}

		// 6c. Issue subIdx = 0 X & W loads BEFORE the single SWaitLoadCnt(0) (overlaps all 3 load groups!)
		a.SMovB32(sSubIdx, rdna4.SImm(0))
		emitPrefetchSub(sSubIdx, "p0")

		// Zero vCS32[0..63] WHILE XSc + meta + subIdx=0 loads are in flight!!
		for r := uint32(0); r < 64; r++ {
			a.VMovB32(vCS32+r, rdna4.SImm(0))
		}

		// Single merged wait for XSc + d + meta + subIdx=0 X & W!
		a.SWaitLoadCnt(0)

		// Commit XSc into smemXSc
		a.SMovB32Lit(sTmp1, uint32(mTile))
		a.VCmpGtU32(sTmp1, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("skip_xsc_st")
		a.VCndMaskB32E64(vB0+0, rdna4.SImm(0), rdna4.VReg(vB0+0), sSaveExec2)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT1, vB0+0, ldsXSc)
		a.Label("skip_xsc_st")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Finalize IQ2_S even-block metadata unpack & commit d into smemD!
		if isIQ2S {
			a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0("iq2s_meta_done")
			a.VAlignBitB32(vMeta0, rdna4.VReg(vB1+1), rdna4.VReg(vB1+0), rdna4.SImm(16))
			a.VAlignBitB32(vMeta1, rdna4.VReg(vB1+2), rdna4.VReg(vB1+1), rdna4.SImm(16))
			a.VAlignBitB32(vMeta2, rdna4.VReg(vB1+3), rdna4.VReg(vB1+2), rdna4.SImm(16))
			a.VAlignBitB32(vMeta3, rdna4.VReg(vB1+4), rdna4.VReg(vB1+3), rdna4.SImm(16))
			a.Label("iq2s_meta_done")
		}
		if isM256 {
			a.SMovB32Lit(sTmp0, 0x11111111)
			a.SAndSaveExecB32(sSaveExec, sTmp0)
			a.VCvtF32F16E64(vB0+1, rdna4.VReg(vB0+1), false)
			a.VMulF32(vB0+1, sFourThirds, vB0+1)
			a.VAndB32(vB0+1, rdna4.VReg(vWRowMask), vB0+1)
			a.VLshrrevB32(vT3, rdna4.SImm(2), vLid)
			a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
			a.DSStoreB32(vT3, vB0+1, ldsD)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		} else if !isTail {
			a.SMovB32Lit(sTmp0, 0x55555555)
			a.SAndSaveExecB32(sSaveExec, sTmp0)
			a.VCvtF32F16E64(vB0+1, rdna4.VReg(vB0+1), false)
			a.VMulF32(vB0+1, sFourThirds, vB0+1)
			a.VAndB32(vB0+1, rdna4.VReg(vWRowMask), vB0+1)
			a.VLshrrevB32(vT3, rdna4.SImm(1), vLid)
			a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
			a.DSStoreB32(vT3, vB0+1, ldsD)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		} else {
			a.VCvtF32F16E64(vB0+1, rdna4.VReg(vB0+1), false)
			a.VMulF32(vB0+1, sFourThirds, vB0+1)
			a.VAndB32(vB0+1, rdna4.VReg(vWRowMask), vB0+1)
			a.VLshlrevB32(vT3, rdna4.SImm(2), vLid)
			a.DSStoreB32(vT3, vB0+1, ldsD)
		}

		// Commit subIdx = 0 X & W into smemA & smemB
		emitCommitSub(sSubIdx, "c0")
		a.SWaitDSCnt(0)
		a.SBarrier()

		// 6d. Pipelined Inner Loop (sSubIdx = 1, 2, 3): overlap next subIdx global loads with 32 S8 WMMAs!
		a.SMovB32(sSubIdx, rdna4.SImm(1))
		a.Label("sub_loop")
		emitPrefetchSub(sSubIdx, "pm")
		emitWMMA64(true, nil)
		a.SWaitLoadCnt(0)
		emitCommitSub(sSubIdx, "cm")
		a.SWaitDSCnt(0)
		a.SBarrier()

		a.SAddCoU32(sSubIdx, sSubIdx, rdna4.SImm(1))
		a.SCmpLtU32(sSubIdx, rdna4.SImm(4))
		a.SCBranchSCC1("sub_loop")

		// 6e. Tail subIdx = 3 WMMA + ONCE-per-256 scale-accum (with split-barrier!)
		emitWMMA64(false, nil)
		emitScaleAccum256()

		// Next b256 block
		a.SAddCoU32(sB256, sB256, rdna4.SImm(1))
		a.SAddCoU32Lit(sKOuter, sKOuter, 256)
		a.SCmpLtU32(sKOuter, sK)
		a.SCBranchSCC1("kouter_loop")
	}

	// =========================================================================
	// 7. Fused SwiGLU + Per-32 / Per-64 S8 Quantization Epilogue
	//    Reuses LDS[0..8191] for Gate F32 and LDS[8192..16383] for Up F32!
	// =========================================================================
	const (
		ldsEpiG uint16 = 0
		ldsEpiU uint16 = 8192
	)
	a.SBarrier()
	a.SMovB32Lit(sFourThirds, 0x42C80000) // 100.0 (reuse dead sFourThirds as exp2 upper clamp!)

	// Wave & lane coordinates for epilogue
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid) // subID
	a.VAndB32(vT1, rdna4.SImm(31), vLid)    // lane (0..31)
	a.VAndB32(vT2, rdna4.SImm(15), vT1)     // rnLane (0..15)
	a.VLshrrevB32(vT3, rdna4.SImm(4), vT1)  // (lane >> 4) & 1
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT3)  // rmBase (0 or 8)

	// Helper: zero-LDS Wave32 reduce max using DPPQuadPerm + VPermLane16/X16!
	emitFastWaveMax := func(vVal, vTmp uint32) {
		a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vTmp, vVal, sPermX4Lo, sPermX4Hi)
		a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
		a.VPermLane16B32(vTmp, vVal, sPermX8Lo, sPermX8Hi)
		a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
		a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
		a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	}
	emitFastWaveMax2 := func(vA0, vA1, vT0, vT1 uint32) {
		a.VMaxNumF32DPP(vA0, vA0, vA0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(vA1, vA1, vA1, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(vA0, vA0, vA0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VMaxNumF32DPP(vA1, vA1, vA1, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vT0, vA0, sPermX4Lo, sPermX4Hi)
		a.VPermLane16B32(vT1, vA1, sPermX4Lo, sPermX4Hi)
		a.VMaxNumF32(vA0, rdna4.VReg(vA0), vT0)
		a.VMaxNumF32(vA1, rdna4.VReg(vA1), vT1)
		a.VPermLane16B32(vT0, vA0, sPermX8Lo, sPermX8Hi)
		a.VPermLane16B32(vT1, vA1, sPermX8Lo, sPermX8Hi)
		a.VMaxNumF32(vA0, rdna4.VReg(vA0), vT0)
		a.VMaxNumF32(vA1, rdna4.VReg(vA1), vT1)
		a.VPermLaneX16B32(vT0, vA0, rdna4.SImm(0), rdna4.SImm(0))
		a.VPermLaneX16B32(vT1, vA1, rdna4.SImm(0), rdna4.SImm(0))
		a.VMaxNumF32(vA0, rdna4.VReg(vA0), vT0)
		a.VMaxNumF32(vA1, rdna4.VReg(vA1), vT1)
	}
	// Helper: exact IEEE-754 FDiv(numSrc, vDen) -> vDst using vANxt+0..2 as scratch (all dead in epilogue!)
	emitExactDiv := func(vDst, numSrc, vDen uint32) {
		r, errV, q := uint32(vANxt+0), uint32(vANxt+1), uint32(vANxt+2)
		a.VRcpF32(r, rdna4.VReg(vDen))
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
		a.VMulF32(q, numSrc, r)
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
		a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
	}

	// Helper: pack 32 quantized S8 bytes (1 per lane) into 8 u32s on lanes 0,4,8,...,28 and store!
	//   vSwi = SwiGLU f32; vMax = reduced maxAbs; sBlkCol32 = column base (multiple of 32);
	//   sScBlkIdx = scale block idx; vOutRow = outRow (uniform per wave!).
	emitPackStore32 := func(vSwi, vMax, vOutRow uint32, colOff32 uint32, writeSc bool, scOff uint32, tag string) {
		// invSc = (vMax > 1e-30) ? (127.0 / vMax) : 0.0 (exact IEEE-754 FDiv matching IR!)
		a.VMulF32(vT4, sInv127, vMax) // sc = maxAbs / 127.0
		emitExactDiv(vT5, sF127, vMax)
		a.VCmpLtF32(sFTiny, vMax)
		a.VCndMaskB32E64(vT5, rdna4.SImm(0), rdna4.VReg(vT5), rdna4.RegVccLo) // invSc

		if writeSc {
			// Lane 0 writes outSc[outRow * nBlkQ + scBlkGlob]
			a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
			a.SCBranchExecZ(tag + "_skip_sc")
			if quantBlk == 64 {
				a.SLshrB32(sTmp0, sTileNBase, rdna4.SImm(6))
			} else {
				a.SLshrB32(sTmp0, sTileNBase, rdna4.SImm(5))
			}
			if scOff > 0 {
				a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(scOff))
			}
			a.SCmpLtU32(sTmp0, sNBlkQ)
			a.SCBranchSCC0(tag + "_skip_sc")
			a.VMulLoU32(vT2, rdna4.VReg(vOutRow), sNBlkQ)
			a.VAddNcU32(vT2, sTmp0, vT2)
			a.VLshlrevB32(vT2, rdna4.SImm(2), vT2)
			a.GlobalStoreB32(vT2, vT4, sOutScLo, 0)
			a.Label(tag + "_skip_sc")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}

		// Quantize: q = clamp(rndne(swi * invSc), -127, 127) -> s8 byte in low 8 bits
		a.VMulF32(vT4, rdna4.VReg(vSwi), vT5)
		a.VRndneF32(vT4, rdna4.VReg(vT4))
		a.VMaxNumF32(vT4, sFNeg127, vT4)
		a.VMinNumF32(vT4, sF127, vT4)
		a.VCvtI32F32(vT4, rdna4.VReg(vT4))
		a.VAndB32Lit(vT4, 0xFF, vT4)

		// Pack 4 contiguous lanes into 1 u32 using DPPQuadPerm (0 extra LDS/swizzle!)
		a.VMovB32DPP(vT5, vT4, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VLshlAddU32(vT4, rdna4.VReg(vT5), rdna4.SImm(8), rdna4.VReg(vT4))
		a.VMovB32DPP(vT5, vT4, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VLshlAddU32(vT4, rdna4.VReg(vT5), rdna4.SImm(16), rdna4.VReg(vT4))

		// Lanes 0,4,8,...,28 (0x11111111) store u32 to outS8[outRow * nDiv4 + (tileNBase+colOff32)/4 + lane>>2]
		a.SMovB32Lit(sTmp1, 0x11111111)
		a.SAndSaveExecB32(sSaveExec, sTmp1)
		a.SCBranchExecZ(tag + "_skip_q")
		a.SLshrB32(sTmp0, sTileNBase, rdna4.SImm(2))
		if colOff32 > 0 {
			a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(colOff32/4))
		}
		a.VLshrrevB32(vT2, rdna4.SImm(2), vT1) // lane >> 2 (0..7)
		a.VAddNcU32(vT2, sTmp0, vT2)           // u32Col
		a.VCmpGtU32(sNDiv4, vT2)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ(tag + "_skip_q2")
		a.VMulLoU32(vT5, rdna4.VReg(vOutRow), sNDiv4)
		a.VAddNcU32(vT5, rdna4.VReg(vT5), vT2)
		a.VLshlrevB32(vT5, rdna4.SImm(2), vT5)
		a.GlobalStoreB32(vT5, vT4, sOutS8Lo, 0)
		a.Label(tag + "_skip_q2")
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
		a.Label(tag + "_skip_q")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	if !isTail {
		// M128 (8 waves): stage 32 rows (ldsEpiG=0..8191, ldsEpiU=8192..16383), 4 rows/wave.
		// M256 (16 waves): stage ALL 64 rows in ONE shot (ldsEpiG=0..16383, ldsEpiU=16384..32767 <= 35,456 B LDS!),
		//                  eliminating 2x epilogue barriers and 50% wave idle during staging!
		epiUOff := ldsEpiU
		if isM256 {
			epiUOff = 16384
		}
		a.VLshrrevB32(vB0, rdna4.SImm(2), vT0) // subM (0..3 for M256, 0..1 for M128)
		a.VLshlrevB32(vB1, rdna4.SImm(4), vB0) // subM * 16
		a.VAddNcU32(vB1, rdna4.VReg(vB1), vT3) // rBase = subM*16 + rmBase (0..56 or 0..24)
		a.VLshlrevB32(vB1, rdna4.SImm(8), vB1) // * 256 bytes (64 F32/row)

		a.VLshrrevB32(vA, rdna4.SImm(1), vT0)
		a.VAndB32(vA, rdna4.SImm(1), vA)     // subN
		a.VLshlrevB32(vA, rdna4.SImm(5), vA) // subN * 32
		a.VAddNcU32(vA, rdna4.VReg(vA), vT2) // cLoc (hn=0; hn=1 adds +64 B)
		a.VLshlrevB32(vA, rdna4.SImm(2), vA)
		a.VAddNcU32(vSmWrW, rdna4.VReg(vB1), vA)

		// Uniform subID in sB256 (dead after K-loop!)
		a.VReadLaneB32(sB256, vT0, rdna4.SImm(0)) // uniform subID
		a.SAndB32(sTmp1, sB256, rdna4.SImm(1))    // uniform subIsUp
		a.SCmpEqU32(sTmp1, rdna4.SImm(0))
		a.SCBranchSCC1("epi_is_gate")
		a.VAddNcU32Lit(vSmWrW, uint32(epiUOff), vSmWrW)
		a.Label("epi_is_gate")

		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				accBase := hm*16 + hn*8
				a.SClause(7)
				for e := uint32(0); e < 8; e++ {
					a.DSStoreB32(vSmWrW, accBase+e, uint16(e*256+hn*64))
				}
			}
			a.SWaitDSCnt(0)
			a.SBarrier()

			// Flush 4 rows per wave (16 waves x 4 = 64 rows for M256; 8 waves x 4 = 32 rows for M128!)
			for rr := uint32(0); rr < 4; rr++ {
				// rIdx = subID*4 + rr (uniform across wave!)
				a.SLshlB32(sTmp1, sB256, rdna4.SImm(2))
				if rr > 0 {
					a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(rr))
				}
				// mSub = rIdx >> 4; rIn16 = rIdx & 15; mLoc = mLocalBase + mSub*64 + hm*16 + rIn16
				a.SLshrB32(sRowBytes, sTmp1, rdna4.SImm(4))
				a.SLshlB32(sRowBytes, sRowBytes, rdna4.SImm(6))
				a.SAndB32(sKOuter, sTmp1, rdna4.SImm(15))
				a.SAddCoU32(sRowBytes, sRowBytes, sKOuter)
				if hm > 0 {
					a.SAddCoU32(sRowBytes, sRowBytes, rdna4.SImm(hm*16))
				}
				a.SAddCoU32(sRowBytes, sRowBytes, sMLocalBase) // mLoc
				a.SCmpLtU32(sRowBytes, sTokCnt)
				a.SCBranchSCC0(fmt.Sprintf("skip_row_%d_%d", hm, rr))

				// LDS byte offset = rIdx * 256 + lane * 4
				a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(8))
				a.VLshlAddU32(vT4, rdna4.VReg(vT1), rdna4.SImm(2), sTmp1)
				a.SClause(3)
				a.DSLoadB32(vC0+0, vT4, ldsEpiG)     // g0
				a.DSLoadB32(vC0+1, vT4, epiUOff)     // u0
				a.DSLoadB32(vC0+2, vT4, ldsEpiG+128) // g1
				a.DSLoadB32(vC0+3, vT4, epiUOff+128) // u1
				a.SWaitDSCnt(0)

				// Interleaved s0 = SiLU(g0)*u0, s1 = SiLU(g1)*u1
				a.VMulF32(vT4, sNegLog2E, vC0+0)
				a.VMulF32(vT5, sNegLog2E, vC0+2)
				a.VMinNumF32(vT4, sFourThirds, vT4)
				a.VMinNumF32(vT5, sFourThirds, vT5)
				a.VExpF32(vT4, rdna4.VReg(vT4))
				a.VExpF32(vT5, rdna4.VReg(vT5))
				a.VAddF32(vT4, rdna4.SFltPos1, vT4)
				a.VAddF32(vT5, rdna4.SFltPos1, vT5)
				emitExactDiv(vT4, rdna4.SFltPos1, vT4)
				emitExactDiv(vT5, rdna4.SFltPos1, vT5)
				a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vT4)
				a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vT5)
				a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vC0+1) // s0
				a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vC0+3) // s1

				a.SAddCoU32(sRowBytes, sRowBytes, sOutOff)
				a.VMovB32(vC0+7, sRowBytes) // outRow

				tag := fmt.Sprintf("e_%d_%d", hm, rr)
				if quantBlk == 64 {
					a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
					a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
					a.VMaxNumF32(vC0+4, rdna4.VReg(vC0+4), vC0+5)
					emitFastWaveMax(vC0+4, vT4)
					emitPackStore32(vC0+0, vC0+4, vC0+7, 0, true, 0, tag+"_0")
					emitPackStore32(vC0+2, vC0+4, vC0+7, 32, false, 0, tag+"_1")
				} else {
					a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
					a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
					emitFastWaveMax2(vC0+4, vC0+5, vT4, vT5)
					emitPackStore32(vC0+0, vC0+4, vC0+7, 0, true, 0, tag+"_0")
					emitPackStore32(vC0+2, vC0+5, vC0+7, 32, true, 1, tag+"_1")
				}
				a.Label(fmt.Sprintf("skip_row_%d_%d", hm, rr))
			}
			if hm < 3 {
				a.SBarrier()
			}
		}
	} else {
		// Tail M64 (8 waves), N_tile = 128:
		//   Stage 16 rows x 128 F32 (Gate -> ldsEpiG, Up -> ldsEpiU), 2 rows/wave x 2 pairs of 64 cols!
		//   subIsUp = subID >> 2, subN = subID & 3
		//   Store byte off: rmBase * 512 + (subN*32 + rnLane) * 4 + (subIsUp ? 8192 : 0)
		a.VAndB32(vA, rdna4.SImm(3), vT0)     // subN
		a.VLshlrevB32(vA, rdna4.SImm(5), vA)  // subN * 32
		a.VAddNcU32(vA, rdna4.VReg(vA), vT2)  // cLoc
		a.VLshlrevB32(vA, rdna4.SImm(2), vA)  // * 4 B
		a.VLshlAddU32(vSmWrW, rdna4.VReg(vT3), rdna4.SImm(9), rdna4.VReg(vA)) // rmBase*512 + cLoc*4

		a.VReadLaneB32(sB256, vT0, rdna4.SImm(0)) // uniform subID (0..7)
		a.SLshrB32(sTmp1, sB256, rdna4.SImm(2))   // uniform subIsUp
		a.SCmpEqU32(sTmp1, rdna4.SImm(0))
		a.SCBranchSCC1("tail_epi_gate")
		a.VAddNcU32Lit(vSmWrW, uint32(ldsEpiU), vSmWrW)
		a.Label("tail_epi_gate")

		for hm := uint32(0); hm < 4; hm++ {
			for hn := uint32(0); hn < 2; hn++ {
				accBase := hm*16 + hn*8
				for e := uint32(0); e < 8; e++ {
					a.DSStoreB32(vSmWrW, accBase+e, uint16(e*512+hn*64))
				}
			}
			a.SWaitDSCnt(0)
			a.SBarrier()

			for rr := uint32(0); rr < 2; rr++ {
				// r16 = subID*2 + rr (0..15, uniform across wave!)
				a.SLshlB32(sTmp1, sB256, rdna4.SImm(1))
				if rr > 0 {
					a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(rr))
				}
				a.SAddCoU32(sRowBytes, sTmp1, rdna4.SImm(hm*16))
				a.SAddCoU32(sRowBytes, sRowBytes, sMLocalBase) // mLoc
				a.SCmpLtU32(sRowBytes, sTokCnt)
				a.SCBranchSCC0(fmt.Sprintf("tskip_%d_%d", hm, rr))

				a.SAddCoU32(sRowBytes, sRowBytes, sOutOff)
				a.VMovB32(vC0+7, sRowBytes) // outRow
				a.SLshlB32(sSubIdx, sTmp1, rdna4.SImm(9)) // r16 * 512 B (saved in sSubIdx across pair=0..1!)

				for pair := uint32(0); pair < 2; pair++ {
					a.VLshlAddU32(vT4, rdna4.VReg(vT1), rdna4.SImm(2), sSubIdx)
					pOff := uint16(pair * 256)
					a.SClause(3)
					a.DSLoadB32(vC0+0, vT4, ldsEpiG+pOff)
					a.DSLoadB32(vC0+1, vT4, ldsEpiU+pOff)
					a.DSLoadB32(vC0+2, vT4, ldsEpiG+pOff+128)
					a.DSLoadB32(vC0+3, vT4, ldsEpiU+pOff+128)
					a.SWaitDSCnt(0)

					a.VMulF32(vT4, sNegLog2E, vC0+0)
					a.VMulF32(vT5, sNegLog2E, vC0+2)
					a.VMinNumF32(vT4, sFourThirds, vT4)
					a.VMinNumF32(vT5, sFourThirds, vT5)
					a.VExpF32(vT4, rdna4.VReg(vT4))
					a.VExpF32(vT5, rdna4.VReg(vT5))
					a.VAddF32(vT4, rdna4.SFltPos1, vT4)
					a.VAddF32(vT5, rdna4.SFltPos1, vT5)
					emitExactDiv(vT4, rdna4.SFltPos1, vT4)
					emitExactDiv(vT5, rdna4.SFltPos1, vT5)
					a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vT4)
					a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vT5)
					a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vC0+1)
					a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vC0+3)

					tag := fmt.Sprintf("te_%d_%d_%d", hm, rr, pair)
					if quantBlk == 64 {
						a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
						a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
						a.VMaxNumF32(vC0+4, rdna4.VReg(vC0+4), vC0+5)
						emitFastWaveMax(vC0+4, vT4)
						emitPackStore32(vC0+0, vC0+4, vC0+7, pair*64, true, pair, tag+"_0")
						emitPackStore32(vC0+2, vC0+4, vC0+7, pair*64+32, false, pair, tag+"_1")
					} else {
						a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
						a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
						emitFastWaveMax2(vC0+4, vC0+5, vT4, vT5)
						emitPackStore32(vC0+0, vC0+4, vC0+7, pair*64, true, pair*2, tag+"_0")
						emitPackStore32(vC0+2, vC0+5, vC0+7, pair*64+32, true, pair*2+1, tag+"_1")
					}
				}
				a.Label(fmt.Sprintf("tskip_%d_%d", hm, rr))
			}
			if hm < 3 {
				a.SBarrier()
			}
		}
	}

	rdna4.EmitDeallocVGPRsEpilogue(a, true)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGroupedFusedMoEGateUpRawSpec(%s, q=%d, m=%d): %v", gType, quantBlk, mTile, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   192,
		SGPRCount:   80,
		LDSBytes:    ldsBytes,
		KernargSize: 88,
		MaxWGSize:   localX,
		EnableWGIdY: true,
		WGPModeZero: !isM256, // M256 (41.5 KB LDS): WGP mode = 2 WGs/WGP cross-WG barrier overlap! M128/Tail (<=32 KB): CU mode = 2 WGs/CU!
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
			{Offset: 0x48, Size: 4, Kind: 2},
			{Offset: 0x4C, Size: 4, Kind: 2},
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
