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
	)

	// LDS layout (72-B = 18 u32 stride: 8-B aligned for DSLoadB64 & DSStoreB64, bank-conflict-free!):
	//   Tail M64xN128 IQ2_S total = 4608 + 18432 + 256 + 256 + 1024 + 8192 = 32,768 B (2 WGs/WGP!)
	//   M256 IQ2_XXS        total = 18432 + 9216 + 1024 + 1024 + 512 + 2176 = 32,384 B (2 WGs/WGP!)
	const smStrideB uint32 = 72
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

	// VGPR layout (EXACTLY 128 VGPRs for ALL 3 geometries -> W/SM=12 vs 7 in IR!):
	//   v[0:63]    : accF32[0..7] (4 M-blocks x 2 N-blocks x 8 F32)
	//   v[64:79]   : vC0[0:7] (64..71), vC1[0:7] (72..79) — WMMA S32 scratch (reused per hm!)
	//   v[80:95]   : vB0[0:3] (80..83), vB1[0:3] (84..87), vA[0:3] (88..91), vANxt[0:3] (92..95)
	//   v[96:103]  : vPrefX0[0:3] (96..99), vPrefX1[0:3] (100..103)
	//   v[104:107] : vMeta0..vMeta3 (b256 metadata: qh/sc for IQ2_S; or scratch for IQ2_XXS)
	//   v[108:109] : vWSc0, vWSc1
	//   v[110]     : vWRowMask (0xFFFFFFFF if wRowGlob < N else 0)
	//   v[111]     : vLid
	//   v[112:127] : invariants & temps:
	//     v112 = vSmWrX0
	//     v113 = vSmWrW
	//     v114 = vSmRdA
	//     v115 = vSmRdB
	//     v116 = vXOff0 (byte offset in XS8)
	//     v117 = vXOff1 (byte offset in XS8; unused for mTile==64)
	//     v118 = vWOff  (wRowSafeLoc * rowBytes)
	//     v119 = vXScOff (tok * nBlk256 * 4)
	//     v120 = vXScRdOff (LDS byte offset for lane's xSc[0..7])
	//     v121 = vWScRdOff (LDS byte offset for lane's wSc0)
	//     v122..127 = vT0..vT5
	const (
		vC0       = 64
		vC1       = 72
		vB0       = 80
		vB1       = 84
		vA        = 88
		vANxt     = 92
		vPrefX0   = 96
		vPrefX1   = 100
		vMeta0    = 104
		vMeta1    = 105
		vMeta2    = 106
		vMeta3    = 107
		vWSc0     = 108
		vWSc1     = 109
		vWRowMask = 110
		vLid      = 111
		vSmWrX0   = 112
		vSmWrW    = 113
		vSmRdA    = 114
		vSmRdB    = 115
		vXOff0    = 116
		vXOff1    = 117
		vWOff     = 118
		vXScOff   = 119
		vXScRdOff = 120
		vWScRdOff = 121
		vT0       = 122
		vT1       = 123
		vT2       = 124
		vT3       = 125
		vT4       = 126
		vT5       = 127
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
	// emitSWAR4: dst = swar_decode(vGw, vSc3, vS4) using vT3, vT4, vT5 as scratch
	emitSWAR4 := func(vDst, vGw, vSc3, vS4 uint32) {
		// even = gw & 0x00FF00FF; odd = (gw >> 8) & 0x00FF00FF
		a.VAndB32Lit(vT3, 0x00FF00FF, vGw)
		a.VLshrrevB32(vT4, rdna4.SImm(8), vGw)
		a.VAndB32Lit(vT4, 0x00FF00FF, vT4)
		// pE = ((even * sc3 + 0x00100010) >> 5) & 0x00FF00FF
		a.VMulLoU32(vT3, rdna4.VReg(vT3), rdna4.VReg(vSc3))
		a.VAddNcU32Lit(vT3, 0x00100010, vT3)
		a.VLshrrevB32(vT3, rdna4.SImm(5), vT3)
		a.VAndB32Lit(vT3, 0x00FF00FF, vT3)
		// pO = ((odd * sc3 + 0x00100010) << 3) & 0xFF00FF00
		a.VMulLoU32(vT4, rdna4.VReg(vT4), rdna4.VReg(vSc3))
		a.VAddNcU32Lit(vT4, 0x00100010, vT4)
		a.VLshlrevB32(vT4, rdna4.SImm(3), vT4)
		a.VAndB32Lit(vT4, 0xFF00FF00, vT4)
		a.VOrB32(vT3, rdna4.VReg(vT3), vT4) // p
		// t = (s4 * 0x00204081) & 0x01010101; mask = (t << 8) - t; dst = (p ^ mask) + t
		a.VMulLoU32Lit(vT4, rdna4.VReg(vS4), 0x00204081)
		a.VAndB32Lit(vT4, 0x01010101, vT4) // t
		a.VLshlrevB32(vT5, rdna4.SImm(8), vT4)
		a.VSubNcU32(vT5, rdna4.VReg(vT5), vT4) // mask
		a.VXorB32(vT3, rdna4.VReg(vT3), vT5)
		a.VAddNcU32(vDst, rdna4.VReg(vT3), vT4)
	}

	// emitWMMA64: runs all 32 S8 WMMAs (4 M-blocks x 2 N-blocks x 4 K-steps) with ONLY 1 scale-accum per hm!
	// Keeps all 4 K-steps of B0 (vB0[0..7]=v[80:87]) & B1 (vB1[0..7]=v[88:95]) resident in 16 VGPRs,
	// and ping-pongs A[0..1] / A[2..3] in vPrefX0[0..3] (v[96:99]) & vPrefX1[0..3] (v[100:103]) (both dead during WMMA!).
	// Zero extra VGPRs (stays 128 VGPRs), cuts scale-accum & xSc LDS loads by 2x!
	emitWMMA64 := func(doSplitBarrier bool) {
		const (
			vB0All = 80  // 80..87 (4 K-steps x 2 VGPRs)
			vB1All = 88  // 88..95 (4 K-steps x 2 VGPRs)
			vAPing = 96  // 96..99 (2 K-steps x 2 VGPRs)
			vAPong = 100 // 100..103 (2 K-steps x 2 VGPRs)
		)
		// Load wSc0, wSc1 + all 4 K-steps of B0 & B1 + hm=0 A[0..1] in ONE burst!
		a.SClause(9)
		a.DSLoadB32(vWSc0, vWScRdOff, 0)
		a.DSLoadB32(vWSc1, vWScRdOff, 64)
		a.DSLoadB64(vB0All+0, vSmRdB, 0)
		a.DSLoadB64(vB0All+2, vSmRdB, 16)
		a.DSLoadB64(vB0All+4, vSmRdB, 32)
		a.DSLoadB64(vB0All+6, vSmRdB, 48)
		a.DSLoadB64(vB1All+0, vSmRdB, 16*uint16(smStrideB)+0)
		a.DSLoadB64(vB1All+2, vSmRdB, 16*uint16(smStrideB)+16)
		a.DSLoadB64(vB1All+4, vSmRdB, 16*uint16(smStrideB)+32)
		a.DSLoadB64(vB1All+6, vSmRdB, 16*uint16(smStrideB)+48)

		a.SClause(1)
		a.DSLoadB64(vAPing+0, vSmRdA, 0)
		a.DSLoadB64(vAPing+2, vSmRdA, 16)

		for hm := uint32(0); hm < 4; hm++ {
			hmOff := uint16(hm * 16 * smStrideB)
			// Zero vC0[0:7], vC1[0:7] while LDS loads arrive!
			for e := uint32(0); e < 8; e++ {
				a.VMovB32(vC0+e, rdna4.SImm(0))
				a.VMovB32(vC1+e, rdna4.SImm(0))
			}
			a.SWaitDSCnt(0)

			// Issue A[2..3] for THIS hm into vAPong BEFORE issuing WMMAs 0..3!
			a.SClause(1)
			a.DSLoadB64(vAPong+0, vSmRdA, hmOff+32)
			a.DSLoadB64(vAPong+2, vSmRdA, hmOff+48)

			a.VWmmaS8(vC0, vAPing+0, vB0All+0, vC0)
			a.VWmmaS8(vC1, vAPing+0, vB1All+0, vC1)
			a.VWmmaS8(vC0, vAPing+2, vB0All+2, vC0)
			a.VWmmaS8(vC1, vAPing+2, vB1All+2, vC1)

			// Wait for A[2..3] (vAPong), then issue next hm's A[0..1] into vAPing (dead now!)
			a.SWaitDSCnt(0)
			isLastHM := (hm == 3)
			if !isLastHM {
				nxtHmOff := uint16((hm + 1) * 16 * smStrideB)
				a.SClause(1)
				a.DSLoadB64(vAPing+0, vSmRdA, nxtHmOff+0)
				a.DSLoadB64(vAPing+2, vSmRdA, nxtHmOff+16)
			}

			a.VWmmaS8(vC0, vAPong+0, vB0All+4, vC0)
			a.VWmmaS8(vC1, vAPong+0, vB1All+4, vC1)
			a.VWmmaS8(vC0, vAPong+2, vB0All+6, vC0)
			a.VWmmaS8(vC1, vAPong+2, vB1All+6, vC1)

			// vAPong[0..3] is now DEAD! Load xSc[0..7] via 2x DSLoadB128 into vAPong & vT0..vT3!
			xHmOff := uint16(hm * 64)
			a.SClause(1)
			a.DSLoadB128(vAPong, vXScRdOff, xHmOff)
			a.DSLoadB128(vT0, vXScRdOff, xHmOff+16)

			// Convert c0[0..7] & c1[0..7] S32 -> F32 while xSc loads arrive!
			for e := uint32(0); e < 8; e++ {
				a.VCvtF32I32(vC0+e, rdna4.VReg(vC0+e))
				a.VCvtF32I32(vC1+e, rdna4.VReg(vC1+e))
			}
			a.SWaitDSCnt(0)
			if doSplitBarrier && isLastHM {
				a.SBarrierSignal()
			}

			acc0 := hm * 16
			acc1 := hm*16 + 8
			for e := uint32(0); e < 4; e++ {
				a.VMulF32(vT4, rdna4.VReg(vAPong+e), vWSc0)
				a.VMulF32(vT5, rdna4.VReg(vAPong+e), vWSc1)
				a.VFmacF32(acc0+e, rdna4.VReg(vC0+e), vT4)
				a.VFmacF32(acc1+e, rdna4.VReg(vC1+e), vT5)
			}
			for e := uint32(0); e < 4; e++ {
				a.VMulF32(vT4, rdna4.VReg(vT0+e), vWSc0)
				a.VMulF32(vT5, rdna4.VReg(vT0+e), vWSc1)
				a.VFmacF32(acc0+4+e, rdna4.VReg(vC0+4+e), vT4)
				a.VFmacF32(acc1+4+e, rdna4.VReg(vC1+4+e), vT5)
			}

			if doSplitBarrier && isLastHM {
				a.SBarrierWait()
			}
		}
	}

	// =========================================================================
	// 6. Outer K-Loop (kOuter = 0; kOuter < K; kOuter += 256)
	// =========================================================================
	a.SMovB32(sKOuter, rdna4.SImm(0))
	a.SMovB32(sB256, rdna4.SImm(0))

	a.Label("kouter_loop")
	// 6a. Load smemXSc[0..mTile-1] for block sB256 (masked to 0 for OOB rows!)
	a.SLshlB32(sTmp0, sB256, rdna4.SImm(2))
	a.SAddCoU32(sPtrLo, sXScLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sXScHi, rdna4.SImm(0))
	a.SMovB32Lit(sTmp1, uint32(mTile))
	a.VCmpGtU32(sTmp1, vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_xsc_ld")
	a.GlobalLoadB32(vT0, vXScOff, sPtrLo, 0)
	a.SWaitLoadCnt(0)
	a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vT0), sSaveExec2)
	a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT1, vT0, ldsXSc)
	a.Label("skip_xsc_ld")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// 6b. Load b256 block scale d -> smemD, plus IQ2_S metadata (qh, scales) into vMeta0..vMeta3!
	if isIQ2S {
		// blkByteOff = sB256 * 82 -> sPtr = sWGateBase + sB256 * 82
		a.SMulI32Lit(sTmp0, sB256, 82)
		a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
		a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))

		if isM256 {
			// M256: 4 threads/row (wSub4 = lid & 3). Load d (wSub4==0), qh[wSub4*2..+1], sc[wSub4*2..+1] via GlobalLoadU16!
			a.VAndB32(vT0, rdna4.SImm(3), vLid)    // wSub4 (0..3)
			a.VLshlrevB32(vT1, rdna4.SImm(1), vT0) // wSub4 * 2 B
			a.VAddNcU32(vT1, rdna4.VReg(vWOff), vT1)
			a.SClause(2)
			a.GlobalLoadU16(vMeta0, vT1, sPtrLo, 66) // qh16[wSub4]
			a.GlobalLoadU16(vMeta1, vT1, sPtrLo, 74) // sc16[wSub4]
			a.GlobalLoadU16(vT2, vWOff, sPtrLo, 0)   // d (only wSub4==0 stores)
			a.SWaitLoadCnt(0)
			// Store d into smemD[wRowMerged] (wSub4 == 0 -> lanes 0,4,8,... = 0x11111111)
			a.SMovB32Lit(sTmp0, 0x11111111)
			a.SAndSaveExecB32(sSaveExec, sTmp0)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vT2), false)
			a.VMulF32(vT2, sFourThirds, vT2)
			a.VAndB32(vT2, rdna4.VReg(vWRowMask), vT2)
			a.VLshrrevB32(vT3, rdna4.SImm(2), vLid) // wRowMerged
			a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
			a.DSStoreB32(vT3, vT2, ldsD)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		} else {
			// M128 (2 threads/row) & Tail M64 (1 thread/row):
			// Load d (+0), qh[0..7] (+66..73), scales[0..7] (+74..81) using 4-B aligned GlobalLoadB128/B32!
			// pairByte = (sB256 >> 1) * 164; isOdd = sB256 & 1
			//   even (0..81):  d at +0 (u16), meta at +64 (B128: bytes 64..79 -> qh[0..7] at 66..73, sc[0..5] at 74..79) + +80 (U16: sc[6..7])
			//   odd  (82..163): d at +82 (u16), meta at +148 (B128: bytes 148..163 -> qh[0..7] at 148..155, sc[0..7] at 156..163!)
			a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 164)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
			a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0("iq2s_meta_odd")
			// even block:
			a.SClause(2)
			a.GlobalLoadU16(vT2, vWOff, sPtrLo, 0)      // d
			a.GlobalLoadB128(vC0, vWOff, sPtrLo, 64)    // bytes 64..79
			a.GlobalLoadU16(vC0+4, vWOff, sPtrLo, 80)   // bytes 80..81
			a.SWaitLoadCnt(0)
			a.VAlignBitB32(vMeta0, rdna4.VReg(vC0+1), rdna4.VReg(vC0+0), rdna4.SImm(16)) // qh[0..3]
			a.VAlignBitB32(vMeta1, rdna4.VReg(vC0+2), rdna4.VReg(vC0+1), rdna4.SImm(16)) // qh[4..7]
			a.VAlignBitB32(vMeta2, rdna4.VReg(vC0+3), rdna4.VReg(vC0+2), rdna4.SImm(16)) // sc[0..3]
			a.VAlignBitB32(vMeta3, rdna4.VReg(vC0+4), rdna4.VReg(vC0+3), rdna4.SImm(16)) // sc[4..7]
			a.SBranch("iq2s_meta_done")
			a.Label("iq2s_meta_odd")
			// odd block: bytes 148..163 are ALREADY 4-B aligned!
			a.SClause(1)
			a.GlobalLoadU16(vT2, vWOff, sPtrLo, 82)
			a.GlobalLoadB128(vMeta0, vWOff, sPtrLo, 148)
			a.SWaitLoadCnt(0)
			a.Label("iq2s_meta_done")

			// Store d into smemD[wRowMerged]
			a.VCvtF32F16E64(vT2, rdna4.VReg(vT2), false)
			a.VMulF32(vT2, sFourThirds, vT2)
			a.VAndB32(vT2, rdna4.VReg(vWRowMask), vT2)
			if !isTail {
				// M128: wHalf == 0 only (lanes 0,2,4,... = 0x55555555)
				a.SMovB32Lit(sTmp0, 0x55555555)
				a.SAndSaveExecB32(sSaveExec, sTmp0)
				a.VLshrrevB32(vT3, rdna4.SImm(1), vLid)
				a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
				a.DSStoreB32(vT3, vT2, ldsD)
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			} else {
				a.VLshlrevB32(vT3, rdna4.SImm(2), vLid)
				a.DSStoreB32(vT3, vT2, ldsD)
			}
		}
	} else {
		// IQ2_XXS: only need d at sB256 * 66!
		a.SMulI32Lit(sTmp0, sB256, 66)
		a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
		a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))
		if isM256 {
			a.SMovB32Lit(sTmp0, 0x11111111)
			a.SAndSaveExecB32(sSaveExec, sTmp0)
			a.GlobalLoadU16(vT2, vWOff, sPtrLo, 0)
			a.SWaitLoadCnt(0)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vT2), false)
			a.VMulF32(vT2, sFourThirds, vT2)
			a.VAndB32(vT2, rdna4.VReg(vWRowMask), vT2)
			a.VLshrrevB32(vT3, rdna4.SImm(2), vLid)
			a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
			a.DSStoreB32(vT3, vT2, ldsD)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		} else if !isTail {
			a.SMovB32Lit(sTmp0, 0x55555555)
			a.SAndSaveExecB32(sSaveExec, sTmp0)
			a.GlobalLoadU16(vT2, vWOff, sPtrLo, 0)
			a.SWaitLoadCnt(0)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vT2), false)
			a.VMulF32(vT2, sFourThirds, vT2)
			a.VAndB32(vT2, rdna4.VReg(vWRowMask), vT2)
			a.VLshrrevB32(vT3, rdna4.SImm(1), vLid)
			a.VLshlrevB32(vT3, rdna4.SImm(2), vT3)
			a.DSStoreB32(vT3, vT2, ldsD)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		} else {
			a.GlobalLoadU16(vT2, vWOff, sPtrLo, 0)
			a.SWaitLoadCnt(0)
			a.VCvtF32F16E64(vT2, rdna4.VReg(vT2), false)
			a.VMulF32(vT2, sFourThirds, vT2)
			a.VAndB32(vT2, rdna4.VReg(vWRowMask), vT2)
			a.VLshlrevB32(vT3, rdna4.SImm(2), vLid)
			a.DSStoreB32(vT3, vT2, ldsD)
		}
	}

	// =========================================================================
	// 6c. Inner 4x 64-K Sub-Tile Loop (subIdx = 0..3 -> 256 cols)
	// =========================================================================
	a.SMovB32(sSubIdx, rdna4.SImm(0))
	a.Label("sub_loop")
	// Issue X loads for kBase = kOuter + subIdx*64 FIRST (overlaps with W loads!)
	a.SLshlB32(sTmp0, sSubIdx, rdna4.SImm(6))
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

	// Load & decode W for this 64-K sub-tile into smemB!
	if isIQ2S {
		if isM256 {
			// M256 (4 threads/row): wSub4 = lid&3, wHalf = wSub4>>1, wQuad = wSub4&1
			//   Gather qh16/sc16 from lane (lane&~3)|subIdx via DSBpermuteB32!
			//   ib32 = subIdx*2 + wHalf; byteOff = 2 + ib32*4 + wQuad*2 = 2 + subIdx*8 + wSub4*2!
			a.SMulI32Lit(sTmp0, sB256, 82)
			a.SLshlB32(sTmp1, sSubIdx, rdna4.SImm(3)) // subIdx * 8 B
			a.SAddCoU32(sTmp0, sTmp0, sTmp1)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))

			a.VAndB32(vT0, rdna4.SImm(3), vLid)    // wSub4 (0..3)
			a.VLshlrevB32(vT1, rdna4.SImm(1), vT0) // wSub4 * 2 B
			a.VAddNcU32(vT1, rdna4.VReg(vWOff), vT1)
			a.SClause(1)
			a.GlobalLoadU16(vC0+0, vT1, sPtrLo, 2)  // qs16
			a.GlobalLoadU16(vC0+1, vT1, sPtrLo, 34) // sg16

			// Shuffle qh16 & sc16 from srcLane = (lane & ~3) | subIdx (byte addr = srcLane * 4)
			a.VAndB32Lit(vT2, 0x1C, vLid) // (lane & 31) & ~3
			a.VOrB32(vT2, sSubIdx, vT2)
			a.VLshlrevB32(vT2, rdna4.SImm(2), vT2)
			a.SClause(1)
			a.DSBpermuteB32(vC0+2, vT2, vMeta0) // qh16
			a.DSBpermuteB32(vC0+3, vT2, vMeta1) // sc16
			a.SWaitDSCnt(0)

			// Extract byte wHalf (0 or 1 -> shift 0 or 8) & quad nibble (wQuad*4 -> 0 or 4)
			a.VLshrrevB32(vT2, rdna4.SImm(1), vT0) // wHalf
			a.VLshlrevB32(vT2, rdna4.SImm(3), vT2) // wHalf * 8
			a.VBfeU32(vC0+2, rdna4.VReg(vC0+2), rdna4.VReg(vT2), rdna4.SImm(8)) // qhB
			a.VBfeU32(vC0+3, rdna4.VReg(vC0+3), rdna4.VReg(vT2), rdna4.SImm(8)) // scB

			a.VAndB32(vT2, rdna4.SImm(1), vT0)     // wQuad
			a.VLshlrevB32(vT2, rdna4.SImm(2), vT2) // wQuad * 4
			a.VBfeU32(vC0+3, rdna4.VReg(vC0+3), rdna4.VReg(vT2), rdna4.SImm(4)) // scNib
			a.VLshlAddU32(vC0+3, rdna4.VReg(vC0+3), rdna4.SImm(1), rdna4.SImm(1)) // 2*scNib + 1
			a.VLshlAddU32(vC0+3, rdna4.VReg(vC0+3), rdna4.SImm(1), rdna4.VReg(vC0+3)) // sc3 = 3*(2*scNib+1)
			a.VLshrrevB32(vC0+2, rdna4.VReg(vT2), vC0+2) // qh4

			a.SWaitLoadCnt(0)
			// Commit X to smemA (4x DSStoreB64!)
			a.SClause(3)
			a.DSStoreB64(vSmWrX0, vPrefX0+0, ldsA)
			a.DSStoreB64(vSmWrX0, vPrefX0+2, ldsA+8)
			a.DSStoreB64(vSmWrX0, vPrefX1+0, ldsA+uint16(128*smStrideB))
			a.DSStoreB64(vSmWrX0, vPrefX1+2, ldsA+uint16(128*smStrideB+8))

			// 2 groups x 8 weights -> 2x DSLoadB64(smemGrid) -> 2x emitSWAR4 -> 2x DSStoreB64(smemB)!
			for grp := uint32(0); grp < 2; grp++ {
				a.VBfeU32(vT0, rdna4.VReg(vC0+0), rdna4.SImm(grp*8), rdna4.SImm(8))
				a.VBfeU32(vT1, rdna4.VReg(vC0+2), rdna4.SImm(grp*2), rdna4.SImm(2))
				a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(8), rdna4.VReg(vT0))
				a.VLshlrevB32(vT0, rdna4.SImm(3), vT0) // * 8 B
				a.DSLoadB64(vA+grp*2, vT0, ldsGrid)
			}
			a.SWaitDSCnt(0)
			for grp := uint32(0); grp < 2; grp++ {
				a.VBfeU32(vT0, rdna4.VReg(vC0+1), rdna4.SImm(grp*8), rdna4.SImm(4))
				a.VBfeU32(vT1, rdna4.VReg(vC0+1), rdna4.SImm(grp*8+4), rdna4.SImm(4))
				emitSWAR4(vANxt+grp*2+0, vA+grp*2+0, vC0+3, vT0)
				emitSWAR4(vANxt+grp*2+1, vA+grp*2+1, vC0+3, vT1)
			}
			a.SClause(1)
			a.DSStoreB64(vSmWrW, vANxt+0, ldsB)
			a.DSStoreB64(vSmWrW, vANxt+2, ldsB+8)
		} else if !isTail {
			// M128 (2 threads/row, wHalf = lid & 1): 4 groups (32 weights) per thread!
			//   ib32 = subIdx*2 + wHalf; qs at +2 + ib32*4 (4 B), sg at +34 + ib32*4 (4 B)
			//   4-B aligned load via pairByte = (sB256>>1)*164:
			//     even: qs at +(ib32*4) (B64 -> align16), sg at +(32+ib32*4) (B64 -> align16)
			//     odd : qs at +(84+ib32*4) (B32!), sg at +(116+ib32*4) (B32!)
			a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 164)
			a.SLshlB32(sTmp1, sSubIdx, rdna4.SImm(3))
			a.SAddCoU32(sTmp0, sTmp0, sTmp1)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))

			a.VAndB32(vT0, rdna4.SImm(1), vLid)    // wHalf (0..1)
			a.VLshlAddU32(vT1, rdna4.VReg(vT0), rdna4.SImm(2), rdna4.VReg(vWOff)) // vWOff + wHalf*4
			a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0("m128_iq2s_odd")
			a.SClause(1)
			a.GlobalLoadB64(vC0+0, vT1, sPtrLo, 0)  // qs even
			a.GlobalLoadB64(vC0+2, vT1, sPtrLo, 32) // sg even
			a.SWaitLoadCnt(0)
			a.VAlignBitB32(vC0+0, rdna4.VReg(vC0+1), rdna4.VReg(vC0+0), rdna4.SImm(16))
			a.VAlignBitB32(vC0+1, rdna4.VReg(vC0+3), rdna4.VReg(vC0+2), rdna4.SImm(16))
			a.SBranch("m128_iq2s_have")
			a.Label("m128_iq2s_odd")
			a.SClause(1)
			a.GlobalLoadB32(vC0+0, vT1, sPtrLo, 84)  // qs odd (4-B aligned!)
			a.GlobalLoadB32(vC0+1, vT1, sPtrLo, 116) // sg odd (4-B aligned!)
			a.SWaitLoadCnt(0)
			a.Label("m128_iq2s_have")

			// Commit X to smemA (4x DSStoreB64!)
			a.SClause(3)
			a.DSStoreB64(vSmWrX0, vPrefX0+0, ldsA)
			a.DSStoreB64(vSmWrX0, vPrefX0+2, ldsA+8)
			a.DSStoreB64(vSmWrX0, vPrefX1+0, ldsA+uint16(64*smStrideB))
			a.DSStoreB64(vSmWrX0, vPrefX1+2, ldsA+uint16(64*smStrideB+8))

			// Extract qhB & scB from vMeta0..3 for ib32 = subIdx*2 + wHalf:
			//   loHalf = subIdx < 2 -> select(vMeta0, vMeta1); bitShift = (subIdx&1)*16 + wHalf*8
			a.SCmpLtU32(sSubIdx, rdna4.SImm(2))
			a.SCSelectB32(sTmp0, rdna4.SImm(0), rdna4.SImm(1))
			a.SAndB32(sTmp1, sSubIdx, rdna4.SImm(1))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(4)) // (subIdx & 1) * 16
			a.VLshlAddU32(vT2, rdna4.VReg(vT0), rdna4.SImm(3), sTmp1) // byteShift
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0("m128_hi_meta")
			a.VBfeU32(vC0+2, rdna4.VReg(vMeta0), rdna4.VReg(vT2), rdna4.SImm(8)) // qhB
			a.VBfeU32(vC0+3, rdna4.VReg(vMeta2), rdna4.VReg(vT2), rdna4.SImm(8)) // scB
			a.SBranch("m128_meta_sel")
			a.Label("m128_hi_meta")
			a.VBfeU32(vC0+2, rdna4.VReg(vMeta1), rdna4.VReg(vT2), rdna4.SImm(8))
			a.VBfeU32(vC0+3, rdna4.VReg(vMeta3), rdna4.VReg(vT2), rdna4.SImm(8))
			a.Label("m128_meta_sel")

			// sc3Lo in vC0+4, sc3Hi in vC0+5
			a.VAndB32(vT0, rdna4.SImm(15), vC0+3)
			a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
			a.VLshlAddU32(vC0+4, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))
			a.VLshrrevB32(vT0, rdna4.SImm(4), vC0+3)
			a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
			a.VLshlAddU32(vC0+5, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))

			// 4 groups -> 4x DSLoadB64(smemGrid) -> 4x DSStoreB64(smemB)!
			for grp := uint32(0); grp < 4; grp++ {
				a.VBfeU32(vT0, rdna4.VReg(vC0+0), rdna4.SImm(grp*8), rdna4.SImm(8))
				a.VBfeU32(vT1, rdna4.VReg(vC0+2), rdna4.SImm(grp*2), rdna4.SImm(2))
				a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(8), rdna4.VReg(vT0))
				a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
				a.DSLoadB64(vB0+grp*2, vT0, ldsGrid) // uses vB0..vB1 (8 VGPRs!)
			}
			a.SWaitDSCnt(0)
			for grp := uint32(0); grp < 4; grp++ {
				scReg := uint32(vC0 + 4)
				if grp >= 2 {
					scReg = vC0 + 5
				}
				a.VBfeU32(vT0, rdna4.VReg(vC0+1), rdna4.SImm(grp*8), rdna4.SImm(4))
				a.VBfeU32(vT1, rdna4.VReg(vC0+1), rdna4.SImm(grp*8+4), rdna4.SImm(4))
				emitSWAR4(vA+0, vB0+grp*2+0, scReg, vT0)
				emitSWAR4(vA+1, vB0+grp*2+1, scReg, vT1)
				a.DSStoreB64(vSmWrW, vA, ldsB+uint16(grp*8))
			}
		} else {
			// Tail M64 (1 thread/row): 8 groups (64 weights) per thread = 2x ib32 (ib32 = subIdx*2 + 0, +1)!
			a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 164)
			a.SLshlB32(sTmp1, sSubIdx, rdna4.SImm(3))
			a.SAddCoU32(sTmp0, sTmp0, sTmp1)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))

			a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0("tail_iq2s_odd")
			// even: 8 B of qs at +2..+9 -> B128 at +0 (bytes 0..15 -> u0,u1,u2); 8 B of sg at +34..+41 -> B128 at +32!
			a.SClause(1)
			a.GlobalLoadB128(vC0+0, vWOff, sPtrLo, 0)
			a.GlobalLoadB128(vC0+4, vWOff, sPtrLo, 32)
			a.SWaitLoadCnt(0)
			a.VAlignBitB32(vC0+0, rdna4.VReg(vC0+1), rdna4.VReg(vC0+0), rdna4.SImm(16)) // qs0
			a.VAlignBitB32(vC0+1, rdna4.VReg(vC0+2), rdna4.VReg(vC0+1), rdna4.SImm(16)) // qs1
			a.VAlignBitB32(vC0+2, rdna4.VReg(vC0+5), rdna4.VReg(vC0+4), rdna4.SImm(16)) // sg0
			a.VAlignBitB32(vC0+3, rdna4.VReg(vC0+6), rdna4.VReg(vC0+5), rdna4.SImm(16)) // sg1
			a.SBranch("tail_iq2s_have")
			a.Label("tail_iq2s_odd")
			// odd: 8 B of qs at +84..+91 (4-B aligned!), 8 B of sg at +116..+123 (4-B aligned!) -> 2x B64!
			a.SClause(1)
			a.GlobalLoadB64(vC0+0, vWOff, sPtrLo, 84)
			a.GlobalLoadB64(vC0+2, vWOff, sPtrLo, 116)
			a.SWaitLoadCnt(0)
			a.Label("tail_iq2s_have")

			// Commit X to smemA (2x DSStoreB64!)
			a.SClause(1)
			a.DSStoreB64(vSmWrX0, vPrefX0+0, ldsA)
			a.DSStoreB64(vSmWrX0, vPrefX0+2, ldsA+8)

			// Select 16-bit qh16 (vC0+4) and sc16 (vC0+5) for subIdx from vMeta0..3
			a.SCmpLtU32(sSubIdx, rdna4.SImm(2))
			a.SCSelectB32(sTmp0, rdna4.SImm(0), rdna4.SImm(1))
			a.SAndB32(sTmp1, sSubIdx, rdna4.SImm(1))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(4)) // 0 or 16
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0("tail_hi_meta")
			a.VLshrrevB32(vC0+4, sTmp1, vMeta0)
			a.VLshrrevB32(vC0+5, sTmp1, vMeta2)
			a.SBranch("tail_meta_sel")
			a.Label("tail_hi_meta")
			a.VLshrrevB32(vC0+4, sTmp1, vMeta1)
			a.VLshrrevB32(vC0+5, sTmp1, vMeta3)
			a.Label("tail_meta_sel")

			// Decode half h=0 (qs0, sg0, low byte of qh16/sc16) & h=1 (qs1, sg1, high byte)
			for h := uint32(0); h < 2; h++ {
				qsReg := vC0 + h
				sgReg := vC0 + 2 + h
				// sc3Lo -> vC0+6, sc3Hi -> vC0+7
				a.VBfeU32(vT0, rdna4.VReg(vC0+5), rdna4.SImm(h*8), rdna4.SImm(4))
				a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vC0+6, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))
				a.VBfeU32(vT0, rdna4.VReg(vC0+5), rdna4.SImm(h*8+4), rdna4.SImm(4))
				a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vC0+7, rdna4.VReg(vT0), rdna4.SImm(1), rdna4.VReg(vT0))

				for grp := uint32(0); grp < 4; grp++ {
					a.VBfeU32(vT0, rdna4.VReg(qsReg), rdna4.SImm(grp*8), rdna4.SImm(8))
					a.VBfeU32(vT1, rdna4.VReg(vC0+4), rdna4.SImm(h*8+grp*2), rdna4.SImm(2))
					a.VLshlAddU32(vT0, rdna4.VReg(vT1), rdna4.SImm(8), rdna4.VReg(vT0))
					a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
					a.DSLoadB64(vB0+grp*2, vT0, ldsGrid)
				}
				a.SWaitDSCnt(0)
				for grp := uint32(0); grp < 4; grp++ {
					scReg := uint32(vC0 + 6)
					if grp >= 2 {
						scReg = vC0 + 7
					}
					a.VBfeU32(vT0, rdna4.VReg(sgReg), rdna4.SImm(grp*8), rdna4.SImm(4))
					a.VBfeU32(vT1, rdna4.VReg(sgReg), rdna4.SImm(grp*8+4), rdna4.SImm(4))
					emitSWAR4(vA+0, vB0+grp*2+0, scReg, vT0)
					emitSWAR4(vA+1, vB0+grp*2+1, scReg, vT1)
					a.DSStoreB64(vSmWrW, vA, ldsB+uint16(h*32+grp*8))
				}
			}
		}
	} else {
		// IQ2_XXS (66 B/block = 2 B d + 8 x 8 B sub-blocks)
		if isM256 {
			// M256: 4 threads/row (wHalf = (lid&3)>>1, wQuad = lid&1)
			//   ib32 = subIdx*2 + wHalf; subByte = 2 + ib32*8 = 2 + subIdx*16 + wHalf*8
			//   qs16 at subByte + wQuad*2; aux1 at subByte + 4 (2x U16)
			a.SMulI32Lit(sTmp0, sB256, 66)
			a.SLshlB32(sTmp1, sSubIdx, rdna4.SImm(4)) // subIdx * 16 B
			a.SAddCoU32(sTmp0, sTmp0, sTmp1)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))

			a.VAndB32(vT0, rdna4.SImm(3), vLid)
			a.VLshrrevB32(vT1, rdna4.SImm(1), vT0) // wHalf
			a.VAndB32(vT2, rdna4.SImm(1), vT0)     // wQuad
			a.VLshlAddU32(vT1, rdna4.VReg(vT1), rdna4.SImm(3), rdna4.VReg(vWOff)) // vWOff + wHalf*8
			a.VLshlAddU32(vT3, rdna4.VReg(vT2), rdna4.SImm(1), rdna4.VReg(vT1))   // + wQuad*2
			a.SClause(2)
			a.GlobalLoadU16(vC0+0, vT3, sPtrLo, 2) // qs16
			a.GlobalLoadU16(vC0+1, vT1, sPtrLo, 6) // aux1 lo16
			a.GlobalLoadU16(vC0+2, vT1, sPtrLo, 8) // aux1 hi16
			a.SWaitLoadCnt(0)

			// Commit X
			a.SClause(3)
			a.DSStoreB64(vSmWrX0, vPrefX0+0, ldsA)
			a.DSStoreB64(vSmWrX0, vPrefX0+2, ldsA+8)
			a.DSStoreB64(vSmWrX0, vPrefX1+0, ldsA+uint16(128*smStrideB))
			a.DSStoreB64(vSmWrX0, vPrefX1+2, ldsA+uint16(128*smStrideB+8))

			a.VLshlAddU32(vC0+1, rdna4.VReg(vC0+2), rdna4.SImm(16), rdna4.VReg(vC0+1)) // aux1
			a.VLshrrevB32(vC0+3, rdna4.SImm(28), vC0+1)                                // scNib
			a.VLshlAddU32(vC0+3, rdna4.VReg(vC0+3), rdna4.SImm(1), rdna4.SImm(1))
			a.VLshlAddU32(vC0+3, rdna4.VReg(vC0+3), rdna4.SImm(1), rdna4.VReg(vC0+3)) // sc3
			a.VMulLoU32Lit(vC0+2, rdna4.VReg(vT2), 14)                                 // sgnBase = wQuad * 14

			for grp := uint32(0); grp < 2; grp++ {
				a.VBfeU32(vT0, rdna4.VReg(vC0+0), rdna4.SImm(grp*8), rdna4.SImm(8))
				a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
				a.DSLoadB64(vA+grp*2, vT0, ldsGrid)
				a.VAddNcU32(vT1, rdna4.SImm(grp*7), vC0+2)
				a.VBfeU32(vT1, rdna4.VReg(vC0+1), rdna4.VReg(vT1), rdna4.SImm(7))
				a.DSLoadU8(vC0+4+grp, vT1, ldsSigns)
			}
			a.SWaitDSCnt(0)
			for grp := uint32(0); grp < 2; grp++ {
				a.VAndB32(vT0, rdna4.SImm(15), vC0+4+grp)
				a.VLshrrevB32(vT1, rdna4.SImm(4), vC0+4+grp)
				emitSWAR4(vANxt+grp*2+0, vA+grp*2+0, vC0+3, vT0)
				emitSWAR4(vANxt+grp*2+1, vA+grp*2+1, vC0+3, vT1)
			}
			a.SClause(1)
			a.DSStoreB64(vSmWrW, vANxt+0, ldsB)
			a.DSStoreB64(vSmWrW, vANxt+2, ldsB+8)
		} else if !isTail {
			// M128 (2 threads/row, wHalf = lid&1): 1 sub-block (8 B: aux0, aux1) per thread!
			a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 132)
			a.SLshlB32(sTmp1, sSubIdx, rdna4.SImm(4))
			a.SAddCoU32(sTmp0, sTmp0, sTmp1)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))

			a.VAndB32(vT0, rdna4.SImm(1), vLid)
			a.VLshlAddU32(vT1, rdna4.VReg(vT0), rdna4.SImm(3), rdna4.VReg(vWOff))
			a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0("m128_xxs_odd")
			a.SClause(1)
			a.GlobalLoadB64(vC0+0, vT1, sPtrLo, 0)  // bytes 0..7
			a.GlobalLoadU16(vC0+2, vT1, sPtrLo, 8)  // bytes 8..9 (0 OOB even for K=256!)
			a.SWaitLoadCnt(0)
			a.VAlignBitB32(vC0+0, rdna4.VReg(vC0+1), rdna4.VReg(vC0+0), rdna4.SImm(16))
			a.VAlignBitB32(vC0+1, rdna4.VReg(vC0+2), rdna4.VReg(vC0+1), rdna4.SImm(16))
			a.SBranch("m128_xxs_have")
			a.Label("m128_xxs_odd")
			a.GlobalLoadB64(vC0+0, vT1, sPtrLo, 68) // 4-B aligned!
			a.SWaitLoadCnt(0)
			a.Label("m128_xxs_have")

			// Commit X
			a.SClause(3)
			a.DSStoreB64(vSmWrX0, vPrefX0+0, ldsA)
			a.DSStoreB64(vSmWrX0, vPrefX0+2, ldsA+8)
			a.DSStoreB64(vSmWrX0, vPrefX1+0, ldsA+uint16(64*smStrideB))
			a.DSStoreB64(vSmWrX0, vPrefX1+2, ldsA+uint16(64*smStrideB+8))

			a.VLshrrevB32(vC0+3, rdna4.SImm(28), vC0+1)
			a.VLshlAddU32(vC0+3, rdna4.VReg(vC0+3), rdna4.SImm(1), rdna4.SImm(1))
			a.VLshlAddU32(vC0+3, rdna4.VReg(vC0+3), rdna4.SImm(1), rdna4.VReg(vC0+3))

			for grp := uint32(0); grp < 4; grp++ {
				a.VBfeU32(vT0, rdna4.VReg(vC0+0), rdna4.SImm(grp*8), rdna4.SImm(8))
				a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
				a.DSLoadB64(vB0+grp*2, vT0, ldsGrid)
				a.VBfeU32(vT1, rdna4.VReg(vC0+1), rdna4.SImm(grp*7), rdna4.SImm(7))
				a.DSLoadU8(vC0+4+grp, vT1, ldsSigns)
			}
			a.SWaitDSCnt(0)
			for grp := uint32(0); grp < 4; grp++ {
				a.VAndB32(vT0, rdna4.SImm(15), vC0+4+grp)
				a.VLshrrevB32(vT1, rdna4.SImm(4), vC0+4+grp)
				emitSWAR4(vA+0, vB0+grp*2+0, vC0+3, vT0)
				emitSWAR4(vA+1, vB0+grp*2+1, vC0+3, vT1)
				a.DSStoreB64(vSmWrW, vA, ldsB+uint16(grp*8))
			}
		} else {
			// Tail M64 (1 thread/row): 2 sub-blocks (16 B: aux0_0, aux1_0, aux0_1, aux1_1) per thread!
			a.SLshrB32(sTmp0, sB256, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 132)
			a.SLshlB32(sTmp1, sSubIdx, rdna4.SImm(4))
			a.SAddCoU32(sTmp0, sTmp0, sTmp1)
			a.SAddCoU32(sPtrLo, sWGateBaseLo, sTmp0)
			a.SAddCoCiU32(sPtrHi, sWGateBaseHi, rdna4.SImm(0))

			a.SAndB32(sTmp1, sB256, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0("tail_xxs_odd")
			// even: bytes 2..17 -> B128 at +0 + U16 at +16 (0 OOB!)
			a.SClause(1)
			a.GlobalLoadB128(vC0+0, vWOff, sPtrLo, 0)
			a.GlobalLoadU16(vC0+4, vWOff, sPtrLo, 16)
			a.SWaitLoadCnt(0)
			for k := uint32(0); k < 4; k++ {
				a.VAlignBitB32(vC0+k, rdna4.VReg(vC0+k+1), rdna4.VReg(vC0+k), rdna4.SImm(16))
			}
			a.SBranch("tail_xxs_have")
			a.Label("tail_xxs_odd")
			// odd: bytes 68..83 (4-B aligned!) -> ONE single GlobalLoadB128!
			a.GlobalLoadB128(vC0+0, vWOff, sPtrLo, 68)
			a.SWaitLoadCnt(0)
			a.Label("tail_xxs_have")

			// Commit X
			a.SClause(1)
			a.DSStoreB64(vSmWrX0, vPrefX0+0, ldsA)
			a.DSStoreB64(vSmWrX0, vPrefX0+2, ldsA+8)

			for h := uint32(0); h < 2; h++ {
				aux0 := vC0 + h*2
				aux1 := vC0 + h*2 + 1
				a.VLshrrevB32(vC1+0, rdna4.SImm(28), aux1)
				a.VLshlAddU32(vC1+0, rdna4.VReg(vC1+0), rdna4.SImm(1), rdna4.SImm(1))
				a.VLshlAddU32(vC1+0, rdna4.VReg(vC1+0), rdna4.SImm(1), rdna4.VReg(vC1+0)) // sc3

				for grp := uint32(0); grp < 4; grp++ {
					a.VBfeU32(vT0, rdna4.VReg(aux0), rdna4.SImm(grp*8), rdna4.SImm(8))
					a.VLshlrevB32(vT0, rdna4.SImm(3), vT0)
					a.DSLoadB64(vB0+grp*2, vT0, ldsGrid)
					a.VBfeU32(vT1, rdna4.VReg(aux1), rdna4.SImm(grp*7), rdna4.SImm(7))
					a.DSLoadU8(vC1+4+grp, vT1, ldsSigns)
				}
				a.SWaitDSCnt(0)
				for grp := uint32(0); grp < 4; grp++ {
					a.VAndB32(vT0, rdna4.SImm(15), vC1+4+grp)
					a.VLshrrevB32(vT1, rdna4.SImm(4), vC1+4+grp)
					emitSWAR4(vA+0, vB0+grp*2+0, vC1+0, vT0)
					emitSWAR4(vA+1, vB0+grp*2+1, vC1+0, vT1)
					a.DSStoreB64(vSmWrW, vA, ldsB+uint16(h*32+grp*8))
				}
			}
		}
	}

	// Barrier before WMMA, run 32 S8 WMMAs + scale-accum with split-barrier!
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitWMMA64(true)

	a.SAddCoU32(sSubIdx, sSubIdx, rdna4.SImm(1))
	a.SCmpLtU32(sSubIdx, rdna4.SImm(4))
	a.SCBranchSCC1("sub_loop")

	// Next b256 block
	a.SAddCoU32(sB256, sB256, rdna4.SImm(1))
	a.SAddCoU32Lit(sKOuter, sKOuter, 256)
	a.SCmpLtU32(sKOuter, sK)
	a.SCBranchSCC1("kouter_loop")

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
		// M128 (8 waves) & M256 (16 waves), N_tile = 64:
		//   Stage 32 rows x 64 F32 (Gate -> ldsEpiG, Up -> ldsEpiU), then flush!
		//   subM = subID>>2 (0..3 or 0..1), subN = (subID>>1)&1, subIsUp = subID&1
		//   Store byte off: ((subM&1)*16 + rmBase) * 256 + (subN*32 + rnLane) * 4 + (subIsUp ? 8192 : 0)
		a.VLshrrevB32(vB0, rdna4.SImm(2), vT0) // subM
		a.VAndB32(vB1, rdna4.SImm(1), vB0)     // subMInH (0..1)
		a.VLshlrevB32(vB1, rdna4.SImm(4), vB1) // subMInH * 16
		a.VAddNcU32(vB1, rdna4.VReg(vB1), vT3) // r32Base = subMInH*16 + rmBase
		a.VLshlrevB32(vB1, rdna4.SImm(8), vB1) // * 256 bytes (64 F32/row)

		a.VLshrrevB32(vA, rdna4.SImm(1), vT0)
		a.VAndB32(vA, rdna4.SImm(1), vA)     // subN
		a.VLshlrevB32(vA, rdna4.SImm(5), vA) // subN * 32
		a.VAddNcU32(vA, rdna4.VReg(vA), vT2) // cLoc (hn=0; hn=1 adds +64 B)
		a.VLshlrevB32(vA, rdna4.SImm(2), vA)
		a.VAddNcU32(vSmWrW, rdna4.VReg(vB1), vA)

		// Uniform subID in sB256 & subMHalf in sSubIdx (both dead after K-loop!)
		a.VReadLaneB32(sB256, vT0, rdna4.SImm(0)) // uniform subID
		a.SAndB32(sTmp1, sB256, rdna4.SImm(1))    // uniform subIsUp
		a.SCmpEqU32(sTmp1, rdna4.SImm(0))
		a.SCBranchSCC1("epi_is_gate")
		a.VAddNcU32Lit(vSmWrW, uint32(ldsEpiU), vSmWrW)
		a.Label("epi_is_gate")

		nMHalves := uint32(1)
		nRR := uint32(4)
		rrShift := uint32(2)
		if isM256 {
			nMHalves = 2
			nRR = 2
			rrShift = 1
		}
		// Uniform subMHalf = subID >> 3 (0 or 1 for M256)
		a.SLshrB32(sSubIdx, sB256, rdna4.SImm(3))

		for hm := uint32(0); hm < 4; hm++ {
			for mHalf := uint32(0); mHalf < nMHalves; mHalf++ {
				if isM256 {
					a.SCmpEqU32(sSubIdx, rdna4.SImm(mHalf))
					a.SCBranchSCC0(fmt.Sprintf("skip_st_%d_%d", hm, mHalf))
				}
				for hn := uint32(0); hn < 2; hn++ {
					accBase := hm*16 + hn*8
					for e := uint32(0); e < 8; e++ {
						a.DSStoreB32(vSmWrW, accBase+e, uint16(e*256+hn*64))
					}
				}
				if isM256 {
					a.Label(fmt.Sprintf("skip_st_%d_%d", hm, mHalf))
				}
				a.SWaitDSCnt(0)
				a.SBarrier()

				// Flush nRR rows per wave (each wave handles 1 row x 64 cols = 2 x 32 lanes!)
				for rr := uint32(0); rr < nRR; rr++ {
					// r32 = (subID << rrShift) + rr (uniform across wave!)
					a.SLshlB32(sTmp1, sB256, rdna4.SImm(rrShift))
					if rr > 0 {
						a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(rr))
					}
					// mSub = mHalf*2 + (r32 >> 4); rIn16 = r32 & 15; mLoc = mLocalBase + mSub*64 + hm*16 + rIn16
					a.SLshrB32(sRowBytes, sTmp1, rdna4.SImm(4))
					if mHalf > 0 {
						a.SAddCoU32(sRowBytes, sRowBytes, rdna4.SImm(mHalf*2))
					}
					a.SLshlB32(sRowBytes, sRowBytes, rdna4.SImm(6))
					a.SAndB32(sKOuter, sTmp1, rdna4.SImm(15))
					a.SAddCoU32(sRowBytes, sRowBytes, sKOuter)
					if hm > 0 {
						a.SAddCoU32(sRowBytes, sRowBytes, rdna4.SImm(hm*16))
					}
					a.SAddCoU32(sRowBytes, sRowBytes, sMLocalBase) // mLoc
					a.SCmpLtU32(sRowBytes, sTokCnt)
					a.SCBranchSCC0(fmt.Sprintf("skip_row_%d_%d_%d", hm, mHalf, rr))

					// LDS byte offset = r32 * 256 + lane * 4
					a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(8))
					a.VLshlAddU32(vT4, rdna4.VReg(vT1), rdna4.SImm(2), sTmp1)
					a.SClause(3)
					a.DSLoadB32(vC0+0, vT4, ldsEpiG)     // g0
					a.DSLoadB32(vC0+1, vT4, ldsEpiU)     // u0
					a.DSLoadB32(vC0+2, vT4, ldsEpiG+128) // g1
					a.DSLoadB32(vC0+3, vT4, ldsEpiU+128) // u1
					a.SWaitDSCnt(0)

					// s0 = SiLU(g0)*u0, s1 = SiLU(g1)*u1 (exact IEEE-754 FDiv matching IR; clamp exponent <= 100 to avoid +Inf*0=NaN!)
					a.VMulF32(vT4, sNegLog2E, vC0+0)
					a.VMinNumF32(vT4, sFourThirds, vT4)
					a.VExpF32(vT4, rdna4.VReg(vT4))
					a.VAddF32(vT4, rdna4.SFltPos1, vT4)
					emitExactDiv(vT4, rdna4.SFltPos1, vT4)
					a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vT4)
					a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vC0+1) // s0

					a.VMulF32(vT4, sNegLog2E, vC0+2)
					a.VMinNumF32(vT4, sFourThirds, vT4)
					a.VExpF32(vT4, rdna4.VReg(vT4))
					a.VAddF32(vT4, rdna4.SFltPos1, vT4)
					emitExactDiv(vT4, rdna4.SFltPos1, vT4)
					a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vT4)
					a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vC0+3) // s1

					a.SAddCoU32(sRowBytes, sRowBytes, sOutOff)
					a.VMovB32(vC0+7, sRowBytes) // outRow

					tag := fmt.Sprintf("e_%d_%d_%d", hm, mHalf, rr)
					if quantBlk == 64 {
						a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
						a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
						a.VMaxNumF32(vC0+4, rdna4.VReg(vC0+4), vC0+5)
						rdna4.EmitWave32ReduceMaxF32(a, vC0+4, vT4)
						emitPackStore32(vC0+0, vC0+4, vC0+7, 0, true, 0, tag+"_0")
						emitPackStore32(vC0+2, vC0+4, vC0+7, 32, false, 0, tag+"_1")
					} else {
						a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
						a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
						rdna4.EmitWave32ReduceMaxF32(a, vC0+4, vT4)
						rdna4.EmitWave32ReduceMaxF32(a, vC0+5, vT4)
						emitPackStore32(vC0+0, vC0+4, vC0+7, 0, true, 0, tag+"_0")
						emitPackStore32(vC0+2, vC0+5, vC0+7, 32, true, 1, tag+"_1")
					}
					a.Label(fmt.Sprintf("skip_row_%d_%d_%d", hm, mHalf, rr))
				}
				if hm < 3 || mHalf+1 < nMHalves {
					a.SBarrier()
				}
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
					a.VMinNumF32(vT4, sFourThirds, vT4)
					a.VExpF32(vT4, rdna4.VReg(vT4))
					a.VAddF32(vT4, rdna4.SFltPos1, vT4)
					emitExactDiv(vT4, rdna4.SFltPos1, vT4)
					a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vT4)
					a.VMulF32(vC0+0, rdna4.VReg(vC0+0), vC0+1)

					a.VMulF32(vT4, sNegLog2E, vC0+2)
					a.VMinNumF32(vT4, sFourThirds, vT4)
					a.VExpF32(vT4, rdna4.VReg(vT4))
					a.VAddF32(vT4, rdna4.SFltPos1, vT4)
					emitExactDiv(vT4, rdna4.SFltPos1, vT4)
					a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vT4)
					a.VMulF32(vC0+2, rdna4.VReg(vC0+2), vC0+3)

					tag := fmt.Sprintf("te_%d_%d_%d", hm, rr, pair)
					if quantBlk == 64 {
						a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
						a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
						a.VMaxNumF32(vC0+4, rdna4.VReg(vC0+4), vC0+5)
						rdna4.EmitWave32ReduceMaxF32(a, vC0+4, vT4)
						emitPackStore32(vC0+0, vC0+4, vC0+7, pair*64, true, pair, tag+"_0")
						emitPackStore32(vC0+2, vC0+4, vC0+7, pair*64+32, false, pair, tag+"_1")
					} else {
						a.VAndB32Lit(vC0+4, 0x7FFFFFFF, vC0+0)
						a.VAndB32Lit(vC0+5, 0x7FFFFFFF, vC0+2)
						rdna4.EmitWave32ReduceMaxF32(a, vC0+4, vT4)
						rdna4.EmitWave32ReduceMaxF32(a, vC0+5, vT4)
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

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGroupedFusedMoEGateUpRawSpec(%s, q=%d, m=%d): %v", gType, quantBlk, mTile, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   128,
		SGPRCount:   64,
		LDSBytes:    ldsBytes,
		KernargSize: 88,
		MaxWGSize:   localX,
		EnableWGIdY: true,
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
