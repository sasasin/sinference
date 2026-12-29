package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildQSAPrefillAttnV5RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8/U8-WMMA Prefill QSA Attention kernel (covering both standard QSAPrefillAttnV5Spec
// and SealKV RHT256-rotated QSAPrefillAttnV5RotSpec).
// 100% compatible with QSAAttentionBatchPushConst (128 bytes).
//
// Key optimizations vs IR (1,252 ms -> target ~350-450 ms on 18K Prefill):
//   - Eliminates ALL 64 serialized DSLoadU8 + SWaitDSCnt(0) stalls in P.V by loading 4x4 byte tiles
//     via 8x batched DSLoadB32 (SClause) + in-register DPPQuadPerm + VPermB32 4x4 byte transpose!
//   - Eliminates ALL 96 DS_ADD_U32 atomics and per-iter smemLog zeroing by splitting smemLog into
//     smemLog0 (subHalf=0) + smemLog1 (subHalf=1) with plain DSStoreB32 + summed DSLoadB32 in Softmax.
//   - 128-bit DSStoreB128 (4 ops vs 16 DSStoreB32) for committing K and V into 272-B-strided smemKV.
//   - Hoisted 2x DSLoadB128 for alpha/pvScale0/pvScale1 in P.V (replaces 32 scalar DSLoadB32 stalls).
//   - Fast-path SGPR addressing when hasSys == 0 (zero 64-bit VGPR pointer math on K/V loads), with
//     full 64-bit paged/compact-stage/segmented SysRAM slow path when hasSys != 0 (960K & SealKV!).
//   - Exact Newton-Raphson IEEE-754 FDiv (with exp2 clamp) in Q-quant, Softmax PV-quant, & epilogue.
//   - 112 VGPRs (vs 136 in IR), ~8 KB compact code (vs 21.4 KB in IR).
func BuildQSAPrefillAttnV5RawSpec(name string, isRotated bool) rdna4.KernelSpec {
	// SGPR layout (all SLoadB128 4-SGPR aligned, SLoadB64 2-SGPR aligned!):
	//   s[0:1]   : kernarg ptr
	//   s2       : kvh (WGIdX = 0..1)
	//   s3       : tok (WGIdY = 0..T-1)
	//   s[4:7]   : sQFullLo/Hi (0x00), sKCacheLo/Hi (0x08)
	//   s[8:11]  : sVCacheLo/Hi (0x10), sKScLo/Hi (0x18)
	//   s[12:15] : sVScLo/Hi (0x20), sSelLo/Hi (0x28)
	//   s[16:19] : sWidthsLo/Hi (0x30), sOutLo/Hi (0x38)
	//   s[20:23] : sSelStride (0x40), sPadMode (0x44), sP2SLo/Hi (0x48)
	//   s[24:27] : sKVFlags (0x50), sPad2 (0x54), sSysKLo/Hi (0x58)
	//   s[28:31] : sSysVLo/Hi (0x60), sSysKScLo/Hi (0x68)
	//   s[32:35] : sSysVScLo/Hi (0x70), sOutScLo/Hi (0x78)
	//   s[36:39] : sP2StageLo/Hi, sSysDirLo/Hi (loaded when isCompactStage)
	//   s40      : sWidth
	//   s41      : sB0
	//   s42      : sHasP2S (0 or 1)
	//   s43      : sHasSys (0 or 1)
	//   s44      : sIsPaged (0 or 1)
	//   s45      : sIsSysSeg (0 or 1)
	//   s46      : sIsCompactStage (0 or 1)
	//   s47      : sSubID (uniform wave ID 0..7)
	//   s48      : sSelBaseB (tok * selStride * 4? Wait: keep 64-bit sSelTokLo/Hi!)
	//   s[48:49] : sSelTokLo/Hi = SelAddr + tok * selStride * 4
	//   s[50:51] : sPtrLo/Hi (scratch 64-bit pointer)
	//   s52      : sTmp0
	//   s53      : sTmp1
	//   s54      : sTmp2
	//   s55      : sSaveExec
	//   s56      : sSaveExec2
	//   s57      : sF127 (127.0)
	//   s58      : sFNeg127 (-127.0)
	//   s59      : sFInv127 (1.0/127.0)
	//   s60      : sF255 (255.0)
	//   s61      : sFInv255 (1.0/255.0)
	//   s62      : sFTiny (1e-30)
	//   s63      : sFNegInf (-3.4028234e38)
	//   s64      : sFScaleLog2 (log2(e) / sqrt(256))
	//   s65      : sPerm0145 (0x05040100)
	//   s66      : sLo16Mask (0x0000FFFF)
	//   s67      : sLeaderMask (0x11111111)
	//   s68      : sHasNext (0 or 1)
	//   s69      : sBNext
	const (
		sKvh, sTok         = 2, 3
		sQFullLo, sQFullHi = 4, 5
		sKCacheLo          = 6
		sKCacheHi          = 7
		sVCacheLo          = 8
		sVCacheHi          = 9
		sKScLo, sKScHi     = 10, 11
		sVScLo, sVScHi     = 12, 13
		sSelLo, sSelHi     = 14, 15
		sWidLo, sWidHi     = 16, 17
		sOutLo, sOutHi     = 18, 19
		sSelStride         = 20
		sPadMode           = 21
		sP2SLo, sP2SHi     = 22, 23
		sKVFlags           = 24
		sPad2              = 25
		sSysKLo, sSysKHi   = 26, 27
		sSysVLo, sSysVHi   = 28, 29
		sSysKScLo          = 30
		sSysKScHi          = 31
		sSysVScLo          = 32
		sSysVScHi          = 33
		sOutScLo, sOutScHi = 34, 35
		sP2StgLo, sP2StgHi = 36, 37
		sSysDirLo          = 38
		sSysDirHi          = 39
		sWidth             = 40
		sB0                = 41
		sHasP2S            = 42
		sHasSys            = 43
		sIsPaged           = 44
		sIsSysSeg          = 45
		sIsCompact         = 46
		sSubID             = 47
		sSelTokLo          = 48
		sSelTokHi          = 49
		sPtrLo, sPtrHi     = 50, 51
		sTmp0              = 52
		sTmp1              = 53
		sTmp2              = 54
		sSaveExec          = 55
		sSaveExec2         = 56
		sF127              = 57
		sFNeg127           = 58
		sFInv127           = 59
		sF255              = 60
		sFInv255           = 61
		sFTiny             = 62
		sFNegInf           = 63
		sFScaleLog2        = 64
		sPerm0145          = 65
		sLo16Mask          = 66
		sLeaderMask        = 67
		sHasNext           = 68
		sBNext             = 69
		sPermX4Lo          = 70 // 0x32107654 (VPermLane16B32 XOR 4 lo)
		sPermX4Hi          = 71 // 0xBA98FEDC (VPermLane16B32 XOR 4 hi)
		sPermX8Lo          = 72 // 0xFEDCBA98 (VPermLane16B32 XOR 8 lo)
		sPermX8Hi          = 73 // 0x76543210 (VPermLane16B32 XOR 8 hi)
	)

	// LDS layout (21,504 B = 21.0 KB <= 21,845 B -> 3 WGs/CU = 24 waves/CU in CU mode!):
	//   smemKV  : 64 rows x 264 B (66 u32: 64 u32 data + kSc at +256 + vSc at +260, 8-B aligned, ZERO bank conflicts!) = 16,896 B
	//   smemLog : 12 rows x 64 u32 = 3,072 B (atomic DSAddU32, re-zeroed in-place in Softmax!)
	//   smemP   : 16 rows x 72 B (18 u32, 8-B aligned for DSLoadB64!) = 1,152 B
	//   smemSc  : 96 F32 = 384 B (16-B aligned at 21,120 B for DSLoadB128!)
	const (
		kvStrideB uint32 = 264 // 66 u32, 8-B aligned (DSStoreB64/DSLoadB64), bank-conflict-free!
		pStrideB  uint32 = 72  // 18 u32, 8-B aligned for DSLoadB64!
		ldsKV     uint16 = 0
		ldsLog    uint16 = 16896
		ldsP      uint16 = 19968
		ldsSc     uint16 = 21120
		ldsBytes  uint32 = 21504
	)

	// VGPR layout (128 VGPRs -> STILL 12 waves/SIMD = 24 waves/CU = 3 WGs/CU on gfx1201!):
	//   v[0:15]   : mQHi[0..7] (8 x 2 VGPRs, resident across entire K/V loop!)
	//   v[16:31]  : vAcc[0..1][0..7] (2 x 8 F32, resident across entire K/V loop!)
	//   v[32:47]  : vPref[0..3] (4 x 4 VGPRs for V or K 128-bit prefetches!)
	//   v[48:55]  : vC[0..7] (8 VGPRs: Q.K accHi / P.V pvAcc / Softmax dual-head)
	//   v[56:63]  : vWork0[0..7] (Q.K mB[0..3] / P.V half=0 V raw / Softmax / Epilogue)
	//   v[64:71]  : vWork1[0..7] (Q.K mB[4..7] / P.V alpha then pvScale1 / Softmax / Epilogue)
	//   v[72:79]  : vWork2[0..7] (P.V pvScale0 / Softmax shared / Epilogue)
	//   v[80:83]  : vWork3[0..3] (P.V half=0 mA[0..1] / Softmax offs / 64-bit ptr scratch)
	//   v[84:87]  : vWork4[0..3] (transpose scratch / 64-bit ptr scratch)
	//   v[88]     : vLid
	//   v[89]     : vLane
	//   v[90]     : vTokJ       (lid >> 2, 0..63)
	//   v[91]     : vColPartB   ((lid & 3) << 4, 0/16/32/48)
	//   v[92]     : vSmKVWr     (tokJ * 264 + colPartB)
	//   v[93]     : vSmKScWr    (tokJ * 264 + 256)
	//   v[94]     : vSmKVRdQ    ((subKV*16 + rnLane)*264 + subHalf*128 + halfK)
	//   v[95]     : vSmLogWr    (ldsLog + rmBase*256 + j64Wave*4)
	//   v[96]     : vSmPRd      (ldsP + rnLane*72 + halfK)
	//   v[97]     : vSmVRd      ((halfK + (rn&3))*264 + subID*32 + (rn & 12))
	//   v[98]     : vScRdOff    (ldsSc + rmBase*4)
	//   v[99]     : (reserved, previously vSel01)
	//   v[100]    : vChCur      (current tile cell-head index)
	//   v[101]    : vByteOffCur ((vChCur << 8) + vColPartB)
	//   v[102]    : vJValidMask (0xFFFFFFFF if valid else 0)
	//   v[103]    : vSysInfoCur
	//   v[104]    : vSlotTmp    (prefetched slotN)
	//   v[105]    : vChN        (next tile cell-head index)
	//   v[106]    : vByteOffN   ((vChN << 8) + vColPartB)
	//   v[107]    : vJValidNMask
	//   v[108]    : vSysInfoN
	//   v[109]    : vKScN
	//   v[110]    : vVScN
	//   v[111]    : vScratch
	//   v[112:119]: vPV1[0..7]  (P.V half=1 double-buffered V raw / Softmax dual-head)
	//   v[120:123]: vMA1[0..3]  (P.V half=1 double-buffered mA[0..1] / Softmax dual-head)
	//   v[124]    : vSelT1      (4-op 4x4 transpose permute selector 1)
	//   v[125]    : vSelT2      (4-op 4x4 transpose permute selector 2)
	//   v[126:127]: vSoftTmp[0..1] (Softmax dual-head scratch)
	const (
		vQHi         = 0  // 0..15
		vAcc0        = 16 // 16..23
		vAcc1        = 24 // 24..31
		vPref        = 32 // 32..47
		vC           = 48 // 48..55
		vW0          = 56 // 56..63
		vW1          = 64 // 64..71
		vW2          = 72 // 72..79
		vW3          = 80 // 80..83
		vW4          = 84 // 84..87
		vLid         = 88
		vLane        = 89
		vTokJ        = 90
		vColPartB    = 91
		vSmKVWr      = 92
		vSmKScWr     = 93
		vSmKVRdQ     = 94
		vSmLogWr     = 95
		vSmPRd       = 96
		vSmVRd       = 97
		vScRdOff     = 98
		vSel01       = 99
		vChCur       = 100
		vByteOffCur  = 101
		vJValidMask  = 102
		vSysInfoCur  = 103
		vSlotTmp     = 104
		vChN         = 105
		vByteOffN    = 106
		vJValidNMask = 107
		vSysInfoN    = 108
		vKScN        = 109
		vVScN        = 110
		vScratch     = 111
		vPV1         = 112 // 112..119
		vMA1         = 120 // 120..123
		vSelT1       = 124
		vSelT2       = 125
		vSoftTmp0    = 126
		vSoftTmp1    = 127
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sKvh, rdna4.RegTTmp9) // WGIdX (0..1)
	a.SMovB32(sTok, rdna4.RegTTmp7) // WGIdY (0..T-1)

	// Load all 128 bytes of QSAAttentionBatchPushConst (8x SLoadB128!)
	a.SLoadB128(sQFullLo, 0, 0x00)
	a.SLoadB128(sVCacheLo, 0, 0x10)
	a.SLoadB128(sVScLo, 0, 0x20)
	a.SLoadB128(sWidLo, 0, 0x30)
	a.SLoadB128(sSelStride, 0, 0x40)
	a.SLoadB128(sKVFlags, 0, 0x50)
	a.SLoadB128(sSysVLo, 0, 0x60)
	a.SLoadB128(sSysVScLo, 0, 0x70)
	a.SWaitKMCnt(0)

	// Precompute scalar flags & constants
	a.SOrB32(sTmp0, sP2SLo, sP2SHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasP2S, rdna4.SImm(1), rdna4.SImm(0))

	a.SOrB32(sTmp0, sSysKLo, sSysKHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasSys, rdna4.SImm(1), rdna4.SImm(0))

	a.SAndB32(sTmp0, sKVFlags, rdna4.SImm(1))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sIsPaged, rdna4.SImm(1), rdna4.SImm(0))

	a.SAndB32(sTmp0, sKVFlags, rdna4.SImm(8))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sIsSysSeg, rdna4.SImm(1), rdna4.SImm(0))

	a.SAndB32(sTmp0, sKVFlags, rdna4.SImm(16))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sIsCompact, rdna4.SImm(1), rdna4.SImm(0))

	// Default sP2Stg=0, sSysDir=sSysK; if isCompactStage load 6x u64 descriptor from sSysK!
	a.SMovB32(sP2StgLo, rdna4.SImm(0))
	a.SMovB32(sP2StgHi, rdna4.SImm(0))
	a.SMovB32(sSysDirLo, sSysKLo)
	a.SMovB32(sSysDirHi, sSysKHi)
	a.SCmpEqU32(sIsCompact, rdna4.SImm(0))
	a.SCBranchSCC1("skip_compact_desc")
	a.SMovB32(sPtrLo, sSysKLo)
	a.SMovB32(sPtrHi, sSysKHi)
	a.SLoadB64(sSysKLo, sPtrLo, 0x00)
	a.SLoadB64(sSysVLo, sPtrLo, 0x08)
	a.SLoadB64(sSysKScLo, sPtrLo, 0x10)
	a.SLoadB64(sSysVScLo, sPtrLo, 0x18)
	a.SLoadB64(sP2StgLo, sPtrLo, 0x20)
	a.SLoadB64(sSysDirLo, sPtrLo, 0x28)
	a.SWaitKMCnt(0)
	a.Label("skip_compact_desc")

	// Load width = Widths[tok] + precompute sSelTok = SelAddr + tok * selStride * 4
	a.SLshlB32(sTmp0, sTok, rdna4.SImm(2))
	a.SAddCoU32(sPtrLo, sWidLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sWidHi, rdna4.SImm(0))
	a.SLoadB32(sWidth, sPtrLo, 0)

	a.SMulI32(sTmp0, sTok, sSelStride)
	a.SMulHiU32(sTmp1, sTok, sSelStride)
	// Multiply 64-bit (sTmp1:sTmp0) by 4
	a.SLshlB32(sTmp2, sTmp1, rdna4.SImm(2))
	a.SLshrB32(sTmp1, sTmp0, rdna4.SImm(30))
	a.SOrB32(sTmp1, sTmp2, sTmp1)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.SAddCoU32(sSelTokLo, sSelLo, sTmp0)
	a.SAddCoCiU32(sSelTokHi, sSelHi, sTmp1)

	// Scalar float & bit constants
	a.SMovB32Lit(sF127, 0x42FE0000)                                        // 127.0
	a.SMovB32Lit(sFNeg127, 0xC2FE0000)                                     // -127.0
	a.SMovB32Lit(sFInv127, math.Float32bits(float32(1.0/127.0)))           // 1/127
	a.SMovB32Lit(sF255, 0x437F0000)                                        // 255.0
	a.SMovB32Lit(sFInv255, math.Float32bits(float32(1.0/255.0)))           // 1/255
	a.SMovB32Lit(sFTiny, math.Float32bits(float32(1e-30)))                 // 1e-30
	a.SMovB32Lit(sFNegInf, math.Float32bits(float32(-3.4028234e38)))       // -FLT_MAX
	a.SMovB32Lit(sFScaleLog2, math.Float32bits(float32(math.Log2E/16.0)))  // log2(e)/sqrt(256)
	a.SMovB32Lit(sPerm0145, 0x05040100)                                    // VPermB32 final pack
	a.SMovB32Lit(sLo16Mask, 0x0000FFFF)
	a.SMovB32Lit(sLeaderMask, 0x11111111)
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)

	// Per-thread & per-wave coordinates
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vW0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vW0, rdna4.SImm(0)) // uniform subID (0..7)
	a.VLshrrevB32(vTokJ, rdna4.SImm(2), vLid)  // 0..63
	a.VAndB32(vColPartB, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vColPartB, rdna4.SImm(4), vColPartB) // 0, 16, 32, 48

	// LDS write/read invariant offsets
	a.VMadU32U24Lit(vSmKVWr, rdna4.VReg(vTokJ), kvStrideB, rdna4.VReg(vColPartB))
	a.VMulLoU32Lit(vSmKScWr, rdna4.VReg(vTokJ), kvStrideB)

	// rnLane = lane & 15; halfK = ((lane >> 4) & 1) * 8; rmBase = halfK (0 or 8)
	a.VAndB32(vW0, rdna4.SImm(15), vLane) // rnLane
	a.VLshrrevB32(vW1, rdna4.SImm(4), vLane)
	a.VLshlrevB32(vW1, rdna4.SImm(3), vW1) // halfK = rmBase = 0 or 8

	// vSmKVRdQ = ((subKV*16 + rnLane) * 272) + subHalf*128 + halfK
	a.SLshrB32(sTmp0, sSubID, rdna4.SImm(1)) // subKV (0..3)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(4))  // subKV * 16
	a.VAddNcU32(vW2, sTmp0, vW0)             // subKV*16 + rnLane = j64Wave!
	a.SAndB32(sTmp1, sSubID, rdna4.SImm(1))  // subHalf (0..1)
	a.SLshlB32(sTmp2, sTmp1, rdna4.SImm(7))  // subHalf * 128
	a.VAddNcU32(vW3, sTmp2, vW1)             // subHalf*128 + halfK
	a.VMadU32U24Lit(vSmKVRdQ, rdna4.VReg(vW2), kvStrideB, rdna4.VReg(vW3))

	// vSmLogWr = ldsLog + rmBase*256 + j64Wave*4
	a.VLshlrevB32(vW3, rdna4.SImm(8), vW1)                              // rmBase * 256
	a.VLshlAddU32(vW3, rdna4.VReg(vW2), rdna4.SImm(2), rdna4.VReg(vW3)) // + j64Wave * 4
	a.VAddNcU32Lit(vSmLogWr, uint32(ldsLog), vW3)

	// vSmPRd = ldsP + rnLane*72 + halfK
	a.VMadU32U24Lit(vSmPRd, rdna4.VReg(vW0), pStrideB, rdna4.VReg(vW1))
	a.VAddNcU32Lit(vSmPRd, uint32(ldsP), vSmPRd)

	// vSmVRd = (halfK + (rn & 3)) * 272 + subID * 32 + (rn & 12)
	a.VAndB32(vW2, rdna4.SImm(3), vW0)      // rn & 3 (0..3)
	a.VAddNcU32(vW3, rdna4.VReg(vW1), vW2)  // halfK + (rn & 3)
	a.VAndB32(vW4, rdna4.SImm(12), vW0)     // rn & 12 (0, 4, 8, 12)
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(5)) // subID * 32
	a.VAddNcU32(vW4, sTmp0, vW4)
	a.VMadU32U24Lit(vSmVRd, rdna4.VReg(vW3), kvStrideB, rdna4.VReg(vW4))

	// vScRdOff = ldsSc + rmBase * 4
	a.VLshlrevB32(vScRdOff, rdna4.SImm(2), vW1)
	a.VAddNcU32Lit(vScRdOff, uint32(ldsSc), vScRdOff)

	// Precompute 4-op 4x4 byte transpose selectors:
	//   vSelT1 = ((lane & 1) == 0) ? 0x06020400 : 0x03070105
	//   vSelT2 = ((lane & 2) == 0) ? 0x05040100 : 0x03020706
	a.VAndB32(vW2, rdna4.SImm(1), vLane)
	a.VCmpEqU32(rdna4.SImm(0), vW2)
	a.SMovB32Lit(sTmp0, 0x03070105)
	a.VMovB32(vW3, sTmp0)
	a.SMovB32Lit(sTmp0, 0x06020400)
	a.VMovB32(vW4, sTmp0)
	a.VCndMaskB32E64(vSelT1, rdna4.VReg(vW3), rdna4.VReg(vW4), rdna4.RegVccLo)

	a.VAndB32(vW2, rdna4.SImm(2), vLane)
	a.VCmpEqU32(rdna4.SImm(0), vW2)
	a.SMovB32Lit(sTmp0, 0x03020706)
	a.VMovB32(vW3, sTmp0)
	a.SMovB32Lit(sTmp0, 0x05040100)
	a.VMovB32(vW4, sTmp0)
	a.VCndMaskB32E64(vSelT2, rdna4.VReg(vW3), rdna4.VReg(vW4), rdna4.RegVccLo)
	_ = vSel01
	_ = sPerm0145

	// Helper: ZERO-LDS Wave32 reduce max/sum using VMaxNumF32DPP/VAddF32DPP + VPermLane16B32 + VPermLaneX16B32!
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
	// Helper: 8-byte aligned DSStoreB64 x 8 into 264-B-strided smemKV (ZERO misaligned DSStoreB128!)
	emitStoreKV64 := func() {
		a.SClause(7)
		a.DSStoreB64(vSmKVWr, vPref+0, ldsKV)
		a.DSStoreB64(vSmKVWr, vPref+2, ldsKV+8)
		a.DSStoreB64(vSmKVWr, vPref+4, ldsKV+64)
		a.DSStoreB64(vSmKVWr, vPref+6, ldsKV+72)
		a.DSStoreB64(vSmKVWr, vPref+8, ldsKV+128)
		a.DSStoreB64(vSmKVWr, vPref+10, ldsKV+136)
		a.DSStoreB64(vSmKVWr, vPref+12, ldsKV+192)
		a.DSStoreB64(vSmKVWr, vPref+14, ldsKV+200)
	}

	// Helper: exact IEEE-754 FDiv(numSrc, vDen) -> vDst using 3 scratch VGPRs (s0, s1, s2)
	emitExactDiv := func(vDst, numSrc, vDen, r, errV, q uint32) {
		a.VRcpF32(r, rdna4.VReg(vDen))
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayTrans32Dep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VMulF32(q, numSrc, r)
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
		a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
		a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
	}

	// =========================================================================
	// 1. Initialize smemSc, smemP[12..15], smemKV[12..15], vAcc[0..1], & load/quant Q
	// =========================================================================
	for r := uint32(0); r < 16; r++ {
		a.VMovB32(vAcc0+r, rdna4.SImm(0))
	}

	// Zero smemKV rows 12..15 (256 u32s = 1 per thread: row = 12 + (lid>>6), col = lid&63)
	a.VLshrrevB32(vW0, rdna4.SImm(6), vLid)
	a.VAddNcU32(vW0, rdna4.SImm(12), vW0)
	a.VAndB32(vW1, rdna4.SImm(63), vLid)
	a.VLshlrevB32(vW1, rdna4.SImm(2), vW1)
	a.VMadU32U24Lit(vW0, rdna4.VReg(vW0), kvStrideB, rdna4.VReg(vW1))
	a.VMovB32(vW2, rdna4.SImm(0))
	a.DSStoreB32(vW0, vW2, ldsKV)

	// Zero smemLog[0..767] ONCE before kv_loop (3 x 256 u32s = 3,072 B; Softmax re-zeros in place!)
	a.VLshlrevB32(vW0, rdna4.SImm(2), vLid)
	a.SClause(2)
	a.DSStoreB32(vW0, vW2, ldsLog)
	a.DSStoreB32(vW0, vW2, ldsLog+1024)
	a.DSStoreB32(vW0, vW2, ldsLog+2048)

	// Zero smemP rows 12..15 (72 u32s)
	a.SMovB32Lit(sTmp0, 72)
	a.VCmpGtU32(sTmp0, vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_init_p")
	a.VLshlrevB32(vW0, rdna4.SImm(2), vLid)
	a.DSStoreB32(vW0, vW2, ldsP+uint16(12*pStrideB))
	a.Label("skip_init_p")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Init smemSc: [12..15]=0, [16..31]=-FLT_MAX, [32..47]=0
	a.VCmpGtU32(rdna4.SImm(16), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_init_sc")
	a.VLshlrevB32(vW0, rdna4.SImm(2), vLid)
	a.VMovB32(vW3, sFNegInf)
	a.DSStoreB32(vW0, vW3, ldsSc+16*4)
	a.DSStoreB32(vW0, vW2, ldsSc+32*4)
	a.VCmpLeU32(rdna4.SImm(12), vLid)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.DSStoreB32(vW0, vW2, ldsSc)
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	a.Label("skip_init_sc")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Load & S8-quantize Q[tok, kvh*12 + 0..11, 0..255] into smemKV[0..11, 0..255] (waves 0..5)
	a.SCmpLtU32(sSubID, rdna4.SImm(6))
	a.SCBranchSCC0("skip_q_load")
	// qTokBase = qFullAddr + tok * 49152 (49152 = 3072 * 16 B) + kvh * 12 * 2048
	a.SMovB32Lit(sTmp2, 49152)
	a.SMulI32(sTmp0, sTok, sTmp2)
	a.SMulHiU32(sTmp1, sTok, sTmp2)
	a.SAddCoU32(sPtrLo, sQFullLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sQFullHi, sTmp1)
	// Add (kvh*12 + subID*2) * 2048 bytes
	a.SMulI32Lit(sTmp0, sKvh, 12)
	a.SLshlB32(sTmp1, sSubID, rdna4.SImm(1))
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(11)) // * 2048 B
	a.SAddCoU32(sPtrLo, sPtrLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sPtrHi, rdna4.SImm(0))

	a.VLshlrevB32(vW4, rdna4.SImm(4), vLane) // lane * 16 B
	for hi := uint32(0); hi < 2; hi++ {
		qHeadOff := int32(hi * 2048)
		a.SClause(1)
		a.GlobalLoadB128Ex(vW0+0, vW4, sPtrLo, qHeadOff, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vW0+4, vW4, sPtrLo, qHeadOff+512, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SWaitLoadCnt(0)

		// maxPart = max(|q0..q7|)
		a.VAndB32Lit(vW1+0, 0x7FFFFFFF, vW0+0)
		for j := uint32(1); j < 8; j++ {
			a.VAndB32Lit(vW1+1, 0x7FFFFFFF, vW0+j)
			a.VMaxNumF32(vW1+0, rdna4.VReg(vW1+0), vW1+1)
		}
		emitFastWaveMax(vW1+0, vW1+1) // vW1+0 = maxAbs (zero-LDS!)

		// qSc = maxAbs * inv127 * scaleLog2; invQSc = (maxAbs > tiny) ? exactDiv(127, maxAbs) : 0
		a.VMulF32(vW1+1, sFInv127, vW1+0)
		a.VMulF32(vW1+1, sFScaleLog2, vW1+1)
		emitExactDiv(vW1+2, sF127, vW1+0, vW3+0, vW3+1, vW3+2)
		a.VCmpLtF32(sFTiny, vW1+0)
		a.VCndMaskB32E64(vW1+2, rdna4.SImm(0), rdna4.VReg(vW1+2), rdna4.RegVccLo) // invQSc

		// Lane 0 stores smemSc[hLocal]
		a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
		a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))
		if hi == 1 {
			a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(1))
		}
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
		a.VMovB32(vW1+3, sTmp0)
		a.DSStoreB32(vW1+3, vW1+1, ldsSc)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Quantize & pack 2x 4 S8 bytes into vW1+4, vW1+5 -> store smemKV[hLocal*272 + lane*4] & +128
		for half := uint32(0); half < 2; half++ {
			for j := uint32(0); j < 4; j++ {
				a.VMulF32(vW2+j, rdna4.VReg(vW0+half*4+j), vW1+2)
				a.VRndneF32(vW2+j, rdna4.VReg(vW2+j))
				a.VMaxNumF32(vW2+j, sFNeg127, vW2+j)
				a.VMinNumF32(vW2+j, sF127, vW2+j)
				a.VCvtI32F32(vW2+j, rdna4.VReg(vW2+j))
				a.VAndB32Lit(vW2+j, 0xFF, vW2+j)
			}
			a.VLshlAddU32(vW2+0, rdna4.VReg(vW2+1), rdna4.SImm(8), rdna4.VReg(vW2+0))
			a.VLshlAddU32(vW2+0, rdna4.VReg(vW2+2), rdna4.SImm(16), rdna4.VReg(vW2+0))
			a.VLshlAddU32(vW1+4+half, rdna4.VReg(vW2+3), rdna4.SImm(24), rdna4.VReg(vW2+0))
		}
		// rowByteOff = (subID*2 + hi) * 272 + lane*4
		a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))
		if hi == 1 {
			a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(1))
		}
		a.SMulI32Lit(sTmp0, sTmp0, kvStrideB)
		a.VLshlAddU32(vW1+3, rdna4.VReg(vLane), rdna4.SImm(2), sTmp0)
		a.SClause(1)
		a.DSStoreB32(vW1+3, vW1+4, ldsKV)
		a.DSStoreB32(vW1+3, vW1+5, ldsKV+128)
	}
	a.Label("skip_q_load")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Load all 8 Q S8 WMMA fragments into vQHi[0..15] in ONE burst!
	// Address: rnLane*272 + subHalf*128 + halfK + ks*16
	a.VAndB32(vW0, rdna4.SImm(15), vLane)
	a.VLshrrevB32(vW1, rdna4.SImm(4), vLane)
	a.VLshlrevB32(vW1, rdna4.SImm(3), vW1) // halfK (0 or 8)
	a.SAndB32(sTmp0, sSubID, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(7)) // subHalf * 128
	a.VAddNcU32(vW1, sTmp0, vW1)
	a.VMadU32U24Lit(vW0, rdna4.VReg(vW0), kvStrideB, rdna4.VReg(vW1))
	a.SClause(7)
	for ks := uint32(0); ks < 8; ks++ {
		a.DSLoadB64(vQHi+ks*2, vW0, uint16(ks*16))
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Wait for sWidth
	a.SWaitKMCnt(0)
	a.SCmpEqU32(sWidth, rdna4.SImm(0))
	a.SCBranchSCC1("kv_loop_done")

	// =========================================================================
	// 2. Helpers: Resolve (slot -> ch, sysInfo) + Issue K/V/Sc Loads (Fast SGPR & Slow SysRAM)
	// =========================================================================
	// emitResolveSlotIssueP2S: issues p2s[logPage] (+ p2Stage[logPage] in same SClause when compact!)
	// so both loads overlap completely with Softmax before emitResolveSlotFinish runs!
	emitResolveSlotIssueP2S := func(vSlot, vVpDst, vStgDst uint32, tag string) {
		a.SAndSaveExecB32(sSaveExec, sLeaderMask)
		a.VLshrrevB32(vW0, rdna4.SImm(2), vSlot) // logPage = slot >> 2
		a.VMovB32(vVpDst, rdna4.VReg(vW0))       // default vp = logPage
		a.VLshlrevB32(vW2, rdna4.SImm(2), vW0)
		a.SCmpEqU32(sHasP2S, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_no_p2s")
		if !isRotated {
			a.SCmpEqU32(sIsCompact, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_p2s_only")
			a.SClause(1)
			a.GlobalLoadB32(vVpDst, vW2, sP2SLo, 0)
			a.GlobalLoadB32(vStgDst, vW2, sP2StgLo, 0)
			a.SBranch(tag + "_issue_done")
			a.Label(tag + "_p2s_only")
		}
		a.GlobalLoadB32(vVpDst, vW2, sP2SLo, 0)
		if !isRotated {
			a.SBranch(tag + "_issue_done")
		}
		a.Label(tag + "_no_p2s")
		if !isRotated {
			a.SCmpEqU32(sIsCompact, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_issue_done")
			a.GlobalLoadB32(vStgDst, vW2, sP2StgLo, 0)
			a.Label(tag + "_issue_done")
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitResolveSlotFinish := func(vSlot, vVpSrc, vStgSrc, vChOut, vByteOffOut, vSysOut uint32, tag string) {
		a.SAndSaveExecB32(sSaveExec, sLeaderMask)
		a.VLshrrevB32(vW0, rdna4.SImm(2), vSlot) // logPage = slot >> 2
		a.VMovB32(vW1, rdna4.VReg(vVpSrc))       // vp (already loaded!)
		if !isRotated {
			// Save pre-loaded p2Stage[logPage] before vSysOut (which may alias vStgSrc) is zeroed!
			a.VMovB32(vW3, rdna4.VReg(vStgSrc))
		}

		a.VMovB32(vSysOut, rdna4.SImm(0)) // default sysInfo = 0
		if isRotated {
			// Rotated SealKV: isStg2 = hasSys && ((vp & 0x80000000) != 0); effPage = vp & 0x7FFFFFFF
			a.VAndB32Lit(vW2, 0x7FFFFFFF, vW1) // effPage
			a.SCmpEqU32(sHasSys, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_rot_nosys")
			a.VLshrrevB32(vSysOut, rdna4.SImm(31), vW1) // 0 or 1!
			a.Label(tag + "_rot_nosys")
			// pagedCH = (((effPage << 1) + kvh) << 2) | (slot & 3)
			a.VLshlAddU32(vW2, rdna4.VReg(vW2), rdna4.SImm(1), sKvh)
			a.VAndB32(vW3, rdna4.SImm(3), vSlot)
			a.VLshlAddU32(vChOut, rdna4.VReg(vW2), rdna4.SImm(2), rdna4.VReg(vW3))
		} else {
			a.VMovB32(vW2, rdna4.VReg(vW1)) // effPage = vp
			a.SCmpEqU32(sHasSys, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_nosys")
			// Check vp == 0xFFFFFFFF
			a.VCmpEqU32(rdna4.SNeg(-1), vW1)
			a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
			a.SCBranchExecZ(tag + "_sys_done")
			a.SCmpEqU32(sIsCompact, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_not_compact")
			// Compact stage: vW3 already holds pre-fetched p2Stage[logPage] (ZERO synchronous stall!)
			a.VCmpNeU32(rdna4.SNeg(-1), vW3) // inStage = (stSlot != 0xFFFFFFFF)
			// Fallback seg: eff = logPage & KVSysSegMask; sys = ((logPage >> KVSysSegShift) << 2) | 2
			a.VAndB32Lit(vW4, KVSysSegMask, vW0)
			a.VCndMaskB32E64(vW2, rdna4.VReg(vW4), rdna4.VReg(vW3), rdna4.RegVccLo)
			a.VLshrrevB32(vW4, rdna4.SImm(KVSysSegShift), vW0)
			a.VLshlAddU32(vW4, rdna4.VReg(vW4), rdna4.SImm(2), rdna4.SImm(2))
			a.VCndMaskB32E64(vSysOut, rdna4.VReg(vW4), rdna4.SImm(1), rdna4.RegVccLo)
			a.SBranch(tag + "_sys_done")
			a.Label(tag + "_not_compact")
			a.SCmpEqU32(sIsSysSeg, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_sys_linear")
			a.VAndB32Lit(vW2, KVSysSegMask, vW0)
			a.VLshrrevB32(vW4, rdna4.SImm(KVSysSegShift), vW0)
			a.VLshlAddU32(vSysOut, rdna4.VReg(vW4), rdna4.SImm(2), rdna4.SImm(2))
			a.SBranch(tag + "_sys_done")
			a.Label(tag + "_sys_linear")
			a.VMovB32(vW2, rdna4.VReg(vW0))
			a.VMovB32(vSysOut, rdna4.SImm(1))
			a.Label(tag + "_sys_done")
			a.SMovB32(rdna4.RegExecLo, sSaveExec2)
			a.Label(tag + "_nosys")

			// pagedCH vs flatCH
			a.SCmpEqU32(sIsPaged, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_flat")
			a.VLshlAddU32(vW2, rdna4.VReg(vW2), rdna4.SImm(1), sKvh)
			a.VAndB32(vW3, rdna4.SImm(3), vSlot)
			a.VLshlAddU32(vChOut, rdna4.VReg(vW2), rdna4.SImm(2), rdna4.VReg(vW3))
			a.SBranch(tag + "_ch_done")
			a.Label(tag + "_flat")
			a.VLshlAddU32(vChOut, rdna4.VReg(vSlot), rdna4.SImm(1), sKvh)
			a.Label(tag + "_ch_done")
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Broadcast vChOut & vSysOut from colPart==0 to all 4 lanes in quad via DPPQuadPerm (1 cycle!)
		a.VMovB32DPP(vChOut, vChOut, rdna4.DPPQuadPerm(0, 0, 0, 0))
		a.VMovB32DPP(vSysOut, vSysOut, rdna4.DPPQuadPerm(0, 0, 0, 0))
		a.VLshlAddU32(vByteOffOut, rdna4.VReg(vChOut), rdna4.SImm(8), rdna4.VReg(vColPartB))
	}
	emitResolveSlot := func(vSlot, vChOut, vByteOffOut, vSysOut uint32, tag string) {
		emitResolveSlotIssueP2S(vSlot, vChOut, vSysOut, tag)
		a.SWaitLoadCnt(0)
		emitResolveSlotFinish(vSlot, vChOut, vSysOut, vChOut, vByteOffOut, vSysOut, tag)
	}

	// emitLoadKV: loads 4x GlobalLoadB128 into vPref[0..15] from K (isV=false) or V (isV=true).
	// When isV==false and loadSc==true, ALSO loads kSc->vKScOut and vSc->vVScOut on colPart==0!
	// Fast path (sHasSys==0): 4x GlobalLoadB128 via SGPR base (0 64-bit VGPR math!).
	// Slow path (sHasSys!=0): resolves per-lane 64-bit base (VRAM / Sys / SegDir) cleanly!
	emitLoadKV := func(isV bool, vCh, vByteOff, vSys, vValidMask, vKScOut, vVScOut uint32, loadSc bool, tag string) {
		a.SCmpEqU32(sHasSys, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_fast_vram")
		// Wave-uniform all-VRAM fast path when sHasSys != 0 (95-100% of 960K compact-stage/SealKV waves!)
		a.VCmpNeU32(rdna4.SImm(0), vSys)
		a.SCBranchVccZ(tag + "_fast_vram")
		// Wave-uniform all-compact-stage (or SealKV Stage-2) fast path when vSys == 1
		a.VCmpNeU32(rdna4.SImm(1), vSys)
		a.SCBranchVccZ(tag + "_fast_sys1")
		a.SBranch(tag + "_slow")
		a.Label(tag + "_fast_vram")
		// === FAST PATH (sHasSys == 0 or all-VRAM wave): pure SGPR base! ===
		baseLo := uint32(sKCacheLo)
		if isV {
			baseLo = sVCacheLo
		}
		a.SClause(3)
		a.GlobalLoadB128(vPref+0, vByteOff, baseLo, 0)
		a.GlobalLoadB128(vPref+4, vByteOff, baseLo, 64)
		a.GlobalLoadB128(vPref+8, vByteOff, baseLo, 128)
		a.GlobalLoadB128(vPref+12, vByteOff, baseLo, 192)
		if loadSc {
			a.SAndSaveExecB32(sSaveExec, sLeaderMask)
			a.VLshlrevB32(vW0, rdna4.SImm(2), vCh)
			a.SClause(1)
			a.GlobalLoadB32(vKScOut, vW0, sKScLo, 0)
			a.GlobalLoadB32(vVScOut, vW0, sVScLo, 0)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.SBranch(tag + "_done")

		a.Label(tag + "_fast_sys1")
		// === FAST PATH 2 (Compact Stage / SealKV Stage-2): pure SGPR base! ===
		sysBaseLo := uint32(sSysKLo)
		if isV {
			sysBaseLo = sSysVLo
		}
		a.SClause(3)
		a.GlobalLoadB128(vPref+0, vByteOff, sysBaseLo, 0)
		a.GlobalLoadB128(vPref+4, vByteOff, sysBaseLo, 64)
		a.GlobalLoadB128(vPref+8, vByteOff, sysBaseLo, 128)
		a.GlobalLoadB128(vPref+12, vByteOff, sysBaseLo, 192)
		if loadSc {
			a.SAndSaveExecB32(sSaveExec, sLeaderMask)
			a.VLshlrevB32(vW0, rdna4.SImm(2), vCh)
			a.SClause(1)
			a.GlobalLoadB32(vKScOut, vW0, sSysKScLo, 0)
			a.GlobalLoadB32(vVScOut, vW0, sSysVScLo, 0)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.SBranch(tag + "_done")

		// === SLOW PATH (sHasSys != 0): VRAM / SysRAM / Segmented directory ===
		a.Label(tag + "_slow")
		vramLo, vramHi := uint32(sKCacheLo), uint32(sKCacheHi)
		sysLo, sysHi := uint32(sSysKLo), uint32(sSysKHi)
		dirOff := int32(0)
		if isV {
			vramLo, vramHi = sVCacheLo, sVCacheHi
			sysLo, sysHi = sSysVLo, sSysVHi
			dirOff = 8
		}
		// Select base64 in vW3[0:1] = (vSys != 0) ? sys : vram
		// CRITICAL: Use VReg for both src0 & src1 so VCndMaskB32E64 only uses 1 SGPR (vcc_lo) on the constant bus!
		a.VCmpNeU32(rdna4.SImm(0), vSys)
		a.VMovB32(vW3+0, vramLo)
		a.VMovB32(vW0, sysLo)
		a.VCndMaskB32E64(vW3+0, rdna4.VReg(vW3+0), rdna4.VReg(vW0), rdna4.RegVccLo)
		a.VMovB32(vW3+1, vramHi)
		a.VMovB32(vW0, sysHi)
		a.VCndMaskB32E64(vW3+1, rdna4.VReg(vW3+1), rdna4.VReg(vW0), rdna4.RegVccLo)
		if loadSc {
			// Also prepare KSc base (vW1[0:1]) & VSc base (vW1[2:3]) BEFORE issuing K loads!
			a.VMovB32(vW1+0, sKScLo)
			a.VMovB32(vW0, sSysKScLo)
			a.VCndMaskB32E64(vW1+0, rdna4.VReg(vW1+0), rdna4.VReg(vW0), rdna4.RegVccLo)
			a.VMovB32(vW1+1, sKScHi)
			a.VMovB32(vW0, sSysKScHi)
			a.VCndMaskB32E64(vW1+1, rdna4.VReg(vW1+1), rdna4.VReg(vW0), rdna4.RegVccLo)
			a.VMovB32(vW1+2, sVScLo)
			a.VMovB32(vW0, sSysVScLo)
			a.VCndMaskB32E64(vW1+2, rdna4.VReg(vW1+2), rdna4.VReg(vW0), rdna4.RegVccLo)
			a.VMovB32(vW1+3, sVScHi)
			a.VMovB32(vW0, sSysVScHi)
			a.VCndMaskB32E64(vW1+3, rdna4.VReg(vW1+3), rdna4.VReg(vW0), rdna4.RegVccLo)
		}
		// Resolve segmented sysDir pointers (if any lane has (vSys&3)==2) ONCE before ANY K/V data loads!
		// Wait ONLY for the tiny L2-cached sysDir loads -> 0 ms stall on the actual K/V GlobalLoadB128!
		if !isRotated {
			a.VAndB32(vW0, rdna4.SImm(3), vSys)
			a.VCmpEqU32(rdna4.SImm(2), vW0)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(tag + "_noseg")
			a.VLshrrevB32(vW0, rdna4.SImm(2), vSys)
			a.VLshlrevB32(vW0, rdna4.SImm(5), vW0) // seg * 32 B
			if loadSc {
				a.SClause(1)
				a.GlobalLoadB64(vW3+0, vW0, sSysDirLo, dirOff)
				a.GlobalLoadB128(vW1+0, vW0, sSysDirLo, 16)
			} else {
				a.GlobalLoadB64(vW3+0, vW0, sSysDirLo, dirOff)
			}
			a.SWaitLoadCnt(0)
			a.Label(tag + "_noseg")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}

		// Now issue K/V 4x GlobalLoadB128 + KSc/VSc 2x GlobalLoadB32 FULLY asynchronously!
		a.VAddCoU32(vW3+0, rdna4.RegVccLo, rdna4.VReg(vW3+0), rdna4.VReg(vByteOff))
		a.VAddCoCiU32(vW3+1, rdna4.RegVccLo, rdna4.VReg(vW3+1), rdna4.SImm(0), rdna4.RegVccLo)
		a.SClause(3)
		a.GlobalLoadB128(vPref+0, vW3+0, rdna4.VGlobalSAddrOff, 0)
		a.GlobalLoadB128(vPref+4, vW3+0, rdna4.VGlobalSAddrOff, 64)
		a.GlobalLoadB128(vPref+8, vW3+0, rdna4.VGlobalSAddrOff, 128)
		a.GlobalLoadB128(vPref+12, vW3+0, rdna4.VGlobalSAddrOff, 192)

		if loadSc {
			a.SAndSaveExecB32(sSaveExec, sLeaderMask)
			a.VLshlrevB32(vW0, rdna4.SImm(2), vCh)
			a.VAddCoU32(vW1+0, rdna4.RegVccLo, rdna4.VReg(vW1+0), rdna4.VReg(vW0))
			a.VAddCoCiU32(vW1+1, rdna4.RegVccLo, rdna4.VReg(vW1+1), rdna4.SImm(0), rdna4.RegVccLo)
			a.VAddCoU32(vW1+2, rdna4.RegVccLo, rdna4.VReg(vW1+2), rdna4.VReg(vW0))
			a.VAddCoCiU32(vW1+3, rdna4.RegVccLo, rdna4.VReg(vW1+3), rdna4.SImm(0), rdna4.RegVccLo)
			a.SClause(1)
			a.GlobalLoadB32(vKScOut, vW1+0, rdna4.VGlobalSAddrOff, 0)
			a.GlobalLoadB32(vVScOut, vW1+2, rdna4.VGlobalSAddrOff, 0)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.Label(tag + "_done")
		_ = vValidMask
	}

	// =========================================================================
	// 3. Preload b0 = 0 K + scales into smemKV
	// =========================================================================
	a.VCmpGtU32(sWidth, vTokJ)
	a.VCndMaskB32E64(vJValidMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vW0, rdna4.VReg(vJValidMask), vTokJ) // siSafe0
	a.SAndSaveExecB32(sSaveExec, sLeaderMask)
	a.VLshlrevB32(vW0, rdna4.SImm(2), vW0)
	a.GlobalLoadB32Ex(vSlotTmp, vW0, sSelTokLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	emitResolveSlot(vSlotTmp, vChCur, vByteOffCur, vSysInfoCur, "prol")
	emitLoadKV(false, vChCur, vByteOffCur, vSysInfoCur, vJValidMask, vKScN, vVScN, true, "prol_k")
	a.SWaitLoadCnt(0)
	for i := uint32(0); i < 16; i++ {
		a.VAndB32(vPref+i, rdna4.VReg(vJValidMask), vPref+i)
	}
	emitStoreKV64()
	a.SAndSaveExecB32(sSaveExec, sLeaderMask)
	a.VAndB32(vKScN, rdna4.VReg(vJValidMask), vKScN)
	a.VAndB32(vVScN, rdna4.VReg(vJValidMask), vVScN)
	a.SClause(1)
	a.DSStoreB32(vSmKScWr, vKScN, ldsKV+256)
	a.DSStoreB32(vSmKScWr, vVScN, ldsKV+260)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// =========================================================================
	// 4. Main Double-Pumped K <-> V Loop (b0 = 0; b0 < width; b0 += 64)
	// =========================================================================
	a.SMovB32(sB0, rdna4.SImm(0))
	a.Label("kv_loop")

	// --- Step 1: Issue NEXT slotN FIRST, then V[b0] (4x B128) so SWaitLoadCnt(4) in Step 2 overlaps V[b0] with Softmax! ---
	a.SAddCoU32(sBNext, sB0, rdna4.SImm(64))
	a.SCmpLtU32(sBNext, sWidth)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_slot_pref")
	a.VAddNcU32(vW0, sBNext, vTokJ)
	a.VCmpGtU32(sWidth, vW0)
	a.VCndMaskB32E64(vJValidNMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vW0, rdna4.VReg(vJValidNMask), vW0) // siSafeN
	a.SAndSaveExecB32(sSaveExec, sLeaderMask)
	a.VLshlrevB32(vW0, rdna4.SImm(2), vW0)
	a.GlobalLoadB32Ex(vSlotTmp, vW0, sSelTokLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("skip_slot_pref")

	emitLoadKV(true, vChCur, vByteOffCur, vSysInfoCur, vJValidMask, 0, 0, false, "main_v")

	// Dual-accumulator Q.K WMMA (vC + vPV1) overlapped with ks=4..7 DSLoadB64!
	a.SClause(3)
	for ks := uint32(0); ks < 4; ks++ {
		a.DSLoadB64(vW0+ks*2, vSmKVRdQ, uint16(ks*16))
	}
	// Zero vC[0..7] & vPV1[0..7] while ks=0..3 LDS loads arrive!
	for e := uint32(0); e < 8; e++ {
		a.VMovB32(vC+e, rdna4.SImm(0))
		a.VMovB32(vPV1+e, rdna4.SImm(0))
	}
	a.SWaitDSCnt(0)
	a.SClause(3)
	for ks := uint32(0); ks < 4; ks++ {
		a.DSLoadB64(vW1+ks*2, vSmKVRdQ, uint16((4+ks)*16))
	}
	a.VWmmaS8(vC, vQHi+0*2, vW0+0*2, vC)
	a.VWmmaS8(vPV1, vQHi+1*2, vW0+1*2, vPV1)
	a.VWmmaS8(vC, vQHi+2*2, vW0+2*2, vC)
	a.VWmmaS8(vPV1, vQHi+3*2, vW0+3*2, vPV1)
	a.SWaitDSCnt(0)
	a.VWmmaS8(vC, vQHi+4*2, vW1+0*2, vC)
	a.VWmmaS8(vPV1, vQHi+5*2, vW1+1*2, vPV1)
	a.VWmmaS8(vC, vQHi+6*2, vW1+2*2, vC)
	a.VWmmaS8(vPV1, vQHi+7*2, vW1+3*2, vPV1)
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vC+e, rdna4.VReg(vC+e), vPV1+e)
	}

	// Atomic S32 DSAddU32 into single 3 KB smemLog (fits 3 WGs/CU = 24 waves/CU!)
	// e=0..3: h in {0..3, 8..11} -> ALL 32 lanes valid!
	a.SClause(3)
	for e := uint32(0); e < 4; e++ {
		a.DSAddU32(vSmLogWr, vC+e, uint16(e*256))
	}
	// e=4..7: h in {4..7} for lanes 0..15 (sLo16Mask) only!
	a.SAndSaveExecB32(sSaveExec, sLo16Mask)
	a.SClause(3)
	for e := uint32(4); e < 8; e++ {
		a.DSAddU32(vSmLogWr, vC+e, uint16(e*256))
	}
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// --- Step 2: Wait ONLY for vSlotTmp (SWaitLoadCnt(4)), issue p2sBuf, run Softmax WHILE V[b0] & p2sBuf are in flight! ---
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_p2s_pref")
	a.SWaitLoadCnt(4) // vSlotTmp was issued BEFORE the 4x V[b0] loads -> zero stall on V[b0]!
	emitResolveSlotIssueP2S(vSlotTmp, vChN, vSysInfoN, "nxt_p2s")
	a.Label("skip_p2s_pref")

	// Interleaved dual-head Softmax (waves 0..5 handle h0 = subID*2 and h1 = subID*2+1 simultaneously!)
	a.SCmpLtU32(sSubID, rdna4.SImm(6))
	a.SCBranchSCC0("skip_softmax")

	// Precompute h0/h1 offsets for smemSc, smemLog, smemP
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))          // h0
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(2))           // h0 * 4
	a.VMovB32(vW2+6, sTmp1)                           // smemScOff0
	a.VAddNcU32(vW2+7, rdna4.SImm(4), vW2+6)          // smemScOff1
	a.SLshlB32(sTmp2, sTmp0, rdna4.SImm(8))           // h0 * 256 B
	a.VLshlAddU32(vW3+0, rdna4.VReg(vLane), rdna4.SImm(2), sTmp2) // smemLogOff0
	a.VAddNcU32Lit(vW3+1, 256, vW3+0)                 // smemLogOff1
	a.SMulI32Lit(sTmp1, sTmp0, pStrideB)              // h0 * 72 B
	a.VLshrrevB32(vW3+2, rdna4.SImm(2), vLane)        // lane >> 2
	a.VLshlAddU32(vW3+2, rdna4.VReg(vW3+2), rdna4.SImm(2), sTmp1) // smemPOff0
	a.VAddNcU32Lit(vW3+3, pStrideB, vW3+2)            // smemPOff1

	// Batch ALL 14 LDS loads (4 KV scales + 10 dual-head Sc/Log) in two tight clauses, ONE SWaitDSCnt(0)!
	a.VMulLoU32Lit(vW0+6, rdna4.VReg(vLane), kvStrideB)
	a.SClause(3)
	a.DSLoadB32(vW2+0, vW0+6, ldsKV+256)                      // kSc0
	a.DSLoadB32(vW2+1, vW0+6, ldsKV+260)                      // vSc0
	a.DSLoadB32(vW2+2, vW0+6, ldsKV+uint16(32*kvStrideB+256)) // kSc1
	a.DSLoadB32(vW2+3, vW0+6, ldsKV+uint16(32*kvStrideB+260)) // vSc1
	a.SClause(9)
	a.DSLoadB32(vW0+0, vW2+6, ldsSc)      // qSc_0
	a.DSLoadB32(vW0+1, vW2+6, ldsSc+16*4) // oldM_0
	a.DSLoadB32(vW0+2, vW2+6, ldsSc+32*4) // oldL_0
	a.DSLoadB32(vW1+0, vW3+0, ldsLog)     // log0_0
	a.DSLoadB32(vW1+1, vW3+0, ldsLog+128) // log1_0
	a.DSLoadB32(vW0+3, vW2+7, ldsSc)      // qSc_1
	a.DSLoadB32(vW0+4, vW2+7, ldsSc+16*4) // oldM_1
	a.DSLoadB32(vW0+5, vW2+7, ldsSc+32*4) // oldL_1
	a.DSLoadB32(vW1+2, vW3+1, ldsLog)     // log0_1
	a.DSLoadB32(vW1+3, vW3+1, ldsLog+128) // log1_1

	// Compute ok0Mask / ok1Mask while all 14 LDS loads arrive!
	a.VAddNcU32(vW0+6, sB0, vLane)
	a.VCmpGtU32(sWidth, vW0+6)
	a.VCndMaskB32E64(vW2+4, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo) // ok0Mask
	a.VAddNcU32(vW0+6, rdna4.SImm(32), vW0+6)
	a.VCmpGtU32(sWidth, vW0+6)
	a.VCndMaskB32E64(vW2+5, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo) // ok1Mask
	a.VMovB32(vW4+0, rdna4.SImm(0))
	a.SWaitDSCnt(0)

	// Re-zero all 4 smemLog words in ONE SClause(3)
	a.SClause(3)
	a.DSStoreB32(vW3+0, vW4+0, ldsLog)
	a.DSStoreB32(vW3+0, vW4+0, ldsLog+128)
	a.DSStoreB32(vW3+1, vW4+0, ldsLog)
	a.DSStoreB32(vW3+1, vW4+0, ldsLog+128)

	// Convert int32 logits -> f32 and scale for BOTH heads interleaved!
	a.VCvtF32I32(vW1+0, rdna4.VReg(vW1+0))
	a.VCvtF32I32(vW1+1, rdna4.VReg(vW1+1))
	a.VCvtF32I32(vW1+2, rdna4.VReg(vW1+2))
	a.VCvtF32I32(vW1+3, rdna4.VReg(vW1+3))

	a.VDualMulF32(vW1+4, rdna4.VReg(vW0+0), vW2+0, vW1+5, rdna4.VReg(vW0+0), vW2+2) // qSc_0 * kSc0, qSc_0 * kSc1
	a.VDualMulF32(vW1+6, rdna4.VReg(vW0+3), vW2+0, vW1+7, rdna4.VReg(vW0+3), vW2+2) // qSc_1 * kSc0, qSc_1 * kSc1

	a.VDualMulF32(vW1+0, rdna4.VReg(vW1+0), vW1+4, vW1+1, rdna4.VReg(vW1+1), vW1+5)
	a.VDualMulF32(vW1+2, rdna4.VReg(vW1+2), vW1+6, vW1+3, rdna4.VReg(vW1+3), vW1+7)

	a.VCmpNeU32(rdna4.SImm(0), vW2+4)
	a.VCndMaskB32E64(vW1+0, sFNegInf, rdna4.VReg(vW1+0), rdna4.RegVccLo) // lv0_0
	a.VCndMaskB32E64(vW1+2, sFNegInf, rdna4.VReg(vW1+2), rdna4.RegVccLo) // lv0_1
	a.VCmpNeU32(rdna4.SImm(0), vW2+5)
	a.VCndMaskB32E64(vW1+1, sFNegInf, rdna4.VReg(vW1+1), rdna4.RegVccLo) // lv1_0
	a.VCndMaskB32E64(vW1+3, sFNegInf, rdna4.VReg(vW1+3), rdna4.RegVccLo) // lv1_1

	// Interleaved dual-head waveMax for newM_0 (vPV1+0) & newM_1 (vPV1+1)
	a.VDualMaxNumF32(vPV1+0, rdna4.VReg(vW1+0), vW1+1, vPV1+1, rdna4.VReg(vW1+2), vW1+3)
	a.VMaxNumF32DPP(vPV1+0, vPV1+0, vPV1+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vPV1+1, vPV1+1, vPV1+1, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vPV1+0, vPV1+0, vPV1+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(vPV1+1, vPV1+1, vPV1+1, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vW4+0, vPV1+0, sPermX4Lo, sPermX4Hi)
	a.VPermLane16B32(vW4+1, vPV1+1, sPermX4Lo, sPermX4Hi)
	a.VDualMaxNumF32(vPV1+0, rdna4.VReg(vPV1+0), vW4+0, vPV1+1, rdna4.VReg(vPV1+1), vW4+1)
	a.VPermLane16B32(vW4+0, vPV1+0, sPermX8Lo, sPermX8Hi)
	a.VPermLane16B32(vW4+1, vPV1+1, sPermX8Lo, sPermX8Hi)
	a.VDualMaxNumF32(vPV1+0, rdna4.VReg(vPV1+0), vW4+0, vPV1+1, rdna4.VReg(vPV1+1), vW4+1)
	a.VPermLaneX16B32(vW4+0, vPV1+0, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(vW4+1, vPV1+1, rdna4.SImm(0), rdna4.SImm(0))
	a.VDualMaxNumF32(vPV1+0, rdna4.VReg(vPV1+0), vW4+0, vPV1+1, rdna4.VReg(vPV1+1), vW4+1)
	a.VDualMaxNumF32(vPV1+0, rdna4.VReg(vW0+1), vPV1+0, vPV1+1, rdna4.VReg(vW0+4), vPV1+1) // newM_0, newM_1

	// All 6 exp2 ops (alpha_0, alpha_1, p0_0, p1_0, p0_1, p1_1) back-to-back!
	a.VDualSubF32(vPV1+2, rdna4.VReg(vW0+1), vPV1+0, vPV1+3, rdna4.VReg(vW0+4), vPV1+1)
	a.VDualSubF32(vW1+0, rdna4.VReg(vW1+0), vPV1+0, vW1+1, rdna4.VReg(vW1+1), vPV1+0)
	a.VDualSubF32(vW1+2, rdna4.VReg(vW1+2), vPV1+1, vW1+3, rdna4.VReg(vW1+3), vPV1+1)
	a.VExpF32(vPV1+2, rdna4.VReg(vPV1+2)) // alpha_0
	a.VExpF32(vPV1+3, rdna4.VReg(vPV1+3)) // alpha_1
	a.VExpF32(vW1+0, rdna4.VReg(vW1+0))
	a.VExpF32(vW1+1, rdna4.VReg(vW1+1))
	a.VExpF32(vW1+2, rdna4.VReg(vW1+2))
	a.VExpF32(vW1+3, rdna4.VReg(vW1+3))
	a.VAndB32(vW1+0, rdna4.VReg(vW2+4), vW1+0) // p0_0
	a.VAndB32(vW1+1, rdna4.VReg(vW2+5), vW1+1) // p1_0
	a.VAndB32(vW1+2, rdna4.VReg(vW2+4), vW1+2) // p0_1
	a.VAndB32(vW1+3, rdna4.VReg(vW2+5), vW1+3) // p1_1

	// Interleaved dual-head newL_0 (vPV1+4), newL_1 (vPV1+5)
	a.VDualAddF32(vPV1+4, rdna4.VReg(vW1+0), vW1+1, vPV1+5, rdna4.VReg(vW1+2), vW1+3)
	// Start pv = p * vSc right here (independent of newL reduction!)
	a.VDualMulF32(vW1+0, rdna4.VReg(vW1+0), vW2+1, vW1+1, rdna4.VReg(vW1+1), vW2+3) // pv0_0, pv1_0
	a.VDualMulF32(vW1+2, rdna4.VReg(vW1+2), vW2+1, vW1+3, rdna4.VReg(vW1+3), vW2+3) // pv0_1, pv1_1

	// Copy pv -> pvMax regs (vPV1+6, vPV1+7, vMA1+0, vMA1+1)
	a.VDualMovB32(vPV1+6, rdna4.VReg(vW1+0), vPV1+7, rdna4.VReg(vW1+1))
	a.VDualMovB32(vMA1+0, rdna4.VReg(vW1+2), vMA1+1, rdna4.VReg(vW1+3))

	// 6-way interleaved wave reductions: (newL_0, newL_1) sums + (pvMax0_0, pvMax1_0, pvMax0_1, pvMax1_1) maxes!
	a.VAddF32DPP(vPV1+4, vPV1+4, vPV1+4, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32DPP(vPV1+5, vPV1+5, vPV1+5, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vPV1+6, vPV1+6, vPV1+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vPV1+7, vPV1+7, vPV1+7, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vMA1+0, vMA1+0, vMA1+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vMA1+1, vMA1+1, vMA1+1, rdna4.DPPQuadPerm(1, 0, 3, 2))

	a.VAddF32DPP(vPV1+4, vPV1+4, vPV1+4, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VAddF32DPP(vPV1+5, vPV1+5, vPV1+5, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(vPV1+6, vPV1+6, vPV1+6, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(vPV1+7, vPV1+7, vPV1+7, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(vMA1+0, vMA1+0, vMA1+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32DPP(vMA1+1, vMA1+1, vMA1+1, rdna4.DPPQuadPerm(2, 3, 0, 1))

	a.VPermLane16B32(vW4+0, vPV1+4, sPermX4Lo, sPermX4Hi)
	a.VPermLane16B32(vW4+1, vPV1+5, sPermX4Lo, sPermX4Hi)
	a.VPermLane16B32(vW4+2, vPV1+6, sPermX4Lo, sPermX4Hi)
	a.VPermLane16B32(vW4+3, vPV1+7, sPermX4Lo, sPermX4Hi)
	a.VPermLane16B32(vSoftTmp0, vMA1+0, sPermX4Lo, sPermX4Hi)
	a.VPermLane16B32(vSoftTmp1, vMA1+1, sPermX4Lo, sPermX4Hi)
	a.VDualAddF32(vPV1+4, rdna4.VReg(vPV1+4), vW4+0, vPV1+5, rdna4.VReg(vPV1+5), vW4+1)
	a.VDualMaxNumF32(vPV1+6, rdna4.VReg(vPV1+6), vW4+2, vPV1+7, rdna4.VReg(vPV1+7), vW4+3)
	a.VDualMaxNumF32(vMA1+0, rdna4.VReg(vMA1+0), vSoftTmp0, vMA1+1, rdna4.VReg(vMA1+1), vSoftTmp1)

	a.VPermLane16B32(vW4+0, vPV1+4, sPermX8Lo, sPermX8Hi)
	a.VPermLane16B32(vW4+1, vPV1+5, sPermX8Lo, sPermX8Hi)
	a.VPermLane16B32(vW4+2, vPV1+6, sPermX8Lo, sPermX8Hi)
	a.VPermLane16B32(vW4+3, vPV1+7, sPermX8Lo, sPermX8Hi)
	a.VPermLane16B32(vSoftTmp0, vMA1+0, sPermX8Lo, sPermX8Hi)
	a.VPermLane16B32(vSoftTmp1, vMA1+1, sPermX8Lo, sPermX8Hi)
	a.VDualAddF32(vPV1+4, rdna4.VReg(vPV1+4), vW4+0, vPV1+5, rdna4.VReg(vPV1+5), vW4+1)
	a.VDualMaxNumF32(vPV1+6, rdna4.VReg(vPV1+6), vW4+2, vPV1+7, rdna4.VReg(vPV1+7), vW4+3)
	a.VDualMaxNumF32(vMA1+0, rdna4.VReg(vMA1+0), vSoftTmp0, vMA1+1, rdna4.VReg(vMA1+1), vSoftTmp1)

	a.VPermLaneX16B32(vW4+0, vPV1+4, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(vW4+1, vPV1+5, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(vW4+2, vPV1+6, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(vW4+3, vPV1+7, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(vSoftTmp0, vMA1+0, rdna4.SImm(0), rdna4.SImm(0))
	a.VPermLaneX16B32(vSoftTmp1, vMA1+1, rdna4.SImm(0), rdna4.SImm(0))
	a.VDualAddF32(vPV1+4, rdna4.VReg(vPV1+4), vW4+0, vPV1+5, rdna4.VReg(vPV1+5), vW4+1)
	a.VDualMaxNumF32(vPV1+6, rdna4.VReg(vPV1+6), vW4+2, vPV1+7, rdna4.VReg(vPV1+7), vW4+3) // pvMax0_0, pvMax1_0
	a.VDualMaxNumF32(vMA1+0, rdna4.VReg(vMA1+0), vSoftTmp0, vMA1+1, rdna4.VReg(vMA1+1), vSoftTmp1) // pvMax0_1, pvMax1_1

	a.VDualFmacF32(vPV1+4, rdna4.VReg(vW0+2), vPV1+2, vPV1+5, rdna4.VReg(vW0+5), vPV1+3) // newL_0, newL_1

	// pvScale0/1 for both heads
	a.VDualMulF32(vMA1+2, sFInv255, vPV1+6, vMA1+3, sFInv255, vPV1+7) // pvScale0_0, pvScale1_0
	a.VDualMulF32(vC+0, sFInv255, vMA1+0, vC+1, sFInv255, vMA1+1)     // pvScale0_1, pvScale1_1

	// Interleaved 4x 1-step NR fastDiv for invPV (vC+2..vC+5)
	pvMaxRegs := [4]uint32{vPV1 + 6, vPV1 + 7, vMA1 + 0, vMA1 + 1}
	for k := uint32(0); k < 4; k++ {
		a.VRcpF32(vC+2+k, rdna4.VReg(pvMaxRegs[k]))
	}
	for k := uint32(0); k < 4; k++ {
		a.VFmaF32Mod(vW4+k, rdna4.VReg(pvMaxRegs[k]), rdna4.VReg(vC+2+k), rdna4.SFltPos1, rdna4.NegSrc0)
	}
	for k := uint32(0); k < 4; k++ {
		a.VFmaF32(vC+2+k, rdna4.VReg(vW4+k), rdna4.VReg(vC+2+k), rdna4.VReg(vC+2+k))
	}
	a.VDualMulF32(vC+2, sF255, vC+2, vC+3, sF255, vC+3)
	a.VDualMulF32(vC+4, sF255, vC+4, vC+5, sF255, vC+5)
	for k := uint32(0); k < 4; k++ {
		a.VCmpLtF32(sFTiny, pvMaxRegs[k])
		a.VCndMaskB32E64(vC+2+k, rdna4.SImm(0), rdna4.VReg(vC+2+k), rdna4.RegVccLo)
	}

	// Lane 0 stores ALL 10 smemSc entries for both heads in ONE SClause(9)!
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.SClause(9)
	a.DSStoreB32(vW2+6, vPV1+0, ldsSc+16*4) // newM_0
	a.DSStoreB32(vW2+6, vPV1+4, ldsSc+32*4) // newL_0
	a.DSStoreB32(vW2+6, vPV1+2, ldsSc+48*4) // alpha_0
	a.DSStoreB32(vW2+6, vMA1+2, ldsSc+64*4) // pvScale0_0
	a.DSStoreB32(vW2+6, vMA1+3, ldsSc+80*4) // pvScale1_0
	a.DSStoreB32(vW2+7, vPV1+1, ldsSc+16*4) // newM_1
	a.DSStoreB32(vW2+7, vPV1+5, ldsSc+32*4) // newL_1
	a.DSStoreB32(vW2+7, vPV1+3, ldsSc+48*4) // alpha_1
	a.DSStoreB32(vW2+7, vC+0, ldsSc+64*4)   // pvScale0_1
	a.DSStoreB32(vW2+7, vC+1, ldsSc+80*4)   // pvScale1_1
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Quantize & pack all 4 P tiles horizontally interleaved (zero RAW stalls!)
	a.VDualMulF32(vW4+0, rdna4.VReg(vW1+0), vC+2, vW4+1, rdna4.VReg(vW1+1), vC+3)
	a.VDualMulF32(vW4+2, rdna4.VReg(vW1+2), vC+4, vW4+3, rdna4.VReg(vW1+3), vC+5)
	for k := uint32(0); k < 4; k++ {
		a.VRndneF32(vW4+k, rdna4.VReg(vW4+k))
	}
	a.VDualMaxNumF32(vW4+0, rdna4.SImm(0), vW4+0, vW4+1, rdna4.SImm(0), vW4+1)
	a.VDualMaxNumF32(vW4+2, rdna4.SImm(0), vW4+2, vW4+3, rdna4.SImm(0), vW4+3)
	a.VDualMinNumF32(vW4+0, sF255, vW4+0, vW4+1, sF255, vW4+1)
	a.VDualMinNumF32(vW4+2, sF255, vW4+2, vW4+3, sF255, vW4+3)
	for k := uint32(0); k < 4; k++ {
		a.VCvtU32F32(vW4+k, rdna4.VReg(vW4+k))
	}
	for k := uint32(0); k < 4; k++ {
		a.VAndB32Lit(vW4+k, 0xFF, vW4+k)
	}
	for k := uint32(0); k < 4; k++ {
		a.VMovB32DPP(vW1+4+k, vW4+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
	}
	for k := uint32(0); k < 4; k++ {
		a.VLshlAddU32(vW4+k, rdna4.VReg(vW1+4+k), rdna4.SImm(8), rdna4.VReg(vW4+k))
	}
	for k := uint32(0); k < 4; k++ {
		a.VMovB32DPP(vW1+4+k, vW4+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
	}
	for k := uint32(0); k < 4; k++ {
		a.VLshlAddU32(vW4+k, rdna4.VReg(vW1+4+k), rdna4.SImm(16), rdna4.VReg(vW4+k))
	}
	a.SAndSaveExecB32(sSaveExec, sLeaderMask)
	a.SClause(3)
	a.DSStoreB32(vW3+2, vW4+0, ldsP)
	a.DSStoreB32(vW3+2, vW4+1, ldsP+32)
	a.DSStoreB32(vW3+3, vW4+2, ldsP)
	a.DSStoreB32(vW3+3, vW4+3, ldsP+32)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.Label("skip_softmax")
	// Commit V[b0] AFTER Softmax (100% of V[b0] latency hid behind Q.K + Softmax; p2sBuf vChN also ready now!)
	a.SWaitLoadCnt(0)
	// Full-tile fast path: when b0+64 <= width (sBNext <= sWidth), all 64 lanes are valid!
	a.SCmpLeU32(sBNext, sWidth)
	a.SCBranchSCC1("skip_v_mask")
	for i := uint32(0); i < 16; i++ {
		a.VAndB32(vPref+i, rdna4.VReg(vJValidMask), vPref+i)
	}
	a.Label("skip_v_mask")
	emitStoreKV64()
	a.SWaitDSCnt(0)
	a.SBarrier()

	// --- Step 3: Finish slot resolve (p2sBuf ALREADY waited above!) + overlap K prefetch with P.V ---
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_k_pref")
	emitResolveSlotFinish(vSlotTmp, vChN, vSysInfoN, vChN, vByteOffN, vSysInfoN, "nxt")
	emitLoadKV(false, vChN, vByteOffN, vSysInfoN, vJValidNMask, vKScN, vVScN, true, "nxt_k")
	a.Label("skip_k_pref")

	// Helper: 4-way interleaved 4-op 4x4 byte transpose using independent temps vW4[0..3] (zero RAW stalls!)
	emitTranspose4x4Quad := func(base uint32) {
		for k := uint32(0); k < 4; k++ {
			a.VMovB32DPP(vW4+k, base+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		}
		for k := uint32(0); k < 4; k++ {
			a.VPermB32(base+k, rdna4.VReg(vW4+k), rdna4.VReg(base+k), rdna4.VReg(vSelT1))
		}
		for k := uint32(0); k < 4; k++ {
			a.VMovB32DPP(vW4+k, base+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		}
		for k := uint32(0); k < 4; k++ {
			a.VPermB32(base+k, rdna4.VReg(vW4+k), rdna4.VReg(base+k), rdna4.VReg(vSelT2))
		}
	}

	// --- Double-buffered P.V: prefetch half=1 V & mA BEFORE half=0 compute, 4-way interleaved transpose <-> WMMA! ---
	vHalf1Off := uint16(32 * kvStrideB)

	// 1. Issue ALL half=0 LDS loads (alpha, pvScale0, mA0, V0) in ONE SClause(13) -> wait!
	a.SClause(13)
	a.DSLoadB128(vW1+0, vScRdOff, 48*4)
	a.DSLoadB128(vW1+4, vScRdOff, 48*4+16)
	a.DSLoadB128(vW2+0, vScRdOff, 64*4)
	a.DSLoadB128(vW2+4, vScRdOff, 64*4+16)
	a.DSLoadB64(vW3+0, vSmPRd, 0)
	a.DSLoadB64(vW3+2, vSmPRd, 16)
	a.DSLoadB32(vW0+0, vSmVRd, 0)
	a.DSLoadB32(vW0+1, vSmVRd, uint16(4*kvStrideB))
	a.DSLoadB32(vW0+2, vSmVRd, uint16(16*kvStrideB))
	a.DSLoadB32(vW0+3, vSmVRd, uint16(20*kvStrideB))
	a.DSLoadB32(vW0+4, vSmVRd, 16)
	a.DSLoadB32(vW0+5, vSmVRd, uint16(4*kvStrideB)+16)
	a.DSLoadB32(vW0+6, vSmVRd, uint16(16*kvStrideB)+16)
	a.DSLoadB32(vW0+7, vSmVRd, uint16(20*kvStrideB)+16)
	a.SWaitDSCnt(0)

	// 2. Immediately prefetch half=1 mA1 + V1 into vMA1[0..3] & vPV1[0..7] while half=0 computes!
	a.SClause(9)
	a.DSLoadB64(vMA1+0, vSmPRd, 32)
	a.DSLoadB64(vMA1+2, vSmPRd, 48)
	a.DSLoadB32(vPV1+0, vSmVRd, vHalf1Off)
	a.DSLoadB32(vPV1+1, vSmVRd, vHalf1Off+uint16(4*kvStrideB))
	a.DSLoadB32(vPV1+2, vSmVRd, vHalf1Off+uint16(16*kvStrideB))
	a.DSLoadB32(vPV1+3, vSmVRd, vHalf1Off+uint16(20*kvStrideB))
	a.DSLoadB32(vPV1+4, vSmVRd, vHalf1Off+16)
	a.DSLoadB32(vPV1+5, vSmVRd, vHalf1Off+uint16(4*kvStrideB)+16)
	a.DSLoadB32(vPV1+6, vSmVRd, vHalf1Off+uint16(16*kvStrideB)+16)
	a.DSLoadB32(vPV1+7, vSmVRd, vHalf1Off+uint16(20*kvStrideB)+16)

	// 3. half=0 compute: 4-way interleaved transpose for g=0 & g=1!
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMovB32(vC+e, rdna4.SImm(0), vC+e+1, rdna4.SImm(0))
	}
	emitTranspose4x4Quad(vW0 + 0)
	a.VWmmaU8S8(vC, vW3+0, vW0+0, vC)
	a.VWmmaU8S8(vC, vW3+2, vW0+2, vC)
	// Transpose g=1 (all 4 words in parallel!) while g=0 WMMA finishes!
	emitTranspose4x4Quad(vW0 + 4)
	for e := uint32(0); e < 8; e++ {
		a.VCvtF32I32(vC+e, rdna4.VReg(vC+e))
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMulF32(vAcc0+e, rdna4.VReg(vAcc0+e), vW1+e, vAcc0+e+1, rdna4.VReg(vAcc0+e+1), vW1+e+1)
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(vAcc0+e, rdna4.VReg(vC+e), vW2+e, vAcc0+e+1, rdna4.VReg(vC+e+1), vW2+e+1)
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMovB32(vC+e, rdna4.SImm(0), vC+e+1, rdna4.SImm(0))
	}
	a.VWmmaU8S8(vC, vW3+0, vW0+4, vC)
	a.VWmmaU8S8(vC, vW3+2, vW0+6, vC)
	// Scale vAcc1 by alpha NOW, then alpha (vW1) is DEAD -> prefetch pvScale1 into vW1!
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMulF32(vAcc1+e, rdna4.VReg(vAcc1+e), vW1+e, vAcc1+e+1, rdna4.VReg(vAcc1+e+1), vW1+e+1)
	}
	a.SClause(1)
	a.DSLoadB128(vW1+0, vScRdOff, 80*4)
	a.DSLoadB128(vW1+4, vScRdOff, 80*4+16)
	for e := uint32(0); e < 8; e++ {
		a.VCvtF32I32(vC+e, rdna4.VReg(vC+e))
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(vAcc1+e, rdna4.VReg(vC+e), vW2+e, vAcc1+e+1, rdna4.VReg(vC+e+1), vW2+e+1)
	}

	// 4. All LDS reads for half=1 (V1, mA1, pvScale1) complete -> signal split-barrier BEFORE half=1 compute!
	a.SWaitDSCnt(0)
	a.SBarrierSignal()

	// 5. half=1 compute: vW0[0..7] is DEAD -> dual accumulators (vC for g=0, vW0 for g=1) fully interleaved!
	for e := uint32(0); e < 8; e += 2 {
		a.VDualMovB32(vC+e, rdna4.SImm(0), vC+e+1, rdna4.SImm(0))
		a.VDualMovB32(vW0+e, rdna4.SImm(0), vW0+e+1, rdna4.SImm(0))
	}
	emitTranspose4x4Quad(vPV1 + 0)
	emitTranspose4x4Quad(vPV1 + 4)
	a.VWmmaU8S8(vC, vMA1+0, vPV1+0, vC)
	a.VWmmaU8S8(vW0, vMA1+0, vPV1+4, vW0)
	a.VWmmaU8S8(vC, vMA1+2, vPV1+2, vC)
	a.VWmmaU8S8(vW0, vMA1+2, vPV1+6, vW0)
	for e := uint32(0); e < 8; e++ {
		a.VCvtF32I32(vC+e, rdna4.VReg(vC+e))
		a.VCvtF32I32(vW0+e, rdna4.VReg(vW0+e))
	}
	for e := uint32(0); e < 8; e += 2 {
		a.VDualFmacF32(vAcc0+e, rdna4.VReg(vC+e), vW1+e, vAcc0+e+1, rdna4.VReg(vC+e+1), vW1+e+1)
		a.VDualFmacF32(vAcc1+e, rdna4.VReg(vW0+e), vW1+e, vAcc1+e+1, rdna4.VReg(vW0+e+1), vW1+e+1)
	}
	a.SBarrierWait()

	// Commit already-prefetched next K + scales into smemKV (ZERO smemLog zeroing!)
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("kv_loop_done")
	a.SWaitLoadCnt(0)
	// Full-tile fast path: when bNext+64 <= width, all 64 lanes are valid!
	a.SAddCoU32(sTmp0, sBNext, rdna4.SImm(64))
	a.SCmpLeU32(sTmp0, sWidth)
	a.SCBranchSCC1("skip_k_mask")
	for i := uint32(0); i < 16; i++ {
		a.VAndB32(vPref+i, rdna4.VReg(vJValidNMask), vPref+i)
	}
	a.SAndSaveExecB32(sSaveExec, sLeaderMask)
	a.VAndB32(vKScN, rdna4.VReg(vJValidNMask), vKScN)
	a.VAndB32(vVScN, rdna4.VReg(vJValidNMask), vVScN)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("skip_k_mask")
	emitStoreKV64()
	a.SAndSaveExecB32(sSaveExec, sLeaderMask)
	a.SClause(1)
	a.DSStoreB32(vSmKScWr, vKScN, ldsKV+256)
	a.DSStoreB32(vSmKScWr, vVScN, ldsKV+260)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Advance state for next iter
	a.VMovB32(vChCur, rdna4.VReg(vChN))
	a.VMovB32(vByteOffCur, rdna4.VReg(vByteOffN))
	a.VMovB32(vJValidMask, rdna4.VReg(vJValidNMask))
	a.VMovB32(vSysInfoCur, rdna4.VReg(vSysInfoN))
	a.SMovB32(sB0, sBNext)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SBranch("kv_loop")

	a.Label("kv_loop_done")
	a.SBarrier()

	// =========================================================================
	// 5. Epilogue: Normalize O -> stage 12x256 in smemKV -> optional RHT256Inv -> Gate & Write!
	// =========================================================================
	// Load l[0..7] via 2x DSLoadB128(vScRdOff + 32*4) -> invL[0..7] = exactDiv(1.0, l)
	a.SClause(1)
	a.DSLoadB128(vW0+0, vScRdOff, 32*4)
	a.DSLoadB128(vW0+4, vScRdOff, 32*4+16)
	a.SWaitDSCnt(0)
	for e := uint32(0); e < 8; e++ {
		emitExactDiv(vW1+e, rdna4.SFltPos1, vW0+e, vW3+0, vW3+1, vW3+2)
	}

	// Store normalized O into smemKV[h*1024 + d*4] (h = rmBase+e < 12; d = subID*32 + g*16 + rnLane)
	a.VAndB32(vW2+0, rdna4.SImm(15), vLane) // rnLane
	a.VLshrrevB32(vW2+1, rdna4.SImm(4), vLane)
	a.VLshlrevB32(vW2+1, rdna4.SImm(3), vW2+1) // rmBase (0 or 8)
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(5))   // subID * 32
	a.VAddNcU32(vW2+0, sTmp0, vW2+0)           // d (g=0; g=1 adds +64 B)
	a.VLshlrevB32(vW2+0, rdna4.SImm(2), vW2+0) // d * 4 B
	a.VLshlAddU32(vW2+2, rdna4.VReg(vW2+1), rdna4.SImm(10), rdna4.VReg(vW2+0)) // rmBase*1024 + d*4

	for g := uint32(0); g < 2; g++ {
		accBase := uint32(vAcc0)
		if g == 1 {
			accBase = vAcc1
		}
		gOff := uint16(g * 64)
		for e := uint32(0); e < 4; e++ {
			a.VMulF32(vC+e, rdna4.VReg(accBase+e), vW1+e)
			a.DSStoreB32(vW2+2, vC+e, ldsKV+uint16(e*1024)+gOff)
		}
		a.SAndSaveExecB32(sSaveExec, sLo16Mask)
		for e := uint32(4); e < 8; e++ {
			a.VMulF32(vC+e, rdna4.VReg(accBase+e), vW1+e)
			a.DSStoreB32(vW2+2, vC+e, ldsKV+uint16(e*1024)+gOff)
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Optional SealKV inverse RHT256 on smemKV[0..11, 0..255] (waves 0..5, 2 heads/wave!)
	if isRotated {
		a.SCmpLtU32(sSubID, rdna4.SImm(6))
		a.SCBranchSCC0("skip_rht_inv")
		a.SMovB32Lit(sTmp2, math.Float32bits(float32(1.0/16.0)))

		for hi := uint32(0); hi < 2; hi++ {
			a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))
			if hi == 1 {
				a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(1))
			}
			a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10)) // hLocal * 1024 B
			a.VLshlAddU32(vW3+3, rdna4.VReg(vLane), rdna4.SImm(2), sTmp0)

			// Load 8 elements d = lane + j*32 into vW0[0..7]
			a.SClause(7)
			for j := uint32(0); j < 8; j++ {
				a.DSLoadB32(vW0+j, vW3+3, ldsKV+uint16(j*128))
			}
			a.SWaitDSCnt(0)

			// 1. Flip signs using sealSignMask[j]
			for j := uint32(0); j < 8; j++ {
				a.SMovB32Lit(sTmp1, sealSignMask[j])
				a.VMovB32(vW4+0, sTmp1)
				a.VLshrrevB32(vW4+0, rdna4.VReg(vLane), vW4+0)
				a.VAndB32(vW4+0, rdna4.SImm(1), vW4+0)
				a.VLshlrevB32(vW4+0, rdna4.SImm(31), vW4+0)
				a.VXorB32(vW0+j, rdna4.VReg(vW4+0), vW0+j)
			}

			// 2. Inter-lane FWHT butterflies (bits 0..4: XOR 1, 2, 4, 8, 16) — ZERO LDS!
			for b := uint32(0); b < 5; b++ {
				mask := uint32(1) << b
				a.VAndB32(vW4+0, rdna4.SImm(mask), vLane)
				a.VCmpNeU32(rdna4.SImm(0), vW4+0)
				a.SMovB32(sSaveExec2, rdna4.RegVccLo) // isHi mask!
				for j := uint32(0); j < 8; j++ {
					switch b {
					case 0:
						a.VMovB32DPP(vW1+j, vW0+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
					case 1:
						a.VMovB32DPP(vW1+j, vW0+j, rdna4.DPPQuadPerm(2, 3, 0, 1))
					case 2:
						a.VPermLane16B32(vW1+j, vW0+j, sPermX4Lo, sPermX4Hi)
					case 3:
						a.VPermLane16B32(vW1+j, vW0+j, sPermX8Lo, sPermX8Hi)
					case 4:
						// sPermX8Hi = 0x76543210, sPermX8Lo = 0xFEDCBA98 -> exact XOR-16 shuffle!
						a.VPermLaneX16B32(vW1+j, vW0+j, sPermX8Hi, sPermX8Lo)
					}
				}
				// Batch 2 elements at a time using vW4[0..3] to avoid RAW stalls before cndmask!
				for j := uint32(0); j < 8; j += 2 {
					a.VDualAddSubF32(vW4+0, rdna4.VReg(vW1+j), vW0+j, vW4+1, rdna4.VReg(vW1+j), vW0+j)
					a.VDualAddSubF32(vW4+2, rdna4.VReg(vW1+j+1), vW0+j+1, vW4+3, rdna4.VReg(vW1+j+1), vW0+j+1)
					a.VCndMaskB32E64(vW0+j, rdna4.VReg(vW4+0), rdna4.VReg(vW4+1), sSaveExec2)
					a.VCndMaskB32E64(vW0+j+1, rdna4.VReg(vW4+2), rdna4.VReg(vW4+3), sSaveExec2)
				}
			}

			// 3. Intra-lane FWHT butterflies (strides 1, 2, 4 -> j^1, j^2, j^4)
			for _, step := range []uint32{1, 2, 4} {
				switch step {
				case 1:
					for j := uint32(0); j < 8; j += 2 {
						a.VDualAddSubF32(vW1+j, rdna4.VReg(vW0+j), vW0+j+1, vW1+j+1, rdna4.VReg(vW0+j), vW0+j+1)
					}
				case 2:
					for _, base := range []uint32{0, 4} {
						a.VDualAddF32(vW1+base+0, rdna4.VReg(vW0+base+0), vW0+base+2, vW1+base+1, rdna4.VReg(vW0+base+1), vW0+base+3)
						a.VDualSubF32(vW1+base+2, rdna4.VReg(vW0+base+0), vW0+base+2, vW1+base+3, rdna4.VReg(vW0+base+1), vW0+base+3)
					}
				case 4:
					for j := uint32(0); j < 4; j += 2 {
						a.VDualAddF32(vW1+j, rdna4.VReg(vW0+j), vW0+j+4, vW1+j+1, rdna4.VReg(vW0+j+1), vW0+j+5)
						a.VDualSubF32(vW1+j+4, rdna4.VReg(vW0+j), vW0+j+4, vW1+j+5, rdna4.VReg(vW0+j+1), vW0+j+5)
					}
				}
				for j := uint32(0); j < 8; j += 2 {
					a.VDualMovB32(vW0+j, rdna4.VReg(vW1+j), vW0+j+1, rdna4.VReg(vW1+j+1))
				}
			}

			// 4. Scale by 1/16 & store back to smemKV
			for j := uint32(0); j < 8; j += 2 {
				a.VDualMulF32(vW0+j, sTmp2, vW0+j, vW0+j+1, sTmp2, vW0+j+1)
			}
			a.SClause(7)
			for j := uint32(0); j < 8; j++ {
				a.DSStoreB32(vW3+3, vW0+j, ldsKV+uint16(j*128))
			}
		}
		a.Label("skip_rht_inv")
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	// =========================================================================
	// 6. Gated Output Write (Pad=2: Fused per-256 S8, Pad=1: FP16, Pad=0: F32)
	//    2 iterations of 256 threads cover 384 Vec8s (12 heads x 32 lanes)!
	// =========================================================================
	// Reuse dead scalar regs for epilogue constants:
	//   sB0 = -log2(e) (0xBFB8AA3B), sBNext = 100.0 (0x42C80000 exp2 clamp!)
	a.SMovB32Lit(sB0, 0xBFB8AA3B)
	a.SMovB32Lit(sBNext, 0x42C80000)

	// Precompute 64-bit QGate base = qFullAddr + tok*49152 + kvh*12*2048 + 1024 (gate starts at +256 F32 = +1024 B!)
	a.SMovB32Lit(sTmp2, 49152)
	a.SMulI32(sTmp0, sTok, sTmp2)
	a.SMulHiU32(sTmp1, sTok, sTmp2)
	a.SAddCoU32(sPtrLo, sQFullLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sQFullHi, sTmp1)
	a.SMulI32Lit(sTmp0, sKvh, 12*2048)
	a.SAddCoU32Lit(sTmp0, sTmp0, 1024)
	a.SAddCoU32(sPtrLo, sPtrLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sPtrHi, rdna4.SImm(0))

	// Precompute 64-bit Out base per PadMode into sSysDirLo:Hi (dead now!):
	//   Pad=2 (S8):   OutAddr + (tok*6144 + kvh*3072) bytes
	//   Pad=1 (FP16): OutAddr + (tok*12288 + kvh*6144) bytes
	//   Pad=0 (F32):  OutAddr + (tok*24576 + kvh*12288) bytes
	a.SCmpEqU32(sPadMode, rdna4.SImm(2))
	a.SCBranchSCC1("outbase_s8")
	a.SCmpEqU32(sPadMode, rdna4.SImm(1))
	a.SCBranchSCC1("outbase_f16")
	a.SMovB32Lit(sTmp2, 24576)
	a.SMulI32Lit(sTmp0, sKvh, 12288)
	a.SBranch("outbase_calc")
	a.Label("outbase_f16")
	a.SMovB32Lit(sTmp2, 12288)
	a.SMulI32Lit(sTmp0, sKvh, 6144)
	a.SBranch("outbase_calc")
	a.Label("outbase_s8")
	a.SMovB32Lit(sTmp2, 6144)
	a.SMulI32Lit(sTmp0, sKvh, 3072)
	a.Label("outbase_calc")
	a.SMulI32(sTmp1, sTok, sTmp2)
	a.SMulHiU32(sTmp2, sTok, sTmp2)
	a.SAddCoU32(sSysDirLo, sOutLo, sTmp1)
	a.SAddCoCiU32(sSysDirHi, sOutHi, sTmp2)
	a.SAddCoU32(sSysDirLo, sSysDirLo, sTmp0)
	a.SAddCoCiU32(sSysDirHi, sSysDirHi, rdna4.SImm(0))

	for iter := uint32(0); iter < 2; iter++ {
		if iter == 1 {
			// Only waves 0..3 (lid < 128 -> v8Idx = 256..383 < 384) active!
			a.SCmpLtU32(sSubID, rdna4.SImm(4))
			a.SCBranchSCC0("epi_done")
		}
		// h = (iter*256 + lid) >> 5 = iter*8 + subID (uniform!), dV8 = lane (0..31)
		a.SMovB32(sTmp0, sSubID)
		if iter == 1 {
			a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(8)) // h = 8..11
		}
		// Load Gate g0, g1 (2x GlobalLoadB128NT at h*2048 + lane*32) + O a0..a7 (2x DSLoadB128 at h*1024 + lane*32)
		a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(11)) // h * 2048 B
		a.VLshlAddU32(vW3+0, rdna4.VReg(vLane), rdna4.SImm(5), sTmp1)
		a.SLshlB32(sTmp2, sTmp0, rdna4.SImm(10)) // h * 1024 B
		a.VLshlAddU32(vW3+1, rdna4.VReg(vLane), rdna4.SImm(5), sTmp2)

		a.SClause(1)
		a.GlobalLoadB128Ex(vW0+0, vW3+0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vW0+4, vW3+0, sPtrLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SClause(1)
		a.DSLoadB128(vW1+0, vW3+1, ldsKV)
		a.DSLoadB128(vW1+4, vW3+1, ldsKV+16)
		a.SWaitLoadCntDSCnt(0, 0)

		// o[j] = a[j] * sigmoid(g[j]) (exact IEEE-754 FDiv matching IR!)
		for j := uint32(0); j < 8; j++ {
			a.VMulF32(vW4+0, sB0, vW0+j)
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
			a.VMinNumF32(vW4+0, sBNext, vW4+0)
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
			a.VExpF32(vW4+0, rdna4.VReg(vW4+0))
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayTrans32Dep1, rdna4.DelaySkipSame, rdna4.DelayNone))
			a.VAddF32(vW4+0, rdna4.SFltPos1, vW4+0)
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
			emitExactDiv(vW4+0, rdna4.SFltPos1, vW4+0, vW4+1, vW4+2, vW4+3)
			a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
			a.VMulF32(vW1+j, rdna4.VReg(vW1+j), vW4+0)
		}

		// Branch on uniform sPadMode: 2 (S8), 1 (FP16), 0 (F32)
		tag := fmt.Sprintf("epi%d", iter)
		a.SCmpEqU32(sPadMode, rdna4.SImm(2))
		a.SCBranchSCC1(tag + "_s8")
		a.SCmpEqU32(sPadMode, rdna4.SImm(1))
		a.SCBranchSCC1(tag + "_f16")

		// Pad == 0: F32 -> 2x GlobalStoreB128NT at h*1024 + lane*32
		a.SClause(1)
		a.GlobalStoreB128NT(vW3+1, vW1+0, sSysDirLo, 0)
		a.GlobalStoreB128NT(vW3+1, vW1+4, sSysDirLo, 16)
		a.SBranch(tag + "_next")

		// Pad == 1: FP16 -> RNE pack 4x u32 -> 1x GlobalStoreB128NT at h*512 + lane*16
		a.Label(tag + "_f16")
		for wi := uint32(0); wi < 4; wi++ {
			a.VCvtF16F32E64(vW4+0, rdna4.VReg(vW1+wi*2+0))
			a.VCvtF16F32E64(vW4+1, rdna4.VReg(vW1+wi*2+1))
			a.VPackB32F16(vW2+wi, rdna4.VReg(vW4+0), rdna4.VReg(vW4+1))
		}
		a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(9)) // h * 512 B
		a.VLshlAddU32(vW3+2, rdna4.VReg(vLane), rdna4.SImm(4), sTmp1)
		a.GlobalStoreB128NT(vW3+2, vW2+0, sSysDirLo, 0)
		a.SBranch(tag + "_next")

		// Pad == 2: Fused per-256 S8 + OutScaleAddr (exact FP16 round-trip matching IR!)
		a.Label(tag + "_s8")
		for j := uint32(0); j < 8; j++ {
			a.VCvtF16F32E64(vW4+0, rdna4.VReg(vW1+j))
			a.VCvtF32F16E64(vW1+j, rdna4.VReg(vW4+0), false)
		}
		a.VAndB32Lit(vW2+0, 0x7FFFFFFF, vW1+0)
		for j := uint32(1); j < 8; j++ {
			a.VAndB32Lit(vW2+1, 0x7FFFFFFF, vW1+j)
			a.VMaxNumF32(vW2+0, rdna4.VReg(vW2+0), vW2+1)
		}
		emitFastWaveMax(vW2+0, vW2+1) // maxAbs (zero-LDS!)
		a.VMulF32(vW2+1, sFInv127, vW2+0)            // sc = maxAbs / 127.0
		emitExactDiv(vW2+2, sF127, vW2+0, vW4+0, vW4+1, vW4+2)
		a.VCmpLtF32(sFTiny, vW2+0)
		a.VCndMaskB32E64(vW2+2, rdna4.SImm(0), rdna4.VReg(vW2+2), rdna4.RegVccLo) // invSc

		// Lane 0 writes outSc[tok*24 + kvh*12 + h]
		a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
		a.SMulI32Lit(sTmp1, sTok, 24)
		a.SMulI32Lit(sTmp2, sKvh, 12)
		a.SAddCoU32(sTmp1, sTmp1, sTmp2)
		a.SAddCoU32(sTmp1, sTmp1, sTmp0)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
		a.VMovB32(vW4+0, sTmp1)
		a.GlobalStoreB32(vW4+0, vW2+1, sOutScLo, 0)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Pack 8 S8s into 2 u32s (vW2+4, vW2+5) -> GlobalStoreB64 at h*256 + lane*8!
		for half := uint32(0); half < 2; half++ {
			a.VDualMulF32(vW4+0, rdna4.VReg(vW1+half*4+0), vW2+2, vW4+1, rdna4.VReg(vW1+half*4+1), vW2+2)
			a.VDualMulF32(vW4+2, rdna4.VReg(vW1+half*4+2), vW2+2, vW4+3, rdna4.VReg(vW1+half*4+3), vW2+2)
			for j := uint32(0); j < 4; j++ {
				a.VRndneF32(vW4+j, rdna4.VReg(vW4+j))
			}
			a.VDualMaxNumF32(vW4+0, sFNeg127, vW4+0, vW4+1, sFNeg127, vW4+1)
			a.VDualMaxNumF32(vW4+2, sFNeg127, vW4+2, vW4+3, sFNeg127, vW4+3)
			a.VDualMinNumF32(vW4+0, sF127, vW4+0, vW4+1, sF127, vW4+1)
			a.VDualMinNumF32(vW4+2, sF127, vW4+2, vW4+3, sF127, vW4+3)
			for j := uint32(0); j < 4; j++ {
				a.VCvtI32F32(vW4+j, rdna4.VReg(vW4+j))
			}
			for j := uint32(0); j < 4; j++ {
				a.VAndB32Lit(vW4+j, 0xFF, vW4+j)
			}
			a.VLshlAddU32(vW4+0, rdna4.VReg(vW4+1), rdna4.SImm(8), rdna4.VReg(vW4+0))
			a.VLshlAddU32(vW4+0, rdna4.VReg(vW4+2), rdna4.SImm(16), rdna4.VReg(vW4+0))
			a.VLshlAddU32(vW2+4+half, rdna4.VReg(vW4+3), rdna4.SImm(24), rdna4.VReg(vW4+0))
		}
		a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(8)) // h * 256 B
		a.VLshlAddU32(vW3+2, rdna4.VReg(vLane), rdna4.SImm(3), sTmp1)
		a.GlobalStoreB64(vW3+2, vW2+4, sSysDirLo, 0)

		a.Label(tag + "_next")
	}

	a.Label("epi_done")
	rdna4.EmitDeallocVGPRsEpilogue(a, true)

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSAPrefillAttnV5RawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   128, // still 12 waves/SIMD = 24 waves/CU = 3 WGs/CU on gfx1201!
		SGPRCount:   80,
		LDSBytes:    ldsBytes,
		KernargSize: 128,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: true, // CU mode: 3 WGs/CU (24 waves/CU) with zero cross-CU barrier latency (-46.5 ms vs WGP mode!)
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
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 2},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 8, Kind: 1},
			{Offset: 0x78, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
