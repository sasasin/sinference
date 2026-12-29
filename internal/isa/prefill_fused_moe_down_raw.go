package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildGroupedFusedMoEDownRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8-WMMA Grouped Fused MoE Down kernel for IQ4_NL, Q5_0, and Q2_0 (both Normal M128xN128 and Tail M64xN128/M64xN256).
// 100% compatible with GroupedFusedMoEV2PushConst (88 B -> 96 B).
//
// Key optimizations vs IR:
//   - 128-bit GlobalLoadB128 (+ GlobalLoadB32 for IQ4_NL / Q5_0 / Q2_0 Tail) replacing 3..11 scalar loads.
//   - 128-bit DSStoreB128 for smemA and smemB (80-B stride = 16-B aligned, bank-conflict-free).
//   - 64-bit DSLoadB64 for all WMMA A/B operands + 2x DSLoadB128 for xSc[0..7] + 4-way pipelined scale-accum.
//   - Software-pipelined K-loop overlapping next K-tile's X/W/Sc global loads with WMMA + split-barrier.
//   - 128 VGPRs (96 VGPRs for Tail IQ4_NL/Q5_0 -> W/SM=16!), ~4 KB code (fits cleanly in 32 KB I-cache).
func BuildGroupedFusedMoEDownRawSpec(dType gguf.TensorType, tail bool) rdna4.KernelSpec {
	isIQ4 := dType == gguf.TypeIQ4_NL
	isQ2 := dType == gguf.TypeQ2_0
	isQ5 := dType == gguf.TypeQ5_0
	isDual32 := isIQ4 || isQ5
	if !isIQ4 && !isQ2 && !isQ5 {
		panic(fmt.Sprintf("BuildGroupedFusedMoEDownRawSpec: unsupported type %s", dType))
	}

	mTile := uint32(128)
	nTile := uint32(128)
	nWaveM := uint32(2)
	nWaveN := uint32(4)
	nHM := uint32(4) // 64 M / wave
	name := fmt.Sprintf("GroupedFusedMoEDownS8V2_%s", dType.String())
	if tail {
		mTile = 64
		name = fmt.Sprintf("GroupedFusedMoEDownS8V2Tail_%s", dType.String())
		if isDual32 {
			nTile = 128
			nWaveM = 2
			nWaveN = 4
			nHM = 2 // 32 M / wave
		} else {
			nTile = 256
			nWaveM = 1
			nWaveN = 8
			nHM = 4 // 64 M / wave
		}
	}
	_ = nWaveM
	_ = nWaveN

	// SGPR layout (all SLoadB128 / SLoadB64 destinations properly aligned!):
	const (
		sJobsLo, sJobsHi = 4, 5   // 0x00
		sTMapLo, sTMapHi = 6, 7   // 0x08
		sXS8Lo, sXS8Hi   = 8, 9   // 0x10
		sXScLo, sXScHi   = 10, 11 // 0x18
		sOutLo, sOutHi   = 12, 13 // 0x28
		sLutLo, sLutHi   = 14, 15 // 0x38
		sN               = 16     // 0x48 (4-SGPR aligned!)
		sK               = 17     // 0x4C
		sTotalMTiles     = 18     // 0x50
		sPad0            = 19     // 0x54
		sJobIdx          = 20     // 2-SGPR aligned for SLoadB64
		sMLocalBase      = 21
		sDownLo, sDownHi = 22, 23 // BDADown from job+16
		sTokCnt          = 24     // 2-SGPR aligned for SLoadB64 from job+28? No, +28 not 8-B aligned; load SLoadB32!
		sOutOff          = 25
		sTileNBase       = 26
		sRowBytes        = 27
		sNBlkX           = 28
		sKNext           = 29
		sKCur            = 30
		sTmp0            = 31
		sTmp1            = 32
		sTmp2            = 33
		sSaveExec        = 34
		sSaveExec2       = 35
		sJobBaseLo       = 36
		sJobBaseHi       = 37
		sWBaseLo, sWBaseHi = 38, 39
		sNDiv8           = 40
		sXRowStride      = 41 // K bytes
		sXScRowStride    = 42 // nBlkX * 4 bytes
		sHalf1Mask       = 43 // 0xAAAAAAAA
		sTileNV8         = 44
		sWRowMask        = 45 // per-lane valid mask: wRowGlob < N
		sPerm0145        = 46 // 0x05040100 (VPermB32 IQ4_NL pack)
		sPermEven        = 47 // 0x06040200 (VPermB32 IQ4_NL lo bytes)
		sPermOdd         = 48 // 0x07050301 (VPermB32 IQ4_NL hi bytes)
	)

	// LDS layout (80-B stride = 20 u32 = 16-B aligned for DSStoreB128, bank-conflict-free!):
	//   smemA   : mTile * 80 B
	//   smemB   : nTile * 80 B
	//   smemXSc : (isDual32 ? mTile*2 : mTile) * 4 B
	//   smemD   : (isDual32 ? nTile*2 : nTile) * 4 B
	//   smemLut : isIQ4 ? 512 B (256 x u16) : isQ2 ? 1024 B (256 x u32) : 0 B (Q5_0)
	// Also note: during epilogue, smemA+smemB (>= 15,360 B) is reused as FP16 staging buffer!
	const smStrideB uint32 = 80
	ldsA := uint16(0)
	ldsB := uint16(mTile * smStrideB)
	ldsXSc := ldsB + uint16(nTile*smStrideB)
	xScBytes := mTile * 4
	if isDual32 {
		xScBytes = mTile * 8
	}
	ldsD := ldsXSc + uint16(xScBytes)
	dBytes := nTile * 4
	if isDual32 {
		dBytes = nTile * 8
	}
	ldsLut := ldsD + uint16(dBytes)
	lutBytes := uint32(0)
	if isIQ4 {
		lutBytes = 512
	} else if isQ2 {
		lutBytes = 1024
	}
	ldsBytes := uint32(ldsLut) + lutBytes

	// VGPR layout:
	//   nHM == 2 (Tail IQ4_NL -> 96 VGPRs, W/SM=16!):
	//     v[0:31]  : accF32[0..3] (4 tiles x 8 F32)
	//     base = 32
	//   nHM == 4 (Normal M128xN128 & Tail M64xN256 -> 128 VGPRs, W/SM=12!):
	//     v[0:63]  : accF32[0..7] (8 tiles x 8 F32)
	//     base = 64
	//   Relative to base (64 VGPRs total):
	//     +0..+7   : vC0 (WMMA S32 acc for hn=0)
	//     +8..+15  : vC1 (WMMA S32 acc for hn=1)
	//     +16..+23 : vB0[0..1] (+16..+19), vB1[0..1] (+20..+23)
	//     +24..+31 : vA0 (+24..+25), vA1 (+26..+27), vANxt0 (+28..+29), vANxt1 (+30..+31)
	//                (also vXSc[0..7] during scale-accum, and epilogue scratch!)
	//     +32..+35 : vPrefX0 (4 VGPRs)
	//     +36..+39 : vPrefX1 (4 VGPRs; unused if mTile==64)
	//     +40..+44 : vPrefW (5 VGPRs: u0..u4 for IQ4_NL / Q2_0 Tail; u0..u3 for Q2_0 Normal)
	//     +45      : vPrefXSc (1 VGPR)
	//     +46..+47 : vWSc0, vWSc1
	//     +48      : vLid
	//     +49      : vSmWrX0
	//     +50      : vSmWrW
	//     +51      : vSmRdA
	//     +52      : vSmRdB
	//     +53      : vXOff0 (byte offset in XS8)
	//     +54      : vXOff1 (byte offset in XS8; or vXScRdOff when mTile==64)
	//     +55      : vWOff  (row * rowBytes + halfOff)
	//     +56      : vXScOff (global byte offset in XSc)
	//     +57      : vWRowMask (0xFFFFFFFF if wRowGlob < N else 0)
	//     +58      : vXScRdOff (LDS byte offset for lane's xSc[0..7])
	//     +59      : vWScRdOff (LDS byte offset for lane's wSc0)
	//     +60..+63 : vT0..vT3
	base := nHM * 16 // 32 or 64
	// 4 S32 accumulators (vC0, vC1, vC2, vC3 = 32 VGPRs) run 2 hm blocks together (distance=4 WMMAs -> ZERO RAW stalls!):
	//   Tail IQ4_NL/Q5_0: 112 VGPRs (13 w/SIMD); Normal IQ4_NL/Q5_0/Q2_0 & Tail Q2_0: 144 VGPRs (10 w/SIMD -> 5 WGs/WGP!).
	vC0 := base + 0
	vC1 := base + 8
	vC2 := base + 16
	vC3 := base + 24
	cExtra := uint32(16)
	vB0 := base + cExtra + 16
	vB1 := base + cExtra + 20
	vA := base + cExtra + 24
	vANxt := base + cExtra + 28
	vPrefX0 := base + cExtra + 32
	vPrefX1 := base + cExtra + 36
	vPrefW := base + cExtra + 40
	vPrefXSc := base + cExtra + 45
	vWSc0 := base + cExtra + 46
	vWSc1 := base + cExtra + 47
	vLid := base + cExtra + 48
	vSmWrX0 := base + cExtra + 49
	vSmWrW := base + cExtra + 50
	vSmRdA := base + cExtra + 51
	vSmRdB := base + cExtra + 52
	vXOff0 := base + cExtra + 53
	vXOff1 := base + cExtra + 54
	vWOff := base + cExtra + 55
	vXScOff := base + cExtra + 56
	vPrefW5 := base + cExtra + 57
	vXScRdOff := base + cExtra + 58
	vWScRdOff := base + cExtra + 59
	vT0 := base + cExtra + 60
	vT1 := base + cExtra + 61
	vT2 := base + cExtra + 62
	vT3 := base + cExtra + 63
	vgprCount := base + cExtra + 64 // 112 or 144 -> ALWAYS fits 5 WGs/WGP!

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgN
	a.SMovB32(3, rdna4.RegTTmp7) // wgM
	a.SLoadB128(sJobsLo, 0, 0x00)
	a.SLoadB128(sXS8Lo, 0, 0x10)
	a.SLoadB64(sOutLo, 0, 0x28)
	a.SLoadB64(sLutLo, 0, 0x38)
	a.SLoadB128(sN, 0, 0x48)
	a.SWaitKMCnt(0)

	// 1. Early exit if wgM >= TotalMTiles
	a.SCmpGeU32(3, sTotalMTiles)
	a.SCBranchSCC1("early_exit")

	// 2. Build 256-entry LUT in LDS[ldsLut] (all 256 threads participate!)
	if isIQ4 {
		// Each thread lid (0..255): low nibble = lut[lid & 15], high nibble = lut[lid >> 4] -> u16 in smemLut[lid]
		a.VAndB32(vT0, rdna4.SImm(15), vLid)
		a.VLshrrevB32(vT1, rdna4.SImm(4), vLid)
		a.SClause(1)
		a.GlobalLoadU8(vT2, vT0, sLutLo, 0)
		a.GlobalLoadU8(vT3, vT1, sLutLo, 0)
		// Also load TileMap[wgM] while LUT loads are in flight!
		a.SLshlB32(sTmp0, 3, rdna4.SImm(3))
		a.SAddCoU32(sJobBaseLo, sTMapLo, sTmp0)
		a.SAddCoCiU32(sJobBaseHi, sTMapHi, rdna4.SImm(0))
		a.SLoadB64(sJobIdx, sJobBaseLo, 0)
		a.SWaitLoadCnt(0)
		a.VLshlAddU32(vT2, rdna4.VReg(vT3), rdna4.SImm(8), rdna4.VReg(vT2))
		a.VLshlrevB32(vT0, rdna4.SImm(1), vLid)
		a.DSStoreB16(vT0, vT2, ldsLut)
	} else if isQ2 {
		// Q2_0: lid (0..255) -> 4 packed signed int8 bytes (q_k - 1) -> u32 in smemLut[lid]
		a.SLshlB32(sTmp0, 3, rdna4.SImm(3))
		a.SAddCoU32(sJobBaseLo, sTMapLo, sTmp0)
		a.SAddCoCiU32(sJobBaseHi, sTMapHi, rdna4.SImm(0))
		a.SLoadB64(sJobIdx, sJobBaseLo, 0)

		a.VMovB32(vT2, rdna4.SImm(0))
		for k := uint32(0); k < 4; k++ {
			a.VBfeU32(vT0, rdna4.VReg(vLid), rdna4.SImm(k*2), rdna4.SImm(2))
			a.VAddNcU32(vT0, rdna4.SNeg(-1), vT0) // q - 1 (mod 256)
			a.VAndB32Lit(vT0, 0xFF, vT0)
			if k == 0 {
				a.VMovB32(vT2, rdna4.VReg(vT0))
			} else {
				a.VLshlAddU32(vT2, rdna4.VReg(vT0), rdna4.SImm(k*8), rdna4.VReg(vT2))
			}
		}
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT0, vT2, ldsLut)
	} else {
		// Q5_0: no LUT needed — just load TileMap[wgM]
		a.SLshlB32(sTmp0, 3, rdna4.SImm(3))
		a.SAddCoU32(sJobBaseLo, sTMapLo, sTmp0)
		a.SAddCoCiU32(sJobBaseHi, sTMapHi, rdna4.SImm(0))
		a.SLoadB64(sJobIdx, sJobBaseLo, 0)
	}

	// 3. Load job metadata: BDADown (+16), TokCnt (+28), OutOff (+32)
	a.SWaitKMCnt(0)
	a.SMovB32(sTmp2, rdna4.SImm(48))
	a.SMulI32(sTmp0, sJobIdx, sTmp2)
	a.SMulHiU32(sTmp1, sJobIdx, sTmp2)
	a.SAddCoU32(sJobBaseLo, sJobsLo, sTmp0)
	a.SAddCoCiU32(sJobBaseHi, sJobsHi, sTmp1)
	a.SLoadB64(sDownLo, sJobBaseLo, 0x10)
	a.SLoadB32(sTokCnt, sJobBaseLo, 0x1C)
	a.SLoadB32(sOutOff, sJobBaseLo, 0x20)
	a.SWaitKMCnt(0)
	if !isQ5 {
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	// 4. Precompute tile & per-thread invariants
	if nTile == 128 {
		a.SLshlB32(sTileNBase, 2, rdna4.SImm(7))
	} else {
		a.SLshlB32(sTileNBase, 2, rdna4.SImm(8))
	}
	if isDual32 {
		a.SLshrB32(sNBlkX, sK, rdna4.SImm(5))
	} else {
		a.SLshrB32(sNBlkX, sK, rdna4.SImm(6))
	}
	if isQ5 {
		a.SMulI32Lit(sRowBytes, sNBlkX, 22)
	} else {
		a.SMulI32Lit(sRowBytes, sNBlkX, 18)
	}
	a.SMovB32(sXRowStride, sK)
	a.SLshlB32(sXScRowStride, sNBlkX, rdna4.SImm(2))
	a.SLshrB32(sNDiv8, sN, rdna4.SImm(3))
	a.SLshrB32(sTileNV8, sTileNBase, rdna4.SImm(3))
	a.SMovB32Lit(sHalf1Mask, 0xAAAAAAAA)
	if isIQ4 {
		a.SMovB32Lit(sPerm0145, 0x05040100)
		a.SMovB32Lit(sPermEven, 0x06040200)
		a.SMovB32Lit(sPermOdd, 0x07050301)
	}

	// Zero accumulators
	for r := uint32(0); r < base; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	// X load invariants: ldRow0 = lid >> 2 (0..63), ldColB = (lid & 3) << 4 (0, 16, 32, 48)
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid) // ldRow0 (0..63)
	a.VAndB32(vT1, rdna4.SImm(3), vLid)     // ldColV4 (0..3)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)  // ldColB (0, 16, 32, 48)
	a.VMadU32U24Lit(vSmWrX0, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT1))

	// vXOff0 = rowSafe(ldRow0) * K + ldColB
	a.VAddNcU32(vT2, sMLocalBase, vT0) // mLoc0
	a.VCmpGtU32(sTokCnt, vT2)
	a.VAddNcU32(vT3, sOutOff, vT2)
	a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT3), rdna4.RegVccLo)
	a.VMulLoU32(vXOff0, rdna4.VReg(vT2), sXRowStride)
	a.VAddNcU32(vXOff0, rdna4.VReg(vXOff0), vT1)

	if mTile == 128 {
		// vXOff1 = rowSafe(ldRow0 + 64) * K + ldColB
		a.VAddNcU32Lit(vT2, 64, vT0)
		a.VAddNcU32(vT2, sMLocalBase, vT2)
		a.VCmpGtU32(sTokCnt, vT2)
		a.VAddNcU32(vT3, sOutOff, vT2)
		a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT3), rdna4.RegVccLo)
		a.VMulLoU32(vXOff1, rdna4.VReg(vT2), sXRowStride)
		a.VAddNcU32(vXOff1, rdna4.VReg(vXOff1), vT1)
	}

	// XSc global load offset:
	//   Dual32 (IQ4_NL/Q5_0) M128: lid in 0..255 -> scBlkHalf = lid >> 7 (0..1), scRowM = lid & 127 -> ALL 256 threads active!
	//   Dual32 (IQ4_NL/Q5_0) M64 : lid in 0..127 -> scBlkHalf = (lid >> 6) & 1, scRowM = lid & 63
	//   Q2_0   M128: lid in 0..127 -> scBlkHalf = 0, scRowM = lid & 127
	//   Q2_0   M64 : lid in 0..63  -> scBlkHalf = 0, scRowM = lid & 63
	if isDual32 && mTile == 128 {
		a.VLshrrevB32(vT0, rdna4.SImm(7), vLid)  // scBlkHalf (0..1)
		a.VAndB32Lit(vT1, 127, vLid)             // scRowM (0..127)
	} else if isDual32 && mTile == 64 {
		a.VLshrrevB32(vT0, rdna4.SImm(6), vLid)
		a.VAndB32(vT0, rdna4.SImm(1), vT0) // scBlkHalf (0..1)
		a.VAndB32(vT1, rdna4.SImm(63), vLid)
	} else if mTile == 128 {
		a.VMovB32(vT0, rdna4.SImm(0))
		a.VAndB32Lit(vT1, 127, vLid)
	} else {
		a.VMovB32(vT0, rdna4.SImm(0))
		a.VAndB32(vT1, rdna4.SImm(63), vLid)
	}
	a.VAddNcU32(vT2, sMLocalBase, vT1) // scMLoc
	a.VCmpGtU32(sTokCnt, vT2)
	if !isDual32 || mTile == 64 {
		nScActive := mTile
		if isDual32 {
			nScActive = mTile * 2
		}
		a.SMovB32Lit(sTmp0, nScActive)
		a.SMovB32(sSaveExec, rdna4.RegVccLo)
		a.VCmpGtU32(sTmp0, vLid)
		a.SAndB32(sSaveExec, sSaveExec, rdna4.RegVccLo)
	} else {
		a.SMovB32(sSaveExec, rdna4.RegVccLo)
	}
	// Note: sSaveExec holds per-wave valid XSc mask! Wait: store mask bit in vXScOff MSB? Even cleaner:
	// compute rowSafe * nBlkX * 4 + scBlkHalf * 4, and for out-of-bounds mLoc >= tokCnt zero AFTER load?
	// Wait: XSc buffer is always valid for row 0, so clamp rowSafe=0 when invalid and store mask in sSaveExec2!
	a.SMovB32(sSaveExec2, sSaveExec) // per-wave valid mask for XSc (constant for entire K-loop!)
	a.VAddNcU32(vT3, sOutOff, vT2)
	a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT3), sSaveExec2)
	a.VMulLoU32(vXScOff, rdna4.VReg(vT2), sXScRowStride)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
	a.VAddNcU32(vXScOff, rdna4.VReg(vXScOff), vT0)

	// W load invariants:
	//   nTile == 128 (IQ4_NL normal/tail, Q2_0 normal): wRowLoc = lid >> 1 (0..127), wHalf = lid & 1
	//   nTile == 256 (Q2_0 tail):                       wRowLoc = lid (0..255), wHalf = 0
	if nTile == 128 {
		a.VLshrrevB32(vT0, rdna4.SImm(1), vLid) // wRowLoc (0..127)
		a.VAndB32(vT1, rdna4.SImm(1), vLid)     // wHalf (0..1)
		a.VLshlrevB32(vT2, rdna4.SImm(5), vT1)  // wHalf * 32 bytes
		a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT2))
	} else {
		a.VMovB32(vT0, rdna4.VReg(vLid)) // wRowLoc (0..255)
		a.VMovB32(vT1, rdna4.SImm(0))
		a.VMulLoU32Lit(vSmWrW, rdna4.VReg(vT0), smStrideB)
	}
	a.VAddNcU32(vT2, sTileNBase, vT0) // wRowGlob
	a.VCmpGtU32(sN, vT2)
	a.SMovB32(sWRowMask, rdna4.RegVccLo)
	// Compute 64-bit base sWBaseLo/Hi = BDADown + tileNBase * rowBytes (then vWOff fits in 32-bit!)
	a.SMulI32(sTmp0, sTileNBase, sRowBytes)
	a.SMulHiU32(sTmp1, sTileNBase, sRowBytes)
	a.SAddCoU32(sWBaseLo, sDownLo, sTmp0)
	a.SAddCoCiU32(sWBaseHi, sDownHi, sTmp1)
	// Note: for OOB rows (wRowGlob >= N), clamp wRowLocal = 0 -> reads tileNBase's row 0 (safe!) and masked by sWRowMask!
	a.VCndMaskB32E64(vT3, rdna4.SImm(0), rdna4.VReg(vT0), sWRowMask)
	a.VMulLoU32(vWOff, rdna4.VReg(vT3), sRowBytes)
	if isIQ4 {
		// wHalf=0 -> +0 B, wHalf=1 -> +16 B (4-byte aligned!)
		a.VLshlrevB32(vT2, rdna4.SImm(4), vT1)
		a.VAddNcU32(vWOff, rdna4.VReg(vWOff), vT2)
	} else if isQ5 {
		// wHalf=0 -> +0 B, wHalf=1 -> +20 B (4-byte aligned inside 44-B block pair!)
		a.VMulLoU32Lit(vT2, rdna4.VReg(vT1), 20)
		a.VAddNcU32(vWOff, rdna4.VReg(vWOff), vT2)
	}

	// WMMA LDS read offsets (constant for entire K-loop!):
	//   vSmRdA = (subMBase + (lane & 15)) * 80 + ((lane >> 4) & 1) * 8 + ldsA
	//   vSmRdB = (subNBase + (lane & 15)) * 80 + ((lane >> 4) & 1) * 8 + ldsB
	//   vWScRdOff = (subNBase + (lane & 15)) * 4 + ldsD
	//   vXScRdOff = (subMBase + ((lane >> 4) & 1) * 8) * 4 + ldsXSc
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid) // subID (0..7)
	a.VAndB32(vT1, rdna4.SImm(15), vLid)    // rnLane (0..15)
	a.VLshrrevB32(vT2, rdna4.SImm(4), vLid)
	a.VAndB32(vT2, rdna4.SImm(1), vT2)     // (lane >> 4) & 1
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT2) // ((lane >> 4) & 1) * 8 bytes

	if tail && isQ2 {
		// M64xN256: subMBase = 0, subNBase = subID * 32
		a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT1), smStrideB, rdna4.VReg(vT3))
		a.VLshlrevB32(vT0, rdna4.SImm(5), vT0) // subNBase = subID * 32
		a.VAddNcU32(vT1, rdna4.VReg(vT0), vT1) // subNBase + rnLane
		a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT1), smStrideB, rdna4.VReg(vT3))
		a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)
		a.VLshlrevB32(vWScRdOff, rdna4.SImm(2), vT1)
		a.VAddNcU32Lit(vWScRdOff, uint32(ldsD), vWScRdOff)
		a.VLshlrevB32(vXScRdOff, rdna4.SImm(5), vT2) // ((lane>>4)&1)*8*4 = *32
		a.VAddNcU32Lit(vXScRdOff, uint32(ldsXSc), vXScRdOff)
	} else {
		// M128xN128 (subMBase = (subID>>2)*64) or Tail M64xN128 (subMBase = (subID>>2)*32), subNBase = (subID&3)*32
		a.VLshrrevB32(vC0, rdna4.SImm(2), vT0) // subM (0..1)
		if mTile == 128 {
			a.VLshlrevB32(vC0, rdna4.SImm(6), vC0) // subMBase = subM * 64
		} else {
			a.VLshlrevB32(vC0, rdna4.SImm(5), vC0) // subMBase = subM * 32
		}
		a.VAddNcU32(vC1, rdna4.VReg(vC0), vT1) // subMBase + rnLane
		a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vC1), smStrideB, rdna4.VReg(vT3))

		a.VAndB32(vT0, rdna4.SImm(3), vT0)     // subN (0..3)
		a.VLshlrevB32(vT0, rdna4.SImm(5), vT0) // subNBase = subN * 32
		a.VAddNcU32(vT1, rdna4.VReg(vT0), vT1) // subNBase + rnLane
		a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT1), smStrideB, rdna4.VReg(vT3))
		a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)

		a.VLshlrevB32(vWScRdOff, rdna4.SImm(2), vT1)
		a.VAddNcU32Lit(vWScRdOff, uint32(ldsD), vWScRdOff)

		a.VAddNcU32(vT2, rdna4.VReg(vC0), vT3) // subMBase + ((lane>>4)&1)*8
		a.VLshlrevB32(vXScRdOff, rdna4.SImm(2), vT2)
		a.VAddNcU32Lit(vXScRdOff, uint32(ldsXSc), vXScRdOff)
	}

	// =========================================================================
	// 5. Helpers: Prefetch Next K-Tile, Commit to LDS, and Unified WMMA
	// =========================================================================
	emitPrefetch := func(sKArg uint32, tag string) {
		// X loads (128-bit coalesced): sXS8 + vXOff0 + kBase
		a.SAddCoU32(sJobBaseLo, sXS8Lo, sKArg)
		a.SAddCoCiU32(sJobBaseHi, sXS8Hi, rdna4.SImm(0))
		if mTile == 128 {
			a.SClause(1)
			a.GlobalLoadB128(vPrefX0, vXOff0, sJobBaseLo, 0)
			a.GlobalLoadB128(vPrefX1, vXOff1, sJobBaseLo, 0)
		} else {
			a.GlobalLoadB128(vPrefX0, vXOff0, sJobBaseLo, 0)
		}

		// XSc load: blkByte = (kBase >> 5)*4 for IQ4/Q5, (kBase >> 6)*4 for Q2_0
		if isDual32 {
			a.SLshrB32(sTmp0, sKArg, rdna4.SImm(3)) // (kBase>>5)<<2
		} else {
			a.SLshrB32(sTmp0, sKArg, rdna4.SImm(4)) // (kBase>>6)<<2
		}
		a.SAddCoU32(sJobBaseLo, sXScLo, sTmp0)
		a.SAddCoCiU32(sJobBaseHi, sXScHi, rdna4.SImm(0))
		a.GlobalLoadB32(vPrefXSc, vXScOff, sJobBaseLo, 0)

		// W loads:
		if isIQ4 {
			// pairByteOff = (kBase >> 6) * 36 (4-byte aligned!)
			a.SLshrB32(sTmp0, sKArg, rdna4.SImm(6))
			a.SMulI32Lit(sTmp0, sTmp0, 36)
			a.SAddCoU32(sJobBaseLo, sWBaseLo, sTmp0)
			a.SAddCoCiU32(sJobBaseHi, sWBaseHi, rdna4.SImm(0))
			a.SClause(1)
			a.GlobalLoadB128Ex(vPrefW+0, vWOff, sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
			a.GlobalLoadB32Ex(vPrefW+4, vWOff, sJobBaseLo, 16, rdna4.THDefault, rdna4.ScopeCU)
		} else if isQ5 {
			// pairByteOff = (kBase >> 6) * 44 (4-byte aligned!). Both wHalf=0 (+0) & wHalf=1 (+20) read 24 B cleanly!
			a.SLshrB32(sTmp0, sKArg, rdna4.SImm(6))
			a.SMulI32Lit(sTmp0, sTmp0, 44)
			a.SAddCoU32(sJobBaseLo, sWBaseLo, sTmp0)
			a.SAddCoCiU32(sJobBaseHi, sWBaseHi, rdna4.SImm(0))
			a.SClause(2)
			a.GlobalLoadB128Ex(vPrefW+0, vWOff, sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
			a.GlobalLoadB32Ex(vPrefW+4, vWOff, sJobBaseLo, 16, rdna4.THDefault, rdna4.ScopeCU)
			a.GlobalLoadB32Ex(vPrefW5, vWOff, sJobBaseLo, 20, rdna4.THDefault, rdna4.ScopeCU)
		} else if nTile == 128 {
			// Q2_0 Normal (128 rows x 2 halves): ONE single GlobalLoadB128 per thread!
			//   blkIdx = kBase >> 6; pairOff = (blkIdx >> 1) * 36; isOdd = blkIdx & 1
			//   even: wHalf=0 -> +0, wHalf=1 -> +8
			//   odd : wHalf=0 -> +16, wHalf=1 -> +20 (0 OOB bytes!)
			a.SLshrB32(sTmp1, sKArg, rdna4.SImm(6))
			a.SLshrB32(sTmp0, sTmp1, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 36)
			a.SAndB32(sTmp1, sTmp1, rdna4.SImm(1)) // isOdd
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0(tag + "_q2_odd")
			// even: vT0 = vWOff + (lid & 1) * 8
			a.VAndB32(vT0, rdna4.SImm(1), vLid)
			a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(3), rdna4.VReg(vWOff))
			a.SAddCoU32(sJobBaseLo, sWBaseLo, sTmp0)
			a.SAddCoCiU32(sJobBaseHi, sWBaseHi, rdna4.SImm(0))
			a.GlobalLoadB128Ex(vPrefW+0, vT0, sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
			a.SBranch(tag + "_q2_ld_done")
			a.Label(tag + "_q2_odd")
			// odd: vT0 = vWOff + (lid & 1) * 4, base + 16
			a.VAndB32(vT0, rdna4.SImm(1), vLid)
			a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(2), rdna4.VReg(vWOff))
			a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(16))
			a.SAddCoU32(sJobBaseLo, sWBaseLo, sTmp0)
			a.SAddCoCiU32(sJobBaseHi, sWBaseHi, rdna4.SImm(0))
			a.GlobalLoadB128Ex(vPrefW+0, vT0, sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
			a.Label(tag + "_q2_ld_done")
		} else {
			// Q2_0 Tail M64xN256 (256 rows x 1 thread/row): 18 bytes/row
			//   even: +0 (B128) + +16 (U16); odd: +16 (B128) + +32 (B32)
			a.SLshrB32(sTmp1, sKArg, rdna4.SImm(6))
			a.SLshrB32(sTmp0, sTmp1, rdna4.SImm(1))
			a.SMulI32Lit(sTmp0, sTmp0, 36)
			a.SAndB32(sTmp1, sTmp1, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0(tag + "_q2t_odd")
			a.SAddCoU32(sJobBaseLo, sWBaseLo, sTmp0)
			a.SAddCoCiU32(sJobBaseHi, sWBaseHi, rdna4.SImm(0))
			a.SClause(1)
			a.GlobalLoadB128Ex(vPrefW+0, vWOff, sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
			a.GlobalLoadU16(vPrefW+4, vWOff, sJobBaseLo, 16)
			a.SBranch(tag + "_q2t_ld_done")
			a.Label(tag + "_q2t_odd")
			a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(16))
			a.SAddCoU32(sJobBaseLo, sWBaseLo, sTmp0)
			a.SAddCoCiU32(sJobBaseHi, sWBaseHi, rdna4.SImm(0))
			a.SClause(1)
			a.GlobalLoadB128Ex(vPrefW+0, vWOff, sJobBaseLo, 0, rdna4.THDefault, rdna4.ScopeCU)
			a.GlobalLoadB32Ex(vPrefW+4, vWOff, sJobBaseLo, 16, rdna4.THDefault, rdna4.ScopeCU)
			a.Label(tag + "_q2t_ld_done")
		}
	}

	emitCommit := func(sKArg uint32, tag string) {
		// 1. Store XSc (masked to 0 for OOB rows!) & smemA (128-bit DSStoreB128!)
		a.VCndMaskB32E64(vPrefXSc, rdna4.SImm(0), rdna4.VReg(vPrefXSc), sSaveExec2)
		if isDual32 && mTile == 128 {
			a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
			a.DSStoreB32(vT0, vPrefXSc, ldsXSc)
		} else {
			nScActive := mTile
			if isDual32 {
				nScActive = mTile * 2
			}
			a.SMovB32Lit(sTmp0, nScActive)
			a.VCmpGtU32(sTmp0, vLid)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(tag + "_skip_xsc")
			a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
			a.DSStoreB32(vT0, vPrefXSc, ldsXSc)
			a.Label(tag + "_skip_xsc")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}

		if mTile == 128 {
			a.SClause(1)
			a.DSStoreB128(vSmWrX0, vPrefX0, ldsA)
			a.DSStoreB128(vSmWrX0, vPrefX1, ldsA+uint16(64*smStrideB))
		} else {
			a.DSStoreB128(vSmWrX0, vPrefX0, ldsA)
		}

		// 2. Decode W & store smemD + smemB (128-bit DSStoreB128!)
		if isIQ4 {
			// Unpack wD & wQ[0..3] from vPrefW[0..4] for wHalf=0 vs wHalf=1:
			//   wHalf=0: wD = u0 & 0xFFFF, wQ[k] = alignbit(u[k+1], u[k], 16)
			//   wHalf=1: wD = u0 >> 16,    wQ[k] = u[k+1]
			a.VLshrrevB32(vT0, rdna4.SImm(16), vPrefW+0)
			a.VCndMaskB32E64(vT0, rdna4.VReg(vPrefW+0), rdna4.VReg(vT0), sHalf1Mask)
			a.VCvtF32F16E64(vT0, rdna4.VReg(vT0), false)
			a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vT0), sWRowMask)
			// dIdx = wHalf * 128 + wRowLoc -> byte off = ((lid & 1)*128 + (lid >> 1)) * 4
			a.VLshrrevB32(vT1, rdna4.SImm(1), vLid)
			a.VAndB32(vT2, rdna4.SImm(1), vLid)
			a.VLshlAddU32(vT1, rdna4.VReg(vT2), rdna4.SImm(7), rdna4.VReg(vT1))
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
			a.DSStoreB32(vT1, vT0, ldsD)

			// Decode ALL 4 words in ONE single SClause(15) 16x DSLoadU16 burst (vC0[0..7] & vC1[0..7] are dead!)
			// Unpack all 4 qwords into vC2[0..3], extract+shift all 16 byte offsets in-place in vC0/vC1,
			// then issue SClause(15) 16x DSLoadU16 in-place (zero register pressure, 1 wait!).
			for wi := uint32(0); wi < 4; wi++ {
				a.VAlignBitB32(vC2+wi, rdna4.VReg(vPrefW+wi+1), rdna4.VReg(vPrefW+wi), rdna4.SImm(16))
				a.VCndMaskB32E64(vC2+wi, rdna4.VReg(vC2+wi), rdna4.VReg(vPrefW+wi+1), sHalf1Mask)
			}
			for wi := uint32(0); wi < 4; wi++ {
				cb := vC0 + wi*4
				for j := uint32(0); j < 4; j++ {
					a.VBfeU32(cb+j, rdna4.VReg(vC2+wi), rdna4.SImm(j*8), rdna4.SImm(8))
				}
			}
			for i := uint32(0); i < 16; i++ {
				a.VLshlrevB32(vC0+i, rdna4.SImm(1), vC0+i)
			}
			a.SClause(15)
			for i := uint32(0); i < 16; i++ {
				a.DSLoadU16(vC0+i, vC0+i, ldsLut)
			}
			a.SWaitDSCnt(0)
			// 4-way horizontally interleaved VPermB32 byte pack using dead vC2[0..7] (ZERO RAW stalls!)
			for wi := uint32(0); wi < 4; wi++ {
				cb := vC0 + wi*4
				a.VPermB32(vC2+wi*2+0, rdna4.VReg(cb+1), rdna4.VReg(cb+0), sPerm0145)
				a.VPermB32(vC2+wi*2+1, rdna4.VReg(cb+3), rdna4.VReg(cb+2), sPerm0145)
			}
			for wi := uint32(0); wi < 4; wi++ {
				a.VPermB32(vA+wi, rdna4.VReg(vC2+wi*2+1), rdna4.VReg(vC2+wi*2+0), sPermEven)
				a.VPermB32(vANxt+wi, rdna4.VReg(vC2+wi*2+1), rdna4.VReg(vC2+wi*2+0), sPermOdd)
			}
			a.SClause(1)
			a.DSStoreB128(vSmWrW, vA, ldsB)
			a.DSStoreB128(vSmWrW, vANxt, ldsB+16)
		} else if isQ5 {
			// Q5_0 (44 B per 64-elem pair):
			//   wHalf=0: d = u0&0xFFFF, qh = align(u1,u0,16), qs[wi] = align(u[wi+2], u[wi+1], 16)
			//   wHalf=1: d = u0>>16,    qh = u1,              qs[wi] = u[wi+2]
			a.VLshrrevB32(vT0, rdna4.SImm(16), vPrefW+0)
			a.VCndMaskB32E64(vT0, rdna4.VReg(vPrefW+0), rdna4.VReg(vT0), sHalf1Mask)
			a.VCvtF32F16E64(vT0, rdna4.VReg(vT0), false)
			a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vT0), sWRowMask)
			a.VLshrrevB32(vT1, rdna4.SImm(1), vLid)
			a.VAndB32(vT2, rdna4.SImm(1), vLid)
			a.VLshlAddU32(vT1, rdna4.VReg(vT2), rdna4.SImm(7), rdna4.VReg(vT1))
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
			a.DSStoreB32(vT1, vT0, ldsD)

			// vC0+0 = qh (32-bit high-bit mask)
			a.VAlignBitB32(vC0+0, rdna4.VReg(vPrefW+1), rdna4.VReg(vPrefW+0), rdna4.SImm(16))
			a.VCndMaskB32E64(vC0+0, rdna4.VReg(vC0+0), rdna4.VReg(vPrefW+1), sHalf1Mask)

			// Decode 4 words -> 16 low-nibble s8 weights in vA[0..3], 16 high-nibble s8 weights in vANxt[0..3]!
			wReg := [6]uint32{vPrefW + 0, vPrefW + 1, vPrefW + 2, vPrefW + 3, vPrefW + 4, vPrefW5}
			for wi := uint32(0); wi < 4; wi++ {
				a.VAlignBitB32(vT0, rdna4.VReg(wReg[wi+2]), rdna4.VReg(wReg[wi+1]), rdna4.SImm(16))
				a.VCndMaskB32E64(vT0, rdna4.VReg(vT0), rdna4.VReg(wReg[wi+2]), sHalf1Mask) // qs[wi]

				// Pack 4 low-nibble weights (indices wi*4 + 0..3) into vA+wi
				for j := uint32(0); j < 4; j++ {
					a.VBfeU32(vT1, rdna4.VReg(vT0), rdna4.SImm(j*8), rdna4.SImm(4))
					a.VBfeU32(vT2, rdna4.VReg(vC0+0), rdna4.SImm(wi*4+j), rdna4.SImm(1))
					a.VLshlAddU32(vT1, rdna4.VReg(vT2), rdna4.SImm(4), rdna4.VReg(vT1))
					a.VAddNcU32(vT1, rdna4.SNeg(-16), vT1)
					a.VAndB32Lit(vT1, 0xFF, vT1)
					if j == 0 {
						a.VMovB32(vA+wi, rdna4.VReg(vT1))
					} else {
						a.VLshlAddU32(vA+wi, rdna4.VReg(vT1), rdna4.SImm(j*8), rdna4.VReg(vA+wi))
					}
				}
				// Pack 4 high-nibble weights (indices 16 + wi*4 + 0..3) into vANxt+wi
				for j := uint32(0); j < 4; j++ {
					a.VBfeU32(vT1, rdna4.VReg(vT0), rdna4.SImm(j*8+4), rdna4.SImm(4))
					a.VBfeU32(vT2, rdna4.VReg(vC0+0), rdna4.SImm(16+wi*4+j), rdna4.SImm(1))
					a.VLshlAddU32(vT1, rdna4.VReg(vT2), rdna4.SImm(4), rdna4.VReg(vT1))
					a.VAddNcU32(vT1, rdna4.SNeg(-16), vT1)
					a.VAndB32Lit(vT1, 0xFF, vT1)
					if j == 0 {
						a.VMovB32(vANxt+wi, rdna4.VReg(vT1))
					} else {
						a.VLshlAddU32(vANxt+wi, rdna4.VReg(vT1), rdna4.SImm(j*8), rdna4.VReg(vANxt+wi))
					}
				}
			}
			a.SClause(1)
			a.DSStoreB128(vSmWrW, vA, ldsB)
			a.DSStoreB128(vSmWrW, vANxt, ldsB+16)
		} else if nTile == 128 {
			// Q2_0 Normal (128 rows x 2 halves):
			//   even: d = u0&0xFFFF (wHalf=0), q0 = align(u1,u0,16), q1 = align(u2,u1,16)
			//   odd : d = u0>>16 (wHalf=0), wHalf=0: q0=u1,q1=u2; wHalf=1: q0=u2,q1=u3
			a.SLshrB32(sTmp1, sKArg, rdna4.SImm(6))
			a.SAndB32(sTmp1, sTmp1, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0(tag + "_q2c_odd")
			a.VMovB32(vT0, rdna4.VReg(vPrefW+0)) // d in low 16
			a.VAlignBitB32(vT2, rdna4.VReg(vPrefW+1), rdna4.VReg(vPrefW+0), rdna4.SImm(16))
			a.VAlignBitB32(vT3, rdna4.VReg(vPrefW+2), rdna4.VReg(vPrefW+1), rdna4.SImm(16))
			a.SBranch(tag + "_q2c_dec")
			a.Label(tag + "_q2c_odd")
			a.VLshrrevB32(vT0, rdna4.SImm(16), vPrefW+0) // d in low 16
			a.VCndMaskB32E64(vT2, rdna4.VReg(vPrefW+1), rdna4.VReg(vPrefW+2), sHalf1Mask)
			a.VCndMaskB32E64(vT3, rdna4.VReg(vPrefW+2), rdna4.VReg(vPrefW+3), sHalf1Mask)
			a.Label(tag + "_q2c_dec")

			// Store d (wHalf == 0 only!)
			a.SNotB32(sTmp0, sHalf1Mask)
			a.SAndSaveExecB32(sSaveExec, sTmp0)
			a.VCvtF32F16E64(vT0, rdna4.VReg(vT0), false)
			a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vT0), sWRowMask)
			a.VLshrrevB32(vT1, rdna4.SImm(1), vLid)
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
			a.DSStoreB32(vT1, vT0, ldsD)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			// 8 bytes (vT2, vT3) -> ONE SClause(7) 8x DSLoadB32 from smemLut into vA[0..3], vANxt[0..3] -> 2x DSStoreB128!
			for bi := uint32(0); bi < 4; bi++ {
				a.VBfeU32(vA+bi, rdna4.VReg(vT2), rdna4.SImm(bi*8), rdna4.SImm(8))
				a.VBfeU32(vANxt+bi, rdna4.VReg(vT3), rdna4.SImm(bi*8), rdna4.SImm(8))
			}
			for bi := uint32(0); bi < 4; bi++ {
				a.VLshlrevB32(vA+bi, rdna4.SImm(2), vA+bi)
				a.VLshlrevB32(vANxt+bi, rdna4.SImm(2), vANxt+bi)
			}
			a.SClause(7)
			for bi := uint32(0); bi < 4; bi++ {
				a.DSLoadB32(vA+bi, vA+bi, ldsLut)
			}
			for bi := uint32(0); bi < 4; bi++ {
				a.DSLoadB32(vANxt+bi, vANxt+bi, ldsLut)
			}
			a.SWaitDSCnt(0)
			a.SClause(1)
			a.DSStoreB128(vSmWrW, vA, ldsB)
			a.DSStoreB128(vSmWrW, vANxt, ldsB+16)
		} else {
			// Q2_0 Tail M64xN256 (256 rows x 1 thread/row): 16 bytes qs -> 4x DSStoreB128!
			//   even: d = u0&0xFFFF, q[0..3] = align(u[k+1], u[k], 16)
			//   odd : d = u0>>16,    q[0..3] = u[1..4]
			a.SLshrB32(sTmp1, sKArg, rdna4.SImm(6))
			a.SAndB32(sTmp1, sTmp1, rdna4.SImm(1))
			a.SCmpEqU32(sTmp1, rdna4.SImm(0))
			a.SCBranchSCC0(tag + "_q2tc_odd")
			a.VMovB32(vT0, rdna4.VReg(vPrefW+0))
			for k := uint32(0); k < 4; k++ {
				a.VAlignBitB32(vPrefW+k, rdna4.VReg(vPrefW+k+1), rdna4.VReg(vPrefW+k), rdna4.SImm(16))
			}
			a.SBranch(tag + "_q2tc_dec")
			a.Label(tag + "_q2tc_odd")
			a.VLshrrevB32(vT0, rdna4.SImm(16), vPrefW+0)
			for k := uint32(0); k < 4; k++ {
				a.VMovB32(vPrefW+k, rdna4.VReg(vPrefW+k+1))
			}
			a.Label(tag + "_q2tc_dec")

			a.VCvtF32F16E64(vT0, rdna4.VReg(vT0), false)
			a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vT0), sWRowMask)
			a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
			a.DSStoreB32(vT1, vT0, ldsD)

			for wPair := uint32(0); wPair < 2; wPair++ {
				for bi := uint32(0); bi < 4; bi++ {
					a.VBfeU32(vA+bi, rdna4.VReg(vPrefW+wPair*2+0), rdna4.SImm(bi*8), rdna4.SImm(8))
					a.VBfeU32(vANxt+bi, rdna4.VReg(vPrefW+wPair*2+1), rdna4.SImm(bi*8), rdna4.SImm(8))
				}
				for bi := uint32(0); bi < 4; bi++ {
					a.VLshlrevB32(vA+bi, rdna4.SImm(2), vA+bi)
					a.VLshlrevB32(vANxt+bi, rdna4.SImm(2), vANxt+bi)
				}
				a.SClause(7)
				for bi := uint32(0); bi < 4; bi++ {
					a.DSLoadB32(vA+bi, vA+bi, ldsLut)
				}
				for bi := uint32(0); bi < 4; bi++ {
					a.DSLoadB32(vANxt+bi, vANxt+bi, ldsLut)
				}
				a.SWaitDSCnt(0)
				a.SClause(1)
				a.DSStoreB128(vSmWrW, vA, ldsB+uint16(wPair*32))
				a.DSStoreB128(vSmWrW, vANxt, ldsB+uint16(wPair*32+16))
			}
		}
	}

	// Unified 4-accumulator (2-hm interleaved) WMMA + pipelined scale-accum + split-barrier!
	// Distance=4 WMMAs per accumulator -> ZERO WMMA RAW stalls (matches GemmS8/GateUp)!
	emitScaleAccumPair := func(hmBase uint32, xScOff uint16, doSplitBarrier, isLastPair bool, prefNextAOff uint16, hasPrefNextA bool) {
		for pi := uint32(0); pi < 2; pi++ {
			hm := hmBase + pi
			c0, c1 := vC0, vC1
			if pi == 1 {
				c0, c1 = vC2, vC3
			}
			xHmOff := xScOff + uint16(hm*64)
			a.SClause(1)
			a.DSLoadB128(vANxt, vXScRdOff, xHmOff)
			a.DSLoadB128(vT0, vXScRdOff, xHmOff+16)
			for e := uint32(0); e < 8; e++ {
				a.VCvtF32I32(c0+e, rdna4.VReg(c0+e))
				a.VCvtF32I32(c1+e, rdna4.VReg(c1+e))
			}
			a.SWaitDSCnt(0)
			if pi == 1 && hasPrefNextA {
				// Prefetch pair+1's ks=0 A[hm0,hm1] while pi==1 multiplies/FMAs!
				a.SClause(1)
				a.DSLoadB64(vA+0, vSmRdA, prefNextAOff)
				a.DSLoadB64(vA+2, vSmRdA, prefNextAOff+16*uint16(smStrideB))
			}
			if doSplitBarrier && isLastPair && pi == 1 {
				a.SBarrierSignal()
			}
			acc0 := hm * 16
			acc1 := hm*16 + 8
			if mTile == 64 {
				// 4-way batched exact c * (xSc * wSc) using dead vPrefX1[0..3] (keeps exact IEEE-754 order + removes RAW stalls!)
				for e := uint32(0); e < 4; e += 2 {
					a.VDualMulF32(vPrefX1+e, rdna4.VReg(vANxt+e), vWSc0, vPrefX1+e+1, rdna4.VReg(vANxt+e+1), vWSc0)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualFmacF32(acc0+e, rdna4.VReg(c0+e), vPrefX1+e, acc0+e+1, rdna4.VReg(c0+e+1), vPrefX1+e+1)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualMulF32(vPrefX1+e, rdna4.VReg(vANxt+e), vWSc1, vPrefX1+e+1, rdna4.VReg(vANxt+e+1), vWSc1)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualFmacF32(acc1+e, rdna4.VReg(c1+e), vPrefX1+e, acc1+e+1, rdna4.VReg(c1+e+1), vPrefX1+e+1)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualMulF32(vPrefX1+e, rdna4.VReg(vT0+e), vWSc0, vPrefX1+e+1, rdna4.VReg(vT0+e+1), vWSc0)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualFmacF32(acc0+4+e, rdna4.VReg(c0+4+e), vPrefX1+e, acc0+4+e+1, rdna4.VReg(c0+4+e+1), vPrefX1+e+1)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualMulF32(vPrefX1+e, rdna4.VReg(vT0+e), vWSc1, vPrefX1+e+1, rdna4.VReg(vT0+e+1), vWSc1)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualFmacF32(acc1+4+e, rdna4.VReg(c1+4+e), vPrefX1+e, acc1+4+e+1, rdna4.VReg(c1+4+e+1), vPrefX1+e+1)
				}
			} else {
				for e := uint32(0); e < 4; e += 2 {
					a.VDualMulF32(c0+e, rdna4.VReg(c0+e), vANxt+e, c0+e+1, rdna4.VReg(c0+e+1), vANxt+e+1)
					a.VDualMulF32(c1+e, rdna4.VReg(c1+e), vANxt+e, c1+e+1, rdna4.VReg(c1+e+1), vANxt+e+1)
				}
				for e := uint32(0); e < 4; e += 2 {
					a.VDualMulF32(c0+4+e, rdna4.VReg(c0+4+e), vT0+e, c0+4+e+1, rdna4.VReg(c0+4+e+1), vT0+e+1)
					a.VDualMulF32(c1+4+e, rdna4.VReg(c1+4+e), vT0+e, c1+4+e+1, rdna4.VReg(c1+4+e+1), vT0+e+1)
				}
				for e := uint32(0); e < 8; e += 2 {
					a.VDualFmacF32(acc0+e, rdna4.VReg(c0+e), vWSc0, acc0+e+1, rdna4.VReg(c0+e+1), vWSc0)
				}
				for e := uint32(0); e < 8; e += 2 {
					a.VDualFmacF32(acc1+e, rdna4.VReg(c1+e), vWSc1, acc1+e+1, rdna4.VReg(c1+e+1), vWSc1)
				}
			}
			if doSplitBarrier && isLastPair && pi == 1 {
				a.SBarrierWait()
			}
		}
	}

	emitDownWMMA := func(doSplitBarrier bool) {
		nPairs := nHM / 2 // 1 (Tail IQ4_NL/Q5_0) or 2 (Normal & Tail Q2_0)
		if isQ2 {
			// Load wSc0, wSc1 ONCE; ping-pong B (vB0/vB1) & A (vA/vANxt) across ks=0..3 -> 144 VGPRs (5 WGs/WGP!)
			a.SClause(1)
			a.DSLoadB32(vWSc0, vWScRdOff, 0)
			a.DSLoadB32(vWSc1, vWScRdOff, 64)

			for pair := uint32(0); pair < nPairs; pair++ {
				hmBase := pair * 2
				hm0Off := uint16(hmBase * 16 * smStrideB)
				hm1Off := uint16((hmBase + 1) * 16 * smStrideB)
				a.SClause(3)
				a.DSLoadB64(vB0+0, vSmRdB, 0)
				a.DSLoadB64(vB0+2, vSmRdB, 16*uint16(smStrideB))
				a.DSLoadB64(vA+0, vSmRdA, hm0Off)
				a.DSLoadB64(vA+2, vSmRdA, hm1Off)
				for e := uint32(0); e < 8; e++ {
					a.VMovB32(vC0+e, rdna4.SImm(0))
					a.VMovB32(vC1+e, rdna4.SImm(0))
					a.VMovB32(vC2+e, rdna4.SImm(0))
					a.VMovB32(vC3+e, rdna4.SImm(0))
				}
				// ks = 0..3 with ping-pong (vB0,vA) <-> (vB1,vANxt) and 4-accumulator distance!
				for ks := uint16(0); ks < 4; ks++ {
					curB, nxtB := vB0, vB1
					curA, nxtA := vA, vANxt
					if ks&1 == 1 {
						curB, nxtB = vB1, vB0
						curA, nxtA = vANxt, vA
					}
					a.SWaitDSCnt(0)
					if ks < 3 {
						nOff := (ks + 1) * 16
						a.SClause(3)
						a.DSLoadB64(nxtB+0, vSmRdB, nOff)
						a.DSLoadB64(nxtB+2, vSmRdB, 16*uint16(smStrideB)+nOff)
						a.DSLoadB64(nxtA+0, vSmRdA, hm0Off+nOff)
						a.DSLoadB64(nxtA+2, vSmRdA, hm1Off+nOff)
					}
					a.VWmmaS8(vC0, curA+0, curB+0, vC0)
					a.VWmmaS8(vC1, curA+0, curB+2, vC1)
					a.VWmmaS8(vC2, curA+2, curB+0, vC2)
					a.VWmmaS8(vC3, curA+2, curB+2, vC3)
				}
				emitScaleAccumPair(hmBase, 0, doSplitBarrier, pair+1 == nPairs, 0, false)
			}
			return
		}
		for sb := uint16(0); sb < 2; sb++ {
			kBaseOff := sb * 32
			wScOff := uint16(0)
			xScOff := uint16(0)
			if isDual32 && sb == 1 {
				wScOff = uint16(nTile * 4)
				xScOff = uint16(mTile * 4)
			}

			// Load wSc0, wSc1 + B0[0..1], B1[0..1] + pair 0 ks=0 A[hm0,hm1] in ONE burst!
			a.SClause(7)
			a.DSLoadB32(vWSc0, vWScRdOff, wScOff)
			a.DSLoadB32(vWSc1, vWScRdOff, wScOff+64)
			a.DSLoadB64(vB0+0, vSmRdB, kBaseOff)
			a.DSLoadB64(vB0+2, vSmRdB, kBaseOff+16)
			a.DSLoadB64(vB1+0, vSmRdB, 16*uint16(smStrideB)+kBaseOff)
			a.DSLoadB64(vB1+2, vSmRdB, 16*uint16(smStrideB)+kBaseOff+16)
			a.DSLoadB64(vA+0, vSmRdA, kBaseOff)
			a.DSLoadB64(vA+2, vSmRdA, 16*uint16(smStrideB)+kBaseOff)

			for pair := uint32(0); pair < nPairs; pair++ {
				hmBase := pair * 2
				hm0Off := uint16(hmBase*16*smStrideB) + kBaseOff
				hm1Off := uint16((hmBase+1)*16*smStrideB) + kBaseOff
				for e := uint32(0); e < 8; e++ {
					a.VMovB32(vC0+e, rdna4.SImm(0))
					a.VMovB32(vC1+e, rdna4.SImm(0))
					a.VMovB32(vC2+e, rdna4.SImm(0))
					a.VMovB32(vC3+e, rdna4.SImm(0))
				}
				if pair > 0 {
					// pair==1 ks=0 A[hm0,hm1] was already prefetched during pair==0's emitScaleAccumPair!
				}
				a.SWaitDSCnt(0)
				// Issue ks=1 A[hm0,hm1] BEFORE ks=0's 4 WMMAs!
				a.SClause(1)
				a.DSLoadB64(vANxt+0, vSmRdA, hm0Off+16)
				a.DSLoadB64(vANxt+2, vSmRdA, hm1Off+16)

				a.VWmmaS8(vC0, vA+0, vB0+0, vC0)
				a.VWmmaS8(vC1, vA+0, vB1+0, vC1)
				a.VWmmaS8(vC2, vA+2, vB0+0, vC2)
				a.VWmmaS8(vC3, vA+2, vB1+0, vC3)

				a.SWaitDSCnt(0)
				a.VWmmaS8(vC0, vANxt+0, vB0+2, vC0)
				a.VWmmaS8(vC1, vANxt+0, vB1+2, vC1)
				a.VWmmaS8(vC2, vANxt+2, vB0+2, vC2)
				a.VWmmaS8(vC3, vANxt+2, vB1+2, vC3)

				nextAOff := uint16((pair+1)*2*16*smStrideB) + kBaseOff
				emitScaleAccumPair(hmBase, xScOff, doSplitBarrier && sb == 1, pair+1 == nPairs, nextAOff, pair+1 < nPairs)
			}
		}
	}

	// =========================================================================
	// 6. Software-Pipelined Main K-Loop (step = 64)
	// =========================================================================
	a.SMovB32(sKCur, rdna4.SImm(0))
	emitPrefetch(sKCur, "prol")
	a.SWaitLoadCnt(0)
	emitCommit(sKCur, "prol")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(sKNext, rdna4.SImm(64))
	a.SCmpGeU32(sKNext, sK)
	a.SCBranchSCC1("k_tail")

	a.Label("k_loop")
	emitPrefetch(sKNext, "main")
	emitDownWMMA(true)
	a.SWaitLoadCnt(0)
	emitCommit(sKNext, "main")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32(sKNext, sKNext, rdna4.SImm(64))
	a.SCmpLtU32(sKNext, sK)
	a.SCBranchSCC1("k_loop")

	a.Label("k_tail")
	emitDownWMMA(false)
	a.SBarrier()

	// =========================================================================
	// 7. Coalesced 128-bit LDS-Staged FP16 Epilogue (GlobalStoreB128NT!)
	//    Stage 32 rows (or 16 rows for Tail) x nTile FP16s in LDS[0..], flush via 256 threads!
	//    Each row in LDS = nTile/2 u32s + 2 u32 pad:
	//      nTile=128 -> 66 u32 = 264 B/row; 32 rows = 8,448 B <= 15,360 B!
	//      nTile=256 -> 130 u32 = 520 B/row; 16 rows = 8,320 B <= 25,600 B!
	// =========================================================================
	epiStrideB := (nTile/2 + 4) * 4 // 272 B (nTile=128) or 528 B (nTile=256), 16-B aligned for DSLoadB128!
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid) // subID (0..7)
	a.VAndB32(vT1, rdna4.SImm(15), vLid)    // rnLane (0..15)
	a.VLshrrevB32(vT2, rdna4.SImm(4), vLid)
	a.VAndB32(vT2, rdna4.SImm(1), vT2)     // (lane >> 4) & 1
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT2) // rmBase (0 or 8)

	// Pack & store coordinates for even lanes (lane & 1 == 0):
	a.VLshrrevB32(vB0, rdna4.SImm(1), vT1) // colPair8 (0..7)
	if tail && isQ2 {
		// subM = 0, subN = subID (0..7) -> colU32 = subID*16 + hn*8 + colPair8
		a.VMovB32(vB1, rdna4.SImm(0))          // subMR = 0
		a.VLshlrevB32(vT0, rdna4.SImm(4), vT0) // subID * 16 u32
		a.VAddNcU32(vB0, rdna4.VReg(vT0), vB0)
	} else {
		// subM = subID >> 2 (0..1) -> subMR = subM * 16; subN = subID & 3 -> subNColU32 = subN * 16
		a.VLshrrevB32(vB1, rdna4.SImm(2), vT0)
		a.VLshlrevB32(vB1, rdna4.SImm(4), vB1) // subMR (0 or 16)
		a.VAndB32(vT0, rdna4.SImm(3), vT0)
		a.VLshlrevB32(vT0, rdna4.SImm(4), vT0) // subN * 16 u32
		a.VAddNcU32(vB0, rdna4.VReg(vT0), vB0)
	}
	a.VAddNcU32(vB1, rdna4.VReg(vB1), vT3) // r32Base = subMR + rmBase
	a.VLshlrevB32(vB0, rdna4.SImm(2), vB0) // colByteOff (for hn=0; hn=1 adds +32 B)
	a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vB1), epiStrideB, rdna4.VReg(vB0))

	// Global flush coordinates (256 threads flush 16 or 32 rows x (nTile/8) Vec4U32s):
	//   nTile=128: 16 Vec4s/row -> stR0 = lid >> 4 (0..15), stC16 = lid & 15 (0..15), 2 passes (sM = 0, 1) -> 32 rows!
	//   nTile=256: 32 Vec4s/row -> stR0 = lid >> 5 (0..7),  stC32 = lid & 31 (0..31), 2 passes (sM = 0, 1) -> 16 rows!
	if nTile == 128 {
		a.VLshrrevB32(vXOff0, rdna4.SImm(4), vLid) // stR0 (0..15)
		a.VAndB32(vXOff1, rdna4.SImm(15), vLid)    // stC16 (0..15)
	} else {
		a.VLshrrevB32(vXOff0, rdna4.SImm(5), vLid) // stR0 (0..7)
		a.VAndB32(vXOff1, rdna4.SImm(31), vLid)    // stC32 (0..31)
	}
	a.VLshlrevB32(vT0, rdna4.SImm(4), vXOff1) // stC * 16 bytes
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vXOff0), epiStrideB, rdna4.VReg(vT0))
	a.VAddNcU32(vXScOff, sTileNV8, vXOff1) // colGlobV8
	a.VCmpGtU32(sNDiv8, vXScOff)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo) // colOk mask
	a.SNotB32(sTmp0, sHalf1Mask)          // 0x55555555 (even lanes!)

	for hm := uint32(0); hm < nHM; hm++ {
		// Stage hm (2x16=32 rows for nWaveM=2, or 16 rows for nWaveM=1) into LDS[0..]
		for hn := uint32(0); hn < 2; hn++ {
			accBase := hm*16 + hn*8
			// Horizontally interleaved DPP + F16 convert + pack across e=0..7 using dead vC0..vC3!
			for e := uint32(0); e < 8; e++ {
				a.VMovB32DPP(vC1+e, accBase+e, rdna4.DPPQuadPerm(1, 0, 3, 2))
			}
			for e := uint32(0); e < 8; e++ {
				a.VCvtF16F32E64(vC2+e, rdna4.VReg(accBase+e))
				a.VCvtF16F32E64(vC3+e, rdna4.VReg(vC1+e))
			}
			for e := uint32(0); e < 8; e++ {
				a.VPackB32F16(vC0+e, rdna4.VReg(vC2+e), rdna4.VReg(vC3+e))
			}
			a.SAndSaveExecB32(sSaveExec, sTmp0) // even lanes only
			a.SClause(7)
			for e := uint32(0); e < 8; e++ {
				a.DSStoreB32(vSmWrW, vC0+e, uint16(e*epiStrideB+hn*32))
			}
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.SWaitDSCnt(0)
		a.SBarrier()

		// Flush 2 passes via 128-bit GlobalStoreB128NT!
		for sM := uint32(0); sM < 2; sM++ {
			if nTile == 128 {
				// sM = 0 -> subM=0 (rows hm*16 + 0..15), sM = 1 -> subM=1 (rows mStep + hm*16 + 0..15)
				mSubStep := uint32(64)
				if mTile == 64 {
					mSubStep = 32
				}
				a.VAddNcU32Lit(vT0, sM*mSubStep+hm*16, vXOff0)
				a.VAddNcU32(vT0, sMLocalBase, vT0) // mLoc
				a.VCmpGtU32(sTokCnt, vT0)
				a.SAndB32(sTmp1, rdna4.RegVccLo, sSaveExec2)
				a.SAndSaveExecB32(sSaveExec, sTmp1)
				a.SCBranchExecZ(fmt.Sprintf("epi_skip_%d_%d", hm, sM))
				a.DSLoadB128(vA, vSmRdA, uint16(sM*16*epiStrideB))
				a.VAddNcU32(vT1, sOutOff, vT0) // outRow
				a.VMulLoU32(vT1, rdna4.VReg(vT1), sNDiv8)
				a.VAddNcU32(vT1, rdna4.VReg(vT1), vXScOff)
				a.VLshlrevB32(vT1, rdna4.SImm(4), vT1) // byte offset
				a.SWaitDSCnt(0)
				a.GlobalStoreB128Ex(vT1, vA, sOutLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
				a.Label(fmt.Sprintf("epi_skip_%d_%d", hm, sM))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			} else {
				// nTile=256 (M64xN256): sM = 0 -> rows hm*16 + 0..7, sM = 1 -> rows hm*16 + 8..15
				a.VAddNcU32Lit(vT0, hm*16+sM*8, vXOff0)
				a.VAddNcU32(vT0, sMLocalBase, vT0)
				a.VCmpGtU32(sTokCnt, vT0)
				a.SAndB32(sTmp1, rdna4.RegVccLo, sSaveExec2)
				a.SAndSaveExecB32(sSaveExec, sTmp1)
				a.SCBranchExecZ(fmt.Sprintf("epi_skip_%d_%d", hm, sM))
				a.DSLoadB128(vA, vSmRdA, uint16(sM*8*epiStrideB))
				a.VAddNcU32(vT1, sOutOff, vT0)
				a.VMulLoU32(vT1, rdna4.VReg(vT1), sNDiv8)
				a.VAddNcU32(vT1, rdna4.VReg(vT1), vXScOff)
				a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
				a.SWaitDSCnt(0)
				a.GlobalStoreB128Ex(vT1, vA, sOutLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
				a.Label(fmt.Sprintf("epi_skip_%d_%d", hm, sM))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}
		if hm+1 < nHM {
			a.SBarrier()
		}
	}

	rdna4.EmitDeallocVGPRsEpilogue(a, true)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGroupedFusedMoEDownRawSpec(%s, tail=%v): %v", dType, tail, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   vgprCount,
		SGPRCount:   56,
		LDSBytes:    ldsBytes,
		KernargSize: 88,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: true, // CU mode: Q2_0 123.2 -> 140.8 TOPS (-12.6%!), IQ4_NL/Tail parity or faster with zero cross-CU barrier latency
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
