package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ6KCoopWMMARawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 4-way Split-K FP16->F32 WMMA MMVQ kernel for Q6_K Row-Local 128-bit SoA weights across
// BatchT in 1..16. Requires cols % 256 == 0. Grid = (ceil(Rows/rowsPerWG), 1, 1), localX = 128.
// rowsPerWG must be a positive multiple of 16 (e.g. 16 for QSA projections, 64 for LMHead).
//
// VGPR = 64 (16 waves/SIMD max occupancy), SGPR = 48, LDS = 8,448 B (smemRaw eliminated),
// ONLY 4 vector loads per 256-col block (B128Ex QL + B64Ex QH + L0 B128 Sc + L0 U16 D),
// ZERO SLoad (K$-free), ZERO vCur* register duplication, and full cross-block prefetch!
func BuildMatVecQ6KCoopWMMARawSpec(name string, rowsPerWG uint32) rdna4.KernelSpec {
	if rowsPerWG == 0 || rowsPerWG%16 != 0 {
		panic(fmt.Sprintf("BuildMatVecQ6KCoopWMMARawSpec: rowsPerWG=%d must be multiple of 16", rowsPerWG))
	}
	numTiles := rowsPerWG / 16

	const (
		sWLo, sWHi         = 4, 5
		sXLo, sXHi         = 6, 7
		sYLo, sYHi         = 8, 9
		sTmp0              = 10
		sTmp1              = 11
		sRows              = 12 // 4-SGPR aligned for SLoadB128!
		sCols              = 13
		sScale             = 14
		sAccum             = 15
		sBatchT            = 16
		sWgRowBase         = 17
		sTileRowBase       = 18
		sRowMaxInTile      = 19
		sNb              = 20
		sRowBytes        = 21
		sCurXLo, sCurXHi = 22, 23
		sB               = 24
		sHasNext         = 25
		sSaveExec        = 26
		sTOkMask         = 27
		sSubID           = 28
		sRowsBytes       = 29
		sNeg32           = 30
		sTileIdx           = 31
		sQLLo, sQLHi       = 32, 33
		sQHLo, sQHHi       = 34, 35
		sScLo, sScHi       = 36, 37
		sDLo, sDHi         = 38, 39
		sQHPlane           = 40
		sScPlane           = 41
		sDPlane            = 42
	)

	// LDS map (8,448 B total, smemRaw completely eliminated!):
	//   [0 .. 4223]    : smemX (16 tokens x 128 FP16, stride 264 B)
	//   [4224 .. 8447] : smemW (16 rows   x 128 FP16, stride 264 B)
	const (
		rowStride uint32 = 264
		ldsXBase  uint16 = 0
		ldsWBase  uint16 = 4224
	)

	// VGPR map (59 -> 64 VGPRs EXACT -> 16 waves/SIMD max occupancy!):
	// ZERO vCur* duplication: b+1 prefetch loads directly into vQL/vQH/vScRaw/vD
	// immediately after h==1 decode writes smemW!
	const (
		vPingA     = 8  // 8..11  (4-aligned)
		vPingB     = 12 // 12..15 (4-aligned)
		vPongA     = 16 // 16..19 (4-aligned)
		vPongB     = 20 // 20..23 (4-aligned)
		vQL        = 24 // 24..27 (4-aligned for GlobalLoadB128Ex!)
		vScRaw     = 28 // 28..31 (4-aligned for GlobalLoadB128!)
		vQH        = 32 // 32..33 (2-aligned for GlobalLoadB64Ex!)
		vD         = 34
		vRowLocal  = 35
		vSc        = 36 // 36..39
		vT0        = 40 // 40..47 (4-aligned for DSStoreB128!)
		vT1        = 41
		vT2        = 42
		vT3        = 43
		vT4        = 44
		vT5        = 45
		vT6        = 46
		vT7        = 47
		vLid       = 48
		vQLOff     = 49
		vQHOff     = 50
		vScOff     = 51
		vIsShift   = 52
		vIsShift16 = 53
		vMask      = 54
		vSmWrW     = 55
		vSmWrX     = 56
		vXOff      = 57
		vRdOff     = 58
	)

	a := rdna4.NewAsm()

	// 1. Save lid, load kernargs
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SLoadB128(sWLo, 0, 0x00)
	a.SLoadB64(sYLo, 0, 0x10)
	a.SLoadB128(sRows, 0, 0x28)
	a.SLoadB32(sBatchT, 0, 0x38)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sRows, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sCols, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SMulI32Lit(sWgRowBase, 2, rowsPerWG)
	a.SCmpGeU32(sWgRowBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(8))
	a.SCmpEqU32(sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(sRowBytes, sNb, 210)
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))
	a.SMovB32Lit(sNeg32, 0xC2000000)

	a.VLshrrevB32(vT1, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT1, rdna4.SImm(0))
	a.VAndB32(vT0, rdna4.SImm(31), vLid) // lane (0..31)

	// 2. Active 32/32 lane mapping (4 rows/wave: rInWave = lane>>3, g4 = lane&7, is = g4>>2)
	a.VLshrrevB32(vT2, rdna4.SImm(3), vT0) // rInWave (0..3)
	a.VAndB32(vT3, rdna4.SImm(7), vT0)     // g4 (0..7)
	a.VLshrrevB32(vT4, rdna4.SImm(2), vT3) // is (0..1)
	a.VLshlrevB32(vIsShift, rdna4.SImm(3), vT4)
	a.VAddNcU32(vIsShift16, rdna4.SImm(16), vIsShift)
	a.VLshlrevB32(vRowLocal, rdna4.SImm(2), vT1)
	a.VAddNcU32(vRowLocal, rdna4.VReg(vRowLocal), vT2) // subID*4 + rInWave (0..15)

	// vSmWrW = ldsWBase + rowLocal * 264 + g4 * 8
	a.VLshlrevB32(vT5, rdna4.SImm(3), vT3)
	a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vRowLocal), rowStride, rdna4.VReg(vT5))
	a.VAddNcU32Lit(vSmWrW, uint32(ldsWBase), vSmWrW)

	// 3. X loader offsets (128 threads = 16 tokens x 8 groups of 16 floats)
	a.VLshrrevB32(vT1, rdna4.SImm(3), vLid)
	a.VAndB32(vT2, rdna4.SImm(7), vLid)
	a.VCmpGtU32(sBatchT, vT1)
	a.SMovB32(sTOkMask, rdna4.RegVccLo)

	a.VMulLoU32(vXOff, rdna4.VReg(vT1), sCols)
	a.VLshlrevB32(vT6, rdna4.SImm(4), vT2)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT6)
	a.VLshlrevB32(vXOff, rdna4.SImm(2), vXOff)

	a.VLshlrevB32(vT6, rdna4.SImm(5), vT2)
	a.VMadU32U24Lit(vSmWrX, rdna4.VReg(vT1), rowStride, rdna4.VReg(vT6))

	// Zero smemX padding rows (tLd >= BatchT)
	a.SNotB32(sTmp0, sTOkMask)
	a.SAndSaveExecB32(sSaveExec, sTmp0)
	a.SCBranchExecZ("skip_x_zero")
	a.VMovB32(vPingA+0, rdna4.SImm(0))
	a.VMovB32(vPingA+1, rdna4.SImm(0))
	a.VMovB32(vPingA+2, rdna4.SImm(0))
	a.VMovB32(vPingA+3, rdna4.SImm(0))
	a.SClause(1)
	a.DSStoreB128(vSmWrX, vPingA, 0)
	a.DSStoreB128(vSmWrX, vPingA, 16)
	a.Label("skip_x_zero")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// 4. Shared WMMA LDS read offset vRdOff
	a.VAndB32(vT3, rdna4.SImm(15), vT0)
	a.VLshrrevB32(vT2, rdna4.SImm(4), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(6))
	a.VAddNcU32(vT2, sTmp0, vT2)
	a.VMadU32U24Lit(vRdOff, rdna4.VReg(vT3), rowStride, rdna4.VReg(vT2))

	// 4 default/NT Row-SoA vector loads: QL/QH use THLoadNT (zero L0/L1 thrashing), Sc/D stay hot in L0!
	emitLoadBlock256 := func() {
		a.SClause(4)
		a.GlobalLoadB128(vQL, vQLOff, sQLLo, 0)
		a.GlobalLoadB64(vQH, vQHOff, sQHLo, 0)
		a.GlobalLoadB32(vScRaw+0, vScOff, sScLo, 0)
		a.GlobalLoadB32(vScRaw+1, vScOff, sScLo, 8)
		a.GlobalLoadU16(vD, vIsShift, sDLo, 0)
	}
	emitConvertD := func() {
		a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
		a.VAndB32(vD, rdna4.VReg(vMask), vD) // zero padded rows beyond Rows!
	}

	// =========================================================================
	// 5. Outer Tile Loop (numTiles = 1 for 16R, 4 for 64R LMHead!)
	// =========================================================================
	a.SMovB32(sTileIdx, rdna4.SImm(0))
	a.SMovB32(sTileRowBase, sWgRowBase)

	a.Label("tile_loop")
	a.SCmpGeU32(sTileRowBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SSubCoU32(sRowMaxInTile, sRows, sTileRowBase)
	a.SMinU32(sRowMaxInTile, sRowMaxInTile, rdna4.SImm(16))
	a.SSubCoU32(sRowMaxInTile, sRowMaxInTile, rdna4.SImm(1))

	a.VCmpGeU32(sRowMaxInTile, vRowLocal)
	a.VCndMaskB32E64(vMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)

	// Per-lane clamped byte offsets relative to sTileRowBase (Row-SoA planes!)
	a.SLshlB32(sQHPlane, sNb, rdna4.SImm(7))
	a.SMulI32Lit(sScPlane, sNb, 192)
	a.SMulI32Lit(sDPlane, sNb, 208)

	a.VMinU32(vT1, sRowMaxInTile, vRowLocal)
	a.VMulLoU32(vIsShift, rdna4.VReg(vT1), sRowBytes) // rClamped * rowBytes (persistent for D!)
	a.VAndB32(vT3, rdna4.SImm(7), vLid)               // g4 (0..7)
	a.VLshlrevB32(vT4, rdna4.SImm(4), vT3)
	a.VAddNcU32(vQLOff, rdna4.VReg(vIsShift), vT4) // rClamped*rowBytes + g4*16
	a.VLshlrevB32(vT4, rdna4.SImm(3), vT3)
	a.VAddNcU32(vQHOff, rdna4.VReg(vIsShift), vT4) // rClamped*rowBytes + g4*8
	a.VLshrrevB32(vT4, rdna4.SImm(2), vT3)         // is (0..1)
	a.VLshlrevB32(vT4, rdna4.SImm(2), vT4)         // is * 4
	a.VAddNcU32(vScOff, rdna4.VReg(vIsShift), vT4) // rClamped*rowBytes + is*4

	// Tile Row-SoA plane base pointers
	emitQ6KRowPtr(a, sWLo, sWHi, sTileRowBase, sRowBytes, sQLLo, sQLHi, sTmp0, sTmp1)
	a.SAddCoU32(sQHLo, sQLLo, sQHPlane)
	a.SAddCoCiU32(sQHHi, sQLHi, rdna4.SImm(0))
	a.SAddCoU32(sScLo, sQLLo, sScPlane)
	a.SAddCoCiU32(sScHi, sQLHi, rdna4.SImm(0))
	a.SAddCoU32(sDLo, sQLLo, sDPlane)
	a.SAddCoCiU32(sDHi, sQLHi, rdna4.SImm(0))

	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sB, rdna4.SImm(0))
	for r := uint32(0); r < 8; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	// Prologue: load block b=0
	emitLoadBlock256()
	a.SWaitLoadCnt(0)
	emitConvertD()

	emitEvalHalf := func(h uint32) {
		tag := fmt.Sprintf("h%d", h)

		// 1. Issue X[h] (4x B128) FIRST!
		a.SAndSaveExecB32(sSaveExec, sTOkMask)
		a.SCBranchExecZ(tag + "_sk_xld")
		a.SClause(3)
		a.GlobalLoadB128(vPongA+0, vXOff, sCurXLo, 0)
		a.GlobalLoadB128(vPongB+0, vXOff, sCurXLo, 16)
		a.GlobalLoadB128(vPingA+0, vXOff, sCurXLo, 32)
		a.GlobalLoadB128(vPingB+0, vXOff, sCurXLo, 48)
		a.Label(tag + "_sk_xld")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SAddCoU32Lit(sCurXLo, sCurXLo, 512)
		a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))

		// 2. Decode Q6_K directly from vQL/vQH/vScRaw/vD (pre-swizzled 1-VGPR scales!) & store packed FP16 to smemW
		scR := uint32(vScRaw + h)
		a.VBfeI32(vSc+0, rdna4.VReg(scR), rdna4.SImm(0), rdna4.SImm(8))
		a.VBfeI32(vSc+1, rdna4.VReg(scR), rdna4.SImm(8), rdna4.SImm(8))
		a.VBfeI32(vSc+2, rdna4.VReg(scR), rdna4.SImm(16), rdna4.SImm(8))
		a.VBfeI32(vSc+3, rdna4.VReg(scR), rdna4.SImm(24), rdna4.SImm(8))
		for i := uint32(0); i < 4; i++ {
			a.VCvtF32I32(vSc+i, rdna4.VReg(vSc+i))
		}
		a.VDualMulF32(vSc+0, rdna4.VReg(vD), vSc+0, vSc+1, rdna4.VReg(vD), vSc+1)
		a.VDualMulF32(vSc+2, rdna4.VReg(vD), vSc+2, vSc+3, rdna4.VReg(vD), vSc+3)

		ql0R := uint32(vQL + h*2 + 0)
		ql32R := uint32(vQL + h*2 + 1)
		qhR := uint32(vQH + h)
		for quad := uint32(0); quad < 4; quad++ {
			qlReg := ql0R
			if quad&1 == 1 {
				qlReg = ql32R
			}
			hiNib := quad >= 2
			qhBit := quad * 2
			for k := uint32(0); k < 4; k++ {
				sh := k * 8
				if hiNib {
					a.VBfeU32(vT4, rdna4.VReg(qlReg), rdna4.SImm(sh+4), rdna4.SImm(4))
				} else {
					a.VBfeU32(vT4, rdna4.VReg(qlReg), rdna4.SImm(sh), rdna4.SImm(4))
				}
				a.VBfeU32(vT5, rdna4.VReg(qhR), rdna4.SImm(sh+qhBit), rdna4.SImm(2))
				a.VLshlAddU32(vT4, rdna4.VReg(vT5), rdna4.SImm(4), rdna4.VReg(vT4))
				a.VCvtF32U32(vT0+k, rdna4.VReg(vT4))
			}
			a.VDualAddF32(vT0+0, sNeg32, vT0+0, vT0+1, sNeg32, vT0+1)
			a.VDualAddF32(vT0+2, sNeg32, vT0+2, vT0+3, sNeg32, vT0+3)
			a.VDualMulF32(vT0+0, rdna4.VReg(vSc+quad), vT0+0, vT0+1, rdna4.VReg(vSc+quad), vT0+1)
			a.VDualMulF32(vT0+2, rdna4.VReg(vSc+quad), vT0+2, vT0+3, rdna4.VReg(vSc+quad), vT0+3)
			a.VCvtPkRtzF16F32(vT6, rdna4.VReg(vT0), vT1)
			a.VCvtPkRtzF16F32(vT7, rdna4.VReg(vT2), vT3)
			a.DSStoreB64(vSmWrW, vT6, uint16(quad*64))
		}

		// 3. On h==1, vQL/vQH/vScRaw/vD are NOW DEAD -> prefetch b+1 DIRECTLY into them!
		if h == 1 {
			a.SAddCoU32(sB, sB, rdna4.SImm(1))
			a.SAddCoU32Lit(sQLLo, sQLLo, 128)
			a.SAddCoCiU32(sQLHi, sQLHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sQHLo, sQHLo, 64)
			a.SAddCoCiU32(sQHHi, sQHHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sScLo, sScLo, 16)
			a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sDLo, sDLo, 2)
			a.SAddCoCiU32(sDHi, sDHi, rdna4.SImm(0))
			a.SCmpLtU32(sB, sNb)
			a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
			a.SCBranchSCC0("skip_b_pref")
			emitLoadBlock256()
			a.Label("skip_b_pref")
		}

		// 4. Wait ONLY for X[h] (keeping b+1's 5 vector weight loads in flight on h==1!), pack & store smemX!
		a.SAndSaveExecB32(sSaveExec, sTOkMask)
		a.SCBranchExecZ(tag + "_sk_xst")
		if h == 1 {
			a.SCmpEqU32(sHasNext, rdna4.SImm(0))
			a.SCBranchSCC1("h1_xw0")
			a.SWaitLoadCnt(5) // 5 Row-SoA weight prefetches in flight!
			a.SBranch("h1_xwd")
			a.Label("h1_xw0")
			a.SWaitLoadCnt(0)
			a.Label("h1_xwd")
		} else {
			a.SWaitLoadCnt(0)
		}
		for p := uint32(0); p < 4; p++ {
			a.VCvtPkRtzF16F32(vT0+p, rdna4.VReg(vPongA+p*2), vPongA+p*2+1)
		}
		a.DSStoreB128(vSmWrX, vT0, 0)
		for p := uint32(0); p < 4; p++ {
			a.VCvtPkRtzF16F32(vT0+p, rdna4.VReg(vPingA+p*2), vPingA+p*2+1)
		}
		a.DSStoreB128(vSmWrX, vT0, 16)
		a.Label(tag + "_sk_xst")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SWaitDSCnt(0)
		a.SBarrier()

		// 5. Ping/pong 2x FP16->F32 WMMAs + split barrier!
		a.SClause(3)
		a.DSLoadB128(vPingA, vRdOff, ldsWBase+0)
		a.DSLoadB128(vPingB, vRdOff, ldsXBase+0)
		a.DSLoadB128(vPongA, vRdOff, ldsWBase+32)
		a.DSLoadB128(vPongB, vRdOff, ldsXBase+32)
		a.SWaitDSCnt(2)
		a.VWmmaF16F32(0, vPingA, vPingB, 0)
		a.SWaitDSCnt(0)
		a.SBarrierSignal()
		a.VWmmaF16F32(0, vPongA, vPongB, 0)
		a.SBarrierWait()
	}

	// =========================================================================
	// 6. Main 256-Col Q6_K Block Loop
	// =========================================================================
	a.Label("b_loop")
	emitEvalHalf(0)
	emitEvalHalf(1)

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("b_done")
	a.SWaitLoadCnt(0)
	emitConvertD()
	a.SBranch("b_loop")

	// =========================================================================
	// 7. 4-Way Split-K Reduction in LDS[0..3071] & Y Store (Wave 0)
	// =========================================================================
	a.Label("b_done")
	a.VAndB32(vT0, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(5), vT0)
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC1("red_wave0")
	a.SSubCoU32(sTmp0, sSubID, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10))
	a.VAddNcU32(vT2, sTmp0, vT1)
	a.SClause(1)
	a.DSStoreB128(vT2, 0, 0)
	a.DSStoreB128(vT2, 4, 16)
	a.Label("red_wave0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("tile_epilog_done")

	a.SClause(5)
	a.DSLoadB128(vPingA+0, vT1, 0)
	a.DSLoadB128(vPingA+4, vT1, 16)
	a.DSLoadB128(vPongA+0, vT1, 1024)
	a.DSLoadB128(vPongA+4, vT1, 1040)
	a.DSLoadB128(vQL+0, vT1, 2048)
	a.DSLoadB128(vQL+4, vT1, 2064)
	a.SWaitDSCnt(0)
	for e := uint32(0); e < 8; e++ {
		a.VAddF32(e, rdna4.VReg(e), vPingA+e)
		a.VAddF32(vPongA+e, rdna4.VReg(vPongA+e), vQL+e)
		a.VAddF32(e, rdna4.VReg(e), vPongA+e)
		a.VMulF32(e, sScale, e)
	}

	a.VAndB32(vT2, rdna4.SImm(15), vT0)
	a.VLshrrevB32(vT3, rdna4.SImm(4), vT0)
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT3)
	a.VAddNcU32(vT3, sTileRowBase, vT3)

	a.VCmpGtU32(sBatchT, vT2)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tile_epilog_restore")

	a.VMulLoU32(vT4, rdna4.VReg(vT2), sRowsBytes)

	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT1, rdna4.SImm(e), vT3)
		a.VCmpGtU32(sRows, vT1)
		a.SAndSaveExecB32(sTmp0, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_y_%d", e))

		a.VLshlrevB32(vT2, rdna4.SImm(2), vT1)
		a.VAddNcU32(vT2, rdna4.VReg(vT4), vT2)

		a.SCmpEqU32(sAccum, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("y_ow_%d", e))
		a.GlobalLoadB32(vT0, vT2, sYLo, 0)
		a.SWaitLoadCnt(0)
		a.VAddF32(e, rdna4.VReg(e), vT0)
		a.Label(fmt.Sprintf("y_ow_%d", e))
		a.GlobalStoreB32(vT2, e, sYLo, 0)

		a.Label(fmt.Sprintf("skip_y_%d", e))
		a.SMovB32(rdna4.RegExecLo, sTmp0)
	}

	a.Label("tile_epilog_restore")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("tile_epilog_done")

	if numTiles > 1 {
		a.SAddCoU32(sTileIdx, sTileIdx, rdna4.SImm(1))
		a.SCmpLtU32(sTileIdx, rdna4.SImm(numTiles))
		a.SCBranchSCC0("all_done")
		a.SBarrier()
		a.SNotB32(sTmp0, sTOkMask)
		a.SAndSaveExecB32(sSaveExec, sTmp0)
		a.SCBranchExecZ("skip_x_zero2")
		a.VMovB32(vPingA+0, rdna4.SImm(0))
		a.VMovB32(vPingA+1, rdna4.SImm(0))
		a.VMovB32(vPingA+2, rdna4.SImm(0))
		a.VMovB32(vPingA+3, rdna4.SImm(0))
		a.SClause(1)
		a.DSStoreB128(vSmWrX, vPingA, 0)
		a.DSStoreB128(vSmWrX, vPingA, 16)
		a.Label("skip_x_zero2")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)

		a.SAddCoU32(sTileRowBase, sTileRowBase, rdna4.SImm(16))
		a.SBranch("tile_loop")
	}

	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecQ6KCoopWMMARawSpec(%s): %v", name, err))
	}

	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   64,
		SGPRCount:   48,
		LDSBytes:    8448,
		KernargSize: 64,
		MaxWGSize:   128,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 3},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
