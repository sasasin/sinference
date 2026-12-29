package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ8SoACoopV4WMMARawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 4-way Split-K FP16->F32 WMMA MMVQ kernel for Q8_0 Row-SoA weights across BatchT in 1..16.
// Uses a 256-col K-tile (10 iters / 20 barriers for Cols=2560 vs 20 iters / 40 barriers!).
// Requires cols % 256 == 0 (falls back cleanly only if caller guarantees cols % 256 == 0).
// Grid = (ceil(Rows/16), 1, 1), localX = 128 (4 waves).
//
// LDS = 16,640 B (3 WGs/CU = 12 waves/CU), VGPR = 64 (W/SM=16).
func BuildMatVecQ8SoACoopV4WMMARawSpec() rdna4.KernelSpec {
	const (
		sWLo, sWHi       = 4, 5
		sXLo, sXHi       = 6, 7
		sYLo, sYHi       = 8, 9
		sTmp0            = 10
		sTmp1            = 11
		sRows            = 12 // 4-SGPR aligned for SLoadB128!
		sCols            = 13
		sScale           = 14
		sAccum           = 15
		sBatchT          = 16
		sWgRowBase       = 17
		sRowMaxInWG      = 18
		sNb              = 19
		sRowBytes        = 20
		sScaleBytes      = 21
		sWQsLo, sWQsHi   = 22, 23
		sWScLo, sWScHi   = 24, 25
		sCurXLo, sCurXHi = 26, 27
		sB               = 28
		sHasNext         = 29
		sSaveExec        = 30
		sTOkMask         = 31
		sSubID           = 32
		sRowsBytes       = 33
	)

	// LDS map (16,640 B total -> 3 WGs/CU = 12 waves/CU; 520 B/row = 130 u32 -> bank-conflict free!):
	//   [0 .. 8319]     : smemX (16 tokens x 256 FP16, stride 520 B)
	//   [8320 .. 16639] : smemW (16 rows   x 256 FP16, stride 520 B)
	const (
		rowStride uint32 = 520 // 256 FP16 (512 B) + 8 B pad
		ldsXBase  uint16 = 0
		ldsWBase  uint16 = 8320
	)

	// VGPR map (64 VGPRs -> W/SM=16!):
	//   v[0:7]   : vAccC (WMMA 16x16 F32 accumulator)
	//   v[8:15]  : vPrefQ0[0:3], vPrefQ1[0:3] (2x 128-bit weight loads = 256 cols!)
	//   v[16:23] : vCurQ0[0:3],  vCurQ1[0:3]
	//   v[24:31] : vPingA[0:3], vPingB[0:3] (also X load/pack scratch)
	//   v[32:39] : vPongA[0:3], vPongB[0:3] (also X load/pack scratch)
	//   v[40:43] : vPrefD0, vPrefD1, vCurD0, vCurD1
	//   v[44:51] : invariants (vLid, vQsOff, vScOff, vMask, vSmWrW, vSmWrX, vXOff, vRdOff)
	//   v[52:57] : vT0..vT5
	//   v[58:61] : vTmp4 (4-aligned packing buffer for DSStoreB128 — zero VMovB32!)
	const (
		vPrefQ0 = 8
		vPrefQ1 = 12
		vCurQ0  = 16
		vCurQ1  = 20
		vPingA  = 24
		vPingB  = 28
		vPongA  = 32
		vPongB  = 36
		vPrefD0 = 40
		vPrefD1 = 41
		vCurD0  = 42
		vCurD1  = 43
		vLid    = 44
		vQsOff  = 45
		vScOff  = 46
		vMask   = 47
		vSmWrW  = 48
		vSmWrX  = 49
		vXOff   = 50
		vRdOff  = 51
		vT0     = 52
		vT1     = 53
		vT2     = 54
		vT3     = 55
		vT4     = 56
		vT5     = 57
		vPack   = 58 // 58..61 (Wait: 58 is 2-aligned, NOT 4-aligned! Put at 60..63 -> 64 VGPRs!)
	)
	const vPack4 = 60 // 60..63 (4-aligned for DSStoreB128!)

	a := rdna4.NewAsm()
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

	a.SLshlB32(sWgRowBase, 2, rdna4.SImm(4))
	a.SCmpGeU32(sWgRowBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SSubCoU32(sRowMaxInWG, sRows, sWgRowBase)
	a.SSubCoU32(sRowMaxInWG, sRowMaxInWG, rdna4.SImm(1))

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SMulI32Lit(sRowBytes, sNb, 34)
	a.SLshlB32(sScaleBytes, sNb, rdna4.SImm(1))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))

	a.SMulI32(sTmp0, sWgRowBase, sRowBytes)
	a.SMulHiU32(sTmp1, sWgRowBase, sRowBytes)
	a.SAddCoU32(sWScLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWScHi, sWHi, sTmp1)
	a.SAddCoU32(sWQsLo, sWScLo, sScaleBytes)
	a.SAddCoCiU32(sWQsHi, sWScHi, rdna4.SImm(0))

	a.VLshrrevB32(vT1, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vT1)
	a.VAndB32(vT0, rdna4.SImm(31), vLid)

	// Weight loader: rInWave = lane >> 3 (0..3), cInRow = lane & 7 (0..7)
	// Loads cols [0..127] at +0 and [128..255] at +128 B!
	a.VLshrrevB32(vT2, rdna4.SImm(3), vT0)
	a.VAndB32(vT3, rdna4.SImm(7), vT0)
	a.VLshlrevB32(vT4, rdna4.SImm(2), vT1)
	a.VAddNcU32(vT4, rdna4.VReg(vT4), vT2)

	a.VCmpGeU32(sRowMaxInWG, vT4)
	a.VCndMaskB32E64(vMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VMinU32(vT1, sRowMaxInWG, vT4)
	a.VMulLoU32(vScOff, rdna4.VReg(vT1), sRowBytes)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT3)
	a.VAddNcU32(vQsOff, rdna4.VReg(vScOff), vT2)
	a.VLshrrevB32(vT1, rdna4.SImm(1), vT3)
	a.VLshlrevB32(vT1, rdna4.SImm(1), vT1)
	a.VAddNcU32(vScOff, rdna4.VReg(vScOff), vT1)

	a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vT4), rowStride, rdna4.VReg(vT2))
	a.VAddNcU32(vSmWrW, rdna4.VReg(vSmWrW), vT2) // rowLocal * 520 + cInRow * 32

	// X loader: tLd = lid >> 3 (0..15), kLd = lid & 7 (0..7)
	a.VLshrrevB32(vT1, rdna4.SImm(3), vLid)
	a.VAndB32(vT2, rdna4.SImm(7), vLid)
	a.VCmpGtU32(sBatchT, vT1)
	a.SMovB32(sTOkMask, rdna4.RegVccLo)

	a.VMulLoU32(vXOff, rdna4.VReg(vT1), sCols)
	a.VLshlrevB32(vT4, rdna4.SImm(4), vT2)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT4)
	a.VLshlrevB32(vXOff, rdna4.SImm(2), vXOff)

	a.VLshlrevB32(vT4, rdna4.SImm(5), vT2)
	a.VMadU32U24Lit(vSmWrX, rdna4.VReg(vT1), rowStride, rdna4.VReg(vT4))

	// Zero inactive smemX padding rows once before K-loop
	a.SNotB32(sTmp0, sTOkMask)
	a.SAndSaveExecB32(sSaveExec, sTmp0)
	a.SCBranchExecZ("skip_x_zero")
	a.VMovB32(vPingA+0, rdna4.SImm(0))
	a.VMovB32(vPingA+1, rdna4.SImm(0))
	a.VMovB32(vPingA+2, rdna4.SImm(0))
	a.VMovB32(vPingA+3, rdna4.SImm(0))
	a.SClause(3)
	a.DSStoreB128(vSmWrX, vPingA, 0)
	a.DSStoreB128(vSmWrX, vPingA, 16)
	a.DSStoreB128(vSmWrX, vPingA, 256)
	a.DSStoreB128(vSmWrX, vPingA, 272)
	a.Label("skip_x_zero")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Shared WMMA LDS read offset: each wave owns 64 K-cols = 128 B
	a.VAndB32(vT3, rdna4.SImm(15), vT0)
	a.VLshrrevB32(vT2, rdna4.SImm(4), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(7)) // subID * 128 B
	a.VAddNcU32(vT2, sTmp0, vT2)
	a.VMadU32U24Lit(vRdOff, rdna4.VReg(vT3), rowStride, rdna4.VReg(vT2))

	for r := uint32(0); r < 8; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	emitLoadW256 := func(q0, q1, d0, d1 uint32) {
		a.SClause(3)
		a.GlobalLoadB128Ex(q0, vQsOff, sWQsLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(q1, vQsOff, sWQsLo, 128, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadU16(d0, vScOff, sWScLo, 0)
		a.GlobalLoadU16(d1, vScOff, sWScLo, 8)
	}

	emitDequant128 := func(vQ, vD uint32, ldsOff uint16) {
		a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
		a.VAndB32(vD, rdna4.VReg(vMask), vD)
		for half := uint32(0); half < 2; half++ {
			for dw := uint32(0); dw < 2; dw++ {
				w := half*2 + dw
				a.VBfeI32(vT0, rdna4.VReg(vQ+w), rdna4.SImm(0), rdna4.SImm(8))
				a.VBfeI32(vT1, rdna4.VReg(vQ+w), rdna4.SImm(8), rdna4.SImm(8))
				a.VBfeI32(vT2, rdna4.VReg(vQ+w), rdna4.SImm(16), rdna4.SImm(8))
				a.VBfeI32(vT3, rdna4.VReg(vQ+w), rdna4.SImm(24), rdna4.SImm(8))
				a.VCvtF32I32(vT0, rdna4.VReg(vT0))
				a.VCvtF32I32(vT1, rdna4.VReg(vT1))
				a.VCvtF32I32(vT2, rdna4.VReg(vT2))
				a.VCvtF32I32(vT3, rdna4.VReg(vT3))
				a.VMulF32(vT0, rdna4.VReg(vD), vT0)
				a.VMulF32(vT1, rdna4.VReg(vD), vT1)
				a.VMulF32(vT2, rdna4.VReg(vD), vT2)
				a.VMulF32(vT3, rdna4.VReg(vD), vT3)
				a.VCvtPkRtzF16F32(vPack4+dw*2+0, rdna4.VReg(vT0), vT1)
				a.VCvtPkRtzF16F32(vPack4+dw*2+1, rdna4.VReg(vT2), vT3)
			}
			a.DSStoreB128(vSmWrW, vPack4, ldsOff+uint16(half*16))
		}
	}

	// Prologue: load first 256-col tile of W directly into vCur
	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sB, rdna4.SImm(0))
	emitLoadW256(vCurQ0, vCurQ1, vCurD0, vCurD1)
	a.SWaitLoadCnt(0)

	// Unused placeholder to avoid unused const warning
	_ = vPack

	// Software-pipelined 256-col (8-block) K-loop (10 iters / 20 barriers for Cols=2560!)
	a.Label("k_loop")
	// Load X first half [0..127] (4x B128) & second half [128..255] (4x B128)
	a.SAndSaveExecB32(sSaveExec, sTOkMask)
	a.SCBranchExecZ("skip_x_ld0")
	a.SClause(3)
	a.GlobalLoadB128(vPongA+0, vXOff, sCurXLo, 0)
	a.GlobalLoadB128(vPongA+4, vXOff, sCurXLo, 16)
	a.GlobalLoadB128(vPingA+0, vXOff, sCurXLo, 32)
	a.GlobalLoadB128(vPingA+4, vXOff, sCurXLo, 48)
	a.Label("skip_x_ld0")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Advance pointers & issue NEXT 256-col W prefetch right now!
	a.SAddCoU32(sB, sB, rdna4.SImm(8))
	a.SAddCoU32Lit(sWQsLo, sWQsLo, 256)
	a.SAddCoCiU32(sWQsHi, sWQsHi, rdna4.SImm(0))
	a.SAddCoU32(sWScLo, sWScLo, rdna4.SImm(16))
	a.SAddCoCiU32(sWScHi, sWScHi, rdna4.SImm(0))
	a.SCmpLtU32(sB, sNb)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("skip_w_pref")
	emitLoadW256(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
	a.Label("skip_w_pref")

	// Dequant W[0..127] & W[128..255] while X0 & next W are in flight (zero VMovB32!)
	emitDequant128(vCurQ0, vCurD0, ldsWBase+0)
	emitDequant128(vCurQ1, vCurD1, ldsWBase+256)

	// Pack & store X[0..127]
	a.SAndSaveExecB32(sSaveExec, sTOkMask)
	a.SCBranchExecZ("skip_x_st0")
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("x0_wait0")
	a.SWaitLoadCnt(4) // keep next W (4 loads) in flight!
	a.SBranch("x0_waitd")
	a.Label("x0_wait0")
	a.SWaitLoadCnt(0)
	a.Label("x0_waitd")
	for p := uint32(0); p < 4; p++ {
		a.VCvtPkRtzF16F32(vPack4+p, rdna4.VReg(vPongA+p*2), vPongA+p*2+1)
	}
	a.DSStoreB128(vSmWrX, vPack4, 0)
	for p := uint32(0); p < 4; p++ {
		a.VCvtPkRtzF16F32(vPack4+p, rdna4.VReg(vPingA+p*2), vPingA+p*2+1)
	}
	a.DSStoreB128(vSmWrX, vPack4, 16)

	// Load X[128..255]
	a.SClause(3)
	a.GlobalLoadB128(vPongA+0, vXOff, sCurXLo, 512)
	a.GlobalLoadB128(vPongA+4, vXOff, sCurXLo, 528)
	a.GlobalLoadB128(vPingA+0, vXOff, sCurXLo, 544)
	a.GlobalLoadB128(vPingA+4, vXOff, sCurXLo, 560)
	a.SWaitLoadCnt(0)
	for p := uint32(0); p < 4; p++ {
		a.VCvtPkRtzF16F32(vPack4+p, rdna4.VReg(vPongA+p*2), vPongA+p*2+1)
	}
	a.DSStoreB128(vSmWrX, vPack4, 256)
	for p := uint32(0); p < 4; p++ {
		a.VCvtPkRtzF16F32(vPack4+p, rdna4.VReg(vPingA+p*2), vPingA+p*2+1)
	}
	a.DSStoreB128(vSmWrX, vPack4, 272)
	a.Label("skip_x_st0")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SAddCoU32Lit(sCurXLo, sCurXLo, 1024)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))

	a.SWaitDSCnt(0)
	a.SBarrier()

	// 4x ping-pong FP16->F32 WMMAs (64 K-cols/wave x 4 waves = 256 cols) + split barrier!
	a.SClause(3)
	a.DSLoadB128(vPingA, vRdOff, ldsWBase+0)
	a.DSLoadB128(vPingB, vRdOff, ldsXBase+0)
	a.DSLoadB128(vPongA, vRdOff, ldsWBase+32)
	a.DSLoadB128(vPongB, vRdOff, ldsXBase+32)
	a.SWaitDSCnt(2)
	a.VWmmaF16F32(0, vPingA, vPingB, 0)
	a.SWaitDSCnt(0)
	a.VWmmaF16F32(0, vPongA, vPongB, 0)

	a.SClause(3)
	a.DSLoadB128(vPingA, vRdOff, ldsWBase+64)
	a.DSLoadB128(vPingB, vRdOff, ldsXBase+64)
	a.DSLoadB128(vPongA, vRdOff, ldsWBase+96)
	a.DSLoadB128(vPongB, vRdOff, ldsXBase+96)
	a.SWaitDSCnt(2)
	a.VWmmaF16F32(0, vPingA, vPingB, 0)
	a.SWaitDSCnt(0)
	a.SBarrierSignal()
	a.VWmmaF16F32(0, vPongA, vPongB, 0)
	a.SBarrierWait()

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("k_done")
	a.SWaitLoadCnt(0)
	for i := uint32(0); i < 4; i++ {
		a.VMovB32(vCurQ0+i, rdna4.VReg(vPrefQ0+i))
		a.VMovB32(vCurQ1+i, rdna4.VReg(vPrefQ1+i))
	}
	a.VMovB32(vCurD0, rdna4.VReg(vPrefD0))
	a.VMovB32(vCurD1, rdna4.VReg(vPrefD1))
	a.SBranch("k_loop")

	// 4-way Split-K reduction in LDS[0..3071] & Y store (Wave 0)
	a.Label("k_done")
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
	a.SCBranchSCC0("epilog_done")

	a.SClause(5)
	a.DSLoadB128(vPingA+0, vT1, 0)
	a.DSLoadB128(vPingA+4, vT1, 16)
	a.DSLoadB128(vPongA+0, vT1, 1024)
	a.DSLoadB128(vPongA+4, vT1, 1040)
	a.DSLoadB128(vPrefQ0+0, vT1, 2048)
	a.DSLoadB128(vPrefQ0+4, vT1, 2064)
	a.SWaitDSCnt(0)
	for e := uint32(0); e < 8; e++ {
		a.VAddF32(e, rdna4.VReg(e), vPingA+e)
		a.VAddF32(vPongA+e, rdna4.VReg(vPongA+e), vPrefQ0+e)
		a.VAddF32(e, rdna4.VReg(e), vPongA+e)
		a.VMulF32(e, sScale, e)
	}

	a.VAndB32(vT2, rdna4.SImm(15), vT0)
	a.VLshrrevB32(vT3, rdna4.SImm(4), vT0)
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT3)
	a.VAddNcU32(vT3, sWgRowBase, vT3)

	a.VCmpGtU32(sBatchT, vT2)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("epilog_done")

	a.VMulLoU32(vT4, rdna4.VReg(vT2), sRowsBytes)

	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT1, rdna4.SImm(e), vT3)
		a.VCmpGtU32(sRows, vT1)
		a.SAndSaveExecB32(sTOkMask, rdna4.RegVccLo)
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
		a.SMovB32(rdna4.RegExecLo, sTOkMask)
	}

	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMatVecQ8SoACoopV4WMMARawSpec: %v", err))
	}

	spec := rdna4.KernelSpec{
		Name:        "MatVecQ8SoA_CoopV4",
		VGPRCount:   64,
		SGPRCount:   48,
		LDSBytes:    16640,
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
		panic(fmt.Sprintf("ValidateKernelSpec(MatVecQ8SoA_CoopV4): %v", err))
	}
	return spec
}
