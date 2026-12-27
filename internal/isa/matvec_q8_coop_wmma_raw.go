package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMatVecQ8SoACoopV4WMMARawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 4-way Split-K FP16->F32 WMMA MMVQ kernel for Q8_0 Row-SoA weights across BatchT in 1..16.
// Requires cols % 128 == 0 (caller guarantees cols % 256 == 0).
// Grid = (ceil(Rows/16), 1, 1), localX = 128 (4 waves).
//
// High-occupancy 128-col design (8,448 B LDS -> 7 WGs/WGP = 14 waves/SIMD, 48 VGPRs -> W/SM=16!):
//   - Each wave loads ALL 4 rows x 128 cols (512 B) in ONE single coalesced GlobalLoadB128 (TH_LOAD_NT)
//     + ONE GlobalLoadU16 (4 rows packed across lanes 0..7, 8..15, 16..23, 24..31).
//   - Next 128-col W prefetch is issued at the TOP of k_loop BEFORE X-load, overlapping GDDR6 fetch
//     with X-load, Q8->FP16 dequant, and 2x VWmmaF16F32 + split-barrier!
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

	// LDS map (8,448 B total -> fits 7 WGs/WGP = 14 waves/SIMD!; 264 B/row = 66 u32 -> bank-conflict free!):
	//   [0 .. 4223]    : smemX (16 tokens x 128 FP16, stride 264 B)
	//   [4224 .. 8447] : smemW (16 rows   x 128 FP16, stride 264 B)
	const (
		rowStride uint32 = 264 // 128 FP16 (256 B) + 8 B pad
		ldsXBase  uint16 = 0
		ldsWBase  uint16 = 4224
	)

	// VGPR map (48 VGPRs -> W/SM=16!):
	//   v[0:7]   : vAccC (WMMA 16x16 F32 accumulator)
	//   v[8:12]  : vPref (Q[0:3]=8..11, D=12)
	//   v[13:17] : vCur  (Q[0:3]=13..16, D=17)
	//   v[18:25] : vPing (matA[0:3]=18..21, matB[0:3]=22..25; also packed FP16x2 / X scratch)
	//   v[26:33] : vPong (matA[0:3]=26..29, matB[0:3]=30..33; also X scratch)
	//   v[34:47] : invariants & temps:
	//     v34 = vLid
	//     v35 = vQsOff
	//     v36 = vScOff
	//     v37 = vMask (0xFFFFFFFF if row < Rows else 0)
	//     v38 = vSmWrW
	//     v39 = vSmWrX
	//     v40 = vXOff
	//     v41 = vRdOff (shared WMMA LDS read offset for BOTH smemX and smemW!)
	//     v42..47 = vT0..vT5
	const (
		vPrefQ = 8
		vPrefD = 12
		vCurQ  = 13
		vCurD  = 17
		vPingA = 18
		vPingB = 22
		vPongA = 26
		vPongB = 30
		vLid   = 34
		vQsOff = 35
		vScOff = 36
		vMask  = 37
		vSmWrW = 38
		vSmWrX = 39
		vXOff  = 40
		vRdOff = 41
		vT0    = 42
		vT1    = 43
		vT2    = 44
		vT3    = 45
		vT4    = 46
		vT5    = 47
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

	a.SLshlB32(sWgRowBase, 2, rdna4.SImm(4))
	a.SCmpGeU32(sWgRowBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SSubCoU32(sRowMaxInWG, sRows, sWgRowBase)
	a.SSubCoU32(sRowMaxInWG, sRowMaxInWG, rdna4.SImm(1))

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SMulI32Lit(sRowBytes, sNb, 34)
	a.SLshlB32(sScaleBytes, sNb, rdna4.SImm(1))
	a.SLshlB32(sRowsBytes, sRows, rdna4.SImm(2))

	// Advance sWScLo/Hi = WAddr + wgRowBase * sRowBytes, sWQsLo/Hi = sWSc + sScaleBytes
	a.SMulI32(sTmp0, sWgRowBase, sRowBytes)
	a.SMulHiU32(sTmp1, sWgRowBase, sRowBytes)
	a.SAddCoU32(sWScLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWScHi, sWHi, sTmp1)
	a.SAddCoU32(sWQsLo, sWScLo, sScaleBytes)
	a.SAddCoCiU32(sWQsHi, sWScHi, rdna4.SImm(0))

	a.VLshrrevB32(vT1, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT1, rdna4.SImm(0))
	a.VAndB32(vT0, rdna4.SImm(31), vLid) // lane (0..31)

	// 2. Single-burst 4-row weight loader offsets:
	//    rInWave = lane >> 3 (0..3), cInRow = lane & 7 (0..7; each lane loads 16 B -> 8*16 = 128 B/row!)
	a.VLshrrevB32(vT2, rdna4.SImm(3), vT0) // rInWave (0..3)
	a.VAndB32(vT3, rdna4.SImm(7), vT0)     // cInRow  (0..7)
	a.VLshlrevB32(vT4, rdna4.SImm(2), vT1) // subID * 4
	a.VAddNcU32(vT4, rdna4.VReg(vT4), vT2) // rowLocal (0..15)

	a.VCmpGeU32(sRowMaxInWG, vT4)
	a.VCndMaskB32E64(vMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VMinU32(vT1, sRowMaxInWG, vT4)
	a.VMulLoU32(vScOff, rdna4.VReg(vT1), sRowBytes)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT3) // cInRow * 16 bytes
	a.VAddNcU32(vQsOff, rdna4.VReg(vScOff), vT2)
	a.VLshrrevB32(vT1, rdna4.SImm(1), vT3) // cInRow >> 1 (0..3 block idx)
	a.VLshlrevB32(vT1, rdna4.SImm(1), vT1) // * 2 bytes
	a.VAddNcU32(vScOff, rdna4.VReg(vScOff), vT1)

	// vSmWrW = rowLocal * 264 + cInRow * 32
	a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vT4), rowStride, rdna4.VReg(vT2))
	a.VAddNcU32(vSmWrW, rdna4.VReg(vSmWrW), vT2)

	// 3. X loader offsets (128 threads = 16 tokens x 8 groups of 16 floats = 4x B128/thread!):
	//    tLd = lid >> 3 (0..15), kLd = lid & 7 (0..7)
	//    vXOff  = (tLd * Cols + kLd * 16) * 4
	//    vSmWrX = tLd * 264 + kLd * 32
	a.VLshrrevB32(vT1, rdna4.SImm(3), vLid)
	a.VAndB32(vT2, rdna4.SImm(7), vLid)
	a.VCmpGtU32(sBatchT, vT1)
	a.SMovB32(sTOkMask, rdna4.RegVccLo)

	a.VMulLoU32(vXOff, rdna4.VReg(vT1), sCols)
	a.VLshlrevB32(vT4, rdna4.SImm(4), vT2) // kLd * 16
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT4)
	a.VLshlrevB32(vXOff, rdna4.SImm(2), vXOff) // * 4 bytes

	a.VLshlrevB32(vT4, rdna4.SImm(5), vT2) // kLd * 32 bytes (16 FP16s)
	a.VMadU32U24Lit(vSmWrX, rdna4.VReg(vT1), rowStride, rdna4.VReg(vT4))

	// Zero smemX padding rows (tLd >= BatchT) ONCE before K-loop!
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

	// 4. Shared WMMA LDS read offset vRdOff:
	//    Each wave owns 32 K-cols = 64 bytes (2x WMMA of 16 K-cols = 32 B each):
	//    vRdOff = (lane & 15) * 264 + subID * 64 + ((lane >> 4) & 1) * 16
	a.VAndB32(vT3, rdna4.SImm(15), vT0)    // lane & 15
	a.VLshrrevB32(vT2, rdna4.SImm(4), vT0) // (lane >> 4) & 1
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2) // * 16 B
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(6)) // subID * 64 B
	a.VAddNcU32(vT2, sTmp0, vT2)
	a.VMadU32U24Lit(vRdOff, rdna4.VReg(vT3), rowStride, rdna4.VReg(vT2))

	for r := uint32(0); r < 8; r++ {
		a.VMovB32(r, rdna4.SImm(0))
	}

	emitLoadW128 := func(q, d uint32) {
		a.SClause(1)
		a.GlobalLoadB128Ex(q, vQsOff, sWQsLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadU16(d, vScOff, sWScLo, 0)
	}

	// Prologue: issue first 128-col tile of W!
	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sB, rdna4.SImm(0))
	emitLoadW128(vCurQ, vCurD)
	a.SWaitLoadCnt(0)

	// =========================================================================
	// 5. Software-Pipelined 128-Col (4-Block) K-Loop
	// =========================================================================
	a.Label("k_loop")
	// 5a. Current tile's W is already in vCurQ/vCurD -> IMMEDIATELY issue X load (oldest) AND NEXT tile's W prefetch (newest)!

	// Issue X[0..15] loads (4x B128) for active tLd < BatchT
	a.SAndSaveExecB32(sSaveExec, sTOkMask)
	a.SCBranchExecZ("skip_x_ld")
	a.SClause(3)
	a.GlobalLoadB128(vPongA+0, vXOff, sCurXLo, 0)
	a.GlobalLoadB128(vPongA+4, vXOff, sCurXLo, 16)
	a.GlobalLoadB128(vPingA+0, vXOff, sCurXLo, 32)
	a.GlobalLoadB128(vPingA+4, vXOff, sCurXLo, 48)
	a.Label("skip_x_ld")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Advance pointers & issue NEXT 128-col W prefetch RIGHT NOW (overlaps with X-load + dequant + WMMAs!)
	a.SAddCoU32(sB, sB, rdna4.SImm(4))
	a.SAddCoU32Lit(sWQsLo, sWQsLo, 128)
	a.SAddCoCiU32(sWQsHi, sWQsHi, rdna4.SImm(0))
	a.SAddCoU32(sWScLo, sWScLo, rdna4.SImm(8))
	a.SAddCoCiU32(sWScHi, sWScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sCurXLo, sCurXLo, 512)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
	a.SCmpLtU32(sB, sNb)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("skip_w_pref")
	emitLoadW128(vPrefQ, vPrefD)
	a.Label("skip_w_pref")

	// 5b. Dequant current tile's 4 rows of W into smemW using 2x DSStoreB128 (while X AND next W are in flight!)
	a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
	a.VAndB32(vCurD, rdna4.VReg(vMask), vCurD)
	for half := uint32(0); half < 2; half++ {
		for dw := uint32(0); dw < 2; dw++ {
			w := half*2 + dw
			a.VBfeI32(vT0, rdna4.VReg(vCurQ+w), rdna4.SImm(0), rdna4.SImm(8))
			a.VBfeI32(vT1, rdna4.VReg(vCurQ+w), rdna4.SImm(8), rdna4.SImm(8))
			a.VBfeI32(vT2, rdna4.VReg(vCurQ+w), rdna4.SImm(16), rdna4.SImm(8))
			a.VBfeI32(vT3, rdna4.VReg(vCurQ+w), rdna4.SImm(24), rdna4.SImm(8))
			a.VCvtF32I32(vT0, rdna4.VReg(vT0))
			a.VCvtF32I32(vT1, rdna4.VReg(vT1))
			a.VCvtF32I32(vT2, rdna4.VReg(vT2))
			a.VCvtF32I32(vT3, rdna4.VReg(vT3))
			a.VMulF32(vT0, rdna4.VReg(vCurD), vT0)
			a.VMulF32(vT1, rdna4.VReg(vCurD), vT1)
			a.VMulF32(vT2, rdna4.VReg(vCurD), vT2)
			a.VMulF32(vT3, rdna4.VReg(vCurD), vT3)
			if dw == 0 {
				a.VCvtPkRtzF16F32(vT4, rdna4.VReg(vT0), vT1)
				a.VCvtPkRtzF16F32(vT5, rdna4.VReg(vT2), vT3)
			} else {
				// Store packed 4x u32 directly into vCurQ[0..3] (already consumed for half==0 -> vCurQ+0..1; for half==1 -> vCurQ+2..3)
				// Wait: vT4, vT5 are at v46..47! Reuse vCurQ[0..3] for 128-bit DSStoreB128!
				a.VCvtPkRtzF16F32(vCurQ+0, rdna4.VReg(vT0), vT1)
				a.VCvtPkRtzF16F32(vCurQ+1, rdna4.VReg(vT2), vT3)
				a.VMovB32(vT0, rdna4.VReg(vT4))
				a.VMovB32(vT1, rdna4.VReg(vT5))
				a.VMovB32(vT2, rdna4.VReg(vCurQ+0))
				a.VMovB32(vT3, rdna4.VReg(vCurQ+1))
				a.DSStoreB128(vSmWrW, vT0, ldsWBase+uint16(half*16))
			}
		}
	}

	// 5c. Pack & store X into smemX (wait ONLY for X while next W's 2 loads stay in flight!)
	a.SAndSaveExecB32(sSaveExec, sTOkMask)
	a.SCBranchExecZ("skip_x_st")
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("x_wait0")
	a.SWaitLoadCnt(2)
	a.SBranch("x_wait_done")
	a.Label("x_wait0")
	a.SWaitLoadCnt(0)
	a.Label("x_wait_done")
	for p := uint32(0); p < 4; p++ {
		a.VCvtPkRtzF16F32(vT0+p, rdna4.VReg(vPongA+p*2), vPongA+p*2+1)
	}
	a.DSStoreB128(vSmWrX, vT0, 0)
	for p := uint32(0); p < 4; p++ {
		a.VCvtPkRtzF16F32(vT0+p, rdna4.VReg(vPingA+p*2), vPingA+p*2+1)
	}
	a.DSStoreB128(vSmWrX, vT0, 16)
	a.Label("skip_x_st")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Wait for all LDS stores & sync waves
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 5d. Ping/pong 2x FP16->F32 WMMAs (32 K-cols/wave x 4 waves = 128 cols) + split barrier!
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

	// Loop if more K-tiles remain
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("k_done")
	a.SWaitLoadCnt(0)
	for i := uint32(0); i < 4; i++ {
		a.VMovB32(vCurQ+i, rdna4.VReg(vPrefQ+i))
	}
	a.VMovB32(vCurD, rdna4.VReg(vPrefD))
	a.SBranch("k_loop")

	// =========================================================================
	// 6. 4-Way Split-K Reduction in LDS[0..3071] & Y Store (Wave 0)
	// =========================================================================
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
	a.DSLoadB128(vPrefQ+0, vT1, 2048)
	a.DSLoadB128(vPrefQ+4, vT1, 2064)
	a.SWaitDSCnt(0)
	for e := uint32(0); e < 8; e++ {
		a.VAddF32(e, rdna4.VReg(e), vPingA+e)
		a.VAddF32(vPongA+e, rdna4.VReg(vPongA+e), vPrefQ+e)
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
		VGPRCount:   48,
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
		panic(fmt.Sprintf("ValidateKernelSpec(MatVecQ8SoA_CoopV4): %v", err))
	}
	return spec
}
