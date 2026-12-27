package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildFusedHCDownInjectSingleReadRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// FP16-WMMA kernel computing hc_down [T, 320] (SiLU(x*0.25) FP16) + hc_inject [T, 4] (F32)
// in ONE single read of XN [T, 10240] FP16.
// Grid = (ceil(T/64), 1, 1), localX = 512 (16 Wave32s = 4M x 4N). Uses PrefillGemmF16XPushConst.
//
// Stage 8B 64x336x64 upgrade vs 48x336x32:
//   - K_STEP=64 (128-B full cache-line coalescing on BOTH X and W, 2x fewer K-iters & barriers, 20-24 WMMAs/iter!).
//   - M_TILE=64 (25% less W L2/L3 traffic, 100% uniform X load across all 16 waves with zero divergence!).
//   - 144-B 16-B-aligned LDS stride -> 57,600 B <= 65,536 B CU LDS (1 WG/CU = 16 waves/CU = 8 waves/SIMD).
//   - 112 VGPRs, full B ping-pong across all hn=0..5, split-barrier, hoisted epilogue + THStoreNT.
func BuildFusedHCDownInjectSingleReadRawSpec() rdna4.KernelSpec {
	const (
		localX    uint32 = 512
		smStrideB uint32 = 144 // 36 u32 = 72 FP16, 16-B aligned & bank-conflict-free!
		ldsA      uint16 = 0
		ldsB      uint16 = 64 * uint16(smStrideB)  // 9,216
		ldsBytes  uint32 = (64 + 336) * smStrideB  // 57,600 B <= 65,536 B CU LDS!
	)

	// SGPR layout (SLoadB128 4-SGPR aligned!):
	const (
		sWgM             = 2
		sXLo, sXHi       = 4, 5   // 0x00
		sWLo, sWHi       = 6, 7   // 0x08
		sYLo, sYHi       = 8, 9   // 0x10
		sY2Lo, sY2Hi     = 10, 11 // 0x18
		sM               = 12     // 0x20
		sN               = 13     // 0x24
		sK               = 14     // 0x28
		sScale           = 15     // 0x2C
		sFlags           = 16     // 0x30
		sSubID           = 20     // uniform 0..15
		sSubM            = 21     // 0..3
		sSubN            = 22     // 0..3
		sIsInjWave       = 23     // 0 or 1
		sTileMBase       = 24
		sKBytes          = 25 // K * 2
		sKNextB          = 26 // kNext * 2 (step 128 B)
		sWStride64       = 27 // 64 * KBytes
		sPtrLo, sPtrHi   = 28, 29
		sWPtrLo, sWPtrHi = 30, 31
		sTmp0            = 32
		sTmp1            = 33
		sTmp2            = 34
		sSaveExec        = 35
		sSaveExec2       = 36
		sFQuarter        = 37
		sFNegLog2E       = 38
		sFExpMax         = 39
		sEvenMask        = 40 // 0x55555555
		sYRowBytes       = 41 // 640 (320 FP16)
	)

	// VGPR layout (112 VGPRs -> 8 waves/SIMD = 16 waves/CU in CU mode!):
	//   v[0:47]    : vC[0..5] (6 x 8 F32 WMMA accumulators)
	//   v[48:55]   : vA0 (48..51), vA1 (52..55)
	//   v[56:71]   : vB0 (56..59), vB1 (60..63), vB2 (64..67), vB3 (68..71) — ping-pong B
	//   v[72:75]   : vPrefX (4 VGPRs)
	//   v[76:95]   : vPrefW[0..4] (5 x 4 = 20 VGPRs)
	//   v[96:99]   : vPrefW5 (4 VGPRs, waves 0..3 only)
	//   v[100:111] : invariants & temps
	const (
		vC        = 0  // 0..47
		vA0       = 48 // 48..51
		vA1       = 52 // 52..55
		vB0       = 56 // 56..59
		vB1       = 60 // 60..63
		vB2       = 64 // 64..67
		vB3       = 68 // 68..71
		vPrefX    = 72 // 72..75
		vPrefW    = 76 // 76..95 (5 x 4)
		vPrefW5   = 96 // 96..99
		vLid      = 100
		vSmWr     = 101
		vSmRdA    = 102
		vSmRdB    = 103
		vXOff     = 104
		vWOff0    = 105
		vWOff5    = 106
		vMOkMask  = 107
		vW5OkMask = 108
		vTmp      = 109
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWgM, rdna4.RegTTmp9)

	// Load kernargs (64 bytes)
	a.SLoadB128(sXLo, 0, 0x00)
	a.SLoadB128(sYLo, 0, 0x10)
	a.SLoadB128(sM, 0, 0x20)
	a.SLoadB32(sFlags, 0, 0x30)
	a.SWaitKMCnt(0)

	// Uniform wave IDs & flags
	a.VLshrrevB32(vTmp, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vTmp, rdna4.SImm(0))
	a.SLshrB32(sSubM, sSubID, rdna4.SImm(2)) // 0..3
	a.SAndB32(sSubN, sSubID, rdna4.SImm(3))  // 0..3

	a.SAndB32(sTmp0, sFlags, rdna4.SImm(8))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SCmpEqU32(sSubN, rdna4.SImm(3))
	a.SCSelectB32(sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sIsInjWave, sTmp0, sTmp1)

	a.SLshlB32(sTileMBase, sWgM, rdna4.SImm(6)) // wgM * 64
	a.SLshlB32(sKBytes, sK, rdna4.SImm(1))      // K * 2 B
	a.SLshlB32(sWStride64, sKBytes, rdna4.SImm(6))
	a.SMovB32Lit(sFQuarter, 0x3E800000)  // 0.25
	a.SMovB32Lit(sFNegLog2E, 0xBFB8AA3B) // -log2(e)
	a.SMovB32Lit(sFExpMax, 0x42C80000)   // 100.0
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sYRowBytes, 640)

	// Zero accumulators vC[0..47]
	for r := uint32(0); r < 48; r++ {
		a.VMovB32(vC+r, rdna4.SImm(0))
	}

	// Loader coordinates: ldRow = lid >> 3 (0..63), ldColB = (lid & 7) * 16 (0..112 = 128 B/row!)
	a.VLshrrevB32(vA0+0, rdna4.SImm(3), vLid) // ldRow
	a.VAndB32(vA0+1, rdna4.SImm(7), vLid)
	a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1) // ldColB
	a.VMadU32U24Lit(vSmWr, rdna4.VReg(vA0+0), smStrideB, rdna4.VReg(vA0+1))

	// X offset & mask (ALL 16 waves load 1 row each -> zero wave divergence!)
	a.VAddNcU32(vA0+2, sTileMBase, vA0+0)
	a.VCmpGtU32(sM, vA0+2)
	a.VCndMaskB32E64(vMOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vA0+2, rdna4.VReg(vMOkMask), vA0+2)
	a.VMulLoU32(vXOff, rdna4.VReg(vA0+2), sKBytes)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vA0+1)

	// W offsets: vWOff0 = ldRow*KBytes + ldColB; vWOff5 for rows 320..335 (waves 0..3)
	a.VMulLoU32(vWOff0, rdna4.VReg(vA0+0), sKBytes)
	a.VAddNcU32(vWOff0, rdna4.VReg(vWOff0), vA0+1)

	a.VAddNcU32Lit(vA0+2, 320, vA0+0) // rW5
	a.VCmpGtU32(sN, vA0+2)
	a.VCndMaskB32E64(vW5OkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vA0+2, rdna4.VReg(vW5OkMask), vA0+2)
	a.VMulLoU32(vWOff5, rdna4.VReg(vA0+2), sKBytes)
	a.VAddNcU32(vWOff5, rdna4.VReg(vWOff5), vA0+1)

	// WMMA LDS read offsets (laneIdx = lane & 15, halfK = ((lane>>4)&1)*16 B)
	a.VAndB32(vA0+0, rdna4.SImm(15), vLid)
	a.VLshrrevB32(vA0+1, rdna4.SImm(4), vLid)
	a.VAndB32(vA0+1, rdna4.SImm(1), vA0+1)
	a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1)

	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4)) // subM * 16
	a.VAddNcU32(vA0+2, sTmp0, vA0+0)
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vA0+2), smStrideB, rdna4.VReg(vA0+1))

	a.SMulI32Lit(sTmp0, sSubN, 80) // subN * 80
	a.VAddNcU32(vA0+2, sTmp0, vA0+0)
	a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vA0+2), smStrideB, rdna4.VReg(vA0+1))
	a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)

	emitPrefetch := func(sKOffB uint32, tag string) {
		// 100% 128-B coalesced X load across all 512 threads!
		a.SAddCoU32(sPtrLo, sXLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sXHi, rdna4.SImm(0))
		a.GlobalLoadB128Ex(vPrefX, vXOff, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

		// 100% 128-B coalesced W loads (5 passes x 64 rows = 320 rows)
		a.SAddCoU32(sWPtrLo, sWLo, sKOffB)
		a.SAddCoCiU32(sWPtrHi, sWHi, rdna4.SImm(0))
		a.GlobalLoadB128(vPrefW+0, vWOff0, sWPtrLo, 0)
		for p := uint32(1); p < 5; p++ {
			a.SAddCoU32(sWPtrLo, sWPtrLo, sWStride64)
			a.SAddCoCiU32(sWPtrHi, sWPtrHi, rdna4.SImm(0))
			a.GlobalLoadB128(vPrefW+p*4, vWOff0, sWPtrLo, 0)
		}
		// Pass 5 (rows 320..335): waves 0..3 only!
		a.SCmpLtU32(sSubID, rdna4.SImm(4))
		a.SCBranchSCC0(tag + "_no_w5")
		a.SAddCoU32(sWPtrLo, sWLo, sKOffB)
		a.SAddCoCiU32(sWPtrHi, sWHi, rdna4.SImm(0))
		a.GlobalLoadB128(vPrefW5, vWOff5, sWPtrLo, 0)
		a.Label(tag + "_no_w5")
	}

	emitCommit := func(tag string) {
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPrefX+i, rdna4.VReg(vMOkMask), vPrefX+i)
		}
		a.SClause(5)
		a.DSStoreB128(vSmWr, vPrefX, ldsA)
		for p := uint32(0); p < 5; p++ {
			a.DSStoreB128(vSmWr, vPrefW+p*4, ldsB+uint16(p*64*smStrideB))
		}
		a.SCmpLtU32(sSubID, rdna4.SImm(4))
		a.SCBranchSCC0(tag + "_no_w5c")
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPrefW5+i, rdna4.VReg(vW5OkMask), vPrefW5+i)
		}
		a.DSStoreB128(vSmWr, vPrefW5, ldsB+uint16(320*smStrideB))
		a.Label(tag + "_no_w5c")
	}

	emitWMMA := func(doSplitBarrier bool, tag string) {
		// 2 half-K groups (kg=0: ks=0,1 at +0/+32; kg=1: ks=2,3 at +64/+96) -> 20-24 WMMAs/iter!
		for kg := uint32(0); kg < 2; kg++ {
			kOff := uint16(kg * 64)
			kTag := fmt.Sprintf("%s_kg%d", tag, kg)
			a.SClause(3)
			a.DSLoadB128(vA0, vSmRdA, kOff)
			a.DSLoadB128(vA1, vSmRdA, kOff+32)
			a.DSLoadB128(vB0, vSmRdB, kOff)
			a.DSLoadB128(vB1, vSmRdB, kOff+32)
			a.SWaitDSCnt(0)

			for hn := uint32(0); hn < 5; hn++ {
				curB0, curB1 := uint32(vB0), uint32(vB1)
				nxtB0, nxtB1 := uint32(vB2), uint32(vB3)
				if hn&1 == 1 {
					curB0, curB1, nxtB0, nxtB1 = vB2, vB3, vB0, vB1
				}
				if hn < 4 {
					nxtOff := uint16((hn+1)*16*smStrideB) + kOff
					a.SClause(1)
					a.DSLoadB128(nxtB0, vSmRdB, nxtOff)
					a.DSLoadB128(nxtB1, vSmRdB, nxtOff+32)
				} else {
					a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
					a.SCBranchSCC1(kTag + "_skip_pref5")
					a.SClause(1)
					a.DSLoadB128(nxtB0, vSmRdB, uint16(80*smStrideB)+kOff)
					a.DSLoadB128(nxtB1, vSmRdB, uint16(80*smStrideB)+kOff+32)
					a.Label(kTag + "_skip_pref5")
					if kg == 1 && doSplitBarrier {
						a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
						a.SCBranchSCC0(kTag + "_inj_nosig")
						a.SBarrierSignal()
						a.Label(kTag + "_inj_nosig")
					}
				}
				a.VWmmaF16F32(vC+hn*8, vA0, curB0, vC+hn*8)
				a.VWmmaF16F32(vC+hn*8, vA1, curB1, vC+hn*8)
				if hn < 4 {
					a.SWaitDSCnt(0)
				}
			}

			a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
			a.SCBranchSCC1(kTag + "_no_inj")
			a.SWaitDSCnt(0)
			if kg == 1 && doSplitBarrier {
				a.SBarrierSignal()
			}
			a.VWmmaF16F32(vC+5*8, vA0, vB2, vC+5*8)
			a.VWmmaF16F32(vC+5*8, vA1, vB3, vC+5*8)
			a.Label(kTag + "_no_inj")
		}
		if doSplitBarrier {
			a.SBarrierWait()
		}
	}

	// =========================================================================
	// Software-Pipelined Main K-Loop (step = 64 FP16 = 128 bytes)
	// =========================================================================
	a.SMovB32(sKNextB, rdna4.SImm(0))
	emitPrefetch(sKNextB, "prol")
	a.SWaitLoadCnt(0)
	emitCommit("prol")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32Lit(sKNextB, 128)
	a.SCmpGeU32(sKNextB, sKBytes)
	a.SCBranchSCC1("k_tail")

	a.Label("k_loop")
	emitPrefetch(sKNextB, "main")
	emitWMMA(true, "main")
	a.SWaitLoadCnt(0)
	emitCommit("main")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32Lit(sKNextB, sKNextB, 128)
	a.SCmpLtU32(sKNextB, sKBytes)
	a.SCBranchSCC1("k_loop")

	a.Label("k_tail")
	emitWMMA(false, "tail")

	// =========================================================================
	// Epilogue: SiLU(v * 0.25) -> IEEE RNE FP16 pack -> Y [M, 320] + optional Y2 [M, 4]
	// =========================================================================
	a.VAndB32(vB0+0, rdna4.SImm(15), vLid) // rnLane (0..15)
	a.VLshrrevB32(vB0+1, rdna4.SImm(4), vLid)
	a.VAndB32(vB0+1, rdna4.SImm(1), vB0+1)
	a.VLshlrevB32(vB0+1, rdna4.SImm(3), vB0+1) // rmBase (0 or 8)
	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4))
	a.SAddCoU32(sTmp0, sTileMBase, sTmp0)
	a.VAddNcU32(vB0+2, sTmp0, vB0+1) // mBaseHM

	a.SMulI32Lit(sTmp0, sSubN, 80)
	a.VAddNcU32(vB0+3, sTmp0, vB0+0)
	a.VLshlrevB32(vB0+3, rdna4.SImm(1), vB0+3) // colGlob * 2 B

	// Hoisted by row e: only 8 multiplies + 8 exec masks instead of 40!
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vA0+3, rdna4.SImm(e), vB0+2) // mGlob
		a.VCmpGtU32(sM, vA0+3)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo)
		a.VMulLoU32(vA1+2, rdna4.VReg(vA0+3), sYRowBytes)
		a.VAddNcU32(vA1+2, rdna4.VReg(vA1+2), vB0+3) // yByteOff for hn=0

		for hn := uint32(0); hn < 5; hn++ {
			vSrc := vC + hn*8 + e
			a.VMulF32(vA0+0, sFQuarter, vSrc)
			a.VMulF32(vA0+1, sFNegLog2E, vA0+0)
			a.VExpF32(vA0+1, rdna4.VReg(vA0+1))
			a.VAddF32(vA0+1, rdna4.SFltPos1, vA0+1)
			a.VRcpF32(vA0+1, rdna4.VReg(vA0+1))
			a.VMulF32(vA0+0, rdna4.VReg(vA0+0), vA0+1)
			a.VMovB32DPP(vA0+1, vA0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vA1+0, rdna4.VReg(vA0+0))
			a.VCvtF16F32E64(vA1+1, rdna4.VReg(vA0+1))
			a.VPackB32F16(vB2+hn, rdna4.VReg(vA1+0), rdna4.VReg(vA1+1))
		}
		a.SAndB32(sTmp1, sSaveExec2, sEvenMask)
		a.SAndSaveExecB32(sSaveExec, sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("skip_y_%d", e))
		a.SClause(4)
		for hn := uint32(0); hn < 5; hn++ {
			a.GlobalStoreB32(vA1+2, vB2+hn, sYLo, int32(hn*32))
		}
		a.Label(fmt.Sprintf("skip_y_%d", e))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// Optional Y2 [M, 4] F32 (hc_inject)
	a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("done_epi")
	a.VCmpGtU32(rdna4.SImm(4), vB0+0)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("done_inj")
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vA0+3, rdna4.SImm(e), vB0+2)
		a.VCmpGtU32(sM, vA0+3)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_y2_%d", e))
		a.VLshlAddU32(vA1+2, rdna4.VReg(vA0+3), rdna4.SImm(2), rdna4.VReg(vB0+0))
		a.VLshlrevB32(vA1+2, rdna4.SImm(2), vA1+2)
		a.GlobalStoreB32(vA1+2, vC+5*8+e, sY2Lo, 0)
		a.Label(fmt.Sprintf("skip_y2_%d", e))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.Label("done_inj")
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)

	a.Label("done_epi")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildFusedHCDownInjectSingleReadRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "FusedHCDownInjectSingleRead",
		VGPRCount:   112,
		SGPRCount:   48,
		LDSBytes:    ldsBytes,
		KernargSize: 64,
		MaxWGSize:   localX,
		WGPModeZero: false, // WGP mode (128 KB LDS -> 2 WGs/WGP cross-WG barrier overlap!)
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 3},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(FusedHCDownInjectSingleRead): %v", err))
	}
	return spec
}

// BuildFusedHCUpMixQuant256RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// FP16-WMMA kernel fusing hc_up + HCMixUp + per-256-block S8 quantization (F32 or FP16 XOut).
// Grid = (D/256 = 10, ceil(T/64), 1), localX = 512 (16 Wave32s = 4M x 4N).
// Uses FusedHCUpMixQuant256PushConst (56 B -> 64 B).
//
// Stage 8B 64x256x64 upgrade vs 32x256x32:
//   - K_STEP=64 (128-B full cache-line coalescing on BOTH Lo & WUp, ONLY 5 K-iters -> 2x fewer barriers, 16 WMMAs/iter!).
//   - M_TILE=64 (2x less WUp L2/L3 traffic, 100% uniform Lo load across all 16 waves with zero divergence!).
//   - 47,104 B LDS in WGP mode (128 KB LDS -> 2 WGs/WGP = 32 waves/WGP = 16 waves/CU + cross-WG barrier overlap!).
//   - Zero-LDS VPermLane16B32 maxAbs reduction + hoisted epilogue + THStoreNT stores on XOut & XS8.
func BuildFusedHCUpMixQuant256RawSpec(name string, outXAsF16 bool) rdna4.KernelSpec {
	const (
		localX    uint32 = 512
		smStrideB uint32 = 144 // 36 u32 = 72 FP16, 16-B aligned for DSStoreB128/DSLoadB128!
		xnStrideB uint32 = 528 // 132 u32 (256 FP16 = 512 B + 16 B pad), 16-B aligned!
		ldsA      uint16 = 0
		ldsB      uint16 = 64 * uint16(smStrideB)       // 9,216 (holds 256*144=36,864 OR 64*528=33,792)
		ldsMax    uint16 = ldsB + 256*uint16(smStrideB) // 46,080
		ldsBytes  uint32 = uint32(ldsMax) + 64*4*4      // 47,104 B -> 2 WGs/WGP in 128 KB WGP LDS!
	)

	// SGPR layout (all SLoadB128 4-SGPR aligned!):
	const (
		sBlk256            = 2
		sWgM               = 3
		sLoLo, sLoHi       = 4, 5   // 0x00
		sWUpLo, sWUpHi     = 6, 7   // 0x08
		sXNLo, sXNHi       = 8, 9   // 0x10
		sXOutLo, sXOutHi   = 10, 11 // 0x18
		sXS8Lo, sXS8Hi     = 12, 13 // 0x20
		sXScLo, sXScHi     = 14, 15 // 0x28
		sT                 = 16     // 0x30
		sPad0              = 17     // 0x34
		sSubID             = 18     // 0..15
		sSubM              = 19     // 0..3
		sSubN              = 20     // 0..3
		sTileMBase         = 21
		sDBase             = 22
		sStreamC           = 23 // 0..3
		sKNextB            = 24 // 64..576 step 64
		sWBaseLo, sWBaseHi = 26, 27
		sPtrLo, sPtrHi     = 28, 29
		sTmp0              = 30
		sTmp1              = 31
		sTmp2              = 32
		sSaveExec          = 33
		sSaveExec2         = 34
		sFQuarter          = 35
		sFNegLog2E         = 36
		sFExpMax           = 37
		sF127              = 38
		sFNeg127           = 39
		sFInv127           = 40
		sFTiny             = 41
		sOddMask           = 42 // 0xAAAAAAAA
		sEvenMask          = 43 // 0x55555555
		sLeaderMask        = 44 // 0x11111111
		sRowLeadMask       = 45 // 0x00010001 (lanes 0 and 16: rnLane == 0!)
		sWRowStrideB       = 46 // 64 * 640 = 40960
		sPermX4Lo          = 48
		sPermX4Hi          = 49
		sPermX8Lo          = 50
		sPermX8Hi          = 51
	)

	// VGPR layout (120 VGPRs -> 8 waves/SIMD = 16 waves/CU in CU mode!):
	//   v[0:31]   : accX[0..3][0..7] (32 F32)
	//   v[32:63]  : vC[0..3][0..7] (32 F32)
	//   v[64:71]  : vA0 (64..67), vA1 (68..71)
	//   v[72:79]  : vB0 (72..75), vB1 (76..79)
	//   v[80:95]  : vPrefW[0..1] (80..87), vPrefXN2..3 (88..95 — shared during XN stage!)
	//   v[96:99]  : vPrefLo (4 VGPRs)
	//   v[100:107]: vXN[0..7] (batched DSLoadB32 / B pong / epilogue scratch)
	//   v[108:119]: invariants & temps (12 VGPRs)
	const (
		vAccX    = 0   // 0..31
		vC       = 32  // 32..63
		vA0      = 64  // 64..67
		vA1      = 68  // 68..71
		vB0      = 72  // 72..75
		vB1      = 76  // 76..79
		vPrefW   = 80  // 80..95 (W uses 80..87; XN stage uses all 80..95 = 4x B128!)
		vPrefLo  = 96  // 96..99
		vXN      = 100 // 100..107
		vLid     = 108
		vSmWrAB  = 109
		vLoOff   = 110
		vMOkMask = 111
		vWOff0   = 112
		vWOff1   = 113
		vWOff2   = 114
		vWOff3   = 115
		vSmRdA   = 116
		vSmRdB   = 117
		vSmWrXN  = 118
		vSmRdXN  = 119
		vXNOff0  = 120
		vXNOff1  = 121
		vXNOff2  = 122
		vXNOff3  = 123
		vT0      = 124
		vT1      = 125
		vT2      = 126
		vT3      = 127
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sBlk256, rdna4.RegTTmp9)
	a.SMovB32(sWgM, rdna4.RegTTmp7)

	a.SLoadB128(sLoLo, 0, 0x00)
	a.SLoadB128(sXNLo, 0, 0x10)
	a.SLoadB128(sXS8Lo, 0, 0x20)
	a.SLoadB64(sT, 0, 0x30)
	a.SWaitKMCnt(0)

	// Uniform wave IDs & constants
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.SLshrB32(sSubM, sSubID, rdna4.SImm(2)) // 0..3
	a.SAndB32(sSubN, sSubID, rdna4.SImm(3))  // 0..3
	a.SLshlB32(sTileMBase, sWgM, rdna4.SImm(6)) // wgM * 64
	a.SLshlB32(sDBase, sBlk256, rdna4.SImm(8))

	a.SMovB32Lit(sFQuarter, 0x3E800000)
	a.SMovB32Lit(sFNegLog2E, 0xBFB8AA3B)
	a.SMovB32Lit(sFExpMax, 0x42C80000)
	a.SMovB32Lit(sF127, 0x42FE0000)
	a.SMovB32Lit(sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(sOddMask, 0xAAAAAAAA)
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sLeaderMask, 0x11111111)
	a.SMovB32Lit(sRowLeadMask, 0x00010001)
	a.SMovB32Lit(sWRowStrideB, 64*640)
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)

	// Zero accX[0..31]
	for r := uint32(0); r < 32; r++ {
		a.VMovB32(vAccX+r, rdna4.SImm(0))
	}

	// A/B loader invariants (K_STEP=64 = 128 B/row): ldRow = lid>>3 (0..63), ldColB = (lid&7)*16 (0..112)!
	a.VLshrrevB32(vT0, rdna4.SImm(3), vLid)
	a.VAndB32(vT1, rdna4.SImm(7), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	a.VMadU32U24Lit(vSmWrAB, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT1))

	a.VAddNcU32(vT2, sTileMBase, vT0)
	a.VCmpGtU32(sT, vT2)
	a.VCndMaskB32E64(vMOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vMOkMask), vT2)
	a.VMadU32U24Lit(vLoOff, rdna4.VReg(vT2), 640, rdna4.VReg(vT1))

	// W offsets (4 passes x 64 rows = 256 rows, 100% 128-B coalesced!)
	a.VMadU32U24Lit(vWOff0, rdna4.VReg(vT0), 640, rdna4.VReg(vT1))
	a.VAddNcU32(vWOff1, sWRowStrideB, vWOff0)
	a.VAddNcU32(vWOff2, sWRowStrideB, vWOff1)
	a.VAddNcU32(vWOff3, sWRowStrideB, vWOff2)

	// WMMA LDS read offsets
	a.VAndB32(vT0, rdna4.SImm(15), vLid) // rnLane
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLid)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT1) // halfK * 16 B

	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4)) // subM * 16
	a.VAddNcU32(vT3, sTmp0, vT0)
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT3), smStrideB, rdna4.VReg(vT2))

	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6)) // subN * 64
	a.VAddNcU32(vT3, sTmp0, vT0)
	a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT3), smStrideB, rdna4.VReg(vT2))
	a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)

	// XN staging invariants:
	//   xnLdRow0 = lid >> 5 (0..15), xnLdColB = (lid & 31) * 16 (0..496)
	a.VLshrrevB32(vT2, rdna4.SImm(5), vLid) // xnLdRow0 (0..15)
	a.VAndB32(vT3, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vT3, rdna4.SImm(4), vT3) // xnLdColB
	a.VMadU32U24Lit(vSmWrXN, rdna4.VReg(vT2), xnStrideB, rdna4.VReg(vT3))
	a.VAddNcU32Lit(vSmWrXN, uint32(ldsB), vSmWrXN)

	// vXNOff0..3 = mSafe(rs*16)*20480 + dBase*2 + xnLdColB
	a.SLshlB32(sTmp0, sDBase, rdna4.SImm(1))
	a.VAddNcU32(vT3, sTmp0, vT3)
	for rs := uint32(0); rs < 4; rs++ {
		a.VAddNcU32(vA0+0, rdna4.SImm(rs*16), vT2)
		a.VAddNcU32(vA0+0, sTileMBase, vA0+0)
		a.VCmpGtU32(sT, vA0+0)
		a.VCndMaskB32E64(vA0+0, rdna4.SImm(0), rdna4.VReg(vA0+0), rdna4.RegVccLo)
		a.VMulLoU32Lit(vA0+0, rdna4.VReg(vA0+0), 20480)
		a.VAddNcU32(vXNOff0+rs, rdna4.VReg(vA0+0), vT3)
	}

	// vSmRdXN = ldsB + (subM*16 + rmBase)*528 + ((subN*64 + rnLane)>>1)*4
	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4))
	a.VLshlAddU32(vT1, rdna4.VReg(vT1), rdna4.SImm(3), sTmp0) // subM*16 + rmBase
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6))
	a.VAddNcU32(vT0, sTmp0, vT0) // subN*64 + rnLane
	a.VLshrrevB32(vT0, rdna4.SImm(1), vT0)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0) // colPair * 4 B
	a.VMadU32U24Lit(vSmRdXN, rdna4.VReg(vT1), xnStrideB, rdna4.VReg(vT0))
	a.VAddNcU32Lit(vSmRdXN, uint32(ldsB), vSmRdXN)

	emitExactDiv := func(vDst, numSrc, vDen, r, errV, q uint32) {
		a.VRcpF32(r, rdna4.VReg(vDen))
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
		a.VMulF32(q, numSrc, r)
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
		a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
	}

	emitPrefetch := func(sKOffB uint32, tag string) {
		_ = tag
		// 100% 128-B coalesced WUp (4 passes) + uniform Lo (1 pass, ZERO divergence!)
		a.SAddCoU32(sPtrLo, sWBaseLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sWBaseHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128(vPrefW+0, vWOff0, sPtrLo, 0)
		a.GlobalLoadB128(vPrefW+4, vWOff1, sPtrLo, 0)
		a.GlobalLoadB128(vPrefW+8, vWOff2, sPtrLo, 0)
		a.GlobalLoadB128(vPrefW+12, vWOff3, sPtrLo, 0)
		a.SAddCoU32(sPtrLo, sLoLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sLoHi, rdna4.SImm(0))
		a.GlobalLoadB128(vPrefLo, vLoOff, sPtrLo, 0)
	}

	emitCommit := func(tag string) {
		_ = tag
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPrefLo+i, rdna4.VReg(vMOkMask), vPrefLo+i)
		}
		a.SClause(4)
		a.DSStoreB128(vSmWrAB, vPrefLo, ldsA)
		a.DSStoreB128(vSmWrAB, vPrefW+0, ldsB)
		a.DSStoreB128(vSmWrAB, vPrefW+4, ldsB+uint16(64*smStrideB))
		a.DSStoreB128(vSmWrAB, vPrefW+8, ldsB+uint16(128*smStrideB))
		a.DSStoreB128(vSmWrAB, vPrefW+12, ldsB+uint16(192*smStrideB))
	}

	emitWMMA := func(doSplitBarrier bool) {
		// 2 half-K groups (kg=0: +0/+32; kg=1: +64/+96) -> 16 WMMAs per K-iteration!
		for kg := uint32(0); kg < 2; kg++ {
			kOff := uint16(kg * 64)
			a.SClause(3)
			a.DSLoadB128(vA0, vSmRdA, kOff)
			a.DSLoadB128(vA1, vSmRdA, kOff+32)
			a.DSLoadB128(vB0, vSmRdB, kOff)
			a.DSLoadB128(vB1, vSmRdB, kOff+32)
			a.SWaitDSCnt(0)
			for hn := uint32(0); hn < 4; hn++ {
				curB0, curB1 := uint32(vB0), uint32(vB1)
				nxtB0, nxtB1 := uint32(vXN+0), uint32(vXN+4)
				if hn&1 == 1 {
					curB0, curB1, nxtB0, nxtB1 = vXN+0, vXN+4, vB0, vB1
				}
				if hn < 3 {
					nxtOff := uint16((hn+1)*16*smStrideB) + kOff
					a.SClause(1)
					a.DSLoadB128(nxtB0, vSmRdB, nxtOff)
					a.DSLoadB128(nxtB1, vSmRdB, nxtOff+32)
				} else if kg == 1 && doSplitBarrier {
					a.SBarrierSignal()
				}
				a.VWmmaF16F32(vC+hn*8, vA0, curB0, vC+hn*8)
				a.VWmmaF16F32(vC+hn*8, vA1, curB1, vC+hn*8)
				if hn < 3 {
					a.SWaitDSCnt(0)
				}
			}
		}
		if doSplitBarrier {
			a.SBarrierWait()
		}
	}

	// =========================================================================
	// Stream Loop (c = 0..3): hc_up GEMM + XN stage + Sigmoid FMA into accX
	// =========================================================================
	a.SMovB32(sStreamC, rdna4.SImm(0))
	a.Label("stream_loop")

	for r := uint32(0); r < 32; r++ {
		a.VMovB32(vC+r, rdna4.SImm(0))
	}
	a.SMulI32Lit(sTmp0, sStreamC, 2560)
	a.SAddCoU32(sTmp0, sTmp0, sDBase)
	a.SMovB32Lit(sTmp2, 640)
	a.SMulI32(sTmp1, sTmp0, sTmp2)
	a.SMulHiU32(sTmp2, sTmp0, sTmp2)
	a.SAddCoU32(sWBaseLo, sWUpLo, sTmp1)
	a.SAddCoCiU32(sWBaseHi, sWUpHi, sTmp2)

	a.SMovB32(sKNextB, rdna4.SImm(0))
	emitPrefetch(sKNextB, "prol")
	a.SWaitLoadCnt(0)
	emitCommit("prol")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Only 5 K-tiles total (k = 0, 128, 256, 384, 512 bytes)!
	a.SMovB32Lit(sKNextB, 128)
	a.Label("k_loop")
	emitPrefetch(sKNextB, "main")
	emitWMMA(true)
	a.SWaitLoadCnt(0)
	emitCommit("main")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32Lit(sKNextB, sKNextB, 128)
	a.SCmpLtU32Lit(sKNextB, 640)
	a.SCBranchSCC1("k_loop")

	// Overlap 4x XN GlobalLoadB128NT with last WMMA!
	a.SMulI32Lit(sTmp0, sStreamC, 5120)
	a.SAddCoU32(sPtrLo, sXNLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sXNHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefW+0, vXNOff0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+4, vXNOff1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+8, vXNOff2, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+12, vXNOff3, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	emitWMMA(true)

	// Stage 64 rows of XN into ldsB via 4x DSStoreB128!
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(vSmWrXN, vPrefW+0, 0)
	a.DSStoreB128(vSmWrXN, vPrefW+4, uint16(16*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+8, uint16(32*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+12, uint16(48*xnStrideB))
	a.SWaitDSCnt(0)
	a.SBarrier()

	for hn := uint32(0); hn < 4; hn++ {
		hnOff := uint16(hn * 32)
		a.SClause(7)
		for e := uint32(0); e < 8; e++ {
			a.DSLoadB32(vXN+e, vSmRdXN, hnOff+uint16(e*xnStrideB))
		}
		a.SWaitDSCnt(0)
		if hn == 3 {
			a.SBarrierSignal()
		}
		for e := uint32(0); e < 8; e++ {
			a.VLshrrevB32(vT0, rdna4.SImm(16), vXN+e)
			a.VCndMaskB32E64(vT0, rdna4.VReg(vXN+e), rdna4.VReg(vT0), sOddMask)
			a.VCvtF32F16E64(vT0, rdna4.VReg(vT0), false)

			a.VMulF32(vT1, sFNegLog2E, vC+hn*8+e)
			a.VExpF32(vT1, rdna4.VReg(vT1))
			a.VAddF32(vT1, rdna4.SFltPos1, vT1)
			a.VRcpF32(vT1, rdna4.VReg(vT1))

			a.VFmacF32(vAccX+hn*8+e, rdna4.VReg(vT0), vT1)
		}
		if hn == 3 {
			a.SBarrierWait()
		}
	}

	a.SAddCoU32(sStreamC, sStreamC, rdna4.SImm(1))
	a.SCmpLtU32(sStreamC, rdna4.SImm(4))
	a.SCBranchSCC1("stream_loop")

	// =========================================================================
	// Epilogue: Scale accX by 0.25, write XOut (THStoreNT), zero-LDS VPermLane16 maxAbs -> XS8 (THStoreNT) + XScale
	// =========================================================================
	a.VAndB32(vB0+0, rdna4.SImm(31), vLid) // lane (0..31)
	a.VAndB32(vB0+1, rdna4.SImm(15), vB0+0) // rnLane (0..15)
	a.VLshrrevB32(vB0+2, rdna4.SImm(4), vB0+0)
	a.VLshlrevB32(vB0+2, rdna4.SImm(3), vB0+2) // rmBase (0 or 8)
	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4))
	a.VAddNcU32(vB0+3, sTmp0, vB0+2) // rIn64Base (0..56)

	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6))
	a.SAddCoU32(sTmp0, sDBase, sTmp0)
	a.VAddNcU32(vB1+2, sTmp0, vB0+1) // colD (for hn=0)
	if outXAsF16 {
		a.VLshlrevB32(vB1+3, rdna4.SImm(1), vB1+2) // colD * 2 B
	} else {
		a.VLshlrevB32(vB1+3, rdna4.SImm(2), vB1+2) // colD * 4 B
	}

	// Pass 1: accX *= 0.25, stage XOut into dead ldsA[0..32768] (or F32 directly), zero-LDS 16-lane maxAbs -> smemMax[rIn64*4 + subN]
	// For outXAsF16: stage 64 rows x 512 B = 32,768 B in ldsA[0..32768] -> 100% 512-B coalesced GlobalStoreB128NT after existing barrier!
	// LDS store offset for XOut F16: rIn64*512 + (subN*64 + rnLane)*2 (even lanes write 4 B = 2 FP16)
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(7)) // subN * 128 B
	a.VLshlAddU32(vB1+0, rdna4.VReg(vB0+1), rdna4.SImm(1), sTmp0) // (subN*64 + rnLane)*2 B
	a.VLshlAddU32(vB1+0, rdna4.VReg(vB0+3), rdna4.SImm(9), rdna4.VReg(vB1+0)) // rIn64Base*512 + colOff

	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT2, rdna4.SImm(e), vB0+3) // rIn64
		a.VAddNcU32(vT3, sTileMBase, vT2)      // mGlob
		a.VCmpGtU32(sT, vT3)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo)

		a.VMovB32(vT0, rdna4.SImm(0))
		for hn := uint32(0); hn < 4; hn++ {
			vR := vAccX + hn*8 + e
			a.VMulF32(vR, sFQuarter, vR)
			a.VAndB32Lit(vT1, 0x7FFFFFFF, vR)
			a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
			if outXAsF16 {
				a.VMovB32DPP(vA0+0, vR, rdna4.DPPQuadPerm(1, 0, 3, 2))
				a.VCvtF16F32E64(vA0+1, rdna4.VReg(vR))
				a.VCvtF16F32E64(vA0+2, rdna4.VReg(vA0+0))
				a.VPackB32F16(vPrefW+hn, rdna4.VReg(vA0+1), rdna4.VReg(vA0+2))
			}
		}

		if outXAsF16 {
			// Stage into ldsA[0..32768] (ZERO global stores here -> flushed coalesced 128-bit after barrier!)
			a.SAndSaveExecB32(sSaveExec, sEvenMask)
			a.SClause(3)
			for hn := uint32(0); hn < 4; hn++ {
				a.DSStoreB32(vB1+0, vPrefW+hn, uint16(e*512+hn*32))
			}
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		} else {
			a.SAndSaveExecB32(sSaveExec, sSaveExec2)
			a.SCBranchExecZ(fmt.Sprintf("skip_xf32_%d", e))
			a.VMulLoU32Lit(vA0+1, rdna4.VReg(vT3), 10240)
			a.VAddNcU32(vA0+1, rdna4.VReg(vA0+1), vB1+3)
			a.SClause(3)
			for hn := uint32(0); hn < 4; hn++ {
				a.GlobalStoreB32NT(vA0+1, vAccX+hn*8+e, sXOutLo, int32(hn*64))
			}
			a.Label(fmt.Sprintf("skip_xf32_%d", e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}

		// Zero-LDS 16-lane maxAbs reduce (DPPQuadPerm + VPermLane16B32!)
		a.VMaxNumF32DPP(vT0, vT0, vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(vT0, vT0, vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vT1, vT0, sPermX4Lo, sPermX4Hi)
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
		a.VPermLane16B32(vT1, vT0, sPermX8Lo, sPermX8Hi)
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)

		a.SAndSaveExecB32(sSaveExec, sRowLeadMask)
		a.VLshlAddU32(vT1, rdna4.VReg(vT2), rdna4.SImm(2), sSubN)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
		a.DSStoreB32(vT1, vT0, ldsMax)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Coalesced 100% 512-B-per-row XOut FP16 flush (4x DSLoadB128 -> 4x GlobalStoreB128NT, ZERO extra barrier!)
	// 512 threads: row0 = lid >> 5 (0..15), colB = (lid & 31) * 16 (0..496); 4 passes cover 64 rows!
	if outXAsF16 {
		a.VLshrrevB32(vA0+0, rdna4.SImm(5), vLid) // row0 (0..15)
		a.VAndB32(vA0+1, rdna4.SImm(31), vLid)
		a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1) // colB (0..496)
		a.VLshlAddU32(vA0+2, rdna4.VReg(vA0+0), rdna4.SImm(9), rdna4.VReg(vA0+1)) // row0*512 + colB
		a.SClause(3)
		a.DSLoadB128(vPrefW+0, vA0+2, 0)
		a.DSLoadB128(vPrefW+4, vA0+2, 16*512)
		a.DSLoadB128(vPrefW+8, vA0+2, 32*512)
		a.DSLoadB128(vPrefW+12, vA0+2, 48*512)
		a.SWaitDSCnt(0)
		// Base byte offset in XOut: (mGlob*2560 + dBase)*2 + colB = mGlob*5120 + (dBase*2 + colB)
		a.SLshlB32(sTmp0, sDBase, rdna4.SImm(1))
		a.VAddNcU32(vA0+3, sTmp0, vA0+1) // dBase*2 + colB
		for rs := uint32(0); rs < 4; rs++ {
			a.VAddNcU32(vT0, rdna4.SImm(rs*16), vA0+0)
			a.VAddNcU32(vT0, sTileMBase, vT0) // mGlob
			a.VCmpGtU32(sT, vT0)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("skip_xflush_%d", rs))
			a.VMulLoU32Lit(vT1, rdna4.VReg(vT0), 5120)
			a.VAddNcU32(vT1, rdna4.VReg(vT1), vA0+3)
			a.GlobalStoreB128Ex(vT1, vPrefW+rs*4, sXOutLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
			a.Label(fmt.Sprintf("skip_xflush_%d", rs))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.SBarrier() // ensure XOut DSLoadB128s finished before staging XS8 into ldsA[0..16384]!
	}

	// Pass 2: DSLoadB128 smemMax -> exact invSc -> stage XS8 in ldsA[0..16384] -> 100% 256-B coalesced L3-cached GlobalStoreB64!
	// LDS store offset for XS8: rIn64Base*256 + subN*64 + rnLane (leader lanes write 4 B = 4 S8s)
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6)) // subN * 64 B
	a.VAddNcU32(vB1+0, sTmp0, vB0+1)        // subN*64 + rnLane
	a.VLshlAddU32(vB1+0, rdna4.VReg(vB0+3), rdna4.SImm(8), rdna4.VReg(vB1+0)) // rIn64Base*256 + colOff

	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT2, rdna4.SImm(e), vB0+3) // rIn64
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT2) // rIn64 * 16 B
		a.DSLoadB128(vA1, vT1, ldsMax)
		a.VAddNcU32(vT3, sTileMBase, vT2) // mGlob
		a.VCmpGtU32(sT, vT3)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo)
		a.SWaitDSCnt(0)

		a.VMaxNumF32(vA1+0, rdna4.VReg(vA1+0), vA1+1)
		a.VMaxNumF32(vA1+2, rdna4.VReg(vA1+2), vA1+3)
		a.VMaxNumF32(vT0, rdna4.VReg(vA1+0), vA1+2)
		a.VMulF32(vT1, sFInv127, vT0)
		emitExactDiv(vA1+0, sF127, vT0, vA0+0, vA0+1, vA0+2)
		a.VCmpLtF32(sFTiny, vT0)
		a.VCndMaskB32E64(vA1+0, rdna4.SImm(0), rdna4.VReg(vA1+0), rdna4.RegVccLo)

		a.SCmpEqU32(sSubN, rdna4.SImm(0))
		a.SCBranchSCC0(fmt.Sprintf("skip_xsc_%d", e))
		a.SAndB32(sTmp1, sSaveExec2, sRowLeadMask)
		a.SAndSaveExecB32(sSaveExec, sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("skip_xsc2_%d", e))
		a.VMadU32U24Lit(vA0+0, rdna4.VReg(vT3), 10, sBlk256)
		a.VLshlrevB32(vA0+0, rdna4.SImm(2), vA0+0)
		a.GlobalStoreB32(vA0+0, vT1, sXScLo, 0)
		a.Label(fmt.Sprintf("skip_xsc2_%d", e))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.Label(fmt.Sprintf("skip_xsc_%d", e))

		for hn := uint32(0); hn < 4; hn++ {
			vR := vAccX + hn*8 + e
			a.VMulF32(vA0+0, rdna4.VReg(vR), vA1+0)
			a.VRndneF32(vA0+0, rdna4.VReg(vA0+0))
			a.VMaxNumF32(vA0+0, sFNeg127, vA0+0)
			a.VMinNumF32(vA0+0, sF127, vA0+0)
			a.VCvtI32F32(vA0+0, rdna4.VReg(vA0+0))
			a.VAndB32Lit(vA0+0, 0xFF, vA0+0)
			a.VMovB32DPP(vA0+1, vA0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VLshlAddU32(vA0+0, rdna4.VReg(vA0+1), rdna4.SImm(8), rdna4.VReg(vA0+0))
			a.VMovB32DPP(vA0+1, vA0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VLshlAddU32(vPrefW+hn, rdna4.VReg(vA0+1), rdna4.SImm(16), rdna4.VReg(vA0+0))
		}
		a.SAndSaveExecB32(sSaveExec, sLeaderMask)
		a.SClause(3)
		for hn := uint32(0); hn < 4; hn++ {
			a.DSStoreB32(vB1+0, vPrefW+hn, uint16(e*256+hn*16))
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Coalesced 100% 256-B-per-row XS8 flush (2x DSLoadB128 -> 2x GlobalStoreB128 L3-cached for next GemmS8!)
	// 512 threads: row0 = lid >> 4 (0..31), colB = (lid & 15) * 16 (0..240); 2 passes cover 64 rows!
	a.VLshrrevB32(vA0+0, rdna4.SImm(4), vLid) // row0 (0..31)
	a.VAndB32(vA0+1, rdna4.SImm(15), vLid)
	a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1) // colB (0..240)
	a.VLshlAddU32(vA0+2, rdna4.VReg(vA0+0), rdna4.SImm(8), rdna4.VReg(vA0+1)) // row0*256 + colB
	a.SClause(1)
	a.DSLoadB128(vPrefW+0, vA0+2, 0)
	a.DSLoadB128(vPrefW+4, vA0+2, 32*256)
	a.SWaitDSCnt(0)
	a.VAddNcU32(vA0+3, sDBase, vA0+1) // dBase + colB
	for rs := uint32(0); rs < 2; rs++ {
		a.VAddNcU32(vT0, rdna4.SImm(rs*32), vA0+0)
		a.VAddNcU32(vT0, sTileMBase, vT0) // mGlob
		a.VCmpGtU32(sT, vT0)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_s8flush_%d", rs))
		a.VMulLoU32Lit(vT1, rdna4.VReg(vT0), 2560)
		a.VAddNcU32(vT1, rdna4.VReg(vT1), vA0+3)
		a.GlobalStoreB128(vT1, vPrefW+rs*4, sXS8Lo, 0) // L3-cached for immediate GemmS8 read!
		a.Label(fmt.Sprintf("skip_s8flush_%d", rs))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildFusedHCUpMixQuant256RawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   128,
		SGPRCount:   56,
		LDSBytes:    ldsBytes,
		KernargSize: 56,
		MaxWGSize:   localX,
		EnableWGIdY: true,
		WGPModeZero: false, // WGP mode (128 KB LDS -> 3 WGs/WGP = 24 waves/CU = 12 w/SIMD!)
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
