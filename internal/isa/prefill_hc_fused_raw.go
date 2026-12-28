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
// Front 3A 64x336x64 XOR-swizzled upgrade:
//   - 128-B conflict-free XOR-swizzled LDS (physColB = colB ^ ((row & 7) << 4)):
//     ldsA = 64*128 = 8,192 B, ldsB = 336*128 = 43,008 B -> 51,200 B <= 65,536 B (2 WGs/WGP!).
//   - 120 VGPRs (<= 128 -> 12 waves/SIMD!) with SClause(4) batched W loads and XOR-cycled ks=0..3.
//   - 288 WGs at T=18432 (better wave balance than M=128's 144 WGs across 64 WG slots).
func BuildFusedHCDownInjectSingleReadRawSpec() rdna4.KernelSpec {
	const (
		localX    uint32 = 512
		smStrideB uint32 = 128 // 32 u32 = 64 FP16, XOR-swizzled conflict-free!
		ldsA      uint16 = 0
		ldsB      uint16 = 64 * uint16(smStrideB)  // 8,192
		ldsBytes  uint32 = (64 + 336) * smStrideB  // 51,200 B <= 65,536 B (2 WGs/WGP!)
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
		sXor64           = 42 // 64
		sXor96           = 43 // 96
	)

	// VGPR layout (120 VGPRs <= 128 -> 12 waves/SIMD!):
	const (
		vC        = 0  // 0..47 (6 x 8 F32)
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
		vSmRdA0   = 102
		vSmRdA1   = 103
		vSmRdA2   = 104
		vSmRdA3   = 105
		vSmRdB0   = 106
		vSmRdB1   = 107
		vSmRdB2   = 108
		vSmRdB3   = 109
		vXOff     = 110
		vWOff0    = 111
		vWOff5    = 112
		vMOkMask  = 113
		vW5OkMask = 114
		vT0       = 115
		vT1       = 116
		vT2       = 117
		vT3       = 118
		vT4       = 119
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
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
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
	a.SMovB32Lit(sXor64, 64)
	a.SMovB32Lit(sXor96, 96)

	// Zero accumulators vC[0..47]
	for r := uint32(0); r < 48; r++ {
		a.VMovB32(vC+r, rdna4.SImm(0))
	}

	// Loader coordinates: ldRow = lid >> 3 (0..63), ldColB = (lid & 7) * 16 (0..112 = 128 B/row!)
	// XOR swizzle: physColB = ldColB ^ ((ldRow & 7) << 4)
	a.VLshrrevB32(vT0, rdna4.SImm(3), vLid) // ldRow
	a.VAndB32(vT1, rdna4.SImm(7), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1) // ldColB
	a.VAndB32(vT2, rdna4.SImm(7), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.VXorB32(vT2, rdna4.VReg(vT1), vT2)
	a.VLshlAddU32(vSmWr, rdna4.VReg(vT0), rdna4.SImm(7), rdna4.VReg(vT2))

	// X offset & mask (ALL 16 waves load 1 row each -> zero wave divergence!)
	a.VAddNcU32(vT2, sTileMBase, vT0)
	a.VCmpGtU32(sM, vT2)
	a.VCndMaskB32E64(vMOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vMOkMask), vT2)
	a.VMulLoU32(vXOff, rdna4.VReg(vT2), sKBytes)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

	// W offsets: vWOff0 = ldRow*KBytes + ldColB; vWOff5 for rows 320..335 (waves 0..3)
	a.VMulLoU32(vWOff0, rdna4.VReg(vT0), sKBytes)
	a.VAddNcU32(vWOff0, rdna4.VReg(vWOff0), vT1)

	a.VAddNcU32Lit(vT2, 320, vT0) // rW5
	a.VCmpGtU32(sN, vT2)
	a.VCndMaskB32E64(vW5OkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vW5OkMask), vT2)
	a.VMulLoU32(vWOff5, rdna4.VReg(vT2), sKBytes)
	a.VAddNcU32(vWOff5, rdna4.VReg(vWOff5), vT1)

	// WMMA XOR-swizzled LDS read offsets (laneIdx = lane & 15, halfK = ((lane>>4)&1)*16 B)
	a.VAndB32(vT0, rdna4.SImm(15), vLid)
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLid)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	a.VAndB32(vT2, rdna4.SImm(7), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.VXorB32(vT1, rdna4.VReg(vT1), vT2) // col0 = halfK ^ swizR

	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4)) // subM * 16
	a.VAddNcU32(vT2, sTmp0, vT0)
	a.VLshlAddU32(vSmRdA0, rdna4.VReg(vT2), rdna4.SImm(7), rdna4.VReg(vT1))
	a.VXorB32(vSmRdA1, rdna4.SImm(32), vSmRdA0)
	a.VXorB32(vSmRdA2, sXor64, vSmRdA0)
	a.VXorB32(vSmRdA3, sXor96, vSmRdA0)

	a.SMulI32Lit(sTmp0, sSubN, 80) // subN * 80
	a.VAddNcU32(vT2, sTmp0, vT0)
	a.VLshlAddU32(vSmRdB0, rdna4.VReg(vT2), rdna4.SImm(7), rdna4.VReg(vT1))
	a.VAddNcU32Lit(vSmRdB0, uint32(ldsB), vSmRdB0)
	a.VXorB32(vSmRdB1, rdna4.SImm(32), vSmRdB0)
	a.VXorB32(vSmRdB2, sXor64, vSmRdB0)
	a.VXorB32(vSmRdB3, sXor96, vSmRdB0)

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
		a.SAddCoCiU32(sWPtrHi, sWPtrHi, rdna4.SImm(0))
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

	smRdAs := [4]uint32{vSmRdA0, vSmRdA1, vSmRdA2, vSmRdA3}
	smRdBs := [4]uint32{vSmRdB0, vSmRdB1, vSmRdB2, vSmRdB3}

	emitWMMA := func(doSplitBarrier bool, tag string) {
		for kg := uint32(0); kg < 2; kg++ {
			ra0, ra1 := smRdAs[kg*2], smRdAs[kg*2+1]
			rb0, rb1 := smRdBs[kg*2], smRdBs[kg*2+1]
			kTag := fmt.Sprintf("%s_kg%d", tag, kg)
			a.SClause(3)
			a.DSLoadB128(vA0, ra0, 0)
			a.DSLoadB128(vA1, ra1, 0)
			a.DSLoadB128(vB0, rb0, 0)
			a.DSLoadB128(vB1, rb1, 0)
			a.SWaitDSCnt(0)

			for hn := uint32(0); hn < 5; hn++ {
				curB0, curB1 := uint32(vB0), uint32(vB1)
				nxtB0, nxtB1 := uint32(vB2), uint32(vB3)
				if hn&1 == 1 {
					curB0, curB1, nxtB0, nxtB1 = vB2, vB3, vB0, vB1
				}
				if hn < 4 {
					nxtOff := uint16((hn + 1) * 16 * smStrideB)
					a.SClause(1)
					a.DSLoadB128(nxtB0, rb0, nxtOff)
					a.DSLoadB128(nxtB1, rb1, nxtOff)
				} else {
					a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
					a.SCBranchSCC1(kTag + "_skip_pref5")
					a.SClause(1)
					a.DSLoadB128(nxtB0, rb0, uint16(80*smStrideB))
					a.DSLoadB128(nxtB1, rb1, uint16(80*smStrideB))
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
		VGPRCount:   120,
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
// Grid = (D/256 = 10, ceil(T/128), 1), localX = 512 (16 Wave32s = 4M x 4N).
// Uses FusedHCUpMixQuant256PushConst (56 B -> 64 B).
//
// Front 3A 128x256x64 upgrade vs 64x256x64:
//   - M_TILE=128 halves WUp [4*2560, 320] L3 traffic (1.91 GB -> 0.95 GB) and doubles B-tile reuse!
//   - 128-B conflict-free XOR-swizzled LDS (ldsA = 128*128 = 16,384 B, ldsB = 256*128 = 32,768 B,
//     reused in XN stage as 64*512 B = 32,768 B + ldsMax 2,048 B -> 51,200 B <= 65,536 B, STILL 2 WGs/WGP!).
//   - 192 VGPRs (8 waves/SIMD = 32 waves/WGP = 2 WGs/WGP, ZERO occupancy loss!).
//   - Overlapped m=0/m=1 XN GlobalLoadB128NT + horizontally interleaved 4-way sigmoid + zero-LDS VPermLane16 maxAbs.
func BuildFusedHCUpMixQuant256RawSpec(name string, outXAsF16 bool) rdna4.KernelSpec {
	const (
		localX    uint32 = 512
		smStrideB uint32 = 128 // 32 u32 = 64 FP16, XOR-swizzled conflict-free!
		xnStrideB uint32 = 512 // 128 u32 = 256 FP16, exact 64*512 = 32,768 B fits in ldsB!
		ldsA      uint16 = 0
		ldsB      uint16 = 128 * uint16(smStrideB)      // 16,384
		ldsMax    uint16 = ldsB + 256*uint16(smStrideB) // 49,152 (also ldsB + 64*512!)
		ldsBytes  uint32 = uint32(ldsMax) + 128*4*4     // 51,200 B <= 65,536 B (2 WGs/WGP!)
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
		sKNextB            = 24 // 0..512 step 128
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
		sRowLeadMask       = 45 // 0x00010001
		sWRowStrideB       = 46 // 64 * 640 = 40960
		sXor96             = 47 // 96 (for ks XOR cycling 0->1->2->3->0!)
		sPermX4Lo          = 48
		sPermX4Hi          = 49
		sPermX8Lo          = 50
		sPermX8Hi          = 51
	)

	// VGPR layout (EXACTLY 192 VGPRs -> 8 waves/SIMD = 32 waves/WGP = 2 WGs/WGP!):
	const (
		vAccX0   = 0   // 0..31 (m=0)
		vAccX1   = 32  // 32..63 (m=1)
		vC0      = 64  // 64..95 (m=0)
		vC1      = 96  // 96..127 (m=1)
		vA0      = 128 // 128..131 (m=0)
		vA1      = 132 // 132..135 (m=1)
		vB0      = 136 // 136..139
		vB1      = 140 // 140..143
		vPrefW   = 144 // 144..159 (4 x 4 B128 WUp / XN!)
		vPrefLo0 = 160 // 160..163 (m=0; also vXNOff0..3 during XN stage!)
		vPrefLo1 = 164 // 164..167 (m=1; also vXNOff0..3 for m=1 during XN stage!)
		vXN      = 168 // 168..175 (8 VGPRs for DSLoadB32 XN)
		vLid     = 176
		vSmWrAB  = 177
		vLoOff0  = 178
		vLoOff1  = 179
		vMOk0    = 180
		vMOk1    = 181
		vWOff0   = 182
		vSmRdA0  = 183
		vSmRdB0  = 184
		vSmWrXN  = 185
		vSmRdXN  = 186
		vT0      = 187
		vT1      = 188
		vT2      = 189
		vT3      = 190
		vT4      = 191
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
	a.SLshlB32(sTileMBase, sWgM, rdna4.SImm(7)) // wgM * 128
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
	a.SMovB32Lit(sXor96, 96)
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)

	// Zero accX0[0..31] & accX1[0..31]
	for r := uint32(0); r < 64; r++ {
		a.VMovB32(vAccX0+r, rdna4.SImm(0))
	}

	// A/B loader invariants (K_STEP=64 = 128 B/row, XOR-swizzled):
	//   ldRow = lid>>3 (0..63), ldColB = (lid&7)*16 (0..112), physColB = ldColB ^ ((ldRow&7)<<4)
	a.VLshrrevB32(vT0, rdna4.SImm(3), vLid)
	a.VAndB32(vT1, rdna4.SImm(7), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	a.VAndB32(vT2, rdna4.SImm(7), vT0)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.VXorB32(vT2, rdna4.VReg(vT1), vT2)
	a.VLshlAddU32(vSmWrAB, rdna4.VReg(vT0), rdna4.SImm(7), rdna4.VReg(vT2))

	// Lo offsets & masks for m=0 (rows 0..63) and m=1 (rows 64..127)
	a.VAddNcU32(vT2, sTileMBase, vT0)
	a.VCmpGtU32(sT, vT2)
	a.VCndMaskB32E64(vMOk0, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vMOk0), vT2)
	a.VMadU32U24Lit(vLoOff0, rdna4.VReg(vT2), 640, rdna4.VReg(vT1))

	a.VAddNcU32Lit(vT2, 64, vT0)
	a.VAddNcU32(vT2, sTileMBase, vT2)
	a.VCmpGtU32(sT, vT2)
	a.VCndMaskB32E64(vMOk1, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vMOk1), vT2)
	a.VMadU32U24Lit(vLoOff1, rdna4.VReg(vT2), 640, rdna4.VReg(vT1))

	// W base offset (4 passes step sPtrLo by sWRowStrideB = 40960 B!)
	a.VMadU32U24Lit(vWOff0, rdna4.VReg(vT0), 640, rdna4.VReg(vT1))

	// WMMA XOR-swizzled LDS read offsets
	a.VAndB32(vT0, rdna4.SImm(15), vLid) // laneIdx
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLid)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT1) // halfK * 16 B
	a.VAndB32(vT3, rdna4.SImm(7), vT0)
	a.VLshlrevB32(vT3, rdna4.SImm(4), vT3)
	a.VXorB32(vT2, rdna4.VReg(vT2), vT3) // col0 = halfK ^ swizR

	// A read offset (m=0 base; m=1 uses imm=2048 since 16*128=2048 preserves row&7!)
	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(5)) // subM * 32
	a.VAddNcU32(vT3, sTmp0, vT0)
	a.VLshlAddU32(vSmRdA0, rdna4.VReg(vT3), rdna4.SImm(7), rdna4.VReg(vT2))

	// B read offset (hn=0..3 use imm=hn*2048 since 16*128=2048 preserves row&7!)
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6)) // subN * 64
	a.VAddNcU32(vT3, sTmp0, vT0)
	a.VLshlAddU32(vSmRdB0, rdna4.VReg(vT3), rdna4.SImm(7), rdna4.VReg(vT2))
	a.VAddNcU32Lit(vSmRdB0, uint32(ldsB), vSmRdB0)

	// XN staging invariants (64 * 512 B = 32,768 B in ldsB, 0 bank conflicts on DSStoreB128!):
	//   xnLdRow0 = lid >> 5 (0..15), xnLdColB = (lid & 31) * 16 (0..496)
	a.VLshrrevB32(vT2, rdna4.SImm(5), vLid)
	a.VAndB32(vT3, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vT3, rdna4.SImm(4), vT3)
	a.VLshlAddU32(vSmWrXN, rdna4.VReg(vT2), rdna4.SImm(9), rdna4.VReg(vT3))
	a.VAddNcU32Lit(vSmWrXN, uint32(ldsB), vSmWrXN)

	// vSmRdXN = ldsB + ((subM&1)*32 + rmBase)*512 + ((subN*64 + rnLane)>>1)*4 (ms=1 uses imm=16*512=8192!)
	// m=0 loads global rows 0..63 into ldsB (consumed by subM=0,1); m=1 loads global rows 64..127 (consumed by subM=2,3).
	a.SAndB32(sTmp0, sSubM, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(5))
	a.VLshlAddU32(vT1, rdna4.VReg(vT1), rdna4.SImm(3), sTmp0) // (subM&1)*32 + rmBase
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6))
	a.VAddNcU32(vT0, sTmp0, vT0)
	a.VLshrrevB32(vT0, rdna4.SImm(1), vT0)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0) // colPair * 4 B
	a.VLshlAddU32(vSmRdXN, rdna4.VReg(vT1), rdna4.SImm(9), rdna4.VReg(vT0))
	a.VAddNcU32Lit(vSmRdXN, uint32(ldsB), vSmRdXN)

	emitExactDiv := func(vDst, numSrc, vDen, r, errV, q uint32) {
		a.VRcpF32(r, rdna4.VReg(vDen))
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
		a.VMulF32(q, numSrc, r)
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
		a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
	}

	emitPrefetch := func(sKOffB uint32) {
		a.SAddCoU32(sPtrLo, sWBaseLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sWBaseHi, rdna4.SImm(0))
		a.GlobalLoadB128(vPrefW+0, vWOff0, sPtrLo, 0)
		for p := uint32(1); p < 4; p++ {
			a.SAddCoU32(sPtrLo, sPtrLo, sWRowStrideB)
			a.SAddCoCiU32(sPtrHi, sPtrHi, rdna4.SImm(0))
			a.GlobalLoadB128(vPrefW+p*4, vWOff0, sPtrLo, 0)
		}
		a.SAddCoU32(sPtrLo, sLoLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sLoHi, rdna4.SImm(0))
		a.SClause(1)
		a.GlobalLoadB128(vPrefLo0, vLoOff0, sPtrLo, 0)
		a.GlobalLoadB128(vPrefLo1, vLoOff1, sPtrLo, 0)
	}

	emitCommit := func() {
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPrefLo0+i, rdna4.VReg(vMOk0), vPrefLo0+i)
			a.VAndB32(vPrefLo1+i, rdna4.VReg(vMOk1), vPrefLo1+i)
		}
		a.SClause(5)
		a.DSStoreB128(vSmWrAB, vPrefLo0, ldsA)
		a.DSStoreB128(vSmWrAB, vPrefLo1, ldsA+uint16(64*smStrideB))
		a.DSStoreB128(vSmWrAB, vPrefW+0, ldsB)
		a.DSStoreB128(vSmWrAB, vPrefW+4, ldsB+uint16(64*smStrideB))
		a.DSStoreB128(vSmWrAB, vPrefW+8, ldsB+uint16(128*smStrideB))
		a.DSStoreB128(vSmWrAB, vPrefW+12, ldsB+uint16(192*smStrideB))
	}

	emitWMMA := func(doSplitBarrier bool) {
		// Cycle vSmRdA0 / vSmRdB0 through ks = 0, 1, 2, 3 via XOR (32, 96, 32, 96 -> back to ks=0!).
		// Each B DSLoadB128 feeds BOTH m=0 and m=1 WMMAs (halves B LDS traffic!).
		for ks := uint32(0); ks < 4; ks++ {
			a.SClause(2)
			a.DSLoadB128(vA0, vSmRdA0, 0)
			a.DSLoadB128(vA1, vSmRdA0, uint16(16*smStrideB))
			a.DSLoadB128(vB0, vSmRdB0, 0)
			a.SWaitDSCnt(0)
			for hn := uint32(0); hn < 4; hn++ {
				curB, nxtB := uint32(vB0), uint32(vB1)
				if hn&1 == 1 {
					curB, nxtB = vB1, vB0
				}
				if hn < 3 {
					a.DSLoadB128(nxtB, vSmRdB0, uint16((hn+1)*16*smStrideB))
				} else if ks == 3 && doSplitBarrier {
					a.SBarrierSignal()
				}
				a.VWmmaF16F32(vC0+hn*8, vA0, curB, vC0+hn*8)
				a.VWmmaF16F32(vC1+hn*8, vA1, curB, vC1+hn*8)
				if hn < 3 {
					a.SWaitDSCnt(0)
				}
			}
			// Advance XOR mask: ks=0->1 (^32), 1->2 (^96), 2->3 (^32), 3->0 (^96)
			if ks&1 == 0 {
				a.VXorB32(vSmRdA0, rdna4.SImm(32), vSmRdA0)
				a.VXorB32(vSmRdB0, rdna4.SImm(32), vSmRdB0)
			} else {
				a.VXorB32(vSmRdA0, sXor96, vSmRdA0)
				a.VXorB32(vSmRdB0, sXor96, vSmRdB0)
			}
		}
		if doSplitBarrier {
			a.SBarrierWait()
		}
	}

	// Helper: compute 4 XN byte offsets for mTileOff (0 or 64) into vDst[0..3] (uses vT0..vT2)
	emitBuildXNOffs := func(vDst uint32, mTileOff uint32) {
		a.VLshrrevB32(vT0, rdna4.SImm(5), vLid) // xnLdRow0 (0..15)
		a.VAndB32(vT1, rdna4.SImm(31), vLid)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT1) // xnLdColB
		a.SLshlB32(sTmp0, sDBase, rdna4.SImm(1))
		a.VAddNcU32(vT1, sTmp0, vT1) // dBase*2 + xnLdColB
		for rs := uint32(0); rs < 4; rs++ {
			a.VAddNcU32Lit(vT2, mTileOff+rs*16, vT0)
			a.VAddNcU32(vT2, sTileMBase, vT2)
			a.VCmpGtU32(sT, vT2)
			a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT2), rdna4.RegVccLo)
			a.VMulLoU32Lit(vT2, rdna4.VReg(vT2), 20480)
			a.VAddNcU32(vDst+rs, rdna4.VReg(vT2), vT1)
		}
	}

	// Helper: horizontally interleaved 4-way sigmoid + FMA from ldsB into vAccBase (vAccX0 or vAccX1)
	emitMixFromLDS := func(vAccBase, vCBase uint32, rdImmBase uint16, tag string) {
		for hn := uint32(0); hn < 4; hn++ {
			hnOff := rdImmBase + uint16(hn*32)
			a.SClause(7)
			for e := uint32(0); e < 8; e++ {
				a.DSLoadB32(vXN+e, vSmRdXN, hnOff+uint16(e*xnStrideB))
			}
			a.SWaitDSCnt(0)
			for q := uint32(0); q < 2; q++ {
				eBase := q * 4
				for i := uint32(0); i < 4; i++ {
					a.VLshrrevB32(vA0+i, rdna4.SImm(16), vXN+eBase+i)
					a.VCndMaskB32E64(vA0+i, rdna4.VReg(vXN+eBase+i), rdna4.VReg(vA0+i), sOddMask)
					a.VMulF32(vA1+i, sFNegLog2E, vCBase+hn*8+eBase+i)
				}
				for i := uint32(0); i < 4; i++ {
					a.VCvtF32F16E64(vA0+i, rdna4.VReg(vA0+i), false)
					a.VExpF32(vA1+i, rdna4.VReg(vA1+i))
				}
				for i := uint32(0); i < 4; i++ {
					a.VAddF32(vA1+i, rdna4.SFltPos1, vA1+i)
				}
				for i := uint32(0); i < 4; i++ {
					a.VRcpF32(vA1+i, rdna4.VReg(vA1+i))
				}
				for i := uint32(0); i < 4; i++ {
					a.VFmacF32(vAccBase+hn*8+eBase+i, rdna4.VReg(vA0+i), vA1+i)
				}
			}
		}
		_ = tag
	}

	// =========================================================================
	// Stream Loop (c = 0..3): hc_up GEMM (128x256) + overlapped m=0/m=1 XN mix!
	// =========================================================================
	a.SMovB32(sStreamC, rdna4.SImm(0))
	a.Label("stream_loop")

	for r := uint32(0); r < 64; r++ {
		a.VMovB32(vC0+r, rdna4.SImm(0))
	}
	a.SMulI32Lit(sTmp0, sStreamC, 2560)
	a.SAddCoU32(sTmp0, sTmp0, sDBase)
	a.SMovB32Lit(sTmp2, 640)
	a.SMulI32(sTmp1, sTmp0, sTmp2)
	a.SMulHiU32(sTmp2, sTmp0, sTmp2)
	a.SAddCoU32(sWBaseLo, sWUpLo, sTmp1)
	a.SAddCoCiU32(sWBaseHi, sWUpHi, sTmp2)

	a.SMovB32(sKNextB, rdna4.SImm(0))
	emitPrefetch(sKNextB)
	a.SWaitLoadCnt(0)
	emitCommit()
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Only 5 K-tiles total (k = 0, 128, 256, 384, 512 bytes)!
	a.SMovB32Lit(sKNextB, 128)
	a.Label("k_loop")
	emitPrefetch(sKNextB)
	emitWMMA(true)
	a.SWaitLoadCnt(0)
	emitCommit()
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32Lit(sKNextB, sKNextB, 128)
	a.SCmpLtU32Lit(sKNextB, 640)
	a.SCBranchSCC1("k_loop")

	// vPrefLo0/1 are now dead! Build XN offsets for m=0 and m=1, prefetch m=0 overlapped with last WMMA!
	emitBuildXNOffs(vPrefLo0, 0)
	emitBuildXNOffs(vPrefLo1, 64)
	a.SMulI32Lit(sTmp0, sStreamC, 5120)
	a.SAddCoU32(sPtrLo, sXNLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sXNHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefW+0, vPrefLo0+0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+4, vPrefLo0+1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+8, vPrefLo0+2, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+12, vPrefLo0+3, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	emitWMMA(true)

	// Stage m=0 (64 rows) -> ldsB, barrier
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(vSmWrXN, vPrefW+0, 0)
	a.DSStoreB128(vSmWrXN, vPrefW+4, uint16(16*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+8, uint16(32*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+12, uint16(48*xnStrideB))
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Prefetch m=1 XN overlapped with m=0 sigmoid + FMA!
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefW+0, vPrefLo1+0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+4, vPrefLo1+1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+8, vPrefLo1+2, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+12, vPrefLo1+3, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	// Active for subM < 2: mix both ms=0 (vAccX0) and ms=1 (vAccX1) from m=0 global rows 0..63!
	a.SCmpLtU32(sSubM, rdna4.SImm(2))
	a.SCBranchSCC0("skip_mix_m0")
	emitMixFromLDS(vAccX0, vC0, 0, "m0a")
	emitMixFromLDS(vAccX1, vC1, uint16(16*xnStrideB), "m0b")
	a.Label("skip_mix_m0")
	a.SBarrier()

	// Stage m=1 (64 rows: 64..127) -> ldsB, barrier
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(vSmWrXN, vPrefW+0, 0)
	a.DSStoreB128(vSmWrXN, vPrefW+4, uint16(16*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+8, uint16(32*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+12, uint16(48*xnStrideB))
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Active for subM >= 2: mix both ms=0 (vAccX0) and ms=1 (vAccX1) from m=1 global rows 64..127!
	a.SCmpGeU32(sSubM, rdna4.SImm(2))
	a.SCBranchSCC0("skip_mix_m1")
	emitMixFromLDS(vAccX0, vC0, 0, "m1a")
	emitMixFromLDS(vAccX1, vC1, uint16(16*xnStrideB), "m1b")
	a.Label("skip_mix_m1")
	a.SBarrier()

	a.SAddCoU32(sStreamC, sStreamC, rdna4.SImm(1))
	a.SCmpLtU32(sStreamC, rdna4.SImm(4))
	a.SCBranchSCC1("stream_loop")

	// =========================================================================
	// Epilogue: process m=0 (64 rows) then m=1 (64 rows)
	//   Scale accX by 0.25, coalesced XOut (THStoreNT), zero-LDS VPermLane16 maxAbs -> coalesced XS8 + XScale!
	// =========================================================================
	a.VAndB32(vB0+0, rdna4.SImm(31), vLid) // lane (0..31)
	a.VAndB32(vB0+1, rdna4.SImm(15), vB0+0) // rnLane (0..15)
	a.VLshrrevB32(vB0+2, rdna4.SImm(4), vB0+0)
	a.VLshlrevB32(vB0+2, rdna4.SImm(3), vB0+2) // rmBase (0 or 8)

	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6))
	a.SAddCoU32(sTmp0, sDBase, sTmp0)
	a.VAddNcU32(vB1+2, sTmp0, vB0+1) // colD (for hn=0)
	if outXAsF16 {
		a.VLshlrevB32(vB1+3, rdna4.SImm(1), vB1+2)
	} else {
		a.VLshlrevB32(vB1+3, rdna4.SImm(2), vB1+2)
	}

	for ms := uint32(0); ms < 2; ms++ {
		vAccBase := vAccX0 + ms*32
		// rIn128Base = subM*32 + ms*16 + rmBase (0..120)
		a.SLshlB32(sTmp0, sSubM, rdna4.SImm(5))
		if ms == 1 {
			a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(16))
		}
		a.VAddNcU32(vB0+3, sTmp0, vB0+2) // rIn128Base

		// rIn64Base = subM*16 + rmBase (Wait: each m-half has 4*16=64 rows, so row inside 64-row slab is ms-local!)
		// For ldsA staging (64 rows), we map m-half rows 0..63 as: subM*16 + rmBase (0..56)!
		a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4))
		a.VAddNcU32(vXN+7, sTmp0, vB0+2) // rIn64Base (0..56)

		// mTileOff = ms * 64 -> wait: rows are interleaved by subM!
		// subM*32 + ms*16 + rmBase is actual row inside [0..127]!
		// So for flush of m-half `ms`: flush row `rIn64` (0..63) maps to:
		//   subM = rIn64 >> 4, rowInSubM = rIn64 & 15 -> mGlob = sTileMBase + (rIn64>>4)*32 + ms*16 + (rIn64&15)!
		// That's 2 extra shifts and STILL 100% coalesced 512-B/256-B per row!
		// LDS store offset for XOut F16: rIn64Base*512 + (subN*64 + rnLane)*2
		a.SLshlB32(sTmp0, sSubN, rdna4.SImm(7))
		a.VLshlAddU32(vB1+0, rdna4.VReg(vB0+1), rdna4.SImm(1), sTmp0)
		a.VLshlAddU32(vB1+0, rdna4.VReg(vXN+7), rdna4.SImm(9), rdna4.VReg(vB1+0))

		for e := uint32(0); e < 8; e++ {
			a.VAddNcU32(vT2, rdna4.SImm(e), vB0+3) // rIn128
			a.VAddNcU32(vT3, sTileMBase, vT2)      // mGlob
			a.VCmpGtU32(sT, vT3)
			a.SMovB32(sSaveExec2, rdna4.RegVccLo)

			a.VMovB32(vT0, rdna4.SImm(0))
			for hn := uint32(0); hn < 4; hn++ {
				vR := vAccBase + hn*8 + e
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
				a.SAndSaveExecB32(sSaveExec, sEvenMask)
				a.SClause(3)
				for hn := uint32(0); hn < 4; hn++ {
					a.DSStoreB32(vB1+0, vPrefW+hn, uint16(e*512+hn*32))
				}
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			} else {
				a.SAndSaveExecB32(sSaveExec, sSaveExec2)
				a.SCBranchExecZ(fmt.Sprintf("skip_xf32_%d_%d", ms, e))
				a.VMulLoU32Lit(vA0+1, rdna4.VReg(vT3), 10240)
				a.VAddNcU32(vA0+1, rdna4.VReg(vA0+1), vB1+3)
				a.SClause(3)
				for hn := uint32(0); hn < 4; hn++ {
					a.GlobalStoreB32NT(vA0+1, vAccBase+hn*8+e, sXOutLo, int32(hn*64))
				}
				a.Label(fmt.Sprintf("skip_xf32_%d_%d", ms, e))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}

			// Zero-LDS 16-lane maxAbs reduce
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

		if outXAsF16 {
			a.VLshrrevB32(vA0+0, rdna4.SImm(5), vLid) // row0 (0..15)
			a.VAndB32(vA0+1, rdna4.SImm(31), vLid)
			a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1) // colB (0..496)
			a.VLshlAddU32(vA0+2, rdna4.VReg(vA0+0), rdna4.SImm(9), rdna4.VReg(vA0+1))
			a.SClause(3)
			a.DSLoadB128(vPrefW+0, vA0+2, 0)
			a.DSLoadB128(vPrefW+4, vA0+2, 16*512)
			a.DSLoadB128(vPrefW+8, vA0+2, 32*512)
			a.DSLoadB128(vPrefW+12, vA0+2, 48*512)
			a.SWaitDSCnt(0)
			a.SLshlB32(sTmp0, sDBase, rdna4.SImm(1))
			a.VAddNcU32(vA0+3, sTmp0, vA0+1)
			for rs := uint32(0); rs < 4; rs++ {
				// mGlob = sTileMBase + rs*32 + ms*16 + row0 (since rs==subM and row0==rowInSubM!)
				a.VAddNcU32Lit(vT0, rs*32+ms*16, vA0+0)
				a.VAddNcU32(vT0, sTileMBase, vT0)
				a.VCmpGtU32(sT, vT0)
				a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("skip_xflush_%d_%d", ms, rs))
				a.VMulLoU32Lit(vT1, rdna4.VReg(vT0), 5120)
				a.VAddNcU32(vT1, rdna4.VReg(vT1), vA0+3)
				a.GlobalStoreB128Ex(vT1, vPrefW+rs*4, sXOutLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
				a.Label(fmt.Sprintf("skip_xflush_%d_%d", ms, rs))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
			a.SBarrier()
		}

		// Pass 2: DSLoadB128 smemMax -> exact invSc -> stage XS8 in ldsA[0..16384] -> coalesced GlobalStoreB128!
		a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6))
		a.VAddNcU32(vB1+0, sTmp0, vB0+1)
		a.VLshlAddU32(vB1+0, rdna4.VReg(vXN+7), rdna4.SImm(8), rdna4.VReg(vB1+0))

		for e := uint32(0); e < 8; e++ {
			a.VAddNcU32(vT2, rdna4.SImm(e), vB0+3) // rIn128
			a.VLshlrevB32(vT1, rdna4.SImm(4), vT2)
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
			a.SCBranchSCC0(fmt.Sprintf("skip_xsc_%d_%d", ms, e))
			a.SAndB32(sTmp1, sSaveExec2, sRowLeadMask)
			a.SAndSaveExecB32(sSaveExec, sTmp1)
			a.SCBranchExecZ(fmt.Sprintf("skip_xsc2_%d_%d", ms, e))
			a.VMadU32U24Lit(vA0+0, rdna4.VReg(vT3), 10, sBlk256)
			a.VLshlrevB32(vA0+0, rdna4.SImm(2), vA0+0)
			a.GlobalStoreB32(vA0+0, vT1, sXScLo, 0)
			a.Label(fmt.Sprintf("skip_xsc2_%d_%d", ms, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
			a.Label(fmt.Sprintf("skip_xsc_%d_%d", ms, e))

			for hn := uint32(0); hn < 4; hn++ {
				vR := vAccBase + hn*8 + e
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

		// Coalesced 100% 256-B-per-row XS8 flush (row0 = lid >> 4 in 0..31, colB = (lid & 15)*16)
		// Map rIn64 (0..63) -> mGlob = sTileMBase + ((rIn64>>4)*32) + ms*16 + (rIn64&15)
		a.VLshrrevB32(vA0+0, rdna4.SImm(4), vLid) // row0 (0..31)
		a.VAndB32(vA0+1, rdna4.SImm(15), vLid)
		a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1) // colB (0..240)
		a.VLshlAddU32(vA0+2, rdna4.VReg(vA0+0), rdna4.SImm(8), rdna4.VReg(vA0+1))
		a.SClause(1)
		a.DSLoadB128(vPrefW+0, vA0+2, 0)
		a.DSLoadB128(vPrefW+4, vA0+2, 32*256)
		a.SWaitDSCnt(0)
		a.VAddNcU32(vA0+3, sDBase, vA0+1)
		for rs := uint32(0); rs < 2; rs++ {
			a.VAddNcU32Lit(vT2, rs*32, vA0+0)           // rIn64 (0..63)
			a.VLshrrevB32(vT0, rdna4.SImm(4), vT2)     // subM = rIn64 >> 4
			a.VAndB32(vT1, rdna4.SImm(15), vT2)        // rowInSubM = rIn64 & 15
			a.VLshlAddU32(vT0, rdna4.VReg(vT0), rdna4.SImm(5), rdna4.VReg(vT1))
			a.VAddNcU32Lit(vT0, ms*16, vT0)
			a.VAddNcU32(vT0, sTileMBase, vT0)
			a.VCmpGtU32(sT, vT0)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("skip_s8flush_%d_%d", ms, rs))
			a.VMulLoU32Lit(vT1, rdna4.VReg(vT0), 2560)
			a.VAddNcU32(vT1, rdna4.VReg(vT1), vA0+3)
			a.GlobalStoreB128(vT1, vPrefW+rs*4, sXS8Lo, 0)
			a.Label(fmt.Sprintf("skip_s8flush_%d_%d", ms, rs))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		if ms == 0 {
			a.SBarrier() // ensure XS8 flush DSLoadB128s finished before ms==1 writes ldsA!
		}
	}

	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildFusedHCUpMixQuant256RawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   192,
		SGPRCount:   56,
		LDSBytes:    ldsBytes,
		KernargSize: 56,
		MaxWGSize:   localX,
		EnableWGIdY: true,
		WGPModeZero: false, // WGP mode (128 KB LDS -> 2 WGs/WGP = 32 waves/WGP = 8 w/SIMD!)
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
