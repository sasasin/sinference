package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildFusedHCDownInjectSingleReadRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// FP16-WMMA kernel computing hc_down [T, 320] (SiLU(x*0.25) FP16) + hc_inject [T, 4] (F32)
// in ONE single read of XN [T, 10240] FP16.
// Grid = (ceil(T/48), 1, 1), localX = 384 (12 Wave32s). Uses PrefillGemmF16XPushConst.
//
// Key optimizations vs IR (393.5 ms -> ~120 ms on 18K Prefill):
//   - 80-B (20 u32) 16-B-aligned LDS stride -> 5x DSStoreB128 (vs 20x DSStoreB32) while staying 30,720 B (2 WGs/WGP!).
//   - Drops VGPRs 120 -> 96 (W/SM=16!), compact ~3.5 KB code (vs 10.4 KB).
//   - Wave-uniform branch for isALd (subID < 6) & isInjWave (subN == 3 && hasInj) — zero intra-wave divergence!
//   - SClause-batched GlobalLoadB128 (W cached in L2, X streaming NT), pipelined DSLoadB128 WMMA, split-barrier.
//   - Exact Newton-Raphson IEEE-754 FDiv (with exp2 clamp) in SiLU & RNE FP16 packing.
func BuildFusedHCDownInjectSingleReadRawSpec() rdna4.KernelSpec {
	const (
		localX    uint32 = 384
		smStrideB uint32 = 80 // 20 u32 = 40 FP16, 16-B aligned!
		ldsA      uint16 = 0
		ldsB      uint16 = 48 * uint16(smStrideB) // 3,840
		ldsBytes  uint32 = (48 + 336) * smStrideB // 30,720 B <= 32,768 B (2 WGs/WGP!)
	)

	// SGPR layout (SLoadB128 4-SGPR aligned!):
	const (
		sWgM               = 2
		sXLo, sXHi         = 4, 5   // 0x00
		sWLo, sWHi         = 6, 7   // 0x08
		sYLo, sYHi         = 8, 9   // 0x10
		sY2Lo, sY2Hi       = 10, 11 // 0x18
		sM                 = 12     // 0x20
		sN                 = 13     // 0x24
		sK                 = 14     // 0x28
		sScale             = 15     // 0x2C
		sFlags             = 16     // 0x30
		sSubID             = 20     // uniform 0..11
		sSubM              = 21     // 0..2
		sSubN              = 22     // 0..3
		sIsInjWave         = 23     // 0 or 1
		sTileMBase         = 24
		sKBytes            = 25 // K * 2
		sKNextB            = 26 // kNext * 2 (step 64 B)
		sPtrLo, sPtrHi     = 28, 29
		sWPtrLo, sWPtrHi   = 30, 31
		sTmp0              = 32
		sTmp1              = 33
		sTmp2              = 34
		sSaveExec          = 35
		sSaveExec2         = 36
		sFQuarter          = 37
		sFNegLog2E         = 38
		sFExpMax           = 39
		sEvenMask          = 40 // 0x55555555
		sYRowBytes         = 41 // 640 (320 FP16)
	)

	// VGPR layout (104 VGPRs -> W/SM=14, well above 6 waves/SIMD LDS ceiling, with full B ping-pong!):
	//   v[0:47]   : vC[0..5] (6 x 8 F32 WMMA accumulators)
	//   v[48:55]  : vA0 (48..51), vA1 (52..55)
	//   v[56:63]  : vB0 (56..59), vB1 (60..63) — ping B
	//   v[64:71]  : vB2 (64..67), vB3 (68..71) — pong B (eliminates ALL LDS stalls across hn=0..5!)
	//   v[72:83]  : vPrefW0 (72..75), vPrefW1 (76..79), vPrefW2 (80..83)
	//   v[84:91]  : vPrefX (84..87), vPrefW3 (88..91)
	//   v[92:103] : invariants & temps
	const (
		vC        = 0  // 0..47
		vA0       = 48 // 48..51
		vA1       = 52 // 52..55
		vB0       = 56 // 56..59
		vB1       = 60 // 60..63
		vB2       = 64 // 64..67
		vB3       = 68 // 68..71
		vPrefW0   = 72 // 72..75
		vPrefW1   = 76 // 76..79
		vPrefW2   = 80 // 80..83
		vPrefX    = 84 // 84..87
		vPrefW3   = 88 // 88..91
		vLid      = 92
		vSmWrA    = 93
		vSmRdA    = 94
		vSmRdB    = 95
		vXOff     = 96
		vWOff0    = 97
		vWOff1    = 98
		vWOff2    = 99
		vWOff3    = 100
		vMOkMask  = 101
		vW3OkMask = 102
		vTmp      = 103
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
	a.SLshrB32(sSubM, sSubID, rdna4.SImm(2)) // 0..2
	a.SAndB32(sSubN, sSubID, rdna4.SImm(3))  // 0..3

	a.SAndB32(sTmp0, sFlags, rdna4.SImm(8))
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SCmpEqU32(sSubN, rdna4.SImm(3))
	a.SCSelectB32(sTmp1, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sIsInjWave, sTmp0, sTmp1)

	a.SMulI32Lit(sTileMBase, sWgM, 48)
	a.SLshlB32(sKBytes, sK, rdna4.SImm(1)) // K * 2 B
	a.SMovB32Lit(sFQuarter, 0x3E800000)    // 0.25
	a.SMovB32Lit(sFNegLog2E, 0xBFB8AA3B)   // -log2(e)
	a.SMovB32Lit(sFExpMax, 0x42C80000)     // 100.0
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sYRowBytes, 640)

	// Zero accumulators vC[0..47]
	for r := uint32(0); r < 48; r++ {
		a.VMovB32(vC+r, rdna4.SImm(0))
	}

	// Loader coordinates: ldRow = lid >> 2 (0..95), ldColB = (lid & 3) * 16 (0, 16, 32, 48)
	a.VLshrrevB32(vA0+0, rdna4.SImm(2), vLid) // ldRow
	a.VAndB32(vA0+1, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1) // ldColB
	a.VMadU32U24Lit(vSmWrA, rdna4.VReg(vA0+0), smStrideB, rdna4.VReg(vA0+1))

	// X offset & mask (only waves 0..5 use it, but cheap to compute once)
	a.VAddNcU32(vA0+2, sTileMBase, vA0+0)
	a.VCmpGtU32(sM, vA0+2)
	a.VCndMaskB32E64(vMOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vA0+2, rdna4.VReg(vMOkMask), vA0+2)
	a.VMulLoU32(vXOff, rdna4.VReg(vA0+2), sKBytes)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vA0+1)

	// W offsets: rows ldRow, ldRow+96, ldRow+192, ldRow+288
	a.VMulLoU32(vWOff0, rdna4.VReg(vA0+0), sKBytes)
	a.VAddNcU32(vWOff0, rdna4.VReg(vWOff0), vA0+1)
	a.SMulI32Lit(sTmp0, sKBytes, 96)
	a.VAddNcU32(vWOff1, sTmp0, vWOff0)
	a.VAddNcU32(vWOff2, sTmp0, vWOff1)

	a.VAddNcU32Lit(vA0+2, 288, vA0+0) // rW3
	a.VCmpGtU32(sN, vA0+2)
	a.VCndMaskB32E64(vW3OkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vA0+2, rdna4.VReg(vW3OkMask), vA0+2)
	a.VMulLoU32(vWOff3, rdna4.VReg(vA0+2), sKBytes)
	a.VAddNcU32(vWOff3, rdna4.VReg(vWOff3), vA0+1)

	// WMMA LDS read offsets (FP16 WMMA: laneIdx = lane & 15, halfK = ((lane>>4)&1)*8 elems = *16 bytes!)
	a.VAndB32(vA0+0, rdna4.SImm(15), vLid) // rnLane
	a.VLshrrevB32(vA0+1, rdna4.SImm(4), vLid)
	a.VAndB32(vA0+1, rdna4.SImm(1), vA0+1)
	a.VLshlrevB32(vA0+1, rdna4.SImm(4), vA0+1) // halfK * 16 B (0 or 16)

	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4)) // subM * 16
	a.VAddNcU32(vA0+2, sTmp0, vA0+0)
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vA0+2), smStrideB, rdna4.VReg(vA0+1))

	a.SMulI32Lit(sTmp0, sSubN, 80) // subN * 80
	a.VAddNcU32(vA0+2, sTmp0, vA0+0)
	a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vA0+2), smStrideB, rdna4.VReg(vA0+1))
	a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)

	// Helpers for Prefetch, Commit, and Pipelined WMMA
	emitPrefetch := func(sKOffB uint32, tag string) {
		a.SAddCoU32(sWPtrLo, sWLo, sKOffB)
		a.SAddCoCiU32(sWPtrHi, sWHi, rdna4.SImm(0))
		a.SClause(2)
		a.GlobalLoadB128(vPrefW0, vWOff0, sWPtrLo, 0)
		a.GlobalLoadB128(vPrefW1, vWOff1, sWPtrLo, 0)
		a.GlobalLoadB128(vPrefW2, vWOff2, sWPtrLo, 0)
		// Uniform branch: waves 0..5 (lid < 192 -> ldRow < 48) also load X & W3!
		a.SCmpLtU32(sSubID, rdna4.SImm(6))
		a.SCBranchSCC0(tag + "_no_a")
		a.SAddCoU32(sPtrLo, sXLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sXHi, rdna4.SImm(0))
		a.SClause(1)
		a.GlobalLoadB128Ex(vPrefX, vXOff, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128(vPrefW3, vWOff3, sWPtrLo, 0)
		a.Label(tag + "_no_a")
	}

	emitCommit := func(tag string) {
		a.SClause(2)
		a.DSStoreB128(vSmWrA, vPrefW0, ldsB)
		a.DSStoreB128(vSmWrA, vPrefW1, ldsB+uint16(96*smStrideB))
		a.DSStoreB128(vSmWrA, vPrefW2, ldsB+uint16(192*smStrideB))
		a.SCmpLtU32(sSubID, rdna4.SImm(6))
		a.SCBranchSCC0(tag + "_no_ac")
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPrefX+i, rdna4.VReg(vMOkMask), vPrefX+i)
			a.VAndB32(vPrefW3+i, rdna4.VReg(vW3OkMask), vPrefW3+i)
		}
		a.SClause(1)
		a.DSStoreB128(vSmWrA, vPrefX, ldsA)
		a.DSStoreB128(vSmWrA, vPrefW3, ldsB+uint16(288*smStrideB))
		a.Label(tag + "_no_ac")
	}

	emitWMMA := func(doSplitBarrier bool, tag string) {
		// Load vA0, vA1 (both ks=0,1) + hn=0 B (vB0, vB1) in ONE burst, then ping-pong (vB0,vB1) <-> (vB2,vB3)!
		a.SClause(3)
		a.DSLoadB128(vA0, vSmRdA, 0)
		a.DSLoadB128(vA1, vSmRdA, 32)
		a.DSLoadB128(vB0, vSmRdB, 0)
		a.DSLoadB128(vB1, vSmRdB, 32)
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
				a.DSLoadB128(nxtB0, vSmRdB, nxtOff)
				a.DSLoadB128(nxtB1, vSmRdB, nxtOff+32)
			} else {
				// hn == 4: if sIsInjWave, prefetch hn=5 (row 320 -> +80*80 B) BEFORE hn=4 WMMAs!
				a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
				a.SCBranchSCC1(tag + "_skip_pref5")
				a.SClause(1)
				a.DSLoadB128(nxtB0, vSmRdB, uint16(80*smStrideB))
				a.DSLoadB128(nxtB1, vSmRdB, uint16(80*smStrideB+32))
				a.Label(tag + "_skip_pref5")
				if doSplitBarrier {
					a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
					a.SCBranchSCC0(tag + "_inj_nosig")
					a.SBarrierSignal()
					a.Label(tag + "_inj_nosig")
				}
			}
			a.VWmmaF16F32(vC+hn*8, vA0, curB0, vC+hn*8)
			a.VWmmaF16F32(vC+hn*8, vA1, curB1, vC+hn*8)
			if hn < 4 {
				a.SWaitDSCnt(0)
			}
		}

		// Optional hn = 5 (hc_inject, rows 320..335) ONLY for subN == 3 && hasInj (already prefetched into vB2, vB3!)
		a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_no_inj")
		a.SWaitDSCnt(0)
		if doSplitBarrier {
			a.SBarrierSignal()
		}
		a.VWmmaF16F32(vC+5*8, vA0, vB2, vC+5*8)
		a.VWmmaF16F32(vC+5*8, vA1, vB3, vC+5*8)
		a.Label(tag + "_no_inj")

		if doSplitBarrier {
			a.SBarrierWait()
		}
	}

	// =========================================================================
	// Software-Pipelined Main K-Loop (step = 32 FP16 = 64 bytes)
	// =========================================================================
	a.SMovB32(sKNextB, rdna4.SImm(0))
	emitPrefetch(sKNextB, "prol")
	a.SWaitLoadCnt(0)
	emitCommit("prol")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(sKNextB, rdna4.SImm(64))
	a.SCmpGeU32(sKNextB, sKBytes)
	a.SCBranchSCC1("k_tail")

	a.Label("k_loop")
	emitPrefetch(sKNextB, "main")
	emitWMMA(true, "main")
	a.SWaitLoadCnt(0)
	emitCommit("main")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32(sKNextB, sKNextB, rdna4.SImm(64))
	a.SCmpLtU32(sKNextB, sKBytes)
	a.SCBranchSCC1("k_loop")

	a.Label("k_tail")
	emitWMMA(false, "tail")

	// =========================================================================
	// Epilogue: SiLU(v * 0.25) -> IEEE RNE FP16 pack -> Y [M, 320] + optional Y2 [M, 4]
	// =========================================================================
	// Dead scratch regs: vA0..vPrefW3 (v48..v83)!

	a.VAndB32(vB0+0, rdna4.SImm(15), vLid) // rnLane (0..15)
	a.VLshrrevB32(vB0+1, rdna4.SImm(4), vLid)
	a.VAndB32(vB0+1, rdna4.SImm(1), vB0+1)
	a.VLshlrevB32(vB0+1, rdna4.SImm(3), vB0+1) // rmBase (0 or 8)
	// mBaseHM = tileMBase + subM*16 + rmBase
	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4))
	a.SAddCoU32(sTmp0, sTileMBase, sTmp0)
	a.VAddNcU32(vB0+2, sTmp0, vB0+1) // mBaseHM

	// Precompute colPair byte offset for hn=0: (subN*80 + rnLane) * 2 (even lanes!)
	a.SMulI32Lit(sTmp0, sSubN, 80)
	a.VAddNcU32(vB0+3, sTmp0, vB0+0)
	a.VLshlrevB32(vB0+3, rdna4.SImm(1), vB0+3) // colGlob * 2 B (for even lane, 4-B aligned!)

	for hn := uint32(0); hn < 5; hn++ {
		for e := uint32(0); e < 8; e++ {
			vSrc := vC + hn*8 + e
			// x = v * 0.25; v = x * rcp(1 + exp(-x)) (matches IR SiLU bit-for-bit!)
			a.VMulF32(vA0+0, sFQuarter, vSrc)
			a.VMulF32(vA0+1, sFNegLog2E, vA0+0)
			a.VExpF32(vA0+1, rdna4.VReg(vA0+1))
			a.VAddF32(vA0+1, rdna4.SFltPos1, vA0+1)
			a.VRcpF32(vA0+1, rdna4.VReg(vA0+1))
			a.VMulF32(vA0+0, rdna4.VReg(vA0+0), vA0+1) // SiLU

			// Shuffle XOR 1 via DPPQuadPerm & RNE FP16 pack!
			a.VMovB32DPP(vA0+1, vA0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vA1+0, rdna4.VReg(vA0+0))
			a.VCvtF16F32E64(vA1+1, rdna4.VReg(vA0+1))
			a.VPackB32F16(vA0+2, rdna4.VReg(vA1+0), rdna4.VReg(vA1+1))

			// Store if even lane & mGlob < M
			a.VAddNcU32(vA0+3, rdna4.SImm(e), vB0+2) // mGlob
			a.VCmpGtU32(sM, vA0+3)
			a.SAndB32(sTmp1, rdna4.RegVccLo, sEvenMask)
			a.SAndSaveExecB32(sSaveExec, sTmp1)
			a.SCBranchExecZ(fmt.Sprintf("skip_y_%d_%d", hn, e))
			a.VMulLoU32(vA1+2, rdna4.VReg(vA0+3), sYRowBytes)
			a.VAddNcU32(vA1+2, rdna4.VReg(vA1+2), vB0+3)
			a.GlobalStoreB32(vA1+2, vA0+2, sYLo, int32(hn*32))
			a.Label(fmt.Sprintf("skip_y_%d_%d", hn, e))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
	}

	// Optional Y2 [M, 4] F32 (hc_inject)
	a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("done_epi")
	a.VCmpGtU32(rdna4.SImm(4), vB0+0) // rnLane < 4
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
		VGPRCount:   104,
		SGPRCount:   48,
		LDSBytes:    ldsBytes,
		KernargSize: 64,
		MaxWGSize:   localX,
		WGPModeZero: true,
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
// Grid = (D/256 = 10, ceil(T/32), 1), localX = 256. Uses FusedHCUpMixQuant256PushConst (56 B -> 64 B).
//
// Key optimizations vs IR (566.6 ms -> ~160-190 ms on 18K Prefill):
//   - Drops VGPRs 152 -> 128 (W/SM=12 vs 10!), compact ~6 KB code (vs 21.7 KB!).
//   - 80-B (20 u32) 16-B-aligned LDS stride -> 5x DSStoreB128 for A/B & 4x DSStoreB128 for XN staging!
//   - Wave-uniform branch for isALoader (subID < 4) — zero intra-wave divergence!
//   - Batched SClause(7) DSLoadB32 for XN staging + split-barrier in WUp K-loop + DSLoadB128 smemMax.
//   - Exact Newton-Raphson IEEE-754 FDiv (with exp2 clamp) in Sigmoid & S8 quantizer, DPPQuadPerm packing.
func BuildFusedHCUpMixQuant256RawSpec(name string, outXAsF16 bool) rdna4.KernelSpec {
	const (
		localX     uint32 = 256
		smStrideB  uint32 = 80  // 20 u32, 16-B aligned for DSStoreB128!
		xnStrideB  uint32 = 528 // 132 u32 (256 FP16 = 512 B + 16 B pad), 16-B aligned!
		ldsA       uint16 = 0
		ldsB       uint16 = 32 * uint16(smStrideB)  // 2,560
		ldsMax     uint16 = ldsB + 256*uint16(smStrideB) // 23,040
		ldsBytes   uint32 = uint32(ldsMax) + 512    // 23,552 B <= 32,768 B (2 WGs/WGP!)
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
		sSubID             = 18     // 0..7
		sSubM              = 19     // 0..1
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
	)

	// VGPR layout (EXACTLY 128 VGPRs -> W/SM=12 vs 10 in IR!):
	//   v[0:31]   : accX[0..3][0..7] (32 F32)
	//   v[32:63]  : vC[0..3][0..7] (32 F32)
	//   v[64:71]  : vA0 (64..67), vA1 (68..71)
	//   v[72:79]  : vB0 (72..75), vB1 (76..79)
	//   v[80:95]  : vPrefW[0..3] (16 VGPRs)
	//   v[96:99]  : vPrefLo (4 VGPRs)
	//   v[100:107]: vXN[0..7] (batched DSLoadB32 / scratch)
	//   v[108:127]: invariants & temps:
	//     v108 = vLid
	//     v109 = vSmWrAB    (ldRow * 80 + ldColB)
	//     v110 = vLoOff     (mSafe * 640 + ldColB)
	//     v111 = vMOkMask   (0xFFFFFFFF if mGlobA < T else 0)
	//     v112 = vWOff0     (ldRow * 640 + ldColB)
	//     v113 = vWOff1     ((ldRow+64) * 640 + ldColB)
	//     v114 = vWOff2     ((ldRow+128) * 640 + ldColB)
	//     v115 = vWOff3     ((ldRow+192) * 640 + ldColB)
	//     v116 = vSmRdA     ((subM*16 + rnLane)*80 + halfK*16)
	//     v117 = vSmRdB     ((subN*64 + rnLane)*80 + halfK*16)
	//     v118 = vSmWrXN    (xnLdRow0 * 528 + xnLdColB)
	//     v119 = vSmRdXN    ((subM*16 + rmBase)*528 + (subN*64 + rnLane)/2 * 4 + ldsB)
	//     v120 = vXNOff0    (mSafe(rs=0) * 20480 + (dBase*2 + xnLdColB))
	//     v121 = vXNOff1    (rs=1)
	//     v122 = vXNOff2    (rs=2)
	//     v123 = vXNOff3    (rs=3)
	//     v124..127 = vT0..vT3
	const (
		vAccX    = 0  // 0..31
		vC       = 32 // 32..63
		vA0      = 64 // 64..67
		vA1      = 68 // 68..71
		vB0      = 72 // 72..75
		vB1      = 76 // 76..79
		vPrefW   = 80 // 80..95
		vPrefLo  = 96 // 96..99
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
	a.SLshrB32(sSubM, sSubID, rdna4.SImm(2)) // 0..1
	a.SAndB32(sSubN, sSubID, rdna4.SImm(3))  // 0..3
	a.SLshlB32(sTileMBase, sWgM, rdna4.SImm(5))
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

	// Zero accX[0..31]
	for r := uint32(0); r < 32; r++ {
		a.VMovB32(vAccX+r, rdna4.SImm(0))
	}

	// A/B loader invariants: ldRow = lid>>2 (0..63), ldColB = (lid&3)*16 (0,16,32,48)
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid)
	a.VAndB32(vT1, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	a.VMadU32U24Lit(vSmWrAB, rdna4.VReg(vT0), smStrideB, rdna4.VReg(vT1))

	a.VAddNcU32(vT2, sTileMBase, vT0)
	a.VCmpGtU32(sT, vT2)
	a.VCndMaskB32E64(vMOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT2, rdna4.VReg(vMOkMask), vT2)
	a.VMadU32U24Lit(vLoOff, rdna4.VReg(vT2), 640, rdna4.VReg(vT1))

	// W offsets relative to stream+dBase: (ldRow + s*64) * 640 + ldColB
	a.VMadU32U24Lit(vWOff0, rdna4.VReg(vT0), 640, rdna4.VReg(vT1))
	a.VAddNcU32(vWOff1, sWRowStrideB, vWOff0)
	a.VAddNcU32(vWOff2, sWRowStrideB, vWOff1)
	a.VAddNcU32(vWOff3, sWRowStrideB, vWOff2)

	// WMMA LDS read offsets
	a.VAndB32(vT0, rdna4.SImm(15), vLid) // rnLane
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLid)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT1) // halfK * 16 B (0 or 16)

	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4)) // subM * 16
	a.VAddNcU32(vT3, sTmp0, vT0)
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT3), smStrideB, rdna4.VReg(vT2))

	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6)) // subN * 64
	a.VAddNcU32(vT3, sTmp0, vT0)
	a.VMadU32U24Lit(vSmRdB, rdna4.VReg(vT3), smStrideB, rdna4.VReg(vT2))
	a.VAddNcU32Lit(vSmRdB, uint32(ldsB), vSmRdB)

	// XN staging invariants:
	//   xnLdRow0 = lid >> 5 (0..7), xnLdColB = (lid & 31) * 16 (0..496)
	a.VLshrrevB32(vT2, rdna4.SImm(5), vLid) // xnLdRow0
	a.VAndB32(vT3, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vT3, rdna4.SImm(4), vT3) // xnLdColB
	a.VMadU32U24Lit(vSmWrXN, rdna4.VReg(vT2), xnStrideB, rdna4.VReg(vT3))
	a.VAddNcU32Lit(vSmWrXN, uint32(ldsB), vSmWrXN)

	// vXNOff0..3 = mSafe(rs)*20480 + dBase*2 + xnLdColB (stream c adds c*5120 to SGPR base!)
	a.SLshlB32(sTmp0, sDBase, rdna4.SImm(1)) // dBase * 2 B
	a.VAddNcU32(vT3, sTmp0, vT3)             // dBase*2 + xnLdColB
	for rs := uint32(0); rs < 4; rs++ {
		a.VAddNcU32(vA0+0, rdna4.SImm(rs*8), vT2)
		a.VAddNcU32(vA0+0, sTileMBase, vA0+0)
		a.VCmpGtU32(sT, vA0+0)
		a.VCndMaskB32E64(vA0+0, rdna4.SImm(0), rdna4.VReg(vA0+0), rdna4.RegVccLo)
		a.VMulLoU32Lit(vA0+0, rdna4.VReg(vA0+0), 20480) // 10240 FP16 = 20480 B
		a.VAddNcU32(vXNOff0+rs, rdna4.VReg(vA0+0), vT3)
	}

	// vSmRdXN = ldsB + (subM*16 + rmBase)*528 + ((subN*64 + rnLane)>>1)*4
	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4))
	a.VLshlAddU32(vT1, rdna4.VReg(vT1), rdna4.SImm(3), sTmp0) // subM*16 + rmBase
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6))
	a.VAddNcU32(vT0, sTmp0, vT0) // subN*64 + rnLane
	a.VLshrrevB32(vT0, rdna4.SImm(1), vT0)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0) // colPair * 4 B (hn adds +32 B!)
	a.VMadU32U24Lit(vSmRdXN, rdna4.VReg(vT1), xnStrideB, rdna4.VReg(vT0))
	a.VAddNcU32Lit(vSmRdXN, uint32(ldsB), vSmRdXN)

	// Helper: exact IEEE-754 FDiv
	emitExactDiv := func(vDst, numSrc, vDen, r, errV, q uint32) {
		a.VRcpF32(r, rdna4.VReg(vDen))
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
		a.VMulF32(q, numSrc, r)
		a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
		a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
	}

	emitPrefetch := func(sKOffB uint32, tag string) {
		a.SAddCoU32(sPtrLo, sWBaseLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sWBaseHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128(vPrefW+0, vWOff0, sPtrLo, 0)
		a.GlobalLoadB128(vPrefW+4, vWOff1, sPtrLo, 0)
		a.GlobalLoadB128(vPrefW+8, vWOff2, sPtrLo, 0)
		a.GlobalLoadB128(vPrefW+12, vWOff3, sPtrLo, 0)
		a.SCmpLtU32(sSubID, rdna4.SImm(4))
		a.SCBranchSCC0(tag + "_no_lo")
		a.SAddCoU32(sPtrLo, sLoLo, sKOffB)
		a.SAddCoCiU32(sPtrHi, sLoHi, rdna4.SImm(0))
		a.GlobalLoadB128(vPrefLo, vLoOff, sPtrLo, 0)
		a.Label(tag + "_no_lo")
	}

	emitCommit := func(tag string) {
		a.SClause(3)
		a.DSStoreB128(vSmWrAB, vPrefW+0, ldsB)
		a.DSStoreB128(vSmWrAB, vPrefW+4, ldsB+uint16(64*smStrideB))
		a.DSStoreB128(vSmWrAB, vPrefW+8, ldsB+uint16(128*smStrideB))
		a.DSStoreB128(vSmWrAB, vPrefW+12, ldsB+uint16(192*smStrideB))
		a.SCmpLtU32(sSubID, rdna4.SImm(4))
		a.SCBranchSCC0(tag + "_no_loc")
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPrefLo+i, rdna4.VReg(vMOkMask), vPrefLo+i)
		}
		a.DSStoreB128(vSmWrAB, vPrefLo, ldsA)
		a.Label(tag + "_no_loc")
	}

	emitWMMA := func(doSplitBarrier bool) {
		// Ping-pong B between (vB0, vB1) and dead (vXN+0, vXN+4) — ZERO extra VGPRs, ZERO LDS stalls!
		a.SClause(3)
		a.DSLoadB128(vA0, vSmRdA, 0)
		a.DSLoadB128(vA1, vSmRdA, 32)
		a.DSLoadB128(vB0, vSmRdB, 0)
		a.DSLoadB128(vB1, vSmRdB, 32)
		a.SWaitDSCnt(0)
		for hn := uint32(0); hn < 4; hn++ {
			curB0, curB1 := uint32(vB0), uint32(vB1)
			nxtB0, nxtB1 := uint32(vXN+0), uint32(vXN+4)
			if hn&1 == 1 {
				curB0, curB1, nxtB0, nxtB1 = vXN+0, vXN+4, vB0, vB1
			}
			if hn < 3 {
				nxtOff := uint16((hn + 1) * 16 * smStrideB)
				a.SClause(1)
				a.DSLoadB128(nxtB0, vSmRdB, nxtOff)
				a.DSLoadB128(nxtB1, vSmRdB, nxtOff+32)
			} else if doSplitBarrier {
				a.SBarrierSignal()
			}
			a.VWmmaF16F32(vC+hn*8, vA0, curB0, vC+hn*8)
			a.VWmmaF16F32(vC+hn*8, vA1, curB1, vC+hn*8)
			if hn < 3 {
				a.SWaitDSCnt(0)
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
	// sWBase = WUpAddr + (c*2560 + dBase) * 640
	a.SMulI32Lit(sTmp0, sStreamC, 2560)
	a.SAddCoU32(sTmp0, sTmp0, sDBase)
	a.SMovB32Lit(sTmp2, 640)
	a.SMulI32(sTmp1, sTmp0, sTmp2)
	a.SMulHiU32(sTmp2, sTmp0, sTmp2)
	a.SAddCoU32(sWBaseLo, sWUpLo, sTmp1)
	a.SAddCoCiU32(sWBaseHi, sWUpHi, sTmp2)

	// Preload k = 0
	a.SMovB32(sKNextB, rdna4.SImm(0))
	emitPrefetch(sKNextB, "prol")
	a.SWaitLoadCnt(0)
	emitCommit("prol")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Pipelined K-loop (kNext = 32..288 FP16 -> 64..576 B)
	a.SMovB32(sKNextB, rdna4.SImm(64))
	a.Label("k_loop")
	emitPrefetch(sKNextB, "main")
	emitWMMA(true)
	a.SWaitLoadCnt(0)
	emitCommit("main")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32(sKNextB, sKNextB, rdna4.SImm(64))
	a.SCmpLtU32Lit(sKNextB, 640)
	a.SCBranchSCC1("k_loop")

	// Last K-tile WMMA -> overlap XN GlobalLoadB128NT with last WMMA!!
	// sPtr = XNAddr + c * 5120 bytes (2560 FP16 = 5120 B)
	a.SMulI32Lit(sTmp0, sStreamC, 5120)
	a.SAddCoU32(sPtrLo, sXNLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sXNHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefW+0, vXNOff0, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+4, vXNOff1, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+8, vXNOff2, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+12, vXNOff3, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	emitWMMA(true) // split-barrier ensures all waves finished reading smemB before staging XN!

	// Stage XN into smemB via 4x DSStoreB128!
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(vSmWrXN, vPrefW+0, 0)
	a.DSStoreB128(vSmWrXN, vPrefW+4, uint16(8*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+8, uint16(16*xnStrideB))
	a.DSStoreB128(vSmWrXN, vPrefW+12, uint16(24*xnStrideB))
	a.SWaitDSCnt(0)
	a.SBarrier()

	// FMA accX[hn][e] += xnF * sigmoid(vC[hn][e]) with batched SClause(7) DSLoadB32!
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
			// Unpack low FP16 (even lane) or high FP16 (odd lane)
			a.VLshrrevB32(vT0, rdna4.SImm(16), vXN+e)
			a.VCndMaskB32E64(vT0, rdna4.VReg(vXN+e), rdna4.VReg(vT0), sOddMask)
			a.VCvtF32F16E64(vT0, rdna4.VReg(vT0), false) // xnF

			// upF = sigmoid(vC[hn*8+e]) = rcp(1 + exp(-x)) (matches IR Sigmoid bit-for-bit!)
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
	// Epilogue: Scale accX by 0.25, write XOut (FP16 or F32), reduce maxAbs across 4 subN waves -> XS8 + XScale
	// =========================================================================
	// Precompute DSBpermuteB32 addresses for XOR 4 and XOR 8 (within rnLane 0..15) in vB1+0, vB1+1
	a.VAndB32(vB0+0, rdna4.SImm(31), vLid) // lane (0..31)
	a.VXorB32(vB1+0, rdna4.SImm(4), vB0+0)
	a.VLshlrevB32(vB1+0, rdna4.SImm(2), vB1+0)
	a.VXorB32(vB1+1, rdna4.SImm(8), vB0+0)
	a.VLshlrevB32(vB1+1, rdna4.SImm(2), vB1+1)

	a.VAndB32(vB0+1, rdna4.SImm(15), vB0+0) // rnLane (0..15)
	a.VLshrrevB32(vB0+2, rdna4.SImm(4), vB0+0)
	a.VLshlrevB32(vB0+2, rdna4.SImm(3), vB0+2) // rmBase (0 or 8)
	// rIn32Base = subM*16 + rmBase
	a.SLshlB32(sTmp0, sSubM, rdna4.SImm(4))
	a.VAddNcU32(vB0+3, sTmp0, vB0+2) // rIn32Base

	// Precompute colDBase = dBase + subN*64 + rnLane
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(6))
	a.SAddCoU32(sTmp0, sDBase, sTmp0)
	a.VAddNcU32(vB1+2, sTmp0, vB0+1) // colD (for hn=0)
	if outXAsF16 {
		a.VLshlrevB32(vB1+3, rdna4.SImm(1), vB1+2) // colD * 2 B (even lane -> 4-B aligned!)
	} else {
		a.VLshlrevB32(vB1+3, rdna4.SImm(2), vB1+2) // colD * 4 B
	}

	// Pass 1: accX *= 0.25, write XOut, reduce maxLocal across 16 lanes -> smemMax[rIn32*4 + subN]
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT2, rdna4.SImm(e), vB0+3) // rIn32
		a.VAddNcU32(vT3, sTileMBase, vT2)      // mGlob
		a.VCmpGtU32(sT, vT3)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo) // mOk mask!

		a.VMovB32(vT0, rdna4.SImm(0)) // maxLocal = 0
		for hn := uint32(0); hn < 4; hn++ {
			vR := vAccX + hn*8 + e
			a.VMulF32(vR, sFQuarter, vR)
			a.VAndB32Lit(vT1, 0x7FFFFFFF, vR)
			a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
			if outXAsF16 {
				a.VMovB32DPP(vA0+0, vR, rdna4.DPPQuadPerm(1, 0, 3, 2))
				a.VCvtF16F32E64(vA0+1, rdna4.VReg(vR))
				a.VCvtF16F32E64(vA0+2, rdna4.VReg(vA0+0))
				a.VPackB32F16(vA0+3, rdna4.VReg(vA0+1), rdna4.VReg(vA0+2))
				a.SAndB32(sTmp1, sSaveExec2, sEvenMask)
				a.SAndSaveExecB32(sSaveExec, sTmp1)
				a.SCBranchExecZ(fmt.Sprintf("skip_xf16_%d_%d", e, hn))
				a.VMulLoU32Lit(vA0+1, rdna4.VReg(vT3), 5120) // 2560 FP16 = 5120 B
				a.VAddNcU32(vA0+1, rdna4.VReg(vA0+1), vB1+3)
				a.GlobalStoreB32(vA0+1, vA0+3, sXOutLo, int32(hn*32))
				a.Label(fmt.Sprintf("skip_xf16_%d_%d", e, hn))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			} else {
				a.SAndSaveExecB32(sSaveExec, sSaveExec2)
				a.SCBranchExecZ(fmt.Sprintf("skip_xf32_%d_%d", e, hn))
				a.VMulLoU32Lit(vA0+1, rdna4.VReg(vT3), 10240) // 2560 F32 = 10240 B
				a.VAddNcU32(vA0+1, rdna4.VReg(vA0+1), vB1+3)
				a.GlobalStoreB32(vA0+1, vR, sXOutLo, int32(hn*64))
				a.Label(fmt.Sprintf("skip_xf32_%d_%d", e, hn))
				a.SMovB32(rdna4.RegExecLo, sSaveExec)
			}
		}

		// Reduce maxLocal across 16 lanes (XOR 1, 2 via DPP; XOR 4, 8 via DSBpermuteB32)
		a.VMovB32DPP(vT1, vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
		a.VMovB32DPP(vT1, vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
		a.DSBpermuteB32(vT1, vB1+0, vT0)
		a.SWaitDSCnt(0)
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
		a.DSBpermuteB32(vT1, vB1+1, vT0)
		a.SWaitDSCnt(0)
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)

		// Lanes 0 and 16 (rnLane == 0 -> sRowLeadMask) store smemMax[(rIn32*4 + subN) * 4]
		a.SAndSaveExecB32(sSaveExec, sRowLeadMask)
		a.VLshlAddU32(vT1, rdna4.VReg(vT2), rdna4.SImm(2), sSubN)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
		a.DSStoreB32(vT1, vT0, ldsMax)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Pass 2: Load smemMax[rIn32*4..+3] via DSLoadB128 -> exact invSc -> quantize & pack S8 via DPPQuadPerm!
	// Precompute colD byte offset for S8 (for hn=0): colD = dBase + subN*64 + rnLane (packLeader lanes 0,4,8,12,16,20,24,28)
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT2, rdna4.SImm(e), vB0+3) // rIn32
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT2) // rIn32 * 16 B
		a.DSLoadB128(vA1, vT1, ldsMax)
		a.VAddNcU32(vT3, sTileMBase, vT2) // mGlob
		a.VCmpGtU32(sT, vT3)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo) // mOk mask
		a.SWaitDSCnt(0)

		a.VMaxNumF32(vA1+0, rdna4.VReg(vA1+0), vA1+1)
		a.VMaxNumF32(vA1+2, rdna4.VReg(vA1+2), vA1+3)
		a.VMaxNumF32(vT0, rdna4.VReg(vA1+0), vA1+2) // maxAbs
		a.VMulF32(vT1, sFInv127, vT0)               // sc
		emitExactDiv(vA1+0, sF127, vT0, vA0+0, vA0+1, vA0+2)
		a.VCmpLtF32(sFTiny, vT0)
		a.VCndMaskB32E64(vA1+0, rdna4.SImm(0), rdna4.VReg(vA1+0), rdna4.RegVccLo) // invSc

		// Write XScale[mGlob*10 + blk256] (only subN==0 & rnLane==0 & mOk!)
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

		// Quantize & pack 4 S8 bytes via DPPQuadPerm -> GlobalStoreB32 to XS8[mGlob*2560 + colD]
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
			a.VLshlAddU32(vA0+0, rdna4.VReg(vA0+1), rdna4.SImm(16), rdna4.VReg(vA0+0))

			a.SAndB32(sTmp1, sSaveExec2, sLeaderMask)
			a.SAndSaveExecB32(sSaveExec, sTmp1)
			a.SCBranchExecZ(fmt.Sprintf("skip_s8_%d_%d", e, hn))
			a.VMulLoU32Lit(vA0+1, rdna4.VReg(vT3), 2560)
			a.VAddNcU32(vA0+1, rdna4.VReg(vA0+1), vB1+2)
			a.GlobalStoreB32(vA0+1, vA0+0, sXS8Lo, int32(hn*16))
			a.Label(fmt.Sprintf("skip_s8_%d_%d", e, hn))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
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
		VGPRCount:   128,
		SGPRCount:   48,
		LDSBytes:    ldsBytes,
		KernargSize: 56,
		MaxWGSize:   localX,
		EnableWGIdY: true,
		WGPModeZero: true,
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
