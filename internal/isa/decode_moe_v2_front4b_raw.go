package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMoEUniqGateUpV2IQ2SGlobalLUTRawSpec emits a zero-smemGrid multi-group
func BuildMoEUniqDownV2IQ4NLFastRawSpec(pairsPerWave uint32) rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d_%dR", gguf.TypeIQ4_NL, pairsPerWave*8)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sHidBaseLo, sHidBaseHi = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sTotHits               = 16
		sRows                  = 17
		sCols                  = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                  = 22
		sTmp1                  = 23
		sDAddrLo, sDAddrHi     = 24, 25
		sPairBytes             = 26 // 2 * sRowBytes
		sHasNextPair           = 27
		sCount                 = 28
		sSubID                 = 29
		sRowWaveBase           = 30
		sNb                    = 31
		sRowBytes              = 32
		sNChunks               = 33
		sRemV4                 = 34
		sSubBase               = 35
		sHid0                  = 36 // 36..39
		sXTok0                 = 40 // 40:41..46:47
		sSaveExec              = 48
		sSaveExec2             = 49
		sPairIdx               = 50
		sRow0                  = 51
		sRow1                  = 52
	)

	const (
		waveBytes uint32 = 736
		ldsLut    uint16 = 2944
	)

	// VGPR map (64 VGPRs -> W/SM=16!):
	const (
		vAcc    = 0  // 0..3
		vP0     = 4  // 4..7
		vPLast  = 8  // 8..11
		vX0Lo   = 12 // 12..15 (%4 = 0..3)
		vLid    = 16
		vX0Hi   = 17 // 17..20 (+1 offset -> %4 = 1..0 vs vX0Lo for VOPD!)
		vLo     = 21 // 21..24 (%4 = 1..0)
		vLane   = 25
		vHi     = 26 // 26..29 (+1 offset -> %4 = 2..1 vs vLo for VOPD!)
		vLdOff0 = 30
		vLdOff1 = 31
		vSmWr0  = 32
		vSmWr1  = 33
		vRHalfB = 34
		vLane16 = 35
		vC      = 36
		vD      = 37
		vB0     = 38
		vB1     = 39
		vB2     = 40
		vB3     = 41
		vT0     = 42
		vT1     = 43
		vT2     = 44
		vT3     = 45
		vXOff   = 46
		vRHalf  = 47
		vX1Lo   = 48 // 48..51 (ping-pong X buffer 1 — fits in 64 VGPRs!)
		vX1Hi   = 53 // 53..56 (+1 offset -> %4 = 1..0 vs vX1Lo for VOPD!)
	)

	wgShift := uint32(4) // 16R
	subShift := uint32(2)
	switch pairsPerWave {
	case 4: // 32R
		wgShift = 5
		subShift = 3
	case 8: // 64R
		wgShift = 6
		subShift = 4
	}

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sHidBaseLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(sTotHits, sRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	a.VCmpGtU32(rdna4.SImm(16), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_lut")
	a.GlobalLoadI8(vT0, vLid, sLutLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32I32(vT0, rdna4.VReg(vT0))
	a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT1, vT0, ldsLut)
	a.Label("skip_lut")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SLshlB32(sTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB64(sDAddrLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sCount, sPlanPtrLo, 0x18)
	a.SLoadB128(sHid0, sPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vRHalf, rdna4.SImm(4), vLane)
	a.VAndB32(vLane16, rdna4.SImm(15), vLane)

	a.SLshlB32(sRowWaveBase, 2, rdna4.SImm(wgShift))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(subShift))
	a.SAddCoU32(sRowWaveBase, sRowWaveBase, sTmp0)
	a.SCmpGeU32(sRowWaveBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SMulI32Lit(sRowBytes, sNb, 18)
	a.SLshlB32(sPairBytes, sRowBytes, rdna4.SImm(1))
	a.SLshlB32(sNChunks, sNb, rdna4.SImm(2))
	a.SMulI32Lit(sSubBase, sSubID, waveBytes)

	a.SLshrB32(sTmp0, sRowBytes, rdna4.SImm(3))
	a.SSubCoU32(sRemV4, sTmp0, rdna4.SImm(32))
	a.SCmpGeU32(sTmp0, rdna4.SImm(32))
	a.SCSelectB32(sRemV4, sRemV4, rdna4.SImm(0))

	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2))
	for k := uint32(0); k < 4; k++ {
		a.SMulI32(sTmp0, sHid0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sHid0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sHidBaseLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sHidBaseHi, sSaveExec)
	}

	a.SMulI32(sTmp0, sRowWaveBase, sRowBytes)
	a.SMulHiU32(sTmp1, sRowWaveBase, sRowBytes)
	a.SAddCoU32(sDAddrLo, sDAddrLo, sTmp0)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, sTmp1)

	a.VLshlrevB32(vLdOff0, rdna4.SImm(4), vLane)
	a.VAddNcU32Lit(vLdOff1, 512, vLdOff0)
	a.VAddNcU32(vSmWr0, sSubBase, vLdOff0)
	a.VAddNcU32(vSmWr1, sSubBase, vLdOff1)
	a.VMulLoU32(vRHalfB, rdna4.VReg(vRHalf), sRowBytes)
	a.VAddNcU32(vRHalfB, sSubBase, vRHalfB)

	a.VCmpGtU32(sRemV4, vLane)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)

	emitLoadPair := func(tag string) {
		a.GlobalLoadB128Ex(vP0, vLdOff0, sDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.GlobalLoadB128Ex(vPLast, vLdOff1, sDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitCommitPair := func(tag string) {
		a.DSStoreB128(vSmWr0, vP0, 0)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.DSStoreB128(vSmWr1, vPLast, 0)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
	}

	// Prologue: load pair 0
	a.SMovB32(sPairIdx, rdna4.SImm(0))
	a.SMovB32(sRow0, sRowWaveBase)
	emitLoadPair("p0_ld_skip")

	a.Label("pair_loop")
	a.SWaitLoadCnt(0)
	emitCommitPair("pair_st_skip")

	for k := uint32(0); k < 4; k++ {
		a.VMovB32(vAcc+k, rdna4.SImm(0))
	}

	a.VMovB32(vC, rdna4.VReg(vLane16))
	a.Label("cloop")
	a.VCmpGtU32(sNChunks, vC)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("cdone")

	a.VLshrrevB32(vT0, rdna4.SImm(2), vC)
	a.VAndB32(vT1, rdna4.SImm(3), vC)
	a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), 18, rdna4.VReg(vRHalfB))
	a.VLshlrevB32(vT3, rdna4.SImm(2), vT1)
	a.VAddNcU32(vT3, rdna4.VReg(vT2), vT3)

	a.SClause(4)
	a.DSLoadU16(vD, vT2, 0)
	a.DSLoadU8(vB0, vT3, 2)
	a.DSLoadU8(vB1, vT3, 3)
	a.DSLoadU8(vB2, vT3, 4)
	a.DSLoadU8(vB3, vT3, 5)

	a.VLshlrevB32(vXOff, rdna4.SImm(7), vT0)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

	// Issue X[0] AND X[1] immediately (overlaps DS metadata + LUT reads!)
	a.SClause(1)
	a.GlobalLoadB128(vX0Lo, vXOff, sXTok0, 0)
	a.GlobalLoadB128(vX0Hi, vXOff, sXTok0, 64)
	a.SCmpLtU32(sCount, rdna4.SImm(2))
	a.SCBranchSCC1("no_x1")
	a.SClause(1)
	a.GlobalLoadB128(vX1Lo, vXOff, sXTok0+2, 0)
	a.GlobalLoadB128(vX1Hi, vXOff, sXTok0+2, 64)
	a.Label("no_x1")

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
	for k := uint32(0); k < 4; k++ {
		a.VAndB32(vT0, rdna4.SImm(15), vB0+k)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.VLshrrevB32(vT1, rdna4.SImm(4), vB0+k)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
		a.DSLoadB32(vLo+k, vT0, ldsLut)
		a.DSLoadB32(vHi+k, vT1, ldsLut)
	}
	a.SWaitDSCnt(0)

	emitDot := func(t, xLo, xHi uint32) {
		a.VDualMulF32(vT0, rdna4.VReg(vLo+0), xLo+0, vT1, rdna4.VReg(vHi+0), xHi+0)
		for k := uint32(1); k < 4; k++ {
			a.VDualFmacF32(vT0, rdna4.VReg(vLo+k), xLo+k, vT1, rdna4.VReg(vHi+k), xHi+k)
		}
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		a.VFmacF32(vAcc+t, rdna4.VReg(vD), vT0)
	}

	a.SCmpLtU32(sCount, rdna4.SImm(2))
	a.SCBranchSCC1("wait_x0_only")
	a.SWaitLoadCnt(2) // wait X[0], keep X[1] in flight!
	emitDot(0, vX0Lo, vX0Hi)
	a.SWaitLoadCnt(0) // X[1] ready
	a.SCmpLtU32(sCount, rdna4.SImm(3))
	a.SCBranchSCC1("do_t1_only")
	a.SClause(1)
	a.GlobalLoadB128(vX0Lo, vXOff, sXTok0+4, 0)
	a.GlobalLoadB128(vX0Hi, vXOff, sXTok0+4, 64)
	emitDot(1, vX1Lo, vX1Hi)
	a.SWaitLoadCnt(0) // X[2] ready
	a.SCmpLtU32(sCount, rdna4.SImm(4))
	a.SCBranchSCC1("do_t2_only")
	a.SClause(1)
	a.GlobalLoadB128(vX1Lo, vXOff, sXTok0+6, 0)
	a.GlobalLoadB128(vX1Hi, vXOff, sXTok0+6, 64)
	emitDot(2, vX0Lo, vX0Hi)
	a.SWaitLoadCnt(0) // X[3] ready
	emitDot(3, vX1Lo, vX1Hi)
	a.SBranch("tdone")

	a.Label("wait_x0_only")
	a.SWaitLoadCnt(0)
	emitDot(0, vX0Lo, vX0Hi)
	a.SBranch("tdone")
	a.Label("do_t1_only")
	emitDot(1, vX1Lo, vX1Hi)
	a.SBranch("tdone")
	a.Label("do_t2_only")
	emitDot(2, vX0Lo, vX0Hi)
	a.Label("tdone")

	a.VAddNcU32(vC, rdna4.SImm(16), vC)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("cloop")
	a.Label("cdone")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Prefetch next pair behind butterfly reduction & global stores!
	a.SMovB32(sHasNextPair, rdna4.SImm(0))
	a.SAddCoU32(sPairIdx, sPairIdx, rdna4.SImm(1))
	a.SCmpLtU32(sPairIdx, rdna4.SImm(pairsPerWave))
	a.SCBranchSCC0("skip_next_pref")
	a.SAddCoU32(sTmp0, sRow0, rdna4.SImm(2))
	a.SCmpLtU32(sTmp0, sRows)
	a.SCBranchSCC0("skip_next_pref")
	a.SAddCoU32(sDAddrLo, sDAddrLo, sPairBytes)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, rdna4.SImm(0))
	a.SMovB32(sHasNextPair, rdna4.SImm(1))
	emitLoadPair("nxt_ld_skip")
	a.Label("skip_next_pref")

	a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
	for k := uint32(0); k < 4; k++ {
		if k > 0 {
			a.SCmpLeU32(sCount, rdna4.SImm(k))
			a.SCBranchSCC1("edone")
		}
		a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
		a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
		a.DSSwizzleB32(vT0, vAcc+k, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
		a.DSSwizzleB32(vT0, vAcc+k, 0x201F)
		a.SWaitDSCnt(0)
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)

		a.SMulI32(sTmp0, sHid0+k, sRows)
		a.SAddCoU32(sTmp1, sTmp0, sRow0)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
		a.SCmpLtU32(sRow0, sRows)
		a.SCBranchSCC0(fmt.Sprintf("sk0_%d", k))
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(vT0, sTmp1)
		a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("sk0_%d", k))

		a.SCmpLtU32(sRow1, sRows)
		a.SCBranchSCC0(fmt.Sprintf("sk1_%d", k))
		a.SAddCoU32(sTmp1, sTmp0, sRow1)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
		a.SMovB32Lit(rdna4.RegExecLo, 0x00010000)
		a.VMovB32(vT0, sTmp1)
		a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label(fmt.Sprintf("sk1_%d", k))
	}
	a.Label("edone")

	a.SAddCoU32(sRow0, sRow0, rdna4.SImm(2))
	a.SCmpEqU32(sHasNextPair, rdna4.SImm(1))
	a.SCBranchSCC1("pair_loop")

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2IQ4NLFastRawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
		SGPRCount:     64,
		LDSBytes:      3008,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero:   true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEUniqDownV2Q20FastRawSpec emits a multi-quad (16R/32R/64R) pure-Go RDNA4
// Unique MoE Down kernel for Q2_0 weights with ping-pong X[0..3] double-buffering
// (80 VGPRs <= 96 -> W/SM=16) and continuous cross-quad weight prefetching.
// When valuUnpack=true, drops the LDS LUT and initial SBarrier completely (2,944 B LDS!).
func BuildMoEUniqDownV2Q20FastRawSpec(quadsPerWave uint32, valuUnpack bool) rdna4.KernelSpec {
	suf := ""
	if valuUnpack {
		suf = "_VU"
	}
	name := fmt.Sprintf("MoE_UniqDownV2_%d_%dR%s", gguf.TypeQ2_0, quadsPerWave*16, suf)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sHidBaseLo, sHidBaseHi = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sTotHits               = 16
		sRows                  = 17
		sCols                  = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                  = 22
		sTmp1                  = 23
		sDAddrLo, sDAddrHi     = 24, 25
		sQuadBytes             = 26 // 4 * sRowBytes
		sHasNextQuad           = 27
		sCount                 = 28
		sSubID                 = 29
		sRowWaveBase           = 30
		sNb                    = 31
		sRowBytes              = 32
		sNChunks               = 33
		sRemV4                 = 34
		sSubBase               = 35
		sHid0                  = 36 // 36..39
		sXTok0                 = 40 // 40:41..46:47
		sSaveExec              = 48
		sSaveExec2             = 49
		sQuadIdx               = 50
		sRowBase               = 51
		sNeg1                  = 52
	)

	const (
		waveBytes uint32 = 736
		ldsLut    uint16 = 2944
	)
	ldsBytes := uint32(3008)
	if valuUnpack {
		ldsBytes = 2944
	}

	const (
		vAcc    = 0  // 0..3
		vP0     = 4  // 4..7
		vPLast  = 8  // 8..11
		vW      = 12 // 12..27
		vX0     = 28 // 28..43
		vLid    = 44
		vLane   = 45
		vRQuad  = 46
		vLane8  = 47
		vRQuadB = 48
		vC      = 49
		vD      = 50
		vB0     = 51
		vB1     = 52
		vB2     = 53
		vB3     = 54
		vT0     = 55
		vT1     = 56
		vT2     = 57
		vT3     = 58
		vXOff   = 59
		vLdOff0 = 60
		vLdOff1 = 61
		vSmWr0  = 62
		vSmWr1  = 63
		vX1     = 64 // 64..79 (ping-pong X buffer 1!)
	)

	wgShift := uint32(4) // 16R
	subShift := uint32(2)
	switch quadsPerWave {
	case 2: // 32R
		wgShift = 5
		subShift = 3
	case 4: // 64R
		wgShift = 6
		subShift = 4
	}

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sHidBaseLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(sTotHits, sRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	if !valuUnpack {
		a.VCmpGtU32(rdna4.SImm(16), vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("skip_q2lut")
		emitQ2F16 := func(dst, qReg uint32) {
			a.VCmpEqU32(rdna4.SImm(0), qReg)
			a.VMovB32Lit(vT2, 0xBC00)
			a.VCndMaskB32E64(dst, rdna4.SImm(0), rdna4.VReg(vT2), rdna4.RegVccLo)
			a.VCmpEqU32(rdna4.SImm(2), qReg)
			a.VMovB32Lit(vT2, 0x3C00)
			a.VMovB32Lit(vT3, 0x4000)
			a.VCndMaskB32E64(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.RegVccLo)
			a.VCmpGtU32(rdna4.SImm(2), qReg)
			a.VCndMaskB32E64(dst, rdna4.VReg(vT2), rdna4.VReg(dst), rdna4.RegVccLo)
		}
		a.VAndB32(vT0, rdna4.SImm(3), vLid)
		emitQ2F16(vB0, vT0)
		a.VLshrrevB32(vT1, rdna4.SImm(2), vLid)
		emitQ2F16(vB1, vT1)
		a.VLshlrevB32(vB1, rdna4.SImm(16), vB1)
		a.VOrB32(vB0, rdna4.VReg(vB0), vB1)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
		a.DSStoreB32(vT0, vB0, ldsLut)
		a.Label("skip_q2lut")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	a.SLshlB32(sTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB64(sDAddrLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sCount, sPlanPtrLo, 0x18)
	a.SLoadB128(sHid0, sPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	if !valuUnpack {
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vRQuad, rdna4.SImm(3), vLane)
	a.VAndB32(vLane8, rdna4.SImm(7), vLane)

	a.SLshlB32(sRowWaveBase, 2, rdna4.SImm(wgShift))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(subShift))
	a.SAddCoU32(sRowWaveBase, sRowWaveBase, sTmp0)
	a.SCmpGeU32(sRowWaveBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(6))
	a.SMulI32Lit(sRowBytes, sNb, 18)
	a.SLshlB32(sQuadBytes, sRowBytes, rdna4.SImm(2))
	a.SLshlB32(sNChunks, sNb, rdna4.SImm(2))
	a.SMulI32Lit(sSubBase, sSubID, waveBytes)
	a.SMovB32Lit(sNeg1, 0xBF800000)

	a.SLshrB32(sTmp0, sRowBytes, rdna4.SImm(2))
	a.SSubCoU32(sRemV4, sTmp0, rdna4.SImm(32))
	a.SCmpGeU32(sTmp0, rdna4.SImm(32))
	a.SCSelectB32(sRemV4, sRemV4, rdna4.SImm(0))

	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2))
	for k := uint32(0); k < 4; k++ {
		a.SMulI32(sTmp0, sHid0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sHid0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sHidBaseLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sHidBaseHi, sSaveExec)
	}

	a.SMulI32(sTmp0, sRowWaveBase, sRowBytes)
	a.SMulHiU32(sTmp1, sRowWaveBase, sRowBytes)
	a.SAddCoU32(sDAddrLo, sDAddrLo, sTmp0)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, sTmp1)

	a.VLshlrevB32(vLdOff0, rdna4.SImm(4), vLane)
	a.VAddNcU32Lit(vLdOff1, 512, vLdOff0)
	a.VAddNcU32(vSmWr0, sSubBase, vLdOff0)
	a.VAddNcU32(vSmWr1, sSubBase, vLdOff1)
	a.VMulLoU32(vRQuadB, rdna4.VReg(vRQuad), sRowBytes)
	a.VAddNcU32(vRQuadB, sSubBase, vRQuadB)

	a.VCmpGtU32(sRemV4, vLane)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)

	emitLoadQuad := func(tag string) {
		a.GlobalLoadB128Ex(vP0, vLdOff0, sDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.GlobalLoadB128Ex(vPLast, vLdOff1, sDAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitCommitQuad := func(tag string) {
		a.DSStoreB128(vSmWr0, vP0, 0)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.DSStoreB128(vSmWr1, vPLast, 0)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
	}

	a.SMovB32(sQuadIdx, rdna4.SImm(0))
	a.SMovB32(sRowBase, sRowWaveBase)
	emitLoadQuad("q0_ld_skip")

	a.Label("quad_loop")
	a.SWaitLoadCnt(0)
	emitCommitQuad("q_st_skip")

	for k := uint32(0); k < 4; k++ {
		a.VMovB32(vAcc+k, rdna4.SImm(0))
	}

	a.VMovB32(vC, rdna4.VReg(vLane8))
	a.Label("q2_cloop")
	a.VCmpGtU32(sNChunks, vC)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("q2_cdone")

	a.VLshrrevB32(vT0, rdna4.SImm(2), vC)
	a.VAndB32(vT1, rdna4.SImm(3), vC)
	a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), 18, rdna4.VReg(vRQuadB))
	a.VLshlrevB32(vT3, rdna4.SImm(2), vT1)
	a.VAddNcU32(vT3, rdna4.VReg(vT2), vT3)

	a.SClause(4)
	a.DSLoadU16(vD, vT2, 0)
	a.DSLoadU8(vB0, vT3, 2)
	a.DSLoadU8(vB1, vT3, 3)
	a.DSLoadU8(vB2, vT3, 4)
	a.DSLoadU8(vB3, vT3, 5)

	a.VLshlrevB32(vXOff, rdna4.SImm(8), vT0)
	a.VLshlrevB32(vT1, rdna4.SImm(6), vT1)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

	// Issue X[0] AND X[1] immediately
	a.SClause(3)
	a.GlobalLoadB128(vX0+0, vXOff, sXTok0, 0)
	a.GlobalLoadB128(vX0+4, vXOff, sXTok0, 16)
	a.GlobalLoadB128(vX0+8, vXOff, sXTok0, 32)
	a.GlobalLoadB128(vX0+12, vXOff, sXTok0, 48)
	a.SCmpLtU32(sCount, rdna4.SImm(2))
	a.SCBranchSCC1("q2_no_x1")
	a.SClause(3)
	a.GlobalLoadB128(vX1+0, vXOff, sXTok0+2, 0)
	a.GlobalLoadB128(vX1+4, vXOff, sXTok0+2, 16)
	a.GlobalLoadB128(vX1+8, vXOff, sXTok0+2, 32)
	a.GlobalLoadB128(vX1+12, vXOff, sXTok0+2, 48)
	a.Label("q2_no_x1")

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)

	if valuUnpack {
		for k := uint32(0); k < 4; k++ {
			vb := vB0 + k
			a.VAndB32(vT0, rdna4.SImm(3), vb)
			a.VBfeU32(vT1, rdna4.VReg(vb), rdna4.SImm(2), rdna4.SImm(2))
			a.VBfeU32(vT2, rdna4.VReg(vb), rdna4.SImm(4), rdna4.SImm(2))
			a.VLshrrevB32(vT3, rdna4.SImm(6), vb)
			a.VCvtF32U32(vW+k*4+0, rdna4.VReg(vT0))
			a.VCvtF32U32(vW+k*4+1, rdna4.VReg(vT1))
			a.VCvtF32U32(vW+k*4+2, rdna4.VReg(vT2))
			a.VCvtF32U32(vW+k*4+3, rdna4.VReg(vT3))
			a.VAddF32(vW+k*4+0, sNeg1, vW+k*4+0)
			a.VAddF32(vW+k*4+1, sNeg1, vW+k*4+1)
			a.VAddF32(vW+k*4+2, sNeg1, vW+k*4+2)
			a.VAddF32(vW+k*4+3, sNeg1, vW+k*4+3)
		}
	} else {
		for k := uint32(0); k < 4; k++ {
			a.VAndB32(vT0, rdna4.SImm(15), vB0+k)
			a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
			a.VLshrrevB32(vT1, rdna4.SImm(4), vB0+k)
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
			a.DSLoadB32(vW+8+k*2+0, vT0, ldsLut)
			a.DSLoadB32(vW+8+k*2+1, vT1, ldsLut)
		}
		a.SWaitDSCnt(0)
	}

	emitDotQ2 := func(t, vXSrc uint32) {
		if valuUnpack {
			a.VDualMulF32(vT0, rdna4.VReg(vW+0), vXSrc+0, vT1, rdna4.VReg(vW+1), vXSrc+1)
			for i := uint32(2); i < 16; i += 2 {
				a.VDualFmacF32(vT0, rdna4.VReg(vW+i), vXSrc+i, vT1, rdna4.VReg(vW+i+1), vXSrc+i+1)
			}
		} else {
			a.VMovB32(vT0, rdna4.SImm(0))
			a.VMovB32(vT1, rdna4.SImm(0))
			for p := uint32(0); p < 8; p++ {
				a.VFmaMixF32Lo16(vT0, rdna4.VReg(vW+8+p), rdna4.VReg(vXSrc+p*2+0), rdna4.VReg(vT0))
				a.VFmaMixF32Hi16(vT1, rdna4.VReg(vW+8+p), rdna4.VReg(vXSrc+p*2+1), rdna4.VReg(vT1))
			}
		}
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		a.VFmacF32(vAcc+t, rdna4.VReg(vD), vT0)
	}

	a.SCmpLtU32(sCount, rdna4.SImm(2))
	a.SCBranchSCC1("q2_wait_x0")
	a.SWaitLoadCnt(4) // wait X[0], keep X[1] in flight!
	emitDotQ2(0, vX0)
	a.SWaitLoadCnt(0) // X[1] ready
	a.SCmpLtU32(sCount, rdna4.SImm(3))
	a.SCBranchSCC1("q2_t1_only")
	a.SClause(3)
	a.GlobalLoadB128(vX0+0, vXOff, sXTok0+4, 0)
	a.GlobalLoadB128(vX0+4, vXOff, sXTok0+4, 16)
	a.GlobalLoadB128(vX0+8, vXOff, sXTok0+4, 32)
	a.GlobalLoadB128(vX0+12, vXOff, sXTok0+4, 48)
	emitDotQ2(1, vX1)
	a.SWaitLoadCnt(0) // X[2] ready
	a.SCmpLtU32(sCount, rdna4.SImm(4))
	a.SCBranchSCC1("q2_t2_only")
	a.SClause(3)
	a.GlobalLoadB128(vX1+0, vXOff, sXTok0+6, 0)
	a.GlobalLoadB128(vX1+4, vXOff, sXTok0+6, 16)
	a.GlobalLoadB128(vX1+8, vXOff, sXTok0+6, 32)
	a.GlobalLoadB128(vX1+12, vXOff, sXTok0+6, 48)
	emitDotQ2(2, vX0)
	a.SWaitLoadCnt(0) // X[3] ready
	emitDotQ2(3, vX1)
	a.SBranch("q2_tdone")

	a.Label("q2_wait_x0")
	a.SWaitLoadCnt(0)
	emitDotQ2(0, vX0)
	a.SBranch("q2_tdone")
	a.Label("q2_t1_only")
	emitDotQ2(1, vX1)
	a.SBranch("q2_tdone")
	a.Label("q2_t2_only")
	emitDotQ2(2, vX0)
	a.Label("q2_tdone")

	a.VAddNcU32(vC, rdna4.SImm(8), vC)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("q2_cloop")
	a.Label("q2_cdone")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Prefetch next quad behind 8-lane reduction & global stores!
	a.SMovB32(sHasNextQuad, rdna4.SImm(0))
	a.SAddCoU32(sQuadIdx, sQuadIdx, rdna4.SImm(1))
	a.SCmpLtU32(sQuadIdx, rdna4.SImm(quadsPerWave))
	a.SCBranchSCC0("q2_skip_nxt_pref")
	a.SAddCoU32(sTmp0, sRowBase, rdna4.SImm(4))
	a.SCmpLtU32(sTmp0, sRows)
	a.SCBranchSCC0("q2_skip_nxt_pref")
	a.SAddCoU32(sDAddrLo, sDAddrLo, sQuadBytes)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, rdna4.SImm(0))
	a.SMovB32(sHasNextQuad, rdna4.SImm(1))
	emitLoadQuad("q2_nxt_ld")
	a.Label("q2_skip_nxt_pref")

	a.VAddNcU32(vB0, sRowBase, vRQuad)
	a.VCmpEqU32(rdna4.SImm(0), vLane8)
	a.SMovB32(sTmp1, rdna4.RegVccLo)
	a.VCmpGtU32(sRows, vB0)
	a.SAndB32(sTmp1, sTmp1, rdna4.RegVccLo)

	for k := uint32(0); k < 4; k++ {
		if k > 0 {
			a.SCmpLeU32(sCount, rdna4.SImm(k))
			a.SCBranchSCC1("q2_edone")
		}
		a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
		a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
		a.DSSwizzleB32(vT0, vAcc+k, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)

		a.SAndSaveExecB32(sSaveExec, sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("q2_sk_%d", k))
		a.SMulI32(sTmp0, sHid0+k, sRows)
		a.VAddNcU32(vT0, sTmp0, vB0)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
		a.Label(fmt.Sprintf("q2_sk_%d", k))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.Label("q2_edone")

	a.SAddCoU32(sRowBase, sRowBase, rdna4.SImm(4))
	a.SCmpEqU32(sHasNextQuad, rdna4.SImm(1))
	a.SCBranchSCC1("quad_loop")

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2Q20FastRawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     80,
		SGPRCount:     64,
		LDSBytes:      ldsBytes,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero:   true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEUniqGateUpV2IQ2SVDotRawSpec emits a prologue-FP16-smemX + VDot2F32F16
// pure-Go RDNA4 (gfx1201) Wave32 Unique MoE GateUp+SwiGLU kernel for IQ2_S weights.
//   - Drops 16 KB smemGrid from LDS (reads 16 KB LUT via L0-cached GlobalLoadB128).
//   - Cooperatively loads & packs X[0..Count-1, 0..Cols-1] ONCE into 20 KB FP16 smemX
//     (zero global X loads inside blk_loop -> 16x/32x less X traffic!).
//   - Replaces 16x VCvtF32F16E64 + 64x VFmacF32 with native VDot2F32F16 (64 VGPRs -> W/SM=16!).
// Supports Cols <= 2560 (multiple of 256). Grid = (ceil(Rows/(4*rowGroups)), NumUnique, 1), localX = 128.
func BuildMoEUniqGateUpV2IQ2SVDotRawSpec(rowGroups uint32) rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqGateUpV2_%d_VX_%dR", gguf.TypeIQ2_S, rowGroups*4)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sXLo, sXHi             = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sTotHits               = 16
		sRows                  = 17
		sCols                  = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                  = 22
		sTmp1                  = 23
		sGAddrLo, sGAddrHi     = 24, 25
		sUAddrLo, sUAddrHi     = 26, 27
		sCount                 = 28
		sSubID                 = 29
		sRow                   = 30
		sNb                    = 31
		sTok0                  = 32
		sHid0                  = 36
		sXTok0                 = 40 // 40:41..46:47
		sRowBytes              = 48
		sTotalV4               = 49
		sB                     = 50
		sXTokStride            = 51 // Cols * 2 bytes (FP16 stride in smemX)
		sHiHalfMask            = 52
		sQuarter               = 53
		sSaveExec              = 54
		sSaveExec2             = 55
		sRowGrp                = 56
		sWgRowCur              = 57
		sSubBase               = 58
		sGrpBytes              = 59
		sColsV4                = 60
		sLoopK                 = 61
	)

	// LDS map (27,168 B total -> WGP mode: 128 KB / 27,168 B = 4 WGs/WGP = 16 waves/WGP!):
	//   [0 .. 3279]     : smemW Gate (4 rows x 820 B)
	//   [3280 .. 6559]  : smemW Up   (4 rows x 820 B)
	//   [6560 .. 6687]  : smemSign16 (16 x 8 B)
	//   [6688 .. 27167] : smemX      (4 tokens x 2560 FP16 = 20,480 B)
	const (
		ldsHalf   uint16 = 3280
		ldsSign16 uint16 = 6560
		ldsX      uint16 = 6688
	)

	// VGPR map (64 VGPRs -> W/SM=16 max occupancy!):
	const (
		vG        = 0  // 0..3
		vU        = 4  // 4..7
		vCurLutG  = 8  // 8..11 (%4 = 0..3)
		vLid      = 12
		vCurLutU  = 13 // 13..16 (+1 offset -> %4 = 1..0 vs vCurLutG for VOPD!)
		vXPK0     = 17 // 17..20
		vXPK1     = 21 // 21..24
		vPrBuf0   = 17 // prologue only: 17..20 (vXPK0)
		vPrBuf1   = 21 // prologue only: 21..24 (vXPK1)
		vSmG      = 25 // 25..28
		vSmU      = 29 // 29..32
		vCurDbG   = 33
		vCurDbU   = 34
		vCurSgnG  = 35
		vCurSgnU  = 36
		vLane     = 37
		vIb32     = 38
		vSaveOff0 = 39
		vSaveOff1 = 40
		vBase     = 41
		vBaseLane = 42
		vBaseIb   = 43
		vQhShift  = 44
		vXOff     = 45 // base offset for t=0 inside ldsX (lane*16 + b*512)
		vXOffT    = 46 // running offset for t=0..3
		vDG       = 47
		vDU       = 48
		vQsG      = 49
		vQsU      = 50
		vQhG      = 51
		vQhU      = 52
		vScG      = 53
		vScU      = 54
		vT0       = 55
		vT1       = 56
		vT2       = 57
		vT3       = 58
		vT4       = 59
		vT5       = 60
		vT6       = 61
		vTmpX     = 62
	)

	wgShift := uint32(2)
	switch rowGroups {
	case 4:
		wgShift = 4
	case 8:
		wgShift = 5
	}

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sXLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(sTotHits, sRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(sTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB128(sGAddrLo, sPlanPtrLo, 0x00)
	a.SLoadB32(sCount, sPlanPtrLo, 0x18)
	a.SLoadB128(sTok0, sPlanPtrLo, 0x20)
	a.SLoadB128(sHid0, sPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)

	a.SLshrB32(sNb, sCols, rdna4.SImm(8))
	a.SCmpEqU32(sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(sRowBytes, sNb, 82)
	a.SLshlB32(sXTokStride, sCols, rdna4.SImm(1))
	a.SLshrB32(sColsV4, sCols, rdna4.SImm(2))
	a.SMovB32Lit(sQuarter, 0x3E800000)

	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2))
	for k := uint32(0); k < 4; k++ {
		a.SMulI32(sTmp0, sTok0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sTok0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sXLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sXHi, sSaveExec)
	}

	a.SLshlB32(sWgRowCur, 2, rdna4.SImm(wgShift))
	a.SCmpGeU32(sWgRowCur, sRows)
	a.SCBranchSCC1("early_exit")
	if rowGroups > 1 {
		a.SLshlB32(sGrpBytes, sRowBytes, rdna4.SImm(2))
	}
	a.SSubCoU32(sTmp1, sRows, sWgRowCur)
	a.SMinU32(sTmp1, sTmp1, rdna4.SImm(4))
	a.SMulI32(sTotalV4, sTmp1, sRowBytes)
	a.SLshrB32(sTotalV4, sTotalV4, rdna4.SImm(4))

	a.SMulI32(sTmp1, sWgRowCur, sRowBytes)
	a.SMulHiU32(sSaveExec, sWgRowCur, sRowBytes)
	a.SAddCoU32(sGAddrLo, sGAddrLo, sTmp1)
	a.SAddCoCiU32(sGAddrHi, sGAddrHi, sSaveExec)
	a.SAddCoU32(sUAddrLo, sUAddrLo, sTmp1)
	a.SAddCoCiU32(sUAddrHi, sUAddrHi, sSaveExec)

	// 1. Issue group 0 GDDR6 weight loads FIRST (overlaps prologue smemX load + smemSign16 init!)
	a.VCmpGtU32(sTotalV4, vLid)
	a.SMovB32(sSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(vSaveOff0, rdna4.SImm(0), rdna4.VReg(vLid), sSaveExec)
	a.VLshlrevB32(vSaveOff0, rdna4.SImm(4), vSaveOff0)

	a.VAddNcU32Lit(vT2, 128, vLid)
	a.VCmpGtU32(sTotalV4, vT2)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(vSaveOff1, rdna4.SImm(0), rdna4.VReg(vT2), sSaveExec2)
	a.VLshlrevB32(vSaveOff1, rdna4.SImm(4), vSaveOff1)

	a.SClause(1)
	a.GlobalLoadB128Ex(vCurLutG, vSaveOff0, sGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vCurLutU, vSaveOff0, sUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(sTmp1, sSaveExec2)
	a.SCBranchExecZ("skip_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(vPrBuf0, vSaveOff1, sGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrBuf1, vSaveOff1, sUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.Label("skip_ld1")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	// 2. Init smemSign16 (lanes 0..15) while weights are in flight
	a.VCmpGtU32(rdna4.SImm(16), vLid)
	a.SAndSaveExecB32(sTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_sign16")
	a.VAndB32(vT2, rdna4.SImm(1), vLid)
	a.VLshlrevB32(vT2, rdna4.SImm(15), vT2)
	a.VAndB32(vT3, rdna4.SImm(2), vLid)
	a.VLshlrevB32(vT3, rdna4.SImm(30), vT3)
	a.VOrB32(vT2, rdna4.VReg(vT2), vT3)
	a.VAndB32(vT3, rdna4.SImm(4), vLid)
	a.VLshlrevB32(vT3, rdna4.SImm(13), vT3)
	a.VAndB32(vT4, rdna4.SImm(8), vLid)
	a.VLshlrevB32(vT4, rdna4.SImm(28), vT4)
	a.VOrB32(vT3, rdna4.VReg(vT3), vT4)
	a.VLshlrevB32(vT4, rdna4.SImm(3), vLid)
	a.DSStoreB64(vT4, vT2, ldsSign16)
	a.Label("skip_sign16")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	// 3. Commit group 0 weights to LDS
	a.SWaitLoadCnt(0)
	a.SAndSaveExecB32(sTmp1, sSaveExec)
	a.SCBranchExecZ("skip_st0")
	a.SClause(1)
	a.DSStoreB128(vSaveOff0, vCurLutG, 0)
	a.DSStoreB128(vSaveOff0, vCurLutU, ldsHalf)
	a.Label("skip_st0")
	a.SMovB32(rdna4.RegExecLo, sTmp1)
	a.SAndSaveExecB32(sTmp1, sSaveExec2)
	a.SCBranchExecZ("skip_st1")
	a.SClause(1)
	a.DSStoreB128(vSaveOff1, vPrBuf0, 0)
	a.DSStoreB128(vSaveOff1, vPrBuf1, ldsHalf)
	a.Label("skip_st1")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	// 4. Prologue cooperative load & FP16x2 pack of X[0..Count-1, 0..Cols-1] into smemX!
	//    128 threads x 5 iters = 640 Vec4s (2560 floats). Zero global X reads inside blk_loop!
	for t := uint32(0); t < 4; t++ {
		if t > 0 {
			a.SCmpLeU32(sCount, rdna4.SImm(t))
			a.SCBranchSCC1("smemx_done")
		}
		a.SMovB32(sLoopK, rdna4.SImm(0))
		if t == 0 {
			a.VMovB32(vTmpX, rdna4.SImm(0))
		} else {
			a.SMulI32(sTmp0, sXTokStride, rdna4.SImm(t))
			a.VMovB32(vTmpX, sTmp0)
		}
		lbl := fmt.Sprintf("xld_loop_%d", t)
		lblDone := fmt.Sprintf("xld_done_%d", t)
		a.Label(lbl)
		a.SCmpLtU32(sLoopK, sColsV4)
		a.SCBranchSCC0(lblDone)
		a.VAddNcU32(vT0, sLoopK, vLid)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT0) // global byte off
		a.GlobalLoadB128(vSmG, vT1, sXTok0+t*2, 0)
		a.SWaitLoadCnt(0)
		a.VCvtPkRtzF16F32(vSmG+0, rdna4.VReg(vSmG+0), vSmG+1)
		a.VCvtPkRtzF16F32(vSmG+1, rdna4.VReg(vSmG+2), vSmG+3)
		a.VLshlrevB32(vT1, rdna4.SImm(3), vT0) // fp16x2 byte off (8 B/vec4)
		a.VAddNcU32(vT1, rdna4.VReg(vTmpX), vT1)
		a.DSStoreB64(vT1, vSmG, ldsX)
		a.SAddCoU32Lit(sLoopK, sLoopK, 128)
		a.SBranch(lbl)
		a.Label(lblDone)
	}
	a.Label("smemx_done")

	// Wave & lane invariants
	a.VLshrrevB32(vT2, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT2, rdna4.SImm(0))
	a.SAddCoU32(sRow, sWgRowCur, sSubID)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vIb32, rdna4.SImm(2), vLane)
	a.VAndB32(vT5, rdna4.SImm(3), vLane)
	a.VLshlrevB32(vT6, rdna4.SImm(1), vT5)
	a.VSubNcU32(vQhShift, rdna4.SImm(8), vT6)
	a.VAndB32(vT6, rdna4.SImm(2), vT5)
	a.VCmpNeU32(rdna4.SImm(0), vT6)
	a.SMovB32(sHiHalfMask, rdna4.RegVccLo)
	a.SMulI32(sSubBase, sSubID, sRowBytes)

	a.SWaitDSCnt(0)
	a.SBarrier()

	emitDecodeMeta := func() {
		a.SClause(9)
		a.DSLoadU16(vDG, vBase, 0)
		a.DSLoadU8(vQsG, vBaseLane, 2)
		a.DSLoadU8(vCurSgnG, vBaseLane, 34)
		a.DSLoadU8(vQhG, vBaseIb, 66)
		a.DSLoadU8(vScG, vBaseIb, 74)
		a.DSLoadU16(vDU, vBase, ldsHalf)
		a.DSLoadU8(vQsU, vBaseLane, ldsHalf+2)
		a.DSLoadU8(vCurSgnU, vBaseLane, ldsHalf+34)
		a.DSLoadU8(vQhU, vBaseIb, ldsHalf+66)
		a.DSLoadU8(vScU, vBaseIb, ldsHalf+74)

		a.VAddNcU32Lit(vBase, 82, vBase)
		a.VAddNcU32Lit(vBaseLane, 82, vBaseLane)
		a.VAddNcU32Lit(vBaseIb, 82, vBaseIb)
		a.SWaitDSCnt(0)

		a.VCvtF32F16E64(vDG, rdna4.VReg(vDG), false)
		a.VCvtF32F16E64(vDU, rdna4.VReg(vDU), false)

		a.VLshrrevB32(vT2, rdna4.SImm(4), vScG)
		a.VAndB32(vT3, rdna4.SImm(15), vScG)
		a.VCndMaskB32E64(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), sHiHalfMask)
		a.VCvtF32U32(vT2, rdna4.VReg(vT2))
		a.VAddF32(vT2, rdna4.SFltPos05, vT2)
		a.VMulF32(vT2, sQuarter, vT2)
		a.VMulF32(vCurDbG, rdna4.VReg(vDG), vT2)

		a.VLshrrevB32(vT2, rdna4.SImm(4), vScU)
		a.VAndB32(vT3, rdna4.SImm(15), vScU)
		a.VCndMaskB32E64(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), sHiHalfMask)
		a.VCvtF32U32(vT2, rdna4.VReg(vT2))
		a.VAddF32(vT2, rdna4.SFltPos05, vT2)
		a.VMulF32(vT2, sQuarter, vT2)
		a.VMulF32(vCurDbU, rdna4.VReg(vDU), vT2)

		a.VLshlrevB32(vT0, rdna4.VReg(vQhShift), vQhG)
		a.VAndB32Lit(vT0, 0x300, vT0)
		a.VOrB32(vT0, rdna4.VReg(vT0), vQsG)
		a.VLshlrevB32(vT0, rdna4.SImm(4), vT0)

		a.VLshlrevB32(vT1, rdna4.VReg(vQhShift), vQhU)
		a.VAndB32Lit(vT1, 0x300, vT1)
		a.VOrB32(vT1, rdna4.VReg(vT1), vQsU)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	}

	emitVDotTok := func(t, vXSrc uint32) {
		a.VDualMovB32(vT4, rdna4.SImm(0), vT5, rdna4.SImm(0))
		for wi := uint32(0); wi < 4; wi++ {
			a.VDualDot2AccF32F16(vT4, rdna4.VReg(vCurLutG+wi), vXSrc+wi, vT5, rdna4.VReg(vCurLutU+wi), vXSrc+wi)
		}
		a.VFmacF32(vG+t, rdna4.VReg(vCurDbG), vT4)
		a.VFmacF32(vU+t, rdna4.VReg(vCurDbU), vT5)
	}

	a.SMovB32(sRowGrp, rdna4.SImm(0))
	a.Label("rowGrp_loop")
	for k := uint32(0); k < 4; k++ {
		a.VMovB32(vG+k, rdna4.SImm(0))
		a.VMovB32(vU+k, rdna4.SImm(0))
	}
	a.VLshlrevB32(vXOff, rdna4.SImm(4), vLane) // lane * 16 B (8 FP16s)
	a.VMovB32(vBase, sSubBase)
	a.VAddNcU32(vBaseLane, rdna4.VReg(vBase), vLane)
	a.VAddNcU32(vBaseIb, rdna4.VReg(vBase), vIb32)
	a.SMovB32(sB, rdna4.SImm(0))

	a.Label("blk_loop")
	emitDecodeMeta()
	// Issue L0-cached 128-bit grid LUT gathers + smemSign16 + smemX[0] ALL in parallel!
	a.SClause(1)
	a.GlobalLoadB128(vCurLutG, vT0, sLutLo, 0)
	a.GlobalLoadB128(vCurLutU, vT1, sLutLo, 0)

	a.VAndB32(vT2, rdna4.SImm(15), vCurSgnG)
	a.VLshlrevB32(vT2, rdna4.SImm(3), vT2)
	a.VLshrrevB32(vT3, rdna4.SImm(4), vCurSgnG)
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT3)
	a.VAndB32(vT4, rdna4.SImm(15), vCurSgnU)
	a.VLshlrevB32(vT4, rdna4.SImm(3), vT4)
	a.VLshrrevB32(vT5, rdna4.SImm(4), vCurSgnU)
	a.VLshlrevB32(vT5, rdna4.SImm(3), vT5)
	a.SClause(4)
	a.DSLoadB64(vSmG+0, vT2, ldsSign16)
	a.DSLoadB64(vSmG+2, vT3, ldsSign16)
	a.DSLoadB64(vSmU+0, vT4, ldsSign16)
	a.DSLoadB64(vSmU+2, vT5, ldsSign16)
	a.DSLoadB128(vXPK0, vXOff, ldsX)

	a.SWaitLoadCntDSCnt(0, 0)
	for wi := uint32(0); wi < 4; wi++ {
		a.VXorB32(vCurLutG+wi, rdna4.VReg(vCurLutG+wi), vSmG+wi)
		a.VXorB32(vCurLutU+wi, rdna4.VReg(vCurLutU+wi), vSmU+wi)
	}

	// Token 0..3 with ping-pong DSLoadB128 from FP16 smemX!
	a.SCmpLtU32(sCount, rdna4.SImm(2))
	a.SCBranchSCC1("vx_t0_only")
	a.VAddNcU32(vXOffT, sXTokStride, vXOff)
	a.DSLoadB128(vXPK1, vXOffT, ldsX)
	emitVDotTok(0, vXPK0)
	a.SWaitDSCnt(0)
	a.SCmpLtU32(sCount, rdna4.SImm(3))
	a.SCBranchSCC1("vx_t1_only")
	a.VAddNcU32(vXOffT, sXTokStride, vXOffT)
	a.DSLoadB128(vXPK0, vXOffT, ldsX)
	emitVDotTok(1, vXPK1)
	a.SWaitDSCnt(0)
	a.SCmpLtU32(sCount, rdna4.SImm(4))
	a.SCBranchSCC1("vx_t2_only")
	a.VAddNcU32(vXOffT, sXTokStride, vXOffT)
	a.DSLoadB128(vXPK1, vXOffT, ldsX)
	emitVDotTok(2, vXPK0)
	a.SWaitDSCnt(0)
	emitVDotTok(3, vXPK1)
	a.SBranch("vx_toks_done")

	a.Label("vx_t0_only")
	emitVDotTok(0, vXPK0)
	a.SBranch("vx_toks_done")
	a.Label("vx_t1_only")
	emitVDotTok(1, vXPK1)
	a.SBranch("vx_toks_done")
	a.Label("vx_t2_only")
	emitVDotTok(2, vXPK0)
	a.Label("vx_toks_done")

	a.SAddCoU32(sB, sB, rdna4.SImm(1))
	a.SCmpLtU32(sB, sNb)
	a.SCBranchSCC0("blk_done")
	a.VAddNcU32Lit(vXOff, 512, vXOff) // 256 FP16 = 512 B
	a.SBranch("blk_loop")

	a.Label("blk_done")
	if rowGroups > 1 {
		a.SAddCoU32(sTmp0, sRowGrp, rdna4.SImm(1))
		a.SCmpLtU32(sTmp0, rdna4.SImm(rowGroups))
		a.SCBranchSCC0("skip_next_grp_pref")
		a.SAddCoU32(sWgRowCur, sWgRowCur, rdna4.SImm(4))
		a.SAddCoU32(sGAddrLo, sGAddrLo, sGrpBytes)
		a.SAddCoCiU32(sGAddrHi, sGAddrHi, rdna4.SImm(0))
		a.SAddCoU32(sUAddrLo, sUAddrLo, sGrpBytes)
		a.SAddCoCiU32(sUAddrHi, sUAddrHi, rdna4.SImm(0))
		a.SMovB32(sTotalV4, rdna4.SImm(0))
		a.SCmpLtU32(sWgRowCur, sRows)
		a.SCBranchSCC0("grp_v4_zero")
		a.SSubCoU32(sTmp1, sRows, sWgRowCur)
		a.SMinU32(sTmp1, sTmp1, rdna4.SImm(4))
		a.SMulI32(sTotalV4, sTmp1, sRowBytes)
		a.SLshrB32(sTotalV4, sTotalV4, rdna4.SImm(4))
		a.Label("grp_v4_zero")
		a.VCmpGtU32(sTotalV4, vLid)
		a.SMovB32(sSaveExec, rdna4.RegVccLo)
		a.VCndMaskB32E64(vSaveOff0, rdna4.SImm(0), rdna4.VReg(vLid), sSaveExec)
		a.VLshlrevB32(vSaveOff0, rdna4.SImm(4), vSaveOff0)

		a.VAddNcU32Lit(vT2, 128, vLid)
		a.VCmpGtU32(sTotalV4, vT2)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo)
		a.VCndMaskB32E64(vSaveOff1, rdna4.SImm(0), rdna4.VReg(vT2), sSaveExec2)
		a.VLshlrevB32(vSaveOff1, rdna4.SImm(4), vSaveOff1)

		a.SAndSaveExecB32(sTmp1, sSaveExec)
		a.SCBranchExecZ("skip_nxt_ld0")
		a.SClause(1)
		a.GlobalLoadB128Ex(vCurLutG, vSaveOff0, sGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vCurLutU, vSaveOff0, sUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.Label("skip_nxt_ld0")
		a.SMovB32(rdna4.RegExecLo, sTmp1)

		a.SAndSaveExecB32(sTmp1, sSaveExec2)
		a.SCBranchExecZ("skip_nxt_ld1")
		a.SClause(1)
		a.GlobalLoadB128Ex(vPrBuf0, vSaveOff1, sGAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vPrBuf1, vSaveOff1, sUAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.Label("skip_nxt_ld1")
		a.SMovB32(rdna4.RegExecLo, sTmp1)
		a.Label("skip_next_grp_pref")

		a.SCmpGeU32(sRow, sRows)
		a.SCBranchSCC1("epilog_done")
	}

	const bitsNegLog2E uint32 = 0xBFB8AA3B
	for t := uint32(0); t < 4; t++ {
		if t > 0 {
			a.SCmpLeU32(sCount, rdna4.SImm(t))
			a.SCBranchSCC1("epilog_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vG+t, vT0)
		rdna4.EmitWave32ReduceSumF32(a, vU+t, vT0)

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32Lit(vT0, bitsNegLog2E, vG+t)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0)
		a.VRcpF32(vT1, rdna4.VReg(vT0))
		a.VFmaF32Mod(vT2, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT1, rdna4.VReg(vT2), rdna4.VReg(vT1), rdna4.VReg(vT1))
		a.VMulF32(vT1, rdna4.VReg(vG+t), vT1)
		a.VMulF32(vT1, rdna4.VReg(vT1), vU+t)

		a.SMulI32(sTmp0, sHid0+t, sRows)
		a.SAddCoU32(sTmp0, sTmp0, sRow)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
		a.VMovB32(vT0, sTmp0)
		a.GlobalStoreB32(vT0, vT1, sOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	a.Label("epilog_done")

	if rowGroups > 1 {
		a.SAddCoU32(sRowGrp, sRowGrp, rdna4.SImm(1))
		a.SAddCoU32(sRow, sRow, rdna4.SImm(4))
		a.SCmpLtU32(sRowGrp, rdna4.SImm(rowGroups))
		a.SCBranchSCC0("all_grps_done")

		a.SBarrier()
		a.SWaitLoadCnt(0)
		a.SAndSaveExecB32(sTmp1, sSaveExec)
		a.SCBranchExecZ("skip_nxt_st0")
		a.SClause(1)
		a.DSStoreB128(vSaveOff0, vCurLutG, 0)
		a.DSStoreB128(vSaveOff0, vCurLutU, ldsHalf)
		a.Label("skip_nxt_st0")
		a.SMovB32(rdna4.RegExecLo, sTmp1)

		a.SAndSaveExecB32(sTmp1, sSaveExec2)
		a.SCBranchExecZ("skip_nxt_st1")
		a.SClause(1)
		a.DSStoreB128(vSaveOff1, vPrBuf0, 0)
		a.DSStoreB128(vSaveOff1, vPrBuf1, ldsHalf)
		a.Label("skip_nxt_st1")
		a.SMovB32(rdna4.RegExecLo, sTmp1)

		a.SWaitDSCnt(0)
		a.SBarrier()
		a.SBranch("rowGrp_loop")
		a.Label("all_grps_done")
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqGateUpV2IQ2SVDotRawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
		SGPRCount:     64,
		LDSBytes:      27168,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero:   false,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEUniqGateUpV2IQ2XXSVDotRawSpec emits a prologue-FP16-smemX + VDot2F32F16
// pure-Go RDNA4 (gfx1201) Wave32 Unique MoE GateUp+SwiGLU kernel for IQ2_XXS weights.
// LDS = 25,760 B (4 WGs/WGP = 16 waves/WGP), VGPR = 64 (W/SM=16).
