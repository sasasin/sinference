package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMTPRouterTop10RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for MTPRouterTop10.
// Grid = (1, 1, 1), localX = 256 (8 Wave32s). Uses MTPRouterTop10PushConst (88 bytes).
//
// Key wins over IR (80+ barriers -> 1 barrier!):
//   - All 8 waves compute shW·x in parallel with 2x SClause(1) load pipelining + zero-LDS DPP sum.
//   - Wave 0 loads 512 logits via 4x GlobalLoadB128 (SClause(3)) into registers vLog[0..15].
//   - Register-only Top-10 selection with zero-LDS emitWave32MaxF32 + emitWave32MinU32 tie-break.
//   - Parallel 10-lane softmax (emitWave32SumF32 + emitExactFDiv32) + parallel 10-lane Plan scatter.
func BuildMTPRouterTop10RawSpec() rdna4.KernelSpec {
	const (
		sRouterLo, sRouterHi       = 4, 5   // 0x00
		sXLo, sXHi                 = 6, 7   // 0x08
		sShWLo, sShWHi             = 8, 9   // 0x10
		sPlanLo, sPlanHi           = 10, 11 // 0x18
		sRangesLo, sRangesHi       = 12, 13 // 0x20
		sExpGULo, sExpGUHi         = 14, 15 // 0x28
		sExpDnLo, sExpDnHi         = 16, 17 // 0x30
		sExpGUStrLo, sExpGUStrHi   = 18, 19 // 0x38
		sExpUpOffLo, sExpUpOffHi   = 20, 21 // 0x40
		sExpDnStrLo, sExpDnStrHi   = 22, 23 // 0x48
		sD                         = 24     // 0x50
		sPad                       = 25     // 0x54
		sSubID                     = 28
		sK                         = 29
		sMaxR                      = 30
		sSaveExec                  = 31
		sLog2E                     = 32
		sNegInf                    = 33
		sPermX4Lo                  = 34
		sPermX4Hi                  = 35
		sPermX8Lo                  = 36
		sPermX8Hi                  = 37
		sI                         = 38
		sWinID                     = 39
		sCarry                     = 40
	)
	const (
		vLid    = 0
		vLane   = 1
		vDotAcc = 2
		vSh     = 3
		vX      = 4
		vT0     = 5
		vT1     = 6
		vT2     = 7
		vT3     = 8
		vBestV  = 9
		vBestID = 10
		vMyTopV = 11
		vMyTopI = 12
		vOff    = 13
		vIdx    = 14
		vLog0   = 16 // 16..31 (4x B128 loads)
		vOut0   = 32 // 32..39 (plan scatter: gLo, gHi, uLo, uHi, dLo, dHi, wt, 0)
		vDot0   = 32 // 32..39 (smemDot[0..7] reload, disjoint from plan scatter)
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vT0)

	// Load 88-byte kernarg (all 64-bit pointers on even SGPR pairs).
	a.SLoadB512(sRouterLo, 0, 0x00)
	a.SLoadB256(sExpUpOffLo, 0, 0x40)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(sNegInf, math.Float32bits(-3.4028234e38))

	// Step 1: All 8 waves compute dotPart = sum_{i = lid; i < D; i += 256} shW[i] * x[i]
	a.VMovB32(vDotAcc, rdna4.SImm(0))
	a.SMovB32(sI, rdna4.SImm(0))
	a.SCmpLtU32(sI, sD)
	a.SCBranchSCC0("dot_done")

	a.Label("dot_loop")
	a.VAddNcU32(vIdx, sI, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sD, vIdx) // idx < D
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("dot_skip")
	a.VLshlrevB32(vOff, rdna4.SImm(2), vIdx)
	a.SClause(1)
	a.GlobalLoadB32(vSh, vOff, sShWLo, 0)
	a.GlobalLoadB32(vX, vOff, sXLo, 0)
	a.SWaitLoadCnt(0)
	a.VFmaF32(vDotAcc, rdna4.VReg(vSh), rdna4.VReg(vX), rdna4.VReg(vDotAcc))
	a.Label("dot_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sI, sI, 256)
	a.SCmpLtU32(sI, sD)
	a.SCBranchSCC1("dot_loop")

	a.Label("dot_done")
	emitWave32SumF32(a, vDotAcc, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vOff, sSubID)
	a.VLshlrevB32(vOff, rdna4.SImm(2), vOff)
	a.DSStoreB32(vOff, vDotAcc, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Only Wave 0 performs Top-10, softmax, plan scatter, and ranges write.
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("done")

	// Step 2: Load 512 logits into vLog[0..15] via 4x GlobalLoadB128 (SClause(3)).
	a.VLshlrevB32(vOff, rdna4.SImm(4), vLane)
	a.SClause(3)
	for g := uint32(0); g < 4; g++ {
		a.GlobalLoadB128(vLog0+g*4, vOff, sRouterLo, int32(g*32*16))
	}
	a.SWaitLoadCnt(0)

	// Step 3: Register-only Top-10 selection (exact lower-ID tie-break).
	a.VMovB32(vMyTopV, rdna4.SImm(0))
	a.VMovB32(vMyTopI, rdna4.SImm(0))
	a.SMovB32(sK, rdna4.SImm(0))
	a.Label("top10_loop")

	// Per-lane max across 16 logits (strict '>' keeps lower ID on ties since logIdx ascends).
	a.VMovB32(vBestV, rdna4.VReg(vLog0))
	a.VLshlrevB32(vBestID, rdna4.SImm(2), vLane)
	for e := uint32(1); e < 16; e++ {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLane)
		if g*128+c <= 64 {
			a.VAddNcU32(vT0, rdna4.SImm(g*128+c), vT0)
		} else {
			a.VAddNcU32Lit(vT0, g*128+c, vT0)
		}
		a.VCmpGtF32(rdna4.VReg(vLog0+e), vBestV) // vLog[e] > bestV
		a.VCndMaskB32E64(vBestV, rdna4.VReg(vBestV), rdna4.VReg(vLog0+e), rdna4.RegVccLo)
		a.VCndMaskB32E64(vBestID, rdna4.VReg(vBestID), rdna4.VReg(vT0), rdna4.RegVccLo)
	}

	a.VMovB32(vT1, rdna4.VReg(vBestV)) // save per-lane bestV
	emitWave32MaxF32(a, vBestV, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VCmpEqF32(rdna4.VReg(vT1), vBestV) // origBestV == maxV
	a.VMovB32Lit(vT2, 512)
	a.VCndMaskB32E64(vT0, rdna4.VReg(vT2), rdna4.VReg(vBestID), rdna4.RegVccLo)
	emitWave32MinU32(a, vT0, vT1, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VReadFirstLaneB32(sWinID, vT0)

	// Capture winner into lane sK.
	a.VCmpEqU32(sK, vLane)
	a.VCndMaskB32E64(vMyTopV, rdna4.VReg(vMyTopV), rdna4.VReg(vBestV), rdna4.RegVccLo)
	a.VCndMaskB32E64(vMyTopI, rdna4.VReg(vMyTopI), rdna4.VReg(vT0), rdna4.RegVccLo)

	// Mask out winID across all 16 logits.
	for e := uint32(0); e < 16; e++ {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(vT1, rdna4.SImm(2), vLane)
		if g*128+c > 0 {
			if g*128+c <= 64 {
				a.VAddNcU32(vT1, rdna4.SImm(g*128+c), vT1)
			} else {
				a.VAddNcU32Lit(vT1, g*128+c, vT1)
			}
		}
		a.VCmpEqU32(sWinID, vT1)
		a.VCndMaskB32E64(vLog0+e, rdna4.VReg(vLog0+e), sNegInf, rdna4.RegVccLo)
	}

	a.SAddCoU32(sK, sK, rdna4.SImm(1))
	a.SCmpLtU32(sK, rdna4.SImm(10))
	a.SCBranchSCC1("top10_loop")

	// Step 4: Parallel 10-lane softmax in Wave 0.
	a.VReadFirstLaneB32(sMaxR, vMyTopV) // lane 0 holds max logit
	a.VSubF32Mod(vT0, rdna4.VReg(vMyTopV), sMaxR, 0)
	a.VMulF32(vT0, sLog2E, vT0)
	a.VExpF32(vT0, rdna4.VReg(vT0))
	a.VCmpGtU32(rdna4.SImm(10), vLane) // lane < 10
	a.VCndMaskB32E64(vT3, rdna4.SImm(0), rdna4.VReg(vT0), rdna4.RegVccLo)
	a.VMovB32(vT1, rdna4.VReg(vT3))
	emitWave32SumF32(a, vT1, vT2, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	emitExactFDiv32(a, vT2, rdna4.SFltPos1, vT1, vT0, vBestV, vBestID)
	a.VMulF32(vT3, rdna4.VReg(vT3), vT2) // vT3 = softmax weight

	// Step 5: Lanes 0..9 write BatchHitPlanEntry[0..9] (32 B each).
	a.VCmpGtU32(rdna4.SImm(10), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	// gBase = expGUBDA + eid * expGUStride
	a.VMulLoU32(vOut0+0, rdna4.VReg(vMyTopI), sExpGUStrLo)
	a.VMulHiU32(vOut0+1, rdna4.VReg(vMyTopI), sExpGUStrLo)
	a.VMulLoU32(vT0, rdna4.VReg(vMyTopI), sExpGUStrHi)
	a.VAddNcU32(vOut0+1, rdna4.VReg(vT0), vOut0+1)
	a.VAddCoU32(vOut0+0, rdna4.RegVccLo, rdna4.VReg(vOut0+0), sExpGULo)
	a.VAddCoCiU32(vOut0+1, sCarry, rdna4.VReg(vOut0+1), sExpGUHi, rdna4.RegVccLo)
	// uBase = gBase + expUpOff
	a.VAddCoU32(vOut0+2, rdna4.RegVccLo, rdna4.VReg(vOut0+0), sExpUpOffLo)
	a.VAddCoCiU32(vOut0+3, sCarry, rdna4.VReg(vOut0+1), sExpUpOffHi, rdna4.RegVccLo)
	// dBase = expDnBDA + eid * expDnStride
	a.VMulLoU32(vOut0+4, rdna4.VReg(vMyTopI), sExpDnStrLo)
	a.VMulHiU32(vOut0+5, rdna4.VReg(vMyTopI), sExpDnStrLo)
	a.VMulLoU32(vT0, rdna4.VReg(vMyTopI), sExpDnStrHi)
	a.VAddNcU32(vOut0+5, rdna4.VReg(vT0), vOut0+5)
	a.VAddCoU32(vOut0+4, rdna4.RegVccLo, rdna4.VReg(vOut0+4), sExpDnLo)
	a.VAddCoCiU32(vOut0+5, sCarry, rdna4.VReg(vOut0+5), sExpDnHi, rdna4.RegVccLo)
	a.VMovB32(vOut0+6, rdna4.VReg(vT3))
	a.VMovB32(vOut0+7, rdna4.SImm(0))
	a.VLshlrevB32(vOff, rdna4.SImm(5), vLane)
	a.SClause(1)
	a.GlobalStoreB128(vOff, vOut0+0, sPlanLo, 0)
	a.GlobalStoreB128(vOff, vOut0+4, sPlanLo, 16)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Step 6: Lane 0 sums smemDot[0..7] sequentially and writes BatchTokenRange[0].
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.SClause(7)
	for s := uint32(0); s < 8; s++ {
		a.DSLoadB32(vDot0+s, vOff, uint16(s*4))
	}
	a.SWaitDSCnt(0)
	for s := uint32(1); s < 8; s++ {
		a.VAddF32(vDot0+0, rdna4.VReg(vDot0+0), vDot0+s)
	}
	emitSigmoidF32(a, vOut0+2, vDot0+0, sLog2E)
	a.VMovB32(vOut0+0, rdna4.SImm(0))
	a.VMovB32(vOut0+1, rdna4.SImm(10))
	a.VMovB32(vOut0+3, rdna4.SImm(0))
	a.GlobalStoreB128(vOff, vOut0+0, sRangesLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMTPRouterTop10RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "mtp_router_top10",
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   64,
		LDSBytes:    64,
		MaxWGSize:   256,
		KernargSize: 88,
		WGPModeZero: true,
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
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(mtp_router_top10): %v", err))
	}
	return spec
}

// BuildGPURouterPlanRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for GPURouterPlanSpec(batchT).
// Grid = (1, 1, 1), localX = 128 (T=1..4), 160 (T=5), 192 (T=6), 224 (T=7), 256 (T=8 or dynamic T=0).
// Uses GPURouterPushConst (96 bytes).
//
// Preserves 100% of IR semantics including:
//   - Step 1: register-only Top-10 + parallel 10-lane softmax + Sigmoid(shDot)
//   - Step 1.25: ScopeSYS expTable lookup, ChosenEID pack, winSeq/ReadySeq load
//   - Step 1.5: maxGTT hybrid GTT-Direct promotion with duplicate reuse
//   - Step 2: parallel multi-wave dedup (zero-LDS emitWave32PrefixSumU32) or isSingle fast path,
//     ScopeSYS write of hdr[3] (MissCount) for CP COND_EXEC, IndirectGU/Dn/GU16
//   - Step 2.5: HitPlan/UniqPlan, HitReduce, RouteOut.Misses + ScopeSYS atomic sequence tag
//   - Step 2.6: X[t] -> XHost[t] copy for tokens with misses
//   - Step 3: non-posted PCIe fence + Sparse / FastPacked / ReadySeq++ doorbell
func BuildGPURouterPlanRawSpec(batchT int) rdna4.KernelSpec {
	isSingle := (batchT == 1)
	maxT := batchT
	localX := uint32(128)
	numWaves := uint32(4)
	if batchT <= 0 {
		maxT = 16
		localX = 256
		numWaves = 8
	} else if batchT == 5 {
		localX = 160
		numWaves = 5
	} else if batchT == 6 {
		localX = 192
		numWaves = 6
	} else if batchT == 7 {
		localX = 224
		numWaves = 7
	} else if batchT == 8 {
		localX = 256
		numWaves = 8
	}
	maxSlots := uint32(maxT * 10)
	dedupWaves := (maxSlots + 31) / 32

	// Deterministic 4-byte-aligned LDS layout (supports up to maxSlots = 160).
	align16 := func(x uint32) uint32 { return (x + 15) &^ 15 }
	ldsOff := uint32(0)
	allocLDS := func(nBytes uint32) uint16 {
		off := ldsOff
		ldsOff = align16(ldsOff + nBytes)
		return uint16(off)
	}
	ldsTopID := allocLDS(maxSlots * 4)
	ldsTopVal := allocLDS(maxSlots * 4)
	ldsTopWt := allocLDS(maxSlots * 4)
	ldsTokIdx := allocLDS(maxSlots * 4)
	ldsIsHit := allocLDS(maxSlots * 4)
	ldsIsGTT := allocLDS(maxSlots * 4)
	ldsHitIdx := allocLDS(maxSlots * 4)
	ldsBDAG := allocLDS(maxSlots * 8)
	ldsBDAU := allocLDS(maxSlots * 8)
	ldsBDAD := allocLDS(maxSlots * 8)
	ldsShSc := allocLDS(uint32(maxT) * 4)
	ldsHasMiss := allocLDS(uint32(maxT) * 4)
	ldsAnyGTT := allocLDS(4)
	ldsNextSeq := allocLDS(4)
	ldsMissCnt := allocLDS(4)
	var ldsHitPref, ldsMissPref, ldsWaveTot, ldsUCnt, ldsUniqIdx, ldsSubIdx, ldsHitEid uint16
	if !isSingle {
		ldsHitPref = allocLDS((maxSlots + 1) * 4)
		ldsMissPref = allocLDS((maxSlots + 1) * 4)
		ldsWaveTot = allocLDS(24 * 4)
		ldsUCnt = allocLDS(maxSlots * 4)
		ldsUniqIdx = allocLDS(maxSlots * 4)
		ldsSubIdx = allocLDS(maxSlots * 4)
		ldsHitEid = allocLDS(((maxSlots + 3) &^ 3) * 4)
	}
	totalLDS := align16(ldsOff)
	if totalLDS < 256 {
		totalLDS = 256
	}

	const (
		sRouterLo, sRouterHi   = 4, 5   // 0x00
		sShDotLo, sShDotHi     = 6, 7   // 0x08
		sExpTabLo, sExpTabHi   = 8, 9   // 0x10
		sPlanLo, sPlanHi       = 10, 11 // 0x18
		sRedLo, sRedHi         = 12, 13 // 0x20
		sRangeLo, sRangeHi     = 14, 15 // 0x28
		sHdrLo, sHdrHi         = 16, 17 // 0x30
		sOutLo, sOutHi         = 18, 19 // 0x38
		sBatchT                = 20     // 0x40
		sFlags                 = 21     // 0x44
		sXLo, sXHi             = 22, 23 // 0x48
		sXHostLo, sXHostHi     = 24, 25 // 0x50
		sWinSeqLo, sWinSeqHi   = 26, 27 // 0x58
		sSubID                 = 28
		sDynT                  = 29
		sTotalSlots            = 30
		sNumPairs              = 31
		sNextSeq               = 32
		sMissCnt               = 33
		sSaveExec              = 34
		sSaveExec2             = 35
		sPermX4Lo              = 36
		sPermX4Hi              = 37
		sPermX8Lo              = 38
		sPermX8Hi              = 39
		sHi16Mask              = 40
		sLog2E                 = 41
		sNegInf                = 42
		sTmp0                  = 43
		sTmp1                  = 44
		sTmp2                  = 45
		sTmp3                  = 46
		sLoop0                 = 47
		sLoop1                 = 48
		sK                     = 49
		sIsSparse              = 50
		sIsIndirect            = 51
		sIsFastPacked          = 52
		sIsLastLayer           = 53
		sLayerTag              = 54
		sUseWinSeq             = 55
		sMaxGTT                = 56
		sHasWinSeqPtr          = 57
		sHasXPtr               = 58
		sHasXHostPtr           = 59
		sLo16Sum               = 60
		sWaveTot               = 61
		sWinID                 = 62
		sMaxR                  = 63
		sTotHits               = 64
		sNumUniq               = 65
		sPromoted              = 66
		sAlready               = 67
		sMissCntF              = 68
		sZeroDyn               = 69
		sHasMissF              = 70
		sEndWords              = 71
		sNLines                = 72
		sRowBase               = 73
		sPacked                = 74
		sFastIdx               = 75
		sHOff                  = 76
		sMOff                  = 77
		sUOff                  = 78
	)

	const (
		vLid       = 0
		vLane      = 1
		vFenceAcc  = 2
		vT0        = 3
		vT1        = 4
		vT2        = 5
		vT3        = 6
		vT4        = 7
		vT5        = 8
		vT6        = 9
		vT7        = 10
		vBestV     = 11
		vBestID    = 12
		vMyTopV    = 13
		vMyTopI    = 14
		vOff       = 15
		// vLog0..vLog0+15 = 16..31 (reused in Step 2..3 for dedup/scatter/vec4 copy!)
		vLog0      = 16
		vB0        = 32 // 32..35 (4-aligned B128 temp)
		vB1        = 36 // 36..39 (4-aligned B128/B64 temp)
		// Step 2 dedup state (disjoint from Step 1 vLog0..vLog0+15)
		vLeader    = 16
		vSub       = 17
		vUCntLocal = 18
		vIsNew     = 19
		vHEx       = 20
		vMEx       = 21
		vUEx       = 22
		vMyHit     = 23
		vMyMiss    = 24
		vPrevCnt   = 25
		vUCntTmp   = 26
		vInc       = 27
		vFlag      = 28
		vIdx       = 29
		vSafeI     = 30
		vMyEid     = 31
		vExtra0    = 40
		vExtra1    = 41
		vExtra2    = 42
		vExtra3    = 43
	)

	ldsAddr := func(a *rdna4.Asm, vDst, vElemIdx uint32, base uint16) {
		a.VLshlrevB32(vDst, rdna4.SImm(2), vElemIdx)
		if base > 0 {
			a.VAddNcU32Lit(vDst, uint32(base), vDst)
		}
	}
	ldsAddr8 := func(a *rdna4.Asm, vDst, vElemIdx uint32, base uint16) {
		a.VLshlrevB32(vDst, rdna4.SImm(3), vElemIdx)
		if base > 0 {
			a.VAddNcU32Lit(vDst, uint32(base), vDst)
		}
	}
	ldsStoreU32 := func(a *rdna4.Asm, vElemIdx, vVal, vAddr uint32, base uint16) {
		a.VLshlrevB32(vAddr, rdna4.SImm(2), vElemIdx)
		a.DSStoreB32(vAddr, vVal, base)
	}
	ldsLoadU32 := func(a *rdna4.Asm, vDst, vElemIdx, vAddr uint32, base uint16) {
		a.VLshlrevB32(vAddr, rdna4.SImm(2), vElemIdx)
		a.DSLoadB32(vDst, vAddr, base)
	}
	ldsAddrS := func(a *rdna4.Asm, vDst, sElemIdx uint32, base uint16) {
		a.SLshlB32(sTmp3, sElemIdx, rdna4.SImm(2))
		a.VMovB32(vDst, sTmp3)
		if base > 0 {
			a.VAddNcU32Lit(vDst, uint32(base), vDst)
		}
	}
	ldsStoreS := func(a *rdna4.Asm, sElemIdx, vVal, vAddr uint32, base uint16) {
		a.SLshlB32(sTmp3, sElemIdx, rdna4.SImm(2))
		a.VMovB32(vAddr, sTmp3)
		a.DSStoreB32(vAddr, vVal, base)
	}
	ldsLoadS := func(a *rdna4.Asm, vDst, sElemIdx, vAddr uint32, base uint16) {
		a.SLshlB32(sTmp3, sElemIdx, rdna4.SImm(2))
		a.VMovB32(vAddr, sTmp3)
		a.DSLoadB32(vDst, vAddr, base)
	}
	_ = ldsAddr
	_ = ldsAddrS

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vT0)

	// Load 96-byte kernarg.
	a.SLoadB512(sRouterLo, 0, 0x00)
	a.SLoadB256(sBatchT, 0, 0x40)
	a.SWaitKMCnt(0)

	// Constants.
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sHi16Mask, 0xFFFF0000)
	a.SMovB32Lit(sLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(sNegInf, math.Float32bits(-3.4e38))

	if batchT > 0 {
		a.SMovB32(sDynT, rdna4.SImm(uint32(batchT)))
	} else {
		a.SMovB32(sDynT, sBatchT)
	}
	a.SMulI32(sTotalSlots, sDynT, rdna4.SImm(10))
	a.SLshrB32(sNumPairs, sTotalSlots, rdna4.SImm(1))

	// Decode flags (normalized to 0/1 booleans for safe SAndB32 with ptr flags!)
	a.SAndB32Lit(sIsSparse, sFlags, GPURouterFlagSparse)
	a.SCmpLgU32(sIsSparse, rdna4.SImm(0))
	a.SCSelectB32(sIsSparse, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(sIsIndirect, sFlags, GPURouterFlagIndirect)
	a.SCmpLgU32(sIsIndirect, rdna4.SImm(0))
	a.SCSelectB32(sIsIndirect, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(sIsFastPacked, sFlags, GPURouterFlagFastPacked)
	a.SCmpLgU32(sIsFastPacked, rdna4.SImm(0))
	a.SCSelectB32(sIsFastPacked, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(sIsLastLayer, sFlags, GPURouterFlagLastLayer)
	a.SCmpLgU32(sIsLastLayer, rdna4.SImm(0))
	a.SCSelectB32(sIsLastLayer, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(sLayerTag, sFlags, 0xFF)
	a.SLshrB32(sMaxGTT, sFlags, rdna4.SImm(GPURouterMaxGTTShift))
	a.SAndB32Lit(sMaxGTT, sMaxGTT, 0xFF)

	a.SOrB32(sTmp0, sWinSeqLo, sWinSeqHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasWinSeqPtr, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(sTmp0, sIsSparse, sIsFastPacked)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(sUseWinSeq, sTmp0, sHasWinSeqPtr)

	a.SOrB32(sTmp0, sXLo, sXHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasXPtr, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(sTmp0, sXHostLo, sXHostHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasXHostPtr, rdna4.SImm(1), rdna4.SImm(0))

	// =====================================================================
	// Step 1: Register-only Top-10 selection + parallel 10-lane softmax
	// =====================================================================
	a.SMovB32(sLoop0, sSubID)
	a.SCmpLtU32(sLoop0, sDynT)
	a.SCBranchSCC0("step1_done")

	a.Label("step1_tok_loop")
	// rOffV4 = t * 128 -> byte off = t * 2048 + lane * 16 + g * 512
	a.SLshlB32(sTmp0, sLoop0, rdna4.SImm(11))
	a.VLshlrevB32(vOff, rdna4.SImm(4), vLane)
	a.VAddNcU32(vOff, sTmp0, vOff)
	a.SClause(3)
	for g := uint32(0); g < 4; g++ {
		a.GlobalLoadB128(vLog0+g*4, vOff, sRouterLo, int32(g*512))
	}
	a.SWaitLoadCnt(0)

	// tBase10 = t * 10
	a.SMulI32(sTmp1, sLoop0, rdna4.SImm(10))
	a.SMovB32(sK, rdna4.SImm(0))
	a.Label("step1_k_loop")
	a.VMovB32(vBestV, rdna4.VReg(vLog0))
	a.VLshlrevB32(vBestID, rdna4.SImm(2), vLane)
	for e := uint32(1); e < 16; e++ {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(vT0, rdna4.SImm(2), vLane)
		if g*128+c <= 64 {
			a.VAddNcU32(vT0, rdna4.SImm(g*128+c), vT0)
		} else {
			a.VAddNcU32Lit(vT0, g*128+c, vT0)
		}
		a.VCmpGtF32(rdna4.VReg(vLog0+e), vBestV)
		a.VCndMaskB32E64(vBestV, rdna4.VReg(vBestV), rdna4.VReg(vLog0+e), rdna4.RegVccLo)
		a.VCndMaskB32E64(vBestID, rdna4.VReg(vBestID), rdna4.VReg(vT0), rdna4.RegVccLo)
	}
	a.VMovB32(vT1, rdna4.VReg(vBestV))
	emitWave32MaxF32(a, vBestV, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VCmpEqF32(rdna4.VReg(vT1), vBestV)
	a.VMovB32Lit(vT2, 512)
	a.VCndMaskB32E64(vT0, rdna4.VReg(vT2), rdna4.VReg(vBestID), rdna4.RegVccLo)
	emitWave32MinU32(a, vT0, vT1, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VReadFirstLaneB32(sWinID, vT0)

	// Lane 0 writes smemTopID/Val/TokIdx[tBase10 + k]
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SAddCoU32(sTmp2, sTmp1, sK)
	a.VMovB32(vT2, sLoop0)
	ldsStoreS(a, sTmp2, vT0, vOff, ldsTopID)
	ldsStoreS(a, sTmp2, vBestV, vOff, ldsTopVal)
	ldsStoreS(a, sTmp2, vT2, vOff, ldsTokIdx)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Mask out winID
	for e := uint32(0); e < 16; e++ {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(vT1, rdna4.SImm(2), vLane)
		if g*128+c > 0 {
			if g*128+c <= 64 {
				a.VAddNcU32(vT1, rdna4.SImm(g*128+c), vT1)
			} else {
				a.VAddNcU32Lit(vT1, g*128+c, vT1)
			}
		}
		a.VCmpEqU32(sWinID, vT1)
		a.VCndMaskB32E64(vLog0+e, rdna4.VReg(vLog0+e), sNegInf, rdna4.RegVccLo)
	}
	a.SAddCoU32(sK, sK, rdna4.SImm(1))
	a.SCmpLtU32(sK, rdna4.SImm(10))
	a.SCBranchSCC1("step1_k_loop")

	a.SWaitDSCnt(0)
	// Parallel 10-lane softmax
	ldsLoadS(a, vT1, sTmp1, vOff, ldsTopVal)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sMaxR, vT1)
	a.VCmpGtU32(rdna4.SImm(10), vLane) // lane < 10
	a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vLane), rdna4.RegVccLo)
	a.VAddNcU32(vT2, sTmp1, vT2)
	ldsLoadU32(a, vT3, vT2, vOff, ldsTopVal)
	a.SWaitDSCnt(0)
	a.VSubF32Mod(vT3, rdna4.VReg(vT3), sMaxR, 0)
	a.VMulF32(vT3, sLog2E, vT3)
	a.VExpF32(vT3, rdna4.VReg(vT3))
	a.VCmpGtU32(rdna4.SImm(10), vLane)
	a.VCndMaskB32E64(vMyTopV, rdna4.SImm(0), rdna4.VReg(vT3), rdna4.RegVccLo)
	a.VMovB32(vT1, rdna4.VReg(vMyTopV))
	emitWave32SumF32(a, vT1, vT2, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	emitExactFDiv32(a, vT2, rdna4.VReg(vMyTopV), vT1, vT0, vBestV, vBestID)
	a.VCmpGtU32(rdna4.SImm(10), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VAddNcU32(vT0, sTmp1, vLane)
	ldsStoreU32(a, vT0, vT2, vOff, ldsTopWt)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Lane 0 loads shDotAddr[t] and stores Sigmoid -> smemShSc[t].
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(sTmp2, sLoop0, rdna4.SImm(2))
	a.VMovB32(vOff, sTmp2)
	a.GlobalLoadB32(vT0, vOff, sShDotLo, 0)
	a.SWaitLoadCnt(0)
	emitSigmoidF32(a, vT0, vT0, sLog2E)
	a.VMovB32(vOff, sTmp2)
	a.DSStoreB32(vOff, vT0, ldsShSc)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	if batchT >= 1 && batchT <= 8 {
		// One token per wave for batchT <= 8
	} else {
		a.SAddCoU32(sLoop0, sLoop0, rdna4.SImm(numWaves))
		a.SCmpLtU32(sLoop0, sDynT)
		a.SCBranchSCC1("step1_tok_loop")
	}

	a.Label("step1_done")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// =====================================================================
	// Step 1.25: NextSeq load, ChosenEID pack, ExpTable lookup (ScopeSYS)
	// =====================================================================
	a.VMovB32(vFenceAcc, rdna4.SImm(0))

	// lid == 0: smemAnyGTT = 0; smemNextSeq = winSeq or atomicOr(out[0], 0) + 1
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("s125_not_w0")
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.VMovB32(vT0, rdna4.SImm(0))
	a.DSStoreB32(vOff, vT0, ldsAnyGTT)
	a.SCmpLgU32(sUseWinSeq, rdna4.SImm(0))
	a.SCBranchSCC0("s125_seq_atomic")
	a.GlobalLoadB32Ex(vT1, vOff, sWinSeqLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.SBranch("s125_seq_store")
	a.Label("s125_seq_atomic")
	a.GlobalAtomicOrB32(vT1, vOff, vT0, sOutLo, 0, true, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VAddNcU32(vT1, rdna4.SImm(1), vT1)
	a.Label("s125_seq_store")
	a.DSStoreB32(vOff, vT1, ldsNextSeq)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("s125_not_w0")

	// Pack ChosenEID pairs -> outAddr[4 + pi] (ScopeSYS)
	a.SMovB32(sLoop0, rdna4.SImm(0))
	a.SCmpLtU32(sLoop0, sNumPairs)
	a.SCBranchSCC0("pack_eid_done")
	a.Label("pack_eid_loop")
	a.VAddNcU32(vIdx, sLoop0, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNumPairs, vIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("pack_eid_skip")
	a.VLshlrevB32(vT0, rdna4.SImm(1), vIdx)
	a.VAddNcU32(vT1, rdna4.SImm(1), vT0)
	ldsLoadU32(a, vT2, vT0, vOff, ldsTopID)
	ldsLoadU32(a, vT3, vT1, vOff, ldsTopID)
	a.SWaitDSCnt(0)
	a.VLshlOrB32(vT2, rdna4.VReg(vT3), rdna4.SImm(16), rdna4.VReg(vT2))
	a.VAddNcU32(vOff, rdna4.SImm(4), vIdx)
	a.VLshlrevB32(vOff, rdna4.SImm(2), vOff)
	a.GlobalStoreB32Ex(vOff, vT2, sOutLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.Label("pack_eid_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoop0, sLoop0, localX)
	a.SCmpLtU32(sLoop0, sNumPairs)
	a.SCBranchSCC1("pack_eid_loop")
	a.Label("pack_eid_done")

	// ExpTable lookup (32 B/entry) for i in 0..totalSlots-1
	a.SMovB32(sLoop0, rdna4.SImm(0))
	a.SCmpLtU32(sLoop0, sTotalSlots)
	a.SCBranchSCC0("exptab_done")
	a.Label("exptab_loop")
	a.VAddNcU32(vIdx, sLoop0, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sTotalSlots, vIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("exptab_skip")
	ldsLoadU32(a, vT0, vIdx, vOff, ldsTopID)
	a.SWaitDSCnt(0)
	a.VLshlrevB32(vOff, rdna4.SImm(5), vT0) // eid * 32
	a.SClause(1)
	a.GlobalLoadB128Ex(vB0, vOff, sExpTabLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.GlobalLoadB64Ex(vB1, vOff, sExpTabLo, 16, rdna4.THDefault, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	// isGTT = (vB0 & 1) != 0; cleanBDAG = (vB0 & ~1, vB0+1)
	a.VAndB32(vT1, rdna4.SImm(1), vB0) // isGTT (0/1)
	a.VAndB32Lit(vB0, 0xFFFFFFFE, vB0) // cleanBDAG lo
	a.VOrB32(vT2, rdna4.VReg(vB0), vB0+1)
	a.VCmpNeU32(rdna4.SImm(0), vT2) // nz (incl. bit 0 cleared! wait: if bdaG==1, nz would be true!)
	// Preserve exact IR: nz = (origBDAG != 0)
	a.VOrB32(vT2, rdna4.VReg(vT2), vT1)
	a.VCmpNeU32(rdna4.SImm(0), vT2) // vcc = nz
	a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.SImm(1), rdna4.RegVccLo)
	// isVRAM = nz && !isGTT
	a.VSubNcU32(vT3, rdna4.SImm(1), vT1) // !isGTT (0/1)
	a.VAndB32(vT2, rdna4.VReg(vT2), vT3) // isVRAM (0/1)

	ldsAddr8(a, vOff, vIdx, ldsBDAG)
	a.DSStoreB64(vOff, vB0, 0)
	ldsAddr8(a, vOff, vIdx, ldsBDAU)
	a.DSStoreB64(vOff, vB0+2, 0)
	ldsAddr8(a, vOff, vIdx, ldsBDAD)
	a.DSStoreB64(vOff, vB1, 0)
	ldsStoreU32(a, vIdx, vT2, vOff, ldsIsHit)
	ldsStoreU32(a, vIdx, vT1, vOff, ldsIsGTT)
	// if isGTT: smemAnyGTT[0] = 1
	a.VCmpNeU32(rdna4.SImm(0), vT1)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("exptab_no_gtt")
	a.VMovB32(vOff, rdna4.SImm(0))
	a.VMovB32(vT4, rdna4.SImm(1))
	a.DSStoreB32(vOff, vT4, ldsAnyGTT)
	a.Label("exptab_no_gtt")
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)
	a.Label("exptab_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoop0, sLoop0, localX)
	a.SCmpLtU32(sLoop0, sTotalSlots)
	a.SCBranchSCC1("exptab_loop")
	a.Label("exptab_done")

	a.SWaitDSCnt(0)
	a.SBarrier()

	// =====================================================================
	// Step 1.5: Optional hybrid GTT-Direct promotion (lid == 0)
	// =====================================================================
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("s15_done")
	a.SCmpGtU32(sMaxGTT, rdna4.SImm(0))
	a.SCBranchSCC0("s15_done")
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.DSLoadB32(vT0, vOff, ldsAnyGTT)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sTmp0, vT0)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s15_restore")
	a.SMovB32(sPromoted, rdna4.SImm(0))
	a.SMovB32(sK, rdna4.SImm(0))
	a.Label("s15_k_loop")
	a.SCmpLtU32(sK, sTotalSlots)
	a.SCBranchSCC0("s15_restore")
	ldsLoadS(a, vT0, sK, vOff, ldsIsGTT)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sTmp0, vT0)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s15_k_next")
	ldsLoadS(a, vT1, sK, vOff, ldsTopID)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sTmp1, vT1) // kEid
	a.SMovB32(sAlready, rdna4.SImm(0))
	a.SMovB32(sLoop0, rdna4.SImm(0))
	a.Label("s15_j_loop")
	a.SCmpLtU32(sLoop0, sK)
	a.SCBranchSCC0("s15_j_done")
	ldsLoadS(a, vT2, sLoop0, vOff, ldsIsHit)
	ldsLoadS(a, vT3, sLoop0, vOff, ldsTopID)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sTmp2, vT2)
	a.SCmpLgU32(sTmp2, rdna4.SImm(0))
	a.SCBranchSCC0("s15_j_next")
	a.VReadFirstLaneB32(sTmp2, vT3)
	a.SCmpEqU32(sTmp2, sTmp1)
	a.SCBranchSCC0("s15_j_next")
	a.SMovB32(sAlready, rdna4.SImm(1))
	a.SBranch("s15_j_done")
	a.Label("s15_j_next")
	a.SAddCoU32(sLoop0, sLoop0, rdna4.SImm(1))
	a.SBranch("s15_j_loop")
	a.Label("s15_j_done")
	a.SCmpLgU32(sAlready, rdna4.SImm(0))
	a.SCBranchSCC0("s15_not_already")
	a.VMovB32(vT0, rdna4.SImm(1))
	ldsStoreS(a, sK, vT0, vOff, ldsIsHit)
	a.SBranch("s15_k_next")
	a.Label("s15_not_already")
	a.SCmpLtU32(sPromoted, sMaxGTT)
	a.SCBranchSCC0("s15_k_next")
	a.VMovB32(vT0, rdna4.SImm(1))
	ldsStoreS(a, sK, vT0, vOff, ldsIsHit)
	a.SAddCoU32(sPromoted, sPromoted, rdna4.SImm(1))
	a.Label("s15_k_next")
	a.SAddCoU32(sK, sK, rdna4.SImm(1))
	a.SBranch("s15_k_loop")
	a.Label("s15_restore")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("s15_done")

	a.SWaitDSCnt(0)
	a.SBarrier()

	// =====================================================================
	// Step 2: Dedup & slot assignment + MegaMoEHeader/RouteOut summary
	// =====================================================================
	if !isSingle {
		// Pack (isHit << 16) | (topID & 0xFFFF) into 16B-aligned ldsHitEid (pad tail with 0)
		// so s2_prev_loop & s2_cnt_loop read 4 entries per DSLoadB128 (8x fewer LDS stalls!).
		a.VCmpGtU32(sTotalSlots, vLid)
		a.VCndMaskB32E64(vSafeI, rdna4.SImm(0), rdna4.VReg(vLid), rdna4.RegVccLo)
		ldsLoadU32(a, vT0, vSafeI, vOff, ldsIsHit)
		ldsLoadU32(a, vT1, vSafeI, vOff, ldsTopID)
		a.SWaitDSCnt(0)
		a.VLshlOrB32(vT0, rdna4.VReg(vT0), rdna4.SImm(16), rdna4.VReg(vT1))
		a.VCmpGtU32(sTotalSlots, vLid)
		a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vT0), rdna4.RegVccLo)
		a.SAddCoU32(sTmp0, sTotalSlots, rdna4.SImm(3))
		a.SAndB32Lit(sTmp0, sTmp0, 0xFFFFFFFC)
		a.VCmpGtU32(sTmp0, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_skip_pack_he")
		ldsStoreU32(a, vLid, vT0, vOff, ldsHitEid)
		a.Label("s2_skip_pack_he")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
		a.SBarrier()

		a.VMovB32(vLeader, rdna4.SImm(0))
		a.VMovB32(vSub, rdna4.SImm(0))
		a.VMovB32(vUCntLocal, rdna4.SImm(1))
		a.VMovB32(vIsNew, rdna4.SImm(0))
		a.VMovB32(vMyHit, rdna4.SImm(0))
		a.VMovB32(vMyMiss, rdna4.SImm(0))

		a.SCmpLtU32(sSubID, rdna4.SImm(dedupWaves))
		a.SCBranchSCC0("s2_after_waves")

		// inSlots = (lid < totalSlots); safeI = inSlots ? lid : 0
		a.VCmpGtU32(sTotalSlots, vLid)
		a.VCndMaskB32E64(vSafeI, rdna4.SImm(0), rdna4.VReg(vLid), rdna4.RegVccLo)
		ldsLoadU32(a, vMyHit, vSafeI, vOff, ldsIsHit)
		a.SWaitDSCnt(0)
		a.VCmpGtU32(sTotalSlots, vLid)
		a.VCndMaskB32E64(vMyHit, rdna4.SImm(0), rdna4.VReg(vMyHit), rdna4.RegVccLo)
		a.VSubNcU32(vT0, rdna4.SImm(1), vMyHit)
		a.VCmpGtU32(sTotalSlots, vLid)
		a.VCndMaskB32E64(vMyMiss, rdna4.SImm(0), rdna4.VReg(vT0), rdna4.RegVccLo)

		// Prefix sums for hit and miss flags (full wave EXEC = 0xFFFFFFFF).
		emitWave32PrefixSumU32(a, vInc, vHEx, vMyHit, vT0, sLo16Sum, sWaveTot, sHi16Mask)
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.VMovB32(vT1, sWaveTot)
		ldsStoreS(a, sSubID, vT1, vOff, ldsWaveTot)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		emitWave32PrefixSumU32(a, vInc, vMEx, vMyMiss, vT0, sLo16Sum, sWaveTot, sHi16Mask)
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SAddCoU32(sTmp0, sSubID, rdna4.SImm(8))
		a.VMovB32(vT1, sWaveTot)
		ldsStoreS(a, sTmp0, vT1, vOff, ldsWaveTot)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Deduplication for hit lanes (myHit != 0)
		a.VCmpNeU32(rdna4.SImm(0), vMyHit)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_no_hit_lanes")
		ldsLoadU32(a, vMyEid, vSafeI, vOff, ldsTopID)
		a.SWaitDSCnt(0)
		a.VMovB32(vPrevCnt, rdna4.SImm(0))
		a.VMovB32(vLeader, rdna4.VReg(vSafeI))

		// j = 0, 4, 8, ... (maxSlotInWave - 1) via packed DSLoadB128(ldsHitEid)!
		a.SLshlB32(sTmp1, sSubID, rdna4.SImm(5))
		a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(31))
		a.SCmpLtU32(sTmp1, sTotalSlots)
		a.SCSelectB32(sTmp1, sTmp1, sTotalSlots)
		a.SMovB32(sLoop0, rdna4.SImm(0))
		a.Label("s2_prev_loop")
		a.SCmpLtU32(sLoop0, sTmp1)
		a.SCBranchSCC0("s2_prev_done")
		a.VCmpLtU32(sLoop0, vSafeI) // any lane needs this quad (j < safeI)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_prev_skip")
		a.SLshlB32(sTmp3, sLoop0, rdna4.SImm(2))
		a.VMovB32(vOff, sTmp3)
		a.DSLoadB128(vB0, vOff, ldsHitEid)
		a.SWaitDSCnt(0)
		for u := uint32(0); u < 4; u++ {
			a.VMovB32(vT3, sLoop0)
			if u > 0 {
				a.VAddNcU32(vT3, rdna4.SImm(u), vT3)
			}
			a.VCmpLtU32(rdna4.VReg(vT3), vSafeI) // j+u < safeI
			a.SMovB32(sTmp2, rdna4.RegVccLo)
			a.VLshrrevB32(vT0, rdna4.SImm(16), vB0+u)
			a.VCmpNeU32(rdna4.SImm(0), vT0)
			a.SAndB32(sTmp2, sTmp2, rdna4.RegVccLo)
			a.VAndB32Lit(vT1, 0xFFFF, vB0+u)
			a.VCmpEqU32(rdna4.VReg(vT1), vMyEid)
			a.SAndB32(sTmp2, sTmp2, rdna4.RegVccLo) // inRange && jHit && jEq
			a.VAndB32(vT2, rdna4.SImm(3), vPrevCnt)
			a.VCmpEqU32(rdna4.SImm(0), vT2)
			a.SAndB32(sTmp3, sTmp2, rdna4.RegVccLo) // (pc & 3) == 0
			a.VCndMaskB32E64(vLeader, rdna4.VReg(vLeader), rdna4.VReg(vT3), sTmp3)
			a.VAddNcU32(vT2, rdna4.SImm(1), vPrevCnt)
			a.VCndMaskB32E64(vPrevCnt, rdna4.VReg(vPrevCnt), rdna4.VReg(vT2), sTmp2)
		}
		a.Label("s2_prev_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
		a.SAddCoU32(sLoop0, sLoop0, rdna4.SImm(4))
		a.SBranch("s2_prev_loop")
		a.Label("s2_prev_done")

		a.VAndB32(vSub, rdna4.SImm(3), vPrevCnt)
		a.VCmpEqU32(rdna4.SImm(0), vSub)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_not_leader")
		a.VMovB32(vIsNew, rdna4.SImm(1))
		a.VMovB32(vUCntTmp, rdna4.SImm(1))
		// k = subID*32, subID*32+4, ... < totalSlots via packed DSLoadB128(ldsHitEid)!
		a.SLshlB32(sLoop0, sSubID, rdna4.SImm(5))
		a.Label("s2_cnt_loop")
		a.SCmpLtU32(sLoop0, sTotalSlots)
		a.SCBranchSCC0("s2_cnt_done")
		a.SAddCoU32(sTmp3, sLoop0, rdna4.SImm(3))
		a.VCmpGtU32(sTmp3, vSafeI) // max k in quad > safeI
		a.SAndSaveExecB32(sTmp1, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_cnt_skip")
		a.SLshlB32(sTmp3, sLoop0, rdna4.SImm(2))
		a.VMovB32(vOff, sTmp3)
		a.DSLoadB128(vB0, vOff, ldsHitEid)
		a.SWaitDSCnt(0)
		for u := uint32(0); u < 4; u++ {
			a.VMovB32(vT3, sLoop0)
			if u > 0 {
				a.VAddNcU32(vT3, rdna4.SImm(u), vT3)
			}
			a.VCmpGtU32(rdna4.VReg(vT3), vSafeI) // k+u > safeI
			a.SMovB32(sTmp2, rdna4.RegVccLo)
			a.VLshrrevB32(vT0, rdna4.SImm(16), vB0+u)
			a.VCmpNeU32(rdna4.SImm(0), vT0)
			a.SAndB32(sTmp2, sTmp2, rdna4.RegVccLo)
			a.VAndB32Lit(vT1, 0xFFFF, vB0+u)
			a.VCmpEqU32(rdna4.VReg(vT1), vMyEid)
			a.SAndB32(sTmp2, sTmp2, rdna4.RegVccLo)
			a.VCmpGtU32(rdna4.SImm(4), vUCntTmp)
			a.SAndB32(sTmp2, sTmp2, rdna4.RegVccLo)
			a.VAddNcU32(vT2, rdna4.SImm(1), vUCntTmp)
			a.VCndMaskB32E64(vUCntTmp, rdna4.VReg(vUCntTmp), rdna4.VReg(vT2), sTmp2)
		}
		a.Label("s2_cnt_skip")
		a.SMovB32(rdna4.RegExecLo, sTmp1)
		a.SAddCoU32(sLoop0, sLoop0, rdna4.SImm(4))
		a.SBranch("s2_cnt_loop")
		a.Label("s2_cnt_done")
		a.VMovB32(vUCntLocal, rdna4.VReg(vUCntTmp))
		a.Label("s2_not_leader")
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
		a.Label("s2_no_hit_lanes")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Unique prefix sum (full wave EXEC = 0xFFFFFFFF).
		emitWave32PrefixSumU32(a, vInc, vUEx, vIsNew, vT0, sLo16Sum, sWaveTot, sHi16Mask)
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SAddCoU32(sTmp0, sSubID, rdna4.SImm(16))
		a.VMovB32(vT1, sWaveTot)
		ldsStoreS(a, sTmp0, vT1, vOff, ldsWaveTot)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.Label("s2_after_waves")
		a.SWaitDSCnt(0)
		a.SBarrier()

		// lid == 0 initializes smemHitPref[0] = smemMissPref[0] = 0
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0("s2_no_p0")
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.VMovB32(vOff, rdna4.SImm(0))
		a.VMovB32(vT0, rdna4.SImm(0))
		a.DSStoreB32(vOff, vT0, ldsHitPref)
		a.DSStoreB32(vOff, vT0, ldsMissPref)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.Label("s2_no_p0")

		// Compute wave offsets (hOff, mOff, uOff) for this wave.
		a.SMovB32(sHOff, rdna4.SImm(0))
		a.SMovB32(sMOff, rdna4.SImm(0))
		a.SMovB32(sUOff, rdna4.SImm(0))
		if dedupWaves > 1 {
			a.SMovB32(sLoop0, rdna4.SImm(0))
			a.Label("s2_off_loop")
			a.SCmpLtU32(sLoop0, sSubID)
			a.SCBranchSCC0("s2_off_done")
			a.SCmpLtU32(sLoop0, rdna4.SImm(dedupWaves))
			a.SCBranchSCC0("s2_off_done")
			a.SAddCoU32(sTmp0, sLoop0, rdna4.SImm(8))
			a.SAddCoU32(sTmp1, sLoop0, rdna4.SImm(16))
			ldsLoadS(a, vT0, sLoop0, vOff, ldsWaveTot)
			ldsLoadS(a, vT1, sTmp0, vOff, ldsWaveTot)
			ldsLoadS(a, vT2, sTmp1, vOff, ldsWaveTot)
			a.SWaitDSCnt(0)
			a.VReadFirstLaneB32(sTmp0, vT0)
			a.VReadFirstLaneB32(sTmp1, vT1)
			a.VReadFirstLaneB32(sTmp2, vT2)
			a.SAddCoU32(sHOff, sHOff, sTmp0)
			a.SAddCoU32(sMOff, sMOff, sTmp1)
			a.SAddCoU32(sUOff, sUOff, sTmp2)
			a.SAddCoU32(sLoop0, sLoop0, rdna4.SImm(1))
			a.SBranch("s2_off_loop")
			a.Label("s2_off_done")
		}

		// Store smemHitIdx, smemHitPref, smemMissPref, smemUniqIdx, smemUCnt, smemSubIdx.
		a.VCmpGtU32(sTotalSlots, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_skip_pref_store")
		a.VAddNcU32(vT0, sHOff, vHEx) // myH
		a.VAddNcU32(vT1, sMOff, vMEx) // myM
		a.VAddNcU32(vT2, sUOff, vUEx) // myU
		a.VCmpNeU32(rdna4.SImm(0), vMyHit)
		a.VCndMaskB32E64(vT3, rdna4.VReg(vT1), rdna4.VReg(vT0), rdna4.RegVccLo)
		ldsStoreU32(a, vLid, vT3, vOff, ldsHitIdx)
		a.VAddNcU32(vT3, rdna4.SImm(1), vLid)
		a.VAddNcU32(vT0, rdna4.VReg(vT0), vMyHit)
		a.VAddNcU32(vT1, rdna4.VReg(vT1), vMyMiss)
		ldsStoreU32(a, vT3, vT0, vOff, ldsHitPref)
		ldsStoreU32(a, vT3, vT1, vOff, ldsMissPref)
		a.VCmpNeU32(rdna4.SImm(0), vIsNew)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_skip_new")
		ldsStoreU32(a, vLid, vT2, vOff, ldsUniqIdx)
		ldsStoreU32(a, vT2, vUCntLocal, vOff, ldsUCnt)
		a.VMovB32(vT4, rdna4.SImm(0))
		ldsStoreU32(a, vLid, vT4, vOff, ldsSubIdx)
		a.Label("s2_skip_new")
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
		a.Label("s2_skip_pref_store")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.SWaitDSCnt(0)
		a.SBarrier()

		// Non-leader hits inherit leader's uniqIdx.
		a.VCmpGtU32(sTotalSlots, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.VCmpNeU32(rdna4.SImm(0), vMyHit)
		a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
		a.VCmpNeU32(rdna4.SImm(0), vSub)
		a.SAndSaveExecB32(sTmp3, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_skip_sub")
		ldsLoadU32(a, vT0, vLeader, vOff, ldsUniqIdx)
		a.SWaitDSCnt(0)
		ldsStoreU32(a, vLid, vT0, vOff, ldsUniqIdx)
		ldsStoreU32(a, vLid, vSub, vOff, ldsSubIdx)
		a.Label("s2_skip_sub")
		a.SMovB32(rdna4.RegExecLo, sTmp3)
		a.SMovB32(rdna4.RegExecLo, sSaveExec2)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Per-token range scatter + smemHasMiss (lid < dynT).
		a.VCmpGtU32(sDynT, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("s2_skip_range")
		a.VMulLoU32(vT0, rdna4.VReg(vLid), rdna4.SImm(10))
		a.VAddNcU32(vT1, rdna4.SImm(10), vT0)
		ldsLoadU32(a, vB0+0, vT0, vOff, ldsHitPref)
		ldsLoadU32(a, vB0+1, vT1, vOff, ldsHitPref)
		ldsLoadU32(a, vT2, vT0, vOff, ldsMissPref)
		ldsLoadU32(a, vT3, vT1, vOff, ldsMissPref)
		ldsLoadU32(a, vB0+2, vLid, vOff, ldsShSc)
		a.SWaitDSCnt(0)
		a.VCmpGtU32(rdna4.VReg(vT3), vT2)
		a.VCndMaskB32E64(vT4, rdna4.SImm(0), rdna4.SImm(1), rdna4.RegVccLo)
		ldsStoreU32(a, vLid, vT4, vOff, ldsHasMiss)
		a.VMovB32(vB0+3, rdna4.SImm(0))
		a.VLshlrevB32(vOff, rdna4.SImm(4), vLid)
		a.GlobalStoreB128(vOff, vB0, sRangeLo, 0)
		a.Label("s2_skip_range")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		// Wave 0 / lane 0 writes MegaMoEHeader and MegaRouteOut summary.
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0("s2_no_hdr")
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SMovB32(sTotHits, rdna4.SImm(0))
		a.SMovB32(sMissCnt, rdna4.SImm(0))
		a.SMovB32(sNumUniq, rdna4.SImm(0))
		for w := uint32(0); w < dedupWaves; w++ {
			a.VMovB32(vOff, rdna4.SImm(0))
			a.SClause(2)
			a.DSLoadB32(vT0, vOff, ldsWaveTot+uint16(w*4))
			a.DSLoadB32(vT1, vOff, ldsWaveTot+uint16((8+w)*4))
			a.DSLoadB32(vT2, vOff, ldsWaveTot+uint16((16+w)*4))
			a.SWaitDSCnt(0)
			a.VReadFirstLaneB32(sTmp0, vT0)
			a.VReadFirstLaneB32(sTmp1, vT1)
			a.VReadFirstLaneB32(sTmp2, vT2)
			a.SAddCoU32(sTotHits, sTotHits, sTmp0)
			a.SAddCoU32(sMissCnt, sMissCnt, sTmp1)
			a.SAddCoU32(sNumUniq, sNumUniq, sTmp2)
		}
		a.VMovB32(vT0, sMissCnt)
		a.VMovB32(vOff, rdna4.SImm(0))
		a.DSStoreB32(vOff, vT0, ldsMissCnt)

		// hdr[0..3]: totHits, numUniq, dynT, missCnt (ScopeSYS on hdr[3]!)
		a.VMovB32(vB0+0, sTotHits)
		a.VMovB32(vB0+1, sNumUniq)
		a.VMovB32(vB0+2, sDynT)
		a.GlobalStoreB32(vOff, vB0+0, sHdrLo, 0)
		a.GlobalStoreB32(vOff, vB0+1, sHdrLo, 4)
		a.GlobalStoreB32(vOff, vB0+2, sHdrLo, 8)
		a.GlobalStoreB32Ex(vOff, vT0, sHdrLo, 12, rdna4.THDefault, rdna4.ScopeSYS)
		// hdr[4..9]: IndirectGU={160, numUniq, 1}, IndirectDn={160, numUniq, 1}
		a.VMovB32Lit(vB1+0, 160)
		a.VMovB32(vB1+1, sNumUniq)
		a.VMovB32(vB1+2, rdna4.SImm(1))
		a.GlobalStoreB32(vOff, vB1+0, sHdrLo, 16)
		a.GlobalStoreB32(vOff, vB1+1, sHdrLo, 20)
		a.GlobalStoreB32(vOff, vB1+2, sHdrLo, 24)
		a.GlobalStoreB32(vOff, vB1+0, sHdrLo, 28)
		a.GlobalStoreB32(vOff, vB1+1, sHdrLo, 32)
		a.GlobalStoreB32(vOff, vB1+2, sHdrLo, 36)
		// hdr[16..18]: IndirectGU16={40, numUniq, 1}
		a.VMovB32(vB1+0, rdna4.SImm(40))
		a.GlobalStoreB32(vOff, vB1+0, sHdrLo, 64)
		a.GlobalStoreB32(vOff, vB1+1, sHdrLo, 68)
		a.GlobalStoreB32(vOff, vB1+2, sHdrLo, 72)
		// out[1..3]: missCnt, totHits, numUniq (ScopeSYS)
		a.GlobalStoreB32Ex(vOff, vT0, sOutLo, 4, rdna4.THDefault, rdna4.ScopeSYS)
		a.GlobalStoreB32Ex(vOff, vB0+0, sOutLo, 8, rdna4.THDefault, rdna4.ScopeSYS)
		a.GlobalStoreB32Ex(vOff, vB0+1, sOutLo, 12, rdna4.THDefault, rdna4.ScopeSYS)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.Label("s2_no_hdr")
	} else {
		// isSingle (batchT == 1): 10 slots, lid == 0 loop matching IR identically.
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0("s2_single_done")
		a.VCmpEqU32(rdna4.SImm(0), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SMovB32(sTotHits, rdna4.SImm(0))
		a.SMovB32(sMissCnt, rdna4.SImm(0))
		a.SMovB32(sK, rdna4.SImm(0))
		a.Label("s2_single_loop")
		ldsLoadS(a, vT0, sK, vOff, ldsIsHit)
		a.SWaitDSCnt(0)
		a.VReadFirstLaneB32(sTmp0, vT0)
		a.SCmpLgU32(sTmp0, rdna4.SImm(0))
		a.SCBranchSCC0("s2_single_miss")
		a.VMovB32(vT1, sTotHits)
		ldsStoreS(a, sK, vT1, vOff, ldsHitIdx)
		a.SAddCoU32(sTotHits, sTotHits, rdna4.SImm(1))
		a.SBranch("s2_single_next")
		a.Label("s2_single_miss")
		a.VMovB32(vT1, sMissCnt)
		ldsStoreS(a, sK, vT1, vOff, ldsHitIdx)
		a.SAddCoU32(sMissCnt, sMissCnt, rdna4.SImm(1))
		a.Label("s2_single_next")
		a.SAddCoU32(sK, sK, rdna4.SImm(1))
		a.SCmpLtU32(sK, rdna4.SImm(10))
		a.SCBranchSCC1("s2_single_loop")

		a.VMovB32(vOff, rdna4.SImm(0))
		a.SCmpGtU32(sMissCnt, rdna4.SImm(0))
		a.SCSelectB32(sTmp0, rdna4.SImm(1), rdna4.SImm(0))
		a.VMovB32(vT0, sTmp0)
		a.DSStoreB32(vOff, vT0, ldsHasMiss)
		a.VMovB32(vT1, sMissCnt)
		a.DSStoreB32(vOff, vT1, ldsMissCnt)

		a.DSLoadB32(vB0+2, vOff, ldsShSc)
		a.SWaitDSCnt(0)
		a.VMovB32(vB0+0, rdna4.SImm(0))
		a.VMovB32(vB0+1, sTotHits)
		a.VMovB32(vB0+3, rdna4.SImm(0))
		a.GlobalStoreB128(vOff, vB0, sRangeLo, 0)

		// hdr[0..3] (ScopeSYS on hdr[3]!)
		a.VMovB32(vB0+0, sTotHits)
		a.VMovB32(vB0+1, rdna4.SImm(0))
		a.VMovB32(vB0+2, sDynT)
		a.GlobalStoreB32(vOff, vB0+0, sHdrLo, 0)
		a.GlobalStoreB32(vOff, vB0+1, sHdrLo, 4)
		a.GlobalStoreB32(vOff, vB0+2, sHdrLo, 8)
		a.GlobalStoreB32Ex(vOff, vT1, sHdrLo, 12, rdna4.THDefault, rdna4.ScopeSYS)
		// hdr[4..9]
		a.VMovB32Lit(vB1+0, 160)
		a.VMovB32(vB1+1, sTotHits)
		a.VMovB32(vB1+2, rdna4.SImm(1))
		a.VMovB32(vB1+3, rdna4.SImm(0))
		a.GlobalStoreB32(vOff, vB1+0, sHdrLo, 16)
		a.GlobalStoreB32(vOff, vB1+1, sHdrLo, 20)
		a.GlobalStoreB32(vOff, vB1+2, sHdrLo, 24)
		a.GlobalStoreB32(vOff, vB1+0, sHdrLo, 28)
		a.GlobalStoreB32(vOff, vB1+3, sHdrLo, 32)
		a.GlobalStoreB32(vOff, vB1+2, sHdrLo, 36)
		// out[1..3] (ScopeSYS)
		a.GlobalStoreB32Ex(vOff, vT1, sOutLo, 4, rdna4.THDefault, rdna4.ScopeSYS)
		a.GlobalStoreB32Ex(vOff, vB0+0, sOutLo, 8, rdna4.THDefault, rdna4.ScopeSYS)
		a.GlobalStoreB32Ex(vOff, vB1+3, sOutLo, 12, rdna4.THDefault, rdna4.ScopeSYS)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.Label("s2_single_done")
	}

	a.SWaitDSCnt(0)
	a.SBarrier()

	// =====================================================================
	// Step 2.5: Scatter HitPlan/UniqPlan, HitReduce, RouteOut.Misses, IndirectWait
	// =====================================================================
	a.VMovB32(vOff, rdna4.SImm(0))
	a.SClause(1)
	a.DSLoadB32(vT0, vOff, ldsNextSeq)
	a.DSLoadB32(vT1, vOff, ldsMissCnt)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sNextSeq, vT0)
	a.VReadFirstLaneB32(sMissCnt, vT1)

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("s25_no_hdr")
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.SAndB32(sTmp0, sIsIndirect, sHasWinSeqPtr)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s25_seq_use_next")
	a.GlobalLoadB32Ex(vT0, vOff, sWinSeqLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.SBranch("s25_seq_write")
	a.Label("s25_seq_use_next")
	a.VMovB32(vT0, sNextSeq)
	a.Label("s25_seq_write")
	a.GlobalStoreB32(vOff, vT0, sHdrLo, 40) // hdr[10] = NextSeq
	a.SCmpEqU32(sMissCnt, rdna4.SImm(0))
	a.SCSelectB32(sTmp1, rdna4.SImm(0), rdna4.SImm(1))
	a.VMovB32(vB0+0, sTmp1)
	a.VMovB32(vB0+1, rdna4.SImm(1))
	a.VMovB32(vB0+2, rdna4.SImm(1))
	a.GlobalStoreB32(vOff, vB0+0, sHdrLo, 48) // hdr[12] = IndirectWait.x
	a.GlobalStoreB32(vOff, vB0+1, sHdrLo, 52) // hdr[13]
	a.GlobalStoreB32(vOff, vB0+2, sHdrLo, 56) // hdr[14]
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("s25_no_hdr")

	a.SMovB32(sLoop0, rdna4.SImm(0))
	a.SCmpLtU32(sLoop0, sTotalSlots)
	a.SCBranchSCC0("s25_scatter_done")
	a.Label("s25_scatter_loop")
	a.VAddNcU32(vIdx, sLoop0, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sTotalSlots, vIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("s25_scatter_skip")

	ldsLoadU32(a, vMyHit, vIdx, vOff, ldsIsHit)
	ldsLoadU32(a, vT0, vIdx, vOff, ldsTopWt)
	ldsLoadU32(a, vT1, vIdx, vOff, ldsTokIdx)
	ldsLoadU32(a, vT2, vIdx, vOff, ldsHitIdx)
	a.SWaitDSCnt(0)

	// Hits branch
	a.VCmpNeU32(rdna4.SImm(0), vMyHit)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("s25_hits_done")
	if isSingle {
		ldsAddr8(a, vOff, vIdx, ldsBDAG)
		a.DSLoadB64(vB0+0, vOff, 0)
		ldsAddr8(a, vOff, vIdx, ldsBDAU)
		a.DSLoadB64(vB0+2, vOff, 0)
		ldsAddr8(a, vOff, vIdx, ldsBDAD)
		a.DSLoadB64(vB1+0, vOff, 0)
		a.SWaitDSCnt(0)
		a.VMovB32(vB1+2, rdna4.VReg(vT0))
		a.VMovB32(vB1+3, rdna4.VReg(vT1))
		a.VLshlrevB32(vOff, rdna4.SImm(5), vT2) // slot * 32
		a.SClause(1)
		a.GlobalStoreB128(vOff, vB0, sPlanLo, 0)
		a.GlobalStoreB128(vOff, vB1, sPlanLo, 16)
	} else {
		// redAddr[slot*2] = slot, redAddr[slot*2+1] = wt
		a.VMovB32(vB0+0, rdna4.VReg(vT2))
		a.VMovB32(vB0+1, rdna4.VReg(vT0))
		a.VLshlrevB32(vOff, rdna4.SImm(3), vT2) // slot * 8
		a.GlobalStoreB64(vOff, vB0, sRedLo, 0)

		ldsLoadU32(a, vT3, vIdx, vOff, ldsUniqIdx) // u
		ldsLoadU32(a, vT4, vIdx, vOff, ldsSubIdx)  // c
		a.SWaitDSCnt(0)
		a.VLshlrevB32(vOff, rdna4.SImm(6), vT3) // u * 64
		a.VLshlAddU32(vOff, rdna4.VReg(vT4), rdna4.SImm(2), rdna4.VReg(vOff))
		a.SClause(1)
		a.GlobalStoreB32(vOff, vT1, sPlanLo, 32) // plan[u*16 + 8 + c] = t
		a.GlobalStoreB32(vOff, vT2, sPlanLo, 48) // plan[u*16 + 12 + c] = slot

		// Leader (c == 0) writes BDAs, uCnt, and pads remaining slots up to 4.
		a.VCmpEqU32(rdna4.SImm(0), vT4)
		a.SAndSaveExecB32(sTmp3, rdna4.RegVccLo)
		a.SCBranchExecZ("s25_not_u_leader")
		ldsAddr8(a, vOff, vIdx, ldsBDAG)
		a.DSLoadB64(vB0+0, vOff, 0)
		ldsAddr8(a, vOff, vIdx, ldsBDAU)
		a.DSLoadB64(vB0+2, vOff, 0)
		ldsAddr8(a, vOff, vIdx, ldsBDAD)
		a.DSLoadB64(vB1+0, vOff, 0)
		ldsLoadU32(a, vT5, vT3, vOff, ldsUCnt) // cnt
		a.SWaitDSCnt(0)
		a.VLshlrevB32(vOff, rdna4.SImm(6), vT3) // u * 64
		a.GlobalStoreB128(vOff, vB0, sPlanLo, 0)
		a.GlobalStoreB64(vOff, vB1, sPlanLo, 16)
		a.GlobalStoreB32(vOff, vT5, sPlanLo, 24) // plan[u*16 + 6] = cnt
		for j := uint32(1); j < 4; j++ {
			a.VCmpGeU32(rdna4.SImm(j), vT5) // j >= cnt
			a.SAndSaveExecB32(sTmp2, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("s25_pad_skip_%d", j))
			a.GlobalStoreB32(vOff, vT1, sPlanLo, int32((8+j)*4))
			a.GlobalStoreB32(vOff, vT2, sPlanLo, int32((12+j)*4))
			a.Label(fmt.Sprintf("s25_pad_skip_%d", j))
			a.SMovB32(rdna4.RegExecLo, sTmp2)
		}
		a.Label("s25_not_u_leader")
		a.SMovB32(rdna4.RegExecLo, sTmp3)
	}
	a.Label("s25_hits_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)

	// Misses branch
	a.VCmpEqU32(rdna4.SImm(0), vMyHit)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("s25_misses_done")
	ldsLoadU32(a, vT3, vIdx, vOff, ldsTopID) // eid
	a.SWaitDSCnt(0)
	a.VLshlrevB32(vOff, rdna4.SImm(4), vT2) // slot * 16
	a.VAddNcU32Lit(vOff, 84*4, vOff)        // (84 + slot*4) * 4
	a.GlobalStoreB32Ex(vOff, vT3, sOutLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.GlobalStoreB32Ex(vOff, vT1, sOutLo, 4, rdna4.THDefault, rdna4.ScopeSYS)
	a.GlobalStoreB32Ex(vOff, vT0, sOutLo, 8, rdna4.THDefault, rdna4.ScopeSYS)
	a.SWaitStoreCnt(0)
	a.VMovB32(vT4, sNextSeq)
	a.GlobalAtomicSwapB32(vT5, vOff, vT4, sOutLo, 12, true, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VOrB32(vFenceAcc, rdna4.VReg(vFenceAcc), vT5)
	a.Label("s25_misses_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)

	a.Label("s25_scatter_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoop0, sLoop0, localX)
	a.SCmpLtU32(sLoop0, sTotalSlots)
	a.SCBranchSCC1("s25_scatter_loop")
	a.Label("s25_scatter_done")

	// =====================================================================
	// Step 2.6: Copy X[t] -> XHost[t] for tokens with misses
	// =====================================================================
	a.SAndB32(sTmp0, sHasXPtr, sHasXHostPtr)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s26_done")
	a.SMovB32(sLoop0, rdna4.SImm(0))
	a.Label("s26_tok_loop")
	a.SCmpLtU32(sLoop0, sDynT)
	a.SCBranchSCC0("s26_done")
	ldsLoadS(a, vT0, sLoop0, vOff, ldsHasMiss)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sTmp0, vT0)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s26_tok_next")
	a.SMulI32Lit(sRowBase, sLoop0, 640)
	a.SMovB32(sLoop1, rdna4.SImm(0))
	a.Label("s26_v_loop")
	a.VAddNcU32(vIdx, sLoop1, vLid)
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.VMovB32Lit(vT0, 640)
	a.VCmpGtU32(rdna4.VReg(vT0), vIdx)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("s26_v_skip")
	a.VAddNcU32(vOff, sRowBase, vIdx)
	a.VLshlrevB32(vOff, rdna4.SImm(4), vOff)
	a.GlobalLoadB128(vB0, vOff, sXLo, 0)
	a.SWaitLoadCnt(0)
	a.GlobalStoreB128Ex(vOff, vB0, sXHostLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.Label("s26_v_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32Lit(sLoop1, sLoop1, localX)
	a.SCmpLtU32Lit(sLoop1, 640)
	a.SCBranchSCC1("s26_v_loop")
	a.Label("s26_tok_next")
	a.SAddCoU32(sLoop0, sLoop0, rdna4.SImm(1))
	a.SBranch("s26_tok_loop")
	a.Label("s26_done")

	// =====================================================================
	// Step 3: Non-posted PCIe fence + Doorbell
	// =====================================================================
	// missCntF = hdrAddr[3] (ScopeDEV)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.GlobalLoadB32Ex(vT0, vOff, sHdrLo, 12, rdna4.THDefault, rdna4.ScopeDEV)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sMissCntF, vT0)
	a.SCmpLgU32(sMissCntF, rdna4.SImm(0))
	a.SCSelectB32(sHasMissF, rdna4.SImm(1), rdna4.SImm(0))
	a.SMovB32Lit(sTmp0, 1000000)
	a.SCmpGtU32(sMissCntF, sTmp0)
	a.SCSelectB32(sZeroDyn, rdna4.SImm(1), rdna4.SImm(0))

	emitFenceRouteOutLines := func(lblSkip string) {
		a.SAddCoU32(sEndWords, sNumPairs, rdna4.SImm(4))
		a.SAddCoU32(sNLines, sEndWords, rdna4.SImm(15))
		a.SLshrB32(sNLines, sNLines, rdna4.SImm(4))
		a.VCmpGtU32(sNLines, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(lblSkip)
		a.VLshlrevB32(vOff, rdna4.SImm(6), vLid) // lid * 16 * 4
		a.VCmpEqU32(rdna4.SImm(0), vLid)
		a.VCndMaskB32E64(vOff, rdna4.VReg(vOff), rdna4.SImm(4), rdna4.RegVccLo)
		a.VMovB32(vT0, sZeroDyn)
		a.GlobalAtomicOrB32(vT1, vOff, vT0, sOutLo, 0, true, rdna4.ScopeSYS)
		a.SWaitLoadCnt(0)
		a.VOrB32(vFenceAcc, rdna4.VReg(vFenceAcc), vT1)
		a.Label(lblSkip)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	emitRingDoorbell := func(prefix string) {
		a.SAndB32(sTmp0, sIsSparse, sHasWinSeqPtr)
		a.SCmpLgU32(sTmp0, rdna4.SImm(0))
		a.SCBranchSCC0(prefix + "_not_sparse")
		a.VMovB32(vOff, rdna4.SImm(0))
		a.VMovB32(vT0, sMissCnt)
		a.GlobalStoreB32Ex(vOff, vT0, sWinSeqLo, 17*4, rdna4.THDefault, rdna4.ScopeSYS)
		a.SWaitStoreCnt(0)
		a.SLshlB32(sPacked, sNextSeq, rdna4.SImm(8))
		a.SOrB32(sPacked, sPacked, sLayerTag)
		a.VMovB32(vT0, sPacked)
		a.GlobalAtomicSwapB32(vT1, vOff, vT0, sWinSeqLo, 16*4, false, rdna4.ScopeSYS)
		a.SBranch(prefix + "_done")

		a.Label(prefix + "_not_sparse")
		a.SAndB32(sTmp0, sIsFastPacked, sHasWinSeqPtr)
		a.SCmpLgU32(sTmp0, rdna4.SImm(0))
		a.SCBranchSCC0(prefix + "_readyseq")
		a.SAddCoU32(sFastIdx, sLayerTag, rdna4.SImm(2))
		a.SLshlB32(sFastIdx, sFastIdx, rdna4.SImm(6)) // ((layerTag+2)<<4)*4
		a.VMovB32(vOff, sFastIdx)
		a.SLshlB32(sPacked, sNextSeq, rdna4.SImm(8))
		a.SAndB32Lit(sTmp1, sMissCnt, 0xFF)
		a.SOrB32(sPacked, sPacked, sTmp1)
		a.VMovB32(vT0, sPacked)
		a.GlobalAtomicSwapB32(vT1, vOff, vT0, sWinSeqLo, 0, false, rdna4.ScopeSYS)
		a.SBranch(prefix + "_done")

		a.Label(prefix + "_readyseq")
		a.VMovB32(vOff, rdna4.SImm(0))
		a.VMovB32(vT0, rdna4.SImm(1))
		a.GlobalAtomicAddU32(vT1, vOff, vT0, sOutLo, 0, false, rdna4.ScopeSYS)
		a.Label(prefix + "_done")
	}

	// Branch 1: useWinSeqDirect && missCntF == 0
	a.SCmpLgU32(sUseWinSeq, rdna4.SImm(0))
	a.SCBranchSCC0("s3_not_sparse_nomiss")
	a.SCmpEqU32(sMissCntF, rdna4.SImm(0))
	a.SCBranchSCC0("s3_not_sparse_nomiss")
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("done")
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCmpLgU32(sIsFastPacked, rdna4.SImm(0))
	a.SCBranchSCC0("s3_b1_sparse")
	a.SAddCoU32(sFastIdx, sLayerTag, rdna4.SImm(2))
	a.SLshlB32(sFastIdx, sFastIdx, rdna4.SImm(6))
	a.VMovB32(vOff, sFastIdx)
	a.SLshlB32(sPacked, sNextSeq, rdna4.SImm(8))
	a.VMovB32(vT0, sPacked)
	a.GlobalAtomicSwapB32(vT1, vOff, vT0, sWinSeqLo, 0, false, rdna4.ScopeSYS)
	a.SBranch("s3_b1_done")
	a.Label("s3_b1_sparse")
	a.SCmpLgU32(sIsLastLayer, rdna4.SImm(0))
	a.SCBranchSCC0("s3_b1_done")
	a.SWaitStoreCnt(0)
	a.SWaitLoadCntDSCnt(0, 0)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.SLshlB32(sPacked, sNextSeq, rdna4.SImm(8))
	a.SOrB32(sPacked, sPacked, rdna4.SImm(48))
	a.VMovB32(vT0, sPacked)
	a.GlobalAtomicSwapB32(vT1, vOff, vT0, sWinSeqLo, 16*4, false, rdna4.ScopeSYS)
	a.Label("s3_b1_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("done")

	// Branch 2: fastNoMiss (missCntF == 0 && numPairs < 33)
	a.Label("s3_not_sparse_nomiss")
	a.SCmpEqU32(sMissCntF, rdna4.SImm(0))
	a.SCBranchSCC0("s3_general")
	a.SCmpLtU32(sNumPairs, rdna4.SImm(33))
	a.SCBranchSCC0("s3_general")
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("done")
	a.SWaitStoreCnt(0)
	a.SWaitLoadCntDSCnt(0, 0)
	emitFenceRouteOutLines("s3_b2_fskip")
	emitWave32SumU32(a, vFenceAcc, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.GlobalStoreB32(vOff, vFenceAcc, sHdrLo, 44) // hdr[11] = FenceSink
	emitRingDoorbell("s3_b2_db")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("done")

	// Branch 3: general path
	a.Label("s3_general")
	a.SWaitStoreCnt(0)
	a.SWaitLoadCntDSCnt(0, 0)
	a.SBarrier()
	emitFenceRouteOutLines("s3_b3_fskip")

	// Fence XHost lines when hasMissF && xHostAddr != 0 (lane < 4).
	a.SAndB32(sTmp0, sHasMissF, sHasXHostPtr)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s3_b3_no_xfence")
	a.VCmpGtU32(rdna4.SImm(4), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(sTmp1, sSubID, rdna4.SImm(2))
	a.VAddNcU32(vOff, sTmp1, vLane)
	a.VLshlrevB32(vOff, rdna4.SImm(8), vOff) // chanIdx * 64 * 4
	a.VMovB32(vT0, sZeroDyn)
	a.GlobalAtomicOrB32(vT1, vOff, vT0, sXHostLo, 0, true, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VOrB32(vFenceAcc, rdna4.VReg(vFenceAcc), vT1)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("s3_b3_no_xfence")

	emitWave32SumU32(a, vFenceAcc, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	ldsStoreS(a, sSubID, vFenceAcc, vOff, ldsTopID)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("s3_b3_sync")
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vOff, rdna4.SImm(0))
	a.SClause(uint16(numWaves - 1))
	for w := uint32(0); w < numWaves; w++ {
		a.DSLoadB32(vB0+w, vOff, ldsTopID+uint16(w*4))
	}
	a.SWaitDSCnt(0)
	for w := uint32(1); w < numWaves; w++ {
		a.VOrB32(vB0+0, rdna4.VReg(vB0+0), vB0+w)
	}
	a.GlobalStoreB32(vOff, vB0+0, sHdrLo, 44)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("s3_b3_sync")
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("done")
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	emitRingDoorbell("s3_b3_db")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGPURouterPlanRawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:        fmt.Sprintf("GPURouterPlan_B%d", batchT),
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   88,
		LDSBytes:    totalLDS,
		MaxWGSize:   localX,
		KernargSize: 96,
		WGPModeZero: true,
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
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GPURouterPlan_B%d): %v", batchT, err))
	}
	return spec
}
