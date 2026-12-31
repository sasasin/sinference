package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	grpSRouterLo     = 4
	grpSShDotLo      = 6
	grpSExpTabLo     = 8
	grpSPlanLo       = 10
	grpSRedLo        = 12
	grpSRangeLo      = 14
	grpSHdrLo        = 16
	grpSOutLo        = 18
	grpSBatchT       = 20
	grpSFlags        = 21
	grpSXLo          = 22
	grpSXHi          = 23
	grpSXHostLo      = 24
	grpSXHostHi      = 25
	grpSWinSeqLo     = 26
	grpSWinSeqHi     = 27
	grpSSubID        = 28
	grpSDynT         = 29
	grpSTotalSlots   = 30
	grpSNumPairs     = 31
	grpSNextSeq      = 32
	grpSMissCnt      = 33
	grpSSaveExec     = 34
	grpSSaveExec2    = 35
	grpSPermX4Lo     = 36
	grpSPermX4Hi     = 37
	grpSPermX8Lo     = 38
	grpSPermX8Hi     = 39
	grpSHi16Mask     = 40
	grpSLog2E        = 41
	grpSNegInf       = 42
	grpSTmp0         = 43
	grpSTmp1         = 44
	grpSTmp2         = 45
	grpSTmp3         = 46
	grpSLoop0        = 47
	grpSLoop1        = 48
	grpSK            = 49
	grpSIsSparse     = 50
	grpSIsIndirect   = 51
	grpSIsFastPacked = 52
	grpSIsLastLayer  = 53
	grpSLayerTag     = 54
	grpSUseWinSeq    = 55
	grpSMaxGTT       = 56
	grpSHasWinSeqPtr = 57
	grpSHasXPtr      = 58
	grpSHasXHostPtr  = 59
	grpSLo16Sum      = 60
	grpSWaveTot      = 61
	grpSWinID        = 62
	grpSMaxR         = 63
	grpSTotHits      = 64
	grpSNumUniq      = 65
	grpSPromoted     = 66
	grpSAlready      = 67
	grpSMissCntF     = 68
	grpSZeroDyn      = 69
	grpSHasMissF     = 70
	grpSEndWords     = 71
	grpSNLines       = 72
	grpSRowBase      = 73
	grpSPacked       = 74
	grpSFastIdx      = 75
	grpSHOff         = 76
	grpSMOff         = 77
	grpSUOff         = 78

	grpVLid       = 0
	grpVLane      = 1
	grpVFenceAcc  = 2
	grpVT0        = 3
	grpVT1        = 4
	grpVT2        = 5
	grpVT3        = 6
	grpVT4        = 7
	grpVT5        = 8
	grpVBestV     = 11
	grpVBestID    = 12
	grpVMyTopV    = 13
	grpVMyTopI    = 14
	grpVOff       = 15
	grpVLog0      = 16
	grpVB0        = 32
	grpVB1        = 36
	grpVLeader    = 16
	grpVSub       = 17
	grpVUCntLocal = 18
	grpVIsNew     = 19
	grpVHEx       = 20
	grpVMEx       = 21
	grpVUEx       = 22
	grpVMyHit     = 23
	grpVMyMiss    = 24
	grpVPrevCnt   = 25
	grpVUCntTmp   = 26
	grpVInc       = 27
	grpVIdx       = 29
	grpVSafeI     = 30
	grpVMyEid     = 31
)

type gpuRouterPlanBuilder struct {
	a           *rdna4.Asm
	batchT      int
	isSingle    bool
	maxT        int
	localX      uint32
	numWaves    uint32
	maxSlots    uint32
	dedupWaves  uint32
	ldsTopID    uint16
	ldsTopVal   uint16
	ldsTopWt    uint16
	ldsTokIdx   uint16
	ldsIsHit    uint16
	ldsIsGTT    uint16
	ldsHitIdx   uint16
	ldsBDAG     uint16
	ldsBDAU     uint16
	ldsBDAD     uint16
	ldsShSc     uint16
	ldsHasMiss  uint16
	ldsAnyGTT   uint16
	ldsNextSeq  uint16
	ldsMissCnt  uint16
	ldsHitPref  uint16
	ldsMissPref uint16
	ldsWaveTot  uint16
	ldsUCnt     uint16
	ldsUniqIdx  uint16
	ldsSubIdx   uint16
	ldsHitEid   uint16
	totalLDS    uint32
}

func newGPURouterPlanBuilder(batchT int) *gpuRouterPlanBuilder {
	isSingle := (batchT == 1)
	maxT := batchT
	localX := uint32(128)
	numWaves := uint32(4)
	switch {
	case batchT <= 0:
		maxT = 16
		localX = 256
		numWaves = 8
	case batchT == 5:
		localX = 160
		numWaves = 5
	case batchT == 6:
		localX = 192
		numWaves = 6
	case batchT == 7:
		localX = 224
		numWaves = 7
	case batchT == 8:
		localX = 256
		numWaves = 8
	}
	maxSlots := uint32(maxT * 10)
	align16 := func(x uint32) uint32 { return (x + 15) &^ 15 }
	ldsOff := uint32(0)
	allocLDS := func(nBytes uint32) uint16 {
		off := ldsOff
		ldsOff = align16(ldsOff + nBytes)
		return uint16(off)
	}
	b := &gpuRouterPlanBuilder{
		a:          rdna4.NewAsm(),
		batchT:     batchT,
		isSingle:   isSingle,
		maxT:       maxT,
		localX:     localX,
		numWaves:   numWaves,
		maxSlots:   maxSlots,
		dedupWaves: (maxSlots + 31) / 32,
		ldsTopID:   allocLDS(maxSlots * 4),
		ldsTopVal:  allocLDS(maxSlots * 4),
		ldsTopWt:   allocLDS(maxSlots * 4),
		ldsTokIdx:  allocLDS(maxSlots * 4),
		ldsIsHit:   allocLDS(maxSlots * 4),
		ldsIsGTT:   allocLDS(maxSlots * 4),
		ldsHitIdx:  allocLDS(maxSlots * 4),
		ldsBDAG:    allocLDS(maxSlots * 8),
		ldsBDAU:    allocLDS(maxSlots * 8),
		ldsBDAD:    allocLDS(maxSlots * 8),
		ldsShSc:    allocLDS(uint32(maxT) * 4),
		ldsHasMiss: allocLDS(uint32(maxT) * 4),
		ldsAnyGTT:  allocLDS(4),
		ldsNextSeq: allocLDS(4),
		ldsMissCnt: allocLDS(4),
	}
	if !isSingle {
		b.ldsHitPref = allocLDS((maxSlots + 1) * 4)
		b.ldsMissPref = allocLDS((maxSlots + 1) * 4)
		b.ldsWaveTot = allocLDS(24 * 4)
		b.ldsUCnt = allocLDS(maxSlots * 4)
		b.ldsUniqIdx = allocLDS(maxSlots * 4)
		b.ldsSubIdx = allocLDS(maxSlots * 4)
		b.ldsHitEid = allocLDS(((maxSlots + 3) &^ 3) * 4)
	}
	b.totalLDS = max(align16(ldsOff), 256)
	return b
}

func (b *gpuRouterPlanBuilder) ldsAddr8(vDst, vElemIdx uint32, base uint16) {
	b.a.VLshlrevB32(vDst, rdna4.SImm(3), vElemIdx)
	if base > 0 {
		b.a.VAddNcU32Lit(vDst, uint32(base), vDst)
	}
}

func (b *gpuRouterPlanBuilder) ldsStoreU32(vElemIdx, vVal, vAddr uint32, base uint16) {
	b.a.VLshlrevB32(vAddr, rdna4.SImm(2), vElemIdx)
	b.a.DSStoreB32(vAddr, vVal, base)
}

func (b *gpuRouterPlanBuilder) ldsLoadU32(vDst, vElemIdx, vAddr uint32, base uint16) {
	b.a.VLshlrevB32(vAddr, rdna4.SImm(2), vElemIdx)
	b.a.DSLoadB32(vDst, vAddr, base)
}

func (b *gpuRouterPlanBuilder) ldsStoreS(sElemIdx, vVal, vAddr uint32, base uint16) {
	b.a.SLshlB32(grpSTmp3, sElemIdx, rdna4.SImm(2))
	b.a.VMovB32(vAddr, grpSTmp3)
	b.a.DSStoreB32(vAddr, vVal, base)
}

func (b *gpuRouterPlanBuilder) ldsLoadS(vDst, sElemIdx, vAddr uint32, base uint16) {
	b.a.SLshlB32(grpSTmp3, sElemIdx, rdna4.SImm(2))
	b.a.VMovB32(vAddr, grpSTmp3)
	b.a.DSLoadB32(vDst, vAddr, base)
}

// BuildGPURouterPlanRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for GPURouterPlanSpec(batchT).
func BuildGPURouterPlanRawSpec(batchT int) rdna4.KernelSpec {
	b := newGPURouterPlanBuilder(batchT)
	b.emitPrologue()
	b.emitStep1()
	b.emitStep125()
	b.emitStep15()
	b.emitStep2()
	b.emitStep25()
	b.emitStep26()
	b.emitStep3()

	b.a.Label("done")
	b.a.SEndPgm()

	code, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGPURouterPlanRawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:        fmt.Sprintf("GPURouterPlan_B%d", batchT),
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   88,
		LDSBytes:    b.totalLDS,
		MaxWGSize:   b.localX,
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

func (b *gpuRouterPlanBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(grpVLid, rdna4.VReg(0))
	a.VAndB32(grpVLane, rdna4.SImm(31), grpVLid)
	a.VLshrrevB32(grpVT0, rdna4.SImm(5), grpVLid)
	a.VReadFirstLaneB32(grpSSubID, grpVT0)

	a.SLoadB512(grpSRouterLo, 0, 0x00)
	a.SLoadB256(grpSBatchT, 0, 0x40)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(grpSPermX4Lo, 0x32107654)
	a.SMovB32Lit(grpSPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(grpSPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(grpSPermX8Hi, 0x76543210)
	a.SMovB32Lit(grpSHi16Mask, 0xFFFF0000)
	a.SMovB32Lit(grpSLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(grpSNegInf, math.Float32bits(-3.4e38))

	if b.batchT > 0 {
		a.SMovB32(grpSDynT, rdna4.SImm(uint32(b.batchT)))
	} else {
		a.SMovB32(grpSDynT, grpSBatchT)
	}
	a.SMulI32(grpSTotalSlots, grpSDynT, rdna4.SImm(10))
	a.SLshrB32(grpSNumPairs, grpSTotalSlots, rdna4.SImm(1))

	a.SAndB32Lit(grpSIsSparse, grpSFlags, GPURouterFlagSparse)
	a.SCmpLgU32(grpSIsSparse, rdna4.SImm(0))
	a.SCSelectB32(grpSIsSparse, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(grpSIsIndirect, grpSFlags, GPURouterFlagIndirect)
	a.SCmpLgU32(grpSIsIndirect, rdna4.SImm(0))
	a.SCSelectB32(grpSIsIndirect, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(grpSIsFastPacked, grpSFlags, GPURouterFlagFastPacked)
	a.SCmpLgU32(grpSIsFastPacked, rdna4.SImm(0))
	a.SCSelectB32(grpSIsFastPacked, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(grpSIsLastLayer, grpSFlags, GPURouterFlagLastLayer)
	a.SCmpLgU32(grpSIsLastLayer, rdna4.SImm(0))
	a.SCSelectB32(grpSIsLastLayer, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(grpSLayerTag, grpSFlags, 0xFF)
	a.SLshrB32(grpSMaxGTT, grpSFlags, rdna4.SImm(GPURouterMaxGTTShift))
	a.SAndB32Lit(grpSMaxGTT, grpSMaxGTT, 0xFF)

	a.SOrB32(grpSTmp0, grpSWinSeqLo, grpSWinSeqHi)
	a.SCmpLgU32(grpSTmp0, rdna4.SImm(0))
	a.SCSelectB32(grpSHasWinSeqPtr, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(grpSTmp0, grpSIsSparse, grpSIsFastPacked)
	a.SCmpLgU32(grpSTmp0, rdna4.SImm(0))
	a.SCSelectB32(grpSTmp0, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(grpSUseWinSeq, grpSTmp0, grpSHasWinSeqPtr)

	a.SOrB32(grpSTmp0, grpSXLo, grpSXHi)
	a.SCmpLgU32(grpSTmp0, rdna4.SImm(0))
	a.SCSelectB32(grpSHasXPtr, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(grpSTmp0, grpSXHostLo, grpSXHostHi)
	a.SCmpLgU32(grpSTmp0, rdna4.SImm(0))
	a.SCSelectB32(grpSHasXHostPtr, rdna4.SImm(1), rdna4.SImm(0))
}

func (b *gpuRouterPlanBuilder) emitStep1() {
	a := b.a
	a.SMovB32(grpSLoop0, grpSSubID)
	a.SCmpLtU32(grpSLoop0, grpSDynT)
	a.SCBranchSCC0("step1_done")

	a.Label("step1_tok_loop")
	a.SLshlB32(grpSTmp0, grpSLoop0, rdna4.SImm(11))
	a.VLshlrevB32(grpVOff, rdna4.SImm(4), grpVLane)
	a.VAddNcU32(grpVOff, grpSTmp0, grpVOff)
	a.SClause(3)
	for g := range uint32(4) {
		a.GlobalLoadB128(grpVLog0+g*4, grpVOff, grpSRouterLo, int32(g*512))
	}
	a.SWaitLoadCnt(0)

	b.emitStep1Top10Loop()
	b.emitStep1SoftmaxAndShDot()

	if b.batchT < 1 || b.batchT > 8 {
		a.SAddCoU32(grpSLoop0, grpSLoop0, rdna4.SImm(b.numWaves))
		a.SCmpLtU32(grpSLoop0, grpSDynT)
		a.SCBranchSCC1("step1_tok_loop")
	}

	a.Label("step1_done")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *gpuRouterPlanBuilder) emitStep1Top10Loop() {
	a := b.a
	a.SMulI32(grpSTmp1, grpSLoop0, rdna4.SImm(10))
	a.SMovB32(grpSK, rdna4.SImm(0))
	a.Label("step1_k_loop")
	a.VMovB32(grpVBestV, rdna4.VReg(grpVLog0))
	a.VLshlrevB32(grpVBestID, rdna4.SImm(2), grpVLane)
	for e := uint32(1); e < 16; e++ {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(grpVT0, rdna4.SImm(2), grpVLane)
		if g*128+c <= 64 {
			a.VAddNcU32(grpVT0, rdna4.SImm(g*128+c), grpVT0)
		} else {
			a.VAddNcU32Lit(grpVT0, g*128+c, grpVT0)
		}
		a.VCmpGtF32(rdna4.VReg(grpVLog0+e), grpVBestV)
		a.VCndMaskB32E64(grpVBestV, rdna4.VReg(grpVBestV), rdna4.VReg(grpVLog0+e), rdna4.RegVccLo)
		a.VCndMaskB32E64(grpVBestID, rdna4.VReg(grpVBestID), rdna4.VReg(grpVT0), rdna4.RegVccLo)
	}
	a.VMovB32(grpVT1, rdna4.VReg(grpVBestV))
	emitWave32MaxF32(a, grpVBestV, grpVT0, wave32PermRegs{grpSPermX4Lo, grpSPermX4Hi, grpSPermX8Lo, grpSPermX8Hi})
	a.VCmpEqF32(rdna4.VReg(grpVT1), grpVBestV)
	a.VMovB32Lit(grpVT2, 512)
	a.VCndMaskB32E64(grpVT0, rdna4.VReg(grpVT2), rdna4.VReg(grpVBestID), rdna4.RegVccLo)
	emitWave32MinU32(a, grpVT0, grpVT1, wave32PermRegs{grpSPermX4Lo, grpSPermX4Hi, grpSPermX8Lo, grpSPermX8Hi})
	a.VReadFirstLaneB32(grpSWinID, grpVT0)

	a.VCmpEqU32(rdna4.SImm(0), grpVLane)
	a.SAndSaveExecB32(grpSSaveExec, rdna4.RegVccLo)
	a.SAddCoU32(grpSTmp2, grpSTmp1, grpSK)
	a.VMovB32(grpVT2, grpSLoop0)
	b.ldsStoreS(grpSTmp2, grpVT0, grpVOff, b.ldsTopID)
	b.ldsStoreS(grpSTmp2, grpVBestV, grpVOff, b.ldsTopVal)
	b.ldsStoreS(grpSTmp2, grpVT2, grpVOff, b.ldsTokIdx)
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec)

	for e := range uint32(16) {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(grpVT1, rdna4.SImm(2), grpVLane)
		if g*128+c > 0 {
			if g*128+c <= 64 {
				a.VAddNcU32(grpVT1, rdna4.SImm(g*128+c), grpVT1)
			} else {
				a.VAddNcU32Lit(grpVT1, g*128+c, grpVT1)
			}
		}
		a.VCmpEqU32(grpSWinID, grpVT1)
		a.VCndMaskB32E64(grpVLog0+e, rdna4.VReg(grpVLog0+e), grpSNegInf, rdna4.RegVccLo)
	}
	a.SAddCoU32(grpSK, grpSK, rdna4.SImm(1))
	a.SCmpLtU32(grpSK, rdna4.SImm(10))
	a.SCBranchSCC1("step1_k_loop")
}

func (b *gpuRouterPlanBuilder) emitStep1SoftmaxAndShDot() {
	a := b.a
	a.SWaitDSCnt(0)
	b.ldsLoadS(grpVT1, grpSTmp1, grpVOff, b.ldsTopVal)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(grpSMaxR, grpVT1)
	a.VCmpGtU32(rdna4.SImm(10), grpVLane)
	a.VCndMaskB32E64(grpVT2, rdna4.SImm(0), rdna4.VReg(grpVLane), rdna4.RegVccLo)
	a.VAddNcU32(grpVT2, grpSTmp1, grpVT2)
	b.ldsLoadU32(grpVT3, grpVT2, grpVOff, b.ldsTopVal)
	a.SWaitDSCnt(0)
	a.VSubF32Mod(grpVT3, rdna4.VReg(grpVT3), grpSMaxR, 0)
	a.VMulF32(grpVT3, grpSLog2E, grpVT3)
	a.VExpF32(grpVT3, rdna4.VReg(grpVT3))
	a.VCmpGtU32(rdna4.SImm(10), grpVLane)
	a.VCndMaskB32E64(grpVMyTopV, rdna4.SImm(0), rdna4.VReg(grpVT3), rdna4.RegVccLo)
	a.VMovB32(grpVT1, rdna4.VReg(grpVMyTopV))
	emitWave32SumF32(a, grpVT1, grpVT2, wave32PermRegs{grpSPermX4Lo, grpSPermX4Hi, grpSPermX8Lo, grpSPermX8Hi})
	emitExactFDiv32(a, exactFDivArgs{grpVT2, rdna4.VReg(grpVMyTopV), grpVT1, grpVT0, grpVBestV, grpVBestID})
	a.VCmpGtU32(rdna4.SImm(10), grpVLane)
	a.SAndSaveExecB32(grpSSaveExec, rdna4.RegVccLo)
	a.VAddNcU32(grpVT0, grpSTmp1, grpVLane)
	b.ldsStoreU32(grpVT0, grpVT2, grpVOff, b.ldsTopWt)
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec)

	a.VCmpEqU32(rdna4.SImm(0), grpVLane)
	a.SAndSaveExecB32(grpSSaveExec, rdna4.RegVccLo)
	a.SLshlB32(grpSTmp2, grpSLoop0, rdna4.SImm(2))
	a.VMovB32(grpVOff, grpSTmp2)
	a.GlobalLoadB32(grpVT0, grpVOff, grpSShDotLo, 0)
	a.SWaitLoadCnt(0)
	emitSigmoidF32(a, grpVT0, grpVT0, grpSLog2E)
	a.VMovB32(grpVOff, grpSTmp2)
	a.DSStoreB32(grpVOff, grpVT0, b.ldsShSc)
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec)
}

func (b *gpuRouterPlanBuilder) emitStep125() {
	a := b.a
	a.VMovB32(grpVFenceAcc, rdna4.SImm(0))

	a.SCmpEqU32(grpSSubID, rdna4.SImm(0))
	a.SCBranchSCC0("s125_not_w0")
	a.VCmpEqU32(rdna4.SImm(0), grpVLane)
	a.SAndSaveExecB32(grpSSaveExec, rdna4.RegVccLo)
	a.VMovB32(grpVOff, rdna4.SImm(0))
	a.VMovB32(grpVT0, rdna4.SImm(0))
	a.DSStoreB32(grpVOff, grpVT0, b.ldsAnyGTT)
	a.SCmpLgU32(grpSUseWinSeq, rdna4.SImm(0))
	a.SCBranchSCC0("s125_seq_atomic")
	a.GlobalLoadB32Ex(grpVT1, grpVOff, grpSWinSeqLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.SBranch("s125_seq_store")
	a.Label("s125_seq_atomic")
	a.GlobalAtomicOrB32(grpVT1, grpVOff, grpVT0, grpSOutLo, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: rdna4.ScopeSYS})
	a.SWaitLoadCnt(0)
	a.VAddNcU32(grpVT1, rdna4.SImm(1), grpVT1)
	a.Label("s125_seq_store")
	a.DSStoreB32(grpVOff, grpVT1, b.ldsNextSeq)
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec)
	a.Label("s125_not_w0")

	a.SMovB32(grpSLoop0, rdna4.SImm(0))
	a.SCmpLtU32(grpSLoop0, grpSNumPairs)
	a.SCBranchSCC0("pack_eid_done")
	a.Label("pack_eid_loop")
	a.VAddNcU32(grpVIdx, grpSLoop0, grpVLid)
	a.SMovB32(grpSSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(grpSNumPairs, grpVIdx)
	a.SAndSaveExecB32(grpSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("pack_eid_skip")
	a.VLshlrevB32(grpVT0, rdna4.SImm(1), grpVIdx)
	a.VAddNcU32(grpVT1, rdna4.SImm(1), grpVT0)
	b.ldsLoadU32(grpVT2, grpVT0, grpVOff, b.ldsTopID)
	b.ldsLoadU32(grpVT3, grpVT1, grpVOff, b.ldsTopID)
	a.SWaitDSCnt(0)
	a.VLshlOrB32(grpVT2, rdna4.VReg(grpVT3), rdna4.SImm(16), rdna4.VReg(grpVT2))
	a.VAddNcU32(grpVOff, rdna4.SImm(4), grpVIdx)
	a.VLshlrevB32(grpVOff, rdna4.SImm(2), grpVOff)
	a.GlobalStoreB32Ex(grpVOff, grpVT2, grpSOutLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.Label("pack_eid_skip")
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec)
	a.SAddCoU32Lit(grpSLoop0, grpSLoop0, b.localX)
	a.SCmpLtU32(grpSLoop0, grpSNumPairs)
	a.SCBranchSCC1("pack_eid_loop")
	a.Label("pack_eid_done")

	b.emitStep125ExpTable()
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *gpuRouterPlanBuilder) emitStep125ExpTable() {
	a := b.a
	a.SMovB32(grpSLoop0, rdna4.SImm(0))
	a.SCmpLtU32(grpSLoop0, grpSTotalSlots)
	a.SCBranchSCC0("exptab_done")
	a.Label("exptab_loop")
	a.VAddNcU32(grpVIdx, grpSLoop0, grpVLid)
	a.SMovB32(grpSSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(grpSTotalSlots, grpVIdx)
	a.SAndSaveExecB32(grpSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("exptab_skip")
	b.ldsLoadU32(grpVT0, grpVIdx, grpVOff, b.ldsTopID)
	a.SWaitDSCnt(0)
	a.VLshlrevB32(grpVOff, rdna4.SImm(5), grpVT0)
	a.SClause(1)
	a.GlobalLoadB128Ex(grpVB0, grpVOff, grpSExpTabLo, 0, rdna4.THDefault, rdna4.ScopeSYS)
	a.GlobalLoadB64Ex(grpVB1, grpVOff, grpSExpTabLo, 16, rdna4.THDefault, rdna4.ScopeSYS)
	a.SWaitLoadCnt(0)
	a.VAndB32(grpVT1, rdna4.SImm(1), grpVB0)
	a.VAndB32Lit(grpVB0, 0xFFFFFFFE, grpVB0)
	a.VOrB32(grpVT2, rdna4.VReg(grpVB0), grpVB0+1)
	a.VCmpNeU32(rdna4.SImm(0), grpVT2)
	a.VOrB32(grpVT2, rdna4.VReg(grpVT2), grpVT1)
	a.VCmpNeU32(rdna4.SImm(0), grpVT2)
	a.VCndMaskB32E64(grpVT2, rdna4.SImm(0), rdna4.SImm(1), rdna4.RegVccLo)
	a.VSubNcU32(grpVT3, rdna4.SImm(1), grpVT1)
	a.VAndB32(grpVT2, rdna4.VReg(grpVT2), grpVT3)

	b.ldsAddr8(grpVOff, grpVIdx, b.ldsBDAG)
	a.DSStoreB64(grpVOff, grpVB0, 0)
	b.ldsAddr8(grpVOff, grpVIdx, b.ldsBDAU)
	a.DSStoreB64(grpVOff, grpVB0+2, 0)
	b.ldsAddr8(grpVOff, grpVIdx, b.ldsBDAD)
	a.DSStoreB64(grpVOff, grpVB1, 0)
	b.ldsStoreU32(grpVIdx, grpVT2, grpVOff, b.ldsIsHit)
	b.ldsStoreU32(grpVIdx, grpVT1, grpVOff, b.ldsIsGTT)
	a.VCmpNeU32(rdna4.SImm(0), grpVT1)
	a.SAndSaveExecB32(grpSSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("exptab_no_gtt")
	a.VMovB32(grpVOff, rdna4.SImm(0))
	a.VMovB32(grpVT4, rdna4.SImm(1))
	a.DSStoreB32(grpVOff, grpVT4, b.ldsAnyGTT)
	a.Label("exptab_no_gtt")
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec2)
	a.Label("exptab_skip")
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec)
	a.SAddCoU32Lit(grpSLoop0, grpSLoop0, b.localX)
	a.SCmpLtU32(grpSLoop0, grpSTotalSlots)
	a.SCBranchSCC1("exptab_loop")
	a.Label("exptab_done")
}

func (b *gpuRouterPlanBuilder) emitStep15() {
	a := b.a
	a.SCmpEqU32(grpSSubID, rdna4.SImm(0))
	a.SCBranchSCC0("s15_done")
	a.SCmpGtU32(grpSMaxGTT, rdna4.SImm(0))
	a.SCBranchSCC0("s15_done")
	a.VCmpEqU32(rdna4.SImm(0), grpVLane)
	a.SAndSaveExecB32(grpSSaveExec, rdna4.RegVccLo)
	a.VMovB32(grpVOff, rdna4.SImm(0))
	a.DSLoadB32(grpVT0, grpVOff, b.ldsAnyGTT)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(grpSTmp0, grpVT0)
	a.SCmpLgU32(grpSTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s15_restore")
	a.SMovB32(grpSPromoted, rdna4.SImm(0))
	a.SMovB32(grpSK, rdna4.SImm(0))
	a.Label("s15_k_loop")
	a.SCmpLtU32(grpSK, grpSTotalSlots)
	a.SCBranchSCC0("s15_restore")
	b.ldsLoadS(grpVT0, grpSK, grpVOff, b.ldsIsGTT)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(grpSTmp0, grpVT0)
	a.SCmpLgU32(grpSTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("s15_k_next")
	b.ldsLoadS(grpVT1, grpSK, grpVOff, b.ldsTopID)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(grpSTmp1, grpVT1)
	a.SMovB32(grpSAlready, rdna4.SImm(0))
	a.SMovB32(grpSLoop0, rdna4.SImm(0))
	a.Label("s15_j_loop")
	a.SCmpLtU32(grpSLoop0, grpSK)
	a.SCBranchSCC0("s15_j_done")
	b.ldsLoadS(grpVT2, grpSLoop0, grpVOff, b.ldsIsHit)
	b.ldsLoadS(grpVT3, grpSLoop0, grpVOff, b.ldsTopID)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(grpSTmp2, grpVT2)
	a.SCmpLgU32(grpSTmp2, rdna4.SImm(0))
	a.SCBranchSCC0("s15_j_next")
	a.VReadFirstLaneB32(grpSTmp2, grpVT3)
	a.SCmpEqU32(grpSTmp2, grpSTmp1)
	a.SCBranchSCC0("s15_j_next")
	a.SMovB32(grpSAlready, rdna4.SImm(1))
	a.SBranch("s15_j_done")
	a.Label("s15_j_next")
	a.SAddCoU32(grpSLoop0, grpSLoop0, rdna4.SImm(1))
	a.SBranch("s15_j_loop")
	a.Label("s15_j_done")
	a.SCmpLgU32(grpSAlready, rdna4.SImm(0))
	a.SCBranchSCC0("s15_not_already")
	a.VMovB32(grpVT0, rdna4.SImm(1))
	b.ldsStoreS(grpSK, grpVT0, grpVOff, b.ldsIsHit)
	a.SBranch("s15_k_next")
	a.Label("s15_not_already")
	a.SCmpLtU32(grpSPromoted, grpSMaxGTT)
	a.SCBranchSCC0("s15_k_next")
	a.VMovB32(grpVT0, rdna4.SImm(1))
	b.ldsStoreS(grpSK, grpVT0, grpVOff, b.ldsIsHit)
	a.SAddCoU32(grpSPromoted, grpSPromoted, rdna4.SImm(1))
	a.Label("s15_k_next")
	a.SAddCoU32(grpSK, grpSK, rdna4.SImm(1))
	a.SBranch("s15_k_loop")
	a.Label("s15_restore")
	a.SMovB32(rdna4.RegExecLo, grpSSaveExec)
	a.Label("s15_done")

	a.SWaitDSCnt(0)
	a.SBarrier()
}
