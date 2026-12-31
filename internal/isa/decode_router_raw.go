package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	mtprSRouterLo   = 4
	mtprSXLo        = 6
	mtprSShWLo      = 8
	mtprSPlanLo     = 10
	mtprSRangesLo   = 12
	mtprSExpGULo    = 14
	mtprSExpGUHi    = 15
	mtprSExpDnLo    = 16
	mtprSExpDnHi    = 17
	mtprSExpGUStrLo = 18
	mtprSExpGUStrHi = 19
	mtprSExpUpOffLo = 20
	mtprSExpUpOffHi = 21
	mtprSExpDnStrLo = 22
	mtprSExpDnStrHi = 23
	mtprSD          = 24
	mtprSSubID      = 28
	mtprSK          = 29
	mtprSMaxR       = 30
	mtprSSaveExec   = 31
	mtprSLog2E      = 32
	mtprSNegInf     = 33
	mtprSPermX4Lo   = 34
	mtprSPermX4Hi   = 35
	mtprSPermX8Lo   = 36
	mtprSPermX8Hi   = 37
	mtprSI          = 38
	mtprSWinID      = 39
	mtprSCarry      = 40

	mtprVLid    = 0
	mtprVLane   = 1
	mtprVDotAcc = 2
	mtprVSh     = 3
	mtprVX      = 4
	mtprVT0     = 5
	mtprVT1     = 6
	mtprVT2     = 7
	mtprVT3     = 8
	mtprVBestV  = 9
	mtprVBestID = 10
	mtprVMyTopV = 11
	mtprVMyTopI = 12
	mtprVOff    = 13
	mtprVIdx    = 14
	mtprVLog0   = 16
	mtprVOut0   = 32
	mtprVDot0   = 32
)

type mtpRouterTop10Builder struct {
	a *rdna4.Asm
}

// BuildMTPRouterTop10RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for MTPRouterTop10.
// Grid = (1, 1, 1), localX = 256 (8 Wave32s). Uses MTPRouterTop10PushConst (88 bytes).
func BuildMTPRouterTop10RawSpec() rdna4.KernelSpec {
	b := &mtpRouterTop10Builder{a: rdna4.NewAsm()}
	b.emitSharedDot()
	b.emitTop10AndSoftmax()
	b.emitPlanAndRangeStore()

	code, err := b.a.Finalize()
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

func (b *mtpRouterTop10Builder) emitSharedDot() {
	a := b.a
	a.VMovB32(mtprVLid, rdna4.VReg(0))
	a.VAndB32(mtprVLane, rdna4.SImm(31), mtprVLid)
	a.VLshrrevB32(mtprVT0, rdna4.SImm(5), mtprVLid)
	a.VReadFirstLaneB32(mtprSSubID, mtprVT0)

	a.SLoadB512(mtprSRouterLo, 0, 0x00)
	a.SLoadB256(mtprSExpUpOffLo, 0, 0x40)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(mtprSPermX4Lo, 0x32107654)
	a.SMovB32Lit(mtprSPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(mtprSPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(mtprSPermX8Hi, 0x76543210)
	a.SMovB32Lit(mtprSLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(mtprSNegInf, math.Float32bits(-3.4028234e38))

	a.VMovB32(mtprVDotAcc, rdna4.SImm(0))
	a.SMovB32(mtprSI, rdna4.SImm(0))
	a.SCmpLtU32(mtprSI, mtprSD)
	a.SCBranchSCC0("dot_done")

	a.Label("dot_loop")
	a.VAddNcU32(mtprVIdx, mtprSI, mtprVLid)
	a.SMovB32(mtprSSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(mtprSD, mtprVIdx)
	a.SAndSaveExecB32(mtprSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("dot_skip")
	a.VLshlrevB32(mtprVOff, rdna4.SImm(2), mtprVIdx)
	a.SClause(1)
	a.GlobalLoadB32(mtprVSh, mtprVOff, mtprSShWLo, 0)
	a.GlobalLoadB32(mtprVX, mtprVOff, mtprSXLo, 0)
	a.SWaitLoadCnt(0)
	a.VFmaF32(mtprVDotAcc, rdna4.VReg(mtprVSh), rdna4.VReg(mtprVX), rdna4.VReg(mtprVDotAcc))
	a.Label("dot_skip")
	a.SMovB32(rdna4.RegExecLo, mtprSSaveExec)
	a.SAddCoU32Lit(mtprSI, mtprSI, 256)
	a.SCmpLtU32(mtprSI, mtprSD)
	a.SCBranchSCC1("dot_loop")

	a.Label("dot_done")
	emitWave32SumF32(a, mtprVDotAcc, mtprVT0, wave32PermRegs{mtprSPermX4Lo, mtprSPermX4Hi, mtprSPermX8Lo, mtprSPermX8Hi})
	a.VCmpEqU32(rdna4.SImm(0), mtprVLane)
	a.SAndSaveExecB32(mtprSSaveExec, rdna4.RegVccLo)
	a.VMovB32(mtprVOff, mtprSSubID)
	a.VLshlrevB32(mtprVOff, rdna4.SImm(2), mtprVOff)
	a.DSStoreB32(mtprVOff, mtprVDotAcc, 0)
	a.SMovB32(rdna4.RegExecLo, mtprSSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *mtpRouterTop10Builder) emitTop10AndSoftmax() {
	a := b.a
	a.SCmpEqU32(mtprSSubID, rdna4.SImm(0))
	a.SCBranchSCC0("done")

	a.VLshlrevB32(mtprVOff, rdna4.SImm(4), mtprVLane)
	a.SClause(3)
	for g := range uint32(4) {
		a.GlobalLoadB128(mtprVLog0+g*4, mtprVOff, mtprSRouterLo, int32(g*32*16))
	}
	a.SWaitLoadCnt(0)

	a.VMovB32(mtprVMyTopV, rdna4.SImm(0))
	a.VMovB32(mtprVMyTopI, rdna4.SImm(0))
	a.SMovB32(mtprSK, rdna4.SImm(0))
	a.Label("top10_loop")

	a.VMovB32(mtprVBestV, rdna4.VReg(mtprVLog0))
	a.VLshlrevB32(mtprVBestID, rdna4.SImm(2), mtprVLane)
	for e := uint32(1); e < 16; e++ {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(mtprVT0, rdna4.SImm(2), mtprVLane)
		if g*128+c <= 64 {
			a.VAddNcU32(mtprVT0, rdna4.SImm(g*128+c), mtprVT0)
		} else {
			a.VAddNcU32Lit(mtprVT0, g*128+c, mtprVT0)
		}
		a.VCmpGtF32(rdna4.VReg(mtprVLog0+e), mtprVBestV)
		a.VCndMaskB32E64(mtprVBestV, rdna4.VReg(mtprVBestV), rdna4.VReg(mtprVLog0+e), rdna4.RegVccLo)
		a.VCndMaskB32E64(mtprVBestID, rdna4.VReg(mtprVBestID), rdna4.VReg(mtprVT0), rdna4.RegVccLo)
	}

	a.VMovB32(mtprVT1, rdna4.VReg(mtprVBestV))
	emitWave32MaxF32(a, mtprVBestV, mtprVT0, wave32PermRegs{mtprSPermX4Lo, mtprSPermX4Hi, mtprSPermX8Lo, mtprSPermX8Hi})
	a.VCmpEqF32(rdna4.VReg(mtprVT1), mtprVBestV)
	a.VMovB32Lit(mtprVT2, 512)
	a.VCndMaskB32E64(mtprVT0, rdna4.VReg(mtprVT2), rdna4.VReg(mtprVBestID), rdna4.RegVccLo)
	emitWave32MinU32(a, mtprVT0, mtprVT1, wave32PermRegs{mtprSPermX4Lo, mtprSPermX4Hi, mtprSPermX8Lo, mtprSPermX8Hi})
	a.VReadFirstLaneB32(mtprSWinID, mtprVT0)

	a.VCmpEqU32(mtprSK, mtprVLane)
	a.VCndMaskB32E64(mtprVMyTopV, rdna4.VReg(mtprVMyTopV), rdna4.VReg(mtprVBestV), rdna4.RegVccLo)
	a.VCndMaskB32E64(mtprVMyTopI, rdna4.VReg(mtprVMyTopI), rdna4.VReg(mtprVT0), rdna4.RegVccLo)

	for e := range uint32(16) {
		g := e / 4
		c := e % 4
		a.VLshlrevB32(mtprVT1, rdna4.SImm(2), mtprVLane)
		if g*128+c > 0 {
			if g*128+c <= 64 {
				a.VAddNcU32(mtprVT1, rdna4.SImm(g*128+c), mtprVT1)
			} else {
				a.VAddNcU32Lit(mtprVT1, g*128+c, mtprVT1)
			}
		}
		a.VCmpEqU32(mtprSWinID, mtprVT1)
		a.VCndMaskB32E64(mtprVLog0+e, rdna4.VReg(mtprVLog0+e), mtprSNegInf, rdna4.RegVccLo)
	}

	a.SAddCoU32(mtprSK, mtprSK, rdna4.SImm(1))
	a.SCmpLtU32(mtprSK, rdna4.SImm(10))
	a.SCBranchSCC1("top10_loop")

	a.VReadFirstLaneB32(mtprSMaxR, mtprVMyTopV)
	a.VSubF32Mod(mtprVT0, rdna4.VReg(mtprVMyTopV), mtprSMaxR, 0)
	a.VMulF32(mtprVT0, mtprSLog2E, mtprVT0)
	a.VExpF32(mtprVT0, rdna4.VReg(mtprVT0))
	a.VCmpGtU32(rdna4.SImm(10), mtprVLane)
	a.VCndMaskB32E64(mtprVT3, rdna4.SImm(0), rdna4.VReg(mtprVT0), rdna4.RegVccLo)
	a.VMovB32(mtprVT1, rdna4.VReg(mtprVT3))
	emitWave32SumF32(a, mtprVT1, mtprVT2, wave32PermRegs{mtprSPermX4Lo, mtprSPermX4Hi, mtprSPermX8Lo, mtprSPermX8Hi})
	emitExactFDiv32(a, exactFDivArgs{mtprVT2, rdna4.SFltPos1, mtprVT1, mtprVT0, mtprVBestV, mtprVBestID})
	a.VMulF32(mtprVT3, rdna4.VReg(mtprVT3), mtprVT2)
}

func (b *mtpRouterTop10Builder) emitPlanAndRangeStore() {
	a := b.a
	a.VCmpGtU32(rdna4.SImm(10), mtprVLane)
	a.SAndSaveExecB32(mtprSSaveExec, rdna4.RegVccLo)
	a.VMulLoU32(mtprVOut0+0, rdna4.VReg(mtprVMyTopI), mtprSExpGUStrLo)
	a.VMulHiU32(mtprVOut0+1, rdna4.VReg(mtprVMyTopI), mtprSExpGUStrLo)
	a.VMulLoU32(mtprVT0, rdna4.VReg(mtprVMyTopI), mtprSExpGUStrHi)
	a.VAddNcU32(mtprVOut0+1, rdna4.VReg(mtprVT0), mtprVOut0+1)
	a.VAddCoU32(mtprVOut0+0, rdna4.RegVccLo, rdna4.VReg(mtprVOut0+0), mtprSExpGULo)
	a.VAddCoCiU32(mtprVOut0+1, mtprSCarry, rdna4.VReg(mtprVOut0+1), mtprSExpGUHi, rdna4.RegVccLo)
	a.VAddCoU32(mtprVOut0+2, rdna4.RegVccLo, rdna4.VReg(mtprVOut0+0), mtprSExpUpOffLo)
	a.VAddCoCiU32(mtprVOut0+3, mtprSCarry, rdna4.VReg(mtprVOut0+1), mtprSExpUpOffHi, rdna4.RegVccLo)
	a.VMulLoU32(mtprVOut0+4, rdna4.VReg(mtprVMyTopI), mtprSExpDnStrLo)
	a.VMulHiU32(mtprVOut0+5, rdna4.VReg(mtprVMyTopI), mtprSExpDnStrLo)
	a.VMulLoU32(mtprVT0, rdna4.VReg(mtprVMyTopI), mtprSExpDnStrHi)
	a.VAddNcU32(mtprVOut0+5, rdna4.VReg(mtprVT0), mtprVOut0+5)
	a.VAddCoU32(mtprVOut0+4, rdna4.RegVccLo, rdna4.VReg(mtprVOut0+4), mtprSExpDnLo)
	a.VAddCoCiU32(mtprVOut0+5, mtprSCarry, rdna4.VReg(mtprVOut0+5), mtprSExpDnHi, rdna4.RegVccLo)
	a.VMovB32(mtprVOut0+6, rdna4.VReg(mtprVT3))
	a.VMovB32(mtprVOut0+7, rdna4.SImm(0))
	a.VLshlrevB32(mtprVOff, rdna4.SImm(5), mtprVLane)
	a.SClause(1)
	a.GlobalStoreB128(mtprVOff, mtprVOut0+0, mtprSPlanLo, 0)
	a.GlobalStoreB128(mtprVOff, mtprVOut0+4, mtprSPlanLo, 16)
	a.SMovB32(rdna4.RegExecLo, mtprSSaveExec)

	a.VCmpEqU32(rdna4.SImm(0), mtprVLane)
	a.SAndSaveExecB32(mtprSSaveExec, rdna4.RegVccLo)
	a.VMovB32(mtprVOff, rdna4.SImm(0))
	a.SClause(7)
	for s := range uint32(8) {
		a.DSLoadB32(mtprVDot0+s, mtprVOff, uint16(s*4))
	}
	a.SWaitDSCnt(0)
	for s := uint32(1); s < 8; s++ {
		a.VAddF32(mtprVDot0+0, rdna4.VReg(mtprVDot0+0), mtprVDot0+s)
	}
	emitSigmoidF32(a, mtprVOut0+2, mtprVDot0+0, mtprSLog2E)
	a.VMovB32(mtprVOut0+0, rdna4.SImm(0))
	a.VMovB32(mtprVOut0+1, rdna4.SImm(10))
	a.VMovB32(mtprVOut0+3, rdna4.SImm(0))
	a.GlobalStoreB128(mtprVOff, mtprVOut0+0, mtprSRangesLo, 0)
	a.SMovB32(rdna4.RegExecLo, mtprSSaveExec)

	a.Label("done")
	a.SEndPgm()
}
