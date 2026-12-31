package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	sguD        = 2560
	sguRowB     = (sguD / 32) * 34
	sguScB      = (sguD / 32) * 2
	sguLDSBytes = 16384

	sguSXLo      = 0
	sguSXHi      = 1
	sguSWGLo     = 2
	sguSWGHi     = 3
	sguSWULo     = 4
	sguSWUHi     = 5
	sguSOutLo    = 6
	sguSBatchT   = 8
	sguSSubID    = 14
	sguSRow      = 15
	sguSGScLo    = 16
	sguSGScHi    = 17
	sguSGQsLo    = 18
	sguSGQsHi    = 19
	sguSUScLo    = 20
	sguSUScHi    = 21
	sguSUQsLo    = 22
	sguSUQsHi    = 23
	sguSIter     = 24
	sguSHasNext  = 25
	sguSLim      = 26
	sguSNegLog2E = 27
	sguSTmp0     = 28
	sguSTmp1     = 29
	sguSTokXLo   = 30
	sguSTokXHi   = 31
	sguSWg       = 32

	sguVAccGU  = 0
	sguVG      = 32
	sguVU      = 40
	sguVPrefG  = 48
	sguVPrefU  = 52
	sguVCurG   = 56
	sguVCurU   = 60
	sguVX      = 64
	sguVX1     = 68
	sguVPrefDG = 72
	sguVPrefDU = 73
	sguVCurDG  = 74
	sguVCurDU  = 75
	sguVLid    = 76
	sguVLane   = 77
	sguVQsOff  = 78
	sguVScOff  = 79
	sguVXOff   = 80
	sguVRdXOff = 81
	sguVSmXWr  = 82
	sguVT0     = 83
	sguVT2     = 85
)

type sharedGateUpDynBuilder struct {
	a *rdna4.Asm
}

// BuildDecodeSharedGateUpSwiGLUDynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 kernel for SharedGate+Up+SwiGLU [640 x 2560 Q8_0 SoA].
//   - Grid = (160, 1, 1), localX = 128 (4 waves/WG = 4 rows/WG -> 640 rows exact).
//   - 512 cols/iter (5 iterations total!) with GlobalLoadB128Ex, VDualMulF32, and ping-pong DSLoadB128.
//   - Zero-LDS, zero-barrier fast path for T==1 with once-per-iter scale factorization.
//   - Fits in 96 VGPRs, 48 SGPRs, 16384 B LDS (W/SM=16 full occupancy, 4 WGs/CU).
func BuildDecodeSharedGateUpSwiGLUDynRawSpec() rdna4.KernelSpec {
	b := &sharedGateUpDynBuilder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitMainLoop()
	b.emitEpilogue()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeSharedGateUpSwiGLUDynRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:           "decode_shared_gate_up_swiglu_dyn",
		VGPRCount:      96,
		SGPRCount:      48,
		LDSBytes:       sguLDSBytes,
		KernargSize:    40,
		MaxWGSize:      128,
		WGPModeZero:    true,
		DirectUserSGPR: 10,
		Code:           words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(decode_shared_gate_up_swiglu_dyn): %v", err))
	}
	return spec
}

func (b *sharedGateUpDynBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(sguVLid, rdna4.VReg(0))
	a.SMovB32(sguSWg, rdna4.RegTTmp9)

	a.SCmpEqU32(sguSBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(sguVT0, rdna4.SImm(5), sguVLid)
	a.VReadFirstLaneB32(sguSSubID, sguVT0)
	a.VAndB32(sguVLane, rdna4.SImm(31), sguVLid)
	a.SLshlB32(sguSRow, sguSWg, rdna4.SImm(2))
	a.SAddCoU32(sguSRow, sguSRow, sguSSubID)

	a.SMulI32Lit(sguSTmp0, sguSRow, sguRowB)
	a.SAddCoU32(sguSGScLo, sguSWGLo, sguSTmp0)
	a.SAddCoCiU32(sguSGScHi, sguSWGHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sguSGQsLo, sguSGScLo, sguScB)
	a.SAddCoCiU32(sguSGQsHi, sguSGScHi, rdna4.SImm(0))
	a.SAddCoU32(sguSUScLo, sguSWULo, sguSTmp0)
	a.SAddCoCiU32(sguSUScHi, sguSWUHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sguSUQsLo, sguSUScLo, sguScB)
	a.SAddCoCiU32(sguSUQsHi, sguSUScHi, rdna4.SImm(0))

	a.VLshlrevB32(sguVQsOff, rdna4.SImm(4), sguVLane)
	a.VLshrrevB32(sguVScOff, rdna4.SImm(1), sguVLane)
	a.VLshlrevB32(sguVScOff, rdna4.SImm(1), sguVScOff)

	a.VLshlrevB32(sguVXOff, rdna4.SImm(4), sguVLane)
	a.SLshlB32(sguSTmp0, sguSSubID, rdna4.SImm(11))
	a.VAddNcU32(sguVSmXWr, sguSTmp0, sguVXOff)
	a.VLshlrevB32(sguVRdXOff, rdna4.SImm(6), sguVLane)

	for i := range uint32(32) {
		a.VMovB32(sguVAccGU+i, rdna4.SImm(0))
	}
}

func (b *sharedGateUpDynBuilder) emitLoadW(g, u, dg, du uint32) {
	a := b.a
	a.SClause(3)
	a.GlobalLoadB128Ex(g, sguVQsOff, sguSGQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16(dg, sguVScOff, sguSGScLo, 0)
	a.GlobalLoadB128Ex(u, sguVQsOff, sguSUQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16(du, sguVScOff, sguSUScLo, 0)
}

func (b *sharedGateUpDynBuilder) emitLoadSmemX8(tStart uint32, tag string) {
	a := b.a
	for p := range uint32(2) {
		a.SAddCoU32(sguSTmp0, sguSSubID, rdna4.SImm(tStart+p*4))
		a.SCmpLtU32(sguSTmp0, sguSBatchT)
		a.SCBranchSCC0(fmt.Sprintf("%s_sk%d", tag, p))
		a.SMulI32Lit(sguSTmp1, sguSTmp0, sguD*4)
		a.SAddCoU32(sguSTokXLo, sguSXLo, sguSTmp1)
		a.SAddCoCiU32(sguSTokXHi, sguSXHi, rdna4.SImm(0))
		a.SMulI32Lit(sguSTmp1, sguSIter, 2048)
		a.SAddCoU32(sguSTokXLo, sguSTokXLo, sguSTmp1)
		a.SAddCoCiU32(sguSTokXHi, sguSTokXHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128(sguVX, sguVXOff, sguSTokXLo, 0)
		a.GlobalLoadB128(sguVX1, sguVXOff, sguSTokXLo, 512)
		a.GlobalLoadB128(sguVG, sguVXOff, sguSTokXLo, 1024)
		a.GlobalLoadB128(sguVU, sguVXOff, sguSTokXLo, 1536)
		a.SWaitLoadCnt(0)
		a.SClause(3)
		a.DSStoreB128(sguVSmXWr, sguVX, uint16(p*8192+0))
		a.DSStoreB128(sguVSmXWr, sguVX1, uint16(p*8192+512))
		a.DSStoreB128(sguVSmXWr, sguVG, uint16(p*8192+1024))
		a.DSStoreB128(sguVSmXWr, sguVU, uint16(p*8192+1536))
		a.Label(fmt.Sprintf("%s_sk%d", tag, p))
	}
}

func (b *sharedGateUpDynBuilder) emitDecodeHalf(half uint32) {
	a := b.a
	for w := range uint32(2) {
		sw := half*2 + w
		for k := range uint32(4) {
			a.VBfeI32(sguVG+w*4+k, rdna4.VReg(sguVCurG+sw), rdna4.SImm(k*8), rdna4.SImm(8))
			a.VCvtF32I32(sguVG+w*4+k, rdna4.VReg(sguVG+w*4+k))
			a.VBfeI32(sguVU+w*4+k, rdna4.VReg(sguVCurU+sw), rdna4.SImm(k*8), rdna4.SImm(8))
			a.VCvtF32I32(sguVU+w*4+k, rdna4.VReg(sguVU+w*4+k))
		}
	}
	for k := uint32(0); k < 8; k += 2 {
		a.VDualMulF32(sguVG+k, rdna4.VReg(sguVCurDG), sguVG+k, sguVU+k+1, rdna4.VReg(sguVCurDU), sguVU+k+1)
		a.VDualMulF32(sguVG+k+1, rdna4.VReg(sguVCurDG), sguVG+k+1, sguVU+k, rdna4.VReg(sguVCurDU), sguVU+k)
	}
}

func (b *sharedGateUpDynBuilder) emitDotSmemX8Half(tBase, half uint32, tag string) {
	a := b.a
	a.SMinU32(sguSLim, sguSBatchT, rdna4.SImm(tBase+8))
	a.SSubCoU32(sguSLim, sguSLim, rdna4.SImm(tBase))
	hOff := uint16(half * 32)
	for dt := range uint32(8) {
		t := tBase + dt
		a.SCmpLeU32(sguSLim, rdna4.SImm(dt))
		a.SCBranchSCC1(tag + "_done")
		off := uint16(dt*2048) + hOff
		a.SClause(1)
		a.DSLoadB128(sguVX, sguVRdXOff, off)
		a.DSLoadB128(sguVX1, sguVRdXOff, off+16)
		a.SWaitDSCnt(1)
		for p := range uint32(2) {
			a.VDualFmacF32(sguVAccGU+t*2, rdna4.VReg(sguVG+p*2+0), sguVX+p*2+0, sguVAccGU+t*2+1, rdna4.VReg(sguVU+p*2+1), sguVX+p*2+1)
			a.VDualFmacF32(sguVAccGU+t*2, rdna4.VReg(sguVG+p*2+1), sguVX+p*2+1, sguVAccGU+t*2+1, rdna4.VReg(sguVU+p*2+0), sguVX+p*2+0)
		}
		a.SWaitDSCnt(0)
		for p := range uint32(2) {
			a.VDualFmacF32(sguVAccGU+t*2, rdna4.VReg(sguVG+4+p*2+0), sguVX1+p*2+0, sguVAccGU+t*2+1, rdna4.VReg(sguVU+4+p*2+1), sguVX1+p*2+1)
			a.VDualFmacF32(sguVAccGU+t*2, rdna4.VReg(sguVG+4+p*2+1), sguVX1+p*2+1, sguVAccGU+t*2+1, rdna4.VReg(sguVU+4+p*2+0), sguVX1+p*2+0)
		}
	}
	a.Label(tag + "_done")
}

func (b *sharedGateUpDynBuilder) emitMainLoop() {
	a := b.a
	a.SMovB32(sguSIter, rdna4.SImm(0))
	b.emitLoadW(sguVPrefG, sguVPrefU, sguVPrefDG, sguVPrefDU)

	a.Label("sgu_loop")
	a.SWaitLoadCnt(0)
	for i := range uint32(4) {
		a.VMovB32(sguVCurG+i, rdna4.VReg(sguVPrefG+i))
		a.VMovB32(sguVCurU+i, rdna4.VReg(sguVPrefU+i))
	}
	a.VMovB32(sguVCurDG, rdna4.VReg(sguVPrefDG))
	a.VMovB32(sguVCurDU, rdna4.VReg(sguVPrefDU))

	b.emitLoadSmemX8(0, "sx0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32(sguSIter, sguSIter, rdna4.SImm(1))
	a.SAddCoU32Lit(sguSGQsLo, sguSGQsLo, 512)
	a.SAddCoCiU32(sguSGQsHi, sguSGQsHi, rdna4.SImm(0))
	a.SAddCoU32(sguSGScLo, sguSGScLo, rdna4.SImm(32))
	a.SAddCoCiU32(sguSGScHi, sguSGScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sguSUQsLo, sguSUQsLo, 512)
	a.SAddCoCiU32(sguSUQsHi, sguSUQsHi, rdna4.SImm(0))
	a.SAddCoU32(sguSUScLo, sguSUScLo, rdna4.SImm(32))
	a.SAddCoCiU32(sguSUScHi, sguSUScHi, rdna4.SImm(0))
	a.SCmpLtU32(sguSIter, rdna4.SImm(5))
	a.SCSelectB32(sguSHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SCmpEqU32(sguSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sgu_pref")
	b.emitLoadW(sguVPrefG, sguVPrefU, sguVPrefDG, sguVPrefDU)
	a.Label("skip_sgu_pref")

	a.VCvtF32F16E64(sguVCurDG, rdna4.VReg(sguVCurDG), false)
	a.VCvtF32F16E64(sguVCurDU, rdna4.VReg(sguVCurDU), false)

	b.emitDecodeHalf(0)
	b.emitDotSmemX8Half(0, 0, "sd0h0")
	b.emitDecodeHalf(1)
	b.emitDotSmemX8Half(0, 1, "sd0h1")

	a.SCmpLeU32(sguSBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("sgu_chunk_done")
	a.SBarrier()
	a.SSubCoU32(sguSIter, sguSIter, rdna4.SImm(1))
	b.emitLoadSmemX8(8, "sx1")
	a.SAddCoU32(sguSIter, sguSIter, rdna4.SImm(1))
	a.SWaitDSCnt(0)
	a.SBarrier()
	b.emitDecodeHalf(0)
	b.emitDotSmemX8Half(8, 0, "sd1h0")
	b.emitDecodeHalf(1)
	b.emitDotSmemX8Half(8, 1, "sd1h1")
	a.Label("sgu_chunk_done")

	a.SCmpEqU32(sguSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("sgu_epilog")
	a.SBarrier()
	a.SBranch("sgu_loop")
}

func (b *sharedGateUpDynBuilder) emitEpilogue() {
	a := b.a
	a.Label("sgu_epilog")
	a.SMovB32Lit(sguSNegLog2E, 0xBFB8AA3B)
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(sguSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("sred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, sguVAccGU+t*2, sguVT0)
		rdna4.EmitWave32ReduceSumF32(a, sguVAccGU+t*2+1, sguVT0)
	}
	a.Label("sred_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sguSTmp0, sguSRow, rdna4.SImm(2))
	a.VMovB32(sguVT2, sguSTmp0)
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(sguSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("sst_done")
		}
		a.VMulF32(sguVT0, sguSNegLog2E, sguVAccGU+t*2)
		a.VExpF32(sguVT0, rdna4.VReg(sguVT0))
		a.VAddF32(sguVT0, rdna4.SFltPos1, sguVT0)
		a.VRcpF32(sguVT0, rdna4.VReg(sguVT0))
		a.VMulF32(sguVT0, rdna4.VReg(sguVAccGU+t*2), sguVT0)
		a.VMulF32(sguVT0, rdna4.VReg(sguVT0), sguVAccGU+t*2+1)
		a.GlobalStoreB32(sguVT2, sguVT0, sguSOutLo, int32(t*640*4))
	}
	a.Label("sst_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}
