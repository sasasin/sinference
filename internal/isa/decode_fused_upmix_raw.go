package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	hcuD          = 2560
	hcuK          = 320
	hcuRowBytes   = (hcuK / 32) * 34
	hcuScaleBytes = (hcuK / 32) * 2
	hcuCRowStride = hcuD * hcuRowBytes

	hcuSWUpLo    = 0
	hcuSWUpHi    = 1
	hcuSLoLo     = 2
	hcuSXNLo     = 4
	hcuSXLo      = 6
	hcuSXHostLo  = 8
	hcuSSubID    = 14
	hcuSD        = 15
	hcuSScLo     = 16
	hcuSScHi     = 17
	hcuSQsLo     = 18
	hcuSQsHi     = 19
	hcuSTmp0     = 20
	hcuSTmp1     = 21
	hcuSMask20   = 22
	hcuSQuarter  = 23
	hcuSNegLog2E = 24
	hcuSSaveExec = 25
	hcuSXNRowOff = 26
	hcuSDi       = 27
	hcuSScBaseLo = 28
	hcuSScBaseHi = 29
	hcuSQsBaseLo = 30
	hcuSQsBaseHi = 31
	hcuSWg       = 32
)

type hcUpMixRawBuilder struct {
	a           *rdna4.Asm
	batchT      int
	writeHostX  bool
	ldsHostBase uint16
	vPrefQ      uint32
	vPrefD      uint32
	vCurQ       uint32
	vCurD       uint32
	vR          uint32
	vLo0        uint32
	vLid        uint32
	vLane       uint32
	vQsOff      uint32
	vScOff      uint32
	vLoOff      uint32
	vTmp0       uint32
	vTmp1       uint32
	vTmp2       uint32
	vgprCount   uint32
}

func newHCUpMixRawBuilder(batchT int, writeHostX bool) *hcUpMixRawBuilder {
	b := uint32(3 * batchT)
	return &hcUpMixRawBuilder{
		a:           rdna4.NewAsm(),
		batchT:      batchT,
		writeHostX:  writeHostX,
		ldsHostBase: uint16(batchT * hcuK * 2),
		vPrefQ:      b + 0,
		vPrefD:      b + 4,
		vCurQ:       b + 5,
		vCurD:       b + 9,
		vR:          b + 10,
		vLo0:        b + 14,
		vLid:        b + 30,
		vLane:       b + 31,
		vQsOff:      b + 32,
		vScOff:      b + 33,
		vLoOff:      b + 34,
		vTmp0:       b + 35,
		vTmp1:       b + 36,
		vTmp2:       b + 37,
		vgprCount:   ((b + 38 + 7) / 8) * 8,
	}
}

// BuildDecodeHCUpMixRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing hc_*_up (10240 x 320 Q8_0 SoA) + HCMixUp directly into X[t, d]
// (and 64-byte cacheline-aligned coalesced SCOPE_SYS PCIe writes to XHost[t, d] when writeHostX=true).
// Grid = (160, 1, 1), localX = 128 (4 waves x 4 dims/wave = 16 dims/WG -> 4x less lo traffic!).
func BuildDecodeHCUpMixRawSpec(batchT int, writeHostX bool) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	suffix := ""
	if writeHostX {
		suffix = "_host"
	}
	name := fmt.Sprintf("decode_hc_up_mix_t%d%s", batchT, suffix)
	ldsBytes := uint32(batchT * hcuK * 2)
	if writeHostX {
		ldsBytes += uint32(batchT * 64)
	}

	b := newHCUpMixRawBuilder(batchT, writeHostX)
	b.emitPrologueLoLoad()
	b.emitWaveCoords()
	b.emitLoadRow320(b.vPrefQ, b.vPrefD)
	b.a.SWaitDSCnt(0)
	b.a.SBarrier()
	b.emitDimLoop()
	if writeHostX {
		b.emitHostWrite()
	}

	b.a.Label("epilog_done")
	b.a.SWaitStoreCnt(0)
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCUpMixRawSpec(%d, %v): %v", batchT, writeHostX, err))
	}
	spec := rdna4.KernelSpec{
		Name:           name,
		VGPRCount:      b.vgprCount,
		SGPRCount:      40,
		LDSBytes:       ldsBytes,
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
			{Offset: 0x20, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

func (b *hcUpMixRawBuilder) emitPrologueLoLoad() {
	a := b.a
	a.VMovB32(b.vLid, rdna4.VReg(0))
	a.SMovB32(hcuSWg, rdna4.RegTTmp9)

	totalLoV4 := uint32(b.batchT * (hcuK / 4))
	nLoChunks := (totalLoV4 + 127) / 128
	chunkRegs := [5]uint32{b.vLo0 + 0, b.vLo0 + 4, b.vLo0 + 8, b.vLo0 + 12, b.vCurQ}
	a.SMovB32Lit(hcuSTmp0, totalLoV4)
	for ch := range nLoChunks {
		if ch == 0 {
			a.VMovB32(b.vTmp0, rdna4.VReg(b.vLid))
		} else {
			a.VAddNcU32Lit(b.vTmp0, ch*128, b.vLid)
		}
		a.VCmpGtU32(hcuSTmp0, b.vTmp0)
		a.SAndSaveExecB32(hcuSSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("lo_ld_sk_%d", ch))
		a.VLshlrevB32(b.vTmp1, rdna4.SImm(4), b.vTmp0)
		a.GlobalLoadB128(chunkRegs[ch], b.vTmp1, hcuSLoLo, 0)
		a.Label(fmt.Sprintf("lo_ld_sk_%d", ch))
		a.SMovB32(rdna4.RegExecLo, hcuSSaveExec)
	}
	a.SWaitLoadCnt(0)
	for ch := range nLoChunks {
		if ch == 0 {
			a.VMovB32(b.vTmp0, rdna4.VReg(b.vLid))
		} else {
			a.VAddNcU32Lit(b.vTmp0, ch*128, b.vLid)
		}
		a.VCmpGtU32(hcuSTmp0, b.vTmp0)
		a.SAndSaveExecB32(hcuSSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("lo_st_sk_%d", ch))
		a.VCvtPkRtzF16F32(chunkRegs[ch]+0, rdna4.VReg(chunkRegs[ch]+0), chunkRegs[ch]+1)
		a.VCvtPkRtzF16F32(chunkRegs[ch]+1, rdna4.VReg(chunkRegs[ch]+2), chunkRegs[ch]+3)
		a.VLshlrevB32(b.vTmp1, rdna4.SImm(3), b.vTmp0)
		a.DSStoreB64(b.vTmp1, chunkRegs[ch], 0)
		a.Label(fmt.Sprintf("lo_st_sk_%d", ch))
		a.SMovB32(rdna4.RegExecLo, hcuSSaveExec)
	}
}

func (b *hcUpMixRawBuilder) emitWaveCoords() {
	a := b.a
	a.VLshrrevB32(b.vTmp0, rdna4.SImm(5), b.vLid)
	a.VReadLaneB32(hcuSSubID, b.vTmp0, rdna4.SImm(0))
	a.VAndB32(b.vLane, rdna4.SImm(31), b.vLid)

	a.SLshlB32(hcuSD, hcuSWg, rdna4.SImm(4))
	a.SLshlB32(hcuSTmp0, hcuSSubID, rdna4.SImm(2))
	a.SAddCoU32(hcuSD, hcuSD, hcuSTmp0)

	a.SMulI32Lit(hcuSTmp0, hcuSD, hcuRowBytes)
	a.SAddCoU32(hcuSScBaseLo, hcuSWUpLo, hcuSTmp0)
	a.SAddCoCiU32(hcuSScBaseHi, hcuSWUpHi, rdna4.SImm(0))
	a.SAddCoU32(hcuSQsBaseLo, hcuSScBaseLo, rdna4.SImm(hcuScaleBytes))
	a.SAddCoCiU32(hcuSQsBaseHi, hcuSScBaseHi, rdna4.SImm(0))

	a.SMovB32Lit(hcuSMask20, 0x000FFFFF)
	a.SMovB32Lit(hcuSQuarter, 0x3E800000)
	a.SMovB32Lit(hcuSNegLog2E, 0xBFB8AA3B)

	a.VLshlrevB32(b.vQsOff, rdna4.SImm(4), b.vLane)
	a.VLshrrevB32(b.vScOff, rdna4.SImm(1), b.vLane)
	a.VLshlrevB32(b.vScOff, rdna4.SImm(1), b.vScOff)
	a.VLshlrevB32(b.vLoOff, rdna4.SImm(5), b.vLane)
	a.VMovB32(b.vPrefD, rdna4.SImm(0))

	a.SMovB32(hcuSScLo, hcuSScBaseLo)
	a.SMovB32(hcuSScHi, hcuSScBaseHi)
	a.SMovB32(hcuSQsLo, hcuSQsBaseLo)
	a.SMovB32(hcuSQsHi, hcuSQsBaseHi)
}

func (b *hcUpMixRawBuilder) emitLoadRow320(q, d uint32) {
	a := b.a
	a.SMovB32(rdna4.RegExecLo, hcuSMask20)
	a.SClause(1)
	a.GlobalLoadB128Ex(q, b.vQsOff, hcuSQsLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadU16(d, b.vScOff, hcuSScLo, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
}

func (b *hcUpMixRawBuilder) emitDimLoop() {
	a := b.a
	a.SMovB32(hcuSDi, rdna4.SImm(0))
	a.Label("di_loop")
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}
	a.SLshlB32(hcuSXNRowOff, hcuSD, rdna4.SImm(2))
	for c := range uint32(4) {
		b.emitChannelStep(c)
	}

	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(hcuSTmp0, hcuSD, rdna4.SImm(2))
	a.VMovB32(b.vTmp0, hcuSTmp0)
	if b.writeHostX {
		a.SLshlB32(hcuSTmp1, hcuSSubID, rdna4.SImm(2))
		a.SAddCoU32(hcuSTmp1, hcuSTmp1, hcuSDi)
		a.SLshlB32(hcuSTmp1, hcuSTmp1, rdna4.SImm(2))
		a.VMovB32(b.vTmp2, hcuSTmp1)
	}
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.VMulF32(t, hcuSQuarter, t)
		a.GlobalStoreB32(b.vTmp0, t, hcuSXLo, int32(t*hcuD*4))
		if b.writeHostX {
			a.DSStoreB32(b.vTmp2, t, b.ldsHostBase+uint16(t*64))
		}
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SAddCoU32(hcuSD, hcuSD, rdna4.SImm(1))
	a.SAddCoU32(hcuSDi, hcuSDi, rdna4.SImm(1))
	a.SCmpLtU32(hcuSDi, rdna4.SImm(4))
	a.SCBranchSCC1("di_loop")
}

func (b *hcUpMixRawBuilder) emitChannelStep(c uint32) {
	a := b.a
	a.SWaitLoadCnt(0)
	for i := range uint32(4) {
		a.VMovB32(b.vCurQ+i, rdna4.VReg(b.vPrefQ+i))
	}
	a.VMovB32(b.vCurD, rdna4.VReg(b.vPrefD))

	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(b.vTmp0, hcuSXNRowOff)
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.GlobalLoadB32(uint32(2*b.batchT)+t, b.vTmp0, hcuSXNLo, int32(t*10240*4))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	if c < 3 {
		a.SAddCoU32Lit(hcuSScLo, hcuSScLo, hcuCRowStride)
		a.SAddCoCiU32(hcuSScHi, hcuSScHi, rdna4.SImm(0))
		a.SAddCoU32Lit(hcuSQsLo, hcuSQsLo, hcuCRowStride)
		a.SAddCoCiU32(hcuSQsHi, hcuSQsHi, rdna4.SImm(0))
		b.emitLoadRow320(b.vPrefQ, b.vPrefD)
		a.SAddCoU32Lit(hcuSXNRowOff, hcuSXNRowOff, hcuD*4)
	} else {
		a.SAddCoU32(hcuSTmp0, hcuSDi, rdna4.SImm(1))
		a.SCmpLtU32(hcuSTmp0, rdna4.SImm(4))
		a.SCBranchSCC0("skip_nxtdi_pref")
		a.SAddCoU32Lit(hcuSScBaseLo, hcuSScBaseLo, hcuRowBytes)
		a.SAddCoCiU32(hcuSScBaseHi, hcuSScBaseHi, rdna4.SImm(0))
		a.SAddCoU32Lit(hcuSQsBaseLo, hcuSQsBaseLo, hcuRowBytes)
		a.SAddCoCiU32(hcuSQsBaseHi, hcuSQsBaseHi, rdna4.SImm(0))
		a.SMovB32(hcuSScLo, hcuSScBaseLo)
		a.SMovB32(hcuSScHi, hcuSScBaseHi)
		a.SMovB32(hcuSQsLo, hcuSQsBaseLo)
		a.SMovB32(hcuSQsHi, hcuSQsBaseHi)
		b.emitLoadRow320(b.vPrefQ, b.vPrefD)
		a.Label("skip_nxtdi_pref")
	}

	b.emitChannelDot(c)
}

func (b *hcUpMixRawBuilder) emitChannelDot(c uint32) {
	a := b.a
	a.VCvtF32F16E64(b.vCurD, rdna4.VReg(b.vCurD), false)
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.VMovB32(uint32(b.batchT)+t, rdna4.SImm(0))
	}

	a.SMovB32(rdna4.RegExecLo, hcuSMask20)
	for w := range uint32(4) {
		for k := range uint32(4) {
			a.VBfeI32(b.vR+k, rdna4.VReg(b.vCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
		}
		for k := range uint32(4) {
			a.VCvtF32I32(b.vR+k, rdna4.VReg(b.vR+k))
		}
		a.VCvtPkRtzF16F32(b.vR+0, rdna4.VReg(b.vR+0), b.vR+1)
		a.VCvtPkRtzF16F32(b.vR+1, rdna4.VReg(b.vR+2), b.vR+3)

		for tBase := uint32(0); tBase < uint32(b.batchT); tBase += 8 {
			cnt := min(uint32(b.batchT)-tBase, 8)
			if cnt > 1 {
				a.SClause(uint16(cnt - 1))
			}
			for dt := uint32(0); dt < cnt; dt++ {
				t := tBase + dt
				a.DSLoadB64(b.vLo0+dt*2, b.vLoOff, uint16(t*hcuK*2+w*8))
			}
			a.SWaitDSCnt(0)
			for dt := uint32(0); dt < cnt; dt++ {
				t := tBase + dt
				a.VDot2F32F16(uint32(b.batchT)+t, rdna4.VReg(b.vR+0), rdna4.VReg(b.vLo0+dt*2+0), rdna4.VReg(uint32(b.batchT)+t))
				a.VDot2F32F16(uint32(b.batchT)+t, rdna4.VReg(b.vR+1), rdna4.VReg(b.vLo0+dt*2+1), rdna4.VReg(uint32(b.batchT)+t))
			}
		}
	}
	for t := uint32(0); t < uint32(b.batchT); t++ {
		a.VMulF32(uint32(b.batchT)+t, rdna4.VReg(b.vCurD), uint32(b.batchT)+t)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	for t := uint32(0); t < uint32(b.batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, uint32(b.batchT)+t, b.vTmp0)
	}

	if c < 3 {
		a.SWaitLoadCnt(2)
	} else {
		a.SAddCoU32(hcuSTmp0, hcuSDi, rdna4.SImm(1))
		a.SCmpLtU32(hcuSTmp0, rdna4.SImm(4))
		a.SCBranchSCC0("di_wait0")
		a.SWaitLoadCnt(2)
		a.SBranch("di_waitd")
		a.Label("di_wait0")
		a.SWaitLoadCnt(0)
		a.Label("di_waitd")
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	for t := uint32(0); t < uint32(b.batchT); t++ {
		vUp := uint32(b.batchT) + t
		vXn := uint32(2*b.batchT) + t
		a.VMulF32(b.vTmp1, hcuSNegLog2E, vUp)
		a.VExpF32(b.vTmp1, rdna4.VReg(b.vTmp1))
		a.VAddF32(b.vTmp1, rdna4.SFltPos1, b.vTmp1)
		a.VRcpF32(b.vTmp1, rdna4.VReg(b.vTmp1))
		a.VFmacF32(t, rdna4.VReg(vXn), b.vTmp1)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
}

func (b *hcUpMixRawBuilder) emitHostWrite() {
	a := b.a
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SCmpEqU32(hcuSSubID, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.VCmpGtU32(rdna4.SImm(uint32(b.batchT*4)), b.vLane)
	a.SAndSaveExecB32(hcuSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("host_done")
	a.VLshlrevB32(b.vTmp0, rdna4.SImm(4), b.vLane)
	a.DSLoadB128(b.vLo0, b.vTmp0, b.ldsHostBase)
	a.SWaitDSCnt(0)
	a.VLshrrevB32(b.vTmp1, rdna4.SImm(2), b.vLane)
	a.VAndB32(b.vTmp2, rdna4.SImm(3), b.vLane)
	a.VLshlrevB32(b.vTmp2, rdna4.SImm(4), b.vTmp2)
	a.SLshlB32(hcuSTmp0, hcuSWg, rdna4.SImm(6))
	a.VAddNcU32(b.vTmp2, hcuSTmp0, b.vTmp2)
	a.VMadU32U24Lit(b.vTmp1, rdna4.VReg(b.vTmp1), hcuD*4, rdna4.VReg(b.vTmp2))
	a.GlobalStoreB128Ex(b.vTmp1, b.vLo0, hcuSXHostLo, 0, 0, rdna4.ScopeSYS)
	a.Label("host_done")
	a.SMovB32(rdna4.RegExecLo, hcuSSaveExec)
}
