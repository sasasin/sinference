package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	hcuwmD          = 2560
	hcuwmK          = 320
	hcuwmRowBytes   = (hcuwmK / 32) * 34
	hcuwmScaleBytes = (hcuwmK / 32) * 2
	hcuwmCRowStride = hcuwmD * hcuwmRowBytes
	hcuwmLoStride   = 648
	hcuwmWStride    = 136
	hcuwmLDSWBase   = 10368
	hcuwmWaveWBytes = 16 * hcuwmWStride
	hcuwmLDSTotal   = hcuwmLDSWBase + 4*hcuwmWaveWBytes

	hcuwmSWUpLo    = 0
	hcuwmSWUpHi    = 1
	hcuwmSLoLo     = 2
	hcuwmSXNLo     = 4
	hcuwmSXNHi     = 5
	hcuwmSXLo      = 6
	hcuwmSXHostLo  = 8
	hcuwmSBatchT   = 10
	hcuwmSSubID    = 15
	hcuwmSWScLo    = 16
	hcuwmSWScHi    = 17
	hcuwmSWQsLo    = 18
	hcuwmSWQsHi    = 19
	hcuwmSDBase    = 20
	hcuwmSNegLog2E = 21
	hcuwmSQuarter  = 22
	hcuwmSSaveExec = 23
	hcuwmSTOkMask  = 24
	hcuwmSTmp0     = 25
	hcuwmSTmp1     = 26
	hcuwmSXNBaseLo = 28
	hcuwmSXNBaseHi = 29
	hcuwmSHostOff  = 30
	hcuwmSWg       = 31

	hcuwmVAccC    = 0
	hcuwmVPrefQ0  = 8
	hcuwmVPrefQ1  = 12
	hcuwmVCurQ0   = 16
	hcuwmVCurQ1   = 20
	hcuwmVMatA    = 24
	hcuwmVMatB    = 28
	hcuwmVMatA2   = 32
	hcuwmVMatB2   = 36
	hcuwmVPrefD0  = 40
	hcuwmVPrefD1  = 41
	hcuwmVCurD0   = 42
	hcuwmVCurD1   = 43
	hcuwmVLid     = 44
	hcuwmVLane    = 45
	hcuwmVQsOff   = 46
	hcuwmVScOff   = 47
	hcuwmVSmWrW   = 48
	hcuwmVRdWOff  = 49
	hcuwmVRdLoOff = 50
	hcuwmVSmLoWr  = 51
	hcuwmVXNOff   = 52
	hcuwmVT0      = 53
	hcuwmVT1      = 54
	hcuwmVT2      = 55
	hcuwmVT3      = 56
	hcuwmVT4      = 57
	hcuwmVT5      = 58
	hcuwmVLoBase  = 59
	hcuwmVTmpX    = 60
)

type hcUpMixWMMADynBuilder struct {
	a          *rdna4.Asm
	writeHostX bool
}

// BuildDecodeHCUpMixWMMADynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 WMMA kernel fusing hc_*_up [10240 x 320 Q8_0 SoA] + HCMixUp.
//   - Grid = (160, 1, 1), localX = 128 (4 waves/WG = 1 HC channel c = subID per wave).
//   - Zero Split-K reduction & ZERO SBarrier inside the K-loop!
//   - 20 VWmmaF16F32 (5 tiles x 4 K-steps x 16 dims x 16 tokens) per wave.
//   - Coalesced 64-byte writes to X[t, d] (and ScopeSYS B128 to XHost[t, d] when writeHostX=true).
func BuildDecodeHCUpMixWMMADynRawSpec(writeHostX bool) rdna4.KernelSpec {
	suf := ""
	if writeHostX {
		suf = "_host"
	}
	name := "decode_hc_up_mix_wmma_dyn" + suf

	b := &hcUpMixWMMADynBuilder{a: rdna4.NewAsm(), writeHostX: writeHostX}
	b.emitPrologue()
	b.emitLoLoad()
	b.emitLoadW64(hcuwmVPrefQ0, hcuwmVPrefQ1, hcuwmVPrefD0, hcuwmVPrefD1)
	b.emitWMMAOffsets()
	b.emitKLoop()
	b.emitMixStore()
	b.emitOutReduce()

	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCUpMixWMMADynRawSpec(%v): %v", writeHostX, err))
	}
	spec := rdna4.KernelSpec{
		Name:           name,
		VGPRCount:      64,
		SGPRCount:      40,
		LDSBytes:       hcuwmLDSTotal,
		KernargSize:    48,
		MaxWGSize:      128,
		WGPModeZero:    true,
		DirectUserSGPR: 12,
		Code:           words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

func (b *hcUpMixWMMADynBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(hcuwmVLid, rdna4.VReg(0))
	a.SMovB32(hcuwmSWg, rdna4.RegTTmp9)

	a.SCmpEqU32(hcuwmSBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(hcuwmVT0, rdna4.SImm(5), hcuwmVLid)
	a.VReadFirstLaneB32(hcuwmSSubID, hcuwmVT0)
	a.VAndB32(hcuwmVLane, rdna4.SImm(31), hcuwmVLid)
	a.SLshlB32(hcuwmSDBase, hcuwmSWg, rdna4.SImm(4))

	// Compute wave c's Q8_0 SoA weight pointers: (subID * 2560 + wg * 16) * 340
	a.SMulI32Lit(hcuwmSTmp0, hcuwmSSubID, hcuwmCRowStride)
	a.SMulI32Lit(hcuwmSTmp1, hcuwmSDBase, hcuwmRowBytes)
	a.SAddCoU32(hcuwmSTmp0, hcuwmSTmp0, hcuwmSTmp1)
	a.SAddCoU32(hcuwmSWScLo, hcuwmSWUpLo, hcuwmSTmp0)
	a.SAddCoCiU32(hcuwmSWScHi, hcuwmSWUpHi, rdna4.SImm(0))
	a.SAddCoU32(hcuwmSWQsLo, hcuwmSWScLo, rdna4.SImm(hcuwmScaleBytes))
	a.SAddCoCiU32(hcuwmSWQsHi, hcuwmSWScHi, rdna4.SImm(0))

	// Weight loader offsets (r8 = lane>>2 [0..7], c4 = lane&3 [0..3])
	a.VLshrrevB32(hcuwmVT1, rdna4.SImm(2), hcuwmVLane)
	a.VAndB32(hcuwmVT2, rdna4.SImm(3), hcuwmVLane)
	a.SMovB32Lit(hcuwmSTmp0, hcuwmRowBytes)
	a.VMulLoU32(hcuwmVT3, rdna4.VReg(hcuwmVT1), hcuwmSTmp0)
	a.VLshlrevB32(hcuwmVT4, rdna4.SImm(4), hcuwmVT2)
	a.VAddNcU32(hcuwmVQsOff, rdna4.VReg(hcuwmVT3), hcuwmVT4)
	a.VLshrrevB32(hcuwmVT4, rdna4.SImm(1), hcuwmVT2)
	a.VLshlrevB32(hcuwmVT4, rdna4.SImm(1), hcuwmVT4)
	a.VAddNcU32(hcuwmVScOff, rdna4.VReg(hcuwmVT3), hcuwmVT4)

	// vSmWrW = ldsWBase + subID*waveWBytes + r8*wStride + c4*32
	a.VLshlrevB32(hcuwmVT4, rdna4.SImm(5), hcuwmVT2)
	a.VMadU32U24Lit(hcuwmVSmWrW, rdna4.VReg(hcuwmVT1), hcuwmWStride, rdna4.VReg(hcuwmVT4))
	a.SMulI32Lit(hcuwmSTmp0, hcuwmSSubID, hcuwmWaveWBytes)
	a.VAddNcU32(hcuwmVSmWrW, hcuwmSTmp0, hcuwmVSmWrW)
	a.VAddNcU32Lit(hcuwmVSmWrW, hcuwmLDSWBase, hcuwmVSmWrW)
}

func (b *hcUpMixWMMADynBuilder) emitLoadW64(q0, q1, d0, d1 uint32) {
	a := b.a
	a.SClause(3)
	a.GlobalLoadB128Ex(q0, hcuwmVQsOff, hcuwmSWQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(q1, hcuwmVQsOff, hcuwmSWQsLo, 8*hcuwmRowBytes, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadU16(d0, hcuwmVScOff, hcuwmSWScLo, 0)
	a.GlobalLoadU16(d1, hcuwmVScOff, hcuwmSWScLo, 8*hcuwmRowBytes)
}

func (b *hcUpMixWMMADynBuilder) emitLoLoad() {
	a := b.a
	// Cooperatively load & pack lo[0..BatchT-1, 0..319] -> smemLo (zero-pad t >= BatchT to 16).
	a.VLshrrevB32(hcuwmVT1, rdna4.SImm(3), hcuwmVLid)
	a.VAndB32(hcuwmVT2, rdna4.SImm(7), hcuwmVLid)
	a.VCmpGtU32(hcuwmSBatchT, hcuwmVT1)
	a.SMovB32(hcuwmSTOkMask, rdna4.RegVccLo)
	a.SMovB32Lit(hcuwmSTmp0, hcuwmK*4)
	a.VMulLoU32(hcuwmVLoBase, rdna4.VReg(hcuwmVT1), hcuwmSTmp0)
	a.VLshlrevB32(hcuwmVT3, rdna4.SImm(4), hcuwmVT2)
	a.VAddNcU32(hcuwmVLoBase, rdna4.VReg(hcuwmVLoBase), hcuwmVT3)
	a.VLshlrevB32(hcuwmVT3, rdna4.SImm(3), hcuwmVT2)
	a.VMadU32U24Lit(hcuwmVSmLoWr, rdna4.VReg(hcuwmVT1), hcuwmLoStride, rdna4.VReg(hcuwmVT3))

	// Zero-pad inactive rows (tLd >= BatchT)
	a.SNotB32(hcuwmSTmp0, hcuwmSTOkMask)
	a.SAndSaveExecB32(hcuwmSSaveExec, hcuwmSTmp0)
	a.SCBranchExecZ("skip_lo_zero")
	a.VMovB32(hcuwmVMatA+0, rdna4.SImm(0))
	a.VMovB32(hcuwmVMatA+1, rdna4.SImm(0))
	for g := range uint32(10) {
		a.DSStoreB64(hcuwmVSmLoWr, hcuwmVMatA, uint16(g*64))
	}
	a.Label("skip_lo_zero")
	a.SMovB32(rdna4.RegExecLo, hcuwmSSaveExec)

	// Load active lo rows with ping-pong double buffering
	a.SAndSaveExecB32(hcuwmSSaveExec, hcuwmSTOkMask)
	a.SCBranchExecZ("skip_lo_ld")
	loBufA := [2]uint32{hcuwmVMatA, hcuwmVMatA2}
	loBufB := [2]uint32{hcuwmVMatB, hcuwmVMatB2}
	a.SClause(1)
	a.GlobalLoadB128(loBufA[0], hcuwmVLoBase, hcuwmSLoLo, 0)
	a.GlobalLoadB128(loBufB[0], hcuwmVLoBase, hcuwmSLoLo, 128)
	for g := uint32(0); g < 10; g += 2 {
		cur := (g / 2) & 1
		if g+2 < 10 {
			nxt := cur ^ 1
			a.SClause(1)
			a.GlobalLoadB128(loBufA[nxt], hcuwmVLoBase, hcuwmSLoLo, int32((g+2)*128))
			a.GlobalLoadB128(loBufB[nxt], hcuwmVLoBase, hcuwmSLoLo, int32((g+3)*128))
			a.SWaitLoadCnt(2)
		} else {
			a.SWaitLoadCnt(0)
		}
		b.emitStoreLoPair(loBufA[cur], loBufB[cur], g)
	}
	a.Label("skip_lo_ld")
	a.SMovB32(rdna4.RegExecLo, hcuwmSSaveExec)
}

func (b *hcUpMixWMMADynBuilder) emitStoreLoPair(bA, bB, g uint32) {
	a := b.a
	a.VCvtPkRtzF16F32(bA+0, rdna4.VReg(bA+0), bA+1)
	a.VCvtPkRtzF16F32(bA+1, rdna4.VReg(bA+2), bA+3)
	a.VCvtPkRtzF16F32(bB+0, rdna4.VReg(bB+0), bB+1)
	a.VCvtPkRtzF16F32(bB+1, rdna4.VReg(bB+2), bB+3)
	a.SClause(1)
	a.DSStoreB64(hcuwmVSmLoWr, bA, uint16(g*64))
	a.DSStoreB64(hcuwmVSmLoWr, bB, uint16((g+1)*64))
}

func (b *hcUpMixWMMADynBuilder) emitWMMAOffsets() {
	a := b.a
	a.VAndB32(hcuwmVT1, rdna4.SImm(15), hcuwmVLane)
	a.VLshrrevB32(hcuwmVT2, rdna4.SImm(4), hcuwmVLane)
	a.VLshlrevB32(hcuwmVT2, rdna4.SImm(4), hcuwmVT2)
	a.VMadU32U24Lit(hcuwmVRdLoOff, rdna4.VReg(hcuwmVT1), hcuwmLoStride, rdna4.VReg(hcuwmVT2))
	a.VMadU32U24Lit(hcuwmVRdWOff, rdna4.VReg(hcuwmVT1), hcuwmWStride, rdna4.VReg(hcuwmVT2))
	a.SMulI32Lit(hcuwmSTmp0, hcuwmSSubID, hcuwmWaveWBytes)
	a.VAddNcU32(hcuwmVRdWOff, hcuwmSTmp0, hcuwmVRdWOff)
	a.VAddNcU32Lit(hcuwmVRdWOff, hcuwmLDSWBase, hcuwmVRdWOff)

	for r := range uint32(8) {
		a.VMovB32(hcuwmVAccC+r, rdna4.SImm(0))
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *hcUpMixWMMADynBuilder) emitDequant8(vQ, vD uint32, dstOff uint16) {
	a := b.a
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
	a.VMovB32(hcuwmVT4, rdna4.VReg(vD))
	a.VMovB32(hcuwmVT5, rdna4.VReg(vD))
	for half := range uint32(2) {
		for dw := range uint32(2) {
			w := half*2 + dw
			a.VBfeI32(hcuwmVT0, rdna4.VReg(vQ+w), rdna4.SImm(0), rdna4.SImm(8))
			a.VBfeI32(hcuwmVT1, rdna4.VReg(vQ+w), rdna4.SImm(8), rdna4.SImm(8))
			a.VBfeI32(hcuwmVT2, rdna4.VReg(vQ+w), rdna4.SImm(16), rdna4.SImm(8))
			a.VBfeI32(hcuwmVT3, rdna4.VReg(vQ+w), rdna4.SImm(24), rdna4.SImm(8))
			a.VCvtF32I32(hcuwmVT0, rdna4.VReg(hcuwmVT0))
			a.VCvtF32I32(hcuwmVT1, rdna4.VReg(hcuwmVT1))
			a.VCvtF32I32(hcuwmVT2, rdna4.VReg(hcuwmVT2))
			a.VCvtF32I32(hcuwmVT3, rdna4.VReg(hcuwmVT3))
			a.VDualMulF32(hcuwmVT0, rdna4.VReg(hcuwmVT4), hcuwmVT0, hcuwmVT1, rdna4.VReg(hcuwmVT5), hcuwmVT1)
			a.VDualMulF32(hcuwmVT2, rdna4.VReg(hcuwmVT4), hcuwmVT2, hcuwmVT3, rdna4.VReg(hcuwmVT5), hcuwmVT3)
			if dw == 0 {
				a.VCvtPkRtzF16F32(hcuwmVMatA+0, rdna4.VReg(hcuwmVT0), hcuwmVT1)
				a.VCvtPkRtzF16F32(hcuwmVMatA+1, rdna4.VReg(hcuwmVT2), hcuwmVT3)
			} else {
				a.VCvtPkRtzF16F32(hcuwmVMatA+2, rdna4.VReg(hcuwmVT0), hcuwmVT1)
				a.VCvtPkRtzF16F32(hcuwmVMatA+3, rdna4.VReg(hcuwmVT2), hcuwmVT3)
				a.DSStoreB128(hcuwmVSmWrW, hcuwmVMatA, dstOff+uint16(half*16))
			}
		}
	}
}

func (b *hcUpMixWMMADynBuilder) emitKLoop() {
	a := b.a
	for kt := range uint32(5) {
		a.SWaitLoadCnt(0)
		for i := range uint32(4) {
			a.VMovB32(hcuwmVCurQ0+i, rdna4.VReg(hcuwmVPrefQ0+i))
			a.VMovB32(hcuwmVCurQ1+i, rdna4.VReg(hcuwmVPrefQ1+i))
		}
		a.VMovB32(hcuwmVCurD0, rdna4.VReg(hcuwmVPrefD0))
		a.VMovB32(hcuwmVCurD1, rdna4.VReg(hcuwmVPrefD1))

		if kt < 4 {
			a.SAddCoU32(hcuwmSWQsLo, hcuwmSWQsLo, rdna4.SImm(64))
			a.SAddCoCiU32(hcuwmSWQsHi, hcuwmSWQsHi, rdna4.SImm(0))
			a.SAddCoU32(hcuwmSWScLo, hcuwmSWScLo, rdna4.SImm(4))
			a.SAddCoCiU32(hcuwmSWScHi, hcuwmSWScHi, rdna4.SImm(0))
			b.emitLoadW64(hcuwmVPrefQ0, hcuwmVPrefQ1, hcuwmVPrefD0, hcuwmVPrefD1)
		}

		b.emitDequant8(hcuwmVCurQ0, hcuwmVCurD0, 0)
		b.emitDequant8(hcuwmVCurQ1, hcuwmVCurD1, 8*hcuwmWStride)
		a.SWaitDSCnt(0)

		loBase := uint16(kt * 128)
		a.SClause(3)
		a.DSLoadB128(hcuwmVMatA, hcuwmVRdWOff, 0)
		a.DSLoadB128(hcuwmVMatB, hcuwmVRdLoOff, loBase+0)
		a.DSLoadB128(hcuwmVMatA2, hcuwmVRdWOff, 32)
		a.DSLoadB128(hcuwmVMatB2, hcuwmVRdLoOff, loBase+32)
		a.SWaitDSCnt(2)
		a.VWmmaF16F32(hcuwmVAccC, hcuwmVMatA, hcuwmVMatB, hcuwmVAccC)
		a.SWaitDSCnt(0)
		a.VWmmaF16F32(hcuwmVAccC, hcuwmVMatA2, hcuwmVMatB2, hcuwmVAccC)

		a.SClause(3)
		a.DSLoadB128(hcuwmVMatA, hcuwmVRdWOff, 64)
		a.DSLoadB128(hcuwmVMatB, hcuwmVRdLoOff, loBase+64)
		a.DSLoadB128(hcuwmVMatA2, hcuwmVRdWOff, 96)
		a.DSLoadB128(hcuwmVMatB2, hcuwmVRdLoOff, loBase+96)
		a.SWaitDSCnt(2)
		a.VWmmaF16F32(hcuwmVAccC, hcuwmVMatA, hcuwmVMatB, hcuwmVAccC)
		a.SWaitDSCnt(0)
		a.VWmmaF16F32(hcuwmVAccC, hcuwmVMatA2, hcuwmVMatB2, hcuwmVAccC)
	}
	a.SBarrier()
}

func (b *hcUpMixWMMADynBuilder) emitMixStore() {
	a := b.a
	a.VAndB32(hcuwmVT0, rdna4.SImm(15), hcuwmVLane)
	a.VLshrrevB32(hcuwmVT1, rdna4.SImm(4), hcuwmVLane)
	a.VLshlrevB32(hcuwmVT1, rdna4.SImm(3), hcuwmVT1)
	a.VCmpGtU32(hcuwmSBatchT, hcuwmVT0)
	a.SAndSaveExecB32(hcuwmSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("mix_store_skip")

	a.SMulI32Lit(hcuwmSTmp0, hcuwmSSubID, hcuwmD*4)
	a.SLshlB32(hcuwmSTmp1, hcuwmSDBase, rdna4.SImm(2))
	a.SAddCoU32(hcuwmSTmp0, hcuwmSTmp0, hcuwmSTmp1)
	a.SAddCoU32(hcuwmSXNBaseLo, hcuwmSXNLo, hcuwmSTmp0)
	a.SAddCoCiU32(hcuwmSXNBaseHi, hcuwmSXNHi, rdna4.SImm(0))

	a.VLshlrevB32(hcuwmVT2, rdna4.SImm(2), hcuwmVT1)
	a.VMadU32U24Lit(hcuwmVXNOff, rdna4.VReg(hcuwmVT0), 10240*4, rdna4.VReg(hcuwmVT2))

	a.SClause(1)
	a.GlobalLoadB128(hcuwmVMatA+0, hcuwmVXNOff, hcuwmSXNBaseLo, 0)
	a.GlobalLoadB128(hcuwmVMatB+0, hcuwmVXNOff, hcuwmSXNBaseLo, 16)
	a.SWaitLoadCnt(0)

	a.SMovB32Lit(hcuwmSNegLog2E, 0xBFB8AA3B)
	a.VLshlrevB32(hcuwmVT3, rdna4.SImm(6), hcuwmVT0)
	a.VAddNcU32(hcuwmVT3, rdna4.VReg(hcuwmVT3), hcuwmVT2)
	a.SLshlB32(hcuwmSTmp0, hcuwmSSubID, rdna4.SImm(10))
	a.VAddNcU32(hcuwmVT3, hcuwmSTmp0, hcuwmVT3)
	for e := range uint32(8) {
		vXn := hcuwmVMatA + e
		if e >= 4 {
			vXn = hcuwmVMatB + (e - 4)
		}
		a.VMulF32(hcuwmVTmpX, hcuwmSNegLog2E, hcuwmVAccC+e)
		a.VExpF32(hcuwmVTmpX, rdna4.VReg(hcuwmVTmpX))
		a.VAddF32(hcuwmVTmpX, rdna4.SFltPos1, hcuwmVTmpX)
		a.VRcpF32(hcuwmVTmpX, rdna4.VReg(hcuwmVTmpX))
		a.VMulF32(hcuwmVTmpX, rdna4.VReg(vXn), hcuwmVTmpX)
		a.DSStoreB32(hcuwmVT3, hcuwmVTmpX, uint16(e*4))
	}
	a.Label("mix_store_skip")
	a.SMovB32(rdna4.RegExecLo, hcuwmSSaveExec)

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *hcUpMixWMMADynBuilder) emitOutReduce() {
	a := b.a
	a.SMovB32Lit(hcuwmSQuarter, 0x3E800000)
	a.SLshlB32(hcuwmSHostOff, hcuwmSWg, rdna4.SImm(6))
	a.SLshlB32(hcuwmSTmp0, hcuwmSDBase, rdna4.SImm(2))
	a.VAndB32(hcuwmVT0, rdna4.SImm(15), hcuwmVLane)
	a.VLshlrevB32(hcuwmVT1, rdna4.SImm(2), hcuwmVT0)

	for dt := range uint32(4) {
		a.SLshlB32(hcuwmSTmp1, hcuwmSSubID, rdna4.SImm(2))
		a.SAddCoU32(hcuwmSTmp1, hcuwmSTmp1, rdna4.SImm(dt))
		a.SCmpLtU32(hcuwmSTmp1, hcuwmSBatchT)
		a.SCBranchSCC0(fmt.Sprintf("out_done_%d", dt))

		a.VCmpGtU32(rdna4.SImm(16), hcuwmVLane)
		a.SAndSaveExecB32(hcuwmSSaveExec, rdna4.RegVccLo)
		a.SLshlB32(hcuwmSTmp1, hcuwmSTmp1, rdna4.SImm(6))
		a.VAddNcU32(hcuwmVT2, hcuwmSTmp1, hcuwmVT1)
		a.SClause(3)
		a.DSLoadB32(hcuwmVMatA+0, hcuwmVT2, 0)
		a.DSLoadB32(hcuwmVMatA+1, hcuwmVT2, 1024)
		a.DSLoadB32(hcuwmVMatA+2, hcuwmVT2, 2048)
		a.DSLoadB32(hcuwmVMatA+3, hcuwmVT2, 3072)
		a.SWaitDSCnt(0)
		a.VAddF32(hcuwmVMatA+0, rdna4.VReg(hcuwmVMatA+0), hcuwmVMatA+1)
		a.VAddF32(hcuwmVMatA+2, rdna4.VReg(hcuwmVMatA+2), hcuwmVMatA+3)
		a.VAddF32(hcuwmVMatA+0, rdna4.VReg(hcuwmVMatA+0), hcuwmVMatA+2)
		a.VMulF32(hcuwmVMatA+0, hcuwmSQuarter, hcuwmVMatA+0)
		if b.writeHostX {
			a.DSStoreB32(hcuwmVT2, hcuwmVMatA+0, 0)
		}

		a.SLshlB32(hcuwmSTmp1, hcuwmSSubID, rdna4.SImm(2))
		a.SAddCoU32(hcuwmSTmp1, hcuwmSTmp1, rdna4.SImm(dt))
		a.SMulI32Lit(hcuwmSTmp1, hcuwmSTmp1, hcuwmD*4)
		a.SAddCoU32(hcuwmSTmp1, hcuwmSTmp1, hcuwmSHostOff)
		a.VAddNcU32(hcuwmVT3, hcuwmSTmp1, hcuwmVT1)
		a.GlobalStoreB32(hcuwmVT3, hcuwmVMatA+0, hcuwmSXLo, 0)
		a.SMovB32(rdna4.RegExecLo, hcuwmSSaveExec)

		if b.writeHostX {
			b.emitOutHostWrite(dt)
		}
		a.Label(fmt.Sprintf("out_done_%d", dt))
	}
}

func (b *hcUpMixWMMADynBuilder) emitOutHostWrite(dt uint32) {
	a := b.a
	a.SWaitDSCnt(0)
	a.VCmpGtU32(rdna4.SImm(4), hcuwmVLane)
	a.SAndSaveExecB32(hcuwmSSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(hcuwmVT3, rdna4.SImm(4), hcuwmVLane)
	a.SLshlB32(hcuwmSTmp1, hcuwmSSubID, rdna4.SImm(2))
	a.SAddCoU32(hcuwmSTmp1, hcuwmSTmp1, rdna4.SImm(dt))
	a.SLshlB32(hcuwmSTmp1, hcuwmSTmp1, rdna4.SImm(6))
	a.VAddNcU32(hcuwmVT2, hcuwmSTmp1, hcuwmVT3)
	a.DSLoadB128(hcuwmVMatB, hcuwmVT2, 0)
	a.SWaitDSCnt(0)
	a.SLshlB32(hcuwmSTmp1, hcuwmSSubID, rdna4.SImm(2))
	a.SAddCoU32(hcuwmSTmp1, hcuwmSTmp1, rdna4.SImm(dt))
	a.SMulI32Lit(hcuwmSTmp1, hcuwmSTmp1, hcuwmD*4)
	a.SAddCoU32(hcuwmSTmp1, hcuwmSTmp1, hcuwmSHostOff)
	a.VAddNcU32(hcuwmVT3, hcuwmSTmp1, hcuwmVT3)
	a.GlobalStoreB128Ex(hcuwmVT3, hcuwmVMatB, hcuwmSXHostLo, 0, 0, rdna4.ScopeSYS)
	a.SMovB32(rdna4.RegExecLo, hcuwmSSaveExec)
}

const (
	rshdD      = 2560
	rshdLDSRed = uint16(16384)

	rshdSXLo      = 0
	rshdSXHi      = 1
	rshdSWRtrLo   = 2
	rshdSWRtrHi   = 3
	rshdSRtrOutLo = 4
	rshdSWShLo    = 6
	rshdSWShHi    = 7
	rshdSShOutLo  = 8
	rshdSBatchT   = 10
	rshdSSubID    = 15
	rshdSRLocal   = 16
	rshdSKHalf    = 17
	rshdSRow      = 18
	rshdSIsShWave = 19
	rshdSWRowLo   = 20
	rshdSWRowHi   = 21
	rshdSWShPtrLo = 22
	rshdSWShPtrHi = 23
	rshdSIter     = 24
	rshdSTmp0     = 25
	rshdSTmp1     = 26
	rshdSLim      = 27
	rshdSHasNext  = 28
	rshdSTokXLo   = 30
	rshdSTokXHi   = 31
	rshdSHalfOff  = 32
	rshdSWg       = 33

	rshdVAcc   = 0
	rshdVShAcc = 16
	rshdVPrefW = 32
	rshdVCurW  = 40
	rshdVShW   = 48
	rshdVX0    = 56
	rshdVLid   = 64
	rshdVLane  = 65
	rshdVOff0  = 66
	rshdVTmp0  = 67
	rshdVOff1  = 69
	rshdVX1    = 70
)

type routerShDotDynBuilder struct {
	a *rdna4.Asm
}

// BuildDecodeRouterShDotDynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 kernel fusing Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32).
//   - Grid = (128, 1, 1), localX = 256 (8 waves/WG = 16 waves/CU on R9700!).
//   - 4 rows/WG x 2 K-halves (5 iters x 256 floats/half), cooperative exact-FP32 LDS smemX (16 KB).
//   - Exact FP32 accumulation -> bit-exact T=1 == T=2..16 for Gate A.
func BuildDecodeRouterShDotDynRawSpec() rdna4.KernelSpec {
	b := &routerShDotDynBuilder{a: rdna4.NewAsm()}
	b.emitPrologue()
	b.emitIterLoop()
	b.emitEpilogueReduce()
	b.emitEpilogueStoreLDS()
	b.emitEpilogueStoreGlobal()

	b.a.Label("epilog_done")
	b.a.SWaitStoreCnt(0)
	b.a.Label("early_exit")
	b.a.SEndPgm()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeRouterShDotDynRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:           "decode_router_shdot_dyn",
		VGPRCount:      80,
		SGPRCount:      40,
		LDSBytes:       16704,
		KernargSize:    48,
		MaxWGSize:      256,
		WGPModeZero:    true,
		DirectUserSGPR: 12,
		Code:           words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(decode_router_shdot_dyn): %v", err))
	}
	return spec
}

func (b *routerShDotDynBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(rshdVLid, rdna4.VReg(0))
	a.SMovB32(rshdSWg, rdna4.RegTTmp9)

	a.SCmpEqU32(rshdSBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(rshdVTmp0, rdna4.SImm(5), rshdVLid)
	a.VReadFirstLaneB32(rshdSSubID, rshdVTmp0)
	a.VAndB32(rshdVLane, rdna4.SImm(31), rshdVLid)
	a.VLshlrevB32(rshdVOff0, rdna4.SImm(4), rshdVLane)

	a.SAndB32(rshdSRLocal, rshdSSubID, rdna4.SImm(3))
	a.SLshrB32(rshdSKHalf, rshdSSubID, rdna4.SImm(2))
	a.SLshlB32(rshdSRow, rshdSWg, rdna4.SImm(2))
	a.SAddCoU32(rshdSRow, rshdSRow, rshdSRLocal)
	a.SCmpEqU32(rshdSRow, rdna4.SImm(0))
	a.SCSelectB32(rshdSIsShWave, rdna4.SImm(1), rdna4.SImm(0))

	a.SLshlB32(rshdSHalfOff, rshdSKHalf, rdna4.SImm(13))

	a.SMulI32Lit(rshdSTmp0, rshdSRow, rshdD*4)
	a.SMulI32Lit(rshdSTmp1, rshdSKHalf, (rshdD/2)*4)
	a.SAddCoU32(rshdSTmp0, rshdSTmp0, rshdSTmp1)
	a.SAddCoU32(rshdSWRowLo, rshdSWRtrLo, rshdSTmp0)
	a.SAddCoCiU32(rshdSWRowHi, rshdSWRtrHi, rdna4.SImm(0))
	a.SAddCoU32(rshdSWShPtrLo, rshdSWShLo, rshdSTmp1)
	a.SAddCoCiU32(rshdSWShPtrHi, rshdSWShHi, rdna4.SImm(0))

	for t := range uint32(32) {
		a.VMovB32(t, rdna4.SImm(0))
	}
}

func (b *routerShDotDynBuilder) emitLoadW256(vDst, sAddrLo uint32) {
	a := b.a
	a.SClause(1)
	a.GlobalLoadB128Ex(vDst+0, rshdVOff0, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vDst+4, rshdVOff0, sAddrLo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)
}

func (b *routerShDotDynBuilder) emitLoadSmemX8(tStart uint32, tag string) {
	a := b.a
	for p := range uint32(2) {
		a.SAddCoU32(rshdSTmp0, rshdSRLocal, rdna4.SImm(tStart+p*4))
		a.SCmpLtU32(rshdSTmp0, rshdSBatchT)
		a.SCBranchSCC0(fmt.Sprintf("%s_sk%d", tag, p))
		a.SMulI32Lit(rshdSTmp1, rshdSTmp0, rshdD*4)
		a.SAddCoU32(rshdSTokXLo, rshdSXLo, rshdSTmp1)
		a.SAddCoCiU32(rshdSTokXHi, rshdSXHi, rdna4.SImm(0))
		a.SMulI32Lit(rshdSTmp1, rshdSKHalf, (rshdD/2)*4)
		a.SAddCoU32(rshdSTokXLo, rshdSTokXLo, rshdSTmp1)
		a.SAddCoCiU32(rshdSTokXHi, rshdSTokXHi, rdna4.SImm(0))
		a.SMulI32Lit(rshdSTmp1, rshdSIter, 1024)
		a.SAddCoU32(rshdSTokXLo, rshdSTokXLo, rshdSTmp1)
		a.SAddCoCiU32(rshdSTokXHi, rshdSTokXHi, rdna4.SImm(0))
		a.SClause(1)
		a.GlobalLoadB128(rshdVX0+0, rshdVOff0, rshdSTokXLo, 0)
		a.GlobalLoadB128(rshdVX0+4, rshdVOff0, rshdSTokXLo, 512)
		a.SLshlB32(rshdSTmp1, rshdSRLocal, rdna4.SImm(10))
		a.SAddCoU32(rshdSTmp1, rshdSTmp1, rshdSHalfOff)
		a.VAddNcU32(rshdVOff1, rshdSTmp1, rshdVOff0)
		a.SWaitLoadCnt(0)
		a.SClause(1)
		a.DSStoreB128(rshdVOff1, rshdVX0+0, uint16(p*4096))
		a.DSStoreB128(rshdVOff1, rshdVX0+4, uint16(p*4096+512))
		a.Label(fmt.Sprintf("%s_sk%d", tag, p))
	}
}

func (b *routerShDotDynBuilder) emitDotSmemX(tBase uint32, tag string) {
	a := b.a
	a.SMinU32(rshdSLim, rshdSBatchT, rdna4.SImm(tBase+8))
	a.SSubCoU32(rshdSLim, rshdSLim, rdna4.SImm(tBase))
	a.VAddNcU32(rshdVOff1, rshdSHalfOff, rshdVOff0)
	for dt := uint32(0); dt < 8; dt += 2 {
		b.emitDotSmemXPair(dt, tBase, tag)
	}
	a.SWaitDSCnt(0)
	a.Label(tag + "_done")
}

func (b *routerShDotDynBuilder) emitDotSmemXPair(dt, tBase uint32, tag string) {
	a := b.a
	t := tBase + dt
	a.SCmpLeU32(rshdSLim, rdna4.SImm(dt))
	a.SCBranchSCC1(tag + "_done")
	off0 := uint16(dt * 1024)
	off1 := uint16((dt + 1) * 1024)
	a.SClause(3)
	a.DSLoadB128(rshdVX0+0, rshdVOff1, off0)
	a.DSLoadB128(rshdVX0+4, rshdVOff1, off0+512)
	a.DSLoadB128(rshdVX1+0, rshdVOff1, off1)
	a.DSLoadB128(rshdVX1+4, rshdVOff1, off1+512)
	a.SWaitDSCnt(2)
	a.SCmpLeU32(rshdSLim, rdna4.SImm(dt+1))
	a.SCBranchSCC1(fmt.Sprintf("%s_odd_%d", tag, dt))

	a.SWaitDSCnt(0)
	for k := range uint32(8) {
		a.VDualFmacF32(rshdVAcc+t, rdna4.VReg(rshdVCurW+k), rshdVX0+k, rshdVAcc+t+1, rdna4.VReg(rshdVCurW+k), rshdVX1+k)
	}
	a.SCmpEqU32(rshdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("%s_noshp_%d", tag, dt))
	for k := range uint32(8) {
		a.VDualFmacF32(rshdVShAcc+t, rdna4.VReg(rshdVShW+k), rshdVX0+k, rshdVShAcc+t+1, rdna4.VReg(rshdVShW+k), rshdVX1+k)
	}
	a.Label(fmt.Sprintf("%s_noshp_%d", tag, dt))
	a.SBranch(fmt.Sprintf("%s_pd_%d", tag, dt))

	a.Label(fmt.Sprintf("%s_odd_%d", tag, dt))
	for k := range uint32(8) {
		a.VFmacF32(rshdVAcc+t, rdna4.VReg(rshdVCurW+k), rshdVX0+k)
	}
	a.SCmpEqU32(rshdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1(fmt.Sprintf("%s_nosh_%d", tag, dt))
	for k := range uint32(8) {
		a.VFmacF32(rshdVShAcc+t, rdna4.VReg(rshdVShW+k), rshdVX0+k)
	}
	a.Label(fmt.Sprintf("%s_nosh_%d", tag, dt))
	a.Label(fmt.Sprintf("%s_pd_%d", tag, dt))
}

func (b *routerShDotDynBuilder) emitIterLoop() {
	a := b.a
	a.SMovB32(rshdSIter, rdna4.SImm(0))
	b.emitLoadW256(rshdVPrefW, rshdSWRowLo)

	a.Label("rtr_iter_loop")
	b.emitLoadSmemX8(0, "rx0")
	a.SWaitLoadCnt(0)
	for i := range uint32(8) {
		a.VMovB32(rshdVCurW+i, rdna4.VReg(rshdVPrefW+i))
	}
	a.SCmpEqU32(rshdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_ld")
	b.emitLoadW256(rshdVShW, rshdSWShPtrLo)
	a.SWaitLoadCnt(0)
	a.Label("skip_sh_ld")

	a.SAddCoU32(rshdSIter, rshdSIter, rdna4.SImm(1))
	a.SAddCoU32Lit(rshdSWRowLo, rshdSWRowLo, 1024)
	a.SAddCoCiU32(rshdSWRowHi, rshdSWRowHi, rdna4.SImm(0))
	a.SAddCoU32Lit(rshdSWShPtrLo, rshdSWShPtrLo, 1024)
	a.SAddCoCiU32(rshdSWShPtrHi, rshdSWShPtrHi, rdna4.SImm(0))
	a.SCmpLtU32(rshdSIter, rdna4.SImm(5))
	a.SCSelectB32(rshdSHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpGtU32(rshdSBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("skip_rtr_pref_top")
	a.SCmpEqU32(rshdSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_rtr_pref_top")
	b.emitLoadW256(rshdVPrefW, rshdSWRowLo)
	a.Label("skip_rtr_pref_top")

	b.emitDotSmemX(0, "rd0")

	a.SCmpLeU32(rshdSBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("rtr_chunk_done")
	a.SBarrier()
	a.SSubCoU32(rshdSIter, rshdSIter, rdna4.SImm(1))
	b.emitLoadSmemX8(8, "rx1")
	a.SAddCoU32(rshdSIter, rshdSIter, rdna4.SImm(1))
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SCmpEqU32(rshdSHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_rtr_pref_hi")
	b.emitLoadW256(rshdVPrefW, rshdSWRowLo)
	a.Label("skip_rtr_pref_hi")
	b.emitDotSmemX(8, "rd1")
	a.Label("rtr_chunk_done")

	a.SBarrier()
	a.SCmpEqU32(rshdSHasNext, rdna4.SImm(1))
	a.SCBranchSCC1("rtr_iter_loop")
}

func (b *routerShDotDynBuilder) emitEpilogueReduce() {
	a := b.a
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(rshdSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, rshdVAcc+t, rshdVTmp0)
	}
	a.Label("rred_done")
	a.SCmpEqU32(rshdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_red")
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(rshdSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("shred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, rshdVShAcc+t, rshdVTmp0)
	}
	a.Label("shred_done")
	a.Label("skip_sh_red")
}

func (b *routerShDotDynBuilder) emitEpilogueStoreLDS() {
	a := b.a
	a.SCmpEqU32(rshdSKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("skip_rred_wr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(rshdSTmp0, rshdSRLocal, rdna4.SImm(6))
	a.VMovB32(rshdVTmp0, rshdSTmp0)
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(rshdSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rred_wr_done")
		}
		a.DSStoreB32(rshdVTmp0, rshdVAcc+t, rshdLDSRed+uint16(t*4))
	}
	a.Label("rred_wr_done")
	a.SCmpEqU32(rshdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_wr")
	a.VMovB32(rshdVTmp0, rdna4.SImm(0))
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(rshdSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("sh_wr_done")
		}
		a.DSStoreB32(rshdVTmp0, rshdVShAcc+t, rshdLDSRed+uint16(4*64+t*4))
	}
	a.Label("sh_wr_done")
	a.Label("skip_sh_wr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("skip_rred_wr")

	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *routerShDotDynBuilder) emitEpilogueStoreGlobal() {
	a := b.a
	a.SCmpEqU32(rshdSKHalf, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(rshdSTmp0, rshdSRLocal, rdna4.SImm(6))
	a.VMovB32(rshdVTmp0, rshdSTmp0)
	a.SLshlB32(rshdSTmp1, rshdSRow, rdna4.SImm(2))
	a.VMovB32(rshdVOff1, rshdSTmp1)
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(rshdSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rst_done")
		}
		a.DSLoadB32(rshdVX0, rshdVTmp0, rshdLDSRed+uint16(t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(rshdVX0, rdna4.VReg(rshdVAcc+t), rshdVX0)
		a.GlobalStoreB32(rshdVOff1, rshdVX0, rshdSRtrOutLo, int32(t*512*4))
	}
	a.Label("rst_done")
	a.SCmpEqU32(rshdSIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_st")
	a.VMovB32(rshdVTmp0, rdna4.SImm(0))
	for t := range uint32(16) {
		if t > 0 {
			a.SCmpLeU32(rshdSBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("shst_done")
		}
		a.DSLoadB32(rshdVX0, rshdVTmp0, rshdLDSRed+uint16(4*64+t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(rshdVX0, rdna4.VReg(rshdVShAcc+t), rshdVX0)
		a.GlobalStoreB32(rshdVTmp0, rshdVX0, rshdSShOutLo, int32(t*4))
	}
	a.Label("shst_done")
	a.Label("skip_sh_st")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
}
