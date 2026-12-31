package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	gs8_sXLo, gs8_sXHi     = 4, 5
	gs8_sWLo, gs8_sWHi     = 6, 7
	gs8_sYLo, gs8_sYHi     = 8, 9
	gs8_sXSLo, gs8_sXSHi   = 10, 11
	gs8_sWSLo, gs8_sWSHi   = 12, 13
	gs8_sM, gs8_sN, gs8_sK = 14, 15, 16
	gs8_sScale, gs8_sFlags = 17, 18
	gs8_sNBlk              = 19
	gs8_sTileM, gs8_sTileN = 20, 21
	gs8_sMMax, gs8_sNMax   = 22, 23
	gs8_sKNext             = 24
	gs8_sGridN, gs8_sGridM = 25, 26
	gs8_sTmp0, gs8_sTmp1   = 27, 28
	gs8_sTmp2              = 29
	gs8_sSaveExec          = 30
	gs8_sSaveExec2         = 31
	gs8_sSaveExec3         = 32

	gs8_ldsA0  uint16 = 0
	gs8_ldsA1  uint16 = 5120
	gs8_ldsB0  uint16 = 10240
	gs8_ldsB1  uint16 = 15360
	gs8_ldsXSc uint16 = 20480
	gs8_ldsWSc uint16 = 20992
)

// BuildGemmS8ProdSpec emits our hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// 128x128 S8 WMMA GEMM kernel with 100% PrefillGemmPushConst ABI & Flags parity.
func BuildGemmS8ProdSpec(per256 bool) rdna4.KernelSpec {
	return buildGemmS8ProdSpecTH(per256, rdna4.THDefault, rdna4.THDefault)
}

type gemmS8Builder struct {
	a         *rdna4.Asm
	per256    bool
	thX, thW  uint32
	vgprCount uint32

	vPrefA0, vPrefA1, vPrefB0, vPrefB1 uint32
	vPing, vPong                       uint32
	vLid, vSmWrA, vSmRdA, vSmRdB       uint32
	vXOff0, vXOff1, vWOff0, vWOff1     uint32
	vScOff, vScTmp                     uint32
	vT0, vT1, vT2, vT3, vT4, vT5       uint32
	vWSc0, vWSc1                       uint32
	vWScOff, vXScOff                   uint32
}

func (b *gemmS8Builder) init(per256 bool, thX, thW uint32) {
	b.a = rdna4.NewAsm()
	b.per256 = per256
	b.thX = thX
	b.thW = thW
	if !per256 {
		b.vPrefA0, b.vPrefA1, b.vPrefB0, b.vPrefB1 = 64, 68, 72, 76
		b.vPing, b.vPong = 80, 88
		b.vLid, b.vSmWrA, b.vSmRdA, b.vSmRdB = 96, 97, 98, 99
		b.vXOff0, b.vXOff1, b.vWOff0, b.vWOff1 = 100, 101, 102, 103
		b.vT0, b.vT1, b.vT2, b.vT3, b.vT4, b.vT5 = 104, 105, 106, 107, 108, 109
		b.vWSc0, b.vWSc1 = 110, 111
		b.vgprCount = 120
	} else {
		b.vPrefA0, b.vPrefA1, b.vPrefB0, b.vPrefB1 = 128, 132, 136, 140
		b.vPing, b.vPong = 144, 152
		b.vLid, b.vSmWrA, b.vSmRdA, b.vSmRdB = 160, 161, 162, 163
		b.vXOff0, b.vXOff1, b.vWOff0, b.vWOff1 = 164, 165, 166, 167
		b.vScOff, b.vScTmp = 168, 169
		b.vT0, b.vT1, b.vT2, b.vT3, b.vT4, b.vT5 = 144, 145, 146, 147, 148, 149
		b.vWSc0, b.vWSc1 = 170, 171
		b.vWScOff, b.vXScOff = 172, 173
		b.vgprCount = 176
	}
}

func (b *gemmS8Builder) emitSetup() {
	a := b.a
	a.VMovB32(b.vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(gs8_sXLo, 0, 0x00)
	a.SLoadB128(gs8_sYLo, 0, 0x10)
	a.SLoadB128(gs8_sWSLo, 0, 0x20)
	a.SLoadB128(gs8_sK, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(gs8_sK, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(gs8_sM, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SCmpEqU32(gs8_sN, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.SAddCoU32Lit(gs8_sGridN, gs8_sN, 127)
	a.SLshrB32(gs8_sGridN, gs8_sGridN, rdna4.SImm(7))
	a.SAddCoU32Lit(gs8_sGridM, gs8_sM, 127)
	a.SLshrB32(gs8_sGridM, gs8_sGridM, rdna4.SImm(7))
	a.SLshrB32(gs8_sNBlk, gs8_sK, rdna4.SImm(8))

	a.SAndB32Lit(gs8_sTmp0, 3, 0xFFFFFFF8)
	a.SAddCoU32(gs8_sTmp1, gs8_sTmp0, rdna4.SImm(8))
	a.SCmpLeU32(gs8_sTmp1, gs8_sGridM)
	a.SCBranchSCC0("swiz_tail")
	a.SAndB32(gs8_sTmp1, 3, rdna4.SImm(7))
	a.SMulI32(gs8_sTmp1, gs8_sTmp1, gs8_sGridN)
	a.SAddCoU32(gs8_sTmp1, gs8_sTmp1, 2)
	a.SAndB32(gs8_sTmp2, gs8_sTmp1, rdna4.SImm(7))
	a.SAddCoU32(gs8_sTileM, gs8_sTmp0, gs8_sTmp2)
	a.SLshrB32(gs8_sTileN, gs8_sTmp1, rdna4.SImm(3))
	a.SBranch("swiz_done")
	a.Label("swiz_tail")
	a.SMovB32(gs8_sTileM, 3)
	a.SMovB32(gs8_sTileN, 2)
	a.Label("swiz_done")

	a.SCmpGeU32(gs8_sTileM, gs8_sGridM)
	a.SCBranchSCC1("early_exit")
	a.SCmpGeU32(gs8_sTileN, gs8_sGridN)
	a.SCBranchSCC1("early_exit")

	a.SLshlB32(gs8_sTileM, gs8_sTileM, rdna4.SImm(7))
	a.SLshlB32(gs8_sTileN, gs8_sTileN, rdna4.SImm(7))
	a.SSubCoU32(gs8_sMMax, gs8_sM, gs8_sTileM)
	a.SSubCoU32(gs8_sMMax, gs8_sMMax, rdna4.SImm(1))
	a.SSubCoU32(gs8_sNMax, gs8_sN, gs8_sTileN)
	a.SSubCoU32(gs8_sNMax, gs8_sNMax, rdna4.SImm(1))

	a.SMulI32(gs8_sTmp0, gs8_sTileM, gs8_sK)
	a.SMulHiU32(gs8_sTmp1, gs8_sTileM, gs8_sK)
	a.SAddCoU32(gs8_sXLo, gs8_sXLo, gs8_sTmp0)
	a.SAddCoCiU32(gs8_sXHi, gs8_sXHi, gs8_sTmp1)
	a.SMulI32(gs8_sTmp0, gs8_sTileN, gs8_sK)
	a.SMulHiU32(gs8_sTmp1, gs8_sTileN, gs8_sK)
	a.SAddCoU32(gs8_sWLo, gs8_sWLo, gs8_sTmp0)
	a.SAddCoCiU32(gs8_sWHi, gs8_sWHi, gs8_sTmp1)
}

func (b *gemmS8Builder) emitPrologueLoads() {
	a := b.a
	a.VLshrrevB32(b.vT0, rdna4.SImm(2), b.vLid)
	a.VAndB32(b.vT1, rdna4.SImm(3), b.vLid)
	a.VLshlrevB32(b.vT1, rdna4.SImm(4), b.vT1)
	a.VMadU32U24Lit(b.vSmWrA, rdna4.VReg(b.vT0), 80, rdna4.VReg(b.vT1))

	a.VMinU32(b.vT2, gs8_sMMax, b.vT0)
	a.VMulLoU32(b.vXOff0, rdna4.VReg(b.vT2), gs8_sK)
	a.VAddNcU32(b.vXOff0, rdna4.VReg(b.vXOff0), b.vT1)
	a.VAddNcU32(b.vT3, rdna4.SImm(64), b.vT0)
	a.VMinU32(b.vT2, gs8_sMMax, b.vT3)
	a.VMulLoU32(b.vXOff1, rdna4.VReg(b.vT2), gs8_sK)
	a.VAddNcU32(b.vXOff1, rdna4.VReg(b.vXOff1), b.vT1)
	a.VMinU32(b.vT2, gs8_sNMax, b.vT0)
	a.VMulLoU32(b.vWOff0, rdna4.VReg(b.vT2), gs8_sK)
	a.VAddNcU32(b.vWOff0, rdna4.VReg(b.vWOff0), b.vT1)
	a.VMinU32(b.vT2, gs8_sNMax, b.vT3)
	a.VMulLoU32(b.vWOff1, rdna4.VReg(b.vT2), gs8_sK)
	a.VAddNcU32(b.vWOff1, rdna4.VReg(b.vWOff1), b.vT1)

	a.SClause(3)
	a.GlobalLoadB128Ex(b.vPrefA0, b.vXOff0, gs8_sXLo, 0, b.thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefA1, b.vXOff1, gs8_sXLo, 0, b.thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefB0, b.vWOff0, gs8_sWLo, 0, b.thW, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefB1, b.vWOff1, gs8_sWLo, 0, b.thW, rdna4.ScopeCU)

	a.VLshrrevB32(b.vT0, rdna4.SImm(5), b.vLid)
	a.VLshrrevB32(b.vT1, rdna4.SImm(2), b.vT0)
	a.VLshlrevB32(b.vT1, rdna4.SImm(6), b.vT1)
	a.VAndB32(b.vT2, rdna4.SImm(3), b.vT0)
	a.VLshlrevB32(b.vT2, rdna4.SImm(5), b.vT2)
	a.VAndB32(b.vT3, rdna4.SImm(15), b.vLid)
	a.VLshrrevB32(b.vT4, rdna4.SImm(4), b.vLid)
	a.VAndB32(b.vT4, rdna4.SImm(1), b.vT4)
	a.VLshlrevB32(b.vT4, rdna4.SImm(3), b.vT4)

	a.VAddNcU32(b.vT5, rdna4.VReg(b.vT1), b.vT3)
	a.VMadU32U24Lit(b.vSmRdA, rdna4.VReg(b.vT5), 80, rdna4.VReg(b.vT4))
	a.VAddNcU32(b.vT5, rdna4.VReg(b.vT2), b.vT3)
	a.VMadU32U24Lit(b.vSmRdB, rdna4.VReg(b.vT5), 80, rdna4.VReg(b.vT4))
	a.VAddNcU32Lit(b.vSmRdB, uint32(gs8_ldsB0), b.vSmRdB)
}

func (b *gemmS8Builder) emitProloguePer256AndCommit() {
	a := b.a
	if b.per256 {
		a.VLshlrevB32(b.vWScOff, rdna4.SImm(2), b.vT5)
		a.VAddNcU32(b.vXScOff, rdna4.VReg(b.vT1), b.vT4)
		a.VLshlrevB32(b.vXScOff, rdna4.SImm(2), b.vXScOff)
		a.SMovB32(gs8_sSaveExec, rdna4.RegExecLo)
		a.SMovB32Lit(gs8_sTmp0, 128)
		a.VCmpGtU32(gs8_sTmp0, b.vLid)
		a.VMinU32(b.vT0, gs8_sMMax, b.vLid)
		a.VAddNcU32(b.vT0, gs8_sTileM, b.vT0)
		a.VAddNcU32Lit(b.vT1, 0xFFFFFF80, b.vLid)
		a.VMinU32(b.vT1, gs8_sNMax, b.vT1)
		a.VAddNcU32(b.vT1, gs8_sTileN, b.vT1)
		a.VCndMaskB32(b.vScOff, rdna4.VReg(b.vT1), b.vT0)
		a.VMulLoU32(b.vScOff, rdna4.VReg(b.vScOff), gs8_sNBlk)
		a.VLshlrevB32(b.vScOff, rdna4.SImm(2), b.vScOff)
		for r := uint32(64); r < 128; r++ {
			a.VMovB32(r, rdna4.SImm(0))
		}
	}
	for r := range uint32(64) {
		a.VMovB32(r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	b.emitCommitLDS()
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *gemmS8Builder) emit32WMMA() {
	a := b.a
	a.SClause(3)
	a.DSLoadB64(b.vPing+0, b.vSmRdB, 0)
	a.DSLoadB64(b.vPing+2, b.vSmRdB, 1280)
	a.DSLoadB64(b.vPing+4, b.vSmRdA, 0)
	a.DSLoadB64(b.vPing+6, b.vSmRdA, 1280)

	for ks := range uint16(4) {
		curB0, nxtB0 := b.vPing, b.vPong
		if ks&1 == 1 {
			curB0, nxtB0 = b.vPong, b.vPing
		}
		curB1, curA0, curA1 := curB0+2, curB0+4, curB0+6
		nxtB1, nxtA0, nxtA1 := nxtB0+2, nxtB0+4, nxtB0+6
		kOff := ks * 16

		a.SWaitDSCnt(1)
		a.VWmmaS8(0, curA0, curB0, 0)
		a.VWmmaS8(8, curA0, curB1, 8)
		a.DSLoadB64(curA0, b.vSmRdA, 2560+kOff)
		a.SWaitDSCnt(1)
		a.VWmmaS8(16, curA1, curB0, 16)
		a.VWmmaS8(24, curA1, curB1, 24)

		if ks < 3 {
			nOff := (ks + 1) * 16
			a.SClause(2)
			a.DSLoadB64(curA1, b.vSmRdA, 3840+kOff)
			a.DSLoadB64(nxtB0, b.vSmRdB, nOff)
			a.DSLoadB64(nxtB1, b.vSmRdB, 1280+nOff)
			a.SWaitDSCnt(3)
			a.VWmmaS8(32, curA0, curB0, 32)
			a.VWmmaS8(40, curA0, curB1, 40)
			a.SClause(1)
			a.DSLoadB64(nxtA0, b.vSmRdA, nOff)
			a.DSLoadB64(nxtA1, b.vSmRdA, 1280+nOff)
			a.SWaitDSCnt(4)
			a.VWmmaS8(48, curA1, curB0, 48)
			a.VWmmaS8(56, curA1, curB1, 56)
		} else {
			a.DSLoadB64(curA1, b.vSmRdA, 3840+kOff)
			a.SWaitDSCnt(1)
			a.VWmmaS8(32, curA0, curB0, 32)
			a.VWmmaS8(40, curA0, curB1, 40)
			a.SWaitDSCnt(0)
			a.SBarrierSignal()
			a.VWmmaS8(48, curA1, curB0, 48)
			a.VWmmaS8(56, curA1, curB1, 56)
			a.SBarrierWait()
		}
	}
}

func (b *gemmS8Builder) emitAdvanceAndPrefetch() {
	a := b.a
	a.SAddCoU32(gs8_sXLo, gs8_sXLo, rdna4.SImm(64))
	a.SAddCoCiU32(gs8_sXHi, gs8_sXHi, rdna4.SImm(0))
	a.SAddCoU32(gs8_sWLo, gs8_sWLo, rdna4.SImm(64))
	a.SAddCoCiU32(gs8_sWHi, gs8_sWHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(b.vPrefA0, b.vXOff0, gs8_sXLo, 0, b.thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefA1, b.vXOff1, gs8_sXLo, 0, b.thX, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefB0, b.vWOff0, gs8_sWLo, 0, b.thW, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(b.vPrefB1, b.vWOff1, gs8_sWLo, 0, b.thW, rdna4.ScopeCU)
}

func (b *gemmS8Builder) emitCommitLDS() {
	a := b.a
	a.SClause(3)
	a.DSStoreB128(b.vSmWrA, b.vPrefA0, gs8_ldsA0)
	a.DSStoreB128(b.vSmWrA, b.vPrefA1, gs8_ldsA1)
	a.DSStoreB128(b.vSmWrA, b.vPrefB0, gs8_ldsB0)
	a.DSStoreB128(b.vSmWrA, b.vPrefB1, gs8_ldsB1)
}

func (b *gemmS8Builder) emitMainLoopPerRow() {
	a := b.a
	a.SMovB32(gs8_sKNext, rdna4.SImm(64))
	a.SCmpGeU32(gs8_sKNext, gs8_sK)
	a.SCBranchSCC1("row_k_done")
	a.Label("row_k_loop")
	b.emitAdvanceAndPrefetch()
	b.emit32WMMA()
	a.SWaitLoadCnt(0)
	b.emitCommitLDS()
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32(gs8_sKNext, gs8_sKNext, rdna4.SImm(64))
	a.SCmpLtU32(gs8_sKNext, gs8_sK)
	a.SCBranchSCC1("row_k_loop")

	a.Label("row_k_done")
	b.emit32WMMA()

	a.SMovB32(gs8_sSaveExec, rdna4.RegExecLo)
	a.SMovB32Lit(gs8_sTmp0, 128)
	a.VCmpGtU32(gs8_sTmp0, b.vLid)
	a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("row_skip_xsc")
	a.VMinU32(b.vT0, gs8_sMMax, b.vLid)
	a.VAddNcU32(b.vT0, gs8_sTileM, b.vT0)
	a.VLshlrevB32(b.vT0, rdna4.SImm(2), b.vT0)
	a.GlobalLoadB32(b.vT1, b.vT0, gs8_sXSLo, 0)
	a.SWaitLoadCnt(0)
	a.VMulF32(b.vT1, gs8_sScale, b.vT1)
	a.VLshlrevB32(b.vT2, rdna4.SImm(2), b.vLid)
	a.DSStoreB32(b.vT2, b.vT1, gs8_ldsXSc)
	a.Label("row_skip_xsc")
	a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)

	a.VAddNcU32Lit(b.vT0, 0xFFFFFF80, b.vLid)
	a.VCmpGtU32(gs8_sTmp0, b.vT0)
	a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("row_skip_wsc")
	a.VMinU32(b.vT1, gs8_sNMax, b.vT0)
	a.VAddNcU32(b.vT1, gs8_sTileN, b.vT1)
	a.VLshlrevB32(b.vT1, rdna4.SImm(2), b.vT1)
	a.GlobalLoadB32(b.vT2, b.vT1, gs8_sWSLo, 0)
	a.SWaitLoadCnt(0)
	a.VLshlrevB32(b.vT3, rdna4.SImm(2), b.vT0)
	a.DSStoreB32(b.vT3, b.vT2, gs8_ldsWSc)
	a.Label("row_skip_wsc")
	a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	b.emitScalePerRow()
}

func (b *gemmS8Builder) emitScalePerRow() {
	a := b.a
	a.VLshrrevB32(b.vT0, rdna4.SImm(5), b.vLid)
	a.VLshrrevB32(b.vT1, rdna4.SImm(2), b.vT0)
	a.VLshlrevB32(b.vT1, rdna4.SImm(6), b.vT1)
	a.VAndB32(b.vT2, rdna4.SImm(3), b.vT0)
	a.VLshlrevB32(b.vT2, rdna4.SImm(5), b.vT2)
	a.VAndB32(b.vT3, rdna4.SImm(15), b.vLid)
	a.VLshrrevB32(b.vT4, rdna4.SImm(4), b.vLid)
	a.VAndB32(b.vT4, rdna4.SImm(1), b.vT4)
	a.VLshlrevB32(b.vT4, rdna4.SImm(3), b.vT4)

	a.VAddNcU32(b.vT5, rdna4.VReg(b.vT2), b.vT3)
	a.VLshlrevB32(b.vT5, rdna4.SImm(2), b.vT5)
	a.DSLoadB32(b.vWSc0, b.vT5, gs8_ldsWSc)
	a.DSLoadB32(b.vWSc1, b.vT5, gs8_ldsWSc+64)
	a.VAddNcU32(b.vT0, rdna4.VReg(b.vT1), b.vT4)
	a.VLshlrevB32(b.vT0, rdna4.SImm(2), b.vT0)
	a.SWaitDSCnt(0)

	for hm := range uint32(4) {
		for e := range uint32(8) {
			a.DSLoadB32(b.vPrefA0+e, b.vT0, gs8_ldsXSc+uint16((hm*16+e)*4))
		}
		a.SWaitDSCnt(0)
		for hn := range uint32(2) {
			ci := hm*2 + hn
			wScReg := b.vWSc0
			if hn == 1 {
				wScReg = b.vWSc1
			}
			for e := range uint32(8) {
				a.VCvtF32I32(ci*8+e, rdna4.VReg(ci*8+e))
				a.VMulF32(b.vPrefB0, rdna4.VReg(b.vPrefA0+e), wScReg)
				a.VMulF32(ci*8+e, rdna4.VReg(ci*8+e), b.vPrefB0)
			}
		}
	}
}

func (b *gemmS8Builder) emitMainLoopPer256() {
	a := b.a
	a.SMovB32(gs8_sKNext, rdna4.SImm(0))
	a.Label("blk_loop")
	for range 3 {
		b.emitAdvanceAndPrefetch()
		b.emit32WMMA()
		a.SWaitLoadCnt(0)
		b.emitCommitLDS()
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	a.SMovB32(gs8_sSaveExec, rdna4.RegExecLo)
	a.SMovB32Lit(gs8_sTmp0, 128)
	a.VCmpGtU32(gs8_sTmp0, b.vLid)
	a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("blk_skip_xsc_ld")
	a.GlobalLoadB32(b.vScTmp, b.vScOff, gs8_sXSLo, 0)
	a.Label("blk_skip_xsc_ld")
	a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)

	a.VAddNcU32Lit(b.vT0, 0xFFFFFF80, b.vLid)
	a.VCmpGtU32(gs8_sTmp0, b.vT0)
	a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ("blk_skip_wsc_ld")
	a.GlobalLoadB32(b.vScTmp, b.vScOff, gs8_sWSLo, 0)
	a.Label("blk_skip_wsc_ld")
	a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)

	a.SAddCoU32(gs8_sXSLo, gs8_sXSLo, rdna4.SImm(4))
	a.SAddCoCiU32(gs8_sXSHi, gs8_sXSHi, rdna4.SImm(0))
	a.SAddCoU32(gs8_sWSLo, gs8_sWSLo, rdna4.SImm(4))
	a.SAddCoCiU32(gs8_sWSHi, gs8_sWSHi, rdna4.SImm(0))

	a.SAddCoU32Lit(gs8_sKNext, gs8_sKNext, 256)
	a.SCmpLtU32(gs8_sKNext, gs8_sK)
	a.SCBranchSCC0("blk_no_next_pref")
	b.emitAdvanceAndPrefetch()
	a.Label("blk_no_next_pref")

	b.emit32WMMA()
	a.SWaitLoadCnt(0)
	a.VLshlrevB32(b.vT0, rdna4.SImm(2), b.vLid)
	a.DSStoreB32(b.vT0, b.vScTmp, gs8_ldsXSc)
	a.SCmpLtU32(gs8_sKNext, gs8_sK)
	a.SCBranchSCC0("blk_no_next_commit")
	b.emitCommitLDS()
	a.Label("blk_no_next_commit")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SClause(1)
	a.DSLoadB32(b.vWSc0, b.vWScOff, gs8_ldsWSc)
	a.DSLoadB32(b.vWSc1, b.vWScOff, gs8_ldsWSc+64)
	mulRegs := [4]uint32{148, 149, 158, 159}
	for hm := range uint32(4) {
		a.SClause(1)
		a.DSLoadB128(150, b.vXScOff, gs8_ldsXSc+uint16(hm*64))
		a.DSLoadB128(154, b.vXScOff, gs8_ldsXSc+uint16(hm*64+16))
		a.SWaitDSCnt(0)
		for hn := range uint32(2) {
			ci := hm*2 + hn
			wScReg := b.vWSc0
			if hn == 1 {
				wScReg = b.vWSc1
			}
			for grp := range uint32(2) {
				eBase := grp * 4
				for k := range uint32(4) {
					a.VCvtF32I32(144+k, rdna4.VReg(ci*8+eBase+k))
				}
				for k := range uint32(4) {
					a.VMulF32(mulRegs[k], rdna4.VReg(150+eBase+k), wScReg)
				}
				for k := range uint32(4) {
					a.VFmacF32(64+ci*8+eBase+k, rdna4.VReg(144+k), mulRegs[k])
				}
			}
		}
	}
	a.SCmpLtU32(gs8_sKNext, gs8_sK)
	a.SCBranchSCC0("blk_done")
	for r := range uint32(64) {
		a.VMovB32(r, rdna4.SImm(0))
	}
	a.SBranch("blk_loop")
	a.Label("blk_done")
	for r := range uint32(64) {
		a.VMulF32(r, gs8_sScale, 64+r)
	}
}

func (b *gemmS8Builder) emitEpilogueSiLUAndCoords() {
	a := b.a
	a.SAndB32(gs8_sTmp0, gs8_sFlags, rdna4.SImm(2))
	a.SCBranchSCC0("epilog_skip_silu")
	const (
		bitsQuarter  uint32 = 0x3E800000
		bitsNegLog2E uint32 = 0xBFB8AA3B
	)
	for r := range uint32(64) {
		a.VMulF32Lit(64, bitsQuarter, r)
		a.VMulF32Lit(65, bitsNegLog2E, 64)
		a.VExpF32(65, rdna4.VReg(65))
		a.VAddF32(65, rdna4.SFltPos1, 65)
		a.VRcpF32(66, rdna4.VReg(65))
		a.VFmaF32Mod(67, rdna4.VReg(65), rdna4.VReg(66), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(66, rdna4.VReg(67), rdna4.VReg(66), rdna4.VReg(66))
		a.VMulF32(r, rdna4.VReg(64), 66)
	}
	a.Label("epilog_skip_silu")

	a.SMovB32(gs8_sSaveExec, rdna4.RegExecLo)
	a.VLshrrevB32(64, rdna4.SImm(5), b.vLid)
	a.VLshrrevB32(65, rdna4.SImm(2), 64)
	a.VLshlrevB32(65, rdna4.SImm(6), 65)
	a.VAndB32(66, rdna4.SImm(3), 64)
	a.VLshlrevB32(66, rdna4.SImm(5), 66)
	a.VAndB32(67, rdna4.SImm(15), b.vLid)
	a.VLshrrevB32(68, rdna4.SImm(4), b.vLid)
	a.VAndB32(68, rdna4.SImm(1), 68)
	a.VLshlrevB32(68, rdna4.SImm(3), 68)

	a.SAndB32(gs8_sTmp0, gs8_sFlags, rdna4.SImm(4))
	a.SCBranchSCC1("epilog_fp16")
}

func (b *gemmS8Builder) emitEpilogueF32() {
	a := b.a
	a.SLshlB32(gs8_sTmp2, gs8_sN, rdna4.SImm(2))
	a.SMulI32(gs8_sTmp0, gs8_sTileM, gs8_sTmp2)
	a.SMulHiU32(gs8_sTmp1, gs8_sTileM, gs8_sTmp2)
	a.SAddCoU32(gs8_sYLo, gs8_sYLo, gs8_sTmp0)
	a.SAddCoCiU32(gs8_sYHi, gs8_sYHi, gs8_sTmp1)
	a.SMovB32Lit(gs8_sTmp0, 127)
	a.SCmpLtU32(gs8_sNMax, gs8_sTmp0)
	a.SCBranchSCC1("f32_edge_path")

	a.SBarrier()
	a.VLshrrevB32(69, rdna4.SImm(7), b.vLid)
	a.VLshlrevB32(69, rdna4.SImm(13), 69)
	a.VAddNcU32(70, rdna4.VReg(66), 67)
	a.VLshlrevB32(70, rdna4.SImm(2), 70)
	a.VLshlrevB32(71, rdna4.SImm(9), 68)
	a.VAddNcU32(71, rdna4.VReg(69), 71)
	a.VAddNcU32(71, rdna4.VReg(71), 70)

	a.VLshrrevB32(72, rdna4.SImm(5), b.vLid)
	a.VAndB32(73, rdna4.SImm(31), b.vLid)
	a.VLshlrevB32(74, rdna4.SImm(9), 72)
	a.VLshlrevB32(75, rdna4.SImm(4), 73)
	a.VAddNcU32(74, rdna4.VReg(74), 75)
	a.SLshlB32(gs8_sTmp0, gs8_sTileN, rdna4.SImm(2))
	a.VAddNcU32(76, gs8_sTmp0, 75)

	for hm := range uint32(4) {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			for e := range uint32(8) {
				a.DSStoreB32(71, ci*8+e, uint16(e*512+hn*64))
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()
		for half := range uint32(2) {
			ldsOff := uint16(half * 8192)
			for rBlk := range uint32(2) {
				rowBase := half*64 + hm*16 + rBlk*8
				a.VAddNcU32Lit(77, rowBase, 72)
				a.VAddNcU32(78, gs8_sTileM, 77)
				a.VCmpGtU32(gs8_sM, 78)
				a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))
				a.DSLoadB128(80, 74, ldsOff+uint16(rBlk*4096))
				a.VMulLoU32(79, rdna4.VReg(77), gs8_sTmp2)
				a.VAddNcU32(79, rdna4.VReg(79), 76)
				a.SAndB32(gs8_sTmp0, gs8_sFlags, rdna4.SImm(1))
				a.SCBranchSCC1(fmt.Sprintf("f32v4_acc_%d_%d_%d", hm, half, rBlk))
				a.SWaitDSCnt(0)
				a.GlobalStoreB128NT(79, 80, gs8_sYLo, 0)
				a.SBranch(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))
				a.Label(fmt.Sprintf("f32v4_acc_%d_%d_%d", hm, half, rBlk))
				a.GlobalLoadB128(84, 79, gs8_sYLo, 0)
				a.SWaitLoadCntDSCnt(0, 0)
				a.VAddF32(80, rdna4.VReg(80), 84)
				a.VAddF32(81, rdna4.VReg(81), 85)
				a.VAddF32(82, rdna4.VReg(82), 86)
				a.VAddF32(83, rdna4.VReg(83), 87)
				a.GlobalStoreB128(79, 80, gs8_sYLo, 0)
				a.Label(fmt.Sprintf("skip_f32v4_%d_%d_%d", hm, half, rBlk))
				a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)
			}
		}
		if hm < 3 {
			a.SBarrier()
		}
	}
	a.SBranch("epilog_done")
	b.emitEpilogueF32Edge()
}

func (b *gemmS8Builder) emitEpilogueF32Edge() {
	a := b.a
	a.Label("f32_edge_path")
	a.VAddNcU32(69, rdna4.VReg(66), 67)
	a.VAddNcU32(69, gs8_sTileN, 69)
	a.VAddNcU32(70, rdna4.SImm(16), 69)
	a.VLshlrevB32(71, rdna4.SImm(2), 69)
	a.VLshlrevB32(72, rdna4.SImm(2), 70)
	a.VAddNcU32(73, rdna4.VReg(65), 68)
	for hm := range uint32(4) {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			colReg, colBReg := uint32(69), uint32(71)
			if hn == 1 {
				colReg, colBReg = 70, 72
			}
			a.VCmpGtU32(gs8_sN, colReg)
			a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("edge_f32_col_%d_%d", hm, hn))
			for e := range uint32(8) {
				a.VAddNcU32(74, rdna4.SImm(hm*16+e), 73)
				a.VAddNcU32(75, gs8_sTileM, 74)
				a.VCmpGtU32(gs8_sM, 75)
				a.SAndSaveExecB32(gs8_sSaveExec3, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("edge_f32_row_%d_%d_%d", hm, hn, e))
				a.VMulLoU32(76, rdna4.VReg(74), gs8_sTmp2)
				a.VAddNcU32(76, rdna4.VReg(76), colBReg)
				a.SAndB32(gs8_sTmp0, gs8_sFlags, rdna4.SImm(1))
				a.SCBranchSCC1(fmt.Sprintf("edge_f32_acc_%d_%d_%d", hm, hn, e))
				a.GlobalStoreB32NT(76, ci*8+e, gs8_sYLo, 0)
				a.SBranch(fmt.Sprintf("edge_f32_row_%d_%d_%d", hm, hn, e))
				a.Label(fmt.Sprintf("edge_f32_acc_%d_%d_%d", hm, hn, e))
				a.GlobalLoadB32(77, 76, gs8_sYLo, 0)
				a.SWaitLoadCnt(0)
				a.VAddF32(77, rdna4.VReg(77), ci*8+e)
				a.GlobalStoreB32(76, 77, gs8_sYLo, 0)
				a.Label(fmt.Sprintf("edge_f32_row_%d_%d_%d", hm, hn, e))
				a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec3)
			}
			a.Label(fmt.Sprintf("edge_f32_col_%d_%d", hm, hn))
			a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)
		}
	}
	a.SBranch("epilog_done")
}

func (b *gemmS8Builder) emitEpilogueFP16() {
	a := b.a
	a.Label("epilog_fp16")
	a.SLshlB32(gs8_sTmp2, gs8_sN, rdna4.SImm(1))
	a.SMulI32(gs8_sTmp0, gs8_sTileM, gs8_sTmp2)
	a.SMulHiU32(gs8_sTmp1, gs8_sTileM, gs8_sTmp2)
	a.SAddCoU32(gs8_sYLo, gs8_sYLo, gs8_sTmp0)
	a.SAddCoCiU32(gs8_sYHi, gs8_sYHi, gs8_sTmp1)
	a.SMovB32Lit(gs8_sTmp0, 127)
	a.SCmpLtU32(gs8_sNMax, gs8_sTmp0)
	a.SCBranchSCC1("f16_edge_path")

	a.SBarrier()
	a.VLshrrevB32(69, rdna4.SImm(7), b.vLid)
	a.VLshlrevB32(69, rdna4.SImm(13), 69)
	a.VAddNcU32(70, rdna4.VReg(66), 67)
	a.VLshlrevB32(70, rdna4.SImm(2), 70)
	a.VLshlrevB32(71, rdna4.SImm(9), 68)
	a.VAddNcU32(71, rdna4.VReg(69), 71)
	a.VAddNcU32(71, rdna4.VReg(71), 70)

	a.VLshrrevB32(72, rdna4.SImm(4), b.vLid)
	a.VAndB32(73, rdna4.SImm(15), b.vLid)
	a.VLshlrevB32(74, rdna4.SImm(9), 72)
	a.VLshlrevB32(75, rdna4.SImm(5), 73)
	a.VAddNcU32(74, rdna4.VReg(74), 75)
	a.VLshlrevB32(75, rdna4.SImm(4), 73)
	a.SLshlB32(gs8_sTmp0, gs8_sTileN, rdna4.SImm(1))
	a.VAddNcU32(76, gs8_sTmp0, 75)

	for hm := range uint32(4) {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			for e := range uint32(8) {
				a.DSStoreB32(71, ci*8+e, uint16(e*512+hn*64))
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()
		for half := range uint32(2) {
			ldsOff := uint16(half * 8192)
			a.VAddNcU32Lit(77, half*64+hm*16, 72)
			a.VAddNcU32(78, gs8_sTileM, 77)
			a.VCmpGtU32(gs8_sM, 78)
			a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("skip_f16_%d_%d", hm, half))
			a.DSLoadB128(80, 74, ldsOff)
			a.DSLoadB128(84, 74, ldsOff+16)
			a.SWaitDSCnt(0)
			for p := range uint32(4) {
				a.VCvtF16F32E64(92, rdna4.VReg(80+p*2))
				a.VCvtF16F32E64(93, rdna4.VReg(80+p*2+1))
				a.VPackB32F16(88+p, rdna4.VReg(92), rdna4.VReg(93))
			}
			a.VMulLoU32(79, rdna4.VReg(77), gs8_sTmp2)
			a.VAddNcU32(79, rdna4.VReg(79), 76)
			a.GlobalStoreB128NT(79, 88, gs8_sYLo, 0)
			a.Label(fmt.Sprintf("skip_f16_%d_%d", hm, half))
			a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)
		}
		if hm < 3 {
			a.SBarrier()
		}
	}
	a.SBranch("epilog_done")
	b.emitEpilogueFP16Edge()
}

func (b *gemmS8Builder) emitEpilogueFP16Edge() {
	a := b.a
	a.Label("f16_edge_path")
	a.VAddNcU32(69, rdna4.VReg(66), 67)
	a.VAddNcU32(69, gs8_sTileN, 69)
	a.VAddNcU32(70, rdna4.SImm(16), 69)
	a.VLshlrevB32(71, rdna4.SImm(1), 69)
	a.VLshlrevB32(72, rdna4.SImm(1), 70)
	a.VAddNcU32(73, rdna4.VReg(65), 68)
	for hm := range uint32(4) {
		for hn := range uint32(2) {
			ci := hm*2 + hn
			colReg, colBReg := uint32(69), uint32(71)
			if hn == 1 {
				colReg, colBReg = 70, 72
			}
			a.VCmpGtU32(gs8_sN, colReg)
			a.SAndSaveExecB32(gs8_sSaveExec2, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("edge_f16_col_%d_%d", hm, hn))
			for e := range uint32(8) {
				a.VAddNcU32(74, rdna4.SImm(hm*16+e), 73)
				a.VAddNcU32(75, gs8_sTileM, 74)
				a.VCmpGtU32(gs8_sM, 75)
				a.SAndSaveExecB32(gs8_sSaveExec3, rdna4.RegVccLo)
				a.SCBranchExecZ(fmt.Sprintf("edge_f16_row_%d_%d_%d", hm, hn, e))
				a.VCvtF16F32E64(77, rdna4.VReg(ci*8+e))
				a.VMulLoU32(76, rdna4.VReg(74), gs8_sTmp2)
				a.VAddNcU32(76, rdna4.VReg(76), colBReg)
				a.GlobalStoreB16(76, 77, gs8_sYLo, 0)
				a.Label(fmt.Sprintf("edge_f16_row_%d_%d_%d", hm, hn, e))
				a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec3)
			}
			a.Label(fmt.Sprintf("edge_f16_col_%d_%d", hm, hn))
			a.SMovB32(rdna4.RegExecLo, gs8_sSaveExec)
		}
	}
}

func buildGemmS8ProdSpecTH(per256 bool, thX, thW uint32) rdna4.KernelSpec {
	name := "GemmS8_128x128_Row"
	if per256 {
		name = "GemmS8_128x128_256"
	}
	var b gemmS8Builder
	b.init(per256, thX, thW)
	b.emitSetup()
	b.emitPrologueLoads()
	b.emitProloguePer256AndCommit()
	if !per256 {
		b.emitMainLoopPerRow()
	} else {
		b.emitMainLoopPer256()
	}
	b.emitEpilogueSiLUAndCoords()
	b.emitEpilogueF32()
	b.emitEpilogueFP16()
	a := b.a
	a.Label("epilog_done")
	rdna4.EmitDeallocVGPRsEpilogue(a, true)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGemmS8ProdSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   b.vgprCount,
		SGPRCount:   48,
		LDSBytes:    21504,
		KernargSize: 64,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
			{Offset: 0x30, Size: 4, Kind: 2},
			{Offset: 0x34, Size: 4, Kind: 3},
			{Offset: 0x38, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
