package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const wrLocalX uint32 = 160

const (
	wr_sWgX          = 2
	wr_sWgY          = 3
	wr_sSrcLo        = 4
	wr_sSrcHi        = 5
	wr_sDstLo        = 6
	wr_sDstHi        = 7
	wr_sTokLo        = 8
	wr_sTokHi        = 9
	wr_sRowLo        = 10
	wr_sRowHi        = 11
	wr_sWtLo         = 12
	wr_sWtHi         = 13
	wr_sQ16Lo        = 14
	wr_sQ16Hi        = 15
	wr_sScLo         = 16
	wr_sScHi         = 17
	wr_sUCount       = 18
	wr_sCols         = 19
	wr_sFlags        = 20
	wr_sTok          = 22
	wr_sPacked       = 23
	wr_sStart        = 24
	wr_sCnt          = 25
	wr_sColsV8       = 26
	wr_sColsBytesF16 = 27
	wr_sDstRowLo     = 28
	wr_sDstRowHi     = 29
	wr_sSrcPtrLo     = 30
	wr_sSrcPtrHi     = 31
	wr_sRowPtrLo     = 32
	wr_sRowPtrHi     = 33
	wr_sWtPtrLo      = 34
	wr_sWtPtrHi      = 35
	wr_sCurRow       = 36
	wr_sCurWt        = 37
	wr_sNxtRow       = 38
	wr_sNxtWt        = 39
	wr_sRemCnt       = 40
	wr_sTmp0         = 41
	wr_sTmp1         = 42
	wr_sSaveExec     = 43
	wr_sQ16RowLo     = 44
	wr_sQ16RowHi     = 45
	wr_sScRowLo      = 46
	wr_sScRowHi      = 47
	wr_sFMax15       = 48
	wr_sFMin15       = 49
	wr_sFInv15       = 50
	wr_sFTiny        = 51
	wr_sLeaderMask   = 52
	wr_vAcc          = 0
	wr_vBuf0         = 8
	wr_vBuf1         = 12
	wr_vD8           = 16
	wr_vOff16        = 17
	wr_vOff32        = 18
	wr_vScOff        = 19
	wr_vPk           = 20
	wr_vT0           = 24
	wr_vT1           = 25
	wr_vT2           = 26
	wr_vT3           = 27
	wr_vT4           = 28
)

func emitWaveReducePrologue(a *rdna4.Asm) {
	a.VMovB32(wr_vT0, rdna4.VReg(0))
	a.SMovB32(wr_sWgX, rdna4.RegTTmp9)
	a.SMovB32(wr_sWgY, rdna4.RegTTmp7)
	a.SLoadB128(wr_sSrcLo, 0, 0x00)
	a.SLoadB128(wr_sTokLo, 0, 0x10)
	a.SLoadB128(wr_sWtLo, 0, 0x20)
	a.SLoadB64(wr_sScLo, 0, 0x30)
	a.SLoadB64(wr_sUCount, 0, 0x38)
	a.SLoadB64(wr_sFlags, 0, 0x40)
	a.SWaitKMCnt(0)
	a.SCmpGeU32(wr_sWgY, wr_sUCount)
	a.SCBranchSCC1("early_exit")
	a.SLshrB32(wr_sColsV8, wr_sCols, rdna4.SImm(3))
	a.SMulI32Lit(wr_sTmp0, wr_sWgX, wrLocalX)
	a.VAddNcU32(wr_vD8, wr_sTmp0, wr_vT0)
	a.VCmpGtU32(wr_sColsV8, wr_vD8)
	a.SAndSaveExecB32(wr_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("early_exit")
	a.SLshlB32(wr_sTmp0, wr_sWgY, rdna4.SImm(3))
	a.SLshrB32(wr_sTmp1, wr_sWgY, rdna4.SImm(29))
	a.SAddCoU32(wr_sSrcPtrLo, wr_sTokLo, wr_sTmp0)
	a.SAddCoCiU32(wr_sSrcPtrHi, wr_sTokHi, wr_sTmp1)
	a.SLoadB64(wr_sTok, wr_sSrcPtrLo, 0)
	a.VLshlrevB32(wr_vOff16, rdna4.SImm(4), wr_vD8)
	a.VLshlrevB32(wr_vOff32, rdna4.SImm(5), wr_vD8)
	a.VLshrrevB32(wr_vScOff, rdna4.SImm(2), wr_vD8)
	a.VLshlrevB32(wr_vScOff, rdna4.SImm(2), wr_vScOff)
	a.SLshlB32(wr_sColsBytesF16, wr_sCols, rdna4.SImm(1))
	a.SWaitKMCnt(0)
	a.SLshrB32(wr_sStart, wr_sPacked, rdna4.SImm(5))
	a.SAndB32(wr_sCnt, wr_sPacked, rdna4.SImm(31))
}

func emitWaveReduceDstInit(a *rdna4.Asm) {
	a.SAndB32(wr_sTmp0, wr_sFlags, rdna4.SImm(2))
	a.SCmpEqU32(wr_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("dst_init_f32")
	a.SMulI32(wr_sTmp1, wr_sTok, wr_sColsBytesF16)
	a.SMulHiU32(wr_sRemCnt, wr_sTok, wr_sColsBytesF16)
	a.SAddCoU32(wr_sDstRowLo, wr_sDstLo, wr_sTmp1)
	a.SAddCoCiU32(wr_sDstRowHi, wr_sDstHi, wr_sRemCnt)
	a.GlobalLoadB128Ex(wr_vPk, wr_vOff16, wr_sDstRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VCvtF32F16E64(wr_vAcc+wi*2+0, rdna4.VReg(wr_vPk+wi), false)
		a.VCvtF32F16E64(wr_vAcc+wi*2+1, rdna4.VReg(wr_vPk+wi), true)
	}
	a.SBranch("dst_init_done")
	a.Label("dst_init_f32")
	a.SLshlB32(wr_sTmp0, wr_sCols, rdna4.SImm(2))
	a.SMulI32(wr_sTmp1, wr_sTok, wr_sTmp0)
	a.SMulHiU32(wr_sRemCnt, wr_sTok, wr_sTmp0)
	a.SAddCoU32(wr_sDstRowLo, wr_sDstLo, wr_sTmp1)
	a.SAddCoCiU32(wr_sDstRowHi, wr_sDstHi, wr_sRemCnt)
	a.SClause(1)
	a.GlobalLoadB128Ex(wr_vAcc+0, wr_vOff32, wr_sDstRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(wr_vAcc+4, wr_vOff32, wr_sDstRowLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.Label("dst_init_done")
}

func emitWaveReduceUnpackFMA(a *rdna4.Asm, vSrc, sWt uint32) {
	for wi := range uint32(4) {
		a.VCvtF32F16E64(wr_vT0, rdna4.VReg(vSrc+wi), false)
		a.VCvtF32F16E64(wr_vT1, rdna4.VReg(vSrc+wi), true)
		a.VFmacF32(wr_vAcc+wi*2+0, sWt, wr_vT0)
		a.VFmacF32(wr_vAcc+wi*2+1, sWt, wr_vT1)
	}
}

func emitWaveReducePingPongBody(a *rdna4.Asm) {
	a.SCmpEqU32(wr_sCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_wait_dst_only")
	a.SLshlB32(wr_sTmp0, wr_sStart, rdna4.SImm(2))
	a.SLshrB32(wr_sTmp1, wr_sStart, rdna4.SImm(30))
	a.SAddCoU32(wr_sRowPtrLo, wr_sRowLo, wr_sTmp0)
	a.SAddCoCiU32(wr_sRowPtrHi, wr_sRowHi, wr_sTmp1)
	a.SAddCoU32(wr_sWtPtrLo, wr_sWtLo, wr_sTmp0)
	a.SAddCoCiU32(wr_sWtPtrHi, wr_sWtHi, wr_sTmp1)
	a.SLoadB32(wr_sCurRow, wr_sRowPtrLo, 0)
	a.SLoadB32(wr_sCurWt, wr_sWtPtrLo, 0)
	a.SWaitKMCnt(0)
	a.SMulI32(wr_sTmp0, wr_sCurRow, wr_sColsBytesF16)
	a.SMulHiU32(wr_sTmp1, wr_sCurRow, wr_sColsBytesF16)
	a.SAddCoU32(wr_sSrcPtrLo, wr_sSrcLo, wr_sTmp0)
	a.SAddCoCiU32(wr_sSrcPtrHi, wr_sSrcHi, wr_sTmp1)
	a.GlobalLoadB128Ex(wr_vBuf0, wr_vOff16, wr_sSrcPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32(wr_sRowPtrLo, wr_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sRowPtrHi, wr_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(wr_sWtPtrLo, wr_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sWtPtrHi, wr_sWtPtrHi, rdna4.SImm(0))
	a.SSubCoU32(wr_sRemCnt, wr_sCnt, rdna4.SImm(1))
	a.SCmpEqU32(wr_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_tail_buf0")
	a.SLoadB32(wr_sNxtRow, wr_sRowPtrLo, 0)
	a.SLoadB32(wr_sNxtWt, wr_sWtPtrLo, 0)
	a.SAddCoU32(wr_sRowPtrLo, wr_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sRowPtrHi, wr_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(wr_sWtPtrLo, wr_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sWtPtrHi, wr_sWtPtrHi, rdna4.SImm(0))
	a.Label("k_pingpong")
	a.SWaitKMCnt(0)
	a.SMulI32(wr_sTmp0, wr_sNxtRow, wr_sColsBytesF16)
	a.SMulHiU32(wr_sTmp1, wr_sNxtRow, wr_sColsBytesF16)
	a.SAddCoU32(wr_sSrcPtrLo, wr_sSrcLo, wr_sTmp0)
	a.SAddCoCiU32(wr_sSrcPtrHi, wr_sSrcHi, wr_sTmp1)
	a.GlobalLoadB128Ex(wr_vBuf1, wr_vOff16, wr_sSrcPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SSubCoU32(wr_sRemCnt, wr_sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(wr_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("phaseA_nopref")
	a.SLoadB32(wr_sCurRow, wr_sRowPtrLo, 0)
	a.SLoadB32(wr_sTmp0, wr_sWtPtrLo, 0)
	a.SAddCoU32(wr_sRowPtrLo, wr_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sRowPtrHi, wr_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(wr_sWtPtrLo, wr_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sWtPtrHi, wr_sWtPtrHi, rdna4.SImm(0))
	a.Label("phaseA_nopref")
	a.SWaitLoadCnt(1)
	emitWaveReduceUnpackFMA(a, wr_vBuf0, wr_sCurWt)
	a.SCmpEqU32(wr_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_tail_buf1")
	a.SWaitKMCnt(0)
	a.SMovB32(wr_sCurWt, wr_sTmp0)
	a.SMulI32(wr_sTmp0, wr_sCurRow, wr_sColsBytesF16)
	a.SMulHiU32(wr_sTmp1, wr_sCurRow, wr_sColsBytesF16)
	a.SAddCoU32(wr_sSrcPtrLo, wr_sSrcLo, wr_sTmp0)
	a.SAddCoCiU32(wr_sSrcPtrHi, wr_sSrcHi, wr_sTmp1)
	a.GlobalLoadB128Ex(wr_vBuf0, wr_vOff16, wr_sSrcPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SSubCoU32(wr_sRemCnt, wr_sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(wr_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("phaseB_nopref")
	a.SLoadB32(wr_sNxtRow, wr_sRowPtrLo, 0)
	a.SLoadB32(wr_sTmp0, wr_sWtPtrLo, 0)
	a.SAddCoU32(wr_sRowPtrLo, wr_sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sRowPtrHi, wr_sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(wr_sWtPtrLo, wr_sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(wr_sWtPtrHi, wr_sWtPtrHi, rdna4.SImm(0))
	a.Label("phaseB_nopref")
	a.SWaitLoadCnt(1)
	emitWaveReduceUnpackFMA(a, wr_vBuf1, wr_sNxtWt)
	a.SCmpEqU32(wr_sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_tail_buf0")
	a.SWaitKMCnt(0)
	a.SMovB32(wr_sNxtWt, wr_sTmp0)
	a.SBranch("k_pingpong")
	a.Label("k_tail_buf0")
	a.SWaitLoadCnt(0)
	emitWaveReduceUnpackFMA(a, wr_vBuf0, wr_sCurWt)
	a.SBranch("k_done")
	a.Label("k_tail_buf1")
	a.SWaitLoadCnt(0)
	emitWaveReduceUnpackFMA(a, wr_vBuf1, wr_sNxtWt)
	a.SBranch("k_done")
	a.Label("k_wait_dst_only")
	a.SWaitLoadCnt(0)
}

func emitWaveReduceEpilogue(a *rdna4.Asm) {
	a.Label("k_done")
	a.SAndB32(wr_sTmp0, wr_sFlags, rdna4.SImm(1))
	a.SCmpEqU32(wr_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("store_f32")
	a.SMulI32(wr_sTmp0, wr_sTok, wr_sColsBytesF16)
	a.SMulHiU32(wr_sTmp1, wr_sTok, wr_sColsBytesF16)
	a.SAddCoU32(wr_sQ16RowLo, wr_sQ16Lo, wr_sTmp0)
	a.SAddCoCiU32(wr_sQ16RowHi, wr_sQ16Hi, wr_sTmp1)
	a.SMulI32(wr_sTmp0, wr_sTok, wr_sColsV8)
	a.SMulHiU32(wr_sTmp1, wr_sTok, wr_sColsV8)
	a.SAddCoU32(wr_sScRowLo, wr_sScLo, wr_sTmp0)
	a.SAddCoCiU32(wr_sScRowHi, wr_sScHi, wr_sTmp1)
	a.SMovB32Lit(wr_sFMax15, 0x46FFFE00)
	a.SMovB32Lit(wr_sFMin15, 0xC6FFFE00)
	a.SMovB32Lit(wr_sFInv15, math.Float32bits(float32(1.0/32767.0)))
	a.SMovB32Lit(wr_sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(wr_sLeaderMask, 0x11111111)
	a.VAndB32Lit(wr_vT0, 0x7FFFFFFF, wr_vAcc+0)
	for j := uint32(1); j < 8; j++ {
		a.VAndB32Lit(wr_vT1, 0x7FFFFFFF, wr_vAcc+j)
		a.VMaxNumF32(wr_vT0, rdna4.VReg(wr_vT0), wr_vT1)
	}
	a.VMaxNumF32DPP(wr_vT0, wr_vT0, wr_vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(wr_vT0, wr_vT0, wr_vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VMulF32(wr_vT1, wr_sFInv15, wr_vT0)
	a.SAndSaveExecB32(wr_sSaveExec, wr_sLeaderMask)
	a.GlobalStoreB32Ex(wr_vScOff, wr_vT1, wr_sScRowLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SMovB32(rdna4.RegExecLo, wr_sSaveExec)
	a.VRcpF32(wr_vT2, rdna4.VReg(wr_vT0))
	a.VFmaF32Mod(wr_vT3, rdna4.VReg(wr_vT0), rdna4.VReg(wr_vT2), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(wr_vT2, rdna4.VReg(wr_vT3), rdna4.VReg(wr_vT2), rdna4.VReg(wr_vT2))
	a.VMulF32(wr_vT4, wr_sFMax15, wr_vT2)
	a.VFmaF32Mod(wr_vT3, rdna4.VReg(wr_vT0), rdna4.VReg(wr_vT4), wr_sFMax15, rdna4.NegSrc0)
	a.VFmaF32(wr_vT2, rdna4.VReg(wr_vT3), rdna4.VReg(wr_vT2), rdna4.VReg(wr_vT4))
	a.VCmpLtF32(wr_sFTiny, wr_vT0)
	a.VCndMaskB32E64(wr_vT2, rdna4.SImm(0), rdna4.VReg(wr_vT2), rdna4.RegVccLo)
	for wi := range uint32(4) {
		a.VMulF32(wr_vT3, rdna4.VReg(wr_vAcc+wi*2+0), wr_vT2)
		a.VRndneF32(wr_vT3, rdna4.VReg(wr_vT3))
		a.VMaxNumF32(wr_vT3, wr_sFMin15, wr_vT3)
		a.VMinNumF32(wr_vT3, wr_sFMax15, wr_vT3)
		a.VCvtI32F32(wr_vT3, rdna4.VReg(wr_vT3))
		a.VAndB32Lit(wr_vT3, 0xFFFF, wr_vT3)
		a.VMulF32(wr_vT4, rdna4.VReg(wr_vAcc+wi*2+1), wr_vT2)
		a.VRndneF32(wr_vT4, rdna4.VReg(wr_vT4))
		a.VMaxNumF32(wr_vT4, wr_sFMin15, wr_vT4)
		a.VMinNumF32(wr_vT4, wr_sFMax15, wr_vT4)
		a.VCvtI32F32(wr_vT4, rdna4.VReg(wr_vT4))
		a.VLshlAddU32(wr_vPk+wi, rdna4.VReg(wr_vT4), rdna4.SImm(16), rdna4.VReg(wr_vT3))
	}
	a.GlobalStoreB128Ex(wr_vOff16, wr_vPk, wr_sQ16RowLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SBranch("done_store")
	a.Label("store_f32")
	a.SLshlB32(wr_sTmp0, wr_sCols, rdna4.SImm(2))
	a.SMulI32(wr_sTmp1, wr_sTok, wr_sTmp0)
	a.SMulHiU32(wr_sRemCnt, wr_sTok, wr_sTmp0)
	a.SAddCoU32(wr_sDstRowLo, wr_sDstLo, wr_sTmp1)
	a.SAddCoCiU32(wr_sDstRowHi, wr_sDstHi, wr_sRemCnt)
	a.SClause(1)
	a.GlobalStoreB128(wr_vOff32, wr_vAcc+0, wr_sDstRowLo, 0)
	a.GlobalStoreB128(wr_vOff32, wr_vAcc+4, wr_sDstRowLo, 16)
	a.Label("done_store")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()
}

// BuildMoEWaveReduceF16Q16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing MoE weighted FP16 reduction + per-32-col signed 15-bit Q16 compression.
// Grid = (ceil(Cols/1280) = 2, UCount, 1), localX = 160 (5 Wave32s).
// Uses MoEWaveReduceQ16PushConst (72 bytes).
func BuildMoEWaveReduceF16Q16RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitWaveReducePrologue(a)
	emitWaveReduceDstInit(a)
	emitWaveReducePingPongBody(a)
	emitWaveReduceEpilogue(a)
	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEWaveReduceF16Q16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name: "MoEWaveReduceF16Q16", VGPRCount: 32, SGPRCount: 56, LDSBytes: 0,
		KernargSize: 72, MaxWGSize: wrLocalX, EnableWGIdY: true, WGPModeZero: true, Code: words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1}, {Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1}, {Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1}, {Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1}, {Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2}, {Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(MoEWaveReduceF16Q16): %v", err))
	}
	return spec
}
