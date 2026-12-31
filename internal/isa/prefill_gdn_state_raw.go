package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// gdnEmitLoadTransposedF16Issues emits 4 DSLoadB32 instructions loading a 16x16 row-major FP16 tile
// from LDS so that 2x2 DPPQuadPerm + VPermB32 produces a transposed WMMA operand (TMatB_F16 RowMajor
// or TMatA_F16 ColMajor). Caller must have vAddr = (halfK*8 + (rn&1))*strideB + (rn&14)*2.
func gdnEmitLoadTransposedF16Issues(a *rdna4.Asm, vDst, vAddr uint32, tileBase, strideB uint16) {
	a.DSLoadB32(vDst+0, vAddr, tileBase+0*strideB)
	a.DSLoadB32(vDst+1, vAddr, tileBase+2*strideB)
	a.DSLoadB32(vDst+2, vAddr, tileBase+4*strideB)
	a.DSLoadB32(vDst+3, vAddr, tileBase+6*strideB)
}

// gdnEmitTransposeF16InReg completes the 2x2 FP16 transpose in registers after SWaitDSCnt(0).
// vTmpBase must point to 4 consecutive scratch VGPRs (vTmpBase..vTmpBase+3) so all 4
// VMovB32DPP and all 4 VPermB32 issue back-to-back with zero RAW stalls.
// vPermMask must hold 0x05040100 on even lanes (rn&1==0) and 0x03020706 on odd lanes (rn&1==1).
func gdnEmitTransposeF16InReg(a *rdna4.Asm, vDst, vTmpBase, vPermMask uint32) {
	for k := range uint32(4) {
		a.VMovB32DPP(vTmpBase+k, vDst+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
	}
	for k := range uint32(4) {
		a.VPermB32(vDst+k, rdna4.VReg(vTmpBase+k), rdna4.VReg(vDst+k), rdna4.VReg(vPermMask))
	}
}

// gdnEmitClampF16 clamps vReg to [-65504.0, +65504.0] matching kb.ClampF16.
func gdnEmitClampF16(a *rdna4.Asm, vReg, sNegMaxF16, sPosMaxF16 uint32) {
	a.VMaxNumF32(vReg, sNegMaxF16, vReg)
	a.VMinNumF32(vReg, sPosMaxF16, vReg)
}

// gdnEmitExactDiv emits IEEE-754 Newton-Raphson F32 division matching ir/compile.go:emitFDiv32.
func gdnEmitExactDiv(a *rdna4.Asm, p exactFDivArgs) {
	a.VRcpF32(p.r, rdna4.VReg(p.vDen))
	a.VFmaF32Mod(p.errV, rdna4.VReg(p.vDen), rdna4.VReg(p.r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(p.r, rdna4.VReg(p.errV), rdna4.VReg(p.r), rdna4.VReg(p.r))
	a.VMulF32(p.q, p.numSrc, p.r)
	a.VFmaF32Mod(p.errV, rdna4.VReg(p.vDen), rdna4.VReg(p.q), p.numSrc, rdna4.NegSrc0)
	a.VFmaF32(p.vDst, rdna4.VReg(p.errV), rdna4.VReg(p.r), rdna4.VReg(p.q))
}

func gdnChunkKernargFields() []rdna4.KernargField {
	return []rdna4.KernargField{
		{Offset: 0x00, Size: 8, Kind: 1}, {Offset: 0x08, Size: 8, Kind: 1},
		{Offset: 0x10, Size: 8, Kind: 1}, {Offset: 0x18, Size: 8, Kind: 1},
		{Offset: 0x20, Size: 8, Kind: 1}, {Offset: 0x28, Size: 8, Kind: 1},
		{Offset: 0x30, Size: 8, Kind: 1}, {Offset: 0x38, Size: 8, Kind: 1},
		{Offset: 0x40, Size: 8, Kind: 1}, {Offset: 0x48, Size: 8, Kind: 1},
		{Offset: 0x50, Size: 8, Kind: 1}, {Offset: 0x58, Size: 4, Kind: 2},
		{Offset: 0x5C, Size: 4, Kind: 2}, {Offset: 0x60, Size: 4, Kind: 2},
		{Offset: 0x64, Size: 4, Kind: 2},
	}
}

const (
	gstLocalX   uint32 = 128
	gstStrideB  uint16 = 80
	gstLdsS     uint16 = 0
	gstLdsWK    uint16 = 128 * gstStrideB
	gstLdsU     uint16 = gstLdsWK + 64*gstStrideB
	gstLdsG     uint16 = gstLdsU + 64*gstStrideB
	gstLdsBytes uint32 = uint32(gstLdsG) + 512

	gst_sVBlk        = 2
	gst_sH           = 3
	gst_sQKVLo       = 4
	gst_sQKVHi       = 5
	gst_sGLo         = 6
	gst_sWLo         = 8
	gst_sWHi         = 9
	gst_sULo         = 10
	gst_sUHi         = 11
	gst_sStLo        = 12
	gst_sStHi        = 13
	gst_sSHLo        = 14
	gst_sSHHi        = 15
	gst_sT           = 16
	gst_sNChunks     = 17
	gst_sSubID       = 18
	gst_sSubK        = 19
	gst_sSubN        = 20
	gst_sGIdx        = 21
	gst_sChunkC      = 22
	gst_sT0          = 23
	gst_sTM1         = 24
	gst_sFLog2E      = 25
	gst_sFPosMaxF16  = 26
	gst_sFNegMaxF16  = 27
	gst_sEvenMask    = 28
	gst_sOddMask     = 29
	gst_sQKVHeadLo   = 30
	gst_sQKVHeadHi   = 31
	gst_sPtrLo       = 32
	gst_sPtrHi       = 33
	gst_sChunkUAddrL = 36
	gst_sChunkUAddrH = 37
	gst_sChunkWAddrL = 38
	gst_sChunkWAddrH = 39
	gst_sChunkSHLo   = 40
	gst_sChunkSHHi   = 41
	gst_sTmp0        = 42
	gst_sTmp1        = 43
	gst_sSaveExec    = 44
	gst_sGEnd        = 45
	gst_sDecEnd      = 46

	gst_vRegS      = 0
	gst_vWS0       = 32
	gst_vWS1       = 40
	gst_vDS        = 32
	gst_vA1p       = 40
	gst_vB1p       = 44
	gst_vA0        = 48
	gst_vB0        = 52
	gst_vB1        = 56
	gst_vPref0     = 60
	gst_vPref1     = 64
	gst_vLid       = 68
	gst_vPermMask  = 69
	gst_vSmWrRow   = 70
	gst_vSmTrans   = 71
	gst_vSmTransA  = 72
	gst_vSmTransB  = 73
	gst_vSmRdA     = 74
	gst_vSmSWrBase = 75
	gst_vSmURdBase = 76
	gst_vUOff0     = 77
	gst_vUOff1     = 78
	gst_vWOff0     = 79
	gst_vWOff1     = 80
	gst_vKOff0     = 81
	gst_vKOff1     = 82
	gst_vURow0     = 83
	gst_vStateOff  = 84
	gst_vRiBase    = 85
	gst_vKDec0     = 86
	gst_vKDec1     = 87
	gst_vT0        = 88
)

func emitGDNStatePrologue(a *rdna4.Asm) {
	a.VMovB32(gst_vLid, rdna4.VReg(0))
	a.SMovB32(gst_sVBlk, rdna4.RegTTmp9)
	a.SMovB32(gst_sH, rdna4.RegTTmp7)
	a.SLoadB128(gst_sQKVLo, 0, 0x00)
	a.SLoadB64(gst_sWLo, 0, 0x28)
	a.SLoadB64(gst_sULo, 0, 0x30)
	a.SLoadB64(gst_sStLo, 0, 0x38)
	a.SLoadB64(gst_sSHLo, 0, 0x40)
	a.SLoadB64(gst_sT, 0, 0x58)
	a.SWaitKMCnt(0)
	a.VLshrrevB32(gst_vT0, rdna4.SImm(5), gst_vLid)
	a.VReadLaneB32(gst_sSubID, gst_vT0, rdna4.SImm(0))
	a.SLshrB32(gst_sSubK, gst_sSubID, rdna4.SImm(1))
	a.SAndB32(gst_sSubN, gst_sSubID, rdna4.SImm(1))
	a.SAndB32(gst_sGIdx, gst_sH, rdna4.SImm(15))
	a.SSubCoU32(gst_sTM1, gst_sT, rdna4.SImm(1))
	a.SMovB32Lit(gst_sFLog2E, math.Float32bits(float32(math.Log2E)))
	a.SMovB32Lit(gst_sFPosMaxF16, math.Float32bits(float32(65504.0)))
	a.SMovB32Lit(gst_sFNegMaxF16, math.Float32bits(float32(-65504.0)))
	a.SMovB32Lit(gst_sEvenMask, 0x55555555)
	a.SMovB32Lit(gst_sOddMask, 0xAAAAAAAA)
	a.SLshlB32(gst_sTmp0, gst_sGIdx, rdna4.SImm(8))
	a.SAddCoU32Lit(gst_sTmp0, gst_sTmp0, 4096)
	a.SAddCoU32(gst_sQKVHeadLo, gst_sQKVLo, gst_sTmp0)
	a.SAddCoCiU32(gst_sQKVHeadHi, gst_sQKVHi, rdna4.SImm(0))
	a.SLshlB32(gst_sTmp0, gst_sH, rdna4.SImm(16))
	a.SLshlB32(gst_sTmp1, gst_sVBlk, rdna4.SImm(7))
	a.SAddCoU32(gst_sTmp0, gst_sTmp0, gst_sTmp1)
	a.SAddCoU32(gst_sStLo, gst_sStLo, gst_sTmp0)
	a.SAddCoCiU32(gst_sStHi, gst_sStHi, rdna4.SImm(0))
}

func emitGDNStateCoords(a *rdna4.Asm) {
	a.VAndB32(gst_vT0+0, rdna4.SImm(15), gst_vLid)
	a.VLshrrevB32(gst_vT0+1, rdna4.SImm(4), gst_vLid)
	a.VAndB32(gst_vT0+1, rdna4.SImm(1), gst_vT0+1)
	a.VLshlrevB32(gst_vT0+2, rdna4.SImm(3), gst_vT0+1)
	a.VMovB32Lit(gst_vT0+3, 0x05040100)
	a.VMovB32Lit(gst_vT0+4, 0x03020706)
	a.VCndMaskB32E64(gst_vPermMask, rdna4.VReg(gst_vT0+3), rdna4.VReg(gst_vT0+4), gst_sOddMask)
	a.VAndB32(gst_vT0+3, rdna4.SImm(1), gst_vT0+0)
	a.VAddNcU32(gst_vT0+3, rdna4.VReg(gst_vT0+2), gst_vT0+3)
	a.VAndB32(gst_vT0+4, rdna4.SImm(14), gst_vT0+0)
	a.VLshlrevB32(gst_vT0+4, rdna4.SImm(1), gst_vT0+4)
	a.VMadU32U24Lit(gst_vSmTrans, rdna4.VReg(gst_vT0+3), uint32(gstStrideB), rdna4.VReg(gst_vT0+4))
	a.SLshlB32(gst_sTmp0, gst_sSubK, rdna4.SImm(5))
	a.VAddNcU32(gst_vSmTransA, gst_sTmp0, gst_vSmTrans)
	a.SLshlB32(gst_sTmp0, gst_sSubN, rdna4.SImm(5))
	a.VAddNcU32(gst_vSmTransB, gst_sTmp0, gst_vSmTrans)
	a.SLshlB32(gst_sTmp0, gst_sSubID, rdna4.SImm(4))
	a.VAddNcU32(gst_vRiBase, gst_sTmp0, gst_vT0+2)
	a.VAddNcU32(gst_vT0+3, gst_sTmp0, gst_vT0+0)
	a.VLshlrevB32(gst_vT0+4, rdna4.SImm(4), gst_vT0+1)
	a.VMadU32U24Lit(gst_vSmRdA, rdna4.VReg(gst_vT0+3), uint32(gstStrideB), rdna4.VReg(gst_vT0+4))
	a.VLshrrevB32(gst_vT0+3, rdna4.SImm(1), gst_vT0+0)
	a.VLshlrevB32(gst_vT0+3, rdna4.SImm(2), gst_vT0+3)
	a.VMadU32U24Lit(gst_vSmURdBase, rdna4.VReg(gst_vRiBase), uint32(gstStrideB), rdna4.VReg(gst_vT0+3))
	a.SLshlB32(gst_sTmp0, gst_sSubN, rdna4.SImm(4))
	a.VAddNcU32(gst_vT0+3, gst_sTmp0, gst_vT0+0)
	a.VLshrrevB32(gst_vT0+4, rdna4.SImm(1), gst_vT0+3)
	a.VLshlrevB32(gst_vT0+4, rdna4.SImm(2), gst_vT0+4)
	a.SLshlB32(gst_sTmp0, gst_sSubK, rdna4.SImm(4))
	a.VAddNcU32(gst_vT0+5, gst_sTmp0, gst_vT0+2)
	a.VMadU32U24Lit(gst_vSmSWrBase, rdna4.VReg(gst_vT0+5), uint32(gstStrideB), rdna4.VReg(gst_vT0+4))
	a.VLshlrevB32(gst_vT0+3, rdna4.SImm(2), gst_vT0+3)
	a.VLshlAddU32(gst_vStateOff, rdna4.VReg(gst_vT0+5), rdna4.SImm(9), rdna4.VReg(gst_vT0+3))
	a.VLshrrevB32(gst_vURow0, rdna4.SImm(2), gst_vLid)
	a.VAndB32(gst_vT0+3, rdna4.SImm(3), gst_vLid)
	a.VLshlrevB32(gst_vT0+3, rdna4.SImm(4), gst_vT0+3)
	a.VMadU32U24Lit(gst_vSmWrRow, rdna4.VReg(gst_vURow0), uint32(gstStrideB), rdna4.VReg(gst_vT0+3))
	a.VLshlAddU32(gst_vWOff0, rdna4.VReg(gst_vURow0), rdna4.SImm(8), rdna4.VReg(gst_vT0+3))
	a.VAddNcU32Lit(gst_vWOff1, 8192, gst_vWOff0)
	a.SLshlB32(gst_sTmp0, gst_sVBlk, rdna4.SImm(6))
	a.VAddNcU32(gst_vUOff0, gst_sTmp0, gst_vWOff0)
	a.VAddNcU32Lit(gst_vUOff1, 8192, gst_vUOff0)
	a.SMovB32(gst_sPtrLo, gst_sStLo)
	a.SMovB32(gst_sPtrHi, gst_sStHi)
	for ks := range uint32(4) {
		if ks > 0 {
			a.SAddCoU32Lit(gst_sPtrLo, gst_sPtrLo, 16384)
			a.SAddCoCiU32(gst_sPtrHi, gst_sPtrHi, rdna4.SImm(0))
		}
		a.SClause(7)
		for e := range uint32(8) {
			a.GlobalLoadB32(gst_vRegS+ks*8+e, gst_vStateOff, gst_sPtrLo, int32(e*512))
		}
	}
	a.SWaitLoadCnt(0)
}

func emitGDNStateStageSAndSave(a *rdna4.Asm) {
	a.SLshlB32(gst_sT0, gst_sChunkC, rdna4.SImm(6))
	a.SMulI32Lit(gst_sTmp0, gst_sChunkC, 48)
	a.SAddCoU32(gst_sTmp0, gst_sTmp0, gst_sH)
	a.SLshlB32(gst_sTmp1, gst_sTmp0, rdna4.SImm(14))
	a.SLshrB32(gst_sSaveExec, gst_sTmp0, rdna4.SImm(18))
	a.SAddCoU32(gst_sChunkWAddrL, gst_sWLo, gst_sTmp1)
	a.SAddCoCiU32(gst_sChunkWAddrH, gst_sWHi, gst_sSaveExec)
	a.SAddCoU32(gst_sChunkUAddrL, gst_sULo, gst_sTmp1)
	a.SAddCoCiU32(gst_sChunkUAddrH, gst_sUHi, gst_sSaveExec)
	a.SLshlB32(gst_sTmp1, gst_sTmp0, rdna4.SImm(15))
	a.SLshrB32(gst_sSaveExec, gst_sTmp0, rdna4.SImm(17))
	a.SAddCoU32(gst_sChunkSHLo, gst_sSHLo, gst_sTmp1)
	a.SAddCoCiU32(gst_sChunkSHHi, gst_sSHHi, gst_sSaveExec)
	a.SClause(1)
	a.GlobalLoadB128Ex(gst_vPref0, gst_vUOff0, gst_sChunkUAddrL, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(gst_vPref1, gst_vUOff1, gst_sChunkUAddrL, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SCmpLtU32(gst_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_load_g")
	a.VAddNcU32(gst_vT0+0, gst_sT0, gst_vLid)
	a.VCmpGtU32(gst_sT, gst_vT0+0)
	a.VCndMaskB32E64(gst_vT0+0, gst_sTM1, rdna4.VReg(gst_vT0+0), rdna4.RegVccLo)
	a.VMadU32U24Lit(gst_vT0+0, rdna4.VReg(gst_vT0+0), 48, gst_sH)
	a.VLshlrevB32(gst_vT0+0, rdna4.SImm(2), gst_vT0+0)
	a.GlobalLoadB32(gst_vT0+7, gst_vT0+0, gst_sGLo, 0)
	a.Label("skip_load_g")
	for ks := range uint32(4) {
		for e := range uint32(8) {
			a.VMovB32(gst_vT0+0, rdna4.VReg(gst_vRegS+ks*8+e))
			gdnEmitClampF16(a, gst_vT0+0, gst_sFNegMaxF16, gst_sFPosMaxF16)
			a.VMovB32DPP(gst_vT0+1, gst_vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(gst_vT0+2, rdna4.VReg(gst_vT0+0))
			a.VCvtF16F32E64(gst_vT0+3, rdna4.VReg(gst_vT0+1))
			a.VPackB32F16(gst_vWS0+e, rdna4.VReg(gst_vT0+2), rdna4.VReg(gst_vT0+3))
		}
		a.SAndSaveExecB32(gst_sSaveExec, gst_sEvenMask)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSStoreB32(gst_vSmSWrBase, gst_vWS0+e, gstLdsS+uint16(ks*32+e)*gstStrideB)
		}
		a.SMovB32(rdna4.RegExecLo, gst_sSaveExec)
	}
	a.SWaitLoadCnt(0)
	a.SClause(1)
	a.DSStoreB128(gst_vSmWrRow, gst_vPref0, gstLdsU)
	a.DSStoreB128(gst_vSmWrRow, gst_vPref1, gstLdsU+32*gstStrideB)
	a.SCmpLtU32(gst_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_store_g")
	a.VLshlrevB32(gst_vT0+0, rdna4.SImm(2), gst_vLid)
	a.DSStoreB32(gst_vT0+0, gst_vT0+7, gstLdsG)
	a.Label("skip_store_g")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SClause(3)
	a.DSLoadB128(gst_vA0, gst_vSmWrRow, gstLdsS+0*gstStrideB)
	a.DSLoadB128(gst_vB0, gst_vSmWrRow, gstLdsS+32*gstStrideB)
	a.DSLoadB128(gst_vB1, gst_vSmWrRow, gstLdsS+64*gstStrideB)
	a.DSLoadB128(gst_vT0+0, gst_vSmWrRow, gstLdsS+96*gstStrideB)
	a.SClause(1)
	a.GlobalLoadB128(gst_vPref0, gst_vWOff0, gst_sChunkWAddrL, 0)
	a.GlobalLoadB128(gst_vPref1, gst_vWOff1, gst_sChunkWAddrL, 0)
	a.SWaitDSCnt(0)
	a.SClause(1)
	a.GlobalStoreB128Ex(gst_vUOff0, gst_vA0, gst_sChunkSHLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(gst_vUOff1, gst_vB0, gst_sChunkSHLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(gst_sPtrLo, gst_sChunkSHLo, 16384)
	a.SAddCoCiU32(gst_sPtrHi, gst_sChunkSHHi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalStoreB128Ex(gst_vUOff0, gst_vB1, gst_sPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(gst_vUOff1, gst_vT0+0, gst_sPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
}

func emitGDNStateWS(a *rdna4.Asm) {
	for r := range uint32(16) {
		a.VMovB32(gst_vWS0+r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	a.SClause(1)
	a.DSStoreB128(gst_vSmWrRow, gst_vPref0, gstLdsWK)
	a.DSStoreB128(gst_vSmWrRow, gst_vPref1, gstLdsWK+32*gstStrideB)
	a.SWaitDSCnt(0)
	a.SBarrier()
	for ks := range uint32(4) {
		if ks+1 < 4 {
			a.SClause(1)
			a.GlobalLoadB128(gst_vPref0, gst_vWOff0, gst_sChunkWAddrL, int32((ks+1)*64))
			a.GlobalLoadB128(gst_vPref1, gst_vWOff1, gst_sChunkWAddrL, int32((ks+1)*64))
		}
		for kk := range uint32(2) {
			sTile := gstLdsS + uint16(ks*32+kk*16)*gstStrideB
			a.SClause(8)
			a.DSLoadB128(gst_vA0, gst_vSmRdA, gstLdsWK+uint16(kk*32))
			gdnEmitLoadTransposedF16Issues(a, gst_vB0, gst_vSmTrans, sTile, gstStrideB)
			gdnEmitLoadTransposedF16Issues(a, gst_vB1, gst_vSmTrans, sTile+32, gstStrideB)
			a.SWaitDSCnt(0)
			if kk == 1 && ks+1 < 4 {
				a.SBarrierSignal()
			}
			gdnEmitTransposeF16InReg(a, gst_vB0, gst_vT0+0, gst_vPermMask)
			gdnEmitTransposeF16InReg(a, gst_vB1, gst_vT0+4, gst_vPermMask)
			a.VWmmaF16F32(gst_vWS0, gst_vA0, gst_vB0, gst_vWS0)
			a.VWmmaF16F32(gst_vWS1, gst_vA0, gst_vB1, gst_vWS1)
		}
		if ks+1 < 4 {
			a.SBarrierWait()
			a.SWaitLoadCnt(0)
			a.SClause(1)
			a.DSStoreB128(gst_vSmWrRow, gst_vPref0, gstLdsWK)
			a.DSStoreB128(gst_vSmWrRow, gst_vPref1, gstLdsWK+32*gstStrideB)
			a.SWaitDSCnt(0)
			a.SBarrier()
		}
	}
}

func emitGDNStateUpdateUAndKDec(a *rdna4.Asm) {
	a.VMovB32(gst_vT0+0, rdna4.SImm(0))
	a.DSLoadB32(gst_vT0+1, gst_vT0+0, gstLdsG+63*4)
	a.SWaitDSCnt(0)
	a.VReadLaneB32(gst_sGEnd, gst_vT0+1, rdna4.SImm(0))
	a.VMulF32(gst_vT0+1, gst_sFLog2E, gst_vT0+1)
	a.VExpF32(gst_vT0+1, rdna4.VReg(gst_vT0+1))
	a.VReadLaneB32(gst_sDecEnd, gst_vT0+1, rdna4.SImm(0))
	a.VAndB32(gst_vT0+5, rdna4.SImm(63), gst_vWOff0)
	a.VAddNcU32(gst_vT0+6, gst_sT0, gst_vURow0)
	a.VCmpGtU32(gst_sT, gst_vT0+6)
	a.VCndMaskB32E64(gst_vT0+6, rdna4.SImm(0), rdna4.VReg(gst_vT0+6), rdna4.RegVccLo)
	a.VMulLoU32Lit(gst_vKOff0, rdna4.VReg(gst_vT0+6), 20480)
	a.VAddNcU32(gst_vKOff0, rdna4.VReg(gst_vKOff0), gst_vT0+5)
	a.VAddNcU32(gst_vT0+6, rdna4.SImm(32), gst_vURow0)
	a.VAddNcU32(gst_vT0+6, gst_sT0, gst_vT0+6)
	a.VCmpGtU32(gst_sT, gst_vT0+6)
	a.VCndMaskB32E64(gst_vT0+6, rdna4.SImm(0), rdna4.VReg(gst_vT0+6), rdna4.RegVccLo)
	a.VMulLoU32Lit(gst_vKOff1, rdna4.VReg(gst_vT0+6), 20480)
	a.VAddNcU32(gst_vKOff1, rdna4.VReg(gst_vKOff1), gst_vT0+5)
	a.SClause(1)
	a.GlobalLoadB128(gst_vPref0, gst_vKOff0, gst_sQKVHeadLo, 0)
	a.GlobalLoadB128(gst_vPref1, gst_vKOff1, gst_sQKVHeadLo, 0)
	for nt := range uint32(2) {
		ntOff := gstLdsU + uint16(nt*32)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSLoadB32(gst_vT0+e, gst_vSmURdBase, ntOff+uint16(e)*gstStrideB)
		}
		a.SWaitDSCnt(0)
		for e := range uint32(8) {
			a.VLshrrevB32(gst_vA0+0, rdna4.SImm(16), gst_vT0+e)
			a.VCndMaskB32E64(gst_vA0+0, rdna4.VReg(gst_vT0+e), rdna4.VReg(gst_vA0+0), gst_sOddMask)
			a.VCvtF32F16E64(gst_vA0+0, rdna4.VReg(gst_vA0+0), false)
			a.VSubF32(gst_vA0+0, rdna4.VReg(gst_vA0+0), gst_vWS0+nt*8+e)
			gdnEmitClampF16(a, gst_vA0+0, gst_sFNegMaxF16, gst_sFPosMaxF16)
			a.VAddNcU32(gst_vA0+1, rdna4.SImm(e), gst_vRiBase)
			a.VAddNcU32(gst_vA0+1, gst_sT0, gst_vA0+1)
			a.VCmpGtU32(gst_sT, gst_vA0+1)
			a.VCndMaskB32E64(gst_vA0+0, rdna4.SImm(0), rdna4.VReg(gst_vA0+0), rdna4.RegVccLo)
			a.VMovB32DPP(gst_vA0+1, gst_vA0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(gst_vA0+2, rdna4.VReg(gst_vA0+0))
			a.VCvtF16F32E64(gst_vA0+3, rdna4.VReg(gst_vA0+1))
			a.VPackB32F16(gst_vWS0+nt*8+e, rdna4.VReg(gst_vA0+2), rdna4.VReg(gst_vA0+3))
		}
		a.SAndSaveExecB32(gst_sSaveExec, gst_sEvenMask)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSStoreB32(gst_vSmURdBase, gst_vWS0+nt*8+e, ntOff+uint16(e)*gstStrideB)
		}
		a.SMovB32(rdna4.RegExecLo, gst_sSaveExec)
	}
	a.SCmpLtU32(gst_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_kdec")
	a.VLshlrevB32(gst_vT0+0, rdna4.SImm(2), gst_vLid)
	a.DSLoadB32(gst_vT0+1, gst_vT0+0, gstLdsG)
	a.VAddNcU32(gst_vT0+2, gst_sT0, gst_vLid)
	a.SWaitDSCnt(0)
	a.VSubF32(gst_vT0+1, gst_sGEnd, gst_vT0+1)
	a.VMulF32(gst_vT0+1, gst_sFLog2E, gst_vT0+1)
	a.VExpF32(gst_vT0+1, rdna4.VReg(gst_vT0+1))
	a.VCmpGtU32(gst_sT, gst_vT0+2)
	a.VCndMaskB32E64(gst_vT0+1, rdna4.SImm(0), rdna4.VReg(gst_vT0+1), rdna4.RegVccLo)
	a.DSStoreB32(gst_vT0+0, gst_vT0+1, gstLdsG+64*4)
	a.Label("skip_kdec")
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.VLshlrevB32(gst_vT0+0, rdna4.SImm(2), gst_vURow0)
	a.SClause(3)
	a.DSLoadB128(gst_vA0, gst_vSmWrRow, gstLdsU)
	a.DSLoadB128(gst_vB0, gst_vSmWrRow, gstLdsU+32*gstStrideB)
	a.DSLoadB32(gst_vKDec0, gst_vT0+0, gstLdsG+64*4)
	a.DSLoadB32(gst_vKDec1, gst_vT0+0, gstLdsG+96*4)
	a.SWaitDSCnt(0)
	a.SClause(1)
	a.GlobalStoreB128Ex(gst_vUOff0, gst_vA0, gst_sChunkUAddrL, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(gst_vUOff1, gst_vB0, gst_sChunkUAddrL, 0, rdna4.THStoreNT, rdna4.ScopeCU)
}

func emitGDNStateCommitK(a *rdna4.Asm) {
	for _, pair := range [2]struct{ vSrc, vDec uint32 }{{gst_vPref0, gst_vKDec0}, {gst_vPref1, gst_vKDec1}} {
		for wi := range uint32(4) {
			a.VCvtF32F16E64(gst_vT0+wi*2+0, rdna4.VReg(pair.vSrc+wi), false)
			a.VCvtF32F16E64(gst_vT0+wi*2+1, rdna4.VReg(pair.vSrc+wi), true)
		}
		for wi := range uint32(4) {
			a.VMulF32(gst_vT0+wi*2+0, rdna4.VReg(gst_vT0+wi*2+0), pair.vDec)
			a.VMulF32(gst_vT0+wi*2+1, rdna4.VReg(gst_vT0+wi*2+1), pair.vDec)
		}
		for wi := range uint32(4) {
			gdnEmitClampF16(a, gst_vT0+wi*2+0, gst_sFNegMaxF16, gst_sFPosMaxF16)
			gdnEmitClampF16(a, gst_vT0+wi*2+1, gst_sFNegMaxF16, gst_sFPosMaxF16)
		}
		for wi := range uint32(4) {
			a.VCvtF16F32E64(gst_vT0+wi*2+0, rdna4.VReg(gst_vT0+wi*2+0))
			a.VCvtF16F32E64(gst_vT0+wi*2+1, rdna4.VReg(gst_vT0+wi*2+1))
		}
		for wi := range uint32(4) {
			a.VPackB32F16(pair.vSrc+wi, rdna4.VReg(gst_vT0+wi*2+0), rdna4.VReg(gst_vT0+wi*2+1))
		}
	}
	a.SClause(1)
	a.DSStoreB128(gst_vSmWrRow, gst_vPref0, gstLdsWK)
	a.DSStoreB128(gst_vSmWrRow, gst_vPref1, gstLdsWK+32*gstStrideB)
}

func emitGDNStateKSStep(a *rdna4.Asm, ks uint32) {
	if ks+1 < 4 {
		a.SClause(1)
		a.GlobalLoadB128(gst_vPref0, gst_vKOff0, gst_sQKVHeadLo, int32((ks+1)*64))
		a.GlobalLoadB128(gst_vPref1, gst_vKOff1, gst_sQKVHeadLo, int32((ks+1)*64))
	}
	for e := range uint32(8) {
		a.VMovB32(gst_vDS+e, rdna4.SImm(0))
	}
	a.SClause(7)
	gdnEmitLoadTransposedF16Issues(a, gst_vA0, gst_vSmTransA, gstLdsWK, gstStrideB)
	gdnEmitLoadTransposedF16Issues(a, gst_vB0, gst_vSmTransB, gstLdsU, gstStrideB)
	a.SWaitDSCnt(0)
	for ts := range uint32(4) {
		curA, curB := uint32(gst_vA0), uint32(gst_vB0)
		nxtA, nxtB := uint32(gst_vA1p), uint32(gst_vB1p)
		if ts&1 == 1 {
			curA, curB, nxtA, nxtB = gst_vA1p, gst_vB1p, gst_vA0, gst_vB0
		}
		if ts < 3 {
			nxtOff := uint16((ts+1)*16) * gstStrideB
			a.SClause(7)
			gdnEmitLoadTransposedF16Issues(a, nxtA, gst_vSmTransA, gstLdsWK+nxtOff, gstStrideB)
			gdnEmitLoadTransposedF16Issues(a, nxtB, gst_vSmTransB, gstLdsU+nxtOff, gstStrideB)
		} else {
			a.SBarrierSignal()
		}
		gdnEmitTransposeF16InReg(a, curA, gst_vT0+0, gst_vPermMask)
		gdnEmitTransposeF16InReg(a, curB, gst_vT0+4, gst_vPermMask)
		a.VWmmaF16F32(gst_vDS, curA, curB, gst_vDS)
		if ts < 3 {
			a.SWaitDSCnt(0)
		}
	}
	for e := range uint32(8) {
		a.VFmaF32(gst_vRegS+ks*8+e, rdna4.VReg(gst_vRegS+ks*8+e), gst_sDecEnd, rdna4.VReg(gst_vDS+e))
	}
	a.SBarrierWait()
	if ks+1 < 4 {
		a.SWaitLoadCnt(0)
		emitGDNStateCommitK(a)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}
}

func emitGDNStateAccumAndStore(a *rdna4.Asm) {
	a.SWaitLoadCnt(0)
	emitGDNStateCommitK(a)
	a.SWaitDSCnt(0)
	a.SBarrier()
	for ks := range uint32(4) {
		emitGDNStateKSStep(a, ks)
	}
	a.SAddCoU32(gst_sChunkC, gst_sChunkC, rdna4.SImm(1))
	a.SCmpLtU32(gst_sChunkC, gst_sNChunks)
	a.SCBranchSCC1("chunk_loop")
	a.Label("done_chunks")
	a.SMovB32(gst_sPtrLo, gst_sStLo)
	a.SMovB32(gst_sPtrHi, gst_sStHi)
	for ks := range uint32(4) {
		if ks > 0 {
			a.SAddCoU32Lit(gst_sPtrLo, gst_sPtrLo, 16384)
			a.SAddCoCiU32(gst_sPtrHi, gst_sPtrHi, rdna4.SImm(0))
		}
		a.SClause(7)
		for e := range uint32(8) {
			a.GlobalStoreB32(gst_vStateOff, gst_vRegS+ks*8+e, gst_sPtrLo, int32(e*512))
		}
	}
	a.SWaitStoreCnt(0)
	a.SEndPgm()
}

// BuildGDNChunkStateF16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Stage 2 of Chunkwise Parallel WY GDN (FP16 QKV).
// Grid = (4, 48, 1), localX = 128 (4 Wave32s). Uses GDNChunkPushConst (104 B).
func BuildGDNChunkStateF16RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitGDNStatePrologue(a)
	emitGDNStateCoords(a)
	a.SMovB32(gst_sChunkC, rdna4.SImm(0))
	a.SCmpLtU32(gst_sChunkC, gst_sNChunks)
	a.SCBranchSCC0("done_chunks")
	a.Label("chunk_loop")
	emitGDNStateStageSAndSave(a)
	emitGDNStateWS(a)
	emitGDNStateUpdateUAndKDec(a)
	emitGDNStateAccumAndStore(a)
	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNChunkStateF16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name: "GDNChunkStateF16", VGPRCount: 96, SGPRCount: 48, LDSBytes: gstLdsBytes,
		KernargSize: 104, MaxWGSize: gstLocalX, EnableWGIdY: true, WGPModeZero: false,
		Code: words, KernargFields: gdnChunkKernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GDNChunkStateF16): %v", err))
	}
	return spec
}
