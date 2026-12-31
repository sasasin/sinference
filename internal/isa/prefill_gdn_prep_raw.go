package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	gpLocalX   uint32 = 256
	gpStrideKV uint16 = 272
	gpStrideT  uint16 = 144
	gpLdsKV    uint16 = 0
	gpLdsT     uint16 = 64 * gpStrideKV
	gpLdsC     uint16 = gpLdsT + 64*gpStrideT
	gpLdsG     uint16 = gpLdsC + 4096
	gpLdsBet   uint16 = gpLdsG + 256
	gpLdsBytes uint32 = uint32(gpLdsBet) + 256

	gp_sH         = 2
	gp_sChunkC    = 3
	gp_sQKVLo     = 4
	gp_sQKVHi     = 5
	gp_sAlphaLo   = 6
	gp_sBetaLo    = 8
	gp_sDtLo      = 10
	gp_sDtHi      = 11
	gp_sSsmLo     = 12
	gp_sSsmHi     = 13
	gp_sWLo       = 14
	gp_sWHi       = 15
	gp_sULo       = 16
	gp_sUHi       = 17
	gp_sT         = 18
	gp_sSubID     = 19
	gp_sWaveR     = 20
	gp_sWaveC     = 21
	gp_sT0        = 22
	gp_sGIdx      = 23
	gp_sDtBias    = 24
	gp_sSsmA      = 25
	gp_sQKVHeadLo = 26
	gp_sQKVHeadHi = 27
	gp_sDstLo     = 28
	gp_sDstHi     = 29
	gp_sChunkOffL = 30
	gp_sChunkOffH = 31
	gp_sTmp0      = 32
	gp_sTmp1      = 33
	gp_sSaveExec  = 34
	gp_sSaveExec2 = 35
	gp_sLoopBc    = 36
	gp_sSubCBaseB = 39
	gp_sFLog2E    = 40
	gp_sFNegLog2E = 41
	gp_sFLn2      = 42
	gp_sF20       = 43
	gp_sFNeg1000  = 44
	gp_sFPosMax16 = 45
	gp_sFNegMax16 = 46
	gp_sEvenMask  = 47
	gp_sOddMask   = 48
	gp_sSignBit   = 49
	gp_sFusedConv = 50
	gp_sPad0      = 51
	gp_sVInLo     = 52
	gp_sVInHi     = 53

	gp_vMA        = 0
	gp_vAcc       = 16
	gp_vB0        = 24
	gp_vB1        = 28
	gp_vPref      = 32
	gp_vLid       = 48
	gp_vLane      = 49
	gp_vRnLane    = 50
	gp_vRmBase    = 51
	gp_vPermMask  = 52
	gp_vSmWrKV    = 53
	gp_vSmRdKVA   = 54
	gp_vSmRdKVB   = 55
	gp_vSmRdTW    = 56
	gp_vSmRdTBase = 57
	gp_vSmTransT  = 58
	gp_vSmTransKV = 59
	gp_vRow16     = 60
	gp_vColB16    = 61
	gp_vRiBase    = 62
	gp_vDstOff0   = 63
	gp_vTWrBase   = 64
	gp_vT0        = 72
)

func emitGDNPrepPrologue(a *rdna4.Asm) {
	a.VMovB32(gp_vLid, rdna4.VReg(0))
	a.SMovB32(gp_sH, rdna4.RegTTmp9)
	a.SMovB32(gp_sChunkC, rdna4.RegTTmp7)
	a.SLoadB128(gp_sQKVLo, 0, 0x00)
	a.SLoadB128(gp_sBetaLo, 0, 0x10)
	a.SLoadB128(gp_sSsmLo, 0, 0x20)
	a.SLoadB64(gp_sULo, 0, 0x30)
	a.SLoadB32(gp_sT, 0, 0x58)
	a.SLoadB32(gp_sPad0, 0, 0x60)
	a.SWaitKMCnt(0)
	a.SAndB32(gp_sFusedConv, gp_sPad0, rdna4.SImm(4))
	a.SLshlB32(gp_sTmp0, gp_sH, rdna4.SImm(2))
	a.SAddCoU32(gp_sDstLo, gp_sDtLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sDstHi, gp_sDtHi, rdna4.SImm(0))
	a.SLoadB32(gp_sDtBias, gp_sDstLo, 0)
	a.SAddCoU32(gp_sDstLo, gp_sSsmLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sDstHi, gp_sSsmHi, rdna4.SImm(0))
	a.SLoadB32(gp_sSsmA, gp_sDstLo, 0)
	a.VLshrrevB32(gp_vT0, rdna4.SImm(5), gp_vLid)
	a.VReadLaneB32(gp_sSubID, gp_vT0, rdna4.SImm(0))
	a.SLshrB32(gp_sWaveR, gp_sSubID, rdna4.SImm(1))
	a.SAndB32(gp_sWaveC, gp_sSubID, rdna4.SImm(1))
	a.SLshlB32(gp_sT0, gp_sChunkC, rdna4.SImm(6))
	a.SAndB32(gp_sGIdx, gp_sH, rdna4.SImm(15))
	a.SAndB32(gp_sTmp0, gp_sSubID, rdna4.SImm(3))
	a.SLshlB32(gp_sSubCBaseB, gp_sTmp0, rdna4.SImm(10))
	a.SMovB32Lit(gp_sFLog2E, math.Float32bits(float32(math.Log2E)))
	a.SMovB32Lit(gp_sFNegLog2E, math.Float32bits(float32(-math.Log2E)))
	a.SMovB32Lit(gp_sFLn2, math.Float32bits(float32(math.Ln2)))
	a.SMovB32Lit(gp_sF20, math.Float32bits(float32(20.0)))
	a.SMovB32Lit(gp_sFNeg1000, math.Float32bits(float32(-1000.0)))
	a.SMovB32Lit(gp_sFPosMax16, math.Float32bits(float32(65504.0)))
	a.SMovB32Lit(gp_sFNegMax16, math.Float32bits(float32(-65504.0)))
	a.SMovB32Lit(gp_sEvenMask, 0x55555555)
	a.SMovB32Lit(gp_sOddMask, 0xAAAAAAAA)
	a.SMovB32Lit(gp_sSignBit, 0x80000000)
	a.SMulI32Lit(gp_sTmp0, gp_sChunkC, 48)
	a.SAddCoU32(gp_sTmp0, gp_sTmp0, gp_sH)
	a.SLshlB32(gp_sChunkOffL, gp_sTmp0, rdna4.SImm(14))
	a.SLshrB32(gp_sChunkOffH, gp_sTmp0, rdna4.SImm(18))
}

func emitGDNPrepCoords(a *rdna4.Asm) {
	a.VAndB32(gp_vLane, rdna4.SImm(31), gp_vLid)
	a.VAndB32(gp_vRnLane, rdna4.SImm(15), gp_vLane)
	a.VLshrrevB32(gp_vT0+0, rdna4.SImm(4), gp_vLane)
	a.VLshlrevB32(gp_vRmBase, rdna4.SImm(3), gp_vT0+0)
	a.VLshlrevB32(gp_vT0+1, rdna4.SImm(4), gp_vT0+0)
	a.VMovB32Lit(gp_vT0+2, 0x05040100)
	a.VMovB32Lit(gp_vT0+3, 0x03020706)
	a.VCndMaskB32E64(gp_vPermMask, rdna4.VReg(gp_vT0+2), rdna4.VReg(gp_vT0+3), gp_sOddMask)
	a.VLshrrevB32(gp_vRow16, rdna4.SImm(4), gp_vLid)
	a.VAndB32(gp_vColB16, rdna4.SImm(15), gp_vLid)
	a.VLshlrevB32(gp_vColB16, rdna4.SImm(4), gp_vColB16)
	a.VMadU32U24Lit(gp_vSmWrKV, rdna4.VReg(gp_vRow16), uint32(gpStrideKV), rdna4.VReg(gp_vColB16))
	a.SLshlB32(gp_sTmp0, gp_sWaveR, rdna4.SImm(4))
	a.VAddNcU32(gp_vRiBase, gp_sTmp0, gp_vRmBase)
	a.VAddNcU32(gp_vT0+2, gp_sTmp0, gp_vRnLane)
	a.VMadU32U24Lit(gp_vSmRdKVA, rdna4.VReg(gp_vT0+2), uint32(gpStrideKV), rdna4.VReg(gp_vT0+1))
	a.VMadU32U24Lit(gp_vSmRdKVB, rdna4.VReg(gp_vRnLane), uint32(gpStrideKV), rdna4.VReg(gp_vT0+1))
	a.VMadU32U24Lit(gp_vSmRdTW, rdna4.VReg(gp_vT0+2), uint32(gpStrideT), rdna4.VReg(gp_vT0+1))
	a.VMadU32U24Lit(gp_vSmRdTBase, rdna4.VReg(gp_vRnLane), uint32(gpStrideT), rdna4.VReg(gp_vT0+1))
	a.VAndB32(gp_vT0+2, rdna4.SImm(1), gp_vRnLane)
	a.VAddNcU32(gp_vT0+2, rdna4.VReg(gp_vRmBase), gp_vT0+2)
	a.VAndB32(gp_vT0+3, rdna4.SImm(14), gp_vRnLane)
	a.VLshlrevB32(gp_vT0+3, rdna4.SImm(1), gp_vT0+3)
	a.VMadU32U24Lit(gp_vSmTransT, rdna4.VReg(gp_vT0+2), uint32(gpStrideT), rdna4.VReg(gp_vT0+3))
	a.VMadU32U24Lit(gp_vSmTransKV, rdna4.VReg(gp_vT0+2), uint32(gpStrideKV), rdna4.VReg(gp_vT0+3))
	a.SLshlB32(gp_sTmp0, gp_sWaveC, rdna4.SImm(7))
	a.VAddNcU32(gp_vSmTransKV, gp_sTmp0, gp_vSmTransKV)
	a.VLshrrevB32(gp_vT0+2, rdna4.SImm(1), gp_vRnLane)
	a.VLshlrevB32(gp_vT0+2, rdna4.SImm(2), gp_vT0+2)
	a.VMadU32U24Lit(gp_vTWrBase, rdna4.VReg(gp_vRiBase), uint32(gpStrideT), rdna4.VReg(gp_vT0+2))
	a.SLshlB32(gp_sTmp0, gp_sWaveC, rdna4.SImm(6))
	a.VAddNcU32(gp_vT0+2, gp_sTmp0, gp_vRnLane)
	a.VLshlrevB32(gp_vT0+2, rdna4.SImm(1), gp_vT0+2)
	a.VLshlAddU32(gp_vDstOff0, rdna4.VReg(gp_vRiBase), rdna4.SImm(8), rdna4.VReg(gp_vT0+2))
}

func emitGDNPrepLoadKAndGBeta(a *rdna4.Asm) {
	a.SLshlB32(gp_sTmp0, gp_sGIdx, rdna4.SImm(8))
	a.SAddCoU32Lit(gp_sTmp0, gp_sTmp0, 4096)
	a.SAddCoU32(gp_sQKVHeadLo, gp_sQKVLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sQKVHeadHi, gp_sQKVHi, rdna4.SImm(0))
	for rs := range uint32(4) {
		a.VAddNcU32(gp_vT0+0, rdna4.SImm(rs*16), gp_vRow16)
		a.VAddNcU32(gp_vT0+0, gp_sT0, gp_vT0+0)
		a.VCmpGtU32(gp_sT, gp_vT0+0)
		a.VCndMaskB32E64(gp_vT0+8+rs, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
		a.VAndB32(gp_vT0+0, rdna4.VReg(gp_vT0+8+rs), gp_vT0+0)
		a.VMulLoU32Lit(gp_vT0+0, rdna4.VReg(gp_vT0+0), 20480)
		a.VAddNcU32(gp_vT0+4+rs, rdna4.VReg(gp_vT0+0), gp_vColB16)
	}
	a.SClause(3)
	for rs := range uint32(4) {
		a.GlobalLoadB128(gp_vPref+rs*4, gp_vT0+4+rs, gp_sQKVHeadLo, 0)
	}
	a.SWaitKMCnt(0)
	a.SCmpLtU32(gp_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_gb1")
	a.VAddNcU32(gp_vT0+0, gp_sT0, gp_vLid)
	a.VCmpGtU32(gp_sT, gp_vT0+0)
	a.SMovB32(gp_sSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(gp_vT0+1, rdna4.SImm(0), rdna4.VReg(gp_vT0+0), gp_sSaveExec2)
	a.VMadU32U24Lit(gp_vT0+1, rdna4.VReg(gp_vT0+1), 48, gp_sH)
	a.VLshlrevB32(gp_vT0+1, rdna4.SImm(2), gp_vT0+1)
	a.SClause(1)
	a.GlobalLoadB32(gp_vT0+2, gp_vT0+1, gp_sAlphaLo, 0)
	a.GlobalLoadB32(gp_vT0+3, gp_vT0+1, gp_sBetaLo, 0)
	a.SWaitLoadCnt(0)
	a.VAddF32(gp_vT0+2, gp_sDtBias, gp_vT0+2)
	a.VMulF32(gp_vT0+12, gp_sFLog2E, gp_vT0+2)
	a.VExpF32(gp_vT0+12, rdna4.VReg(gp_vT0+12))
	a.VAddF32(gp_vT0+12, rdna4.SFltPos1, gp_vT0+12)
	a.VLogF32(gp_vT0+12, rdna4.VReg(gp_vT0+12))
	a.VMulF32(gp_vT0+12, gp_sFLn2, gp_vT0+12)
	a.VCmpLtF32(gp_sF20, gp_vT0+2)
	a.VCndMaskB32E64(gp_vT0+12, rdna4.VReg(gp_vT0+12), rdna4.VReg(gp_vT0+2), rdna4.RegVccLo)
	a.VMulF32(gp_vT0+12, gp_sSsmA, gp_vT0+12)
	a.VCndMaskB32E64(gp_vT0+12, rdna4.SImm(0), rdna4.VReg(gp_vT0+12), gp_sSaveExec2)
	a.VMulF32(gp_vT0+3, gp_sFNegLog2E, gp_vT0+3)
	a.VExpF32(gp_vT0+3, rdna4.VReg(gp_vT0+3))
	a.VAddF32(gp_vT0+3, rdna4.SFltPos1, gp_vT0+3)
	a.VRcpF32(gp_vT0+3, rdna4.VReg(gp_vT0+3))
	a.VCndMaskB32E64(gp_vT0+3, rdna4.SImm(0), rdna4.VReg(gp_vT0+3), gp_sSaveExec2)
	a.VLshlrevB32(gp_vT0+13, rdna4.SImm(2), gp_vLid)
	a.DSStoreB32(gp_vT0+13, gp_vT0+3, gpLdsBet)
	for _, step := range []uint32{1, 2, 4, 8, 16} {
		a.VSubRevNcU32(gp_vT0+14, rdna4.SImm(step), gp_vLane)
		a.VCmpLeU32(rdna4.SImm(step), gp_vLane)
		a.SMovB32(gp_sSaveExec, rdna4.RegVccLo)
		a.VCndMaskB32E64(gp_vT0+14, rdna4.SImm(0), rdna4.VReg(gp_vT0+14), gp_sSaveExec)
		a.VLshlrevB32(gp_vT0+14, rdna4.SImm(2), gp_vT0+14)
		a.DSBpermuteB32(gp_vT0+15, gp_vT0+14, gp_vT0+12)
		a.SWaitDSCnt(0)
		a.VAddF32(gp_vT0+15, rdna4.VReg(gp_vT0+12), gp_vT0+15)
		a.VCndMaskB32E64(gp_vT0+12, rdna4.VReg(gp_vT0+12), rdna4.VReg(gp_vT0+15), gp_sSaveExec)
	}
	a.DSStoreB32(gp_vT0+13, gp_vT0+12, gpLdsG)
	a.Label("skip_gb1")
	a.SWaitLoadCnt(0)
	for rs := range uint32(4) {
		for wi := range uint32(4) {
			a.VAndB32(gp_vPref+rs*4+wi, rdna4.VReg(gp_vT0+8+rs), gp_vPref+rs*4+wi)
		}
	}
	a.SClause(3)
	for rs := range uint32(4) {
		a.DSStoreB128(gp_vSmWrKV, gp_vPref+rs*4, gpLdsKV+uint16(rs*16)*gpStrideKV)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SCmpLtU32(gp_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_gb2")
	a.VLshlrevB32(gp_vT0+0, rdna4.SImm(2), gp_vLid)
	a.VMovB32(gp_vT0+1, rdna4.SImm(0))
	a.SClause(1)
	a.DSLoadB32(gp_vT0+2, gp_vT0+0, gpLdsG)
	a.DSLoadB32(gp_vT0+3, gp_vT0+1, gpLdsG+31*4)
	a.SWaitDSCnt(0)
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_add_w0")
	a.VAddF32(gp_vT0+2, rdna4.VReg(gp_vT0+2), gp_vT0+3)
	a.DSStoreB32(gp_vT0+0, gp_vT0+2, gpLdsG)
	a.Label("skip_add_w0")
	a.VAddNcU32(gp_vT0+4, gp_sT0, gp_vLid)
	a.VCmpGtU32(gp_sT, gp_vT0+4)
	a.SAndSaveExecB32(gp_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_st_gout")
	a.VMadU32U24Lit(gp_vT0+5, rdna4.VReg(gp_vT0+4), 48, gp_sH)
	a.VLshlrevB32(gp_vT0+5, rdna4.SImm(2), gp_vT0+5)
	a.GlobalStoreB32(gp_vT0+5, gp_vT0+2, gp_sAlphaLo, 0)
	a.Label("skip_st_gout")
	a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
	a.Label("skip_gb2")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitGDNPrepStoreAccToT(a *rdna4.Asm, dstR, dstC uint16, neg bool) {
	a.VMadU32U24Lit(gp_vT0+0, rdna4.VReg(gp_vRmBase), uint32(gpStrideT), rdna4.SImm(0))
	a.VLshrrevB32(gp_vT0+1, rdna4.SImm(1), gp_vRnLane)
	a.VLshlrevB32(gp_vT0+1, rdna4.SImm(2), gp_vT0+1)
	a.VAddNcU32(gp_vT0+0, rdna4.VReg(gp_vT0+0), gp_vT0+1)
	baseOff := gpLdsT + dstR*16*gpStrideT + dstC*32
	for e := range uint32(8) {
		a.VMovB32(gp_vT0+2, rdna4.VReg(gp_vAcc+e))
		if neg {
			a.VXorB32(gp_vT0+2, gp_sSignBit, gp_vT0+2)
		}
		gdnEmitClampF16(a, gp_vT0+2, gp_sFNegMax16, gp_sFPosMax16)
		a.VMovB32DPP(gp_vT0+3, gp_vT0+2, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VCvtF16F32E64(gp_vT0+4, rdna4.VReg(gp_vT0+2))
		a.VCvtF16F32E64(gp_vT0+5, rdna4.VReg(gp_vT0+3))
		a.VPackB32F16(gp_vT0+8+e, rdna4.VReg(gp_vT0+4), rdna4.VReg(gp_vT0+5))
	}
	a.SAndSaveExecB32(gp_sSaveExec, gp_sEvenMask)
	a.SClause(7)
	for e := range uint32(8) {
		a.DSStoreB32(gp_vT0+0, gp_vT0+8+e, baseOff+uint16(e)*gpStrideT)
	}
	a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
}

func emitGDNPrepTril(a *rdna4.Asm) {
	a.VLshlrevB32(gp_vT0+0, rdna4.SImm(2), gp_vRiBase)
	a.SClause(15)
	for e := range uint32(8) {
		a.DSLoadB32(gp_vPref+e, gp_vT0+0, gpLdsG+uint16(e*4))
		a.DSLoadB32(gp_vPref+8+e, gp_vT0+0, gpLdsBet+uint16(e*4))
	}
	a.SWaitDSCnt(0)
	a.SMovB32(gp_sLoopBc, gp_sWaveC)
	a.SCmpLeU32(gp_sLoopBc, gp_sWaveR)
	a.SCBranchSCC0("done_tril")
	a.Label("tril_loop")
	for e := range uint32(8) {
		a.VMovB32(gp_vAcc+e, rdna4.SImm(0))
	}
	a.SMulI32Lit(gp_sTmp0, gp_sLoopBc, 16*uint32(gpStrideKV))
	a.VAddNcU32(gp_vT0+0, gp_sTmp0, gp_vSmRdKVB)
	a.SClause(1)
	a.DSLoadB128(gp_vMA+0, gp_vSmRdKVA, gpLdsKV)
	a.DSLoadB128(gp_vB0, gp_vT0+0, gpLdsKV)
	a.SWaitDSCnt(0)
	for ks := range uint32(8) {
		curA, curB, nxtA, nxtB := uint32(gp_vMA+0), uint32(gp_vB0), uint32(gp_vMA+4), uint32(gp_vB1)
		if ks&1 == 1 {
			curA, curB, nxtA, nxtB = gp_vMA+4, gp_vB1, gp_vMA+0, gp_vB0
		}
		if ks < 7 {
			off := gpLdsKV + uint16((ks+1)*32)
			a.SClause(1)
			a.DSLoadB128(nxtA, gp_vSmRdKVA, off)
			a.DSLoadB128(nxtB, gp_vT0+0, off)
		}
		a.VWmmaF16F32(gp_vAcc, curA, curB, gp_vAcc)
		if ks < 7 {
			a.SWaitDSCnt(0)
		}
	}
	a.SLshlB32(gp_sTmp0, gp_sLoopBc, rdna4.SImm(4))
	a.VAddNcU32(gp_vT0+1, gp_sTmp0, gp_vRnLane)
	a.VLshlrevB32(gp_vT0+2, rdna4.SImm(2), gp_vT0+1)
	a.DSLoadB32(gp_vT0+3, gp_vT0+2, gpLdsG)
	a.SLshlB32(gp_sTmp1, gp_sLoopBc, rdna4.SImm(5))
	a.VAddNcU32(gp_vT0+4, gp_sTmp1, gp_vTWrBase)
	a.SWaitDSCnt(0)
	for e := range uint32(8) {
		a.VAddNcU32(gp_vT0+5, rdna4.SImm(e), gp_vRiBase)
		a.VCmpLtU32(rdna4.VReg(gp_vT0+1), gp_vT0+5)
		a.SMovB32(gp_sSaveExec2, rdna4.RegVccLo)
		a.VSubF32(gp_vT0+6, rdna4.VReg(gp_vPref+e), gp_vT0+3)
		a.VCndMaskB32E64(gp_vT0+6, gp_sFNeg1000, rdna4.VReg(gp_vT0+6), gp_sSaveExec2)
		a.VMulF32(gp_vT0+6, gp_sFLog2E, gp_vT0+6)
		a.VExpF32(gp_vT0+6, rdna4.VReg(gp_vT0+6))
		a.VMulF32(gp_vT0+6, rdna4.VReg(gp_vPref+8+e), gp_vT0+6)
		a.VMulF32(gp_vT0+6, rdna4.VReg(gp_vT0+6), gp_vAcc+e)
		gdnEmitClampF16(a, gp_vT0+6, gp_sFNegMax16, gp_sFPosMax16)
		a.VCndMaskB32E64(gp_vT0+6, rdna4.SImm(0), rdna4.VReg(gp_vT0+6), gp_sSaveExec2)
		a.VMovB32DPP(gp_vT0+7, gp_vT0+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VCvtF16F32E64(gp_vT0+8, rdna4.VReg(gp_vT0+6))
		a.VCvtF16F32E64(gp_vT0+9, rdna4.VReg(gp_vT0+7))
		a.VPackB32F16(gp_vAcc+e, rdna4.VReg(gp_vT0+8), rdna4.VReg(gp_vT0+9))
	}
	a.SAndSaveExecB32(gp_sSaveExec, gp_sEvenMask)
	a.SClause(7)
	for e := range uint32(8) {
		a.DSStoreB32(gp_vT0+4, gp_vAcc+e, gpLdsT+uint16(e)*gpStrideT)
	}
	a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
	a.SAddCoU32(gp_sLoopBc, gp_sLoopBc, rdna4.SImm(2))
	a.SCmpLeU32(gp_sLoopBc, gp_sWaveR)
	a.SCBranchSCC1("tril_loop")
	a.Label("done_tril")
	a.VLshrrevB32(gp_vT0+0, rdna4.SImm(3), gp_vLane)
	a.VLshlrevB32(gp_vT0+1, rdna4.SImm(2), gp_vLane)
	a.VMovB32(gp_vT0+2, rdna4.SImm(0))
	for rs := uint32(0); rs < 64; rs += 8 {
		a.SAddCoU32(gp_sTmp0, gp_sSubID, rdna4.SImm(rs))
		a.SLshrB32(gp_sTmp1, gp_sTmp0, rdna4.SImm(4))
		a.VCmpLtU32(gp_sTmp1, gp_vT0+0)
		a.SAndSaveExecB32(gp_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_zt_%d", rs))
		a.SMulI32Lit(gp_sTmp0, gp_sTmp0, uint32(gpStrideT))
		a.VAddNcU32(gp_vT0+3, gp_sTmp0, gp_vT0+1)
		a.DSStoreB32(gp_vT0+3, gp_vT0+2, gpLdsT)
		a.Label(fmt.Sprintf("skip_zt_%d", rs))
		a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitGDNPrepDiagInvAndKScale(a *rdna4.Asm) {
	a.SCmpLtU32(gp_sSubID, rdna4.SImm(4))
	a.SCBranchSCC0("do_kscale_w47")
	a.VMovB32Lit(gp_vT0+12, 0x3F800000)
	for m := range uint32(16) {
		a.VCmpEqU32(rdna4.SImm(m), gp_vLane)
		a.VCndMaskB32E64(gp_vMA+m, rdna4.SImm(0), rdna4.VReg(gp_vT0+12), rdna4.RegVccLo)
	}
	a.SLshlB32(gp_sTmp0, gp_sSubID, rdna4.SImm(4))
	a.SMulI32Lit(gp_sTmp1, gp_sTmp0, uint32(gpStrideT))
	a.SLshlB32(gp_sTmp0, gp_sTmp0, rdna4.SImm(1))
	a.SAddCoU32(gp_sTmp1, gp_sTmp1, gp_sTmp0)
	a.VCmpGtU32(rdna4.SImm(16), gp_vLane)
	a.SAndSaveExecB32(gp_sSaveExec2, rdna4.RegVccLo)
	for ci := uint32(1); ci < 16; ci++ {
		a.VMovB32(gp_vT0+15, gp_sTmp1)
		if ci <= 8 {
			a.DSLoadB128(gp_vT0+0, gp_vT0+15, gpLdsT+uint16(ci)*gpStrideT)
		} else {
			a.SClause(1)
			a.DSLoadB128(gp_vT0+0, gp_vT0+15, gpLdsT+uint16(ci)*gpStrideT)
			a.DSLoadB128(gp_vT0+4, gp_vT0+15, gpLdsT+uint16(ci)*gpStrideT+16)
		}
		a.SWaitDSCnt(0)
		a.VMovB32(gp_vT0+14, rdna4.SImm(0))
		for m := uint32(0); m < ci; m++ {
			a.VCvtF32F16E64(gp_vT0+13, rdna4.VReg(gp_vT0+(m>>1)), (m&1) == 1)
			a.VFmacF32(gp_vT0+14, rdna4.VReg(gp_vT0+13), gp_vMA+m)
		}
		a.VXorB32(gp_vT0+14, gp_sSignBit, gp_vT0+14)
		a.VCmpGtU32(rdna4.SImm(ci), gp_vLane)
		a.VCndMaskB32E64(gp_vMA+ci, rdna4.VReg(gp_vMA+ci), rdna4.VReg(gp_vT0+14), rdna4.RegVccLo)
	}
	a.SMovB32(rdna4.RegExecLo, gp_sSaveExec2)
	for m := range uint32(16) {
		gdnEmitClampF16(a, gp_vMA+m, gp_sFNegMax16, gp_sFPosMax16)
		a.VMovB32DPP(gp_vT0+1, gp_vMA+m, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VCvtF16F32E64(gp_vT0+2, rdna4.VReg(gp_vMA+m))
		a.VCvtF16F32E64(gp_vT0+3, rdna4.VReg(gp_vT0+1))
		a.VPackB32F16(gp_vMA+m, rdna4.VReg(gp_vT0+2), rdna4.VReg(gp_vT0+3))
	}
	a.VLshrrevB32(gp_vT0+0, rdna4.SImm(1), gp_vLane)
	a.VLshlrevB32(gp_vT0+0, rdna4.SImm(2), gp_vT0+0)
	a.VAddNcU32(gp_vT0+0, gp_sTmp1, gp_vT0+0)
	a.SMovB32Lit(gp_sTmp0, 0x00005555)
	a.SAndSaveExecB32(gp_sSaveExec, gp_sTmp0)
	a.SClause(15)
	for m := range uint32(16) {
		a.DSStoreB32(gp_vT0+0, gp_vMA+m, gpLdsT+uint16(m)*gpStrideT)
	}
	a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
	a.SBranch("skip_diag_inv")
	emitGDNPrepKScaleW47(a)
	a.Label("skip_diag_inv")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func emitGDNPrepKScaleW47(a *rdna4.Asm) {
	a.Label("do_kscale_w47")
	a.VAndB32Lit(gp_vT0+14, 127, gp_vLid)
	a.VLshrrevB32(gp_vT0+15, rdna4.SImm(4), gp_vT0+14)
	a.VAndB32(gp_vT0+14, rdna4.SImm(15), gp_vT0+14)
	a.VLshlrevB32(gp_vT0+14, rdna4.SImm(4), gp_vT0+14)
	a.VMadU32U24Lit(gp_vT0+14, rdna4.VReg(gp_vT0+15), uint32(gpStrideKV), rdna4.VReg(gp_vT0+14))
	a.VLshlrevB32(gp_vT0+0, rdna4.SImm(2), gp_vT0+15)
	for pass := range uint32(2) {
		pRow := uint16(pass * 8)
		a.SClause(11)
		for rs := range uint32(4) {
			a.DSLoadB128(gp_vPref+rs*4, gp_vT0+14, gpLdsKV+(pRow+uint16(rs*16))*gpStrideKV)
			a.DSLoadB32(gp_vT0+4+rs, gp_vT0+0, gpLdsG+(pRow+uint16(rs*16))*4)
			a.DSLoadB32(gp_vT0+8+rs, gp_vT0+0, gpLdsBet+(pRow+uint16(rs*16))*4)
		}
		a.SWaitDSCnt(0)
		for rs := range uint32(4) {
			a.VMulF32(gp_vT0+4+rs, gp_sFLog2E, gp_vT0+4+rs)
			a.VExpF32(gp_vT0+4+rs, rdna4.VReg(gp_vT0+4+rs))
			a.VMulF32(gp_vT0+4+rs, rdna4.VReg(gp_vT0+8+rs), gp_vT0+4+rs)
			for wi := range uint32(4) {
				r := gp_vPref + rs*4 + wi
				a.VCvtF32F16E64(gp_vT0+12, rdna4.VReg(r), false)
				a.VCvtF32F16E64(gp_vT0+13, rdna4.VReg(r), true)
				a.VMulF32(gp_vT0+12, rdna4.VReg(gp_vT0+12), gp_vT0+4+rs)
				a.VMulF32(gp_vT0+13, rdna4.VReg(gp_vT0+13), gp_vT0+4+rs)
				gdnEmitClampF16(a, gp_vT0+12, gp_sFNegMax16, gp_sFPosMax16)
				gdnEmitClampF16(a, gp_vT0+13, gp_sFNegMax16, gp_sFPosMax16)
				a.VCvtF16F32E64(gp_vT0+12, rdna4.VReg(gp_vT0+12))
				a.VCvtF16F32E64(gp_vT0+13, rdna4.VReg(gp_vT0+13))
				a.VPackB32F16(r, rdna4.VReg(gp_vT0+12), rdna4.VReg(gp_vT0+13))
			}
		}
		a.SClause(3)
		for rs := range uint32(4) {
			a.DSStoreB128(gp_vT0+14, gp_vPref+rs*4, gpLdsKV+(pRow+uint16(rs*16))*gpStrideKV)
		}
		a.SWaitDSCnt(0)
	}
}

func emitGDNPrepTWmma(a *rdna4.Asm, rA, cA, rB, cB uint16, zeroAcc bool) {
	if zeroAcc {
		for e := range uint32(8) {
			a.VMovB32(gp_vAcc+e, rdna4.SImm(0))
		}
	}
	a.SClause(4)
	a.DSLoadB128(gp_vMA+0, gp_vSmRdTBase, gpLdsT+rA*16*gpStrideT+cA*32)
	gdnEmitLoadTransposedF16Issues(a, gp_vB0, gp_vSmTransT, gpLdsT+rB*16*gpStrideT+cB*32, gpStrideT)
	a.SWaitDSCnt(0)
	gdnEmitTransposeF16InReg(a, gp_vB0, gp_vT0+0, gp_vPermMask)
	a.VWmmaF16F32(gp_vAcc, gp_vMA+0, gp_vB0, gp_vAcc)
}

func emitGDNPrepStoreAccToC(a *rdna4.Asm) {
	a.VLshlAddU32(gp_vT0+0, rdna4.VReg(gp_vRmBase), rdna4.SImm(4), rdna4.VReg(gp_vRnLane))
	a.VLshlAddU32(gp_vT0+0, rdna4.VReg(gp_vT0+0), rdna4.SImm(2), gp_sSubCBaseB)
	a.SClause(7)
	for e := range uint32(8) {
		a.DSStoreB32(gp_vT0+0, gp_vAcc+e, gpLdsC+uint16(e*64))
	}
}

func emitGDNPrepCopyCToBL(a *rdna4.Asm, neg bool, tag string) {
	a.SCmpLtU32(gp_sSubID, rdna4.SImm(4))
	a.SCBranchSCC0(tag + "_skip")
	a.SLshrB32(gp_sTmp0, gp_sSubID, rdna4.SImm(1))
	a.SAddCoU32(gp_sTmp0, gp_sTmp0, rdna4.SImm(2))
	a.SLshlB32(gp_sTmp0, gp_sTmp0, rdna4.SImm(4))
	a.SMulI32Lit(gp_sTmp1, gp_sTmp0, uint32(gpStrideT))
	a.SAndB32(gp_sTmp0, gp_sSubID, rdna4.SImm(1))
	a.SLshlB32(gp_sTmp0, gp_sTmp0, rdna4.SImm(5))
	a.SAddCoU32(gp_sTmp1, gp_sTmp1, gp_sTmp0)
	for e := range uint32(4) {
		a.VAddNcU32Lit(gp_vT0+0, e*32, gp_vLane)
		a.VLshlAddU32(gp_vT0+1, rdna4.VReg(gp_vT0+0), rdna4.SImm(3), gp_sSubCBaseB)
		a.DSLoadB64(gp_vT0+2, gp_vT0+1, gpLdsC)
		a.VLshrrevB32(gp_vT0+4, rdna4.SImm(3), gp_vT0+0)
		a.VAndB32(gp_vT0+5, rdna4.SImm(7), gp_vT0+0)
		a.VLshlrevB32(gp_vT0+5, rdna4.SImm(2), gp_vT0+5)
		a.VMadU32U24Lit(gp_vT0+4, rdna4.VReg(gp_vT0+4), uint32(gpStrideT), rdna4.VReg(gp_vT0+5))
		a.VAddNcU32(gp_vT0+4, gp_sTmp1, gp_vT0+4)
		a.SWaitDSCnt(0)
		if neg {
			a.VXorB32(gp_vT0+2, gp_sSignBit, gp_vT0+2)
			a.VXorB32(gp_vT0+3, gp_sSignBit, gp_vT0+3)
		}
		gdnEmitClampF16(a, gp_vT0+2, gp_sFNegMax16, gp_sFPosMax16)
		gdnEmitClampF16(a, gp_vT0+3, gp_sFNegMax16, gp_sFPosMax16)
		a.VCvtF16F32E64(gp_vT0+2, rdna4.VReg(gp_vT0+2))
		a.VCvtF16F32E64(gp_vT0+3, rdna4.VReg(gp_vT0+3))
		a.VPackB32F16(gp_vT0+2, rdna4.VReg(gp_vT0+2), rdna4.VReg(gp_vT0+3))
		a.DSStoreB32(gp_vT0+4, gp_vT0+2, gpLdsT)
	}
	a.Label(tag + "_skip")
	a.SWaitDSCnt(0)
}

func emitGDNPrepBlockInvert(a *rdna4.Asm) {
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_5a_0")
	emitGDNPrepTWmma(a, 1, 0, 0, 0, true)
	emitGDNPrepStoreAccToT(a, 1, 0, false)
	a.SWaitDSCnt(0)
	emitGDNPrepTWmma(a, 1, 1, 1, 0, true)
	emitGDNPrepStoreAccToT(a, 1, 0, true)
	a.SWaitDSCnt(0)
	a.Label("skip_5a_0")
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_5a_1")
	emitGDNPrepTWmma(a, 3, 2, 2, 2, true)
	emitGDNPrepStoreAccToT(a, 3, 2, false)
	a.SWaitDSCnt(0)
	emitGDNPrepTWmma(a, 3, 3, 3, 2, true)
	emitGDNPrepStoreAccToT(a, 3, 2, true)
	a.SWaitDSCnt(0)
	a.Label("skip_5a_1")
	a.SBarrier()
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_5b1_0")
	emitGDNPrepTWmma(a, 2, 0, 0, 0, true)
	emitGDNPrepTWmma(a, 2, 1, 1, 0, false)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b1_0")
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_5b1_1")
	emitGDNPrepTWmma(a, 2, 1, 1, 1, true)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b1_1")
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_5b1_2")
	emitGDNPrepTWmma(a, 3, 0, 0, 0, true)
	emitGDNPrepTWmma(a, 3, 1, 1, 0, false)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b1_2")
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(3))
	a.SCBranchSCC0("skip_5b1_3")
	emitGDNPrepTWmma(a, 3, 1, 1, 1, true)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b1_3")
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitGDNPrepCopyCToBL(a, false, "c5b1")
	a.SBarrier()
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_5b2_0")
	emitGDNPrepTWmma(a, 2, 2, 2, 0, true)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b2_0")
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_5b2_1")
	emitGDNPrepTWmma(a, 2, 2, 2, 1, true)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b2_1")
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_5b2_2")
	emitGDNPrepTWmma(a, 3, 2, 2, 0, true)
	emitGDNPrepTWmma(a, 3, 3, 3, 0, false)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b2_2")
	a.SCmpEqU32(gp_sSubID, rdna4.SImm(3))
	a.SCBranchSCC0("skip_5b2_3")
	emitGDNPrepTWmma(a, 3, 2, 2, 1, true)
	emitGDNPrepTWmma(a, 3, 3, 3, 1, false)
	emitGDNPrepStoreAccToC(a)
	a.Label("skip_5b2_3")
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitGDNPrepCopyCToBL(a, true, "c5b2")
	a.SBarrier()
}

func emitGDNPrepTMatMulStore(a *rdna4.Asm, sBaseLo, sBaseHi uint32, doSplitBar bool) {
	a.SAddCoU32(gp_sDstLo, sBaseLo, gp_sChunkOffL)
	a.SAddCoCiU32(gp_sDstHi, sBaseHi, gp_sChunkOffH)
	for nLoc := range uint32(4) {
		for e := range uint32(8) {
			a.VMovB32(gp_vAcc+e, rdna4.SImm(0))
		}
		nOff := uint16(nLoc * 32)
		a.SClause(3)
		gdnEmitLoadTransposedF16Issues(a, gp_vB0, gp_vSmTransKV, gpLdsKV+nOff, gpStrideKV)
		a.SWaitDSCnt(0)
		for kb := range uint32(4) {
			curB, nxtB := uint32(gp_vB0), uint32(gp_vB1)
			if kb&1 == 1 {
				curB, nxtB = gp_vB1, gp_vB0
			}
			if kb < 3 {
				a.SClause(3)
				gdnEmitLoadTransposedF16Issues(a, nxtB, gp_vSmTransKV, gpLdsKV+uint16((kb+1)*16)*gpStrideKV+nOff, gpStrideKV)
			} else if nLoc == 3 && doSplitBar {
				a.SBarrierSignal()
			}
			gdnEmitTransposeF16InReg(a, curB, gp_vT0+0, gp_vPermMask)
			a.VWmmaF16F32(gp_vAcc, gp_vMA+kb*4, curB, gp_vAcc)
			if kb < 3 {
				a.SWaitDSCnt(0)
			}
		}
		for e := range uint32(8) {
			a.VMovB32(gp_vT0+0, rdna4.VReg(gp_vAcc+e))
			gdnEmitClampF16(a, gp_vT0+0, gp_sFNegMax16, gp_sFPosMax16)
			a.VMovB32DPP(gp_vT0+1, gp_vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(gp_vT0+2, rdna4.VReg(gp_vT0+0))
			a.VCvtF16F32E64(gp_vT0+3, rdna4.VReg(gp_vT0+1))
			a.VPackB32F16(gp_vT0+8+e, rdna4.VReg(gp_vT0+2), rdna4.VReg(gp_vT0+3))
		}
		a.SAndSaveExecB32(gp_sSaveExec, gp_sEvenMask)
		a.SClause(7)
		for e := range uint32(8) {
			a.GlobalStoreB32Ex(gp_vDstOff0, gp_vT0+8+e, gp_sDstLo, int32(e*256+nLoc*32), rdna4.THStoreNT, rdna4.ScopeCU)
		}
		a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
	}
	if doSplitBar {
		a.SBarrierWait()
	}
}

func emitGDNPrepPrefetchVAndW(a *rdna4.Asm) {
	a.SClause(3)
	for kb := range uint32(4) {
		a.DSLoadB128(gp_vMA+kb*4, gp_vSmRdTW, gpLdsT+uint16(kb*32))
	}
	a.SWaitDSCnt(0)
	a.SCmpEqU32(gp_sFusedConv, rdna4.SImm(0))
	a.SCBranchSCC1("v_src_conv")
	a.SLoadB64(gp_sVInLo, 0, 0x38)
	a.SWaitKMCnt(0)
	a.SLshlB32(gp_sTmp0, gp_sH, rdna4.SImm(8))
	a.SAddCoU32Lit(gp_sTmp0, gp_sTmp0, 8192)
	a.SAddCoU32(gp_sQKVHeadLo, gp_sVInLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sQKVHeadHi, gp_sVInHi, rdna4.SImm(0))
	a.SBranch("v_src_done")
	a.Label("v_src_conv")
	a.SLshlB32(gp_sTmp0, gp_sH, rdna4.SImm(8))
	a.SAddCoU32Lit(gp_sTmp0, gp_sTmp0, 8192)
	a.SAddCoU32(gp_sQKVHeadLo, gp_sQKVLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sQKVHeadHi, gp_sQKVHi, rdna4.SImm(0))
	a.Label("v_src_done")
	for rs := range uint32(4) {
		a.VAddNcU32(gp_vT0+0, rdna4.SImm(rs*16), gp_vRow16)
		a.VAddNcU32(gp_vT0+0, gp_sT0, gp_vT0+0)
		a.VCmpGtU32(gp_sT, gp_vT0+0)
		a.VCndMaskB32E64(gp_vT0+8+rs, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
		a.VAndB32(gp_vT0+0, rdna4.VReg(gp_vT0+8+rs), gp_vT0+0)
		a.VMulLoU32Lit(gp_vT0+0, rdna4.VReg(gp_vT0+0), 20480)
		a.VAddNcU32(gp_vT0+4+rs, rdna4.VReg(gp_vT0+0), gp_vColB16)
	}
	a.SClause(3)
	for rs := range uint32(4) {
		a.GlobalLoadB128Ex(gp_vPref+rs*4, gp_vT0+4+rs, gp_sQKVHeadLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	}
	emitGDNPrepTMatMulStore(a, gp_sWLo, gp_sWHi, true)
}

func emitGDNPrepFusedConvVHalo(a *rdna4.Asm) {
	a.SWaitLoadCnt(0)
	a.SClause(3)
	for rs := range uint32(4) {
		a.DSStoreB128(gp_vSmWrKV, gp_vPref+rs*4, gpLdsKV+uint16(rs*16)*gpStrideKV)
	}
	a.SLoadB64(gp_sQKVHeadLo, 0, 0x40)
	a.SLoadB64(gp_sDstLo, 0, 0x48)
	a.SWaitKMCnt(0)
	a.VCmpGtU32(rdna4.SImm(3), gp_vRow16)
	a.SAndSaveExecB32(gp_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("v_halo_done")
	a.VLshlrevB32(gp_vT0+0, rdna4.SImm(1), gp_vColB16)
	a.VMadU32U24Lit(gp_vT0+1, rdna4.VReg(gp_vRow16), 512, rdna4.VReg(gp_vT0+0))
	a.SCmpEqU32(gp_sChunkC, rdna4.SImm(0))
	a.SCBranchSCC0("v_halo_from_in")
	a.SLshlB32(gp_sTmp0, gp_sH, rdna4.SImm(9))
	a.SAddCoU32Lit(gp_sTmp0, gp_sTmp0, 4096*4)
	a.SAddCoU32(gp_sTmp0, gp_sQKVHeadLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sTmp1, gp_sQKVHeadHi, rdna4.SImm(0))
	a.VMadU32U24Lit(gp_vT0+2, rdna4.VReg(gp_vRow16), 40960, rdna4.VReg(gp_vT0+0))
	a.SClause(1)
	a.GlobalLoadB128(gp_vAcc+0, gp_vT0+2, gp_sTmp0, 0)
	a.GlobalLoadB128(gp_vAcc+4, gp_vT0+2, gp_sTmp0, 16)
	a.SWaitLoadCnt(0)
	a.SBranch("v_halo_store")
	a.Label("v_halo_from_in")
	a.SSubCoU32(gp_sTmp0, gp_sT0, rdna4.SImm(3))
	a.SMovB32Lit(gp_sTmp1, 20480)
	a.SMulI32(gp_sTmp0, gp_sTmp0, gp_sTmp1)
	a.SLshlB32(gp_sTmp1, gp_sH, rdna4.SImm(8))
	a.SAddCoU32Lit(gp_sTmp1, gp_sTmp1, 8192)
	a.SAddCoU32(gp_sTmp0, gp_sTmp0, gp_sTmp1)
	a.SAddCoU32(gp_sTmp0, gp_sVInLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sTmp1, gp_sVInHi, rdna4.SImm(0))
	a.VMadU32U24Lit(gp_vT0+2, rdna4.VReg(gp_vRow16), 20480, rdna4.VReg(gp_vColB16))
	a.GlobalLoadB128(gp_vB0+0, gp_vT0+2, gp_sTmp0, 0)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VCvtF32F16E64(gp_vAcc+wi*2+0, rdna4.VReg(gp_vB0+wi), false)
		a.VCvtF32F16E64(gp_vAcc+wi*2+1, rdna4.VReg(gp_vB0+wi), true)
	}
	a.Label("v_halo_store")
	a.SClause(1)
	a.DSStoreB128(gp_vT0+1, gp_vAcc+0, gpLdsC)
	a.DSStoreB128(gp_vT0+1, gp_vAcc+4, gpLdsC+16)
	a.Label("v_halo_done")
	a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
}

func emitGDNPrepFusedConvVRow(a *rdna4.Asm, cg, rs uint32, hRegs [6]uint32) {
	for tap := range uint32(4) {
		if rs == 0 && tap < 3 {
			dly := 3 - tap
			a.VCmpLeU32(rdna4.SImm(dly), gp_vRow16)
			a.VSubRevNcU32(gp_vT0+15, rdna4.SImm(dly), gp_vRow16)
			a.VCndMaskB32E64(gp_vT0+15, rdna4.SImm(0), rdna4.VReg(gp_vT0+15), rdna4.RegVccLo)
			a.VMadU32U24Lit(gp_vT0+15, rdna4.VReg(gp_vT0+15), uint32(gpStrideKV), rdna4.VReg(gp_vColB16))
			a.DSLoadB64(gp_vT0+tap*2, gp_vT0+15, gpLdsKV+uint16(cg*8))
		} else {
			a.DSLoadB64(gp_vT0+tap*2, gp_vSmWrKV, gpLdsKV+uint16(rs*16-(3-tap))*gpStrideKV+uint16(cg*8))
		}
	}
	if rs == 0 {
		a.SWaitLoadCnt(0)
	}
	a.SWaitDSCnt(0)
	yRegs := [4]uint32{gp_vT0 + 14, gp_vT0 + 0, gp_vT0 + 2, gp_vT0 + 4}
	tmpRegs := [4]uint32{gp_vT0 + 1, gp_vT0 + 3, gp_vT0 + 5, gp_vT0 + 7}
	for pair := range uint32(2) {
		emitGDNPrepFusedConvVPair(a, gdnConvPairArgs{cg, rs, pair, hRegs, yRegs})
	}
	for ch := range uint32(4) {
		a.VMulF32(tmpRegs[ch], gp_sFNegLog2E, yRegs[ch])
	}
	for ch := range uint32(4) {
		a.VExpF32(tmpRegs[ch], rdna4.VReg(tmpRegs[ch]))
	}
	for ch := range uint32(4) {
		a.VAddF32(tmpRegs[ch], rdna4.SFltPos1, tmpRegs[ch])
	}
	for ch := range uint32(4) {
		a.VRcpF32(tmpRegs[ch], rdna4.VReg(tmpRegs[ch]))
	}
	for ch := range uint32(4) {
		a.VMulF32(yRegs[ch], rdna4.VReg(yRegs[ch]), tmpRegs[ch])
	}
	for ch := range uint32(4) {
		a.VMulF32(yRegs[ch], rdna4.VReg(yRegs[ch]), gp_vT0+8+rs)
		gdnEmitClampF16(a, yRegs[ch], gp_sFNegMax16, gp_sFPosMax16)
		a.VCvtF16F32E64(yRegs[ch], rdna4.VReg(yRegs[ch]))
	}
	for pair := range uint32(2) {
		a.VPackB32F16(gp_vPref+rs*4+cg*2+pair, rdna4.VReg(yRegs[pair*2+0]), rdna4.VReg(yRegs[pair*2+1]))
	}
}

type gdnConvPairArgs struct {
	cg, rs, pair uint32
	hRegs        [6]uint32
	yRegs        [4]uint32
}

func emitGDNPrepFusedConvVPair(a *rdna4.Asm, p gdnConvPairArgs) {
	if p.rs == 0 {
		a.VMadU32U24Lit(gp_vT0+15, rdna4.VReg(gp_vRow16), 512, rdna4.VReg(gp_vT0+13))
		for tap := range uint32(3) {
			a.VCmpGtU32(rdna4.SImm(3-tap), gp_vRow16)
			a.SAndSaveExecB32(gp_sSaveExec, rdna4.RegVccLo)
			a.SCBranchExecZ(fmt.Sprintf("vh_p_%d_%d_%d", p.cg, p.pair, tap))
			for subC := range uint32(2) {
				ch := p.pair*2 + subC
				a.DSLoadB32(p.hRegs[tap*2+subC], gp_vT0+15, gpLdsC+uint16(tap*512+(p.cg*4+ch)*4))
			}
			a.Label(fmt.Sprintf("vh_p_%d_%d_%d", p.cg, p.pair, tap))
			a.SMovB32(rdna4.RegExecLo, gp_sSaveExec)
		}
		a.SWaitDSCnt(0)
	}
	for subC := range uint32(2) {
		ch := p.pair*2 + subC
		yR := p.yRegs[ch]
		for tap := range uint32(4) {
			a.VCvtF32F16E64(gp_vT0+15, rdna4.VReg(gp_vT0+tap*2+p.pair), subC == 1)
			if p.rs == 0 && tap < 3 {
				a.VCmpGtU32(rdna4.SImm(3-tap), gp_vRow16)
				a.VCndMaskB32E64(gp_vT0+15, rdna4.VReg(gp_vT0+15), rdna4.VReg(p.hRegs[tap*2+subC]), rdna4.RegVccLo)
			}
			if tap == 0 {
				a.VMulF32(yR, rdna4.VReg(gp_vAcc+ch*4+0), gp_vT0+15)
			} else {
				a.VFmacF32(yR, rdna4.VReg(gp_vAcc+ch*4+tap), gp_vT0+15)
			}
		}
	}
}

func emitGDNPrepVAndU(a *rdna4.Asm) {
	a.SCmpEqU32(gp_sFusedConv, rdna4.SImm(0))
	a.SCBranchSCC1("v_beta_only")
	emitGDNPrepFusedConvVHalo(a)
	a.VLshlrevB32(gp_vT0+0, rdna4.SImm(2), gp_vRow16)
	a.SClause(3)
	for rs := range uint32(4) {
		a.DSLoadB32(gp_vT0+8+rs, gp_vT0+0, gpLdsBet+uint16(rs*64))
	}
	a.SWaitDSCnt(0)
	a.SLshlB32(gp_sTmp0, gp_sH, rdna4.SImm(11))
	a.SAddCoU32Lit(gp_sTmp0, gp_sTmp0, 4096*16)
	a.SAddCoU32(gp_sDstLo, gp_sDstLo, gp_sTmp0)
	a.SAddCoCiU32(gp_sDstHi, gp_sDstHi, rdna4.SImm(0))
	a.VLshlrevB32(gp_vT0+12, rdna4.SImm(3), gp_vColB16)
	a.VLshlrevB32(gp_vT0+13, rdna4.SImm(1), gp_vColB16)
	a.SClause(3)
	for c := range uint32(4) {
		a.GlobalLoadB128(gp_vAcc+c*4, gp_vT0+12, gp_sDstLo, int32(c*16))
	}
	for rs := range uint32(4) {
		a.VAddNcU32(gp_vT0+1, rdna4.SImm(rs*16), gp_vRow16)
		a.VAddNcU32(gp_vT0+1, gp_sT0, gp_vT0+1)
		a.VCmpGtU32(gp_sT, gp_vT0+1)
		a.VCndMaskB32E64(gp_vT0+8+rs, rdna4.SImm(0), rdna4.VReg(gp_vT0+8+rs), rdna4.RegVccLo)
	}
	a.SBarrier()
	hRegs := [6]uint32{gp_vPref + 6, gp_vPref + 7, gp_vPref + 10, gp_vPref + 11, gp_vPref + 14, gp_vPref + 15}
	for cg := range uint32(2) {
		if cg > 0 {
			wOff := int32(cg * 64)
			a.SClause(3)
			for c := range uint32(4) {
				a.GlobalLoadB128(gp_vAcc+c*4, gp_vT0+12, gp_sDstLo, wOff+int32(c*16))
			}
		}
		for rs := range uint32(4) {
			emitGDNPrepFusedConvVRow(a, cg, rs, hRegs)
		}
	}
	a.SBarrier()
	a.SBranch("v_store_lds")
	a.Label("v_beta_only")
	a.VLshlrevB32(gp_vT0+0, rdna4.SImm(2), gp_vRow16)
	a.SClause(3)
	for rs := range uint32(4) {
		a.DSLoadB32(gp_vT0+4+rs, gp_vT0+0, gpLdsBet+uint16(rs*64))
	}
	a.SWaitLoadCntDSCnt(0, 0)
	for rs := range uint32(4) {
		a.VAddNcU32(gp_vT0+1, rdna4.SImm(rs*16), gp_vRow16)
		a.VAddNcU32(gp_vT0+1, gp_sT0, gp_vT0+1)
		a.VCmpGtU32(gp_sT, gp_vT0+1)
		a.VCndMaskB32E64(gp_vT0+4+rs, rdna4.SImm(0), rdna4.VReg(gp_vT0+4+rs), rdna4.RegVccLo)
		for wi := range uint32(4) {
			r := gp_vPref + rs*4 + wi
			a.VCvtF32F16E64(gp_vT0+12, rdna4.VReg(r), false)
			a.VCvtF32F16E64(gp_vT0+13, rdna4.VReg(r), true)
			a.VMulF32(gp_vT0+12, rdna4.VReg(gp_vT0+12), gp_vT0+4+rs)
			a.VMulF32(gp_vT0+13, rdna4.VReg(gp_vT0+13), gp_vT0+4+rs)
			gdnEmitClampF16(a, gp_vT0+12, gp_sFNegMax16, gp_sFPosMax16)
			gdnEmitClampF16(a, gp_vT0+13, gp_sFNegMax16, gp_sFPosMax16)
			a.VCvtF16F32E64(gp_vT0+12, rdna4.VReg(gp_vT0+12))
			a.VCvtF16F32E64(gp_vT0+13, rdna4.VReg(gp_vT0+13))
			a.VPackB32F16(r, rdna4.VReg(gp_vT0+12), rdna4.VReg(gp_vT0+13))
		}
	}
	a.Label("v_store_lds")
	a.SClause(3)
	for rs := range uint32(4) {
		a.DSStoreB128(gp_vSmWrKV, gp_vPref+rs*4, gpLdsKV+uint16(rs*16)*gpStrideKV)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitGDNPrepTMatMulStore(a, gp_sULo, gp_sUHi, false)
}

// BuildGDNChunkPrepF16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Stage 1 of Chunkwise Parallel WY GDN (C=64, FP16 QKV).
// Grid = (48, NChunks, 1), localX = 256 (8 Wave32s). Uses GDNChunkPushConst (104 B).
func BuildGDNChunkPrepF16RawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitGDNPrepPrologue(a)
	emitGDNPrepCoords(a)
	emitGDNPrepLoadKAndGBeta(a)
	emitGDNPrepTril(a)
	emitGDNPrepDiagInvAndKScale(a)
	emitGDNPrepBlockInvert(a)
	emitGDNPrepPrefetchVAndW(a)
	emitGDNPrepVAndU(a)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNChunkPrepF16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name: "GDNChunkPrepF16", VGPRCount: 88, SGPRCount: 56, LDSBytes: gpLdsBytes,
		KernargSize: 104, MaxWGSize: gpLocalX, EnableWGIdY: true, WGPModeZero: false,
		Code: words, KernargFields: gdnChunkKernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GDNChunkPrepF16): %v", err))
	}
	return spec
}
