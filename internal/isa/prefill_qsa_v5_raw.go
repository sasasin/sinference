package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	qv5KvStrideB uint32 = 264 // 66 u32, 8-B aligned, bank-conflict-free!
	qv5PStrideB  uint32 = 72  // 18 u32, 8-B aligned for DSLoadB64!
	qv5LdsKV     uint16 = 0
	qv5LdsLog    uint16 = 16896
	qv5LdsP      uint16 = 19968
	qv5LdsSc     uint16 = 21120
	qv5LdsBytes  uint32 = 21504
)

const (
	// SGPR layout (all SLoadB128 4-SGPR aligned, SLoadB64 2-SGPR aligned)
	qv5_sKvh        = 2
	qv5_sTok        = 3
	qv5_sQFullLo    = 4
	qv5_sQFullHi    = 5
	qv5_sKCacheLo   = 6
	qv5_sKCacheHi   = 7
	qv5_sVCacheLo   = 8
	qv5_sVCacheHi   = 9
	qv5_sKScLo      = 10
	qv5_sVScLo      = 12
	qv5_sSelLo      = 14
	qv5_sSelHi      = 15
	qv5_sWidLo      = 16
	qv5_sWidHi      = 17
	qv5_sOutLo      = 18
	qv5_sOutHi      = 19
	qv5_sSelStride  = 20
	qv5_sPadMode    = 21
	qv5_sP2SLo      = 22
	qv5_sP2SHi      = 23
	qv5_sKVFlags    = 24
	qv5_sSysKLo     = 26
	qv5_sSysKHi     = 27
	qv5_sSysVLo     = 28
	qv5_sSysVHi     = 29
	qv5_sSysKScLo   = 30
	qv5_sSysKScHi   = 31
	qv5_sSysVScLo   = 32
	qv5_sSysVScHi   = 33
	qv5_sOutScLo    = 34
	qv5_sP2StgLo    = 36
	qv5_sP2StgHi    = 37
	qv5_sSysDirLo   = 38
	qv5_sSysDirHi   = 39
	qv5_sWidth      = 40
	qv5_sB0         = 41
	qv5_sHasP2S     = 42
	qv5_sHasSys     = 43
	qv5_sIsPaged    = 44
	qv5_sIsSysSeg   = 45
	qv5_sIsCompact  = 46
	qv5_sSubID      = 47
	qv5_sSelTokLo   = 48
	qv5_sSelTokHi   = 49
	qv5_sPtrLo      = 50
	qv5_sPtrHi      = 51
	qv5_sTmp0       = 52
	qv5_sTmp1       = 53
	qv5_sTmp2       = 54
	qv5_sSaveExec   = 55
	qv5_sSaveExec2  = 56
	qv5_sF127       = 57
	qv5_sFNeg127    = 58
	qv5_sFInv127    = 59
	qv5_sF255       = 60
	qv5_sFInv255    = 61
	qv5_sFTiny      = 62
	qv5_sFNegInf    = 63
	qv5_sFScaleLog2 = 64
	qv5_sPerm0145   = 65
	qv5_sLo16Mask   = 66
	qv5_sLeaderMask = 67
	qv5_sHasNext    = 68
	qv5_sBNext      = 69
	qv5_sPermX4Lo   = 70
	qv5_sPermX4Hi   = 71
	qv5_sPermX8Lo   = 72
	qv5_sPermX8Hi   = 73

	// VGPR layout (128 VGPRs -> 12 waves/SIMD = 24 waves/CU = 3 WGs/CU on gfx1201!)
	qv5_vQHi         = 0
	qv5_vAcc0        = 16
	qv5_vAcc1        = 24
	qv5_vPref        = 32
	qv5_vC           = 48
	qv5_vW0          = 56
	qv5_vW1          = 64
	qv5_vW2          = 72
	qv5_vW3          = 80
	qv5_vW4          = 84
	qv5_vLid         = 88
	qv5_vLane        = 89
	qv5_vTokJ        = 90
	qv5_vColPartB    = 91
	qv5_vSmKVWr      = 92
	qv5_vSmKScWr     = 93
	qv5_vSmKVRdQ     = 94
	qv5_vSmLogWr     = 95
	qv5_vSmPRd       = 96
	qv5_vSmVRd       = 97
	qv5_vScRdOff     = 98
	qv5_vChCur       = 100
	qv5_vByteOffCur  = 101
	qv5_vJValidMask  = 102
	qv5_vSysInfoCur  = 103
	qv5_vSlotTmp     = 104
	qv5_vChN         = 105
	qv5_vByteOffN    = 106
	qv5_vJValidNMask = 107
	qv5_vSysInfoN    = 108
	qv5_vKScN        = 109
	qv5_vVScN        = 110
	qv5_vPV1         = 112
	qv5_vMA1         = 120
	qv5_vSelT1       = 124
	qv5_vSelT2       = 125
	qv5_vSoftTmp0    = 126
	qv5_vSoftTmp1    = 127
)

type qv5Builder struct {
	a         *rdna4.Asm
	isRotated bool
}

func (b *qv5Builder) emitFastWaveMax(vVal, vTmp uint32) {
	a := b.a
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vVal, vVal, vVal, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VPermLane16B32(vTmp, vVal, qv5_sPermX4Lo, qv5_sPermX4Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLane16B32(vTmp, vVal, qv5_sPermX8Lo, qv5_sPermX8Hi)
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, rdna4.SImm(0), rdna4.SImm(0))
	a.VMaxNumF32(vVal, rdna4.VReg(vVal), vTmp)
}

func (b *qv5Builder) emitStoreKV64() {
	a := b.a
	a.SClause(3)
	a.DSStore2AddrB64(qv5_vSmKVWr, qv5_vPref+0, qv5_vPref+2, 0, 1)
	a.DSStore2AddrB64(qv5_vSmKVWr, qv5_vPref+4, qv5_vPref+6, 8, 9)
	a.DSStore2AddrB64(qv5_vSmKVWr, qv5_vPref+8, qv5_vPref+10, 16, 17)
	a.DSStore2AddrB64(qv5_vSmKVWr, qv5_vPref+12, qv5_vPref+14, 24, 25)
}

func (b *qv5Builder) emitExactDiv(p exactFDivArgs) {
	a := b.a
	a.VRcpF32(p.r, rdna4.VReg(p.vDen))
	a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayTrans32Dep1, rdna4.DelaySkipSame, rdna4.DelayNone))
	a.VFmaF32Mod(p.errV, rdna4.VReg(p.vDen), rdna4.VReg(p.r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
	a.VFmaF32(p.r, rdna4.VReg(p.errV), rdna4.VReg(p.r), rdna4.VReg(p.r))
	a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
	a.VMulF32(p.q, p.numSrc, p.r)
	a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
	a.VFmaF32Mod(p.errV, rdna4.VReg(p.vDen), rdna4.VReg(p.q), p.numSrc, rdna4.NegSrc0)
	a.SDelayAlu(rdna4.MakeDelayAlu(rdna4.DelayVALUDep1, rdna4.DelaySkipSame, rdna4.DelayNone))
	a.VFmaF32(p.vDst, rdna4.VReg(p.errV), rdna4.VReg(p.r), rdna4.VReg(p.q))
}

func (b *qv5Builder) emitPrologueAndCoords() {
	a := b.a
	a.VMovB32(qv5_vLid, rdna4.VReg(0))
	a.SMovB32(qv5_sKvh, rdna4.RegTTmp9)
	a.SMovB32(qv5_sTok, rdna4.RegTTmp7)

	a.SLoadB128(qv5_sQFullLo, 0, 0x00)
	a.SLoadB128(qv5_sVCacheLo, 0, 0x10)
	a.SLoadB128(qv5_sVScLo, 0, 0x20)
	a.SLoadB128(qv5_sWidLo, 0, 0x30)
	a.SLoadB128(qv5_sSelStride, 0, 0x40)
	a.SLoadB128(qv5_sKVFlags, 0, 0x50)
	a.SLoadB128(qv5_sSysVLo, 0, 0x60)
	a.SLoadB128(qv5_sSysVScLo, 0, 0x70)
	a.SWaitKMCnt(0)

	a.SOrB32(qv5_sTmp0, qv5_sP2SLo, qv5_sP2SHi)
	a.SCmpLgU32(qv5_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(qv5_sHasP2S, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(qv5_sTmp0, qv5_sSysKLo, qv5_sSysKHi)
	a.SCmpLgU32(qv5_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(qv5_sHasSys, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(qv5_sTmp0, qv5_sKVFlags, rdna4.SImm(1))
	a.SCmpLgU32(qv5_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(qv5_sIsPaged, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(qv5_sTmp0, qv5_sKVFlags, rdna4.SImm(8))
	a.SCmpLgU32(qv5_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(qv5_sIsSysSeg, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32(qv5_sTmp0, qv5_sKVFlags, rdna4.SImm(16))
	a.SCmpLgU32(qv5_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(qv5_sIsCompact, rdna4.SImm(1), rdna4.SImm(0))

	a.SMovB32(qv5_sP2StgLo, rdna4.SImm(0))
	a.SMovB32(qv5_sP2StgHi, rdna4.SImm(0))
	a.SMovB32(qv5_sSysDirLo, qv5_sSysKLo)
	a.SMovB32(qv5_sSysDirHi, qv5_sSysKHi)
	a.SCmpEqU32(qv5_sIsCompact, rdna4.SImm(0))
	a.SCBranchSCC1("skip_compact_desc")
	a.SMovB32(qv5_sPtrLo, qv5_sSysKLo)
	a.SMovB32(qv5_sPtrHi, qv5_sSysKHi)
	a.SLoadB64(qv5_sSysKLo, qv5_sPtrLo, 0x00)
	a.SLoadB64(qv5_sSysVLo, qv5_sPtrLo, 0x08)
	a.SLoadB64(qv5_sSysKScLo, qv5_sPtrLo, 0x10)
	a.SLoadB64(qv5_sSysVScLo, qv5_sPtrLo, 0x18)
	a.SLoadB64(qv5_sP2StgLo, qv5_sPtrLo, 0x20)
	a.SLoadB64(qv5_sSysDirLo, qv5_sPtrLo, 0x28)
	a.SWaitKMCnt(0)
	a.Label("skip_compact_desc")

	a.SLshlB32(qv5_sTmp0, qv5_sTok, rdna4.SImm(2))
	a.SAddCoU32(qv5_sPtrLo, qv5_sWidLo, qv5_sTmp0)
	a.SAddCoCiU32(qv5_sPtrHi, qv5_sWidHi, rdna4.SImm(0))
	a.SLoadB32(qv5_sWidth, qv5_sPtrLo, 0)

	a.SMulI32(qv5_sTmp0, qv5_sTok, qv5_sSelStride)
	a.SMulHiU32(qv5_sTmp1, qv5_sTok, qv5_sSelStride)
	a.SLshlB32(qv5_sTmp2, qv5_sTmp1, rdna4.SImm(2))
	a.SLshrB32(qv5_sTmp1, qv5_sTmp0, rdna4.SImm(30))
	a.SOrB32(qv5_sTmp1, qv5_sTmp2, qv5_sTmp1)
	a.SLshlB32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(2))
	a.SAddCoU32(qv5_sSelTokLo, qv5_sSelLo, qv5_sTmp0)
	a.SAddCoCiU32(qv5_sSelTokHi, qv5_sSelHi, qv5_sTmp1)

	b.emitConstantsAndLDSOffsets()
}

func (b *qv5Builder) emitConstantsAndLDSOffsets() {
	a := b.a
	a.SMovB32Lit(qv5_sF127, 0x42FE0000)
	a.SMovB32Lit(qv5_sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(qv5_sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(qv5_sF255, 0x437F0000)
	a.SMovB32Lit(qv5_sFInv255, math.Float32bits(float32(1.0/255.0)))
	a.SMovB32Lit(qv5_sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(qv5_sFNegInf, math.Float32bits(float32(-3.4028234e38)))
	a.SMovB32Lit(qv5_sFScaleLog2, math.Float32bits(float32(math.Log2E/16.0)))
	a.SMovB32Lit(qv5_sPerm0145, 0x05040100)
	a.SMovB32Lit(qv5_sLo16Mask, 0x0000FFFF)
	a.SMovB32Lit(qv5_sLeaderMask, 0x11111111)
	a.SMovB32Lit(qv5_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(qv5_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(qv5_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(qv5_sPermX8Hi, 0x76543210)

	a.VAndB32(qv5_vLane, rdna4.SImm(31), qv5_vLid)
	a.VLshrrevB32(qv5_vW0, rdna4.SImm(5), qv5_vLid)
	a.VReadLaneB32(qv5_sSubID, qv5_vW0, rdna4.SImm(0))
	a.VLshrrevB32(qv5_vTokJ, rdna4.SImm(2), qv5_vLid)
	a.VAndB32(qv5_vColPartB, rdna4.SImm(3), qv5_vLid)
	a.VLshlrevB32(qv5_vColPartB, rdna4.SImm(4), qv5_vColPartB)

	a.VMadU32U24Lit(qv5_vSmKVWr, rdna4.VReg(qv5_vTokJ), qv5KvStrideB, rdna4.VReg(qv5_vColPartB))
	a.VMulLoU32Lit(qv5_vSmKScWr, rdna4.VReg(qv5_vTokJ), qv5KvStrideB)

	a.VAndB32(qv5_vW0, rdna4.SImm(15), qv5_vLane)
	a.VLshrrevB32(qv5_vW1, rdna4.SImm(4), qv5_vLane)
	a.VLshlrevB32(qv5_vW1, rdna4.SImm(3), qv5_vW1)

	a.SLshrB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(1))
	a.SLshlB32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(4))
	a.VAddNcU32(qv5_vW2, qv5_sTmp0, qv5_vW0)
	a.SAndB32(qv5_sTmp1, qv5_sSubID, rdna4.SImm(1))
	a.SLshlB32(qv5_sTmp2, qv5_sTmp1, rdna4.SImm(7))
	a.VAddNcU32(qv5_vW3, qv5_sTmp2, qv5_vW1)
	a.VMadU32U24Lit(qv5_vSmKVRdQ, rdna4.VReg(qv5_vW2), qv5KvStrideB, rdna4.VReg(qv5_vW3))

	a.VLshlrevB32(qv5_vW3, rdna4.SImm(8), qv5_vW1)
	a.VLshlAddU32(qv5_vW3, rdna4.VReg(qv5_vW2), rdna4.SImm(2), rdna4.VReg(qv5_vW3))
	a.VAddNcU32Lit(qv5_vSmLogWr, uint32(qv5LdsLog), qv5_vW3)

	a.VMadU32U24Lit(qv5_vSmPRd, rdna4.VReg(qv5_vW0), qv5PStrideB, rdna4.VReg(qv5_vW1))
	a.VAddNcU32Lit(qv5_vSmPRd, uint32(qv5LdsP), qv5_vSmPRd)

	a.VAndB32(qv5_vW2, rdna4.SImm(3), qv5_vW0)
	a.VAddNcU32(qv5_vW3, rdna4.VReg(qv5_vW1), qv5_vW2)
	a.VAndB32(qv5_vW4, rdna4.SImm(12), qv5_vW0)
	a.SLshlB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(5))
	a.VAddNcU32(qv5_vW4, qv5_sTmp0, qv5_vW4)
	a.VMadU32U24Lit(qv5_vSmVRd, rdna4.VReg(qv5_vW3), qv5KvStrideB, rdna4.VReg(qv5_vW4))

	a.VLshlrevB32(qv5_vScRdOff, rdna4.SImm(2), qv5_vW1)
	a.VAddNcU32Lit(qv5_vScRdOff, uint32(qv5LdsSc), qv5_vScRdOff)

	a.VAndB32(qv5_vW2, rdna4.SImm(1), qv5_vLane)
	a.VCmpEqU32(rdna4.SImm(0), qv5_vW2)
	a.SMovB32Lit(qv5_sTmp0, 0x03070105)
	a.VMovB32(qv5_vW3, qv5_sTmp0)
	a.SMovB32Lit(qv5_sTmp0, 0x06020400)
	a.VMovB32(qv5_vW4, qv5_sTmp0)
	a.VCndMaskB32E64(qv5_vSelT1, rdna4.VReg(qv5_vW3), rdna4.VReg(qv5_vW4), rdna4.RegVccLo)

	a.VAndB32(qv5_vW2, rdna4.SImm(2), qv5_vLane)
	a.VCmpEqU32(rdna4.SImm(0), qv5_vW2)
	a.SMovB32Lit(qv5_sTmp0, 0x03020706)
	a.VMovB32(qv5_vW3, qv5_sTmp0)
	a.SMovB32Lit(qv5_sTmp0, 0x05040100)
	a.VMovB32(qv5_vW4, qv5_sTmp0)
	a.VCndMaskB32E64(qv5_vSelT2, rdna4.VReg(qv5_vW3), rdna4.VReg(qv5_vW4), rdna4.RegVccLo)
}

func (b *qv5Builder) emitInitLDSAndLoadQ() {
	a := b.a
	for r := range uint32(16) {
		a.VMovB32(qv5_vAcc0+r, rdna4.SImm(0))
	}
	a.VLshrrevB32(qv5_vW0, rdna4.SImm(6), qv5_vLid)
	a.VAddNcU32(qv5_vW0, rdna4.SImm(12), qv5_vW0)
	a.VAndB32(qv5_vW1, rdna4.SImm(63), qv5_vLid)
	a.VLshlrevB32(qv5_vW1, rdna4.SImm(2), qv5_vW1)
	a.VMadU32U24Lit(qv5_vW0, rdna4.VReg(qv5_vW0), qv5KvStrideB, rdna4.VReg(qv5_vW1))
	a.VMovB32(qv5_vW2, rdna4.SImm(0))
	a.DSStoreB32(qv5_vW0, qv5_vW2, qv5LdsKV)

	a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), qv5_vLid)
	a.SClause(2)
	a.DSStoreB32(qv5_vW0, qv5_vW2, qv5LdsLog)
	a.DSStoreB32(qv5_vW0, qv5_vW2, qv5LdsLog+1024)
	a.DSStoreB32(qv5_vW0, qv5_vW2, qv5LdsLog+2048)

	a.SMovB32Lit(qv5_sTmp0, 72)
	a.VCmpGtU32(qv5_sTmp0, qv5_vLid)
	a.SAndSaveExecB32(qv5_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_init_p")
	a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), qv5_vLid)
	a.DSStoreB32(qv5_vW0, qv5_vW2, qv5LdsP+uint16(12*qv5PStrideB))
	a.Label("skip_init_p")
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)

	a.VCmpGtU32(rdna4.SImm(16), qv5_vLid)
	a.SAndSaveExecB32(qv5_sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_init_sc")
	a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), qv5_vLid)
	a.VMovB32(qv5_vW3, qv5_sFNegInf)
	a.DSStoreB32(qv5_vW0, qv5_vW3, qv5LdsSc+16*4)
	a.DSStoreB32(qv5_vW0, qv5_vW2, qv5LdsSc+32*4)
	a.VCmpLeU32(rdna4.SImm(12), qv5_vLid)
	a.SAndSaveExecB32(qv5_sSaveExec2, rdna4.RegVccLo)
	a.DSStoreB32(qv5_vW0, qv5_vW2, qv5LdsSc)
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec2)
	a.Label("skip_init_sc")
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)

	b.emitLoadAndQuantQ()
}

func (b *qv5Builder) emitLoadAndQuantQ() {
	a := b.a
	a.SCmpLtU32(qv5_sSubID, rdna4.SImm(6))
	a.SCBranchSCC0("skip_q_load")
	a.SMovB32Lit(qv5_sTmp2, 49152)
	a.SMulI32(qv5_sTmp0, qv5_sTok, qv5_sTmp2)
	a.SMulHiU32(qv5_sTmp1, qv5_sTok, qv5_sTmp2)
	a.SAddCoU32(qv5_sPtrLo, qv5_sQFullLo, qv5_sTmp0)
	a.SAddCoCiU32(qv5_sPtrHi, qv5_sQFullHi, qv5_sTmp1)
	a.SMulI32Lit(qv5_sTmp0, qv5_sKvh, 12)
	a.SLshlB32(qv5_sTmp1, qv5_sSubID, rdna4.SImm(1))
	a.SAddCoU32(qv5_sTmp0, qv5_sTmp0, qv5_sTmp1)
	a.SLshlB32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(11))
	a.SAddCoU32(qv5_sPtrLo, qv5_sPtrLo, qv5_sTmp0)
	a.SAddCoCiU32(qv5_sPtrHi, qv5_sPtrHi, rdna4.SImm(0))

	a.VLshlrevB32(qv5_vW4, rdna4.SImm(4), qv5_vLane)
	for hi := range uint32(2) {
		qHeadOff := int32(hi * 2048)
		a.SClause(1)
		a.GlobalLoadB128Ex(qv5_vW0+0, qv5_vW4, qv5_sPtrLo, qHeadOff, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(qv5_vW0+4, qv5_vW4, qv5_sPtrLo, qHeadOff+512, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SWaitLoadCnt(0)

		a.VAndB32Lit(qv5_vW1+0, 0x7FFFFFFF, qv5_vW0+0)
		for j := uint32(1); j < 8; j++ {
			a.VAndB32Lit(qv5_vW1+1, 0x7FFFFFFF, qv5_vW0+j)
			a.VMaxNumF32(qv5_vW1+0, rdna4.VReg(qv5_vW1+0), qv5_vW1+1)
		}
		b.emitFastWaveMax(qv5_vW1+0, qv5_vW1+1)

		a.VMulF32(qv5_vW1+1, qv5_sFInv127, qv5_vW1+0)
		a.VMulF32(qv5_vW1+1, qv5_sFScaleLog2, qv5_vW1+1)
		b.emitExactDiv(exactFDivArgs{qv5_vW1 + 2, qv5_sF127, qv5_vW1 + 0, qv5_vW3 + 0, qv5_vW3 + 1, qv5_vW3 + 2})
		a.VCmpLtF32(qv5_sFTiny, qv5_vW1+0)
		a.VCndMaskB32E64(qv5_vW1+2, rdna4.SImm(0), rdna4.VReg(qv5_vW1+2), rdna4.RegVccLo)

		a.SAndSaveExecB32(qv5_sSaveExec, rdna4.SImm(1))
		a.SLshlB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(1))
		if hi == 1 {
			a.SAddCoU32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(1))
		}
		a.SLshlB32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(2))
		a.VMovB32(qv5_vW1+3, qv5_sTmp0)
		a.DSStoreB32(qv5_vW1+3, qv5_vW1+1, qv5LdsSc)
		a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)

		for half := range uint32(2) {
			for j := range uint32(4) {
				a.VMulF32(qv5_vW2+j, rdna4.VReg(qv5_vW0+half*4+j), qv5_vW1+2)
				a.VRndneF32(qv5_vW2+j, rdna4.VReg(qv5_vW2+j))
				a.VMaxNumF32(qv5_vW2+j, qv5_sFNeg127, qv5_vW2+j)
				a.VMinNumF32(qv5_vW2+j, qv5_sF127, qv5_vW2+j)
				a.VCvtI32F32(qv5_vW2+j, rdna4.VReg(qv5_vW2+j))
				a.VAndB32Lit(qv5_vW2+j, 0xFF, qv5_vW2+j)
			}
			a.VLshlAddU32(qv5_vW2+0, rdna4.VReg(qv5_vW2+1), rdna4.SImm(8), rdna4.VReg(qv5_vW2+0))
			a.VLshlAddU32(qv5_vW2+0, rdna4.VReg(qv5_vW2+2), rdna4.SImm(16), rdna4.VReg(qv5_vW2+0))
			a.VLshlAddU32(qv5_vW1+4+half, rdna4.VReg(qv5_vW2+3), rdna4.SImm(24), rdna4.VReg(qv5_vW2+0))
		}
		a.SLshlB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(1))
		if hi == 1 {
			a.SAddCoU32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(1))
		}
		a.SMulI32Lit(qv5_sTmp0, qv5_sTmp0, qv5KvStrideB)
		a.VLshlAddU32(qv5_vW1+3, rdna4.VReg(qv5_vLane), rdna4.SImm(2), qv5_sTmp0)
		a.SClause(1)
		a.DSStoreB32(qv5_vW1+3, qv5_vW1+4, qv5LdsKV)
		a.DSStoreB32(qv5_vW1+3, qv5_vW1+5, qv5LdsKV+128)
	}
	a.Label("skip_q_load")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VAndB32(qv5_vW0, rdna4.SImm(15), qv5_vLane)
	a.VLshrrevB32(qv5_vW1, rdna4.SImm(4), qv5_vLane)
	a.VLshlrevB32(qv5_vW1, rdna4.SImm(3), qv5_vW1)
	a.SAndB32(qv5_sTmp0, qv5_sSubID, rdna4.SImm(1))
	a.SLshlB32(qv5_sTmp0, qv5_sTmp0, rdna4.SImm(7))
	a.VAddNcU32(qv5_vW1, qv5_sTmp0, qv5_vW1)
	a.VMadU32U24Lit(qv5_vW0, rdna4.VReg(qv5_vW0), qv5KvStrideB, rdna4.VReg(qv5_vW1))
	a.SClause(7)
	for ks := range uint32(8) {
		a.DSLoadB64(qv5_vQHi+ks*2, qv5_vW0, uint16(ks*16))
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SWaitKMCnt(0)
	a.SCmpEqU32(qv5_sWidth, rdna4.SImm(0))
	a.SCBranchSCC1("kv_loop_done")
}

type qv5ResolveArgs struct {
	vSlot       uint32
	vVp         uint32
	vStg        uint32
	vChOut      uint32
	vByteOffOut uint32
	vSysOut     uint32
	tag         string
}

func (b *qv5Builder) emitResolveSlotIssueP2S(p qv5ResolveArgs) {
	a := b.a
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.VLshrrevB32(qv5_vW0, rdna4.SImm(2), p.vSlot)
	a.VMovB32(p.vVp, rdna4.VReg(qv5_vW0))
	a.VLshlrevB32(qv5_vW2, rdna4.SImm(2), qv5_vW0)
	a.SCmpEqU32(qv5_sHasP2S, rdna4.SImm(0))
	a.SCBranchSCC1(p.tag + "_no_p2s")
	if !b.isRotated {
		a.SCmpEqU32(qv5_sIsCompact, rdna4.SImm(0))
		a.SCBranchSCC1(p.tag + "_p2s_only")
		a.SClause(1)
		a.GlobalLoadB32(p.vVp, qv5_vW2, qv5_sP2SLo, 0)
		a.GlobalLoadB32(p.vStg, qv5_vW2, qv5_sP2StgLo, 0)
		a.SBranch(p.tag + "_issue_done")
		a.Label(p.tag + "_p2s_only")
	}
	a.GlobalLoadB32(p.vVp, qv5_vW2, qv5_sP2SLo, 0)
	if !b.isRotated {
		a.SBranch(p.tag + "_issue_done")
	}
	a.Label(p.tag + "_no_p2s")
	if !b.isRotated {
		a.SCmpEqU32(qv5_sIsCompact, rdna4.SImm(0))
		a.SCBranchSCC1(p.tag + "_issue_done")
		a.GlobalLoadB32(p.vStg, qv5_vW2, qv5_sP2StgLo, 0)
		a.Label(p.tag + "_issue_done")
	}
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
}

func (b *qv5Builder) emitResolveSlotFinish(p qv5ResolveArgs) {
	a := b.a
	a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
	a.VLshrrevB32(qv5_vW0, rdna4.SImm(2), p.vSlot)
	a.VMovB32(qv5_vW1, rdna4.VReg(p.vVp))
	if !b.isRotated {
		a.VMovB32(qv5_vW3, rdna4.VReg(p.vStg))
	}
	a.VMovB32(p.vSysOut, rdna4.SImm(0))
	if b.isRotated {
		a.VAndB32Lit(qv5_vW2, 0x7FFFFFFF, qv5_vW1)
		a.SCmpEqU32(qv5_sHasSys, rdna4.SImm(0))
		a.SCBranchSCC1(p.tag + "_rot_nosys")
		a.VLshrrevB32(p.vSysOut, rdna4.SImm(31), qv5_vW1)
		a.Label(p.tag + "_rot_nosys")
		a.VLshlAddU32(qv5_vW2, rdna4.VReg(qv5_vW2), rdna4.SImm(1), qv5_sKvh)
		a.VAndB32(qv5_vW3, rdna4.SImm(3), p.vSlot)
		a.VLshlAddU32(p.vChOut, rdna4.VReg(qv5_vW2), rdna4.SImm(2), rdna4.VReg(qv5_vW3))
	} else {
		b.emitResolveSlotFinishStandard(p)
	}
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	a.VMovB32DPP(p.vChOut, p.vChOut, rdna4.DPPQuadPerm(0, 0, 0, 0))
	a.VMovB32DPP(p.vSysOut, p.vSysOut, rdna4.DPPQuadPerm(0, 0, 0, 0))
	a.VLshlAddU32(p.vByteOffOut, rdna4.VReg(p.vChOut), rdna4.SImm(8), rdna4.VReg(qv5_vColPartB))
}

func (b *qv5Builder) emitResolveSlotFinishStandard(p qv5ResolveArgs) {
	a := b.a
	a.VMovB32(qv5_vW2, rdna4.VReg(qv5_vW1))
	a.SCmpEqU32(qv5_sHasSys, rdna4.SImm(0))
	a.SCBranchSCC1(p.tag + "_nosys")
	a.VCmpEqU32(rdna4.SNeg(-1), qv5_vW1)
	a.SAndSaveExecB32(qv5_sSaveExec2, rdna4.RegVccLo)
	a.SCBranchExecZ(p.tag + "_sys_done")
	a.SCmpEqU32(qv5_sIsCompact, rdna4.SImm(0))
	a.SCBranchSCC1(p.tag + "_not_compact")
	a.VCmpNeU32(rdna4.SNeg(-1), qv5_vW3)
	a.VAndB32Lit(qv5_vW4, KVSysSegMask, qv5_vW0)
	a.VCndMaskB32E64(qv5_vW2, rdna4.VReg(qv5_vW4), rdna4.VReg(qv5_vW3), rdna4.RegVccLo)
	a.VLshrrevB32(qv5_vW4, rdna4.SImm(KVSysSegShift), qv5_vW0)
	a.VLshlAddU32(qv5_vW4, rdna4.VReg(qv5_vW4), rdna4.SImm(2), rdna4.SImm(2))
	a.VCndMaskB32E64(p.vSysOut, rdna4.VReg(qv5_vW4), rdna4.SImm(1), rdna4.RegVccLo)
	a.SBranch(p.tag + "_sys_done")
	a.Label(p.tag + "_not_compact")
	a.SCmpEqU32(qv5_sIsSysSeg, rdna4.SImm(0))
	a.SCBranchSCC1(p.tag + "_sys_linear")
	a.VAndB32Lit(qv5_vW2, KVSysSegMask, qv5_vW0)
	a.VLshrrevB32(qv5_vW4, rdna4.SImm(KVSysSegShift), qv5_vW0)
	a.VLshlAddU32(p.vSysOut, rdna4.VReg(qv5_vW4), rdna4.SImm(2), rdna4.SImm(2))
	a.SBranch(p.tag + "_sys_done")
	a.Label(p.tag + "_sys_linear")
	a.VMovB32(qv5_vW2, rdna4.VReg(qv5_vW0))
	a.VMovB32(p.vSysOut, rdna4.SImm(1))
	a.Label(p.tag + "_sys_done")
	a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec2)
	a.Label(p.tag + "_nosys")

	a.SCmpEqU32(qv5_sIsPaged, rdna4.SImm(0))
	a.SCBranchSCC1(p.tag + "_flat")
	a.VLshlAddU32(qv5_vW2, rdna4.VReg(qv5_vW2), rdna4.SImm(1), qv5_sKvh)
	a.VAndB32(qv5_vW3, rdna4.SImm(3), p.vSlot)
	a.VLshlAddU32(p.vChOut, rdna4.VReg(qv5_vW2), rdna4.SImm(2), rdna4.VReg(qv5_vW3))
	a.SBranch(p.tag + "_ch_done")
	a.Label(p.tag + "_flat")
	a.VLshlAddU32(p.vChOut, rdna4.VReg(p.vSlot), rdna4.SImm(1), qv5_sKvh)
	a.Label(p.tag + "_ch_done")
}

type qv5LoadKVArgs struct {
	isV      bool
	vCh      uint32
	vByteOff uint32
	vSys     uint32
	vKScOut  uint32
	vVScOut  uint32
	loadSc   bool
	tag      string
}

func (b *qv5Builder) emitLoadKV(p qv5LoadKVArgs) {
	a := b.a
	a.SCmpEqU32(qv5_sHasSys, rdna4.SImm(0))
	a.SCBranchSCC1(p.tag + "_fast_vram")
	a.VCmpNeU32(rdna4.SImm(0), p.vSys)
	a.SCBranchVccZ(p.tag + "_fast_vram")
	a.VCmpNeU32(rdna4.SImm(1), p.vSys)
	a.SCBranchVccZ(p.tag + "_fast_sys1")
	a.SBranch(p.tag + "_slow")

	a.Label(p.tag + "_fast_vram")
	baseLo := uint32(qv5_sKCacheLo)
	if p.isV {
		baseLo = qv5_sVCacheLo
	}
	a.SClause(3)
	a.GlobalLoadB128(qv5_vPref+0, p.vByteOff, baseLo, 0)
	a.GlobalLoadB128(qv5_vPref+4, p.vByteOff, baseLo, 64)
	a.GlobalLoadB128(qv5_vPref+8, p.vByteOff, baseLo, 128)
	a.GlobalLoadB128(qv5_vPref+12, p.vByteOff, baseLo, 192)
	if p.loadSc {
		a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
		a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), p.vCh)
		a.SClause(1)
		a.GlobalLoadB32(p.vKScOut, qv5_vW0, qv5_sKScLo, 0)
		a.GlobalLoadB32(p.vVScOut, qv5_vW0, qv5_sVScLo, 0)
		a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	}
	a.SBranch(p.tag + "_done")

	a.Label(p.tag + "_fast_sys1")
	sysBaseLo := uint32(qv5_sSysKLo)
	if p.isV {
		sysBaseLo = qv5_sSysVLo
	}
	a.SClause(3)
	a.GlobalLoadB128(qv5_vPref+0, p.vByteOff, sysBaseLo, 0)
	a.GlobalLoadB128(qv5_vPref+4, p.vByteOff, sysBaseLo, 64)
	a.GlobalLoadB128(qv5_vPref+8, p.vByteOff, sysBaseLo, 128)
	a.GlobalLoadB128(qv5_vPref+12, p.vByteOff, sysBaseLo, 192)
	if p.loadSc {
		a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
		a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), p.vCh)
		a.SClause(1)
		a.GlobalLoadB32(p.vKScOut, qv5_vW0, qv5_sSysKScLo, 0)
		a.GlobalLoadB32(p.vVScOut, qv5_vW0, qv5_sSysVScLo, 0)
		a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	}
	a.SBranch(p.tag + "_done")
	b.emitLoadKVSlow(p)
}

func (b *qv5Builder) emitLoadKVSlow(p qv5LoadKVArgs) {
	a := b.a
	a.Label(p.tag + "_slow")
	vramLo, vramHi := uint32(qv5_sKCacheLo), uint32(qv5_sKCacheHi)
	sysLo, sysHi := uint32(qv5_sSysKLo), uint32(qv5_sSysKHi)
	dirOff := int32(0)
	if p.isV {
		vramLo, vramHi = qv5_sVCacheLo, qv5_sVCacheHi
		sysLo, sysHi = qv5_sSysVLo, qv5_sSysVHi
		dirOff = 8
	}
	a.VCmpNeU32(rdna4.SImm(0), p.vSys)
	a.VMovB32(qv5_vW3+0, vramLo)
	a.VMovB32(qv5_vW0, sysLo)
	a.VCndMaskB32E64(qv5_vW3+0, rdna4.VReg(qv5_vW3+0), rdna4.VReg(qv5_vW0), rdna4.RegVccLo)
	a.VMovB32(qv5_vW3+1, vramHi)
	a.VMovB32(qv5_vW0, sysHi)
	a.VCndMaskB32E64(qv5_vW3+1, rdna4.VReg(qv5_vW3+1), rdna4.VReg(qv5_vW0), rdna4.RegVccLo)
	if p.loadSc {
		a.VMovB32(qv5_vW1+0, qv5_sKScLo)
		a.VMovB32(qv5_vW0, qv5_sSysKScLo)
		a.VCndMaskB32E64(qv5_vW1+0, rdna4.VReg(qv5_vW1+0), rdna4.VReg(qv5_vW0), rdna4.RegVccLo)
		a.VMovB32(qv5_vW1+1, qv5_sKScLo+1)
		a.VMovB32(qv5_vW0, qv5_sSysKScHi)
		a.VCndMaskB32E64(qv5_vW1+1, rdna4.VReg(qv5_vW1+1), rdna4.VReg(qv5_vW0), rdna4.RegVccLo)
		a.VMovB32(qv5_vW1+2, qv5_sVScLo)
		a.VMovB32(qv5_vW0, qv5_sSysVScLo)
		a.VCndMaskB32E64(qv5_vW1+2, rdna4.VReg(qv5_vW1+2), rdna4.VReg(qv5_vW0), rdna4.RegVccLo)
		a.VMovB32(qv5_vW1+3, qv5_sVScLo+1)
		a.VMovB32(qv5_vW0, qv5_sSysVScHi)
		a.VCndMaskB32E64(qv5_vW1+3, rdna4.VReg(qv5_vW1+3), rdna4.VReg(qv5_vW0), rdna4.RegVccLo)
	}
	if !b.isRotated {
		a.VAndB32(qv5_vW0, rdna4.SImm(3), p.vSys)
		a.VCmpEqU32(rdna4.SImm(2), qv5_vW0)
		a.SAndSaveExecB32(qv5_sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(p.tag + "_noseg")
		a.VLshrrevB32(qv5_vW0, rdna4.SImm(2), p.vSys)
		a.VLshlrevB32(qv5_vW0, rdna4.SImm(5), qv5_vW0)
		if p.loadSc {
			a.SClause(1)
			a.GlobalLoadB64(qv5_vW3+0, qv5_vW0, qv5_sSysDirLo, dirOff)
			a.GlobalLoadB128(qv5_vW1+0, qv5_vW0, qv5_sSysDirLo, 16)
		} else {
			a.GlobalLoadB64(qv5_vW3+0, qv5_vW0, qv5_sSysDirLo, dirOff)
		}
		a.SWaitLoadCnt(0)
		a.Label(p.tag + "_noseg")
		a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	}
	a.VAddCoU32(qv5_vW3+0, rdna4.RegVccLo, rdna4.VReg(qv5_vW3+0), rdna4.VReg(p.vByteOff))
	a.VAddCoCiU32(qv5_vW3+1, rdna4.RegVccLo, rdna4.VReg(qv5_vW3+1), rdna4.SImm(0), rdna4.RegVccLo)
	a.SClause(3)
	a.GlobalLoadB128(qv5_vPref+0, qv5_vW3+0, rdna4.VGlobalSAddrOff, 0)
	a.GlobalLoadB128(qv5_vPref+4, qv5_vW3+0, rdna4.VGlobalSAddrOff, 64)
	a.GlobalLoadB128(qv5_vPref+8, qv5_vW3+0, rdna4.VGlobalSAddrOff, 128)
	a.GlobalLoadB128(qv5_vPref+12, qv5_vW3+0, rdna4.VGlobalSAddrOff, 192)
	if p.loadSc {
		a.SAndSaveExecB32(qv5_sSaveExec, qv5_sLeaderMask)
		a.VLshlrevB32(qv5_vW0, rdna4.SImm(2), p.vCh)
		a.VAddCoU32(qv5_vW1+0, rdna4.RegVccLo, rdna4.VReg(qv5_vW1+0), rdna4.VReg(qv5_vW0))
		a.VAddCoCiU32(qv5_vW1+1, rdna4.RegVccLo, rdna4.VReg(qv5_vW1+1), rdna4.SImm(0), rdna4.RegVccLo)
		a.VAddCoU32(qv5_vW1+2, rdna4.RegVccLo, rdna4.VReg(qv5_vW1+2), rdna4.VReg(qv5_vW0))
		a.VAddCoCiU32(qv5_vW1+3, rdna4.RegVccLo, rdna4.VReg(qv5_vW1+3), rdna4.SImm(0), rdna4.RegVccLo)
		a.SClause(1)
		a.GlobalLoadB32(p.vKScOut, qv5_vW1+0, rdna4.VGlobalSAddrOff, 0)
		a.GlobalLoadB32(p.vVScOut, qv5_vW1+2, rdna4.VGlobalSAddrOff, 0)
		a.SMovB32(rdna4.RegExecLo, qv5_sSaveExec)
	}
	a.Label(p.tag + "_done")
}

// BuildQSAPrefillAttnV5RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// S8/U8-WMMA Prefill QSA Attention kernel (standard & SealKV RHT256-rotated).
func BuildQSAPrefillAttnV5RawSpec(name string, isRotated bool) rdna4.KernelSpec {
	b := &qv5Builder{a: rdna4.NewAsm(), isRotated: isRotated}
	b.emitPrologueAndCoords()
	b.emitInitLDSAndLoadQ()
	b.emitPreloadB0()
	b.emitMainLoop()
	b.emitEpilogue()

	words, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSAPrefillAttnV5RawSpec(%s): %v", name, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   128,
		SGPRCount:   80,
		LDSBytes:    qv5LdsBytes,
		KernargSize: 128,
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
			{Offset: 0x28, Size: 8, Kind: 1},
			{Offset: 0x30, Size: 8, Kind: 1},
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 2},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 8, Kind: 1},
			{Offset: 0x78, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
