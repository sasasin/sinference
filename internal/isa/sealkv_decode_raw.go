package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	sd1_ldsCB   uint16 = 0
	sd1_ldsK    uint16 = 4096
	sd1_ldsV    uint16 = 10240
	sd1_ldsSize uint32 = 16384

	sd1_sQFullLo, sd1_sQFullHi     = 4, 5
	sd1_sKCacheLo, sd1_sKCacheHi   = 6, 7
	sd1_sVCacheLo, sd1_sVCacheHi   = 8, 9
	sd1_sKScLo, sd1_sKScHi         = 10, 11
	sd1_sVScLo, sd1_sVScHi         = 12, 13
	sd1_sSelLo, sd1_sSelHi         = 14, 15
	sd1_sWidthsLo, sd1_sWidthsHi   = 16, 17
	sd1_sPartLo, sd1_sPartHi       = 18, 19
	sd1_sP2SLo, sd1_sP2SHi         = 20, 21
	sd1_sSysDirLo, sd1_sSysDirHi   = 22, 23
	sd1_sSinkLo, sd1_sSinkHi       = 24, 25
	sd1_sWinLo, sd1_sWinHi         = 26, 27
	sd1_sMeanLo, sd1_sMeanHi       = 28, 29
	sd1_sCBLo, sd1_sCBHi           = 30, 31
	sd1_sSealPtrLo, sd1_sSealPtrHi = 32, 33
	sd1_sStrideAndSplit            = 34
	sd1_sSealedEndPC               = 35
	sd1_sEffKLo, sd1_sEffKHi       = 36, 37
	sd1_sEffVLo, sd1_sEffVHi       = 38, 39
	sd1_sEffKScLo, sd1_sEffKScHi   = 40, 41
	sd1_sEffVScLo, sd1_sEffVScHi   = 42, 43
	sd1_sKvh, sd1_sTok, sd1_sSplit = 44, 45, 46
	sd1_sSubID, sd1_sQH            = 47, 48
	sd1_sSelStride, sd1_sNumSplits = 49, 50
	sd1_sSealedEnd, sd1_sWidth     = 51, 52
	sd1_sSelBase, sd1_sSplitStart  = 53, 54
	sd1_sSplitEnd, sd1_sSlotIdx    = 55, 56
	sd1_sTileBase, sd1_sTileCnt    = 57, 58
	sd1_sJ, sd1_sSlot              = 59, 60
	sd1_sEffPage, sd1_sCellHead    = 61, 62
	sd1_sRecBase                   = 63
	sd1_sLog2E, sd1_sInvSqrt256    = 70, 71
	sd1_sNegHuge                   = 72
	sd1_sPermX4Lo, sd1_sPermX4Hi   = 73, 74
	sd1_sPermX8Lo, sd1_sPermX8Hi   = 75, 76
	sd1_sSaveExec                  = 77
	sd1_sTmp0, sd1_sTmp1           = 78, 79
	sd1_sTmp2                      = 80
	sd1_sHasP2S, sd1_sHasSys       = 82, 83
	sd1_sHBase, sd1_sNegEight      = 86, 89
	sd1_sRawChunk, sd1_sChunk      = 90, 91

	sd1_vLid, sd1_vLane  = 0, 1
	sd1_vMax, sd1_vSum   = 2, 3
	sd1_vAcc0, sd1_vQ0   = 4, 12
	sd1_vPK0, sd1_vPV0   = 20, 24
	sd1_vT0, sd1_vT1     = 28, 29
	sd1_vT2, sd1_vT3     = 30, 31
	sd1_vMW, sd1_vWCur   = 32, 33
	sd1_vWNxt, sd1_vLInH = 34, 35
	sd1_vSmDst, sd1_vOff = 36, 37
	sd1_vF0, sd1_vF1     = 38, 39
	sd1_vH0, sd1_vH1     = 40, 41
	sd1_vDot, sd1_vAlpha = 42, 43
	sd1_vP, sd1_vNewM    = 44, 45
	sd1_vSc, sd1_vSmBase = 46, 47
)

type sd1DecodeArgs struct {
	sCodeLo, sScLo uint32
	bits           int
	muWordOff      uint32
	muScByteOff    int32
	ldsDst         uint16
}

func emitSD1CBAddr(a *rdna4.Asm, vAddr, k uint32, bits int) {
	if bits == 4 {
		bitOff := k * 4
		switch {
		case bitOff == 0:
			a.VAndB32Lit(vAddr, 1023, sd1_vWCur)
		case bitOff <= 22:
			a.VLshrrevB32(vAddr, rdna4.SImm(bitOff), sd1_vWCur)
			a.VAndB32Lit(vAddr, 1023, vAddr)
		default:
			a.VLshrrevB32(vAddr, rdna4.SImm(bitOff), sd1_vWCur)
			a.VLshlOrB32(vAddr, rdna4.VReg(sd1_vWNxt), rdna4.SImm(32-bitOff), rdna4.VReg(vAddr))
			a.VAndB32Lit(vAddr, 1023, vAddr)
		}
	} else {
		bitOff := k * 2
		if bitOff == 0 {
			a.VAndB32Lit(vAddr, 1023, sd1_vWCur)
		} else {
			a.VLshrrevB32(vAddr, rdna4.SImm(bitOff), sd1_vWCur)
			a.VAndB32Lit(vAddr, 1023, vAddr)
		}
	}
	a.VLshlrevB32(vAddr, rdna4.SImm(2), vAddr)
}

func emitSD1MuTerm(a *rdna4.Asm, vDst, k uint32) {
	muBitOff := k * 4
	if muBitOff == 0 {
		a.VAndB32(vDst, rdna4.SImm(0xF), sd1_vMW)
	} else {
		a.VLshrrevB32(vDst, rdna4.SImm(muBitOff), sd1_vMW)
		a.VAndB32(vDst, rdna4.SImm(0xF), vDst)
	}
	a.VCvtF32U32(vDst, rdna4.VReg(vDst))
	a.VSubF32Mod(vDst, rdna4.VReg(vDst), sd1_sNegEight, 0)
	a.VMulF32(vDst, sd1_sTmp2, vDst)
}

func emitSD1DecodeSide(a *rdna4.Asm, p sd1DecodeArgs) {
	a.SLshlB32(sd1_sTmp0, sd1_sCellHead, rdna4.SImm(2))
	a.VMovB32(sd1_vOff, sd1_sTmp0)
	a.GlobalLoadB32(sd1_vT0, sd1_vOff, p.sScLo, 0)
	a.SLshlB32(sd1_sTmp1, sd1_sRecBase, rdna4.SImm(2))
	a.VMovB32(sd1_vOff, sd1_sTmp1)
	a.GlobalLoadB32(sd1_vT1, sd1_vOff, sd1_sMeanLo, p.muScByteOff)
	a.VLshlAddU32(sd1_vOff, rdna4.VReg(sd1_vLane), rdna4.SImm(2), sd1_sTmp1)
	a.GlobalLoadB32(sd1_vMW, sd1_vOff, sd1_sMeanLo, int32(p.muWordOff*4))

	nWords := uint32(4 * p.bits)
	a.SMulI32Lit(sd1_sHBase, sd1_sCellHead, nWords*2)
	a.VLshrrevB32(sd1_vT2, rdna4.SImm(4), sd1_vLane)
	a.VMulLoU32(sd1_vT3, rdna4.VReg(sd1_vT2), rdna4.SImm(nWords))
	a.VAddNcU32(sd1_vT3, sd1_sHBase, sd1_vT3)
	if p.bits == 4 {
		a.VAddNcU32(sd1_vOff, rdna4.VReg(sd1_vT3), sd1_vLInH)
		a.VLshlrevB32(sd1_vOff, rdna4.SImm(2), sd1_vOff)
		a.GlobalLoadB32(sd1_vWCur, sd1_vOff, p.sCodeLo, 0)
		a.VAddNcU32(sd1_vOff, rdna4.SImm(1), sd1_vLInH)
		a.VAndB32(sd1_vOff, rdna4.SImm(15), sd1_vOff)
		a.VAddNcU32(sd1_vOff, rdna4.VReg(sd1_vT3), sd1_vOff)
		a.VLshlrevB32(sd1_vOff, rdna4.SImm(2), sd1_vOff)
		a.GlobalLoadB32(sd1_vWNxt, sd1_vOff, p.sCodeLo, 0)
	} else {
		a.VLshrrevB32(sd1_vT2, rdna4.SImm(1), sd1_vLInH)
		a.VAddNcU32(sd1_vOff, rdna4.VReg(sd1_vT3), sd1_vT2)
		a.VLshlrevB32(sd1_vOff, rdna4.SImm(2), sd1_vOff)
		a.GlobalLoadB32(sd1_vWCur, sd1_vOff, p.sCodeLo, 0)
		a.VAddNcU32(sd1_vOff, rdna4.SImm(1), sd1_vT2)
		a.VAndB32(sd1_vOff, rdna4.SImm(7), sd1_vOff)
		a.VAddNcU32(sd1_vOff, rdna4.VReg(sd1_vT3), sd1_vOff)
		a.VLshlrevB32(sd1_vOff, rdna4.SImm(2), sd1_vOff)
		a.GlobalLoadB32(sd1_vWNxt, sd1_vOff, p.sCodeLo, 0)
	}
	a.SWaitLoadCnt(0)

	a.VCvtF32F16E64(sd1_vT2, rdna4.VReg(sd1_vT0), false)
	a.VCvtF32F16E64(sd1_vT3, rdna4.VReg(sd1_vT0), true)
	a.VCmpLeU32(rdna4.SImm(16), sd1_vLane)
	a.VCndMaskB32E64(sd1_vSc, rdna4.VReg(sd1_vT2), rdna4.VReg(sd1_vT3), rdna4.RegVccLo)
	a.VReadFirstLaneB32(sd1_sTmp2, sd1_vT1)

	if p.bits == 2 {
		a.VLshrrevB32(sd1_vT2, rdna4.SImm(16), sd1_vWCur)
		a.VLshlOrB32(sd1_vT2, rdna4.VReg(sd1_vWNxt), rdna4.SImm(16), rdna4.VReg(sd1_vT2))
		a.VAndB32(sd1_vT3, rdna4.SImm(1), sd1_vLInH)
		a.VCmpNeU32(rdna4.SImm(0), sd1_vT3)
		a.VCndMaskB32E64(sd1_vWCur, rdna4.VReg(sd1_vWCur), rdna4.VReg(sd1_vT2), rdna4.RegVccLo)
	}
	vOutBase := uint32(sd1_vPK0)
	if p.ldsDst == sd1_ldsV {
		vOutBase = uint32(sd1_vPV0)
	}
	for pair := range uint32(4) {
		k0, k1 := pair*2, pair*2+1
		emitSD1CBAddr(a, sd1_vT2, k0, p.bits)
		emitSD1CBAddr(a, sd1_vT3, k1, p.bits)
		a.SClause(1)
		a.DSLoadB32(sd1_vF0, sd1_vT2, sd1_ldsCB)
		a.DSLoadB32(sd1_vF1, sd1_vT3, sd1_ldsCB)
		emitSD1MuTerm(a, sd1_vT2, k0)
		emitSD1MuTerm(a, sd1_vT3, k1)
		a.SWaitDSCnt(0)
		a.VFmaF32(sd1_vF0, rdna4.VReg(sd1_vF0), rdna4.VReg(sd1_vSc), rdna4.VReg(sd1_vT2))
		a.VFmaF32(sd1_vF1, rdna4.VReg(sd1_vF1), rdna4.VReg(sd1_vSc), rdna4.VReg(sd1_vT3))
		a.VCvtF16F32E64(sd1_vH0, rdna4.VReg(sd1_vF0))
		a.VCvtF16F32E64(sd1_vH1, rdna4.VReg(sd1_vF1))
		a.VPackB32F16(vOutBase+pair, rdna4.VReg(sd1_vH0), rdna4.VReg(sd1_vH1))
	}
	a.DSStoreB128(sd1_vSmDst, vOutBase, p.ldsDst)
}

func emitSD1Setup(a *rdna4.Asm) {
	a.VMovB32(sd1_vLid, rdna4.VReg(0))
	a.VAndB32(sd1_vLane, rdna4.SImm(31), sd1_vLid)
	a.VLshrrevB32(sd1_vT0, rdna4.SImm(5), sd1_vLid)
	a.VReadFirstLaneB32(sd1_sSubID, sd1_vT0)
	a.SMovB32(sd1_sKvh, rdna4.RegTTmp9)
	a.SAndB32Lit(sd1_sTok, rdna4.RegTTmp7, 0xFFFF)
	a.SLshrB32(sd1_sSplit, rdna4.RegTTmp7, rdna4.SImm(16))

	a.SLoadB512(sd1_sQFullLo, 0, 0x00)
	a.SLoadB512(sd1_sP2SLo, 0, 0x40)
	a.SWaitKMCnt(0)

	a.SAndB32Lit(sd1_sSelStride, sd1_sStrideAndSplit, 0xFFFF)
	a.SLshrB32(sd1_sNumSplits, sd1_sStrideAndSplit, rdna4.SImm(16))
	a.SAndB32Lit(sd1_sNumSplits, sd1_sNumSplits, 0xFF)
	a.SMovB32Lit(sd1_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sd1_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sd1_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sd1_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sd1_sLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(sd1_sInvSqrt256, math.Float32bits(1.0/16.0))
	a.SMovB32Lit(sd1_sNegHuge, math.Float32bits(-1e30))
	a.SMovB32Lit(sd1_sNegEight, math.Float32bits(8.0))

	a.SMulI32(sd1_sQH, sd1_sKvh, rdna4.SImm(12))
	a.SAddCoU32(sd1_sQH, sd1_sQH, sd1_sSubID)
	a.SMulI32(sd1_sSlotIdx, sd1_sTok, rdna4.SImm(24))
	a.SAddCoU32(sd1_sSlotIdx, sd1_sSlotIdx, sd1_sQH)
	a.SMulI32(sd1_sSlotIdx, sd1_sSlotIdx, sd1_sNumSplits)
	a.SAddCoU32(sd1_sSlotIdx, sd1_sSlotIdx, sd1_sSplit)

	a.VMovB32(sd1_vMax, sd1_sNegHuge)
	a.VMovB32(sd1_vSum, rdna4.SImm(0))
	for j := range uint32(8) {
		a.VMovB32(sd1_vAcc0+j, rdna4.SImm(0))
	}

	a.SMovB32(sd1_sSealedEnd, sd1_sSealedEndPC)
	a.SOrB32(sd1_sTmp0, sd1_sSealPtrLo, sd1_sSealPtrHi)
	a.SCmpLgU32(sd1_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("no_sealed_ptr")
	a.VMovB32(sd1_vOff, rdna4.SImm(0))
	a.GlobalLoadB32(sd1_vT0, sd1_vOff, sd1_sSealPtrLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sd1_sSealedEnd, sd1_vT0)
	a.Label("no_sealed_ptr")

	a.SLshlB32(sd1_sTmp0, sd1_sTok, rdna4.SImm(2))
	a.VMovB32(sd1_vOff, sd1_sTmp0)
	a.GlobalLoadB32(sd1_vT0, sd1_vOff, sd1_sWidthsLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sd1_sWidth, sd1_vT0)
	a.SMulI32(sd1_sSelBase, sd1_sTok, sd1_sSelStride)

	a.SAddCoU32(sd1_sTmp0, sd1_sWidth, sd1_sNumSplits)
	a.SSubCoU32(sd1_sTmp0, sd1_sTmp0, rdna4.SImm(1))
	a.VMovB32(sd1_vT0, sd1_sTmp0)
	a.VMovB32(sd1_vT1, sd1_sNumSplits)
	a.VCvtF32U32(sd1_vT0, rdna4.VReg(sd1_vT0))
	a.VCvtF32U32(sd1_vT1, rdna4.VReg(sd1_vT1))
	a.VRcpF32(sd1_vT1, rdna4.VReg(sd1_vT1))
	a.VMulF32(sd1_vT0, rdna4.VReg(sd1_vT0), sd1_vT1)
	a.VCvtU32F32(sd1_vT0, rdna4.VReg(sd1_vT0))
	a.VReadFirstLaneB32(sd1_sRawChunk, sd1_vT0)
	a.Label("div_dec")
	a.SMulI32(sd1_sTmp1, sd1_sRawChunk, sd1_sNumSplits)
	a.SCmpGtU32(sd1_sTmp1, sd1_sTmp0)
	a.SCBranchSCC0("div_inc")
	a.SSubCoU32(sd1_sRawChunk, sd1_sRawChunk, rdna4.SImm(1))
	a.SBranch("div_dec")
	a.Label("div_inc")
	a.SAddCoU32(sd1_sTmp2, sd1_sRawChunk, rdna4.SImm(1))
	a.SMulI32(sd1_sTmp1, sd1_sTmp2, sd1_sNumSplits)
	a.SCmpLeU32(sd1_sTmp1, sd1_sTmp0)
	a.SCBranchSCC0("div_done")
	a.SAddCoU32(sd1_sRawChunk, sd1_sRawChunk, rdna4.SImm(1))
	a.SBranch("div_inc")
	a.Label("div_done")

	a.SAddCoU32(sd1_sChunk, sd1_sRawChunk, rdna4.SImm(3))
	a.SAndB32Lit(sd1_sChunk, sd1_sChunk, ^uint32(3))
	a.SMulI32(sd1_sSplitStart, sd1_sSplit, sd1_sChunk)
	a.SCmpLtU32(sd1_sSplitStart, sd1_sWidth)
	a.SCBranchSCC0("epilogue")
	a.SAddCoU32(sd1_sSplitEnd, sd1_sSplitStart, sd1_sChunk)
	a.SCmpLtU32(sd1_sWidth, sd1_sSplitEnd)
	a.SCSelectB32(sd1_sSplitEnd, sd1_sWidth, sd1_sSplitEnd)

	a.SOrB32(sd1_sTmp0, sd1_sP2SLo, sd1_sP2SHi)
	a.SCmpLgU32(sd1_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sd1_sHasP2S, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(sd1_sTmp0, sd1_sSysDirLo, sd1_sSysDirHi)
	a.SCmpLgU32(sd1_sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sd1_sHasSys, rdna4.SImm(1), rdna4.SImm(0))
}

func emitSD1ResolveAndLoadTile(a *rdna4.Asm, kBits, vBits int) {
	a.SAddCoU32(sd1_sTmp0, sd1_sTileBase, sd1_sSubID)
	a.SCmpLtU32(sd1_sTmp0, sd1_sSplitEnd)
	a.SCBranchSCC0("after_decode")
	a.SAddCoU32(sd1_sTmp0, sd1_sSelBase, sd1_sTmp0)
	a.SLshlB32(sd1_sTmp0, sd1_sTmp0, rdna4.SImm(2))
	a.VMovB32(sd1_vOff, sd1_sTmp0)
	a.GlobalLoadB32(sd1_vT0, sd1_vOff, sd1_sSelLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sd1_sSlot, sd1_vT0)

	a.SCmpLtU32Lit(sd1_sSlot, 128)
	a.SCBranchSCC0("not_sink")
	a.SLshlB32(sd1_sTmp0, sd1_sSlot, rdna4.SImm(1))
	a.SAddCoU32(sd1_sTmp0, sd1_sTmp0, sd1_sKvh)
	a.SLshlB32(sd1_sTmp0, sd1_sTmp0, rdna4.SImm(10))
	a.VLshlrevB32(sd1_vOff, rdna4.SImm(4), sd1_vLane)
	a.VAddNcU32(sd1_vOff, sd1_sTmp0, sd1_vOff)
	a.SClause(1)
	a.GlobalLoadB128(sd1_vPK0, sd1_vOff, sd1_sSinkLo, 0)
	a.GlobalLoadB128(sd1_vPV0, sd1_vOff, sd1_sSinkLo, 32*16)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(sd1_vSmDst, sd1_vPK0, sd1_ldsK)
	a.DSStoreB128(sd1_vSmDst, sd1_vPV0, sd1_ldsV)
	a.SBranch("after_decode")

	a.Label("not_sink")
	a.SCmpGeU32(sd1_sSlot, sd1_sSealedEnd)
	a.SCBranchSCC0("is_sealed")
	a.SAndB32Lit(sd1_sTmp0, sd1_sSlot, 511)
	a.SLshlB32(sd1_sTmp0, sd1_sTmp0, rdna4.SImm(1))
	a.SAddCoU32(sd1_sTmp0, sd1_sTmp0, sd1_sKvh)
	a.SLshlB32(sd1_sTmp0, sd1_sTmp0, rdna4.SImm(10))
	a.VLshlrevB32(sd1_vOff, rdna4.SImm(4), sd1_vLane)
	a.VAddNcU32(sd1_vOff, sd1_sTmp0, sd1_vOff)
	a.SClause(1)
	a.GlobalLoadB128(sd1_vPK0, sd1_vOff, sd1_sWinLo, 0)
	a.GlobalLoadB128(sd1_vPV0, sd1_vOff, sd1_sWinLo, 32*16)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(sd1_vSmDst, sd1_vPK0, sd1_ldsK)
	a.DSStoreB128(sd1_vSmDst, sd1_vPV0, sd1_ldsV)
	a.SBranch("after_decode")

	a.Label("is_sealed")
	a.SLshrB32(sd1_sEffPage, sd1_sSlot, rdna4.SImm(2))
	a.SMovB32(sd1_sEffKLo, sd1_sKCacheLo)
	a.SMovB32(sd1_sEffKHi, sd1_sKCacheHi)
	a.SMovB32(sd1_sEffVLo, sd1_sVCacheLo)
	a.SMovB32(sd1_sEffVHi, sd1_sVCacheHi)
	a.SMovB32(sd1_sEffKScLo, sd1_sKScLo)
	a.SMovB32(sd1_sEffKScHi, sd1_sKScHi)
	a.SMovB32(sd1_sEffVScLo, sd1_sVScLo)
	a.SMovB32(sd1_sEffVScHi, sd1_sVScHi)

	a.SCmpLgU32(sd1_sHasP2S, rdna4.SImm(0))
	a.SCBranchSCC0("p2s_done")
	a.SLshlB32(sd1_sTmp0, sd1_sEffPage, rdna4.SImm(2))
	a.VMovB32(sd1_vOff, sd1_sTmp0)
	a.GlobalLoadB32(sd1_vT0, sd1_vOff, sd1_sP2SLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sd1_sTmp1, sd1_vT0)
	a.SMovB32Lit(sd1_sTmp2, 0xFFFFFFFF)
	a.SCmpEqU32(sd1_sTmp1, sd1_sTmp2)
	a.SCBranchSCC0("p2s_vram")
	a.SCmpLgU32(sd1_sHasSys, rdna4.SImm(0))
	a.SCBranchSCC0("p2s_vram")
	a.SLshrB32(sd1_sTmp0, sd1_sEffPage, rdna4.SImm(KVSysSegShift))
	a.SLshlB32(sd1_sTmp0, sd1_sTmp0, rdna4.SImm(5))
	a.SAndB32Lit(sd1_sEffPage, sd1_sEffPage, KVSysSegMask)
	a.VMovB32(sd1_vOff, sd1_sTmp0)
	a.SClause(1)
	a.GlobalLoadB128(sd1_vPK0, sd1_vOff, sd1_sSysDirLo, 0)
	a.GlobalLoadB128(sd1_vPV0, sd1_vOff, sd1_sSysDirLo, 16)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sd1_sEffKLo, sd1_vPK0+0)
	a.VReadFirstLaneB32(sd1_sEffKHi, sd1_vPK0+1)
	a.VReadFirstLaneB32(sd1_sEffVLo, sd1_vPK0+2)
	a.VReadFirstLaneB32(sd1_sEffVHi, sd1_vPK0+3)
	a.VReadFirstLaneB32(sd1_sEffKScLo, sd1_vPV0+0)
	a.VReadFirstLaneB32(sd1_sEffKScHi, sd1_vPV0+1)
	a.VReadFirstLaneB32(sd1_sEffVScLo, sd1_vPV0+2)
	a.VReadFirstLaneB32(sd1_sEffVScHi, sd1_vPV0+3)
	a.SBranch("p2s_done")
	a.Label("p2s_vram")
	a.SMovB32(sd1_sEffPage, sd1_sTmp1)
	a.Label("p2s_done")

	a.SLshlB32(sd1_sCellHead, sd1_sEffPage, rdna4.SImm(1))
	a.SAddCoU32(sd1_sCellHead, sd1_sCellHead, sd1_sKvh)
	a.SLshlB32(sd1_sCellHead, sd1_sCellHead, rdna4.SImm(2))
	a.SAndB32(sd1_sTmp0, sd1_sSlot, rdna4.SImm(3))
	a.SOrB32(sd1_sCellHead, sd1_sCellHead, sd1_sTmp0)
	a.SLshrB32(sd1_sRecBase, sd1_sSlot, rdna4.SImm(4))
	a.SLshlB32(sd1_sRecBase, sd1_sRecBase, rdna4.SImm(1))
	a.SAddCoU32(sd1_sRecBase, sd1_sRecBase, sd1_sKvh)
	a.SMulI32Lit(sd1_sRecBase, sd1_sRecBase, SealKVMeanU32PerH)

	emitSD1DecodeSide(a, sd1DecodeArgs{sd1_sEffKLo, sd1_sEffKScLo, kBits, 0, 64 * 4, sd1_ldsK})
	emitSD1DecodeSide(a, sd1DecodeArgs{sd1_sEffVLo, sd1_sEffVScLo, vBits, 32, 65 * 4, sd1_ldsV})
}

func emitSD1PrologueAndTileAttn(a *rdna4.Asm, kBits, vBits int) {
	a.SCmpLtU32(sd1_sSubID, rdna4.SImm(8))
	a.SCBranchSCC0("cb_skip")
	a.VLshlrevB32(sd1_vOff, rdna4.SImm(4), sd1_vLid)
	a.GlobalLoadB128(sd1_vPK0, sd1_vOff, sd1_sCBLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(sd1_vOff, sd1_vPK0, sd1_ldsCB)
	a.Label("cb_skip")

	a.SMulI32Lit(sd1_sTmp0, sd1_sTok, 24*128)
	a.SLshlB32(sd1_sTmp1, sd1_sQH, rdna4.SImm(7))
	a.SAddCoU32(sd1_sTmp0, sd1_sTmp0, sd1_sTmp1)
	a.SLshlB32(sd1_sTmp0, sd1_sTmp0, rdna4.SImm(4))
	a.VLshlrevB32(sd1_vOff, rdna4.SImm(5), sd1_vLane)
	a.VAddNcU32(sd1_vOff, sd1_sTmp0, sd1_vOff)
	a.SClause(1)
	a.GlobalLoadB128(sd1_vQ0+0, sd1_vOff, sd1_sQFullLo, 0)
	a.GlobalLoadB128(sd1_vQ0+4, sd1_vOff, sd1_sQFullLo, 16)
	a.SWaitLoadCntDSCnt(0, 0)
	a.SBarrier()

	a.VLshrrevB32(sd1_vT0, rdna4.SImm(4), sd1_vLane)
	a.VReadFirstLaneB32(sd1_sTmp0, sd1_vT0)
	a.VAndB32(sd1_vLInH, rdna4.SImm(15), sd1_vLid)
	a.SLshlB32(sd1_sTmp0, sd1_sSubID, rdna4.SImm(9))
	a.VLshlrevB32(sd1_vSmDst, rdna4.SImm(4), sd1_vLane)
	a.VAddNcU32(sd1_vSmDst, sd1_sTmp0, sd1_vSmDst)
	a.VLshlrevB32(sd1_vSmBase, rdna4.SImm(4), sd1_vLane)

	a.SMovB32(sd1_sTileBase, sd1_sSplitStart)
	a.Label("tile_loop")
	a.SCmpLtU32(sd1_sTileBase, sd1_sSplitEnd)
	a.SCBranchSCC0("tile_loop_done")
	emitSD1ResolveAndLoadTile(a, kBits, vBits)
	a.Label("after_decode")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

// BuildQSAAttentionSealKVGQASplitKVStage1RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201)
// Wave32 kernel for QSAAttentionSealKVGQASplitKVStage1 (12:1 GQA-grouped Split-KV FlashDecoding).
func BuildQSAAttentionSealKVGQASplitKVStage1RawSpec(kBits, vBits int) rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitSD1Setup(a)
	emitSD1PrologueAndTileAttn(a, kBits, vBits)

	a.SSubCoU32(sd1_sTileCnt, sd1_sSplitEnd, sd1_sTileBase)
	a.SCmpLtU32(sd1_sTileCnt, rdna4.SImm(12))
	a.SCSelectB32(sd1_sTileCnt, sd1_sTileCnt, rdna4.SImm(12))
	a.SMovB32(sd1_sJ, rdna4.SImm(0))
	a.Label("inner_j_loop")
	a.SCmpLtU32(sd1_sJ, sd1_sTileCnt)
	a.SCBranchSCC0("inner_j_done")
	a.SLshlB32(sd1_sTmp0, sd1_sJ, rdna4.SImm(9))
	a.VAddNcU32(sd1_vOff, sd1_sTmp0, sd1_vSmBase)
	a.SClause(1)
	a.DSLoadB128(sd1_vPK0, sd1_vOff, sd1_ldsK)
	a.DSLoadB128(sd1_vPV0, sd1_vOff, sd1_ldsV)
	a.SWaitDSCnt(0)

	a.VMovB32(sd1_vDot, rdna4.SImm(0))
	for pair := range uint32(4) {
		a.VFmaMixF32Lo16(sd1_vDot, rdna4.VReg(sd1_vPK0+pair), rdna4.VReg(sd1_vQ0+pair*2), rdna4.VReg(sd1_vDot))
		a.VFmaMixF32Hi16(sd1_vDot, rdna4.VReg(sd1_vPK0+pair), rdna4.VReg(sd1_vQ0+pair*2+1), rdna4.VReg(sd1_vDot))
	}
	emitWave32SumF32(a, sd1_vDot, sd1_vT0, wave32PermRegs{sd1_sPermX4Lo, sd1_sPermX4Hi, sd1_sPermX8Lo, sd1_sPermX8Hi})
	a.VMulF32(sd1_vDot, sd1_sInvSqrt256, sd1_vDot)
	a.VMaxNumF32(sd1_vNewM, rdna4.VReg(sd1_vMax), sd1_vDot)
	a.VSubF32(sd1_vAlpha, rdna4.VReg(sd1_vMax), sd1_vNewM)
	a.VSubF32(sd1_vP, rdna4.VReg(sd1_vDot), sd1_vNewM)
	a.VDualMulF32(sd1_vAlpha, sd1_sLog2E, sd1_vAlpha, sd1_vP, sd1_sLog2E, sd1_vP)
	a.VExpF32(sd1_vAlpha, rdna4.VReg(sd1_vAlpha))
	a.VExpF32(sd1_vP, rdna4.VReg(sd1_vP))
	a.VMovB32(sd1_vMax, rdna4.VReg(sd1_vNewM))
	a.VFmaF32(sd1_vSum, rdna4.VReg(sd1_vSum), rdna4.VReg(sd1_vAlpha), rdna4.VReg(sd1_vP))
	for pair := range uint32(4) {
		a.VDualMulF32(sd1_vAcc0+pair*2, rdna4.VReg(sd1_vAcc0+pair*2), sd1_vAlpha, sd1_vAcc0+pair*2+1, rdna4.VReg(sd1_vAcc0+pair*2+1), sd1_vAlpha)
	}
	for pair := range uint32(4) {
		a.VFmaMixF32Lo16(sd1_vAcc0+pair*2, rdna4.VReg(sd1_vPV0+pair), rdna4.VReg(sd1_vP), rdna4.VReg(sd1_vAcc0+pair*2))
		a.VFmaMixF32Hi16(sd1_vAcc0+pair*2+1, rdna4.VReg(sd1_vPV0+pair), rdna4.VReg(sd1_vP), rdna4.VReg(sd1_vAcc0+pair*2+1))
	}
	a.SAddCoU32(sd1_sJ, sd1_sJ, rdna4.SImm(1))
	a.SBranch("inner_j_loop")
	a.Label("inner_j_done")
	a.SBarrier()
	a.SAddCoU32(sd1_sTileBase, sd1_sTileBase, rdna4.SImm(12))
	a.SBranch("tile_loop")
	a.Label("tile_loop_done")

	a.SMulI32Lit(sd1_sTmp0, sd1_sSlotIdx, 65*16)
	a.VLshlrevB32(sd1_vOff, rdna4.SImm(5), sd1_vLane)
	a.VAddNcU32(sd1_vOff, sd1_sTmp0, sd1_vOff)
	a.SClause(1)
	a.GlobalStoreB128(sd1_vOff, sd1_vAcc0+0, sd1_sPartLo, 0)
	a.GlobalStoreB128(sd1_vOff, sd1_vAcc0+4, sd1_sPartLo, 16)

	a.Label("epilogue")
	a.VCmpEqU32(rdna4.SImm(0), sd1_vLane)
	a.SAndSaveExecB32(sd1_sSaveExec, rdna4.RegVccLo)
	a.SMulI32Lit(sd1_sTmp0, sd1_sSlotIdx, QSAAttentionSplitPartStrideF32*4)
	a.VMovB32(sd1_vOff, sd1_sTmp0)
	a.VMovB32(sd1_vPK0+0, rdna4.VReg(sd1_vMax))
	a.VMovB32(sd1_vPK0+1, rdna4.VReg(sd1_vSum))
	a.GlobalStoreB64(sd1_vOff, sd1_vPK0, sd1_sPartLo, 256*4)
	a.SMovB32(rdna4.RegExecLo, sd1_sSaveExec)
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSAAttentionSealKVGQASplitKVStage1RawSpec(%d,%d): %v", kBits, vBits, err))
	}
	spec := rdna4.KernelSpec{
		Name:        fmt.Sprintf("qsa_attn_sealkv_splitkv_s1_k%dv%d", kBits, vBits),
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   96,
		LDSBytes:    sd1_ldsSize,
		MaxWGSize:   384,
		KernargSize: 128,
		EnableWGIdY: true,
		EnableWGIdZ: true,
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
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 8, Kind: 1},
			{Offset: 0x78, Size: 4, Kind: 2},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_attn_sealkv_splitkv_s1_k%dv%d): %v", kBits, vBits, err))
	}
	return spec
}

const (
	sd2_sPartLo, sd2_sPartHi     = 4, 5
	sd2_sQFullLo, sd2_sQFullHi   = 6, 7
	sd2_sOutLo, sd2_sOutHi       = 8, 9
	sd2_sNumSplits               = 10
	sd2_sQH, sd2_sTok            = 12, 13
	sd2_sHeadBase, sd2_sS        = 14, 15
	sd2_sWs                      = 16
	sd2_sPermX4Lo, sd2_sPermX4Hi = 17, 18
	sd2_sPermX8Lo, sd2_sPermX8Hi = 19, 20
	sd2_sIdentLo, sd2_sIdentHi   = 21, 22
	sd2_sLog2E, sd2_sNegHuge     = 23, 24
	sd2_sInv16, sd2_sSaveExec    = 25, 26
	sd2_sTmp0                    = 27
	sd2_sIsHiMask                = 29
	sd2_sGateBase, sd2_sOutBase  = 30, 31
	sd2_sSignMask                = 32

	sd2_vLane, sd2_vAcc0 = 0, 4
	sd2_vTmp0, sd2_vMVal = 12, 20
	sd2_vLVal, sd2_vMMax = 21, 22
	sd2_vWVal, sd2_vTotL = 23, 24
	sd2_vInvL, sd2_vWOut = 25, 26
	sd2_vOff             = 27
	sd2_vT0, sd2_vT1     = 28, 29
	sd2_vT2, sd2_vT3     = 30, 31
)

func emitSD2InvRHT(a *rdna4.Asm) {
	for j := range uint32(8) {
		a.SMovB32Lit(sd2_sSignMask, sealSignMask[j])
		a.VMovB32(sd2_vT0, sd2_sSignMask)
		a.VLshrrevB32(sd2_vT0, rdna4.VReg(sd2_vLane), sd2_vT0)
		a.VAndB32(sd2_vT0, rdna4.SImm(1), sd2_vT0)
		a.VLshlrevB32(sd2_vT0, rdna4.SImm(31), sd2_vT0)
		a.VXorB32(sd2_vAcc0+j, rdna4.VReg(sd2_vT0), sd2_vAcc0+j)
	}
	for b := range uint32(5) {
		mask := uint32(1) << b
		a.VAndB32(sd2_vT0, rdna4.SImm(mask), sd2_vLane)
		a.VCmpNeU32(rdna4.SImm(0), sd2_vT0)
		a.SMovB32(sd2_sIsHiMask, rdna4.RegVccLo)
		for j := range uint32(8) {
			switch b {
			case 0:
				a.VMovB32DPP(sd2_vTmp0+j, sd2_vAcc0+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
			case 1:
				a.VMovB32DPP(sd2_vTmp0+j, sd2_vAcc0+j, rdna4.DPPQuadPerm(2, 3, 0, 1))
			case 2:
				a.VPermLane16B32(sd2_vTmp0+j, sd2_vAcc0+j, sd2_sPermX4Lo, sd2_sPermX4Hi)
			case 3:
				a.VPermLane16B32(sd2_vTmp0+j, sd2_vAcc0+j, sd2_sPermX8Lo, sd2_sPermX8Hi)
			case 4:
				a.VPermLaneX16B32(sd2_vTmp0+j, sd2_vAcc0+j, sd2_sIdentLo, sd2_sIdentHi)
			}
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualAddSubF32(sd2_vT0, rdna4.VReg(sd2_vTmp0+j), sd2_vAcc0+j, sd2_vT1, rdna4.VReg(sd2_vTmp0+j), sd2_vAcc0+j)
			a.VDualAddSubF32(sd2_vT2, rdna4.VReg(sd2_vTmp0+j+1), sd2_vAcc0+j+1, sd2_vT3, rdna4.VReg(sd2_vTmp0+j+1), sd2_vAcc0+j+1)
			a.VCndMaskB32E64(sd2_vAcc0+j, rdna4.VReg(sd2_vT0), rdna4.VReg(sd2_vT1), sd2_sIsHiMask)
			a.VCndMaskB32E64(sd2_vAcc0+j+1, rdna4.VReg(sd2_vT2), rdna4.VReg(sd2_vT3), sd2_sIsHiMask)
		}
	}
	for _, step := range []uint32{1, 2, 4} {
		switch step {
		case 1:
			for j := uint32(0); j < 8; j += 2 {
				a.VDualAddSubF32(sd2_vTmp0+j, rdna4.VReg(sd2_vAcc0+j), sd2_vAcc0+j+1, sd2_vTmp0+j+1, rdna4.VReg(sd2_vAcc0+j), sd2_vAcc0+j+1)
			}
		case 2:
			for _, base := range []uint32{0, 4} {
				a.VDualAddF32(sd2_vTmp0+base+0, rdna4.VReg(sd2_vAcc0+base+0), sd2_vAcc0+base+2, sd2_vTmp0+base+1, rdna4.VReg(sd2_vAcc0+base+1), sd2_vAcc0+base+3)
				a.VDualSubF32(sd2_vTmp0+base+2, rdna4.VReg(sd2_vAcc0+base+0), sd2_vAcc0+base+2, sd2_vTmp0+base+3, rdna4.VReg(sd2_vAcc0+base+1), sd2_vAcc0+base+3)
			}
		case 4:
			for j := uint32(0); j < 4; j += 2 {
				a.VDualAddF32(sd2_vTmp0+j, rdna4.VReg(sd2_vAcc0+j), sd2_vAcc0+j+4, sd2_vTmp0+j+1, rdna4.VReg(sd2_vAcc0+j+1), sd2_vAcc0+j+5)
				a.VDualSubF32(sd2_vTmp0+j+4, rdna4.VReg(sd2_vAcc0+j), sd2_vAcc0+j+4, sd2_vTmp0+j+5, rdna4.VReg(sd2_vAcc0+j+1), sd2_vAcc0+j+5)
			}
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualMovB32(sd2_vAcc0+j, rdna4.VReg(sd2_vTmp0+j), sd2_vAcc0+j+1, rdna4.VReg(sd2_vTmp0+j+1))
		}
	}
}

func emitSD2Prologue(a *rdna4.Asm) {
	a.VMovB32(sd2_vLane, rdna4.VReg(0))
	a.SMovB32(sd2_sQH, rdna4.RegTTmp9)
	a.SAndB32Lit(sd2_sTok, rdna4.RegTTmp7, 0xFFFF)
	a.SLoadB256(sd2_sPartLo, 0, 0x00)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(sd2_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sd2_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sd2_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sd2_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sd2_sIdentLo, 0x76543210)
	a.SMovB32Lit(sd2_sIdentHi, 0xFEDCBA98)
	a.SMovB32Lit(sd2_sLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(sd2_sNegHuge, math.Float32bits(-1e30))
	a.SMovB32Lit(sd2_sInv16, math.Float32bits(1.0/16.0))

	a.SMulI32(sd2_sHeadBase, sd2_sTok, rdna4.SImm(24))
	a.SAddCoU32(sd2_sHeadBase, sd2_sHeadBase, sd2_sQH)
	a.SMulI32(sd2_sHeadBase, sd2_sHeadBase, sd2_sNumSplits)
}

// BuildQSAAttentionSealKVSplitKVReduceRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201)
// Wave32 kernel for QSAAttentionSealKVSplitKVReduce (Stage 2 of SealKV Split-KV Decode Attention).
func BuildQSAAttentionSealKVSplitKVReduceRawSpec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	emitSD2Prologue(a)

	a.VCmpGtU32(sd2_sNumSplits, sd2_vLane)
	a.VCndMaskB32E64(sd2_vT0, rdna4.SImm(0), rdna4.VReg(sd2_vLane), rdna4.RegVccLo)
	a.VAddNcU32(sd2_vOff, sd2_sHeadBase, sd2_vT0)
	a.VMulLoU32Lit(sd2_vOff, rdna4.VReg(sd2_vOff), QSAAttentionSplitPartStrideF32*4)
	a.GlobalLoadB64(sd2_vMVal, sd2_vOff, sd2_sPartLo, 256*4)
	a.SWaitLoadCnt(0)

	a.VCmpGtU32(sd2_sNumSplits, sd2_vLane)
	a.VCndMaskB32E64(sd2_vMVal, sd2_sNegHuge, rdna4.VReg(sd2_vMVal), rdna4.RegVccLo)
	a.VCndMaskB32E64(sd2_vLVal, rdna4.SImm(0), rdna4.VReg(sd2_vLVal), rdna4.RegVccLo)
	a.VCmpLtF32(rdna4.SImm(0), sd2_vLVal)
	a.SMovB32(sd2_sSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(sd2_vMMax, sd2_sNegHuge, rdna4.VReg(sd2_vMVal), sd2_sSaveExec)
	emitWave32MaxF32(a, sd2_vMMax, sd2_vT0, wave32PermRegs{sd2_sPermX4Lo, sd2_sPermX4Hi, sd2_sPermX8Lo, sd2_sPermX8Hi})
	a.VSubF32(sd2_vWVal, rdna4.VReg(sd2_vMVal), sd2_vMMax)
	a.VMulF32(sd2_vWVal, sd2_sLog2E, sd2_vWVal)
	a.VExpF32(sd2_vWVal, rdna4.VReg(sd2_vWVal))
	a.VCndMaskB32E64(sd2_vWVal, rdna4.SImm(0), rdna4.VReg(sd2_vWVal), sd2_sSaveExec)
	a.VMulF32(sd2_vTotL, rdna4.VReg(sd2_vLVal), sd2_vWVal)
	emitWave32SumF32(a, sd2_vTotL, sd2_vT0, wave32PermRegs{sd2_sPermX4Lo, sd2_sPermX4Hi, sd2_sPermX8Lo, sd2_sPermX8Hi})
	emitExactFDiv32(a, exactFDivArgs{sd2_vInvL, rdna4.SFltPos1, sd2_vTotL, sd2_vT0, sd2_vT1, sd2_vT2})
	a.VCmpLtF32(rdna4.SImm(0), sd2_vTotL)
	a.VCndMaskB32E64(sd2_vInvL, rdna4.SImm(0), rdna4.VReg(sd2_vInvL), rdna4.RegVccLo)
	a.VMulF32(sd2_vWOut, rdna4.VReg(sd2_vWVal), sd2_vInvL)

	for j := range uint32(8) {
		a.VMovB32(sd2_vAcc0+j, rdna4.SImm(0))
	}
	a.SMovB32(sd2_sS, rdna4.SImm(0))
	a.Label("reduce_loop")
	a.SCmpLtU32(sd2_sS, sd2_sNumSplits)
	a.SCBranchSCC0("reduce_done")
	a.VReadLaneB32(sd2_sWs, sd2_vWOut, sd2_sS)
	a.SCmpGtI32(sd2_sWs, rdna4.SImm(0))
	a.SCBranchSCC0("reduce_next")
	a.SAddCoU32(sd2_sTmp0, sd2_sHeadBase, sd2_sS)
	a.SMulI32Lit(sd2_sTmp0, sd2_sTmp0, QSAAttentionSplitPartStrideF32*4)
	a.VLshlrevB32(sd2_vOff, rdna4.SImm(2), sd2_vLane)
	a.VAddNcU32(sd2_vOff, sd2_sTmp0, sd2_vOff)
	a.SClause(7)
	for j := range uint32(8) {
		a.GlobalLoadB32(sd2_vTmp0+j, sd2_vOff, sd2_sPartLo, int32(j*32*4))
	}
	a.SWaitLoadCnt(0)
	for j := uint32(0); j < 8; j += 2 {
		a.VDualFmacF32(sd2_vAcc0+j, sd2_sWs, sd2_vTmp0+j, sd2_vAcc0+j+1, sd2_sWs, sd2_vTmp0+j+1)
	}
	a.Label("reduce_next")
	a.SAddCoU32(sd2_sS, sd2_sS, rdna4.SImm(1))
	a.SBranch("reduce_loop")
	a.Label("reduce_done")

	emitSD2InvRHT(a)

	a.SMulI32Lit(sd2_sGateBase, sd2_sTok, 24*512*4)
	a.SLshlB32(sd2_sTmp0, sd2_sQH, rdna4.SImm(11))
	a.SAddCoU32(sd2_sGateBase, sd2_sGateBase, sd2_sTmp0)
	a.SAddCoU32Lit(sd2_sGateBase, sd2_sGateBase, 256*4)
	a.SMulI32Lit(sd2_sOutBase, sd2_sTok, 24*256*4)
	a.SLshlB32(sd2_sTmp0, sd2_sQH, rdna4.SImm(10))
	a.SAddCoU32(sd2_sOutBase, sd2_sOutBase, sd2_sTmp0)
	a.VLshlrevB32(sd2_vOff, rdna4.SImm(2), sd2_vLane)
	a.VAddNcU32(sd2_vT3, sd2_sGateBase, sd2_vOff)
	a.SClause(7)
	for j := range uint32(8) {
		a.GlobalLoadB32(sd2_vTmp0+j, sd2_vT3, sd2_sQFullLo, int32(j*32*4))
	}
	a.SWaitLoadCnt(0)
	for j := range uint32(8) {
		a.VMulF32(sd2_vAcc0+j, sd2_sInv16, sd2_vAcc0+j)
		emitSigmoidF32(a, sd2_vTmp0+j, sd2_vTmp0+j, sd2_sLog2E)
		a.VMulF32(sd2_vAcc0+j, rdna4.VReg(sd2_vAcc0+j), sd2_vTmp0+j)
	}
	a.VAddNcU32(sd2_vOff, sd2_sOutBase, sd2_vOff)
	a.SClause(7)
	for j := range uint32(8) {
		a.GlobalStoreB32(sd2_vOff, sd2_vAcc0+j, sd2_sOutLo, int32(j*32*4))
	}
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSAAttentionSealKVSplitKVReduceRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_attn_sealkv_splitkv_reduce",
		Code:        code,
		VGPRCount:   32,
		SGPRCount:   48,
		LDSBytes:    0,
		MaxWGSize:   32,
		KernargSize: 32,
		EnableWGIdY: true,
		WGPModeZero: true,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_attn_sealkv_splitkv_reduce): %v", err))
	}
	return spec
}
