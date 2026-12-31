package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	ss_sWg, ss_sSubID           = 2, 3
	ss_sKCacheLo, ss_sKCacheHi  = 4, 5
	ss_sVCacheLo, ss_sVCacheHi  = 6, 7
	ss_sKScLo, ss_sKScHi        = 8, 9
	ss_sVScLo, ss_sVScHi        = 10, 11
	ss_sP2SLo, ss_sP2SHi        = 12, 13
	ss_sSysDirLo, ss_sSysDirHi  = 14, 15
	ss_sSinkLo, ss_sSinkHi      = 16, 17
	ss_sWinLo, ss_sWinHi        = 18, 19
	ss_sMeanLo, ss_sMeanHi      = 20, 21
	ss_sCBLo, ss_sCBHi          = 22, 23
	ss_sDstDescLo, ss_sDstDescH = 24, 25
	ss_sLogPLo, ss_sLogPHi      = 26, 27
	ss_sP2StgLo, ss_sP2StgHi    = 28, 29
	ss_sCntLo, ss_sCntHi        = 30, 31
	ss_sStartOrDst              = 32
	ss_sPageCountPC             = 33
	ss_sSealedEnd, ss_sFlags    = 34, 35
	ss_sPermX4Lo, ss_sPermX4Hi  = 36, 37
	ss_sPermX8Lo, ss_sPermX8Hi  = 38, 39
	ss_sDstKLo, ss_sDstKHi      = 40, 41
	ss_sDstVLo, ss_sDstVHi      = 42, 43
	ss_sDstKScLo, ss_sDstKScHi  = 44, 45
	ss_sDstVScLo, ss_sDstVScHi  = 46, 47
	ss_sStgKVLo, ss_sStgKVHi    = 48, 49
	ss_sStageBase, ss_sStg1CapP = 50, 51
	ss_sStg2KLo, ss_sStg2KHi    = 52, 53
	ss_sStg2VLo, ss_sStg2VHi    = 54, 55
	ss_sStg2KScLo, ss_sStg2KScH = 56, 57
	ss_sStg2VScLo, ss_sStg2VScH = 58, 59
	ss_sEffKLo, ss_sEffKHi      = 60, 61
	ss_sEffVLo, ss_sEffVHi      = 62, 63
	ss_sEffKScLo, ss_sEffKScHi  = 64, 65
	ss_sEffVScLo, ss_sEffVScHi  = 66, 67
	ss_sDstKRowLo, ss_sDstKRowH = 68, 69
	ss_sDstVRowLo, ss_sDstVRowH = 70, 71
	ss_sSrcRowLo, ss_sSrcRowHi  = 72, 73
	ss_sMeanRowLo, ss_sMeanRowH = 74, 75
	ss_sCodeRowLo, ss_sCodeRowH = 76, 77
	ss_sPtrLo, ss_sPtrHi        = 78, 79
	ss_sTotalCnt, ss_sLogPage   = 80, 81
	ss_sDstSlot, ss_sEffDstSlot = 82, 83
	ss_sTaggedSlot, ss_sSubCell = 84, 85
	ss_sKvh, ss_sSlot           = 86, 87
	ss_sDstCH, ss_sEffPage      = 88, 89
	ss_sCellHead, ss_sBlk       = 90, 91
	ss_sRecBase                 = 92
	ss_sTmp0, ss_sTmp1          = 93, 94
	ss_sTmp2, ss_sTmp3          = 95, 96
	ss_sHi16Mask, ss_sF127      = 97, 98
	ss_sFNeg127, ss_sFInv127    = 99, 100
	ss_sFTiny, ss_sF8           = 101, 102
	ss_sSaveExec                = 103
)

const (
	ss_vLid, ss_vSubID, ss_vLane  = 0, 1, 2
	ss_vLane4, ss_vLane8          = 3, 4
	ss_vLane16, ss_vLid16         = 5, 6
	ss_vHalf, ss_vLInHalf         = 7, 8
	ss_vZero                      = 9
	ss_vK0, ss_vV0, ss_vWinBase   = 12, 16, 12
	ss_vValBase                   = 20
	ss_vT0, ss_vT1                = 28, 29
	ss_vT2, ss_vT3, ss_vT7        = 30, 31, 32
	ss_vPk0, ss_vPk1              = 36, 37
	ss_vSc, ss_vMuSc, ss_vMW      = 38, 39, 40
	ss_vWCur, ss_vWNxt            = 41, 42
	ss_vCur32, ss_vOff0, ss_vOff1 = 43, 44, 45
	ss_vInvSc, ss_vMaxA           = 46, 47
)

type sealStageINT8RawBuilder struct {
	a          *rdna4.Asm
	lblCounter int
}

func (b *sealStageINT8RawBuilder) uniq(prefix string) string {
	b.lblCounter++
	return fmt.Sprintf("%s_%d", prefix, b.lblCounter)
}

func (b *sealStageINT8RawBuilder) emitQuant8Store(sDstRowPair, sDstScPair uint32) {
	a := b.a
	a.VMaxNumF32Mod(ss_vT0, rdna4.VReg(ss_vValBase+0), rdna4.VReg(ss_vValBase+1), rdna4.AbsSrc0|rdna4.AbsSrc1)
	a.VMaxNumF32Mod(ss_vT1, rdna4.VReg(ss_vValBase+2), rdna4.VReg(ss_vValBase+3), rdna4.AbsSrc0|rdna4.AbsSrc1)
	a.VMaxNumF32Mod(ss_vT2, rdna4.VReg(ss_vValBase+4), rdna4.VReg(ss_vValBase+5), rdna4.AbsSrc0|rdna4.AbsSrc1)
	a.VMaxNumF32Mod(ss_vT3, rdna4.VReg(ss_vValBase+6), rdna4.VReg(ss_vValBase+7), rdna4.AbsSrc0|rdna4.AbsSrc1)
	a.VMaxNumF32(ss_vT0, rdna4.VReg(ss_vT0), ss_vT1)
	a.VMaxNumF32(ss_vT2, rdna4.VReg(ss_vT2), ss_vT3)
	a.VMaxNumF32(ss_vMaxA, rdna4.VReg(ss_vT0), ss_vT2)
	emitWave32MaxF32(a, ss_vMaxA, ss_vT0, wave32PermRegs{ss_sPermX4Lo, ss_sPermX4Hi, ss_sPermX8Lo, ss_sPermX8Hi})

	a.VMulF32(ss_vT0, ss_sFInv127, ss_vMaxA)
	a.SMovB32(ss_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), ss_vLane)
	a.SAndSaveExecB32(ss_sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(ss_sTmp0, ss_sDstCH, rdna4.SImm(2))
	a.VMovB32(ss_vT1, ss_sTmp0)
	a.GlobalStoreB32(ss_vT1, ss_vT0, sDstScPair, 0)
	a.SMovB32(rdna4.RegExecLo, ss_sSaveExec)

	a.VReadFirstLaneB32(ss_sTmp0, ss_vMaxA)
	lblInvZero := b.uniq("ss_inv0")
	lblInvDone := b.uniq("ss_invd")
	a.VMovB32(ss_vInvSc, rdna4.SImm(0))
	a.VCmpLtF32E64(ss_sTmp1, ss_sFTiny, rdna4.VReg(ss_vMaxA))
	a.SCmpEqU32(ss_sTmp1, rdna4.SImm(0))
	a.SCBranchSCC1(lblInvZero)
	emitExactFDiv32(a, exactFDivArgs{ss_vInvSc, ss_sF127, ss_vMaxA, ss_vT0, ss_vT1, ss_vT2})
	a.SBranch(lblInvDone)
	a.Label(lblInvZero)
	a.VMovB32(ss_vInvSc, rdna4.SImm(0))
	a.Label(lblInvDone)

	for g := range uint32(2) {
		dstPk := ss_vPk0 + g
		for k := range uint32(4) {
			a.VMulF32(ss_vT0+k, rdna4.VReg(ss_vInvSc), ss_vValBase+g*4+k)
		}
		for k := range uint32(4) {
			a.VRndneF32(ss_vT0+k, rdna4.VReg(ss_vT0+k))
		}
		for k := range uint32(4) {
			a.VMed3NumF32(ss_vT0+k, rdna4.VReg(ss_vT0+k), ss_sFNeg127, ss_sF127)
		}
		for k := range uint32(4) {
			a.VCvtI32F32(ss_vT0+k, rdna4.VReg(ss_vT0+k))
		}
		for k := range uint32(4) {
			a.VAndB32Lit(ss_vT0+k, 0xFF, ss_vT0+k)
		}
		a.VLshlrevB32(ss_vT1, rdna4.SImm(8), ss_vT1)
		a.VLshlrevB32(ss_vT2, rdna4.SImm(16), ss_vT2)
		a.VLshlrevB32(ss_vT3, rdna4.SImm(24), ss_vT3)
		a.VOrB32(ss_vT0, rdna4.VReg(ss_vT0), ss_vT1)
		a.VOrB32(ss_vT2, rdna4.VReg(ss_vT2), ss_vT3)
		a.VOrB32(dstPk, rdna4.VReg(ss_vT0), ss_vT2)
	}
	a.GlobalStoreB64(ss_vLane8, ss_vPk0, sDstRowPair, 0)
}

func (b *sealStageINT8RawBuilder) emitPrologueAndDesc() {
	a := b.a
	a.VMovB32(ss_vLid, rdna4.VReg(0))
	a.VMovB32(ss_vZero, rdna4.SImm(0))
	a.SMovB32(ss_sWg, rdna4.RegTTmp9)

	a.SLoadB256(ss_sKCacheLo, 0, 0x00)
	a.SLoadB256(ss_sP2SLo, 0, 0x20)
	a.SLoadB256(ss_sMeanLo, 0, 0x40)
	a.SLoadB256(ss_sP2StgLo, 0, 0x60)

	a.VLshrrevB32(ss_vSubID, rdna4.SImm(5), ss_vLid)
	a.VAndB32(ss_vLane, rdna4.SImm(31), ss_vLid)
	a.VLshlrevB32(ss_vLane4, rdna4.SImm(2), ss_vLane)
	a.VLshlrevB32(ss_vLane8, rdna4.SImm(3), ss_vLane)
	a.VLshlrevB32(ss_vLane16, rdna4.SImm(4), ss_vLane)
	a.VLshlrevB32(ss_vLid16, rdna4.SImm(4), ss_vLid)
	a.VLshrrevB32(ss_vHalf, rdna4.SImm(4), ss_vLane)
	a.VAndB32(ss_vLInHalf, rdna4.SImm(15), ss_vLane)
	a.VReadFirstLaneB32(ss_sSubID, ss_vSubID)

	a.SMovB32Lit(ss_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(ss_sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(ss_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(ss_sPermX8Hi, 0x76543210)
	a.SMovB32Lit(ss_sHi16Mask, 0xFFFF0000)
	a.SMovB32Lit(ss_sF127, math.Float32bits(127.0))
	a.SMovB32Lit(ss_sFNeg127, math.Float32bits(-127.0))
	a.SMovB32Lit(ss_sFInv127, math.Float32bits(1.0/127.0))
	a.SMovB32Lit(ss_sFTiny, math.Float32bits(1e-30))
	a.SMovB32Lit(ss_sF8, math.Float32bits(8.0))
	a.SWaitKMCnt(0)

	a.SMovB32(ss_sTotalCnt, ss_sPageCountPC)
	a.SOrB32(ss_sTmp0, ss_sCntLo, ss_sCntHi)
	a.SCmpEqU32(ss_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_cnt_done")
	a.GlobalLoadB32(ss_vT0, ss_vZero, ss_sCntLo, 12)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(ss_sTotalCnt, ss_vT0)
	a.Label("ss_cnt_done")

	a.SCmpLtU32(ss_sWg, ss_sTotalCnt)
	a.SCBranchSCC0("ss_done")

	a.SOrB32(ss_sTmp0, ss_sLogPLo, ss_sLogPHi)
	a.SCmpEqU32(ss_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_log_contig")
	a.SLshlB32(ss_sTmp1, ss_sWg, rdna4.SImm(2))
	a.VMovB32(ss_vT1, ss_sTmp1)
	a.GlobalLoadB32(ss_vT0, ss_vT1, ss_sLogPLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(ss_sLogPage, ss_vT0)
	a.SAndB32(ss_sTmp2, ss_sFlags, rdna4.SImm(1))
	a.SAddCoU32(ss_sDstSlot, ss_sStartOrDst, ss_sWg)
	a.SCmpEqU32(ss_sTmp2, rdna4.SImm(0))
	a.SCSelectB32(ss_sDstSlot, ss_sDstSlot, ss_sLogPage)
	a.SBranch("ss_log_done")

	a.Label("ss_log_contig")
	a.SAddCoU32(ss_sLogPage, ss_sStartOrDst, ss_sWg)
	a.SAndB32(ss_sTmp2, ss_sFlags, rdna4.SImm(1))
	a.SLshrB32(ss_sTmp3, ss_sFlags, rdna4.SImm(1))
	a.SAddCoU32(ss_sDstSlot, ss_sTmp3, ss_sWg)
	a.SCmpEqU32(ss_sTmp2, rdna4.SImm(0))
	a.SCSelectB32(ss_sDstSlot, ss_sDstSlot, ss_sLogPage)
	a.Label("ss_log_done")
}

func (b *sealStageINT8RawBuilder) emitLoadDstDescAndCB() {
	a := b.a
	a.SMovB32(ss_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(5), ss_vLane)
	a.SAndSaveExecB32(ss_sSaveExec, rdna4.RegVccLo)
	a.GlobalLoadB128(ss_vT0, ss_vLane16, ss_sDstDescLo, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, ss_sSaveExec)

	a.VReadLaneB32(ss_sDstKLo, ss_vT0, rdna4.SImm(0))
	a.VReadLaneB32(ss_sDstKHi, ss_vT1, rdna4.SImm(0))
	a.VReadLaneB32(ss_sDstVLo, ss_vT2, rdna4.SImm(0))
	a.VReadLaneB32(ss_sDstVHi, ss_vT3, rdna4.SImm(0))
	a.VReadLaneB32(ss_sDstKScLo, ss_vT0, rdna4.SImm(1))
	a.VReadLaneB32(ss_sDstKScHi, ss_vT1, rdna4.SImm(1))
	a.VReadLaneB32(ss_sDstVScLo, ss_vT2, rdna4.SImm(1))
	a.VReadLaneB32(ss_sDstVScHi, ss_vT3, rdna4.SImm(1))
	a.VReadLaneB32(ss_sStg2KLo, ss_vT0, rdna4.SImm(2))
	a.VReadLaneB32(ss_sStg2KHi, ss_vT1, rdna4.SImm(2))
	a.VReadLaneB32(ss_sStg2VLo, ss_vT2, rdna4.SImm(2))
	a.VReadLaneB32(ss_sStg2VHi, ss_vT3, rdna4.SImm(2))
	a.VReadLaneB32(ss_sStg2KScLo, ss_vT0, rdna4.SImm(3))
	a.VReadLaneB32(ss_sStg2KScH, ss_vT1, rdna4.SImm(3))
	a.VReadLaneB32(ss_sStg2VScLo, ss_vT2, rdna4.SImm(3))
	a.VReadLaneB32(ss_sStg2VScH, ss_vT3, rdna4.SImm(3))
	a.VReadLaneB32(ss_sStgKVLo, ss_vT0, rdna4.SImm(4))
	a.VReadLaneB32(ss_sStgKVHi, ss_vT1, rdna4.SImm(4))
	a.VReadLaneB32(ss_sStageBase, ss_vT2, rdna4.SImm(4))
	a.VReadLaneB32(ss_sStg1CapP, ss_vT3, rdna4.SImm(4))

	a.SMovB32(ss_sEffDstSlot, ss_sDstSlot)
	a.SMovB32(ss_sTaggedSlot, ss_sDstSlot)
	a.SOrB32(ss_sTmp0, ss_sStg2KLo, ss_sStg2KHi)
	a.SCmpEqU32(ss_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_stg1")
	a.SCmpGtU32(ss_sStg1CapP, rdna4.SImm(0))
	a.SCBranchSCC0("ss_stg1")
	a.SCmpGeU32(ss_sDstSlot, ss_sStg1CapP)
	a.SCBranchSCC0("ss_stg1")

	a.SSubCoU32(ss_sEffDstSlot, ss_sDstSlot, ss_sStg1CapP)
	a.SMovB32Lit(ss_sTmp1, 0x80000000)
	a.SOrB32(ss_sTaggedSlot, ss_sEffDstSlot, ss_sTmp1)
	a.SMovB32(ss_sDstKLo, ss_sStg2KLo)
	a.SMovB32(ss_sDstKHi, ss_sStg2KHi)
	a.SMovB32(ss_sDstVLo, ss_sStg2VLo)
	a.SMovB32(ss_sDstVHi, ss_sStg2VHi)
	a.SMovB32(ss_sDstKScLo, ss_sStg2KScLo)
	a.SMovB32(ss_sDstKScHi, ss_sStg2KScH)
	a.SMovB32(ss_sDstVScLo, ss_sStg2VScLo)
	a.SMovB32(ss_sDstVScHi, ss_sStg2VScH)
	a.Label("ss_stg1")

	a.SOrB32(ss_sTmp0, ss_sP2StgLo, ss_sP2StgHi)
	a.SCmpEqU32(ss_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_no_p2stg")
	a.SCmpEqU32(ss_sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("ss_no_p2stg")
	a.SMovB32(ss_sSaveExec, rdna4.RegExecLo)
	a.VCmpEqU32(rdna4.SImm(0), ss_vLid)
	a.SAndSaveExecB32(ss_sSaveExec, rdna4.RegVccLo)
	a.SLshlB32(ss_sTmp1, ss_sLogPage, rdna4.SImm(2))
	a.VMovB32(ss_vT0, ss_sTmp1)
	a.VMovB32(ss_vT1, ss_sTaggedSlot)
	a.GlobalStoreB32(ss_vT0, ss_vT1, ss_sP2StgLo, 0)
	a.SMovB32(rdna4.RegExecLo, ss_sSaveExec)
	a.Label("ss_no_p2stg")

	a.SLshlB32(ss_sTmp0, ss_sLogPage, rdna4.SImm(2))
	a.SAddCoU32(ss_sTmp1, ss_sTmp0, rdna4.SImm(3))
	a.SCmpGeU32Lit(ss_sTmp1, 128)
	a.SCBranchSCC0("ss_skip_cb")
	a.SCmpLtU32(ss_sTmp0, ss_sSealedEnd)
	a.SCBranchSCC0("ss_skip_cb")
	a.GlobalLoadB128(ss_vK0, ss_vLid16, ss_sCBLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(ss_vLid16, ss_vK0, 0)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.Label("ss_skip_cb")
}

func (b *sealStageINT8RawBuilder) emitUnsealedPath() {
	a := b.a
	a.SCmpLtU32Lit(ss_sSlot, 128)
	a.SCBranchSCC1("ss_unsealed_sink")
	a.SCmpGeU32(ss_sSlot, ss_sSealedEnd)
	a.SCBranchSCC1("ss_unsealed_win")
	a.SBranch("ss_sealed")

	a.Label("ss_unsealed_sink")
	a.SLshlB32(ss_sTmp0, ss_sSlot, rdna4.SImm(1))
	a.SOrB32(ss_sTmp0, ss_sTmp0, ss_sKvh)
	a.SLshlB32(ss_sTmp0, ss_sTmp0, rdna4.SImm(10))
	a.SAddCoU32(ss_sSrcRowLo, ss_sSinkLo, ss_sTmp0)
	a.SAddCoCiU32(ss_sSrcRowHi, ss_sSinkHi, rdna4.SImm(0))
	a.SBranch("ss_unsealed_go")

	a.Label("ss_unsealed_win")
	a.SOrB32(ss_sTmp0, ss_sStgKVLo, ss_sStgKVHi)
	a.SCmpEqU32(ss_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_use_win")
	a.SCmpGeU32(ss_sSlot, ss_sStageBase)
	a.SCBranchSCC0("ss_use_win")
	a.SSubCoU32(ss_sTmp0, ss_sSlot, ss_sStageBase)
	a.SLshlB32(ss_sTmp0, ss_sTmp0, rdna4.SImm(1))
	a.SOrB32(ss_sTmp0, ss_sTmp0, ss_sKvh)
	a.SLshrB32(ss_sTmp1, ss_sTmp0, rdna4.SImm(22))
	a.SLshlB32(ss_sTmp0, ss_sTmp0, rdna4.SImm(10))
	a.SAddCoU32(ss_sSrcRowLo, ss_sStgKVLo, ss_sTmp0)
	a.SAddCoCiU32(ss_sSrcRowHi, ss_sStgKVHi, ss_sTmp1)
	a.SBranch("ss_unsealed_go")

	a.Label("ss_use_win")
	a.SAndB32Lit(ss_sTmp0, ss_sSlot, 511)
	a.SLshlB32(ss_sTmp0, ss_sTmp0, rdna4.SImm(1))
	a.SOrB32(ss_sTmp0, ss_sTmp0, ss_sKvh)
	a.SLshlB32(ss_sTmp0, ss_sTmp0, rdna4.SImm(10))
	a.SAddCoU32(ss_sSrcRowLo, ss_sWinLo, ss_sTmp0)
	a.SAddCoCiU32(ss_sSrcRowHi, ss_sWinHi, rdna4.SImm(0))

	a.Label("ss_unsealed_go")
	a.SClause(1)
	a.GlobalLoadB128(ss_vK0, ss_vLane16, ss_sSrcRowLo, 0)
	a.GlobalLoadB128(ss_vV0, ss_vLane16, ss_sSrcRowLo, 512)
	a.SWaitLoadCnt(0)
	for wi := range uint32(4) {
		a.VCvtF32F16E64(ss_vValBase+wi*2+0, rdna4.VReg(ss_vK0+wi), false)
		a.VCvtF32F16E64(ss_vValBase+wi*2+1, rdna4.VReg(ss_vK0+wi), true)
	}
	b.emitQuant8Store(ss_sDstKRowLo, ss_sDstKScLo)
	for wi := range uint32(4) {
		a.VCvtF32F16E64(ss_vValBase+wi*2+0, rdna4.VReg(ss_vV0+wi), false)
		a.VCvtF32F16E64(ss_vValBase+wi*2+1, rdna4.VReg(ss_vV0+wi), true)
	}
	b.emitQuant8Store(ss_sDstVRowLo, ss_sDstVScLo)
	a.SBranch("ss_done")
}

type ssDecodeSideArgs struct {
	sCodePair, sScPair uint32
	bits               int
	muWordOff, muScOff int32
	sDstRowPair        uint32
	sDstScPair         uint32
}

func (b *sealStageINT8RawBuilder) emitDecodeSide(p ssDecodeSideArgs) {
	a := b.a
	shift := uint32(7)
	if p.bits == 2 {
		shift = 6
	}
	a.SLshrB32(ss_sTmp1, ss_sCellHead, rdna4.SImm(32-shift))
	a.SLshlB32(ss_sTmp0, ss_sCellHead, rdna4.SImm(shift))
	a.SAddCoU32(ss_sCodeRowLo, p.sCodePair, ss_sTmp0)
	a.SAddCoCiU32(ss_sCodeRowH, p.sCodePair+1, ss_sTmp1)

	if p.bits == 4 {
		a.VLshlrevB32(ss_vT0, rdna4.SImm(6), ss_vHalf)
		a.VLshlrevB32(ss_vOff0, rdna4.SImm(2), ss_vLInHalf)
		a.VAddNcU32(ss_vOff0, rdna4.VReg(ss_vT0), ss_vOff0)
		a.VAddNcU32(ss_vT1, rdna4.SImm(1), ss_vLInHalf)
		a.VAndB32(ss_vT1, rdna4.SImm(15), ss_vT1)
		a.VLshlrevB32(ss_vOff1, rdna4.SImm(2), ss_vT1)
		a.VAddNcU32(ss_vOff1, rdna4.VReg(ss_vT0), ss_vOff1)
	} else {
		a.VLshlrevB32(ss_vT0, rdna4.SImm(5), ss_vHalf)
		a.VLshrrevB32(ss_vT1, rdna4.SImm(1), ss_vLInHalf)
		a.VLshlrevB32(ss_vOff0, rdna4.SImm(2), ss_vT1)
		a.VAddNcU32(ss_vOff0, rdna4.VReg(ss_vT0), ss_vOff0)
		a.VAddNcU32(ss_vT1, rdna4.SImm(1), ss_vT1)
		a.VAndB32(ss_vT1, rdna4.SImm(7), ss_vT1)
		a.VLshlrevB32(ss_vOff1, rdna4.SImm(2), ss_vT1)
		a.VAddNcU32(ss_vOff1, rdna4.VReg(ss_vT0), ss_vOff1)
	}

	a.SLshlB32(ss_sTmp0, ss_sCellHead, rdna4.SImm(2))
	a.VMovB32(ss_vT7, ss_sTmp0)
	a.SClause(4)
	a.GlobalLoadB32(ss_vSc, ss_vT7, p.sScPair, 0)
	a.GlobalLoadB32(ss_vMuSc, ss_vZero, ss_sMeanRowLo, p.muScOff*4)
	a.GlobalLoadB32(ss_vMW, ss_vLane4, ss_sMeanRowLo, p.muWordOff*4)
	a.GlobalLoadB32(ss_vWCur, ss_vOff0, ss_sCodeRowLo, 0)
	a.GlobalLoadB32(ss_vWNxt, ss_vOff1, ss_sCodeRowLo, 0)
	a.SWaitLoadCnt(0)

	a.VCvtF32F16E64(ss_vT0, rdna4.VReg(ss_vSc), false)
	a.VCvtF32F16E64(ss_vT1, rdna4.VReg(ss_vSc), true)
	a.VCndMaskB32E64(ss_vSc, rdna4.VReg(ss_vT0), rdna4.VReg(ss_vT1), ss_sHi16Mask)

	if p.bits == 4 {
		for k := range uint32(8) {
			bitOff := k * 4
			if bitOff <= 22 {
				a.VBfeU32(ss_vWinBase+k, rdna4.VReg(ss_vWCur), rdna4.SImm(bitOff), rdna4.SImm(10))
			} else {
				a.VLshrrevB32(ss_vT0, rdna4.SImm(bitOff), ss_vWCur)
				a.VLshlrevB32(ss_vT1, rdna4.SImm(32-bitOff), ss_vWNxt)
				a.VOrB32(ss_vWinBase+k, rdna4.VReg(ss_vT0), ss_vT1)
				a.VAndB32Lit(ss_vWinBase+k, 1023, ss_vWinBase+k)
			}
			a.VLshlrevB32(ss_vWinBase+k, rdna4.SImm(2), ss_vWinBase+k)
		}
	} else {
		a.VLshrrevB32(ss_vT0, rdna4.SImm(16), ss_vWCur)
		a.VLshlrevB32(ss_vT1, rdna4.SImm(16), ss_vWNxt)
		a.VOrB32(ss_vT0, rdna4.VReg(ss_vT0), ss_vT1)
		a.VAndB32(ss_vT2, rdna4.SImm(1), ss_vLInHalf)
		a.VCmpE64(0x4D, ss_sTmp0, rdna4.VReg(ss_vT2), rdna4.SImm(0))
		a.VCndMaskB32E64(ss_vCur32, rdna4.VReg(ss_vWCur), rdna4.VReg(ss_vT0), ss_sTmp0)
		for k := range uint32(8) {
			a.VBfeU32(ss_vWinBase+k, rdna4.VReg(ss_vCur32), rdna4.SImm(k*2), rdna4.SImm(10))
			a.VLshlrevB32(ss_vWinBase+k, rdna4.SImm(2), ss_vWinBase+k)
		}
	}

	a.SClause(7)
	for k := range uint32(8) {
		a.DSLoadB32(ss_vWinBase+k, ss_vWinBase+k, 0)
	}
	a.SWaitDSCnt(0)
	for k := range uint32(8) {
		a.VBfeU32(ss_vValBase+k, rdna4.VReg(ss_vMW), rdna4.SImm(k*4), rdna4.SImm(4))
	}
	for k := range uint32(8) {
		a.VCvtF32U32(ss_vValBase+k, rdna4.VReg(ss_vValBase+k))
	}
	for k := range uint32(8) {
		a.VSubRevF32(ss_vValBase+k, ss_sF8, ss_vValBase+k)
	}
	for k := range uint32(8) {
		a.VMulF32(ss_vValBase+k, rdna4.VReg(ss_vMuSc), ss_vValBase+k)
	}
	for k := uint32(0); k < 8; k += 2 {
		a.VDualFmacF32(ss_vValBase+k, rdna4.VReg(ss_vWinBase+k), ss_vSc, ss_vValBase+k+1, rdna4.VReg(ss_vWinBase+k+1), ss_vSc)
	}
	b.emitQuant8Store(p.sDstRowPair, p.sDstScPair)
}

func (b *sealStageINT8RawBuilder) emitSealedPath(kBits, vBits int) {
	a := b.a
	a.Label("ss_sealed")
	a.SMovB32(ss_sEffPage, ss_sLogPage)
	a.SMovB32(ss_sEffKLo, ss_sKCacheLo)
	a.SMovB32(ss_sEffKHi, ss_sKCacheHi)
	a.SMovB32(ss_sEffVLo, ss_sVCacheLo)
	a.SMovB32(ss_sEffVHi, ss_sVCacheHi)
	a.SMovB32(ss_sEffKScLo, ss_sKScLo)
	a.SMovB32(ss_sEffKScHi, ss_sKScHi)
	a.SMovB32(ss_sEffVScLo, ss_sVScLo)
	a.SMovB32(ss_sEffVScHi, ss_sVScHi)

	a.SOrB32(ss_sTmp0, ss_sP2SLo, ss_sP2SHi)
	a.SCmpEqU32(ss_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_p2s_done")
	a.SLshlB32(ss_sTmp1, ss_sLogPage, rdna4.SImm(2))
	a.VMovB32(ss_vT1, ss_sTmp1)
	a.GlobalLoadB32(ss_vT0, ss_vT1, ss_sP2SLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(ss_sTmp2, ss_vT0)
	a.SOrB32(ss_sTmp0, ss_sSysDirLo, ss_sSysDirHi)
	a.SCmpEqU32(ss_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("ss_p2s_vram")
	a.SMovB32Lit(ss_sTmp3, 0xFFFFFFFF)
	a.SCmpEqU32(ss_sTmp2, ss_sTmp3)
	a.SCBranchSCC0("ss_p2s_vram")

	a.SAndB32Lit(ss_sEffPage, ss_sLogPage, KVSysSegMask)
	a.SLshrB32(ss_sTmp0, ss_sLogPage, rdna4.SImm(KVSysSegShift))
	a.SLshlB32(ss_sTmp0, ss_sTmp0, rdna4.SImm(5))
	a.SAddCoU32(ss_sPtrLo, ss_sSysDirLo, ss_sTmp0)
	a.SAddCoCiU32(ss_sPtrHi, ss_sSysDirHi, rdna4.SImm(0))
	a.SMovB32(ss_sSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(rdna4.SImm(2), ss_vLane)
	a.SAndSaveExecB32(ss_sSaveExec, rdna4.RegVccLo)
	a.GlobalLoadB128(ss_vT0, ss_vLane16, ss_sPtrLo, 0)
	a.SWaitLoadCnt(0)
	a.SMovB32(rdna4.RegExecLo, ss_sSaveExec)
	a.VReadLaneB32(ss_sEffKLo, ss_vT0, rdna4.SImm(0))
	a.VReadLaneB32(ss_sEffKHi, ss_vT1, rdna4.SImm(0))
	a.VReadLaneB32(ss_sEffVLo, ss_vT2, rdna4.SImm(0))
	a.VReadLaneB32(ss_sEffVHi, ss_vT3, rdna4.SImm(0))
	a.VReadLaneB32(ss_sEffKScLo, ss_vT0, rdna4.SImm(1))
	a.VReadLaneB32(ss_sEffKScHi, ss_vT1, rdna4.SImm(1))
	a.VReadLaneB32(ss_sEffVScLo, ss_vT2, rdna4.SImm(1))
	a.VReadLaneB32(ss_sEffVScHi, ss_vT3, rdna4.SImm(1))
	a.SBranch("ss_p2s_done")

	a.Label("ss_p2s_vram")
	a.SMovB32(ss_sEffPage, ss_sTmp2)
	a.Label("ss_p2s_done")

	a.SLshlB32(ss_sCellHead, ss_sEffPage, rdna4.SImm(1))
	a.SAddCoU32(ss_sCellHead, ss_sCellHead, ss_sKvh)
	a.SLshlB32(ss_sCellHead, ss_sCellHead, rdna4.SImm(2))
	a.SOrB32(ss_sCellHead, ss_sCellHead, ss_sSubCell)

	a.SLshrB32(ss_sBlk, ss_sSlot, rdna4.SImm(4))
	a.SLshlB32(ss_sRecBase, ss_sBlk, rdna4.SImm(1))
	a.SOrB32(ss_sRecBase, ss_sRecBase, ss_sKvh)
	a.SMovB32Lit(ss_sTmp2, SealKVMeanU32PerH*4)
	a.SMulI32(ss_sTmp0, ss_sRecBase, ss_sTmp2)
	a.SMulHiU32(ss_sTmp1, ss_sRecBase, ss_sTmp2)
	a.SAddCoU32(ss_sMeanRowLo, ss_sMeanLo, ss_sTmp0)
	a.SAddCoCiU32(ss_sMeanRowH, ss_sMeanHi, ss_sTmp1)

	b.emitDecodeSide(ssDecodeSideArgs{ss_sEffKLo, ss_sEffKScLo, kBits, 0, 64, ss_sDstKRowLo, ss_sDstKScLo})
	b.emitDecodeSide(ssDecodeSideArgs{ss_sEffVLo, ss_sEffVScLo, vBits, 32, 65, ss_sDstVRowLo, ss_sDstVScLo})
}

// BuildSealStageToINT8RotRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for SealStageToINT8Rot(kBits, vBits).
// Grid = (numPages, 1, 1), localX = 256 (8 Wave32s).
// Uses SealStageToFP16RotPushConst (128 bytes).
func BuildSealStageToINT8RotRawSpec(kBits, vBits int) rdna4.KernelSpec {
	b := sealStageINT8RawBuilder{a: rdna4.NewAsm()}
	a := b.a
	b.emitPrologueAndDesc()
	b.emitLoadDstDescAndCB()

	a.SLshrB32(ss_sSubCell, ss_sSubID, rdna4.SImm(1))
	a.SAndB32(ss_sKvh, ss_sSubID, rdna4.SImm(1))
	a.SLshlB32(ss_sSlot, ss_sLogPage, rdna4.SImm(2))
	a.SOrB32(ss_sSlot, ss_sSlot, ss_sSubCell)

	a.SLshlB32(ss_sDstCH, ss_sEffDstSlot, rdna4.SImm(1))
	a.SAddCoU32(ss_sDstCH, ss_sDstCH, ss_sKvh)
	a.SLshlB32(ss_sDstCH, ss_sDstCH, rdna4.SImm(2))
	a.SOrB32(ss_sDstCH, ss_sDstCH, ss_sSubCell)

	a.SLshrB32(ss_sTmp1, ss_sDstCH, rdna4.SImm(24))
	a.SLshlB32(ss_sTmp0, ss_sDstCH, rdna4.SImm(8))
	a.SAddCoU32(ss_sDstKRowLo, ss_sDstKLo, ss_sTmp0)
	a.SAddCoCiU32(ss_sDstKRowH, ss_sDstKHi, ss_sTmp1)
	a.SAddCoU32(ss_sDstVRowLo, ss_sDstVLo, ss_sTmp0)
	a.SAddCoCiU32(ss_sDstVRowH, ss_sDstVHi, ss_sTmp1)

	b.emitUnsealedPath()
	b.emitSealedPath(kBits, vBits)

	a.Label("ss_done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildSealStageToINT8RotRawSpec(%d,%d): %v", kBits, vBits, err))
	}
	spec := rdna4.KernelSpec{
		Name:        fmt.Sprintf("seal_stage_to_int8_rot_k%dv%d", kBits, vBits),
		Code:        code,
		VGPRCount:   48,
		SGPRCount:   104,
		LDSBytes:    4096,
		MaxWGSize:   256,
		KernargSize: 128,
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
			{Offset: 0x70, Size: 4, Kind: 2},
			{Offset: 0x74, Size: 4, Kind: 2},
			{Offset: 0x78, Size: 4, Kind: 2},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(seal_stage_to_int8_rot_k%dv%d): %v", kBits, vBits, err))
	}
	return spec
}
