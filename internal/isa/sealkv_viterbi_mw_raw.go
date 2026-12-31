package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildSealKVViterbiEncodeV3FastMWRawSpec emits a high-occupancy cooperative multi-wave pure-Go RDNA4
// (gfx1201) kernel for 100% SHA-256 bit-exact two-pass tail-biting L=10 CPTC Viterbi encoding.
func BuildSealKVViterbiEncodeV3FastMWRawSpec(bits int) rdna4.KernelSpec {
	return buildSealKVViterbiMWRawSpec(bits, true)
}

const (
	vmw_sWg                    = 2
	vmw_sResNormLo, vmw_sResNH = 4, 5
	vmw_sResScLo, vmw_sResScHi = 6, 7
	vmw_sCbLo, vmw_sCbHi       = 8, 9
	vmw_sCodeLo, vmw_sCodeHi   = 10, 11
	vmw_sScLo, vmw_sScHi       = 12, 13
	vmw_sP2SLo, vmw_sP2SHi     = 14, 15
	vmw_sSysDirLo, vmw_sSysDH  = 16, 17
	vmw_sStartTok, vmw_sSide   = 18, 19
	vmw_sTotalJobs             = 20
	vmw_sGridStride            = 21
	vmw_sJob, vmw_sLoopEnd     = 22, 23
	vmw_sLoopStep, vmw_sHasP   = 24, 25
	vmw_sHalf, vmw_sKvh        = 26, 27
	vmw_sPos, vmw_sRowIdx      = 28, 29
	vmw_sQ, vmw_sBitShift      = 30, 31
	vmw_sSrcBaseLo, vmw_sSrcBH = 32, 33
	vmw_sPtrLo, vmw_sPtrHi     = 34, 35
	vmw_sX0                    = 36
	vmw_sSelSt                 = 40
	vmw_sTmp0, vmw_sTmp1       = 41, 42
	vmw_sTmp2, vmw_sSaveExec   = 43, 44
	vmw_sFInf, vmw_sWaveID     = 45, 46
	vmw_sPermX4Lo, vmw_sPX4Hi  = 48, 49
	vmw_sPermX8Lo, vmw_sPX8Hi  = 50, 51
	vmw_sEffCodeLo, vmw_sEffCH = 52, 53
	vmw_sEffScLo, vmw_sEffScHi = 54, 55
	vmw_sNegOne, vmw_sNotPMask = 56, 57
)

type viterbiMWRawBuilder struct {
	a               *rdna4.Asm
	bits            int
	fastMode        bool
	p, s, nWaves    uint32
	localX          uint32
	sShift          uint32
	stepDivShift    uint32
	stepModMask     uint32
	stepBitMul      uint32
	lastHistWordOff uint32
	nWordsHalf      uint32

	ldsHist, ldsCost0, ldsCost1, ldsRed uint16
	ldsBytes                            uint32

	vCbBase, vPrevBase, vPrev1Base     uint32
	vBestCBase, vHAccBase, vD0, vD1    uint32
	vLid, vRdOff, vWrOff, vBestP       uint32
	vP0, vP2, vT0, vHistOff, vgprCount uint32
}

func (b *viterbiMWRawBuilder) init(bits int, fastMode bool) {
	if bits != 4 && bits != 2 {
		panic(fmt.Sprintf("buildSealKVViterbiMWRawSpec: unsupported bits=%d", bits))
	}
	P := uint32(1) << bits
	S := uint32(1024) / P
	nWaves := uint32(4)
	if bits == 4 {
		nWaves = 2
	}
	stepsPerWord := uint32(32 / bits)
	wordsPerState := uint32(128) / stepsPerWord
	histWords := wordsPerState * S

	b.a = rdna4.NewAsm()
	b.bits = bits
	b.fastMode = fastMode
	b.p = P
	b.s = S
	b.nWaves = nWaves
	b.localX = 32 * nWaves
	b.lastHistWordOff = (wordsPerState - 1) * S
	b.nWordsHalf = uint32(4 * bits)
	b.sShift = 6
	b.stepDivShift, b.stepModMask, b.stepBitMul = 3, 7, 2
	if bits == 2 {
		b.sShift = 8
		b.stepDivShift, b.stepModMask, b.stepBitMul = 4, 15, 1
	}

	b.ldsHist = 0
	b.ldsCost0 = uint16(histWords * 4)
	b.ldsCost1 = b.ldsCost0 + uint16(S*4)
	b.ldsRed = b.ldsCost1 + uint16(S*4)
	b.ldsBytes = uint32(b.ldsRed) + 64

	if bits == 4 {
		b.vCbBase, b.vPrevBase, b.vPrev1Base = 0, 16, 16
		b.vBestCBase, b.vHAccBase, b.vD0, b.vD1 = 32, 33, 34, 34
		b.vLid, b.vRdOff, b.vWrOff, b.vBestP = 38, 39, 40, 41
		b.vP0, b.vP2, b.vT0, b.vHistOff = 42, 43, 44, 45
		b.vgprCount = 48
	} else {
		b.vCbBase, b.vPrevBase, b.vPrev1Base = 0, 8, 24
		b.vBestCBase, b.vHAccBase, b.vD0, b.vD1 = 12, 14, 16, 20
		b.vLid, b.vRdOff, b.vWrOff, b.vBestP = 28, 29, 30, 31
		b.vP0, b.vP2, b.vT0, b.vHistOff = 32, 33, 34, 35
		b.vgprCount = 40
	}
}

func (b *viterbiMWRawBuilder) emitInitPass(pass int) {
	a := b.a
	switch {
	case pass == 0:
		if b.bits == 4 {
			a.VMovB32(b.vBestCBase, rdna4.SImm(0))
			a.DSStoreB32(b.vWrOff, b.vBestCBase, b.ldsCost0)
		} else {
			a.VMovB32(b.vBestCBase+0, rdna4.SImm(0))
			a.VMovB32(b.vBestCBase+1, rdna4.SImm(0))
			a.DSStoreB32(b.vWrOff, b.vBestCBase+0, b.ldsCost0)
			a.DSStoreB32(b.vWrOff, b.vBestCBase+1, b.ldsCost0+16)
		}
	case b.bits == 4:
		a.VCmpEqU32(vmw_sSelSt, b.vLid)
		a.VCndMaskB32E64(b.vBestCBase, vmw_sFInf, rdna4.SImm(0), rdna4.RegVccLo)
		a.DSStoreB32(b.vWrOff, b.vBestCBase, b.ldsCost0)
	default:
		a.VLshlrevB32(b.vT0, rdna4.SImm(1), b.vLid)
		a.VCmpEqU32(vmw_sSelSt, b.vT0)
		a.VCndMaskB32E64(b.vBestCBase+0, vmw_sFInf, rdna4.SImm(0), rdna4.RegVccLo)
		a.VAddNcU32(b.vT0, rdna4.SImm(1), b.vT0)
		a.VCmpEqU32(vmw_sSelSt, b.vT0)
		a.VCndMaskB32E64(b.vBestCBase+1, vmw_sFInf, rdna4.SImm(0), rdna4.RegVccLo)
		a.DSStoreB32(b.vWrOff, b.vBestCBase+0, b.ldsCost0)
		a.DSStoreB32(b.vWrOff, b.vBestCBase+1, b.ldsCost0+16)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *viterbiMWRawBuilder) emitSub4Bit(sXCur uint32, shiftOff uint32, rdLDS, wrLDS uint16) {
	a := b.a
	a.SClause(3)
	a.DSLoadB128(b.vPrevBase+0, b.vRdOff, rdLDS)
	a.DSLoadB128(b.vPrevBase+4, b.vRdOff, rdLDS+16)
	a.DSLoadB128(b.vPrevBase+8, b.vRdOff, rdLDS+32)
	a.DSLoadB128(b.vPrevBase+12, b.vRdOff, rdLDS+48)
	if shiftOff == 0 {
		a.SMovB32(vmw_sBitShift, vmw_sTmp2)
	} else {
		a.SAddCoU32(vmw_sBitShift, vmw_sTmp2, rdna4.SImm(shiftOff))
	}
	a.SWaitDSCnt(0)

	if b.fastMode {
		dRegs := [3][2]uint32{{b.vD0 + 0, b.vD0 + 1}, {b.vD0 + 2, b.vD0 + 3}, {46, 47}}
		a.VDualSubF32(dRegs[0][0], sXCur, b.vCbBase+0, dRegs[0][1], sXCur, b.vCbBase+1)
		a.VDualSubF32(dRegs[1][0], sXCur, b.vCbBase+2, dRegs[1][1], sXCur, b.vCbBase+3)
		for pair := range uint32(6) {
			cur, prv := dRegs[(pair+2)%3], dRegs[pair%3]
			ps, pf := (pair+2)*2, pair*2
			a.VDualSubF32(cur[0], sXCur, b.vCbBase+ps+0, cur[1], sXCur, b.vCbBase+ps+1)
			a.VDualFmacF32(b.vPrevBase+pf+0, rdna4.VReg(prv[0]), prv[0], b.vPrevBase+pf+1, rdna4.VReg(prv[1]), prv[1])
		}
		a.VDualFmacF32(b.vPrevBase+12, rdna4.VReg(dRegs[0][0]), dRegs[0][0], b.vPrevBase+13, rdna4.VReg(dRegs[0][1]), dRegs[0][1])
		a.VDualFmacF32(b.vPrevBase+14, rdna4.VReg(dRegs[1][0]), dRegs[1][0], b.vPrevBase+15, rdna4.VReg(dRegs[1][1]), dRegs[1][1])
		for p := range uint32(16) {
			a.VAndOrB32(b.vPrevBase+p, rdna4.VReg(b.vPrevBase+p), vmw_sNotPMask, rdna4.SImm(p))
		}
		for i := range uint32(8) {
			a.VMinU32(b.vPrevBase+2*i, rdna4.VReg(b.vPrevBase+2*i), b.vPrevBase+2*i+1)
		}
		for i := range uint32(4) {
			a.VMinU32(b.vPrevBase+4*i, rdna4.VReg(b.vPrevBase+4*i), b.vPrevBase+4*i+2)
		}
		a.VMinU32(b.vPrevBase+0, rdna4.VReg(b.vPrevBase+0), b.vPrevBase+4)
		a.VMinU32(b.vPrevBase+8, rdna4.VReg(b.vPrevBase+8), b.vPrevBase+12)
		a.VMinU32(b.vBestCBase, rdna4.VReg(b.vPrevBase+0), b.vPrevBase+8)
		a.VAndB32(b.vBestP, rdna4.SImm(b.p-1), b.vBestCBase)
		a.VAndB32(b.vBestCBase, vmw_sNotPMask, b.vBestCBase)
	} else {
		for g := range uint32(4) {
			pBase := g * 4
			a.VDualSubF32(b.vD0+0, sXCur, b.vCbBase+pBase+0, b.vD0+1, sXCur, b.vCbBase+pBase+1)
			a.VDualSubF32(b.vD0+2, sXCur, b.vCbBase+pBase+2, b.vD0+3, sXCur, b.vCbBase+pBase+3)
			a.VDualFmacF32(b.vPrevBase+pBase+0, rdna4.VReg(b.vD0+0), b.vD0+0, b.vPrevBase+pBase+1, rdna4.VReg(b.vD0+1), b.vD0+1)
			a.VDualFmacF32(b.vPrevBase+pBase+2, rdna4.VReg(b.vD0+2), b.vD0+2, b.vPrevBase+pBase+3, rdna4.VReg(b.vD0+3), b.vD0+3)
			a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(b.vPrevBase+pBase+1), rdna4.VReg(b.vPrevBase+pBase+0))
			a.VCmpLtF32E64(vmw_sTmp1, rdna4.VReg(b.vPrevBase+pBase+3), rdna4.VReg(b.vPrevBase+pBase+2))
			a.VCndMaskB32E64(b.vD0+0, rdna4.VReg(b.vPrevBase+pBase+0), rdna4.VReg(b.vPrevBase+pBase+1), vmw_sTmp0)
			a.VCndMaskB32E64(b.vP0, rdna4.SImm(pBase+0), rdna4.SImm(pBase+1), vmw_sTmp0)
			a.VCndMaskB32E64(b.vD0+2, rdna4.VReg(b.vPrevBase+pBase+2), rdna4.VReg(b.vPrevBase+pBase+3), vmw_sTmp1)
			a.VCndMaskB32E64(b.vP2, rdna4.SImm(pBase+2), rdna4.SImm(pBase+3), vmw_sTmp1)
			a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(b.vD0+2), rdna4.VReg(b.vD0+0))
			if g == 0 {
				a.VCndMaskB32E64(b.vBestCBase, rdna4.VReg(b.vD0+0), rdna4.VReg(b.vD0+2), vmw_sTmp0)
				a.VCndMaskB32E64(b.vBestP, rdna4.VReg(b.vP0), rdna4.VReg(b.vP2), vmw_sTmp0)
			} else {
				a.VCndMaskB32E64(b.vD0+0, rdna4.VReg(b.vD0+0), rdna4.VReg(b.vD0+2), vmw_sTmp0)
				a.VCndMaskB32E64(b.vP0, rdna4.VReg(b.vP0), rdna4.VReg(b.vP2), vmw_sTmp0)
				a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(b.vD0+0), rdna4.VReg(b.vBestCBase))
				a.VCndMaskB32E64(b.vBestCBase, rdna4.VReg(b.vBestCBase), rdna4.VReg(b.vD0+0), vmw_sTmp0)
				a.VCndMaskB32E64(b.vBestP, rdna4.VReg(b.vBestP), rdna4.VReg(b.vP0), vmw_sTmp0)
			}
		}
	}
	a.VLshlrevB32(b.vT0, vmw_sBitShift, b.vBestP)
	a.VOrB32(b.vHAccBase, rdna4.VReg(b.vHAccBase), b.vT0)
	a.DSStoreB32(b.vWrOff, b.vBestCBase, wrLDS)
}

func (b *viterbiMWRawBuilder) emitSub2Bit(sXCur uint32, shiftOff uint32, rdLDS, wrLDS uint16) {
	a := b.a
	a.DSLoadB128(b.vPrevBase, b.vRdOff, rdLDS)
	if shiftOff == 0 {
		a.SMovB32(vmw_sBitShift, vmw_sTmp2)
	} else {
		a.SAddCoU32(vmw_sBitShift, vmw_sTmp2, rdna4.SImm(shiftOff))
	}
	a.SWaitDSCnt(0)

	a.VDualMovB32(b.vPrev1Base+0, rdna4.VReg(b.vPrevBase+0), b.vPrev1Base+1, rdna4.VReg(b.vPrevBase+1))
	a.VDualMovB32(b.vPrev1Base+2, rdna4.VReg(b.vPrevBase+2), b.vPrev1Base+3, rdna4.VReg(b.vPrevBase+3))
	a.VDualSubF32(b.vD0+0, sXCur, b.vCbBase+0, b.vD0+1, sXCur, b.vCbBase+2)
	a.VDualSubF32(b.vD0+2, sXCur, b.vCbBase+4, b.vD0+3, sXCur, b.vCbBase+6)
	a.VDualSubF32(b.vD1+0, sXCur, b.vCbBase+1, b.vD1+1, sXCur, b.vCbBase+3)
	a.VDualSubF32(b.vD1+2, sXCur, b.vCbBase+5, b.vD1+3, sXCur, b.vCbBase+7)
	a.VDualFmacF32(b.vPrevBase+0, rdna4.VReg(b.vD0+0), b.vD0+0, b.vPrevBase+1, rdna4.VReg(b.vD0+1), b.vD0+1)
	a.VDualFmacF32(b.vPrevBase+2, rdna4.VReg(b.vD0+2), b.vD0+2, b.vPrevBase+3, rdna4.VReg(b.vD0+3), b.vD0+3)
	a.VDualFmacF32(b.vPrev1Base+0, rdna4.VReg(b.vD1+0), b.vD1+0, b.vPrev1Base+1, rdna4.VReg(b.vD1+1), b.vD1+1)
	a.VDualFmacF32(b.vPrev1Base+2, rdna4.VReg(b.vD1+2), b.vD1+2, b.vPrev1Base+3, rdna4.VReg(b.vD1+3), b.vD1+3)

	if b.fastMode {
		for p := range uint32(4) {
			a.VAndOrB32(b.vD0+p, rdna4.VReg(b.vPrevBase+p), vmw_sNotPMask, rdna4.SImm(p))
			a.VAndOrB32(b.vD1+p, rdna4.VReg(b.vPrev1Base+p), vmw_sNotPMask, rdna4.SImm(p))
		}
		a.VMinU32(b.vD0+0, rdna4.VReg(b.vD0+0), b.vD0+1)
		a.VMinU32(b.vD1+0, rdna4.VReg(b.vD1+0), b.vD1+1)
		a.VMinU32(b.vD0+2, rdna4.VReg(b.vD0+2), b.vD0+3)
		a.VMinU32(b.vD1+2, rdna4.VReg(b.vD1+2), b.vD1+3)
		a.VMinU32(b.vD0+0, rdna4.VReg(b.vD0+0), b.vD0+2)
		a.VMinU32(b.vD1+0, rdna4.VReg(b.vD1+0), b.vD1+2)
		a.VAndB32(b.vD0+1, rdna4.SImm(3), b.vD0+0)
		a.VAndB32(b.vD1+1, rdna4.SImm(3), b.vD1+0)
		a.VAndB32(b.vBestCBase+0, vmw_sNotPMask, b.vD0+0)
		a.VAndB32(b.vBestCBase+1, vmw_sNotPMask, b.vD1+0)
		a.VLshlrevB32(b.vD0+2, vmw_sBitShift, b.vD0+1)
		a.VLshlrevB32(b.vD1+2, vmw_sBitShift, b.vD1+1)
		a.VOrB32(b.vHAccBase+0, rdna4.VReg(b.vHAccBase+0), b.vD0+2)
		a.VOrB32(b.vHAccBase+1, rdna4.VReg(b.vHAccBase+1), b.vD1+2)
	} else {
		prevRegs := [2]uint32{b.vPrevBase, b.vPrev1Base}
		dstRegs := [2]uint32{b.vD0, b.vD1}
		for k := range uint32(2) {
			pb, db := prevRegs[k], dstRegs[k]
			a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(pb+1), rdna4.VReg(pb+0))
			a.VCmpLtF32E64(vmw_sTmp1, rdna4.VReg(pb+3), rdna4.VReg(pb+2))
			a.VCndMaskB32E64(db+0, rdna4.VReg(pb+0), rdna4.VReg(pb+1), vmw_sTmp0)
			a.VCndMaskB32E64(b.vP0, rdna4.SImm(0), rdna4.SImm(1), vmw_sTmp0)
			a.VCndMaskB32E64(db+2, rdna4.VReg(pb+2), rdna4.VReg(pb+3), vmw_sTmp1)
			a.VCndMaskB32E64(b.vP2, rdna4.SImm(2), rdna4.SImm(3), vmw_sTmp1)
			a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(db+2), rdna4.VReg(db+0))
			a.VCndMaskB32E64(b.vBestCBase+k, rdna4.VReg(db+0), rdna4.VReg(db+2), vmw_sTmp0)
			a.VCndMaskB32E64(b.vBestP, rdna4.VReg(b.vP0), rdna4.VReg(b.vP2), vmw_sTmp0)
			a.VLshlrevB32(b.vT0, vmw_sBitShift, b.vBestP)
			a.VOrB32(b.vHAccBase+k, rdna4.VReg(b.vHAccBase+k), b.vT0)
		}
	}
	a.DSStoreB32(b.vWrOff, b.vBestCBase+0, wrLDS)
	a.DSStoreB32(b.vWrOff, b.vBestCBase+1, wrLDS+16)
}

func (b *viterbiMWRawBuilder) emitTrellisPass(pass int) {
	a := b.a
	pfx := fmt.Sprintf("p%d_", pass)
	b.emitInitPass(pass)
	a.SMovB32(vmw_sQ, rdna4.SImm(0))
	a.Label(pfx + "q_loop")
	if pass == 0 {
		a.SSubCoU32(vmw_sTmp0, rdna4.SImm(15), vmw_sQ)
		a.SAndB32(vmw_sTmp0, vmw_sTmp0, rdna4.SImm(31))
	} else {
		a.SSubCoU32(vmw_sTmp0, rdna4.SImm(31), vmw_sQ)
	}
	a.SLshlB32(vmw_sTmp0, vmw_sTmp0, rdna4.SImm(4))
	a.SAddCoU32(vmw_sPtrLo, vmw_sSrcBaseLo, vmw_sTmp0)
	a.SAddCoCiU32(vmw_sPtrHi, vmw_sSrcBH, rdna4.SImm(0))
	a.SLoadB128(vmw_sX0, vmw_sPtrLo, 0)

	if b.bits == 4 {
		a.SAndB32(vmw_sTmp0, vmw_sQ, rdna4.SImm(1))
		a.SCmpEqU32(vmw_sTmp0, rdna4.SImm(0))
		a.SCBranchSCC0(pfx + "keep_h")
		a.VMovB32(b.vHAccBase, rdna4.SImm(0))
		a.Label(pfx + "keep_h")
		a.SLshlB32(vmw_sTmp2, vmw_sTmp0, rdna4.SImm(4))
	} else {
		a.SAndB32(vmw_sTmp0, vmw_sQ, rdna4.SImm(3))
		a.SCmpEqU32(vmw_sTmp0, rdna4.SImm(0))
		a.SCBranchSCC0(pfx + "keep_h")
		a.VMovB32(b.vHAccBase+0, rdna4.SImm(0))
		a.VMovB32(b.vHAccBase+1, rdna4.SImm(0))
		a.Label(pfx + "keep_h")
		a.SLshlB32(vmw_sTmp2, vmw_sTmp0, rdna4.SImm(3))
	}
	a.SWaitKMCnt(0)

	for sub := range uint32(4) {
		rdLDS, wrLDS := b.ldsCost0, b.ldsCost1
		if (sub & 1) == 1 {
			rdLDS, wrLDS = b.ldsCost1, b.ldsCost0
		}
		if b.bits == 4 {
			b.emitSub4Bit(uint32(vmw_sX0)+(3-sub), sub*uint32(b.bits), rdLDS, wrLDS)
		} else {
			b.emitSub2Bit(uint32(vmw_sX0)+(3-sub), sub*uint32(b.bits), rdLDS, wrLDS)
		}
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	if b.bits == 4 {
		a.SAndB32(vmw_sTmp0, vmw_sQ, rdna4.SImm(1))
		a.SCmpEqU32(vmw_sTmp0, rdna4.SImm(1))
		a.SCBranchSCC0(pfx + "no_flush")
		if pass == 0 {
			a.SCmpLtU32(vmw_sQ, rdna4.SImm(16))
			a.SCBranchSCC1(pfx + "no_flush")
		}
		a.SLshrB32(vmw_sTmp1, vmw_sQ, rdna4.SImm(1))
		a.SLshlB32(vmw_sTmp1, vmw_sTmp1, rdna4.SImm(b.sShift+2))
		a.VAddNcU32(b.vT0, vmw_sTmp1, b.vHistOff)
		a.DSStoreB32(b.vT0, b.vHAccBase, b.ldsHist)
		a.Label(pfx + "no_flush")
	} else {
		a.SAndB32(vmw_sTmp0, vmw_sQ, rdna4.SImm(3))
		a.SCmpEqU32(vmw_sTmp0, rdna4.SImm(3))
		a.SCBranchSCC0(pfx + "no_flush")
		if pass == 0 {
			a.SCmpLtU32(vmw_sQ, rdna4.SImm(16))
			a.SCBranchSCC1(pfx + "no_flush")
		}
		a.SLshrB32(vmw_sTmp1, vmw_sQ, rdna4.SImm(2))
		a.SLshlB32(vmw_sTmp1, vmw_sTmp1, rdna4.SImm(b.sShift+2))
		a.VAddNcU32(b.vT0, vmw_sTmp1, b.vHistOff)
		a.DSStoreB64(b.vT0, b.vHAccBase, b.ldsHist)
		a.Label(pfx + "no_flush")
	}

	a.SAddCoU32(vmw_sQ, vmw_sQ, rdna4.SImm(1))
	a.SCmpLtU32(vmw_sQ, rdna4.SImm(32))
	a.SCBranchSCC1(pfx + "q_loop")
	a.SWaitDSCnt(0)
	a.SBarrier()
}

func (b *viterbiMWRawBuilder) emitPass0ReduceAndTB() {
	a := b.a
	if b.bits == 4 {
		a.VMovB32(b.vD0+0, rdna4.VReg(b.vBestCBase))
		a.VMovB32(b.vD0+1, rdna4.VReg(b.vLid))
	} else {
		a.VLshlrevB32(b.vD0+1, rdna4.SImm(1), b.vLid)
		a.VAddNcU32(b.vD0+2, rdna4.SImm(1), b.vD0+1)
		a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(b.vBestCBase+1), rdna4.VReg(b.vBestCBase+0))
		a.VCndMaskB32E64(b.vD0+0, rdna4.VReg(b.vBestCBase+0), rdna4.VReg(b.vBestCBase+1), vmw_sTmp0)
		a.VCndMaskB32E64(b.vD0+1, rdna4.VReg(b.vD0+1), rdna4.VReg(b.vD0+2), vmw_sTmp0)
	}
	for _, sh := range []uint32{1, 2, 4, 8, 16} {
		switch sh {
		case 1:
			a.VMovB32DPP(b.vD0+2, b.vD0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VMovB32DPP(b.vD0+3, b.vD0+1, rdna4.DPPQuadPerm(1, 0, 3, 2))
		case 2:
			a.VMovB32DPP(b.vD0+2, b.vD0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VMovB32DPP(b.vD0+3, b.vD0+1, rdna4.DPPQuadPerm(2, 3, 0, 1))
		case 4:
			a.VPermLane16B32(b.vD0+2, b.vD0+0, vmw_sPermX4Lo, vmw_sPX4Hi)
			a.VPermLane16B32(b.vD0+3, b.vD0+1, vmw_sPermX4Lo, vmw_sPX4Hi)
		case 8:
			a.VPermLane16B32(b.vD0+2, b.vD0+0, vmw_sPermX8Lo, vmw_sPX8Hi)
			a.VPermLane16B32(b.vD0+3, b.vD0+1, vmw_sPermX8Lo, vmw_sPX8Hi)
		case 16:
			a.VPermLaneX16B32(b.vD0+2, b.vD0+0, rdna4.SImm(0), rdna4.SImm(0))
			a.VPermLaneX16B32(b.vD0+3, b.vD0+1, rdna4.SImm(0), rdna4.SImm(0))
		}
		a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(b.vD0+2), rdna4.VReg(b.vD0+0))
		a.VCmpE64(0x12, vmw_sTmp1, rdna4.VReg(b.vD0+2), rdna4.VReg(b.vD0+0))
		a.VCmpE64(0x49, vmw_sTmp2, rdna4.VReg(b.vD0+3), rdna4.VReg(b.vD0+1))
		a.SAndB32(vmw_sTmp1, vmw_sTmp1, vmw_sTmp2)
		a.SOrB32(vmw_sTmp0, vmw_sTmp0, vmw_sTmp1)
		a.VCndMaskB32E64(b.vD0+0, rdna4.VReg(b.vD0+0), rdna4.VReg(b.vD0+2), vmw_sTmp0)
		a.VCndMaskB32E64(b.vD0+1, rdna4.VReg(b.vD0+1), rdna4.VReg(b.vD0+3), vmw_sTmp0)
	}
	a.SAndSaveExecB32(vmw_sSaveExec, rdna4.SImm(1))
	a.SLshlB32(vmw_sTmp0, vmw_sWaveID, rdna4.SImm(3))
	a.VMovB32(b.vT0, vmw_sTmp0)
	a.DSStoreB64(b.vT0, b.vD0, b.ldsRed)
	a.SMovB32(rdna4.RegExecLo, vmw_sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(vmw_sWaveID, rdna4.SImm(0))
	a.SCBranchSCC0("p0_tb_skip")
	a.SAndSaveExecB32(vmw_sSaveExec, rdna4.SImm(1))
	a.VMovB32(b.vT0, rdna4.SImm(0))
	a.DSLoadB64(b.vD0, b.vT0, b.ldsRed)
	a.SWaitDSCnt(0)
	for w := uint32(1); w < b.nWaves; w++ {
		a.DSLoadB64(b.vD0+2, b.vT0, b.ldsRed+uint16(w*8))
		a.SWaitDSCnt(0)
		a.VCmpLtF32E64(vmw_sTmp0, rdna4.VReg(b.vD0+2), rdna4.VReg(b.vD0+0))
		a.VCmpE64(0x12, vmw_sTmp1, rdna4.VReg(b.vD0+2), rdna4.VReg(b.vD0+0))
		a.VCmpE64(0x49, vmw_sTmp2, rdna4.VReg(b.vD0+3), rdna4.VReg(b.vD0+1))
		a.SAndB32(vmw_sTmp1, vmw_sTmp1, vmw_sTmp2)
		a.SOrB32(vmw_sTmp0, vmw_sTmp0, vmw_sTmp1)
		a.VCndMaskB32E64(b.vD0+0, rdna4.VReg(b.vD0+0), rdna4.VReg(b.vD0+2), vmw_sTmp0)
		a.VCndMaskB32E64(b.vD0+1, rdna4.VReg(b.vD0+1), rdna4.VReg(b.vD0+3), vmw_sTmp0)
	}
	a.SMovB32Lit(vmw_sQ, 127)
	a.Label("p0_tb_loop")
	a.SLshrB32(vmw_sTmp0, vmw_sQ, rdna4.SImm(b.stepDivShift))
	a.SLshlB32(vmw_sTmp0, vmw_sTmp0, rdna4.SImm(b.sShift))
	a.VAddNcU32(b.vD0+0, vmw_sTmp0, b.vD0+1)
	a.VLshlrevB32(b.vD0+0, rdna4.SImm(2), b.vD0+0)
	a.DSLoadB32(b.vD0+2, b.vD0+0, b.ldsHist)
	a.SAndB32(vmw_sTmp1, vmw_sQ, rdna4.SImm(b.stepModMask))
	a.SLshlB32(vmw_sTmp1, vmw_sTmp1, rdna4.SImm(b.stepBitMul))
	a.SWaitDSCnt(0)
	a.VLshrrevB32(b.vD0+2, vmw_sTmp1, b.vD0+2)
	a.VAndB32(b.vD0+2, rdna4.SImm(b.p-1), b.vD0+2)
	a.VLshlAddU32(b.vD0+1, rdna4.VReg(b.vD0+2), rdna4.SImm(b.sShift), rdna4.VReg(b.vD0+1))
	a.VLshrrevB32(b.vD0+1, rdna4.SImm(uint32(b.bits)), b.vD0+1)
	a.SSubCoU32(vmw_sQ, vmw_sQ, rdna4.SImm(1))
	a.SCmpGeU32Lit(vmw_sQ, 64)
	a.SCBranchSCC1("p0_tb_loop")
	a.VMovB32(b.vT0, rdna4.SImm(0))
	a.DSStoreB32(b.vT0, b.vD0+1, b.ldsRed+32)
	a.SMovB32(rdna4.RegExecLo, vmw_sSaveExec)
	a.SWaitDSCnt(0)
	a.Label("p0_tb_skip")
	a.SBarrier()
}

func (b *viterbiMWRawBuilder) emitPass1TBAndStore() {
	a := b.a
	a.SCmpEqU32(vmw_sWaveID, rdna4.SImm(0))
	a.SCBranchSCC0("p1_tb_skip")
	a.SAndSaveExecB32(vmw_sSaveExec, rdna4.SImm(1))
	a.VMovB32(b.vD0+1, vmw_sSelSt)
	a.VMovB32(b.vD0+2, rdna4.SImm(0))
	a.SMovB32(vmw_sQ, rdna4.SImm(0))
	a.Label("p1_tb_loop")
	a.SMovB32Lit(vmw_sTmp2, 127)
	a.SSubCoU32(vmw_sTmp2, vmw_sTmp2, vmw_sQ)
	a.SLshrB32(vmw_sTmp0, vmw_sTmp2, rdna4.SImm(b.stepDivShift))
	a.SLshlB32(vmw_sTmp0, vmw_sTmp0, rdna4.SImm(b.sShift))
	a.VAddNcU32(b.vD0+0, vmw_sTmp0, b.vD0+1)
	a.VLshlrevB32(b.vD0+0, rdna4.SImm(2), b.vD0+0)
	a.DSLoadB32(b.vBestP, b.vD0+0, b.ldsHist)
	a.VAndB32(b.vD0+3, rdna4.SImm(b.p-1), b.vD0+1)
	a.SAndB32(vmw_sTmp0, vmw_sQ, rdna4.SImm(b.stepModMask))
	a.SCmpEqU32(vmw_sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("p1_pack_or")
	a.VMovB32(b.vD0+2, rdna4.VReg(b.vD0+3))
	a.SBranch("p1_pack_done")
	a.Label("p1_pack_or")
	a.SLshlB32(vmw_sTmp1, vmw_sTmp0, rdna4.SImm(b.stepBitMul))
	a.VLshlrevB32(b.vD0+3, vmw_sTmp1, b.vD0+3)
	a.VOrB32(b.vD0+2, rdna4.VReg(b.vD0+2), b.vD0+3)
	a.Label("p1_pack_done")
	a.SCmpEqU32(vmw_sTmp0, rdna4.SImm(b.stepModMask))
	a.SCBranchSCC0("p1_tb_no_flush")
	a.SLshrB32(vmw_sTmp1, vmw_sQ, rdna4.SImm(b.stepDivShift))
	a.SAddCoU32Lit(vmw_sTmp1, vmw_sTmp1, b.lastHistWordOff)
	a.SLshlB32(vmw_sTmp1, vmw_sTmp1, rdna4.SImm(2))
	a.VMovB32(b.vD0+0, vmw_sTmp1)
	a.DSStoreB32(b.vD0+0, b.vD0+2, b.ldsHist)
	a.Label("p1_tb_no_flush")
	a.SAndB32(vmw_sTmp1, vmw_sTmp2, rdna4.SImm(b.stepModMask))
	a.SLshlB32(vmw_sTmp1, vmw_sTmp1, rdna4.SImm(b.stepBitMul))
	a.SWaitDSCnt(0)
	a.VLshrrevB32(b.vBestP, vmw_sTmp1, b.vBestP)
	a.VAndB32(b.vBestP, rdna4.SImm(b.p-1), b.vBestP)
	a.VLshlAddU32(b.vD0+1, rdna4.VReg(b.vBestP), rdna4.SImm(b.sShift), rdna4.VReg(b.vD0+1))
	a.VLshrrevB32(b.vD0+1, rdna4.SImm(uint32(b.bits)), b.vD0+1)
	a.SAddCoU32(vmw_sQ, vmw_sQ, rdna4.SImm(1))
	a.SCmpLtU32Lit(vmw_sQ, 128)
	a.SCBranchSCC1("p1_tb_loop")
	a.SWaitDSCnt(0)
	a.SMovB32(rdna4.RegExecLo, vmw_sSaveExec)
	b.emitWriteGlobal()
}

func (b *viterbiMWRawBuilder) emitWriteGlobal() {
	a := b.a
	a.SLshrB32(vmw_sTmp0, vmw_sPos, rdna4.SImm(2))
	a.SLshlB32(vmw_sTmp1, vmw_sTmp0, rdna4.SImm(2))
	a.SAddCoU32(vmw_sPtrLo, vmw_sP2SLo, vmw_sTmp1)
	a.SAddCoCiU32(vmw_sPtrHi, vmw_sP2SHi, rdna4.SImm(0))
	a.SLoadB32(vmw_sTmp1, vmw_sPtrLo, 0)
	a.SMovB32(vmw_sEffCodeLo, vmw_sCodeLo)
	a.SMovB32(vmw_sEffCH, vmw_sCodeHi)
	a.SMovB32(vmw_sEffScLo, vmw_sScLo)
	a.SMovB32(vmw_sEffScHi, vmw_sScHi)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(vmw_sTmp1, vmw_sNegOne)
	a.SCBranchSCC0("store_vram")
	a.SOrB32(vmw_sTmp2, vmw_sSysDirLo, vmw_sSysDH)
	a.SCmpEqU32(vmw_sTmp2, rdna4.SImm(0))
	a.SCBranchSCC1("store_vram")

	a.SLshrB32(vmw_sTmp2, vmw_sTmp0, rdna4.SImm(KVSysSegShift))
	a.SLshlB32(vmw_sTmp2, vmw_sTmp2, rdna4.SImm(2))
	a.SAddCoU32(vmw_sTmp2, vmw_sTmp2, vmw_sSide)
	a.SLshlB32(vmw_sTmp2, vmw_sTmp2, rdna4.SImm(3))
	a.SAddCoU32(vmw_sPtrLo, vmw_sSysDirLo, vmw_sTmp2)
	a.SAddCoCiU32(vmw_sPtrHi, vmw_sSysDH, rdna4.SImm(0))
	a.SLoadB64(vmw_sEffCodeLo, vmw_sPtrLo, 0)
	a.SLoadB64(vmw_sEffScLo, vmw_sPtrLo, 16)
	a.SAndB32Lit(vmw_sTmp1, vmw_sTmp0, KVSysSegMask)
	a.SWaitKMCnt(0)

	a.Label("store_vram")
	a.SLshlB32(vmw_sTmp0, vmw_sTmp1, rdna4.SImm(1))
	a.SAddCoU32(vmw_sTmp0, vmw_sTmp0, vmw_sKvh)
	a.SLshlB32(vmw_sTmp0, vmw_sTmp0, rdna4.SImm(2))
	a.SAndB32(vmw_sTmp2, vmw_sPos, rdna4.SImm(3))
	a.SOrB32(vmw_sTmp0, vmw_sTmp0, vmw_sTmp2)
	a.SMovB32Lit(vmw_sTmp2, b.nWordsHalf*2*4)
	a.SMulI32(vmw_sTmp1, vmw_sTmp0, vmw_sTmp2)
	a.SMulHiU32(vmw_sTmp2, vmw_sTmp0, vmw_sTmp2)
	a.SAddCoU32(vmw_sEffCodeLo, vmw_sEffCodeLo, vmw_sTmp1)
	a.SAddCoCiU32(vmw_sEffCH, vmw_sEffCH, vmw_sTmp2)
	a.SMulI32Lit(vmw_sTmp1, vmw_sHalf, b.nWordsHalf*4)
	a.SAddCoU32(vmw_sEffCodeLo, vmw_sEffCodeLo, vmw_sTmp1)
	a.SAddCoCiU32(vmw_sEffCH, vmw_sEffCH, rdna4.SImm(0))

	a.VCmpGtU32(rdna4.SImm(b.nWordsHalf), b.vLid)
	a.SAndSaveExecB32(vmw_sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(b.vD0+0, rdna4.SImm(2), b.vLid)
	a.DSLoadB32(b.vD0+1, b.vD0+0, b.ldsHist+uint16(b.lastHistWordOff*4))
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(b.vD0+0, b.vD0+1, vmw_sEffCodeLo, 0)
	a.SMovB32(rdna4.RegExecLo, vmw_sSaveExec)

	a.SCmpEqU32(vmw_sHalf, rdna4.SImm(0))
	a.SCBranchSCC0("p1_tb_skip")
	a.SLshlB32(vmw_sTmp1, vmw_sRowIdx, rdna4.SImm(2))
	a.SAddCoU32(vmw_sPtrLo, vmw_sResScLo, vmw_sTmp1)
	a.SAddCoCiU32(vmw_sPtrHi, vmw_sResScHi, rdna4.SImm(0))
	a.SLoadB32(vmw_sTmp2, vmw_sPtrLo, 0)
	a.SLshlB32(vmw_sTmp1, vmw_sTmp0, rdna4.SImm(2))
	a.SLshrB32(vmw_sTmp0, vmw_sTmp0, rdna4.SImm(30))
	a.SAddCoU32(vmw_sEffScLo, vmw_sEffScLo, vmw_sTmp1)
	a.SAddCoCiU32(vmw_sEffScHi, vmw_sEffScHi, vmw_sTmp0)
	a.SWaitKMCnt(0)

	a.SAndSaveExecB32(vmw_sSaveExec, rdna4.SImm(1))
	a.VMovB32(b.vD0+0, rdna4.SImm(0))
	a.VMovB32(b.vD0+1, vmw_sTmp2)
	a.GlobalStoreB32(b.vD0+0, b.vD0+1, vmw_sEffScLo, 0)
	a.SMovB32(rdna4.RegExecLo, vmw_sSaveExec)
	a.Label("p1_tb_skip")
}

func (b *viterbiMWRawBuilder) emitPrologueAndCodebook() {
	a := b.a
	a.VMovB32(b.vLid, rdna4.VReg(0))
	a.SMovB32(vmw_sWg, rdna4.RegTTmp9)
	a.VLshrrevB32(b.vT0, rdna4.SImm(5), b.vLid)
	a.VReadFirstLaneB32(vmw_sWaveID, b.vT0)

	a.SLoadB128(vmw_sResNormLo, 0, 0x00)
	a.SLoadB128(vmw_sCbLo, 0, 0x10)
	a.SLoadB128(vmw_sScLo, 0, 0x20)
	a.SLoadB128(vmw_sSysDirLo, 0, 0x30)
	a.SLoadB64(vmw_sTotalJobs, 0, 0x40)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(vmw_sFInf, math.Float32bits(float32(1e30)))
	a.SMovB32Lit(vmw_sNegOne, 0xFFFFFFFF)
	a.SMovB32Lit(vmw_sNotPMask, ^(b.p - 1))
	a.SMovB32Lit(vmw_sPermX4Lo, 0x32107654)
	a.SMovB32Lit(vmw_sPX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(vmw_sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(vmw_sPX8Hi, 0x76543210)

	if b.bits == 4 {
		a.VAndB32(b.vT0, rdna4.SImm(3), b.vLid)
		a.VLshlrevB32(b.vWrOff, rdna4.SImm(4), b.vT0)
		a.VLshrrevB32(b.vT0, rdna4.SImm(2), b.vLid)
		a.VAddNcU32(b.vWrOff, rdna4.VReg(b.vWrOff), b.vT0)
		a.VLshlrevB32(b.vWrOff, rdna4.SImm(2), b.vWrOff)
		a.VLshrrevB32(b.vRdOff, rdna4.SImm(4), b.vLid)
		a.VLshlrevB32(b.vRdOff, rdna4.SImm(6), b.vRdOff)
		a.VLshlrevB32(b.vHistOff, rdna4.SImm(2), b.vLid)
		a.SClause(15)
		for p := range uint32(16) {
			a.GlobalLoadB32(b.vCbBase+p, b.vHistOff, vmw_sCbLo, int32(p*b.s*4))
		}
	} else {
		a.VLshlrevB32(b.vP0, rdna4.SImm(1), b.vLid)
		a.VAndB32(b.vT0, rdna4.SImm(63), b.vP0)
		a.VLshlrevB32(b.vWrOff, rdna4.SImm(2), b.vT0)
		a.VLshrrevB32(b.vT0, rdna4.SImm(6), b.vP0)
		a.VAddNcU32(b.vWrOff, rdna4.VReg(b.vWrOff), b.vT0)
		a.VLshlrevB32(b.vWrOff, rdna4.SImm(2), b.vWrOff)
		a.VLshrrevB32(b.vRdOff, rdna4.SImm(1), b.vLid)
		a.VLshlrevB32(b.vRdOff, rdna4.SImm(4), b.vRdOff)
		a.VLshlrevB32(b.vHistOff, rdna4.SImm(3), b.vLid)
		a.SClause(3)
		for p := range uint32(4) {
			a.GlobalLoadB64(b.vCbBase+p*2, b.vHistOff, vmw_sCbLo, int32(p*b.s*4))
		}
	}
	a.SWaitLoadCnt(0)
}

func buildSealKVViterbiMWRawSpec(bits int, fastMode bool) rdna4.KernelSpec {
	var b viterbiMWRawBuilder
	b.init(bits, fastMode)
	a := b.a
	b.emitPrologueAndCodebook()

	a.SCmpGtU32(vmw_sTotalJobs, rdna4.SImm(0))
	a.SCSelectB32(vmw_sHasP, rdna4.SImm(1), rdna4.SImm(0))
	a.SAddCoU32(vmw_sTmp0, vmw_sWg, rdna4.SImm(1))
	a.SCmpLgU32(vmw_sHasP, rdna4.SImm(0))
	a.SCSelectB32(vmw_sLoopEnd, vmw_sTotalJobs, vmw_sTmp0)
	a.SCSelectB32(vmw_sLoopStep, vmw_sGridStride, rdna4.SImm(1))
	a.SMovB32(vmw_sJob, vmw_sWg)
	a.SCmpGeU32(vmw_sJob, vmw_sLoopEnd)
	a.SCBranchSCC1("done_all")

	a.Label("job_loop")
	a.SAndB32(vmw_sHalf, vmw_sJob, rdna4.SImm(1))
	a.SLshrB32(vmw_sKvh, vmw_sJob, rdna4.SImm(1))
	a.SAndB32(vmw_sKvh, vmw_sKvh, rdna4.SImm(1))
	a.SLshrB32(vmw_sTmp0, vmw_sJob, rdna4.SImm(2))
	a.SAddCoU32(vmw_sPos, vmw_sStartTok, vmw_sTmp0)
	a.SLshlB32(vmw_sRowIdx, vmw_sTmp0, rdna4.SImm(1))
	a.SAddCoU32(vmw_sRowIdx, vmw_sRowIdx, vmw_sKvh)
	a.SLshlB32(vmw_sRowIdx, vmw_sRowIdx, rdna4.SImm(1))
	a.SAddCoU32(vmw_sRowIdx, vmw_sRowIdx, vmw_sSide)
	a.SLshlB32(vmw_sTmp0, vmw_sRowIdx, rdna4.SImm(10))
	a.SLshrB32(vmw_sTmp1, vmw_sRowIdx, rdna4.SImm(22))
	a.SLshlB32(vmw_sTmp2, vmw_sHalf, rdna4.SImm(9))
	a.SAddCoU32(vmw_sTmp0, vmw_sTmp0, vmw_sTmp2)
	a.SAddCoCiU32(vmw_sTmp1, vmw_sTmp1, rdna4.SImm(0))
	a.SAddCoU32(vmw_sSrcBaseLo, vmw_sResNormLo, vmw_sTmp0)
	a.SAddCoCiU32(vmw_sSrcBH, vmw_sResNH, vmw_sTmp1)

	b.emitTrellisPass(0)
	b.emitPass0ReduceAndTB()
	a.VMovB32(b.vT0, rdna4.SImm(0))
	a.DSLoadB32(b.vD0+0, b.vT0, b.ldsRed+32)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(vmw_sSelSt, b.vD0+0)
	a.SBarrier()
	b.emitTrellisPass(1)
	b.emitPass1TBAndStore()

	a.SAddCoU32(vmw_sJob, vmw_sJob, vmw_sLoopStep)
	a.SCmpLtU32(vmw_sJob, vmw_sLoopEnd)
	a.SCBranchSCC0("done_all")
	a.SBarrier()
	a.SBranch("job_loop")
	a.Label("done_all")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	name := fmt.Sprintf("sealkv_viterbi_v2_mw_%db", bits)
	if fastMode {
		name = fmt.Sprintf("sealkv_viterbi_v3fast_mw_%db", bits)
	}
	if err != nil {
		panic(fmt.Sprintf("buildSealKVViterbiMWRawSpec(%d,%v): %v", bits, fastMode, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   b.vgprCount,
		SGPRCount:   64,
		LDSBytes:    b.ldsBytes,
		KernargSize: 72,
		MaxWGSize:   b.localX,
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
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
