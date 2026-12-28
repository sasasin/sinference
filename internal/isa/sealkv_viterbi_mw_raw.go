package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildSealKVViterbiEncodeV2MWRawSpec emits a high-occupancy cooperative multi-wave pure-Go RDNA4
// (gfx1201) kernel for 100% SHA-256 bit-exact two-pass tail-biting L=10 CPTC Viterbi encoding:
//   - 4-bit (S=64, P=16): localX=64 (2 Wave32/WG, 1 state/lane, VGPR=48, LDS=4,672 B -> 26 waves/CU)
//     Transposed smemCost[(s&3)*16 + (s>>2)] turns predecessor gathers into 4x half-wave-uniform
//     bank-conflict-free DSLoadB128 broadcasts!
//   - 2-bit (S=256, P=4): localX=128 (4 Wave32/WG, 2 states/lane s0=2*lid, s1=2*lid+1, VGPR=32,
//     LDS=10,304 B -> 24 waves/CU vs 7 waves/CU single-wave)
//     Transposed smemCost[(s&63)*4 + (s>>6)] turns predecessor gathers into a SINGLE DSLoadB128!
//
// Pass-0 runs the full 128 steps (pass0Q=32) for 100% bit-exact parity with sealKVViterbiEncodeV2.
func BuildSealKVViterbiEncodeV2MWRawSpec(bits int) rdna4.KernelSpec {
	return buildSealKVViterbiMWRawSpec(bits, false)
}

// BuildSealKVViterbiEncodeV3FastMWRawSpec emits the packed VAndOrB32 + VMinU32 cooperative
// multi-wave Viterbi kernel, 100% SHA-256 bit-exact with sealKVViterbiEncodeV2(bits, true).
func BuildSealKVViterbiEncodeV3FastMWRawSpec(bits int) rdna4.KernelSpec {
	return buildSealKVViterbiMWRawSpec(bits, true)
}

func buildSealKVViterbiMWRawSpec(bits int, fastMode bool) rdna4.KernelSpec {
	if bits != 4 && bits != 2 {
		panic(fmt.Sprintf("buildSealKVViterbiMWRawSpec: unsupported bits=%d", bits))
	}
	P := uint32(1) << bits
	S := uint32(1024) / P
	nWaves := uint32(4)
	if bits == 4 {
		nWaves = 2
	}
	localX := uint32(32) * nWaves
	stepsPerWord := uint32(32 / bits)
	wordsPerState := uint32(128) / stepsPerWord
	histWords := wordsPerState * S
	lastHistWordOff := (wordsPerState - 1) * S
	nWordsHalf := uint32(4 * bits)

	sShift := uint32(6)
	if S == 256 {
		sShift = 8
	}
	stepDivShift := uint32(3)
	stepModMask := uint32(7)
	stepBitMul := uint32(2)
	if bits == 2 {
		stepDivShift = 4
		stepModMask = 15
		stepBitMul = 1
	}

	// LDS layout:
	//   4-bit: hist=4,096 B, cost0=256 B, cost1=256 B, red=64 B -> 4,672 B (13 WGs/CU x 2W = 26 W/CU)
	//   2-bit: hist=8,192 B, cost0=1,024 B, cost1=1,024 B, red=64 B -> 10,304 B (6 WGs/CU x 4W = 24 W/CU)
	ldsHist := uint16(0)
	ldsCost0 := uint16(histWords * 4)
	ldsCost1 := ldsCost0 + uint16(S*4)
	ldsRed := ldsCost1 + uint16(S*4)
	ldsBytes := uint32(ldsRed) + 64

	// SGPR layout (same 64 SGPR budget as single-wave; sWaveID uses s46)
	const (
		sWg                    = 2
		sResNormLo, sResNormHi = 4, 5   // 0x00
		sResScLo, sResScHi     = 6, 7   // 0x08
		sCbLo, sCbHi           = 8, 9   // 0x10
		sCodeLo, sCodeHi       = 10, 11 // 0x18
		sScLo, sScHi           = 12, 13 // 0x20
		sP2SLo, sP2SHi         = 14, 15 // 0x28
		sSysDirLo, sSysDirHi   = 16, 17 // 0x30
		sStartTok              = 18     // 0x38
		sSide                  = 19     // 0x3C
		sTotalJobs             = 20     // 0x40
		sGridStride            = 21     // 0x44
		sJob                   = 22
		sLoopEnd               = 23
		sLoopStep              = 24
		sHasPers               = 25
		sHalf                  = 26
		sKvh                   = 27
		sPos                   = 28
		sRowIdx                = 29
		sQ                     = 30
		sBitShift              = 31
		sSrcBaseLo, sSrcBaseHi = 32, 33
		sPtrLo, sPtrHi         = 34, 35
		sX0, sX1, sX2, sX3     = 36, 37, 38, 39
		sSelSt                 = 40
		sTmp0                  = 41
		sTmp1                  = 42
		sTmp2                  = 43
		sSaveExec              = 44
		sFInf                  = 45
		sWaveID                = 46
		sPermX4Lo              = 48
		sPermX4Hi              = 49
		sPermX8Lo              = 50
		sPermX8Hi              = 51
		sEffCodeLo, sEffCodeHi = 52, 53
		sEffScLo, sEffScHi     = 54, 55
		sNegOne                = 56
		sNotPMask              = 57
	)

	// VGPR layout:
	//   4-bit (VGPR=48):
	//     v[0:15]  : vCb[0..15] (16x GlobalLoadB32)
	//     v[16:31] : vPrev[0..15] (4x DSLoadB128, 4-aligned; updated in-place via VOPD fmac!)
	//     v32: vBestC, v33: vHAcc
	//     v[34:37] : vD0..vD3 (even-aligned at v34 for DSStoreB64 red!)
	//     v38: vLid, v39: vRdOff, v40: vWrOff, v41: vBestP, v42: vP0, v43: vP2, v44: vT0, v45: vHistOff
	//     v[46:47] : vD4, vD5 (second VOPD sub buffer? keep VGPR=48 with 4-way pipeline -> v[34:37] + v[46:47])
	//   2-bit (VGPR=40, still 6 WGs/CU x 4W = 24 waves/CU LDS-bound!):
	//     v[0:7]   : vCb[0..7] (4x GlobalLoadB64, 2 states/lane)
	//     v[8:11]  : vPrev0[0..3] (1x DSLoadB128, 4-aligned; k=0 VOPD fmac in-place!)
	//     v[12:13] : vBestC0, vBestC1
	//     v[14:15] : vHAcc0, vHAcc1
	//     v[16:19] : vD0..vD3 (k=0)
	//     v[20:23] : vD4..vD7 (k=1)
	//     v[24:27] : vPrev1[0..3] (k=1 copy via 2x VDualMovB32; VOPD fmac in-place!)
	//     v28: vLid, v29: vRdOff, v30: vWrOff, v31: vBestP, v32: vP0, v33: vP2, v34: vT0, v35: vHistOff
	var (
		vCbBase, vPrevBase, vPrev1Base, vBestCBase, vHAccBase, vD0, vD1 uint32
		vLid, vRdOff, vWrOff, vBestP, vP0, vP2, vT0                     uint32
		vHistOff                                                        uint32
		vgprCount                                                       uint32
	)
	if bits == 4 {
		vCbBase = 0
		vPrevBase = 16
		vPrev1Base = 16
		vBestCBase = 32
		vHAccBase = 33
		vD0 = 34
		vD1 = 34
		vLid = 38
		vRdOff = 39
		vWrOff = 40
		vBestP = 41
		vP0 = 42
		vP2 = 43
		vT0 = 44
		vHistOff = 45
		vgprCount = 48
	} else {
		vCbBase = 0
		vPrevBase = 8
		vBestCBase = 12
		vHAccBase = 14
		vD0 = 16
		vD1 = 20
		vPrev1Base = 24
		vLid = 28
		vRdOff = 29
		vWrOff = 30
		vBestP = 31
		vP0 = 32
		vP2 = 33
		vT0 = 34
		vHistOff = 35
		vgprCount = 40
	}

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWg, rdna4.RegTTmp9)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sWaveID, vT0)

	// Load 72 B kernargs
	a.SLoadB128(sResNormLo, 0, 0x00)
	a.SLoadB128(sCbLo, 0, 0x10)
	a.SLoadB128(sScLo, 0, 0x20)
	a.SLoadB128(sSysDirLo, 0, 0x30)
	a.SLoadB64(sTotalJobs, 0, 0x40)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(sFInf, math.Float32bits(float32(1e30)))
	a.SMovB32Lit(sNegOne, 0xFFFFFFFF)
	a.SMovB32Lit(sNotPMask, ^uint32(P-1))
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)

	// Compute transposed cost LDS offsets + history write offset + preload codebook ONCE into VGPRs!
	if bits == 4 {
		// s = lid (0..63)
		// wrIdx = (s & 3)*16 + (s >> 2) -> vWrOff = wrIdx << 2
		a.VAndB32(vT0, rdna4.SImm(3), vLid)
		a.VLshlrevB32(vWrOff, rdna4.SImm(4), vT0)
		a.VLshrrevB32(vT0, rdna4.SImm(2), vLid)
		a.VAddNcU32(vWrOff, rdna4.VReg(vWrOff), vT0)
		a.VLshlrevB32(vWrOff, rdna4.SImm(2), vWrOff)
		// g = s >> 4 (0..3) -> vRdOff = g * 64 B (16 floats contiguous per group!)
		a.VLshrrevB32(vRdOff, rdna4.SImm(4), vLid)
		a.VLshlrevB32(vRdOff, rdna4.SImm(6), vRdOff)
		// vHistOff = lid * 4 B
		a.VLshlrevB32(vHistOff, rdna4.SImm(2), vLid)
		// vCb[p] = cb[p*64 + lid]
		a.SClause(15)
		for p := uint32(0); p < 16; p++ {
			a.GlobalLoadB32(vCbBase+p, vHistOff, sCbLo, int32(p*S*4))
		}
	} else {
		// s0 = 2*lid, s1 = 2*lid+1 (0..255)
		// wrIdx0 = (s0 & 63)*4 + (s0 >> 6) -> vWrOff = wrIdx0 << 2; wrIdx1 = wrIdx0 + 4 (+16 B)
		a.VLshlrevB32(vP0, rdna4.SImm(1), vLid) // s0
		a.VAndB32(vT0, rdna4.SImm(63), vP0)
		a.VLshlrevB32(vWrOff, rdna4.SImm(2), vT0)
		a.VLshrrevB32(vT0, rdna4.SImm(6), vP0)
		a.VAddNcU32(vWrOff, rdna4.VReg(vWrOff), vT0)
		a.VLshlrevB32(vWrOff, rdna4.SImm(2), vWrOff)
		// g = s0 >> 2 = lid >> 1 (0..63) -> vRdOff = g * 16 B (4 floats contiguous!)
		a.VLshrrevB32(vRdOff, rdna4.SImm(1), vLid)
		a.VLshlrevB32(vRdOff, rdna4.SImm(4), vRdOff)
		// vHistOff = lid * 8 B
		a.VLshlrevB32(vHistOff, rdna4.SImm(3), vLid)
		// vCb[p*2..p*2+1] = cb[p*256 + 2*lid .. +1]
		a.SClause(3)
		for p := uint32(0); p < 4; p++ {
			a.GlobalLoadB64(vCbBase+p*2, vHistOff, sCbLo, int32(p*S*4))
		}
	}
	a.SWaitLoadCnt(0)

	// Persistent loop bounds: hasPers = (totalJobs > 0)
	a.SCmpGtU32(sTotalJobs, rdna4.SImm(0))
	a.SCSelectB32(sHasPers, rdna4.SImm(1), rdna4.SImm(0))
	a.SAddCoU32(sTmp0, sWg, rdna4.SImm(1))
	a.SCmpLgU32(sHasPers, rdna4.SImm(0))
	a.SCSelectB32(sLoopEnd, sTotalJobs, sTmp0)
	a.SCSelectB32(sLoopStep, sGridStride, rdna4.SImm(1))
	a.SMovB32(sJob, sWg)

	a.SCmpGeU32(sJob, sLoopEnd)
	a.SCBranchSCC1("done_all")

	emitTrellisPass := func(pass int) {
		pfx := fmt.Sprintf("p%d_", pass)
		if pass == 0 {
			if bits == 4 {
				a.VMovB32(vBestCBase, rdna4.SImm(0))
				a.DSStoreB32(vWrOff, vBestCBase, ldsCost0)
			} else {
				a.VMovB32(vBestCBase+0, rdna4.SImm(0))
				a.VMovB32(vBestCBase+1, rdna4.SImm(0))
				a.DSStoreB32(vWrOff, vBestCBase+0, ldsCost0)
				a.DSStoreB32(vWrOff, vBestCBase+1, ldsCost0+16)
			}
		} else {
			if bits == 4 {
				a.VCmpEqU32(sSelSt, vLid)
				a.VCndMaskB32E64(vBestCBase, sFInf, rdna4.SImm(0), rdna4.RegVccLo)
				a.DSStoreB32(vWrOff, vBestCBase, ldsCost0)
			} else {
				a.VLshlrevB32(vT0, rdna4.SImm(1), vLid)
				a.VCmpEqU32(sSelSt, vT0)
				a.VCndMaskB32E64(vBestCBase+0, sFInf, rdna4.SImm(0), rdna4.RegVccLo)
				a.VAddNcU32(vT0, rdna4.SImm(1), vT0)
				a.VCmpEqU32(sSelSt, vT0)
				a.VCndMaskB32E64(vBestCBase+1, sFInf, rdna4.SImm(0), rdna4.RegVccLo)
				a.DSStoreB32(vWrOff, vBestCBase+0, ldsCost0)
				a.DSStoreB32(vWrOff, vBestCBase+1, ldsCost0+16)
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()

		a.SMovB32(sQ, rdna4.SImm(0))
		a.Label(pfx + "q_loop")

		if pass == 0 {
			a.SSubCoU32(sTmp0, rdna4.SImm(15), sQ)
			a.SAndB32(sTmp0, sTmp0, rdna4.SImm(31))
		} else {
			a.SSubCoU32(sTmp0, rdna4.SImm(31), sQ)
		}
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(4))
		a.SAddCoU32(sPtrLo, sSrcBaseLo, sTmp0)
		a.SAddCoCiU32(sPtrHi, sSrcBaseHi, rdna4.SImm(0))
		a.SLoadB128(sX0, sPtrLo, 0)

		if bits == 4 {
			a.SAndB32(sTmp0, sQ, rdna4.SImm(1))
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0(pfx + "keep_h")
			a.VMovB32(vHAccBase, rdna4.SImm(0))
			a.Label(pfx + "keep_h")
			a.SLshlB32(sTmp2, sTmp0, rdna4.SImm(4)) // 0 or 16
		} else {
			a.SAndB32(sTmp0, sQ, rdna4.SImm(3))
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0(pfx + "keep_h")
			a.VMovB32(vHAccBase+0, rdna4.SImm(0))
			a.VMovB32(vHAccBase+1, rdna4.SImm(0))
			a.Label(pfx + "keep_h")
			a.SLshlB32(sTmp2, sTmp0, rdna4.SImm(3)) // 0, 8, 16, 24
		}
		a.SWaitKMCnt(0)

		for sub := uint32(0); sub < 4; sub++ {
			sXCur := uint32(sX0) + (3 - sub)
			shiftOff := sub * uint32(bits)
			rdLDS := ldsCost0
			wrLDS := ldsCost1
			if (sub & 1) == 1 {
				rdLDS = ldsCost1
				wrLDS = ldsCost0
			}

			if bits == 4 {
				// 4x half-wave-uniform DSLoadB128 broadcasts (ZERO bank conflicts!)
				a.SClause(3)
				a.DSLoadB128(vPrevBase+0, vRdOff, rdLDS)
				a.DSLoadB128(vPrevBase+4, vRdOff, rdLDS+16)
				a.DSLoadB128(vPrevBase+8, vRdOff, rdLDS+32)
				a.DSLoadB128(vPrevBase+12, vRdOff, rdLDS+48)
				if shiftOff == 0 {
					a.SMovB32(sBitShift, sTmp2)
				} else {
					a.SAddCoU32(sBitShift, sTmp2, rdna4.SImm(shiftOff))
				}
				a.SWaitDSCnt(0)

				if fastMode {
					// 3-pair software-pipelined VOPD sub->fmac across p=0..15 using vD0..vD3 (34..37) + v46..v47!
					dRegs := [3][2]uint32{{vD0 + 0, vD0 + 1}, {vD0 + 2, vD0 + 3}, {46, 47}}
					a.VDualSubF32(dRegs[0][0], sXCur, vCbBase+0, dRegs[0][1], sXCur, vCbBase+1)
					a.VDualSubF32(dRegs[1][0], sXCur, vCbBase+2, dRegs[1][1], sXCur, vCbBase+3)
					for pair := uint32(0); pair < 6; pair++ {
						cur := dRegs[(pair+2)%3]
						prv := dRegs[pair%3]
						ps := (pair + 2) * 2
						pf := pair * 2
						a.VDualSubF32(cur[0], sXCur, vCbBase+ps+0, cur[1], sXCur, vCbBase+ps+1)
						a.VDualFmacF32(vPrevBase+pf+0, rdna4.VReg(prv[0]), prv[0], vPrevBase+pf+1, rdna4.VReg(prv[1]), prv[1])
					}
					a.VDualFmacF32(vPrevBase+12, rdna4.VReg(dRegs[0][0]), dRegs[0][0], vPrevBase+13, rdna4.VReg(dRegs[0][1]), dRegs[0][1])
					a.VDualFmacF32(vPrevBase+14, rdna4.VReg(dRegs[1][0]), dRegs[1][0], vPrevBase+15, rdna4.VReg(dRegs[1][1]), dRegs[1][1])
					// Pack (cost & ~15) | p in-place across all 16 vPrev regs (zero RAW stalls before reduction!)
					for p := uint32(0); p < 16; p++ {
						a.VAndOrB32(vPrevBase+p, rdna4.VReg(vPrevBase+p), sNotPMask, rdna4.SImm(p))
					}
					// Binary VMinU32 tree (level-by-level independent ops)
					for i := uint32(0); i < 8; i++ {
						a.VMinU32(vPrevBase+2*i, rdna4.VReg(vPrevBase+2*i), vPrevBase+2*i+1)
					}
					for i := uint32(0); i < 4; i++ {
						a.VMinU32(vPrevBase+4*i, rdna4.VReg(vPrevBase+4*i), vPrevBase+4*i+2)
					}
					a.VMinU32(vPrevBase+0, rdna4.VReg(vPrevBase+0), vPrevBase+4)
					a.VMinU32(vPrevBase+8, rdna4.VReg(vPrevBase+8), vPrevBase+12)
					a.VMinU32(vBestCBase, rdna4.VReg(vPrevBase+0), vPrevBase+8)
					a.VAndB32(vBestP, rdna4.SImm(P-1), vBestCBase)
					a.VAndB32(vBestCBase, sNotPMask, vBestCBase)
				} else {
					for g := uint32(0); g < 4; g++ {
						pBase := g * 4
						// Dual-issue VOPD: 2x VDualSubF32 + 2x VDualFmacF32 (in-place into vPrev[pBase..+3]!)
						a.VDualSubF32(vD0+0, sXCur, vCbBase+pBase+0, vD0+1, sXCur, vCbBase+pBase+1)
						a.VDualSubF32(vD0+2, sXCur, vCbBase+pBase+2, vD0+3, sXCur, vCbBase+pBase+3)
						a.VDualFmacF32(vPrevBase+pBase+0, rdna4.VReg(vD0+0), vD0+0, vPrevBase+pBase+1, rdna4.VReg(vD0+1), vD0+1)
						a.VDualFmacF32(vPrevBase+pBase+2, rdna4.VReg(vD0+2), vD0+2, vPrevBase+pBase+3, rdna4.VReg(vD0+3), vD0+3)
						a.VCmpLtF32E64(sTmp0, rdna4.VReg(vPrevBase+pBase+1), rdna4.VReg(vPrevBase+pBase+0))
						a.VCmpLtF32E64(sTmp1, rdna4.VReg(vPrevBase+pBase+3), rdna4.VReg(vPrevBase+pBase+2))
						a.VCndMaskB32E64(vD0+0, rdna4.VReg(vPrevBase+pBase+0), rdna4.VReg(vPrevBase+pBase+1), sTmp0)
						a.VCndMaskB32E64(vP0, rdna4.SImm(pBase+0), rdna4.SImm(pBase+1), sTmp0)
						a.VCndMaskB32E64(vD0+2, rdna4.VReg(vPrevBase+pBase+2), rdna4.VReg(vPrevBase+pBase+3), sTmp1)
						a.VCndMaskB32E64(vP2, rdna4.SImm(pBase+2), rdna4.SImm(pBase+3), sTmp1)
						a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+2), rdna4.VReg(vD0+0))
						if g == 0 {
							a.VCndMaskB32E64(vBestCBase, rdna4.VReg(vD0+0), rdna4.VReg(vD0+2), sTmp0)
							a.VCndMaskB32E64(vBestP, rdna4.VReg(vP0), rdna4.VReg(vP2), sTmp0)
						} else {
							a.VCndMaskB32E64(vD0+0, rdna4.VReg(vD0+0), rdna4.VReg(vD0+2), sTmp0)
							a.VCndMaskB32E64(vP0, rdna4.VReg(vP0), rdna4.VReg(vP2), sTmp0)
							a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+0), rdna4.VReg(vBestCBase))
							a.VCndMaskB32E64(vBestCBase, rdna4.VReg(vBestCBase), rdna4.VReg(vD0+0), sTmp0)
							a.VCndMaskB32E64(vBestP, rdna4.VReg(vBestP), rdna4.VReg(vP0), sTmp0)
						}
					}
				}
				a.VLshlrevB32(vT0, sBitShift, vBestP)
				a.VOrB32(vHAccBase, rdna4.VReg(vHAccBase), vT0)
				a.DSStoreB32(vWrOff, vBestCBase, wrLDS)
			} else {
				// 2-bit: ONE SINGLE DSLoadB128 feeds BOTH s0 and s1!
				a.DSLoadB128(vPrevBase, vRdOff, rdLDS)
				if shiftOff == 0 {
					a.SMovB32(sBitShift, sTmp2)
				} else {
					a.SAddCoU32(sBitShift, sTmp2, rdna4.SImm(shiftOff))
				}
				a.SWaitDSCnt(0)

				// Copy vPrev0[0..3] -> vPrev1[0..3] via 2x VDualMovB32 so both k=0 and k=1 do in-place VDualFmacF32!
				a.VDualMovB32(vPrev1Base+0, rdna4.VReg(vPrevBase+0), vPrev1Base+1, rdna4.VReg(vPrevBase+1))
				a.VDualMovB32(vPrev1Base+2, rdna4.VReg(vPrevBase+2), vPrev1Base+3, rdna4.VReg(vPrevBase+3))
				// 4x VDualSubF32 covering all 8 (k, p) pairs
				a.VDualSubF32(vD0+0, sXCur, vCbBase+0, vD0+1, sXCur, vCbBase+2)
				a.VDualSubF32(vD0+2, sXCur, vCbBase+4, vD0+3, sXCur, vCbBase+6)
				a.VDualSubF32(vD1+0, sXCur, vCbBase+1, vD1+1, sXCur, vCbBase+3)
				a.VDualSubF32(vD1+2, sXCur, vCbBase+5, vD1+3, sXCur, vCbBase+7)
				// 4x VDualFmacF32 updating vPrev0[0..3] and vPrev1[0..3] in-place
				a.VDualFmacF32(vPrevBase+0, rdna4.VReg(vD0+0), vD0+0, vPrevBase+1, rdna4.VReg(vD0+1), vD0+1)
				a.VDualFmacF32(vPrevBase+2, rdna4.VReg(vD0+2), vD0+2, vPrevBase+3, rdna4.VReg(vD0+3), vD0+3)
				a.VDualFmacF32(vPrev1Base+0, rdna4.VReg(vD1+0), vD1+0, vPrev1Base+1, rdna4.VReg(vD1+1), vD1+1)
				a.VDualFmacF32(vPrev1Base+2, rdna4.VReg(vD1+2), vD1+2, vPrev1Base+3, rdna4.VReg(vD1+3), vD1+3)

				prevRegs := [2]uint32{vPrevBase, vPrev1Base}
				dstRegs := [2]uint32{vD0, vD1}
				if fastMode {
					for p := uint32(0); p < 4; p++ {
						a.VAndOrB32(vD0+p, rdna4.VReg(vPrevBase+p), sNotPMask, rdna4.SImm(p))
						a.VAndOrB32(vD1+p, rdna4.VReg(vPrev1Base+p), sNotPMask, rdna4.SImm(p))
					}
					// Fully interleaved k=0 / k=1 reduction to hide VALU latency
					a.VMinU32(vD0+0, rdna4.VReg(vD0+0), vD0+1)
					a.VMinU32(vD1+0, rdna4.VReg(vD1+0), vD1+1)
					a.VMinU32(vD0+2, rdna4.VReg(vD0+2), vD0+3)
					a.VMinU32(vD1+2, rdna4.VReg(vD1+2), vD1+3)
					a.VMinU32(vD0+0, rdna4.VReg(vD0+0), vD0+2)
					a.VMinU32(vD1+0, rdna4.VReg(vD1+0), vD1+2)
					a.VAndB32(vD0+1, rdna4.SImm(3), vD0+0)
					a.VAndB32(vD1+1, rdna4.SImm(3), vD1+0)
					a.VAndB32(vBestCBase+0, sNotPMask, vD0+0)
					a.VAndB32(vBestCBase+1, sNotPMask, vD1+0)
					a.VLshlrevB32(vD0+2, sBitShift, vD0+1)
					a.VLshlrevB32(vD1+2, sBitShift, vD1+1)
					a.VOrB32(vHAccBase+0, rdna4.VReg(vHAccBase+0), vD0+2)
					a.VOrB32(vHAccBase+1, rdna4.VReg(vHAccBase+1), vD1+2)
				} else {
					for k := uint32(0); k < 2; k++ {
						pb := prevRegs[k]
						db := dstRegs[k]
						a.VCmpLtF32E64(sTmp0, rdna4.VReg(pb+1), rdna4.VReg(pb+0))
						a.VCmpLtF32E64(sTmp1, rdna4.VReg(pb+3), rdna4.VReg(pb+2))
						a.VCndMaskB32E64(db+0, rdna4.VReg(pb+0), rdna4.VReg(pb+1), sTmp0)
						a.VCndMaskB32E64(vP0, rdna4.SImm(0), rdna4.SImm(1), sTmp0)
						a.VCndMaskB32E64(db+2, rdna4.VReg(pb+2), rdna4.VReg(pb+3), sTmp1)
						a.VCndMaskB32E64(vP2, rdna4.SImm(2), rdna4.SImm(3), sTmp1)
						a.VCmpLtF32E64(sTmp0, rdna4.VReg(db+2), rdna4.VReg(db+0))
						a.VCndMaskB32E64(vBestCBase+k, rdna4.VReg(db+0), rdna4.VReg(db+2), sTmp0)
						a.VCndMaskB32E64(vBestP, rdna4.VReg(vP0), rdna4.VReg(vP2), sTmp0)
						a.VLshlrevB32(vT0, sBitShift, vBestP)
						a.VOrB32(vHAccBase+k, rdna4.VReg(vHAccBase+k), vT0)
					}
				}
				a.DSStoreB32(vWrOff, vBestCBase+0, wrLDS)
				a.DSStoreB32(vWrOff, vBestCBase+1, wrLDS+16)
			}
			a.SWaitDSCnt(0)
			a.SBarrier()
		}

		// Flush history words into smemHist (linear [wordIdx * S + state]!)
		if bits == 4 {
			a.SAndB32(sTmp0, sQ, rdna4.SImm(1))
			a.SCmpEqU32(sTmp0, rdna4.SImm(1))
			a.SCBranchSCC0(pfx + "no_flush")
			if pass == 0 {
				a.SCmpLtU32(sQ, rdna4.SImm(16))
				a.SCBranchSCC1(pfx + "no_flush")
			}
			a.SLshrB32(sTmp1, sQ, rdna4.SImm(1))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(sShift+2))
			a.VAddNcU32(vT0, sTmp1, vHistOff)
			a.DSStoreB32(vT0, vHAccBase, ldsHist)
			a.Label(pfx + "no_flush")
		} else {
			a.SAndB32(sTmp0, sQ, rdna4.SImm(3))
			a.SCmpEqU32(sTmp0, rdna4.SImm(3))
			a.SCBranchSCC0(pfx + "no_flush")
			if pass == 0 {
				a.SCmpLtU32(sQ, rdna4.SImm(16))
				a.SCBranchSCC1(pfx + "no_flush")
			}
			a.SLshrB32(sTmp1, sQ, rdna4.SImm(2))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(sShift+2))
			a.VAddNcU32(vT0, sTmp1, vHistOff)
			a.DSStoreB64(vT0, vHAccBase, ldsHist)
			a.Label(pfx + "no_flush")
		}

		a.SAddCoU32(sQ, sQ, rdna4.SImm(1))
		a.SCmpLtU32(sQ, rdna4.SImm(32))
		a.SCBranchSCC1(pfx + "q_loop")
		// Ensure all waves' final smemHist flushes are visible before Wave 0 starts traceback!
		a.SWaitDSCnt(0)
		a.SBarrier()
	}

	// =========================================================================
	// Job Loop
	// =========================================================================
	a.Label("job_loop")
	a.SAndB32(sHalf, sJob, rdna4.SImm(1))
	a.SLshrB32(sKvh, sJob, rdna4.SImm(1))
	a.SAndB32(sKvh, sKvh, rdna4.SImm(1))
	a.SLshrB32(sTmp0, sJob, rdna4.SImm(2))
	a.SAddCoU32(sPos, sStartTok, sTmp0)

	a.SLshlB32(sRowIdx, sTmp0, rdna4.SImm(1))
	a.SAddCoU32(sRowIdx, sRowIdx, sKvh)
	a.SLshlB32(sRowIdx, sRowIdx, rdna4.SImm(1))
	a.SAddCoU32(sRowIdx, sRowIdx, sSide)

	a.SLshlB32(sTmp0, sRowIdx, rdna4.SImm(10))
	a.SLshrB32(sTmp1, sRowIdx, rdna4.SImm(22))
	a.SLshlB32(sTmp2, sHalf, rdna4.SImm(9))
	a.SAddCoU32(sTmp0, sTmp0, sTmp2)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sSrcBaseLo, sResNormLo, sTmp0)
	a.SAddCoCiU32(sSrcBaseHi, sResNormHi, sTmp1)

	// Pass 0
	emitTrellisPass(0)

	// Reduce per-lane states -> (vD0+0 = minC, vD0+1 = minS)
	if bits == 4 {
		a.VMovB32(vD0+0, rdna4.VReg(vBestCBase))
		a.VMovB32(vD0+1, rdna4.VReg(vLid))
	} else {
		a.VLshlrevB32(vD0+1, rdna4.SImm(1), vLid)
		a.VAddNcU32(vD0+2, rdna4.SImm(1), vD0+1)
		a.VCmpLtF32E64(sTmp0, rdna4.VReg(vBestCBase+1), rdna4.VReg(vBestCBase+0))
		a.VCndMaskB32E64(vD0+0, rdna4.VReg(vBestCBase+0), rdna4.VReg(vBestCBase+1), sTmp0)
		a.VCndMaskB32E64(vD0+1, rdna4.VReg(vD0+1), rdna4.VReg(vD0+2), sTmp0)
	}

	// Zero-LDS Wave32 argmin with exact lower-ID tie-break
	for _, sh := range []uint32{1, 2, 4, 8, 16} {
		switch sh {
		case 1:
			a.VMovB32DPP(vD0+2, vD0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VMovB32DPP(vD0+3, vD0+1, rdna4.DPPQuadPerm(1, 0, 3, 2))
		case 2:
			a.VMovB32DPP(vD0+2, vD0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VMovB32DPP(vD0+3, vD0+1, rdna4.DPPQuadPerm(2, 3, 0, 1))
		case 4:
			a.VPermLane16B32(vD0+2, vD0+0, sPermX4Lo, sPermX4Hi)
			a.VPermLane16B32(vD0+3, vD0+1, sPermX4Lo, sPermX4Hi)
		case 8:
			a.VPermLane16B32(vD0+2, vD0+0, sPermX8Lo, sPermX8Hi)
			a.VPermLane16B32(vD0+3, vD0+1, sPermX8Lo, sPermX8Hi)
		case 16:
			a.VPermLaneX16B32(vD0+2, vD0+0, rdna4.SImm(0), rdna4.SImm(0))
			a.VPermLaneX16B32(vD0+3, vD0+1, rdna4.SImm(0), rdna4.SImm(0))
		}
		a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+2), rdna4.VReg(vD0+0))
		a.VCmpE64(0x12, sTmp1, rdna4.VReg(vD0+2), rdna4.VReg(vD0+0))
		a.VCmpE64(0x49, sTmp2, rdna4.VReg(vD0+3), rdna4.VReg(vD0+1))
		a.SAndB32(sTmp1, sTmp1, sTmp2)
		a.SOrB32(sTmp0, sTmp0, sTmp1)
		a.VCndMaskB32E64(vD0+0, rdna4.VReg(vD0+0), rdna4.VReg(vD0+2), sTmp0)
		a.VCndMaskB32E64(vD0+1, rdna4.VReg(vD0+1), rdna4.VReg(vD0+3), sTmp0)
	}

	// Cross-wave reduction in ldsRed: lane 0 of each wave writes (minC, minS)
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sWaveID, rdna4.SImm(3))
	a.VMovB32(vT0, sTmp0)
	a.DSStoreB64(vT0, vD0, ldsRed)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Wave 0 lane 0 combines nWaves winners + runs 64-step Pass 0 traceback + writes sSelSt to ldsRed+32
	a.SCmpEqU32(sWaveID, rdna4.SImm(0))
	a.SCBranchSCC0("p0_tb_skip")
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.VMovB32(vT0, rdna4.SImm(0))
	a.DSLoadB64(vD0, vT0, ldsRed)
	a.SWaitDSCnt(0)
	for w := uint32(1); w < nWaves; w++ {
		a.DSLoadB64(vD0+2, vT0, ldsRed+uint16(w*8))
		a.SWaitDSCnt(0)
		a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+2), rdna4.VReg(vD0+0))
		a.VCmpE64(0x12, sTmp1, rdna4.VReg(vD0+2), rdna4.VReg(vD0+0))
		a.VCmpE64(0x49, sTmp2, rdna4.VReg(vD0+3), rdna4.VReg(vD0+1))
		a.SAndB32(sTmp1, sTmp1, sTmp2)
		a.SOrB32(sTmp0, sTmp0, sTmp1)
		a.VCndMaskB32E64(vD0+0, rdna4.VReg(vD0+0), rdna4.VReg(vD0+2), sTmp0)
		a.VCndMaskB32E64(vD0+1, rdna4.VReg(vD0+1), rdna4.VReg(vD0+3), sTmp0)
	}

	a.SMovB32Lit(sQ, 127)
	a.Label("p0_tb_loop")
	a.SLshrB32(sTmp0, sQ, rdna4.SImm(stepDivShift))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(sShift))
	a.VAddNcU32(vD0+0, sTmp0, vD0+1)
	a.VLshlrevB32(vD0+0, rdna4.SImm(2), vD0+0)
	a.DSLoadB32(vD0+2, vD0+0, ldsHist)
	a.SAndB32(sTmp1, sQ, rdna4.SImm(stepModMask))
	a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(stepBitMul))
	a.SWaitDSCnt(0)
	a.VLshrrevB32(vD0+2, sTmp1, vD0+2)
	a.VAndB32(vD0+2, rdna4.SImm(P-1), vD0+2)
	a.VLshlAddU32(vD0+1, rdna4.VReg(vD0+2), rdna4.SImm(sShift), rdna4.VReg(vD0+1))
	a.VLshrrevB32(vD0+1, rdna4.SImm(uint32(bits)), vD0+1)
	a.SSubCoU32(sQ, sQ, rdna4.SImm(1))
	a.SCmpGeU32Lit(sQ, 64)
	a.SCBranchSCC1("p0_tb_loop")
	a.VMovB32(vT0, rdna4.SImm(0))
	a.DSStoreB32(vT0, vD0+1, ldsRed+32)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.Label("p0_tb_skip")
	a.SBarrier()

	// Broadcast sSelSt to all waves
	a.VMovB32(vT0, rdna4.SImm(0))
	a.DSLoadB32(vD0+0, vT0, ldsRed+32)
	a.SWaitDSCnt(0)
	a.VReadFirstLaneB32(sSelSt, vD0+0)
	// Barrier before Pass 1 overwrites ldsCost0/ldsHist (ensures all waves read ldsRed+32 cleanly)
	a.SBarrier()

	// Pass 1
	emitTrellisPass(1)

	// Wave 0 lane 0 runs 128-step Pass 1 traceback & packs into smemHist[lastHistWordOff..]
	a.SCmpEqU32(sWaveID, rdna4.SImm(0))
	a.SCBranchSCC0("p1_tb_skip")
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.VMovB32(vD0+1, sSelSt)
	a.VMovB32(vD0+2, rdna4.SImm(0))
	a.SMovB32(sQ, rdna4.SImm(0))
	a.Label("p1_tb_loop")
	a.SMovB32Lit(sTmp2, 127)
	a.SSubCoU32(sTmp2, sTmp2, sQ)
	a.SLshrB32(sTmp0, sTmp2, rdna4.SImm(stepDivShift))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(sShift))
	a.VAddNcU32(vD0+0, sTmp0, vD0+1)
	a.VLshlrevB32(vD0+0, rdna4.SImm(2), vD0+0)
	a.DSLoadB32(vBestP, vD0+0, ldsHist)

	a.VAndB32(vD0+3, rdna4.SImm(P-1), vD0+1)
	a.SAndB32(sTmp0, sQ, rdna4.SImm(stepModMask))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("p1_pack_or")
	a.VMovB32(vD0+2, rdna4.VReg(vD0+3))
	a.SBranch("p1_pack_done")
	a.Label("p1_pack_or")
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(stepBitMul))
	a.VLshlrevB32(vD0+3, sTmp1, vD0+3)
	a.VOrB32(vD0+2, rdna4.VReg(vD0+2), vD0+3)
	a.Label("p1_pack_done")

	a.SCmpEqU32(sTmp0, rdna4.SImm(stepModMask))
	a.SCBranchSCC0("p1_tb_no_flush")
	a.SLshrB32(sTmp1, sQ, rdna4.SImm(stepDivShift))
	a.SAddCoU32Lit(sTmp1, sTmp1, lastHistWordOff)
	a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
	a.VMovB32(vD0+0, sTmp1)
	a.DSStoreB32(vD0+0, vD0+2, ldsHist)
	a.Label("p1_tb_no_flush")

	a.SAndB32(sTmp1, sTmp2, rdna4.SImm(stepModMask))
	a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(stepBitMul))
	a.SWaitDSCnt(0)
	a.VLshrrevB32(vBestP, sTmp1, vBestP)
	a.VAndB32(vBestP, rdna4.SImm(P-1), vBestP)
	a.VLshlAddU32(vD0+1, rdna4.VReg(vBestP), rdna4.SImm(sShift), rdna4.VReg(vD0+1))
	a.VLshrrevB32(vD0+1, rdna4.SImm(uint32(bits)), vD0+1)

	a.SAddCoU32(sQ, sQ, rdna4.SImm(1))
	a.SCmpLtU32Lit(sQ, 128)
	a.SCBranchSCC1("p1_tb_loop")
	a.SWaitDSCnt(0)

	// Coalesced Global Store (still inside Wave 0!)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SLshrB32(sTmp0, sPos, rdna4.SImm(2))
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(2))
	a.SAddCoU32(sPtrLo, sP2SLo, sTmp1)
	a.SAddCoCiU32(sPtrHi, sP2SHi, rdna4.SImm(0))
	a.SLoadB32(sTmp1, sPtrLo, 0)
	a.SMovB32(sEffCodeLo, sCodeLo)
	a.SMovB32(sEffCodeHi, sCodeHi)
	a.SMovB32(sEffScLo, sScLo)
	a.SMovB32(sEffScHi, sScHi)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTmp1, sNegOne)
	a.SCBranchSCC0("store_vram")
	a.SOrB32(sTmp2, sSysDirLo, sSysDirHi)
	a.SCmpEqU32(sTmp2, rdna4.SImm(0))
	a.SCBranchSCC1("store_vram")

	a.SLshrB32(sTmp2, sTmp0, rdna4.SImm(KVSysSegShift))
	a.SLshlB32(sTmp2, sTmp2, rdna4.SImm(2))
	a.SAddCoU32(sTmp2, sTmp2, sSide)
	a.SLshlB32(sTmp2, sTmp2, rdna4.SImm(3))
	a.SAddCoU32(sPtrLo, sSysDirLo, sTmp2)
	a.SAddCoCiU32(sPtrHi, sSysDirHi, rdna4.SImm(0))
	a.SLoadB64(sEffCodeLo, sPtrLo, 0)
	a.SLoadB64(sEffScLo, sPtrLo, 16)
	a.SAndB32Lit(sTmp1, sTmp0, KVSysSegMask)
	a.SWaitKMCnt(0)

	a.Label("store_vram")
	a.SLshlB32(sTmp0, sTmp1, rdna4.SImm(1))
	a.SAddCoU32(sTmp0, sTmp0, sKvh)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.SAndB32(sTmp2, sPos, rdna4.SImm(3))
	a.SOrB32(sTmp0, sTmp0, sTmp2)

	a.SMovB32Lit(sTmp2, nWordsHalf*2*4)
	a.SMulI32(sTmp1, sTmp0, sTmp2)
	a.SMulHiU32(sTmp2, sTmp0, sTmp2)
	a.SAddCoU32(sEffCodeLo, sEffCodeLo, sTmp1)
	a.SAddCoCiU32(sEffCodeHi, sEffCodeHi, sTmp2)
	a.SMulI32Lit(sTmp1, sHalf, nWordsHalf*4)
	a.SAddCoU32(sEffCodeLo, sEffCodeLo, sTmp1)
	a.SAddCoCiU32(sEffCodeHi, sEffCodeHi, rdna4.SImm(0))

	a.VCmpGtU32(rdna4.SImm(nWordsHalf), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(vD0+0, rdna4.SImm(2), vLid)
	a.DSLoadB32(vD0+1, vD0+0, ldsHist+uint16(lastHistWordOff*4))
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(vD0+0, vD0+1, sEffCodeLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SCmpEqU32(sHalf, rdna4.SImm(0))
	a.SCBranchSCC0("p1_tb_skip")
	a.SLshlB32(sTmp1, sRowIdx, rdna4.SImm(2))
	a.SAddCoU32(sPtrLo, sResScLo, sTmp1)
	a.SAddCoCiU32(sPtrHi, sResScHi, rdna4.SImm(0))
	a.SLoadB32(sTmp2, sPtrLo, 0)
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(2))
	a.SLshrB32(sTmp0, sTmp0, rdna4.SImm(30))
	a.SAddCoU32(sEffScLo, sEffScLo, sTmp1)
	a.SAddCoCiU32(sEffScHi, sEffScHi, sTmp0)
	a.SWaitKMCnt(0)

	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.VMovB32(vD0+0, rdna4.SImm(0))
	a.VMovB32(vD0+1, sTmp2)
	a.GlobalStoreB32(vD0+0, vD0+1, sEffScLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.Label("p1_tb_skip")
	// Persistent loop barrier ensures Wave 0 finished reading ldsHist before next job overwrites it
	a.SAddCoU32(sJob, sJob, sLoopStep)
	a.SCmpLtU32(sJob, sLoopEnd)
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
		VGPRCount:   vgprCount,
		SGPRCount:   64,
		LDSBytes:    ldsBytes,
		KernargSize: 72,
		MaxWGSize:   localX,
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
