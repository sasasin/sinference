package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildSealKVViterbiEncodeV2RawSpec emits a hand-scheduled single-Wave32 (localX=32)
// ZERO-BARRIER pure-Go RDNA4 (gfx1201) kernel for bit-exact two-pass tail-biting L=10 CPTC
// Viterbi encoding (4-bit K / 2-bit V).
// 100% SHA-256 bit-exact with sealKVViterbiEncodeV2(bits, false) (including persistent grid-stride
// throttling TotalJobs/GridStride and segmented SysRAM GTT fallback SysDirAddr).
//
// Structural redesign vs multi-wave IR/v1:
//   - Single Wave32 per job (localX=32) -> ZERO SBarrier() in the entire kernel (260 -> 0)!
//   - Single-buffer smemCost (S*4 B vs 2*S*4 B): 4-bit LDS=4,352 B (15 WGs/CU), 2-bit LDS=9,216 B (7 WGs/CU).
//   - Adjacent-state lane mapping:
//     * 4-bit (S=64, P=16, 2 states/lane): s0=2*l, s1=2*l+1 share predecessor base l>>3
//       -> ONE 16x DSLoadB32 burst feeds BOTH states (2x fewer LDS loads), 16x GlobalLoadB64 codebook,
//          DSStoreB64 cost/history flushes, 4-way pipelined VSubF32/VFmaF32 streaming argmin.
//     * 2-bit (S=256, P=4, 8 states/lane): s_k=8*l+k shares predecessors 2*l (k=0..3) and 2*l+1 (k=4..7)
//       -> ONLY 4x DSLoadB64 (8x fewer DS load instructions!), 8x GlobalLoadB128 codebook,
//          2x DSStoreB128 cost/history flushes, 4-way pipelined VSubF32/VFmaF32.
//   - Zero-LDS Wave32 argmin directly on final VGPR costs via DPP + VPermLane16 + VPermLaneX16.
func BuildSealKVViterbiEncodeV2RawSpec(bits int) rdna4.KernelSpec {
	return buildSealKVViterbiEncodeRawSpec(bits, false)
}

// BuildSealKVViterbiEncodeV3FastRawSpec emits the packed VAndOrB32 + VMinU32 single-Wave32
// ZERO-BARRIER Viterbi kernel, 100% SHA-256 bit-exact with sealKVViterbiEncodeV2(bits, true).
func BuildSealKVViterbiEncodeV3FastRawSpec(bits int) rdna4.KernelSpec {
	return buildSealKVViterbiEncodeRawSpec(bits, true)
}

func buildSealKVViterbiEncodeRawSpec(bits int, fastMode bool) rdna4.KernelSpec {
	if bits != 4 && bits != 2 {
		panic(fmt.Sprintf("BuildSealKVViterbiEncodeV2RawSpec: unsupported bits=%d", bits))
	}
	P := uint32(1) << bits
	S := uint32(1024) / P
	stepsPerWord := uint32(32 / bits)
	wordsPerState := uint32(128) / stepsPerWord
	histWords := wordsPerState * S
	lastHistWordOff := (wordsPerState - 1) * S
	prevStride := S / P // 4 (4-bit) or 64 (2-bit)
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

	// Single-buffer smemCost (exact zero-barrier lockstep inside 1 Wave32):
	//   4-bit: smemHist = 4,096 B, smemCost = 256 B   -> total = 4,352 B (15 WGs/CU)
	//   2-bit: smemHist = 8,192 B, smemCost = 1,024 B -> total = 9,216 B (7 WGs/CU)
	ldsHist := uint16(0)
	ldsCost := uint16(histWords * 4)
	ldsBytes := uint32(ldsCost) + S*4

	// SGPR layout (SLoadB128 4-aligned, SLoadB64 2-aligned, 64-bit bases even-aligned):
	const (
		sWg                    = 2
		sResNormLo, sResNormHi = 4, 5   // 0x00 (SLoadB128 4..7)
		sResScLo, sResScHi     = 6, 7   // 0x08
		sCbLo, sCbHi           = 8, 9   // 0x10 (SLoadB128 8..11)
		sCodeLo, sCodeHi       = 10, 11 // 0x18
		sScLo, sScHi           = 12, 13 // 0x20 (SLoadB128 12..15)
		sP2SLo, sP2SHi         = 14, 15 // 0x28
		sSysDirLo, sSysDirHi   = 16, 17 // 0x30 (SLoadB128 16..19)
		sStartTok              = 18     // 0x38
		sSide                  = 19     // 0x3C
		sTotalJobs             = 20     // 0x40 (SLoadB64 20..21)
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
		sSrcBaseLo, sSrcBaseHi = 32, 33 // even-aligned
		sPtrLo, sPtrHi         = 34, 35 // even-aligned
		sX0, sX1, sX2, sX3     = 36, 37, 38, 39
		sSelSt                 = 40
		sTmp0                  = 41
		sTmp1                  = 42
		sTmp2                  = 43
		sSaveExec              = 44
		sFInf                  = 45 // 1e30f
		sPermX4Lo              = 48
		sPermX4Hi              = 49
		sPermX8Lo              = 50
		sPermX8Hi              = 51
		sEffCodeLo, sEffCodeHi = 52, 53 // even-aligned
		sEffScLo, sEffScHi     = 54, 55 // even-aligned
		sNegOne                = 56
		sNotPMask              = 57
	)

	// VGPR layout (exact 64 VGPRs for both 4-bit and 2-bit):
	//   4-bit:
	//     v[0:31]  : vCb[2*p + k] (16x GlobalLoadB64)
	//     v[32:47] : vPrev[0..15] (16x DSLoadB32)
	//     v[48:49] : vBestC0, vBestC1 (even pair -> DSStoreB64)
	//     v[50:51] : vHAcc0, vHAcc1 (even pair -> DSStoreB64)
	//     v[52:55] : vD0..vD3 (4-way pipelined distance scratch)
	//     v56: vLid, v57: vRdOff, v58: vWrOff, v59: vBestP, v60: vP0, v61: vP2, v62: vT0, v63: vT1
	//   2-bit:
	//     v[0:31]  : vCb[p*8 + k] (8x GlobalLoadB128)
	//     v[32:39] : vPrev[0..7] (4x DSLoadB64)
	//     v[40:47] : vBestC[0..7] (4-aligned -> 2x DSStoreB128)
	//     v[48:55] : vHAcc[0..7] (4-aligned -> 2x DSStoreB128)
	//     v[56:59] : vD0..vD3
	//     v60: vLid, v61: vRdOff, v62: vWrOff, v63: vBestP
	var (
		vCbBase, vPrevBase, vBestCBase, vHAccBase, vD0 uint32
		vLid, vRdOff, vWrOff, vBestP, vP0, vP2         uint32
		vT0                                            uint32
	)
	if bits == 4 {
		vCbBase = 0
		vPrevBase = 32
		vBestCBase = 48
		vHAccBase = 50
		vD0 = 52
		vLid = 56
		vRdOff = 57
		vWrOff = 58
		vBestP = 59
		vP0 = 60
		vP2 = 61
		vT0 = 62
	} else {
		vCbBase = 0
		vPrevBase = 32
		vBestCBase = 40
		vHAccBase = 48
		vD0 = 56
		vLid = 60
		vRdOff = 61
		vWrOff = 62
		vBestP = 63
		vP0 = 57 // aliases vD1 (unused after level-1 pair compare)
		vP2 = 59 // aliases vD3 (unused after level-1 pair compare)
		vT0 = 56 // aliases vD0
	}

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWg, rdna4.RegTTmp9)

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

	// Per-lane offsets & codebook preload ONCE into VGPRs!
	if bits == 4 {
		// lane l owns s0 = 2*l, s1 = 2*l+1 -> shared pred base l>>3
		a.VLshrrevB32(vRdOff, rdna4.SImm(3), vLid)
		a.VLshlrevB32(vRdOff, rdna4.SImm(2), vRdOff)
		a.VLshlrevB32(vWrOff, rdna4.SImm(3), vLid) // l * 8 B
		a.SClause(15)
		for p := uint32(0); p < 16; p++ {
			a.GlobalLoadB64(vCbBase+p*2, vWrOff, sCbLo, int32(p*S*4))
		}
	} else {
		// lane l owns s_k = 8*l + k -> shared pred bases 2*l (k=0..3) and 2*l+1 (k=4..7)
		a.VLshlrevB32(vRdOff, rdna4.SImm(3), vLid) // l * 8 B
		a.VLshlrevB32(vWrOff, rdna4.SImm(5), vLid) // l * 32 B
		a.SClause(7)
		for p := uint32(0); p < 4; p++ {
			a.GlobalLoadB128(vCbBase+p*8+0, vWrOff, sCbLo, int32(p*S*4))
			a.GlobalLoadB128(vCbBase+p*8+4, vWrOff, sCbLo, int32(p*S*4+16))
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

	// Helper: emit ONE full zero-barrier trellis pass (pass = 0 or 1, q = 0..31)
	emitTrellisPass := func(pass int) {
		pfx := fmt.Sprintf("p%d_", pass)
		if pass == 0 {
			if bits == 4 {
				a.VMovB32(vBestCBase+0, rdna4.SImm(0))
				a.VMovB32(vBestCBase+1, rdna4.SImm(0))
				a.DSStoreB64(vWrOff, vBestCBase, ldsCost)
			} else {
				for k := uint32(0); k < 8; k++ {
					a.VMovB32(vBestCBase+k, rdna4.SImm(0))
				}
				a.SClause(1)
				a.DSStoreB128(vWrOff, vBestCBase+0, ldsCost)
				a.DSStoreB128(vWrOff, vBestCBase+4, ldsCost+16)
			}
		} else {
			if bits == 4 {
				for k := uint32(0); k < 2; k++ {
					a.VLshlrevB32(vT0, rdna4.SImm(1), vLid)
					if k == 1 {
						a.VAddNcU32(vT0, rdna4.SImm(1), vT0)
					}
					a.VCmpEqU32(sSelSt, vT0)
					a.VCndMaskB32E64(vBestCBase+k, sFInf, rdna4.SImm(0), rdna4.RegVccLo)
				}
				a.DSStoreB64(vWrOff, vBestCBase, ldsCost)
			} else {
				for k := uint32(0); k < 8; k++ {
					a.VLshlrevB32(vT0, rdna4.SImm(3), vLid)
					if k > 0 {
						a.VAddNcU32(vT0, rdna4.SImm(k), vT0)
					}
					a.VCmpEqU32(sSelSt, vT0)
					a.VCndMaskB32E64(vBestCBase+k, sFInf, rdna4.SImm(0), rdna4.RegVccLo)
				}
				a.SClause(1)
				a.DSStoreB128(vWrOff, vBestCBase+0, ldsCost)
				a.DSStoreB128(vWrOff, vBestCBase+4, ldsCost+16)
			}
		}
		a.SWaitDSCnt(0)

		a.SMovB32(sQ, rdna4.SImm(0))
		a.Label(pfx + "q_loop")

		// v4Off = (15 - q) & 31 (pass 0) or (31 - q) (pass 1) -> byte offset = v4Off << 4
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

		// Clear history accumulators at start of each word group while SLoadB128 is in flight!
		if bits == 4 {
			a.SAndB32(sTmp0, sQ, rdna4.SImm(1))
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0(pfx + "keep_h")
			a.VMovB32(vHAccBase+0, rdna4.SImm(0))
			a.VMovB32(vHAccBase+1, rdna4.SImm(0))
			a.Label(pfx + "keep_h")
			a.SLshlB32(sTmp2, sTmp0, rdna4.SImm(4)) // base bit shift: 0 or 16
		} else {
			a.SAndB32(sTmp0, sQ, rdna4.SImm(3))
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0(pfx + "keep_h")
			for k := uint32(0); k < 8; k++ {
				a.VMovB32(vHAccBase+k, rdna4.SImm(0))
			}
			a.Label(pfx + "keep_h")
			a.SLshlB32(sTmp2, sTmp0, rdna4.SImm(3)) // base bit shift: 0, 8, 16, 24
		}
		a.SWaitKMCnt(0)

		// Unrolled sub = 0..3 (x = sX[3 - sub])
		for sub := uint32(0); sub < 4; sub++ {
			sXCur := uint32(sX0) + (3 - sub)
			shiftOff := sub * uint32(bits)

			if bits == 4 {
				// ONE 16x DSLoadB32 burst feeds BOTH s0 and s1!
				a.SClause(15)
				for p := uint32(0); p < 16; p++ {
					a.DSLoadB32(vPrevBase+p, vRdOff, ldsCost+uint16(p*prevStride*4))
				}
				if shiftOff == 0 {
					a.SMovB32(sBitShift, sTmp2)
				} else {
					a.SAddCoU32(sBitShift, sTmp2, rdna4.SImm(shiftOff))
				}
				a.SWaitDSCnt(0)

				for k := uint32(0); k < 2; k++ {
					if fastMode {
						// Packed VAndOrB32 + VMinU32 streaming argmin (exact non-negative IEEE-754 order, ZERO VCC hazards!)
						for g := uint32(0); g < 4; g++ {
							pBase := g * 4
							for i := uint32(0); i < 4; i++ {
								a.VSubF32(vD0+i, sXCur, vCbBase+2*(pBase+i)+k)
							}
							for i := uint32(0); i < 4; i++ {
								a.VFmaF32(vD0+i, rdna4.VReg(vD0+i), rdna4.VReg(vD0+i), rdna4.VReg(vPrevBase+pBase+i))
							}
							for i := uint32(0); i < 4; i++ {
								a.VAndOrB32(vD0+i, rdna4.VReg(vD0+i), sNotPMask, rdna4.SImm(pBase+i))
							}
							a.VMinU32(vD0+0, rdna4.VReg(vD0+0), vD0+1)
							a.VMinU32(vD0+2, rdna4.VReg(vD0+2), vD0+3)
							a.VMinU32(vD0+0, rdna4.VReg(vD0+0), vD0+2)
							if g == 0 {
								a.VMovB32(vBestCBase+k, rdna4.VReg(vD0+0))
							} else {
								a.VMinU32(vBestCBase+k, rdna4.VReg(vBestCBase+k), vD0+0)
							}
						}
						a.VAndB32(vBestP, rdna4.SImm(P-1), vBestCBase+k)
						a.VAndB32(vBestCBase+k, sNotPMask, vBestCBase+k)
					} else {
						// 4-way pipelined streaming argmin across g=0..3 (p = 4*g + 0..3)
						for g := uint32(0); g < 4; g++ {
							pBase := g * 4
							for i := uint32(0); i < 4; i++ {
								a.VSubF32(vD0+i, sXCur, vCbBase+2*(pBase+i)+k)
							}
							for i := uint32(0); i < 4; i++ {
								a.VFmaF32(vD0+i, rdna4.VReg(vD0+i), rdna4.VReg(vD0+i), rdna4.VReg(vPrevBase+pBase+i))
							}
							// Level 1: (0,1) and (2,3) in parallel
							a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+1), rdna4.VReg(vD0+0))
							a.VCmpLtF32E64(sTmp1, rdna4.VReg(vD0+3), rdna4.VReg(vD0+2))
							a.VCndMaskB32E64(vD0+0, rdna4.VReg(vD0+0), rdna4.VReg(vD0+1), sTmp0)
							a.VCndMaskB32E64(vP0, rdna4.SImm(pBase+0), rdna4.SImm(pBase+1), sTmp0)
							a.VCndMaskB32E64(vD0+2, rdna4.VReg(vD0+2), rdna4.VReg(vD0+3), sTmp1)
							a.VCndMaskB32E64(vP2, rdna4.SImm(pBase+2), rdna4.SImm(pBase+3), sTmp1)
							// Level 2: (0,2)
							a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+2), rdna4.VReg(vD0+0))
							a.VCndMaskB32E64(vD0+0, rdna4.VReg(vD0+0), rdna4.VReg(vD0+2), sTmp0)
							a.VCndMaskB32E64(vP0, rdna4.VReg(vP0), rdna4.VReg(vP2), sTmp0)
							if g == 0 {
								a.VMovB32(vBestCBase+k, rdna4.VReg(vD0+0))
								a.VMovB32(vBestP, rdna4.VReg(vP0))
							} else {
								a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+0), rdna4.VReg(vBestCBase+k))
								a.VCndMaskB32E64(vBestCBase+k, rdna4.VReg(vBestCBase+k), rdna4.VReg(vD0+0), sTmp0)
								a.VCndMaskB32E64(vBestP, rdna4.VReg(vBestP), rdna4.VReg(vP0), sTmp0)
							}
						}
					}
					a.VLshlrevB32(vT0, sBitShift, vBestP)
					a.VOrB32(vHAccBase+k, rdna4.VReg(vHAccBase+k), vT0)
				}
				// Single-wave lockstep: ONE DSStoreB64, NO SBarrier!
				a.DSStoreB64(vWrOff, vBestCBase, ldsCost)
			} else {
				// 2-bit: ONLY 4x DSLoadB64 (8x fewer DS load instructions!)
				a.SClause(3)
				for p := uint32(0); p < 4; p++ {
					a.DSLoadB64(vPrevBase+p*2, vRdOff, ldsCost+uint16(p*prevStride*4))
				}
				if shiftOff == 0 {
					a.SMovB32(sBitShift, sTmp2)
				} else {
					a.SAddCoU32(sBitShift, sTmp2, rdna4.SImm(shiftOff))
				}
				a.SWaitDSCnt(0)

				for k := uint32(0); k < 8; k++ {
					prOff := k / 4
					for p := uint32(0); p < 4; p++ {
						a.VSubF32(vD0+p, sXCur, vCbBase+p*8+k)
					}
					for p := uint32(0); p < 4; p++ {
						a.VFmaF32(vD0+p, rdna4.VReg(vD0+p), rdna4.VReg(vD0+p), rdna4.VReg(vPrevBase+p*2+prOff))
					}
					if fastMode {
						for p := uint32(0); p < 4; p++ {
							a.VAndOrB32(vD0+p, rdna4.VReg(vD0+p), sNotPMask, rdna4.SImm(p))
						}
						a.VMinU32(vD0+0, rdna4.VReg(vD0+0), vD0+1)
						a.VMinU32(vD0+2, rdna4.VReg(vD0+2), vD0+3)
						a.VMinU32(vD0+0, rdna4.VReg(vD0+0), vD0+2)
						a.VAndB32(vBestP, rdna4.SImm(3), vD0+0)
						a.VAndB32(vBestCBase+k, sNotPMask, vD0+0)
					} else {
						// Level 1: reuse vD1 as vP0, vD3 as vP2
						a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+1), rdna4.VReg(vD0+0))
						a.VCmpLtF32E64(sTmp1, rdna4.VReg(vD0+3), rdna4.VReg(vD0+2))
						a.VCndMaskB32E64(vD0+0, rdna4.VReg(vD0+0), rdna4.VReg(vD0+1), sTmp0)
						a.VCndMaskB32E64(vP0, rdna4.SImm(0), rdna4.SImm(1), sTmp0)
						a.VCndMaskB32E64(vD0+2, rdna4.VReg(vD0+2), rdna4.VReg(vD0+3), sTmp1)
						a.VCndMaskB32E64(vP2, rdna4.SImm(2), rdna4.SImm(3), sTmp1)
						// Level 2: (0,2)
						a.VCmpLtF32E64(sTmp0, rdna4.VReg(vD0+2), rdna4.VReg(vD0+0))
						a.VCndMaskB32E64(vBestCBase+k, rdna4.VReg(vD0+0), rdna4.VReg(vD0+2), sTmp0)
						a.VCndMaskB32E64(vBestP, rdna4.VReg(vP0), rdna4.VReg(vP2), sTmp0)
					}

					a.VLshlrevB32(vT0, sBitShift, vBestP)
					a.VOrB32(vHAccBase+k, rdna4.VReg(vHAccBase+k), vT0)
				}
				// Single-wave lockstep: 2x DSStoreB128, NO SBarrier!
				a.SClause(1)
				a.DSStoreB128(vWrOff, vBestCBase+0, ldsCost)
				a.DSStoreB128(vWrOff, vBestCBase+4, ldsCost+16)
			}
			a.SWaitDSCnt(0)
		}

		// Flush history words into smemHist (exact same word layout as IR!)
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
			a.VAddNcU32(vT0, sTmp1, vWrOff)
			a.DSStoreB64(vT0, vHAccBase, ldsHist)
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
			a.VAddNcU32(vT0, sTmp1, vWrOff)
			a.SClause(1)
			a.DSStoreB128(vT0, vHAccBase+0, ldsHist)
			a.DSStoreB128(vT0, vHAccBase+4, ldsHist+16)
			a.Label(pfx + "no_flush")
		}

		a.SAddCoU32(sQ, sQ, rdna4.SImm(1))
		a.SCmpLtU32(sQ, rdna4.SImm(32))
		a.SCBranchSCC1(pfx + "q_loop")
	}

	// =========================================================================
	// Job Loop (ZERO SBarrier()!)
	// =========================================================================
	a.Label("job_loop")
	a.SAndB32(sHalf, sJob, rdna4.SImm(1))
	a.SLshrB32(sKvh, sJob, rdna4.SImm(1))
	a.SAndB32(sKvh, sKvh, rdna4.SImm(1))
	a.SLshrB32(sTmp0, sJob, rdna4.SImm(2)) // tokLocal
	a.SAddCoU32(sPos, sStartTok, sTmp0)

	// rowIdx = ((tokLocal << 1) + kvh) << 1 + side
	a.SLshlB32(sRowIdx, sTmp0, rdna4.SImm(1))
	a.SAddCoU32(sRowIdx, sRowIdx, sKvh)
	a.SLshlB32(sRowIdx, sRowIdx, rdna4.SImm(1))
	a.SAddCoU32(sRowIdx, sRowIdx, sSide)

	// srcBaseByte = (rowIdx << 10) + (half << 9)
	a.SLshlB32(sTmp0, sRowIdx, rdna4.SImm(10))
	a.SLshrB32(sTmp1, sRowIdx, rdna4.SImm(22))
	a.SLshlB32(sTmp2, sHalf, rdna4.SImm(9))
	a.SAddCoU32(sTmp0, sTmp0, sTmp2)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sSrcBaseLo, sResNormLo, sTmp0)
	a.SAddCoCiU32(sSrcBaseHi, sResNormHi, sTmp1)

	// =========================================================================
	// Pass 0 + Zero-LDS In-Register Argmin + 64-Step Traceback
	// =========================================================================
	emitTrellisPass(0)

	// Reduce per-lane states in VGPRs -> (vD0+0 = minC, vD0+1 = minS)
	if bits == 4 {
		a.VLshlrevB32(vD0+1, rdna4.SImm(1), vLid)
		a.VAddNcU32(vD0+2, rdna4.SImm(1), vD0+1)
		a.VCmpLtF32E64(sTmp0, rdna4.VReg(vBestCBase+1), rdna4.VReg(vBestCBase+0))
		a.VCndMaskB32E64(vD0+0, rdna4.VReg(vBestCBase+0), rdna4.VReg(vBestCBase+1), sTmp0)
		a.VCndMaskB32E64(vD0+1, rdna4.VReg(vD0+1), rdna4.VReg(vD0+2), sTmp0)
	} else {
		a.VMovB32(vD0+0, rdna4.VReg(vBestCBase+0))
		a.VLshlrevB32(vD0+1, rdna4.SImm(3), vLid)
		for k := uint32(1); k < 8; k++ {
			a.VLshlrevB32(vD0+2, rdna4.SImm(3), vLid)
			a.VAddNcU32(vD0+2, rdna4.SImm(k), vD0+2)
			a.VCmpLtF32E64(sTmp0, rdna4.VReg(vBestCBase+k), rdna4.VReg(vD0+0))
			a.VCndMaskB32E64(vD0+0, rdna4.VReg(vD0+0), rdna4.VReg(vBestCBase+k), sTmp0)
			a.VCndMaskB32E64(vD0+1, rdna4.VReg(vD0+1), rdna4.VReg(vD0+2), sTmp0)
		}
	}

	// Zero-LDS Wave32 argmin with exact lower-ID tie-break (vD0+0 = mc, vD0+1 = ms, vD0+2 = oc, vD0+3 = os)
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

	// Pass 0 traceback: 64 steps (tIdx = 127 down to 64) on lane 0, then broadcast sSelSt!
	a.SWaitDSCnt(0) // ensure final Pass 0 history flushes are visible in LDS
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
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
	a.VReadFirstLaneB32(sSelSt, vD0+1)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// =========================================================================
	// Pass 1 + 128-Step Traceback & Pack into smemHist[lastHistWordOff..]
	// =========================================================================
	emitTrellisPass(1)
	a.SWaitDSCnt(0)

	// Lane 0 runs Pass 1 128-step traceback & packs into smemHist[lastHistWordOff..]
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.VMovB32(vD0+1, sSelSt)
	a.VMovB32(vD0+2, rdna4.SImm(0))
	a.SMovB32(sQ, rdna4.SImm(0))
	a.Label("p1_tb_loop")
	a.SMovB32Lit(sTmp2, 127)
	a.SSubCoU32(sTmp2, sTmp2, sQ) // tIdx = 127 - dIdx
	a.SLshrB32(sTmp0, sTmp2, rdna4.SImm(stepDivShift))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(sShift))
	a.VAddNcU32(vD0+0, sTmp0, vD0+1)
	a.VLshlrevB32(vD0+0, rdna4.SImm(2), vD0+0)
	a.DSLoadB32(vBestP, vD0+0, ldsHist)

	// Pack sym = curS & (P-1) while DSLoad is in flight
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
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)

	// =========================================================================
	// Coalesced Global Store: lanes 0..nWordsHalf-1 write effCode & lane 0 writes effSc
	// =========================================================================
	a.SLshrB32(sTmp0, sPos, rdna4.SImm(2)) // logPage
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(2))
	a.SAddCoU32(sPtrLo, sP2SLo, sTmp1)
	a.SAddCoCiU32(sPtrHi, sP2SHi, rdna4.SImm(0))
	a.SLoadB32(sTmp1, sPtrLo, 0) // vp
	a.SMovB32(sEffCodeLo, sCodeLo)
	a.SMovB32(sEffCodeHi, sCodeHi)
	a.SMovB32(sEffScLo, sScLo)
	a.SMovB32(sEffScHi, sScHi)
	a.SWaitKMCnt(0)

	// SysRAM GTT fallback if vp == 0xFFFFFFFF && sysDirAddr != 0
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
	a.SOrB32(sTmp0, sTmp0, sTmp2) // cellHead

	a.SMovB32Lit(sTmp2, nWordsHalf*2*4)
	a.SMulI32(sTmp1, sTmp0, sTmp2)
	a.SMulHiU32(sTmp2, sTmp0, sTmp2)
	a.SAddCoU32(sEffCodeLo, sEffCodeLo, sTmp1)
	a.SAddCoCiU32(sEffCodeHi, sEffCodeHi, sTmp2)
	a.SMulI32Lit(sTmp1, sHalf, nWordsHalf*4)
	a.SAddCoU32(sEffCodeLo, sEffCodeLo, sTmp1)
	a.SAddCoCiU32(sEffCodeHi, sEffCodeHi, rdna4.SImm(0))

	// Lanes 0..nWordsHalf-1 load packed history words and write effCode
	a.VCmpGtU32(rdna4.SImm(nWordsHalf), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VLshlrevB32(vD0+0, rdna4.SImm(2), vLid)
	a.DSLoadB32(vD0+1, vD0+0, ldsHist+uint16(lastHistWordOff*4))
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(vD0+0, vD0+1, sEffCodeLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// If half == 0: lane 0 copies ResScale[rowIdx] -> effSc[cellHead]
	a.SCmpEqU32(sHalf, rdna4.SImm(0))
	a.SCBranchSCC0("skip_store")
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

	a.Label("skip_store")

	// Persistent grid-stride advance (ZERO SBarrier needed in single Wave32!)
	a.SAddCoU32(sJob, sJob, sLoopStep)
	a.SCmpLtU32(sJob, sLoopEnd)
	a.SCBranchSCC1("job_loop")

	a.Label("done_all")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	name := fmt.Sprintf("sealkv_viterbi_v2_%db", bits)
	if fastMode {
		name = fmt.Sprintf("sealkv_viterbi_v3fast_%db", bits)
	}
	if err != nil {
		panic(fmt.Sprintf("buildSealKVViterbiEncodeRawSpec(%d,%v): %v", bits, fastMode, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   64,
		SGPRCount:   64,
		LDSBytes:    ldsBytes,
		KernargSize: 72,
		MaxWGSize:   32,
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
