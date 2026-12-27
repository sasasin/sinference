package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildSealKVViterbiEncodeV2RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for bit-exact two-pass tail-biting L=10 CPTC Viterbi encoding (4-bit K / 2-bit V).
// 100% SHA-256 bit-exact with SealKVViterbiEncodeV2Spec(bits) (including persistent grid-stride
// throttling TotalJobs/GridStride and segmented SysRAM GTT fallback SysDirAddr).
//
// Key optimizations vs IR:
//   - Uniform xV4 loaded ONCE per q via SLoadB128 (0 vector global loads in trellis loop!).
//   - All P predecessor LDS costs fetched in ONE SClause burst per trellis step (1 SWaitDSCnt).
//   - Unrolled sub=0..3 + rdIsHi=0/1 with 32-bit VOP2 VSubF32 + VFmacF32 + binary-tree VCmpLtF32/VCndMaskB32.
//   - Zero-LDS Wave32 argmin via VMovB32DPP + VPermLane16B32 + VPermLaneX16B32.
//   - CU mode (WGPModeZero: true), 48 VGPRs (4-bit) / 32 VGPRs (2-bit) -> 16 waves/SIMD max occupancy!
func BuildSealKVViterbiEncodeV2RawSpec(bits int) rdna4.KernelSpec {
	if bits != 4 && bits != 2 {
		panic(fmt.Sprintf("BuildSealKVViterbiEncodeV2RawSpec: unsupported bits=%d", bits))
	}
	P := uint32(1) << bits
	S := uint32(1024) / P
	nWaves := uint32(4)
	if bits == 4 {
		nWaves = 2
	}
	localX := 32 * nWaves
	statesPerLane := S / localX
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

	// LDS layout (100% matching IR layout: smemHist at 0, smemCost at histBytes):
	//   4-bit: smemHist = 1024*4 = 4,096 B, smemCost = 128*4 = 512 B -> total = 4,608 B
	//   2-bit: smemHist = 2048*4 = 8,192 B, smemCost = 512*4 = 2,048 B -> total = 10,240 B
	ldsHist := uint16(0)
	ldsCost := uint16(histWords * 4)
	ldsBytes := uint32(ldsCost) + 2*S*4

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
		sSubID                 = 26
		sHalf                  = 27
		sKvh                   = 28
		sPos                   = 29
		sRowIdx                = 30
		sQ                     = 31
		sSrcBaseLo, sSrcBaseHi = 32, 33 // even-aligned: ResNormAddr + srcV4Base*16
		sPtrLo, sPtrHi         = 34, 35 // even-aligned scratch pointer
		sX0, sX1, sX2, sX3     = 36, 37, 38, 39 // 4-aligned (SLoadB128)
		sSelSt                 = 40
		sTmp0                  = 41
		sTmp1                  = 42
		sTmp2                  = 43
		sSaveExec              = 44
		sSaveExec2             = 45
		sFInf                  = 46 // 1e30f
		sPermX4Lo              = 48
		sPermX4Hi              = 49
		sPermX8Lo              = 50
		sPermX8Hi              = 51
		sEffCodeLo, sEffCodeHi = 52, 53 // even-aligned (for output store)
		sEffScLo, sEffScHi     = 54, 55 // even-aligned
	)

	// VGPR layout:
	//   4-bit (48 VGPRs -> W/SM=16):
	//     v[0:15]  : vCb[0..15]
	//     v[16:31] : vPrev[0..15] (also vCand[0..15])
	//     v[32:39] : vP[0..7]
	//     v40      : vLid (= myState[0])
	//     v41      : vRdOff0 ((myState[0] >> 4) * 4)
	//     v42      : vWrOff0 (myState[0] * 4)
	//     v43      : vW4_0
	//     v44      : vHAcc0
	//     v[45:47] : vT0..vT2
	//   2-bit (32 VGPRs -> W/SM=16):
	//     v[0:7]   : vCb (k=0: 0..3, k=1: 4..7)
	//     v[8:15]  : vPrev (k=0: 8..11, k=1: 12..15)
	//     v[16:19] : vP (k=0: 16..17, k=1: 18..19)
	//     v20      : vLid (= myState[0])
	//     v21      : vState1 (= myState[1] = lid + 128)
	//     v22      : vRdOff0 ((myState[0] >> 2) * 4)
	//     v23      : vRdOff1 ((myState[1] >> 2) * 4)
	//     v24      : vWrOff0 (myState[0] * 4)
	//     v25      : vWrOff1 (myState[1] * 4)
	//     v26      : vW4_0
	//     v27      : vW4_1
	//     v28      : vHAcc0
	//     v29      : vHAcc1
	//     v[30:31] : vT0..vT1
	var (
		vgprCount uint32
		vCbBase   uint32
		vPrevBase uint32
		vPBase    uint32
		vLid      uint32
		vState1   uint32
		vRdOff    [2]uint32
		vWrOff    [2]uint32
		vW4       [2]uint32
		vHAcc     [2]uint32
		vT0, vT1  uint32
	)
	if bits == 4 {
		vgprCount = 48
		vCbBase = 0
		vPrevBase = 16
		vPBase = 32
		vLid = 40
		vRdOff[0] = 41
		vWrOff[0] = 42
		vW4[0] = 43
		vHAcc[0] = 44
		vT0, vT1 = 45, 46
	} else {
		vgprCount = 32
		vCbBase = 0
		vPrevBase = 8
		vPBase = 16
		vLid = 20
		vState1 = 21
		vRdOff[0], vRdOff[1] = 22, 23
		vWrOff[0], vWrOff[1] = 24, 25
		vW4[0], vW4[1] = 26, 27
		vHAcc[0], vHAcc[1] = 28, 29
		vT0, vT1 = 30, 31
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

	// Uniform subID & constants
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.SMovB32Lit(sFInf, math.Float32bits(float32(1e30)))
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)

	// Per-lane state & LDS byte offsets
	if bits == 4 {
		a.VLshrrevB32(vRdOff[0], rdna4.SImm(4), vLid)
		a.VLshlrevB32(vRdOff[0], rdna4.SImm(2), vRdOff[0])
		a.VLshlrevB32(vWrOff[0], rdna4.SImm(2), vLid)
	} else {
		a.VAddNcU32Lit(vState1, 128, vLid)
		a.VLshrrevB32(vRdOff[0], rdna4.SImm(2), vLid)
		a.VLshlrevB32(vRdOff[0], rdna4.SImm(2), vRdOff[0])
		a.VLshrrevB32(vRdOff[1], rdna4.SImm(2), vState1)
		a.VLshlrevB32(vRdOff[1], rdna4.SImm(2), vRdOff[1])
		a.VLshlrevB32(vWrOff[0], rdna4.SImm(2), vLid)
		a.VLshlrevB32(vWrOff[1], rdna4.SImm(2), vState1)
	}

	// Preload codebook cbReg[p][k] ONCE into VGPRs using batched SClause!
	if bits == 4 {
		a.SClause(15)
		for p := uint32(0); p < 16; p++ {
			a.GlobalLoadB32(vCbBase+p, vWrOff[0], sCbLo, int32(p*S*4))
		}
	} else {
		a.SClause(7)
		for p := uint32(0); p < 4; p++ {
			a.GlobalLoadB32(vCbBase+p, vWrOff[0], sCbLo, int32(p*S*4))
		}
		for p := uint32(0); p < 4; p++ {
			a.GlobalLoadB32(vCbBase+4+p, vWrOff[1], sCbLo, int32(p*S*4))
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

	// =========================================================================
	// Job Loop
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

	// srcBaseByte = ((rowIdx << 6) + (half << 5)) * 16 = (rowIdx << 10) + (half << 9)
	a.SLshlB32(sTmp0, sRowIdx, rdna4.SImm(10))
	a.SLshrB32(sTmp1, sRowIdx, rdna4.SImm(22))
	a.SLshlB32(sTmp2, sHalf, rdna4.SImm(9))
	a.SAddCoU32(sTmp0, sTmp0, sTmp2)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sSrcBaseLo, sResNormLo, sTmp0)
	a.SAddCoCiU32(sSrcBaseHi, sResNormHi, sTmp1)

	// Helper: emit ONE full trellis pass (pass = 0 or 1, q = 0..31)
	emitTrellisPass := func(pass int) {
		pfx := fmt.Sprintf("p%d_", pass)
		if pass == 0 {
			a.VMovB32(vT0, rdna4.SImm(0))
			for k := uint32(0); k < statesPerLane; k++ {
				a.DSStoreB32(vWrOff[k], vT0, ldsCost)
				a.VMovB32(vHAcc[k], rdna4.SImm(0))
			}
		} else {
			// Load selSt from smemCost[S] (scalar-uniform across WG!)
			a.VMovB32(vT0, rdna4.SImm(0))
			a.DSLoadB32(vT1, vT0, ldsCost+uint16(S*4))
			a.SWaitDSCnt(0)
			a.VReadLaneB32(sSelSt, vT1, rdna4.SImm(0))
			for k := uint32(0); k < statesPerLane; k++ {
				stReg := vLid
				if k == 1 {
					stReg = vState1
				}
				a.VCmpEqU32(sSelSt, stReg)
				a.VCndMaskB32E64(vT0, sFInf, rdna4.SImm(0), rdna4.RegVccLo)
				a.DSStoreB32(vWrOff[k], vT0, ldsCost)
				a.VMovB32(vHAcc[k], rdna4.SImm(0))
			}
		}
		a.SWaitDSCnt(0)
		a.SBarrier()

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
		a.SWaitKMCnt(0)

		// Unrolled sub = 0..3 (x = sX[3 - sub])
		for sub := uint32(0); sub < 4; sub++ {
			sXCur := uint32(sX0) + (3 - sub)
			rdBase := ldsCost
			wrBase := ldsCost + uint16(S*4)
			if (sub & 1) == 1 {
				rdBase, wrBase = wrBase, rdBase
			}

			if bits == 4 {
				// 16 predecessor loads in ONE SClause(15) burst!
				a.SClause(15)
				for p := uint32(0); p < 16; p++ {
					a.DSLoadB32(vPrevBase+p, vRdOff[0], rdBase+uint16(p*prevStride*4))
				}
				a.SWaitDSCnt(0)

				// cands[p] = (x - cb[p])^2 + prev[p] in-place into vPrev[0..15]
				for p := uint32(0); p < 16; p++ {
					a.VSubF32(vT0, sXCur, vCbBase+p)
					a.VFmacF32(vPrevBase+p, rdna4.VReg(vT0), vT0)
				}

				// Bit-exact binary tree reduction (matches IR step = 16, 8, 4, 2!)
				// Level 1 (16 -> 8): p indices are inline constants 2*i and 2*i+1!
				for i := uint32(0); i < 8; i++ {
					a.VCmpLtF32(rdna4.VReg(vPrevBase+2*i+1), vPrevBase+2*i)
					a.VCndMaskB32(vPrevBase+i, rdna4.VReg(vPrevBase+2*i), vPrevBase+2*i+1)
					a.VCndMaskB32E64(vPBase+i, rdna4.SImm(2*i), rdna4.SImm(2*i+1), rdna4.RegVccLo)
				}
				// Level 2 (8 -> 4)
				for i := uint32(0); i < 4; i++ {
					a.VCmpLtF32(rdna4.VReg(vPrevBase+2*i+1), vPrevBase+2*i)
					a.VCndMaskB32(vPrevBase+i, rdna4.VReg(vPrevBase+2*i), vPrevBase+2*i+1)
					a.VCndMaskB32(vPBase+i, rdna4.VReg(vPBase+2*i), vPBase+2*i+1)
				}
				// Level 3 (4 -> 2)
				for i := uint32(0); i < 2; i++ {
					a.VCmpLtF32(rdna4.VReg(vPrevBase+2*i+1), vPrevBase+2*i)
					a.VCndMaskB32(vPrevBase+i, rdna4.VReg(vPrevBase+2*i), vPrevBase+2*i+1)
					a.VCndMaskB32(vPBase+i, rdna4.VReg(vPBase+2*i), vPBase+2*i+1)
				}
				// Level 4 (2 -> 1)
				a.VCmpLtF32(rdna4.VReg(vPrevBase+1), vPrevBase+0)
				a.VCndMaskB32(vPrevBase+0, rdna4.VReg(vPrevBase+0), vPrevBase+1)
				a.VCndMaskB32(vPBase+0, rdna4.VReg(vPBase+0), vPBase+1)

				a.DSStoreB32(vWrOff[0], vPrevBase+0, wrBase)
				if sub == 0 {
					a.VMovB32(vW4[0], rdna4.VReg(vPBase+0))
				} else {
					a.VLshlAddU32(vW4[0], rdna4.VReg(vPBase+0), rdna4.SImm(sub*4), rdna4.VReg(vW4[0]))
				}
			} else {
				// 2-bit: 2 states x 4 preds = 8 DSLoadB32 in ONE SClause(7) burst!
				a.SClause(7)
				for k := uint32(0); k < 2; k++ {
					for p := uint32(0); p < 4; p++ {
						a.DSLoadB32(vPrevBase+k*4+p, vRdOff[k], rdBase+uint16(p*prevStride*4))
					}
				}
				a.SWaitDSCnt(0)

				for k := uint32(0); k < 2; k++ {
					cbK := vCbBase + k*4
					prK := vPrevBase + k*4
					pK := vPBase + k*2
					for p := uint32(0); p < 4; p++ {
						a.VSubF32(vT0, sXCur, cbK+p)
						a.VFmacF32(prK+p, rdna4.VReg(vT0), vT0)
					}
					// Level 1 (4 -> 2)
					for i := uint32(0); i < 2; i++ {
						a.VCmpLtF32(rdna4.VReg(prK+2*i+1), prK+2*i)
						a.VCndMaskB32(prK+i, rdna4.VReg(prK+2*i), prK+2*i+1)
						a.VCndMaskB32E64(pK+i, rdna4.SImm(2*i), rdna4.SImm(2*i+1), rdna4.RegVccLo)
					}
					// Level 2 (2 -> 1)
					a.VCmpLtF32(rdna4.VReg(prK+1), prK+0)
					a.VCndMaskB32(prK+0, rdna4.VReg(prK+0), prK+1)
					a.VCndMaskB32(pK+0, rdna4.VReg(pK+0), pK+1)

					if sub == 0 {
						a.VMovB32(vW4[k], rdna4.VReg(pK+0))
					} else {
						a.VLshlAddU32(vW4[k], rdna4.VReg(pK+0), rdna4.SImm(sub*2), rdna4.VReg(vW4[k]))
					}
				}
				a.SClause(1)
				a.DSStoreB32(vWrOff[0], vPrevBase+0, wrBase)
				a.DSStoreB32(vWrOff[1], vPrevBase+4, wrBase)
			}
			a.SWaitDSCnt(0)
			a.SBarrier()
		}

		// Flush history word into smemHist
		if bits == 4 {
			a.SAndB32(sTmp0, sQ, rdna4.SImm(1))
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0(pfx + "h_hi")
			a.VMovB32(vHAcc[0], rdna4.VReg(vW4[0]))
			a.SBranch(pfx + "h_done")

			a.Label(pfx + "h_hi")
			if pass == 0 {
				a.SCmpLtU32(sQ, rdna4.SImm(16))
				a.SCBranchSCC1(pfx + "h_done")
			}
			a.VLshlAddU32(vT0, rdna4.VReg(vW4[0]), rdna4.SImm(16), rdna4.VReg(vHAcc[0]))
			// byteOff = ((q >> 1) << sShift + myState) * 4 = ((q >> 1) << (sShift+2)) + vWrOff[0]
			a.SLshrB32(sTmp1, sQ, rdna4.SImm(1))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(sShift+2))
			a.VAddNcU32(vT1, sTmp1, vWrOff[0])
			a.DSStoreB32(vT1, vT0, ldsHist)
			a.Label(pfx + "h_done")
		} else {
			// bits == 2: qMod = q & 3, qShift = qMod << 3
			a.SAndB32(sTmp0, sQ, rdna4.SImm(3))
			a.SCmpEqU32(sTmp0, rdna4.SImm(0))
			a.SCBranchSCC0(pfx + "h_or")
			a.VMovB32(vHAcc[0], rdna4.VReg(vW4[0]))
			a.VMovB32(vHAcc[1], rdna4.VReg(vW4[1]))
			a.SBranch(pfx + "h_done")

			a.Label(pfx + "h_or")
			a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(3)) // qShift (8, 16, 24)
			a.VLshlrevB32(vT0, sTmp1, vW4[0])
			a.VOrB32(vHAcc[0], rdna4.VReg(vHAcc[0]), vT0)
			a.VLshlrevB32(vT0, sTmp1, vW4[1])
			a.VOrB32(vHAcc[1], rdna4.VReg(vHAcc[1]), vT0)

			a.SCmpEqU32(sTmp0, rdna4.SImm(3))
			a.SCBranchSCC0(pfx + "h_done")
			if pass == 0 {
				a.SCmpLtU32(sQ, rdna4.SImm(16))
				a.SCBranchSCC1(pfx + "h_done")
			}
			// byteOff = ((q >> 2) << (sShift+2)) + vWrOff[k]
			a.SLshrB32(sTmp1, sQ, rdna4.SImm(2))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(sShift+2))
			a.VAddNcU32(vT0, sTmp1, vWrOff[0])
			a.VAddNcU32(vT1, sTmp1, vWrOff[1])
			a.SClause(1)
			a.DSStoreB32(vT0, vHAcc[0], ldsHist)
			a.DSStoreB32(vT1, vHAcc[1], ldsHist)
			a.Label(pfx + "h_done")
		}

		a.SAddCoU32(sQ, sQ, rdna4.SImm(1))
		a.SCmpLtU32(sQ, rdna4.SImm(32))
		a.SCBranchSCC1(pfx + "q_loop")
	}

	// =========================================================================
	// Pass 0 + Zero-LDS Argmin + 64-Step Traceback -> selSt in smemCost[S]
	// =========================================================================
	emitTrellisPass(0)

	// Load final costs from smemCost[0..S-1] into (vPrevBase+0 = minC, vPrevBase+1 = minS)
	if bits == 4 {
		a.DSLoadB32(vPrevBase+0, vWrOff[0], ldsCost)
		a.VMovB32(vPrevBase+1, rdna4.VReg(vLid))
		a.SWaitDSCnt(0)
	} else {
		a.SClause(1)
		a.DSLoadB32(vPrevBase+0, vWrOff[0], ldsCost)
		a.DSLoadB32(vPrevBase+2, vWrOff[1], ldsCost)
		a.VMovB32(vPrevBase+1, rdna4.VReg(vLid))
		a.SWaitDSCnt(0)
		a.VCmpLtF32(rdna4.VReg(vPrevBase+2), vPrevBase+0)
		a.VCndMaskB32(vPrevBase+0, rdna4.VReg(vPrevBase+0), vPrevBase+2)
		a.VCndMaskB32(vPrevBase+1, rdna4.VReg(vPrevBase+1), vState1)
	}

	// Wave32 argmin with tie-break (oc < mc || (oc == mc && os < ms)):
	// Uses vPrevBase+0 (mc), vPrevBase+1 (ms), vPrevBase+2 (oc), vPrevBase+3 (os)!
	emitArgminStep := func(sh uint32) {
		switch sh {
		case 1:
			a.VMovB32DPP(vPrevBase+2, vPrevBase+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VMovB32DPP(vPrevBase+3, vPrevBase+1, rdna4.DPPQuadPerm(1, 0, 3, 2))
		case 2:
			a.VMovB32DPP(vPrevBase+2, vPrevBase+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VMovB32DPP(vPrevBase+3, vPrevBase+1, rdna4.DPPQuadPerm(2, 3, 0, 1))
		case 4:
			a.VPermLane16B32(vPrevBase+2, vPrevBase+0, sPermX4Lo, sPermX4Hi)
			a.VPermLane16B32(vPrevBase+3, vPrevBase+1, sPermX4Lo, sPermX4Hi)
		case 8:
			a.VPermLane16B32(vPrevBase+2, vPrevBase+0, sPermX8Lo, sPermX8Hi)
			a.VPermLane16B32(vPrevBase+3, vPrevBase+1, sPermX8Lo, sPermX8Hi)
		case 16:
			a.VPermLaneX16B32(vPrevBase+2, vPrevBase+0, rdna4.SImm(0), rdna4.SImm(0))
			a.VPermLaneX16B32(vPrevBase+3, vPrevBase+1, rdna4.SImm(0), rdna4.SImm(0))
		}
		// take = (oc < mc) || ((oc == mc) && (os < ms))
		a.VCmpLtF32E64(sTmp0, rdna4.VReg(vPrevBase+2), rdna4.VReg(vPrevBase+0))
		a.VCmpE64(0x12, sTmp1, rdna4.VReg(vPrevBase+2), rdna4.VReg(vPrevBase+0)) // VCmpEqF32
		a.VCmpE64(0x49, sTmp2, rdna4.VReg(vPrevBase+3), rdna4.VReg(vPrevBase+1)) // VCmpLtU32
		a.SAndB32(sTmp1, sTmp1, sTmp2)
		a.SOrB32(sTmp0, sTmp0, sTmp1)
		a.VCndMaskB32E64(vPrevBase+0, rdna4.VReg(vPrevBase+0), rdna4.VReg(vPrevBase+2), sTmp0)
		a.VCndMaskB32E64(vPrevBase+1, rdna4.VReg(vPrevBase+1), rdna4.VReg(vPrevBase+3), sTmp0)
	}
	for _, sh := range []uint32{1, 2, 4, 8, 16} {
		emitArgminStep(sh)
	}

	// Lane 0 of each wave stores (minC, minS) into smemCost[S + subID] & smemCost[S + nWaves + subID]
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.VMovB32(vT0, sTmp0)
	a.SClause(1)
	a.DSStoreB32(vT0, vPrevBase+0, ldsCost+uint16(S*4))
	a.DSStoreB32(vT0, vPrevBase+1, ldsCost+uint16((S+nWaves)*4))
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Wave 0, Lane 0 reduces across nWaves and runs Pass 0 64-step traceback!
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_p0_tb")
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.VMovB32(vT0, rdna4.SImm(0))
	a.SClause(1)
	a.DSLoadB32(vPrevBase+0, vT0, ldsCost+uint16(S*4))
	a.DSLoadB32(vPrevBase+1, vT0, ldsCost+uint16((S+nWaves)*4))
	a.SWaitDSCnt(0)
	for w := uint32(1); w < nWaves; w++ {
		a.SClause(1)
		a.DSLoadB32(vPrevBase+2, vT0, ldsCost+uint16((S+w)*4))
		a.DSLoadB32(vPrevBase+3, vT0, ldsCost+uint16((S+nWaves+w)*4))
		a.SWaitDSCnt(0)
		a.VCmpLtF32E64(sTmp0, rdna4.VReg(vPrevBase+2), rdna4.VReg(vPrevBase+0))
		a.VCmpE64(0x12, sTmp1, rdna4.VReg(vPrevBase+2), rdna4.VReg(vPrevBase+0))
		a.VCmpE64(0x49, sTmp2, rdna4.VReg(vPrevBase+3), rdna4.VReg(vPrevBase+1))
		a.SAndB32(sTmp1, sTmp1, sTmp2)
		a.SOrB32(sTmp0, sTmp0, sTmp1)
		a.VCndMaskB32E64(vPrevBase+0, rdna4.VReg(vPrevBase+0), rdna4.VReg(vPrevBase+2), sTmp0)
		a.VCndMaskB32E64(vPrevBase+1, rdna4.VReg(vPrevBase+1), rdna4.VReg(vPrevBase+3), sTmp0)
	}
	// Pass 0 traceback: 64 steps (tIdx = 127 down to 64)
	// curS is in vPrevBase+1!
	a.SMovB32Lit(sQ, 127) // tIdx
	a.Label("p0_tb_loop")
	// addr = (((tIdx >> stepDivShift) << sShift) + curS) * 4
	a.SLshrB32(sTmp0, sQ, rdna4.SImm(stepDivShift))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(sShift))
	a.VAddNcU32(vT0, sTmp0, vPrevBase+1)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
	a.DSLoadB32(vT1, vT0, ldsHist)
	a.SAndB32(sTmp1, sQ, rdna4.SImm(stepModMask))
	a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(stepBitMul))
	a.SWaitDSCnt(0)
	// hp = (hWord >> shift) & (P-1); nextS = ((hp << sShift) + curS) >> bits
	a.VLshrrevB32(vT1, sTmp1, vT1)
	a.VAndB32(vT1, rdna4.SImm(P-1), vT1)
	a.VLshlAddU32(vPrevBase+1, rdna4.VReg(vT1), rdna4.SImm(sShift), rdna4.VReg(vPrevBase+1))
	a.VLshrrevB32(vPrevBase+1, rdna4.SImm(uint32(bits)), vPrevBase+1)

	a.SSubCoU32(sQ, sQ, rdna4.SImm(1))
	a.SCmpGeU32Lit(sQ, 64)
	a.SCBranchSCC1("p0_tb_loop")

	// Store selSt into smemCost[S]
	a.VMovB32(vT0, rdna4.SImm(0))
	a.DSStoreB32(vT0, vPrevBase+1, ldsCost+uint16(S*4))
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("skip_p0_tb")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// =========================================================================
	// Pass 1 + 128-Step Traceback & Pack into smemHist[lastHistWordOff..]
	// =========================================================================
	emitTrellisPass(1)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Wave 0, Lane 0 runs Pass 1 128-step traceback & packs into smemHist[lastHistWordOff..]
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_p1_tb")
	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.VMovB32(vPrevBase+1, sSelSt)    // curS = selSt
	a.VMovB32(vPrevBase+2, rdna4.SImm(0)) // packWord = 0

	a.SMovB32(sQ, rdna4.SImm(0)) // dIdx = 0..127
	a.Label("p1_tb_loop")
	a.SMovB32Lit(sTmp2, 127)
	a.SSubCoU32(sTmp2, sTmp2, sQ) // tIdx = 127 - dIdx
	a.SLshrB32(sTmp0, sTmp2, rdna4.SImm(stepDivShift))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(sShift))
	a.VAddNcU32(vT0, sTmp0, vPrevBase+1)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
	a.DSLoadB32(vT1, vT0, ldsHist)

	// sym = curS & (P-1); pack into packWord while DSLoad is in flight!
	a.VAndB32(vPrevBase+3, rdna4.SImm(P-1), vPrevBase+1)
	a.SAndB32(sTmp0, sQ, rdna4.SImm(stepModMask)) // subIdx
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("p1_pack_or")
	a.VMovB32(vPrevBase+2, rdna4.VReg(vPrevBase+3))
	a.SBranch("p1_pack_done")
	a.Label("p1_pack_or")
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(stepBitMul))
	a.VLshlrevB32(vPrevBase+3, sTmp1, vPrevBase+3)
	a.VOrB32(vPrevBase+2, rdna4.VReg(vPrevBase+2), vPrevBase+3)
	a.Label("p1_pack_done")

	// Flush packWord when subIdx == stepModMask
	a.SCmpEqU32(sTmp0, rdna4.SImm(stepModMask))
	a.SCBranchSCC0("p1_no_flush")
	a.SLshrB32(sTmp1, sQ, rdna4.SImm(stepDivShift))
	a.SAddCoU32Lit(sTmp1, sTmp1, lastHistWordOff)
	a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
	a.VMovB32(vT0, sTmp1)
	a.DSStoreB32(vT0, vPrevBase+2, ldsHist)
	a.Label("p1_no_flush")

	// Finish curS update from hWord
	a.SAndB32(sTmp1, sTmp2, rdna4.SImm(stepModMask))
	a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(stepBitMul))
	a.SWaitDSCnt(0)
	a.VLshrrevB32(vT1, sTmp1, vT1)
	a.VAndB32(vT1, rdna4.SImm(P-1), vT1)
	a.VLshlAddU32(vPrevBase+1, rdna4.VReg(vT1), rdna4.SImm(sShift), rdna4.VReg(vPrevBase+1))
	a.VLshrrevB32(vPrevBase+1, rdna4.SImm(uint32(bits)), vPrevBase+1)

	a.SAddCoU32(sQ, sQ, rdna4.SImm(1))
	a.SCmpLtU32Lit(sQ, 128)
	a.SCBranchSCC1("p1_tb_loop")

	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("skip_p1_tb")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// =========================================================================
	// Coalesced Global Store: Wave 0, lanes 0..nWordsHalf-1 write effCode & effSc!
	// =========================================================================
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_store")

	// Resolve logPage -> (effPage, effCode, effSc) ONCE in SGPRs (uniform across WG!)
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

	// If vp == 0xFFFFFFFF && sysDirAddr != 0 -> load segment bases from sysDirAddr!
	a.SCmpEqU32(sTmp1, rdna4.SNeg(-1))
	a.SCBranchSCC0("store_vram")
	a.SOrB32(sTmp2, sSysDirLo, sSysDirHi)
	a.SCmpEqU32(sTmp2, rdna4.SImm(0))
	a.SCBranchSCC1("store_vram")

	// dirBase = (logPage >> KVSysSegShift) << 2; byte off = (dirBase + side)*8
	a.SLshrB32(sTmp2, sTmp0, rdna4.SImm(KVSysSegShift))
	a.SLshlB32(sTmp2, sTmp2, rdna4.SImm(2))
	a.SAddCoU32(sTmp2, sTmp2, sSide)
	a.SLshlB32(sTmp2, sTmp2, rdna4.SImm(3)) // * 8 B
	a.SAddCoU32(sPtrLo, sSysDirLo, sTmp2)
	a.SAddCoCiU32(sPtrHi, sSysDirHi, rdna4.SImm(0))
	a.SLoadB64(sEffCodeLo, sPtrLo, 0)
	a.SLoadB64(sEffScLo, sPtrLo, 16) // (dirBase + 2 + side) * 8 = +16 B!
	a.SAndB32Lit(sTmp1, sTmp0, KVSysSegMask) // effPage = logPage & KVSysSegMask
	a.SWaitKMCnt(0)

	a.Label("store_vram")
	// cellHead = (((effPage << 1) + kvh) << 2) | (pos & 3)
	a.SLshlB32(sTmp0, sTmp1, rdna4.SImm(1))
	a.SAddCoU32(sTmp0, sTmp0, sKvh)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.SAndB32(sTmp2, sPos, rdna4.SImm(3))
	a.SOrB32(sTmp0, sTmp0, sTmp2) // sTmp0 = cellHead!

	// dstBaseWord = cellHead * (nWordsHalf*2) + half * nWordsHalf -> 64-bit byte offset into sEffCode
	a.SMovB32Lit(sTmp2, nWordsHalf*2*4)
	a.SMulI32(sTmp1, sTmp0, sTmp2)
	a.SMulHiU32(sTmp2, sTmp0, sTmp2)
	a.SAddCoU32(sEffCodeLo, sEffCodeLo, sTmp1)
	a.SAddCoCiU32(sEffCodeHi, sEffCodeHi, sTmp2)
	a.SMulI32Lit(sTmp1, sHalf, nWordsHalf*4)
	a.SAddCoU32(sEffCodeLo, sEffCodeLo, sTmp1)
	a.SAddCoCiU32(sEffCodeHi, sEffCodeHi, rdna4.SImm(0))

	// Active mask: lid < nWordsHalf
	a.VCmpGtU32(rdna4.SImm(nWordsHalf), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.DSLoadB32(vT0, vWrOff[0], ldsHist+uint16(lastHistWordOff*4))
	a.SWaitDSCnt(0)
	a.GlobalStoreB32(vWrOff[0], vT0, sEffCodeLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// If half == 0: lane 0 copies ResScale[rowIdx] -> effSc[cellHead]
	a.SCmpEqU32(sHalf, rdna4.SImm(0))
	a.SCBranchSCC0("skip_store")
	a.SLshlB32(sTmp1, sRowIdx, rdna4.SImm(2))
	a.SAddCoU32(sPtrLo, sResScLo, sTmp1)
	a.SAddCoCiU32(sPtrHi, sResScHi, rdna4.SImm(0))
	a.SLoadB32(sTmp2, sPtrLo, 0) // resSc u32
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(2)) // cellHead * 4
	a.SLshrB32(sTmp0, sTmp0, rdna4.SImm(30))
	a.SAddCoU32(sEffScLo, sEffScLo, sTmp1)
	a.SAddCoCiU32(sEffScHi, sEffScHi, sTmp0)
	a.SWaitKMCnt(0)

	a.SAndSaveExecB32(sSaveExec, rdna4.SImm(1))
	a.VMovB32(vT0, rdna4.SImm(0))
	a.VMovB32(vT1, sTmp2)
	a.GlobalStoreB32(vT0, vT1, sEffScLo, 0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.Label("skip_store")

	// Persistent grid-stride advance
	a.SAddCoU32(sJob, sJob, sLoopStep)
	a.SCmpLtU32(sJob, sLoopEnd)
	a.SCBranchSCC0("done_all")
	a.SBarrier()
	a.SBranch("job_loop")

	a.Label("done_all")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildSealKVViterbiEncodeV2RawSpec(%d): %v", bits, err))
	}
	spec := rdna4.KernelSpec{
		Name:        fmt.Sprintf("sealkv_viterbi_v2_%db", bits),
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
		panic(fmt.Sprintf("ValidateKernelSpec(sealkv_viterbi_v2_%db): %v", bits, err))
	}
	return spec
}
