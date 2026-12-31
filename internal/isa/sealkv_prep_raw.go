package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildQSANormRoPEKVSealPrepRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for QSANormRoPEKVSealPrep (Q/K RMSNorm + high-precision Cody-Waite partial YaRN
// RoPE(64) with optional 3D M-RoPE + zero-LDS DPP/PermLane RHT256 + FP16x2 packing into
// SinkKV, WinKV ring, and optional StageKV).
// Grid = (4, T, 1) [8 heads/WG, 1 head per Wave32], localX = 256.
// Uses SealKVPrepPushConst (104 bytes).
func BuildQSANormRoPEKVSealPrepRawSpec() rdna4.KernelSpec {
	const (
		// Hardware IDs
		sWg  = 2
		sTok = 3

		// Kernarg SealKVPrepPushConst (104 B = 26 SGPRs, s4..s29)
		sQFullLo, sQFullHi           = 4, 5   // 0x00
		sKInLo, sKInHi               = 6, 7   // 0x08
		sVInLo, sVInHi               = 8, 9   // 0x10
		sQNormLo, sQNormHi           = 10, 11 // 0x18
		sKNormLo, sKNormHi           = 12, 13 // 0x20
		sSinkLo, sSinkHi             = 14, 15 // 0x28
		sWinLo, sWinHi               = 16, 17 // 0x30
		sStageLo, sStageHi           = 18, 19 // 0x38
		sInvFreqLo, sInvFreqHi       = 20, 21 // 0x40
		sPos3DLo, sPos3DHi           = 22, 23 // 0x48
		sBasePosPC                   = 24     // 0x50
		sT                           = 25     // 0x54
		sMScalePC                    = 26     // 0x58
		sFlags                       = 27     // 0x5C
		sBasePosPtrLo, sBasePosPtrHi = 28, 29 // 0x60

		sSubID     = 30
		sH         = 31
		sBasePos   = 32
		sPos       = 33
		sMScale    = 34
		sRotQ      = 35
		sHasStage  = 36
		sIsSink    = 37
		sWriteWin  = 38
		sWinSlot   = 39
		sTmp0      = 40
		sTmp1      = 41
		sTmp2      = 42
		sSaveExec  = 43
		sSaveExec2 = 44
		sKvh       = 45

		sRowLo, sRowHi = 46, 47
		sPermX4Lo      = 48
		sPermX4Hi      = 49
		sPermX8Lo      = 50
		sPermX8Hi      = 51
		sDstLo, sDstHi = 52, 53
		sPtrLo, sPtrHi = 54, 55
		sInv256        = 56
		sEps           = 57
		sInv2Pi        = 58
		sF1            = 59
		sFInv16        = 60
		sTmp3          = 61
	)
	const (
		vLid       = 0
		vSubID     = 1
		vLane      = 2
		vLane4     = 3
		vZero      = 4
		vCos       = 5
		vSin       = 6
		vFreq      = 7
		vInvRMS    = 8
		vHalfLane4 = 9

		vVBase = 10 // 10..17 (8 elements d = lane + j*32)
		vWBase = 18 // 18..25 (normW / RHT butterfly scratch / packed FP16x2)

		vT0 = 26
		vT1 = 27
		vT2 = 28
		vT3 = 29
		vT4 = 30
		vT5 = 31
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.VMovB32(vZero, rdna4.SImm(0))
	a.SMovB32(sWg, rdna4.RegTTmp9)
	a.SAndB32Lit(sTok, rdna4.RegTTmp7, 0xFFFF)

	// Load all 104 bytes of kernarg (32 + 32 + 32 + 8)
	a.SLoadB256(sQFullLo, 0, 0x00)
	a.SLoadB256(sKNormLo, 0, 0x20)
	a.SLoadB256(sInvFreqLo, 0, 0x40)
	a.SLoadB64(sBasePosPtrLo, 0, 0x60)

	// Per-thread constants
	a.VLshrrevB32(vSubID, rdna4.SImm(5), vLid)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vLane4, rdna4.SImm(2), vLane)
	a.VLshrrevB32(vHalfLane4, rdna4.SImm(1), vLane)
	a.VLshlrevB32(vHalfLane4, rdna4.SImm(2), vHalfLane4)
	a.VReadFirstLaneB32(sSubID, vSubID)

	// h = (wg << 3) | subID; early exit if h >= 26
	a.SLshlB32(sH, sWg, rdna4.SImm(3))
	a.SOrB32(sH, sH, sSubID)
	a.SCmpLtU32Lit(sH, 26)
	a.SCBranchSCC0("prep_done")

	// Scalar constants
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sInv256, math.Float32bits(float32(1.0/256.0)))
	a.SMovB32Lit(sEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(sInv2Pi, math.Float32bits(float32(1.0/(2.0*math.Pi))))
	a.SMovB32Lit(sF1, math.Float32bits(float32(1.0)))
	a.SMovB32Lit(sFInv16, math.Float32bits(float32(1.0/16.0)))

	a.SWaitKMCnt(0)

	// basePos = (basePosPtr != 0) ? L2Load(basePosPtr[0]) : basePosPC
	a.SMovB32(sBasePos, sBasePosPC)
	a.SOrB32(sTmp0, sBasePosPtrLo, sBasePosPtrHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("prep_basepos_done")
	a.GlobalLoadB32(vT0, vZero, sBasePosPtrLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sBasePos, vT0)
	a.Label("prep_basepos_done")

	a.SAddCoU32(sPos, sBasePos, sTok)
	a.SOrB32(sHasStage, sStageLo, sStageHi)
	a.SAndB32(sRotQ, sFlags, rdna4.SImm(1))

	// mscale = (mscalePC > 0.0) ? mscalePC : 1.0
	a.VCmpLtF32E64(sTmp0, rdna4.SImm(0), sMScalePC)
	a.SMovB32(sMScale, sF1)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sMScale, sF1, sMScalePC)

	// freq = (invFreqAddr != 0) ? invFreq[lane] : exp(lane * log(1e7)*(-2/64))
	a.SOrB32(sTmp0, sInvFreqLo, sInvFreqHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("prep_freq_fb")
	a.GlobalLoadB32(vFreq, vLane4, sInvFreqLo, 0)
	a.SWaitLoadCnt(0)
	a.SBranch("prep_freq_done")
	a.Label("prep_freq_fb")
	a.VCvtF32U32(vT0, rdna4.VReg(vLane))
	a.VMulF32Lit(vT0, math.Float32bits(float32(math.Log(1e7)*(-2.0/64.0))), vT0)
	a.VMulF32Lit(vT0, math.Float32bits(float32(math.Log2E)), vT0)
	a.VExpF32(vFreq, rdna4.VReg(vT0))
	a.Label("prep_freq_done")

	// ropePos = (pos3DAddr != 0) ? pos3D[tok*3 + (lane % 3)] : pos
	// Exact lane % 3 for lane in 0..31: q = (lane * 11) >> 5; axis = lane - 3*q
	a.VMovB32(vT0, sPos)
	a.SOrB32(sTmp0, sPos3DLo, sPos3DHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("prep_pos3d_done")
	a.VMulU32U24(vT1, rdna4.SImm(11), vLane)
	a.VLshrrevB32(vT1, rdna4.SImm(5), vT1)
	a.VMulU32U24(vT2, rdna4.SImm(3), vT1)
	a.VSubNcU32(vT1, rdna4.VReg(vLane), vT2) // axis in 0..2
	a.SMulI32Lit(sTmp0, sTok, 3)
	a.VAddNcU32(vT1, sTmp0, vT1)
	a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
	a.GlobalLoadB32(vT0, vT1, sPos3DLo, 0)
	a.SWaitLoadCnt(0)
	a.Label("prep_pos3d_done")

	// High-precision 3-term Cody-Waite 2*pi range reduction -> turns for RDNA4 v_cos_f32 / v_sin_f32
	a.VCvtF32U32(vT0, rdna4.VReg(vT0))
	a.VMulF32(vT1, rdna4.VReg(vT0), vFreq) // theta
	a.VMulF32(vT2, sInv2Pi, vT1)           // theta / (2*pi)
	a.VRndneF32(vT2, rdna4.VReg(vT2))      // k
	a.SMovB32Lit(sTmp0, math.Float32bits(float32(-6.25)))
	a.VFmaF32(vT1, rdna4.VReg(vT2), sTmp0, rdna4.VReg(vT1))
	a.SMovB32Lit(sTmp0, math.Float32bits(float32(-0.033203125)))
	a.VFmaF32(vT1, rdna4.VReg(vT2), sTmp0, rdna4.VReg(vT1))
	a.SMovB32Lit(sTmp0, math.Float32bits(float32(-(2.0*math.Pi - 6.25 - 0.033203125))))
	a.VFmaF32(vT1, rdna4.VReg(vT2), sTmp0, rdna4.VReg(vT1))
	a.VMulF32(vT1, sInv2Pi, vT1) // turns
	a.VCosF32(vCos, rdna4.VReg(vT1))
	a.VSinF32(vSin, rdna4.VReg(vT1))
	a.VMulF32(vCos, sMScale, vCos)
	a.VMulF32(vSin, sMScale, vSin)

	// Helper: zero-LDS forward SealKV RHT256 (FWHT256_strided(v) * (1/16) -> flip signs)
	emitRHTFwd := func() {
		// 1. Intra-lane stride 1
		for _, base := range []uint32{0, 2, 4, 6} {
			a.VDualAddSubF32(vWBase+base, rdna4.VReg(vVBase+base), vVBase+base+1, vWBase+base+1, rdna4.VReg(vVBase+base), vVBase+base+1)
		}
		// 2. Intra-lane stride 2 (from vW -> vV)
		for _, base := range []uint32{0, 4} {
			a.VDualAddF32(vVBase+base+0, rdna4.VReg(vWBase+base+0), vWBase+base+2, vVBase+base+1, rdna4.VReg(vWBase+base+1), vWBase+base+3)
			a.VDualSubF32(vVBase+base+2, rdna4.VReg(vWBase+base+0), vWBase+base+2, vVBase+base+3, rdna4.VReg(vWBase+base+1), vWBase+base+3)
		}
		// 3. Inter-lane butterflies (bits 0..4: XOR 1, 2, 4, 8, 16)
		for b := range uint32(5) {
			mask := uint32(1) << b
			a.VAndB32(vT0, rdna4.SImm(mask), vLane)
			a.VCmpNeU32(rdna4.SImm(0), vT0)
			a.SMovB32(sSaveExec2, rdna4.RegVccLo)
			for j := range uint32(8) {
				switch b {
				case 0:
					a.VMovB32DPP(vWBase+j, vVBase+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
				case 1:
					a.VMovB32DPP(vWBase+j, vVBase+j, rdna4.DPPQuadPerm(2, 3, 0, 1))
				case 2:
					a.VPermLane16B32(vWBase+j, vVBase+j, sPermX4Lo, sPermX4Hi)
				case 3:
					a.VPermLane16B32(vWBase+j, vVBase+j, sPermX8Lo, sPermX8Hi)
				case 4:
					a.VPermLaneX16B32(vWBase+j, vVBase+j, sPermX8Hi, sPermX8Lo)
				}
			}
			// 2-way batched VDualAddSubF32 using (vT0,vT1) & (vT2,vT3) to eliminate RAW stalls before cndmask!
			for j := uint32(0); j < 8; j += 2 {
				a.VDualAddSubF32(vT0, rdna4.VReg(vWBase+j), vVBase+j, vT1, rdna4.VReg(vWBase+j), vVBase+j)
				a.VDualAddSubF32(vT2, rdna4.VReg(vWBase+j+1), vVBase+j+1, vT3, rdna4.VReg(vWBase+j+1), vVBase+j+1)
				a.VCndMaskB32E64(vVBase+j, rdna4.VReg(vT0), rdna4.VReg(vT1), sSaveExec2)
				a.VCndMaskB32E64(vVBase+j+1, rdna4.VReg(vT2), rdna4.VReg(vT3), sSaveExec2)
			}
		}
		// 4. Intra-lane stride 4 + scale 1/16 + sign flip
		for j := uint32(0); j < 4; j += 2 {
			a.VDualAddF32(vWBase+j, rdna4.VReg(vVBase+j), vVBase+j+4, vWBase+j+1, rdna4.VReg(vVBase+j+1), vVBase+j+5)
			a.VDualSubF32(vWBase+j+4, rdna4.VReg(vVBase+j), vVBase+j+4, vWBase+j+5, rdna4.VReg(vVBase+j+1), vVBase+j+5)
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualMulF32(vVBase+j, sFInv16, vWBase+j, vVBase+j+1, sFInv16, vWBase+j+1)
		}
		for j := range uint32(8) {
			a.SMovB32Lit(sTmp0, sealSignMask[j])
			a.VMovB32(vT0, sTmp0)
			a.VLshrrevB32(vT0, rdna4.VReg(vLane), vT0)
			a.VAndB32(vT0, rdna4.SImm(1), vT0)
			a.VLshlrevB32(vT0, rdna4.SImm(31), vT0)
			a.VXorB32(vVBase+j, rdna4.VReg(vT0), vVBase+j)
		}
	}

	// Helper: RMSNorm + RoPE on vVBase[0..7] using normWBasePair
	emitNormRoPE := func(sNormPair uint32) {
		// Pipelined sq accumulation across all 8 elements
		a.VDualMulF32(vT0, rdna4.VReg(vVBase+0), vVBase+0, vT1, rdna4.VReg(vVBase+1), vVBase+1)
		a.VDualMulF32(vT2, rdna4.VReg(vVBase+2), vVBase+2, vT3, rdna4.VReg(vVBase+3), vVBase+3)
		a.VDualFmacF32(vT0, rdna4.VReg(vVBase+4), vVBase+4, vT1, rdna4.VReg(vVBase+5), vVBase+5)
		a.VDualFmacF32(vT2, rdna4.VReg(vVBase+6), vVBase+6, vT3, rdna4.VReg(vVBase+7), vVBase+7)
		a.VDualAddF32(vT0, rdna4.VReg(vT0), vT1, vT1, rdna4.VReg(vT2), vT3)
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		rdna4.EmitWave32ReduceSumF32(a, vT0, vT1)
		a.VFmaF32(vT0, rdna4.VReg(vT0), sInv256, sEps)
		a.VSqrtF32(vT0, rdna4.VReg(vT0))
		emitExactFDiv32(a, vInvRMS, sF1, vT0, vT1, vT2, vT3)

		// Apply normW * invRMS (normW already loaded into vWBase[0..7]!)
		for j := uint32(0); j < 8; j += 2 {
			a.VDualMulF32(vVBase+j, rdna4.VReg(vVBase+j), vWBase+j, vVBase+j+1, rdna4.VReg(vVBase+j+1), vWBase+j+1)
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualMulF32(vVBase+j, rdna4.VReg(vVBase+j), vInvRMS, vVBase+j+1, rdna4.VReg(vVBase+j+1), vInvRMS)
		}
		// Partial NeoX RoPE(64) on (v[0], v[1])
		a.VDualMulF32(vT0, rdna4.VReg(vVBase+0), vCos, vT1, rdna4.VReg(vVBase+1), vSin)
		a.VDualMulF32(vT2, rdna4.VReg(vVBase+0), vSin, vT3, rdna4.VReg(vVBase+1), vCos)
		a.VOPD(rdna4.VOPDOp{Op: rdna4.VOPDOpSubF32, Dst: vVBase + 0, Src0: rdna4.VReg(vT0), VSrc1: vT1}, rdna4.VOPDOp{Op: rdna4.VOPDOpAddF32, Dst: vVBase + 1, Src0: rdna4.VReg(vT2), VSrc1: vT3})
		_ = sNormPair
	}

	// Branch: Q (h < 24) vs K/V (h == 24 or 25)
	a.SCmpLtU32Lit(sH, 24)
	a.SCBranchSCC0("prep_kv")

	// ==================== Q Path (h < 24) ====================
	// qByteOff = uint64(tok)*49152 + uint64(h)*2048
	a.SMovB32Lit(sTmp2, 24*512*4)
	a.SMulI32(sTmp0, sTok, sTmp2)
	a.SMulHiU32(sTmp1, sTok, sTmp2)
	a.SLshlB32(sTmp2, sH, rdna4.SImm(11))
	a.SAddCoU32(sTmp0, sTmp0, sTmp2)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sRowLo, sQFullLo, sTmp0)
	a.SAddCoCiU32(sRowHi, sQFullHi, sTmp1)

	a.SClause(15)
	for j := range uint32(8) {
		a.GlobalLoadB32(vVBase+j, vLane4, sRowLo, int32(j*128))
	}
	for j := range uint32(8) {
		a.GlobalLoadB32(vWBase+j, vLane4, sQNormLo, int32(j*128))
	}
	a.SWaitLoadCnt(0)

	emitNormRoPE(sQNormLo)

	a.SCmpEqU32(sRotQ, rdna4.SImm(0))
	a.SCBranchSCC1("prep_q_store")
	emitRHTFwd()
	a.Label("prep_q_store")
	a.SClause(7)
	for j := range uint32(8) {
		a.GlobalStoreB32(vLane4, vVBase+j, sRowLo, int32(j*128))
	}
	a.SBranch("prep_done")

	// ==================== K/V Path (h = 24 or 25) ====================
	a.Label("prep_kv")
	a.SSubCoU32(sKvh, sH, rdna4.SImm(24))

	// Precompute Sink/Win/Stage flags & uniform slot flags
	a.SCmpLtU32Lit(sPos, 128)
	a.SCSelectB32(sIsSink, rdna4.SImm(1), rdna4.SImm(0))
	a.SAddCoU32Lit(sTmp0, sTok, 512)
	a.SCmpGeU32(sTmp0, sT)
	a.SCSelectB32(sWriteWin, rdna4.SImm(1), rdna4.SImm(0))
	a.SAndB32Lit(sWinSlot, sPos, 511)

	// Helper: pack vVBase[0..7] -> FP16x2 in vWBase[0..7] and store to Sink / Win / Stage
	storeSide := func(side uint32) {
		for j := range uint32(8) {
			a.VMovB32DPP(vWBase+j, vVBase+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
		}
		for j := range uint32(8) {
			a.VCvtF16F32E64(vT0, rdna4.VReg(vVBase+j))
			a.VCvtF16F32E64(vT1, rdna4.VReg(vWBase+j))
			a.VPackB32F16(vWBase+j, rdna4.VReg(vT0), rdna4.VReg(vT1))
		}
		// Only even lanes store packed FP16x2 words
		a.VAndB32(vT0, rdna4.SImm(1), vLane)
		a.VCmpEqU32(rdna4.SImm(0), vT0)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)

		// SinkKV (pos < 128)
		lblNoSink := fmt.Sprintf("prep_nosink_%d", side)
		a.SCmpEqU32(sIsSink, rdna4.SImm(0))
		a.SCBranchSCC1(lblNoSink)
		a.SLshlB32(sTmp0, sPos, rdna4.SImm(1))
		a.SOrB32(sTmp0, sTmp0, sKvh)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
		if side != 0 {
			a.SOrB32(sTmp0, sTmp0, rdna4.SImm(1))
		}
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(9)) // * 512 B (128 u32)
		a.SAddCoU32(sDstLo, sSinkLo, sTmp0)
		a.SAddCoCiU32(sDstHi, sSinkHi, rdna4.SImm(0))
		for j := range uint32(8) {
			a.GlobalStoreB32(vHalfLane4, vWBase+j, sDstLo, int32(j*64))
		}
		a.Label(lblNoSink)

		// WinKV (tok + 512 >= T)
		lblNoWin := fmt.Sprintf("prep_nowin_%d", side)
		a.SCmpEqU32(sWriteWin, rdna4.SImm(0))
		a.SCBranchSCC1(lblNoWin)
		a.SLshlB32(sTmp0, sWinSlot, rdna4.SImm(1))
		a.SOrB32(sTmp0, sTmp0, sKvh)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
		if side != 0 {
			a.SOrB32(sTmp0, sTmp0, rdna4.SImm(1))
		}
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(9))
		a.SAddCoU32(sDstLo, sWinLo, sTmp0)
		a.SAddCoCiU32(sDstHi, sWinHi, rdna4.SImm(0))
		for j := range uint32(8) {
			a.GlobalStoreB32(vHalfLane4, vWBase+j, sDstLo, int32(j*64))
		}
		a.Label(lblNoWin)

		// StageKV (stageAddr != 0)
		lblNoStg := fmt.Sprintf("prep_nostg_%d", side)
		a.SCmpEqU32(sHasStage, rdna4.SImm(0))
		a.SCBranchSCC1(lblNoStg)
		a.SLshlB32(sTmp0, sTok, rdna4.SImm(1))
		a.SOrB32(sTmp0, sTmp0, sKvh)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
		if side != 0 {
			a.SOrB32(sTmp0, sTmp0, rdna4.SImm(1))
		}
		a.SLshrB32(sTmp1, sTmp0, rdna4.SImm(23))
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(9))
		a.SAddCoU32(sDstLo, sStageLo, sTmp0)
		a.SAddCoCiU32(sDstHi, sStageHi, sTmp1)
		for j := range uint32(8) {
			a.GlobalStoreB32(vHalfLane4, vWBase+j, sDstLo, int32(j*64))
		}
		a.Label(lblNoStg)

		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// kvByteOff = uint64(tok)*2048 + uint64(kvh)*1024
	a.SLshlB32(sTmp0, sTok, rdna4.SImm(11))
	a.SLshrB32(sTmp1, sTok, rdna4.SImm(21))
	a.SLshlB32(sTmp2, sKvh, rdna4.SImm(10))
	a.SAddCoU32(sTmp0, sTmp0, sTmp2)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))

	// --- K: load KIn + KNorm -> RMSNorm + RoPE + RHT256 -> storeSide(0) ---
	a.SAddCoU32(sPtrLo, sKInLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sKInHi, sTmp1)
	a.SClause(15)
	for j := range uint32(8) {
		a.GlobalLoadB32(vVBase+j, vLane4, sPtrLo, int32(j*128))
	}
	for j := range uint32(8) {
		a.GlobalLoadB32(vWBase+j, vLane4, sKNormLo, int32(j*128))
	}
	a.SWaitLoadCnt(0)
	emitNormRoPE(sKNormLo)
	emitRHTFwd()
	storeSide(0)

	// --- V: recompute kvByteOff (storeSide clobbered sTmp0/sTmp1!) -> load VIn -> RHT256 -> storeSide(1) ---
	a.SLshlB32(sTmp0, sTok, rdna4.SImm(11))
	a.SLshrB32(sTmp1, sTok, rdna4.SImm(21))
	a.SLshlB32(sTmp2, sKvh, rdna4.SImm(10))
	a.SAddCoU32(sTmp0, sTmp0, sTmp2)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.SAddCoU32(sPtrLo, sVInLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sVInHi, sTmp1)
	a.SClause(7)
	for j := range uint32(8) {
		a.GlobalLoadB32(vVBase+j, vLane4, sPtrLo, int32(j*128))
	}
	a.SWaitLoadCnt(0)
	emitRHTFwd()
	storeSide(1)

	a.Label("prep_done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildQSANormRoPEKVSealPrepRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "qsa_norm_rope_kv_seal_prep",
		Code:        code,
		VGPRCount:   32,
		SGPRCount:   64,
		LDSBytes:    0,
		MaxWGSize:   256,
		KernargSize: 104,
		EnableWGIdY: true,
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
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
			{Offset: 0x58, Size: 4, Kind: 3},
			{Offset: 0x5C, Size: 4, Kind: 2},
			{Offset: 0x60, Size: 8, Kind: 1},
		},
	}
	_ = sTmp3
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(qsa_norm_rope_kv_seal_prep): %v", err))
	}
	return spec
}
