package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildGDNChunkPrepF16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Stage 1 of Chunkwise Parallel WY GDN (C=64, FP16 QKV).
// Grid = (48, NChunks, 1), localX = 256 (8 Wave32s). Uses GDNChunkPushConst (104 B).
//
// Key optimizations vs IR (258.4 ms, 47.2 KB code):
//   - Eliminates ALL 270+ serialized DSLoadU16+SWaitDSCnt(0) stalls per WG in Steps 5a/5b/6/7
//     via 4x DSLoadB32 + 2x2 FP16 DPPQuadPerm + VPermB32 transpose with ping-ponging.
//   - 100% 16-B-aligned LDS (31,232 B <= 32,768 B): DSStoreB128/DSLoadB128 for K, V, scale-K, T.
//   - Shrinks code ~5x (~9 KB vs 47.2 KB) and keeps VGPRs at 88 (16 waves/SIMD MAX OCCUPANCY!).
func BuildGDNChunkPrepF16RawSpec() rdna4.KernelSpec {
	const (
		localX    uint32 = 256
		strideKV  uint16 = 272 // 68 u32 = 136 FP16, 16-B aligned (64 * 272 = 17,408 B)
		strideT   uint16 = 144 // 36 u32 =  72 FP16, 16-B aligned (64 * 144 =  9,216 B)
		ldsKV     uint16 = 0
		ldsT      uint16 = 64 * strideKV       // 17,408
		ldsC      uint16 = ldsT + 64*strideT   // 26,624 (4 * 256 * 4 = 4,096 B)
		ldsG      uint16 = ldsC + 4096         // 30,720 (64 * 4 = 256 B)
		ldsBet    uint16 = ldsG + 256          // 30,976 (64 * 4 = 256 B)
		ldsBytes  uint32 = uint32(ldsBet) + 256 // 31,232 B <= 32,768 B
	)

	// SGPR layout (SLoadB128 4-SGPR aligned)
	const (
		sH                 = 2
		sChunkC            = 3
		sQKVLo, sQKVHi     = 4, 5   // 0x00
		sAlphaLo, sAlphaHi = 6, 7   // 0x08
		sBetaLo, sBetaHi   = 8, 9   // 0x10
		sDtLo, sDtHi       = 10, 11 // 0x18
		sSsmLo, sSsmHi     = 12, 13 // 0x20
		sWLo, sWHi         = 14, 15 // 0x28
		sULo, sUHi         = 16, 17 // 0x30
		sT                 = 18     // 0x58
		sSubID             = 19     // 0..7
		sWaveR             = 20     // 0..3
		sWaveC             = 21     // 0..1
		sT0                = 22     // c * 64
		sGIdx              = 23     // h & 15
		sDtBias            = 24
		sSsmA              = 25
		sQKVHeadLo, sQKVHeadHi = 26, 27
		sDstLo, sDstHi     = 28, 29 // W or U chunk base!
		sChunkOffLo, sChunkOffHi = 30, 31
		sTmp0              = 32
		sTmp1              = 33
		sSaveExec          = 34
		sSaveExec2         = 35
		sLoopBc            = 36
		sLoopCi            = 37
		sLoopM             = 38
		sSubCBaseB         = 39 // (subID & 3) * 1024
		sFLog2E            = 40
		sFNegLog2E         = 41
		sFLn2              = 42
		sF20               = 43
		sFNeg1000          = 44
		sFPosMaxF16        = 45
		sFNegMaxF16        = 46
		sEvenMask          = 47 // 0x55555555
		sOddMask           = 48 // 0xAAAAAAAA
		sSignBit           = 49 // 0x80000000
	)

	// VGPR layout (88 VGPRs -> 16 waves/SIMD MAX OCCUPANCY!):
	//   v[0:15]   : vMA[0..3] (4 x 4 VGPRs for mA[0..3] in Step 6/7; reused as vAcc=0..7, vAcc1=8..15 elsewhere!)
	//   v[16:31]  : vAcc (16..23), vB0 (24..27), vB1 (28..31)
	//   v[32:47]  : vPref[0..3] (16 VGPRs for 4x GlobalLoadB128 K/V!)
	//   v[48:71]  : invariants (24 VGPRs)
	//   v[72:87]  : scratch vT0..vT15 (16 VGPRs)
	const (
		vMA         = 0  // 0..15 (vA0=0..3, vA1=4..7, vA2=8..11, vA3=12..15)
		vAcc        = 16 // 16..23 (8 F32 WMMA accum)
		vB0         = 24 // 24..27
		vB1         = 28 // 28..31
		vPref       = 32 // 32..47 (4 x 4 VGPRs)
		vLid        = 48
		vLane       = 49
		vRnLane     = 50
		vRmBase     = 51
		vPermMask   = 52
		vSmWrKV     = 53 // row16*272 + colV8*16
		vSmRdKV_A   = 54 // (waveR*16 + rn)*272 + halfK*16
		vSmRdKV_B   = 55 // rn*272 + halfK*16 (+ bc*16*272)
		vSmRdT_W    = 56 // (waveR*16 + rn)*144 + halfK*16
		vSmRdT_Base = 57 // rn*144 + halfK*16
		vSmTransT   = 58 // (halfK*8 + (rn&1))*144 + (rn&14)*2
		vSmTransKV  = 59 // (halfK*8 + (rn&1))*272 + (rn&14)*2 + waveC*128
		vRow16      = 60 // lid >> 4 (0..15)
		vColB16     = 61 // (lid & 15) * 16 (0..240)
		vRiBase     = 62 // waveR*16 + rmBase
		vDstOff0    = 63 // vRiBase*256 + (waveC*64 + rn)*2 (for W/U stores!)
		vTWrBase    = 64 // vRiBase*144 + (rn>>1)*4
		vT0         = 72 // 72..87 (16 scratch VGPRs)
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sH, rdna4.RegTTmp9)
	a.SMovB32(sChunkC, rdna4.RegTTmp7)

	// Load needed kernargs
	a.SLoadB128(sQKVLo, 0, 0x00)   // QKV, Alpha
	a.SLoadB128(sBetaLo, 0, 0x10)  // Beta, DtBias
	a.SLoadB128(sSsmLo, 0, 0x20)   // SSMA, W
	a.SLoadB64(sULo, 0, 0x30)      // U
	a.SLoadB32(sT, 0, 0x58)        // T
	a.SWaitKMCnt(0)

	// Load scalar dtBias[h] and ssmA[h] via SLoadB32!
	a.SLshlB32(sTmp0, sH, rdna4.SImm(2))
	a.SAddCoU32(sDstLo, sDtLo, sTmp0)
	a.SAddCoCiU32(sDstHi, sDtHi, rdna4.SImm(0))
	a.SLoadB32(sDtBias, sDstLo, 0)
	a.SAddCoU32(sDstLo, sSsmLo, sTmp0)
	a.SAddCoCiU32(sDstHi, sSsmHi, rdna4.SImm(0))
	a.SLoadB32(sSsmA, sDstLo, 0)

	// Uniform wave IDs & constants
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.SLshrB32(sWaveR, sSubID, rdna4.SImm(1))
	a.SAndB32(sWaveC, sSubID, rdna4.SImm(1))
	a.SLshlB32(sT0, sChunkC, rdna4.SImm(6))
	a.SAndB32(sGIdx, sH, rdna4.SImm(15))
	a.SAndB32(sTmp0, sSubID, rdna4.SImm(3))
	a.SLshlB32(sSubCBaseB, sTmp0, rdna4.SImm(10)) // (subID & 3) * 1024 B

	a.SMovB32Lit(sFLog2E, math.Float32bits(float32(math.Log2E)))
	a.SMovB32Lit(sFNegLog2E, math.Float32bits(float32(-math.Log2E)))
	a.SMovB32Lit(sFLn2, math.Float32bits(float32(math.Ln2)))
	a.SMovB32Lit(sF20, math.Float32bits(float32(20.0)))
	a.SMovB32Lit(sFNeg1000, math.Float32bits(float32(-1000.0)))
	a.SMovB32Lit(sFPosMaxF16, math.Float32bits(float32(65504.0)))
	a.SMovB32Lit(sFNegMaxF16, math.Float32bits(float32(-65504.0)))
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sOddMask, 0xAAAAAAAA)
	a.SMovB32Lit(sSignBit, 0x80000000)

	// Chunk byte offset for W/U: ((c*48 + h) << 14) (64-bit)
	a.SMulI32Lit(sTmp0, sChunkC, 48)
	a.SAddCoU32(sTmp0, sTmp0, sH)
	a.SLshlB32(sChunkOffLo, sTmp0, rdna4.SImm(14))
	a.SLshrB32(sChunkOffHi, sTmp0, rdna4.SImm(18))

	// Lane coordinates & invariants
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VAndB32(vRnLane, rdna4.SImm(15), vLane)
	a.VLshrrevB32(vT0+0, rdna4.SImm(4), vLane) // halfK (0 or 1)
	a.VLshlrevB32(vRmBase, rdna4.SImm(3), vT0+0)
	a.VLshlrevB32(vT0+1, rdna4.SImm(4), vT0+0) // halfK * 16

	a.VMovB32Lit(vT0+2, 0x05040100)
	a.VMovB32Lit(vT0+3, 0x03020706)
	a.VCndMaskB32E64(vPermMask, rdna4.VReg(vT0+2), rdna4.VReg(vT0+3), sOddMask)

	a.VLshrrevB32(vRow16, rdna4.SImm(4), vLid)
	a.VAndB32(vColB16, rdna4.SImm(15), vLid)
	a.VLshlrevB32(vColB16, rdna4.SImm(4), vColB16)
	a.VMadU32U24Lit(vSmWrKV, rdna4.VReg(vRow16), uint32(strideKV), rdna4.VReg(vColB16))

	a.SLshlB32(sTmp0, sWaveR, rdna4.SImm(4)) // waveR * 16
	a.VAddNcU32(vRiBase, sTmp0, vRmBase)
	a.VAddNcU32(vT0+2, sTmp0, vRnLane) // waveR*16 + rn
	a.VMadU32U24Lit(vSmRdKV_A, rdna4.VReg(vT0+2), uint32(strideKV), rdna4.VReg(vT0+1))
	a.VMadU32U24Lit(vSmRdKV_B, rdna4.VReg(vRnLane), uint32(strideKV), rdna4.VReg(vT0+1))
	a.VMadU32U24Lit(vSmRdT_W, rdna4.VReg(vT0+2), uint32(strideT), rdna4.VReg(vT0+1))
	a.VMadU32U24Lit(vSmRdT_Base, rdna4.VReg(vRnLane), uint32(strideT), rdna4.VReg(vT0+1))

	// Transposed loaders for strideT (144) and strideKV (272 + waveC*128)
	a.VAndB32(vT0+2, rdna4.SImm(1), vRnLane)
	a.VAddNcU32(vT0+2, rdna4.VReg(vRmBase), vT0+2) // halfK*8 + (rn&1)
	a.VAndB32(vT0+3, rdna4.SImm(14), vRnLane)
	a.VLshlrevB32(vT0+3, rdna4.SImm(1), vT0+3) // (rn&14)*2
	a.VMadU32U24Lit(vSmTransT, rdna4.VReg(vT0+2), uint32(strideT), rdna4.VReg(vT0+3))
	a.VMadU32U24Lit(vSmTransKV, rdna4.VReg(vT0+2), uint32(strideKV), rdna4.VReg(vT0+3))
	a.SLshlB32(sTmp0, sWaveC, rdna4.SImm(7)) // waveC * 128 B (4 * 16 FP16)
	a.VAddNcU32(vSmTransKV, sTmp0, vSmTransKV)

	// vTWrBase = vRiBase*144 + (rn>>1)*4
	a.VLshrrevB32(vT0+2, rdna4.SImm(1), vRnLane)
	a.VLshlrevB32(vT0+2, rdna4.SImm(2), vT0+2)
	a.VMadU32U24Lit(vTWrBase, rdna4.VReg(vRiBase), uint32(strideT), rdna4.VReg(vT0+2))

	// vDstOff0 = vRiBase*256 + (waveC*64 + (rn&14))*2 (even lane 4-B aligned!)
	a.SLshlB32(sTmp0, sWaveC, rdna4.SImm(6)) // waveC * 64
	a.VAddNcU32(vT0+2, sTmp0, vRnLane)
	a.VLshlrevB32(vT0+2, rdna4.SImm(1), vT0+2)
	a.VLshlAddU32(vDstOff0, rdna4.VReg(vRiBase), rdna4.SImm(8), rdna4.VReg(vT0+2))

	// =========================================================================
	// 1 & 2. Overlapped Load of K [64, 128] FP16 + Compute g[0..63], beta[0..63], G[0..63]
	// =========================================================================
	// Issue 4x GlobalLoadB128 for K first so GDDR6 latency hides behind G/beta scan!
	a.SLshlB32(sTmp0, sGIdx, rdna4.SImm(8))
	a.SAddCoU32Lit(sTmp0, sTmp0, 4096)
	a.SAddCoU32(sQKVHeadLo, sQKVLo, sTmp0)
	a.SAddCoCiU32(sQKVHeadHi, sQKVHi, rdna4.SImm(0))

	// Precompute 4 token offsets & masks for rStep = 0, 16, 32, 48 in vT0+4..vT0+11
	for rs := uint32(0); rs < 4; rs++ {
		a.VAddNcU32(vT0+0, rdna4.SImm(rs*16), vRow16)
		a.VAddNcU32(vT0+0, sT0, vT0+0)
		a.VCmpGtU32(sT, vT0+0)
		a.VCndMaskB32E64(vT0+8+rs, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo) // okMask[rs]
		a.VAndB32(vT0+0, rdna4.VReg(vT0+8+rs), vT0+0)
		a.VMulLoU32Lit(vT0+0, rdna4.VReg(vT0+0), 20480)
		a.VAddNcU32(vT0+4+rs, rdna4.VReg(vT0+0), vColB16)
	}
	a.SClause(3)
	for rs := uint32(0); rs < 4; rs++ {
		a.GlobalLoadB128(vPref+rs*4, vT0+4+rs, sQKVHeadLo, 0)
	}

	a.SWaitKMCnt(0) // dtBias & ssmA ready!

	// Waves 0..1 compute g & beta + inclusive prefix sum G[0..63]
	a.SCmpLtU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_gb1")
	a.VAddNcU32(vT0+0, sT0, vLid) // ti
	a.VCmpGtU32(sT, vT0+0)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo) // ok mask
	a.VCndMaskB32E64(vT0+1, rdna4.SImm(0), rdna4.VReg(vT0+0), sSaveExec2)
	a.VMadU32U24Lit(vT0+1, rdna4.VReg(vT0+1), 48, sH)
	a.VLshlrevB32(vT0+1, rdna4.SImm(2), vT0+1)
	a.SClause(1)
	a.GlobalLoadB32(vT0+2, vT0+1, sAlphaLo, 0)
	a.GlobalLoadB32(vT0+3, vT0+1, sBetaLo, 0)
	a.SWaitLoadCnt(0)

	// Softplus(alpha + dtBias) * ssmA
	a.VAddF32(vT0+2, sDtBias, vT0+2) // aRaw
	a.VMulF32(vT0+12, sFLog2E, vT0+2)
	a.VExpF32(vT0+12, rdna4.VReg(vT0+12))
	a.VAddF32(vT0+12, rdna4.SFltPos1, vT0+12)
	a.VLogF32(vT0+12, rdna4.VReg(vT0+12))
	a.VMulF32(vT0+12, sFLn2, vT0+12) // log(1 + exp(aRaw))
	a.VCmpLtF32(sF20, vT0+2)         // 20.0 < aRaw
	a.VCndMaskB32E64(vT0+12, rdna4.VReg(vT0+12), rdna4.VReg(vT0+2), rdna4.RegVccLo)
	a.VMulF32(vT0+12, sSsmA, vT0+12)
	a.VCndMaskB32E64(vT0+12, rdna4.SImm(0), rdna4.VReg(vT0+12), sSaveExec2) // gv

	// Sigmoid(beta) = rcp(1 + exp(-beta))
	a.VMulF32(vT0+3, sFNegLog2E, vT0+3)
	a.VExpF32(vT0+3, rdna4.VReg(vT0+3))
	a.VAddF32(vT0+3, rdna4.SFltPos1, vT0+3)
	a.VRcpF32(vT0+3, rdna4.VReg(vT0+3))
	a.VCndMaskB32E64(vT0+3, rdna4.SImm(0), rdna4.VReg(vT0+3), sSaveExec2) // bv

	a.VLshlrevB32(vT0+13, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT0+13, vT0+3, ldsBet)

	// Wave32 inclusive scan on vT0+12 via DSBpermuteB32 (5 steps: 1,2,4,8,16)
	for _, step := range []uint32{1, 2, 4, 8, 16} {
		a.VSubRevNcU32(vT0+14, rdna4.SImm(step), vLane)
		a.VCmpLeU32(rdna4.SImm(step), vLane) // lane >= step
		a.SMovB32(sSaveExec, rdna4.RegVccLo)
		a.VCndMaskB32E64(vT0+14, rdna4.SImm(0), rdna4.VReg(vT0+14), sSaveExec)
		a.VLshlrevB32(vT0+14, rdna4.SImm(2), vT0+14)
		a.DSBpermuteB32(vT0+15, vT0+14, vT0+12)
		a.SWaitDSCnt(0)
		a.VAddF32(vT0+15, rdna4.VReg(vT0+12), vT0+15)
		a.VCndMaskB32E64(vT0+12, rdna4.VReg(vT0+12), rdna4.VReg(vT0+15), sSaveExec)
	}
	a.DSStoreB32(vT0+13, vT0+12, ldsG)
	a.Label("skip_gb1")

	// Commit K -> ldsKV (4x DSStoreB128!)
	a.SWaitLoadCnt(0)
	for rs := uint32(0); rs < 4; rs++ {
		for wi := uint32(0); wi < 4; wi++ {
			a.VAndB32(vPref+rs*4+wi, rdna4.VReg(vT0+8+rs), vPref+rs*4+wi)
		}
	}
	a.SClause(3)
	for rs := uint32(0); rs < 4; rs++ {
		a.DSStoreB128(vSmWrKV, vPref+rs*4, ldsKV+uint16(rs*16)*strideKV)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Finish G[32..63] += G[31] & write G[0..63] back to alphaAddr (waves 0..1)
	a.SCmpLtU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_gb2")
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vLid)
	a.VMovB32(vT0+1, rdna4.SImm(0))
	a.SClause(1)
	a.DSLoadB32(vT0+2, vT0+0, ldsG)
	a.DSLoadB32(vT0+3, vT0+1, ldsG+31*4)
	a.SWaitDSCnt(0)
	a.SCmpEqU32(sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_add_w0")
	a.VAddF32(vT0+2, rdna4.VReg(vT0+2), vT0+3)
	a.DSStoreB32(vT0+0, vT0+2, ldsG)
	a.Label("skip_add_w0")
	a.VAddNcU32(vT0+4, sT0, vLid)
	a.VCmpGtU32(sT, vT0+4)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_st_gout")
	a.VMadU32U24Lit(vT0+5, rdna4.VReg(vT0+4), 48, sH)
	a.VLshlrevB32(vT0+5, rdna4.SImm(2), vT0+5)
	a.GlobalStoreB32(vT0+5, vT0+2, sAlphaLo, 0)
	a.Label("skip_st_gout")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.Label("skip_gb2")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Helper: store WMMA mat (vAcc) into ldsT block (dstR, dstC) with optional negate
	emitStoreAccToT := func(dstR, dstC uint16, neg bool) {
		a.VMadU32U24Lit(vT0+0, rdna4.VReg(vRmBase), uint32(strideT), rdna4.SImm(0))
		a.VLshrrevB32(vT0+1, rdna4.SImm(1), vRnLane)
		a.VLshlrevB32(vT0+1, rdna4.SImm(2), vT0+1)
		a.VAddNcU32(vT0+0, rdna4.VReg(vT0+0), vT0+1)
		baseOff := ldsT + dstR*16*strideT + dstC*32
		for e := uint32(0); e < 8; e++ {
			a.VMovB32(vT0+2, rdna4.VReg(vAcc+e))
			if neg {
				a.VXorB32(vT0+2, sSignBit, vT0+2)
			}
			gdnEmitClampF16(a, vT0+2, sFNegMaxF16, sFPosMaxF16)
			a.VMovB32DPP(vT0+3, vT0+2, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vT0+4, rdna4.VReg(vT0+2))
			a.VCvtF16F32E64(vT0+5, rdna4.VReg(vT0+3))
			a.VPackB32F16(vT0+4, rdna4.VReg(vT0+4), rdna4.VReg(vT0+5))
			a.SAndSaveExecB32(sSaveExec, sEvenMask)
			a.DSStoreB32(vT0+0, vT0+4, baseOff+uint16(e)*strideT)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
	}

	// =========================================================================
	// 3. Lower-triangular A = tril(K@K^T) * beta * exp(G_i - G_j) -> ldsT
	// =========================================================================
	// Preload G[i] & beta[i] for e=0..7 into vPref[0..7], vPref[8..15] (dead now!)
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vRiBase)
	a.SClause(15)
	for e := uint32(0); e < 8; e++ {
		a.DSLoadB32(vPref+e, vT0+0, ldsG+uint16(e*4))
		a.DSLoadB32(vPref+8+e, vT0+0, ldsBet+uint16(e*4))
	}
	a.SWaitDSCnt(0)

	a.SMovB32(sLoopBc, sWaveC)
	a.SCmpLeU32(sLoopBc, sWaveR)
	a.SCBranchSCC0("done_tril")
	a.Label("tril_loop")

	for e := uint32(0); e < 8; e++ {
		a.VMovB32(vAcc+e, rdna4.SImm(0))
	}
	// vT0+0 = vSmRdKV_B + sLoopBc * 16 * 272
	a.SMulI32Lit(sTmp0, sLoopBc, 16*uint32(strideKV))
	a.VAddNcU32(vT0+0, sTmp0, vSmRdKV_B)

	// 8 K-steps, ping-ponging (vMA+0, vB0) <-> (vMA+4, vB1)!
	a.SClause(1)
	a.DSLoadB128(vMA+0, vSmRdKV_A, ldsKV)
	a.DSLoadB128(vB0, vT0+0, ldsKV)
	a.SWaitDSCnt(0)
	for ks := uint32(0); ks < 8; ks++ {
		curA, curB := uint32(vMA+0), uint32(vB0)
		nxtA, nxtB := uint32(vMA+4), uint32(vB1)
		if ks&1 == 1 {
			curA, curB, nxtA, nxtB = vMA+4, vB1, vMA+0, vB0
		}
		if ks < 7 {
			off := ldsKV + uint16((ks+1)*32)
			a.SClause(1)
			a.DSLoadB128(nxtA, vSmRdKV_A, off)
			a.DSLoadB128(nxtB, vT0+0, off)
		}
		a.VWmmaF16F32(vAcc, curA, curB, vAcc)
		if ks < 7 {
			a.SWaitDSCnt(0)
		}
	}

	// Mask i > j, scale by beta[i]*exp(G[i]-G[j]), pack FP16 -> ldsT
	a.SLshlB32(sTmp0, sLoopBc, rdna4.SImm(4)) // bc * 16
	a.VAddNcU32(vT0+1, sTmp0, vRnLane)        // j
	a.VLshlrevB32(vT0+2, rdna4.SImm(2), vT0+1)
	a.DSLoadB32(vT0+3, vT0+2, ldsG) // G[j]
	a.SLshlB32(sTmp1, sLoopBc, rdna4.SImm(5)) // bc * 32 B col offset in ldsT
	a.VAddNcU32(vT0+4, sTmp1, vTWrBase)
	a.SWaitDSCnt(0)

	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT0+5, rdna4.SImm(e), vRiBase) // i
		a.VCmpLtU32(rdna4.VReg(vT0+1), vT0+5)      // j < i (keep = i > j)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo)
		a.VSubF32(vT0+6, rdna4.VReg(vPref+e), vT0+3)
		a.VCndMaskB32E64(vT0+6, sFNeg1000, rdna4.VReg(vT0+6), sSaveExec2)
		a.VMulF32(vT0+6, sFLog2E, vT0+6)
		a.VExpF32(vT0+6, rdna4.VReg(vT0+6))
		a.VMulF32(vT0+6, rdna4.VReg(vPref+8+e), vT0+6)
		a.VMulF32(vT0+6, rdna4.VReg(vT0+6), vAcc+e)
		gdnEmitClampF16(a, vT0+6, sFNegMaxF16, sFPosMaxF16)
		a.VCndMaskB32E64(vT0+6, rdna4.SImm(0), rdna4.VReg(vT0+6), sSaveExec2)
		a.VMovB32DPP(vT0+7, vT0+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VCvtF16F32E64(vT0+8, rdna4.VReg(vT0+6))
		a.VCvtF16F32E64(vT0+9, rdna4.VReg(vT0+7))
		a.VPackB32F16(vT0+8, rdna4.VReg(vT0+8), rdna4.VReg(vT0+9))
		a.SAndSaveExecB32(sSaveExec, sEvenMask)
		a.DSStoreB32(vT0+4, vT0+8, ldsT+uint16(e)*strideT)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	a.SAddCoU32(sLoopBc, sLoopBc, rdna4.SImm(2))
	a.SCmpLeU32(sLoopBc, sWaveR)
	a.SCBranchSCC1("tril_loop")
	a.Label("done_tril")

	// Zero upper-triangle 16x16 blocks of ldsT (row8 = subID, colPair = lane 0..31)
	a.VLshrrevB32(vT0+0, rdna4.SImm(3), vLane) // colBlk = lane >> 3 (0..3)
	a.VLshlrevB32(vT0+1, rdna4.SImm(2), vLane) // lane * 4 B
	a.VMovB32(vT0+2, rdna4.SImm(0))
	for rs := uint32(0); rs < 64; rs += 8 {
		a.SAddCoU32(sTmp0, sSubID, rdna4.SImm(rs)) // ri (uniform across wave!)
		a.SLshrB32(sTmp1, sTmp0, rdna4.SImm(4))    // rowBlk = ri >> 4 (0..3)
		a.VCmpLtU32(sTmp1, vT0+0)                  // colBlk > rowBlk
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_zt_%d", rs))
		a.SMulI32Lit(sTmp0, sTmp0, uint32(strideT))
		a.VAddNcU32(vT0+3, sTmp0, vT0+1)
		a.DSStoreB32(vT0+3, vT0+2, ldsT)
		a.Label(fmt.Sprintf("skip_zt_%d", rs))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// =========================================================================
	// 4. Invert the 4 diagonal 16x16 blocks T_bb = (I + A_bb)^{-1} (waves 0..3)
	// =========================================================================
	a.SCmpLtU32(sSubID, rdna4.SImm(4))
	a.SCBranchSCC0("skip_diag_inv")

	// Initialize smemC[subCBaseB] = I_16
	a.VMovB32Lit(vT0+3, 0x3F800000) // 1.0
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32Lit(vT0+0, e*32, vLane) // flat (0..255)
		a.VLshrrevB32(vT0+1, rdna4.SImm(4), vT0+0)  // rr
		a.VAndB32(vT0+2, rdna4.SImm(15), vT0+0)     // cc
		a.VCmpEqU32(rdna4.VReg(vT0+1), vT0+2)
		a.VCndMaskB32E64(vT0+4, rdna4.SImm(0), rdna4.VReg(vT0+3), rdna4.RegVccLo)
		a.VLshlAddU32(vT0+5, rdna4.VReg(vT0+0), rdna4.SImm(2), sSubCBaseB)
		a.DSStoreB32(vT0+5, vT0+4, ldsC)
	}
	a.SWaitDSCnt(0)

	// Forward substitution on lanes 0..15 (j = lane)
	a.VCmpGtU32(rdna4.SImm(16), vLane)
	a.SAndSaveExecB32(sSaveExec2, rdna4.RegVccLo)
	a.SMovB32(sLoopCi, rdna4.SImm(1))
	a.Label("inv_ci_loop")
	a.VCmpGtU32(sLoopCi, vLane) // j < ci
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.VMovB32(vT0+0, rdna4.SImm(0)) // sum = 0

	// iGlob = subID*16 + ci; aRowOffB = iGlob * strideT + (subID*16)*2
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(4))
	a.SAddCoU32(sTmp1, sTmp0, sLoopCi) // iGlob
	a.SMulI32Lit(sTmp1, sTmp1, uint32(strideT))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1)) // bOff * 2 B
	a.SAddCoU32(sTmp1, sTmp1, sTmp0)        // aRowBase + bOff*2 B (uniform!)

	// Inner loop m = 0 .. ci-1 (only accumulate when m >= j, i.e., active lane j <= m!)
	// Actually simpler: keep loop m = 0 .. ci-1 (uniform!) and mask add by (m >= j)!
	// WAIT: m starts at j in IR, so iterating uniform m = 0..ci-1 with mask (j <= m) avoids any divergent loop!
	a.SMovB32(sLoopM, rdna4.SImm(0))
	a.Label("inv_m_loop")
	// Load A[iGlob, bOff+m] (uniform!) and T[m, j] (per-lane j)
	a.SLshrB32(sTmp0, sLoopM, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.SAddCoU32(sTmp0, sTmp1, sTmp0)
	a.VMovB32(vT0+1, sTmp0)
	// T[m, j] offset: subCBaseB + (m*16 + j)*4
	a.SLshlB32(sTmp0, sLoopM, rdna4.SImm(6)) // m * 64 B
	a.SAddCoU32(sTmp0, sSubCBaseB, sTmp0)
	a.VLshlAddU32(vT0+2, rdna4.VReg(vLane), rdna4.SImm(2), sTmp0)
	a.SClause(1)
	a.DSLoadB32(vT0+3, vT0+1, ldsT)
	a.DSLoadB32(vT0+4, vT0+2, ldsC)
	a.SWaitDSCnt(0)
	// Unpack low if m even, high if m odd (uniform branch on sLoopM & 1!)
	a.SAndB32(sTmp0, sLoopM, rdna4.SImm(1))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("inv_m_odd")
	a.VCvtF32F16E64(vT0+3, rdna4.VReg(vT0+3), false)
	a.SBranch("inv_m_unp")
	a.Label("inv_m_odd")
	a.VCvtF32F16E64(vT0+3, rdna4.VReg(vT0+3), true)
	a.Label("inv_m_unp")
	a.VFmaF32(vT0+5, rdna4.VReg(vT0+3), rdna4.VReg(vT0+4), rdna4.VReg(vT0+0))
	a.VCmpGeU32(sLoopM, vLane) // sLoopM >= j
	a.VCndMaskB32E64(vT0+0, rdna4.VReg(vT0+0), rdna4.VReg(vT0+5), rdna4.RegVccLo)

	a.SAddCoU32(sLoopM, sLoopM, rdna4.SImm(1))
	a.SCmpLtU32(sLoopM, sLoopCi)
	a.SCBranchSCC1("inv_m_loop")

	// smemC[subCBase + ci*16 + j] = -sum
	a.VXorB32(vT0+0, sSignBit, vT0+0)
	a.SLshlB32(sTmp0, sLoopCi, rdna4.SImm(6))
	a.SAddCoU32(sTmp0, sSubCBaseB, sTmp0)
	a.VLshlAddU32(vT0+2, rdna4.VReg(vLane), rdna4.SImm(2), sTmp0)
	a.DSStoreB32(vT0+2, vT0+0, ldsC)
	a.SWaitDSCnt(0)

	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SAddCoU32(sLoopCi, sLoopCi, rdna4.SImm(1))
	a.SCmpLtU32(sLoopCi, rdna4.SImm(16))
	a.SCBranchSCC1("inv_ci_loop")
	a.SMovB32(rdna4.RegExecLo, sSaveExec2)

	// Pack smemC[subCBase] -> ldsT diagonal block (subID, subID) via DSLoadB64!
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(4)) // bOff
	a.SMulI32Lit(sTmp1, sTmp0, uint32(strideT))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
	a.SAddCoU32(sTmp1, sTmp1, sTmp0) // base byte offset in ldsT!
	for e := uint32(0); e < 4; e++ {
		a.VAddNcU32Lit(vT0+0, e*32, vLane) // flatPair (0..127)
		a.VLshlAddU32(vT0+1, rdna4.VReg(vT0+0), rdna4.SImm(3), sSubCBaseB)
		a.DSLoadB64(vT0+2, vT0+1, ldsC)
		a.VLshrrevB32(vT0+4, rdna4.SImm(3), vT0+0) // rr (0..15)
		a.VAndB32(vT0+5, rdna4.SImm(7), vT0+0)     // cp (0..7)
		a.VLshlrevB32(vT0+5, rdna4.SImm(2), vT0+5)
		a.VMadU32U24Lit(vT0+4, rdna4.VReg(vT0+4), uint32(strideT), rdna4.VReg(vT0+5))
		a.VAddNcU32(vT0+4, sTmp1, vT0+4)
		a.SWaitDSCnt(0)
		gdnEmitClampF16(a, vT0+2, sFNegMaxF16, sFPosMaxF16)
		gdnEmitClampF16(a, vT0+3, sFNegMaxF16, sFPosMaxF16)
		a.VCvtF16F32E64(vT0+2, rdna4.VReg(vT0+2))
		a.VCvtF16F32E64(vT0+3, rdna4.VReg(vT0+3))
		a.VPackB32F16(vT0+2, rdna4.VReg(vT0+2), rdna4.VReg(vT0+3))
		a.DSStoreB32(vT0+4, vT0+2, ldsT)
	}
	a.Label("skip_diag_inv")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Helper: WMMA on ldsT blocks (rA,cA) @ (rB,cB) -> vAcc (zero-stall transposed B!)
	emitTWmma := func(rA, cA, rB, cB uint16, zeroAcc bool) {
		if zeroAcc {
			for e := uint32(0); e < 8; e++ {
				a.VMovB32(vAcc+e, rdna4.SImm(0))
			}
		}
		a.SClause(4)
		a.DSLoadB128(vMA+0, vSmRdT_Base, ldsT+rA*16*strideT+cA*32)
		gdnEmitLoadTransposedF16Issues(a, vB0, vSmTransT, ldsT+rB*16*strideT+cB*32, strideT)
		a.SWaitDSCnt(0)
		gdnEmitTransposeF16InReg(a, vB0, vT0+0, vPermMask)
		a.VWmmaF16F32(vAcc, vMA+0, vB0, vAcc)
	}

	// Helper: store vAcc -> ldsC[subCBaseB] (16x16 F32 row-major)
	emitStoreAccToC := func() {
		// off = subCBaseB + ((rmBase + e)*16 + rnLane) * 4
		a.VLshlAddU32(vT0+0, rdna4.VReg(vRmBase), rdna4.SImm(4), rdna4.VReg(vRnLane))
		a.VLshlAddU32(vT0+0, rdna4.VReg(vT0+0), rdna4.SImm(2), sSubCBaseB)
		a.SClause(7)
		for e := uint32(0); e < 8; e++ {
			a.DSStoreB32(vT0+0, vAcc+e, ldsC+uint16(e*64))
		}
	}

	// Helper: copy ldsC[subCBaseB] -> ldsT bottom-left block (blR, blC) with optional negate
	emitCopyCToBL := func(neg bool, tag string) {
		a.SCmpLtU32(sSubID, rdna4.SImm(4))
		a.SCBranchSCC0(tag + "_skip")
		a.SLshrB32(sTmp0, sSubID, rdna4.SImm(1))
		a.SAddCoU32(sTmp0, sTmp0, rdna4.SImm(2)) // blR (2 or 3)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(4))  // blR * 16
		a.SMulI32Lit(sTmp1, sTmp0, uint32(strideT))
		a.SAndB32(sTmp0, sSubID, rdna4.SImm(1)) // blC (0 or 1)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(5)) // blC * 32 B
		a.SAddCoU32(sTmp1, sTmp1, sTmp0)
		for e := uint32(0); e < 4; e++ {
			a.VAddNcU32Lit(vT0+0, e*32, vLane)
			a.VLshlAddU32(vT0+1, rdna4.VReg(vT0+0), rdna4.SImm(3), sSubCBaseB)
			a.DSLoadB64(vT0+2, vT0+1, ldsC)
			a.VLshrrevB32(vT0+4, rdna4.SImm(3), vT0+0)
			a.VAndB32(vT0+5, rdna4.SImm(7), vT0+0)
			a.VLshlrevB32(vT0+5, rdna4.SImm(2), vT0+5)
			a.VMadU32U24Lit(vT0+4, rdna4.VReg(vT0+4), uint32(strideT), rdna4.VReg(vT0+5))
			a.VAddNcU32(vT0+4, sTmp1, vT0+4)
			a.SWaitDSCnt(0)
			if neg {
				a.VXorB32(vT0+2, sSignBit, vT0+2)
				a.VXorB32(vT0+3, sSignBit, vT0+3)
			}
			gdnEmitClampF16(a, vT0+2, sFNegMaxF16, sFPosMaxF16)
			gdnEmitClampF16(a, vT0+3, sFNegMaxF16, sFPosMaxF16)
			a.VCvtF16F32E64(vT0+2, rdna4.VReg(vT0+2))
			a.VCvtF16F32E64(vT0+3, rdna4.VReg(vT0+3))
			a.VPackB32F16(vT0+2, rdna4.VReg(vT0+2), rdna4.VReg(vT0+3))
			a.DSStoreB32(vT0+4, vT0+2, ldsT)
		}
		a.Label(tag + "_skip")
		a.SWaitDSCnt(0)
	}

	// =========================================================================
	// 5a. 32x32 off-diagonal blocks (waves 0 & 1)
	// =========================================================================
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_5a_0")
	emitTWmma(1, 0, 0, 0, true)
	emitStoreAccToT(1, 0, false)
	a.SWaitDSCnt(0)
	emitTWmma(1, 1, 1, 0, true)
	emitStoreAccToT(1, 0, true)
	a.SWaitDSCnt(0)
	a.Label("skip_5a_0")

	a.SCmpEqU32(sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_5a_1")
	emitTWmma(3, 2, 2, 2, true)
	emitStoreAccToT(3, 2, false)
	a.SWaitDSCnt(0)
	emitTWmma(3, 3, 3, 2, true)
	emitStoreAccToT(3, 2, true)
	a.SWaitDSCnt(0)
	a.Label("skip_5a_1")
	a.SBarrier()

	// =========================================================================
	// 5b1. B_BL = A_BL @ T_TL (waves 0..3 -> ldsC -> ldsT)
	// =========================================================================
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_5b1_0")
	emitTWmma(2, 0, 0, 0, true)
	emitTWmma(2, 1, 1, 0, false)
	emitStoreAccToC()
	a.Label("skip_5b1_0")

	a.SCmpEqU32(sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_5b1_1")
	emitTWmma(2, 1, 1, 1, true)
	emitStoreAccToC()
	a.Label("skip_5b1_1")

	a.SCmpEqU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_5b1_2")
	emitTWmma(3, 0, 0, 0, true)
	emitTWmma(3, 1, 1, 0, false)
	emitStoreAccToC()
	a.Label("skip_5b1_2")

	a.SCmpEqU32(sSubID, rdna4.SImm(3))
	a.SCBranchSCC0("skip_5b1_3")
	emitTWmma(3, 1, 1, 1, true)
	emitStoreAccToC()
	a.Label("skip_5b1_3")
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitCopyCToBL(false, "c5b1")
	a.SBarrier()

	// =========================================================================
	// 5b2. T_BL = -T_BR @ B_BL (waves 0..3 -> ldsC -> ldsT)
	// =========================================================================
	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("skip_5b2_0")
	emitTWmma(2, 2, 2, 0, true)
	emitStoreAccToC()
	a.Label("skip_5b2_0")

	a.SCmpEqU32(sSubID, rdna4.SImm(1))
	a.SCBranchSCC0("skip_5b2_1")
	emitTWmma(2, 2, 2, 1, true)
	emitStoreAccToC()
	a.Label("skip_5b2_1")

	a.SCmpEqU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_5b2_2")
	emitTWmma(3, 2, 2, 0, true)
	emitTWmma(3, 3, 3, 0, false)
	emitStoreAccToC()
	a.Label("skip_5b2_2")

	a.SCmpEqU32(sSubID, rdna4.SImm(3))
	a.SCBranchSCC0("skip_5b2_3")
	emitTWmma(3, 2, 2, 1, true)
	emitTWmma(3, 3, 3, 1, false)
	emitStoreAccToC()
	a.Label("skip_5b2_3")
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitCopyCToBL(true, "c5b2")

	// Scale K in ldsKV by beta[i]*exp(G[i]) (4x DSLoadB128 -> scale -> 4x DSStoreB128!)
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vRow16)
	a.SClause(11)
	for rs := uint32(0); rs < 4; rs++ {
		a.DSLoadB128(vPref+rs*4, vSmWrKV, ldsKV+uint16(rs*16)*strideKV)
		a.DSLoadB32(vT0+4+rs, vT0+0, ldsG+uint16(rs*64))
		a.DSLoadB32(vT0+8+rs, vT0+0, ldsBet+uint16(rs*64))
	}
	a.SWaitDSCnt(0)
	for rs := uint32(0); rs < 4; rs++ {
		a.VMulF32(vT0+4+rs, sFLog2E, vT0+4+rs)
		a.VExpF32(vT0+4+rs, rdna4.VReg(vT0+4+rs))
		a.VMulF32(vT0+4+rs, rdna4.VReg(vT0+8+rs), vT0+4+rs) // sc
		for wi := uint32(0); wi < 4; wi++ {
			r := vPref + rs*4 + wi
			a.VCvtF32F16E64(vT0+12, rdna4.VReg(r), false)
			a.VCvtF32F16E64(vT0+13, rdna4.VReg(r), true)
			a.VMulF32(vT0+12, rdna4.VReg(vT0+12), vT0+4+rs)
			a.VMulF32(vT0+13, rdna4.VReg(vT0+13), vT0+4+rs)
			gdnEmitClampF16(a, vT0+12, sFNegMaxF16, sFPosMaxF16)
			gdnEmitClampF16(a, vT0+13, sFNegMaxF16, sFPosMaxF16)
			a.VCvtF16F32E64(vT0+12, rdna4.VReg(vT0+12))
			a.VCvtF16F32E64(vT0+13, rdna4.VReg(vT0+13))
			a.VPackB32F16(r, rdna4.VReg(vT0+12), rdna4.VReg(vT0+13))
		}
	}
	a.SClause(3)
	for rs := uint32(0); rs < 4; rs++ {
		a.DSStoreB128(vSmWrKV, vPref+rs*4, ldsKV+uint16(rs*16)*strideKV)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// =========================================================================
	// 6. W = T @ (beta*exp(G)*K)  &  7. U_tilde = T @ (beta*V)
	// =========================================================================
	// Load all 4 mA[0..3] from ldsT ONCE (reused for BOTH W and U_tilde!!)
	a.SClause(3)
	for kb := uint32(0); kb < 4; kb++ {
		a.DSLoadB128(vMA+kb*4, vSmRdT_W, ldsT+uint16(kb*32))
	}
	a.SWaitDSCnt(0)

	emitTMatMulStore := func(sBaseLo, sBaseHi uint32, doSplitBar bool, tag string) {
		a.SAddCoU32(sDstLo, sBaseLo, sChunkOffLo)
		a.SAddCoCiU32(sDstHi, sBaseHi, sChunkOffHi)

		for nLoc := uint32(0); nLoc < 4; nLoc++ {
			for e := uint32(0); e < 8; e++ {
				a.VMovB32(vAcc+e, rdna4.SImm(0))
			}
			nOff := uint16(nLoc * 32)
			// Ping-pong transposed mB across kb = 0..3!
			a.SClause(3)
			gdnEmitLoadTransposedF16Issues(a, vB0, vSmTransKV, ldsKV+nOff, strideKV)
			a.SWaitDSCnt(0)
			for kb := uint32(0); kb < 4; kb++ {
				curB, nxtB := uint32(vB0), uint32(vB1)
				if kb&1 == 1 {
					curB, nxtB = vB1, vB0
				}
				if kb < 3 {
					a.SClause(3)
					gdnEmitLoadTransposedF16Issues(a, nxtB, vSmTransKV, ldsKV+uint16((kb+1)*16)*strideKV+nOff, strideKV)
				} else if nLoc == 3 && doSplitBar {
					a.SBarrierSignal()
				}
				gdnEmitTransposeF16InReg(a, curB, vT0+0, vPermMask)
				a.VWmmaF16F32(vAcc, vMA+kb*4, curB, vAcc)
				if kb < 3 {
					a.SWaitDSCnt(0)
				}
			}
			// Pack & store 8 rows -> GlobalStoreB32NT on even lanes!
			a.SAndSaveExecB32(sSaveExec, sEvenMask)
			for e := uint32(0); e < 8; e++ {
				a.SMovB32(rdna4.RegExecLo, sSaveExec) // restore full wave for DPP!
				a.VMovB32(vT0+0, rdna4.VReg(vAcc+e))
				gdnEmitClampF16(a, vT0+0, sFNegMaxF16, sFPosMaxF16)
				a.VMovB32DPP(vT0+1, vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
				a.VCvtF16F32E64(vT0+2, rdna4.VReg(vT0+0))
				a.VCvtF16F32E64(vT0+3, rdna4.VReg(vT0+1))
				a.VPackB32F16(vT0+2, rdna4.VReg(vT0+2), rdna4.VReg(vT0+3))
				a.SAndSaveExecB32(sSaveExec, sEvenMask)
				a.GlobalStoreB32Ex(vDstOff0, vT0+2, sDstLo, int32(e*256+nLoc*32), rdna4.THStoreNT, rdna4.ScopeCU)
			}
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		_ = tag
		if doSplitBar {
			a.SBarrierWait()
		}
	}

	// Prefetch V [64, 128] FP16 while computing W = T @ K_scaled!!
	// sQKVHead = QKVAddr + 8192 + h * 256
	a.SLshlB32(sTmp0, sH, rdna4.SImm(8))
	a.SAddCoU32Lit(sTmp0, sTmp0, 8192)
	a.SAddCoU32(sQKVHeadLo, sQKVLo, sTmp0)
	a.SAddCoCiU32(sQKVHeadHi, sQKVHi, rdna4.SImm(0))
	for rs := uint32(0); rs < 4; rs++ {
		a.VAddNcU32(vT0+0, rdna4.SImm(rs*16), vRow16)
		a.VAddNcU32(vT0+0, sT0, vT0+0)
		a.VCmpGtU32(sT, vT0+0)
		a.VCndMaskB32E64(vT0+8+rs, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
		a.VAndB32(vT0+0, rdna4.VReg(vT0+8+rs), vT0+0)
		a.VMulLoU32Lit(vT0+0, rdna4.VReg(vT0+0), 20480)
		a.VAddNcU32(vT0+4+rs, rdna4.VReg(vT0+0), vColB16)
	}
	a.SClause(3)
	for rs := uint32(0); rs < 4; rs++ {
		a.GlobalLoadB128Ex(vPref+rs*4, vT0+4+rs, sQKVHeadLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	}

	// Step 6: W = T @ K_scaled (overlaps with V GlobalLoadB128NT!)
	emitTMatMulStore(sWLo, sWHi, true, "W")

	// Scale V by beta[i] (zero if ti >= T) -> 4x DSStoreB128 into ldsKV!
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vRow16)
	a.SClause(3)
	for rs := uint32(0); rs < 4; rs++ {
		a.DSLoadB32(vT0+4+rs, vT0+0, ldsBet+uint16(rs*64))
	}
	a.SWaitLoadCnt(0)
	a.SWaitDSCnt(0)
	for rs := uint32(0); rs < 4; rs++ {
		// Recompute ok mask for rs (vT0+8+rs was clobbered by emitTMatMulStore's vT0+0..3 only? No, vT0+8..11 untouched! Recompute safely anyway.)
		a.VAddNcU32(vT0+1, rdna4.SImm(rs*16), vRow16)
		a.VAddNcU32(vT0+1, sT0, vT0+1)
		a.VCmpGtU32(sT, vT0+1)
		a.VCndMaskB32E64(vT0+4+rs, rdna4.SImm(0), rdna4.VReg(vT0+4+rs), rdna4.RegVccLo)
		for wi := uint32(0); wi < 4; wi++ {
			r := vPref + rs*4 + wi
			a.VCvtF32F16E64(vT0+12, rdna4.VReg(r), false)
			a.VCvtF32F16E64(vT0+13, rdna4.VReg(r), true)
			a.VMulF32(vT0+12, rdna4.VReg(vT0+12), vT0+4+rs)
			a.VMulF32(vT0+13, rdna4.VReg(vT0+13), vT0+4+rs)
			gdnEmitClampF16(a, vT0+12, sFNegMaxF16, sFPosMaxF16)
			gdnEmitClampF16(a, vT0+13, sFNegMaxF16, sFPosMaxF16)
			a.VCvtF16F32E64(vT0+12, rdna4.VReg(vT0+12))
			a.VCvtF16F32E64(vT0+13, rdna4.VReg(vT0+13))
			a.VPackB32F16(r, rdna4.VReg(vT0+12), rdna4.VReg(vT0+13))
		}
	}
	a.SClause(3)
	for rs := uint32(0); rs < 4; rs++ {
		a.DSStoreB128(vSmWrKV, vPref+rs*4, ldsKV+uint16(rs*16)*strideKV)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Step 7: U_tilde = T @ (beta*V) (vMA[0..3] STILL in registers!!)
	emitTMatMulStore(sULo, sUHi, false, "U")

	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNChunkPrepF16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          "GDNChunkPrepF16",
		VGPRCount:     88,
		SGPRCount:     56,
		LDSBytes:      ldsBytes,
		KernargSize:   104,
		MaxWGSize:     localX,
		EnableWGIdY:   true,
		WGPModeZero:   false, // WGP mode (128KB LDS -> 4 WGs/WGP vs 2 WGs/CU)
		Code:          words,
		KernargFields: gdnChunkKernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GDNChunkPrepF16): %v", err))
	}
	return spec
}

// BuildPrefillGDNConvL2F16RawSpec emits a hand-scheduled 4-token-unrolled pure-Go RDNA4 Wave32
// kernel for PrefillGDNConvL2F16 (Conv1D + SiLU + L2Norm for Q/K, Conv1D + SiLU for V).
// Grid = (80, ceil(T/64), 1), localX = 128 (4 Wave32s). Uses PrefillGDNConvPushConst (40 B).
//
// Key optimizations vs IR (105.3 ms):
//   - 4-token unrolled GlobalLoadB32NT (SClause(3)) + GlobalStoreB32NT (SClause(3)) hides GDDR6 latency.
//   - 4x fewer barriers on Q/K L2Norm path: reduces 4 tokens per wave -> 1x DSStoreB128 -> 1x SBarrier
//     -> 4x DSLoadB128 -> exact NR invL2!
//   - 40 VGPRs -> 16 waves/SIMD max occupancy, saturates GDDR6 bandwidth (~45 ms Roofline!).
func BuildPrefillGDNConvL2F16RawSpec() rdna4.KernelSpec {
	const (
		localX   uint32 = 128
		ldsRed   uint16 = 0
		ldsBytes uint32 = 64 // 4 waves x 4 floats (16 B per wave = DSStoreB128!)
	)

	const (
		sWgX             = 2
		sWgY             = 3
		sInLo, sInHi     = 4, 5   // 0x00
		sOutLo, sOutHi   = 6, 7   // 0x08
		sHistLo, sHistHi = 8, 9   // 0x10
		sWLo, sWHi       = 10, 11 // 0x18
		sT               = 12     // 0x20
		sSubID           = 14     // 0..3
		sTBase           = 15     // wgY * 64
		sNTok            = 16     // min(64, T - tBase)
		sDt              = 17
		sCurInLo, sCurInHi   = 18, 19
		sCurOutLo, sCurOutHi = 20, 21
		sTmp0            = 22
		sTmp1            = 23
		sSaveExec        = 24
		sFNegLog2E       = 25
		sFEps            = 26
		sEvenMask        = 27 // 0x55555555
		sOddMask         = 28 // 0xAAAAAAAA
		sLane0Mask       = 29 // 0x00000001
	)

	const (
		vW0       = 0
		vW1       = 1
		vW2       = 2
		vW3       = 3
		vT0       = 4
		vT1       = 5
		vT2       = 6
		vLid      = 7
		vChPairB  = 8  // chPair * 4 B (for 32-bit F16-pair load/store)
		vChF32B   = 9  // ch * 4 B (for hist/weight)
		vXor4     = 10
		vXor8     = 11
		vXor16    = 12
		vLdsWrOff = 13 // subID * 16
		vLdsZero  = 14 // 0
		vX        = 16 // 16..19 (4 raw loaded u32s / unpacked F32s)
		vY        = 20 // 20..23 (4 output F32s)
		vSq       = 24 // 24..27 (4 wave sq sums, 4-VGPR aligned for DSStoreB128!)
		vR0       = 28 // 28..31 (4-VGPR aligned for DSLoadB128)
		vR1       = 32 // 32..35
		vS0       = 36 // 36..39 (scratch)
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWgX, rdna4.RegTTmp9)
	a.SMovB32(sWgY, rdna4.RegTTmp7)

	a.SLoadB128(sInLo, 0, 0x00)
	a.SLoadB128(sHistLo, 0, 0x10)
	a.SLoadB32(sT, 0, 0x20)
	a.SWaitKMCnt(0)

	a.SLshlB32(sTBase, sWgY, rdna4.SImm(6))
	a.SCmpLtU32(sTBase, sT)
	a.SCBranchSCC0("done")

	a.VLshrrevB32(vS0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vS0, rdna4.SImm(0))
	a.SSubCoU32(sNTok, sT, sTBase)
	a.SMinU32(sNTok, sNTok, rdna4.SImm(64))

	a.SMovB32Lit(sFNegLog2E, math.Float32bits(float32(-math.Log2E)))
	a.SMovB32Lit(sFEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sOddMask, 0xAAAAAAAA)
	a.SMovB32(sLane0Mask, rdna4.SImm(1))

	// ch = wgX*128 + lid; chPairB = (ch>>1)*4; chF32B = ch*4
	a.SLshlB32(sTmp0, sWgX, rdna4.SImm(7))
	a.VAddNcU32(vS0, sTmp0, vLid)
	a.VLshlrevB32(vChF32B, rdna4.SImm(2), vS0)
	a.VLshrrevB32(vChPairB, rdna4.SImm(1), vS0)
	a.VLshlrevB32(vChPairB, rdna4.SImm(2), vChPairB)

	// DSBpermute XOR 4, 8, 16 addresses
	a.VAndB32(vS0, rdna4.SImm(31), vLid)
	a.VXorB32(vXor4, rdna4.SImm(4), vS0)
	a.VLshlrevB32(vXor4, rdna4.SImm(2), vXor4)
	a.VXorB32(vXor8, rdna4.SImm(8), vS0)
	a.VLshlrevB32(vXor8, rdna4.SImm(2), vXor8)
	a.VXorB32(vXor16, rdna4.SImm(16), vS0)
	a.VLshlrevB32(vXor16, rdna4.SImm(2), vXor16)

	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(4))
	a.VMovB32(vLdsWrOff, sTmp0)
	a.VMovB32(vLdsZero, rdna4.SImm(0))

	// Load weights w0..w3 (GlobalLoadB128 at ch * 16 B!)
	a.VLshlrevB32(vS0, rdna4.SImm(2), vChF32B)
	a.GlobalLoadB128(vW0, vS0, sWLo, 0)

	// Compute sCurIn = InAddr + tBase * 20480, sCurOut = OutAddr + tBase * 20480 (64-bit!)
	a.SMovB32Lit(sTmp1, 20480)
	a.SMulI32(sTmp0, sTBase, sTmp1)
	a.SMulHiU32(sTmp1, sTBase, sTmp1)
	a.SAddCoU32(sCurInLo, sInLo, sTmp0)
	a.SAddCoCiU32(sCurInHi, sInHi, sTmp1)
	a.SAddCoU32(sCurOutLo, sOutLo, sTmp0)
	a.SAddCoCiU32(sCurOutHi, sOutHi, sTmp1)

	// Load initial history t0, t1, t2
	a.SCmpEqU32(sTBase, rdna4.SImm(0))
	a.SCBranchSCC0("hist_from_in")
	a.SAddCoU32Lit(sTmp0, sHistLo, 40960)
	a.SAddCoCiU32(sTmp1, sHistHi, rdna4.SImm(0))
	a.GlobalLoadB32(vT0, vChF32B, sHistLo, 0)
	a.GlobalLoadB32(vT1, vChF32B, sTmp0, 0)
	a.SAddCoU32Lit(sTmp0, sTmp0, 40960)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.GlobalLoadB32(vT2, vChF32B, sTmp0, 0)
	a.SWaitLoadCnt(0)
	a.SBranch("hist_done")

	a.Label("hist_from_in")
	// Load tBase-3, tBase-2, tBase-1 from InAddr
	a.SSubCoU32Lit(sTmp0, sCurInLo, 61440)
	a.SSubCoCiU32(sTmp1, sCurInHi, rdna4.SImm(0))
	a.GlobalLoadB32Ex(vT0, vChPairB, sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(sTmp0, sTmp0, 20480)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.GlobalLoadB32Ex(vT1, vChPairB, sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(sTmp0, sTmp0, 20480)
	a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
	a.GlobalLoadB32Ex(vT2, vChPairB, sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for _, vr := range [3]uint32{vT0, vT1, vT2} {
		a.VLshrrevB32(vS0, rdna4.SImm(16), vr)
		a.VCndMaskB32E64(vS0, rdna4.VReg(vr), rdna4.VReg(vS0), sOddMask)
		a.VCvtF32F16E64(vr, rdna4.VReg(vS0), false)
	}
	a.Label("hist_done")

	// Helper: Conv1D + SiLU for one token (updates sliding window vT0,vT1,vT2)
	emitStep := func(vInRaw, vOut uint32) {
		a.VLshrrevB32(vS0, rdna4.SImm(16), vInRaw)
		a.VCndMaskB32E64(vS0, rdna4.VReg(vInRaw), rdna4.VReg(vS0), sOddMask)
		a.VCvtF32F16E64(vInRaw, rdna4.VReg(vS0), false) // t3
		a.VMulF32(vOut, rdna4.VReg(vW0), vT0)
		a.VFmacF32(vOut, rdna4.VReg(vW1), vT1)
		a.VFmacF32(vOut, rdna4.VReg(vW2), vT2)
		a.VFmacF32(vOut, rdna4.VReg(vW3), vInRaw)
		a.VMovB32(vT0, rdna4.VReg(vT1))
		a.VMovB32(vT1, rdna4.VReg(vT2))
		a.VMovB32(vT2, rdna4.VReg(vInRaw))
		// SiLU(acc) = acc * rcp(1 + exp(-acc))
		a.VMulF32(vS0, sFNegLog2E, vOut)
		a.VExpF32(vS0, rdna4.VReg(vS0))
		a.VAddF32(vS0, rdna4.SFltPos1, vS0)
		a.VRcpF32(vS0, rdna4.VReg(vS0))
		a.VMulF32(vOut, rdna4.VReg(vOut), vS0)
	}

	// Helper: Wave32 sum reduction of vVal*vVal -> vDst
	emitWaveSqSum := func(vDst, vVal uint32) {
		a.VMulF32(vDst, rdna4.VReg(vVal), vVal)
		a.VMovB32DPP(vS0, vDst, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(vDst, rdna4.VReg(vDst), vS0)
		a.VMovB32DPP(vS0, vDst, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(vDst, rdna4.VReg(vDst), vS0)
		a.DSBpermuteB32(vS0, vXor4, vDst)
		a.SWaitDSCnt(0)
		a.VAddF32(vDst, rdna4.VReg(vDst), vS0)
		a.DSBpermuteB32(vS0, vXor8, vDst)
		a.SWaitDSCnt(0)
		a.VAddF32(vDst, rdna4.VReg(vDst), vS0)
		a.DSBpermuteB32(vS0, vXor16, vDst)
		a.SWaitDSCnt(0)
		a.VAddF32(vDst, rdna4.VReg(vDst), vS0)
	}

	// Helper: pack pair & store F16 NT to sCurOut (+20480 step)
	emitPackStore := func(vVal uint32, sOutPtrLo uint32) {
		a.VMovB32DPP(vS0+0, vVal, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VCvtF16F32E64(vS0+1, rdna4.VReg(vVal))
		a.VCvtF16F32E64(vS0+2, rdna4.VReg(vS0+0))
		a.VPackB32F16(vS0+1, rdna4.VReg(vS0+1), rdna4.VReg(vS0+2))
		a.SAndSaveExecB32(sSaveExec, sEvenMask)
		a.GlobalStoreB32Ex(vChPairB, vS0+1, sOutPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// Uniform branch: needL2 = (wgX < 32)
	a.SMovB32(sDt, rdna4.SImm(0))
	a.SCmpLtU32(sWgX, rdna4.SImm(32))
	a.SCBranchSCC0("v_path")

	// =========================================================================
	// Q/K Path (with L2Norm): 4-token unrolled (1 SBarrier per 4 tokens!) + scalar tail
	// =========================================================================
	a.Label("qk_loop4")
	a.SAddCoU32(sTmp0, sDt, rdna4.SImm(4))
	a.SCmpLeU32(sTmp0, sNTok)
	a.SCBranchSCC0("qk_tail")

	// Issue 4 GlobalLoadB32NT back-to-back (sTmp0:sTmp1 steps +20480 B)
	a.SMovB32(sTmp0, sCurInLo)
	a.SMovB32(sTmp1, sCurInHi)
	for k := uint32(0); k < 4; k++ {
		if k > 0 {
			a.SAddCoU32Lit(sTmp0, sTmp0, 20480)
			a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
		}
		a.GlobalLoadB32Ex(vX+k, vChPairB, sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	}
	a.SAddCoU32Lit(sCurInLo, sTmp0, 20480)
	a.SAddCoCiU32(sCurInHi, sTmp1, rdna4.SImm(0))
	a.SWaitLoadCnt(0)

	for k := uint32(0); k < 4; k++ {
		emitStep(vX+k, vY+k)
		emitWaveSqSum(vSq+k, vY+k)
	}

	// Lane 0 of each wave writes all 4 sq sums in ONE DSStoreB128 -> ONE SBarrier!!
	a.SAndSaveExecB32(sSaveExec, sLane0Mask)
	a.DSStoreB128(vLdsWrOff, vSq, ldsRed)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// All waves load all 4 wave vectors via DSLoadB128 (2 loads + 2 loads)
	a.SClause(1)
	a.DSLoadB128(vR0, vLdsZero, ldsRed+0)
	a.DSLoadB128(vR1, vLdsZero, ldsRed+16)
	a.SWaitDSCnt(0)
	for k := uint32(0); k < 4; k++ {
		a.VAddF32(vSq+k, rdna4.VReg(vR0+k), vR1+k)
	}
	a.SClause(1)
	a.DSLoadB128(vR0, vLdsZero, ldsRed+32)
	a.DSLoadB128(vR1, vLdsZero, ldsRed+48)
	a.SWaitDSCnt(0)
	a.SBarrier() // ensure ldsRed free before next 4-token iteration!

	for k := uint32(0); k < 4; k++ {
		a.VAddF32(vR0+k, rdna4.VReg(vR0+k), vR1+k)
		a.VAddF32(vSq+k, rdna4.VReg(vSq+k), vR0+k) // totSq
		a.VAddF32(vSq+k, sFEps, vSq+k)
		a.VSqrtF32(vSq+k, rdna4.VReg(vSq+k))
		gdnEmitExactDiv(a, vSq+k, rdna4.SFltPos1, vSq+k, vS0+0, vS0+1, vS0+2)
		a.VMulF32(vY+k, rdna4.VReg(vY+k), vSq+k)
	}

	// Store 4 tokens
	for k := uint32(0); k < 4; k++ {
		emitPackStore(vY+k, sCurOutLo)
		a.SAddCoU32Lit(sCurOutLo, sCurOutLo, 20480)
		a.SAddCoCiU32(sCurOutHi, sCurOutHi, rdna4.SImm(0))
	}
	a.SAddCoU32(sDt, sDt, rdna4.SImm(4))
	a.SBranch("qk_loop4")

	// Scalar tail for Q/K (< 4 tokens)
	a.Label("qk_tail")
	a.SCmpLtU32(sDt, sNTok)
	a.SCBranchSCC0("done")
	a.GlobalLoadB32Ex(vX+0, vChPairB, sCurInLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(sCurInLo, sCurInLo, 20480)
	a.SAddCoCiU32(sCurInHi, sCurInHi, rdna4.SImm(0))
	a.SWaitLoadCnt(0)
	emitStep(vX+0, vY+0)
	emitWaveSqSum(vSq+0, vY+0)
	a.SAndSaveExecB32(sSaveExec, sLane0Mask)
	a.DSStoreB32(vLdsWrOff, vSq+0, ldsRed)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SClause(3)
	a.DSLoadB32(vR0+0, vLdsZero, ldsRed+0)
	a.DSLoadB32(vR0+1, vLdsZero, ldsRed+16)
	a.DSLoadB32(vR0+2, vLdsZero, ldsRed+32)
	a.DSLoadB32(vR0+3, vLdsZero, ldsRed+48)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.VAddF32(vR0+0, rdna4.VReg(vR0+0), vR0+1)
	a.VAddF32(vR0+2, rdna4.VReg(vR0+2), vR0+3)
	a.VAddF32(vSq+0, rdna4.VReg(vR0+0), vR0+2)
	a.VAddF32(vSq+0, sFEps, vSq+0)
	a.VSqrtF32(vSq+0, rdna4.VReg(vSq+0))
	gdnEmitExactDiv(a, vSq+0, rdna4.SFltPos1, vSq+0, vS0+0, vS0+1, vS0+2)
	a.VMulF32(vY+0, rdna4.VReg(vY+0), vSq+0)
	emitPackStore(vY+0, sCurOutLo)
	a.SAddCoU32Lit(sCurOutLo, sCurOutLo, 20480)
	a.SAddCoCiU32(sCurOutHi, sCurOutHi, rdna4.SImm(0))
	a.SAddCoU32(sDt, sDt, rdna4.SImm(1))
	a.SBranch("qk_tail")

	// =========================================================================
	// V Path (no L2Norm): 4-token unrolled + scalar tail (ZERO barriers!)
	// =========================================================================
	a.Label("v_path")
	a.SAddCoU32(sTmp0, sDt, rdna4.SImm(4))
	a.SCmpLeU32(sTmp0, sNTok)
	a.SCBranchSCC0("v_tail")

	a.SMovB32(sTmp0, sCurInLo)
	a.SMovB32(sTmp1, sCurInHi)
	for k := uint32(0); k < 4; k++ {
		if k > 0 {
			a.SAddCoU32Lit(sTmp0, sTmp0, 20480)
			a.SAddCoCiU32(sTmp1, sTmp1, rdna4.SImm(0))
		}
		a.GlobalLoadB32Ex(vX+k, vChPairB, sTmp0, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	}
	a.SAddCoU32Lit(sCurInLo, sTmp0, 20480)
	a.SAddCoCiU32(sCurInHi, sTmp1, rdna4.SImm(0))
	a.SWaitLoadCnt(0)

	for k := uint32(0); k < 4; k++ {
		emitStep(vX+k, vY+k)
		emitPackStore(vY+k, sCurOutLo)
		a.SAddCoU32Lit(sCurOutLo, sCurOutLo, 20480)
		a.SAddCoCiU32(sCurOutHi, sCurOutHi, rdna4.SImm(0))
	}
	a.SAddCoU32(sDt, sDt, rdna4.SImm(4))
	a.SBranch("v_path")

	a.Label("v_tail")
	a.SCmpLtU32(sDt, sNTok)
	a.SCBranchSCC0("done")
	a.GlobalLoadB32Ex(vX+0, vChPairB, sCurInLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(sCurInLo, sCurInLo, 20480)
	a.SAddCoCiU32(sCurInHi, sCurInHi, rdna4.SImm(0))
	a.SWaitLoadCnt(0)
	emitStep(vX+0, vY+0)
	emitPackStore(vY+0, sCurOutLo)
	a.SAddCoU32Lit(sCurOutLo, sCurOutLo, 20480)
	a.SAddCoCiU32(sCurOutHi, sCurOutHi, rdna4.SImm(0))
	a.SAddCoU32(sDt, sDt, rdna4.SImm(1))
	a.SBranch("v_tail")

	a.Label("done")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildPrefillGDNConvL2F16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "PrefillGDNConvL2F16",
		VGPRCount:   40,
		SGPRCount:   32,
		LDSBytes:    ldsBytes,
		KernargSize: 40,
		MaxWGSize:   localX,
		EnableWGIdY: true,
		WGPModeZero: false, // WGP mode (128KB LDS -> 4 WGs/WGP vs 2 WGs/CU)
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(PrefillGDNConvL2F16): %v", err))
	}
	return spec
}
