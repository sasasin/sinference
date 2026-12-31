package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// gdnEmitLoadTransposedF16Issues emits 4 DSLoadB32 instructions loading a 16x16 row-major FP16 tile
// from LDS so that 2x2 DPPQuadPerm + VPermB32 produces a transposed WMMA operand (TMatB_F16 RowMajor
// or TMatA_F16 ColMajor). Caller must have vAddr = (halfK*8 + (rn&1))*strideB + (rn&14)*2.
func gdnEmitLoadTransposedF16Issues(a *rdna4.Asm, vDst, vAddr uint32, tileBase, strideB uint16) {
	a.DSLoadB32(vDst+0, vAddr, tileBase+0*strideB)
	a.DSLoadB32(vDst+1, vAddr, tileBase+2*strideB)
	a.DSLoadB32(vDst+2, vAddr, tileBase+4*strideB)
	a.DSLoadB32(vDst+3, vAddr, tileBase+6*strideB)
}

// gdnEmitTransposeF16InReg completes the 2x2 FP16 transpose in registers after SWaitDSCnt(0).
// vTmpBase must point to 4 consecutive scratch VGPRs (vTmpBase..vTmpBase+3) so all 4
// VMovB32DPP and all 4 VPermB32 issue back-to-back with zero RAW stalls.
// vPermMask must hold 0x05040100 on even lanes (rn&1==0) and 0x03020706 on odd lanes (rn&1==1).
func gdnEmitTransposeF16InReg(a *rdna4.Asm, vDst, vTmpBase, vPermMask uint32) {
	for k := range uint32(4) {
		a.VMovB32DPP(vTmpBase+k, vDst+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
	}
	for k := range uint32(4) {
		a.VPermB32(vDst+k, rdna4.VReg(vTmpBase+k), rdna4.VReg(vDst+k), rdna4.VReg(vPermMask))
	}
}

// gdnEmitClampF16 clamps vReg to [-65504.0, +65504.0] matching kb.ClampF16.
func gdnEmitClampF16(a *rdna4.Asm, vReg, sNegMaxF16, sPosMaxF16 uint32) {
	a.VMaxNumF32(vReg, sNegMaxF16, vReg)
	a.VMinNumF32(vReg, sPosMaxF16, vReg)
}

// gdnEmitExactDiv emits IEEE-754 Newton-Raphson F32 division matching ir/compile.go:emitFDiv32.
func gdnEmitExactDiv(a *rdna4.Asm, vDst, numSrc, vDen, r, errV, q uint32) {
	a.VRcpF32(r, rdna4.VReg(vDen))
	a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
	a.VMulF32(q, numSrc, r)
	a.VFmaF32Mod(errV, rdna4.VReg(vDen), rdna4.VReg(q), numSrc, rdna4.NegSrc0)
	a.VFmaF32(vDst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
}

func gdnChunkKernargFields() []rdna4.KernargField {
	return []rdna4.KernargField{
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
		{Offset: 0x58, Size: 4, Kind: 2},
		{Offset: 0x5C, Size: 4, Kind: 2},
		{Offset: 0x60, Size: 4, Kind: 2},
		{Offset: 0x64, Size: 4, Kind: 2},
	}
}

// BuildGDNChunkStateF16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Stage 2 of Chunkwise Parallel WY GDN (FP16 QKV).
// Grid = (4, 48, 1) [swapped so 4 vBlks sharing K_dec/W_c/G co-schedule!], localX = 128 (4 Wave32s). Uses GDNChunkPushConst (104 B).
//
// Key optimizations vs IR (393.8 ms, 36.0 KB code, 104 VGPRs):
//   - Eliminates ALL 384 serialized DSLoadU16+SWaitDSCnt(0) stalls per chunk via 4x DSLoadB32 +
//     in-register 2x2 FP16 DPPQuadPerm + VPermB32 transpose (1 wait for 8-9 LDS loads!).
//   - 80-B (16-B aligned) LDS stride -> DSStoreB128 & DSLoadB128 for all W, U, K, StateHist transfers.
//   - Drops VGPRs 104 -> 96 (max 16 waves/SIMD!) and shrinks code ~6x (~5.5 KB vs 36.0 KB).
//   - Overlaps StateHist & U_c NT writes with next-phase W/K GlobalLoadB128 prefetches; split-barriers.
func BuildGDNChunkStateF16RawSpec() rdna4.KernelSpec {
	const (
		localX   uint32 = 128
		strideB  uint16 = 80 // 20 u32 = 40 FP16, 16-B aligned!
		ldsS     uint16 = 0
		ldsWK    uint16 = 128 * strideB      // 10,240
		ldsU     uint16 = ldsWK + 64*strideB // 15,360
		ldsG     uint16 = ldsU + 64*strideB  // 20,480 (64 f32 G + 64 f32 kDec = 512 B)
		ldsBytes uint32 = uint32(ldsG) + 512 // 20,992 B <= 32,768 B
	)

	// SGPR layout (SLoadB128 4-SGPR aligned!)
	const (
		sVBlk                        = 2
		sH                           = 3
		sQKVLo, sQKVHi               = 4, 5   // 0x00
		sGLo, sGHi                   = 6, 7   // 0x08
		sWLo, sWHi                   = 8, 9   // 0x28
		sULo, sUHi                   = 10, 11 // 0x30
		sStLo, sStHi                 = 12, 13 // 0x38
		sSHLo, sSHHi                 = 14, 15 // 0x40
		sT                           = 16     // 0x58
		sNChunks                     = 17     // 0x5C
		sSubID                       = 18     // 0..3
		sSubK                        = 19     // 0..1
		sSubN                        = 20     // 0..1
		sGIdx                        = 21     // h & 15
		sChunkC                      = 22     // 0..NChunks-1
		sT0                          = 23     // c * 64
		sTM1                         = 24     // T - 1
		sFLog2E                      = 25
		sFPosMaxF16                  = 26
		sFNegMaxF16                  = 27
		sEvenMask                    = 28 // 0x55555555
		sOddMask                     = 29 // 0xAAAAAAAA
		sQKVHeadLo, sQKVHeadHi       = 30, 31
		sPtrLo, sPtrHi               = 32, 33
		sPtr2Lo, sPtr2Hi             = 34, 35
		sChunkUAddrLo, sChunkUAddrHi = 36, 37
		sChunkWAddrLo, sChunkWAddrHi = 38, 39
		sChunkSHLo, sChunkSHHi       = 40, 41
		sTmp0                        = 42
		sTmp1                        = 43
		sSaveExec                    = 44
		sGEnd                        = 45
		sDecEnd                      = 46
	)

	// VGPR layout (96 VGPRs -> 16 waves/SIMD MAX OCCUPANCY!):
	//   v[0:31]   : vRegS[0..3][0..7] (32 F32 state)
	//   v[32:47]  : vWS0 (32..39), vWS1 (40..47) (Phase 2 accum; Phase 3: vDS=32..39, vA1=40..43, vB1=44..47)
	//   v[48:59]  : vA0 (48..51), vB0 (52..55), vB1 (56..59)
	//   v[60:67]  : vPref0 (60..63), vPref1 (64..67)
	//   v[68:87]  : invariants (20 VGPRs)
	//   v[88:95]  : scratch temps vT0..vT7 (also used for SClause(7) U_c loads!)
	const (
		vRegS      = 0  // 0..31
		vWS0       = 32 // 32..39 (also vDS in Phase 3)
		vWS1       = 40 // 40..47 (also vA1=40..43, vB1p=44..47 in Phase 3)
		vDS        = 32 // 32..39
		vA1p       = 40 // 40..43
		vB1p       = 44 // 44..47
		vA0        = 48 // 48..51
		vB0        = 52 // 52..55
		vB1        = 56 // 56..59
		vPref0     = 60 // 60..63
		vPref1     = 64 // 64..67
		vLid       = 68
		vPermMask  = 69
		vSmWrRow   = 70 // uRow0*80 + uColB
		vSmTrans   = 71 // (halfK*8 + (rn&1))*80 + (rn&14)*2
		vSmTransA  = 72 // vSmTrans + subK*32
		vSmTransB  = 73 // vSmTrans + subN*32
		vSmRdA     = 74 // (subID*16 + rn)*80 + halfK*16
		vSmSWrBase = 75 // (subK*16 + rmBase)*80 + sColPair*4
		vSmURdBase = 76 // (subID*16 + rmBase)*80 + (rn>>1)*4
		vUOff0     = 77 // uRow0*256 + vBlk*64 + uColB
		vUOff1     = 78 // vUOff0 + 8192
		vWOff0     = 79 // uRow0*256 + uColB
		vWOff1     = 80 // vWOff0 + 8192
		vKOff0     = 81 // per-chunk tiSafe(uRow0)*20480 + uColB
		vKOff1     = 82 // per-chunk tiSafe(uRow0+32)*20480 + uColB
		vURow0     = 83 // uRow0 (0..31)
		vStateOff  = 84 // (subK*16 + rmBase)*512 + sColLoc*4
		vRiBase    = 85 // subID*16 + rmBase
		vKDec0     = 86 // loaded per-strip kDec(uRow0)
		vKDec1     = 87 // loaded per-strip kDec(uRow0+32)
		vT0        = 88 // 88..95 (8 scratch VGPRs for batched U loads!)
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sVBlk, rdna4.RegTTmp9)
	a.SMovB32(sH, rdna4.RegTTmp7)

	// Load needed kernargs
	a.SLoadB128(sQKVLo, 0, 0x00) // QKVAddr, AlphaAddr(G)
	a.SLoadB64(sWLo, 0, 0x28)
	a.SLoadB64(sULo, 0, 0x30)
	a.SLoadB64(sStLo, 0, 0x38)
	a.SLoadB64(sSHLo, 0, 0x40)
	a.SLoadB64(sT, 0, 0x58) // T, NChunks
	a.SWaitKMCnt(0)

	// Uniform wave IDs & constants
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.SLshrB32(sSubK, sSubID, rdna4.SImm(1))
	a.SAndB32(sSubN, sSubID, rdna4.SImm(1))
	a.SAndB32(sGIdx, sH, rdna4.SImm(15))
	a.SSubCoU32(sTM1, sT, rdna4.SImm(1))

	a.SMovB32Lit(sFLog2E, math.Float32bits(float32(math.Log2E)))
	a.SMovB32Lit(sFPosMaxF16, math.Float32bits(float32(65504.0)))
	a.SMovB32Lit(sFNegMaxF16, math.Float32bits(float32(-65504.0)))
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sOddMask, 0xAAAAAAAA)

	// sQKVHead = QKVAddr + 4096 + gIdx * 256
	a.SLshlB32(sTmp0, sGIdx, rdna4.SImm(8))
	a.SAddCoU32Lit(sTmp0, sTmp0, 4096)
	a.SAddCoU32(sQKVHeadLo, sQKVLo, sTmp0)
	a.SAddCoCiU32(sQKVHeadHi, sQKVHi, rdna4.SImm(0))

	// sStBase = StateAddr + (h << 16) + (vBlk << 7)
	a.SLshlB32(sTmp0, sH, rdna4.SImm(16))
	a.SLshlB32(sTmp1, sVBlk, rdna4.SImm(7))
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SAddCoU32(sStLo, sStLo, sTmp0)
	a.SAddCoCiU32(sStHi, sStHi, rdna4.SImm(0))

	// Precompute lane coordinates & invariants
	a.VAndB32(vT0+0, rdna4.SImm(15), vLid) // rnLane (0..15)
	a.VLshrrevB32(vT0+1, rdna4.SImm(4), vLid)
	a.VAndB32(vT0+1, rdna4.SImm(1), vT0+1)     // halfK (0 or 1)
	a.VLshlrevB32(vT0+2, rdna4.SImm(3), vT0+1) // rmBase (0 or 8)

	// vPermMask: even -> 0x05040100, odd -> 0x03020706
	a.VMovB32Lit(vT0+3, 0x05040100)
	a.VMovB32Lit(vT0+4, 0x03020706)
	a.VCndMaskB32E64(vPermMask, rdna4.VReg(vT0+3), rdna4.VReg(vT0+4), sOddMask)

	// vSmTrans = (halfK*8 + (rn&1))*80 + (rn&14)*2
	a.VAndB32(vT0+3, rdna4.SImm(1), vT0+0)
	a.VAddNcU32(vT0+3, rdna4.VReg(vT0+2), vT0+3) // halfK*8 + (rn&1)
	a.VAndB32(vT0+4, rdna4.SImm(14), vT0+0)
	a.VLshlrevB32(vT0+4, rdna4.SImm(1), vT0+4) // (rn&14)*2
	a.VMadU32U24Lit(vSmTrans, rdna4.VReg(vT0+3), uint32(strideB), rdna4.VReg(vT0+4))

	a.SLshlB32(sTmp0, sSubK, rdna4.SImm(5)) // subK * 32
	a.VAddNcU32(vSmTransA, sTmp0, vSmTrans)
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(5)) // subN * 32
	a.VAddNcU32(vSmTransB, sTmp0, vSmTrans)

	// vSmRdA = (subID*16 + rn)*80 + halfK*16
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(4))   // subID * 16 = mRowBase
	a.VAddNcU32(vRiBase, sTmp0, vT0+2)         // subID*16 + rmBase
	a.VAddNcU32(vT0+3, sTmp0, vT0+0)           // mRowBase + rn
	a.VLshlrevB32(vT0+4, rdna4.SImm(4), vT0+1) // halfK * 16
	a.VMadU32U24Lit(vSmRdA, rdna4.VReg(vT0+3), uint32(strideB), rdna4.VReg(vT0+4))

	// vSmURdBase = (subID*16 + rmBase)*80 + (rn>>1)*4
	a.VLshrrevB32(vT0+3, rdna4.SImm(1), vT0+0)
	a.VLshlrevB32(vT0+3, rdna4.SImm(2), vT0+3)
	a.VMadU32U24Lit(vSmURdBase, rdna4.VReg(vRiBase), uint32(strideB), rdna4.VReg(vT0+3))

	// sColLoc = subN*16 + rnLane; vSmSWrBase = (subK*16 + rmBase)*80 + (sColLoc>>1)*4
	a.SLshlB32(sTmp0, sSubN, rdna4.SImm(4))
	a.VAddNcU32(vT0+3, sTmp0, vT0+0) // sColLoc
	a.VLshrrevB32(vT0+4, rdna4.SImm(1), vT0+3)
	a.VLshlrevB32(vT0+4, rdna4.SImm(2), vT0+4) // sColPair * 4
	a.SLshlB32(sTmp0, sSubK, rdna4.SImm(4))
	a.VAddNcU32(vT0+5, sTmp0, vT0+2) // subK*16 + rmBase
	a.VMadU32U24Lit(vSmSWrBase, rdna4.VReg(vT0+5), uint32(strideB), rdna4.VReg(vT0+4))

	// vStateOff = (subK*16 + rmBase)*512 + sColLoc*4
	a.VLshlrevB32(vT0+3, rdna4.SImm(2), vT0+3) // sColLoc * 4
	a.VLshlAddU32(vStateOff, rdna4.VReg(vT0+5), rdna4.SImm(9), rdna4.VReg(vT0+3))

	// uRow0 = lid >> 2, uColB = (lid & 3) * 16
	a.VLshrrevB32(vURow0, rdna4.SImm(2), vLid)
	a.VAndB32(vT0+3, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT0+3, rdna4.SImm(4), vT0+3) // uColB
	a.VMadU32U24Lit(vSmWrRow, rdna4.VReg(vURow0), uint32(strideB), rdna4.VReg(vT0+3))

	// vWOff0 = uRow0*256 + uColB, vWOff1 = vWOff0 + 8192
	a.VLshlAddU32(vWOff0, rdna4.VReg(vURow0), rdna4.SImm(8), rdna4.VReg(vT0+3))
	a.VAddNcU32Lit(vWOff1, 8192, vWOff0)
	// vUOff0 = vWOff0 + vBlk*64, vUOff1 = vUOff0 + 8192
	a.SLshlB32(sTmp0, sVBlk, rdna4.SImm(6))
	a.VAddNcU32(vUOff0, sTmp0, vWOff0)
	a.VAddNcU32Lit(vUOff1, 8192, vUOff0)

	// =========================================================================
	// 0. Load initial F32 state S[h] ONCE into vRegS[0..31] (4x SClause(7)!)
	// =========================================================================
	a.SMovB32(sPtrLo, sStLo)
	a.SMovB32(sPtrHi, sStHi)
	for ks := range uint32(4) {
		if ks > 0 {
			a.SAddCoU32Lit(sPtrLo, sPtrLo, 16384)
			a.SAddCoCiU32(sPtrHi, sPtrHi, rdna4.SImm(0))
		}
		a.SClause(7)
		for e := range uint32(8) {
			a.GlobalLoadB32(vRegS+ks*8+e, vStateOff, sPtrLo, int32(e*512))
		}
	}
	a.SWaitLoadCnt(0)

	// =========================================================================
	// Chunk Loop: c = 0 .. NChunks-1
	// =========================================================================
	a.SMovB32(sChunkC, rdna4.SImm(0))
	a.SCmpLtU32(sChunkC, sNChunks)
	a.SCBranchSCC0("done_chunks")

	a.Label("chunk_loop")
	a.SLshlB32(sT0, sChunkC, rdna4.SImm(6)) // c * 64
	// hcIdx = c * 48 + h
	a.SMulI32Lit(sTmp0, sChunkC, 48)
	a.SAddCoU32(sTmp0, sTmp0, sH)
	// chunkBaseB = hcIdx << 14 (64-bit!)
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(14))
	a.SLshrB32(sSaveExec, sTmp0, rdna4.SImm(18))
	a.SAddCoU32(sChunkWAddrLo, sWLo, sTmp1)
	a.SAddCoCiU32(sChunkWAddrHi, sWHi, sSaveExec)
	a.SAddCoU32(sChunkUAddrLo, sULo, sTmp1)
	a.SAddCoCiU32(sChunkUAddrHi, sUHi, sSaveExec)
	// sHistBaseB = hcIdx << 15 (64-bit!)
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(15))
	a.SLshrB32(sSaveExec, sTmp0, rdna4.SImm(17))
	a.SAddCoU32(sChunkSHLo, sSHLo, sTmp1)
	a.SAddCoCiU32(sChunkSHHi, sSHHi, sSaveExec)

	// 1. Issue U_tilde (2x GlobalLoadB128NT, unique per vBlk!) & G (waves 0..1) BEFORE staging vRegS -> smemS!
	a.SClause(1)
	a.GlobalLoadB128Ex(vPref0, vUOff0, sChunkUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPref1, vUOff1, sChunkUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SCmpLtU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_load_g")
	a.VAddNcU32(vT0+0, sT0, vLid)
	a.VCmpGtU32(sT, vT0+0)
	a.VCndMaskB32E64(vT0+0, sTM1, rdna4.VReg(vT0+0), rdna4.RegVccLo)
	a.VMadU32U24Lit(vT0+0, rdna4.VReg(vT0+0), 48, sH)
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vT0+0)
	a.GlobalLoadB32(vT0+7, vT0+0, sGLo, 0)
	a.Label("skip_load_g")

	// Stage vRegS[0..31] -> smemS with hoisted SAndSaveExecB32 + SClause(7) (4 toggles vs 32!)
	for ks := range uint32(4) {
		for e := range uint32(8) {
			a.VMovB32(vT0+0, rdna4.VReg(vRegS+ks*8+e))
			gdnEmitClampF16(a, vT0+0, sFNegMaxF16, sFPosMaxF16)
			a.VMovB32DPP(vT0+1, vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vT0+2, rdna4.VReg(vT0+0))
			a.VCvtF16F32E64(vT0+3, rdna4.VReg(vT0+1))
			a.VPackB32F16(vWS0+e, rdna4.VReg(vT0+2), rdna4.VReg(vT0+3))
		}
		a.SAndSaveExecB32(sSaveExec, sEvenMask)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSStoreB32(vSmSWrBase, vWS0+e, ldsS+uint16(ks*32+e)*strideB)
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// Commit U_tilde & G to LDS
	a.SWaitLoadCnt(0)
	a.SClause(1)
	a.DSStoreB128(vSmWrRow, vPref0, ldsU)
	a.DSStoreB128(vSmWrRow, vPref1, ldsU+32*strideB)
	a.SCmpLtU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_store_g")
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT0+0, vT0+7, ldsG)
	a.Label("skip_store_g")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Save S_c to StateHistAddr (4x DSLoadB128 -> 4x GlobalStoreB128NT)
	// AND overlap W strip 0 GlobalLoadB128 prefetch!
	a.SClause(3)
	a.DSLoadB128(vA0, vSmWrRow, ldsS+0*strideB)
	a.DSLoadB128(vB0, vSmWrRow, ldsS+32*strideB)
	a.DSLoadB128(vB1, vSmWrRow, ldsS+64*strideB)
	a.DSLoadB128(vT0+0, vSmWrRow, ldsS+96*strideB)
	a.SClause(1)
	a.GlobalLoadB128(vPref0, vWOff0, sChunkWAddrLo, 0)
	a.GlobalLoadB128(vPref1, vWOff1, sChunkWAddrLo, 0)
	a.SWaitDSCnt(0)

	a.SClause(1)
	a.GlobalStoreB128Ex(vUOff0, vA0, sChunkSHLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(vUOff1, vB0, sChunkSHLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SAddCoU32Lit(sPtrLo, sChunkSHLo, 16384)
	a.SAddCoCiU32(sPtrHi, sChunkSHHi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalStoreB128Ex(vUOff0, vB1, sPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(vUOff1, vT0+0, sPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)

	// =========================================================================
	// 2. WS = W_c @ S_c (4 ks strips, pipelined W prefetch + zero-stall transposed S_c!)
	// =========================================================================
	for r := range uint32(16) {
		a.VMovB32(vWS0+r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	a.SClause(1)
	a.DSStoreB128(vSmWrRow, vPref0, ldsWK)
	a.DSStoreB128(vSmWrRow, vPref1, ldsWK+32*strideB)
	a.SWaitDSCnt(0)
	a.SBarrier()

	for ks := range uint32(4) {
		if ks+1 < 4 {
			a.SClause(1)
			a.GlobalLoadB128(vPref0, vWOff0, sChunkWAddrLo, int32((ks+1)*64))
			a.GlobalLoadB128(vPref1, vWOff1, sChunkWAddrLo, int32((ks+1)*64))
		}
		for kk := range uint32(2) {
			sTile := ldsS + uint16(ks*32+kk*16)*strideB
			// 9 LDS loads in ONE SClause(8) + ONE SWaitDSCnt(0)!
			a.SClause(8)
			a.DSLoadB128(vA0, vSmRdA, ldsWK+uint16(kk*32))
			gdnEmitLoadTransposedF16Issues(a, vB0, vSmTrans, sTile, strideB)
			gdnEmitLoadTransposedF16Issues(a, vB1, vSmTrans, sTile+32, strideB)
			a.SWaitDSCnt(0)
			if kk == 1 && ks+1 < 4 {
				a.SBarrierSignal()
			}
			gdnEmitTransposeF16InReg(a, vB0, vT0+0, vPermMask)
			gdnEmitTransposeF16InReg(a, vB1, vT0+4, vPermMask)
			a.VWmmaF16F32(vWS0, vA0, vB0, vWS0)
			a.VWmmaF16F32(vWS1, vA0, vB1, vWS1)
		}
		if ks+1 < 4 {
			a.SBarrierWait()
			a.SWaitLoadCnt(0)
			a.SClause(1)
			a.DSStoreB128(vSmWrRow, vPref0, ldsWK)
			a.DSStoreB128(vSmWrRow, vPref1, ldsWK+32*strideB)
			a.SWaitDSCnt(0)
			a.SBarrier()
		}
	}

	// =========================================================================
	// 2b. U_c = U_tilde - WS (batched SClause(7) DSLoadB32!) + kDec[0..63] + K offsets
	// =========================================================================
	// Load gEnd = smemG[63] & compute decEnd = exp(gEnd) (uniform across WG!)
	a.VMovB32(vT0+0, rdna4.SImm(0))
	a.DSLoadB32(vT0+1, vT0+0, ldsG+63*4)
	a.SWaitDSCnt(0)
	a.VReadLaneB32(sGEnd, vT0+1, rdna4.SImm(0))
	a.VMulF32(vT0+1, sFLog2E, vT0+1)
	a.VExpF32(vT0+1, rdna4.VReg(vT0+1))
	a.VReadLaneB32(sDecEnd, vT0+1, rdna4.SImm(0))

	// Precompute vKOff0, vKOff1 for Phase 3 K loads (uColB = vWOff0 & 63)
	a.VAndB32(vT0+5, rdna4.SImm(63), vWOff0) // uColB
	a.VAddNcU32(vT0+6, sT0, vURow0)
	a.VCmpGtU32(sT, vT0+6)
	a.VCndMaskB32E64(vT0+6, rdna4.SImm(0), rdna4.VReg(vT0+6), rdna4.RegVccLo)
	a.VMulLoU32Lit(vKOff0, rdna4.VReg(vT0+6), 20480)
	a.VAddNcU32(vKOff0, rdna4.VReg(vKOff0), vT0+5)

	a.VAddNcU32(vT0+6, rdna4.SImm(32), vURow0)
	a.VAddNcU32(vT0+6, sT0, vT0+6)
	a.VCmpGtU32(sT, vT0+6)
	a.VCndMaskB32E64(vT0+6, rdna4.SImm(0), rdna4.VReg(vT0+6), rdna4.RegVccLo)
	a.VMulLoU32Lit(vKOff1, rdna4.VReg(vT0+6), 20480)
	a.VAddNcU32(vKOff1, rdna4.VReg(vKOff1), vT0+5)

	// Start prefetching K strip 0 right now (overlaps with U_c subtraction & kDec!)
	a.SClause(1)
	a.GlobalLoadB128(vPref0, vKOff0, sQKVHeadLo, 0)
	a.GlobalLoadB128(vPref1, vKOff1, sQKVHeadLo, 0)

	// Update U_c in smemU (nt = 0, 1) with hoisted SAndSaveExecB32(sEvenMask) + SClause(7) (2 toggles vs 16!)
	for nt := range uint32(2) {
		ntOff := ldsU + uint16(nt*32)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSLoadB32(vT0+e, vSmURdBase, ntOff+uint16(e)*strideB)
		}
		a.SWaitDSCnt(0)
		for e := range uint32(8) {
			a.VLshrrevB32(vA0+0, rdna4.SImm(16), vT0+e)
			a.VCndMaskB32E64(vA0+0, rdna4.VReg(vT0+e), rdna4.VReg(vA0+0), sOddMask)
			a.VCvtF32F16E64(vA0+0, rdna4.VReg(vA0+0), false) // uOld
			a.VSubF32(vA0+0, rdna4.VReg(vA0+0), vWS0+nt*8+e)
			gdnEmitClampF16(a, vA0+0, sFNegMaxF16, sFPosMaxF16)

			// Zero if t0 + ri >= T
			a.VAddNcU32(vA0+1, rdna4.SImm(e), vRiBase)
			a.VAddNcU32(vA0+1, sT0, vA0+1)
			a.VCmpGtU32(sT, vA0+1)
			a.VCndMaskB32E64(vA0+0, rdna4.SImm(0), rdna4.VReg(vA0+0), rdna4.RegVccLo)

			a.VMovB32DPP(vA0+1, vA0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vA0+2, rdna4.VReg(vA0+0))
			a.VCvtF16F32E64(vA0+3, rdna4.VReg(vA0+1))
			a.VPackB32F16(vWS0+nt*8+e, rdna4.VReg(vA0+2), rdna4.VReg(vA0+3))
		}
		a.SAndSaveExecB32(sSaveExec, sEvenMask)
		a.SClause(7)
		for e := range uint32(8) {
			a.DSStoreB32(vSmURdBase, vWS0+nt*8+e, ntOff+uint16(e)*strideB)
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// Compute kDec[0..63] = (t0+lid < T) ? exp(gEnd - G[lid]) : 0 (uniform branch subID < 2!)
	a.SCmpLtU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_kdec")
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vLid)
	a.DSLoadB32(vT0+1, vT0+0, ldsG)
	a.VAddNcU32(vT0+2, sT0, vLid)
	a.SWaitDSCnt(0)
	a.VSubF32(vT0+1, sGEnd, vT0+1)
	a.VMulF32(vT0+1, sFLog2E, vT0+1)
	a.VExpF32(vT0+1, rdna4.VReg(vT0+1))
	a.VCmpGtU32(sT, vT0+2)
	a.VCndMaskB32E64(vT0+1, rdna4.SImm(0), rdna4.VReg(vT0+1), rdna4.RegVccLo)
	a.DSStoreB32(vT0+0, vT0+1, ldsG+64*4)
	a.Label("skip_kdec")

	a.SWaitDSCnt(0)
	a.SBarrier()

	// Write U_c -> uAddr (2x DSLoadB128 -> 2x GlobalStoreB128NT) + load vKDec0, vKDec1!
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vURow0)
	a.SClause(3)
	a.DSLoadB128(vA0, vSmWrRow, ldsU)
	a.DSLoadB128(vB0, vSmWrRow, ldsU+32*strideB)
	a.DSLoadB32(vKDec0, vT0+0, ldsG+64*4)
	a.DSLoadB32(vKDec1, vT0+0, ldsG+96*4)
	a.SWaitDSCnt(0)
	a.SClause(1)
	a.GlobalStoreB128Ex(vUOff0, vA0, sChunkUAddrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.GlobalStoreB128Ex(vUOff1, vB0, sChunkUAddrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)

	// =========================================================================
	// 3. S_{c+1} = exp(G_end)*S_c + K_dec^T @ U_c (4 ks strips, ping-pong transposed WMMA!)
	// =========================================================================
	// Scale 2x4 u32 (16 FP16) in vPref0/vPref1 by vKDec0/vKDec1 (horizontally interleaved across wi=0..3!), clampF16, pack RNE FP16 -> 2x DSStoreB128!
	emitCommitK := func() {
		for _, pair := range [2]struct {
			vSrc, vDec uint32
		}{
			{vPref0, vKDec0},
			{vPref1, vKDec1},
		} {
			for wi := range uint32(4) {
				a.VCvtF32F16E64(vT0+wi*2+0, rdna4.VReg(pair.vSrc+wi), false)
				a.VCvtF32F16E64(vT0+wi*2+1, rdna4.VReg(pair.vSrc+wi), true)
			}
			for wi := range uint32(4) {
				a.VMulF32(vT0+wi*2+0, rdna4.VReg(vT0+wi*2+0), pair.vDec)
				a.VMulF32(vT0+wi*2+1, rdna4.VReg(vT0+wi*2+1), pair.vDec)
			}
			for wi := range uint32(4) {
				gdnEmitClampF16(a, vT0+wi*2+0, sFNegMaxF16, sFPosMaxF16)
				gdnEmitClampF16(a, vT0+wi*2+1, sFNegMaxF16, sFPosMaxF16)
			}
			for wi := range uint32(4) {
				a.VCvtF16F32E64(vT0+wi*2+0, rdna4.VReg(vT0+wi*2+0))
				a.VCvtF16F32E64(vT0+wi*2+1, rdna4.VReg(vT0+wi*2+1))
			}
			for wi := range uint32(4) {
				a.VPackB32F16(pair.vSrc+wi, rdna4.VReg(vT0+wi*2+0), rdna4.VReg(vT0+wi*2+1))
			}
		}
		a.SClause(1)
		a.DSStoreB128(vSmWrRow, vPref0, ldsWK)
		a.DSStoreB128(vSmWrRow, vPref1, ldsWK+32*strideB)
	}

	a.SWaitLoadCnt(0)
	emitCommitK()
	a.SWaitDSCnt(0)
	a.SBarrier()

	for ks := range uint32(4) {
		if ks+1 < 4 {
			a.SClause(1)
			a.GlobalLoadB128(vPref0, vKOff0, sQKVHeadLo, int32((ks+1)*64))
			a.GlobalLoadB128(vPref1, vKOff1, sQKVHeadLo, int32((ks+1)*64))
		}
		for e := range uint32(8) {
			a.VMovB32(vDS+e, rdna4.SImm(0))
		}
		// Preload ts=0 into (vA0, vB0), then ping-pong with (vA1p, vB1p) across ts=0..3!
		a.SClause(7)
		gdnEmitLoadTransposedF16Issues(a, vA0, vSmTransA, ldsWK, strideB)
		gdnEmitLoadTransposedF16Issues(a, vB0, vSmTransB, ldsU, strideB)
		a.SWaitDSCnt(0)
		for ts := range uint32(4) {
			curA, curB := uint32(vA0), uint32(vB0)
			nxtA, nxtB := uint32(vA1p), uint32(vB1p)
			if ts&1 == 1 {
				curA, curB, nxtA, nxtB = vA1p, vB1p, vA0, vB0
			}
			if ts < 3 {
				nxtOff := uint16((ts+1)*16) * strideB
				a.SClause(7)
				gdnEmitLoadTransposedF16Issues(a, nxtA, vSmTransA, ldsWK+nxtOff, strideB)
				gdnEmitLoadTransposedF16Issues(a, nxtB, vSmTransB, ldsU+nxtOff, strideB)
			} else {
				a.SBarrierSignal()
			}
			gdnEmitTransposeF16InReg(a, curA, vT0+0, vPermMask)
			gdnEmitTransposeF16InReg(a, curB, vT0+4, vPermMask)
			a.VWmmaF16F32(vDS, curA, curB, vDS)
			if ts < 3 {
				a.SWaitDSCnt(0)
			}
		}
		// regS[ks][e] = fma(regS[ks][e], decEnd, dS[e])
		for e := range uint32(8) {
			a.VFmaF32(vRegS+ks*8+e, rdna4.VReg(vRegS+ks*8+e), sDecEnd, rdna4.VReg(vDS+e))
		}
		a.SBarrierWait()
		if ks+1 < 4 {
			a.SWaitLoadCnt(0)
			emitCommitK()
			a.SWaitDSCnt(0)
			a.SBarrier()
		}
	}

	a.SAddCoU32(sChunkC, sChunkC, rdna4.SImm(1))
	a.SCmpLtU32(sChunkC, sNChunks)
	a.SCBranchSCC1("chunk_loop")

	// =========================================================================
	// 4. Store final F32 state S[h] ONCE (4x SClause(7)!)
	// =========================================================================
	a.Label("done_chunks")
	a.SMovB32(sPtrLo, sStLo)
	a.SMovB32(sPtrHi, sStHi)
	for ks := range uint32(4) {
		if ks > 0 {
			a.SAddCoU32Lit(sPtrLo, sPtrLo, 16384)
			a.SAddCoCiU32(sPtrHi, sPtrHi, rdna4.SImm(0))
		}
		a.SClause(7)
		for e := range uint32(8) {
			a.GlobalStoreB32(vStateOff, vRegS+ks*8+e, sPtrLo, int32(e*512))
		}
	}
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNChunkStateF16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          "GDNChunkStateF16",
		VGPRCount:     96,
		SGPRCount:     48,
		LDSBytes:      ldsBytes,
		KernargSize:   104,
		MaxWGSize:     localX,
		EnableWGIdY:   true,
		WGPModeZero:   false,
		Code:          words,
		KernargFields: gdnChunkKernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GDNChunkStateF16): %v", err))
	}
	return spec
}
