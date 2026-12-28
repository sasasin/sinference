package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildGDNChunkOutNormS8RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Stage 3 of Chunkwise Parallel WY GDN fusing 2 adjacent V-heads + per-256 S8 quantize.
// Grid = (24, NChunks, 1), localX = 256 (8 Wave32s). Uses GDNChunkPushConst (104 B).
//
// Key optimizations vs IR (263.4 ms, 47.6 KB code, 192 VGPRs!):
//   - Drops VGPRs 192 -> 104 (14 waves/SIMD vs 8!) by accumulating O_intra directly onto O_inter*expG.
//   - Eliminates ALL 768 serialized DSLoadU16+SWaitDSCnt(0) stalls per WG via batched 4x DSLoadB32 +
//     in-register 2x2 FP16 DPPQuadPerm + VPermB32 transpose with B ping-pong across nt=0..3!
//   - 100% 16-B-aligned LDS (32,256 B <= 32,768 B): DSStoreB128/DSLoadB128 & branchless S8 flush!
//   - Shrinks code ~5x (~9 KB vs 47.6 KB), exact IEEE NR invRMS & invSc + IR-matching VRcpF32 Sigmoid.
func BuildGDNChunkOutNormS8RawSpec() rdna4.KernelSpec {
	const (
		localX    uint32 = 256
		stride80  uint16 = 80  // Q_32 / K_32 in Step 2 (64 * 80 = 5,120 B)
		stride144 uint16 = 144 // M_intra in Step 2b/4 (64 * 144 = 9,216 B)
		stride272 uint16 = 272 // S_c / U_c 16-row strip in Step 3/4 (16 * 272 = 4,352 B)
		strideQ16 uint16 = 32  // Q_16 in Step 3 (64 * 32 = 2,048 B)

		ldsH0    uint16 = 0                 // 64 * 256 = 16,384 B (H0 FP16, reused for H1 S8 64*128)
		ldsM     uint16 = 16384             // 64 * 144 =  9,216 B (Q_32 / M_intra / H0 S8 64*128)
		ldsB     uint16 = 25600             // Step 2: K_32 (5,120 B -> 30,720); Step 3/4: S/U (4,352 B -> 29,952); Step 5: red (512 B)
		ldsQ16   uint16 = 25600 + 16*272    // 29,952 (Step 3 only: 64 * 32 = 2,048 B -> 32,000)
		ldsG     uint16 = 32000             // 64 * 4 = 256 B -> 32,256 B
		ldsBytes uint32 = uint32(ldsG) + 256 // 32,256 B <= 32,768 B (2 WGs/WGP!)
	)

	// SGPR layout (all SLoadB128 4-SGPR aligned!)
	const (
		sWgX                 = 2
		sChunkC              = 3
		sQKVLo, sQKVHi       = 4, 5   // 0x00
		sGLo, sGHi           = 6, 7   // 0x08
		sOutScLo, sOutScHi   = 8, 9   // 0x10
		sOutS8Lo, sOutS8Hi   = 10, 11 // 0x28 (WAddr)
		sULo, sUHi           = 12, 13 // 0x30
		sSHLo, sSHHi         = 14, 15 // 0x40
		sZLo, sZHi           = 16, 17 // 0x48
		sNWLo, sNWHi         = 18, 19 // 0x50
		sT                   = 20     // 0x58
		sSubID               = 21     // 0..7
		sWaveR               = 22     // 0..3
		sWaveV               = 23     // 0..1
		sT0                  = 24     // c * 64
		sTM1                 = 25     // T - 1
		sHi                  = 26     // 0 or 1
		sH                   = 27     // wgX*2 + hi
		sGIdx                = 28     // h & 15
		sQHeadLo, sQHeadHi   = 30, 31
		sKHeadLo, sKHeadHi   = 32, 33
		sChunkULo, sChunkUHi = 34, 35
		sChunkSHLo, sChunkSHHi = 36, 37
		sPtrLo, sPtrHi       = 38, 39
		sTmp0                = 40
		sTmp1                = 41
		sSaveExec            = 42
		sSaveExec2           = 43
		sFLog2E              = 44
		sFNegLog2E           = 45
		sFPosMaxF16          = 46
		sFNegMaxF16          = 47
		sFNeg1000            = 48
		sFInvSqrt128         = 49
		sFInv128             = 50
		sFEps                = 51
		sF127                = 52
		sFNeg127             = 53
		sFInv127             = 54
		sFTiny               = 55
		sEvenMask            = 56 // 0x55555555
		sOddMask             = 57 // 0xAAAAAAAA
		sPackMask            = 58 // 0x11111111
		sRowLeadMask         = 59 // 0x00010001
		sStrip               = 60
		sPermX4Lo            = 61
		sPermX4Hi            = 62
		sPermX8Lo            = 63
		sPermX8Hi            = 64
	)

	// VGPR layout (104 VGPRs -> 14 waves/SIMD vs 8 in 192-VGPR IR!):
	const (
		vO           = 0  // 0..31 (4 x 8 F32; reused as vQK0=0..7, vQK1=8..15 in Step 2!)
		vNW          = 32 // 32..35 (4 F32 normW)
		vA0          = 36 // 36..39
		vB0          = 40 // 40..43
		vB1          = 44 // 44..47
		vPref0       = 48 // 48..51
		vPref1       = 52 // 52..55
		vInvSc       = 56 // 56..63 (8 F32 invSc in hi==1)
		vLid         = 64
		vPermMask    = 65
		vXor4        = 66
		vXor8        = 67
		vKfSm80      = 68 // kfRow*80 + kfColB
		vKfTok20480  = 69 // kfTiSafe*20480 + kfColB
		vKfOkMask    = 70 // 0xFFFFFFFF if kfTi < T else 0
		vQ16Sm32     = 71 // kfRow*32 + kfColV4*8
		vQ16Tok20480 = 72 // kfTiSafe*20480 + kfColV4*8
		vSuSm272     = 73 // suRow*272 + suColB
		vSuGlobOff   = 74 // suRow*256 + suColB
		vSmRdQ80     = 75 // (waveR*16 + rn)*80 + halfK*16
		vSmRdK80     = 76 // (waveV*32 + rn)*80 + halfK*16
		vSmRdQ16     = 77 // (waveR*16 + rn)*32 + halfK*16
		vSmRdM       = 78 // (waveR*16 + rn)*144 + halfK*16
		vSmTrans272  = 79 // (halfK*8 + (rn&1))*272 + (rn&14)*2 + waveV*128
		vRiBase      = 80 // waveR*16 + rmBase
		vSmMWrBase   = 81 // vRiBase*144 + ((waveV*32 + rn)>>1)*4
		vSmH0Base    = 82 // vRiBase*256 + ((waveV*64 + rn)>>1)*4
		vSmS8Base    = 83 // vRiBase*128 + ((waveV*64 + rn)>>2)*4
		vRnLane      = 84 // rn (0..15)
		vJBase       = 85 // waveV*32 + rn
		vDOffB       = 86 // (waveV*64 + rn)*4 (Z byte offset within head)
		vFlushLds    = 87 // (suColV4<8 ? ldsM : ldsH0) + suRow*128 + (suColV4&7)*16
		vT0          = 88 // 88..103 (16 scratch VGPRs)
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(sWgX, rdna4.RegTTmp9)
	a.SMovB32(sChunkC, rdna4.RegTTmp7)

	// Load needed kernargs
	a.SLoadB128(sQKVLo, 0, 0x00) // QKV, G
	a.SLoadB64(sOutScLo, 0, 0x10)
	a.SLoadB64(sOutS8Lo, 0, 0x28)
	a.SLoadB64(sULo, 0, 0x30)
	a.SLoadB64(sSHLo, 0, 0x40)
	a.SLoadB64(sZLo, 0, 0x48)
	a.SLoadB64(sNWLo, 0, 0x50)
	a.SLoadB32(sT, 0, 0x58)
	a.SWaitKMCnt(0)

	// Uniform wave IDs & constants
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.SLshrB32(sWaveR, sSubID, rdna4.SImm(1))
	a.SAndB32(sWaveV, sSubID, rdna4.SImm(1))
	a.SLshlB32(sT0, sChunkC, rdna4.SImm(6))
	a.SSubCoU32(sTM1, sT, rdna4.SImm(1))

	a.SMovB32Lit(sFLog2E, math.Float32bits(float32(math.Log2E)))
	a.SMovB32Lit(sFNegLog2E, math.Float32bits(float32(-math.Log2E)))
	a.SMovB32Lit(sFPosMaxF16, math.Float32bits(float32(65504.0)))
	a.SMovB32Lit(sFNegMaxF16, math.Float32bits(float32(-65504.0)))
	a.SMovB32Lit(sFNeg1000, math.Float32bits(float32(-1000.0)))
	a.SMovB32Lit(sFInvSqrt128, math.Float32bits(float32(1.0/math.Sqrt(128.0))))
	a.SMovB32Lit(sFInv128, math.Float32bits(float32(1.0/128.0)))
	a.SMovB32Lit(sFEps, math.Float32bits(float32(1e-6)))
	a.SMovB32Lit(sF127, 0x42FE0000)
	a.SMovB32Lit(sFNeg127, 0xC2FE0000)
	a.SMovB32Lit(sFInv127, math.Float32bits(float32(1.0/127.0)))
	a.SMovB32Lit(sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(sEvenMask, 0x55555555)
	a.SMovB32Lit(sOddMask, 0xAAAAAAAA)
	a.SMovB32Lit(sPackMask, 0x11111111)
	a.SMovB32Lit(sRowLeadMask, 0x00010001)
	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)

	// Lane coordinates & invariants
	a.VAndB32(vT0+0, rdna4.SImm(31), vLid) // lane (0..31)
	a.VXorB32(vXor4, rdna4.SImm(4), vT0+0)
	a.VLshlrevB32(vXor4, rdna4.SImm(2), vXor4)
	a.VXorB32(vXor8, rdna4.SImm(8), vT0+0)
	a.VLshlrevB32(vXor8, rdna4.SImm(2), vXor8)

	a.VAndB32(vRnLane, rdna4.SImm(15), vT0+0) // rnLane (0..15)
	a.VLshrrevB32(vT0+1, rdna4.SImm(4), vT0+0) // halfK (0 or 1)
	a.VLshlrevB32(vT0+2, rdna4.SImm(3), vT0+1) // rmBase (0 or 8)

	// vPermMask
	a.VMovB32Lit(vT0+3, 0x05040100)
	a.VMovB32Lit(vT0+4, 0x03020706)
	a.VCndMaskB32E64(vPermMask, rdna4.VReg(vT0+3), rdna4.VReg(vT0+4), sOddMask)

	// Load normW[waveV*64 + nt*16 + rnLane] ONCE!
	a.SLshlB32(sTmp0, sWaveV, rdna4.SImm(6)) // waveV * 64
	a.VAddNcU32(vT0+3, sTmp0, vRnLane)       // d0
	a.VLshlrevB32(vDOffB, rdna4.SImm(2), vT0+3)
	a.SClause(3)
	for nt := uint32(0); nt < 4; nt++ {
		a.GlobalLoadB32(vNW+nt, vDOffB, sNWLo, int32(nt*64))
	}

	// vRiBase = waveR*16 + rmBase
	a.SLshlB32(sTmp0, sWaveR, rdna4.SImm(4))
	a.VAddNcU32(vRiBase, sTmp0, vT0+2)

	// vSmRdQ80, vSmRdQ16, vSmRdM
	a.VAddNcU32(vT0+4, sTmp0, vRnLane)         // waveR*16 + rn
	a.VLshlrevB32(vT0+5, rdna4.SImm(4), vT0+1) // halfK * 16
	a.VMadU32U24Lit(vSmRdQ80, rdna4.VReg(vT0+4), uint32(stride80), rdna4.VReg(vT0+5))
	a.VMadU32U24Lit(vSmRdQ16, rdna4.VReg(vT0+4), uint32(strideQ16), rdna4.VReg(vT0+5))
	a.VMadU32U24Lit(vSmRdM, rdna4.VReg(vT0+4), uint32(stride144), rdna4.VReg(vT0+5))

	// vJBase = waveV*32 + rn; vSmRdK80 = (waveV*32 + rn)*80 + halfK*16
	a.SLshlB32(sTmp0, sWaveV, rdna4.SImm(5))
	a.VAddNcU32(vJBase, sTmp0, vRnLane)
	a.VMadU32U24Lit(vSmRdK80, rdna4.VReg(vJBase), uint32(stride80), rdna4.VReg(vT0+5))

	// vSmMWrBase = vRiBase*144 + (vJBase>>1)*4
	a.VLshrrevB32(vT0+4, rdna4.SImm(1), vJBase)
	a.VLshlrevB32(vT0+4, rdna4.SImm(2), vT0+4)
	a.VMadU32U24Lit(vSmMWrBase, rdna4.VReg(vRiBase), uint32(stride144), rdna4.VReg(vT0+4))

	// vSmH0Base = vRiBase*256 + (d0>>1)*4; vSmS8Base = vRiBase*128 + (d0>>2)*4
	a.VLshrrevB32(vT0+4, rdna4.SImm(1), vT0+3)
	a.VLshlrevB32(vT0+4, rdna4.SImm(2), vT0+4)
	a.VLshlAddU32(vSmH0Base, rdna4.VReg(vRiBase), rdna4.SImm(8), rdna4.VReg(vT0+4))
	a.VLshrrevB32(vT0+4, rdna4.SImm(2), vT0+3)
	a.VLshlrevB32(vT0+4, rdna4.SImm(2), vT0+4)
	a.VLshlAddU32(vSmS8Base, rdna4.VReg(vRiBase), rdna4.SImm(7), rdna4.VReg(vT0+4))

	// vSmTrans272 = (halfK*8 + (rn&1))*272 + (rn&14)*2 + waveV*128
	a.VAndB32(vT0+4, rdna4.SImm(1), vRnLane)
	a.VAddNcU32(vT0+4, rdna4.VReg(vT0+2), vT0+4)
	a.VAndB32(vT0+5, rdna4.SImm(14), vRnLane)
	a.VLshlrevB32(vT0+5, rdna4.SImm(1), vT0+5)
	a.VMadU32U24Lit(vSmTrans272, rdna4.VReg(vT0+4), uint32(stride272), rdna4.VReg(vT0+5))
	a.SLshlB32(sTmp0, sWaveV, rdna4.SImm(7)) // waveV * 128
	a.VAddNcU32(vSmTrans272, sTmp0, vSmTrans272)

	// kfRow = lid >> 2 (0..63), kfColV4 = lid & 3 (0..3)
	a.VLshrrevB32(vT0+4, rdna4.SImm(2), vLid)
	a.VAndB32(vT0+5, rdna4.SImm(3), vLid)
	a.VLshlrevB32(vT0+6, rdna4.SImm(4), vT0+5) // kfColB (0,16,32,48)
	a.VMadU32U24Lit(vKfSm80, rdna4.VReg(vT0+4), uint32(stride80), rdna4.VReg(vT0+6))

	a.VLshlrevB32(vT0+7, rdna4.SImm(3), vT0+5) // kfColV4 * 8 B
	a.VLshlAddU32(vQ16Sm32, rdna4.VReg(vT0+4), rdna4.SImm(5), rdna4.VReg(vT0+7))

	a.VAddNcU32(vT0+8, sT0, vT0+4) // kfTi
	a.VCmpGtU32(sT, vT0+8)
	a.VCndMaskB32E64(vKfOkMask, rdna4.SImm(0), rdna4.SNeg(-1), rdna4.RegVccLo)
	a.VAndB32(vT0+8, rdna4.VReg(vKfOkMask), vT0+8)
	a.VMulLoU32Lit(vT0+8, rdna4.VReg(vT0+8), 20480) // kfTiSafe * 20480 B
	a.VAddNcU32(vKfTok20480, rdna4.VReg(vT0+8), vT0+6)
	a.VAddNcU32(vQ16Tok20480, rdna4.VReg(vT0+8), vT0+7)

	// suRow = lid >> 4 (0..15), suColV4 = lid & 15 (0..15)
	a.VLshrrevB32(vT0+4, rdna4.SImm(4), vLid)
	a.VAndB32(vT0+5, rdna4.SImm(15), vLid)
	a.VLshlrevB32(vT0+6, rdna4.SImm(4), vT0+5) // suColB (0..240)
	a.VMadU32U24Lit(vSuSm272, rdna4.VReg(vT0+4), uint32(stride272), rdna4.VReg(vT0+6))
	a.VLshlAddU32(vSuGlobOff, rdna4.VReg(vT0+4), rdna4.SImm(8), rdna4.VReg(vT0+6))

	// Branchless S8 flush LDS base: (suColV4 < 8 ? ldsM : ldsH0) + suRow*128 + (suColV4&7)*16
	a.VAndB32(vT0+7, rdna4.SImm(7), vT0+5)
	a.VLshlrevB32(vT0+7, rdna4.SImm(4), vT0+7)
	a.VLshlAddU32(vFlushLds, rdna4.VReg(vT0+4), rdna4.SImm(7), rdna4.VReg(vT0+7))
	a.VCmpGtU32(rdna4.SImm(8), vT0+5) // suColV4 < 8
	a.VMovB32Lit(vT0+8, uint32(ldsM))
	a.VMovB32Lit(vT0+9, uint32(ldsH0))
	a.VCndMaskB32E64(vT0+8, rdna4.VReg(vT0+9), rdna4.VReg(vT0+8), rdna4.RegVccLo)
	a.VAddNcU32(vFlushLds, rdna4.VReg(vFlushLds), vT0+8)

	a.SWaitLoadCnt(0) // normW ready

	// Helper: transposed B ping-pong WMMA for 4 nt tiles against vA0
	emitTransposedB4 := func(doSplitBar bool) {
		for nt := uint32(0); nt < 4; nt++ {
			curB, nxtB := uint32(vB0), uint32(vB1)
			if nt&1 == 1 {
				curB, nxtB = vB1, vB0
			}
			if nt < 3 {
				a.SClause(3)
				gdnEmitLoadTransposedF16Issues(a, nxtB, vSmTrans272, ldsB+uint16((nt+1)*32), stride272)
			} else if doSplitBar {
				a.SBarrierSignal()
			}
			gdnEmitTransposeF16InReg(a, curB, vT0+0, vPermMask)
			a.VWmmaF16F32(vO+nt*8, vA0, curB, vO+nt*8)
			if nt < 3 {
				a.SWaitDSCnt(0)
			}
		}
		if doSplitBar {
			a.SBarrierWait()
		}
	}

	// =========================================================================
	// Outer 2-Head Loop: hi = 0, 1
	// =========================================================================
	a.SMovB32(sHi, rdna4.SImm(0))
	a.Label("head_loop")
	a.SLshlB32(sH, sWgX, rdna4.SImm(1))
	a.SAddCoU32(sH, sH, sHi)
	a.SAndB32(sGIdx, sH, rdna4.SImm(15))

	// sQHead = QKVAddr + gIdx*256; sKHead = sQHead + 4096
	a.SLshlB32(sTmp0, sGIdx, rdna4.SImm(8))
	a.SAddCoU32(sQHeadLo, sQKVLo, sTmp0)
	a.SAddCoCiU32(sQHeadHi, sQKVHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sKHeadLo, sQHeadLo, 4096)
	a.SAddCoCiU32(sKHeadHi, sQHeadHi, rdna4.SImm(0))

	// hcIdx = c*48 + h -> chunkU = U + (hcIdx << 14), chunkSH = SH + (hcIdx << 15)
	a.SMulI32Lit(sTmp0, sChunkC, 48)
	a.SAddCoU32(sTmp0, sTmp0, sH)
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(14))
	a.SLshrB32(sSaveExec, sTmp0, rdna4.SImm(18))
	a.SAddCoU32(sChunkULo, sULo, sTmp1)
	a.SAddCoCiU32(sChunkUHi, sUHi, sSaveExec)
	a.SLshlB32(sTmp1, sTmp0, rdna4.SImm(15))
	a.SLshrB32(sSaveExec, sTmp0, rdna4.SImm(17))
	a.SAddCoU32(sChunkSHLo, sSHLo, sTmp1)
	a.SAddCoCiU32(sChunkSHHi, sSHHi, sSaveExec)

	// 1. Load G[0..63] (waves 0..1) + preload Q_32(kh=0) & K_32(kh=0)
	a.SCmpLtU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_ld_g")
	a.VAddNcU32(vT0+0, sT0, vLid)
	a.VCmpGtU32(sT, vT0+0)
	a.VCndMaskB32E64(vT0+0, sTM1, rdna4.VReg(vT0+0), rdna4.RegVccLo)
	a.VMadU32U24Lit(vT0+0, rdna4.VReg(vT0+0), 48, sH)
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vT0+0)
	a.GlobalLoadB32(vT0+1, vT0+0, sGLo, 0)
	a.Label("skip_ld_g")

	a.SClause(1)
	a.GlobalLoadB128(vPref0, vKfTok20480, sQHeadLo, 0)
	a.GlobalLoadB128(vPref1, vKfTok20480, sKHeadLo, 0)

	// Zero vQK[0..15] (vO[0..15]) while loads fly
	for r := uint32(0); r < 16; r++ {
		a.VMovB32(vO+r, rdna4.SImm(0))
	}

	a.SWaitLoadCnt(0)
	for i := uint32(0); i < 4; i++ {
		a.VAndB32(vPref0+i, rdna4.VReg(vKfOkMask), vPref0+i)
		a.VAndB32(vPref1+i, rdna4.VReg(vKfOkMask), vPref1+i)
	}
	a.SClause(1)
	a.DSStoreB128(vKfSm80, vPref0, ldsM)
	a.DSStoreB128(vKfSm80, vPref1, ldsB)
	a.SCmpLtU32(sSubID, rdna4.SImm(2))
	a.SCBranchSCC0("skip_st_g")
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT0+0, vT0+1, ldsG)
	a.Label("skip_st_g")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 2. QK^T (4 strips of 32 FP16 = 64 B)
	emitQK := func(doSplitBar bool) {
		for ks := uint32(0); ks < 2; ks++ {
			off := uint16(ks * 32)
			a.SClause(2)
			a.DSLoadB128(vA0, vSmRdQ80, ldsM+off)
			a.DSLoadB128(vB0, vSmRdK80, ldsB+off)
			a.DSLoadB128(vB1, vSmRdK80, ldsB+16*stride80+off)
			a.SWaitDSCnt(0)
			if ks == 1 && doSplitBar {
				a.SBarrierSignal()
			}
			a.VWmmaF16F32(vO+0, vA0, vB0, vO+0)
			a.VWmmaF16F32(vO+8, vA0, vB1, vO+8)
		}
		if doSplitBar {
			a.SBarrierWait()
		}
	}

	for kh := uint32(1); kh < 4; kh++ {
		off := int32(kh * 64)
		a.SClause(1)
		a.GlobalLoadB128(vPref0, vKfTok20480, sQHeadLo, off)
		a.GlobalLoadB128(vPref1, vKfTok20480, sKHeadLo, off)
		emitQK(true)
		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 4; i++ {
			a.VAndB32(vPref0+i, rdna4.VReg(vKfOkMask), vPref0+i)
			a.VAndB32(vPref1+i, rdna4.VReg(vKfOkMask), vPref1+i)
		}
		a.SClause(1)
		a.DSStoreB128(vKfSm80, vPref0, ldsM)
		a.DSStoreB128(vKfSm80, vPref1, ldsB)
		a.SWaitDSCnt(0)
		a.SBarrier()
	}
	// Overlap Step 3 strip-0 S_c & Q_16 global loads with final QK strip!
	a.SClause(1)
	a.GlobalLoadB128Ex(vPref0, vSuGlobOff, sChunkSHLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB64(vPref1, vQ16Tok20480, sQHeadLo, 0)
	emitQK(true) // split-barrier ensures all waves done reading ldsM & ldsB before writing M_intra & S_c!

	// Write M_intra [64, 64] FP16 into ldsM (stride 144 B)!
	// Preload G[i] for e=0..7 into vInvSc[0..7] (dead right now) in ONE SClause(7)!
	a.VLshlrevB32(vT0+0, rdna4.SImm(2), vRiBase)
	a.SClause(7)
	for e := uint32(0); e < 8; e++ {
		a.DSLoadB32(vInvSc+e, vT0+0, ldsG+uint16(e*4))
	}
	a.VLshlrevB32(vT0+1, rdna4.SImm(2), vJBase)
	a.SClause(1)
	a.DSLoadB32(vT0+2, vT0+1, ldsG)      // G[j0]
	a.DSLoadB32(vT0+3, vT0+1, ldsG+16*4) // G[j1]
	a.SWaitDSCnt(0)

	for nt := uint32(0); nt < 2; nt++ {
		vGj := vT0 + 2 + nt
		a.VAddNcU32(vT0+4, rdna4.SImm(nt*16), vJBase) // j
		for e := uint32(0); e < 8; e++ {
			a.VAddNcU32(vT0+5, rdna4.SImm(e), vRiBase) // i
			a.VCmpLeU32(rdna4.VReg(vT0+4), vT0+5)      // j <= i (keep = i >= j)
			a.SMovB32(sSaveExec2, rdna4.RegVccLo)
			a.VSubF32(vT0+6, rdna4.VReg(vInvSc+e), vGj)
			a.VCndMaskB32E64(vT0+6, sFNeg1000, rdna4.VReg(vT0+6), sSaveExec2)
			a.VMulF32(vT0+6, sFLog2E, vT0+6)
			a.VExpF32(vT0+6, rdna4.VReg(vT0+6))
			a.VMulF32(vT0+6, rdna4.VReg(vT0+6), vO+nt*8+e)
			gdnEmitClampF16(a, vT0+6, sFNegMaxF16, sFPosMaxF16)
			a.VCndMaskB32E64(vT0+6, rdna4.SImm(0), rdna4.VReg(vT0+6), sSaveExec2)
			a.VMovB32DPP(vT0+7, vT0+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vT0+6, rdna4.VReg(vT0+6))
			a.VCvtF16F32E64(vT0+7, rdna4.VReg(vT0+7))
			a.VPackB32F16(vT0+8+e, rdna4.VReg(vT0+6), rdna4.VReg(vT0+7))
		}
		a.SAndSaveExecB32(sSaveExec, sEvenMask)
		a.SClause(7)
		for e := uint32(0); e < 8; e++ {
			a.DSStoreB32(vSmMWrBase, vT0+8+e, ldsM+uint16(e)*stride144+uint16(nt*32))
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// =========================================================================
	// 3. O_inter = Q_c @ S_c (8 strips of 16, ping-ponged transposed B!)
	// =========================================================================
	for r := uint32(0); r < 32; r++ {
		a.VMovB32(vO+r, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	a.VAndB32(vPref1+0, rdna4.VReg(vKfOkMask), vPref1+0)
	a.VAndB32(vPref1+1, rdna4.VReg(vKfOkMask), vPref1+1)
	a.SClause(1)
	a.DSStoreB128(vSuSm272, vPref0, ldsB)
	a.DSStoreB64(vQ16Sm32, vPref1, ldsQ16)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(sPtrLo, sChunkSHLo)
	a.SMovB32(sPtrHi, sChunkSHHi)
	a.SMovB32(sStrip, rdna4.SImm(1))
	a.Label("oi_loop")
	// Prefetch next S_c strip (+4096 B) & Q_16 strip (+strip*32 B)
	// sKHeadLo:sKHeadHi is 32:33 (2-SGPR aligned) and dead after Step 2.
	a.SAddCoU32Lit(sPtrLo, sPtrLo, 4096)
	a.SAddCoCiU32(sPtrHi, sPtrHi, rdna4.SImm(0))
	a.SLshlB32(sTmp0, sStrip, rdna4.SImm(5))
	a.SAddCoU32(sKHeadLo, sQHeadLo, sTmp0)
	a.SAddCoCiU32(sKHeadHi, sQHeadHi, rdna4.SImm(0))
	a.SClause(1)
	a.GlobalLoadB128Ex(vPref0, vSuGlobOff, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB64(vPref1, vQ16Tok20480, sKHeadLo, 0)

	// Load mA (Q_16) + nt=0 transposed S_c in ONE SClause(4)!
	a.SClause(4)
	a.DSLoadB128(vA0, vSmRdQ16, ldsQ16)
	gdnEmitLoadTransposedF16Issues(a, vB0, vSmTrans272, ldsB, stride272)
	a.SWaitDSCnt(0)
	emitTransposedB4(true)

	a.SWaitLoadCnt(0)
	a.VAndB32(vPref1+0, rdna4.VReg(vKfOkMask), vPref1+0)
	a.VAndB32(vPref1+1, rdna4.VReg(vKfOkMask), vPref1+1)
	a.SClause(1)
	a.DSStoreB128(vSuSm272, vPref0, ldsB)
	a.DSStoreB64(vQ16Sm32, vPref1, ldsQ16)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32(sStrip, sStrip, rdna4.SImm(1))
	a.SCmpLtU32(sStrip, rdna4.SImm(8))
	a.SCBranchSCC1("oi_loop")

	// Final O_inter strip (strip == 7), overlapped with U_c strip 0 prefetch!
	a.GlobalLoadB128Ex(vPref0, vSuGlobOff, sChunkULo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SClause(4)
	a.DSLoadB128(vA0, vSmRdQ16, ldsQ16)
	gdnEmitLoadTransposedF16Issues(a, vB0, vSmTrans272, ldsB, stride272)
	a.SWaitDSCnt(0)
	emitTransposedB4(true) // split-barrier ensures all waves done reading ldsB before U_c strip 0!

	// Scale O_inter by exp(G[i]) (vInvSc[0..7] STILL holds G[i] from Step 2b!!)
	for e := uint32(0); e < 8; e++ {
		a.VMulF32(vT0+e, sFLog2E, vInvSc+e)
		a.VExpF32(vT0+e, rdna4.VReg(vT0+e))
		for nt := uint32(0); nt < 4; nt++ {
			a.VMulF32(vO+nt*8+e, rdna4.VReg(vO+nt*8+e), vT0+e)
		}
	}

	// =========================================================================
	// 4. O_intra = M_intra @ U_c (accumulated DIRECTLY onto vO = O_inter*expG!)
	// =========================================================================
	a.SWaitLoadCnt(0)
	a.DSStoreB128(vSuSm272, vPref0, ldsB)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SMovB32(sPtrLo, sChunkULo)
	a.SMovB32(sPtrHi, sChunkUHi)
	for strip := uint32(0); strip < 4; strip++ {
		if strip+1 < 4 {
			a.SAddCoU32Lit(sPtrLo, sPtrLo, 4096)
			a.SAddCoCiU32(sPtrHi, sPtrHi, rdna4.SImm(0))
			a.GlobalLoadB128Ex(vPref0, vSuGlobOff, sPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		}
		a.SClause(4)
		a.DSLoadB128(vA0, vSmRdM, ldsM+uint16(strip*32))
		gdnEmitLoadTransposedF16Issues(a, vB0, vSmTrans272, ldsB, stride272)
		a.SWaitDSCnt(0)
		emitTransposedB4(true) // split-barrier on strip==3 ensures ldsB free for smemRed!
		if strip+1 < 4 {
			a.SWaitLoadCnt(0)
			a.DSStoreB128(vSuSm272, vPref0, ldsB)
			a.SWaitDSCnt(0)
			a.SBarrier()
		}
	}

	// =========================================================================
	// 5. RMSNorm * normW * sigmoid(Z) -> FP16-rounded values in vO[0..31]
	// =========================================================================
	for e := uint32(0); e < 8; e++ {
		a.VMovB32(vT0+0, rdna4.SImm(0)) // sq4
		for nt := uint32(0); nt < 4; nt++ {
			vR := vO + nt*8 + e
			a.VMulF32(vR, sFInvSqrt128, vR)
			a.VFmacF32(vT0+0, rdna4.VReg(vR), vR)
		}
		// 16-lane sum reduction (zero-LDS DPPQuadPerm + VPermLane16B32!)
		a.VAddF32DPP(vT0+0, vT0+0, vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32DPP(vT0+0, vT0+0, vT0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vT0+1, vT0+0, sPermX4Lo, sPermX4Hi)
		a.VAddF32(vT0+0, rdna4.VReg(vT0+0), vT0+1)
		a.VPermLane16B32(vT0+1, vT0+0, sPermX8Lo, sPermX8Hi)
		a.VAddF32(vT0+0, rdna4.VReg(vT0+0), vT0+1)

		a.SAndSaveExecB32(sSaveExec, sRowLeadMask)
		a.VAddNcU32(vT0+2, rdna4.SImm(e), vRiBase)
		a.VLshlAddU32(vT0+2, rdna4.VReg(vT0+2), rdna4.SImm(1), sWaveV)
		a.VLshlrevB32(vT0+2, rdna4.SImm(2), vT0+2)
		a.DSStoreB32(vT0+2, vT0+0, ldsB)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// sPtr = ZOutAddr + h * 128 * 4 (h << 9)
	a.SLshlB32(sTmp0, sH, rdna4.SImm(9))
	a.SAddCoU32(sPtrLo, sZLo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sZHi, rdna4.SImm(0))

	// Double-buffer Z GlobalLoadB32Ex(THLoadNT) across e=0..7 (ping-pong vPref0 <-> vPref1!)
	emitZLoads := func(vDst uint32, e uint32) {
		a.VAddNcU32(vT0+0, rdna4.SImm(e), vRiBase) // ri
		a.VAddNcU32(vT0+4, sT0, vT0+0)
		a.VCmpGtU32(sT, vT0+4)
		a.VCndMaskB32E64(vT0+4, rdna4.SImm(0), rdna4.VReg(vT0+4), rdna4.RegVccLo)
		a.VMulLoU32Lit(vT0+4, rdna4.VReg(vT0+4), 24576)
		a.VAddNcU32(vT0+4, rdna4.VReg(vT0+4), vDOffB)
		a.SClause(3)
		for nt := uint32(0); nt < 4; nt++ {
			a.GlobalLoadB32Ex(vDst+nt, vT0+4, sPtrLo, int32(nt*64), rdna4.THLoadNT, rdna4.ScopeCU)
		}
	}
	emitZLoads(vPref0, 0)

	for e := uint32(0); e < 8; e++ {
		curZ, nxtZ := uint32(vPref0), uint32(vPref1)
		if e&1 == 1 {
			curZ, nxtZ = vPref1, vPref0
		}
		a.VAddNcU32(vT0+0, rdna4.SImm(e), vRiBase) // ri
		a.VLshlrevB32(vT0+1, rdna4.SImm(3), vT0+0) // ri * 8 B
		a.DSLoadB64(vT0+2, vT0+1, ldsB)
		if e+1 < 8 {
			emitZLoads(nxtZ, e+1)
		}

		a.SWaitDSCnt(0)
		a.VAddF32(vT0+2, rdna4.VReg(vT0+2), vT0+3) // totSq
		a.VFmaF32(vT0+2, rdna4.VReg(vT0+2), sFInv128, sFEps)
		a.VSqrtF32(vT0+2, rdna4.VReg(vT0+2))
		gdnEmitExactDiv(a, vT0+5, rdna4.SFltPos1, vT0+2, vT0+6, vT0+7, vT0+8) // invRMS

		if e+1 < 8 {
			a.SWaitLoadCnt(4)
		} else {
			a.SWaitLoadCnt(0)
		}
		for nt := uint32(0); nt < 4; nt++ {
			vR := vO + nt*8 + e
			// sigmoid(z) = rcp(1 + exp(-z)) matching IR!
			a.VMulF32(vT0+6, sFNegLog2E, curZ+nt)
			a.VExpF32(vT0+6, rdna4.VReg(vT0+6))
			a.VAddF32(vT0+6, rdna4.SFltPos1, vT0+6)
			a.VRcpF32(vT0+6, rdna4.VReg(vT0+6))

			a.VMulF32(vR, rdna4.VReg(vR), vT0+5)
			a.VMulF32(vR, rdna4.VReg(vR), vNW+nt)
			a.VMulF32(vR, rdna4.VReg(vR), vT0+6)
			// Match IR FP16 round-trip: UnpackFP16Low(PackHalf2x16(outVal, outVal))
			a.VCvtF16F32E64(vT0+7, rdna4.VReg(vR))
			a.VCvtF32F16E64(vR, rdna4.VReg(vT0+7), false)
		}
	}

	// Branch on hi == 0 vs hi == 1
	a.SCmpEqU32(sHi, rdna4.SImm(0))
	a.SCBranchSCC0("do_hi1")

	// hi == 0: store FP16 H0 -> ldsH0 (stride 256 B), hoisted EXEC + SClause(3)!
	for e := uint32(0); e < 8; e++ {
		for nt := uint32(0); nt < 4; nt++ {
			vR := vO + nt*8 + e
			a.VMovB32DPP(vT0+0, vR, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VCvtF16F32E64(vT0+1, rdna4.VReg(vR))
			a.VCvtF16F32E64(vT0+2, rdna4.VReg(vT0+0))
			a.VPackB32F16(vPref0+nt, rdna4.VReg(vT0+1), rdna4.VReg(vT0+2))
		}
		a.SAndSaveExecB32(sSaveExec, sEvenMask)
		a.SClause(3)
		for nt := uint32(0); nt < 4; nt++ {
			a.DSStoreB32(vSmH0Base, vPref0+nt, ldsH0+uint16(e*256+nt*32))
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SMovB32(sHi, rdna4.SImm(1))
	a.SBranch("head_loop")

	// =========================================================================
	// hi == 1: Dual-Head AbsMax -> Scale -> S8 Quantize (H0->ldsM, H1->ldsH0) -> 128-bit Flush!
	// =========================================================================
	a.Label("do_hi1")
	a.SBarrier()
	for e := uint32(0); e < 8; e++ {
		a.SClause(3)
		for nt := uint32(0); nt < 4; nt++ {
			a.DSLoadB32(vPref0+nt, vSmH0Base, ldsH0+uint16(e*256+nt*32))
		}
		a.SWaitDSCnt(0)
		a.VMovB32(vT0+0, rdna4.SImm(0)) // m4
		for nt := uint32(0); nt < 4; nt++ {
			a.VLshrrevB32(vT0+1, rdna4.SImm(16), vPref0+nt)
			a.VCndMaskB32E64(vT0+1, rdna4.VReg(vPref0+nt), rdna4.VReg(vT0+1), sOddMask)
			a.VCvtF32F16E64(vT0+1, rdna4.VReg(vT0+1), false)
			a.VAndB32Lit(vT0+1, 0x7FFFFFFF, vT0+1)
			a.VAndB32Lit(vT0+2, 0x7FFFFFFF, vO+nt*8+e)
			a.VMaxNumF32(vT0+1, rdna4.VReg(vT0+1), vT0+2)
			a.VMaxNumF32(vT0+0, rdna4.VReg(vT0+0), vT0+1)
		}
		a.VMaxNumF32DPP(vT0+0, vT0+0, vT0+0, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMaxNumF32DPP(vT0+0, vT0+0, vT0+0, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VPermLane16B32(vT0+1, vT0+0, sPermX4Lo, sPermX4Hi)
		a.VMaxNumF32(vT0+0, rdna4.VReg(vT0+0), vT0+1)
		a.VPermLane16B32(vT0+1, vT0+0, sPermX8Lo, sPermX8Hi)
		a.VMaxNumF32(vT0+0, rdna4.VReg(vT0+0), vT0+1)

		a.SAndSaveExecB32(sSaveExec, sRowLeadMask)
		a.VAddNcU32(vT0+2, rdna4.SImm(e), vRiBase)
		a.VLshlAddU32(vT0+2, rdna4.VReg(vT0+2), rdna4.SImm(1), sWaveV)
		a.VLshlrevB32(vT0+2, rdna4.SImm(2), vT0+2)
		a.DSStoreB32(vT0+2, vT0+0, ldsB)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Compute invSc[0..7], store OutSc, and quantize H0 -> ldsM (stride 128 B)
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(vT0+0, rdna4.SImm(e), vRiBase) // ri
		a.VLshlrevB32(vT0+1, rdna4.SImm(3), vT0+0)
		a.SClause(4)
		a.DSLoadB64(vT0+2, vT0+1, ldsB)
		for nt := uint32(0); nt < 4; nt++ {
			a.DSLoadB32(vPref0+nt, vSmH0Base, ldsH0+uint16(e*256+nt*32))
		}
		a.SWaitDSCnt(0)

		a.VMaxNumF32(vT0+2, rdna4.VReg(vT0+2), vT0+3) // maxAbs
		a.VMulF32(vT0+3, sFInv127, vT0+2)             // sc
		gdnEmitExactDiv(a, vInvSc+e, sF127, vT0+2, vT0+6, vT0+7, vT0+8)
		a.VCmpLtF32(sFTiny, vT0+2)
		a.VCndMaskB32E64(vInvSc+e, rdna4.SImm(0), rdna4.VReg(vInvSc+e), rdna4.RegVccLo)

		// Store OutSc[ti*24 + wgX] on waveV==0 && rnLane==0 && ti < T
		a.SCmpEqU32(sWaveV, rdna4.SImm(0))
		a.SCBranchSCC0(fmt.Sprintf("skip_sc_%d", e))
		a.VAddNcU32(vT0+4, sT0, vT0+0) // ti
		a.VCmpGtU32(sT, vT0+4)
		a.SAndB32(sTmp1, rdna4.RegVccLo, sRowLeadMask)
		a.SAndSaveExecB32(sSaveExec, sTmp1)
		a.SCBranchExecZ(fmt.Sprintf("skip_sc2_%d", e))
		a.VMadU32U24Lit(vT0+5, rdna4.VReg(vT0+4), 24, sWgX)
		a.VLshlrevB32(vT0+5, rdna4.SImm(2), vT0+5)
		a.GlobalStoreB32Ex(vT0+5, vT0+3, sOutScLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.Label(fmt.Sprintf("skip_sc2_%d", e))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.Label(fmt.Sprintf("skip_sc_%d", e))

		// Quantize H0 -> ldsM (hoisted EXEC + SClause(3)!)
		for nt := uint32(0); nt < 4; nt++ {
			a.VLshrrevB32(vT0+6, rdna4.SImm(16), vPref0+nt)
			a.VCndMaskB32E64(vT0+6, rdna4.VReg(vPref0+nt), rdna4.VReg(vT0+6), sOddMask)
			a.VCvtF32F16E64(vT0+6, rdna4.VReg(vT0+6), false)
			a.VMulF32(vT0+6, rdna4.VReg(vT0+6), vInvSc+e)
			a.VRndneF32(vT0+6, rdna4.VReg(vT0+6))
			a.VMaxNumF32(vT0+6, sFNeg127, vT0+6)
			a.VMinNumF32(vT0+6, sF127, vT0+6)
			a.VCvtI32F32(vT0+6, rdna4.VReg(vT0+6))
			a.VAndB32Lit(vT0+6, 0xFF, vT0+6)
			a.VMovB32DPP(vT0+7, vT0+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VLshlAddU32(vT0+6, rdna4.VReg(vT0+7), rdna4.SImm(8), rdna4.VReg(vT0+6))
			a.VMovB32DPP(vT0+7, vT0+6, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VLshlAddU32(vPref1+nt, rdna4.VReg(vT0+7), rdna4.SImm(16), rdna4.VReg(vT0+6))
		}
		a.SAndSaveExecB32(sSaveExec, sPackMask)
		a.SClause(3)
		for nt := uint32(0); nt < 4; nt++ {
			a.DSStoreB32(vSmS8Base, vPref1+nt, ldsM+uint16(e*128+nt*16))
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Quantize H1 -> ldsH0 (stride 128 B, hoisted EXEC + SClause(3)!)
	for e := uint32(0); e < 8; e++ {
		for nt := uint32(0); nt < 4; nt++ {
			a.VMulF32(vT0+6, rdna4.VReg(vO+nt*8+e), vInvSc+e)
			a.VRndneF32(vT0+6, rdna4.VReg(vT0+6))
			a.VMaxNumF32(vT0+6, sFNeg127, vT0+6)
			a.VMinNumF32(vT0+6, sF127, vT0+6)
			a.VCvtI32F32(vT0+6, rdna4.VReg(vT0+6))
			a.VAndB32Lit(vT0+6, 0xFF, vT0+6)
			a.VMovB32DPP(vT0+7, vT0+6, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VLshlAddU32(vT0+6, rdna4.VReg(vT0+7), rdna4.SImm(8), rdna4.VReg(vT0+6))
			a.VMovB32DPP(vT0+7, vT0+6, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VLshlAddU32(vPref0+nt, rdna4.VReg(vT0+7), rdna4.SImm(16), rdna4.VReg(vT0+6))
		}
		a.SAndSaveExecB32(sSaveExec, sPackMask)
		a.SClause(3)
		for nt := uint32(0); nt < 4; nt++ {
			a.DSStoreB32(vSmS8Base, vPref0+nt, ldsH0+uint16(e*128+nt*16))
		}
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Branchless 128-bit coalesced flush of H0+H1 S8 [64, 256] -> outS8Addr[ti*6144 + wgX*256 + suColB]!
	// sPtr = outS8Addr + wgX * 256
	a.SLshlB32(sTmp0, sWgX, rdna4.SImm(8))
	a.SAddCoU32(sPtrLo, sOutS8Lo, sTmp0)
	a.SAddCoCiU32(sPtrHi, sOutS8Hi, rdna4.SImm(0))

	a.VLshrrevB32(vT0+0, rdna4.SImm(4), vLid) // suRow (0..15)
	a.VAndB32(vT0+1, rdna4.SImm(15), vLid)
	a.VLshlrevB32(vT0+1, rdna4.SImm(4), vT0+1) // suColB (0..240)

	// Load all 4 strips from LDS in ONE SClause(3) before storing!
	a.SClause(3)
	a.DSLoadB128(vA0, vFlushLds, 0*16*128)
	a.DSLoadB128(vB0, vFlushLds, 1*16*128)
	a.DSLoadB128(vB1, vFlushLds, 2*16*128)
	a.DSLoadB128(vPref0, vFlushLds, 3*16*128)
	a.SWaitDSCnt(0)

	flushRegs := [4]uint32{vA0, vB0, vB1, vPref0}
	for rs := uint32(0); rs < 4; rs++ {
		a.VAddNcU32(vT0+2, rdna4.SImm(rs*16), vT0+0)
		a.VAddNcU32(vT0+2, sT0, vT0+2) // ti
		a.VCmpGtU32(sT, vT0+2)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_fl_%d", rs))
		a.VMulLoU32Lit(vT0+3, rdna4.VReg(vT0+2), 6144) // 384 * 16 = 6144 B per token!
		a.VAddNcU32(vT0+3, rdna4.VReg(vT0+3), vT0+1)
		a.GlobalStoreB128Ex(vT0+3, flushRegs[rs], sPtrLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
		a.Label(fmt.Sprintf("skip_fl_%d", rs))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildGDNChunkOutNormS8RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          "GDNChunkOutNormS8",
		VGPRCount:     104,
		SGPRCount:     72,
		LDSBytes:      ldsBytes,
		KernargSize:   104,
		MaxWGSize:     localX,
		EnableWGIdY:   true,
		WGPModeZero:   false, // WGP mode (128KB LDS -> 3 WGs/WGP vs 2 WGs/CU)
		Code:          words,
		KernargFields: gdnChunkKernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(GDNChunkOutNormS8): %v", err))
	}
	return spec
}
