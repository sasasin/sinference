package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildQSAAttentionSealKVGQASplitKVStage1RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201)
// Wave32 kernel for QSAAttentionSealKVGQASplitKVStage1 (12:1 GQA-grouped Split-KV FlashDecoding).
// Grid = (NHeadKV=2, T, NumSplits), localX = 384 (12 Wave32s). Uses SealKVSplitS1PushConst (128 bytes).
//
// Key optimizations over IR:
//   - Scalar wave-uniform branches for ti < splitEnd, isSink, isWin, isSealed (slot is uniform per wave!).
//   - 128-bit codebook load into LDS (GlobalLoadB128 + DSStoreB128).
//   - L2-coherent GlobalLoad* + VReadFirstLaneB32 for dynamic scalar metadata (sealedEnd, width, slot, p2s, sysDir, scPack, muSc).
//   - SClause pipelining for Q/K/V loads and DSLoadB128/DSStoreB128.
//   - Zero-LDS emitWave32SumF32 and exact RN PackHalf2x16 (VCvtF16F32E64 + VPackB32F16).
func BuildQSAAttentionSealKVGQASplitKVStage1RawSpec(kBits, vBits int) rdna4.KernelSpec {
	const (
		ldsCB   uint16 = 0     // 1024 f32 = 4096 B
		ldsK    uint16 = 4096  // 12 * 128 u32 = 6144 B
		ldsV    uint16 = 10240 // 12 * 128 u32 = 6144 B
		ldsSize uint32 = 16384
	)

	const (
		sQFullLo, sQFullHi         = 4, 5   // 0x00
		sKCacheLo, sKCacheHi       = 6, 7   // 0x08
		sVCacheLo, sVCacheHi       = 8, 9   // 0x10
		sKScLo, sKScHi             = 10, 11 // 0x18
		sVScLo, sVScHi             = 12, 13 // 0x20
		sSelLo, sSelHi             = 14, 15 // 0x28
		sWidthsLo, sWidthsHi       = 16, 17 // 0x30
		sPartLo, sPartHi           = 18, 19 // 0x38
		sP2SLo, sP2SHi             = 20, 21 // 0x40
		sSysDirLo, sSysDirHi       = 22, 23 // 0x48
		sSinkLo, sSinkHi           = 24, 25 // 0x50
		sWinLo, sWinHi             = 26, 27 // 0x58
		sMeanLo, sMeanHi           = 28, 29 // 0x60
		sCBLo, sCBHi               = 30, 31 // 0x68
		sSealedEndPtrLo, sSealedEndPtrHi = 32, 33 // 0x70
		sStrideAndSplit            = 34     // 0x78
		sSealedEndPC               = 35     // 0x7C

		// Active dynamic pointers (even SGPR pairs for VGLOBAL sbase!)
		sEffKLo, sEffKHi     = 36, 37
		sEffVLo, sEffVHi     = 38, 39
		sEffKScLo, sEffKScHi = 40, 41
		sEffVScLo, sEffVScHi = 42, 43

		sKvh         = 44
		sTok         = 45
		sSplit       = 46
		sSubID       = 47
		sQH          = 48
		sSelStride   = 49
		sNumSplits   = 50
		sSealedEnd   = 51
		sWidth       = 52
		sSelBase     = 53
		sSplitStart  = 54
		sSplitEnd    = 55
		sSlotIdx     = 56
		sTileBase    = 57
		sTileCnt     = 58
		sJ           = 59
		sSlot        = 60
		sEffPage     = 61
		sCellHead    = 62
		sRecBase     = 63
		sScKLo       = 64
		sScKHi       = 65
		sMuScK       = 66
		sScVLo       = 67
		sScVHi       = 68
		sMuScV       = 69
		sLog2E       = 70
		sInvSqrt256  = 71
		sNegHuge     = 72
		sPermX4Lo    = 73
		sPermX4Hi    = 74
		sPermX8Lo    = 75
		sPermX8Hi    = 76
		sSaveExec    = 77
		sTmp0        = 78
		sTmp1        = 79
		sTmp2        = 80
		sTmp3        = 81
		sHasP2S      = 82
		sHasSys      = 83
		sKCurSc      = 84
		sVCurSc      = 85
		sHBase       = 86
		sIsHiHalf    = 87
		sMuWordOff   = 88
		sNegEight    = 89
		sRawChunk    = 90
		sChunk       = 91
	)

	const (
		vLid    = 0
		vLane   = 1
		vMax    = 2
		vSum    = 3
		vAcc0   = 4  // 4..11 (8 f32 accumulators, 4-aligned for B128 store!)
		vQ0     = 12 // 12..19 (8 f32 Q values, 4-aligned for B128 load!)
		vPK0    = 20 // 20..23 (4 u32 = 8 fp16 K values, 4-aligned for DSLoad/StoreB128!)
		vPV0    = 24 // 24..27 (4 u32 = 8 fp16 V values, 4-aligned for DSLoad/StoreB128!)
		vT0     = 28
		vT1     = 29
		vT2     = 30
		vT3     = 31
		vMW     = 32
		vWCur   = 33
		vWNxt   = 34
		vLInHalf = 35
		vSmDst  = 36
		vOff    = 37
		vF0     = 38
		vF1     = 39
		vH0     = 40
		vH1     = 41
		vDot    = 42
		vAlpha  = 43
		vP      = 44
		vNewM   = 45
		vSc     = 46
		vSmBase = 47
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vT0)

	// 3D workgroup IDs (EnableWGIdY: true, EnableWGIdZ: true).
	a.SMovB32(sKvh, rdna4.RegTTmp9)
	a.SAndB32Lit(sTok, rdna4.RegTTmp7, 0xFFFF)
	a.SLshrB32(sSplit, rdna4.RegTTmp7, rdna4.SImm(16))

	// Load 128-byte kernarg into s4..s35.
	a.SLoadB512(sQFullLo, 0, 0x00)
	a.SLoadB512(sP2SLo, 0, 0x40)
	a.SWaitKMCnt(0)

	a.SAndB32Lit(sSelStride, sStrideAndSplit, 0xFFFF)
	a.SLshrB32(sNumSplits, sStrideAndSplit, rdna4.SImm(16))
	a.SAndB32Lit(sNumSplits, sNumSplits, 0xFF)

	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(sInvSqrt256, math.Float32bits(1.0/16.0))
	a.SMovB32Lit(sNegHuge, math.Float32bits(-1e30))
	a.SMovB32Lit(sNegEight, math.Float32bits(8.0))

	// qh = kvh*12 + subID
	a.SMulI32(sQH, sKvh, rdna4.SImm(12))
	a.SAddCoU32(sQH, sQH, sSubID)

	// slotIdx = ((tok * 24) + qh) * numSplits + split
	a.SMulI32(sSlotIdx, sTok, rdna4.SImm(24))
	a.SAddCoU32(sSlotIdx, sSlotIdx, sQH)
	a.SMulI32(sSlotIdx, sSlotIdx, sNumSplits)
	a.SAddCoU32(sSlotIdx, sSlotIdx, sSplit)

	// Init online softmax state.
	a.VMovB32(vMax, sNegHuge)
	a.VMovB32(vSum, rdna4.SImm(0))
	for j := uint32(0); j < 8; j++ {
		a.VMovB32(vAcc0+j, rdna4.SImm(0))
	}

	// sealedEnd = (sealedEndPtr != 0) ? *sealedEndPtr : sealedEndPC (L2-coherent GlobalLoadB32!)
	a.SMovB32(sSealedEnd, sSealedEndPC)
	a.SOrB32(sTmp0, sSealedEndPtrLo, sSealedEndPtrHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC0("no_sealed_ptr")
	a.VMovB32(vOff, rdna4.SImm(0))
	a.GlobalLoadB32(vT0, vOff, sSealedEndPtrLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sSealedEnd, vT0)
	a.Label("no_sealed_ptr")

	// width = widthsBuf[tok] (L2-coherent GlobalLoadB32!)
	a.SLshlB32(sTmp0, sTok, rdna4.SImm(2))
	a.VMovB32(vOff, sTmp0)
	a.GlobalLoadB32(vT0, vOff, sWidthsLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sWidth, vT0)

	// selBase = tok * selStride
	a.SMulI32(sSelBase, sTok, sSelStride)

	// Exact integer division: rawChunk = (width + numSplits - 1) / numSplits
	a.SAddCoU32(sTmp0, sWidth, sNumSplits)
	a.SSubCoU32(sTmp0, sTmp0, rdna4.SImm(1)) // numerator
	a.VMovB32(vT0, sTmp0)
	a.VMovB32(vT1, sNumSplits)
	a.VCvtF32U32(vT0, rdna4.VReg(vT0))
	a.VCvtF32U32(vT1, rdna4.VReg(vT1))
	a.VRcpF32(vT1, rdna4.VReg(vT1))
	a.VMulF32(vT0, rdna4.VReg(vT0), vT1)
	a.VCvtU32F32(vT0, rdna4.VReg(vT0))
	a.VReadFirstLaneB32(sRawChunk, vT0)
	// Exact correction loop (at most 1-2 steps).
	a.Label("div_dec")
	a.SMulI32(sTmp1, sRawChunk, sNumSplits)
	a.SCmpGtU32(sTmp1, sTmp0)
	a.SCBranchSCC0("div_inc")
	a.SSubCoU32(sRawChunk, sRawChunk, rdna4.SImm(1))
	a.SBranch("div_dec")
	a.Label("div_inc")
	a.SAddCoU32(sTmp2, sRawChunk, rdna4.SImm(1))
	a.SMulI32(sTmp1, sTmp2, sNumSplits)
	a.SCmpLeU32(sTmp1, sTmp0)
	a.SCBranchSCC0("div_done")
	a.SAddCoU32(sRawChunk, sRawChunk, rdna4.SImm(1))
	a.SBranch("div_inc")
	a.Label("div_done")

	// chunk = (rawChunk + 3) & ^3; splitStart = split * chunk
	a.SAddCoU32(sChunk, sRawChunk, rdna4.SImm(3))
	a.SAndB32Lit(sChunk, sChunk, ^uint32(3))
	a.SMulI32(sSplitStart, sSplit, sChunk)

	// if splitStart >= width, skip work and write (-1e30, 0).
	a.SCmpLtU32(sSplitStart, sWidth)
	a.SCBranchSCC0("epilogue")

	a.SAddCoU32(sSplitEnd, sSplitStart, sChunk)
	a.SCmpLtU32(sWidth, sSplitEnd)
	a.SCSelectB32(sSplitEnd, sWidth, sSplitEnd)

	// Pointers non-zero flags.
	a.SOrB32(sTmp0, sP2SLo, sP2SHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasP2S, rdna4.SImm(1), rdna4.SImm(0))
	a.SOrB32(sTmp0, sSysDirLo, sSysDirHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sHasSys, rdna4.SImm(1), rdna4.SImm(0))

	// Fast 128-bit codebook load into LDS (lid < 256 -> 256 * 16B = 4096B).
	a.SCmpLtU32(sSubID, rdna4.SImm(8))
	a.SCBranchSCC0("cb_skip")
	a.VLshlrevB32(vOff, rdna4.SImm(4), vLid)
	a.GlobalLoadB128(vPK0, vOff, sCBLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(vOff, vPK0, ldsCB)
	a.Label("cb_skip")

	// Load Q[tok, qh, lane*8..lane*8+7] via 2x GlobalLoadB128.
	a.SMulI32Lit(sTmp0, sTok, 24*128)
	a.SLshlB32(sTmp1, sQH, rdna4.SImm(7))
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(4)) // byte offset
	a.VLshlrevB32(vOff, rdna4.SImm(5), vLane)
	a.VAddNcU32(vOff, sTmp0, vOff)
	a.SClause(1)
	a.GlobalLoadB128(vQ0+0, vOff, sQFullLo, 0)
	a.GlobalLoadB128(vQ0+4, vOff, sQFullLo, 16)
	a.SWaitLoadCntDSCnt(0, 0)
	a.SBarrier()

	// Precompute lane constants for decode & LDS indexing.
	a.VLshrrevB32(vT0, rdna4.SImm(4), vLane)
	a.VReadFirstLaneB32(sTmp0, vT0) // unused placeholder; half is per-lane!
	a.VAndB32(vLInHalf, rdna4.SImm(15), vLid)
	// smDstBase = (subID*128 + lane*4) * 4 bytes
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(9)) // subID * 512 B
	a.VLshlrevB32(vSmDst, rdna4.SImm(4), vLane)
	a.VAddNcU32(vSmDst, sTmp0, vSmDst)
	// smBase for inner attention loop uses lane*16
	a.VLshlrevB32(vSmBase, rdna4.SImm(4), vLane)

	// Helper to decode one side (K or V) from sealed VRAM/SysRAM into LDS (ldsK or ldsV).
	// Notice: sSlot, sEffPage, sCellHead, sRecBase, sEffBase, sEffSc are all wave-uniform SGPRs!
	emitDecodeSide := func(sCodeLo, sScLo uint32, bits int, muWordOff uint32, muScByteOff int32, ldsDst uint16, pfx string) {
		// Load wave-uniform scPack = scAddr[cellHead] (GlobalLoadB32 + VReadFirstLaneB32)
		a.SLshlB32(sTmp0, sCellHead, rdna4.SImm(2))
		a.VMovB32(vOff, sTmp0)
		a.GlobalLoadB32(vT0, vOff, sScLo, 0)
		// Load wave-uniform muSc = meanAddr[recBase + muScOff]
		a.SLshlB32(sTmp1, sRecBase, rdna4.SImm(2))
		a.VMovB32(vOff, sTmp1)
		a.GlobalLoadB32(vT1, vOff, sMeanLo, muScByteOff)
		// Load per-lane mw = meanAddr[recBase + muWordOff + lane]
		a.VLshlAddU32(vOff, rdna4.VReg(vLane), rdna4.SImm(2), sTmp1)
		a.GlobalLoadB32(vMW, vOff, sMeanLo, int32(muWordOff*4))

		// nWords = 4 * bits; hBase = cellHead * (nWords * 2) + half * nWords (in uint32 words)
		nWords := uint32(4 * bits)
		a.SMulI32Lit(sHBase, sCellHead, nWords*2)
		a.VLshrrevB32(vT2, rdna4.SImm(4), vLane) // half (0 or 1)
		a.VMulLoU32(vT3, rdna4.VReg(vT2), rdna4.SImm(nWords))
		a.VAddNcU32(vT3, sHBase, vT3) // per-lane hBase (u32 words)

		if bits == 4 {
			a.VAddNcU32(vOff, rdna4.VReg(vT3), vLInHalf)
			a.VLshlrevB32(vOff, rdna4.SImm(2), vOff)
			a.GlobalLoadB32(vWCur, vOff, sCodeLo, 0)
			a.VAddNcU32(vOff, rdna4.SImm(1), vLInHalf)
			a.VAndB32(vOff, rdna4.SImm(15), vOff)
			a.VAddNcU32(vOff, rdna4.VReg(vT3), vOff)
			a.VLshlrevB32(vOff, rdna4.SImm(2), vOff)
			a.GlobalLoadB32(vWNxt, vOff, sCodeLo, 0)
		} else {
			a.VLshrrevB32(vT2, rdna4.SImm(1), vLInHalf) // wIdx = lInHalf >> 1
			a.VAddNcU32(vOff, rdna4.VReg(vT3), vT2)
			a.VLshlrevB32(vOff, rdna4.SImm(2), vOff)
			a.GlobalLoadB32(vWCur, vOff, sCodeLo, 0)
			a.VAddNcU32(vOff, rdna4.SImm(1), vT2)
			a.VAndB32(vOff, rdna4.SImm(7), vOff)
			a.VAddNcU32(vOff, rdna4.VReg(vT3), vOff)
			a.VLshlrevB32(vOff, rdna4.SImm(2), vOff)
			a.GlobalLoadB32(vWNxt, vOff, sCodeLo, 0)
		}
		a.SWaitLoadCnt(0)

		// Unpack sc for this lane's half: isHiHalf = (lane >= 16)
		a.VCvtF32F16E64(vT2, rdna4.VReg(vT0), false)
		a.VCvtF32F16E64(vT3, rdna4.VReg(vT0), true)
		a.VCmpLeU32(rdna4.SImm(16), vLane) // 16 <= lane
		a.VCndMaskB32E64(vSc, rdna4.VReg(vT2), rdna4.VReg(vT3), rdna4.RegVccLo)
		a.VReadFirstLaneB32(sTmp2, vT1) // muSc (uniform scalar!)

		if bits == 2 {
			// cur32 = isHi16 ? ((w0 >> 16) | (w1 << 16)) : w0
			a.VLshrrevB32(vT2, rdna4.SImm(16), vWCur)
			a.VLshlOrB32(vT2, rdna4.VReg(vWNxt), rdna4.SImm(16), rdna4.VReg(vT2))
			a.VAndB32(vT3, rdna4.SImm(1), vLInHalf)
			a.VCmpNeU32(rdna4.SImm(0), vT3)
			a.VCndMaskB32E64(vWCur, rdna4.VReg(vWCur), rdna4.VReg(vT2), rdna4.RegVccLo)
		}

		// Decode 4 pairs (8 elements) -> exact RN PackHalf2x16 -> DSStoreB128.
		vOutBase := uint32(vPK0)
		if ldsDst == ldsV {
			vOutBase = uint32(vPV0)
		}
		emitCBAddr := func(vAddr, k uint32) {
			if bits == 4 {
				bitOff := k * 4
				if bitOff == 0 {
					a.VAndB32Lit(vAddr, 1023, vWCur)
				} else if bitOff <= 22 {
					a.VLshrrevB32(vAddr, rdna4.SImm(bitOff), vWCur)
					a.VAndB32Lit(vAddr, 1023, vAddr)
				} else {
					a.VLshrrevB32(vAddr, rdna4.SImm(bitOff), vWCur)
					a.VLshlOrB32(vAddr, rdna4.VReg(vWNxt), rdna4.SImm(32-bitOff), rdna4.VReg(vAddr))
					a.VAndB32Lit(vAddr, 1023, vAddr)
				}
			} else {
				bitOff := k * 2
				if bitOff == 0 {
					a.VAndB32Lit(vAddr, 1023, vWCur)
				} else {
					a.VLshrrevB32(vAddr, rdna4.SImm(bitOff), vWCur)
					a.VAndB32Lit(vAddr, 1023, vAddr)
				}
			}
			a.VLshlrevB32(vAddr, rdna4.SImm(2), vAddr)
		}
		emitMuTerm := func(vDst, k uint32) {
			muBitOff := k * 4
			if muBitOff == 0 {
				a.VAndB32(vDst, rdna4.SImm(0xF), vMW)
			} else {
				a.VLshrrevB32(vDst, rdna4.SImm(muBitOff), vMW)
				a.VAndB32(vDst, rdna4.SImm(0xF), vDst)
			}
			a.VCvtF32U32(vDst, rdna4.VReg(vDst))
			a.VSubF32Mod(vDst, rdna4.VReg(vDst), sNegEight, 0) // u32ToF32(muNib) - 8.0
			a.VMulF32(vDst, sTmp2, vDst)                        // * muSc
		}
		_ = pfx
		for pair := uint32(0); pair < 4; pair++ {
			k0, k1 := pair*2, pair*2+1
			emitCBAddr(vT2, k0)
			emitCBAddr(vT3, k1)
			a.SClause(1)
			a.DSLoadB32(vF0, vT2, ldsCB)
			a.DSLoadB32(vF1, vT3, ldsCB)
			emitMuTerm(vT2, k0)
			emitMuTerm(vT3, k1)
			a.SWaitDSCnt(0)
			a.VFmaF32(vF0, rdna4.VReg(vF0), rdna4.VReg(vSc), rdna4.VReg(vT2))
			a.VFmaF32(vF1, rdna4.VReg(vF1), rdna4.VReg(vSc), rdna4.VReg(vT3))
			a.VCvtF16F32E64(vH0, rdna4.VReg(vF0))
			a.VCvtF16F32E64(vH1, rdna4.VReg(vF1))
			a.VPackB32F16(vOutBase+pair, rdna4.VReg(vH0), rdna4.VReg(vH1))
		}
		a.DSStoreB128(vSmDst, vOutBase, ldsDst)
	}

	// Main tile loop: tileBase = splitStart; tileBase < splitEnd; tileBase += 12
	a.SMovB32(sTileBase, sSplitStart)
	a.Label("tile_loop")
	a.SCmpLtU32(sTileBase, sSplitEnd)
	a.SCBranchSCC0("tile_loop_done")

	// ti = tileBase + subID
	a.SAddCoU32(sTmp0, sTileBase, sSubID)
	a.SCmpLtU32(sTmp0, sSplitEnd)
	a.SCBranchSCC0("after_decode")

	// slot = selBuf[selBase + ti] (wave-uniform!)
	a.SAddCoU32(sTmp0, sSelBase, sTmp0)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
	a.VMovB32(vOff, sTmp0)
	a.GlobalLoadB32(vT0, vOff, sSelLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sSlot, vT0)

	// Unsealed Sink (slot < 128)?
	a.SCmpLtU32Lit(sSlot, 128)
	a.SCBranchSCC0("not_sink")
	// kVec = (((slot<<1) + kvh) << 6) + lane -> byte off = (((slot<<1)+kvh)*64 + lane)*16
	a.SLshlB32(sTmp0, sSlot, rdna4.SImm(1))
	a.SAddCoU32(sTmp0, sTmp0, sKvh)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10)) // * 1024 B (64 * 16B)
	a.VLshlrevB32(vOff, rdna4.SImm(4), vLane)
	a.VAddNcU32(vOff, sTmp0, vOff)
	a.SClause(1)
	a.GlobalLoadB128(vPK0, vOff, sSinkLo, 0)
	a.GlobalLoadB128(vPV0, vOff, sSinkLo, 32*16)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(vSmDst, vPK0, ldsK)
	a.DSStoreB128(vSmDst, vPV0, ldsV)
	a.SBranch("after_decode")

	// Unsealed Recent Window (slot >= sealedEnd)?
	a.Label("not_sink")
	a.SCmpGeU32(sSlot, sSealedEnd)
	a.SCBranchSCC0("is_sealed")
	a.SAndB32Lit(sTmp0, sSlot, 511)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(1))
	a.SAddCoU32(sTmp0, sTmp0, sKvh)
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(10))
	a.VLshlrevB32(vOff, rdna4.SImm(4), vLane)
	a.VAddNcU32(vOff, sTmp0, vOff)
	a.SClause(1)
	a.GlobalLoadB128(vPK0, vOff, sWinLo, 0)
	a.GlobalLoadB128(vPV0, vOff, sWinLo, 32*16)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(vSmDst, vPK0, ldsK)
	a.DSStoreB128(vSmDst, vPV0, ldsV)
	a.SBranch("after_decode")

	// Sealed path: resolve effPage + effK/V/KSc/VSc (all wave-uniform SGPRs!).
	a.Label("is_sealed")
	a.SLshrB32(sEffPage, sSlot, rdna4.SImm(2))
	a.SMovB32(sEffKLo, sKCacheLo)
	a.SMovB32(sEffKHi, sKCacheHi)
	a.SMovB32(sEffVLo, sVCacheLo)
	a.SMovB32(sEffVHi, sVCacheHi)
	a.SMovB32(sEffKScLo, sKScLo)
	a.SMovB32(sEffKScHi, sKScHi)
	a.SMovB32(sEffVScLo, sVScLo)
	a.SMovB32(sEffVScHi, sVScHi)

	a.SCmpLgU32(sHasP2S, rdna4.SImm(0))
	a.SCBranchSCC0("p2s_done")
	a.SLshlB32(sTmp0, sEffPage, rdna4.SImm(2))
	a.VMovB32(vOff, sTmp0)
	a.GlobalLoadB32(vT0, vOff, sP2SLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sTmp1, vT0) // vp
	a.SMovB32Lit(sTmp2, 0xFFFFFFFF)
	a.SCmpEqU32(sTmp1, sTmp2)
	a.SCBranchSCC0("p2s_vram")
	a.SCmpLgU32(sHasSys, rdna4.SImm(0))
	a.SCBranchSCC0("p2s_vram")
	// SysRAM segment lookup: dirBase = (logPage >> KVSysSegShift) * 32 bytes
	a.SLshrB32(sTmp0, sEffPage, rdna4.SImm(KVSysSegShift))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(5))
	a.SAndB32Lit(sEffPage, sEffPage, KVSysSegMask)
	a.VMovB32(vOff, sTmp0)
	a.SClause(1)
	a.GlobalLoadB128(vPK0, vOff, sSysDirLo, 0)
	a.GlobalLoadB128(vPV0, vOff, sSysDirLo, 16)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sEffKLo, vPK0+0)
	a.VReadFirstLaneB32(sEffKHi, vPK0+1)
	a.VReadFirstLaneB32(sEffVLo, vPK0+2)
	a.VReadFirstLaneB32(sEffVHi, vPK0+3)
	a.VReadFirstLaneB32(sEffKScLo, vPV0+0)
	a.VReadFirstLaneB32(sEffKScHi, vPV0+1)
	a.VReadFirstLaneB32(sEffVScLo, vPV0+2)
	a.VReadFirstLaneB32(sEffVScHi, vPV0+3)
	a.SBranch("p2s_done")
	a.Label("p2s_vram")
	a.SMovB32(sEffPage, sTmp1)
	a.Label("p2s_done")

	// cellHead = (((effPage << 1) + kvh) << 2) | (slot & 3)
	a.SLshlB32(sCellHead, sEffPage, rdna4.SImm(1))
	a.SAddCoU32(sCellHead, sCellHead, sKvh)
	a.SLshlB32(sCellHead, sCellHead, rdna4.SImm(2))
	a.SAndB32(sTmp0, sSlot, rdna4.SImm(3))
	a.SOrB32(sCellHead, sCellHead, sTmp0)

	// recBase = (((slot >> 4) << 1) + kvh) * 68
	a.SLshrB32(sRecBase, sSlot, rdna4.SImm(4))
	a.SLshlB32(sRecBase, sRecBase, rdna4.SImm(1))
	a.SAddCoU32(sRecBase, sRecBase, sKvh)
	a.SMulI32Lit(sRecBase, sRecBase, SealKVMeanU32PerH)

	emitDecodeSide(sEffKLo, sEffKScLo, kBits, 0, 64*4, ldsK, "dk")
	emitDecodeSide(sEffVLo, sEffVScLo, vBits, 32, 65*4, ldsV, "dv")

	a.Label("after_decode")
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Inner attention loop: j = 0 .. tileCnt - 1 (tileCnt = min(12, splitEnd - tileBase))
	a.SSubCoU32(sTileCnt, sSplitEnd, sTileBase)
	a.SCmpLtU32(sTileCnt, rdna4.SImm(12))
	a.SCSelectB32(sTileCnt, sTileCnt, rdna4.SImm(12))

	a.SMovB32(sJ, rdna4.SImm(0))
	a.Label("inner_j_loop")
	a.SCmpLtU32(sJ, sTileCnt)
	a.SCBranchSCC0("inner_j_done")

	a.SLshlB32(sTmp0, sJ, rdna4.SImm(9)) // j * 128 * 4 bytes
	a.VAddNcU32(vOff, sTmp0, vSmBase)
	a.SClause(1)
	a.DSLoadB128(vPK0, vOff, ldsK)
	a.DSLoadB128(vPV0, vOff, ldsV)
	a.SWaitDSCnt(0)

	// Dot product Q8 · K8 via v_fma_mix_f32 (0-ULP FP32 accumulation, zero FP16 unpack)
	a.VMovB32(vDot, rdna4.SImm(0))
	for pair := uint32(0); pair < 4; pair++ {
		a.VFmaMixF32Lo16(vDot, rdna4.VReg(vPK0+pair), rdna4.VReg(vQ0+pair*2), rdna4.VReg(vDot))
		a.VFmaMixF32Hi16(vDot, rdna4.VReg(vPK0+pair), rdna4.VReg(vQ0+pair*2+1), rdna4.VReg(vDot))
	}
	emitWave32SumF32(a, vDot, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	a.VMulF32(vDot, sInvSqrt256, vDot)

	// Online softmax (keep plain VSubF32; VDualMulF32 for log2e scale)
	a.VMaxNumF32(vNewM, rdna4.VReg(vMax), vDot)
	a.VSubF32(vAlpha, rdna4.VReg(vMax), vNewM)
	a.VSubF32(vP, rdna4.VReg(vDot), vNewM)
	a.VDualMulF32(vAlpha, sLog2E, vAlpha, vP, sLog2E, vP)
	a.VExpF32(vAlpha, rdna4.VReg(vAlpha))
	a.VExpF32(vP, rdna4.VReg(vP))
	a.VMovB32(vMax, rdna4.VReg(vNewM))
	a.VFmaF32(vSum, rdna4.VReg(vSum), rdna4.VReg(vAlpha), rdna4.VReg(vP))

	// V accum: batch all 4x VDualMulF32(alpha) before VDualFmacF32 to eliminate RAW stalls & halve VALU.
	for pair := uint32(0); pair < 4; pair++ {
		a.VDualMulF32(vAcc0+pair*2, rdna4.VReg(vAcc0+pair*2), vAlpha, vAcc0+pair*2+1, rdna4.VReg(vAcc0+pair*2+1), vAlpha)
	}
	for pair := uint32(0); pair < 4; pair++ {
		a.VFmaMixF32Lo16(vAcc0+pair*2, rdna4.VReg(vPV0+pair), rdna4.VReg(vP), rdna4.VReg(vAcc0+pair*2))
		a.VFmaMixF32Hi16(vAcc0+pair*2+1, rdna4.VReg(vPV0+pair), rdna4.VReg(vP), rdna4.VReg(vAcc0+pair*2+1))
	}

	a.SAddCoU32(sJ, sJ, rdna4.SImm(1))
	a.SBranch("inner_j_loop")
	a.Label("inner_j_done")
	a.SBarrier()

	a.SAddCoU32(sTileBase, sTileBase, rdna4.SImm(12))
	a.SBranch("tile_loop")
	a.Label("tile_loop_done")

	// Store vAcc[0..7] -> partAddr[(slotIdx*65 + lane*2)*16] via 2x GlobalStoreB128.
	a.SMulI32Lit(sTmp0, sSlotIdx, 65*16)
	a.VLshlrevB32(vOff, rdna4.SImm(5), vLane)
	a.VAddNcU32(vOff, sTmp0, vOff)
	a.SClause(1)
	a.GlobalStoreB128(vOff, vAcc0+0, sPartLo, 0)
	a.GlobalStoreB128(vOff, vAcc0+4, sPartLo, 16)

	// Unconditional epilogue: lane 0 writes (vMax, vSum) via GlobalStoreB64.
	a.Label("epilogue")
	a.VCmpEqU32(rdna4.SImm(0), vLane)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SMulI32Lit(sTmp0, sSlotIdx, QSAAttentionSplitPartStrideF32*4)
	a.VMovB32(vOff, sTmp0)
	a.VMovB32(vPK0+0, rdna4.VReg(vMax))
	a.VMovB32(vPK0+1, rdna4.VReg(vSum))
	a.GlobalStoreB64(vOff, vPK0, sPartLo, 256*4)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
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
		LDSBytes:    ldsSize,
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

// BuildQSAAttentionSealKVSplitKVReduceRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201)
// Wave32 kernel for QSAAttentionSealKVSplitKVReduce (Stage 2 of SealKV Split-KV Decode Attention).
// Grid = (24, T, 1), localX = 32 (1 Wave32 per Q head). ZERO LDS, ZERO barriers!
// Uses QSAAttentionSplitReducePushConst (32 bytes).
func BuildQSAAttentionSealKVSplitKVReduceRawSpec() rdna4.KernelSpec {
	const (
		sPartLo, sPartHi   = 4, 5   // 0x00
		sQFullLo, sQFullHi = 6, 7   // 0x08
		sOutLo, sOutHi     = 8, 9   // 0x10
		sNumSplits         = 10     // 0x18
		sPad               = 11     // 0x1C
		sQH                = 12
		sTok               = 13
		sHeadBase          = 14
		sS                 = 15
		sWs                = 16
		sPermX4Lo          = 17
		sPermX4Hi          = 18
		sPermX8Lo          = 19
		sPermX8Hi          = 20
		sIdentLo           = 21
		sIdentHi           = 22
		sLog2E             = 23
		sNegHuge           = 24
		sInv16             = 25
		sSaveExec          = 26
		sTmp0              = 27
		sTmp1              = 28
		sIsHiMask          = 29
		sGateBase          = 30
		sOutBase           = 31
		sSignMask          = 32
	)

	const (
		vLane  = 0
		vAcc0  = 4  // 4..11 (8 f32 accumulators)
		vTmp0  = 12 // 12..19 (8 f32 load / FWHT scratch)
		vMVal  = 20
		vLVal  = 21
		vMMax  = 22
		vWVal  = 23
		vTotL  = 24
		vInvL  = 25
		vWOut  = 26
		vOff   = 27
		vT0    = 28
		vT1    = 29
		vT2    = 30
		vT3    = 31
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLane, rdna4.VReg(0))
	a.SMovB32(sQH, rdna4.RegTTmp9)
	a.SAndB32Lit(sTok, rdna4.RegTTmp7, 0xFFFF)

	a.SLoadB256(sPartLo, 0, 0x00)
	a.SWaitKMCnt(0)

	a.SMovB32Lit(sPermX4Lo, 0x32107654)
	a.SMovB32Lit(sPermX4Hi, 0xBA98FEDC)
	a.SMovB32Lit(sPermX8Lo, 0xFEDCBA98)
	a.SMovB32Lit(sPermX8Hi, 0x76543210)
	a.SMovB32Lit(sIdentLo, 0x76543210)
	a.SMovB32Lit(sIdentHi, 0xFEDCBA98)
	a.SMovB32Lit(sLog2E, math.Float32bits(math.Log2E))
	a.SMovB32Lit(sNegHuge, math.Float32bits(-1e30))
	a.SMovB32Lit(sInv16, math.Float32bits(1.0/16.0))

	// headBase = (tok * 24 + qh) * numSplits
	a.SMulI32(sHeadBase, sTok, rdna4.SImm(24))
	a.SAddCoU32(sHeadBase, sHeadBase, sQH)
	a.SMulI32(sHeadBase, sHeadBase, sNumSplits)

	// Load (m, l) for lane < numSplits via GlobalLoadB64 (zero LDS!).
	a.VCmpGtU32(sNumSplits, vLane) // lane < numSplits
	a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vLane), rdna4.RegVccLo)
	a.VAddNcU32(vOff, sHeadBase, vT0)
	a.VMulLoU32Lit(vOff, rdna4.VReg(vOff), QSAAttentionSplitPartStrideF32*4)
	a.GlobalLoadB64(vMVal, vOff, sPartLo, 256*4) // vMVal, vLVal
	a.SWaitLoadCnt(0)

	a.VCmpGtU32(sNumSplits, vLane)
	a.VCndMaskB32E64(vMVal, sNegHuge, rdna4.VReg(vMVal), rdna4.RegVccLo)
	a.VCndMaskB32E64(vLVal, rdna4.SImm(0), rdna4.VReg(vLVal), rdna4.RegVccLo)

	// isActive = (lVal > 0.0f)
	a.VCmpLtF32(rdna4.SImm(0), vLVal)
	a.SMovB32(sSaveExec, rdna4.RegVccLo) // isActive mask
	a.VCndMaskB32E64(vMMax, sNegHuge, rdna4.VReg(vMVal), sSaveExec)
	emitWave32MaxF32(a, vMMax, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)

	a.VSubF32(vWVal, rdna4.VReg(vMVal), vMMax)
	a.VMulF32(vWVal, sLog2E, vWVal)
	a.VExpF32(vWVal, rdna4.VReg(vWVal))
	a.VCndMaskB32E64(vWVal, rdna4.SImm(0), rdna4.VReg(vWVal), sSaveExec)

	a.VMulF32(vTotL, rdna4.VReg(vLVal), vWVal)
	emitWave32SumF32(a, vTotL, vT0, sPermX4Lo, sPermX4Hi, sPermX8Lo, sPermX8Hi)
	emitExactFDiv32(a, vInvL, rdna4.SFltPos1, vTotL, vT0, vT1, vT2)
	a.VCmpLtF32(rdna4.SImm(0), vTotL)
	a.VCndMaskB32E64(vInvL, rdna4.SImm(0), rdna4.VReg(vInvL), rdna4.RegVccLo)
	a.VMulF32(vWOut, rdna4.VReg(vWVal), vInvL)

	// Accumulate weighted partials directly from registers via VReadLaneB32.
	for j := uint32(0); j < 8; j++ {
		a.VMovB32(vAcc0+j, rdna4.SImm(0))
	}
	a.SMovB32(sS, rdna4.SImm(0))
	a.Label("reduce_loop")
	a.SCmpLtU32(sS, sNumSplits)
	a.SCBranchSCC0("reduce_done")
	a.VReadLaneB32(sWs, vWOut, sS)
	// Positive finite IEEE-754 float has sign bit 0 and magnitude > 0 <=> signed i32 > 0!
	a.SCmpGtI32(sWs, rdna4.SImm(0))
	a.SCBranchSCC0("reduce_next")
	a.SAddCoU32(sTmp0, sHeadBase, sS)
	a.SMulI32Lit(sTmp0, sTmp0, QSAAttentionSplitPartStrideF32*4)
	a.VLshlrevB32(vOff, rdna4.SImm(2), vLane)
	a.VAddNcU32(vOff, sTmp0, vOff)
	a.SClause(7)
	for j := uint32(0); j < 8; j++ {
		a.GlobalLoadB32(vTmp0+j, vOff, sPartLo, int32(j*32*4))
	}
	a.SWaitLoadCnt(0)
	for j := uint32(0); j < 8; j += 2 {
		a.VDualFmacF32(vAcc0+j, sWs, vTmp0+j, vAcc0+j+1, sWs, vTmp0+j+1)
	}
	a.Label("reduce_next")
	a.SAddCoU32(sS, sS, rdna4.SImm(1))
	a.SBranch("reduce_loop")
	a.Label("reduce_done")

	// Zero-LDS Inverse SealKV RHT: FWHT256(v * s) / 16
	// 1. Sign flip using sealSignMask[0..7]
	for j := uint32(0); j < 8; j++ {
		a.SMovB32Lit(sSignMask, sealSignMask[j])
		a.VMovB32(vT0, sSignMask)
		a.VLshrrevB32(vT0, rdna4.VReg(vLane), vT0)
		a.VAndB32(vT0, rdna4.SImm(1), vT0)
		a.VLshlrevB32(vT0, rdna4.SImm(31), vT0)
		a.VXorB32(vAcc0+j, rdna4.VReg(vT0), vAcc0+j)
	}

	// 2. Inter-lane FWHT butterflies (bits 0..4: XOR 1, 2, 4, 8, 16) — ZERO LDS!
	for b := uint32(0); b < 5; b++ {
		mask := uint32(1) << b
		a.VAndB32(vT0, rdna4.SImm(mask), vLane)
		a.VCmpNeU32(rdna4.SImm(0), vT0)
		a.SMovB32(sIsHiMask, rdna4.RegVccLo)
		for j := uint32(0); j < 8; j++ {
			switch b {
			case 0:
				a.VMovB32DPP(vTmp0+j, vAcc0+j, rdna4.DPPQuadPerm(1, 0, 3, 2))
			case 1:
				a.VMovB32DPP(vTmp0+j, vAcc0+j, rdna4.DPPQuadPerm(2, 3, 0, 1))
			case 2:
				a.VPermLane16B32(vTmp0+j, vAcc0+j, sPermX4Lo, sPermX4Hi)
			case 3:
				a.VPermLane16B32(vTmp0+j, vAcc0+j, sPermX8Lo, sPermX8Hi)
			case 4:
				a.VPermLaneX16B32(vTmp0+j, vAcc0+j, sIdentLo, sIdentHi)
			}
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualAddSubF32(vT0, rdna4.VReg(vTmp0+j), vAcc0+j, vT1, rdna4.VReg(vTmp0+j), vAcc0+j)
			a.VDualAddSubF32(vT2, rdna4.VReg(vTmp0+j+1), vAcc0+j+1, vT3, rdna4.VReg(vTmp0+j+1), vAcc0+j+1)
			a.VCndMaskB32E64(vAcc0+j, rdna4.VReg(vT0), rdna4.VReg(vT1), sIsHiMask)
			a.VCndMaskB32E64(vAcc0+j+1, rdna4.VReg(vT2), rdna4.VReg(vT3), sIsHiMask)
		}
	}

	// 3. Intra-lane FWHT butterflies (strides 1, 2, 4 -> j^1, j^2, j^4)
	for _, step := range []uint32{1, 2, 4} {
		switch step {
		case 1:
			for j := uint32(0); j < 8; j += 2 {
				a.VDualAddSubF32(vTmp0+j, rdna4.VReg(vAcc0+j), vAcc0+j+1, vTmp0+j+1, rdna4.VReg(vAcc0+j), vAcc0+j+1)
			}
		case 2:
			for _, base := range []uint32{0, 4} {
				a.VDualAddF32(vTmp0+base+0, rdna4.VReg(vAcc0+base+0), vAcc0+base+2, vTmp0+base+1, rdna4.VReg(vAcc0+base+1), vAcc0+base+3)
				a.VDualSubF32(vTmp0+base+2, rdna4.VReg(vAcc0+base+0), vAcc0+base+2, vTmp0+base+3, rdna4.VReg(vAcc0+base+1), vAcc0+base+3)
			}
		case 4:
			for j := uint32(0); j < 4; j += 2 {
				a.VDualAddF32(vTmp0+j, rdna4.VReg(vAcc0+j), vAcc0+j+4, vTmp0+j+1, rdna4.VReg(vAcc0+j+1), vAcc0+j+5)
				a.VDualSubF32(vTmp0+j+4, rdna4.VReg(vAcc0+j), vAcc0+j+4, vTmp0+j+5, rdna4.VReg(vAcc0+j+1), vAcc0+j+5)
			}
		}
		for j := uint32(0); j < 8; j += 2 {
			a.VDualMovB32(vAcc0+j, rdna4.VReg(vTmp0+j), vAcc0+j+1, rdna4.VReg(vTmp0+j+1))
		}
	}

	// 4. Multiply by 1/16, load gate[0..7], multiply by Sigmoid(gate), store outAddr.
	a.SMulI32Lit(sGateBase, sTok, 24*512*4)
	a.SLshlB32(sTmp0, sQH, rdna4.SImm(11)) // qh * 512 * 4
	a.SAddCoU32(sGateBase, sGateBase, sTmp0)
	a.SAddCoU32Lit(sGateBase, sGateBase, 256*4)

	a.SMulI32Lit(sOutBase, sTok, 24*256*4)
	a.SLshlB32(sTmp0, sQH, rdna4.SImm(10)) // qh * 256 * 4
	a.SAddCoU32(sOutBase, sOutBase, sTmp0)

	a.VLshlrevB32(vOff, rdna4.SImm(2), vLane)
	a.VAddNcU32(vT3, sGateBase, vOff)
	a.SClause(7)
	for j := uint32(0); j < 8; j++ {
		a.GlobalLoadB32(vTmp0+j, vT3, sQFullLo, int32(j*32*4))
	}
	a.SWaitLoadCnt(0)
	for j := uint32(0); j < 8; j++ {
		a.VMulF32(vAcc0+j, sInv16, vAcc0+j)
		emitSigmoidF32(a, vTmp0+j, vTmp0+j, sLog2E)
		a.VMulF32(vAcc0+j, rdna4.VReg(vAcc0+j), vTmp0+j)
	}
	a.VAddNcU32(vOff, sOutBase, vOff)
	a.SClause(7)
	for j := uint32(0); j < 8; j++ {
		a.GlobalStoreB32(vOff, vAcc0+j, sOutLo, int32(j*32*4))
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
