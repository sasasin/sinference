package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)
// BuildDecodeHCUpMixWMMADynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 WMMA kernel fusing hc_*_up [10240 x 320 Q8_0 SoA] + HCMixUp.
//   - Grid = (160, 1, 1), localX = 128 (4 waves/WG = 1 HC channel c = subID per wave).
//   - Zero Split-K reduction & ZERO SBarrier inside the K-loop!
//   - 20 VWmmaF16F32 (5 tiles x 4 K-steps x 16 dims x 16 tokens) per wave.
//   - Coalesced 64-byte writes to X[t, d] (and ScopeSYS B128 to XHost[t, d] when writeHostX=true).
func BuildDecodeHCUpMixWMMADynRawSpec(writeHostX bool) rdna4.KernelSpec {
	const (
		D          = 2560
		K          = 320
		rowBytes   = (K / 32) * 34 // 340 B
		scaleBytes = (K / 32) * 2  // 20 B
		cRowStride = D * rowBytes  // 870,400 B
		loStride   = 648           // 320 FP16 (640 B) + 8 B pad
		wStride    = 136           // 64 FP16 (128 B) + 8 B pad
		ldsWBase   = 10368         // 16 * 648 = 10,368 B (reused as smemMix after K-loop!)
		waveWBytes = 16 * wStride  // 2,176 B/wave
		ldsTotal   = ldsWBase + 4*waveWBytes // 19,072 B
	)
	suf := ""
	if writeHostX {
		suf = "_host"
	}
	name := "decode_hc_up_mix_wmma_dyn" + suf

	const (
		sWUpLo, sWUpHi     = 4, 5
		sLoLo, sLoHi       = 6, 7
		sXNLo, sXNHi       = 8, 9
		sXLo, sXHi         = 10, 11
		sXHostLo, sXHostHi = 12, 13
		sBatchT            = 14
		sSubID             = 15
		sWScLo, sWScHi     = 16, 17
		sWQsLo, sWQsHi     = 18, 19
		sDBase             = 20
		sNegLog2E          = 21
		sQuarter           = 22
		sSaveExec          = 23
		sTOkMask           = 24
		sTmp0              = 25
		sTmp1              = 26
		sKTile             = 27
		sXNBaseLo, sXNBaseHi = 28, 29
		sHostOff           = 30
	)

	// VGPR map (64 VGPRs -> W/SM=16!):
	const (
		vAccC    = 0  // 0..7
		vPrefQ0  = 8  // 8..11 (rows 0..7, 4x B128 across 32 lanes)
		vPrefQ1  = 12 // 12..15 (rows 8..15)
		vCurQ0   = 16 // 16..19
		vCurQ1   = 20 // 20..23
		vMatA    = 24 // 24..27
		vMatB    = 28 // 28..31
		vMatA2   = 32 // 32..35 (ping-pong)
		vMatB2   = 36 // 36..39 (ping-pong)
		vPrefD0  = 40
		vPrefD1  = 41
		vCurD0   = 42
		vCurD1   = 43
		vLid     = 44
		vLane    = 45
		vQsOff   = 46
		vScOff   = 47
		vSmWrW   = 48
		vRdWOff  = 49
		vRdLoOff = 50
		vSmLoWr  = 51
		vXNOff   = 52
		vT0      = 53
		vT1      = 54
		vT2      = 55
		vT3      = 56
		vT4      = 57
		vT5      = 58
		vLoBase  = 59
		vTmpX    = 60
		vTmpY    = 61
		vT6      = 62
		vT7      = 63
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wg (0..159)
	a.SLoadB128(sWUpLo, 0, 0x00) // WUpAddr, LoAddr
	a.SLoadB128(sXNLo, 0, 0x10)  // XNAddr, XAddr
	a.SLoadB128(sXHostLo, 0, 0x20) // XHostAddr, BatchT, Pad
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vT0)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.SLshlB32(sDBase, 2, rdna4.SImm(4)) // wg * 16

	// Compute wave c's Q8_0 SoA weight pointers: (subID * 2560 + wg * 16) * 340
	a.SMulI32Lit(sTmp0, sSubID, cRowStride)
	a.SMulI32Lit(sTmp1, sDBase, rowBytes)
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SAddCoU32(sWScLo, sWUpLo, sTmp0)
	a.SAddCoCiU32(sWScHi, sWUpHi, rdna4.SImm(0))
	a.SAddCoU32(sWQsLo, sWScLo, rdna4.SImm(scaleBytes))
	a.SAddCoCiU32(sWQsHi, sWScHi, rdna4.SImm(0))

	// Weight loader offsets (ALL 32 lanes active: r8 = lane>>2 [0..7], c4 = lane&3 [0..3]):
	a.VLshrrevB32(vT1, rdna4.SImm(2), vLane) // r8 (0..7)
	a.VAndB32(vT2, rdna4.SImm(3), vLane)     // c4 (0..3)
	a.SMovB32Lit(sTmp0, rowBytes)
	a.VMulLoU32(vT3, rdna4.VReg(vT1), sTmp0)
	a.VLshlrevB32(vT4, rdna4.SImm(4), vT2) // c4 * 16 B
	a.VAddNcU32(vQsOff, rdna4.VReg(vT3), vT4)
	a.VLshrrevB32(vT4, rdna4.SImm(1), vT2) // c4 >> 1 (0..1 Q8 block)
	a.VLshlrevB32(vT4, rdna4.SImm(1), vT4) // * 2 B
	a.VAddNcU32(vScOff, rdna4.VReg(vT3), vT4)

	// vSmWrW = ldsWBase + subID*waveWBytes + r8*wStride + c4*32
	a.VLshlrevB32(vT4, rdna4.SImm(5), vT2) // c4 * 32 B (16 FP16s)
	a.VMadU32U24Lit(vSmWrW, rdna4.VReg(vT1), wStride, rdna4.VReg(vT4))
	a.SMulI32Lit(sTmp0, sSubID, waveWBytes)
	a.VAddNcU32(vSmWrW, sTmp0, vSmWrW)
	a.VAddNcU32Lit(vSmWrW, ldsWBase, vSmWrW)

	// Issue tile 0 weight load FIRST (overlaps prologue smemLo load!)
	emitLoadW64 := func(q0, q1, d0, d1 uint32) {
		a.SClause(3)
		a.GlobalLoadB128Ex(q0, vQsOff, sWQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(q1, vQsOff, sWQsLo, 8*rowBytes, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16(d0, vScOff, sWScLo, 0)
		a.GlobalLoadU16(d1, vScOff, sWScLo, 8*rowBytes)
	}
	// Prologue: cooperatively load & pack lo[0..BatchT-1, 0..319] -> smemLo (zero-pad t >= BatchT to 16!)
	// 128 threads: tLd = lid >> 3 (0..15), kLd = lid & 7 (0..7); 10 iters of 8 Vec4s = 80 Vec4s = 320 F32s.
	a.VLshrrevB32(vT1, rdna4.SImm(3), vLid) // tLd (0..15)
	a.VAndB32(vT2, rdna4.SImm(7), vLid)     // kLd (0..7)
	a.VCmpGtU32(sBatchT, vT1)
	a.SMovB32(sTOkMask, rdna4.RegVccLo)
	a.SMovB32Lit(sTmp0, K*4)
	a.VMulLoU32(vLoBase, rdna4.VReg(vT1), sTmp0)
	a.VLshlrevB32(vT3, rdna4.SImm(4), vT2) // kLd * 16 B
	a.VAddNcU32(vLoBase, rdna4.VReg(vLoBase), vT3)
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT2) // kLd * 8 B (4 FP16s)
	a.VMadU32U24Lit(vSmLoWr, rdna4.VReg(vT1), loStride, rdna4.VReg(vT3))

	// Zero-pad inactive rows (tLd >= BatchT)
	a.SNotB32(sTmp0, sTOkMask)
	a.SAndSaveExecB32(sSaveExec, sTmp0)
	a.SCBranchExecZ("skip_lo_zero")
	a.VMovB32(vMatA+0, rdna4.SImm(0))
	a.VMovB32(vMatA+1, rdna4.SImm(0))
	for g := uint32(0); g < 10; g++ {
		a.DSStoreB64(vSmLoWr, vMatA, uint16(g*64))
	}
	a.Label("skip_lo_zero")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Load active lo rows with ping-pong double buffering (buf0=vMatA/B, buf1=vMatA2/B2)
	a.SAndSaveExecB32(sSaveExec, sTOkMask)
	a.SCBranchExecZ("skip_lo_ld")
	loBufA := [2]uint32{vMatA, vMatA2}
	loBufB := [2]uint32{vMatB, vMatB2}
	emitStoreLoPair := func(bA, bB uint32, g uint32) {
		a.VCvtPkRtzF16F32(bA+0, rdna4.VReg(bA+0), bA+1)
		a.VCvtPkRtzF16F32(bA+1, rdna4.VReg(bA+2), bA+3)
		a.VCvtPkRtzF16F32(bB+0, rdna4.VReg(bB+0), bB+1)
		a.VCvtPkRtzF16F32(bB+1, rdna4.VReg(bB+2), bB+3)
		a.SClause(1)
		a.DSStoreB64(vSmLoWr, bA, uint16(g*64))
		a.DSStoreB64(vSmLoWr, bB, uint16((g+1)*64))
	}
	a.SClause(1)
	a.GlobalLoadB128(loBufA[0], vLoBase, sLoLo, 0)
	a.GlobalLoadB128(loBufB[0], vLoBase, sLoLo, 128)
	for g := uint32(0); g < 10; g += 2 {
		cur := (g / 2) & 1
		if g+2 < 10 {
			nxt := cur ^ 1
			a.SClause(1)
			a.GlobalLoadB128(loBufA[nxt], vLoBase, sLoLo, int32((g+2)*128))
			a.GlobalLoadB128(loBufB[nxt], vLoBase, sLoLo, int32((g+3)*128))
			a.SWaitLoadCnt(2)
		} else {
			a.SWaitLoadCnt(0)
		}
		emitStoreLoPair(loBufA[cur], loBufB[cur], g)
	}
	a.Label("skip_lo_ld")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Issue tile 0 weight fetch NOW so it overlaps with WMMA offset math, acc zeroing, and SBarrier!
	emitLoadW64(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)

	// WMMA LDS read offsets:
	//   vRdWOff  = ldsWBase + subID*waveWBytes + (lane & 15)*wStride + ((lane>>4)&1)*16
	//   vRdLoOff = (lane & 15)*loStride + ((lane>>4)&1)*16
	a.VAndB32(vT1, rdna4.SImm(15), vLane)
	a.VLshrrevB32(vT2, rdna4.SImm(4), vLane)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)
	a.VMadU32U24Lit(vRdLoOff, rdna4.VReg(vT1), loStride, rdna4.VReg(vT2))
	a.VMadU32U24Lit(vRdWOff, rdna4.VReg(vT1), wStride, rdna4.VReg(vT2))
	a.SMulI32Lit(sTmp0, sSubID, waveWBytes)
	a.VAddNcU32(vRdWOff, sTmp0, vRdWOff)
	a.VAddNcU32Lit(vRdWOff, ldsWBase, vRdWOff)

	for r := uint32(0); r < 8; r++ {
		a.VMovB32(vAccC+r, rdna4.SImm(0))
	}

	// Ensure all smemLo writes are ready across waves (tile-0 weights stay in flight across SBarrier!)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Helper: dequant 1 half (8 rows, 16 int8s/lane -> 8 FP16x2 u32s -> 2x DSStoreB128)
	// Uses VDualMulF32 (vT4=bank1, vT5=bank2) and packs directly into vMatA+0..3!
	emitDequant8 := func(vQ, vD uint32, dstOff uint16) {
		a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
		a.VMovB32(vT4, rdna4.VReg(vD))
		a.VMovB32(vT5, rdna4.VReg(vD))
		for half := uint32(0); half < 2; half++ {
			for dw := uint32(0); dw < 2; dw++ {
				w := half*2 + dw
				a.VBfeI32(vT0, rdna4.VReg(vQ+w), rdna4.SImm(0), rdna4.SImm(8))
				a.VBfeI32(vT1, rdna4.VReg(vQ+w), rdna4.SImm(8), rdna4.SImm(8))
				a.VBfeI32(vT2, rdna4.VReg(vQ+w), rdna4.SImm(16), rdna4.SImm(8))
				a.VBfeI32(vT3, rdna4.VReg(vQ+w), rdna4.SImm(24), rdna4.SImm(8))
				a.VCvtF32I32(vT0, rdna4.VReg(vT0))
				a.VCvtF32I32(vT1, rdna4.VReg(vT1))
				a.VCvtF32I32(vT2, rdna4.VReg(vT2))
				a.VCvtF32I32(vT3, rdna4.VReg(vT3))
				a.VDualMulF32(vT0, rdna4.VReg(vT4), vT0, vT1, rdna4.VReg(vT5), vT1)
				a.VDualMulF32(vT2, rdna4.VReg(vT4), vT2, vT3, rdna4.VReg(vT5), vT3)
				if dw == 0 {
					a.VCvtPkRtzF16F32(vMatA+0, rdna4.VReg(vT0), vT1)
					a.VCvtPkRtzF16F32(vMatA+1, rdna4.VReg(vT2), vT3)
				} else {
					a.VCvtPkRtzF16F32(vMatA+2, rdna4.VReg(vT0), vT1)
					a.VCvtPkRtzF16F32(vMatA+3, rdna4.VReg(vT2), vT3)
					a.DSStoreB128(vSmWrW, vMatA, dstOff+uint16(half*16))
				}
			}
		}
	}

	// 5 unrolled K-tiles x 64 cols = 320 cols (ZERO SBarrier inside K-loop!)
	for kt := uint32(0); kt < 5; kt++ {
		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 4; i++ {
			a.VMovB32(vCurQ0+i, rdna4.VReg(vPrefQ0+i))
			a.VMovB32(vCurQ1+i, rdna4.VReg(vPrefQ1+i))
		}
		a.VMovB32(vCurD0, rdna4.VReg(vPrefD0))
		a.VMovB32(vCurD1, rdna4.VReg(vPrefD1))

		if kt < 4 {
			a.SAddCoU32(sWQsLo, sWQsLo, rdna4.SImm(64))
			a.SAddCoCiU32(sWQsHi, sWQsHi, rdna4.SImm(0))
			a.SAddCoU32(sWScLo, sWScLo, rdna4.SImm(4))
			a.SAddCoCiU32(sWScHi, sWScHi, rdna4.SImm(0))
			emitLoadW64(vPrefQ0, vPrefQ1, vPrefD0, vPrefD1)
		}

		emitDequant8(vCurQ0, vCurD0, 0)
		emitDequant8(vCurQ1, vCurD1, 8*wStride)
		a.SWaitDSCnt(0)

		loBase := uint16(kt * 128)
		a.SClause(3)
		a.DSLoadB128(vMatA, vRdWOff, 0)
		a.DSLoadB128(vMatB, vRdLoOff, loBase+0)
		a.DSLoadB128(vMatA2, vRdWOff, 32)
		a.DSLoadB128(vMatB2, vRdLoOff, loBase+32)
		a.SWaitDSCnt(2)
		a.VWmmaF16F32(vAccC, vMatA, vMatB, vAccC)
		a.SWaitDSCnt(0)
		a.VWmmaF16F32(vAccC, vMatA2, vMatB2, vAccC)

		a.SClause(3)
		a.DSLoadB128(vMatA, vRdWOff, 64)
		a.DSLoadB128(vMatB, vRdLoOff, loBase+64)
		a.DSLoadB128(vMatA2, vRdWOff, 96)
		a.DSLoadB128(vMatB2, vRdLoOff, loBase+96)
		a.SWaitDSCnt(2)
		a.VWmmaF16F32(vAccC, vMatA, vMatB, vAccC)
		a.SWaitDSCnt(0)
		a.VWmmaF16F32(vAccC, vMatA2, vMatB2, vAccC)
	}

	// Barrier before reusing ldsLo[0..4095] as smemMix[4][16][16] f32!
	a.SBarrier()

	// Epilogue: each lane owns (t = lane & 15, dBase = ((lane>>4)&1)*8, e = 0..7)
	a.VAndB32(vT0, rdna4.SImm(15), vLane)     // t
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLane)  // 0 or 1
	a.VLshlrevB32(vT1, rdna4.SImm(3), vT1)    // dBase (0 or 8)
	a.VCmpGtU32(sBatchT, vT0)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("mix_store_skip")

	// sXNBase = XNAddr + (subID * D + wg*16) * 4
	a.SMulI32Lit(sTmp0, sSubID, D*4)
	a.SLshlB32(sTmp1, sDBase, rdna4.SImm(2))
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SAddCoU32(sXNBaseLo, sXNLo, sTmp0)
	a.SAddCoCiU32(sXNBaseHi, sXNHi, rdna4.SImm(0))

	// vXNOff = t * 10240 * 4 + dBase * 4
	a.VLshlrevB32(vT2, rdna4.SImm(2), vT1)
	a.VMadU32U24Lit(vXNOff, rdna4.VReg(vT0), 10240*4, rdna4.VReg(vT2))

	// Load all 8 XN floats for this lane
	a.SClause(1)
	a.GlobalLoadB128(vMatA+0, vXNOff, sXNBaseLo, 0)
	a.GlobalLoadB128(vMatB+0, vXNOff, sXNBaseLo, 16)
	a.SWaitLoadCnt(0)

	// Store sigmoid(vAccC[e]) * xn[e] into smemMix[subID*1024 + t*64 + (dBase+e)*4]
	a.SMovB32Lit(sNegLog2E, 0xBFB8AA3B)
	a.VLshlrevB32(vT3, rdna4.SImm(6), vT0) // t * 64
	a.VAddNcU32(vT3, rdna4.VReg(vT3), vT2) // t*64 + dBase*4
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(10)) // subID * 1024
	a.VAddNcU32(vT3, sTmp0, vT3)
	for e := uint32(0); e < 8; e++ {
		vXn := vMatA + e
		if e >= 4 {
			vXn = vMatB + (e - 4)
		}
		a.VMulF32(vTmpX, sNegLog2E, vAccC+e)
		a.VExpF32(vTmpX, rdna4.VReg(vTmpX))
		a.VAddF32(vTmpX, rdna4.SFltPos1, vTmpX)
		a.VRcpF32(vTmpX, rdna4.VReg(vTmpX))
		a.VMulF32(vTmpX, rdna4.VReg(vXn), vTmpX)
		a.DSStoreB32(vT3, vTmpX, uint16(e*4))
	}
	a.Label("mix_store_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	a.SWaitDSCnt(0)
	a.SBarrier()

	// Final reduce across c=0..3 & coalesced write to X[t, wg*16 + d] (+ optional ScopeSYS XHost)!
	// Each wave handles 4 tokens: t = subID*4 .. subID*4+3; lanes 0..15 own d = 0..15 (1x 64B cache line!).
	a.SMovB32Lit(sQuarter, 0x3E800000)
	a.SLshlB32(sHostOff, 2, rdna4.SImm(6)) // wg * 64 B
	a.SLshlB32(sTmp0, sDBase, rdna4.SImm(2))
	a.VAndB32(vT0, rdna4.SImm(15), vLane) // dLocal (0..15)
	a.VLshlrevB32(vT1, rdna4.SImm(2), vT0) // dLocal * 4 B

	for dt := uint32(0); dt < 4; dt++ {
		a.SLshlB32(sTmp1, sSubID, rdna4.SImm(2))
		a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(dt)) // t = subID*4 + dt
		a.SCmpLtU32(sTmp1, sBatchT)
		a.SCBranchSCC0(fmt.Sprintf("out_done_%d", dt))

		a.VCmpGtU32(rdna4.SImm(16), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(6)) // t * 64 B inside smemMix
		a.VAddNcU32(vT2, sTmp1, vT1)
		a.SClause(3)
		a.DSLoadB32(vMatA+0, vT2, 0)
		a.DSLoadB32(vMatA+1, vT2, 1024)
		a.DSLoadB32(vMatA+2, vT2, 2048)
		a.DSLoadB32(vMatA+3, vT2, 3072)
		a.SWaitDSCnt(0)
		a.VAddF32(vMatA+0, rdna4.VReg(vMatA+0), vMatA+1)
		a.VAddF32(vMatA+2, rdna4.VReg(vMatA+2), vMatA+3)
		a.VAddF32(vMatA+0, rdna4.VReg(vMatA+0), vMatA+2)
		a.VMulF32(vMatA+0, sQuarter, vMatA+0)
		if writeHostX {
			// Save reduced sum back into smemMix[0] for coalesced B128 ScopeSYS write!
			a.DSStoreB32(vT2, vMatA+0, 0)
		}

		// Store X[t, wg*16 + dLocal]
		a.SLshlB32(sTmp1, sSubID, rdna4.SImm(2))
		a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(dt))
		a.SMulI32Lit(sTmp1, sTmp1, D*4)
		a.SAddCoU32(sTmp1, sTmp1, sHostOff)
		a.VAddNcU32(vT3, sTmp1, vT1)
		a.GlobalStoreB32(vT3, vMatA+0, sXLo, 0)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		if writeHostX {
			a.SWaitDSCnt(0)
			a.VCmpGtU32(rdna4.SImm(4), vLane)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
			a.VLshlrevB32(vT3, rdna4.SImm(4), vLane) // lane * 16 B
			a.SLshlB32(sTmp1, sSubID, rdna4.SImm(2))
			a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(dt))
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(6)) // t * 64 B
			a.VAddNcU32(vT2, sTmp1, vT3)
			a.DSLoadB128(vMatB, vT2, 0)
			a.SWaitDSCnt(0)
			a.SLshlB32(sTmp1, sSubID, rdna4.SImm(2))
			a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(dt))
			a.SMulI32Lit(sTmp1, sTmp1, D*4)
			a.SAddCoU32(sTmp1, sTmp1, sHostOff)
			a.VAddNcU32(vT3, sTmp1, vT3)
			a.GlobalStoreB128Ex(vT3, vMatB, sXHostLo, 0, 0, rdna4.ScopeSYS)
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		a.Label(fmt.Sprintf("out_done_%d", dt))
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCUpMixWMMADynRawSpec(%v): %v", writeHostX, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   64,
		SGPRCount:   40,
		LDSBytes:    ldsTotal,
		KernargSize: 48,
		MaxWGSize:   128,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildDecodeRouterShDotDynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 kernel fusing Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32).
//   - Grid = (128, 1, 1), localX = 256 (8 waves/WG = 16 waves/CU on R9700!).
//   - 4 rows/WG x 2 K-halves (5 iters x 256 floats/half), cooperative exact-FP32 LDS smemX (16 KB).
//   - Exact FP32 accumulation -> bit-exact T=1 == T=2..16 for Gate A.
func BuildDecodeRouterShDotDynRawSpec() rdna4.KernelSpec {
	const D = 2560
	const (
		sXLo, sXHi         = 4, 5
		sWRtrLo, sWRtrHi   = 6, 7
		sRtrOutLo, sRtrHi  = 8, 9
		sWShLo, sWShHi     = 10, 11
		sShOutLo, sShOutHi = 12, 13
		sBatchT            = 14
		sSubID             = 15 // 0..7
		sRLocal            = 16 // 0..3
		sKHalf             = 17 // 0..1
		sRow               = 18
		sIsShWave          = 19
		sWRowLo, sWRowHi   = 20, 21
		sWShPtrLo, sWShPtrHi = 22, 23
		sIter              = 24
		sTmp0              = 25
		sTmp1              = 26
		sLim               = 27
		sHasNext           = 28
		sTokXLo, sTokXHi   = 30, 31
		sHalfOff           = 32 // kHalf * 8192 B (smemX slice)
	)

	// LDS map (16,704 B -> 2 WGs/CU = 16 waves/CU!):
	//   [0 .. 8191]      : smemX0 (8 tokens x 256 F32 = 8,192 B for kHalf=0)
	//   [8192 .. 16383]  : smemX1 (8 tokens x 256 F32 = 8,192 B for kHalf=1)
	//   [16384 .. 16703] : smemRed (5 rows x 16 tokens x 4 B = 320 B)
	const ldsRed uint16 = 16384

	// VGPR map (80 VGPRs <= 96 -> W/SM=16!):
	const (
		vAcc   = 0  // 0..15
		vShAcc = 16 // 16..31 (wg==0 && rLocal==0 only)
		vPrefW = 32 // 32..39
		vCurW  = 40 // 40..47
		vShW   = 48 // 48..55
		vX0    = 56 // 56..63 (bank 0..3)
		vLid   = 64
		vLane  = 65
		vOff0  = 66 // lane * 16 B (0..496)
		vTmp0  = 67
		vTmp1  = 68
		vOff1  = 69
		vX1    = 70 // 70..77 (bank 2,3,0,1 -> always diff bank from vX0!)
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wg (0..127)
	a.SLoadB128(sXLo, 0, 0x00)   // XAddr, WRouterAddr
	a.SLoadB128(sRtrOutLo, 0, 0x10)
	a.SLoadB128(sShOutLo, 0, 0x20) // ShDotOutAddr, BatchT, Pad
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(vTmp0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vTmp0)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vOff0, rdna4.SImm(4), vLane)

	a.SAndB32(sRLocal, sSubID, rdna4.SImm(3))
	a.SLshrB32(sKHalf, sSubID, rdna4.SImm(2))
	a.SLshlB32(sRow, 2, rdna4.SImm(2))
	a.SAddCoU32(sRow, sRow, sRLocal)
	a.SCmpEqU32(sRow, rdna4.SImm(0))
	a.SCSelectB32(sIsShWave, rdna4.SImm(1), rdna4.SImm(0))

	a.SLshlB32(sHalfOff, sKHalf, rdna4.SImm(13)) // 8192 B

	// W pointer: row * D*4 + kHalf * 1280*4
	a.SMulI32Lit(sTmp0, sRow, D*4)
	a.SMulI32Lit(sTmp1, sKHalf, (D/2)*4)
	a.SAddCoU32(sTmp0, sTmp0, sTmp1)
	a.SAddCoU32(sWRowLo, sWRtrLo, sTmp0)
	a.SAddCoCiU32(sWRowHi, sWRtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWShPtrLo, sWShLo, sTmp1)
	a.SAddCoCiU32(sWShPtrHi, sWShHi, rdna4.SImm(0))

	for t := uint32(0); t < 32; t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}

	emitLoadW256 := func(vDst, sAddrLo uint32) {
		a.SClause(1)
		a.GlobalLoadB128Ex(vDst+0, vOff0, sAddrLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vDst+4, vOff0, sAddrLo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)
	}

	// Cooperative load of up to 8 tokens (tStart..tStart+7) x 256 floats per K-half into smemX[kHalf*8192]!
	// 4 waves (rLocal = 0..3) each load tokens rLocal and rLocal+4 (2x B128 per token).
	emitLoadSmemX8 := func(tStart uint32, tag string) {
		for p := uint32(0); p < 2; p++ {
			a.SAddCoU32(sTmp0, sRLocal, rdna4.SImm(tStart+p*4))
			a.SCmpLtU32(sTmp0, sBatchT)
			a.SCBranchSCC0(fmt.Sprintf("%s_sk%d", tag, p))
			a.SMulI32Lit(sTmp1, sTmp0, D*4)
			a.SAddCoU32(sTokXLo, sXLo, sTmp1)
			a.SAddCoCiU32(sTokXHi, sXHi, rdna4.SImm(0))
			a.SMulI32Lit(sTmp1, sKHalf, (D/2)*4)
			a.SAddCoU32(sTokXLo, sTokXLo, sTmp1)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
			a.SMulI32Lit(sTmp1, sIter, 1024)
			a.SAddCoU32(sTokXLo, sTokXLo, sTmp1)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
			a.SClause(1)
			a.GlobalLoadB128(vX0+0, vOff0, sTokXLo, 0)
			a.GlobalLoadB128(vX0+4, vOff0, sTokXLo, 512)
			a.SLshlB32(sTmp1, sRLocal, rdna4.SImm(10)) // rLocal * 1024 B
			a.SAddCoU32(sTmp1, sTmp1, sHalfOff)
			a.VAddNcU32(vOff1, sTmp1, vOff0)
			a.SWaitLoadCnt(0)
			a.SClause(1)
			a.DSStoreB128(vOff1, vX0+0, uint16(p*4096))
			a.DSStoreB128(vOff1, vX0+4, uint16(p*4096+512))
			a.Label(fmt.Sprintf("%s_sk%d", tag, p))
		}
	}

	emitDotSmemX := func(tBase uint32, tag string) {
		a.SMinU32(sLim, sBatchT, rdna4.SImm(tBase+8))
		a.SSubCoU32(sLim, sLim, rdna4.SImm(tBase))
		a.VAddNcU32(vOff1, sHalfOff, vOff0)
		// Ping-pong DSLoadB128 + paired-token VDualFmacF32 (0-ULP bit-exact K order, 2x FMA throughput!)
		for dt := uint32(0); dt < 8; dt += 2 {
			t := tBase + dt
			a.SCmpLeU32(sLim, rdna4.SImm(dt))
			a.SCBranchSCC1(tag + "_done")
			off0 := uint16(dt * 1024)
			off1 := uint16((dt + 1) * 1024)
			a.SClause(3)
			a.DSLoadB128(vX0+0, vOff1, off0)
			a.DSLoadB128(vX0+4, vOff1, off0+512)
			a.DSLoadB128(vX1+0, vOff1, off1)
			a.DSLoadB128(vX1+4, vOff1, off1+512)
			a.SWaitDSCnt(2) // wait for token dt (vX0)
			a.SCmpLeU32(sLim, rdna4.SImm(dt+1))
			a.SCBranchSCC1(fmt.Sprintf("%s_odd_%d", tag, dt))
			// Pair token dt (even) & dt+1 (odd) with VDualFmacF32!
			a.SWaitDSCnt(0) // wait for token dt+1 (vX1)
			for k := uint32(0); k < 8; k++ {
				a.VDualFmacF32(vAcc+t, rdna4.VReg(vCurW+k), vX0+k, vAcc+t+1, rdna4.VReg(vCurW+k), vX1+k)
			}
			a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("%s_noshp_%d", tag, dt))
			for k := uint32(0); k < 8; k++ {
				a.VDualFmacF32(vShAcc+t, rdna4.VReg(vShW+k), vX0+k, vShAcc+t+1, rdna4.VReg(vShW+k), vX1+k)
			}
			a.Label(fmt.Sprintf("%s_noshp_%d", tag, dt))
			a.SBranch(fmt.Sprintf("%s_pd_%d", tag, dt))
			a.Label(fmt.Sprintf("%s_odd_%d", tag, dt))
			for k := uint32(0); k < 8; k++ {
				a.VFmacF32(vAcc+t, rdna4.VReg(vCurW+k), vX0+k)
			}
			a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("%s_nosh_%d", tag, dt))
			for k := uint32(0); k < 8; k++ {
				a.VFmacF32(vShAcc+t, rdna4.VReg(vShW+k), vX0+k)
			}
			a.Label(fmt.Sprintf("%s_nosh_%d", tag, dt))
			a.Label(fmt.Sprintf("%s_pd_%d", tag, dt))
		}
		a.SWaitDSCnt(0)
		a.Label(tag + "_done")
	}

	// Prologue: issue iter 0 weight load!
	a.SMovB32(sIter, rdna4.SImm(0))
	emitLoadW256(vPrefW, sWRowLo)

	a.Label("rtr_iter_loop")
	emitLoadSmemX8(0, "rx0")
	a.SWaitLoadCnt(0)
	for i := uint32(0); i < 8; i++ {
		a.VMovB32(vCurW+i, rdna4.VReg(vPrefW+i))
	}
	a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_ld")
	emitLoadW256(vShW, sWShPtrLo)
	a.SWaitLoadCnt(0)
	a.Label("skip_sh_ld")

	a.SAddCoU32(sIter, sIter, rdna4.SImm(1))
	a.SAddCoU32Lit(sWRowLo, sWRowLo, 1024)
	a.SAddCoCiU32(sWRowHi, sWRowHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sWShPtrLo, sWShPtrLo, 1024)
	a.SAddCoCiU32(sWShPtrHi, sWShPtrHi, rdna4.SImm(0))
	a.SCmpLtU32(sIter, rdna4.SImm(5))
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpGtU32(sBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("skip_rtr_pref_top")
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_rtr_pref_top")
	emitLoadW256(vPrefW, sWRowLo)
	a.Label("skip_rtr_pref_top")

	emitDotSmemX(0, "rd0")

	a.SCmpLeU32(sBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("rtr_chunk_done")
	a.SBarrier()
	// sIter was already incremented for next iter, decrement briefly inside emitLoadSmemX8 offset!
	a.SSubCoU32(sIter, sIter, rdna4.SImm(1))
	emitLoadSmemX8(8, "rx1")
	a.SAddCoU32(sIter, sIter, rdna4.SImm(1))
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_rtr_pref_hi")
	emitLoadW256(vPrefW, sWRowLo)
	a.Label("skip_rtr_pref_hi")
	emitDotSmemX(8, "rd1")
	a.Label("rtr_chunk_done")

	a.SBarrier()
	a.SCmpEqU32(sHasNext, rdna4.SImm(1))
	a.SCBranchSCC1("rtr_iter_loop")

	// Epilogue: Wave32Reduce -> kHalf==1 writes smemRed -> SBarrier -> kHalf==0 adds & stores!
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vAcc+t, vTmp0)
	}
	a.Label("rred_done")
	a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_red")
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("shred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vShAcc+t, vTmp0)
	}
	a.Label("shred_done")
	a.Label("skip_sh_red")

	a.SCmpEqU32(sKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("skip_rred_wr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sRLocal, rdna4.SImm(6))
	a.VMovB32(vTmp0, sTmp0)
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rred_wr_done")
		}
		a.DSStoreB32(vTmp0, vAcc+t, ldsRed+uint16(t*4))
	}
	a.Label("rred_wr_done")
	a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_wr")
	a.VMovB32(vTmp0, rdna4.SImm(0))
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("sh_wr_done")
		}
		a.DSStoreB32(vTmp0, vShAcc+t, ldsRed+uint16(4*64+t*4))
	}
	a.Label("sh_wr_done")
	a.Label("skip_sh_wr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("skip_rred_wr")

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sKHalf, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sRLocal, rdna4.SImm(6))
	a.VMovB32(vTmp0, sTmp0)
	a.SLshlB32(sTmp1, sRow, rdna4.SImm(2))
	a.VMovB32(vOff1, sTmp1)
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rst_done")
		}
		a.DSLoadB32(vX0, vTmp0, ldsRed+uint16(t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(vX0, rdna4.VReg(vAcc+t), vX0)
		a.GlobalStoreB32(vOff1, vX0, sRtrOutLo, int32(t*512*4))
	}
	a.Label("rst_done")
	a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sh_st")
	a.VMovB32(vTmp0, rdna4.SImm(0))
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("shst_done")
		}
		a.DSLoadB32(vX0, vTmp0, ldsRed+uint16(4*64+t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(vX0, rdna4.VReg(vShAcc+t), vX0)
		a.GlobalStoreB32(vTmp0, vX0, sShOutLo, int32(t*4))
	}
	a.Label("shst_done")
	a.Label("skip_sh_st")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeRouterShDotDynRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "decode_router_shdot_dyn",
		VGPRCount:   80,
		SGPRCount:   40,
		LDSBytes:    16704,
		KernargSize: 48,
		MaxWGSize:   256,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
			{Offset: 0x28, Size: 4, Kind: 2},
			{Offset: 0x2C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(decode_router_shdot_dyn): %v", err))
	}
	return spec
}
