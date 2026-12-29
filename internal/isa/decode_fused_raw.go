package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildDecodeHCDownSiLURawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel for Y[t, r] = SiLU(0.25 * (W_q8_soa[r] . X[t])), Grid = (Rows, 1, 1), localX = 128.
// Uses 128-bit coalesced Q8_0 SoA weight loads (2048 cols/iter = 5 iters for cols=10240),
// software-pipelined weight prefetching, and zero-stall X double-buffering across tokens.
func BuildDecodeHCDownSiLURawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	name := fmt.Sprintf("decode_hc_down_silu_t%d", batchT)

	const (
		sWLo, sWHi       = 4, 5
		sXLo, sXHi       = 6, 7
		sYLo, sYHi       = 8, 9
		sRows            = 10
		sCols            = 11
		sNb              = 12
		sFull64          = 13
		sRem             = 14
		sRowBytes        = 15
		sScLo, sScHi     = 16, 17
		sQsLo, sQsHi     = 18, 19
		sCurXLo, sCurXHi = 20, 21
		sTokXLo, sTokXHi = 22, 23
		sColsBytes       = 24
		sB               = 25
		sHasNext         = 26
		sSubID           = 27
		sTmp0            = 28
		sTmp1            = 29
		sSaveExec        = 30
		sQuarter         = 31
		sNegLog2E        = 32
	)

	// VGPR layout (<= 72 VGPRs for batchT<=8 -> W/SM=16 full occupancy!):
	//   v[0 .. batchT-1] : vAcc[0..batchT-1]
	//   b = batchT:
	//     b+0..b+3   : vPrefQ[0..3]
	//     b+4        : vPrefD
	//     b+5..b+8   : vCurQ[0..3]
	//     b+9        : vCurD
	//     b+10..b+13 : vR[0..3]
	//     b+14..b+29 : vX0[0..15] (4 tokens x Vec4F32, or 4 words of T=1)
	//     b+30..b+45 : vX1[0..15] (ping-pong when batchT > 1)
	//     invariants : vLid, vQsOff, vScOff, vXOff, vTmp0, vTmp1
	// Keep exact FP32 VFmacF32 across all batchT so T=4..8 matches T=1 bit-for-bit (Gate A),
	// since HCDownSiLU is GDDR6 bandwidth-bound at T<=8 anyway (~10.6 us at T=4, ~18.5 us at T=6).
	useVDot2 := false
	b := uint32(batchT)
	var vDot uint32
	if useVDot2 {
		vDot = b
		b += uint32(batchT)
	}
	vPrefQ := b + 0
	vPrefD := b + 4
	vCurQ := b + 5
	vCurD := b + 9
	vR := b + 10
	vX0 := b + 14
	var vX1, vLid, vQsOff, vScOff, vXOff, vTmp0, vTmp1, vgprCount uint32
	if batchT == 1 {
		vLid = b + 30
		vQsOff = b + 31
		vScOff = b + 32
		vXOff = b + 33
		vTmp0 = b + 34
		vTmp1 = b + 35
		vgprCount = ((b + 36 + 7) / 8) * 8 // 40 VGPRs
	} else {
		vX1 = b + 30
		vLid = b + 46
		vQsOff = b + 47
		vScOff = b + 48
		vXOff = b + 49
		vTmp0 = b + 50
		vTmp1 = b + 51
		vgprCount = ((b + 52 + 7) / 8) * 8 // T=4: 56, T=6: 64, T=8: 72 (all W/SM=16!)
	}

	ldsBytes := uint32(batchT * 16)
	if ldsBytes < 16 {
		ldsBytes = 16
	}

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // row = wgIdX
	a.SLoadB128(sWLo, 0, 0x00)   // WAddr, XAddr
	a.SLoadB128(sYLo, 0, 0x10)   // YAddr, Rows, Cols
	a.SWaitKMCnt(0)

	a.SCmpGeU32(2, sRows)
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(vTmp0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vTmp0, rdna4.SImm(0))

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SCmpEqU32(sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SAndB32Lit(sFull64, sNb, 0xFFFFFFC0)
	a.SAndB32(sRem, sNb, rdna4.SImm(63))

	a.SMulI32Lit(sRowBytes, sNb, 34)
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))

	// sSc = WAddr + row * rowBytes; sQs = sSc + nb * 2
	a.SMulI32(sTmp0, 2, sRowBytes)
	a.SMulHiU32(sTmp1, 2, sRowBytes)
	a.SAddCoU32(sScLo, sWLo, sTmp0)
	a.SAddCoCiU32(sScHi, sWHi, sTmp1)
	a.SLshlB32(sTmp0, sNb, rdna4.SImm(1))
	a.SAddCoU32(sQsLo, sScLo, sTmp0)
	a.SAddCoCiU32(sQsHi, sScHi, rdna4.SImm(0))

	a.SMovB32(sCurXLo, sXLo)
	a.SMovB32(sCurXHi, sXHi)
	a.SMovB32(sB, rdna4.SImm(0))

	// vQsOff = lid * 16, vScOff = (lid >> 1) * 2, vXOff = lid * 64
	a.VLshlrevB32(vQsOff, rdna4.SImm(4), vLid)
	a.VLshrrevB32(vScOff, rdna4.SImm(1), vLid)
	a.VLshlrevB32(vScOff, rdna4.SImm(1), vScOff)
	a.VLshlrevB32(vXOff, rdna4.SImm(6), vLid)

	for t := uint32(0); t < uint32(batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}

	emitLoad2048 := func(q, d uint32) {
		a.SClause(1)
		a.GlobalLoadB128Ex(q, vQsOff, sQsLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadU16(d, vScOff, sScLo, 0)
	}
	emitDecodeWord := func(w uint32) {
		for k := uint32(0); k < 4; k++ {
			a.VBfeI32(vR+k, rdna4.VReg(vCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
		}
		for k := uint32(0); k < 4; k++ {
			a.VCvtF32I32(vR+k, rdna4.VReg(vR+k))
		}
		if useVDot2 {
			// Pack UNSCALED exact int8 weights (-128..+127) -> 0 weight underflow, apply vCurD in FP32!
			a.VCvtPkRtzF16F32(vR+0, rdna4.VReg(vR+0), vR+1)
			a.VCvtPkRtzF16F32(vR+1, rdna4.VReg(vR+2), vR+3)
		} else {
			for k := uint32(0); k < 4; k++ {
				a.VMulF32(vR+k, rdna4.VReg(vCurD), vR+k)
			}
		}
	}
	emitLoadToks := func(vDst uint32, tBase uint32, w uint32) {
		off := int32(w * 16)
		if tBase == 0 {
			a.SMovB32(sTokXLo, sCurXLo)
			a.SMovB32(sTokXHi, sCurXHi)
		} else {
			a.SMulI32(sTmp0, sColsBytes, rdna4.SImm(tBase))
			a.SAddCoU32(sTokXLo, sCurXLo, sTmp0)
			a.SAddCoCiU32(sTokXHi, sCurXHi, rdna4.SImm(0))
		}
		a.GlobalLoadB128(vDst+0, vXOff, sTokXLo, off)
		for dt := uint32(1); dt < 4; dt++ {
			t := tBase + dt
			if int(t) >= batchT {
				break
			}
			a.SAddCoU32(sTokXLo, sTokXLo, sColsBytes)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
			a.GlobalLoadB128(vDst+dt*4, vXOff, sTokXLo, off)
		}
	}
	emitZeroDots := func() {
		if useVDot2 {
			for t := uint32(0); t < uint32(batchT); t++ {
				a.VMovB32(vDot+t, rdna4.SImm(0))
			}
		}
	}
	emitApplyScaleDots := func() {
		if useVDot2 {
			for t := uint32(0); t < uint32(batchT); t++ {
				a.VFmacF32(t, rdna4.VReg(vCurD), vDot+t)
			}
		}
	}
	emitFMAToks := func(vSrc uint32, tBase uint32) {
		for dt := uint32(0); dt < 4; dt++ {
			t := tBase + dt
			if int(t) >= batchT {
				break
			}
			if useVDot2 {
				a.VCvtPkRtzF16F32(vR+2, rdna4.VReg(vSrc+dt*4+0), vSrc+dt*4+1)
				a.VCvtPkRtzF16F32(vR+3, rdna4.VReg(vSrc+dt*4+2), vSrc+dt*4+3)
				a.VDot2F32F16(vDot+t, rdna4.VReg(vR+0), rdna4.VReg(vR+2), rdna4.VReg(vDot+t))
				a.VDot2F32F16(vDot+t, rdna4.VReg(vR+1), rdna4.VReg(vR+3), rdna4.VReg(vDot+t))
			} else {
				for k := uint32(0); k < 4; k++ {
					a.VFmacF32(t, rdna4.VReg(vR+k), vSrc+dt*4+k)
				}
			}
		}
	}

	a.SCmpEqU32(sFull64, rdna4.SImm(0))
	a.SCBranchSCC1("tail_blocks")

	// Prologue: load first 2048-col tile
	emitLoad2048(vPrefQ, vPrefD)
	a.SWaitLoadCnt(0)

	// Main 64-block (2048-col) software-pipelined loop
	a.Label("blk64_loop")
	for i := uint32(0); i < 4; i++ {
		a.VMovB32(vCurQ+i, rdna4.VReg(vPrefQ+i))
	}
	a.VMovB32(vCurD, rdna4.VReg(vPrefD))

	a.SAddCoU32(sB, sB, rdna4.SImm(64))
	a.SAddCoU32Lit(sQsLo, sQsLo, 2048)
	a.SAddCoCiU32(sQsHi, sQsHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sScLo, sScLo, 128)
	a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
	a.SCmpLtU32(sB, sFull64)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	if batchT == 1 {
		a.SClause(3)
		a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
		a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 16)
		a.GlobalLoadB128(vX0+8, vXOff, sCurXLo, 32)
		a.GlobalLoadB128(vX0+12, vXOff, sCurXLo, 48)

		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("t1_skip_pref")
		emitLoad2048(vPrefQ, vPrefD)
		a.Label("t1_skip_pref")

		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("t1_wait0")
		a.SWaitLoadCnt(2)
		a.SBranch("t1_wait_done")
		a.Label("t1_wait0")
		a.SWaitLoadCnt(0)
		a.Label("t1_wait_done")

		for w := uint32(0); w < 4; w++ {
			emitDecodeWord(w)
			for k := uint32(0); k < 4; k++ {
				a.VFmacF32(0, rdna4.VReg(vR+k), vX0+w*4+k)
			}
		}
	} else {
		// L0-resident 4-token chunking (<= 32 KB active X per chunk -> fits 100% in RDNA4 32 KB L0 cache!):
		// Process tokens in chunks of 4 across w=0..3 reusing vCurQ[0..3] in VGPRs (64 VGPRs for T=6!),
		// issuing GDDR6 emitLoad2048 at w=2 of the final chunk.
		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		emitZeroDots()
		for tBase := uint32(0); tBase < uint32(batchT); tBase += 4 {
			isLast := int(tBase+4) >= batchT
			emitLoadToks(vX0, tBase, 0)
			emitLoadToks(vX1, tBase, 1)
			emitDecodeWord(0)
			a.SWaitLoadCnt(0)
			emitFMAToks(vX0, tBase)

			emitLoadToks(vX0, tBase, 2)
			emitDecodeWord(1)
			emitFMAToks(vX1, tBase)

			a.SWaitLoadCnt(0)
			emitLoadToks(vX1, tBase, 3)
			if isLast {
				a.SCmpEqU32(sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1("bat_skip_pref")
				emitLoad2048(vPrefQ, vPrefD)
				a.Label("bat_skip_pref")
			}

			emitDecodeWord(2)
			emitFMAToks(vX0, tBase)

			emitDecodeWord(3)
			if isLast {
				a.SCmpEqU32(sHasNext, rdna4.SImm(0))
				a.SCBranchSCC1("bat_wait0")
				a.SWaitLoadCnt(2)
				a.SBranch("bat_wait_done")
				a.Label("bat_wait0")
				a.SWaitLoadCnt(0)
				a.Label("bat_wait_done")
			} else {
				a.SWaitLoadCnt(0)
			}
			emitFMAToks(vX1, tBase)
		}
		emitApplyScaleDots()
	}

	a.SAddCoU32Lit(sCurXLo, sCurXLo, 8192)
	a.SAddCoCiU32(sCurXHi, sCurXHi, rdna4.SImm(0))
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("tail_blocks")
	a.SWaitLoadCnt(0)
	a.SBranch("blk64_loop")

	// Tail blocks (sRem = nb & 63 != 0)
	a.Label("tail_blocks")
	a.SCmpEqU32(sRem, rdna4.SImm(0))
	a.SCBranchSCC1("reduce_store")

	a.SLshlB32(sTmp0, sRem, rdna4.SImm(1))
	a.VCmpGtU32(sTmp0, vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("tail_restore")
	emitLoad2048(vCurQ, vCurD)
	if batchT == 1 {
		a.SClause(3)
		a.GlobalLoadB128(vX0+0, vXOff, sCurXLo, 0)
		a.GlobalLoadB128(vX0+4, vXOff, sCurXLo, 16)
		a.GlobalLoadB128(vX0+8, vXOff, sCurXLo, 32)
		a.GlobalLoadB128(vX0+12, vXOff, sCurXLo, 48)
		a.SWaitLoadCnt(0)
		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		for w := uint32(0); w < 4; w++ {
			emitDecodeWord(w)
			for k := uint32(0); k < 4; k++ {
				a.VFmacF32(0, rdna4.VReg(vR+k), vX0+w*4+k)
			}
		}
	} else {
		a.SWaitLoadCnt(0)
		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		emitZeroDots()
		for w := uint32(0); w < 4; w++ {
			emitDecodeWord(w)
			for tBase := uint32(0); tBase < uint32(batchT); tBase += 4 {
				emitLoadToks(vX0, tBase, w)
				a.SWaitLoadCnt(0)
				emitFMAToks(vX0, tBase)
			}
		}
		emitApplyScaleDots()
	}
	a.Label("tail_restore")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Reduce across 4 waves via LDS & apply SiLU(0.25 * sum)
	a.Label("reduce_store")
	for t := uint32(0); t < uint32(batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, t, vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1)) // lane 0 of each wave
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.VMovB32(vTmp0, sTmp0)
	for t := uint32(0); t < uint32(batchT); t++ {
		a.DSStoreB32(vTmp0, t, uint16(t*16))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1)) // thread 0 only
	a.VMovB32(vTmp0, rdna4.SImm(0))
	a.SMovB32Lit(sQuarter, 0x3E800000)  // 0.25f
	a.SMovB32Lit(sNegLog2E, 0xBFB8AA3B) // -log2(e)
	a.SLshlB32(sTmp0, 2, rdna4.SImm(2)) // row * 4 bytes
	a.SLshlB32(sTmp1, sRows, rdna4.SImm(2))
	for t := uint32(0); t < uint32(batchT); t++ {
		a.DSLoadB128(vR, vTmp0, uint16(t*16))
		a.SWaitDSCnt(0)
		a.VAddF32(vR+0, rdna4.VReg(vR+0), vR+1)
		a.VAddF32(vR+2, rdna4.VReg(vR+2), vR+3)
		a.VAddF32(vR+0, rdna4.VReg(vR+0), vR+2)
		a.VMulF32(vR+0, sQuarter, vR+0)      // x = 0.25 * sum
		a.VMulF32(vTmp1, sNegLog2E, vR+0)    // -x * log2(e)
		a.VExpF32(vTmp1, rdna4.VReg(vTmp1))  // exp(-x)
		a.VAddF32(vTmp1, rdna4.SFltPos1, vTmp1)
		a.VRcpF32(vTmp1, rdna4.VReg(vTmp1))  // sigmoid(x)
		a.VMulF32(vR+0, rdna4.VReg(vR+0), vTmp1)
		a.VMovB32(vTmp1, sTmp0)
		a.GlobalStoreB32(vTmp1, vR+0, sYLo, 0)
		if int(t+1) < batchT {
			a.SAddCoU32(sTmp0, sTmp0, sTmp1)
		}
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCDownSiLURawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   vgprCount,
		SGPRCount:   48,
		LDSBytes:    ldsBytes,
		KernargSize: 32,
		MaxWGSize:   128,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 4, Kind: 2},
			{Offset: 0x1C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildDecodeHCUpMixRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing hc_*_up (10240 x 320 Q8_0 SoA) + HCMixUp directly into X[t, d]
// (and 64-byte cacheline-aligned coalesced SCOPE_SYS PCIe writes to XHost[t, d] when writeHostX=true).
// Grid = (160, 1, 1), localX = 128 (4 waves x 4 dims/wave = 16 dims/WG -> 4x less lo traffic!).
func BuildDecodeHCUpMixRawSpec(batchT int, writeHostX bool) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const (
		D          = 2560
		K          = 320
		rowBytes   = (K / 32) * 34 // 340 B
		scaleBytes = (K / 32) * 2  // 20 B
		cRowStride = D * rowBytes  // 870,400 B between c and c+1
	)
	suffix := ""
	if writeHostX {
		suffix = "_host"
	}
	name := fmt.Sprintf("decode_hc_up_mix_t%d%s", batchT, suffix)

	const (
		sWUpLo, sWUpHi     = 4, 5
		sLoLo, sLoHi       = 6, 7
		sXNLo, sXNHi       = 8, 9
		sXLo, sXHi         = 10, 11
		sXHostLo, sXHostHi = 12, 13
		sSubID             = 14
		sD                 = 15
		sScLo, sScHi       = 16, 17
		sQsLo, sQsHi       = 18, 19
		sTmp0              = 20
		sTmp1              = 21
		sMask20            = 22
		sQuarter           = 23
		sNegLog2E          = 24
		sSaveExec          = 25
		sXNRowOff          = 26
		sDi                = 27
		sScBaseLo, sScBaseHi = 28, 29
		sQsBaseLo, sQsBaseHi = 30, 31
	)

	// LDS layout (FP16x2 lo -> HALF LDS size, HALF DSLoad traffic!):
	//   [0 .. batchT*640 - 1] : smemLo ([batchT, 320] FP16 = batchT * 640 B)
	//   if writeHostX: [batchT*640 .. batchT*640 + batchT*64 - 1] : smemHost ([batchT, 16] F32 = 64 B/tok!)
	ldsHostBase := uint16(batchT * K * 2)
	ldsBytes := uint32(batchT * K * 2)
	if writeHostX {
		ldsBytes += uint32(batchT * 64)
	}

	b := uint32(3 * batchT)
	vPrefQ := b + 0
	vPrefD := b + 4
	vCurQ := b + 5
	vCurD := b + 9
	vR := b + 10
	vLo0 := b + 14
	vLid := b + 30
	vLane := b + 31
	vQsOff := b + 32
	vScOff := b + 33
	vLoOff := b + 34
	vTmp0 := b + 35
	vTmp1 := b + 36
	vTmp2 := b + 37
	vgprCount := ((b + 38 + 7) / 8) * 8 // 64 VGPRs for batchT=8!

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wg (0..159)
	a.SLoadB128(sWUpLo, 0, 0x00) // WUpAddr, LoAddr
	a.SLoadB128(sXNLo, 0, 0x10)  // XNAddr, XAddr
	if writeHostX {
		a.SLoadB64(sXHostLo, 0, 0x20) // XHostAddr
	}
	a.SWaitKMCnt(0)

	// 1. Unrolled batched load of lo[0..batchT-1, 0..319] -> pack FP16x2 -> DSStoreB64!
	totalLoV4 := uint32(batchT * (K / 4))
	nLoChunks := (totalLoV4 + 127) / 128
	chunkRegs := [5]uint32{vLo0 + 0, vLo0 + 4, vLo0 + 8, vLo0 + 12, vCurQ}
	a.SMovB32Lit(sTmp0, totalLoV4)
	for ch := uint32(0); ch < nLoChunks; ch++ {
		if ch == 0 {
			a.VMovB32(vTmp0, rdna4.VReg(vLid))
		} else {
			a.VAddNcU32Lit(vTmp0, ch*128, vLid)
		}
		a.VCmpGtU32(sTmp0, vTmp0)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("lo_ld_sk_%d", ch))
		a.VLshlrevB32(vTmp1, rdna4.SImm(4), vTmp0)
		a.GlobalLoadB128(chunkRegs[ch], vTmp1, sLoLo, 0)
		a.Label(fmt.Sprintf("lo_ld_sk_%d", ch))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.SWaitLoadCnt(0)
	for ch := uint32(0); ch < nLoChunks; ch++ {
		if ch == 0 {
			a.VMovB32(vTmp0, rdna4.VReg(vLid))
		} else {
			a.VAddNcU32Lit(vTmp0, ch*128, vLid)
		}
		a.VCmpGtU32(sTmp0, vTmp0)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("lo_st_sk_%d", ch))
		a.VCvtPkRtzF16F32(chunkRegs[ch]+0, rdna4.VReg(chunkRegs[ch]+0), chunkRegs[ch]+1)
		a.VCvtPkRtzF16F32(chunkRegs[ch]+1, rdna4.VReg(chunkRegs[ch]+2), chunkRegs[ch]+3)
		a.VLshlrevB32(vTmp1, rdna4.SImm(3), vTmp0)
		a.DSStoreB64(vTmp1, chunkRegs[ch], 0)
		a.Label(fmt.Sprintf("lo_st_sk_%d", ch))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	// Wave coordinates: 16 dims/WG = 4 waves x 4 contiguous dims/wave (d0 = wg*16 + subID*4)!
	a.VLshrrevB32(vTmp0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vTmp0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)

	a.SLshlB32(sD, 2, rdna4.SImm(4))     // wg * 16
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2)) // subID * 4
	a.SAddCoU32(sD, sD, sTmp0)

	a.SMulI32Lit(sTmp0, sD, rowBytes)
	a.SAddCoU32(sScBaseLo, sWUpLo, sTmp0)
	a.SAddCoCiU32(sScBaseHi, sWUpHi, rdna4.SImm(0))
	a.SAddCoU32(sQsBaseLo, sScBaseLo, rdna4.SImm(scaleBytes))
	a.SAddCoCiU32(sQsBaseHi, sScBaseHi, rdna4.SImm(0))

	a.SMovB32Lit(sMask20, 0x000FFFFF)
	a.SMovB32Lit(sQuarter, 0x3E800000)
	a.SMovB32Lit(sNegLog2E, 0xBFB8AA3B)

	a.VLshlrevB32(vQsOff, rdna4.SImm(4), vLane)
	a.VLshrrevB32(vScOff, rdna4.SImm(1), vLane)
	a.VLshlrevB32(vScOff, rdna4.SImm(1), vScOff)
	a.VLshlrevB32(vLoOff, rdna4.SImm(5), vLane)
	a.VMovB32(vPrefD, rdna4.SImm(0))

	emitLoadRow320 := func(q, d uint32) {
		a.SMovB32(rdna4.RegExecLo, sMask20)
		a.SClause(1)
		a.GlobalLoadB128Ex(q, vQsOff, sQsLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
		a.GlobalLoadU16(d, vScOff, sScLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}

	// Issue di=0, c=0 row load BEFORE barrier so GDDR6 fetch overlaps with smemLo sync!
	a.SMovB32(sScLo, sScBaseLo)
	a.SMovB32(sScHi, sScBaseHi)
	a.SMovB32(sQsLo, sQsBaseLo)
	a.SMovB32(sQsHi, sQsBaseHi)
	emitLoadRow320(vPrefQ, vPrefD)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 2. Outer loop over 4 contiguous dims per wave (di = 0..3), reusing LDS smemLo 4x!
	a.SMovB32(sDi, rdna4.SImm(0))
	a.Label("di_loop")
	for t := uint32(0); t < uint32(batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}
	a.SLshlB32(sXNRowOff, sD, rdna4.SImm(2))
	for c := uint32(0); c < 4; c++ {
		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 4; i++ {
			a.VMovB32(vCurQ+i, rdna4.VReg(vPrefQ+i))
		}
		a.VMovB32(vCurD, rdna4.VReg(vPrefD))

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(vTmp0, sXNRowOff)
		for t := uint32(0); t < uint32(batchT); t++ {
			a.GlobalLoadB32(uint32(2*batchT)+t, vTmp0, sXNLo, int32(t*10240*4))
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

		if c < 3 {
			a.SAddCoU32Lit(sScLo, sScLo, cRowStride)
			a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sQsLo, sQsLo, cRowStride)
			a.SAddCoCiU32(sQsHi, sQsHi, rdna4.SImm(0))
			emitLoadRow320(vPrefQ, vPrefD)
			a.SAddCoU32Lit(sXNRowOff, sXNRowOff, D*4)
		} else {
			// On c==3, prefetch NEXT dim (di+1)'s c=0 row right now so it overlaps with c==3 compute!
			a.SAddCoU32(sTmp0, sDi, rdna4.SImm(1))
			a.SCmpLtU32(sTmp0, rdna4.SImm(4))
			a.SCBranchSCC0("skip_nxtdi_pref")
			a.SAddCoU32Lit(sScBaseLo, sScBaseLo, rowBytes)
			a.SAddCoCiU32(sScBaseHi, sScBaseHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sQsBaseLo, sQsBaseLo, rowBytes)
			a.SAddCoCiU32(sQsBaseHi, sQsBaseHi, rdna4.SImm(0))
			a.SMovB32(sScLo, sScBaseLo)
			a.SMovB32(sScHi, sScBaseHi)
			a.SMovB32(sQsLo, sQsBaseLo)
			a.SMovB32(sQsHi, sQsBaseHi)
			emitLoadRow320(vPrefQ, vPrefD)
			a.Label("skip_nxtdi_pref")
		}

		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		for t := uint32(0); t < uint32(batchT); t++ {
			a.VMovB32(uint32(batchT)+t, rdna4.SImm(0))
		}

		a.SMovB32(rdna4.RegExecLo, sMask20)
		for w := uint32(0); w < 4; w++ {
			for k := uint32(0); k < 4; k++ {
				a.VBfeI32(vR+k, rdna4.VReg(vCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
			}
			for k := uint32(0); k < 4; k++ {
				a.VCvtF32I32(vR+k, rdna4.VReg(vR+k))
			}
			// Pack UNSCALED exact int8 weights (-128..+127) -> 0 weight underflow!
			a.VCvtPkRtzF16F32(vR+0, rdna4.VReg(vR+0), vR+1)
			a.VCvtPkRtzF16F32(vR+1, rdna4.VReg(vR+2), vR+3)

			for tBase := uint32(0); tBase < uint32(batchT); tBase += 8 {
				cnt := uint32(batchT) - tBase
				if cnt > 8 {
					cnt = 8
				}
				if cnt > 1 {
					a.SClause(uint16(cnt - 1))
				}
				for dt := uint32(0); dt < cnt; dt++ {
					t := tBase + dt
					a.DSLoadB64(vLo0+dt*2, vLoOff, uint16(t*K*2+w*8))
				}
				a.SWaitDSCnt(0)
				for dt := uint32(0); dt < cnt; dt++ {
					t := tBase + dt
					a.VDot2F32F16(uint32(batchT)+t, rdna4.VReg(vR+0), rdna4.VReg(vLo0+dt*2+0), rdna4.VReg(uint32(batchT)+t))
					a.VDot2F32F16(uint32(batchT)+t, rdna4.VReg(vR+1), rdna4.VReg(vLo0+dt*2+1), rdna4.VReg(uint32(batchT)+t))
				}
			}
		}
		// Apply per-lane Q8 scale vCurD ONCE after all 4 words (exact FP32, 0 subnormal underflow!)
		for t := uint32(0); t < uint32(batchT); t++ {
			a.VMulF32(uint32(batchT)+t, rdna4.VReg(vCurD), uint32(batchT)+t)
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

		for t := uint32(0); t < uint32(batchT); t++ {
			rdna4.EmitWave32ReduceSumF32(a, uint32(batchT)+t, vTmp0)
		}

		if c < 3 {
			a.SWaitLoadCnt(2)
		} else {
			a.SAddCoU32(sTmp0, sDi, rdna4.SImm(1))
			a.SCmpLtU32(sTmp0, rdna4.SImm(4))
			a.SCBranchSCC0("di_wait0")
			a.SWaitLoadCnt(2) // keep next di's c=0 weight prefetch in flight!
			a.SBranch("di_waitd")
			a.Label("di_wait0")
			a.SWaitLoadCnt(0)
			a.Label("di_waitd")
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		for t := uint32(0); t < uint32(batchT); t++ {
			vUp := uint32(batchT) + t
			vXn := uint32(2*batchT) + t
			a.VMulF32(vTmp1, sNegLog2E, vUp)
			a.VExpF32(vTmp1, rdna4.VReg(vTmp1))
			a.VAddF32(vTmp1, rdna4.SFltPos1, vTmp1)
			a.VRcpF32(vTmp1, rdna4.VReg(vTmp1))
			a.VFmacF32(t, rdna4.VReg(vXn), vTmp1)
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}

	// Store X[t, sD] (and stage into smemHost[t, subID*4 + di] for 64-byte coalesced PCIe write!)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sD, rdna4.SImm(2))
	a.VMovB32(vTmp0, sTmp0)
	if writeHostX {
		a.SLshlB32(sTmp1, sSubID, rdna4.SImm(2))
		a.SAddCoU32(sTmp1, sTmp1, sDi)
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2)) // (subID*4 + di) * 4
		a.VMovB32(vTmp2, sTmp1)
	}
	for t := uint32(0); t < uint32(batchT); t++ {
		a.VMulF32(t, sQuarter, t)
		a.GlobalStoreB32(vTmp0, t, sXLo, int32(t*D*4))
		if writeHostX {
			a.DSStoreB32(vTmp2, t, ldsHostBase+uint16(t*64))
		}
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SAddCoU32(sD, sD, rdna4.SImm(1))
	a.SAddCoU32(sDi, sDi, rdna4.SImm(1))
	a.SCmpLtU32(sDi, rdna4.SImm(4))
	a.SCBranchSCC1("di_loop")

	// 3. Coalesced 64-byte cacheline-aligned ScopeSYS PCIe write to XHost[0..batchT-1, wg*16 .. wg*16+15]!
	//    Wave 0 lanes 0 .. batchT*4 - 1: 4 lanes per token -> 4 x 16 B = 64 B contiguous per token!
	if writeHostX {
		a.SWaitDSCnt(0)
		a.SBarrier()
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0("epilog_done")
		a.VCmpGtU32(rdna4.SImm(uint32(batchT*4)), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("host_done")
		a.VLshlrevB32(vTmp0, rdna4.SImm(4), vLane) // lane * 16 B in ldsHost
		a.DSLoadB128(vLo0, vTmp0, ldsHostBase)
		a.SWaitDSCnt(0)
		// tok = lane >> 2, chunk4 = lane & 3
		// dstOff = tok * (D*4) + wg * 64 + chunk4 * 16
		a.VLshrrevB32(vTmp1, rdna4.SImm(2), vLane)
		a.VAndB32(vTmp2, rdna4.SImm(3), vLane)
		a.VLshlrevB32(vTmp2, rdna4.SImm(4), vTmp2)
		a.SLshlB32(sTmp0, 2, rdna4.SImm(6)) // wg * 64 B
		a.VAddNcU32(vTmp2, sTmp0, vTmp2)
		a.VMadU32U24Lit(vTmp1, rdna4.VReg(vTmp1), D*4, rdna4.VReg(vTmp2))
		a.GlobalStoreB128Ex(vTmp1, vLo0, sXHostLo, 0, 0, rdna4.ScopeSYS)
		a.Label("host_done")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}

	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCUpMixRawSpec(%d, %v): %v", batchT, writeHostX, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   vgprCount,
		SGPRCount:   40,
		LDSBytes:    ldsBytes,
		KernargSize: 40,
		MaxWGSize:   128,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// kernel fusing Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32).
//   - batchT == 1: Grid = (128, 1, 1), localX = 128 (4 waves x 1 row/wave, ZERO LDS, ZERO barriers,
//     2-acc VDualFmacF32, 2x wave occupancy vs localX=64!).
//   - batchT >= 2: Grid = (128, 1, 1), localX = 64  (2 waves x 2 rows/wave, ZERO LDS, ZERO barriers).
func BuildDecodeRouterShDotRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	if batchT == 1 {
		return buildDecodeRouterShDotT1FastRawSpec()
	}
	const D = 2560
	name := fmt.Sprintf("decode_router_shdot_t%d", batchT)

	const (
		sXLo, sXHi         = 4, 5
		sWRtrLo, sWRtrHi   = 6, 7
		sRtrOutLo, sRtrHi  = 8, 9
		sWShLo, sWShHi     = 10, 11
		sShOutLo, sShOutHi = 12, 13
		sWRow0Lo, sWRow0Hi = 14, 15
		sWRow1Lo, sWRow1Hi = 16, 17
		sSubID             = 18
		sRow0              = 19
		sTmp0              = 20
		sTmp1              = 21
		sIsShWave          = 22
	)

	// VGPR layout (<= 88 VGPRs for batchT<=8 -> W/SM=16 full occupancy, ZERO LDS, ZERO barriers!):
	//   v[0 .. batchT-1]           : vAcc0[0..batchT-1] (row0)
	//   v[batchT .. 2*batchT-1]    : vAcc1[0..batchT-1] (row1)
	//   v[2*batchT .. 3*batchT-1]  : vShAcc[0..batchT-1] (wg==0 && subID==0 only)
	//   b = 3*batchT:
	//     b+0..b+7   : vPrefW0[0..7]
	//     b+8..b+15  : vPrefW1[0..7]
	//     b+16..b+23 : vCurW0[0..7]
	//     b+24..b+31 : vCurW1[0..7]
	//     b+32..b+39 : vX0[0..7]
	//     b+40..b+47 : vX1[0..7]
	//     b+48..b+55 : vShW[0..7] (shared gate weights on wg==0 && subID==0)
	//     b+56..b+59 : vLid, vOff0, vTmp0, vTmp1
	b := uint32(3 * batchT)
	vPrefW0 := b + 0
	vPrefW1 := b + 8
	vCurW0 := b + 16
	vCurW1 := b + 24
	vX0 := b + 32
	vX1 := b + 40
	vShW := b + 48
	vLid := b + 56
	vOff0 := b + 57
	vTmp0 := b + 58
	vgprCount := ((b + 59 + 7) / 8) * 8 // 88 VGPRs for batchT=8 (<= 96 -> W/SM=16)!

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX (0..127)
	a.SLoadB128(sXLo, 0, 0x00)   // XAddr, WRouterAddr
	a.SLoadB128(sRtrOutLo, 0, 0x10)
	a.SLoadB64(sShOutLo, 0, 0x20)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(vTmp0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vTmp0, rdna4.SImm(0))
	a.VAndB32(vTmp0, rdna4.SImm(31), vLid) // lane (0..31)
	a.VLshlrevB32(vOff0, rdna4.SImm(4), vTmp0) // lane * 16 B (0..496)

	// row0 = wg*4 + subID*2, row1 = row0 + 1
	a.SLshlB32(sRow0, 2, rdna4.SImm(2))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(1))
	a.SAddCoU32(sRow0, sRow0, sTmp0)

	a.SCmpEqU32(sRow0, rdna4.SImm(0))
	a.SCSelectB32(sIsShWave, rdna4.SImm(1), rdna4.SImm(0))

	a.SMulI32Lit(sTmp0, sRow0, D*4)
	a.SAddCoU32(sWRow0Lo, sWRtrLo, sTmp0)
	a.SAddCoCiU32(sWRow0Hi, sWRtrHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sWRow1Lo, sWRow0Lo, D*4)
	a.SAddCoCiU32(sWRow1Hi, sWRow0Hi, rdna4.SImm(0))

	for t := uint32(0); t < uint32(3*batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}

	// Prologue: load iter 0 weights for BOTH row0 & row1 (1024 B/row = 2x B128/row -> 4x B128!)
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefW0+0, vOff0, sWRow0Lo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW0+4, vOff0, sWRow0Lo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW1+0, vOff0, sWRow1Lo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW1+4, vOff0, sWRow1Lo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)

	// 10 unrolled iterations x 256 floats (1024 B/iter) = 2560 floats!
	for iter := uint32(0); iter < 10; iter++ {
		baseOff := int32(iter * 1024)

		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 8; i++ {
			a.VMovB32(vCurW0+i, rdna4.VReg(vPrefW0+i))
			a.VMovB32(vCurW1+i, rdna4.VReg(vPrefW1+i))
		}

		// Wave 0 of WG 0 loads SharedGate weights into vShW[0..7] (reuses X with ZERO extra X loads!)
		a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("skip_sh_ld_%d", iter))
		a.SClause(1)
		a.GlobalLoadB128(vShW+0, vOff0, sWShLo, baseOff)
		a.GlobalLoadB128(vShW+4, vOff0, sWShLo, baseOff+512)
		a.Label(fmt.Sprintf("skip_sh_ld_%d", iter))

		// Issue X[0] (and X[1] if batchT > 1) FIRST!
		a.SClause(1)
		a.GlobalLoadB128(vX0+0, vOff0, sXLo, baseOff)
		a.GlobalLoadB128(vX0+4, vOff0, sXLo, baseOff+512)
		if batchT > 1 {
			a.SClause(1)
			a.GlobalLoadB128(vX1+0, vOff0, sXLo, baseOff+D*4)
			a.GlobalLoadB128(vX1+4, vOff0, sXLo, baseOff+D*4+512)
		}

		if iter < 9 && batchT <= 2 {
			nxtOff := int32((iter + 1) * 1024)
			a.SClause(3)
			a.GlobalLoadB128Ex(vPrefW0+0, vOff0, sWRow0Lo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefW0+4, vOff0, sWRow0Lo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefW1+0, vOff0, sWRow1Lo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefW1+4, vOff0, sWRow1Lo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
			a.SWaitLoadCnt(4) // waits ONLY for X[0] (& X[1] & vShW)!
		} else {
			a.SWaitLoadCnt(0)
		}

		// Token 0 FMAs (BOTH row0 & row1 + optional shDot!)
		for k := uint32(0); k < 8; k++ {
			a.VFmacF32(0, rdna4.VReg(vCurW0+k), vX0+k)
			a.VFmacF32(uint32(batchT)+0, rdna4.VReg(vCurW1+k), vX0+k)
		}
		a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("skip_sh0_%d", iter))
		for k := uint32(0); k < 8; k++ {
			a.VFmacF32(uint32(2*batchT)+0, rdna4.VReg(vShW+k), vX0+k)
		}
		a.Label(fmt.Sprintf("skip_sh0_%d", iter))

		// Tokens 1..batchT-1 with ping-pong X loads + deferred GDDR6 weight prefetch!
		for t := uint32(1); t < uint32(batchT); t++ {
			curX, nxtX := vX1, vX0
			if t&1 == 0 {
				curX, nxtX = vX0, vX1
			}
			if t >= 2 {
				if iter < 9 && int(t) == batchT-1 {
					a.SWaitLoadCnt(4) // keeps iter+1's 4 weight loads in flight!
				} else {
					a.SWaitLoadCnt(0)
				}
			}
			if int(t+1) < batchT {
				tOff := baseOff + int32((t+1)*D*4)
				a.SClause(1)
				a.GlobalLoadB128(nxtX+0, vOff0, sXLo, tOff)
				a.GlobalLoadB128(nxtX+4, vOff0, sXLo, tOff+512)
				if iter < 9 && int(t+1) == batchT-1 {
					nxtOff := int32((iter + 1) * 1024)
					a.SClause(3)
					a.GlobalLoadB128Ex(vPrefW0+0, vOff0, sWRow0Lo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
					a.GlobalLoadB128Ex(vPrefW0+4, vOff0, sWRow0Lo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
					a.GlobalLoadB128Ex(vPrefW1+0, vOff0, sWRow1Lo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
					a.GlobalLoadB128Ex(vPrefW1+4, vOff0, sWRow1Lo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
				}
			}
			for k := uint32(0); k < 8; k++ {
				a.VFmacF32(t, rdna4.VReg(vCurW0+k), curX+k)
				a.VFmacF32(uint32(batchT)+t, rdna4.VReg(vCurW1+k), curX+k)
			}
			a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
			a.SCBranchSCC1(fmt.Sprintf("skip_sh_%d_%d", iter, t))
			for k := uint32(0); k < 8; k++ {
				a.VFmacF32(uint32(2*batchT)+t, rdna4.VReg(vShW+k), curX+k)
			}
			a.Label(fmt.Sprintf("skip_sh_%d_%d", iter, t))
		}
	}

	// Wave32 DPP reduction & direct store (ZERO LDS, ZERO SBarrier!)
	for t := uint32(0); t < uint32(batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, t, vTmp0)
		rdna4.EmitWave32ReduceSumF32(a, uint32(batchT)+t, vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sRow0, rdna4.SImm(2))
	a.VMovB32(vTmp0, sTmp0)
	for t := uint32(0); t < uint32(batchT); t++ {
		a.GlobalStoreB32(vTmp0, t, sRtrOutLo, int32(t*512*4))
		a.GlobalStoreB32(vTmp0, uint32(batchT)+t, sRtrOutLo, int32(t*512*4+4))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("epilog_done")
	for t := uint32(0); t < uint32(batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, uint32(2*batchT)+t, vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(vTmp0, rdna4.SImm(0))
	for t := uint32(0); t < uint32(batchT); t++ {
		a.GlobalStoreB32(vTmp0, uint32(2*batchT)+t, sShOutLo, int32(t*4))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeRouterShDotRawSpec(%d): %v", batchT, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   vgprCount,
		SGPRCount:   32,
		LDSBytes:    0,
		KernargSize: 40,
		MaxWGSize:   64,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// buildDecodeRouterShDotT1FastRawSpec emits a 4-wave/WG (1 row/wave, ZERO LDS, ZERO barriers)
// T=1 Router+SharedGateDot kernel using 2-accumulator VDualFmacF32 dual-issue and double-buffered
// THLoadNT weight prefetching. Grid = (128, 1, 1), localX = 128, VGPR = 40 (16 waves/SIMD!).
func buildDecodeRouterShDotT1FastRawSpec() rdna4.KernelSpec {
	const D = 2560
	const (
		sXLo, sXHi         = 4, 5
		sWRtrLo, sWRtrHi   = 6, 7
		sRtrOutLo, sRtrHi  = 8, 9
		sWShLo, sWShHi     = 10, 11
		sShOutLo, sShOutHi = 12, 13
		sWRowLo, sWRowHi   = 14, 15
		sSubID             = 16
		sRow               = 17
		sTmp0              = 18
		sIsShWave          = 19
	)
	const (
		vAccA   = 0  // even (bank 0)
		vAccB   = 1  // odd  (bank 1)
		vShAccB = 2  // even (bank 2)
		vShAccA = 3  // odd  (bank 3)
		vPrefW  = 4  // 4..11 (4-aligned)
		vCurW   = 12 // 12..19 (4-aligned, %4 = 0,1,2,3,0,1,2,3)
		vX0     = 20 // 20..27 (4-aligned, %4 = 0,1,2,3,0,1,2,3)
		vShW    = 28 // 28..35 (4-aligned)
		vLid    = 36
		vOff0   = 37
		vTmp0   = 38
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX (0..127)
	a.SLoadB128(sXLo, 0, 0x00)   // XAddr, WRouterAddr
	a.SLoadB128(sRtrOutLo, 0, 0x10)
	a.SLoadB64(sShOutLo, 0, 0x20)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(vTmp0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vTmp0)
	a.VAndB32(vTmp0, rdna4.SImm(31), vLid)
	a.VLshlrevB32(vOff0, rdna4.SImm(4), vTmp0) // lane * 16 B

	// row = wg*4 + subID
	a.SLshlB32(sRow, 2, rdna4.SImm(2))
	a.SAddCoU32(sRow, sRow, sSubID)
	a.SCmpEqU32(sRow, rdna4.SImm(0))
	a.SCSelectB32(sIsShWave, rdna4.SImm(1), rdna4.SImm(0))

	a.SMulI32Lit(sTmp0, sRow, D*4)
	a.SAddCoU32(sWRowLo, sWRtrLo, sTmp0)
	a.SAddCoCiU32(sWRowHi, sWRtrHi, rdna4.SImm(0))

	a.VDualMovB32(vAccA, rdna4.SImm(0), vAccB, rdna4.SImm(0))
	a.VDualMovB32(vShAccA, rdna4.SImm(0), vShAccB, rdna4.SImm(0))

	// Prologue: prefetch iter 0 weight
	a.SClause(1)
	a.GlobalLoadB128Ex(vPrefW+0, vOff0, sWRowLo, 0, rdna4.THLoadRTNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+4, vOff0, sWRowLo, 512, rdna4.THLoadRTNT, rdna4.ScopeCU)

	for iter := uint32(0); iter < 10; iter++ {
		baseOff := int32(iter * 1024)
		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 8; i++ {
			a.VMovB32(vCurW+i, rdna4.VReg(vPrefW+i))
		}

		// Issue X[iter] first
		a.SClause(1)
		a.GlobalLoadB128(vX0+0, vOff0, sXLo, baseOff)
		a.GlobalLoadB128(vX0+4, vOff0, sXLo, baseOff+512)

		// Wave 0 of WG 0 also loads SharedGate weights
		a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("t1_sk_shld_%d", iter))
		a.SClause(1)
		a.GlobalLoadB128(vShW+0, vOff0, sWShLo, baseOff)
		a.GlobalLoadB128(vShW+4, vOff0, sWShLo, baseOff+512)
		a.Label(fmt.Sprintf("t1_sk_shld_%d", iter))

		// Prefetch next iter weights BEFORE waiting for X!
		if iter < 9 {
			nxtOff := int32((iter + 1) * 1024)
			a.SClause(1)
			a.GlobalLoadB128Ex(vPrefW+0, vOff0, sWRowLo, nxtOff, rdna4.THLoadRTNT, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefW+4, vOff0, sWRowLo, nxtOff+512, rdna4.THLoadRTNT, rdna4.ScopeCU)
			a.SWaitLoadCnt(2) // waits for X (and shW on wave 0)!
		} else {
			a.SWaitLoadCnt(0)
		}

		// 4 dual-issue VDualFmacF32 cycles instead of 8 single-issue RAW-stalled FMAs!
		for k := uint32(0); k < 8; k += 2 {
			a.VDualFmacF32(vAccA, rdna4.VReg(vCurW+k), vX0+k, vAccB, rdna4.VReg(vCurW+k+1), vX0+k+1)
		}
		a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("t1_sk_sh_%d", iter))
		for k := uint32(0); k < 8; k += 2 {
			a.VDualFmacF32(vShAccA, rdna4.VReg(vShW+k), vX0+k, vShAccB, rdna4.VReg(vShW+k+1), vX0+k+1)
		}
		a.Label(fmt.Sprintf("t1_sk_sh_%d", iter))
	}

	a.VDualAddF32(vAccA, rdna4.VReg(vAccA), vAccB, vShAccA, rdna4.VReg(vShAccA), vShAccB)
	rdna4.EmitWave32ReduceSumF32(a, vAccA, vTmp0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sRow, rdna4.SImm(2))
	a.VMovB32(vTmp0, sTmp0)
	a.GlobalStoreB32(vTmp0, vAccA, sRtrOutLo, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SCmpEqU32(sIsShWave, rdna4.SImm(0))
	a.SCBranchSCC1("t1_epilog_done")
	rdna4.EmitWave32ReduceSumF32(a, vShAccA, vTmp0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(vTmp0, rdna4.SImm(0))
	a.GlobalStoreB32(vTmp0, vShAccA, sShOutLo, 0)
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label("t1_epilog_done")
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("buildDecodeRouterShDotT1FastRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "decode_router_shdot_t1",
		VGPRCount:   40,
		SGPRCount:   32,
		LDSBytes:    0,
		KernargSize: 40,
		MaxWGSize:   128,
		WGPModeZero: true,
		Code:        words,
		KernargFields: []rdna4.KernargField{
			{Offset: 0x00, Size: 8, Kind: 1},
			{Offset: 0x08, Size: 8, Kind: 1},
			{Offset: 0x10, Size: 8, Kind: 1},
			{Offset: 0x18, Size: 8, Kind: 1},
			{Offset: 0x20, Size: 8, Kind: 1},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(decode_router_shdot_t1): %v", err))
	}
	return spec
}
