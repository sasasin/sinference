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
	b := uint32(batchT)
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
		vgprCount = ((b + 52 + 7) / 8) * 8 // <= 64 VGPRs for batchT<=8!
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
		a.GlobalLoadB128Ex(q, vQsOff, sQsLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadU16(d, vScOff, sScLo, 0)
	}
	emitDecodeWord := func(w uint32) {
		for k := uint32(0); k < 4; k++ {
			a.VBfeI32(vR+k, rdna4.VReg(vCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
		}
		for k := uint32(0); k < 4; k++ {
			a.VCvtF32I32(vR+k, rdna4.VReg(vR+k))
		}
		for k := uint32(0); k < 4; k++ {
			a.VMulF32(vR+k, rdna4.VReg(vCurD), vR+k)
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
	emitFMAToks := func(vSrc uint32, tBase uint32) {
		for dt := uint32(0); dt < 4; dt++ {
			t := tBase + dt
			if int(t) >= batchT {
				break
			}
			for k := uint32(0); k < 4; k++ {
				a.VFmacF32(t, rdna4.VReg(vR+k), vSrc+dt*4+k)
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
	} else if batchT <= 4 {
		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		emitLoadToks(vX0, 0, 0)
		emitLoadToks(vX1, 0, 1)

		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("bat_skip_pref")
		emitLoad2048(vPrefQ, vPrefD)
		a.Label("bat_skip_pref")

		emitDecodeWord(0)
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("bat_wait0")
		a.SWaitLoadCnt(2)
		a.SBranch("bat_wait_done")
		a.Label("bat_wait0")
		a.SWaitLoadCnt(0)
		a.Label("bat_wait_done")

		emitFMAToks(vX0, 0)
		emitLoadToks(vX0, 0, 2)
		emitDecodeWord(1)
		emitFMAToks(vX1, 0)

		emitLoadToks(vX1, 0, 3)
		emitDecodeWord(2)
		a.SWaitLoadCnt(0)
		emitFMAToks(vX0, 0)

		emitDecodeWord(3)
		emitFMAToks(vX1, 0)
	} else {
		// batchT in 5..16: zero-stall ping-pong between t=0..3 and t=4..7!
		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		emitLoadToks(vX0, 0, 0)
		emitLoadToks(vX1, 4, 0)

		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("b_skip_pref")
		emitLoad2048(vPrefQ, vPrefD)
		a.Label("b_skip_pref")

		emitDecodeWord(0)
		a.SCmpEqU32(sHasNext, rdna4.SImm(0))
		a.SCBranchSCC1("b_wait0")
		a.SWaitLoadCnt(2)
		a.SBranch("b_wait_done")
		a.Label("b_wait0")
		a.SWaitLoadCnt(0)
		a.Label("b_wait_done")

		for w := uint32(0); w < 4; w++ {
			if w > 0 {
				emitDecodeWord(w)
				a.SWaitLoadCnt(0)
				emitLoadToks(vX1, 4, w)
			}
			emitFMAToks(vX0, 0)
			for tBase := uint32(8); tBase < uint32(batchT); tBase += 4 {
				emitLoadToks(vX0, tBase, w)
				a.SWaitLoadCnt(0)
				emitFMAToks(vX0, tBase)
			}
			if w > 0 {
				a.SWaitLoadCnt(0)
			}
			if w < 3 {
				emitLoadToks(vX0, 0, w+1)
			}
			emitFMAToks(vX1, 4)
		}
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
		for w := uint32(0); w < 4; w++ {
			emitDecodeWord(w)
			for tBase := uint32(0); tBase < uint32(batchT); tBase += 4 {
				emitLoadToks(vX0, tBase, w)
				a.SWaitLoadCnt(0)
				emitFMAToks(vX0, tBase)
			}
		}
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
// (and coalesced 128-bit SCOPE_SYS PCIe write to XHost[t, d] when writeHostX=true).
// Grid = (640, 1, 1), localX = 128 (4 waves -> 4 dims/WG).
//
// Each 320-col Q8_0 row (20 B scales + 320 B qs) is loaded in ONE 20-lane GlobalLoadB128NT
// + ONE GlobalLoadU16, software-pipelined across c=0..3 alongside batched XN loads!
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
	)

	// LDS layout:
	//   [0 .. batchT*1280 - 1] : smemLo ([batchT, 320] F32 = batchT * 80 Vec4F32)
	//   if writeHostX: [batchT*1280 .. batchT*1280 + batchT*16 - 1] : smemHost ([batchT, 4] F32)
	ldsHostBase := uint16(batchT * K * 4)
	ldsBytes := uint32(batchT * K * 4)
	if writeHostX {
		ldsBytes += uint32(batchT * 16)
	}

	// VGPR layout (<= 64 VGPRs for batchT<=8 -> W/SM=16 full occupancy!):
	//   v[0 .. batchT-1]             : vMix[0..batchT-1]
	//   v[batchT .. 2*batchT-1]      : vAcc[0..batchT-1]
	//   v[2*batchT .. 3*batchT-1]    : vXN[0..batchT-1] (only lane 0 uses)
	//   b = 3*batchT:
	//     b+0..b+3   : vPrefQ[0..3]
	//     b+4        : vPrefD
	//     b+5..b+8   : vCurQ[0..3]
	//     b+9        : vCurD
	//     b+10..b+13 : vR[0..3]
	//     b+14..b+29 : vLo0[0..15] (4 tokens x Vec4F32 from LDS!)
	//     b+30..b+37 : vLid, vLane, vQsOff, vScOff, vLoOff, vTmp0, vTmp1, vTmp2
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
	a.SMovB32(2, rdna4.RegTTmp9) // wg
	a.SLoadB128(sWUpLo, 0, 0x00) // WUpAddr, LoAddr
	a.SLoadB128(sXNLo, 0, 0x10)  // XNAddr, XAddr
	if writeHostX {
		a.SLoadB64(sXHostLo, 0, 0x20) // XHostAddr
	}
	a.SWaitKMCnt(0)

	// 1. Load lo[0..batchT-1, 0..319] (batchT * 80 Vec4F32) into LDS via coalesced GlobalLoadB128!
	totalLoV4 := uint32(batchT * (K / 4))
	a.SMovB32Lit(sTmp0, totalLoV4)
	a.VMovB32(vTmp0, rdna4.VReg(vLid))
	a.Label("lo_ld_loop")
	a.VCmpGtU32(sTmp0, vTmp0)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("lo_ld_done")
	a.VLshlrevB32(vTmp1, rdna4.SImm(4), vTmp0)
	a.GlobalLoadB128(vLo0, vTmp1, sLoLo, 0)
	a.SWaitLoadCnt(0)
	a.DSStoreB128(vTmp1, vLo0, 0)
	a.VAddNcU32Lit(vTmp0, 128, vTmp0)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("lo_ld_loop")
	a.Label("lo_ld_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Compute wave coordinates & weight pointers while LDS stores drain
	a.VLshrrevB32(vTmp0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vTmp0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)

	a.SLshlB32(sD, 2, rdna4.SImm(2))
	a.SAddCoU32(sD, sD, sSubID)

	a.SMulI32Lit(sTmp0, sD, rowBytes)
	a.SAddCoU32(sScLo, sWUpLo, sTmp0)
	a.SAddCoCiU32(sScHi, sWUpHi, rdna4.SImm(0))
	a.SAddCoU32(sQsLo, sScLo, rdna4.SImm(scaleBytes))
	a.SAddCoCiU32(sQsHi, sScHi, rdna4.SImm(0))

	a.SMovB32Lit(sMask20, 0x000FFFFF) // lanes 0..19 active for 320-B Q8_0 row!
	a.SMovB32Lit(sQuarter, 0x3E800000)
	a.SMovB32Lit(sNegLog2E, 0xBFB8AA3B)

	// vQsOff = lane * 16, vScOff = (lane >> 1) * 2, vLoOff = lane * 64
	a.VLshlrevB32(vQsOff, rdna4.SImm(4), vLane)
	a.VLshrrevB32(vScOff, rdna4.SImm(1), vLane)
	a.VLshlrevB32(vScOff, rdna4.SImm(1), vScOff)
	a.VLshlrevB32(vLoOff, rdna4.SImm(6), vLane)

	for t := uint32(0); t < uint32(batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
	}
	// Zero vPrefD for lanes 20..31 once (they stay 0 across all c=0..3 since masked loads only touch lanes 0..19!)
	a.VMovB32(vPrefD, rdna4.SImm(0))

	emitLoadRow320 := func(q, d uint32) {
		a.SMovB32(rdna4.RegExecLo, sMask20)
		a.SClause(1)
		a.GlobalLoadB128Ex(q, vQsOff, sQsLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadU16(d, vScOff, sScLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}

	// Issue c=0 row load BEFORE barrier so GDDR6 fetch overlaps with LDS sync!
	emitLoadRow320(vPrefQ, vPrefD)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// 2. Unrolled 4-row pipeline (c = 0..3)
	a.SLshlB32(sXNRowOff, sD, rdna4.SImm(2)) // d * 4 bytes
	for c := uint32(0); c < 4; c++ {
		// Wait for row c weights & copy to vCur
		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 4; i++ {
			a.VMovB32(vCurQ+i, rdna4.VReg(vPrefQ+i))
		}
		a.VMovB32(vCurD, rdna4.VReg(vPrefD))

		// Issue ALL batchT XN[t, c*2560 + d] loads on lane 0 FIRST (oldest in FIFO!)
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(vTmp0, sXNRowOff)
		for t := uint32(0); t < uint32(batchT); t++ {
			a.GlobalLoadB32(uint32(2*batchT)+t, vTmp0, sXNLo, int32(t*10240*4))
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

		// IMMEDIATELY prefetch row c+1 weights (newest in FIFO -> overlaps with row c dot product!)
		if c < 3 {
			a.SAddCoU32Lit(sScLo, sScLo, cRowStride)
			a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
			a.SAddCoU32Lit(sQsLo, sQsLo, cRowStride)
			a.SAddCoCiU32(sQsHi, sQsHi, rdna4.SImm(0))
			emitLoadRow320(vPrefQ, vPrefD)
			a.SAddCoU32Lit(sXNRowOff, sXNRowOff, D*4)
		}

		// Zero accumulators and unpack FP16 scale (lanes 20..31 stay 0.0!)
		a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
		for t := uint32(0); t < uint32(batchT); t++ {
			a.VMovB32(uint32(batchT)+t, rdna4.SImm(0))
		}

		// Compute 4 Q8 words (16 weights/lane x 20 active lanes = 320 cols)
		a.SMovB32(rdna4.RegExecLo, sMask20)
		for w := uint32(0); w < 4; w++ {
			for k := uint32(0); k < 4; k++ {
				a.VBfeI32(vR+k, rdna4.VReg(vCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
			}
			for k := uint32(0); k < 4; k++ {
				a.VCvtF32I32(vR+k, rdna4.VReg(vR+k))
			}
			for k := uint32(0); k < 4; k++ {
				a.VMulF32(vR+k, rdna4.VReg(vCurD), vR+k)
			}

			for tBase := uint32(0); tBase < uint32(batchT); tBase += 4 {
				cnt := uint32(batchT) - tBase
				if cnt > 4 {
					cnt = 4
				}
				if cnt > 1 {
					a.SClause(uint16(cnt - 1))
				}
				for dt := uint32(0); dt < cnt; dt++ {
					t := tBase + dt
					a.DSLoadB128(vLo0+dt*4, vLoOff, uint16(t*K*4+w*16))
				}
				a.SWaitDSCnt(0)
				for dt := uint32(0); dt < cnt; dt++ {
					t := tBase + dt
					for k := uint32(0); k < 4; k++ {
						a.VFmacF32(uint32(batchT)+t, rdna4.VReg(vR+k), vLo0+dt*4+k)
					}
				}
			}
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

		// Wave32 reduce each token's upVal
		for t := uint32(0); t < uint32(batchT); t++ {
			rdna4.EmitWave32ReduceSumF32(a, uint32(batchT)+t, vTmp0)
		}

		// Wait ONLY for XN[0..batchT-1] on lane 0 (keeping c+1's 2 weight loads in flight!)
		if c < 3 {
			a.SWaitLoadCnt(2)
		} else {
			a.SWaitLoadCnt(0)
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

	// 3. Final store to X[t, d] (and staged coalesced 128-bit SCOPE_SYS write to XHost[t, d])
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sD, rdna4.SImm(2))
	a.VMovB32(vTmp0, sTmp0)
	if writeHostX {
		a.SLshlB32(sTmp1, sSubID, rdna4.SImm(2))
		a.VMovB32(vTmp2, sTmp1)
	}
	for t := uint32(0); t < uint32(batchT); t++ {
		a.VMulF32(t, sQuarter, t)
		a.GlobalStoreB32(vTmp0, t, sXLo, int32(t*D*4))
		if writeHostX {
			a.DSStoreB32(vTmp2, t, ldsHostBase+uint16(t*16))
		}
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	if writeHostX {
		a.SWaitDSCnt(0)
		a.SBarrier()
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0("epilog_done")
		a.VCmpGtU32(rdna4.SImm(uint32(batchT)), vLane)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ("host_done")
		a.VLshlrevB32(vTmp0, rdna4.SImm(4), vLane)
		a.DSLoadB128(vLo0, vTmp0, ldsHostBase)
		a.SWaitDSCnt(0)
		// dstOff = (lane * (D/4) + wg) * 16 = lane * (D*4) + wg * 16
		a.SLshlB32(sTmp0, 2, rdna4.SImm(4))
		a.VMadU32U24Lit(vTmp1, rdna4.VReg(vLane), D*4, sTmp0)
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
		SGPRCount:   32,
		LDSBytes:    ldsBytes,
		KernargSize: 40,
		MaxWGSize:   128,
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

// BuildDecodeRouterShDotRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing Router (512 x 2560 F32) + SharedGateDot (1 x 2560 F32).
// Grid = (512, 1, 1), localX = 64 (2 waves).
// Unrolls all 5 iterations of 128 Vec4F32 with software-pipelined 128-bit weight prefetching
// and ping-pong X bursts across tokens.
func BuildDecodeRouterShDotRawSpec(batchT int) rdna4.KernelSpec {
	if batchT < 1 {
		batchT = 1
	}
	const D = 2560
	name := fmt.Sprintf("decode_router_shdot_t%d", batchT)

	const (
		sXLo, sXHi         = 4, 5
		sWRtrLo, sWRtrHi   = 6, 7
		sRtrOutLo, sRtrHi  = 8, 9
		sWShLo, sWShHi     = 10, 11
		sShOutLo, sShOutHi = 12, 13
		sWRowLo, sWRowHi   = 14, 15
		sSubID             = 16
		sTmp0              = 17
		sTmp1              = 18
		sIsShWG            = 19
	)

	// LDS: batchT*2 floats for router + batchT*2 floats for shDot = batchT * 16 bytes
	ldsBytes := uint32(batchT * 16)
	if ldsBytes < 16 {
		ldsBytes = 16
	}

	// VGPR layout (<= 64 VGPRs for batchT<=8 -> W/SM=16 full occupancy!):
	//   v[0 .. batchT-1]         : vAcc[0..batchT-1]
	//   v[batchT .. 2*batchT-1]  : vShAcc[0..batchT-1] (only wg==0 uses)
	//   b = 2*batchT:
	//     b+0..b+7   : vPrefW[0..7] (wv0, wv1)
	//     b+8..b+15  : vCurW[0..7]
	//     b+16..b+23 : vX0[0..7] (xv0, xv1 for token t)
	//     b+24..b+31 : vX1[0..7] (ping-pong for token t+1 when batchT > 1; also ws0, ws1 on wg==0!)
	//     b+32..b+35 : vLid, vOff0, vTmp0, vTmp1
	b := uint32(2 * batchT)
	vPrefW := b + 0
	vCurW := b + 8
	vX0 := b + 16
	vX1 := b + 24
	vLid := b + 32
	vOff0 := b + 33
	vTmp0 := b + 34
	vTmp1 := b + 35
	vgprCount := ((b + 36 + 7) / 8) * 8 // 56 VGPRs for batchT=8!

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // row = wgIdX
	a.SLoadB128(sXLo, 0, 0x00)   // XAddr, WRouterAddr
	a.SLoadB128(sRtrOutLo, 0, 0x10)
	a.SLoadB64(sShOutLo, 0, 0x20)
	a.SWaitKMCnt(0)

	a.VLshrrevB32(vTmp0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vTmp0, rdna4.SImm(0))

	a.SCmpEqU32(2, rdna4.SImm(0))
	a.SCSelectB32(sIsShWG, rdna4.SImm(1), rdna4.SImm(0))

	// sWRow = WRouterAddr + row * D * 4
	a.SMulI32Lit(sTmp0, 2, D*4)
	a.SAddCoU32(sWRowLo, sWRtrLo, sTmp0)
	a.SAddCoCiU32(sWRowHi, sWRtrHi, rdna4.SImm(0))

	// vOff0 = lid * 16 bytes
	a.VLshlrevB32(vOff0, rdna4.SImm(4), vLid)

	for t := uint32(0); t < uint32(batchT); t++ {
		a.VMovB32(t, rdna4.SImm(0))
		a.VMovB32(uint32(batchT)+t, rdna4.SImm(0))
	}

	// Prologue: load iter 0 weights (off 0 and 1024)
	a.SClause(1)
	a.GlobalLoadB128Ex(vPrefW+0, vOff0, sWRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefW+4, vOff0, sWRowLo, 1024, rdna4.THLoadNT, rdna4.ScopeCU)

	// 5 unrolled iterations covering 640 Vec4F32 (128 Vec4F32 = 2048 B per iter)
	for iter := uint32(0); iter < 5; iter++ {
		baseOff := int32(iter * 2048)

		// Wait for iter's weights & copy to vCurW
		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 8; i++ {
			a.VMovB32(vCurW+i, rdna4.VReg(vPrefW+i))
		}

		// Issue X[0] (and X[1] when batchT > 1) FIRST (oldest in FIFO!)
		a.SClause(1)
		a.GlobalLoadB128(vX0+0, vOff0, sXLo, baseOff)
		a.GlobalLoadB128(vX0+4, vOff0, sXLo, baseOff+1024)
		if batchT > 1 {
			a.SClause(1)
			a.GlobalLoadB128(vX1+0, vOff0, sXLo, baseOff+D*4)
			a.GlobalLoadB128(vX1+4, vOff0, sXLo, baseOff+D*4+1024)
		}

		// Prefetch iter+1 weights (newest in FIFO -> stays in flight during FMAs!)
		if iter < 4 {
			nxtOff := int32((iter + 1) * 2048)
			a.SClause(1)
			a.GlobalLoadB128Ex(vPrefW+0, vOff0, sWRowLo, nxtOff, rdna4.THLoadNT, rdna4.ScopeCU)
			a.GlobalLoadB128Ex(vPrefW+4, vOff0, sWRowLo, nxtOff+1024, rdna4.THLoadNT, rdna4.ScopeCU)
			a.SWaitLoadCnt(2) // waits ONLY for X[0] (& X[1])!
		} else {
			a.SWaitLoadCnt(0)
		}

		// Token 0 FMAs
		for k := uint32(0); k < 8; k++ {
			a.VFmacF32(0, rdna4.VReg(vCurW+k), vX0+k)
		}

		// Tokens 1..batchT-1 with ping-pong X loads!
		for t := uint32(1); t < uint32(batchT); t++ {
			curX, nxtX := vX1, vX0
			if t&1 == 0 {
				curX, nxtX = vX0, vX1
			}
			if t >= 2 {
				a.SWaitLoadCnt(0)
			}
			if int(t+1) < batchT {
				tOff := baseOff + int32((t+1)*D*4)
				a.SClause(1)
				a.GlobalLoadB128(nxtX+0, vOff0, sXLo, tOff)
				a.GlobalLoadB128(nxtX+4, vOff0, sXLo, tOff+1024)
			}
			for k := uint32(0); k < 8; k++ {
				a.VFmacF32(t, rdna4.VReg(vCurW+k), curX+k)
			}
		}

		// Only WG 0 computes SharedGateDot (skipped in 1 scalar branch by the other 511 WGs!)
		a.SCmpEqU32(sIsShWG, rdna4.SImm(0))
		a.SCBranchSCC1(fmt.Sprintf("skip_sh_%d", iter))
		a.SClause(1)
		a.GlobalLoadB128(vCurW+0, vOff0, sWShLo, baseOff)
		a.GlobalLoadB128(vCurW+4, vOff0, sWShLo, baseOff+1024)
		for t := uint32(0); t < uint32(batchT); t++ {
			tOff := baseOff + int32(t*D*4)
			a.SClause(1)
			a.GlobalLoadB128(vX0+0, vOff0, sXLo, tOff)
			a.GlobalLoadB128(vX0+4, vOff0, sXLo, tOff+1024)
			a.SWaitLoadCnt(0)
			for k := uint32(0); k < 8; k++ {
				a.VFmacF32(uint32(batchT)+t, rdna4.VReg(vCurW+k), vX0+k)
			}
		}
		a.Label(fmt.Sprintf("skip_sh_%d", iter))
	}

	// Wave32 reduce router accumulators & store via 2-wave LDS reduction
	for t := uint32(0); t < uint32(batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, t, vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.VMovB32(vTmp0, sTmp0)
	for t := uint32(0); t < uint32(batchT); t++ {
		a.DSStoreB32(vTmp0, t, uint16(t*8))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("rtr_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(vTmp0, rdna4.SImm(0))
	a.SLshlB32(sTmp0, 2, rdna4.SImm(2))
	a.VMovB32(vTmp1, sTmp0)
	for t := uint32(0); t < uint32(batchT); t++ {
		a.DSLoadB64(vCurW, vTmp0, uint16(t*8))
		a.SWaitDSCnt(0)
		a.VAddF32(vCurW, rdna4.VReg(vCurW), vCurW+1)
		a.GlobalStoreB32(vTmp1, vCurW, sRtrOutLo, int32(t*512*4))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("rtr_done")

	// WG 0: reduce & store shDotOut[0..batchT-1]
	a.SCmpEqU32(sIsShWG, rdna4.SImm(0))
	a.SCBranchSCC1("epilog_done")
	shLDSOff := uint16(batchT * 8)
	for t := uint32(0); t < uint32(batchT); t++ {
		rdna4.EmitWave32ReduceSumF32(a, uint32(batchT)+t, vTmp0)
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.VMovB32(vTmp0, sTmp0)
	for t := uint32(0); t < uint32(batchT); t++ {
		a.DSStoreB32(vTmp0, uint32(batchT)+t, shLDSOff+uint16(t*8))
	}
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(vTmp0, rdna4.SImm(0))
	for t := uint32(0); t < uint32(batchT); t++ {
		a.DSLoadB64(vCurW, vTmp0, shLDSOff+uint16(t*8))
		a.SWaitDSCnt(0)
		a.VAddF32(vCurW, rdna4.VReg(vCurW), vCurW+1)
		a.GlobalStoreB32(vTmp0, vCurW, sShOutLo, int32(t*4))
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
		LDSBytes:    ldsBytes,
		KernargSize: 40,
		MaxWGSize:   64,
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
