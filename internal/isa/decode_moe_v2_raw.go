package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/rdna4"
)

func moeV2KernargFields() []rdna4.KernargField {
	return []rdna4.KernargField{
		{Offset: 0x00, Size: 8, Kind: 1}, // PlanAddr
		{Offset: 0x08, Size: 8, Kind: 1}, // RangesAddr
		{Offset: 0x10, Size: 8, Kind: 1}, // XAddr
		{Offset: 0x18, Size: 8, Kind: 1}, // OutAddr
		{Offset: 0x20, Size: 8, Kind: 1}, // LutAddr
		{Offset: 0x28, Size: 8, Kind: 1}, // Lut2Addr
		{Offset: 0x30, Size: 4, Kind: 2}, // TotalHits
		{Offset: 0x34, Size: 4, Kind: 2}, // Rows
		{Offset: 0x38, Size: 4, Kind: 2}, // Cols
		{Offset: 0x3C, Size: 4, Kind: 2}, // Pad
	}
}

// BuildMoEGateUpV2IQ2SRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// fused Gate + Up + SwiGLU MoE kernel for IQ2_S weights (both Unique and Multi modes).
// 100% compatible with BatchMultiExpertPushConst (64 B) & Grid = (ceil(Rows/4), NumUnique, 1), localX = 128.
//
// Key optimizations over IR version:
//   - Scalar SLoadB32 early-exit for empty indirect WGs (5 cycles, 0 VMEM).
//   - All 64-bit pointers (G, U, Lut, XTok[0..3]) & Count live in SGPRs (0 64-bit VGPR address adds).
//   - DSStoreB128 weight staging + hardware DSLoadU8/DSLoadU16 metadata reads (0 shift/extract/even-odd).
//   - Software-pipelined LUT gather prefetch (block b+1 LUT gathers overlap block b compute).
//   - Native RDNA4 v_cvt_pkrtz_f16_f32 + v_dot2_f32_f16 dot product (4x fewer VALU ops).
//   - Fits in 72 VGPRs (W/SM=16 max occupancy).
func BuildMoEGateUpV2IQ2SRawSpec(uniqueMode bool) rdna4.KernelSpec {
	return buildMoEGateUpV2IQ2SRawCore(uniqueMode, 1)
}

// BuildMoEUniqGateUpV2IQ2S16RRawSpec emits a 16-row/WG (4 groups of 4 rows) pure-Go RDNA4
// Unique MoE GateUp+SwiGLU kernel for IQ2_S weights, Grid = (ceil(Rows/16), NumUnique, 1).
// Amortizes the 16 KB LDS iq2s_grid_f16 preload 4x (640 KB vs 2,560 KB L2 traffic per expert!),
// cuts indirect WGs 4x, and prefetches group g+1 weights during group g's Wave32Reduce+SwiGLU!
func BuildMoEUniqGateUpV2IQ2S16RRawSpec() rdna4.KernelSpec {
	return buildMoEGateUpV2IQ2SRawCore(true, 4)
}

func buildMoEGateUpV2IQ2SRawCore(uniqueMode bool, rowGroups uint32) rdna4.KernelSpec {
	maxK := 1
	modeName := "Multi"
	if uniqueMode {
		maxK = 4
		modeName = "Uniq"
	}
	name := fmt.Sprintf("MoE_%sGateUpV2_%d", modeName, gguf.TypeIQ2_S)
	if rowGroups > 1 {
		name = fmt.Sprintf("MoE_%sGateUpV2_%d_%dR", modeName, gguf.TypeIQ2_S, rowGroups*4)
	}

	// SGPR map (64 SGPRs):
	//   s[0:1]   : kernarg_segment_ptr
	//   s2       : wgIdX
	//   s3       : wgIdY (uIdx)
	//   s[4:7]   : PlanAddr(4:5), RangesAddr(6:7)
	//   s[8:11]  : XAddr(8:9), OutAddr(10:11)
	//   s[12:15] : LutAddr(12:13), Lut2Addr(14:15)
	//   s[16:19] : TotalHits(16), Rows(17), Cols(18), Pad(19)
	//   s[20:21] : sPlanPtrLo/Hi
	//   s22, s23 : sTmp0, sTmp1
	//   s[24:27] : sGAddr(24:25), sUAddr(26:27)
	//   s28      : sCount (1..4)
	//   s29      : sSubID (0..3)
	//   s30      : sRow (wgX*4 + sSubID)
	//   s31      : sNb (Cols >> 8)
	//   s[32:35] : sTok[0..3]
	//   s[36:39] : sHidSlot[0..3]
	//   s[40:47] : sXTok[0..3] (4x 64-bit SGPR pairs!)
	//   s48      : sRowBytes (sNb * 82)
	//   s49      : sTotalV4
	//   s50      : sB (block counter 0..sNb-1)
	//   s51      : sHasNext
	//   s52      : sHiHalfMask (Wave32 mask where (lane & 2) != 0)
	//   s53      : sQuarter (0.25f = 0x3E800000)
	//   s54      : sSaveExec
	//   s55      : sSaveExec2
	const (
		sPlanLo, sPlanHi     = 4, 5
		sRngLo, sRngHi       = 6, 7
		sXLo, sXHi           = 8, 9
		sOutLo, sOutHi       = 10, 11
		sLutLo, sLutHi       = 12, 13
		sLut2Lo, sLut2Hi     = 14, 15
		sTotHits             = 16
		sRows                = 17
		sCols                = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                = 22
		sTmp1                = 23
		sGAddrLo, sGAddrHi   = 24, 25
		sUAddrLo, sUAddrHi   = 26, 27
		sCount               = 28
		sSubID               = 29
		sRow                 = 30
		sNb                  = 31
		sTok0                = 32
		sHid0                = 36
		sXTok0               = 40 // 40:41, 42:43, 44:45, 46:47
		sRowBytes            = 48
		sTotalV4             = 49
		sB                   = 50
		sHasNext             = 51
		sHiHalfMask          = 52
		sQuarter             = 53
		sSaveExec            = 54
		sSaveExec2           = 55
		sRowGrp              = 56
		sWgRowCur            = 57
		sSubBase             = 58
		sGrpBytes            = 59
	)

	// LDS map (23,072 B total -> WGP mode: 5 WGs/WGP = 20 waves/WGP):
	//   [0 .. 3279]     : smemW Gate (4 rows x 820 B)
	//   [3280 .. 6559]  : smemW Up   (4 rows x 820 B)
	//   [6560 .. 6687]  : smemSign16 (16 x 8 B)
	//   [6688 .. 23071] : smemGrid   (1024 x 16 B = 16,384 B iq2s_grid_f16 -> ZERO global LUT gathers!)
	const (
		ldsHalf   uint16 = 3280
		ldsSign16 uint16 = 6560
		ldsGrid   uint16 = 6688
	)

	// VGPR map (72 VGPRs <= 96 -> W/SM=16 max occupancy!):
	//   v[0:3]   : vG[0..3] (Gate accumulators)
	//   v[4:7]   : vU[0..3] (Up accumulators)
	//   v[8:11]  : vCurLutG[0..3] (packed FP16x2 Gate weights)
	//   v[12:15] : vCurLutU[0..3] (packed FP16x2 Up weights)
	//   v[16:23] : vX0[0..7] (2x Vec4F32 ping-pong buffer 0)
	//   v[24:31] : vX1[0..7] (2x Vec4F32 ping-pong buffer 1)
	//   v[32:35] : vSmG[0..3] (sign XOR masks for Gate)
	//   v[36:39] : vSmU[0..3] (sign XOR masks for Up)
	//   v40..43  : vCurDbG, vCurDbU, vCurSgnG, vCurSgnU
	//   v44..47  : vXPK[0..3] (packed FP16x2 X for native VDot2F32F16)
	//   v48..52  : invariants (vBase, vBaseLane, vBaseIb, vQhShift, vXOff)
	//   v53..61  : metadata & lid (vDG, vDU, vQsG, vQsU, vQhG, vQhU, vScG, vLid, vScU)
	//   v62..69  : scratch (vT0..vT7)
	const (
		vG        = 0
		vU        = 4
		vCurLutG  = 8
		vCurLutU  = 12
		vX0       = 16
		vX1       = 24
		vSmG      = 32
		vSmU      = 36
		vCurDbG   = 40
		vCurDbU   = 41
		vCurSgnG  = 42
		vCurSgnU  = 43
		vLane     = 44
		vIb32     = 45
		vSaveOff0 = 46
		vSaveOff1 = 47
		vBase     = 48
		vBaseLane = 49
		vBaseIb   = 50
		vQhShift  = 51
		vXOff     = 52
		vDG       = 53
		vDU       = 54
		vQsG      = 55
		vQsU      = 56
		vQhG      = 57
		vQhU      = 58
		vScG      = 59
		vLid      = 60
		vScU      = 61
		vT0       = 62
		vT1       = 63
		vT2       = 64
		vT3       = 65
		vT4       = 66
		vT5       = 67
		vT6       = 68
		vT7       = 69
	)

	a := rdna4.NewAsm()

	// 1. Fast scalar early-exit for empty indirect WGs (0 VMEM, 5 cycles!)
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX
	a.SMovB32(3, rdna4.RegTTmp7) // wgIdY (uIdx)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sXLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	cntOff := uint32(0)
	if uniqueMode {
		cntOff = 4
	}
	a.SLoadB32(sTotHits, sRngLo, cntOff)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	// 2. Load expert plan entry into SGPRs
	if uniqueMode {
		a.SLshlB32(sTmp0, 3, rdna4.SImm(6)) // uIdx * 64
		a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
		a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
		a.SLoadB128(sGAddrLo, sPlanPtrLo, 0x00) // GAddr, UAddr
		a.SLoadB32(sCount, sPlanPtrLo, 0x18)    // Count
		a.SLoadB128(sTok0, sPlanPtrLo, 0x20)    // TokIdx[0..3]
		a.SLoadB128(sHid0, sPlanPtrLo, 0x30)    // HidSlot[0..3]
		a.SWaitKMCnt(0)
	} else {
		a.SLshlB32(sTmp0, 3, rdna4.SImm(5)) // uIdx * 32
		a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
		a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
		a.SLoadB128(sGAddrLo, sPlanPtrLo, 0x00) // GAddr, UAddr
		a.SLoadB32(sTok0, sPlanPtrLo, 0x1C)     // TokenIdx
		a.SMovB32(sCount, rdna4.SImm(1))
		a.SMovB32(sHid0, 3) // hidSlot[0] = uIdx
		a.SWaitKMCnt(0)
	}

	// Compute sNb = Cols >> 8, sRowBytes = sNb * 82
	a.SLshrB32(sNb, sCols, rdna4.SImm(8))
	a.SCmpEqU32(sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(sRowBytes, sNb, 82)
	a.SMovB32Lit(sQuarter, 0x3E800000) // 0.25f

	// Compute 64-bit sXTok[k] = XAddr + uint64(sTok[k] * Cols) * 4
	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2)) // Cols * 4
	for k := uint32(0); k < uint32(maxK); k++ {
		a.SMulI32(sTmp0, sTok0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sTok0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sXLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sXHi, sSaveExec)
	}

	// 3. Cooperative 128-bit weight load into LDS[0..6559] + smemSign16[6560..6687] + smemGrid[6688..23071]
	wgShift := uint32(2)
	if rowGroups == 4 {
		wgShift = 4
	}
	a.SLshlB32(sWgRowCur, 2, rdna4.SImm(wgShift)) // wgRow0 = wgX * (4*rowGroups)
	a.SCmpGeU32(sWgRowCur, sRows)
	a.SCBranchSCC1("early_exit")
	if rowGroups > 1 {
		a.SLshlB32(sGrpBytes, sRowBytes, rdna4.SImm(2)) // 4 * sRowBytes
	}
	a.SSubCoU32(sTmp1, sRows, sWgRowCur)
	a.SMinU32(sTmp1, sTmp1, rdna4.SImm(4)) // remRows
	a.SMulI32(sTotalV4, sTmp1, sRowBytes)
	a.SLshrB32(sTotalV4, sTotalV4, rdna4.SImm(4))

	// Advance sGAddr & sUAddr to wgRow0 * sRowBytes
	a.SMulI32(sTmp1, sWgRowCur, sRowBytes)
	a.SMulHiU32(sSaveExec, sWgRowCur, sRowBytes)
	a.SAddCoU32(sGAddrLo, sGAddrLo, sTmp1)
	a.SAddCoCiU32(sGAddrHi, sGAddrHi, sSaveExec)
	a.SAddCoU32(sUAddrLo, sUAddrLo, sTmp1)
	a.SAddCoCiU32(sUAddrHi, sUAddrHi, sSaveExec)

	// Clamp lid & lid+128 to < totalV4, issue 4x GlobalLoadB128Ex(THLoadNT) weights into v[8..23]
	// AND 8x GlobalLoadB128 16 KB iq2s_grid_f16 LUT loads into v[24..55] in ONE wait + ONE barrier!
	// Prologue-only offset regs: vOff0=v61(vScU), vOff1=v62(vT0), vLutOff=v63(vT1), scratch=v64..69(vT2..vT7).
	const (
		vPrOff0   = vScU
		vPrOff1   = vT0
		vPrLutOff = vT1
	)
	a.VCmpGtU32(sTotalV4, vLid)
	a.SMovB32(sSaveExec, rdna4.RegVccLo) // ok0 mask
	a.VCndMaskB32E64(vPrOff0, rdna4.SImm(0), rdna4.VReg(vLid), sSaveExec)
	a.VLshlrevB32(vPrOff0, rdna4.SImm(4), vPrOff0) // vOff0

	a.VAddNcU32Lit(vT2, 128, vLid)
	a.VCmpGtU32(sTotalV4, vT2)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo) // ok1 mask
	a.VCndMaskB32E64(vPrOff1, rdna4.SImm(0), rdna4.VReg(vT2), sSaveExec2)
	a.VLshlrevB32(vPrOff1, rdna4.SImm(4), vPrOff1) // vOff1

	a.VLshlrevB32(vPrLutOff, rdna4.SImm(4), vLid) // lid * 16 for 16 KB LUT

	// Issue GDDR6 weights FIRST, then immediately overlap all 8x L1/L2 LUT loads behind GDDR6 latency!
	a.SClause(1)
	a.GlobalLoadB128Ex(8, vPrOff0, sGAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(12, vPrOff0, sUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(sTmp1, sSaveExec2)
	a.SCBranchExecZ("skip_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(16, vPrOff1, sGAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(20, vPrOff1, sUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.Label("skip_ld1")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	a.SClause(7)
	for g := uint32(0); g < 8; g++ {
		a.GlobalLoadB128(24+g*4, vPrLutOff, sLutLo, int32(g*2048))
	}

	// While weights & LUT are in flight, initialize smemSign16 (lanes 0..15) & zero accumulators!
	a.VCmpGtU32(rdna4.SImm(16), vLid)
	a.SAndSaveExecB32(sTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_sign16")
	a.VAndB32(vT2, rdna4.SImm(1), vLid)
	a.VLshlrevB32(vT2, rdna4.SImm(15), vT2)
	a.VAndB32(vT3, rdna4.SImm(2), vLid)
	a.VLshlrevB32(vT3, rdna4.SImm(30), vT3)
	a.VOrB32(vT2, rdna4.VReg(vT2), vT3) // w0
	a.VAndB32(vT3, rdna4.SImm(4), vLid)
	a.VLshlrevB32(vT3, rdna4.SImm(13), vT3)
	a.VAndB32(vT4, rdna4.SImm(8), vLid)
	a.VLshlrevB32(vT4, rdna4.SImm(28), vT4)
	a.VOrB32(vT3, rdna4.VReg(vT3), vT4) // w1
	a.VLshlrevB32(vT4, rdna4.SImm(3), vLid)
	a.DSStoreB64(vT4, vT2, ldsSign16)
	a.Label("skip_sign16")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	// Precompute sSubID & sRow while loads finish!
	a.VLshrrevB32(vT2, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT2, rdna4.SImm(0))
	a.SAddCoU32(sRow, sWgRowCur, sSubID) // wgRow0 + sSubID
	if rowGroups == 1 {
		for k := uint32(0); k < uint32(maxK); k++ {
			a.VMovB32(vG+k, rdna4.SImm(0))
			a.VMovB32(vU+k, rdna4.SImm(0))
		}
	}

	// Commit loaded weights & 16 KB LUT into LDS via DSStoreB128!
	a.SWaitLoadCnt(0)
	a.SClause(7)
	for g := uint32(0); g < 8; g++ {
		a.DSStoreB128(vPrLutOff, 24+g*4, ldsGrid+uint16(g*2048))
	}
	a.SAndSaveExecB32(sTmp1, sSaveExec)
	a.SCBranchExecZ("skip_st0")
	a.SClause(1)
	a.DSStoreB128(vPrOff0, 8, 0)
	a.DSStoreB128(vPrOff0, 12, ldsHalf)
	a.Label("skip_st0")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	a.SAndSaveExecB32(sTmp1, sSaveExec2)
	a.SCBranchExecZ("skip_st1")
	a.SClause(1)
	a.DSStoreB128(vPrOff1, 16, 0)
	a.DSStoreB128(vPrOff1, 20, ldsHalf)
	a.Label("skip_st1")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	// Precompute per-lane loop invariants while DS stores drain!
	// lane = vLid & 31, ib32 = lane >> 2, l = lane & 3
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vIb32, rdna4.SImm(2), vLane)
	a.VAndB32(vT5, rdna4.SImm(3), vLane)
	// qhShift = 8 - 2*l
	a.VLshlrevB32(vT6, rdna4.SImm(1), vT5)
	a.VSubNcU32(vQhShift, rdna4.SImm(8), vT6)
	// sHiHalfMask = ((l & 2) != 0)
	a.VAndB32(vT6, rdna4.SImm(2), vT5)
	a.VCmpNeU32(rdna4.SImm(0), vT6)
	a.SMovB32(sHiHalfMask, rdna4.RegVccLo)
	a.SMulI32(sSubBase, sSubID, sRowBytes)
	if rowGroups == 1 {
		a.VLshlrevB32(vXOff, rdna4.SImm(5), vLane)
		a.VMovB32(vBase, sSubBase)
		a.VAddNcU32(vBaseLane, rdna4.VReg(vBase), vLane)
		a.VAddNcU32(vBaseIb, rdna4.VReg(vBase), vIb32)
	}

	a.SWaitDSCnt(0)
	a.SBarrier()

	if rowGroups == 1 {
		// Exit wave if sRow >= sRows (AFTER barrier!)
		a.SCmpGeU32(sRow, sRows)
		a.SCBranchSCC1("early_exit")
	}

	// Helper: read IQ2_S metadata for current vBase* from LDS, advance vBase* += 82,
	// output: dstDbG, dstDbU, dstSgnG, dstSgnU, and LUT byte offsets in vT0 (Gate), vT1 (Up).
	emitDecodeMeta := func(dstDbG, dstDbU, dstSgnG, dstSgnU uint32) {
		a.SClause(9)
		a.DSLoadU16(vDG, vBase, 0)
		a.DSLoadU8(vQsG, vBaseLane, 2)
		a.DSLoadU8(dstSgnG, vBaseLane, 34)
		a.DSLoadU8(vQhG, vBaseIb, 66)
		a.DSLoadU8(vScG, vBaseIb, 74)
		a.DSLoadU16(vDU, vBase, ldsHalf)
		a.DSLoadU8(vQsU, vBaseLane, ldsHalf+2)
		a.DSLoadU8(dstSgnU, vBaseLane, ldsHalf+34)
		a.DSLoadU8(vQhU, vBaseIb, ldsHalf+66)
		a.DSLoadU8(vScU, vBaseIb, ldsHalf+74)

		a.VAddNcU32Lit(vBase, 82, vBase)
		a.VAddNcU32Lit(vBaseLane, 82, vBaseLane)
		a.VAddNcU32Lit(vBaseIb, 82, vBaseIb)
		a.SWaitDSCnt(0)

		// Gate & Up d -> f32
		a.VCvtF32F16E64(vDG, rdna4.VReg(vDG), false)
		a.VCvtF32F16E64(vDU, rdna4.VReg(vDU), false)

		// scNib = isHiHalf ? (sc >> 4) : (sc & 0xF); db = d * (0.5 + float(scNib)) * 0.25
		a.VLshrrevB32(vT2, rdna4.SImm(4), vScG)
		a.VAndB32(vT3, rdna4.SImm(15), vScG)
		a.VCndMaskB32E64(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), sHiHalfMask)
		a.VCvtF32U32(vT2, rdna4.VReg(vT2))
		a.VAddF32(vT2, rdna4.SFltPos05, vT2)
		a.VMulF32(vT2, sQuarter, vT2)
		a.VMulF32(dstDbG, rdna4.VReg(vDG), vT2)

		a.VLshrrevB32(vT2, rdna4.SImm(4), vScU)
		a.VAndB32(vT3, rdna4.SImm(15), vScU)
		a.VCndMaskB32E64(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), sHiHalfMask)
		a.VCvtF32U32(vT2, rdna4.VReg(vT2))
		a.VAddF32(vT2, rdna4.SFltPos05, vT2)
		a.VMulF32(vT2, sQuarter, vT2)
		a.VMulF32(dstDbU, rdna4.VReg(vDU), vT2)

		// gOff = (qs | ((qh << qhShift) & 0x300)) << 4
		a.VLshlrevB32(vT0, rdna4.VReg(vQhShift), vQhG)
		a.VAndB32Lit(vT0, 0x300, vT0)
		a.VOrB32(vT0, rdna4.VReg(vT0), vQsG)
		a.VLshlrevB32(vT0, rdna4.SImm(4), vT0)

		a.VLshlrevB32(vT1, rdna4.VReg(vQhShift), vQhU)
		a.VAndB32Lit(vT1, 0x300, vT1)
		a.VOrB32(vT1, rdna4.VReg(vT1), vQsU)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
	}

	// =========================================================================
	// 4. LDS-Grid IQ2_S Block Loop (b = 0 .. sNb-1) — ZERO global LUT gathers!
	//    Exact FP32 FMA (matches T=1 bit-for-bit for Gate A) + ping-pong X[0..3] prefetching!
	// =========================================================================
	const (
		vWG = 70 // 70..77 (unpacked F32 Gate weights reused across all tokens t=0..3!)
		vWU = 78 // 78..85 (unpacked F32 Up weights reused across all tokens t=0..3!)
	)
	emitDotTok := func(t uint32, vXSrc uint32) {
		if uniqueMode {
			a.VMulF32(vT4, rdna4.VReg(vWG+0), vXSrc+0)
			a.VMulF32(vT5, rdna4.VReg(vWU+0), vXSrc+0)
			for i := uint32(1); i < 8; i++ {
				a.VFmacF32(vT4, rdna4.VReg(vWG+i), vXSrc+i)
				a.VFmacF32(vT5, rdna4.VReg(vWU+i), vXSrc+i)
			}
			a.VFmacF32(vG+t, rdna4.VReg(vCurDbG), vT4)
			a.VFmacF32(vU+t, rdna4.VReg(vCurDbU), vT5)
		} else {
			a.VMovB32(vT4, rdna4.SImm(0))
			a.VMovB32(vT5, rdna4.SImm(0))
			for wi := uint32(0); wi < 4; wi++ {
				a.VCvtF32F16E64(vT0, rdna4.VReg(vCurLutG+wi), false)
				a.VCvtF32F16E64(vT1, rdna4.VReg(vCurLutU+wi), false)
				a.VFmacF32(vT4, rdna4.VReg(vT0), vXSrc+wi*2+0)
				a.VFmacF32(vT5, rdna4.VReg(vT1), vXSrc+wi*2+0)
				a.VCvtF32F16E64(vT0, rdna4.VReg(vCurLutG+wi), true)
				a.VCvtF32F16E64(vT1, rdna4.VReg(vCurLutU+wi), true)
				a.VFmacF32(vT4, rdna4.VReg(vT0), vXSrc+wi*2+1)
				a.VFmacF32(vT5, rdna4.VReg(vT1), vXSrc+wi*2+1)
			}
			a.VFmacF32(vG+t, rdna4.VReg(vCurDbG), vT4)
			a.VFmacF32(vU+t, rdna4.VReg(vCurDbU), vT5)
		}
	}

	if rowGroups > 1 {
		a.SMovB32(sRowGrp, rdna4.SImm(0))
		a.Label("rowGrp_loop")
		for k := uint32(0); k < uint32(maxK); k++ {
			a.VMovB32(vG+k, rdna4.SImm(0))
			a.VMovB32(vU+k, rdna4.SImm(0))
		}
		a.VLshlrevB32(vXOff, rdna4.SImm(5), vLane)
		a.VMovB32(vBase, sSubBase)
		a.VAddNcU32(vBaseLane, rdna4.VReg(vBase), vLane)
		a.VAddNcU32(vBaseIb, rdna4.VReg(vBase), vIb32)
	}
	a.SMovB32(sB, rdna4.SImm(0))

	a.Label("blk_loop")
	// 4a. Issue X[0] (and X[1] if sCount >= 2!) FIRST so L1/L2 X loads overlap all LDS metadata & LUT reads!
	a.SClause(1)
	a.GlobalLoadB128(vX0+0, vXOff, sXTok0, 0)
	a.GlobalLoadB128(vX0+4, vXOff, sXTok0, 16)
	if uniqueMode {
		a.SCmpLtU32(sCount, rdna4.SImm(2))
		a.SCBranchSCC1("skip_x1_pre")
		a.SClause(1)
		a.GlobalLoadB128(vX1+0, vXOff, sXTok0+2, 0)
		a.GlobalLoadB128(vX1+4, vXOff, sXTok0+2, 16)
		a.Label("skip_x1_pre")
	}

	// 4b. Decode metadata + read sign masks & 16 KB grid LUT from LDS in ONE burst!
	emitDecodeMeta(vCurDbG, vCurDbU, vCurSgnG, vCurSgnU)
	a.VAndB32(vT2, rdna4.SImm(15), vCurSgnG)
	a.VLshlrevB32(vT2, rdna4.SImm(3), vT2)
	a.VLshrrevB32(vT3, rdna4.SImm(4), vCurSgnG)
	a.VLshlrevB32(vT3, rdna4.SImm(3), vT3)
	a.VAndB32(vT4, rdna4.SImm(15), vCurSgnU)
	a.VLshlrevB32(vT4, rdna4.SImm(3), vT4)
	a.VLshrrevB32(vT5, rdna4.SImm(4), vCurSgnU)
	a.VLshlrevB32(vT5, rdna4.SImm(3), vT5)
	a.SClause(5)
	a.DSLoadB64(vSmG+0, vT2, ldsSign16)
	a.DSLoadB64(vSmG+2, vT3, ldsSign16)
	a.DSLoadB64(vSmU+0, vT4, ldsSign16)
	a.DSLoadB64(vSmU+2, vT5, ldsSign16)
	a.DSLoadB128(vCurLutG, vT0, ldsGrid)
	a.DSLoadB128(vCurLutU, vT1, ldsGrid)
	a.SWaitDSCnt(0)

	// Apply sign XOR masks & unpack ONCE to F32 (while X[0..1] finish arriving!)
	for wi := uint32(0); wi < 4; wi++ {
		a.VXorB32(vCurLutG+wi, rdna4.VReg(vCurLutG+wi), vSmG+wi)
		a.VXorB32(vCurLutU+wi, rdna4.VReg(vCurLutU+wi), vSmU+wi)
	}
	if uniqueMode {
		for wi := uint32(0); wi < 4; wi++ {
			a.VCvtF32F16E64(vWG+wi*2+0, rdna4.VReg(vCurLutG+wi), false)
			a.VCvtF32F16E64(vWG+wi*2+1, rdna4.VReg(vCurLutG+wi), true)
			a.VCvtF32F16E64(vWU+wi*2+0, rdna4.VReg(vCurLutU+wi), false)
			a.VCvtF32F16E64(vWU+wi*2+1, rdna4.VReg(vCurLutU+wi), true)
		}
	}

	// Wait for X[0] (and X[1] if sCount >= 2 — already overlapped with LDS decode & unpack!)
	a.SWaitLoadCnt(0)
	emitDotTok(0, vX0)

	if uniqueMode {
		a.SCmpLtU32(sCount, rdna4.SImm(2))
		a.SCBranchSCC1("toks_done")
		// Issue X[2] into free vX0 while computing token 1 from vX1!
		a.SCmpLtU32(sCount, rdna4.SImm(3))
		a.SCBranchSCC1("do_tok1_only")
		a.SClause(1)
		a.GlobalLoadB128(vX0+0, vXOff, sXTok0+4, 0)
		a.GlobalLoadB128(vX0+4, vXOff, sXTok0+4, 16)
		emitDotTok(1, vX1)
		a.SWaitLoadCnt(0)
		// Issue X[3] into free vX1 while computing token 2 from vX0!
		a.SCmpLtU32(sCount, rdna4.SImm(4))
		a.SCBranchSCC1("do_tok2_only")
		a.SClause(1)
		a.GlobalLoadB128(vX1+0, vXOff, sXTok0+6, 0)
		a.GlobalLoadB128(vX1+4, vXOff, sXTok0+6, 16)
		emitDotTok(2, vX0)
		a.SWaitLoadCnt(0)
		emitDotTok(3, vX1)
		a.SBranch("toks_done")

		a.Label("do_tok1_only")
		emitDotTok(1, vX1)
		a.SBranch("toks_done")

		a.Label("do_tok2_only")
		emitDotTok(2, vX0)
		a.Label("toks_done")
	}

	// Advance sB & vXOff += 1024 B (256 floats)
	a.SAddCoU32(sB, sB, rdna4.SImm(1))
	a.SCmpLtU32(sB, sNb)
	a.SCBranchSCC0("blk_done")
	a.VAddNcU32Lit(vXOff, 1024, vXOff)
	a.SBranch("blk_loop")

	// =========================================================================
	// 5. Wave32 Reduction + SwiGLU(gSum, uSum) + Output Store
	//    When rowGroups > 1, prefetch next 4-row group's GDDR6 weights into free v[8..23]
	//    RIGHT BEFORE Wave32Reduce + SwiGLU + GlobalStoreB32 for full overlap!
	// =========================================================================
	a.Label("blk_done")
	if rowGroups > 1 {
		a.SAddCoU32(sTmp0, sRowGrp, rdna4.SImm(1))
		a.SCmpLtU32(sTmp0, rdna4.SImm(rowGroups))
		a.SCBranchSCC0("skip_next_grp_pref")
		a.SAddCoU32(sWgRowCur, sWgRowCur, rdna4.SImm(4))
		a.SAddCoU32(sGAddrLo, sGAddrLo, sGrpBytes)
		a.SAddCoCiU32(sGAddrHi, sGAddrHi, rdna4.SImm(0))
		a.SAddCoU32(sUAddrLo, sUAddrLo, sGrpBytes)
		a.SAddCoCiU32(sUAddrHi, sUAddrHi, rdna4.SImm(0))
		a.SMovB32(sTotalV4, rdna4.SImm(0))
		a.SCmpLtU32(sWgRowCur, sRows)
		a.SCBranchSCC0("grp_v4_zero")
		a.SSubCoU32(sTmp1, sRows, sWgRowCur)
		a.SMinU32(sTmp1, sTmp1, rdna4.SImm(4))
		a.SMulI32(sTotalV4, sTmp1, sRowBytes)
		a.SLshrB32(sTotalV4, sTotalV4, rdna4.SImm(4))
		a.Label("grp_v4_zero")
		a.VCmpGtU32(sTotalV4, vLid)
		a.SMovB32(sSaveExec, rdna4.RegVccLo)
		a.VCndMaskB32E64(vSaveOff0, rdna4.SImm(0), rdna4.VReg(vLid), sSaveExec)
		a.VLshlrevB32(vSaveOff0, rdna4.SImm(4), vSaveOff0)

		a.VAddNcU32Lit(vT2, 128, vLid)
		a.VCmpGtU32(sTotalV4, vT2)
		a.SMovB32(sSaveExec2, rdna4.RegVccLo)
		a.VCndMaskB32E64(vSaveOff1, rdna4.SImm(0), rdna4.VReg(vT2), sSaveExec2)
		a.VLshlrevB32(vSaveOff1, rdna4.SImm(4), vSaveOff1)

		a.SAndSaveExecB32(sTmp1, sSaveExec)
		a.SCBranchExecZ("skip_nxt_ld0")
		a.SClause(1)
		a.GlobalLoadB128Ex(8, vSaveOff0, sGAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(12, vSaveOff0, sUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.Label("skip_nxt_ld0")
		a.SMovB32(rdna4.RegExecLo, sTmp1)

		a.SAndSaveExecB32(sTmp1, sSaveExec2)
		a.SCBranchExecZ("skip_nxt_ld1")
		a.SClause(1)
		a.GlobalLoadB128Ex(16, vSaveOff1, sGAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(20, vSaveOff1, sUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.Label("skip_nxt_ld1")
		a.SMovB32(rdna4.RegExecLo, sTmp1)
		a.Label("skip_next_grp_pref")

		a.SCmpGeU32(sRow, sRows)
		a.SCBranchSCC1("epilog_done")
	}
	const bitsNegLog2E uint32 = 0xBFB8AA3B
	for t := uint32(0); t < uint32(maxK); t++ {
		if uniqueMode && t > 0 {
			a.SCmpLeU32(sCount, rdna4.SImm(t))
			a.SCBranchSCC1("epilog_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vG+t, vT0)
		rdna4.EmitWave32ReduceSumF32(a, vU+t, vT0)

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1)) // lane 0 only
		// SiLU(gSum) * uSum = (gSum / (1 + exp(-gSum))) * uSum
		a.VMulF32Lit(vT0, bitsNegLog2E, vG+t)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0)
		a.VRcpF32(vT1, rdna4.VReg(vT0))
		a.VFmaF32Mod(vT2, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT1, rdna4.VReg(vT2), rdna4.VReg(vT1), rdna4.VReg(vT1))
		a.VMulF32(vT1, rdna4.VReg(vG+t), vT1)
		a.VMulF32(vT1, rdna4.VReg(vT1), vU+t)

		// outByteOff = (sHidSlot[t] * sRows + sRow) * 4
		a.SMulI32(sTmp0, sHid0+t, sRows)
		a.SAddCoU32(sTmp0, sTmp0, sRow)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
		a.VMovB32(vT0, sTmp0)
		a.GlobalStoreB32(vT0, vT1, sOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	if uniqueMode {
		a.Label("epilog_done")
	}

	if rowGroups > 1 {
		a.SAddCoU32(sRowGrp, sRowGrp, rdna4.SImm(1))
		a.SAddCoU32(sRow, sRow, rdna4.SImm(4))
		a.SCmpLtU32(sRowGrp, rdna4.SImm(rowGroups))
		a.SCBranchSCC0("all_grps_done")

		// All 4 waves finished reading group g's smemW; commit prefetched group g+1 weights into smemW!
		a.SBarrier()
		a.SWaitLoadCnt(0)
		a.SAndSaveExecB32(sTmp1, sSaveExec)
		a.SCBranchExecZ("skip_nxt_st0")
		a.SClause(1)
		a.DSStoreB128(vSaveOff0, 8, 0)
		a.DSStoreB128(vSaveOff0, 12, ldsHalf)
		a.Label("skip_nxt_st0")
		a.SMovB32(rdna4.RegExecLo, sTmp1)

		a.SAndSaveExecB32(sTmp1, sSaveExec2)
		a.SCBranchExecZ("skip_nxt_st1")
		a.SClause(1)
		a.DSStoreB128(vSaveOff1, 16, 0)
		a.DSStoreB128(vSaveOff1, 20, ldsHalf)
		a.Label("skip_nxt_st1")
		a.SMovB32(rdna4.RegExecLo, sTmp1)

		a.SWaitDSCnt(0)
		a.SBarrier()
		a.SBranch("rowGrp_loop")
		a.Label("all_grps_done")
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEGateUpV2IQ2SRawSpec(%s): %v", name, err))
	}
	vgprCnt := uint32(72)
	if uniqueMode {
		vgprCnt = 88
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     vgprCnt,
		SGPRCount:     64,
		LDSBytes:      23072,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero:   false, // WGP mode: 128 KB / 23,072 B = 5 WGs/WGP (20 waves/WGP)!
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEUniqDownV2IQ4NLRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Unique MoE Down kernel for IQ4_NL weights (16 rows/WG = 4 rows/wave, 2 pairs of 2 rows/wave).
// 100% compatible with BatchMultiExpertPushConst (64 B) & Grid = (ceil(Rows/16), NumUnique, 1), localX = 128.
//
// Key optimizations:
//   - Scalar SLoadB32 early-exit for empty indirect WGs (5 cycles).
//   - All 64-bit pointers (DAddr, XTok[0..3]) & Count live in SGPRs (0 64-bit VGPR adds, 0 OpIf flushes).
//   - 128-bit DSStoreB128 staging + pair1 prefetched DURING pair0 compute + hardware DSLoadU16/DSLoadU8!
//   - Fits in 64 VGPRs (W/SM=16 max occupancy).
func BuildMoEUniqDownV2IQ4NLRawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d", gguf.TypeIQ4_NL)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sHidBaseLo, sHidBaseHi = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sTotHits               = 16
		sRows                  = 17
		sCols                  = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                  = 22
		sTmp1                  = 23
		sDAddrLo, sDAddrHi     = 24, 25
		sP1AddrLo, sP1AddrHi   = 26, 27
		sCount                 = 28
		sSubID                 = 29
		sRowWaveBase           = 30
		sNb                    = 31
		sRowBytes              = 32
		sNChunks               = 33
		sRemV4                 = 34
		sSubBase               = 35
		sHid0                  = 36 // 36..39 (4-aligned for SLoadB128!)
		sXTok0                 = 40 // 40:41, 42:43, 44:45, 46:47
		sSaveExec              = 48
		sSaveExec2             = 49
		sHalfLeaderMask        = 50 // bits 0 and 16
		sRow0                  = 51
		sRow1                  = 52
	)

	// LDS map (3,008 B total):
	//   [0 .. 2943]    : smemW (4 waves x 736 B = 184 u32/wave; 2 rows x 360 B = 720 B <= 736 B!)
	//   [2944 .. 3007] : smemLut (16 F32 = 64 B)
	const (
		waveBytes uint32 = 736
		ldsLut    uint16 = 2944
	)

	// VGPR map (64 VGPRs -> W/SM=16!):
	//   v[0:3]   : vAcc[0..3]
	//   v[4:7]   : vP0 (4x u32 first B128 load)
	//   v[8:11]  : vPLast (4x u32 tail B128 load)
	//   v[12:19] : vXLo[0..3], vXHi[0..3]
	//   v[20:27] : vLo[0..3], vHi[0..3] (LUT f32 values)
	//   v[28:35] : invariants (vLid, vLane, vLdOff0, vLdOff1, vSmWr0, vSmWr1, vRHalf, vLane16)
	//   v[36:47] : loop vars & scratch (vC, vBOff, vD, vQs0..vQs3, vT0..vT4)
	const (
		vAcc     = 0
		vP0      = 4
		vPLast   = 8
		vXLo     = 12
		vXHi     = 16
		vLo      = 20
		vHi      = 24
		vLid     = 28
		vLane    = 29
		vLdOff0  = 30
		vLdOff1  = 31
		vSmWr0   = 32
		vSmWr1   = 33
		vRHalfB  = 34 // rHalf * rowBytes + subBase
		vLane16  = 35
		vC       = 36
		vD       = 37
		vB0      = 38
		vB1      = 39
		vB2      = 40
		vB3      = 41
		vT0      = 42
		vT1      = 43
		vT2      = 44
		vT3      = 45
		vXOff    = 46
		vRHalf   = 47
	)

	a := rdna4.NewAsm()

	// 1. Fast scalar early-exit
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sHidBaseLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(sTotHits, sRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	// 2. Load 16-entry IQ4_NL LUT into LDS[2944..3007] (lanes 0..15)
	a.VCmpGtU32(rdna4.SImm(16), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_lut")
	a.GlobalLoadI8(vT0, vLid, sLutLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32I32(vT0, rdna4.VReg(vT0))
	a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT1, vT0, ldsLut)
	a.Label("skip_lut")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Load plan entry (64 B): BDADown at +16, Count at +24, HidSlot[0..3] at +48
	a.SLshlB32(sTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB64(sDAddrLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sCount, sPlanPtrLo, 0x18)
	a.SLoadB128(sHid0, sPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Wave coordinates
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vRHalf, rdna4.SImm(4), vLane)
	a.VAndB32(vLane16, rdna4.SImm(15), vLane)

	// sRowWaveBase = wgX*16 + sSubID*4
	a.SLshlB32(sRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.SAddCoU32(sRowWaveBase, sRowWaveBase, sTmp0)
	a.SCmpGeU32(sRowWaveBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SMulI32Lit(sRowBytes, sNb, 18)
	a.SLshlB32(sNChunks, sNb, rdna4.SImm(2))
	a.SMulI32Lit(sSubBase, sSubID, waveBytes)

	// pairV4 = (rowBytes * 2) >> 4 = rowBytes >> 3; remV4 = pairV4 - 32 (clamped >= 0)
	a.SLshrB32(sTmp0, sRowBytes, rdna4.SImm(3))
	a.SSubCoU32(sRemV4, sTmp0, rdna4.SImm(32))
	a.SCmpGeU32(sTmp0, rdna4.SImm(32))
	a.SCSelectB32(sRemV4, sRemV4, rdna4.SImm(0))

	// sXTok[k] = sHidBase + uint64(sHidSlot[k] * sCols) * 4
	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2))
	for k := uint32(0); k < 4; k++ {
		a.SMulI32(sTmp0, sHid0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sHid0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sHidBaseLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sHidBaseHi, sSaveExec)
	}

	// pair0Addr = dAddr + sRowWaveBase * sRowBytes; pair1Addr = pair0Addr + 2 * sRowBytes
	a.SMulI32(sTmp0, sRowWaveBase, sRowBytes)
	a.SMulHiU32(sTmp1, sRowWaveBase, sRowBytes)
	a.SAddCoU32(sDAddrLo, sDAddrLo, sTmp0)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, sTmp1)
	a.SLshlB32(sTmp0, sRowBytes, rdna4.SImm(1))
	a.SAddCoU32(sP1AddrLo, sDAddrLo, sTmp0)
	a.SAddCoCiU32(sP1AddrHi, sDAddrHi, rdna4.SImm(0))

	// Offsets for 128-bit pair load & LDS store
	a.VLshlrevB32(vLdOff0, rdna4.SImm(4), vLane)
	a.VAddNcU32Lit(vLdOff1, 512, vLdOff0)
	a.VAddNcU32(vSmWr0, sSubBase, vLdOff0)
	a.VAddNcU32(vSmWr1, sSubBase, vLdOff1)

	// vRHalfB = sSubBase + rHalf * sRowBytes
	a.VMulLoU32(vRHalfB, rdna4.VReg(vRHalf), sRowBytes)
	a.VAddNcU32(vRHalfB, sSubBase, vRHalfB)

	// Save remV4 mask in sSaveExec2
	a.VCmpGtU32(sRemV4, vLane)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)

	emitLoadPair := func(sAddrLo uint32, tag string) {
		a.GlobalLoadB128Ex(vP0, vLdOff0, sAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.GlobalLoadB128Ex(vPLast, vLdOff1, sAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitCommitPair := func(tag string) {
		a.DSStoreB128(vSmWr0, vP0, 0)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.DSStoreB128(vSmWr1, vPLast, 0)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
	}

	// Load pair 0 into LDS
	emitLoadPair(sDAddrLo, "p0_ld_skip")
	a.SWaitLoadCnt(0)
	emitCommitPair("p0_st_skip")

	emitEvalPair := func(pairIdx uint32, prefetchNext bool) {
		for k := uint32(0); k < 4; k++ {
			a.VMovB32(vAcc+k, rdna4.SImm(0))
		}

		// Chunk loop: vC = vLane16; while vC < sNChunks; vC += 16
		a.VMovB32(vC, rdna4.VReg(vLane16))
		a.Label(fmt.Sprintf("p%d_cloop", pairIdx))
		a.VCmpGtU32(sNChunks, vC)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("p%d_cdone", pairIdx))

		// b = vC >> 2 (vT0), q4 = vC & 3 (vT1)
		a.VLshrrevB32(vT0, rdna4.SImm(2), vC)
		a.VAndB32(vT1, rdna4.SImm(3), vC)
		// bOff = vRHalfB + b * 18 (vT2), qsOff = bOff + 2 + q4*4 (vT3)
		a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), 18, rdna4.VReg(vRHalfB))
		a.VLshlrevB32(vT3, rdna4.SImm(2), vT1)
		a.VAddNcU32(vT3, rdna4.VReg(vT2), vT3)

		// Hardware DSLoadU16 for d + 4x DSLoadU8 for the 4 packed bytes (0 unaligned shift/extract!)
		a.SClause(4)
		a.DSLoadU16(vD, vT2, 0)
		a.DSLoadU8(vB0, vT3, 2)
		a.DSLoadU8(vB1, vT3, 3)
		a.DSLoadU8(vB2, vT3, 4)
		a.DSLoadU8(vB3, vT3, 5)

		// vXOff = ((b << 3) + q4) * 16 = (b << 7) + (q4 << 4)
		a.VLshlrevB32(vXOff, rdna4.SImm(7), vT0)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
		a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

		// Issue X[0] loads immediately (overlaps with DSLoad!)
		a.SClause(1)
		a.GlobalLoadB128(vXLo, vXOff, sXTok0, 0)
		a.GlobalLoadB128(vXHi, vXOff, sXTok0, 64)

		a.SWaitDSCnt(0)
		a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)

		// LUT lookups for all 8 nibbles in ONE SClause(7) burst!
		for k := uint32(0); k < 4; k++ {
			a.VAndB32(vT0, rdna4.SImm(15), vB0+k)
			a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
			a.VLshrrevB32(vT1, rdna4.SImm(4), vB0+k)
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
			a.DSLoadB32(vLo+k, vT0, ldsLut)
			a.DSLoadB32(vHi+k, vT1, ldsLut)
		}
		a.SWaitDSCnt(0)

		emitDot := func(t uint32) {
			a.VMulF32(vT0, rdna4.VReg(vLo+0), vXLo+0)
			a.VMulF32(vT1, rdna4.VReg(vHi+0), vXHi+0)
			for k := uint32(1); k < 4; k++ {
				a.VFmacF32(vT0, rdna4.VReg(vLo+k), vXLo+k)
				a.VFmacF32(vT1, rdna4.VReg(vHi+k), vXHi+k)
			}
			a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
			a.VFmacF32(vAcc+t, rdna4.VReg(vD), vT0)
		}

		// Token 0 (wait for X[0])
		a.SWaitLoadCnt(0)
		emitDot(0)

		// Tokens 1..3
		for t := uint32(1); t < 4; t++ {
			a.SCmpLeU32(sCount, rdna4.SImm(t))
			a.SCBranchSCC1(fmt.Sprintf("p%d_tdone", pairIdx))
			a.SClause(1)
			a.GlobalLoadB128(vXLo, vXOff, sXTok0+t*2, 0)
			a.GlobalLoadB128(vXHi, vXOff, sXTok0+t*2, 64)
			a.SWaitLoadCnt(0)
			emitDot(t)
		}
		a.Label(fmt.Sprintf("p%d_tdone", pairIdx))

		a.VAddNcU32(vC, rdna4.SImm(16), vC)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SBranch(fmt.Sprintf("p%d_cloop", pairIdx))
		a.Label(fmt.Sprintf("p%d_cdone", pairIdx))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		if prefetchNext {
			// Issue pair 1 prefetch right BEFORE butterfly reduction & global stores (ZERO X load conflict!)
			a.SAddCoU32(sTmp0, sRowWaveBase, rdna4.SImm(2))
			a.SCmpLtU32(sTmp0, sRows)
			a.SCBranchSCC0("skip_p1_pref")
			emitLoadPair(sP1AddrLo, "p1_ld_skip")
			a.Label("skip_p1_pref")
		}

		// Half-wave (16-lane) reduction & store for row0 (lane 0) and row1 (lane 16)!
		a.SAddCoU32(sRow0, sRowWaveBase, rdna4.SImm(pairIdx*2))
		a.SAddCoU32(sRow1, sRow0, rdna4.SImm(1))
		for k := uint32(0); k < 4; k++ {
			if k > 0 {
				a.SCmpLeU32(sCount, rdna4.SImm(k))
				a.SCBranchSCC1(fmt.Sprintf("p%d_edone", pairIdx))
			}
			// 16-lane butterfly reduction (XOR 1, 2, 4, 8 via DPP/DS_SWIZZLE)
			a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
			a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
			a.DSSwizzleB32(vT0, vAcc+k, 0x101F) // XOR 4
			a.SWaitDSCnt(0)
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
			a.DSSwizzleB32(vT0, vAcc+k, 0x201F) // XOR 8
			a.SWaitDSCnt(0)
			a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)

			// Store lane 0 (sRow0) and lane 16 (sRow1)
			a.SMulI32(sTmp0, sHid0+k, sRows)
			a.SAddCoU32(sTmp1, sTmp0, sRow0)
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
			a.SCmpLtU32(sRow0, sRows)
			a.SCBranchSCC0(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))
			a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
			a.VMovB32(vT0, sTmp1)
			a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			a.Label(fmt.Sprintf("p%d_sk0_%d", pairIdx, k))

			a.SCmpLtU32(sRow1, sRows)
			a.SCBranchSCC0(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
			a.SAddCoU32(sTmp1, sTmp0, sRow1)
			a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(2))
			a.SMovB32Lit(rdna4.RegExecLo, 0x00010000) // lane 16
			a.VMovB32(vT0, sTmp1)
			a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			a.Label(fmt.Sprintf("p%d_sk1_%d", pairIdx, k))
		}
		a.Label(fmt.Sprintf("p%d_edone", pairIdx))

		if prefetchNext {
			a.SAddCoU32(sTmp0, sRowWaveBase, rdna4.SImm(2))
			a.SCmpLtU32(sTmp0, sRows)
			a.SCBranchSCC0("all_done")
			a.SWaitLoadCnt(0)
			emitCommitPair("p1_st_skip")
		}
	}

	emitEvalPair(0, true)
	emitEvalPair(1, false)

	a.Label("all_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2IQ4NLRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
		SGPRCount:     64,
		LDSBytes:      3008,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero: true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEUniqDownV2Q20RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Unique MoE Down kernel for Q2_0 weights (16 rows/WG = 4 rows/wave, 8 lanes/row).
// Uses scalar early-exit, SGPR pointers, DSStoreB128 staging, DSLoadU16/DSLoadU8, and VDot2F32F16!
func BuildMoEUniqDownV2Q20RawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_UniqDownV2_%d", gguf.TypeQ2_0)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sHidBaseLo, sHidBaseHi = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sTotHits               = 16
		sRows                  = 17
		sCols                  = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                  = 22
		sTmp1                  = 23
		sDAddrLo, sDAddrHi     = 24, 25
		sCount                 = 28
		sSubID                 = 29
		sRowWaveBase           = 30
		sNb                    = 31
		sRowBytes              = 32
		sNChunks               = 33
		sRemV4                 = 34
		sSubBase               = 35
		sHid0                  = 36 // 36..39
		sXTok0                 = 40 // 40:41..46:47
		sSaveExec              = 48
		sSaveExec2             = 49
	)

	const (
		waveBytes uint32 = 736
		ldsLut    uint16 = 2944 // 16 x u32 packed FP16x2 = 64 B
	)

	const (
		vAcc     = 0  // 0..3
		vP0      = 4  // 4..7
		vPLast   = 8  // 8..11
		vW       = 12 // 12..27 (16 unpacked F32 weights reused across all tokens t=0..3!)
		vX       = 28 // 28..43 (4x Vec4F32 = 16 floats!)
		vLid     = 44
		vLane    = 45
		vRQuad   = 46
		vLane8   = 47
		vRQuadB  = 48
		vC       = 49
		vD       = 50
		vB0      = 51
		vB1      = 52
		vB2      = 53
		vB3      = 54
		vT0      = 55
		vT1      = 56
		vT2      = 57
		vT3      = 58
		vXOff    = 59
		vLdOff0  = 60
		vLdOff1  = 61
		vSmWr0   = 62
		vSmWr1   = 63
	)

	a := rdna4.NewAsm()

	// 1. Fast scalar early-exit
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sHidBaseLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	a.SLoadB32(sTotHits, sRngLo, 4)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	// 2. Build 16-entry packed FP16x2 Q2_0 LUT in LDS[2944..3007] (lanes 0..15)
	//    q in {0,1,2,3} -> {-1.0 (0xBC00), 0.0 (0x0000), +1.0 (0x3C00), +2.0 (0x4000)}
	a.VCmpGtU32(rdna4.SImm(16), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_q2lut")
	emitQ2F16 := func(dst, qReg uint32) {
		// v01 = (q==0) ? 0xBC00 : 0x0000
		a.VCmpEqU32(rdna4.SImm(0), qReg)
		a.VMovB32Lit(vT2, 0xBC00)
		a.VCndMaskB32E64(dst, rdna4.SImm(0), rdna4.VReg(vT2), rdna4.RegVccLo)
		// v23 = (q==2) ? 0x3C00 : 0x4000
		a.VCmpEqU32(rdna4.SImm(2), qReg)
		a.VMovB32Lit(vT2, 0x3C00)
		a.VMovB32Lit(vT3, 0x4000)
		a.VCndMaskB32E64(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.RegVccLo)
		// dst = (q < 2) ? v01 : v23
		a.VCmpGtU32(rdna4.SImm(2), qReg)
		a.VCndMaskB32E64(dst, rdna4.VReg(vT2), rdna4.VReg(dst), rdna4.RegVccLo)
	}
	a.VAndB32(vT0, rdna4.SImm(3), vLid)
	emitQ2F16(vB0, vT0)
	a.VLshrrevB32(vT1, rdna4.SImm(2), vLid)
	emitQ2F16(vB1, vT1)
	a.VLshlrevB32(vB1, rdna4.SImm(16), vB1)
	a.VOrB32(vB0, rdna4.VReg(vB0), vB1)
	a.VLshlrevB32(vT0, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT0, vB0, ldsLut)
	a.Label("skip_q2lut")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Load plan entry
	a.SLshlB32(sTmp0, 3, rdna4.SImm(6))
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB64(sDAddrLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sCount, sPlanPtrLo, 0x18)
	a.SLoadB128(sHid0, sPlanPtrLo, 0x30)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vRQuad, rdna4.SImm(3), vLane)
	a.VAndB32(vLane8, rdna4.SImm(7), vLane)

	a.SLshlB32(sRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.SAddCoU32(sRowWaveBase, sRowWaveBase, sTmp0)
	a.SCmpGeU32(sRowWaveBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(6))
	a.SMulI32Lit(sRowBytes, sNb, 18)
	a.SLshlB32(sNChunks, sNb, rdna4.SImm(2))
	a.SMulI32Lit(sSubBase, sSubID, waveBytes)

	// 4 rows = 4 * rowBytes bytes = rowBytes >> 2 Vec4s!
	a.SLshrB32(sTmp0, sRowBytes, rdna4.SImm(2))
	a.SSubCoU32(sRemV4, sTmp0, rdna4.SImm(32))
	a.SCmpGeU32(sTmp0, rdna4.SImm(32))
	a.SCSelectB32(sRemV4, sRemV4, rdna4.SImm(0))

	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2))
	for k := uint32(0); k < 4; k++ {
		a.SMulI32(sTmp0, sHid0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sHid0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sHidBaseLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sHidBaseHi, sSaveExec)
	}

	a.SMulI32(sTmp0, sRowWaveBase, sRowBytes)
	a.SMulHiU32(sTmp1, sRowWaveBase, sRowBytes)
	a.SAddCoU32(sDAddrLo, sDAddrLo, sTmp0)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, sTmp1)

	a.VLshlrevB32(vLdOff0, rdna4.SImm(4), vLane)
	a.VAddNcU32Lit(vLdOff1, 512, vLdOff0)
	a.VAddNcU32(vSmWr0, sSubBase, vLdOff0)
	a.VAddNcU32(vSmWr1, sSubBase, vLdOff1)
	a.VMulLoU32(vRQuadB, rdna4.VReg(vRQuad), sRowBytes)
	a.VAddNcU32(vRQuadB, sSubBase, vRQuadB)

	// Load all 4 rows (<= 720 B) into per-wave LDS in 1..2 B128 bursts!
	a.VCmpGtU32(sRemV4, vLane)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)
	a.GlobalLoadB128Ex(vP0, vLdOff0, sDAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SAndSaveExecB32(sSaveExec, sSaveExec2)
	a.SCBranchExecZ("q2_ld_skip")
	a.GlobalLoadB128Ex(vPLast, vLdOff1, sDAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.Label("q2_ld_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	for k := uint32(0); k < 4; k++ {
		a.VMovB32(vAcc+k, rdna4.SImm(0))
	}

	a.SWaitLoadCnt(0)
	a.DSStoreB128(vSmWr0, vP0, 0)
	a.SAndSaveExecB32(sSaveExec, sSaveExec2)
	a.SCBranchExecZ("q2_st_skip")
	a.DSStoreB128(vSmWr1, vPLast, 0)
	a.Label("q2_st_skip")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SWaitDSCnt(0)

	// Chunk loop: vC = vLane8; while vC < sNChunks; vC += 8
	a.VMovB32(vC, rdna4.VReg(vLane8))
	a.Label("q2_cloop")
	a.VCmpGtU32(sNChunks, vC)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("q2_cdone")

	a.VLshrrevB32(vT0, rdna4.SImm(2), vC) // b
	a.VAndB32(vT1, rdna4.SImm(3), vC)    // q4
	a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), 18, rdna4.VReg(vRQuadB))
	a.VLshlrevB32(vT3, rdna4.SImm(2), vT1)
	a.VAddNcU32(vT3, rdna4.VReg(vT2), vT3)

	// Load d + 4 packed Q2_0 bytes via hardware DSLoadU16 + 4x DSLoadU8!
	a.SClause(4)
	a.DSLoadU16(vD, vT2, 0)
	a.DSLoadU8(vB0, vT3, 2)
	a.DSLoadU8(vB1, vT3, 3)
	a.DSLoadU8(vB2, vT3, 4)
	a.DSLoadU8(vB3, vT3, 5)

	// vXOff = ((b << 4) + (q4 << 2)) * 16 = (b << 8) + (q4 << 6)
	a.VLshlrevB32(vXOff, rdna4.SImm(8), vT0)
	a.VLshlrevB32(vT1, rdna4.SImm(6), vT1)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

	// Issue X[0] (16 floats = 4x B128) right now!
	a.SClause(3)
	a.GlobalLoadB128(vX+0, vXOff, sXTok0, 0)
	a.GlobalLoadB128(vX+4, vXOff, sXTok0, 16)
	a.GlobalLoadB128(vX+8, vXOff, sXTok0, 32)
	a.GlobalLoadB128(vX+12, vXOff, sXTok0, 48)

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)

	// 8 packed FP16x2 weight lookups from smemLut into vW[8..15], then unpack to 16 exact F32s in vW[0..15]!
	for k := uint32(0); k < 4; k++ {
		a.VAndB32(vT0, rdna4.SImm(15), vB0+k)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.VLshrrevB32(vT1, rdna4.SImm(4), vB0+k)
		a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
		a.DSLoadB32(vW+8+k*2+0, vT0, ldsLut)
		a.DSLoadB32(vW+8+k*2+1, vT1, ldsLut)
	}
	a.SWaitDSCnt(0)
	for p := uint32(0); p < 8; p++ {
		a.VMovB32(vT0, rdna4.VReg(vW+8+p))
		a.VCvtF32F16E64(vW+p*2+0, rdna4.VReg(vT0), false)
		a.VCvtF32F16E64(vW+p*2+1, rdna4.VReg(vT0), true)
	}

	emitDotQ2 := func(t uint32) {
		a.VMulF32(vT0, rdna4.VReg(vW+0), vX+0)
		a.VMulF32(vT1, rdna4.VReg(vW+1), vX+1)
		for i := uint32(2); i < 16; i += 2 {
			a.VFmacF32(vT0, rdna4.VReg(vW+i), vX+i)
			a.VFmacF32(vT1, rdna4.VReg(vW+i+1), vX+i+1)
		}
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		a.VFmacF32(vAcc+t, rdna4.VReg(vD), vT0)
	}

	a.SWaitLoadCnt(0)
	emitDotQ2(0)

	for t := uint32(1); t < 4; t++ {
		a.SCmpLeU32(sCount, rdna4.SImm(t))
		a.SCBranchSCC1("q2_tdone")
		a.SClause(3)
		a.GlobalLoadB128(vX+0, vXOff, sXTok0+t*2, 0)
		a.GlobalLoadB128(vX+4, vXOff, sXTok0+t*2, 16)
		a.GlobalLoadB128(vX+8, vXOff, sXTok0+t*2, 32)
		a.GlobalLoadB128(vX+12, vXOff, sXTok0+t*2, 48)
		a.SWaitLoadCnt(0)
		emitDotQ2(t)
	}
	a.Label("q2_tdone")

	a.VAddNcU32(vC, rdna4.SImm(8), vC)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("q2_cloop")
	a.Label("q2_cdone")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// 8-lane reduction & store for 4 rows (lanes 0, 8, 16, 24)!
	a.VAddNcU32(vB0, sRowWaveBase, vRQuad) // row per lane
	a.VCmpEqU32(rdna4.SImm(0), vLane8)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo) // bits 0, 8, 16, 24
	a.VCmpGtU32(sRows, vB0)
	a.SAndB32(sSaveExec2, sSaveExec2, rdna4.RegVccLo)

	for k := uint32(0); k < 4; k++ {
		if k > 0 {
			a.SCmpLeU32(sCount, rdna4.SImm(k))
			a.SCBranchSCC1("q2_edone")
		}
		a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
		a.VMovB32DPP(vT0, vAcc+k, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)
		a.DSSwizzleB32(vT0, vAcc+k, 0x101F) // XOR 4
		a.SWaitDSCnt(0)
		a.VAddF32(vAcc+k, rdna4.VReg(vAcc+k), vT0)

		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(fmt.Sprintf("q2_sk_%d", k))
		a.SMulI32(sTmp0, sHid0+k, sRows)
		a.VAddNcU32(vT0, sTmp0, vB0)
		a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
		a.GlobalStoreB32(vT0, vAcc+k, sOutLo, 0)
		a.Label(fmt.Sprintf("q2_sk_%d", k))
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	a.Label("q2_edone")

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEUniqDownV2Q20RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     64,
		SGPRCount:     64,
		LDSBytes:      3008,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero: true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEGateUpV2IQ2XXSRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// fused Gate + Up + SwiGLU MoE kernel for IQ2_XXS weights (both Unique and Multi modes).
// 100% compatible with BatchMultiExpertPushConst (64 B) & Grid = (ceil(Rows/4), NumUnique, 1), localX = 128.
// Uses scalar early-exit, SGPR pointers, DSStoreB128 staging, DSLoadU16/U8 metadata,
// software-pipelined LUT gather prefetch, and hoisted FP16->F32 unpack (88 VGPRs -> W/SM=16!).
func BuildMoEGateUpV2IQ2XXSRawSpec(uniqueMode bool) rdna4.KernelSpec {
	maxK := 1
	modeName := "Multi"
	if uniqueMode {
		maxK = 4
		modeName = "Uniq"
	}
	name := fmt.Sprintf("MoE_%sGateUpV2_%d", modeName, gguf.TypeIQ2_XXS)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sXLo, sXHi             = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sTotHits               = 16
		sRows                  = 17
		sCols                  = 18
		sPlanPtrLo, sPlanPtrHi = 20, 21
		sTmp0                  = 22
		sTmp1                  = 23
		sGAddrLo, sGAddrHi     = 24, 25
		sUAddrLo, sUAddrHi     = 26, 27
		sCount                 = 28
		sSubID                 = 29
		sRow                   = 30
		sNb                    = 31
		sTok0                  = 32
		sHid0                  = 36
		sXTok0                 = 40 // 40:41..46:47
		sRowBytes              = 48
		sTotalV4               = 49
		sB                     = 50
		sHasNext               = 51
		sQuarter               = 53
		sSaveExec              = 54
		sSaveExec2             = 55
	)

	// LDS map (11,424 B total -> 5 WGs/WGP = 16 waves/CU, ZERO occupancy loss!):
	//   [0 .. 2639]     : smemW Gate (4 rows x 660 B)
	//   [2640 .. 5279]  : smemW Up   (4 rows x 660 B)
	//   [5280 .. 7327]  : smemSign   (128 x Vec4U32 = 2,048 B)
	//   [7328 .. 11423] : smemGrid   (256 x Vec4U32 = 4,096 B -> replaces ALL 20 global LUT gathers!)
	const (
		ldsHalf uint16 = 2640
		ldsSign uint16 = 5280
		ldsGrid uint16 = 7328
	)

	const (
		vG         = 0
		vU         = 4
		vCurLutG   = 8
		vCurLutU   = 12
		vPrefLutG  = 16
		vPrefLutU  = 20
		vX         = 24
		vSmG       = 32
		vSmU       = 36
		vCurDbG    = 40
		vCurDbU    = 41
		vCurSgnG   = 42
		vCurSgnU   = 43
		vNxtDbG    = 44
		vNxtDbU    = 45
		vNxtSgnG   = 46
		vNxtSgnU   = 47
		vBase      = 48
		vBaseSub   = 49 // vBase + ib32*8
		vBaseSubL  = 50 // vBase + ib32*8 + l
		vL7        = 51 // l * 7
		vXOff      = 52
		vLid       = 53
		vDG        = 54
		vDU        = 55
		vGIdxG     = 56
		vGIdxU     = 57
		vAuxLoG    = 58
		vAuxHiG    = 59
		vAuxLoU    = 60
		vAuxHiU    = 61
		vT0        = 62
		vT1        = 63
		vT2        = 64
		vT3        = 65
		vT4        = 66
		vT5        = 67
		vT6        = 68
		vT7        = 69
		vWG        = 70 // 70..77
		vWU        = 78 // 78..85
	)

	a := rdna4.NewAsm()

	// 1. Fast scalar early-exit
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sXLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sTotHits, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sTotHits, rdna4.SNeg(-1))
	a.SCBranchSCC0("have_num_uniq")
	cntOff := uint32(0)
	if uniqueMode {
		cntOff = 4
	}
	a.SLoadB32(sTotHits, sRngLo, cntOff)
	a.SWaitKMCnt(0)
	a.Label("have_num_uniq")

	a.SCmpGeU32(3, sTotHits)
	a.SCBranchSCC1("early_exit")

	// 2. Load expert plan entry into SGPRs
	if uniqueMode {
		a.SLshlB32(sTmp0, 3, rdna4.SImm(6))
		a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
		a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
		a.SLoadB128(sGAddrLo, sPlanPtrLo, 0x00)
		a.SLoadB32(sCount, sPlanPtrLo, 0x18)
		a.SLoadB128(sTok0, sPlanPtrLo, 0x20)
		a.SLoadB128(sHid0, sPlanPtrLo, 0x30)
		a.SWaitKMCnt(0)
	} else {
		a.SLshlB32(sTmp0, 3, rdna4.SImm(5))
		a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
		a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
		a.SLoadB128(sGAddrLo, sPlanPtrLo, 0x00)
		a.SLoadB32(sTok0, sPlanPtrLo, 0x1C)
		a.SMovB32(sCount, rdna4.SImm(1))
		a.SMovB32(sHid0, 3)
		a.SWaitKMCnt(0)
	}

	a.SLshrB32(sNb, sCols, rdna4.SImm(8))
	a.SCmpEqU32(sNb, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")
	a.SMulI32Lit(sRowBytes, sNb, 66)
	a.SMovB32Lit(sQuarter, 0x3E800000) // 0.25f

	a.SLshlB32(sTmp1, sCols, rdna4.SImm(2))
	for k := uint32(0); k < uint32(maxK); k++ {
		a.SMulI32(sTmp0, sTok0+k, sTmp1)
		a.SMulHiU32(sSaveExec, sTok0+k, sTmp1)
		a.SAddCoU32(sXTok0+k*2, sXLo, sTmp0)
		a.SAddCoCiU32(sXTok0+k*2+1, sXHi, sSaveExec)
	}

	// 3. Cooperative 128-bit weight load + smemSign[128] load
	a.SLshlB32(sTmp0, 2, rdna4.SImm(2)) // wgRow0
	a.SSubCoU32(sTmp1, sRows, sTmp0)
	a.SMinU32(sTmp1, sTmp1, rdna4.SImm(4))
	a.SMulI32(sTotalV4, sTmp1, sRowBytes)
	a.SLshrB32(sTotalV4, sTotalV4, rdna4.SImm(4))

	a.SMulI32(sTmp1, sTmp0, sRowBytes)
	a.SMulHiU32(sSaveExec, sTmp0, sRowBytes)
	a.SAddCoU32(sGAddrLo, sGAddrLo, sTmp1)
	a.SAddCoCiU32(sGAddrHi, sGAddrHi, sSaveExec)
	a.SAddCoU32(sUAddrLo, sUAddrLo, sTmp1)
	a.SAddCoCiU32(sUAddrHi, sUAddrHi, sSaveExec)

	a.VCmpGtU32(sTotalV4, vLid)
	a.SMovB32(sSaveExec, rdna4.RegVccLo)
	a.VCndMaskB32E64(vT0, rdna4.SImm(0), rdna4.VReg(vLid), sSaveExec)
	a.VLshlrevB32(vT0, rdna4.SImm(4), vT0)

	a.VAddNcU32Lit(vT1, 128, vLid)
	a.VCmpGtU32(sTotalV4, vT1)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)
	a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT1), sSaveExec2)
	a.VLshlrevB32(vT2, rdna4.SImm(4), vT2)

	a.VLshlrevB32(vT7, rdna4.SImm(4), vLid) // lid * 16 for smemSign

	a.SClause(4)
	a.GlobalLoadB128Ex(vCurLutG, vT0, sGAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vCurLutU, vT0, sUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128(vSmG, vT7, sLut2Lo, 0)    // 128 threads load 2,048 B smemSign!
	a.GlobalLoadB128(vX+0, vT7, sLutLo, 0)    // 128 threads load 2,048 B smemGrid lo!
	a.GlobalLoadB128(vX+4, vT7, sLutLo, 2048) // 128 threads load 2,048 B smemGrid hi!
	a.SAndSaveExecB32(sTmp1, sSaveExec2)
	a.SCBranchExecZ("xxs_skip_ld1")
	a.SClause(1)
	a.GlobalLoadB128Ex(vPrefLutG, vT2, sGAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefLutU, vT2, sUAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.Label("xxs_skip_ld1")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	// Precompute wave & lane invariants while loads are in flight
	a.VLshrrevB32(vT3, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT3, rdna4.SImm(0))
	a.SAddCoU32(sRow, sTmp0, sSubID)

	a.VAndB32(vT3, rdna4.SImm(31), vLid)    // lane
	a.VLshrrevB32(vT4, rdna4.SImm(2), vT3)  // ib32 (0..7)
	a.VAndB32(vT5, rdna4.SImm(3), vT3)      // l (0..3)
	a.VMulLoU32(vL7, rdna4.SImm(7), rdna4.VReg(vT5)) // l * 7
	a.VLshlrevB32(vXOff, rdna4.SImm(5), vT3)

	a.SMulI32(sTmp1, sSubID, sRowBytes)
	a.VMovB32(vBase, sTmp1)
	a.VLshlrevB32(vT6, rdna4.SImm(3), vT4) // ib32 * 8
	a.VAddNcU32(vBaseSub, rdna4.VReg(vBase), vT6)
	a.VAddNcU32(vBaseSubL, rdna4.VReg(vBaseSub), vT5)

	for k := uint32(0); k < uint32(maxK); k++ {
		a.VMovB32(vG+k, rdna4.SImm(0))
		a.VMovB32(vU+k, rdna4.SImm(0))
	}

	a.SWaitLoadCnt(0)
	a.SClause(2)
	a.DSStoreB128(vT7, vSmG, ldsSign)
	a.DSStoreB128(vT7, vX+0, ldsGrid)
	a.DSStoreB128(vT7, vX+4, ldsGrid+2048)

	a.SAndSaveExecB32(sTmp1, sSaveExec)
	a.SCBranchExecZ("xxs_st0")
	a.SClause(1)
	a.DSStoreB128(vT0, vCurLutG, 0)
	a.DSStoreB128(vT0, vCurLutU, ldsHalf)
	a.Label("xxs_st0")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	a.SAndSaveExecB32(sTmp1, sSaveExec2)
	a.SCBranchExecZ("xxs_st1")
	a.SClause(1)
	a.DSStoreB128(vT2, vPrefLutG, 0)
	a.DSStoreB128(vT2, vPrefLutU, ldsHalf)
	a.Label("xxs_st1")
	a.SMovB32(rdna4.RegExecLo, sTmp1)

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpGeU32(sRow, sRows)
	a.SCBranchSCC1("early_exit")

	emitDecodeMetaXXS := func(dstDbG, dstDbU, dstSgnG, dstSgnU uint32) {
		a.SClause(7)
		a.DSLoadU16(vDG, vBase, 0)
		a.DSLoadU8(vGIdxG, vBaseSubL, 2)
		a.DSLoadU16(vAuxLoG, vBaseSub, 6)
		a.DSLoadU16(vAuxHiG, vBaseSub, 8)
		a.DSLoadU16(vDU, vBase, ldsHalf)
		a.DSLoadU8(vGIdxU, vBaseSubL, ldsHalf+2)
		a.DSLoadU16(vAuxLoU, vBaseSub, ldsHalf+6)
		a.DSLoadU16(vAuxHiU, vBaseSub, ldsHalf+8)

		a.VAddNcU32Lit(vBase, 66, vBase)
		a.VAddNcU32Lit(vBaseSub, 66, vBaseSub)
		a.VAddNcU32Lit(vBaseSubL, 66, vBaseSubL)
		a.SWaitDSCnt(0)

		a.VCvtF32F16E64(vDG, rdna4.VReg(vDG), false)
		a.VCvtF32F16E64(vDU, rdna4.VReg(vDU), false)

		// aux1G = auxLoG | (auxHiG << 16); scale = aux1G >> 28 (= auxHiG >> 12!)
		a.VLshlrevB32(vT2, rdna4.SImm(16), vAuxHiG)
		a.VOrB32(vT2, rdna4.VReg(vT2), vAuxLoG)
		a.VLshrrevB32(vT3, rdna4.SImm(12), vAuxHiG)
		a.VCvtF32U32(vT3, rdna4.VReg(vT3))
		a.VAddF32(vT3, rdna4.SFltPos05, vT3)
		a.VMulF32(vT3, sQuarter, vT3)
		a.VMulF32(dstDbG, rdna4.VReg(vDG), vT3)
		a.VLshrrevB32(dstSgnG, rdna4.VReg(vL7), vT2)
		a.VAndB32Lit(dstSgnG, 127, dstSgnG)
		a.VLshlrevB32(dstSgnG, rdna4.SImm(4), dstSgnG) // byte offset into ldsSign!

		a.VLshlrevB32(vT2, rdna4.SImm(16), vAuxHiU)
		a.VOrB32(vT2, rdna4.VReg(vT2), vAuxLoU)
		a.VLshrrevB32(vT3, rdna4.SImm(12), vAuxHiU)
		a.VCvtF32U32(vT3, rdna4.VReg(vT3))
		a.VAddF32(vT3, rdna4.SFltPos05, vT3)
		a.VMulF32(vT3, sQuarter, vT3)
		a.VMulF32(dstDbU, rdna4.VReg(vDU), vT3)
		a.VLshrrevB32(dstSgnU, rdna4.VReg(vL7), vT2)
		a.VAndB32Lit(dstSgnU, 127, dstSgnU)
		a.VLshlrevB32(dstSgnU, rdna4.SImm(4), dstSgnU)

		a.VLshlrevB32(vT0, rdna4.SImm(4), vGIdxG)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vGIdxU)
	}

	// ZERO global LUT gathers: both smemGrid (4 KB) & smemSign (2 KB) live in LDS!
	// Exact FP32 FMA (matches T=1 bit-for-bit for Gate A) + ping-pong X[0..3] prefetching (uses vPrefLutG/U = 16..23 as vX1!).
	const vX1XXS = vPrefLutG // 16..23 (free since grid is in LDS!)
	emitDotTokXXS := func(t uint32, vXSrc uint32) {
		if uniqueMode {
			a.VMulF32(vT4, rdna4.VReg(vWG+0), vXSrc+0)
			a.VMulF32(vT5, rdna4.VReg(vWU+0), vXSrc+0)
			for i := uint32(1); i < 8; i++ {
				a.VFmacF32(vT4, rdna4.VReg(vWG+i), vXSrc+i)
				a.VFmacF32(vT5, rdna4.VReg(vWU+i), vXSrc+i)
			}
			a.VFmacF32(vG+t, rdna4.VReg(vCurDbG), vT4)
			a.VFmacF32(vU+t, rdna4.VReg(vCurDbU), vT5)
		} else {
			a.VMovB32(vT4, rdna4.SImm(0))
			a.VMovB32(vT5, rdna4.SImm(0))
			for wi := uint32(0); wi < 4; wi++ {
				a.VCvtF32F16E64(vT0, rdna4.VReg(vCurLutG+wi), false)
				a.VCvtF32F16E64(vT1, rdna4.VReg(vCurLutU+wi), false)
				a.VFmacF32(vT4, rdna4.VReg(vT0), vXSrc+wi*2+0)
				a.VFmacF32(vT5, rdna4.VReg(vT1), vXSrc+wi*2+0)
				a.VCvtF32F16E64(vT0, rdna4.VReg(vCurLutG+wi), true)
				a.VCvtF32F16E64(vT1, rdna4.VReg(vCurLutU+wi), true)
				a.VFmacF32(vT4, rdna4.VReg(vT0), vXSrc+wi*2+1)
				a.VFmacF32(vT5, rdna4.VReg(vT1), vXSrc+wi*2+1)
			}
			a.VFmacF32(vG+t, rdna4.VReg(vCurDbG), vT4)
			a.VFmacF32(vU+t, rdna4.VReg(vCurDbU), vT5)
		}
	}

	a.SMovB32(sB, rdna4.SImm(0))

	a.Label("blk_loop")
	// Overlap X[0] (& X[1] if sCount >= 2) load with LDS metadata + LDS grid/sign fetches!
	a.SClause(1)
	a.GlobalLoadB128(vX+0, vXOff, sXTok0, 0)
	a.GlobalLoadB128(vX+4, vXOff, sXTok0, 16)
	if uniqueMode {
		a.SCmpLtU32(sCount, rdna4.SImm(2))
		a.SCBranchSCC1("xxs_skip_x1_pre")
		a.SClause(1)
		a.GlobalLoadB128(vX1XXS+0, vXOff, sXTok0+2, 0)
		a.GlobalLoadB128(vX1XXS+4, vXOff, sXTok0+2, 16)
		a.Label("xxs_skip_x1_pre")
	}

	emitDecodeMetaXXS(vCurDbG, vCurDbU, vCurSgnG, vCurSgnU)
	a.SClause(3)
	a.DSLoadB128(vCurLutG, vT0, ldsGrid)
	a.DSLoadB128(vCurLutU, vT1, ldsGrid)
	a.DSLoadB128(vSmG, vCurSgnG, ldsSign)
	a.DSLoadB128(vSmU, vCurSgnU, ldsSign)
	a.SWaitDSCnt(0)

	for wi := uint32(0); wi < 4; wi++ {
		a.VXorB32(vCurLutG+wi, rdna4.VReg(vCurLutG+wi), vSmG+wi)
		a.VXorB32(vCurLutU+wi, rdna4.VReg(vCurLutU+wi), vSmU+wi)
	}
	if uniqueMode {
		for wi := uint32(0); wi < 4; wi++ {
			a.VCvtF32F16E64(vWG+wi*2+0, rdna4.VReg(vCurLutG+wi), false)
			a.VCvtF32F16E64(vWG+wi*2+1, rdna4.VReg(vCurLutG+wi), true)
			a.VCvtF32F16E64(vWU+wi*2+0, rdna4.VReg(vCurLutU+wi), false)
			a.VCvtF32F16E64(vWU+wi*2+1, rdna4.VReg(vCurLutU+wi), true)
		}
	}
	a.SWaitLoadCnt(0)
	emitDotTokXXS(0, vX)
	if uniqueMode {
		a.SCmpLtU32(sCount, rdna4.SImm(2))
		a.SCBranchSCC1("toks_done")
		a.SCmpLtU32(sCount, rdna4.SImm(3))
		a.SCBranchSCC1("xxs_tok1_only")
		a.SClause(1)
		a.GlobalLoadB128(vX+0, vXOff, sXTok0+4, 0)
		a.GlobalLoadB128(vX+4, vXOff, sXTok0+4, 16)
		emitDotTokXXS(1, vX1XXS)
		a.SWaitLoadCnt(0)
		a.SCmpLtU32(sCount, rdna4.SImm(4))
		a.SCBranchSCC1("xxs_tok2_only")
		a.SClause(1)
		a.GlobalLoadB128(vX1XXS+0, vXOff, sXTok0+6, 0)
		a.GlobalLoadB128(vX1XXS+4, vXOff, sXTok0+6, 16)
		emitDotTokXXS(2, vX)
		a.SWaitLoadCnt(0)
		emitDotTokXXS(3, vX1XXS)
		a.SBranch("toks_done")

		a.Label("xxs_tok1_only")
		emitDotTokXXS(1, vX1XXS)
		a.SBranch("toks_done")

		a.Label("xxs_tok2_only")
		emitDotTokXXS(2, vX)
		a.Label("toks_done")
	}

	a.SAddCoU32(sB, sB, rdna4.SImm(1))
	a.SCmpLtU32(sB, sNb)
	a.SCBranchSCC0("blk_done")
	a.VAddNcU32Lit(vXOff, 1024, vXOff)
	a.SBranch("blk_loop")

	a.Label("blk_done")
	const bitsNegLog2E uint32 = 0xBFB8AA3B
	for t := uint32(0); t < uint32(maxK); t++ {
		if uniqueMode && t > 0 {
			a.SCmpLeU32(sCount, rdna4.SImm(t))
			a.SCBranchSCC1("epilog_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vG+t, vT0)
		rdna4.EmitWave32ReduceSumF32(a, vU+t, vT0)

		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMulF32Lit(vT0, bitsNegLog2E, vG+t)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0)
		a.VRcpF32(vT1, rdna4.VReg(vT0))
		a.VFmaF32Mod(vT2, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT1, rdna4.VReg(vT2), rdna4.VReg(vT1), rdna4.VReg(vT1))
		a.VMulF32(vT1, rdna4.VReg(vG+t), vT1)
		a.VMulF32(vT1, rdna4.VReg(vT1), vU+t)

		a.SMulI32(sTmp0, sHid0+t, sRows)
		a.SAddCoU32(sTmp0, sTmp0, sRow)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(2))
		a.VMovB32(vT0, sTmp0)
		a.GlobalStoreB32(vT0, vT1, sOutLo, 0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}
	if uniqueMode {
		a.Label("epilog_done")
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEGateUpV2IQ2XXSRawSpec(%s): %v", name, err))
	}
	vgprCnt := uint32(72)
	if uniqueMode {
		vgprCnt = 88
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     vgprCnt,
		SGPRCount:     64,
		LDSBytes:      11424,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero:   true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEMultiDownV2Q20RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Multi-Expert Down+Accum kernel for Q2_0 weights (T=1 & MTP decode).
// Grid = (ceil(Rows/16), T, 1), localX = 128 (4 waves x 4 rows/wave, 8 lanes/row).
// Software-pipelines expert h+1's 128-bit weight quad load behind expert h's compute!
func BuildMoEMultiDownV2Q20RawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_MultiDownAccumV2_%d", gguf.TypeQ2_0)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sHidBaseLo, sHidBaseHi = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sBatchT                = 16
		sRows                  = 17
		sCols                  = 18
		sStartHit              = 20 // 4-SGPR aligned for SLoadB128!
		sEndHit                = 21
		sShScale               = 22
		sRngPad                = 23
		sPlanPtrLo, sPlanPtrHi = 24, 25
		sDAddrLo, sDAddrHi     = 26, 27
		sNxtDLo, sNxtDHi       = 28, 29
		sXAddrLo, sXAddrHi     = 30, 31
		sWF32                  = 32
		sNxtWF32               = 33
		sH                     = 34
		sSubID                 = 35
		sRowWaveBase           = 36
		sNb                    = 37
		sRowBytes              = 38
		sNChunks               = 39
		sRemV4                 = 40
		sSubBase               = 41
		sRowOffLo, sRowOffHi   = 42, 43
		sColsBytes             = 44
		sHasNext               = 45
		sTmp0                  = 46
		sTmp1                  = 47
		sSaveExec              = 48
		sSaveExec2             = 49
		sNeg1                  = 50
		sFirstChunk            = 51
	)

	const waveBytes uint32 = 736

	const (
		vTot     = 0
		vDot     = 1
		vP0      = 4  // 4..7
		vPLast   = 8  // 8..11
		vX       = 12 // 12..27 (4x Vec4F32)
		vLid     = 28
		vLane    = 29
		vRQuad   = 30
		vLane8   = 31
		vRQuadB  = 32
		vC       = 33
		vD       = 34
		vB0      = 35
		vB1      = 36
		vB2      = 37
		vB3      = 38
		vT0      = 39
		vT1      = 40
		vT2      = 41
		vT3      = 42
		vXOff    = 43
		vLdOff0  = 44
		vLdOff1  = 45
		vSmWr0   = 46
		vSmWr1   = 47
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgX
	a.SMovB32(3, rdna4.RegTTmp7) // tokIdx
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sHidBaseLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sBatchT, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(3, sBatchT)
	a.SCBranchSCC1("early_exit")

	// Wave coordinates
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vRQuad, rdna4.SImm(3), vLane)
	a.VAndB32(vLane8, rdna4.SImm(7), vLane)

	a.SLshlB32(sRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.SAddCoU32(sRowWaveBase, sRowWaveBase, sTmp0)
	a.SCmpGeU32(sRowWaveBase, sRows)
	a.SCBranchSCC1("early_exit")

	// Load ranges[tokIdx]: {startHit, endHit, shScale, pad}
	a.SLshlB32(sTmp0, 3, rdna4.SImm(4))
	a.SAddCoU32(sPlanPtrLo, sRngLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sRngHi, rdna4.SImm(0))
	a.SLoadB128(sStartHit, sPlanPtrLo, 0)
	a.SWaitKMCnt(0)

	a.SLshrB32(sNb, sCols, rdna4.SImm(6))
	a.SMulI32Lit(sRowBytes, sNb, 18)
	a.SLshlB32(sNChunks, sNb, rdna4.SImm(2))
	a.SMulI32Lit(sSubBase, sSubID, waveBytes)
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))
	a.SMovB32Lit(sNeg1, 0xBF800000) // -1.0f

	// quadV4 = (rowBytes * 4) >> 4 = rowBytes >> 2; remV4 = max(0, quadV4 - 32)
	a.SLshrB32(sTmp0, sRowBytes, rdna4.SImm(2))
	a.SSubCoU32(sRemV4, sTmp0, rdna4.SImm(32))
	a.SCmpGeU32(sTmp0, rdna4.SImm(32))
	a.SCSelectB32(sRemV4, sRemV4, rdna4.SImm(0))

	// sRowOff64 = sRowWaveBase * sRowBytes
	a.SMulI32(sRowOffLo, sRowWaveBase, sRowBytes)
	a.SMulHiU32(sRowOffHi, sRowWaveBase, sRowBytes)

	// Offsets for 128-bit load & LDS store
	a.VLshlrevB32(vLdOff0, rdna4.SImm(4), vLane)
	a.VAddNcU32Lit(vLdOff1, 512, vLdOff0)
	a.VAddNcU32(vSmWr0, sSubBase, vLdOff0)
	a.VAddNcU32(vSmWr1, sSubBase, vLdOff1)
	a.VMulLoU32(vRQuadB, rdna4.VReg(vRQuad), sRowBytes)
	a.VAddNcU32(vRQuadB, sSubBase, vRQuadB)

	a.VCmpGtU32(sRemV4, vLane)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)

	a.VMovB32(vTot, rdna4.SImm(0))

	emitLoadQuad := func(sAddrLo uint32, tag string) {
		a.GlobalLoadB128Ex(vP0, vLdOff0, sAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.GlobalLoadB128Ex(vPLast, vLdOff1, sAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitCommitQuad := func(tag string) {
		a.DSStoreB128(vSmWr0, vP0, 0)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.DSStoreB128(vSmWr1, vPLast, 0)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
	}

	// Check if startHit >= endHit
	a.SMovB32(sH, sStartHit)
	a.SCmpLtU32(sH, sEndHit)
	a.SCBranchSCC0("epilogue")

	// Prologue: load first hit's plan (dAddr at +16, wF32 at +24) and prefetch its 4 rows
	a.SLshlB32(sTmp0, sH, rdna4.SImm(5)) // h * 32
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB64(sDAddrLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sWF32, sPlanPtrLo, 0x18)
	a.SWaitKMCnt(0)
	a.SAddCoU32(sDAddrLo, sDAddrLo, sRowOffLo)
	a.SAddCoCiU32(sDAddrHi, sDAddrHi, sRowOffHi)
	emitLoadQuad(sDAddrLo, "prol_ld_skip")

	// Main hit loop
	a.Label("h_loop")
	// Compute xAddr = hidBase + h * colsBytes
	a.SMulI32(sTmp0, sH, sColsBytes)
	a.SMulHiU32(sTmp1, sH, sColsBytes)
	a.SAddCoU32(sXAddrLo, sHidBaseLo, sTmp0)
	a.SAddCoCiU32(sXAddrHi, sHidBaseHi, sTmp1)

	// Prepare next hit plan (scalar loads overlap with waiting for current weight quad!)
	a.SAddCoU32(sH, sH, rdna4.SImm(1))
	a.SCmpLtU32(sH, sEndHit)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("no_nxt_plan")
	a.SAddCoU32(sPlanPtrLo, sPlanPtrLo, rdna4.SImm(32))
	a.SAddCoCiU32(sPlanPtrHi, sPlanPtrHi, rdna4.SImm(0))
	a.SLoadB64(sNxtDLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sNxtWF32, sPlanPtrLo, 0x18)
	a.Label("no_nxt_plan")

	// Wait for current hit's weight quad & commit to LDS
	a.SWaitLoadCnt(0)
	emitCommitQuad("cur_st_skip")
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("nxt_plan_ready")
	a.SWaitKMCnt(0)
	a.SAddCoU32(sNxtDLo, sNxtDLo, sRowOffLo)
	a.SAddCoCiU32(sNxtDHi, sNxtDHi, sRowOffHi)
	a.Label("nxt_plan_ready")

	// Chunk loop over Q2_0 blocks (c = lane8; c < nChunks; c += 8)
	a.VMovB32(vDot, rdna4.SImm(0))
	a.VMovB32(vC, rdna4.VReg(vLane8))
	a.SMovB32(sFirstChunk, rdna4.SImm(1))

	a.Label("cloop")
	a.VCmpGtU32(sNChunks, vC)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("cdone")

	a.VLshrrevB32(vT0, rdna4.SImm(2), vC) // b
	a.VAndB32(vT1, rdna4.SImm(3), vC)    // q4
	a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), 18, rdna4.VReg(vRQuadB))
	a.VLshlrevB32(vT3, rdna4.SImm(2), vT1)
	a.VAddNcU32(vT3, rdna4.VReg(vT2), vT3)

	a.SClause(4)
	a.DSLoadU16(vD, vT2, 0)
	a.DSLoadU8(vB0, vT3, 2)
	a.DSLoadU8(vB1, vT3, 3)
	a.DSLoadU8(vB2, vT3, 4)
	a.DSLoadU8(vB3, vT3, 5)

	// vXOff = ((b << 4) + (q4 << 2)) * 16 = (b << 8) + (q4 << 6)
	a.VLshlrevB32(vXOff, rdna4.SImm(8), vT0)
	a.VLshlrevB32(vT1, rdna4.SImm(6), vT1)
	a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

	a.SClause(3)
	a.GlobalLoadB128(vX+0, vXOff, sXAddrLo, 0)
	a.GlobalLoadB128(vX+4, vXOff, sXAddrLo, 16)
	a.GlobalLoadB128(vX+8, vXOff, sXAddrLo, 32)
	a.GlobalLoadB128(vX+12, vXOff, sXAddrLo, 48)

	// On chunk 0, issue NEXT expert's weight prefetch RIGHT AFTER X[0] so SWaitLoadCnt keeps it in flight!
	a.SCmpEqU32(sFirstChunk, rdna4.SImm(0))
	a.SCBranchSCC1("skip_nxt_pref")
	a.SMovB32(sFirstChunk, rdna4.SImm(0))
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_nxt_pref")
	// Note: temporarily restore full exec mask for prefetch of next expert's 4 rows!
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	emitLoadQuad(sNxtDLo, "nxt_ld_skip")
	// Re-apply chunk active mask
	a.VCmpGtU32(sNChunks, vC)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.Label("skip_nxt_pref")

	a.SWaitDSCnt(0)
	a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
	a.SWaitLoadCnt(0)

	a.VMovB32(vT0, rdna4.SImm(0))
	for k := uint32(0); k < 4; k++ {
		vb := vB0 + k
		a.VAndB32(vT1, rdna4.SImm(3), vb)
		a.VBfeU32(vT2, rdna4.VReg(vb), rdna4.SImm(2), rdna4.SImm(2))
		a.VBfeU32(vT3, rdna4.VReg(vb), rdna4.SImm(4), rdna4.SImm(2))
		a.VLshrrevB32(vb, rdna4.SImm(6), vb)
		a.VCvtF32U32(vT1, rdna4.VReg(vT1))
		a.VCvtF32U32(vT2, rdna4.VReg(vT2))
		a.VCvtF32U32(vT3, rdna4.VReg(vT3))
		a.VCvtF32U32(vb, rdna4.VReg(vb))
		a.VAddF32(vT1, sNeg1, vT1)
		a.VAddF32(vT2, sNeg1, vT2)
		a.VAddF32(vT3, sNeg1, vT3)
		a.VAddF32(vb, sNeg1, vb)
		a.VFmacF32(vT0, rdna4.VReg(vT1), vX+k*4+0)
		a.VFmacF32(vT0, rdna4.VReg(vT2), vX+k*4+1)
		a.VFmacF32(vT0, rdna4.VReg(vT3), vX+k*4+2)
		a.VFmacF32(vT0, rdna4.VReg(vb), vX+k*4+3)
	}
	a.VFmacF32(vDot, rdna4.VReg(vD), vT0)

	a.VAddNcU32(vC, rdna4.SImm(8), vC)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)
	a.SBranch("cloop")
	a.Label("cdone")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Accumulate weighted dot: vTot += sWF32 * vDot
	a.VFmacF32(vTot, sWF32, vDot)

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(sWF32, sNxtWF32)
	a.SBranch("h_loop")

	// Epilogue: 8-lane butterfly reduction & FMA with shScale * prev
	a.Label("epilogue")
	a.VMovB32DPP(vT0, vTot, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32(vTot, rdna4.VReg(vTot), vT0)
	a.VMovB32DPP(vT0, vTot, rdna4.DPPQuadPerm(2, 3, 0, 1))
	a.VAddF32(vTot, rdna4.VReg(vTot), vT0)
	a.DSSwizzleB32(vT0, vTot, 0x101F) // XOR 4
	a.SWaitDSCnt(0)
	a.VAddF32(vTot, rdna4.VReg(vTot), vT0)

	// Lanes 0, 8, 16, 24 write out[tokIdx*Rows + row] = shScale * prev + vTot
	a.SMovB32Lit(rdna4.RegExecLo, 0x01010101)
	a.VAddNcU32(vT1, sRowWaveBase, vRQuad) // row
	a.VCmpGtU32(sRows, vT1)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_store")
	a.SMulI32(sTmp0, 3, sRows)
	a.VAddNcU32(vT2, sTmp0, vT1)
	a.VLshlrevB32(vT2, rdna4.SImm(2), vT2) // byte offset
	a.GlobalLoadB32(vT3, vT2, sOutLo, 0)
	a.SWaitLoadCnt(0)
	a.VFmacF32(vTot, sShScale, vT3)
	a.GlobalStoreB32(vT2, vTot, sOutLo, 0)
	a.Label("skip_store")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEMultiDownV2Q20RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     48,
		SGPRCount:     64,
		LDSBytes:      2944,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero: true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildMoEMultiDownV2IQ4NLRawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// Multi-Expert Down+Accum kernel for IQ4_NL weights (T=1 & MTP decode).
// Grid = (ceil(Rows/16), T, 1), localX = 128 (4 waves x 4 rows/wave = 2 pairs x 2 rows, 16 lanes/row).
// Continuously overlaps pair 1 behind pair 0 AND expert h+1 pair 0 behind expert h pair 1!
func BuildMoEMultiDownV2IQ4NLRawSpec() rdna4.KernelSpec {
	name := fmt.Sprintf("MoE_MultiDownAccumV2_%d", gguf.TypeIQ4_NL)

	const (
		sPlanLo, sPlanHi       = 4, 5
		sRngLo, sRngHi         = 6, 7
		sHidBaseLo, sHidBaseHi = 8, 9
		sOutLo, sOutHi         = 10, 11
		sLutLo, sLutHi         = 12, 13
		sLut2Lo, sLut2Hi       = 14, 15
		sBatchT                = 16
		sRows                  = 17
		sCols                  = 18
		sStartHit              = 20 // 4-SGPR aligned for SLoadB128!
		sEndHit                = 21
		sShScale               = 22
		sRngPad                = 23
		sPlanPtrLo, sPlanPtrHi = 24, 25
		sP0AddrLo, sP0AddrHi   = 26, 27
		sP1AddrLo, sP1AddrHi   = 28, 29
		sNxtP0Lo, sNxtP0Hi     = 30, 31
		sXAddrLo, sXAddrHi     = 32, 33
		sWF32                  = 34
		sNxtWF32               = 35
		sH                     = 36
		sSubID                 = 37
		sRowWaveBase           = 38
		sNb                    = 39
		sRowBytes              = 40
		sNChunks               = 41
		sRemV4                 = 42
		sSubBase               = 43
		sRowOffLo, sRowOffHi   = 44, 45
		sPair2Bytes            = 46
		sColsBytes             = 47
		sHasNext               = 48
		sTmp0                  = 49
		sTmp1                  = 50
		sSaveExec              = 51
		sSaveExec2             = 52
		sFirstChunk            = 53
	)

	const (
		waveBytes uint32 = 736
		ldsLut    uint16 = 2944 // 16 x f32 = 64 B -> 3008 B total
	)

	const (
		vTot0   = 0
		vTot1   = 1
		vDot    = 2
		vP0     = 4  // 4..7
		vPLast  = 8  // 8..11
		vXLo    = 12 // 12..15
		vXHi    = 16 // 16..19
		vLo     = 20 // 20..23
		vHi     = 24 // 24..27
		vLid    = 28
		vLane   = 29
		vRHalf  = 30
		vLane16 = 31
		vRHalfB = 32
		vC      = 33
		vD      = 34
		vB0     = 35
		vB1     = 36
		vB2     = 37
		vB3     = 38
		vT0     = 39
		vT1     = 40
		vT2     = 41
		vT3     = 42
		vXOff   = 43
		vLdOff0 = 44
		vLdOff1 = 45
		vSmWr0  = 46
		vSmWr1  = 47
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9)
	a.SMovB32(3, rdna4.RegTTmp7)
	a.SLoadB128(sPlanLo, 0, 0x00)
	a.SLoadB128(sHidBaseLo, 0, 0x10)
	a.SLoadB128(sLutLo, 0, 0x20)
	a.SLoadB128(sBatchT, 0, 0x30)
	a.SWaitKMCnt(0)

	a.SCmpGeU32(3, sBatchT)
	a.SCBranchSCC1("early_exit")

	// Load 16-entry IQ4_NL LUT into LDS[2944..3007]
	a.VCmpGtU32(rdna4.SImm(16), vLid)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("skip_lut")
	a.GlobalLoadI8(vT0, vLid, sLutLo, 0)
	a.SWaitLoadCnt(0)
	a.VCvtF32I32(vT0, rdna4.VReg(vT0))
	a.VLshlrevB32(vT1, rdna4.SImm(2), vLid)
	a.DSStoreB32(vT1, vT0, ldsLut)
	a.Label("skip_lut")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Load ranges[tokIdx]
	a.SLshlB32(sTmp0, 3, rdna4.SImm(4))
	a.SAddCoU32(sPlanPtrLo, sRngLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sRngHi, rdna4.SImm(0))
	a.SLoadB128(sStartHit, sPlanPtrLo, 0)
	a.SWaitKMCnt(0)
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Wave coordinates
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadLaneB32(sSubID, vT0, rdna4.SImm(0))
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.VLshrrevB32(vRHalf, rdna4.SImm(4), vLane)
	a.VAndB32(vLane16, rdna4.SImm(15), vLane)

	a.SLshlB32(sRowWaveBase, 2, rdna4.SImm(4))
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
	a.SAddCoU32(sRowWaveBase, sRowWaveBase, sTmp0)
	a.SCmpGeU32(sRowWaveBase, sRows)
	a.SCBranchSCC1("early_exit")

	a.SLshrB32(sNb, sCols, rdna4.SImm(5))
	a.SMulI32Lit(sRowBytes, sNb, 18)
	a.SLshlB32(sNChunks, sNb, rdna4.SImm(2))
	a.SMulI32Lit(sSubBase, sSubID, waveBytes)
	a.SLshlB32(sPair2Bytes, sRowBytes, rdna4.SImm(1))
	a.SLshlB32(sColsBytes, sCols, rdna4.SImm(2))

	// pairV4 = (rowBytes * 2) >> 4 = rowBytes >> 3; remV4 = max(0, pairV4 - 32)
	a.SLshrB32(sTmp0, sRowBytes, rdna4.SImm(3))
	a.SSubCoU32(sRemV4, sTmp0, rdna4.SImm(32))
	a.SCmpGeU32(sTmp0, rdna4.SImm(32))
	a.SCSelectB32(sRemV4, sRemV4, rdna4.SImm(0))

	a.SMulI32(sRowOffLo, sRowWaveBase, sRowBytes)
	a.SMulHiU32(sRowOffHi, sRowWaveBase, sRowBytes)

	a.VLshlrevB32(vLdOff0, rdna4.SImm(4), vLane)
	a.VAddNcU32Lit(vLdOff1, 512, vLdOff0)
	a.VAddNcU32(vSmWr0, sSubBase, vLdOff0)
	a.VAddNcU32(vSmWr1, sSubBase, vLdOff1)
	a.VMulLoU32(vRHalfB, rdna4.VReg(vRHalf), sRowBytes)
	a.VAddNcU32(vRHalfB, sSubBase, vRHalfB)

	a.VCmpGtU32(sRemV4, vLane)
	a.SMovB32(sSaveExec2, rdna4.RegVccLo)

	a.VMovB32(vTot0, rdna4.SImm(0))
	a.VMovB32(vTot1, rdna4.SImm(0))

	emitLoadPair := func(sAddrLo uint32, tag string) {
		a.GlobalLoadB128Ex(vP0, vLdOff0, sAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.GlobalLoadB128Ex(vPLast, vLdOff1, sAddrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
	}
	emitCommitPair := func(tag string) {
		a.DSStoreB128(vSmWr0, vP0, 0)
		a.SAndSaveExecB32(sSaveExec, sSaveExec2)
		a.SCBranchExecZ(tag)
		a.DSStoreB128(vSmWr1, vPLast, 0)
		a.Label(tag)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SWaitDSCnt(0)
	}

	a.SMovB32(sH, sStartHit)
	a.SCmpLtU32(sH, sEndHit)
	a.SCBranchSCC0("epilogue")

	// Prologue: load hit 0 plan & prefetch pair 0
	a.SLshlB32(sTmp0, sH, rdna4.SImm(5))
	a.SAddCoU32(sPlanPtrLo, sPlanLo, sTmp0)
	a.SAddCoCiU32(sPlanPtrHi, sPlanHi, rdna4.SImm(0))
	a.SLoadB64(sP0AddrLo, sPlanPtrLo, 0x10)
	a.SLoadB32(sWF32, sPlanPtrLo, 0x18)
	a.SWaitKMCnt(0)
	a.SAddCoU32(sP0AddrLo, sP0AddrLo, sRowOffLo)
	a.SAddCoCiU32(sP0AddrHi, sP0AddrHi, sRowOffHi)
	emitLoadPair(sP0AddrLo, "prol_ld_skip")

	emitEvalHalf := func(tag string, vTotDst uint32, prefPair1 bool) {
		a.VMovB32(vDot, rdna4.SImm(0))
		a.VMovB32(vC, rdna4.VReg(vLane16))
		a.SMovB32(sFirstChunk, rdna4.SImm(1))

		a.Label(tag + "_cloop")
		a.VCmpGtU32(sNChunks, vC)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(tag + "_cdone")

		a.VLshrrevB32(vT0, rdna4.SImm(2), vC)
		a.VAndB32(vT1, rdna4.SImm(3), vC)
		a.VMadU32U24Lit(vT2, rdna4.VReg(vT0), 18, rdna4.VReg(vRHalfB))
		a.VLshlrevB32(vT3, rdna4.SImm(2), vT1)
		a.VAddNcU32(vT3, rdna4.VReg(vT2), vT3)

		a.SClause(4)
		a.DSLoadU16(vD, vT2, 0)
		a.DSLoadU8(vB0, vT3, 2)
		a.DSLoadU8(vB1, vT3, 3)
		a.DSLoadU8(vB2, vT3, 4)
		a.DSLoadU8(vB3, vT3, 5)

		a.VLshlrevB32(vXOff, rdna4.SImm(7), vT0)
		a.VLshlrevB32(vT1, rdna4.SImm(4), vT1)
		a.VAddNcU32(vXOff, rdna4.VReg(vXOff), vT1)

		a.SClause(1)
		a.GlobalLoadB128(vXLo, vXOff, sXAddrLo, 0)
		a.GlobalLoadB128(vXHi, vXOff, sXAddrLo, 64)

		// On chunk 0, issue next pair prefetch AFTER X[0] loads!
		a.SCmpEqU32(sFirstChunk, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_skip_pref")
		a.SMovB32(sFirstChunk, rdna4.SImm(0))
		if prefPair1 {
			a.SAddCoU32(sTmp0, sRowWaveBase, rdna4.SImm(2))
			a.SCmpLtU32(sTmp0, sRows)
			a.SCBranchSCC0(tag + "_skip_pref")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
			emitLoadPair(sP1AddrLo, tag+"_p1_ld")
			a.VCmpGtU32(sNChunks, vC)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		} else {
			a.SCmpEqU32(sHasNext, rdna4.SImm(0))
			a.SCBranchSCC1(tag + "_skip_pref")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
			emitLoadPair(sNxtP0Lo, tag+"_nxt_ld")
			a.VCmpGtU32(sNChunks, vC)
			a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		}
		a.Label(tag + "_skip_pref")

		a.SWaitDSCnt(0)
		a.VCvtF32F16E64(vD, rdna4.VReg(vD), false)
		for k := uint32(0); k < 4; k++ {
			a.VAndB32(vT0, rdna4.SImm(15), vB0+k)
			a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
			a.VLshrrevB32(vT1, rdna4.SImm(4), vB0+k)
			a.VLshlrevB32(vT1, rdna4.SImm(2), vT1)
			a.DSLoadB32(vLo+k, vT0, ldsLut)
			a.DSLoadB32(vHi+k, vT1, ldsLut)
		}
		a.SWaitDSCnt(0)
		a.SWaitLoadCnt(0)

		a.VMulF32(vT0, rdna4.VReg(vLo+0), vXLo+0)
		a.VMulF32(vT1, rdna4.VReg(vHi+0), vXHi+0)
		for k := uint32(1); k < 4; k++ {
			a.VFmacF32(vT0, rdna4.VReg(vLo+k), vXLo+k)
			a.VFmacF32(vT1, rdna4.VReg(vHi+k), vXHi+k)
		}
		a.VAddF32(vT0, rdna4.VReg(vT0), vT1)
		a.VFmacF32(vDot, rdna4.VReg(vD), vT0)

		a.VAddNcU32(vC, rdna4.SImm(16), vC)
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SBranch(tag + "_cloop")
		a.Label(tag + "_cdone")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)

		a.VFmacF32(vTotDst, sWF32, vDot)
	}

	// Main hit loop
	a.Label("h_loop")
	a.SMulI32(sTmp0, sH, sColsBytes)
	a.SMulHiU32(sTmp1, sH, sColsBytes)
	a.SAddCoU32(sXAddrLo, sHidBaseLo, sTmp0)
	a.SAddCoCiU32(sXAddrHi, sHidBaseHi, sTmp1)

	a.SAddCoU32(sP1AddrLo, sP0AddrLo, sPair2Bytes)
	a.SAddCoCiU32(sP1AddrHi, sP0AddrHi, rdna4.SImm(0))

	// Prepare next hit plan while waiting for pair 0
	a.SAddCoU32(sH, sH, rdna4.SImm(1))
	a.SCmpLtU32(sH, sEndHit)
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))
	a.SCBranchSCC0("no_nxt_plan")
	a.SAddCoU32(sPlanPtrLo, sPlanPtrLo, rdna4.SImm(32))
	a.SAddCoCiU32(sPlanPtrHi, sPlanPtrHi, rdna4.SImm(0))
	a.SLoadB64(sNxtP0Lo, sPlanPtrLo, 0x10)
	a.SLoadB32(sNxtWF32, sPlanPtrLo, 0x18)
	a.Label("no_nxt_plan")

	// Commit pair 0 & evaluate pair 0 (prefetches pair 1!)
	a.SWaitLoadCnt(0)
	emitCommitPair("p0_st_skip")
	emitEvalHalf("p0", vTot0, true)

	// Finish next hit plan address before evaluating pair 1
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("nxt_plan_ready")
	a.SWaitKMCnt(0)
	a.SAddCoU32(sNxtP0Lo, sNxtP0Lo, sRowOffLo)
	a.SAddCoCiU32(sNxtP0Hi, sNxtP0Hi, sRowOffHi)
	a.Label("nxt_plan_ready")

	// Commit pair 1 & evaluate pair 1 (prefetches next expert's pair 0!)
	a.SWaitLoadCnt(0)
	emitCommitPair("p1_st_skip")
	emitEvalHalf("p1", vTot1, false)

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("epilogue")
	a.SMovB32(sP0AddrLo, sNxtP0Lo)
	a.SMovB32(sP0AddrHi, sNxtP0Hi)
	a.SMovB32(sWF32, sNxtWF32)
	a.SBranch("h_loop")

	// Epilogue: 16-lane butterfly reduction & FMA with shScale * prev for both pairs
	a.Label("epilogue")
	for pairIdx := uint32(0); pairIdx < 2; pairIdx++ {
		vT := uint32(vTot0)
		if pairIdx == 1 {
			vT = vTot1
		}
		a.VMovB32DPP(vT0, vT, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddF32(vT, rdna4.VReg(vT), vT0)
		a.VMovB32DPP(vT0, vT, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddF32(vT, rdna4.VReg(vT), vT0)
		a.DSSwizzleB32(vT0, vT, 0x101F) // XOR 4
		a.SWaitDSCnt(0)
		a.VAddF32(vT, rdna4.VReg(vT), vT0)
		a.DSSwizzleB32(vT0, vT, 0x201F) // XOR 8
		a.SWaitDSCnt(0)
		a.VAddF32(vT, rdna4.VReg(vT), vT0)

		// Lanes 0 and 16 write out[tokIdx*Rows + row] = shScale * prev + vT
		a.SMovB32Lit(rdna4.RegExecLo, 0x00010001)
		a.SAddCoU32(sTmp1, sRowWaveBase, rdna4.SImm(pairIdx*2))
		a.VAddNcU32(vT1, sTmp1, vRHalf)
		a.VCmpGtU32(sRows, vT1)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(fmt.Sprintf("skip_st_%d", pairIdx))
		a.SMulI32(sTmp0, 3, sRows)
		a.VAddNcU32(vT2, sTmp0, vT1)
		a.VLshlrevB32(vT2, rdna4.SImm(2), vT2)
		a.GlobalLoadB32(vT3, vT2, sOutLo, 0)
		a.SWaitLoadCnt(0)
		a.VFmacF32(vT, sShScale, vT3)
		a.GlobalStoreB32(vT2, vT, sOutLo, 0)
		a.Label(fmt.Sprintf("skip_st_%d", pairIdx))
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	}

	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEMultiDownV2IQ4NLRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:          name,
		VGPRCount:     48,
		SGPRCount:     64,
		LDSBytes:      3008,
		KernargSize:   64,
		MaxWGSize:     128,
		EnableWGIdY:   true,
		WGPModeZero: true,
		Code:          words,
		KernargFields: moeV2KernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
