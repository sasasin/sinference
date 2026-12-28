package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// emitGlobalBarrier emits a lock-free sense-reversing device-wide barrier across sNumWGs
// resident workgroups on sBarLo (64 B VRAM: [0]=arrival count, [1]=generation counter).
// Precondition: thread 0 (subID==0 && lane==0) already loaded initGen into vInitGen before
// any workgroup wrote Phase-1 data. All Phase-1 stores must use ScopeDEV.
func emitGlobalBarrier(a *rdna4.Asm, tag string, sBarLo, sNumWGs, sSubID, sTmp0, vInitGen, vT0, vT1, vT2 uint32) {
	a.SWaitStoreCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sSubID, rdna4.SImm(0))
	a.SCBranchSCC0(tag + "_wait_wg")

	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.VMovB32(vT0, rdna4.SImm(0))
	a.VMovB32(vT1, rdna4.SImm(1))
	// nextGen = initGen + 1
	a.VAddNcU32(vInitGen, rdna4.SImm(1), vInitGen)
	// old = atomicAdd(bar[0], 1) (ScopeDEV, returning)
	a.GlobalAtomicAddU32(vT2, vT0, vT1, sBarLo, 0, true, rdna4.ScopeDEV)
	a.SWaitLoadCnt(0)

	// lastIdx = numWGs - 1
	a.SSubCoU32(sTmp0, sNumWGs, rdna4.SImm(1))
	a.VCmpEqU32(sTmp0, vT2)
	a.SCBranchVccZ(tag + "_spin")

	// Last arriving WG: reset bar[0]=0 and publish bar[1]=nextGen (ScopeDEV)
	a.VMovB32(vT1, rdna4.SImm(0))
	a.GlobalAtomicSwapB32(vT2, vT0, vT1, sBarLo, 0, false, rdna4.ScopeDEV)
	a.SWaitStoreCnt(0)
	a.GlobalAtomicSwapB32(vT2, vT0, vInitGen, sBarLo, 4, false, rdna4.ScopeDEV)
	a.SWaitStoreCnt(0)
	a.SBranch(tag + "_done")

	// Other WGs: poll bar[1] (ScopeDEV) until seen == nextGen
	a.Label(tag + "_spin")
	a.GlobalLoadB32Ex(vT2, vT0, sBarLo, 4, rdna4.THDefault, rdna4.ScopeDEV)
	a.SWaitLoadCnt(0)
	a.VCmpEqU32(rdna4.VReg(vInitGen), vT2)
	a.SCBranchVccNZ(tag + "_done")
	a.SSleep(1)
	a.SBranch(tag + "_spin")

	a.Label(tag + "_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label(tag + "_wait_wg")
	a.SBarrier()
}

// BuildDecodeHCWriteNormDownSiLUDynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 kernel for HCDownSiLU [320 x 10240 Q8_0 SoA] + optional
// HCInject [4 x 10240 BF16]. When fuseWriteNorm=true, Phase 1 also executes HCWriteNorm
// [4 x T WGs] followed by a lock-free 64-WG GlobalBarrier (ScopeDEV).
// Grid = (64, 1, 1) (1.00 WG/CU exact — zero tail imbalance!), localX = 320 (10 waves = 5 rows/WG x 2 K-halves).
func BuildDecodeHCWriteNormDownSiLUDynRawSpec(fuseWriteNorm bool) rdna4.KernelSpec {
	name := "decode_hc_down_silu_inj_dyn"
	if fuseWriteNorm {
		name = "decode_hc_writenorm_down_inj_dyn"
	}

	const (
		D          = 2560
		HCD        = 10240
		rowBytesQ8 = (HCD / 32) * 34 // 10,880 B
		scBytesQ8  = (HCD / 32) * 2  // 640 B
		injRowB    = HCD * 2         // 20,480 B (BF16)
	)

	// SGPR layout (SGPRCount = 80):
	//   s2 = wgIdX (0..63)
	const (
		sRLo, sRHi           = 4, 5   // 0x00: RAddr
		sXNLo, sXNHi         = 6, 7   // 0x08: XNAddr
		sNWLo, sNWHi         = 8, 9   // 0x10: NormWAddr
		sPrevLo, sPrevHi     = 10, 11 // 0x18: PrevOutAddr
		sInjLo, sInjHi       = 12, 13 // 0x20: PrevInjAddr
		sEspDirLo, sEspDirHi = 14, 15 // 0x28: ESPDirAddr
		sEspFlgLo, sEspFlgHi = 16, 17 // 0x30: ESPFlagAddr
		sMissLo, sMissHi     = 18, 19 // 0x38: CPUMissAddr
		sHdrLo, sHdrHi       = 20, 21 // 0x40: MoEHdrAddr
		sWDownLo, sWDownHi   = 22, 23 // 0x48: WDownAddr
		sYDownLo, sYDownHi   = 24, 25 // 0x50: YDownAddr
		sWInjLo, sWInjHi     = 26, 27 // 0x58: WInjAddr
		sYInjLo, sYInjHi     = 28, 29 // 0x60: YInjAddr
		sBarLo, sBarHi       = 30, 31 // 0x68: BarAddr
		sBatchT              = 32     // 0x70
		sHasPrev             = 33     // 0x74
		sEspScale            = 34     // 0x78
		sSubID               = 36     // 0..9
		sRLocal              = 37     // 0..4
		sKHalf               = 38     // 0..1
		sRow                 = 39     // 0..319
		sIsInjWave           = 40     // 1 if wg<4 && rLocal==0 && WInjAddr!=0
		sScLo, sScHi         = 42, 43 // weight scale ptr
		sQsLo, sQsHi         = 44, 45 // weight qs ptr
		sInjWPtrLo, sInjWPtrHi = 46, 47
		sIter                = 48
		sHasNext             = 49
		sSaveExec            = 50
		sTmp0, sTmp1         = 52, 53 // EVEN pair
		sTokXLo, sTokXHi     = 54, 55
		sHalfOff             = 56 // kHalf * 16384
		sPrefetched          = 57
		sNumWGs              = 58
		sTok                 = 59 // Phase 1
		sC                   = 60 // Phase 1
		sScVal               = 61 // Phase 1
		sAddMiss             = 62 // Phase 1
		sEspFlag             = 63 // Phase 1
		sM0                  = 64 // Phase 1
		sM1                  = 65 // Phase 1
		sM2                  = 66 // Phase 1
		sInjIdx              = 67 // Phase 1
		sQuarter             = 68
		sNegLog2E            = 69
		sLim                 = 70
	)

	// Reuse Phase-1 pointer pairs safely (Phase 1 finishes before Phase 2 uses them!):
	//   sRPtrLo:Hi -> sScLo:Hi (42:43)
	//   sXNPtrLo:Hi -> sQsLo:Hi (44:45)
	//   sNWPtrLo:Hi -> sInjWPtrLo:Hi (46:47)
	//   sPPtrLo:Hi -> sTokXLo:Hi (54:55)
	//   sMPtrLo:Hi -> sTmp0:sTmp1? No, need distinct 2-aligned pair -> use sWDownLo/sWDownHi? No, keep sWDown!
	//   Use sYDownLo:Hi? No! Better: SGPRCount = 80, put sMPtrLo:Hi at 72:73!
	const (
		sRPtrLo, sRPtrHi   = 42, 43
		sXNPtrLo, sXNPtrHi = 44, 45
		sNWPtrLo, sNWPtrHi = 46, 47
		sPPtrLo, sPPtrHi   = 54, 55
		sMPtrLo, sMPtrHi   = 72, 73
	)

	// VGPR layout (96 VGPRs):
	const (
		vAcc     = 0  // 0..15 (Phase 2)
		vPrefQ   = 16 // 16..19 (4-aligned)
		vCurQ    = 20 // 20..23 (4-aligned)
		vW       = 24 // 24..39 (16 decoded FP32 weights, 4-aligned)
		vX0      = 40 // 40..43 (4-aligned)
		vX1      = 44 // 44..47 (4-aligned)
		vInjAcc  = 48 // 48..63 (16 tokens)
		vInjW    = 64 // 64..71 (8 packed BF16 pairs = 16 weights, 4-aligned)
		vPrefD   = 72
		vCurD    = 73
		vLid     = 74
		vLane    = 75
		vQsOff   = 76
		vScOff   = 77
		vXOff    = 78
		vRdXOff  = 79
		vT0      = 80 // 80..87 (80 & 84 are 4-aligned!)
		vT1      = 81
		vT2      = 82
		vT3      = 83
		vT4      = 84
		vT5      = 85
		vT6      = 86
		vT7      = 87
		vSmXWr   = 88
		vInitGen = 89
		vInjOff  = 90
	)

	// Phase-1 VGPR aliases (0..39 are completely free during Phase 1!)
	const (
		pR0 = 0
		pR1 = 4
		pR2 = 8
		pP0 = 12
		pP1 = 16
		pP2 = 20
		pM0 = 24
		pM1 = 28
		pM2 = 32
	)

	// LDS map (32,768 B — 1 WG/CU exact, 100% fits in 64 KB CU LDS!):
	//   [0 .. 16383]     : smemX0 (8 tokens x 512 F32 for kHalf=0)
	//   [16384 .. 32767] : smemX1 (8 tokens x 512 F32 for kHalf=1)
	//   Reused in epilogue as smemRed (6 rows x 16 tokens x 4 B = 384 B)
	const (
		ldsBytes uint32 = 32768
		ldsRed   uint16 = 0
		bitsNegLog2E uint32 = 0xBFB8AA3B
		bitsQuarter  uint32 = 0x3E800000
		bitsEps      uint32 = 0x358637BD
	)

	loadScope := rdna4.ScopeCU
	if fuseWriteNorm {
		loadScope = rdna4.ScopeDEV
	}

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wg (0..63)

	// Load all 128 B kernargs
	a.SLoadB128(sRLo, 0, 0x00)     // R, XN
	a.SLoadB128(sNWLo, 0, 0x10)    // NormW, PrevOut
	a.SLoadB128(sInjLo, 0, 0x20)   // PrevInj, ESPDir
	a.SLoadB128(sEspFlgLo, 0, 0x30) // ESPFlag, CPUMiss
	a.SLoadB128(sHdrLo, 0, 0x40)   // MoEHdr, WDown
	a.SLoadB128(sYDownLo, 0, 0x50) // YDown, WInj
	a.SLoadB128(sYInjLo, 0, 0x60)  // YInj, Bar
	a.SLoadB128(sBatchT, 0, 0x70)  // BatchT, HasPrev, ESPScale, Pad
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	// Wave coordinates (10 waves/WG: rLocal = subID >> 1 [0..4], kHalf = subID & 1 [0..1])
	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vT0)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)

	a.SLshrB32(sRLocal, sSubID, rdna4.SImm(1))   // 0..4
	a.SAndB32(sKHalf, sSubID, rdna4.SImm(1))     // 0..1
	a.SMulI32Lit(sRow, 2, 5)                     // wg * 5
	a.SAddCoU32(sRow, sRow, sRLocal)             // 0..319 exact!
	a.SLshlB32(sHalfOff, sKHalf, rdna4.SImm(14)) // kHalf * 16384 B

	// Check if this wave also computes HCInject: wg < 4 && rLocal == 0 && WInjAddr != 0
	a.SMovB32(sIsInjWave, rdna4.SImm(0))
	a.SCmpLtU32(2, rdna4.SImm(4))
	a.SCBranchSCC0("not_inj_w")
	a.SCmpEqU32(sRLocal, rdna4.SImm(0))
	a.SCBranchSCC0("not_inj_w")
	a.SOrB32(sTmp0, sWInjLo, sWInjHi)
	a.SCmpLgU32(sTmp0, rdna4.SImm(0))
	a.SCSelectB32(sIsInjWave, rdna4.SImm(1), rdna4.SImm(0))
	a.Label("not_inj_w")

	// Split weight loaders so WDown prefetch overlaps emitDotSmemX8 without clobbering vInjW!
	emitLoadWDown := func(q, d uint32) {
		a.SClause(1)
		a.GlobalLoadB128Ex(q, vQsOff, sQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16(d, vScOff, sScLo, 0)
	}
	emitLoadWInj := func(tag string) {
		a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
		a.SCBranchSCC1(tag + "_noinj")
		a.SClause(1)
		a.GlobalLoadB128Ex(vInjW+0, vInjOff, sInjWPtrLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadB128Ex(vInjW+4, vInjOff, sInjWPtrLo, 16, rdna4.THDefault, rdna4.ScopeCU)
		a.Label(tag + "_noinj")
	}
	emitLoadW512 := func(q, d uint32, tag string) {
		emitLoadWDown(q, d)
		emitLoadWInj(tag)
	}

	// Precompute Phase-2 weight offsets (needed early if idle WGs prefetch during Phase 1!)
	a.VLshlrevB32(vQsOff, rdna4.SImm(4), vLane) // lane * 16 B
	a.VLshrrevB32(vScOff, rdna4.SImm(1), vLane)
	a.VLshlrevB32(vScOff, rdna4.SImm(1), vScOff) // (lane >> 1) * 2 B
	a.VLshlrevB32(vInjOff, rdna4.SImm(5), vLane) // lane * 32 B (BF16: 2x B128 @ +0,+16 = 16 contiguous cols/lane!)

	// =========================================================================
	// Phase 1 (Optional): Fused HCWriteNorm (4 * BatchT WGs active) + GlobalBarrier
	// =========================================================================
	if fuseWriteNorm {
		// Read initGen on thread 0 BEFORE Phase 1 writes!
		a.SCmpEqU32(sSubID, rdna4.SImm(0))
		a.SCBranchSCC0("skip_init_gen")
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
		a.VMovB32(vT0, rdna4.SImm(0))
		a.GlobalLoadB32Ex(vInitGen, vT0, sBarLo, 4, rdna4.THDefault, rdna4.ScopeDEV)
		a.SWaitLoadCnt(0)
		a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
		a.Label("skip_init_gen")

		a.SLshlB32(sTmp0, sBatchT, rdna4.SImm(2)) // 4 * BatchT
		a.SCmpLtU32(2, sTmp0)
		a.SCBranchSCC1("do_phase1")

		// Idle WGs (wg >= 4*BatchT): compute WDown pointers & prefetch iter-0 NOW while Phase 1 runs!
		a.SMulI32Lit(sTmp0, sRow, rowBytesQ8)
		a.SAddCoU32(sScLo, sWDownLo, sTmp0)
		a.SAddCoCiU32(sScHi, sWDownHi, rdna4.SImm(0))
		a.SAddCoU32Lit(sQsLo, sScLo, scBytesQ8)
		a.SAddCoCiU32(sQsHi, sScHi, rdna4.SImm(0))
		a.SCmpEqU32(sKHalf, rdna4.SImm(1))
		a.SCBranchSCC0("idle_kh0")
		a.SAddCoU32Lit(sQsLo, sQsLo, 512)
		a.SAddCoCiU32(sQsHi, sQsHi, rdna4.SImm(0))
		a.SAddCoU32(sScLo, sScLo, rdna4.SImm(32))
		a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
		a.Label("idle_kh0")
		a.SMulI32Lit(sTmp0, 2, injRowB)
		a.SAddCoU32(sInjWPtrLo, sWInjLo, sTmp0)
		a.SAddCoCiU32(sInjWPtrHi, sWInjHi, rdna4.SImm(0))
		a.SCmpEqU32(sKHalf, rdna4.SImm(1))
		a.SCBranchSCC0("idle_ikh0")
		a.SAddCoU32Lit(sInjWPtrLo, sInjWPtrLo, 1024)
		a.SAddCoCiU32(sInjWPtrHi, sInjWPtrHi, rdna4.SImm(0))
		a.Label("idle_ikh0")
		emitLoadW512(vPrefQ, vPrefD, "idle_pref")
		a.SMovB32(sPrefetched, rdna4.SImm(1))
		a.SBranch("phase1_bar")

		a.Label("do_phase1")
		a.SMovB32(sPrefetched, rdna4.SImm(0))
		// c = wg & 3, tok = wg >> 2
		a.SAndB32(sC, 2, rdna4.SImm(3))
		a.SLshrB32(sTok, 2, rdna4.SImm(2))
		a.SMovB32Lit(sTmp0, D*4)

		// nwOffB = c * D * 4
		a.SMulI32(sTmp1, sC, sTmp0)
		a.SAddCoU32(sNWPtrLo, sNWLo, sTmp1)
		a.SAddCoCiU32(sNWPtrHi, sNWHi, rdna4.SImm(0))

		// tokPOffB = tok * D * 4
		a.SMulI32(sTmp1, sTok, sTmp0)
		a.SAddCoU32(sPPtrLo, sPrevLo, sTmp1)
		a.SAddCoCiU32(sPPtrHi, sPrevHi, rdna4.SImm(0))
		a.SAddCoU32(sMPtrLo, sMissLo, sTmp1)
		a.SAddCoCiU32(sMPtrHi, sMissHi, rdna4.SImm(0))

		// tokROffB = (tok*4 + c) * D * 4
		a.SLshlB32(sInjIdx, sTok, rdna4.SImm(2))
		a.SAddCoU32(sInjIdx, sInjIdx, sC)
		a.SMulI32(sScVal, sInjIdx, sTmp0)
		a.SMulHiU32(sAddMiss, sInjIdx, sTmp0)
		a.SAddCoU32(sRPtrLo, sRLo, sScVal)
		a.SAddCoCiU32(sRPtrHi, sRHi, sAddMiss)
		a.SAddCoU32(sXNPtrLo, sXNLo, sScVal)
		a.SAddCoCiU32(sXNPtrHi, sXNHi, sAddMiss)

		// Chunk masks for dV4 = D/4 = 640 (waves 8,9 masked to 0 so they still hit every SBarrier()!)
		a.SMovB32Lit(sTmp0, D/4)
		a.VLshlrevB32(vXOff, rdna4.SImm(4), vLid)
		a.VCmpGtU32(sTmp0, vLid)
		a.SMovB32(sM0, rdna4.RegVccLo)
		a.VAddNcU32Lit(vT0, 256, vLid)
		a.VCmpGtU32(sTmp0, vT0)
		a.SMovB32(sM1, rdna4.RegVccLo)
		a.VAddNcU32Lit(vT0, 512, vLid)
		a.VCmpGtU32(sTmp0, vT0)
		a.SMovB32(sM2, rdna4.RegVccLo)
		a.SCmpLtU32(sSubID, rdna4.SImm(8))
		a.SCSelectB32(sTmp0, rdna4.SNeg(-1), rdna4.SImm(0))
		a.SAndB32(sM0, sM0, sTmp0)
		a.SAndB32(sM1, sM1, sTmp0)
		a.SAndB32(sM2, sM2, sTmp0)

		emitLoad3 := func(vDst, sBaseLo, scope uint32, tag string) {
			a.SAndSaveExecB32(sSaveExec, sM0)
			a.SCBranchExecZ(tag + "_sk0")
			a.GlobalLoadB128Ex(vDst+0, vXOff, sBaseLo, 0, 0, scope)
			a.Label(tag + "_sk0")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			a.SAndSaveExecB32(sSaveExec, sM1)
			a.SCBranchExecZ(tag + "_sk1")
			a.VAddNcU32Lit(vT0, 4096, vXOff)
			a.GlobalLoadB128Ex(vDst+4, vT0, sBaseLo, 0, 0, scope)
			a.Label(tag + "_sk1")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			a.SAndSaveExecB32(sSaveExec, sM2)
			a.SCBranchExecZ(tag + "_sk2")
			a.VAddNcU32Lit(vT1, 8192, vXOff)
			a.GlobalLoadB128Ex(vDst+8, vT1, sBaseLo, 0, 0, scope)
			a.Label(tag + "_sk2")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		emitStore3Dev := func(vSrc, sBaseLo uint32, tag string) {
			a.SAndSaveExecB32(sSaveExec, sM0)
			a.SCBranchExecZ(tag + "_sk0")
			a.GlobalStoreB128Ex(vXOff, vSrc+0, sBaseLo, 0, 0, rdna4.ScopeDEV)
			a.Label(tag + "_sk0")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			a.SAndSaveExecB32(sSaveExec, sM1)
			a.SCBranchExecZ(tag + "_sk1")
			a.VAddNcU32Lit(vT0, 4096, vXOff)
			a.GlobalStoreB128Ex(vT0, vSrc+4, sBaseLo, 0, 0, rdna4.ScopeDEV)
			a.Label(tag + "_sk1")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)

			a.SAndSaveExecB32(sSaveExec, sM2)
			a.SCBranchExecZ(tag + "_sk2")
			a.VAddNcU32Lit(vT1, 8192, vXOff)
			a.GlobalStoreB128Ex(vT1, vSrc+8, sBaseLo, 0, 0, rdna4.ScopeDEV)
			a.Label(tag + "_sk2")
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		emitWGSum := func(tag string, needPostBarrier bool) {
			a.SCmpLtU32(sSubID, rdna4.SImm(8))
			a.SCBranchSCC0(tag + "_sk_wr")
			rdna4.EmitWave32ReduceSumF32(a, vT0, vT1)
			a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
			a.SLshlB32(sTmp0, sSubID, rdna4.SImm(2))
			a.VMovB32(vT1, sTmp0)
			a.DSStoreB32(vT1, vT0, 0)
			a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
			a.Label(tag + "_sk_wr")
			a.SWaitDSCnt(0)
			a.SBarrier()
			a.VMovB32(vT1, rdna4.SImm(0))
			a.SClause(1)
			a.DSLoadB128(pM0+0, vT1, 0)
			a.DSLoadB128(pM0+4, vT1, 16)
			a.SWaitDSCnt(0)
			a.VAddF32(pM0+0, rdna4.VReg(pM0+0), pM0+1)
			a.VAddF32(pM0+2, rdna4.VReg(pM0+2), pM0+3)
			a.VAddF32(pM0+4, rdna4.VReg(pM0+4), pM0+5)
			a.VAddF32(pM0+6, rdna4.VReg(pM0+6), pM0+7)
			a.VAddF32(pM0+0, rdna4.VReg(pM0+0), pM0+2)
			a.VAddF32(pM0+4, rdna4.VReg(pM0+4), pM0+6)
			a.VAddF32(vT0, rdna4.VReg(pM0+0), pM0+4)
			if needPostBarrier {
				a.SBarrier()
			}
		}

		// Load R once (ScopeDEV)
		emitLoad3(pR0, sRPtrLo, rdna4.ScopeDEV, "p1_ld_r")

		a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(1))
		a.SCmpEqU32(sTmp0, rdna4.SImm(0))
		a.SCBranchSCC1("p1_skip_prev")

		a.SLshlB32(sTmp1, sInjIdx, rdna4.SImm(2))
		a.SAddCoU32(sTmp0, sInjLo, sTmp1)
		a.SAddCoCiU32(sTmp1, sInjHi, rdna4.SImm(0))
		a.SLoadB32(sScVal, sTmp0, 0)

		a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(2))
		a.SCmpLgU32(sTmp0, rdna4.SImm(0))
		a.SCSelectB32(sAddMiss, rdna4.SImm(1), rdna4.SImm(0))
		a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(4))
		a.SCmpEqU32(sTmp0, rdna4.SImm(0))
		a.SCBranchSCC1("p1_skip_hdr")
		a.SLoadB32(sTmp0, sHdrLo, 12)
		a.SWaitKMCnt(0)
		a.SCmpLgU32(sTmp0, rdna4.SImm(0))
		a.SCSelectB32(sAddMiss, rdna4.SImm(1), rdna4.SImm(0))
		a.Label("p1_skip_hdr")

		emitLoad3(pP0, sPPtrLo, rdna4.ScopeDEV, "p1_ld_prev")
		a.SCmpEqU32(sAddMiss, rdna4.SImm(0))
		a.SCBranchSCC1("p1_skip_miss")
		emitLoad3(pM0, sMPtrLo, rdna4.ScopeSYS, "p1_ld_miss")
		a.Label("p1_skip_miss")

		a.SWaitKMCnt(0)
		a.VMovB32(vT0, sScVal)
		a.VMulF32Lit(vT0, bitsQuarter, vT0)
		a.VMulF32Lit(vT0, bitsNegLog2E, vT0)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0)
		a.VRcpF32(vT0, rdna4.VReg(vT0))
		a.VMulF32(vT0, rdna4.SFltPos2, vT0)
		a.VReadFirstLaneB32(sScVal, vT0)

		a.SWaitLoadCnt(0)
		a.SCmpEqU32(sAddMiss, rdna4.SImm(0))
		a.SCBranchSCC1("p1_no_miss")
		for i := uint32(0); i < 12; i++ {
			a.VAddF32(pP0+i, rdna4.VReg(pP0+i), pM0+i)
		}
		a.Label("p1_no_miss")
		for i := uint32(0); i < 12; i++ {
			a.VFmacF32(pR0+i, sScVal, pP0+i)
		}
		a.SCmpLgU32(sEspScale, rdna4.SImm(0))
		a.SCBranchSCC1("p1_check_esp")
		emitStore3Dev(pR0, sRPtrLo, "p1_st_r_fast")
		a.SBranch("p1_norm")

		a.Label("p1_skip_prev")
		a.SWaitLoadCnt(0)

		a.Label("p1_check_esp")
		a.SCmpEqU32(sEspScale, rdna4.SImm(0))
		a.SCBranchSCC1("p1_norm")
		a.SLoadB32(sEspFlag, sEspFlgLo, 0)
		a.SWaitKMCnt(0)
		a.SCmpLgU32(sEspFlag, rdna4.SImm(0))
		a.SCBranchSCC1("p1_esp_act")
		a.SAndB32(sTmp0, sHasPrev, rdna4.SImm(1))
		a.SCmpEqU32(sTmp0, rdna4.SImm(0))
		a.SCBranchSCC1("p1_norm")
		emitStore3Dev(pR0, sRPtrLo, "p1_st_r_noesp")
		a.SBranch("p1_norm")

		a.Label("p1_esp_act")
		emitLoad3(pP0, sEspDirLo, rdna4.ScopeCU, "p1_ld_esp")
		a.SWaitLoadCnt(0)
		a.VMovB32(vT0, rdna4.SImm(0))
		masks := [3]uint32{sM0, sM1, sM2}
		for ch := uint32(0); ch < 3; ch++ {
			a.SAndSaveExecB32(sSaveExec, masks[ch])
			a.SCBranchExecZ(fmt.Sprintf("p1_edot_%d", ch))
			for k := uint32(0); k < 4; k++ {
				a.VFmacF32(vT0, rdna4.VReg(pR0+ch*4+k), pP0+ch*4+k)
			}
			a.Label(fmt.Sprintf("p1_edot_%d", ch))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		emitWGSum("p1_esp", true)
		a.VMulF32(vT0, sEspScale, vT0)
		a.SCmpEqU32(sEspFlag, rdna4.SImm(2))
		a.SCBranchSCC0("p1_ecoeff")
		a.SMovB32Lit(sTmp1, 0x80000000)
		a.VMovB32(vT1, sEspScale)
		a.VXorB32(vT0, sTmp1, vT1)
		a.Label("p1_ecoeff")
		a.VReadFirstLaneB32(sTmp0, vT0)
		a.SMovB32Lit(sTmp1, 0x80000000)
		a.SXorB32(sTmp0, sTmp0, sTmp1)
		for i := uint32(0); i < 12; i++ {
			a.VFmacF32(pR0+i, sTmp0, pP0+i)
		}
		emitStore3Dev(pR0, sRPtrLo, "p1_st_r_esp")

		a.Label("p1_norm")
		emitLoad3(pP0, sNWPtrLo, rdna4.ScopeCU, "p1_ld_nw")
		a.VMovB32(vT0, rdna4.SImm(0))
		for ch := uint32(0); ch < 3; ch++ {
			a.SAndSaveExecB32(sSaveExec, masks[ch])
			a.SCBranchExecZ(fmt.Sprintf("p1_sq_%d", ch))
			for k := uint32(0); k < 4; k++ {
				a.VFmacF32(vT0, rdna4.VReg(pR0+ch*4+k), pR0+ch*4+k)
			}
			a.Label(fmt.Sprintf("p1_sq_%d", ch))
			a.SMovB32(rdna4.RegExecLo, sSaveExec)
		}
		emitWGSum("p1_norm", false)

		// invRMS = 1 / sqrt(totSq / 2560 + 1e-6)
		a.SMovB32Lit(sTmp0, D)
		a.VCvtF32U32(vT1, sTmp0)
		a.VRcpF32(pM0, rdna4.VReg(vT1))
		a.VFmaF32Mod(pM0+1, rdna4.VReg(vT1), rdna4.VReg(pM0), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(pM0, rdna4.VReg(pM0+1), rdna4.VReg(pM0), rdna4.VReg(pM0))
		a.VMulF32(vT0, rdna4.VReg(vT0), pM0)
		a.VAddF32Lit(vT0, bitsEps, vT0)
		a.VSqrtF32(vT0, rdna4.VReg(vT0))
		a.VRcpF32(vT1, rdna4.VReg(vT0))
		a.VFmaF32Mod(pM0+1, rdna4.VReg(vT0), rdna4.VReg(vT1), rdna4.SFltPos1, rdna4.NegSrc0)
		a.VFmaF32(vT1, rdna4.VReg(pM0+1), rdna4.VReg(vT1), rdna4.VReg(vT1))
		a.VReadFirstLaneB32(sTmp0, vT1)

		a.SWaitLoadCnt(0)
		for i := uint32(0); i < 12; i++ {
			a.VMulF32(pP0+i, rdna4.VReg(pR0+i), pP0+i)
			a.VMulF32(pP0+i, sTmp0, pP0+i)
		}
		emitStore3Dev(pP0, sXNPtrLo, "p1_st_xn")

		// GlobalBarrier across all 64 WGs!
		a.Label("phase1_bar")
		a.SMovB32Lit(sNumWGs, 64)
		emitGlobalBarrier(a, "hc_gbar", sBarLo, sNumWGs, sSubID, sTmp0, vInitGen, vT0, vT1, vT2)
	}

	// =========================================================================
	// Phase 2: HCDownSiLU [320 x 10240] + optional HCInject [4 x 10240 BF16]
	// =========================================================================
	if fuseWriteNorm {
		a.SCmpEqU32(sPrefetched, rdna4.SImm(1))
		a.SCBranchSCC1("p2_ptrs_ready")
	}
	a.SMulI32Lit(sTmp0, sRow, rowBytesQ8)
	a.SAddCoU32(sScLo, sWDownLo, sTmp0)
	a.SAddCoCiU32(sScHi, sWDownHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sQsLo, sScLo, scBytesQ8)
	a.SAddCoCiU32(sQsHi, sScHi, rdna4.SImm(0))
	a.SCmpEqU32(sKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("p2_kh0")
	a.SAddCoU32Lit(sQsLo, sQsLo, 512)
	a.SAddCoCiU32(sQsHi, sQsHi, rdna4.SImm(0))
	a.SAddCoU32(sScLo, sScLo, rdna4.SImm(32))
	a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
	a.Label("p2_kh0")
	a.SMulI32Lit(sTmp0, 2, injRowB)
	a.SAddCoU32(sInjWPtrLo, sWInjLo, sTmp0)
	a.SAddCoCiU32(sInjWPtrHi, sWInjHi, rdna4.SImm(0))
	a.SCmpEqU32(sKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("p2_ikh0")
	a.SAddCoU32Lit(sInjWPtrLo, sInjWPtrLo, 1024)
	a.SAddCoCiU32(sInjWPtrHi, sInjWPtrHi, rdna4.SImm(0))
	a.Label("p2_ikh0")
	emitLoadW512(vPrefQ, vPrefD, "p2_pref0")
	a.Label("p2_ptrs_ready")

	// Zero accumulators
	for t := uint32(0); t < 16; t++ {
		a.VMovB32(vAcc+t, rdna4.SImm(0))
		a.VMovB32(vInjAcc+t, rdna4.SImm(0))
	}

	// Precompute X loader / reader LDS offsets
	a.VLshlrevB32(vXOff, rdna4.SImm(4), vLane)     // lane * 16 B (global load offset inside 512 F32)
	a.SLshlB32(sTmp0, sRLocal, rdna4.SImm(11))     // rLocal * 2048 B
	a.SAddCoU32(sTmp0, sTmp0, sHalfOff)            // + kHalf * 8192 B
	a.VAddNcU32(vSmXWr, sTmp0, vXOff)
	a.VLshlrevB32(vRdXOff, rdna4.SImm(6), vLane)   // lane * 64 B (16 F32 per lane)
	a.VAddNcU32(vRdXOff, sHalfOff, vRdXOff)

	// Cooperative load of up to 8 tokens (tBase..tBase+7) x 512 F32 per K-half into smemX (32 KB)!
	// Split Pass 0 issue from wait/store so Pass 0 global loads overlap with vW[0..15] decode & scale.
	// Pass 0: rLocal = 0..4 loads tBase + 0..4 (single step for all T<=5!).
	// Pass 1: rLocal = 0..2 loads tBase + 5..7 (skipped when tBase+5 >= BatchT!).
	emitIssueLoadXPass0 := func(tBase uint32, tag string) {
		a.SAddCoU32(sTmp0, sRLocal, rdna4.SImm(tBase))
		a.SCmpLtU32(sTmp0, sBatchT)
		a.SCBranchSCC0(tag + "_p0i_sk")
		a.SMulI32Lit(sTmp1, sTmp0, HCD*4)
		a.SAddCoU32(sTokXLo, sXNLo, sTmp1)
		a.SAddCoCiU32(sTokXHi, sXNHi, rdna4.SImm(0))
		a.SMulI32Lit(sTmp1, sKHalf, 512*4)
		a.SAddCoU32(sTokXLo, sTokXLo, sTmp1)
		a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
		a.SMulI32Lit(sTmp1, sIter, 1024*4)
		a.SAddCoU32(sTokXLo, sTokXLo, sTmp1)
		a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128Ex(vT0, vXOff, sTokXLo, 0, rdna4.THDefault, loadScope)
		a.GlobalLoadB128Ex(vT4, vXOff, sTokXLo, 512, rdna4.THDefault, loadScope)
		a.GlobalLoadB128Ex(vX0, vXOff, sTokXLo, 1024, rdna4.THDefault, loadScope)
		a.GlobalLoadB128Ex(vX1, vXOff, sTokXLo, 1536, rdna4.THDefault, loadScope)
		a.Label(tag + "_p0i_sk")
	}
	emitStoreXPass0AndPass1 := func(tBase uint32, tag string) {
		a.SAddCoU32(sTmp0, sRLocal, rdna4.SImm(tBase))
		a.SCmpLtU32(sTmp0, sBatchT)
		a.SCBranchSCC0(tag + "_p0s_sk")
		a.SClause(3)
		a.DSStoreB128(vSmXWr, vT0, 0)
		a.DSStoreB128(vSmXWr, vT4, 512)
		a.DSStoreB128(vSmXWr, vX0, 1024)
		a.DSStoreB128(vSmXWr, vX1, 1536)
		a.Label(tag + "_p0s_sk")

		a.SAddCoU32(sTmp0, sRLocal, rdna4.SImm(tBase+5))
		a.SCmpLtU32(sRLocal, rdna4.SImm(3))
		a.SCBranchSCC0(tag + "_p1_sk")
		a.SCmpLtU32(sTmp0, sBatchT)
		a.SCBranchSCC0(tag + "_p1_sk")
		a.SMulI32Lit(sTmp1, sTmp0, HCD*4)
		a.SAddCoU32(sTokXLo, sXNLo, sTmp1)
		a.SAddCoCiU32(sTokXHi, sXNHi, rdna4.SImm(0))
		a.SMulI32Lit(sTmp1, sKHalf, 512*4)
		a.SAddCoU32(sTokXLo, sTokXLo, sTmp1)
		a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
		a.SMulI32Lit(sTmp1, sIter, 1024*4)
		a.SAddCoU32(sTokXLo, sTokXLo, sTmp1)
		a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
		a.SClause(3)
		a.GlobalLoadB128Ex(vT0, vXOff, sTokXLo, 0, rdna4.THDefault, loadScope)
		a.GlobalLoadB128Ex(vT4, vXOff, sTokXLo, 512, rdna4.THDefault, loadScope)
		a.GlobalLoadB128Ex(vX0, vXOff, sTokXLo, 1024, rdna4.THDefault, loadScope)
		a.GlobalLoadB128Ex(vX1, vXOff, sTokXLo, 1536, rdna4.THDefault, loadScope)
		a.SWaitLoadCnt(0)
		a.SClause(3)
		a.DSStoreB128(vSmXWr, vT0, 5*2048+0)
		a.DSStoreB128(vSmXWr, vT4, 5*2048+512)
		a.DSStoreB128(vSmXWr, vX0, 5*2048+1024)
		a.DSStoreB128(vSmXWr, vX1, 5*2048+1536)
		a.Label(tag + "_p1_sk")
	}
	emitLoadSmemX8 := func(tBase uint32, tag string) {
		emitIssueLoadXPass0(tBase, tag)
		a.SWaitLoadCnt(0)
		emitStoreXPass0AndPass1(tBase, tag)
	}

	// Dot decoded vW[0..15] (+ optional BF16 vInjW[0..7]) against smemX[tBase..tBase+7]
	// using VOPD + double-buffered ping-pong DSLoadB128 (bufA=vX0/vX1, bufB=vCurQ/vT4)!
	emitDotSmemX8 := func(tBase uint32, tag string) {
		a.SMinU32(sLim, sBatchT, rdna4.SImm(tBase+8))
		a.SSubCoU32(sLim, sLim, rdna4.SImm(tBase))
		for dt := uint32(0); dt < 8; dt += 2 {
			t0 := tBase + dt
			a.SCmpLeU32(sLim, rdna4.SImm(dt))
			a.SCBranchSCC1(tag + "_done")
			off0 := uint16(dt * 2048)
			off1 := uint16((dt + 1) * 2048)

			a.SCmpLeU32(sLim, rdna4.SImm(dt+1))
			a.SCBranchSCC1(fmt.Sprintf("%s_odd_%d", tag, dt))

			// Even pair: BOTH t0 and t0+1 active -> ping-pong DSLoadB128 + 2x VOPD VDualFmacF32!
			evenBuf0 := [2]uint32{vX0, vCurQ}
			evenBuf1 := [2]uint32{vX1, vT4}
			a.SClause(1)
			a.DSLoadB128(evenBuf0[0], vRdXOff, off0)
			a.DSLoadB128(evenBuf1[0], vRdXOff, off1)
			a.SClause(1)
			a.DSLoadB128(evenBuf0[1], vRdXOff, off0+16)
			a.DSLoadB128(evenBuf1[1], vRdXOff, off1+16)
			for g := uint32(0); g < 4; g++ {
				wB := g * 4
				b0 := evenBuf0[g&1]
				b1 := evenBuf1[g&1]
				if g == 1 || g == 2 {
					nxt := (g + 1) & 1
					nxtOff := uint16((g + 1) * 16)
					a.SClause(1)
					a.DSLoadB128(evenBuf0[nxt], vRdXOff, off0+nxtOff)
					a.DSLoadB128(evenBuf1[nxt], vRdXOff, off1+nxtOff)
				}
				if g < 3 {
					a.SWaitDSCnt(2)
				} else {
					a.SWaitDSCnt(0)
				}
				a.VDualFmacF32(vAcc+t0, rdna4.VReg(vW+wB+0), b0+0, vAcc+t0+1, rdna4.VReg(vW+wB+1), b1+1)
				a.VDualFmacF32(vAcc+t0, rdna4.VReg(vW+wB+1), b0+1, vAcc+t0+1, rdna4.VReg(vW+wB+0), b1+0)
				a.VDualFmacF32(vAcc+t0, rdna4.VReg(vW+wB+2), b0+2, vAcc+t0+1, rdna4.VReg(vW+wB+3), b1+3)
				a.VDualFmacF32(vAcc+t0, rdna4.VReg(vW+wB+3), b0+3, vAcc+t0+1, rdna4.VReg(vW+wB+2), b1+2)

				// Optional BF16 HCInject reusing b0 & b1 right in VGPRs!
				a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("%s_noinj_%d_%d", tag, dt, g))
				a.VLshlrevB32(vT0, rdna4.SImm(16), vInjW+g*2+0)
				a.VAndB32Lit(vT1, 0xFFFF0000, vInjW+g*2+0)
				a.VLshlrevB32(vT2, rdna4.SImm(16), vInjW+g*2+1)
				a.VAndB32Lit(vT3, 0xFFFF0000, vInjW+g*2+1)
				a.VDualFmacF32(vInjAcc+t0, rdna4.VReg(vT0), b0+0, vInjAcc+t0+1, rdna4.VReg(vT1), b1+1)
				a.VDualFmacF32(vInjAcc+t0, rdna4.VReg(vT1), b0+1, vInjAcc+t0+1, rdna4.VReg(vT0), b1+0)
				a.VDualFmacF32(vInjAcc+t0, rdna4.VReg(vT2), b0+2, vInjAcc+t0+1, rdna4.VReg(vT3), b1+3)
				a.VDualFmacF32(vInjAcc+t0, rdna4.VReg(vT3), b0+3, vInjAcc+t0+1, rdna4.VReg(vT2), b1+2)
				a.Label(fmt.Sprintf("%s_noinj_%d_%d", tag, dt, g))
			}
			a.SBranch(fmt.Sprintf("%s_nxt_%d", tag, dt))

			// Odd single token: t0 active only (ping-pong vX0 <-> vCurQ)
			a.Label(fmt.Sprintf("%s_odd_%d", tag, dt))
			oddBuf := [2]uint32{vX0, vCurQ}
			a.SClause(1)
			a.DSLoadB128(oddBuf[0], vRdXOff, off0)
			a.DSLoadB128(oddBuf[1], vRdXOff, off0+16)
			for g := uint32(0); g < 4; g++ {
				wB := g * 4
				b0 := oddBuf[g&1]
				if g == 1 || g == 2 {
					nxt := (g + 1) & 1
					nxtOff := uint16((g + 1) * 16)
					a.DSLoadB128(oddBuf[nxt], vRdXOff, off0+nxtOff)
				}
				if g < 3 {
					a.SWaitDSCnt(1)
				} else {
					a.SWaitDSCnt(0)
				}
				for k := uint32(0); k < 4; k++ {
					a.VFmacF32(vAcc+t0, rdna4.VReg(vW+wB+k), b0+k)
				}
				a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
				a.SCBranchSCC1(fmt.Sprintf("%s_noinjo_%d_%d", tag, dt, g))
				a.VLshlrevB32(vT0, rdna4.SImm(16), vInjW+g*2+0)
				a.VAndB32Lit(vT1, 0xFFFF0000, vInjW+g*2+0)
				a.VLshlrevB32(vT2, rdna4.SImm(16), vInjW+g*2+1)
				a.VAndB32Lit(vT3, 0xFFFF0000, vInjW+g*2+1)
				for k := uint32(0); k < 4; k++ {
					a.VFmacF32(vInjAcc+t0, rdna4.VReg(vT0+k), b0+k)
				}
				a.Label(fmt.Sprintf("%s_noinjo_%d_%d", tag, dt, g))
			}
			a.SBranch(tag + "_done")
			a.Label(fmt.Sprintf("%s_nxt_%d", tag, dt))
		}
		a.Label(tag + "_done")
	}

	// Main K-loop: 10 iters x 1024 cols = 10,240 cols!
	a.SMovB32(sIter, rdna4.SImm(0))
	a.Label("dn_kloop")
	// Wait for WDown (+ WInj) prefetch, then issue Pass-0 X load overlapped with vW decode & VDualMulF32!
	a.SWaitLoadCnt(0)
	for i := uint32(0); i < 4; i++ {
		a.VMovB32(vCurQ+i, rdna4.VReg(vPrefQ+i))
	}
	a.VMovB32(vCurD, rdna4.VReg(vPrefD))

	emitIssueLoadXPass0(0, "dx0")

	// Decode 16 int8 weights ONCE and scale in 8x VDualMulF32 while Pass-0 X loads are in flight!
	a.VCvtF32F16E64(vCurD, rdna4.VReg(vCurD), false)
	for w := uint32(0); w < 4; w++ {
		for k := uint32(0); k < 4; k++ {
			a.VBfeI32(vW+w*4+k, rdna4.VReg(vCurQ+w), rdna4.SImm(k*8), rdna4.SImm(8))
			a.VCvtF32I32(vW+w*4+k, rdna4.VReg(vW+w*4+k))
		}
	}
	// Copy vCurD (73, bank 1) into dead vCurQ+0 (20, bank 0) for conflict-free VDualMulF32!
	a.VMovB32(vCurQ+0, rdna4.VReg(vCurD))
	for i := uint32(0); i < 16; i += 2 {
		a.VDualMulF32(vW+i, rdna4.VReg(vCurQ+0), vW+i, vW+i+1, rdna4.VReg(vCurD), vW+i+1)
	}

	// Wait for Pass-0 X loads, store Pass 0 + optional Pass 1 (skipped when T<=5)
	a.SWaitLoadCnt(0)
	emitStoreXPass0AndPass1(0, "dx0")

	// Advance weight pointers & loop counter for next iter (after Pass 1 reads current sIter!)
	a.SAddCoU32(sIter, sIter, rdna4.SImm(1))
	a.SAddCoU32Lit(sQsLo, sQsLo, 1024)
	a.SAddCoCiU32(sQsHi, sQsHi, rdna4.SImm(0))
	a.SAddCoU32(sScLo, sScLo, rdna4.SImm(64))
	a.SAddCoCiU32(sScHi, sScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sInjWPtrLo, sInjWPtrLo, 2048)
	a.SAddCoCiU32(sInjWPtrHi, sInjWPtrHi, rdna4.SImm(0))
	a.SCmpLtU32(sIter, rdna4.SImm(10))
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	// Wait for smemX chunk 0
	a.SWaitDSCnt(0)
	a.SBarrier()

	// Overlap next iter's WDown GDDR6 prefetch RIGHT NOW with emitDotSmemX8!
	// (vPrefQ/D are disjoint from vW and vInjW!)
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_wd_pref")
	emitLoadWDown(vPrefQ, vPrefD)
	a.Label("skip_wd_pref")

	emitDotSmemX8(0, "dd0")

	// Single optional chunk 1 for T=9..16 (reusing decoded vW[0..15] & vInjW[0..7]!)
	a.SCmpLeU32(sBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("dn_chunks_done")
	a.SBarrier()
	a.SSubCoU32(sIter, sIter, rdna4.SImm(1))
	emitLoadSmemX8(8, "dx8")
	a.SAddCoU32(sIter, sIter, rdna4.SImm(1))
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitDotSmemX8(8, "dd8")
	a.Label("dn_chunks_done")

	// Now vInjW is completely consumed; issue next iter's WInj prefetch before barrier!
	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("dn_kloop_done")
	emitLoadWInj("dn_ipref")
	a.SBarrier()
	a.SBranch("dn_kloop")

	a.Label("dn_kloop_done")

	// Epilogue: Wave32 DPP reduce -> kHalf==1 writes smemRed -> SBarrier -> kHalf==0 finishes & stores!
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("dred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vAcc+t, vT0)
	}
	a.Label("dred_done")
	a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_ired")
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("ired_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vInjAcc+t, vT0)
	}
	a.Label("ired_done")
	a.Label("skip_ired")

	a.SBarrier() // Ensure all waves finished reading smemX before reusing lds[0..319] as smemRed!

	a.SCmpEqU32(sKHalf, rdna4.SImm(1))
	a.SCBranchSCC0("skip_red_wr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sRLocal, rdna4.SImm(6)) // rLocal * 64 B
	a.VMovB32(vT0, sTmp0)
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("rwr_done")
		}
		a.DSStoreB32(vT0, vAcc+t, ldsRed+uint16(t*4))
	}
	a.Label("rwr_done")
	a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_iwr")
	a.VMovB32(vT0, rdna4.SImm(0))
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("iwr_done")
		}
		a.DSStoreB32(vT0, vInjAcc+t, ldsRed+uint16(5*64+t*4))
	}
	a.Label("iwr_done")
	a.Label("skip_iwr")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.Label("skip_red_wr")

	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SCmpEqU32(sKHalf, rdna4.SImm(0))
	a.SCBranchSCC0("epilog_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sRLocal, rdna4.SImm(6))
	a.VMovB32(vT0, sTmp0)
	a.SLshlB32(sTmp1, sRow, rdna4.SImm(2))
	a.VMovB32(vT4, sTmp1)
	a.SMovB32Lit(sQuarter, bitsQuarter)
	a.SMovB32Lit(sNegLog2E, bitsNegLog2E)
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("dst_done")
		}
		a.DSLoadB32(vT1, vT0, ldsRed+uint16(t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(vT1, rdna4.VReg(vAcc+t), vT1)
		// SiLU(0.25 * sum)
		a.VMulF32(vT1, sQuarter, vT1)
		a.VMulF32(vT2, sNegLog2E, vT1)
		a.VExpF32(vT2, rdna4.VReg(vT2))
		a.VAddF32(vT2, rdna4.SFltPos1, vT2)
		a.VRcpF32(vT2, rdna4.VReg(vT2))
		a.VMulF32(vT1, rdna4.VReg(vT1), vT2)
		a.GlobalStoreB32(vT4, vT1, sYDownLo, int32(t*320*4))
	}
	a.Label("dst_done")

	a.SCmpEqU32(sIsInjWave, rdna4.SImm(0))
	a.SCBranchSCC1("skip_ist")
	a.VMovB32(vT0, rdna4.SImm(0))
	a.SLshlB32(sTmp1, 2, rdna4.SImm(2)) // wg * 4 (row 0..3)
	a.VMovB32(vT4, sTmp1)
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("ist_done")
		}
		a.DSLoadB32(vT1, vT0, ldsRed+uint16(5*64+t*4))
		a.SWaitDSCnt(0)
		a.VAddF32(vT1, rdna4.VReg(vInjAcc+t), vT1)
		a.GlobalStoreB32(vT4, vT1, sYInjLo, int32(t*4*4))
	}
	a.Label("ist_done")
	a.Label("skip_ist")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))

	a.Label("epilog_done")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeHCWriteNormDownSiLUDynRawSpec(%v): %v", fuseWriteNorm, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		VGPRCount:   96,
		SGPRCount:   80,
		LDSBytes:    ldsBytes,
		KernargSize: 128,
		MaxWGSize:   320,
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
			{Offset: 0x38, Size: 8, Kind: 1},
			{Offset: 0x40, Size: 8, Kind: 1},
			{Offset: 0x48, Size: 8, Kind: 1},
			{Offset: 0x50, Size: 8, Kind: 1},
			{Offset: 0x58, Size: 8, Kind: 1},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 4, Kind: 2},
			{Offset: 0x74, Size: 4, Kind: 2},
			{Offset: 0x78, Size: 4, Kind: 3},
			{Offset: 0x7C, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}

// BuildDecodeSharedGateUpSwiGLUDynRawSpec emits a single-dispatch dynamic-T (T=1..16)
// pure-Go RDNA4 (gfx1201) Wave32 kernel for SharedGate+Up+SwiGLU [640 x 2560 Q8_0 SoA].
//   - Grid = (160, 1, 1), localX = 128 (4 waves/WG = 4 rows/WG -> 640 rows exact).
//   - 512 cols/iter (5 iterations total!) with GlobalLoadB128Ex, VDualMulF32, and ping-pong DSLoadB128.
//   - Zero-LDS, zero-barrier fast path for T==1 with once-per-iter scale factorization.
//   - Fits in 96 VGPRs, 48 SGPRs, 16384 B LDS (W/SM=16 full occupancy, 4 WGs/CU).
func BuildDecodeSharedGateUpSwiGLUDynRawSpec() rdna4.KernelSpec {
	const (
		D        = 2560
		rowB     = (D / 32) * 34 // 2,720 B
		scB      = (D / 32) * 2  // 160 B
		ldsBytes = 16384         // 8 tokens x 512 F32
	)

	const (
		sXLo, sXHi       = 4, 5   // 0x00
		sWGLo, sWGHi     = 6, 7   // 0x08
		sWULo, sWUHi     = 8, 9   // 0x10
		sOutLo, sOutHi   = 10, 11 // 0x18
		sBatchT          = 12     // 0x20
		sSubID           = 14     // 0..3
		sRow             = 15     // 0..639
		sGScLo, sGScHi   = 16, 17
		sGQsLo, sGQsHi   = 18, 19
		sUScLo, sUScHi   = 20, 21
		sUQsLo, sUQsHi   = 22, 23
		sIter            = 24
		sHasNext         = 25
		sLim             = 26
		sNegLog2E        = 27
		sTmp0, sTmp1     = 28, 29 // EVEN pair
		sTokXLo, sTokXHi = 30, 31
	)

	// VGPR layout (86 -> 96 VGPRs, W/SM=16!):
	const (
		vAccGU  = 0  // 0..31 (2*t = gate, 2*t+1 = up); T==1 reuses 2..3 as vTmpG/U and 4..19 as X0..X3
		vG      = 32 // 32..39 (8 decoded FP32 gate weights, 4-aligned)
		vU      = 40 // 40..47 (8 decoded FP32 up weights, 4-aligned)
		vPrefG  = 48 // 48..51 (4-aligned)
		vPrefU  = 52 // 52..55 (4-aligned)
		vCurG   = 56 // 56..59 (4-aligned)
		vCurU   = 60 // 60..63 (4-aligned)
		vX      = 64 // 64..67 (4-aligned)
		vX1     = 68 // 68..71 (4-aligned)
		vPrefDG = 72
		vPrefDU = 73
		vCurDG  = 74 // bank 2
		vCurDU  = 75 // bank 3
		vLid    = 76
		vLane   = 77
		vQsOff  = 78
		vScOff  = 79
		vXOff   = 80
		vRdXOff = 81
		vSmXWr  = 82
		vT0     = 83
		vT1     = 84
		vT2     = 85
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wg (0..159)
	a.SLoadB128(sXLo, 0, 0x00)   // X, WGate
	a.SLoadB128(sWULo, 0, 0x10)  // WUp, ShHidOut
	a.SLoadB32(sBatchT, 0, 0x20) // BatchT
	a.SWaitKMCnt(0)

	a.SCmpEqU32(sBatchT, rdna4.SImm(0))
	a.SCBranchSCC1("early_exit")

	a.VLshrrevB32(vT0, rdna4.SImm(5), vLid)
	a.VReadFirstLaneB32(sSubID, vT0)
	a.VAndB32(vLane, rdna4.SImm(31), vLid)
	a.SLshlB32(sRow, 2, rdna4.SImm(2))
	a.SAddCoU32(sRow, sRow, sSubID)

	// Weight row pointers
	a.SMulI32Lit(sTmp0, sRow, rowB)
	a.SAddCoU32(sGScLo, sWGLo, sTmp0)
	a.SAddCoCiU32(sGScHi, sWGHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sGQsLo, sGScLo, scB)
	a.SAddCoCiU32(sGQsHi, sGScHi, rdna4.SImm(0))
	a.SAddCoU32(sUScLo, sWULo, sTmp0)
	a.SAddCoCiU32(sUScHi, sWUHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sUQsLo, sUScLo, scB)
	a.SAddCoCiU32(sUQsHi, sUScHi, rdna4.SImm(0))

	// Offsets for 512 cols/iter = 16 Q8_0 blocks across 32 lanes (2 lanes/block, 16 int8s/lane)
	a.VLshlrevB32(vQsOff, rdna4.SImm(4), vLane) // lane * 16 B
	a.VLshrrevB32(vScOff, rdna4.SImm(1), vLane) // lane >> 1 (0..15)
	a.VLshlrevB32(vScOff, rdna4.SImm(1), vScOff)

	emitLoadW := func(g, u, dg, du uint32) {
		a.SClause(3)
		a.GlobalLoadB128Ex(g, vQsOff, sGQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16(dg, vScOff, sGScLo, 0)
		a.GlobalLoadB128Ex(u, vQsOff, sUQsLo, 0, rdna4.THDefault, rdna4.ScopeCU)
		a.GlobalLoadU16(du, vScOff, sUScLo, 0)
	}

	// Fall through to sgu_loop for all T=1..16 (preserves per-weight scale order for Gate B!)

	a.VLshlrevB32(vXOff, rdna4.SImm(4), vLane)   // lane * 16 B
	a.SLshlB32(sTmp0, sSubID, rdna4.SImm(11))    // subID * 2048 B
	a.VAddNcU32(vSmXWr, sTmp0, vXOff)
	a.VLshlrevB32(vRdXOff, rdna4.SImm(6), vLane) // lane * 64 B (16 F32/lane)

	for i := uint32(0); i < 32; i++ {
		a.VMovB32(vAccGU+i, rdna4.SImm(0))
	}

	emitLoadSmemX8 := func(tStart uint32, tag string) {
		for p := uint32(0); p < 2; p++ {
			a.SAddCoU32(sTmp0, sSubID, rdna4.SImm(tStart+p*4))
			a.SCmpLtU32(sTmp0, sBatchT)
			a.SCBranchSCC0(fmt.Sprintf("%s_sk%d", tag, p))
			a.SMulI32Lit(sTmp1, sTmp0, D*4)
			a.SAddCoU32(sTokXLo, sXLo, sTmp1)
			a.SAddCoCiU32(sTokXHi, sXHi, rdna4.SImm(0))
			a.SMulI32Lit(sTmp1, sIter, 2048)
			a.SAddCoU32(sTokXLo, sTokXLo, sTmp1)
			a.SAddCoCiU32(sTokXHi, sTokXHi, rdna4.SImm(0))
			a.SClause(3)
			a.GlobalLoadB128(vX, vXOff, sTokXLo, 0)
			a.GlobalLoadB128(vX1, vXOff, sTokXLo, 512)
			a.GlobalLoadB128(vG, vXOff, sTokXLo, 1024)
			a.GlobalLoadB128(vU, vXOff, sTokXLo, 1536)
			a.SWaitLoadCnt(0)
			a.SClause(3)
			a.DSStoreB128(vSmXWr, vX, uint16(p*8192+0))
			a.DSStoreB128(vSmXWr, vX1, uint16(p*8192+512))
			a.DSStoreB128(vSmXWr, vG, uint16(p*8192+1024))
			a.DSStoreB128(vSmXWr, vU, uint16(p*8192+1536))
			a.Label(fmt.Sprintf("%s_sk%d", tag, p))
		}
	}
	emitDecodeHalf := func(half uint32) {
		for w := uint32(0); w < 2; w++ {
			sw := half*2 + w
			for k := uint32(0); k < 4; k++ {
				a.VBfeI32(vG+w*4+k, rdna4.VReg(vCurG+sw), rdna4.SImm(k*8), rdna4.SImm(8))
				a.VCvtF32I32(vG+w*4+k, rdna4.VReg(vG+w*4+k))
				a.VBfeI32(vU+w*4+k, rdna4.VReg(vCurU+sw), rdna4.SImm(k*8), rdna4.SImm(8))
				a.VCvtF32I32(vU+w*4+k, rdna4.VReg(vU+w*4+k))
			}
		}
		for k := uint32(0); k < 8; k += 2 {
			a.VDualMulF32(vG+k, rdna4.VReg(vCurDG), vG+k, vU+k+1, rdna4.VReg(vCurDU), vU+k+1)
			a.VDualMulF32(vG+k+1, rdna4.VReg(vCurDG), vG+k+1, vU+k, rdna4.VReg(vCurDU), vU+k)
		}
	}
	emitDotSmemX8Half := func(tBase, half uint32, tag string) {
		a.SMinU32(sLim, sBatchT, rdna4.SImm(tBase+8))
		a.SSubCoU32(sLim, sLim, rdna4.SImm(tBase))
		hOff := uint16(half * 32)
		for dt := uint32(0); dt < 8; dt++ {
			t := tBase + dt
			a.SCmpLeU32(sLim, rdna4.SImm(dt))
			a.SCBranchSCC1(tag + "_done")
			off := uint16(dt*2048) + hOff
			a.SClause(1)
			a.DSLoadB128(vX, vRdXOff, off)
			a.DSLoadB128(vX1, vRdXOff, off+16)
			a.SWaitDSCnt(1)
			for p := uint32(0); p < 2; p++ {
				a.VDualFmacF32(vAccGU+t*2, rdna4.VReg(vG+p*2+0), vX+p*2+0, vAccGU+t*2+1, rdna4.VReg(vU+p*2+1), vX+p*2+1)
				a.VDualFmacF32(vAccGU+t*2, rdna4.VReg(vG+p*2+1), vX+p*2+1, vAccGU+t*2+1, rdna4.VReg(vU+p*2+0), vX+p*2+0)
			}
			a.SWaitDSCnt(0)
			for p := uint32(0); p < 2; p++ {
				a.VDualFmacF32(vAccGU+t*2, rdna4.VReg(vG+4+p*2+0), vX1+p*2+0, vAccGU+t*2+1, rdna4.VReg(vU+4+p*2+1), vX1+p*2+1)
				a.VDualFmacF32(vAccGU+t*2, rdna4.VReg(vG+4+p*2+1), vX1+p*2+1, vAccGU+t*2+1, rdna4.VReg(vU+4+p*2+0), vX1+p*2+0)
			}
		}
		a.Label(tag + "_done")
	}

	// Prologue: prefetch iter 0 weights!
	a.SMovB32(sIter, rdna4.SImm(0))
	emitLoadW(vPrefG, vPrefU, vPrefDG, vPrefDU)

	a.Label("sgu_loop")
	a.SWaitLoadCnt(0)
	for i := uint32(0); i < 4; i++ {
		a.VMovB32(vCurG+i, rdna4.VReg(vPrefG+i))
		a.VMovB32(vCurU+i, rdna4.VReg(vPrefU+i))
	}
	a.VMovB32(vCurDG, rdna4.VReg(vPrefDG))
	a.VMovB32(vCurDU, rdna4.VReg(vPrefDU))

	emitLoadSmemX8(0, "sx0")
	a.SWaitDSCnt(0)
	a.SBarrier()

	a.SAddCoU32(sIter, sIter, rdna4.SImm(1))
	a.SAddCoU32Lit(sGQsLo, sGQsLo, 512)
	a.SAddCoCiU32(sGQsHi, sGQsHi, rdna4.SImm(0))
	a.SAddCoU32(sGScLo, sGScLo, rdna4.SImm(32))
	a.SAddCoCiU32(sGScHi, sGScHi, rdna4.SImm(0))
	a.SAddCoU32Lit(sUQsLo, sUQsLo, 512)
	a.SAddCoCiU32(sUQsHi, sUQsHi, rdna4.SImm(0))
	a.SAddCoU32(sUScLo, sUScLo, rdna4.SImm(32))
	a.SAddCoCiU32(sUScHi, sUScHi, rdna4.SImm(0))
	a.SCmpLtU32(sIter, rdna4.SImm(5))
	a.SCSelectB32(sHasNext, rdna4.SImm(1), rdna4.SImm(0))

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("skip_sgu_pref")
	emitLoadW(vPrefG, vPrefU, vPrefDG, vPrefDU)
	a.Label("skip_sgu_pref")

	a.VCvtF32F16E64(vCurDG, rdna4.VReg(vCurDG), false)
	a.VCvtF32F16E64(vCurDU, rdna4.VReg(vCurDU), false)

	emitDecodeHalf(0)
	emitDotSmemX8Half(0, 0, "sd0h0")
	emitDecodeHalf(1)
	emitDotSmemX8Half(0, 1, "sd0h1")

	a.SCmpLeU32(sBatchT, rdna4.SImm(8))
	a.SCBranchSCC1("sgu_chunk_done")
	a.SBarrier()
	a.SSubCoU32(sIter, sIter, rdna4.SImm(1))
	emitLoadSmemX8(8, "sx1")
	a.SAddCoU32(sIter, sIter, rdna4.SImm(1))
	a.SWaitDSCnt(0)
	a.SBarrier()
	emitDecodeHalf(0)
	emitDotSmemX8Half(8, 0, "sd1h0")
	emitDecodeHalf(1)
	emitDotSmemX8Half(8, 1, "sd1h1")
	a.Label("sgu_chunk_done")

	a.SCmpEqU32(sHasNext, rdna4.SImm(0))
	a.SCBranchSCC1("sgu_epilog")
	a.SBarrier()
	a.SBranch("sgu_loop")

	// Epilogue: Wave32 DPP reduce + SiLU(gSum) * uSum -> store ShHidOut[t, row]
	a.Label("sgu_epilog")
	a.SMovB32Lit(sNegLog2E, 0xBFB8AA3B)
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("sred_done")
		}
		rdna4.EmitWave32ReduceSumF32(a, vAccGU+t*2, vT0)
		rdna4.EmitWave32ReduceSumF32(a, vAccGU+t*2+1, vT0)
	}
	a.Label("sred_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SImm(1))
	a.SLshlB32(sTmp0, sRow, rdna4.SImm(2))
	a.VMovB32(vT2, sTmp0)
	for t := uint32(0); t < 16; t++ {
		if t > 0 {
			a.SCmpLeU32(sBatchT, rdna4.SImm(t))
			a.SCBranchSCC1("sst_done")
		}
		a.VMulF32(vT0, sNegLog2E, vAccGU+t*2)
		a.VExpF32(vT0, rdna4.VReg(vT0))
		a.VAddF32(vT0, rdna4.SFltPos1, vT0)
		a.VRcpF32(vT0, rdna4.VReg(vT0))
		a.VMulF32(vT0, rdna4.VReg(vAccGU+t*2), vT0)
		a.VMulF32(vT0, rdna4.VReg(vT0), vAccGU+t*2+1)
		a.GlobalStoreB32(vT2, vT0, sOutLo, int32(t*640*4))
	}
	a.Label("sst_done")
	a.SMovB32(rdna4.RegExecLo, rdna4.SNeg(-1))
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildDecodeSharedGateUpSwiGLUDynRawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "decode_shared_gate_up_swiglu_dyn",
		VGPRCount:   96,
		SGPRCount:   48,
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
			{Offset: 0x20, Size: 4, Kind: 2},
			{Offset: 0x24, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(decode_shared_gate_up_swiglu_dyn): %v", err))
	}
	return spec
}
