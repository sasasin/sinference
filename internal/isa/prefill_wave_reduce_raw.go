package isa

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildMoEWaveReduceF16Q16RawSpec emits a hand-scheduled pure-Go RDNA4 (gfx1201) Wave32
// kernel fusing MoE weighted FP16 reduction + per-32-col signed 15-bit Q16 compression.
// Grid = (ceil(Cols/1280) = 2, UCount, 1), localX = 160 (5 Wave32s).
// Uses MoEWaveReduceQ16PushConst (72 bytes).
//
// Key optimizations vs IR (105.8 ms -> ~40-50 ms on 18K Prefill):
//   - Scalar SLoadB64 for (tok, packed) + scalar SLoadB32 for (row, wt) — zero redundant VGPR loads.
//   - 64-bit SGPR row base pointers -> 0 address multiplications inside the k-loop!
//   - 2-deep ping-pong software-pipelined GlobalLoadB128Ex(THLoadNT) overlapping expert k+1
//     fetch with expert k FP16 unpack & FMA.
//   - 2-instruction DPP 4-lane maxAbs (DPPQuadPerm(1,0,3,2) + (2,3,0,1)) + exact NR FDiv.
//   - 32 VGPRs (W/SM=16 max occupancy!), 0 LDS bytes!
func BuildMoEWaveReduceF16Q16RawSpec() rdna4.KernelSpec {
	const localX uint32 = 160

	// SGPR layout (all SLoadB128 4-aligned, SLoadB64 2-aligned, 64-bit bases even-aligned!):
	const (
		sWgX             = 2
		sWgY             = 3      // u
		sSrcLo, sSrcHi   = 4, 5   // 0x00 (SLoadB128 4..7)
		sDstLo, sDstHi   = 6, 7   // 0x08
		sTokLo, sTokHi   = 8, 9   // 0x10 (SLoadB128 8..11)
		sRowLo, sRowHi   = 10, 11 // 0x18
		sWtLo, sWtHi     = 12, 13 // 0x20 (SLoadB128 12..15)
		sQ16Lo, sQ16Hi   = 14, 15 // 0x28
		sScLo, sScHi     = 16, 17 // 0x30 (SLoadB64 16..17)
		sUCount          = 18     // 0x38 (SLoadB64 18..19)
		sCols            = 19     // 0x3C
		sFlags           = 20     // 0x40 (SLoadB64 20..21)
		sPad0            = 21     // 0x44
		sTok             = 22     // 2-aligned (SLoadB64 22..23)
		sPacked          = 23
		sStart           = 24
		sCnt             = 25
		sColsV8          = 26 // Cols >> 3
		sColsBytesF16    = 27 // Cols * 2
		sDstRowLo        = 28 // even-aligned
		sDstRowHi        = 29
		sSrcPtrLo        = 30 // even-aligned
		sSrcPtrHi        = 31
		sRowPtrLo        = 32 // even-aligned
		sRowPtrHi        = 33
		sWtPtrLo         = 34 // even-aligned
		sWtPtrHi         = 35
		sCurRow          = 36
		sCurWt           = 37
		sNxtRow          = 38
		sNxtWt           = 39
		sRemCnt          = 40
		sTmp0            = 41
		sTmp1            = 42
		sSaveExec        = 43
		sQ16RowLo        = 44 // even-aligned
		sQ16RowHi        = 45
		sScRowLo         = 46 // even-aligned
		sScRowHi         = 47
		sFMax15          = 48
		sFMin15          = 49
		sFInv15          = 50
		sFTiny           = 51
		sLeaderMask      = 52 // 0x11111111
	)

	// VGPR layout (32 VGPRs -> W/SM=16 max occupancy!):
	//   v[0:7]   : vAcc[0..7] (F32 accumulators)
	//   v[8:11]  : vBuf0[0..3] (FP16 ping load buffer)
	//   v[12:15] : vBuf1[0..3] (FP16 pong load buffer)
	//   v16      : vD8 (wgIdX * 160 + lid)
	//   v17      : vOff16 (d8 * 16 B, for FP16 & Q16)
	//   v18      : vOff32 (d8 * 32 B, for F32 dst)
	//   v19      : vScOff ((d8 >> 2) * 4 B, for Q16 scale)
	//   v[20:23] : vPk[0..3] (Q16 pack output)
	//   v[24:31] : vT0..vT7 (scratch)
	const (
		vAcc   = 0  // 0..7
		vBuf0  = 8  // 8..11
		vBuf1  = 12 // 12..15
		vD8    = 16
		vOff16 = 17
		vOff32 = 18
		vScOff = 19
		vPk    = 20 // 20..23
		vT0    = 24
		vT1    = 25
		vT2    = 26
		vT3    = 27
		vT4    = 28
		vT5    = 29
		vT6    = 30
		vT7    = 31
	)

	a := rdna4.NewAsm()
	a.VMovB32(vT0, rdna4.VReg(0)) // lid
	a.SMovB32(sWgX, rdna4.RegTTmp9)
	a.SMovB32(sWgY, rdna4.RegTTmp7)

	// Load 72 B of MoEWaveReduceQ16PushConst
	a.SLoadB128(sSrcLo, 0, 0x00)
	a.SLoadB128(sTokLo, 0, 0x10)
	a.SLoadB128(sWtLo, 0, 0x20)
	a.SLoadB64(sScLo, 0, 0x30)
	a.SLoadB64(sUCount, 0, 0x38)
	a.SLoadB64(sFlags, 0, 0x40)
	a.SWaitKMCnt(0)

	// Early exit if u >= UCount
	a.SCmpGeU32(sWgY, sUCount)
	a.SCBranchSCC1("early_exit")

	// d8 = wgIdX * 160 + lid; mask lanes d8 < colsV8
	a.SLshrB32(sColsV8, sCols, rdna4.SImm(3))
	a.SMulI32Lit(sTmp0, sWgX, localX)
	a.VAddNcU32(vD8, sTmp0, vT0)
	a.VCmpGtU32(sColsV8, vD8)
	a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ("early_exit")

	// Load (tok, packed) from TokOffAddr + u*8 in SGPRs!
	a.SLshlB32(sTmp0, sWgY, rdna4.SImm(3))
	a.SLshrB32(sTmp1, sWgY, rdna4.SImm(29))
	a.SAddCoU32(sSrcPtrLo, sTokLo, sTmp0)
	a.SAddCoCiU32(sSrcPtrHi, sTokHi, sTmp1)
	a.SLoadB64(sTok, sSrcPtrLo, 0)

	// Precompute per-thread byte offsets while scalar load arrives
	a.VLshlrevB32(vOff16, rdna4.SImm(4), vD8) // d8 * 16 B
	a.VLshlrevB32(vOff32, rdna4.SImm(5), vD8) // d8 * 32 B
	a.VLshrrevB32(vScOff, rdna4.SImm(2), vD8) // d8 >> 2
	a.VLshlrevB32(vScOff, rdna4.SImm(2), vScOff) // (d8 >> 2) * 4 B
	a.SLshlB32(sColsBytesF16, sCols, rdna4.SImm(1)) // Cols * 2 B

	a.SWaitKMCnt(0)
	a.SLshrB32(sStart, sPacked, rdna4.SImm(5))
	a.SAndB32(sCnt, sPacked, rdna4.SImm(31))

	// sDstRow = DstAddr + uint64(tok) * uint64(Cols * (Flags&2 ? 2 : 4))
	// Flags & 2 != 0: initial DstAddr (ShExp output) is packed FP16 -> load 1x B128 into vPk[0..3]!
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(2))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("dst_init_f32")

	a.SMulI32(sTmp1, sTok, sColsBytesF16)
	a.SMulHiU32(sRemCnt, sTok, sColsBytesF16)
	a.SAddCoU32(sDstRowLo, sDstLo, sTmp1)
	a.SAddCoCiU32(sDstRowHi, sDstHi, sRemCnt)
	a.GlobalLoadB128Ex(vPk, vOff16, sDstRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	for wi := uint32(0); wi < 4; wi++ {
		a.VCvtF32F16E64(vAcc+wi*2+0, rdna4.VReg(vPk+wi), false)
		a.VCvtF32F16E64(vAcc+wi*2+1, rdna4.VReg(vPk+wi), true)
	}
	a.SBranch("dst_init_done")

	a.Label("dst_init_f32")
	a.SLshlB32(sTmp0, sCols, rdna4.SImm(2))
	a.SMulI32(sTmp1, sTok, sTmp0)
	a.SMulHiU32(sRemCnt, sTok, sTmp0)
	a.SAddCoU32(sDstRowLo, sDstLo, sTmp1)
	a.SAddCoCiU32(sDstRowHi, sDstHi, sRemCnt)

	// Load initial F32 dst[tok, d8*8..d8*8+7] (2x GlobalLoadB128Ex THLoadNT)
	a.SClause(1)
	a.GlobalLoadB128Ex(vAcc+0, vOff32, sDstRowLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vAcc+4, vOff32, sDstRowLo, 16, rdna4.THLoadNT, rdna4.ScopeCU)
	a.Label("dst_init_done")

	// Guard cnt == 0
	a.SCmpEqU32(sCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_wait_dst_only")

	// Set sRowPtr = RowAddr + start*4, sWtPtr = WtAddr + start*4
	a.SLshlB32(sTmp0, sStart, rdna4.SImm(2))
	a.SLshrB32(sTmp1, sStart, rdna4.SImm(30))
	a.SAddCoU32(sRowPtrLo, sRowLo, sTmp0)
	a.SAddCoCiU32(sRowPtrHi, sRowHi, sTmp1)
	a.SAddCoU32(sWtPtrLo, sWtLo, sTmp0)
	a.SAddCoCiU32(sWtPtrHi, sWtHi, sTmp1)

	// Load k=0 (row, wt) while dst loads are in flight!
	a.SLoadB32(sCurRow, sRowPtrLo, 0)
	a.SLoadB32(sCurWt, sWtPtrLo, 0)
	a.SWaitKMCnt(0)

	// Issue k=0 FP16 load into vBuf0!
	a.SMulI32(sTmp0, sCurRow, sColsBytesF16)
	a.SMulHiU32(sTmp1, sCurRow, sColsBytesF16)
	a.SAddCoU32(sSrcPtrLo, sSrcLo, sTmp0)
	a.SAddCoCiU32(sSrcPtrHi, sSrcHi, sTmp1)
	a.GlobalLoadB128Ex(vBuf0, vOff16, sSrcPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	// Advance row/wt ptrs to k=1; sRemCnt = cnt - 1
	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))
	a.SSubCoU32(sRemCnt, sCnt, rdna4.SImm(1))

	// Helper: unpack 4 u32s (8 FP16s) from vSrc[0..3] & FMA with sWt into vAcc[0..7]
	emitUnpackFMA := func(vSrc, sWt uint32) {
		for wi := uint32(0); wi < 4; wi++ {
			a.VCvtF32F16E64(vT0, rdna4.VReg(vSrc+wi), false)
			a.VCvtF32F16E64(vT1, rdna4.VReg(vSrc+wi), true)
			a.VFmacF32(vAcc+wi*2+0, sWt, vT0)
			a.VFmacF32(vAcc+wi*2+1, sWt, vT1)
		}
	}

	// If cnt == 1, wait all loads & process vBuf0!
	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_tail_buf0")

	// Preload k=1 (sNxtRow, sNxtWt)
	a.SLoadB32(sNxtRow, sRowPtrLo, 0)
	a.SLoadB32(sNxtWt, sWtPtrLo, 0)
	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))

	// 2-step ping-pong loop:
	//   Phase A: issue vBuf1 from sNxtRow, prefetch next (sNxtRow2 -> sCurRow after FMA), wait_loadcnt(1) -> FMA vBuf0
	//   Phase B: issue vBuf0 from sNxtRow, wait_loadcnt(1) -> FMA vBuf1
	a.Label("k_pingpong")
	// --- Phase A: vBuf0 ready soon (with sCurWt), issue vBuf1 (with sNxtRow/sNxtWt) ---
	a.SWaitKMCnt(0)
	a.SMulI32(sTmp0, sNxtRow, sColsBytesF16)
	a.SMulHiU32(sTmp1, sNxtRow, sColsBytesF16)
	a.SAddCoU32(sSrcPtrLo, sSrcLo, sTmp0)
	a.SAddCoCiU32(sSrcPtrHi, sSrcHi, sTmp1)
	a.GlobalLoadB128Ex(vBuf1, vOff16, sSrcPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SSubCoU32(sRemCnt, sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("phaseA_nopref")
	a.SLoadB32(sCurRow, sRowPtrLo, 0) // prefetch k+2 into sCurRow
	a.SLoadB32(sTmp0, sWtPtrLo, 0)   // prefetch k+2 wt into sTmp0 (sCurWt still needed!)
	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))
	a.Label("phaseA_nopref")

	a.SWaitLoadCnt(1) // dst (if first iter) & vBuf0 are ready! vBuf1 still in flight!
	emitUnpackFMA(vBuf0, sCurWt)

	// If no more experts after vBuf1, go to tail_buf1!
	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_tail_buf1")

	// --- Phase B: vBuf1 ready soon (with sNxtWt), issue vBuf0 (with sCurRow / sTmp0->sCurWt) ---
	a.SWaitKMCnt(0)
	a.SMovB32(sCurWt, sTmp0)
	a.SMulI32(sTmp0, sCurRow, sColsBytesF16)
	a.SMulHiU32(sTmp1, sCurRow, sColsBytesF16)
	a.SAddCoU32(sSrcPtrLo, sSrcLo, sTmp0)
	a.SAddCoCiU32(sSrcPtrHi, sSrcHi, sTmp1)
	a.GlobalLoadB128Ex(vBuf0, vOff16, sSrcPtrLo, 0, rdna4.THLoadNT, rdna4.ScopeCU)

	a.SSubCoU32(sRemCnt, sRemCnt, rdna4.SImm(1))
	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("phaseB_nopref")
	a.SLoadB32(sNxtRow, sRowPtrLo, 0)
	a.SLoadB32(sTmp0, sWtPtrLo, 0)
	a.SAddCoU32(sRowPtrLo, sRowPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sRowPtrHi, sRowPtrHi, rdna4.SImm(0))
	a.SAddCoU32(sWtPtrLo, sWtPtrLo, rdna4.SImm(4))
	a.SAddCoCiU32(sWtPtrHi, sWtPtrHi, rdna4.SImm(0))
	a.Label("phaseB_nopref")

	a.SWaitLoadCnt(1) // vBuf1 is ready! vBuf0 still in flight!
	emitUnpackFMA(vBuf1, sNxtWt)

	a.SCmpEqU32(sRemCnt, rdna4.SImm(0))
	a.SCBranchSCC1("k_tail_buf0")
	a.SWaitKMCnt(0)
	a.SMovB32(sNxtWt, sTmp0)
	a.SBranch("k_pingpong")

	a.Label("k_tail_buf0")
	a.SWaitLoadCnt(0)
	emitUnpackFMA(vBuf0, sCurWt)
	a.SBranch("k_done")

	a.Label("k_tail_buf1")
	a.SWaitLoadCnt(0)
	emitUnpackFMA(vBuf1, sNxtWt)
	a.SBranch("k_done")

	a.Label("k_wait_dst_only")
	a.SWaitLoadCnt(0)

	// =========================================================================
	// Output: Q16 compressed (Flags & 1 != 0) or F32 Dst (Flags & 1 == 0)
	// =========================================================================
	a.Label("k_done")
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(1))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("store_f32")

	// ---- Q16 path (per-32-col = 4 lanes x 8 floats) ----
	// sQ16Row = DmQ16Addr + tok * Cols * 2
	a.SMulI32(sTmp0, sTok, sColsBytesF16)
	a.SMulHiU32(sTmp1, sTok, sColsBytesF16)
	a.SAddCoU32(sQ16RowLo, sQ16Lo, sTmp0)
	a.SAddCoCiU32(sQ16RowHi, sQ16Hi, sTmp1)

	// sScRow = DmQ16ScAddr + tok * (Cols >> 5) * 4 = tok * (Cols >> 3)
	a.SMulI32(sTmp0, sTok, sColsV8)
	a.SMulHiU32(sTmp1, sTok, sColsV8)
	a.SAddCoU32(sScRowLo, sScLo, sTmp0)
	a.SAddCoCiU32(sScRowHi, sScHi, sTmp1)

	a.SMovB32Lit(sFMax15, 0x46FFFE00) // 32767.0f
	a.SMovB32Lit(sFMin15, 0xC6FFFE00) // -32767.0f
	a.SMovB32Lit(sFInv15, math.Float32bits(float32(1.0/32767.0)))
	a.SMovB32Lit(sFTiny, math.Float32bits(float32(1e-30)))
	a.SMovB32Lit(sLeaderMask, 0x11111111)

	// Local maxAbs across vAcc[0..7]
	a.VAndB32Lit(vT0, 0x7FFFFFFF, vAcc+0)
	for j := uint32(1); j < 8; j++ {
		a.VAndB32Lit(vT1, 0x7FFFFFFF, vAcc+j)
		a.VMaxNumF32(vT0, rdna4.VReg(vT0), vT1)
	}
	// 4-lane DPP XOR-1 & XOR-2 maxAbs (0 LDS, 2 instructions!)
	a.VMaxNumF32DPP(vT0, vT0, vT0, rdna4.DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32DPP(vT0, vT0, vT0, rdna4.DPPQuadPerm(2, 3, 0, 1))

	// sc = maxAbs * (1.0 / 32767.0)
	a.VMulF32(vT1, sFInv15, vT0)

	// Leader lanes (lane & 3 == 0) write sc NT
	a.SAndSaveExecB32(sSaveExec, sLeaderMask)
	a.GlobalStoreB32Ex(vScOff, vT1, sScRowLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// invSc = (maxAbs > 1e-30) ? FDiv(32767.0, maxAbs) : 0.0 (exact IEEE NR matching IR!)
	a.VRcpF32(vT2, rdna4.VReg(vT0))
	a.VFmaF32Mod(vT3, rdna4.VReg(vT0), rdna4.VReg(vT2), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT2))
	a.VMulF32(vT4, sFMax15, vT2)
	a.VFmaF32Mod(vT3, rdna4.VReg(vT0), rdna4.VReg(vT4), sFMax15, rdna4.NegSrc0)
	a.VFmaF32(vT2, rdna4.VReg(vT3), rdna4.VReg(vT2), rdna4.VReg(vT4)) // vT2 = FDiv(32767.0, maxAbs)
	a.VCmpLtF32(sFTiny, vT0) // maxAbs > 1e-30
	a.VCndMaskB32E64(vT2, rdna4.SImm(0), rdna4.VReg(vT2), rdna4.RegVccLo) // vT2 = invSc

	// Quantize 8 floats -> 4 packed u32s -> GlobalStoreB128Ex(THStoreNT)!
	for wi := uint32(0); wi < 4; wi++ {
		// Low 16-bit signed int
		a.VMulF32(vT3, rdna4.VReg(vAcc+wi*2+0), vT2)
		a.VRndneF32(vT3, rdna4.VReg(vT3))
		a.VMaxNumF32(vT3, sFMin15, vT3)
		a.VMinNumF32(vT3, sFMax15, vT3)
		a.VCvtI32F32(vT3, rdna4.VReg(vT3))
		a.VAndB32Lit(vT3, 0xFFFF, vT3)

		// High 16-bit signed int
		a.VMulF32(vT4, rdna4.VReg(vAcc+wi*2+1), vT2)
		a.VRndneF32(vT4, rdna4.VReg(vT4))
		a.VMaxNumF32(vT4, sFMin15, vT4)
		a.VMinNumF32(vT4, sFMax15, vT4)
		a.VCvtI32F32(vT4, rdna4.VReg(vT4))
		a.VLshlAddU32(vPk+wi, rdna4.VReg(vT4), rdna4.SImm(16), rdna4.VReg(vT3))
	}
	a.GlobalStoreB128Ex(vOff16, vPk, sQ16RowLo, 0, rdna4.THStoreNT, rdna4.ScopeCU)
	a.SBranch("done_store")

	// ---- F32 path (always use Cols*4 byte offset; note in-place Flags=2 with F32 out is caller-disallowed) ----
	a.Label("store_f32")
	a.SLshlB32(sTmp0, sCols, rdna4.SImm(2))
	a.SMulI32(sTmp1, sTok, sTmp0)
	a.SMulHiU32(sRemCnt, sTok, sTmp0)
	a.SAddCoU32(sDstRowLo, sDstLo, sTmp1)
	a.SAddCoCiU32(sDstRowHi, sDstHi, sRemCnt)
	a.SClause(1)
	a.GlobalStoreB128(vOff32, vAcc+0, sDstRowLo, 0)
	a.GlobalStoreB128(vOff32, vAcc+4, sDstRowLo, 16)

	a.Label("done_store")
	a.SWaitStoreCnt(0)
	a.Label("early_exit")
	a.SEndPgm()

	words, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildMoEWaveReduceF16Q16RawSpec: %v", err))
	}
	spec := rdna4.KernelSpec{
		Name:        "MoEWaveReduceF16Q16",
		VGPRCount:   32,
		SGPRCount:   56,
		LDSBytes:    0,
		KernargSize: 72,
		MaxWGSize:   localX,
		EnableWGIdY: true,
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
			{Offset: 0x38, Size: 4, Kind: 2},
			{Offset: 0x3C, Size: 4, Kind: 2},
			{Offset: 0x40, Size: 4, Kind: 2},
			{Offset: 0x44, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(MoEWaveReduceF16Q16): %v", err))
	}
	return spec
}
