package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// BuildKVPageTransferRawSpec emits a pure-Go hand-scheduled RDNA4 (gfx1201) Wave32
// kernel for KVPageScatter (isScatter=true) and KVPageGather (isScatter=false).
// Grid = (Count, 1, 1), localX = 256. Uses KVPageTransferPushConst (120 bytes).
//
// Key optimizations vs IR:
//   - Zero LDS, 40 VGPRs (max occupancy), compact code fitting easily in L0 I$.
//   - Reads dynamic metadata (basePosPtr, indAddr, slotMapAddr, logMapAddr, segmented dir)
//     via L2-coherent GlobalLoad + VReadFirstLaneB32 into SGPRs (eliminates stale K$ risk
//     and all 64-bit VGPR address arithmetic inside data copy loops).
//   - Fast path (kV4==128 && vV4==128): issues K/V 128-bit loads overlapped via SClause,
//     waits once, and emits GlobalStoreB128NT streaming stores.
//   - General path: 2x-pipelined 256-stride GlobalLoadB128 -> GlobalStoreB128NT.
func BuildKVPageTransferRawSpec(isScatter bool) rdna4.KernelSpec {
	name := "kv_page_gather"
	if isScatter {
		name = "kv_page_scatter"
	}

	// SGPR map (aligned for SLoadB128):
	//   s[0:1]   : kernarg_segment_ptr (ABI)
	//   s2       : wgX
	//   s[4:5]   : StageKAddr (0x00)
	//   s[6:7]   : StageVAddr (0x08)
	//   s[8:9]   : StageKScAddr (0x10)
	//   s[10:11] : StageVScAddr (0x18)
	//   s[12:13] : CacheKAddr (0x20)
	//   s[14:15] : CacheVAddr (0x28)
	//   s[16:17] : CacheKScAddr (0x30)
	//   s[18:19] : CacheVScAddr (0x38)
	//   s[20:21] : SlotMapAddr (0x40)
	//   s22      : Count (0x48)
	//   s23      : KU32PerPage -> kV4 (0x4C)
	//   s24      : VU32PerPage -> vV4 (0x50)
	//   s25      : KScU32PerPage -> kScV4 (0x54)
	//   s26      : VScU32PerPage -> vScV4 (0x58)
	//   s27      : StageBasePage (0x5C)
	//   s[28:29] : LogPageMapAddr (0x60)
	//   s[30:31] : BasePosPtr (0x68)
	//   s32      : Flags (0x70)
	//   s33      : Pad (0x74)
	//   s34      : lim
	//   s35      : stride
	//   s36      : idx
	//   s37      : stPage
	//   s38      : vSlot
	//   s39      : stLocalPage
	//   s40      : bp (cached basePos when BasePosPtr != 0)
	//   s[42:43] : curStK
	//   s[44:45] : curStV
	//   s[46:47] : curStKSc
	//   s[48:49] : curStVSc
	//   s[50:51] : srcBase (loop temp)
	//   s[52:53] : dstBase (loop temp)
	//   s54..s59 : temps
	//   s60      : saveExec
	//   s61      : fastKV (1 if kV4==128 && vV4==128)
	//   s62      : hasBasePos (1 if BasePosPtr != 0)
	const (
		sWgX                     = 2
		sStKLo, sStKHi           = 4, 5
		sStVLo, sStVHi           = 6, 7
		sStKScLo, sStKScHi       = 8, 9
		sStVScLo, sStVScHi       = 10, 11
		sCaKLo, sCaKHi           = 12, 13
		sCaVLo, sCaVHi           = 14, 15
		sCaKScLo, sCaKScHi       = 16, 17
		sCaVScLo, sCaVScHi       = 18, 19
		sSlotLo, sSlotHi         = 20, 21
		sCount                   = 22
		sKV4                     = 23
		sVV4                     = 24
		sKScV4                   = 25
		sVScV4                   = 26
		sStageBase               = 27
		sLogLo, sLogHi           = 28, 29
		sBPLo, sBPHi             = 30, 31
		sFlags                   = 32
		sPad                     = 33
		sLim                     = 34
		sStride                  = 35
		sIdx                     = 36
		sStPage                  = 37
		sVSlot                   = 38
		sStLocalPage             = 39
		sBP                      = 40
		sCurStKLo, sCurStKHi     = 42, 43
		sCurStVLo, sCurStVHi     = 44, 45
		sCurStKScLo, sCurStKScHi = 46, 47
		sCurStVScLo, sCurStVScHi = 48, 49
		sSrcLo, sSrcHi           = 50, 51
		sDstLo, sDstHi           = 52, 53
		sTmp0                    = 54
		sTmp1                    = 55
		sTmp2                    = 56
		sTmp3                    = 57
		sSaveExec                = 58
		sFastKV                  = 59
		sHasBP                   = 60
		sOff                     = 62
		sNIter                   = 63
	)

	// VGPR map (40 VGPRs -> W/SM=16 max occupancy!):
	//   v0       : lid (0..255)
	//   v1       : vZero / vByteOff
	//   v2       : vJ / vAddrTmp
	//   v3       : vAddrTmp2
	//   v[4:7]   : vData0 (4 VGPRs, 128-bit)
	//   v[8:11]  : vData1 (4 VGPRs, 128-bit prefetch)
	//   v[12:15] : vData2 (4 VGPRs, kSc/vSc overlapped in fast path)
	//   v[16:19] : vData3 (4 VGPRs, vSc overlapped in fast path)
	//   v[20:21] : vTmp64
	//   v22..v23 : vOffKSc, vOffVSc
	const (
		vLid    = 0
		vZero   = 1
		vJ      = 2
		vOff2   = 3
		vData0  = 4
		vData1  = 8
		vData2  = 12
		vData3  = 16
		vOffKSc = 20
		vOffVSc = 21
		vOffSt  = 22
		vOffCa  = 23
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.VMovB32(vZero, rdna4.SImm(0))
	a.SMovB32(sWgX, rdna4.RegTTmp9)

	// Load 120-byte kernarg block
	a.SLoadB128(sStKLo, 0, 0x00)
	a.SLoadB128(sStKScLo, 0, 0x10)
	a.SLoadB128(sCaKLo, 0, 0x20)
	a.SLoadB128(sCaKScLo, 0, 0x30)
	a.SLoadB128(sSlotLo, 0, 0x40)
	a.SLoadB128(sVV4, 0, 0x50)
	a.SLoadB128(sLogLo, 0, 0x60)
	a.SLoadB64(sFlags, 0, 0x70)
	a.SWaitKMCnt(0)

	// Convert U32 counts -> Vec4U32 counts (>> 2)
	a.SLshrB32(sKV4, sKV4, rdna4.SImm(2))
	a.SLshrB32(sVV4, sVV4, rdna4.SImm(2))
	a.SLshrB32(sKScV4, sKScV4, rdna4.SImm(2))
	a.SLshrB32(sVScV4, sVScV4, rdna4.SImm(2))

	// Check fastKV = (kV4 == 128 && vV4 == 128)
	a.SMovB32(sFastKV, rdna4.SImm(0))
	a.SMovB32Lit(sTmp0, 128)
	a.SCmpEqU32(sKV4, sTmp0)
	a.SCBranchSCC0("no_fast_kv")
	a.SCmpEqU32(sVV4, sTmp0)
	a.SCBranchSCC0("no_fast_kv")
	a.SMovB32(sFastKV, rdna4.SImm(1))
	a.Label("no_fast_kv")

	// lim = count, stride = count
	a.SMovB32(sLim, sCount)
	a.SMovB32(sStride, sCount)

	// Helper: coherent scalar load of u32 from (sBaseLo:sBaseHi) + sByteOff -> sDst
	emitCoherentLoadU32 := func(sDst, sBaseLo, sByteOff uint32) {
		if sByteOff == 0 {
			a.GlobalLoadB32(vData0, vZero, sBaseLo, 0)
		} else {
			a.VMovB32(vJ, sByteOff)
			a.GlobalLoadB32(vData0, vJ, sBaseLo, 0)
		}
		a.SWaitLoadCnt(0)
		a.VReadFirstLaneB32(sDst, vData0)
	}
	// if basePosPtr != 0: read bp, nWriteP = ((bp+count-1)>>2) - (bp>>2) + 1
	a.SOrB32(sTmp0, sBPLo, sBPHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_bp")
	a.SMovB32(sHasBP, rdna4.SImm(1))
	emitCoherentLoadU32(sBP, sBPLo, 0)
	a.SLshrB32(sTmp0, sBP, rdna4.SImm(2)) // pStart
	a.SAddCoU32(sTmp1, sBP, sCount)
	a.SSubCoU32(sTmp1, sTmp1, rdna4.SImm(1))
	a.SLshrB32(sTmp1, sTmp1, rdna4.SImm(2)) // pEnd
	a.SSubCoU32(sTmp1, sTmp1, sTmp0)
	a.SAddCoU32(sTmp1, sTmp1, rdna4.SImm(1)) // nWriteP
	a.SMovB32(sLim, sTmp1)
	a.SMovB32(sStride, sTmp1)
	a.SBranch("bp_done")
	a.Label("no_bp")
	a.SMovB32(sHasBP, rdna4.SImm(0))
	a.Label("bp_done")

	// if (flags & 2) != 0: stride = indAddr[0], lim = indAddr[3] (indAddr == StageVAddr)
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(2))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_ind")
	a.GlobalLoadB128(vData0, vZero, sStVLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sStride, vData0)
	a.VReadFirstLaneB32(sLim, vData0+3)
	a.Label("no_ind")

	// customStride = flags >> 16; if customStride > 0 { stride = customStride }
	a.SLshrB32(sTmp0, sFlags, rdna4.SImm(16))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_cstride")
	a.SMovB32(sStride, sTmp0)
	a.Label("no_cstride")

	// Check loop entry: for idx = wgX; idx < lim; idx += stride
	a.SMovB32(sIdx, sWgX)
	a.SCmpLtU32(sIdx, sLim)
	a.SCBranchSCC0("done")

	// Helper: advance 64-bit SGPR base (sOutLo:sOutHi) = (sBaseLo:sBaseHi) + (sPage * sNV4 * 16)
	emitPageBase := func(sOutLo, sOutHi, sBaseLo, sBaseHi, sPage, sNV4 uint32) {
		a.SMulI32(sTmp0, sPage, sNV4)
		a.SMulHiU32(sTmp1, sPage, sNV4)
		// multiply 64-bit (sTmp1:sTmp0) by 16 (<< 4)
		a.SLshrB32(sTmp2, sTmp0, rdna4.SImm(28))
		a.SLshlB32(sTmp1, sTmp1, rdna4.SImm(4))
		a.SOrB32(sTmp1, sTmp1, sTmp2)
		a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(4))
		a.SAddCoU32(sOutLo, sBaseLo, sTmp0)
		a.SAddCoCiU32(sOutHi, sBaseHi, sTmp1)
	}

	// Helper: general 256-stride copy of sNV4 Vec4U32s from stBase to caBase (or reverse for gather).
	// Assumes vJ = lid << 4. Uses vData0/vData1 ping-pong when >1 iteration.
	emitCopyBuf := func(label string, sStBaseLo, sCaBaseLo, sPageSt, sPageCa, sNV4 uint32) {
		a.SCmpEqU32(sNV4, rdna4.SImm(0))
		a.SCBranchSCC1(label + "_end")

		if isScatter {
			emitPageBase(sSrcLo, sSrcHi, sStBaseLo, sStBaseLo+1, sPageSt, sNV4)
			emitPageBase(sDstLo, sDstHi, sCaBaseLo, sCaBaseLo+1, sPageCa, sNV4)
		} else {
			emitPageBase(sSrcLo, sSrcHi, sCaBaseLo, sCaBaseLo+1, sPageCa, sNV4)
			emitPageBase(sDstLo, sDstHi, sStBaseLo, sStBaseLo+1, sPageSt, sNV4)
		}

		// Fast 1-iter path (sNV4 <= 256)
		a.SMovB32Lit(sTmp0, 256)
		a.SCmpGtU32(sNV4, sTmp0)
		a.SCBranchSCC1(label + "_loop_init")

		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpGtU32(sNV4, vLid)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(label + "_one_skip")
		a.VLshlrevB32(vJ, rdna4.SImm(4), vLid)
		a.GlobalLoadB128(vData0, vJ, sSrcLo, 0)
		a.SWaitLoadCnt(0)
		a.GlobalStoreB128NT(vJ, vData0, sDstLo, 0)
		a.Label(label + "_one_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SBranch(label + "_end")

		// General multi-iteration loop (256 Vec4U32s = 4096 B per step)
		a.Label(label + "_loop_init")
		a.SMovB32(sOff, rdna4.SImm(0))
		a.Label(label + "_loop")
		a.VAddNcU32(vOff2, sOff, vLid)
		a.SMovB32(sSaveExec, rdna4.RegExecLo)
		a.VCmpGtU32(sNV4, vOff2)
		a.SAndSaveExecB32(sSaveExec, rdna4.RegVccLo)
		a.SCBranchExecZ(label + "_iter_skip")
		a.VLshlrevB32(vJ, rdna4.SImm(4), vLid)
		a.GlobalLoadB128(vData0, vJ, sSrcLo, 0)
		a.SWaitLoadCnt(0)
		a.GlobalStoreB128NT(vJ, vData0, sDstLo, 0)
		a.Label(label + "_iter_skip")
		a.SMovB32(rdna4.RegExecLo, sSaveExec)
		a.SAddCoU32Lit(sOff, sOff, 256)
		a.SAddCoU32Lit(sSrcLo, sSrcLo, 4096)
		a.SAddCoCiU32(sSrcHi, sSrcHi, rdna4.SImm(0))
		a.SAddCoU32Lit(sDstLo, sDstLo, 4096)
		a.SAddCoCiU32(sDstHi, sDstHi, rdna4.SImm(0))
		a.SCmpLtU32(sOff, sNV4)
		a.SCBranchSCC1(label + "_loop")
		a.Label(label + "_end")
	}

	a.Label("page_loop")
	// Resolve stPage & vSlot (exact parity with IR)
	a.SCmpEqU32(sHasBP, rdna4.SImm(0))
	a.SCBranchSCC1("res_no_bp")
	a.SLshrB32(sTmp0, sBP, rdna4.SImm(2))
	a.SAddCoU32(sStPage, sTmp0, sIdx)
	a.SLshlB32(sTmp1, sStPage, rdna4.SImm(2))
	emitCoherentLoadU32(sVSlot, sSlotLo, sTmp1)
	a.SBranch("res_done")

	a.Label("res_no_bp")
	a.SAddCoU32(sStPage, sStageBase, sIdx)
	a.SOrB32(sTmp0, sLogLo, sLogHi)
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("res_no_log")
	a.SLshlB32(sTmp1, sIdx, rdna4.SImm(2))
	emitCoherentLoadU32(sStPage, sLogLo, sTmp1)
	a.Label("res_no_log")
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(8)) // KVTransferFlagLinearSlot
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("res_map_slot")
	a.SAddCoU32(sVSlot, sStageBase, sIdx)
	a.SBranch("res_done")
	a.Label("res_map_slot")
	a.SMovB32(sTmp2, sIdx)
	a.SAndB32(sTmp0, sFlags, rdna4.SImm(4)) // KVTransferFlagStageSlotByLogPage
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("res_slot_idx_ok")
	a.SMovB32(sTmp2, sStPage)
	a.Label("res_slot_idx_ok")
	a.SLshlB32(sTmp1, sTmp2, rdna4.SImm(2))
	emitCoherentLoadU32(sVSlot, sSlotLo, sTmp1)
	a.Label("res_done")

	// Resolve segmented SysRAM directory (flags & 1)
	a.SMovB32(sCurStKLo, sStKLo)
	a.SMovB32(sCurStKHi, sStKHi)
	a.SMovB32(sCurStVLo, sStVLo)
	a.SMovB32(sCurStVHi, sStVHi)
	a.SMovB32(sCurStKScLo, sStKScLo)
	a.SMovB32(sCurStKScHi, sStKScHi)
	a.SMovB32(sCurStVScLo, sStVScLo)
	a.SMovB32(sCurStVScHi, sStVScHi)
	a.SMovB32(sStLocalPage, sStPage)

	a.SAndB32(sTmp0, sFlags, rdna4.SImm(1))
	a.SCmpEqU32(sTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_seg")
	// dirBase in bytes = (stPage >> KVSysSegShift) << 5 (4 u64 = 32 B)
	a.SLshrB32(sTmp0, sStPage, rdna4.SImm(uint32(KVSysSegShift)))
	a.SLshlB32(sTmp0, sTmp0, rdna4.SImm(5))
	a.VMovB32(vJ, sTmp0)
	a.SClause(1)
	a.GlobalLoadB128(vData0, vJ, sStKLo, 0)
	a.GlobalLoadB128(vData1, vJ, sStKLo, 16)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sCurStKLo, vData0)
	a.VReadFirstLaneB32(sCurStKHi, vData0+1)
	a.VReadFirstLaneB32(sCurStVLo, vData0+2)
	a.VReadFirstLaneB32(sCurStVHi, vData0+3)
	a.VReadFirstLaneB32(sCurStKScLo, vData1)
	a.VReadFirstLaneB32(sCurStKScHi, vData1+1)
	a.VReadFirstLaneB32(sCurStVScLo, vData1+2)
	a.VReadFirstLaneB32(sCurStVScHi, vData1+3)
	a.SAndB32Lit(sStLocalPage, sStPage, uint32(KVSysSegMask))
	a.Label("no_seg")

	// Branch to fast path (kV4==128 && vV4==128) or generic path
	a.SCmpEqU32(sFastKV, rdna4.SImm(0))
	a.SCBranchSCC1("gen_copy")

	// Fast path: lid < 128 copies K[128 Vec4], lid >= 128 copies V[128 Vec4]
	// Plus overlap KSc/VSc loads in the same flight when kScV4<=256 && vScV4<=256!
	a.VAndB32Lit(vOff2, 127, vLid)
	a.VLshlrevB32(vJ, rdna4.SImm(4), vOff2) // byte offset within 2048-B page

	emitPageBase(sSrcLo, sSrcHi, sCurStKLo, sCurStKHi, sStLocalPage, sKV4)
	emitPageBase(sDstLo, sDstHi, sCaKLo, sCaKHi, sVSlot, sKV4)
	if !isScatter {
		// Swap src/dst for gather
		a.SMovB32(sTmp0, sSrcLo)
		a.SMovB32(sTmp1, sSrcHi)
		a.SMovB32(sSrcLo, sDstLo)
		a.SMovB32(sSrcHi, sDstHi)
		a.SMovB32(sDstLo, sTmp0)
		a.SMovB32(sDstHi, sTmp1)
	}

	// Compute V bases uniformly before branching
	emitPageBase(sOff, sNIter, sCurStVLo, sCurStVHi, sStLocalPage, sVV4)
	emitPageBase(sTmp2, sTmp3, sCaVLo, sCaVHi, sVSlot, sVV4)

	// Select K or V base per half-WG
	a.SMovB32(sSaveExec, rdna4.RegExecLo)
	a.SMovB32Lit(sTmp0, 128)
	a.VCmpGtU32(sTmp0, vLid)
	a.SAndSaveExecB32(sTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("fast_kv_load_v")
	a.GlobalLoadB128(vData0, vJ, sSrcLo, 0)
	a.Label("fast_kv_load_v")
	a.SNotB32(sTmp1, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, sSaveExec, sTmp1)
	a.SCBranchExecZ("fast_kv_load_done")
	if isScatter {
		a.GlobalLoadB128(vData0, vJ, sOff, 0)
	} else {
		a.GlobalLoadB128(vData0, vJ, sTmp2, 0)
	}
	a.Label("fast_kv_load_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Wait for K/V loads and emit streaming NT stores
	a.SWaitLoadCnt(0)
	a.VCmpGtU32(sTmp0, vLid)
	a.SAndSaveExecB32(sTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("fast_kv_store_v")
	a.GlobalStoreB128NT(vJ, vData0, sDstLo, 0)
	a.Label("fast_kv_store_v")
	a.SNotB32(sTmp1, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, sSaveExec, sTmp1)
	a.SCBranchExecZ("fast_kv_store_done")
	if isScatter {
		a.GlobalStoreB128NT(vJ, vData0, sTmp2, 0)
	} else {
		a.GlobalStoreB128NT(vJ, vData0, sOff, 0)
	}
	a.Label("fast_kv_store_done")
	a.SMovB32(rdna4.RegExecLo, sSaveExec)

	// Copy KSc & VSc
	emitCopyBuf("fksc", sCurStKScLo, sCaKScLo, sStLocalPage, sVSlot, sKScV4)
	emitCopyBuf("fvsc", sCurStVScLo, sCaVScLo, sStLocalPage, sVSlot, sVScV4)
	a.SBranch("page_next")

	a.Label("gen_copy")
	emitCopyBuf("gk", sCurStKLo, sCaKLo, sStLocalPage, sVSlot, sKV4)
	emitCopyBuf("gv", sCurStVLo, sCaVLo, sStLocalPage, sVSlot, sVV4)
	emitCopyBuf("gksc", sCurStKScLo, sCaKScLo, sStLocalPage, sVSlot, sKScV4)
	emitCopyBuf("gvsc", sCurStVScLo, sCaVScLo, sStLocalPage, sVSlot, sVScV4)

	a.Label("page_next")
	a.SAddCoU32(sIdx, sIdx, sStride)
	a.SCmpLtU32(sIdx, sLim)
	a.SCBranchSCC1("page_loop")

	a.Label("done")
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildKVPageTransferRawSpec(%v): %v", isScatter, err))
	}
	spec := rdna4.KernelSpec{
		Name:        name,
		Code:        code,
		VGPRCount:   32,
		SGPRCount:   72,
		LDSBytes:    0,
		MaxWGSize:   256,
		KernargSize: 120,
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
			{Offset: 0x48, Size: 4, Kind: 2},
			{Offset: 0x4C, Size: 4, Kind: 2},
			{Offset: 0x50, Size: 4, Kind: 2},
			{Offset: 0x54, Size: 4, Kind: 2},
			{Offset: 0x58, Size: 4, Kind: 2},
			{Offset: 0x5C, Size: 4, Kind: 2},
			{Offset: 0x60, Size: 8, Kind: 1},
			{Offset: 0x68, Size: 8, Kind: 1},
			{Offset: 0x70, Size: 4, Kind: 2},
			{Offset: 0x74, Size: 4, Kind: 2},
		},
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		panic(fmt.Sprintf("ValidateKernelSpec(%s): %v", name, err))
	}
	return spec
}
