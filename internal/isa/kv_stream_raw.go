package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

const (
	kvtSWgX        = 2
	kvtSStKLo      = 4
	kvtSStKHi      = 5
	kvtSStVLo      = 6
	kvtSStKScLo    = 8
	kvtSStVScLo    = 10
	kvtSCaKLo      = 12
	kvtSCaVLo      = 14
	kvtSCaKScLo    = 16
	kvtSCaVScLo    = 18
	kvtSSlotLo     = 20
	kvtSCount      = 22
	kvtSKV4        = 23
	kvtSVV4        = 24
	kvtSKScV4      = 25
	kvtSVScV4      = 26
	kvtSStageBase  = 27
	kvtSLogLo      = 28
	kvtSLogHi      = 29
	kvtSBPLo       = 30
	kvtSBPHi       = 31
	kvtSFlags      = 32
	kvtSLim        = 34
	kvtSStride     = 35
	kvtSIdx        = 36
	kvtSStPage     = 37
	kvtSVSlot      = 38
	kvtSStLocPage  = 39
	kvtSBP         = 40
	kvtSCurStKLo   = 42
	kvtSCurStKHi   = 43
	kvtSCurStVLo   = 44
	kvtSCurStVHi   = 45
	kvtSCurStKScLo = 46
	kvtSCurStKScHi = 47
	kvtSCurStVScLo = 48
	kvtSCurStVScHi = 49
	kvtSSrcLo      = 50
	kvtSSrcHi      = 51
	kvtSDstLo      = 52
	kvtSDstHi      = 53
	kvtSTmp0       = 54
	kvtSTmp1       = 55
	kvtSTmp2       = 56
	kvtSTmp3       = 57
	kvtSSaveExec   = 58
	kvtSFastKV     = 59
	kvtSHasBP      = 60
	kvtSOff        = 62
	kvtSNIter      = 63

	kvtVLid   = 0
	kvtVZero  = 1
	kvtVJ     = 2
	kvtVOff2  = 3
	kvtVData0 = 4
	kvtVData1 = 8
)

type kvTransferRawBuilder struct {
	a         *rdna4.Asm
	isScatter bool
}

// BuildKVPageTransferRawSpec emits a pure-Go hand-scheduled RDNA4 (gfx1201) Wave32
// kernel for KVPageScatter (isScatter=true) and KVPageGather (isScatter=false).
// Grid = (Count, 1, 1), localX = 256. Uses KVPageTransferPushConst (120 bytes).
func BuildKVPageTransferRawSpec(isScatter bool) rdna4.KernelSpec {
	name := "kv_page_gather"
	if isScatter {
		name = "kv_page_scatter"
	}
	b := &kvTransferRawBuilder{a: rdna4.NewAsm(), isScatter: isScatter}
	b.emitPrologue()
	b.emitResolveLoopBounds()
	b.a.Label("page_loop")
	b.emitResolvePageAndSeg()
	b.emitFastPath()
	b.emitGenericPath()
	b.emitLoopEnd()
	code, err := b.a.Finalize()
	if err != nil {
		panic(fmt.Sprintf("BuildKVPageTransferRawSpec(%v): %v", isScatter, err))
	}
	return buildKVTransferKernelSpec(name, code)
}

func (b *kvTransferRawBuilder) emitPrologue() {
	a := b.a
	a.VMovB32(kvtVLid, rdna4.VReg(0))
	a.VMovB32(kvtVZero, rdna4.SImm(0))
	a.SMovB32(kvtSWgX, rdna4.RegTTmp9)

	a.SLoadB128(kvtSStKLo, 0, 0x00)
	a.SLoadB128(kvtSStKScLo, 0, 0x10)
	a.SLoadB128(kvtSCaKLo, 0, 0x20)
	a.SLoadB128(kvtSCaKScLo, 0, 0x30)
	a.SLoadB128(kvtSSlotLo, 0, 0x40)
	a.SLoadB128(kvtSVV4, 0, 0x50)
	a.SLoadB128(kvtSLogLo, 0, 0x60)
	a.SLoadB64(kvtSFlags, 0, 0x70)
	a.SWaitKMCnt(0)

	a.SLshrB32(kvtSKV4, kvtSKV4, rdna4.SImm(2))
	a.SLshrB32(kvtSVV4, kvtSVV4, rdna4.SImm(2))
	a.SLshrB32(kvtSKScV4, kvtSKScV4, rdna4.SImm(2))
	a.SLshrB32(kvtSVScV4, kvtSVScV4, rdna4.SImm(2))

	a.SMovB32(kvtSFastKV, rdna4.SImm(0))
	a.SMovB32Lit(kvtSTmp0, 128)
	a.SCmpEqU32(kvtSKV4, kvtSTmp0)
	a.SCBranchSCC0("no_fast_kv")
	a.SCmpEqU32(kvtSVV4, kvtSTmp0)
	a.SCBranchSCC0("no_fast_kv")
	a.SMovB32(kvtSFastKV, rdna4.SImm(1))
	a.Label("no_fast_kv")
}

func (b *kvTransferRawBuilder) emitCoherentLoadU32(sDst, sBaseLo, sByteOff uint32) {
	a := b.a
	if sByteOff == 0 {
		a.GlobalLoadB32(kvtVData0, kvtVZero, sBaseLo, 0)
	} else {
		a.VMovB32(kvtVJ, sByteOff)
		a.GlobalLoadB32(kvtVData0, kvtVJ, sBaseLo, 0)
	}
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(sDst, kvtVData0)
}

func (b *kvTransferRawBuilder) emitResolveLoopBounds() {
	a := b.a
	a.SMovB32(kvtSLim, kvtSCount)
	a.SMovB32(kvtSStride, kvtSCount)

	a.SOrB32(kvtSTmp0, kvtSBPLo, kvtSBPHi)
	a.SCmpEqU32(kvtSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_bp")
	a.SMovB32(kvtSHasBP, rdna4.SImm(1))
	b.emitCoherentLoadU32(kvtSBP, kvtSBPLo, 0)
	a.SLshrB32(kvtSTmp0, kvtSBP, rdna4.SImm(2))
	a.SAddCoU32(kvtSTmp1, kvtSBP, kvtSCount)
	a.SSubCoU32(kvtSTmp1, kvtSTmp1, rdna4.SImm(1))
	a.SLshrB32(kvtSTmp1, kvtSTmp1, rdna4.SImm(2))
	a.SSubCoU32(kvtSTmp1, kvtSTmp1, kvtSTmp0)
	a.SAddCoU32(kvtSTmp1, kvtSTmp1, rdna4.SImm(1))
	a.SMovB32(kvtSLim, kvtSTmp1)
	a.SMovB32(kvtSStride, kvtSTmp1)
	a.SBranch("bp_done")
	a.Label("no_bp")
	a.SMovB32(kvtSHasBP, rdna4.SImm(0))
	a.Label("bp_done")

	a.SAndB32(kvtSTmp0, kvtSFlags, rdna4.SImm(2))
	a.SCmpEqU32(kvtSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_ind")
	a.GlobalLoadB128(kvtVData0, kvtVZero, kvtSStVLo, 0)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(kvtSStride, kvtVData0)
	a.VReadFirstLaneB32(kvtSLim, kvtVData0+3)
	a.Label("no_ind")

	a.SLshrB32(kvtSTmp0, kvtSFlags, rdna4.SImm(16))
	a.SCmpEqU32(kvtSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_cstride")
	a.SMovB32(kvtSStride, kvtSTmp0)
	a.Label("no_cstride")

	a.SMovB32(kvtSIdx, kvtSWgX)
	a.SCmpLtU32(kvtSIdx, kvtSLim)
	a.SCBranchSCC0("done")
}

func (b *kvTransferRawBuilder) emitPageBase(sOutLo, sOutHi, sBaseLo, sBaseHi, sPage, sNV4 uint32) {
	a := b.a
	a.SMulI32(kvtSTmp0, sPage, sNV4)
	a.SMulHiU32(kvtSTmp1, sPage, sNV4)
	a.SLshrB32(kvtSTmp2, kvtSTmp0, rdna4.SImm(28))
	a.SLshlB32(kvtSTmp1, kvtSTmp1, rdna4.SImm(4))
	a.SOrB32(kvtSTmp1, kvtSTmp1, kvtSTmp2)
	a.SLshlB32(kvtSTmp0, kvtSTmp0, rdna4.SImm(4))
	a.SAddCoU32(sOutLo, sBaseLo, kvtSTmp0)
	a.SAddCoCiU32(sOutHi, sBaseHi, kvtSTmp1)
}

func (b *kvTransferRawBuilder) emitCopyBuf(label string, sStBaseLo, sCaBaseLo, sPageSt, sPageCa, sNV4 uint32) {
	a := b.a
	a.SCmpEqU32(sNV4, rdna4.SImm(0))
	a.SCBranchSCC1(label + "_end")

	if b.isScatter {
		b.emitPageBase(kvtSSrcLo, kvtSSrcHi, sStBaseLo, sStBaseLo+1, sPageSt, sNV4)
		b.emitPageBase(kvtSDstLo, kvtSDstHi, sCaBaseLo, sCaBaseLo+1, sPageCa, sNV4)
	} else {
		b.emitPageBase(kvtSSrcLo, kvtSSrcHi, sCaBaseLo, sCaBaseLo+1, sPageCa, sNV4)
		b.emitPageBase(kvtSDstLo, kvtSDstHi, sStBaseLo, sStBaseLo+1, sPageSt, sNV4)
	}

	a.SMovB32Lit(kvtSTmp0, 256)
	a.SCmpGtU32(sNV4, kvtSTmp0)
	a.SCBranchSCC1(label + "_loop_init")

	a.SMovB32(kvtSSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNV4, kvtVLid)
	a.SAndSaveExecB32(kvtSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(label + "_one_skip")
	a.VLshlrevB32(kvtVJ, rdna4.SImm(4), kvtVLid)
	a.GlobalLoadB128(kvtVData0, kvtVJ, kvtSSrcLo, 0)
	a.SWaitLoadCnt(0)
	a.GlobalStoreB128NT(kvtVJ, kvtVData0, kvtSDstLo, 0)
	a.Label(label + "_one_skip")
	a.SMovB32(rdna4.RegExecLo, kvtSSaveExec)
	a.SBranch(label + "_end")

	a.Label(label + "_loop_init")
	a.SMovB32(kvtSOff, rdna4.SImm(0))
	a.Label(label + "_loop")
	a.VAddNcU32(kvtVOff2, kvtSOff, kvtVLid)
	a.SMovB32(kvtSSaveExec, rdna4.RegExecLo)
	a.VCmpGtU32(sNV4, kvtVOff2)
	a.SAndSaveExecB32(kvtSSaveExec, rdna4.RegVccLo)
	a.SCBranchExecZ(label + "_iter_skip")
	a.VLshlrevB32(kvtVJ, rdna4.SImm(4), kvtVLid)
	a.GlobalLoadB128(kvtVData0, kvtVJ, kvtSSrcLo, 0)
	a.SWaitLoadCnt(0)
	a.GlobalStoreB128NT(kvtVJ, kvtVData0, kvtSDstLo, 0)
	a.Label(label + "_iter_skip")
	a.SMovB32(rdna4.RegExecLo, kvtSSaveExec)
	a.SAddCoU32Lit(kvtSOff, kvtSOff, 256)
	a.SAddCoU32Lit(kvtSSrcLo, kvtSSrcLo, 4096)
	a.SAddCoCiU32(kvtSSrcHi, kvtSSrcHi, rdna4.SImm(0))
	a.SAddCoU32Lit(kvtSDstLo, kvtSDstLo, 4096)
	a.SAddCoCiU32(kvtSDstHi, kvtSDstHi, rdna4.SImm(0))
	a.SCmpLtU32(kvtSOff, sNV4)
	a.SCBranchSCC1(label + "_loop")
	a.Label(label + "_end")
}

func (b *kvTransferRawBuilder) emitResolvePageAndSeg() {
	a := b.a
	a.SCmpEqU32(kvtSHasBP, rdna4.SImm(0))
	a.SCBranchSCC1("res_no_bp")
	a.SLshrB32(kvtSTmp0, kvtSBP, rdna4.SImm(2))
	a.SAddCoU32(kvtSStPage, kvtSTmp0, kvtSIdx)
	a.SLshlB32(kvtSTmp1, kvtSStPage, rdna4.SImm(2))
	b.emitCoherentLoadU32(kvtSVSlot, kvtSSlotLo, kvtSTmp1)
	a.SBranch("res_done")

	a.Label("res_no_bp")
	a.SAddCoU32(kvtSStPage, kvtSStageBase, kvtSIdx)
	a.SOrB32(kvtSTmp0, kvtSLogLo, kvtSLogHi)
	a.SCmpEqU32(kvtSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("res_no_log")
	a.SLshlB32(kvtSTmp1, kvtSIdx, rdna4.SImm(2))
	b.emitCoherentLoadU32(kvtSStPage, kvtSLogLo, kvtSTmp1)
	a.Label("res_no_log")
	a.SAndB32(kvtSTmp0, kvtSFlags, rdna4.SImm(8))
	a.SCmpEqU32(kvtSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("res_map_slot")
	a.SAddCoU32(kvtSVSlot, kvtSStageBase, kvtSIdx)
	a.SBranch("res_done")
	a.Label("res_map_slot")
	a.SMovB32(kvtSTmp2, kvtSIdx)
	a.SAndB32(kvtSTmp0, kvtSFlags, rdna4.SImm(4))
	a.SCmpEqU32(kvtSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("res_slot_idx_ok")
	a.SMovB32(kvtSTmp2, kvtSStPage)
	a.Label("res_slot_idx_ok")
	a.SLshlB32(kvtSTmp1, kvtSTmp2, rdna4.SImm(2))
	b.emitCoherentLoadU32(kvtSVSlot, kvtSSlotLo, kvtSTmp1)
	a.Label("res_done")

	a.SMovB32(kvtSCurStKLo, kvtSStKLo)
	a.SMovB32(kvtSCurStKHi, kvtSStKLo+1)
	a.SMovB32(kvtSCurStVLo, kvtSStVLo)
	a.SMovB32(kvtSCurStVHi, kvtSStVLo+1)
	a.SMovB32(kvtSCurStKScLo, kvtSStKScLo)
	a.SMovB32(kvtSCurStKScHi, kvtSStKScLo+1)
	a.SMovB32(kvtSCurStVScLo, kvtSStVScLo)
	a.SMovB32(kvtSCurStVScHi, kvtSStVScLo+1)
	a.SMovB32(kvtSStLocPage, kvtSStPage)

	a.SAndB32(kvtSTmp0, kvtSFlags, rdna4.SImm(1))
	a.SCmpEqU32(kvtSTmp0, rdna4.SImm(0))
	a.SCBranchSCC1("no_seg")
	a.SLshrB32(kvtSTmp0, kvtSStPage, rdna4.SImm(uint32(KVSysSegShift)))
	a.SLshlB32(kvtSTmp0, kvtSTmp0, rdna4.SImm(5))
	a.VMovB32(kvtVJ, kvtSTmp0)
	a.SClause(1)
	a.GlobalLoadB128(kvtVData0, kvtVJ, kvtSStKLo, 0)
	a.GlobalLoadB128(kvtVData1, kvtVJ, kvtSStKLo, 16)
	a.SWaitLoadCnt(0)
	a.VReadFirstLaneB32(kvtSCurStKLo, kvtVData0)
	a.VReadFirstLaneB32(kvtSCurStKHi, kvtVData0+1)
	a.VReadFirstLaneB32(kvtSCurStVLo, kvtVData0+2)
	a.VReadFirstLaneB32(kvtSCurStVHi, kvtVData0+3)
	a.VReadFirstLaneB32(kvtSCurStKScLo, kvtVData1)
	a.VReadFirstLaneB32(kvtSCurStKScHi, kvtVData1+1)
	a.VReadFirstLaneB32(kvtSCurStVScLo, kvtVData1+2)
	a.VReadFirstLaneB32(kvtSCurStVScHi, kvtVData1+3)
	a.SAndB32Lit(kvtSStLocPage, kvtSStPage, uint32(KVSysSegMask))
	a.Label("no_seg")
}

func (b *kvTransferRawBuilder) emitFastPath() {
	a := b.a
	a.SCmpEqU32(kvtSFastKV, rdna4.SImm(0))
	a.SCBranchSCC1("gen_copy")

	a.VAndB32Lit(kvtVOff2, 127, kvtVLid)
	a.VLshlrevB32(kvtVJ, rdna4.SImm(4), kvtVOff2)

	b.emitPageBase(kvtSSrcLo, kvtSSrcHi, kvtSCurStKLo, kvtSCurStKHi, kvtSStLocPage, kvtSKV4)
	b.emitPageBase(kvtSDstLo, kvtSDstHi, kvtSCaKLo, kvtSCaKLo+1, kvtSVSlot, kvtSKV4)
	if !b.isScatter {
		a.SMovB32(kvtSTmp0, kvtSSrcLo)
		a.SMovB32(kvtSTmp1, kvtSSrcHi)
		a.SMovB32(kvtSSrcLo, kvtSDstLo)
		a.SMovB32(kvtSSrcHi, kvtSDstHi)
		a.SMovB32(kvtSDstLo, kvtSTmp0)
		a.SMovB32(kvtSDstHi, kvtSTmp1)
	}

	b.emitPageBase(kvtSOff, kvtSNIter, kvtSCurStVLo, kvtSCurStVHi, kvtSStLocPage, kvtSVV4)
	b.emitPageBase(kvtSTmp2, kvtSTmp3, kvtSCaVLo, kvtSCaVLo+1, kvtSVSlot, kvtSVV4)

	a.SMovB32(kvtSSaveExec, rdna4.RegExecLo)
	a.SMovB32Lit(kvtSTmp0, 128)
	a.VCmpGtU32(kvtSTmp0, kvtVLid)
	a.SAndSaveExecB32(kvtSTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("fast_kv_load_v")
	a.GlobalLoadB128(kvtVData0, kvtVJ, kvtSSrcLo, 0)
	a.Label("fast_kv_load_v")
	a.SNotB32(kvtSTmp1, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, kvtSSaveExec, kvtSTmp1)
	a.SCBranchExecZ("fast_kv_load_done")
	if b.isScatter {
		a.GlobalLoadB128(kvtVData0, kvtVJ, kvtSOff, 0)
	} else {
		a.GlobalLoadB128(kvtVData0, kvtVJ, kvtSTmp2, 0)
	}
	a.Label("fast_kv_load_done")
	a.SMovB32(rdna4.RegExecLo, kvtSSaveExec)

	a.SWaitLoadCnt(0)
	a.VCmpGtU32(kvtSTmp0, kvtVLid)
	a.SAndSaveExecB32(kvtSTmp1, rdna4.RegVccLo)
	a.SCBranchExecZ("fast_kv_store_v")
	a.GlobalStoreB128NT(kvtVJ, kvtVData0, kvtSDstLo, 0)
	a.Label("fast_kv_store_v")
	a.SNotB32(kvtSTmp1, rdna4.RegVccLo)
	a.SAndB32(rdna4.RegExecLo, kvtSSaveExec, kvtSTmp1)
	a.SCBranchExecZ("fast_kv_store_done")
	if b.isScatter {
		a.GlobalStoreB128NT(kvtVJ, kvtVData0, kvtSTmp2, 0)
	} else {
		a.GlobalStoreB128NT(kvtVJ, kvtVData0, kvtSOff, 0)
	}
	a.Label("fast_kv_store_done")
	a.SMovB32(rdna4.RegExecLo, kvtSSaveExec)

	b.emitCopyBuf("fksc", kvtSCurStKScLo, kvtSCaKScLo, kvtSStLocPage, kvtSVSlot, kvtSKScV4)
	b.emitCopyBuf("fvsc", kvtSCurStVScLo, kvtSCaVScLo, kvtSStLocPage, kvtSVSlot, kvtSVScV4)
	a.SBranch("page_next")
}

func (b *kvTransferRawBuilder) emitGenericPath() {
	b.a.Label("gen_copy")
	b.emitCopyBuf("gk", kvtSCurStKLo, kvtSCaKLo, kvtSStLocPage, kvtSVSlot, kvtSKV4)
	b.emitCopyBuf("gv", kvtSCurStVLo, kvtSCaVLo, kvtSStLocPage, kvtSVSlot, kvtSVV4)
	b.emitCopyBuf("gksc", kvtSCurStKScLo, kvtSCaKScLo, kvtSStLocPage, kvtSVSlot, kvtSKScV4)
	b.emitCopyBuf("gvsc", kvtSCurStVScLo, kvtSCaVScLo, kvtSStLocPage, kvtSVSlot, kvtSVScV4)
}

func (b *kvTransferRawBuilder) emitLoopEnd() {
	a := b.a
	a.Label("page_next")
	a.SAddCoU32(kvtSIdx, kvtSIdx, kvtSStride)
	a.SCmpLtU32(kvtSIdx, kvtSLim)
	a.SCBranchSCC1("page_loop")

	a.Label("done")
	a.SEndPgm()
}

func buildKVTransferKernelSpec(name string, code []uint32) rdna4.KernelSpec {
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
