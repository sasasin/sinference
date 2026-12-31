package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

const (
	KVTransferFlagStageSlotByLogPage = uint32(1 << 2)
	KVTransferFlagLinearSlot         = uint32(1 << 3)
)

// KVPageTransferPushConst is the 120-byte kernarg block for KVPageScatterSpec and KVPageGatherSpec.
type KVPageTransferPushConst struct {
	StageKAddr     uint64
	StageVAddr     uint64
	StageKScAddr   uint64
	StageVScAddr   uint64
	CacheKAddr     uint64
	CacheVAddr     uint64
	CacheKScAddr   uint64
	CacheVScAddr   uint64
	SlotMapAddr    uint64
	Count          uint32
	KU32PerPage    uint32
	VU32PerPage    uint32
	KScU32PerPage  uint32
	VScU32PerPage  uint32
	StageBasePage  uint32
	LogPageMapAddr uint64
	BasePosPtr     uint64
	Flags          uint32
	Pad            uint32
}

func kvPageTransferIRSpec(isScatter bool) rdna4.KernelSpec {
	const localX = 256
	name := "kv_page_gather"
	if isScatter {
		name = "kv_page_scatter"
	}
	kb := NewKB(name, localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
			ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 84, 88, 92, 96, 104, 112, 116})
	b := newKVPageTransferIRBuilder(kb, isScatter)
	b.emitLoop()
	return kb.Build()
}

type kvPageTransferIRBuilder struct {
	kb                                    *KB
	isScatter                             bool
	vStPage, vLocalPage, vSlotVar         ir.LocalVar
	vStK, vStV, vStKSc, vStVSc            ir.LocalVar
	wgX, lid, lim, stride                 ir.Val
	basePosPtr, flags, c256               ir.Val
	cSegShift, cSegMask, cU64Zero         ir.Val
	stageKAddr, stageVAddr                ir.Val
	stageKScAddr, stageVScAddr            ir.Val
	cacheKAddr, cacheVAddr                ir.Val
	cacheKScAddr, cacheVScAddr            ir.Val
	slotMapAddr, kV4, vV4, kScV4, vScV4   ir.Val
	stageBasePage, logMapAddr, c128, c127 ir.Val
}

func newKVPageTransferIRBuilder(kb *KB, isScatter bool) *kvPageTransferIRBuilder {
	vStPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vLocalPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vSlotVar := kb.DeclareLocal(ir.TU32, kb.C0)
	vLim := kb.DeclareLocal(ir.TU32, kb.C0)
	vStride := kb.DeclareLocal(ir.TU32, kb.C0)
	vStK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vStV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vStKSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vStVSc := kb.DeclareLocal(ir.TU64, kb.U64(0))

	wgX := kb.WGIdX()
	lid := kb.LocalIdx()
	count := kb.ArgU32(9)
	basePosPtr := kb.ArgU64(16)
	flags := kb.ArgU32(17)
	c256 := kb.U32(256)
	cSegShift := kb.U32(KVSysSegShift)
	cSegMask := kb.U32(KVSysSegMask)
	cU64Zero := kb.U64(0)

	kb.StoreLocal(vLim, count)
	kb.StoreLocal(vStride, count)
	kb.If(kb.INeU64(basePosPtr, cU64Zero), func() {
		bp := kb.LoadU32(basePosPtr, kb.C0)
		pStart := kb.Shr(bp, kb.C2)
		pEnd := kb.Shr(kb.ISub(kb.IAdd(bp, count), kb.C1), kb.C2)
		nWriteP := kb.IAdd(kb.ISub(pEnd, pStart), kb.C1)
		kb.StoreLocal(vLim, nWriteP)
		kb.StoreLocal(vStride, nWriteP)
	})
	kb.If(kb.INe(kb.BitAnd(flags, kb.C2), kb.C0), func() {
		indAddr := kb.ArgU64(1)
		kb.StoreLocal(vStride, kb.LoadU32(indAddr, kb.C0))
		kb.StoreLocal(vLim, kb.LoadU32(indAddr, kb.C3))
	})
	customStride := kb.Shr(flags, kb.C16)
	kb.If(kb.UGt(customStride, kb.C0), func() {
		kb.StoreLocal(vStride, customStride)
	})
	lim := kb.LoadLocal(vLim)
	stride := kb.LoadLocal(vStride)

	stageKAddr := kb.ArgU64(0)
	stageVAddr := kb.ArgU64(1)
	stageKScAddr := kb.ArgU64(2)
	stageVScAddr := kb.ArgU64(3)
	cacheKAddr := kb.ArgU64(4)
	cacheVAddr := kb.ArgU64(5)
	cacheKScAddr := kb.ArgU64(6)
	cacheVScAddr := kb.ArgU64(7)
	slotMapAddr := kb.ArgU64(8)

	kV4 := kb.Shr(kb.ArgU32(10), kb.C2)
	vV4 := kb.Shr(kb.ArgU32(11), kb.C2)
	kScV4 := kb.Shr(kb.ArgU32(12), kb.C2)
	vScV4 := kb.Shr(kb.ArgU32(13), kb.C2)
	stageBasePage := kb.ArgU32(14)
	logMapAddr := kb.ArgU64(15)
	return &kvPageTransferIRBuilder{
		kb: kb, isScatter: isScatter,
		vStPage: vStPage, vLocalPage: vLocalPage, vSlotVar: vSlotVar,
		vStK: vStK, vStV: vStV, vStKSc: vStKSc, vStVSc: vStVSc,
		wgX: wgX, lid: lid, lim: lim, stride: stride,
		basePosPtr: basePosPtr, flags: flags, c256: c256,
		cSegShift: cSegShift, cSegMask: cSegMask, cU64Zero: cU64Zero,
		stageKAddr: stageKAddr, stageVAddr: stageVAddr,
		stageKScAddr: stageKScAddr, stageVScAddr: stageVScAddr,
		cacheKAddr: cacheKAddr, cacheVAddr: cacheVAddr,
		cacheKScAddr: cacheKScAddr, cacheVScAddr: cacheVScAddr,
		slotMapAddr: slotMapAddr, kV4: kV4, vV4: vV4, kScV4: kScV4, vScV4: vScV4,
		stageBasePage: stageBasePage, logMapAddr: logMapAddr,
		c128: kb.U32(128), c127: kb.U32(127),
	}
}

func (b *kvPageTransferIRBuilder) emitLoop() {
	kb := b.kb
	kb.ForU32(b.wgX, b.lim, b.stride, func(idx ir.Val) {
		kb.IfElse(kb.INeU64(b.basePosPtr, b.cU64Zero), func() {
			bp := kb.LoadU32(b.basePosPtr, kb.C0)
			lp := kb.IAdd(kb.Shr(bp, kb.C2), idx)
			kb.StoreLocal(b.vStPage, lp)
			kb.StoreLocal(b.vSlotVar, kb.LoadU32(b.slotMapAddr, lp))
		}, func() {
			kb.StoreLocal(b.vStPage, kb.IAdd(b.stageBasePage, idx))
			kb.If(kb.INeU64(b.logMapAddr, b.cU64Zero), func() {
				kb.StoreLocal(b.vStPage, kb.LoadU32(b.logMapAddr, idx))
			})
			spTmp := kb.LoadLocal(b.vStPage)
			isLinearSlot := kb.INe(kb.BitAnd(b.flags, kb.C8), kb.C0)
			kb.IfElse(isLinearSlot, func() {
				kb.StoreLocal(b.vSlotVar, kb.IAdd(b.stageBasePage, idx))
			}, func() {
				slotIdx := kb.Select(kb.INe(kb.BitAnd(b.flags, kb.C4), kb.C0), spTmp, idx)
				kb.StoreLocal(b.vSlotVar, kb.LoadU32(b.slotMapAddr, slotIdx))
			})
		})
		stPage := kb.LoadLocal(b.vStPage)
		vSlot := kb.LoadLocal(b.vSlotVar)

		kb.StoreLocal(b.vStK, b.stageKAddr)
		kb.StoreLocal(b.vStV, b.stageVAddr)
		kb.StoreLocal(b.vStKSc, b.stageKScAddr)
		kb.StoreLocal(b.vStVSc, b.stageVScAddr)
		kb.StoreLocal(b.vLocalPage, stPage)
		kb.If(kb.INe(kb.BitAnd(b.flags, kb.C1), kb.C0), func() {
			dirBase := kb.Shl(kb.Shr(stPage, b.cSegShift), kb.C2)
			kb.StoreLocal(b.vStK, kb.LoadU64(b.stageKAddr, dirBase))
			kb.StoreLocal(b.vStV, kb.LoadU64(b.stageKAddr, kb.IAdd(dirBase, kb.C1)))
			kb.StoreLocal(b.vStKSc, kb.LoadU64(b.stageKAddr, kb.IAdd(dirBase, kb.C2)))
			kb.StoreLocal(b.vStVSc, kb.LoadU64(b.stageKAddr, kb.IAdd(dirBase, kb.C3)))
			kb.StoreLocal(b.vLocalPage, kb.BitAnd(stPage, b.cSegMask))
		})
		stKAddr := kb.LoadLocal(b.vStK)
		stVAddr := kb.LoadLocal(b.vStV)
		stKScAddr := kb.LoadLocal(b.vStKSc)
		stVScAddr := kb.LoadLocal(b.vStVSc)
		stLocalPage := kb.LoadLocal(b.vLocalPage)

		copyBufV4 := func(stAddr, caAddr, nV4 ir.Val) {
			stBase := kb.IMul(stLocalPage, nV4)
			caBase := kb.IMul(vSlot, nV4)
			kb.ForU32(b.lid, nV4, b.c256, func(j ir.Val) {
				if b.isScatter {
					kb.StoreVec4U32NT(caAddr, kb.IAdd(caBase, j), kb.LoadVec4U32(stAddr, kb.IAdd(stBase, j)))
				} else {
					kb.StoreVec4U32NT(stAddr, kb.IAdd(stBase, j), kb.LoadVec4U32(caAddr, kb.IAdd(caBase, j)))
				}
			})
		}

		kb.IfElse(kb.LogAnd(kb.IEq(b.kV4, b.c128), kb.IEq(b.vV4, b.c128)), func() {
			isV := kb.UGe(b.lid, b.c128)
			j := kb.BitAnd(b.lid, b.c127)
			stIdx := kb.IAdd(kb.IMul(stLocalPage, b.c128), j)
			caIdx := kb.IAdd(kb.IMul(vSlot, b.c128), j)
			kb.IfElse(isV, func() {
				if b.isScatter {
					kb.StoreVec4U32NT(b.cacheVAddr, caIdx, kb.LoadVec4U32(stVAddr, stIdx))
				} else {
					kb.StoreVec4U32NT(stVAddr, stIdx, kb.LoadVec4U32(b.cacheVAddr, caIdx))
				}
			}, func() {
				if b.isScatter {
					kb.StoreVec4U32NT(b.cacheKAddr, caIdx, kb.LoadVec4U32(stKAddr, stIdx))
				} else {
					kb.StoreVec4U32NT(stKAddr, stIdx, kb.LoadVec4U32(b.cacheKAddr, caIdx))
				}
			})
		}, func() {
			copyBufV4(stKAddr, b.cacheKAddr, b.kV4)
			copyBufV4(stVAddr, b.cacheVAddr, b.vV4)
		})
		copyBufV4(stKScAddr, b.cacheKScAddr, b.kScV4)
		copyBufV4(stVScAddr, b.cacheVScAddr, b.vScV4)
	})
}

// KVPageScatterSpec scatters Count staged KV pages from host/SysRAM staging into target VRAM slots.
// Grid = (Count, 1, 1), localX = 256.
func KVPageScatterSpec() rdna4.KernelSpec { return BuildKVPageTransferRawSpec(true) }

// KVPageGatherSpec gathers Count newly written KV pages from VRAM slots into host/SysRAM staging.
// Grid = (Count, 1, 1), localX = 256.
func KVPageGatherSpec() rdna4.KernelSpec { return BuildKVPageTransferRawSpec(false) }

// KVCompactEvictedPushConst is the 88-byte kernarg block for KVCompactEvictedPagesSpec.
type KVCompactEvictedPushConst struct {
	UsedBitsAddr    uint64
	PageToSlotAddr  uint64
	OutLogPages     uint64
	IndirectCmd     uint64
	PStart          uint32
	MaxWGs          uint32
	SkipBitsAddr    uint64
	PageToStageAddr uint64
	BaseSlotPtr     uint64
	StageCapP       uint32
	MinRefs         uint32
	RefCntAddr      uint64
	NumWGs          uint32
	Pad             uint32
}

// KVCompactEvictedPagesSpec scans UsedBits [0..PStart-1], filters evicted pages, assigns compact GDDR6 stage slots,
// and emits IndirectCmd {gridX, 1, 1, totalU}. Grid = (max(1, NumWGs), 1, 1), localX = 256.
func KVCompactEvictedPagesSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("kv_compact_evicted_pages", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32,
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU32, ArgTypeU32,
		},
		[]uint32{0, 8, 16, 24, 32, 36, 40, 48, 56, 64, 68, 72, 80, 84})
	b := newKVCompactEvictedBuilder(kb)
	b.emitScanChunks()
	b.emitFinalizeIndirect()
	return kb.Build()
}

type kvCompactEvictedBuilder struct {
	kb                                    *KB
	smemCnt, smemWave                     ir.SharedArray
	vBits, vEvMask, vEvCnt, vDstPos       ir.LocalVar
	vHot, vIsEv                           ir.LocalVar
	lid, lane, subID                      ir.Val
	usedBitsAddr, p2sAddr, outLogAddr     ir.Val
	indAddr, pStart, maxWGs, skipBitsAddr ir.Val
	p2StageAddr, minRefs, refCntAddr      ir.Val
	nWGs, wgID                            ir.Val
	cMSB, stageTagBit, stageCapP, c256    ir.Val
	cInvalid, hasSkip, hasP2S, hasP2Stage ir.Val
	hasCap, hasMinRefs, baseSlot          ir.Val
	wStart, wEnd                          ir.Val
}

func newKVCompactEvictedBuilder(kb *KB) *kvCompactEvictedBuilder {
	smemCnt := kb.DeclareSharedU32(1)
	smemWave := kb.DeclareSharedU32(8)

	vBits := kb.DeclareLocal(ir.TU32, kb.C0)
	vBaseSlot := kb.DeclareLocal(ir.TU32, kb.C0)
	vEvMask := kb.DeclareLocal(ir.TU32, kb.C0)
	vEvCnt := kb.DeclareLocal(ir.TU32, kb.C0)
	vDstPos := kb.DeclareLocal(ir.TU32, kb.C0)
	vHot := kb.DeclareLocal(ir.TU32, kb.C0)
	vIsEv := kb.DeclareLocal(ir.TU32, kb.C0)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	usedBitsAddr := kb.ArgU64(0)
	p2sAddr := kb.ArgU64(1)
	outLogAddr := kb.ArgU64(2)
	indAddr := kb.ArgU64(3)
	pStart := kb.ArgU32(4)
	maxWGs := kb.ArgU32(5)
	skipBitsAddr := kb.ArgU64(6)
	p2StageAddr := kb.ArgU64(7)
	baseSlotPtr := kb.ArgU64(8)
	stageCapRaw := kb.ArgU32(9)
	minRefs := kb.ArgU32(10)
	refCntAddr := kb.ArgU64(11)
	numWGsPC := kb.ArgU32(12)
	nWGs := kb.Select(kb.UGt(numWGsPC, kb.C0), numWGsPC, kb.C1)
	wgID := kb.WGIdX()

	cMSB := kb.U32(0x80000000)
	cLow31 := kb.U32(0x7FFFFFFF)
	stageTagBit := kb.BitAnd(stageCapRaw, cMSB)
	stageCapP := kb.BitAnd(stageCapRaw, cLow31)
	c31 := kb.U32(31)
	c256 := kb.U32(256)
	cInvalid := kb.U32(0xFFFFFFFF)
	cU64Zero := kb.U64(0)
	hasSkip := kb.INeU64(skipBitsAddr, cU64Zero)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasP2Stage := kb.INeU64(p2StageAddr, cU64Zero)
	hasCap := kb.INe(stageCapP, kb.C0)
	hasMinRefs := kb.LogAnd(kb.UGt(minRefs, kb.C0), kb.INeU64(refCntAddr, cU64Zero))

	kb.StoreLocal(vBaseSlot, kb.C0)
	kb.If(kb.INeU64(baseSlotPtr, cU64Zero), func() {
		kb.StoreLocal(vBaseSlot, kb.LoadU32(baseSlotPtr, kb.C3))
	})
	baseSlot := kb.LoadLocal(vBaseSlot)

	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreShared(smemCnt, kb.C0, kb.C0)
	})
	kb.WorkgroupBarrier()

	nWords := kb.Shr(kb.IAdd(pStart, c31), kb.C5)
	wordsPerWG := kb.UDiv(kb.IAdd(nWords, kb.ISub(nWGs, kb.C1)), nWGs)
	wStart := kb.IMul(wgID, wordsPerWG)
	wEndRaw := kb.IAdd(wStart, wordsPerWG)
	wEnd := kb.Select(kb.ULt(wEndRaw, nWords), wEndRaw, nWords)
	return &kvCompactEvictedBuilder{
		kb: kb, smemCnt: smemCnt, smemWave: smemWave,
		vBits: vBits, vEvMask: vEvMask, vEvCnt: vEvCnt, vDstPos: vDstPos,
		vHot: vHot, vIsEv: vIsEv,
		lid: lid, lane: lane, subID: subID,
		usedBitsAddr: usedBitsAddr, p2sAddr: p2sAddr, outLogAddr: outLogAddr,
		indAddr: indAddr, pStart: pStart, maxWGs: maxWGs, skipBitsAddr: skipBitsAddr,
		p2StageAddr: p2StageAddr, minRefs: minRefs, refCntAddr: refCntAddr,
		nWGs: nWGs, wgID: wgID,
		cMSB: cMSB, stageTagBit: stageTagBit, stageCapP: stageCapP, c256: c256,
		cInvalid: cInvalid, hasSkip: hasSkip, hasP2S: hasP2S, hasP2Stage: hasP2Stage,
		hasCap: hasCap, hasMinRefs: hasMinRefs, baseSlot: baseSlot,
		wStart: wStart, wEnd: wEnd,
	}
}

func (b *kvCompactEvictedBuilder) emitFilterWord(w ir.Val) {
	kb := b.kb
	kb.StoreLocal(b.vBits, kb.LoadU32(b.usedBitsAddr, w))
	kb.If(b.hasSkip, func() {
		sk := kb.LoadU32(b.skipBitsAddr, w)
		kb.StoreLocal(b.vBits, kb.BitAnd(kb.LoadLocal(b.vBits), kb.BitXor(sk, b.cInvalid)))
	})
	bits := kb.LoadLocal(b.vBits)
	kb.If(kb.INe(bits, kb.C0), func() {
		pBase := kb.Shl(w, kb.C5)
		kb.ForU32(kb.C0, kb.C32, kb.C1, func(bit ir.Val) {
			mask := kb.Shl(kb.C1, bit)
			kb.If(kb.INe(kb.BitAnd(bits, mask), kb.C0), func() {
				b.emitFilterBit(kb.IAdd(pBase, bit), mask)
			})
		})
	})
}

func (b *kvCompactEvictedBuilder) emitFilterBit(p, mask ir.Val) {
	kb := b.kb
	kb.If(kb.ULt(p, b.pStart), func() {
		kb.IfElse(b.hasP2S, func() {
			kb.StoreLocal(b.vIsEv, kb.Select(kb.IEq(kb.LoadU32(b.p2sAddr, p), b.cInvalid), kb.C1, kb.C0))
		}, func() {
			kb.StoreLocal(b.vIsEv, kb.C1)
		})
		kb.If(kb.INe(kb.LoadLocal(b.vIsEv), kb.C0), func() {
			kb.StoreLocal(b.vHot, kb.C1)
			kb.If(b.hasMinRefs, func() {
				rc := kb.LoadU32(b.refCntAddr, p)
				kb.IfElse(kb.INe(kb.BitAnd(rc, b.cMSB), kb.C0), func() {
					kb.StoreLocal(b.vHot, kb.C2)
				}, func() {
					kb.IfElse(kb.ULt(rc, b.minRefs), func() {
						kb.StoreLocal(b.vHot, kb.C0)
					}, func() {
						kb.StoreU32(b.refCntAddr, p, b.cMSB)
					})
				})
			})
			hotState := kb.LoadLocal(b.vHot)
			kb.IfElse(kb.IEq(hotState, kb.C1), func() {
				kb.StoreLocal(b.vEvMask, kb.BitOr(kb.LoadLocal(b.vEvMask), mask))
				kb.StoreLocal(b.vEvCnt, kb.IAdd(kb.LoadLocal(b.vEvCnt), kb.C1))
			}, func() {
				kb.If(kb.LogAnd(kb.IEq(hotState, kb.C0), b.hasP2Stage), func() {
					kb.StoreU32(b.p2StageAddr, p, b.cInvalid)
				})
			})
		})
	})
}

func (b *kvCompactEvictedBuilder) emitScanChunks() {
	kb := b.kb
	kb.ForU32(b.wStart, b.wEnd, b.c256, func(wChunk ir.Val) {
		kb.StoreLocal(b.vEvMask, kb.C0)
		kb.StoreLocal(b.vEvCnt, kb.C0)
		w := kb.IAdd(wChunk, b.lid)
		kb.If(kb.ULt(w, b.wEnd), func() { b.emitFilterWord(w) })

		evCnt := kb.LoadLocal(b.vEvCnt)
		inWave := kb.SubgroupExclusiveAddU32(evCnt)
		waveTot := kb.SubgroupUAdd(evCnt)
		kb.If(kb.IEq(b.lane, kb.C0), func() {
			kb.StoreShared(b.smemWave, b.subID, waveTot)
		})
		kb.WorkgroupBarrier()

		wavePref := kb.C0
		chunkTot := kb.C0
		for wi := range uint32(8) {
			cwi := kb.U32(wi)
			wv := kb.LoadShared(b.smemWave, cwi)
			wavePref = kb.IAdd(wavePref, kb.Select(kb.ULt(cwi, b.subID), wv, kb.C0))
			chunkTot = kb.IAdd(chunkTot, wv)
		}
		kb.If(kb.UGt(chunkTot, kb.C0), func() {
			kb.If(kb.IEq(b.lid, kb.C0), func() {
				kb.StoreShared(b.smemCnt, kb.C0, kb.AtomicAddGlobalU32(b.indAddr, kb.C4, chunkTot, ir.MemDeviceScope))
			})
			kb.WorkgroupBarrier()
			curCnt := kb.LoadShared(b.smemCnt, kb.C0)
			kb.If(kb.UGt(evCnt, kb.C0), func() {
				evMask := kb.LoadLocal(b.vEvMask)
				kb.StoreLocal(b.vDstPos, kb.IAdd(curCnt, kb.IAdd(wavePref, inWave)))
				pBase := kb.Shl(w, kb.C5)
				kb.ForU32(kb.C0, kb.C32, kb.C1, func(bit ir.Val) {
					mask := kb.Shl(kb.C1, bit)
					kb.If(kb.INe(kb.BitAnd(evMask, mask), kb.C0), func() {
						dstIdx := kb.LoadLocal(b.vDstPos)
						p := kb.IAdd(pBase, bit)
						slot := kb.IAdd(b.baseSlot, dstIdx)
						fits := kb.LogOr(kb.LogNot(b.hasCap), kb.ULt(slot, b.stageCapP))
						kb.If(fits, func() { kb.StoreU32(b.outLogAddr, dstIdx, p) })
						kb.If(b.hasP2Stage, func() {
							kb.StoreU32(b.p2StageAddr, p, kb.Select(fits, kb.BitOr(slot, b.stageTagBit), b.cInvalid))
						})
						kb.StoreLocal(b.vDstPos, kb.IAdd(dstIdx, kb.C1))
					})
				})
			})
		})
		kb.WorkgroupBarrier()
	})
}

func (b *kvCompactEvictedBuilder) emitFinalizeIndirect() {
	kb := b.kb
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		donePrev := kb.AtomicAddGlobalU32(b.indAddr, kb.C5, kb.C1, ir.MemDeviceScope)
		kb.If(kb.IEq(kb.IAdd(donePrev, kb.C1), b.nWGs), func() {
			uRaw := kb.AtomicAddGlobalU32(b.indAddr, kb.C4, kb.C0, ir.MemDeviceScope)
			avail := kb.Select(kb.ULt(b.baseSlot, b.stageCapP), kb.ISub(b.stageCapP, b.baseSlot), kb.C0)
			u := kb.Select(kb.LogAnd(b.hasCap, kb.UGt(uRaw, avail)), avail, uRaw)
			gridX := kb.Select(kb.LogAnd(kb.INe(b.maxWGs, kb.C0), kb.UGt(u, b.maxWGs)), b.maxWGs, u)
			kb.StoreU32(b.indAddr, kb.C0, gridX, ir.MemDeviceScope)
			kb.StoreU32(b.indAddr, kb.C1, kb.C1, ir.MemDeviceScope)
			kb.StoreU32(b.indAddr, kb.C2, kb.C1, ir.MemDeviceScope)
			kb.StoreU32(b.indAddr, kb.C3, u, ir.MemDeviceScope)
			kb.StoreU32(b.indAddr, kb.C4, kb.C0, ir.MemDeviceScope)
			kb.StoreU32(b.indAddr, kb.C5, kb.C0, ir.MemDeviceScope)
		})
	})
}

// QSANormRoPEKVQuantSpec applies Q/K RMSNorm + partial NeoX RoPE(64) + Paged Hadamard Q4_0 / K8V4 KV write.
// Grid = (4, T, 1), localX = 256. Uses QSANormRoPEKVBatchPushConst.
