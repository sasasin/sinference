package isa

import (
	"math"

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
	c128 := kb.U32(128)
	c127 := kb.U32(127)

	kb.ForU32(wgX, lim, stride, func(idx ir.Val) {
		kb.IfElse(kb.INeU64(basePosPtr, cU64Zero), func() {
			bp := kb.LoadU32(basePosPtr, kb.C0)
			lp := kb.IAdd(kb.Shr(bp, kb.C2), idx)
			kb.StoreLocal(vStPage, lp)
			kb.StoreLocal(vSlotVar, kb.LoadU32(slotMapAddr, lp))
		}, func() {
			kb.StoreLocal(vStPage, kb.IAdd(stageBasePage, idx))
			kb.If(kb.INeU64(logMapAddr, cU64Zero), func() {
				kb.StoreLocal(vStPage, kb.LoadU32(logMapAddr, idx))
			})
			spTmp := kb.LoadLocal(vStPage)
			isLinearSlot := kb.INe(kb.BitAnd(flags, kb.C8), kb.C0)
			kb.IfElse(isLinearSlot, func() {
				kb.StoreLocal(vSlotVar, kb.IAdd(stageBasePage, idx))
			}, func() {
				slotIdx := kb.Select(kb.INe(kb.BitAnd(flags, kb.C4), kb.C0), spTmp, idx)
				kb.StoreLocal(vSlotVar, kb.LoadU32(slotMapAddr, slotIdx))
			})
		})
		stPage := kb.LoadLocal(vStPage)
		vSlot := kb.LoadLocal(vSlotVar)

		kb.StoreLocal(vStK, stageKAddr)
		kb.StoreLocal(vStV, stageVAddr)
		kb.StoreLocal(vStKSc, stageKScAddr)
		kb.StoreLocal(vStVSc, stageVScAddr)
		kb.StoreLocal(vLocalPage, stPage)
		kb.If(kb.INe(kb.BitAnd(flags, kb.C1), kb.C0), func() {
			dirBase := kb.Shl(kb.Shr(stPage, cSegShift), kb.C2)
			kb.StoreLocal(vStK, kb.LoadU64(stageKAddr, dirBase))
			kb.StoreLocal(vStV, kb.LoadU64(stageKAddr, kb.IAdd(dirBase, kb.C1)))
			kb.StoreLocal(vStKSc, kb.LoadU64(stageKAddr, kb.IAdd(dirBase, kb.C2)))
			kb.StoreLocal(vStVSc, kb.LoadU64(stageKAddr, kb.IAdd(dirBase, kb.C3)))
			kb.StoreLocal(vLocalPage, kb.BitAnd(stPage, cSegMask))
		})
		stKAddr := kb.LoadLocal(vStK)
		stVAddr := kb.LoadLocal(vStV)
		stKScAddr := kb.LoadLocal(vStKSc)
		stVScAddr := kb.LoadLocal(vStVSc)
		stLocalPage := kb.LoadLocal(vLocalPage)

		copyBufV4 := func(stAddr, caAddr, nV4 ir.Val) {
			stBase := kb.IMul(stLocalPage, nV4)
			caBase := kb.IMul(vSlot, nV4)
			kb.ForU32(lid, nV4, c256, func(j ir.Val) {
				if isScatter {
					kb.StoreVec4U32NT(caAddr, kb.IAdd(caBase, j), kb.LoadVec4U32(stAddr, kb.IAdd(stBase, j)))
				} else {
					kb.StoreVec4U32NT(stAddr, kb.IAdd(stBase, j), kb.LoadVec4U32(caAddr, kb.IAdd(caBase, j)))
				}
			})
		}

		kb.IfElse(kb.LogAnd(kb.IEq(kV4, c128), kb.IEq(vV4, c128)), func() {
			isV := kb.UGe(lid, c128)
			j := kb.BitAnd(lid, c127)
			stIdx := kb.IAdd(kb.IMul(stLocalPage, c128), j)
			caIdx := kb.IAdd(kb.IMul(vSlot, c128), j)
			kb.IfElse(isV, func() {
				if isScatter {
					kb.StoreVec4U32NT(cacheVAddr, caIdx, kb.LoadVec4U32(stVAddr, stIdx))
				} else {
					kb.StoreVec4U32NT(stVAddr, stIdx, kb.LoadVec4U32(cacheVAddr, caIdx))
				}
			}, func() {
				if isScatter {
					kb.StoreVec4U32NT(cacheKAddr, caIdx, kb.LoadVec4U32(stKAddr, stIdx))
				} else {
					kb.StoreVec4U32NT(stKAddr, stIdx, kb.LoadVec4U32(cacheKAddr, caIdx))
				}
			})
		}, func() {
			copyBufV4(stKAddr, cacheKAddr, kV4)
			copyBufV4(stVAddr, cacheVAddr, vV4)
		})
		copyBufV4(stKScAddr, cacheKScAddr, kScV4)
		copyBufV4(stVScAddr, cacheVScAddr, vScV4)
	})
	return kb.Build()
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

	kb.ForU32(wStart, wEnd, c256, func(wChunk ir.Val) {
		kb.StoreLocal(vEvMask, kb.C0)
		kb.StoreLocal(vEvCnt, kb.C0)
		w := kb.IAdd(wChunk, lid)
		kb.If(kb.ULt(w, wEnd), func() {
			kb.StoreLocal(vBits, kb.LoadU32(usedBitsAddr, w))
			kb.If(hasSkip, func() {
				sk := kb.LoadU32(skipBitsAddr, w)
				kb.StoreLocal(vBits, kb.BitAnd(kb.LoadLocal(vBits), kb.BitXor(sk, cInvalid)))
			})
			bits := kb.LoadLocal(vBits)
			kb.If(kb.INe(bits, kb.C0), func() {
				pBase := kb.Shl(w, kb.C5)
				kb.ForU32(kb.C0, kb.C32, kb.C1, func(bit ir.Val) {
					mask := kb.Shl(kb.C1, bit)
					kb.If(kb.INe(kb.BitAnd(bits, mask), kb.C0), func() {
						p := kb.IAdd(pBase, bit)
						kb.If(kb.ULt(p, pStart), func() {
							kb.IfElse(hasP2S, func() {
								kb.StoreLocal(vIsEv, kb.Select(kb.IEq(kb.LoadU32(p2sAddr, p), cInvalid), kb.C1, kb.C0))
							}, func() {
								kb.StoreLocal(vIsEv, kb.C1)
							})
							kb.If(kb.INe(kb.LoadLocal(vIsEv), kb.C0), func() {
								kb.StoreLocal(vHot, kb.C1)
								kb.If(hasMinRefs, func() {
									rc := kb.LoadU32(refCntAddr, p)
									kb.IfElse(kb.INe(kb.BitAnd(rc, cMSB), kb.C0), func() {
										kb.StoreLocal(vHot, kb.C2)
									}, func() {
										kb.IfElse(kb.ULt(rc, minRefs), func() {
											kb.StoreLocal(vHot, kb.C0)
										}, func() {
											kb.StoreU32(refCntAddr, p, cMSB)
										})
									})
								})
								hotState := kb.LoadLocal(vHot)
								kb.IfElse(kb.IEq(hotState, kb.C1), func() {
									kb.StoreLocal(vEvMask, kb.BitOr(kb.LoadLocal(vEvMask), mask))
									kb.StoreLocal(vEvCnt, kb.IAdd(kb.LoadLocal(vEvCnt), kb.C1))
								}, func() {
									kb.If(kb.LogAnd(kb.IEq(hotState, kb.C0), hasP2Stage), func() {
										kb.StoreU32(p2StageAddr, p, cInvalid)
									})
								})
							})
						})
					})
				})
			})
		})

		evCnt := kb.LoadLocal(vEvCnt)
		inWave := kb.SubgroupExclusiveAddU32(evCnt)
		waveTot := kb.SubgroupUAdd(evCnt)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreShared(smemWave, subID, waveTot)
		})
		kb.WorkgroupBarrier()

		wavePref := kb.C0
		chunkTot := kb.C0
		for wi := uint32(0); wi < 8; wi++ {
			cwi := kb.U32(wi)
			wv := kb.LoadShared(smemWave, cwi)
			wavePref = kb.IAdd(wavePref, kb.Select(kb.ULt(cwi, subID), wv, kb.C0))
			chunkTot = kb.IAdd(chunkTot, wv)
		}
		kb.If(kb.UGt(chunkTot, kb.C0), func() {
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreShared(smemCnt, kb.C0, kb.AtomicAddGlobalU32(indAddr, kb.C4, chunkTot, ir.MemDeviceScope))
			})
			kb.WorkgroupBarrier()
			curCnt := kb.LoadShared(smemCnt, kb.C0)
			kb.If(kb.UGt(evCnt, kb.C0), func() {
				evMask := kb.LoadLocal(vEvMask)
				kb.StoreLocal(vDstPos, kb.IAdd(curCnt, kb.IAdd(wavePref, inWave)))
				pBase := kb.Shl(w, kb.C5)
				kb.ForU32(kb.C0, kb.C32, kb.C1, func(bit ir.Val) {
					mask := kb.Shl(kb.C1, bit)
					kb.If(kb.INe(kb.BitAnd(evMask, mask), kb.C0), func() {
						dstIdx := kb.LoadLocal(vDstPos)
						p := kb.IAdd(pBase, bit)
						slot := kb.IAdd(baseSlot, dstIdx)
						fits := kb.LogOr(kb.LogNot(hasCap), kb.ULt(slot, stageCapP))
						kb.If(fits, func() {
							kb.StoreU32(outLogAddr, dstIdx, p)
						})
						kb.If(hasP2Stage, func() {
							kb.StoreU32(p2StageAddr, p, kb.Select(fits, kb.BitOr(slot, stageTagBit), cInvalid))
						})
						kb.StoreLocal(vDstPos, kb.IAdd(dstIdx, kb.C1))
					})
				})
			})
		})
		kb.WorkgroupBarrier()
	})

	kb.If(kb.IEq(lid, kb.C0), func() {
		donePrev := kb.AtomicAddGlobalU32(indAddr, kb.C5, kb.C1, ir.MemDeviceScope)
		kb.If(kb.IEq(kb.IAdd(donePrev, kb.C1), nWGs), func() {
			uRaw := kb.AtomicAddGlobalU32(indAddr, kb.C4, kb.C0, ir.MemDeviceScope)
			avail := kb.Select(kb.ULt(baseSlot, stageCapP), kb.ISub(stageCapP, baseSlot), kb.C0)
			u := kb.Select(kb.LogAnd(hasCap, kb.UGt(uRaw, avail)), avail, uRaw)
			gridX := kb.Select(kb.LogAnd(kb.INe(maxWGs, kb.C0), kb.UGt(u, maxWGs)), maxWGs, u)
			kb.StoreU32(indAddr, kb.C0, gridX, ir.MemDeviceScope)
			kb.StoreU32(indAddr, kb.C1, kb.C1, ir.MemDeviceScope)
			kb.StoreU32(indAddr, kb.C2, kb.C1, ir.MemDeviceScope)
			kb.StoreU32(indAddr, kb.C3, u, ir.MemDeviceScope)
			kb.StoreU32(indAddr, kb.C4, kb.C0, ir.MemDeviceScope)
			kb.StoreU32(indAddr, kb.C5, kb.C0, ir.MemDeviceScope)
		})
	})
	return kb.Build()
}

// QSANormRoPEKVQuantSpec applies Q/K RMSNorm + partial NeoX RoPE(64) + Paged Hadamard Q4_0 / K8V4 KV write.
// Grid = (4, T, 1), localX = 256. Uses QSANormRoPEKVBatchPushConst.
func QSANormRoPEKVQuantSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_norm_rope_kv_quant", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeF32, ArgTypeU32, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 76, 80, 88, 96, 104, 108, 112})

	vBP := kb.DeclareLocal(ir.TU32, kb.C0)
	vVPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vRopePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vFreq := kb.DeclareLocal(ir.TF32, kb.CF0)

	wg := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	h := kb.IAdd(kb.Shl(wg, kb.C3), subID)
	c26 := kb.U32(26)

	kb.If(kb.ULt(h, c26), func() {
		qFullAddr := kb.ArgU64(0)
		kInAddr := kb.ArgU64(1)
		vInAddr := kb.ArgU64(2)
		qNormAddr := kb.ArgU64(3)
		kNormAddr := kb.ArgU64(4)
		kCacheAddr := kb.ArgU64(5)
		vCacheAddr := kb.ArgU64(6)
		kScAddr := kb.ArgU64(7)
		vScAddr := kb.ArgU64(8)
		basePosPC := kb.ArgU32(9)
		resCells := kb.ArgU32(10)
		basePosPtrAddr := kb.ArgU64(11)
		p2sAddr := kb.ArgU64(12)
		invFreqAddr := kb.ArgU64(13)
		mscalePC := kb.ArgF32(14)
		kvFlags := kb.ArgU32(15)
		pos3DAddr := kb.ArgU64(16)

		cU64Zero := kb.U64(0)
		kb.StoreLocal(vBP, basePosPC)
		kb.If(kb.INeU64(basePosPtrAddr, cU64Zero), func() {
			kb.StoreLocal(vBP, kb.LoadU32(basePosPtrAddr, kb.C0))
		})
		pos := kb.IAdd(kb.LoadLocal(vBP), tok)

		kb.StoreLocal(vVPage, kb.Shr(kb.UMod(pos, resCells), kb.C2))
		kb.If(kb.INeU64(p2sAddr, cU64Zero), func() {
			kb.StoreLocal(vVPage, kb.LoadU32(p2sAddr, kb.Shr(pos, kb.C2)))
		})
		vPage := kb.LoadLocal(vVPage)
		subCell := kb.BitAnd(pos, kb.C3)

		c24 := kb.U32(24)
		c64 := kb.U32(64)
		c256 := kb.U32(256)
		c512 := kb.U32(512)
		c12288 := kb.U32(24 * 512)
		cFF := kb.U32(0xFF)
		cF := kb.U32(0xF)
		cfInv256 := kb.F32(1.0 / 256.0)
		cf127 := kb.F32(127.0)
		cfNeg127 := kb.F32(-127.0)
		cf7 := kb.F32(7.0)
		cfNeg8 := kb.F32(-8.0)
		cf8 := kb.F32(8.0)
		cfEps := kb.F32(1e-6)
		cfMinSc := kb.F32(1e-12)
		cfLogFreqStep := kb.F32(float32(math.Log(1e7) * (-2.0 / 64.0)))

		kb.IfElse(kb.INeU64(invFreqAddr, cU64Zero), func() {
			kb.StoreLocal(vFreq, kb.LoadF32(invFreqAddr, lane))
		}, func() {
			kb.StoreLocal(vFreq, kb.Exp(kb.FMul(kb.U32ToF32(lane), cfLogFreqStep)))
		})
		freq := kb.LoadLocal(vFreq)
		mscale := kb.Select(kb.FGt(mscalePC, kb.CF0), mscalePC, kb.CF1)
		ropePos := emitMRoPEPos(kb, vRopePos, pos3DAddr, tok, lane, pos)
		theta := kb.FMul(kb.U32ToF32(ropePos), freq)
		cRaw, sRaw := emitCosSinHighPrec(kb, theta)
		cv := kb.FMul(cRaw, mscale)
		sv := kb.FMul(sRaw, mscale)

		isPack4Leader := kb.IEq(kb.BitAnd(lane, kb.C3), kb.C0)
		pack4Col := kb.Shr(lane, kb.C2)
		isPack8Leader := kb.IEq(kb.BitAnd(lane, kb.C7), kb.C0)
		pack8Col := kb.Shr(lane, kb.C3)

		quantQ4Store := func(dstDataAddr, dstScAddr, cellHead ir.Val, vals [8]ir.Val) {
			rot := emitFWHT256Strided(kb, lane, vals)
			dataBase := kb.IMul(cellHead, kb.C32)
			scBase := kb.Shl(cellHead, kb.C2)
			var sc [8]ir.Val
			for j := uint32(0); j < 8; j++ {
				mx := kb.SubgroupFMax(kb.FAbs(rot[j]))
				s := kb.FMax(kb.FDiv(mx, cf7), cfMinSc)
				sc[j] = s
				scaled := kb.FMul(rot[j], kb.FDiv(kb.CF1, s))
				adj := kb.FAdd(kb.FClamp(kb.Rndne(scaled), cfNeg8, cf7), cf8)
				q0 := kb.BitAnd(kb.F32ToU32(adj), cF)
				p2 := kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C4))
				p4 := kb.BitOr(p2, kb.Shl(kb.SubgroupShuffleXor(p2, kb.C2), kb.C8))
				p8 := kb.BitOr(p4, kb.Shl(kb.SubgroupShuffleXor(p4, kb.C4), kb.C16))
				kb.If(isPack8Leader, func() {
					kb.StoreU32(dstDataAddr, kb.IAdd(dataBase, kb.IAdd(kb.U32(j*4), pack8Col)), p8)
				})
			}
			kb.If(kb.IEq(lane, kb.C0), func() {
				for p := uint32(0); p < 4; p++ {
					kb.StoreU32(dstScAddr, kb.IAdd(scBase, kb.U32(p)), kb.PackHalf2x16(sc[p*2], sc[p*2+1]))
				}
			})
		}

		quantS8Store := func(dstAddr, baseU32, invSc ir.Val, vals [8]ir.Val) {
			for j := uint32(0); j < 8; j++ {
				scaled := kb.FMul(vals[j], invSc)
				adj := kb.Select(kb.FLt(scaled, kb.CF0), kb.FSub(scaled, kb.CFHalf), kb.FAdd(scaled, kb.CFHalf))
				s32 := kb.F32ToS32(kb.FClamp(adj, cfNeg127, cf127))
				q0 := kb.BitAnd(kb.BitcastU32(s32), cFF)
				pk := kb.BitOr(
					kb.BitOr(q0, kb.Shl(kb.SubgroupShuffleXor(q0, kb.C1), kb.C8)),
					kb.BitOr(kb.Shl(kb.SubgroupShuffleXor(q0, kb.C2), kb.C16), kb.Shl(kb.SubgroupShuffleXor(q0, kb.C3), c24)),
				)
				kb.If(isPack4Leader, func() {
					kb.StoreU32(dstAddr, kb.IAdd(baseU32, kb.IAdd(kb.U32(j*8), pack4Col)), pk)
				})
			}
		}

		kb.IfElse(kb.ULt(h, c24), func() {
			qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(h, c512))
			var v [8]ir.Val
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				v[j] = kb.LoadF32(qFullAddr, kb.IAdd(qBase, d))
				sq = kb.FMA(v[j], v[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				v[j] = kb.FMul(kb.FMul(v[j], kb.LoadF32(qNormAddr, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(v[0], cv), kb.FMul(v[1], sv))
			r1 := kb.FAdd(kb.FMul(v[0], sv), kb.FMul(v[1], cv))
			v[0], v[1] = r0, r1
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				kb.StoreF32(qFullAddr, kb.IAdd(qBase, d), v[j])
			}
		}, func() {
			kvh := kb.ISub(h, c24)
			kvBase := kb.IAdd(kb.IMul(tok, c512), kb.IMul(kvh, c256))
			cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(vPage, kb.C1), kvh), kb.C2), subCell)

			var kv [8]ir.Val
			sq := kb.CF0
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				kv[j] = kb.LoadF32(kInAddr, kb.IAdd(kvBase, d))
				sq = kb.FMA(kv[j], kv[j], sq)
			}
			invRMS := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(sq), cfInv256), cfEps)))
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				kv[j] = kb.FMul(kb.FMul(kv[j], kb.LoadF32(kNormAddr, d)), invRMS)
			}
			r0 := kb.FSub(kb.FMul(kv[0], cv), kb.FMul(kv[1], sv))
			r1 := kb.FAdd(kb.FMul(kv[0], sv), kb.FMul(kv[1], cv))
			kv[0], kv[1] = r0, r1

			isKQ4 := kb.INe(kb.BitAnd(kvFlags, kb.C4), kb.C0)
			kb.IfElse(isKQ4, func() {
				quantQ4Store(kCacheAddr, kScAddr, cellHead, kv)
			}, func() {
				kMax := kb.CF0
				for j := 0; j < 8; j++ {
					kMax = kb.FMax(kMax, kb.FAbs(kv[j]))
				}
				kScale := kb.FMax(kb.FDiv(kb.SubgroupFMax(kMax), cf127), cfMinSc)
				kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreF32(kScAddr, cellHead, kScale) })
				quantS8Store(kCacheAddr, kb.IMul(cellHead, c64), kb.FDiv(kb.CF1, kScale), kv)
			})

			var vv [8]ir.Val
			for j := uint32(0); j < 8; j++ {
				d := kb.IAdd(lane, kb.U32(j*32))
				vv[j] = kb.LoadF32(vInAddr, kb.IAdd(kvBase, d))
			}
			quantQ4Store(vCacheAddr, vScAddr, cellHead, vv)
		})
	})
	return kb.Build()
}

// QSAAttentionQuantSpec computes causal 12:1 GQA attention over Paged Hadamard Q4_0 / K8V4 KV caches.
// Grid = (24, T, 1), localX = 256. Uses QSAAttentionBatchPushConst.
func QSAAttentionQuantSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_attention_quant", localX,
		[]uint32{
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
			ArgTypeU32, ArgTypeU32, ArgTypeU64, ArgTypeU32, ArgTypeU32,
			ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		},
		[]uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 80, 84, 88, 96, 104, 112, 120})

	smemM := kb.DeclareSharedF32(8)
	smemL := kb.DeclareSharedF32(8)
	smemAcc := kb.DeclareSharedF32(8 * 256)

	cNegHuge := kb.F32(-1e30)
	vMax := kb.DeclareLocal(ir.TF32, cNegHuge)
	vSum := kb.DeclareLocal(ir.TF32, kb.CF0)
	vLogit := kb.DeclareLocal(ir.TF32, kb.CF0)
	vVPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffPage := kb.DeclareLocal(ir.TU32, kb.C0)
	vEffK := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffV := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffKSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	vEffVSc := kb.DeclareLocal(ir.TU64, kb.U64(0))
	var vAcc [8]ir.LocalVar
	for j := 0; j < 8; j++ {
		vAcc[j] = kb.DeclareLocal(ir.TF32, kb.CF0)
	}

	qh := kb.WGIdX()
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	qAddr := kb.ArgU64(0)
	kCacheAddr := kb.ArgU64(1)
	vCacheAddr := kb.ArgU64(2)
	kScAddr := kb.ArgU64(3)
	vScAddr := kb.ArgU64(4)
	selAddr := kb.ArgU64(5)
	widthsAddr := kb.ArgU64(6)
	outAddr := kb.ArgU64(7)
	selStride := kb.ArgU32(8)
	padOutF16 := kb.ArgU32(9)
	p2sAddr := kb.ArgU64(10)
	kvFlags := kb.ArgU32(11)
	sysKAddr := kb.ArgU64(13)
	sysVAddr := kb.ArgU64(14)
	sysKScAddr := kb.ArgU64(15)
	sysVScAddr := kb.ArgU64(16)

	cU64Zero := kb.U64(0)
	cInvalidSlot := kb.U32(0xFFFFFFFF)
	cSegShift := kb.U32(KVSysSegShift)
	cSegMask := kb.U32(KVSysSegMask)
	hasP2S := kb.INeU64(p2sAddr, cU64Zero)
	hasSys := kb.INeU64(sysKAddr, cU64Zero)
	isSysSeg := kb.INe(kb.BitAnd(kvFlags, kb.C8), kb.C0)
	isKQ4 := kb.INe(kb.BitAnd(kvFlags, kb.C4), kb.C0)
	outIsF16 := kb.INe(padOutF16, kb.C0)

	width := kb.LoadU32(widthsAddr, tok)
	selBase := kb.IMul(tok, selStride)

	c12 := kb.U32(12)
	c64 := kb.U32(64)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c6144 := kb.U32(24 * 256)
	c12288 := kb.U32(24 * 512)
	cF := kb.U32(0xF)
	cf8 := kb.F32(8.0)
	cfInvSqrt256 := kb.F32(1.0 / 16.0)

	kvh := kb.UDiv(qh, c12)
	qBase := kb.IAdd(kb.IMul(tok, c12288), kb.IMul(qh, c512))
	var q8 [8]ir.Val
	for j := uint32(0); j < 8; j++ {
		q8[j] = kb.LoadF32(qAddr, kb.IAdd(qBase, kb.IAdd(lane, kb.U32(j*32))))
	}
	qRot := emitFWHT256Strided(kb, lane, q8)
	for j := 0; j < 8; j++ {
		q8[j] = kb.Select(isKQ4, qRot[j], q8[j])
	}

	q4WordInBlk := kb.Shr(lane, kb.C3)
	q4Shift := kb.Shl(kb.BitAnd(lane, kb.C7), kb.C2)
	s8WordInBlk := kb.Shr(lane, kb.C2)
	s8Shift := kb.Shl(kb.BitAnd(lane, kb.C3), kb.C3)

	unpackQ4SubBlockSc := func(scAddr, scBase ir.Val) [8]ir.Val {
		var sc [8]ir.Val
		for p := uint32(0); p < 4; p++ {
			w := kb.LoadU32(scAddr, kb.IAdd(scBase, kb.U32(p)))
			sc[p*2] = kb.UnpackFP16Low(w)
			sc[p*2+1] = kb.UnpackFP16High(w)
		}
		return sc
	}

	kb.ForU32(subID, width, kb.C8, func(si ir.Val) {
		slot := kb.LoadU32(selAddr, kb.IAdd(selBase, si))
		logPage := kb.Shr(slot, kb.C2)
		kb.StoreLocal(vVPage, logPage)
		kb.If(hasP2S, func() {
			kb.StoreLocal(vVPage, kb.LoadU32(p2sAddr, logPage))
		})
		vp := kb.LoadLocal(vVPage)
		isSys := kb.LogAnd(hasSys, kb.IEq(vp, cInvalidSlot))
		kb.StoreLocal(vEffPage, kb.Select(isSys, logPage, vp))
		kb.StoreLocal(vEffK, kb.Select(isSys, sysKAddr, kCacheAddr))
		kb.StoreLocal(vEffV, kb.Select(isSys, sysVAddr, vCacheAddr))
		kb.StoreLocal(vEffKSc, kb.Select(isSys, sysKScAddr, kScAddr))
		kb.StoreLocal(vEffVSc, kb.Select(isSys, sysVScAddr, vScAddr))
		kb.If(kb.LogAnd(isSys, isSysSeg), func() {
			dirBase := kb.Shl(kb.Shr(logPage, cSegShift), kb.C2)
			kb.StoreLocal(vEffPage, kb.BitAnd(logPage, cSegMask))
			kb.StoreLocal(vEffK, kb.LoadU64(sysKAddr, dirBase))
			kb.StoreLocal(vEffV, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C1)))
			kb.StoreLocal(vEffKSc, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C2)))
			kb.StoreLocal(vEffVSc, kb.LoadU64(sysKAddr, kb.IAdd(dirBase, kb.C3)))
		})
		effPage := kb.LoadLocal(vEffPage)
		effK := kb.LoadLocal(vEffK)
		effV := kb.LoadLocal(vEffV)
		effKSc := kb.LoadLocal(vEffKSc)
		effVSc := kb.LoadLocal(vEffVSc)
		cellHead := kb.BitOr(kb.Shl(kb.IAdd(kb.Shl(effPage, kb.C1), kvh), kb.C2), kb.BitAnd(slot, kb.C3))

		kb.IfElse(isKQ4, func() {
			kDataBase := kb.IMul(cellHead, kb.C32)
			kSc := unpackQ4SubBlockSc(effKSc, kb.Shl(cellHead, kb.C2))
			dotPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				w := kb.LoadU32(effK, kb.IAdd(kDataBase, kb.IAdd(kb.U32(j*4), q4WordInBlk)))
				qVal := kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, q4Shift), cF)), cf8)
				dotPart = kb.FMA(q8[j], kb.FMul(qVal, kSc[j]), dotPart)
			}
			kb.StoreLocal(vLogit, kb.FMul(kb.SubgroupFAdd(dotPart), cfInvSqrt256))
		}, func() {
			kDataBase := kb.IMul(cellHead, c64)
			kSc := kb.LoadF32(effKSc, cellHead)
			dotPart := kb.CF0
			for j := uint32(0); j < 8; j++ {
				w := kb.LoadU32(effK, kb.IAdd(kDataBase, kb.IAdd(kb.U32(j*8), s8WordInBlk)))
				qVal := kb.S32ToF32(kb.BitFieldSExtract(w, s8Shift, kb.C8))
				dotPart = kb.FMA(q8[j], qVal, dotPart)
			}
			kb.StoreLocal(vLogit, kb.FMul(kb.FMul(kb.SubgroupFAdd(dotPart), kSc), cfInvSqrt256))
		})
		logit := kb.LoadLocal(vLogit)

		curM := kb.LoadLocal(vMax)
		curL := kb.LoadLocal(vSum)
		newM := kb.FMax(curM, logit)
		alpha := kb.Exp(kb.FSub(curM, newM))
		p := kb.Exp(kb.FSub(logit, newM))
		kb.StoreLocal(vMax, newM)
		kb.StoreLocal(vSum, kb.FMA(curL, alpha, p))

		vDataBase := kb.IMul(cellHead, kb.C32)
		vSc := unpackQ4SubBlockSc(effVSc, kb.Shl(cellHead, kb.C2))
		for j := uint32(0); j < 8; j++ {
			w := kb.LoadU32(effV, kb.IAdd(vDataBase, kb.IAdd(kb.U32(j*4), q4WordInBlk)))
			vVal := kb.FMul(kb.FSub(kb.U32ToF32(kb.BitAnd(kb.Shr(w, q4Shift), cF)), cf8), vSc[j])
			kb.StoreLocal(vAcc[j], kb.FMA(p, vVal, kb.FMul(kb.LoadLocal(vAcc[j]), alpha)))
		}
	})

	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreShared(smemM, subID, kb.LoadLocal(vMax))
		kb.StoreShared(smemL, subID, kb.LoadLocal(vSum))
	})
	subAccBase := kb.IMul(subID, c256)
	for j := uint32(0); j < 8; j++ {
		kb.StoreShared(smemAcc, kb.IAdd(subAccBase, kb.IAdd(lane, kb.U32(j*32))), kb.LoadLocal(vAcc[j]))
	}
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(subID, kb.C0), func() {
		var mArr, lArr [8]ir.Val
		mGlob := cNegHuge
		for w := uint32(0); w < 8; w++ {
			cw := kb.U32(w)
			mArr[w] = kb.LoadShared(smemM, cw)
			lArr[w] = kb.LoadShared(smemL, cw)
			mGlob = kb.FMax(mGlob, mArr[w])
		}
		var scaleW [8]ir.Val
		totL := kb.CF0
		for w := uint32(0); w < 8; w++ {
			sw := kb.Select(kb.FGt(lArr[w], kb.CF0), kb.Exp(kb.FSub(mArr[w], mGlob)), kb.CF0)
			scaleW[w] = sw
			totL = kb.FMA(lArr[w], sw, totL)
		}
		invL := kb.Select(kb.FGt(totL, kb.CF0), kb.FDiv(kb.CF1, totL), kb.CF0)

		var merged [8]ir.Val
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.U32(j*32))
			sumA := kb.CF0
			for w := uint32(0); w < 8; w++ {
				sumA = kb.FMA(kb.LoadShared(smemAcc, kb.IAdd(kb.U32(w*256), d)), scaleW[w], sumA)
			}
			merged[j] = kb.FMul(sumA, invL)
		}
		unrot := emitFWHT256Strided(kb, lane, merged)

		outTokBase := kb.IAdd(kb.IMul(tok, c6144), kb.IMul(qh, c256))
		gateBase := kb.IAdd(qBase, c256)
		isEvenLane := kb.IEq(kb.BitAnd(lane, kb.C1), kb.C0)
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(lane, kb.U32(j*32))
			outVal := kb.FMul(unrot[j], kb.Sigmoid(kb.LoadF32(qAddr, kb.IAdd(gateBase, d))))
			outIdx := kb.IAdd(outTokBase, d)
			kb.IfElse(outIsF16, func() {
				partner := kb.SubgroupShuffleXor(outVal, kb.C1)
				kb.If(isEvenLane, func() {
					kb.StoreU32(outAddr, kb.Shr(outIdx, kb.C1), kb.PackHalf2x16(outVal, partner))
				})
			}, func() {
				kb.StoreF32(outAddr, outIdx, outVal)
			})
		}
	})
	return kb.Build()
}
