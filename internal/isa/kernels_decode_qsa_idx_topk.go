package isa

import (
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// QSADecodeTopKPushConst is the shared 96-byte kernarg block for the 3-stage Multi-WG Decode Top-K kernels.
type QSADecodeTopKPushConst struct {
	ScoresAddr       uint64
	GroupMaxAddr     uint64
	HistBufAddr      uint64
	CandBufAddr      uint64
	SelAddr          uint64
	WidthsAddr       uint64
	ChosenBlocksAddr uint64
	LiveBasePosAddr  uint64
	BasePos          uint32
	T                uint32
	NBlocks          uint32
	ResidentCells    uint32
	SelStride        uint32
	TopKBlocks       uint32
	NumPartWGs       uint32
	CandCap          uint32
}

var (
	qsaDecTopKArgTypes = []uint32{
		ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64, ArgTypeU64,
		ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32, ArgTypeU32,
	}
	qsaDecTopKArgOffs = []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 80, 84, 88, 92}
)

type decodeTopKWindow struct {
	basePos, tokPos, minBlk, winBlocks ir.Val
	nGroups, tokWinBlocks, nFullGroups ir.Val
	topKB, resCells                    ir.Val
}

func emitDecodeTopKWindow(kb *KB, vBasePos, vNBlocks ir.LocalVar, t ir.Val) decodeTopKWindow {
	liveBPAddr := kb.ArgU64(7)
	pcBasePos := kb.ArgU32(8)
	tokCount := kb.ArgU32(9)
	pcNBlocks := kb.ArgU32(10)
	resCells := kb.ArgU32(11)
	topKB := kb.ArgU32(13)

	kb.StoreLocal(vBasePos, pcBasePos)
	kb.StoreLocal(vNBlocks, pcNBlocks)
	kb.If(kb.INeU64(liveBPAddr, kb.U64(0)), func() {
		lb := kb.LoadU32(liveBPAddr, kb.C0)
		kb.StoreLocal(vBasePos, lb)
		kb.StoreLocal(vNBlocks, kb.Shr(kb.IAdd(lb, tokCount), kb.C2))
	})
	basePos := kb.LoadLocal(vBasePos)
	nBlocks := kb.LoadLocal(vNBlocks)

	useRes := kb.UGt(resCells, kb.C0)
	endPos := kb.IAdd(basePos, tokCount)
	needSlide := kb.LogAnd(useRes, kb.UGt(endPos, resCells))
	slideDiff := kb.Select(needSlide, kb.ISub(endPos, resCells), kb.C0)
	minBlk := kb.Select(needSlide, kb.Shr(kb.IAdd(slideDiff, kb.C3), kb.C2), kb.C0)
	winBlocks := kb.Select(kb.UGt(nBlocks, minBlk), kb.ISub(nBlocks, minBlk), kb.C0)
	nGroups := kb.Shr(kb.IAdd(winBlocks, kb.C7), kb.C3)

	tokPos := kb.IAdd(basePos, t)
	tokEndBlk := kb.Shr(kb.IAdd(tokPos, kb.C1), kb.C2)
	tokRaw := kb.Select(kb.UGt(tokEndBlk, minBlk), kb.ISub(tokEndBlk, minBlk), kb.C0)
	tokWinBlocks := kb.Select(kb.UGt(tokRaw, winBlocks), winBlocks, tokRaw)
	nFullGroups := kb.Shr(tokWinBlocks, kb.C3)
	return decodeTopKWindow{
		basePos: basePos, tokPos: tokPos, minBlk: minBlk, winBlocks: winBlocks,
		nGroups: nGroups, tokWinBlocks: tokWinBlocks, nFullGroups: nFullGroups,
		topKB: topKB, resCells: resCells,
	}
}

type findThreshArgs struct {
	vAcc, vFound                ir.LocalVar
	smemHist, smemRed, smemCtrl ir.SharedArray
	lid, lane, subID, targetK   ir.Val
}

func emitFindThresh2048(kb *KB, a findThreshArgs) {
	c2047 := kb.U32(2047)
	revBase := kb.Shl(a.lid, kb.C3)
	cSum := kb.C0
	for k := range uint32(8) {
		bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.U32(k)))
		cSum = kb.IAdd(cSum, kb.LoadShared(a.smemHist, bkt))
	}
	kb.StoreShared(a.smemRed, a.lid, cSum)
	wSum := kb.SubgroupUAdd(cSum)
	kb.If(kb.IEq(a.lane, kb.C0), func() {
		kb.StoreShared(a.smemCtrl, kb.IAdd(kb.C8, a.subID), wSum)
	})
	kb.WorkgroupBarrier()

	kb.If(kb.IEq(a.lid, kb.C0), func() {
		kb.StoreShared(a.smemCtrl, kb.C0, kb.C0)
		kb.StoreShared(a.smemCtrl, kb.C1, kb.C0)
		kb.StoreShared(a.smemCtrl, kb.C2, a.targetK)
		kb.StoreLocal(a.vAcc, kb.C0)
		kb.StoreLocal(a.vFound, kb.C0)
		kb.ForU32(kb.C0, kb.C8, kb.C1, func(w ir.Val) {
			findThreshSearchWave(kb, a, c2047, w)
		})
	})
	kb.WorkgroupBarrier()
}

func findThreshSearchWave(kb *KB, a findThreshArgs, c2047, w ir.Val) {
	kb.If(kb.IEq(kb.LoadLocal(a.vFound), kb.C0), func() {
		ws := kb.LoadShared(a.smemCtrl, kb.IAdd(kb.C8, w))
		cur := kb.LoadLocal(a.vAcc)
		nxt := kb.IAdd(cur, ws)
		kb.IfElse(kb.UGe(nxt, a.targetK), func() {
			wBase := kb.Shl(w, kb.C5)
			kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci ir.Val) {
				findThreshSearchChunk(kb, a, c2047, wBase, ci)
			})
		}, func() {
			kb.StoreLocal(a.vAcc, nxt)
		})
	})
}

func findThreshSearchChunk(kb *KB, a findThreshArgs, c2047, wBase, ci ir.Val) {
	kb.If(kb.IEq(kb.LoadLocal(a.vFound), kb.C0), func() {
		chIdx := kb.IAdd(wBase, ci)
		cs := kb.LoadShared(a.smemRed, chIdx)
		cCur := kb.LoadLocal(a.vAcc)
		cNxt := kb.IAdd(cCur, cs)
		kb.IfElse(kb.UGe(cNxt, a.targetK), func() {
			chRevBase := kb.Shl(chIdx, kb.C3)
			kb.ForU32(kb.C0, kb.C8, kb.C1, func(k ir.Val) {
				kb.If(kb.IEq(kb.LoadLocal(a.vFound), kb.C0), func() {
					bkt := kb.ISub(c2047, kb.IAdd(chRevBase, k))
					cnt := kb.LoadShared(a.smemHist, bkt)
					bCur := kb.LoadLocal(a.vAcc)
					bNxt := kb.IAdd(bCur, cnt)
					kb.If(kb.UGe(bNxt, a.targetK), func() {
						kb.StoreShared(a.smemCtrl, kb.C0, bkt)
						kb.StoreShared(a.smemCtrl, kb.C1, bCur)
						kb.StoreShared(a.smemCtrl, kb.C2, kb.ISub(a.targetK, bCur))
						kb.StoreLocal(a.vFound, kb.C1)
					})
					kb.StoreLocal(a.vAcc, bNxt)
				})
			})
		}, func() {
			kb.StoreLocal(a.vAcc, cNxt)
		})
	})
}

// QSADecodeTopKHistSpec (Stage 1 of Multi-WG Exact FP16 Top-K). Grid = (64, T, 1), localX = 256.
func QSADecodeTopKHistSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_topk_hist", localX, qsaDecTopKArgTypes, qsaDecTopKArgOffs)
	smemHist := kb.DeclareSharedU32(2048)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)

	wgX := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	tokCount := kb.ArgU32(9)
	kb.If(kb.ULt(t, tokCount), func() {
		win := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		kb.If(kb.LogAnd(kb.UGt(win.tokWinBlocks, win.topKB), kb.UGe(win.nFullGroups, win.topKB)), func() {
			gmAddr := kb.ArgU64(1)
			histAddr := kb.ArgU64(2)
			numPart := kb.ArgU32(14)

			c256 := kb.U32(256)
			c2048 := kb.U32(2048)
			c2052 := kb.U32(2052)
			c7FFF := kb.U32(0x7FFF)
			cfClampHi := kb.F32(65504.0)

			kb.ForU32(lid, c2048, c256, func(i ir.Val) { kb.StoreShared(smemHist, i, kb.C0) })
			kb.WorkgroupBarrier()
			gmBase := kb.IMul(t, win.nGroups)
			startG := kb.IAdd(kb.Shl(wgX, kb.C8), lid)
			strideG := kb.Shl(numPart, kb.C8)
			kb.ForU32(startG, win.nFullGroups, strideG, func(g ir.Val) {
				gm := kb.FClamp(kb.LoadF32(gmAddr, kb.IAdd(gmBase, g)), kb.CF0, cfClampHi)
				bkt := kb.Shr(kb.BitAnd(kb.F32ToFP16Bits(gm), c7FFF), kb.C4)
				_ = kb.AtomicAddSharedU32(smemHist, bkt, kb.C1)
			})
			kb.WorkgroupBarrier()
			histBase := kb.IMul(t, c2052)
			kb.ForU32(lid, c2048, c256, func(b ir.Val) {
				c := kb.LoadShared(smemHist, b)
				kb.If(kb.UGt(c, kb.C0), func() {
					_ = kb.AtomicAddGlobalU32(histAddr, kb.IAdd(histBase, b), c, ir.MemDeviceScope)
				})
			})
		})
	})
	return kb.Build()
}

// QSADecodeTopKFilterSpec (Stage 2 of Multi-WG Exact FP16 Top-K). Grid = (64, T, 1), localX = 256.
func QSADecodeTopKFilterSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_topk_filter", localX, qsaDecTopKArgTypes, qsaDecTopKArgOffs)
	smemHist := kb.DeclareSharedU32(2048)
	smemRed := kb.DeclareSharedU32(256)
	smemCtrl := kb.DeclareSharedU32(16)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)
	vAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)

	wgX := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	tokCount := kb.ArgU32(9)
	kb.If(kb.ULt(t, tokCount), func() {
		win := emitDecodeTopKWindow(kb, vBasePos, vNBlocks, t)
		kb.If(kb.UGt(win.tokWinBlocks, win.topKB), func() {
			emitDecodeTopKFilterBody(kb, findThreshArgs{
				vAcc: vAcc, vFound: vFound, smemHist: smemHist, smemRed: smemRed, smemCtrl: smemCtrl,
				lid: lid, lane: lane, subID: subID, targetK: win.topKB,
			}, win, wgX, t)
		})
	})
	return kb.Build()
}

func emitDecodeTopKFilterBody(kb *KB, ft findThreshArgs, win decodeTopKWindow, wgX, t ir.Val) {
	scAddr := kb.ArgU64(0)
	gmAddr := kb.ArgU64(1)
	histAddr := kb.ArgU64(2)
	candAddr := kb.ArgU64(3)
	numPart := kb.ArgU32(14)
	candCap := kb.ArgU32(15)

	c256 := kb.U32(256)
	c2048 := kb.U32(2048)
	c2050 := kb.U32(2050)
	c2052 := kb.U32(2052)
	c7FFF := kb.U32(0x7FFF)
	cfClampHi := kb.F32(65504.0)

	histBase := kb.IMul(t, c2052)
	kb.IfElse(kb.UGe(win.nFullGroups, win.topKB), func() {
		kb.ForU32(ft.lid, c2048, c256, func(b ir.Val) {
			kb.StoreShared(ft.smemHist, b, kb.LoadU32(histAddr, kb.IAdd(histBase, b)))
		})
		kb.WorkgroupBarrier()
		emitFindThresh2048(kb, ft)
	}, func() {
		kb.If(kb.IEq(ft.lid, kb.C0), func() { kb.StoreShared(ft.smemCtrl, kb.C0, kb.C0) })
		kb.WorkgroupBarrier()
	})
	gmFloorBkt := kb.LoadShared(ft.smemCtrl, kb.C0)
	gmBase := kb.IMul(t, win.nGroups)
	nValidGroups := kb.Shr(kb.IAdd(win.tokWinBlocks, kb.C7), kb.C3)
	candBase := kb.IMul(t, kb.Shl(candCap, kb.C1))
	cntIdx := kb.IAdd(histBase, c2048)
	ovfIdx := kb.IAdd(histBase, c2050)
	startG := kb.IAdd(kb.Shl(wgX, kb.C8), ft.lid)
	strideG := kb.Shl(numPart, kb.C8)
	kb.ForU32(startG, nValidGroups, strideG, func(g ir.Val) {
		gm := kb.FClamp(kb.LoadF32(gmAddr, kb.IAdd(gmBase, g)), kb.CF0, cfClampHi)
		gmBkt := kb.Shr(kb.BitAnd(kb.F32ToFP16Bits(gm), c7FFF), kb.C4)
		hit := kb.LogOr(kb.UGe(gmBkt, gmFloorBkt), kb.IEq(g, win.nFullGroups))
		kb.If(hit, func() {
			sv4 := kb.LoadVec4U32NT(scAddr, kb.IAdd(gmBase, g))
			bStart := kb.Shl(g, kb.C3)
			var f16Arr, passArr [8]ir.Val
			passCnt := kb.C0
			for wi := range uint32(4) {
				w := kb.Extract(sv4, wi)
				f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, c7FFF))
				f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), c7FFF))
				f16Arr[wi*2+0] = f0
				f16Arr[wi*2+1] = f1
			}
			for j := range uint32(8) {
				locB := kb.IAdd(bStart, kb.U32(j))
				ok := kb.LogAnd(kb.ULt(locB, win.tokWinBlocks), kb.UGe(kb.Shr(f16Arr[j], kb.C4), gmFloorBkt))
				passArr[j] = ok
				passCnt = kb.IAdd(passCnt, kb.Select(ok, kb.C1, kb.C0))
			}
			kb.If(kb.UGt(passCnt, kb.C0), func() {
				curSlot := kb.AtomicAddGlobalU32(histAddr, cntIdx, passCnt, ir.MemDeviceScope)
				for j := range uint32(8) {
					locB := kb.IAdd(bStart, kb.U32(j))
					kb.If(passArr[j], func() {
						kb.IfElse(kb.ULt(curSlot, candCap), func() {
							dst := kb.IAdd(candBase, kb.Shl(curSlot, kb.C1))
							kb.StoreU32(candAddr, dst, f16Arr[j])
							kb.StoreU32(candAddr, kb.IAdd(dst, kb.C1), locB)
						}, func() {
							kb.StoreU32(histAddr, ovfIdx, kb.C1)
						})
					})
					curSlot = kb.IAdd(curSlot, kb.Select(passArr[j], kb.C1, kb.C0))
				}
			})
		})
	})
}

// QSADecodeTopKFinishSpec (Stage 3 of Multi-WG Exact FP16 Top-K). Grid = (T, 1, 1), localX = 256.
func QSADecodeTopKFinishSpec() rdna4.KernelSpec {
	const localX = 256
	kb := NewKB("qsa_decode_topk_finish", localX, qsaDecTopKArgTypes, qsaDecTopKArgOffs)
	b := newDecodeTopKFinishBuilder(kb)
	kb.If(kb.ULt(b.t, b.tokCount), b.emit)
	return kb.Build()
}

type decodeTopKFinishBuilder struct {
	kb                               *KB
	smemHist, smemRed, smemCtrl      ir.SharedArray
	smemSubHist, smemChosen          ir.SharedArray
	vBasePos, vNBlocks, vAcc, vFound ir.LocalVar
	vSubAcc, vSubFound               ir.LocalVar
	t, lid, lane, subID, tokCount    ir.Val
}

func newDecodeTopKFinishBuilder(kb *KB) *decodeTopKFinishBuilder {
	smemHist := kb.DeclareSharedU32(2048)
	smemRed := kb.DeclareSharedU32(256)
	smemCtrl := kb.DeclareSharedU32(16)
	smemSubHist := kb.DeclareSharedU32(16)
	smemChosen := kb.DeclareSharedU32(512)
	vBasePos := kb.DeclareLocal(ir.TU32, kb.C0)
	vNBlocks := kb.DeclareLocal(ir.TU32, kb.C0)
	vAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vFound := kb.DeclareLocal(ir.TU32, kb.C0)
	vSubAcc := kb.DeclareLocal(ir.TU32, kb.C0)
	vSubFound := kb.DeclareLocal(ir.TU32, kb.C0)
	t := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	tokCount := kb.ArgU32(9)
	return &decodeTopKFinishBuilder{
		kb:          kb,
		smemHist:    smemHist,
		smemRed:     smemRed,
		smemCtrl:    smemCtrl,
		smemSubHist: smemSubHist,
		smemChosen:  smemChosen,
		vBasePos:    vBasePos,
		vNBlocks:    vNBlocks,
		vAcc:        vAcc,
		vFound:      vFound,
		vSubAcc:     vSubAcc,
		vSubFound:   vSubFound,
		t:           t,
		lid:         lid,
		lane:        lane,
		subID:       subID,
		tokCount:    tokCount,
	}
}

func (b *decodeTopKFinishBuilder) emit() {
	kb := b.kb
	win := emitDecodeTopKWindow(kb, b.vBasePos, b.vNBlocks, b.t)
	scAddr := kb.ArgU64(0)
	histAddr := kb.ArgU64(2)
	candAddr := kb.ArgU64(3)
	selAddr := kb.ArgU64(4)
	widthsAddr := kb.ArgU64(5)
	chosenAddr := kb.ArgU64(6)
	selStride := kb.ArgU32(12)
	candCap := kb.ArgU32(15)

	cU64Zero := kb.U64(0)
	c15 := kb.U32(15)
	c256 := kb.U32(256)
	c512 := kb.U32(512)
	c2048 := kb.U32(2048)
	c2050 := kb.U32(2050)
	c2052 := kb.U32(2052)
	c7FFF := kb.U32(0x7FFF)

	useRes := kb.UGt(win.resCells, kb.C0)
	resSafe := kb.Select(useRes, win.resCells, kb.C1)
	selBase := kb.IMul(b.t, selStride)

	kb.IfElse(kb.LogNot(kb.UGt(win.tokWinBlocks, win.topKB)), func() {
		startCell := kb.Shl(win.minBlk, kb.C2)
		totalCells := kb.IAdd(kb.ISub(win.tokPos, startCell), kb.C1)
		kb.ForU32(b.lid, totalCells, c256, func(i ir.Val) {
			cell := kb.IAdd(startCell, i)
			phys := kb.Select(useRes, kb.UMod(cell, resSafe), cell)
			kb.StoreU32(selAddr, kb.IAdd(selBase, i), phys)
		})
		kb.If(kb.IEq(b.lid, kb.C0), func() { kb.StoreU32(widthsAddr, b.t, totalCells) })
		kb.If(kb.INeU64(chosenAddr, cU64Zero), func() {
			chBase := kb.IMul(b.t, win.topKB)
			kb.ForU32(b.lid, win.topKB, c256, func(i ir.Val) {
				v := kb.Select(kb.ULt(i, win.tokWinBlocks), kb.IAdd(win.minBlk, i), kb.U32(0xFFFFFFFF))
				kb.StoreU32(chosenAddr, kb.IAdd(chBase, i), v)
			})
		})
	}, func() {
		b.emitLargeWindow(decodeTopKFinishArgs{
			win: win, scAddr: scAddr, histAddr: histAddr, candAddr: candAddr,
			selAddr: selAddr, widthsAddr: widthsAddr, chosenAddr: chosenAddr,
			candCap: candCap, cU64Zero: cU64Zero, c256: c256,
			useRes: useRes, resSafe: resSafe, selBase: selBase,
			c15: c15, c512: c512, c2048: c2048, c2050: c2050, c2052: c2052, c7FFF: c7FFF,
		})
	})
}

type decodeTopKFinishArgs struct {
	win                                             decodeTopKWindow
	scAddr, histAddr, candAddr, selAddr, widthsAddr ir.Val
	chosenAddr, candCap, cU64Zero, c256             ir.Val
	useRes, resSafe, selBase                        ir.Val
	c15, c512, c2048, c2050, c2052, c7FFF           ir.Val
}

func (b *decodeTopKFinishBuilder) emitLargeWindow(a decodeTopKFinishArgs) {
	kb := b.kb
	histBase := kb.IMul(b.t, a.c2052)
	candCnt := kb.LoadU32(a.histAddr, kb.IAdd(histBase, a.c2048))
	ovfFlag := kb.LoadU32(a.histAddr, kb.IAdd(histBase, a.c2050))
	useFastCand := kb.LogAnd(kb.IEq(ovfFlag, kb.C0), kb.LogAnd(kb.UGe(candCnt, a.win.topKB), kb.LogNot(kb.UGt(candCnt, a.candCap))))

	kb.ForU32(b.lid, a.c2048, a.c256, func(i ir.Val) { kb.StoreShared(b.smemHist, i, kb.C0) })
	kb.If(kb.ULt(b.lid, kb.C16), func() {
		kb.StoreShared(b.smemSubHist, b.lid, kb.C0)
		kb.StoreShared(b.smemCtrl, b.lid, kb.C0)
	})
	kb.WorkgroupBarrier()

	candBase := kb.IMul(b.t, kb.Shl(a.candCap, kb.C1))
	gmBase := kb.IMul(b.t, a.win.nGroups)
	nValidGroups := kb.Shr(kb.IAdd(a.win.tokWinBlocks, kb.C7), kb.C3)

	b.emitCoarseAndSubHist(a, decodeTopKHistParams{
		useFastCand: useFastCand, candCnt: candCnt, candBase: candBase,
		gmBase: gmBase, nValidGroups: nValidGroups, c15: a.c15, c7FFF: a.c7FFF,
	})
	threshF16 := kb.LoadShared(b.smemCtrl, kb.C3)
	remTie := kb.LoadShared(b.smemCtrl, kb.C5)
	tieBase := kb.LoadShared(b.smemCtrl, kb.C7)
	b.emitCollectAndSort(a, decodeTopKCollectParams{
		useFastCand: useFastCand, candCnt: candCnt, candBase: candBase,
		gmBase: gmBase, nValidGroups: nValidGroups, c512: a.c512, c7FFF: a.c7FFF,
		threshF16: threshF16, remTie: remTie, tieBase: tieBase,
	})
	b.emitWriteOutputs(a)
}

type decodeTopKHistParams struct {
	useFastCand, candCnt, candBase, gmBase ir.Val
	nValidGroups, c15, c7FFF               ir.Val
}

func (b *decodeTopKFinishBuilder) emitCoarseAndSubHist(a decodeTopKFinishArgs, p decodeTopKHistParams) {
	kb := b.kb
	kb.IfElse(p.useFastCand, func() {
		kb.ForU32(b.lid, p.candCnt, a.c256, func(i ir.Val) {
			f16 := kb.LoadU32(a.candAddr, kb.IAdd(p.candBase, kb.Shl(i, kb.C1)))
			_ = kb.AtomicAddSharedU32(b.smemHist, kb.Shr(f16, kb.C4), kb.C1)
		})
	}, func() {
		kb.ForU32(b.lid, p.nValidGroups, a.c256, func(g ir.Val) {
			sv4 := kb.LoadVec4U32NT(a.scAddr, kb.IAdd(p.gmBase, g))
			bStart := kb.Shl(g, kb.C3)
			for wi := range uint32(4) {
				w := kb.Extract(sv4, wi)
				f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, p.c7FFF))
				f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), p.c7FFF))
				kb.If(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2)), a.win.tokWinBlocks), func() {
					_ = kb.AtomicAddSharedU32(b.smemHist, kb.Shr(f0, kb.C4), kb.C1)
				})
				kb.If(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2+1)), a.win.tokWinBlocks), func() {
					_ = kb.AtomicAddSharedU32(b.smemHist, kb.Shr(f1, kb.C4), kb.C1)
				})
			}
		})
	})
	kb.WorkgroupBarrier()
	emitFindThresh2048(kb, findThreshArgs{
		vAcc: b.vAcc, vFound: b.vFound, smemHist: b.smemHist, smemRed: b.smemRed, smemCtrl: b.smemCtrl,
		lid: b.lid, lane: b.lane, subID: b.subID, targetK: a.win.topKB,
	})
	threshCoarse := kb.LoadShared(b.smemCtrl, kb.C0)
	strictCoarse := kb.LoadShared(b.smemCtrl, kb.C1)
	remCoarse := kb.LoadShared(b.smemCtrl, kb.C2)

	kb.IfElse(p.useFastCand, func() {
		kb.ForU32(b.lid, p.candCnt, a.c256, func(i ir.Val) {
			f16 := kb.LoadU32(a.candAddr, kb.IAdd(p.candBase, kb.Shl(i, kb.C1)))
			kb.If(kb.IEq(kb.Shr(f16, kb.C4), threshCoarse), func() {
				_ = kb.AtomicAddSharedU32(b.smemSubHist, kb.BitAnd(f16, p.c15), kb.C1)
			})
		})
	}, func() {
		kb.ForU32(b.lid, p.nValidGroups, a.c256, func(g ir.Val) {
			sv4 := kb.LoadVec4U32NT(a.scAddr, kb.IAdd(p.gmBase, g))
			bStart := kb.Shl(g, kb.C3)
			for wi := range uint32(4) {
				w := kb.Extract(sv4, wi)
				f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, p.c7FFF))
				f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), p.c7FFF))
				kb.If(kb.LogAnd(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2)), a.win.tokWinBlocks), kb.IEq(kb.Shr(f0, kb.C4), threshCoarse)), func() {
					_ = kb.AtomicAddSharedU32(b.smemSubHist, kb.BitAnd(f0, p.c15), kb.C1)
				})
				kb.If(kb.LogAnd(kb.ULt(kb.IAdd(bStart, kb.U32(wi*2+1)), a.win.tokWinBlocks), kb.IEq(kb.Shr(f1, kb.C4), threshCoarse)), func() {
					_ = kb.AtomicAddSharedU32(b.smemSubHist, kb.BitAnd(f1, p.c15), kb.C1)
				})
			}
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreLocal(b.vSubAcc, kb.C0)
		kb.StoreLocal(b.vSubFound, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C3, kb.Shl(threshCoarse, kb.C4))
		kb.StoreShared(b.smemCtrl, kb.C4, kb.C0)
		kb.StoreShared(b.smemCtrl, kb.C5, remCoarse)
		kb.StoreShared(b.smemCtrl, kb.C6, kb.C0)
		kb.ForU32(kb.C0, kb.C16, kb.C1, func(k ir.Val) {
			kb.If(kb.IEq(kb.LoadLocal(b.vSubFound), kb.C0), func() {
				sb := kb.ISub(p.c15, k)
				cnt := kb.LoadShared(b.smemSubHist, sb)
				cur := kb.LoadLocal(b.vSubAcc)
				nxt := kb.IAdd(cur, cnt)
				kb.If(kb.UGe(nxt, remCoarse), func() {
					kb.StoreShared(b.smemCtrl, kb.C3, kb.BitOr(kb.Shl(threshCoarse, kb.C4), sb))
					kb.StoreShared(b.smemCtrl, kb.C5, kb.ISub(remCoarse, cur))
					kb.StoreShared(b.smemCtrl, kb.C7, kb.IAdd(strictCoarse, cur))
					kb.StoreLocal(b.vSubFound, kb.C1)
				})
				kb.StoreLocal(b.vSubAcc, nxt)
			})
		})
	})
	kb.WorkgroupBarrier()
}

type decodeTopKCollectParams struct {
	useFastCand, candCnt, candBase, gmBase ir.Val
	nValidGroups, c512, c7FFF              ir.Val
	threshF16, remTie, tieBase             ir.Val
}

func (b *decodeTopKFinishBuilder) emitCollectAndSort(a decodeTopKFinishArgs, p decodeTopKCollectParams) {
	kb := b.kb
	emitCollect := func(f16, locB ir.Val) {
		kb.IfElse(kb.UGt(f16, p.threshF16), func() {
			slot := kb.AtomicAddSharedU32(b.smemCtrl, kb.C4, kb.C1)
			kb.If(kb.ULt(slot, a.win.topKB), func() { kb.StoreShared(b.smemChosen, slot, locB) })
		}, func() {
			kb.If(kb.IEq(f16, p.threshF16), func() {
				tSlot := kb.AtomicAddSharedU32(b.smemCtrl, kb.C6, kb.C1)
				kb.If(kb.ULt(tSlot, p.remTie), func() {
					slot := kb.IAdd(p.tieBase, tSlot)
					kb.If(kb.ULt(slot, a.win.topKB), func() { kb.StoreShared(b.smemChosen, slot, locB) })
				})
			})
		})
	}
	kb.IfElse(p.useFastCand, func() {
		kb.ForU32(b.lid, p.candCnt, a.c256, func(i ir.Val) {
			off := kb.IAdd(p.candBase, kb.Shl(i, kb.C1))
			emitCollect(kb.LoadU32(a.candAddr, off), kb.LoadU32(a.candAddr, kb.IAdd(off, kb.C1)))
		})
	}, func() {
		kb.ForU32(b.lid, p.nValidGroups, a.c256, func(g ir.Val) {
			sv4 := kb.LoadVec4U32NT(a.scAddr, kb.IAdd(p.gmBase, g))
			bStart := kb.Shl(g, kb.C3)
			for wi := range uint32(4) {
				w := kb.Extract(sv4, wi)
				f0 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x8000)), kb.C0), kb.C0, kb.BitAnd(w, p.c7FFF))
				f1 := kb.Select(kb.INe(kb.BitAnd(w, kb.U32(0x80000000)), kb.C0), kb.C0, kb.BitAnd(kb.Shr(w, kb.C16), p.c7FFF))
				b0, b1 := kb.IAdd(bStart, kb.U32(wi*2)), kb.IAdd(bStart, kb.U32(wi*2+1))
				kb.If(kb.ULt(b0, a.win.tokWinBlocks), func() { emitCollect(f0, b0) })
				kb.If(kb.ULt(b1, a.win.tokWinBlocks), func() { emitCollect(f1, b1) })
			}
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(a.win.topKB, p.c512), func() {
		for stage := uint32(1); stage <= 9; stage++ {
			cK := kb.U32(uint32(1) << stage)
			for sub := stage; sub >= 1; sub-- {
				jVal := uint32(1) << (sub - 1)
				cJ := kb.U32(jVal)
				low := kb.BitAnd(b.lid, kb.U32(jVal-1))
				high := kb.Shl(kb.Shr(b.lid, kb.U32(sub-1)), kb.U32(sub))
				idx0 := kb.IAdd(high, low)
				idx1 := kb.IAdd(idx0, cJ)
				asc := kb.IEq(kb.BitAnd(idx0, cK), kb.C0)
				v0 := kb.LoadShared(b.smemChosen, idx0)
				v1 := kb.LoadShared(b.smemChosen, idx1)
				swap := kb.Select(asc, kb.UGt(v0, v1), kb.ULt(v0, v1))
				kb.StoreShared(b.smemChosen, idx0, kb.Select(swap, v1, v0))
				kb.StoreShared(b.smemChosen, idx1, kb.Select(swap, v0, v1))
				kb.WorkgroupBarrier()
			}
		}
	})
}

func (b *decodeTopKFinishBuilder) emitWriteOutputs(a decodeTopKFinishArgs) {
	kb := b.kb
	kb.ForU32(b.lid, a.win.topKB, a.c256, func(i ir.Val) {
		bGlob := kb.IAdd(a.win.minBlk, kb.LoadShared(b.smemChosen, i))
		cell0 := kb.Shl(bGlob, kb.C2)
		out0 := kb.IAdd(a.selBase, kb.Shl(i, kb.C2))
		for j := range uint32(4) {
			cell := kb.IAdd(cell0, kb.U32(j))
			phys := kb.Select(a.useRes, kb.UMod(cell, a.resSafe), cell)
			kb.StoreU32(a.selAddr, kb.IAdd(out0, kb.U32(j)), phys)
		}
		kb.If(kb.INeU64(a.chosenAddr, a.cU64Zero), func() {
			kb.StoreU32(a.chosenAddr, kb.IAdd(kb.IMul(b.t, a.win.topKB), i), bGlob)
		})
	})
	tailStart := kb.Shl(kb.IAdd(a.win.minBlk, a.win.tokWinBlocks), kb.C2)
	tailCnt := kb.Select(kb.LogNot(kb.UGt(tailStart, a.win.tokPos)), kb.IAdd(kb.ISub(a.win.tokPos, tailStart), kb.C1), kb.C0)
	topCells := kb.Shl(a.win.topKB, kb.C2)
	kb.If(kb.ULt(b.lid, tailCnt), func() {
		cell := kb.IAdd(tailStart, b.lid)
		phys := kb.Select(a.useRes, kb.UMod(cell, a.resSafe), cell)
		kb.StoreU32(a.selAddr, kb.IAdd(a.selBase, kb.IAdd(topCells, b.lid)), phys)
	})
	kb.If(kb.IEq(b.lid, kb.C0), func() {
		kb.StoreU32(a.widthsAddr, b.t, kb.IAdd(topCells, tailCnt))
	})
}
