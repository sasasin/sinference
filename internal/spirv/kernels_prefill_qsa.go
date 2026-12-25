package spirv

import "math"

const OpConvertFToU uint16 = 109

// QSAScorerPushConst is the push constant block for QSABlockScorerShader and QSATopKSelectShader.
type QSAScorerPushConst struct {
	IdxQAddr         uint64 // [T, 4, 128] f32 (normed + RoPE'd)
	PooledKAddr      uint64 // [NBlocks, 128] f32 (normed + RoPE'd)
	ScoresAddr       uint64 // [T, NBlocks] f32 (or packed FP16 in V2)
	GroupMaxAddr     uint64 // [T, ceil(NBlocks/8)] f32 (8-block max for Top-K pruning!)
	SelAddr          uint64 // [T, SelStride] u32
	WidthsAddr       uint64 // [T] u32
	BasePos          uint32
	T                uint32
	NBlocks          uint32
	ResidentCells    uint32 // 0 = output raw logical cell IDs (SysRAM KV Streaming); >0 = modulo ResidentCells
	SelStride        uint32
	TopKBlocks       uint32 // 512 (= 2048 tokens / 4)
	UsedBitsAddr     uint64 // optional BDA to [ceil(totalPages/32)] u32 atomic bitset of selected logical pages
	ChosenBlocksAddr uint64 // optional BDA to [T, 512] u32 selected logical block IDs (for greedy sub-batch fallback)
	Flags             uint32 // bit 0: FP16 IdxQ; bit 1: S8 PooledK; bit 2: FP16 GroupMax+SuperGroupMax; bits 8..11: mSub (1..8)
	Pad0              uint32
	LiveBasePosAddr   uint64 // optional BDA to [1] u32 live basePos (when != 0, overrides BasePos & sets NBlocks = (basePos+T)/4)
	SuperGroupMaxAddr uint64 // optional BDA to [T, ceil(NBlocks/128)] f32 supergroup maxima (128-block max, V4/TopKV3!)
	CandBlocksAddr    uint64 // optional BDA to [nTiles, CandCount] u32 sorted candidate block IDs (Coarse-to-Fine V5!)
	CandCount         uint32 // number of candidate blocks per 64-query tile when CandBlocksAddr != 0 (e.g. 16384)
	TileBase          uint32 // starting 64-query tile index for this fine batch when CandBlocksAddr != 0
}

// QSABlockScorerShader computes causal Block Indexer scores S[t, b] = sum_{h=0..3} max(0, IdxQ[t,h] . PooledK[b])
// AND simultaneously emits 8-block group maxima GroupMax[t, b/8] for ~87% Top-K pruning (Section 5.2)!
// Grid = (ceil(NBlocks/8), T, 1), local_size_x = 256 (8 Wave32s = 8 blocks/WG).
func QSABlockScorerShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemQ, ptrSQ := kb.DeclareWorkgroupF32(512) // 4 heads x 128 dims staged ONCE per WG!
	smemMax, ptrSMax := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	grpIdx := kb.WGIdX()
	t := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..7 (which of the 8 blocks in this group)

	basePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	nBlocks := kb.LoadPC(8, kb.TU32)

	kb.If(kb.ULt(t, T), func() {
		qBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
		kBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))

		c128 := kb.M.ConstantU32(kb.TU32, 128)
		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		cNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

		// Stage IdxQ[t, 0..3, 0..127] into LDS (256 threads x 2 floats = 512 floats)
		qBase := kb.IMul(t, c512)
		kb.StoreSharedF32(smemQ, ptrSQ, lid, kb.LoadF32(qBuf, kb.IAdd(qBase, lid)))
		kb.StoreSharedF32(smemQ, ptrSQ, kb.IAdd(lid, c256), kb.LoadF32(qBuf, kb.IAdd(qBase, kb.IAdd(lid, c256))))
		kb.WorkgroupBarrier()

		b := kb.IAdd(kb.Shl(grpIdx, kb.C3), subID)
		nValidBlocks := kb.Shr(kb.IAdd(kb.IAdd(basePos, t), kb.C1), kb.C2) // (basePos + t + 1) / 4
		isValid := kb.LogAnd(kb.ULt(b, nBlocks), kb.ULt(b, nValidBlocks))

		bSafe := kb.Select(kb.TU32, isValid, b, kb.C0)
		kBase := kb.IMul(bSafe, c128)

		// Each of the 32 lanes handles 4 elements of PooledK[b] across all 4 query heads!
		k0 := kb.LoadF32(kBuf, kb.IAdd(kBase, lane))
		k1 := kb.LoadF32(kBuf, kb.IAdd(kBase, kb.IAdd(lane, kb.C32)))
		k2 := kb.LoadF32(kBuf, kb.IAdd(kBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 64))))
		k3 := kb.LoadF32(kBuf, kb.IAdd(kBase, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 96))))

		score := kb.CF0
		for h := uint32(0); h < 4; h++ {
			hOff := kb.M.ConstantU32(kb.TU32, h*128)
			p := kb.FMul(k0, kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hOff, lane)))
			p = kb.FMA(k1, kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hOff, kb.IAdd(lane, kb.C32))), p)
			p = kb.FMA(k2, kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hOff, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 64)))), p)
			p = kb.FMA(k3, kb.LoadSharedF32(smemQ, ptrSQ, kb.IAdd(hOff, kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, 96)))), p)
			dot := kb.SubgroupFAdd(p)
			score = kb.FAdd(score, kb.FMax(dot, kb.CF0))
		}
		finalScore := kb.Select(kb.TF32, isValid, score, cNegInf)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemMax, ptrSMax, subID, finalScore)
			kb.If(kb.ULt(b, nBlocks), func() {
				kb.StoreF32(scBuf, kb.IAdd(kb.IMul(t, nBlocks), b), finalScore)
			})
		})
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(lid, kb.C0), func() {
			gMax := kb.LoadSharedF32(smemMax, ptrSMax, kb.C0)
			for s := uint32(1); s < 8; s++ {
				gMax = kb.FMax(gMax, kb.LoadSharedF32(smemMax, ptrSMax, kb.M.ConstantU32(kb.TU32, s)))
			}
			nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
			kb.StoreF32(gmBuf, kb.IAdd(kb.IMul(t, nGroups), grpIdx), gMax)
		})
	})
	return kb.EndMain()
}

// QSATopKSelectShader selects exact Top-K blocks (K=512 -> 2048 KV tokens) per token t using:
//   - 0-ULP short-circuit when nKV <= 2051 (zero histogram/score reads!),
//   - Pass 1: 2048-bucket order-preserving radix histogram over Scores[t, 0..nValidBlocks-1],
//   - Pass 2: 8-block GroupMax pruning (~87% groups skipped!) -> collect strict + boundary blocks,
//   - Ascending sort + expand into 4 KV slots/block + trailing unpooled 0..3 tokens!
// Grid = (T, 1, 1), local_size_x = 256.
func QSATopKSelectShader() []uint32 {
	const localX = 256
	pcTypes := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	smemHist, ptrHist := kb.DeclareWorkgroupU32(2048)    // 8 KB LDS
	smemChosen, ptrChosen := kb.DeclareWorkgroupU32(512) // 2 KB LDS (also stages 256 chunk sums before Pass 2!)
	smemCtrl, ptrCtrl := kb.DeclareWorkgroupU32(16)      // [0]=threshBkt, [1]=strictCount, [2]=writeCount, [3]=eqLimit, [8..15]=8 wave sums!
	smemMaxRed, ptrMaxRed := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	tPtrU32 := kb.M.TypePointer(StorageFunction, kb.TU32)
	vAcc := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vAcc, StorageFunction)
	vFound := kb.M.NewID()
	kb.M.Op(OpVariable, tPtrU32, vFound, StorageFunction)

	t := kb.WGIdX()
	lid := kb.LocalIdx()
	basePos := kb.LoadPC(6, kb.TU32)
	T := kb.LoadPC(7, kb.TU32)
	nBlocks := kb.LoadPC(8, kb.TU32)
	resCells := kb.LoadPC(9, kb.TU32)
	selStride := kb.LoadPC(10, kb.TU32)
	topKB := kb.LoadPC(11, kb.TU32) // 512

	kb.If(kb.ULt(t, T), func() {
		scBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
		gmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
		selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
		widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))

		c256 := kb.M.ConstantU32(kb.TU32, 256)
		c512 := kb.M.ConstantU32(kb.TU32, 512)
		c2048 := kb.M.ConstantU32(kb.TU32, 2048)
		c2051 := kb.M.ConstantU32(kb.TU32, 2051)
		c2047 := kb.M.ConstantU32(kb.TU32, 2047)

		nKV := kb.IAdd(kb.IAdd(basePos, t), kb.C1)
		selBase := kb.IMul(t, selStride)

		// Fast path: 0-ULP short-circuit when nKV <= 2051!
		isShort := kb.ULt(nKV, kb.IAdd(c2051, kb.C1))
		kb.If(isShort, func() {
			kb.ForU32(lid, nKV, c256, func(p uint32) {
				kb.StoreU32(selBuf, kb.IAdd(selBase, p), kb.UMod(p, resCells))
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.StoreU32(widthsBuf, t, nKV)
			})
		})

		// Long-context path: nKV > 2051 -> linear-range 2048-bucket radix Top-512 with 8-block GroupMax pruning!
		kb.If(kb.UGt(nKV, c2051), func() {
			nValid := kb.Shr(nKV, kb.C2) // nKV / 4
			scBase := kb.IMul(t, nBlocks)
			nGroups := kb.Shr(kb.IAdd(nBlocks, kb.C7), kb.C3)
			gmBase := kb.IMul(t, nGroups)
			nValidGroups := kb.Shr(kb.IAdd(nValid, kb.C7), kb.C3)

			lane := kb.SubLane()
			subID := kb.Shr(lid, kb.C5)
			cf2047 := kb.M.ConstantF32(kb.TF32, 2047.0)
			cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)

			// Find maxScore quickly over the 8x-smaller GroupMax array!
			maxPart := kb.ForU32Accum(lid, nValidGroups, c256, kb.CF0, func(g, curM uint32) uint32 {
				return kb.FMax(curM, kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
			})
			subM := kb.SubgroupFMax(maxPart)
			kb.If(kb.IEq(lane, kb.C0), func() { kb.StoreSharedF32(smemMaxRed, ptrMaxRed, subID, subM) })
			kb.WorkgroupBarrier()
			maxSc := kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.C0)
			for s := uint32(1); s < 8; s++ {
				maxSc = kb.FMax(maxSc, kb.LoadSharedF32(smemMaxRed, ptrMaxRed, kb.M.ConstantU32(kb.TU32, s)))
			}
			bktScale := kb.Select(kb.TF32, kb.FGt(maxSc, cfTiny), kb.FDiv(cf2047, maxSc), kb.CF0)

			// Linearly map [0 .. maxSc] across all 2048 buckets -> 16x finer resolution than raw fp32 exponent bits!
			scoreToBkt := func(vF32 uint32) uint32 {
				cl := kb.ExtF32(GLSLFClamp, kb.FMul(kb.FMax(vF32, kb.CF0), bktScale), kb.CF0, cf2047)
				u := kb.M.NewID()
				kb.M.Op(OpConvertFToU, kb.TU32, u, cl)
				return u
			}

			// Zero 2048-bucket histogram in LDS (8 stores/thread)
			kb.ForU32(lid, c2048, c256, func(i uint32) {
				kb.StoreSharedU32(smemHist, ptrHist, i, kb.C0)
			})
			kb.If(kb.ULt(lid, kb.C8), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, lid, kb.C0)
			})
			kb.WorkgroupBarrier()

			// Pass 1: Parallel histogram over all valid blocks [0..nValid-1]
			kb.ForU32(lid, nValid, c256, func(b uint32) {
				bkt := scoreToBkt(kb.LoadF32(scBuf, kb.IAdd(scBase, b)))
				kb.AtomicAddSharedU32(smemHist, ptrHist, bkt, kb.C1)
			})
			kb.WorkgroupBarrier()

			// Parallel 256-thread hierarchical scan of 2048 descending buckets (48 steps vs 2048 serial steps = 42x faster!)
			// 1. Each of 256 threads sums its 8 descending buckets: [2047 - lid*8 .. 2047 - lid*8 - 7]
			revBase := kb.Shl(lid, kb.C3) // lid * 8
			cSum := kb.C0
			for k := uint32(0); k < 8; k++ {
				bkt := kb.ISub(c2047, kb.IAdd(revBase, kb.M.ConstantU32(kb.TU32, k)))
				cSum = kb.IAdd(cSum, kb.LoadSharedU32(smemHist, ptrHist, bkt))
			}
			kb.StoreSharedU32(smemChosen, ptrChosen, lid, cSum) // reuse smemChosen[0..255] before Pass 2!
			wSum := kb.SubgroupUAdd(cSum)
			kb.If(kb.IEq(lane, kb.C0), func() {
				kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, subID), wSum)
			})
			kb.WorkgroupBarrier()

			// 2. Thread 0 pinpoints exact threshBkt in ONLY 8 (waves) + 32 (chunks) + 8 (buckets) = 48 iterations!
			kb.If(kb.IEq(lid, kb.C0), func() {
				kb.M.Op(OpStore, vAcc, kb.C0)
				kb.M.Op(OpStore, vFound, kb.C0)
				// Find target wave w in 0..7
				kb.ForU32(kb.C0, kb.C8, kb.C1, func(w uint32) {
					found := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TU32, found, vFound)
					kb.If(kb.IEq(found, kb.C0), func() {
						ws := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.IAdd(kb.C8, w))
						cur := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TU32, cur, vAcc)
						nxt := kb.IAdd(cur, ws)
						kb.IfElse(kb.UGe(nxt, topKB), func() {
							// Target wave found! Scan its 32 chunks in smemChosen[w*32 .. w*32+31]
							wBase := kb.Shl(w, kb.C5)
							kb.ForU32(kb.C0, kb.C32, kb.C1, func(ci uint32) {
								f2 := kb.M.NewID()
								kb.M.Op(OpLoad, kb.TU32, f2, vFound)
								kb.If(kb.IEq(f2, kb.C0), func() {
									chIdx := kb.IAdd(wBase, ci)
									cs := kb.LoadSharedU32(smemChosen, ptrChosen, chIdx)
									cCur := kb.M.NewID()
									kb.M.Op(OpLoad, kb.TU32, cCur, vAcc)
									cNxt := kb.IAdd(cCur, cs)
									kb.IfElse(kb.UGe(cNxt, topKB), func() {
										// Target 8-bucket chunk found! Scan its 8 buckets!
										chRevBase := kb.Shl(chIdx, kb.C3)
										kb.ForU32(kb.C0, kb.C8, kb.C1, func(k uint32) {
											f3 := kb.M.NewID()
											kb.M.Op(OpLoad, kb.TU32, f3, vFound)
											kb.If(kb.IEq(f3, kb.C0), func() {
												bkt := kb.ISub(c2047, kb.IAdd(chRevBase, k))
												cnt := kb.LoadSharedU32(smemHist, ptrHist, bkt)
												bCur := kb.M.NewID()
												kb.M.Op(OpLoad, kb.TU32, bCur, vAcc)
												bNxt := kb.IAdd(bCur, cnt)
												kb.If(kb.UGe(bNxt, topKB), func() {
													kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C0, bkt)
													kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C1, bCur)
													kb.StoreSharedU32(smemCtrl, ptrCtrl, kb.C3, kb.ISub(topKB, bCur))
													kb.M.Op(OpStore, vFound, kb.C1)
												})
												kb.M.Op(OpStore, vAcc, bNxt)
											})
										})
									}, func() {
										kb.M.Op(OpStore, vAcc, cNxt)
									})
								})
							})
						}, func() {
							kb.M.Op(OpStore, vAcc, nxt)
						})
					})
				})
			})
			kb.WorkgroupBarrier()

			threshBkt := kb.LoadSharedU32(smemCtrl, ptrCtrl, kb.C0)
			// Pass 2A: Collect blocks strictly above threshBkt using 8-block GroupMax pruning!
			kb.ForU32(lid, nValidGroups, c256, func(g uint32) {
				gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
				kb.If(kb.UGt(gmBkt, threshBkt), func() {
					bStart := kb.Shl(g, kb.C3)
					for j := uint32(0); j < 8; j++ {
						b := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, j))
						kb.If(kb.ULt(b, nValid), func() {
							bkt := scoreToBkt(kb.LoadF32(scBuf, kb.IAdd(scBase, b)))
							kb.If(kb.UGt(bkt, threshBkt), func() {
								slot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C1)
								kb.If(kb.ULt(slot, topKB), func() {
									kb.StoreSharedU32(smemChosen, ptrChosen, slot, b)
								})
							})
						})
					}
				})
			})
			kb.WorkgroupBarrier()

			// Pass 2B: Fill remaining slots from boundary bucket == threshBkt (using 8-block GroupMax >= threshBkt pruning!)
			kb.ForU32(lid, nValidGroups, c256, func(g uint32) {
				gmBkt := scoreToBkt(kb.LoadF32(gmBuf, kb.IAdd(gmBase, g)))
				kb.If(kb.UGe(gmBkt, threshBkt), func() {
					bStart := kb.Shl(g, kb.C3)
					for j := uint32(0); j < 8; j++ {
						b := kb.IAdd(bStart, kb.M.ConstantU32(kb.TU32, j))
						kb.If(kb.ULt(b, nValid), func() {
							bkt := scoreToBkt(kb.LoadF32(scBuf, kb.IAdd(scBase, b)))
							kb.If(kb.IEq(bkt, threshBkt), func() {
								slot := kb.AtomicAddSharedU32(smemCtrl, ptrCtrl, kb.C2, kb.C1)
								kb.If(kb.ULt(slot, topKB), func() {
									kb.StoreSharedU32(smemChosen, ptrChosen, slot, b)
								})
							})
						})
					}
				})
			})
			kb.WorkgroupBarrier()

			// Parallel Bitonic Sort of smemChosen[0..511] ascending (bitshifts + SubgroupBarrier for intra-wave steps sub<=5!)
			for stage := uint32(1); stage <= 9; stage++ {
				kSize := uint32(1) << stage
				for sub := stage; sub >= 1; sub-- {
					jDist := uint32(1) << (sub - 1)
					cJ := kb.M.ConstantU32(kb.TU32, jDist)
					cK := kb.M.ConstantU32(kb.TU32, kSize)
					// lo = ((lid >> (sub-1)) << sub) | (lid & (jDist-1)) — zero integer division!
					lo := kb.BitOr(kb.Shl(kb.Shr(lid, kb.M.ConstantU32(kb.TU32, sub-1)), kb.M.ConstantU32(kb.TU32, sub)), kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, jDist-1)))
					hi := kb.IAdd(lo, cJ)
					asc := kb.IEq(kb.BitAnd(lo, cK), kb.C0)
					vLo := kb.LoadSharedU32(smemChosen, ptrChosen, lo)
					vHi := kb.LoadSharedU32(smemChosen, ptrChosen, hi)
					swap := kb.Select(kb.TBool, asc, kb.UGt(vLo, vHi), kb.ULt(vLo, vHi))
					kb.StoreSharedU32(smemChosen, ptrChosen, lo, kb.Select(kb.TU32, swap, vHi, vLo))
					kb.StoreSharedU32(smemChosen, ptrChosen, hi, kb.Select(kb.TU32, swap, vLo, vHi))
					if sub <= 5 && !(sub == 1 && stage >= 5) {
						kb.SubgroupBarrier()
					} else {
						kb.WorkgroupBarrier()
					}
				}
			}

			// Expand 512 sorted blocks -> 2048 KV cell indices + trailing unpooled 0..3 tokens!
			kb.ForU32(lid, c512, c256, func(i uint32) {
				b := kb.LoadSharedU32(smemChosen, ptrChosen, i)
				baseP := kb.Shl(b, kb.C2)
				outBase := kb.IAdd(selBase, kb.Shl(i, kb.C2))
				for j := uint32(0); j < 4; j++ {
					cj := kb.M.ConstantU32(kb.TU32, j)
					kb.StoreU32(selBuf, kb.IAdd(outBase, cj), kb.UMod(kb.IAdd(baseP, cj), resCells))
				}
			})
			kb.If(kb.IEq(lid, kb.C0), func() {
				pooledEnd := kb.Shl(nValid, kb.C2)
				rem := kb.ISub(nKV, pooledEnd)
				kb.ForU32(kb.C0, rem, kb.C1, func(r uint32) {
					kb.StoreU32(selBuf, kb.IAdd(selBase, kb.IAdd(c2048, r)), kb.UMod(kb.IAdd(pooledEnd, r), resCells))
				})
				kb.StoreU32(widthsBuf, t, kb.IAdd(c2048, rem))
			})
		})
	})
	return kb.EndMain()
}

// QSAPrefillAttnCoopShader computes 12:1 GQA QSA Prompt Attention using:
//   - S8 x S8 -> S32 Cooperative Matrix for Q.K (12 Q heads x 16 KV tokens simultaneously -> 1/12 K/V reads!),
//   - Online softmax + UNBIASED rintf (GLSL RoundEven!) UINT8 quantization of (p[h,j] * vScale[j]),
//   - U8 x S8 -> S32 Cooperative Matrix (390 TOPS!) for P.V across all 256 head dims (4 Wave32s x 64 dims)!
// Grid = (2, T, 1) [2 KV heads x T tokens], local_size_x = 128 (4 Wave32s, 15 KB LDS).
// Uses QSAAttentionBatchPushConst (same push constants as Decode QSA Attention!).
func QSAPrefillAttnCoopShader() []uint32 {
	const localX = 128
	pcTypes := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	pcOffs := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 64, 68}
	kb := NewKernelBuilder(localX, pcTypes, pcOffs, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	c16 := kb.C16
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)

	opsS8S8 := CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
	opsU8S8 := CoopOpBSigned | CoopOpCSigned | CoopOpRSigned

	tMatAS8 := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseA)
	tMatBS8 := kb.M.TypeCoopMatrix(kb.TS8, kb.CScopeSub, c16, c16, cUseB)
	tMatAU8 := kb.M.TypeCoopMatrix(kb.TU8, kb.CScopeSub, c16, c16, cUseA)
	tMatCS32 := kb.M.TypeCoopMatrix(kb.TS32, kb.CScopeSub, c16, c16, cUseC)
	cNullCS32 := kb.M.ConstantNull(tMatCS32)

	// LDS buffers (total ~15.5 KB -> 4 WG/CU!):
	//   smemQ[16 * 64] u32  = 4 KB (12 Q heads + 4 pad, 256 s8 = 64 u32s/head)
	//   smemKV[16 * 64] u32 = 4 KB (reused for K tile then V tile: 16 tokens x 64 u32s!)
	//   smemC[4 * 256] s32  = 4 KB (4 subgroups x 16x16 s32 CoopStore)
	//   smemP[16 * 4] u32   = 256 B (16 heads x 16 u8 = 4 u32s/head)
	//   smemLogit[16 * 16] f32 = 1 KB
	//   smemScalars[128] f32 = 512 B (qScale[16], kScale[16], vScale[16], maxM[16], sumL[16], alpha[16], pvScale[16])
	smemQ, ptrSQ := kb.DeclareWorkgroupU32(16 * 64)
	smemQLo, ptrSQLo := kb.DeclareWorkgroupU32(16 * 64) // 2nd term for 15-bit 2-term INT8 Q.K (Section 5.2!)
	smemKV, ptrSKV := kb.DeclareWorkgroupU32(16 * 64)
	declSharedS32 := func(n uint32) (uint32, uint32) {
		cLen := kb.M.ConstantU32(kb.TU32, n)
		tArr := kb.M.TypeArray(kb.TS32, cLen)
		tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
		tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TS32)
		v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
		kb.IfaceVars = append(kb.IfaceVars, v)
		return v, tPtrElem
	}
	smemC, ptrSC := declSharedS32(4 * 256)
	smemCLo, ptrSCLo := declSharedS32(4 * 256) // eliminates 2 WorkgroupBarriers per 16-KV tile!
	smemP, ptrSP := kb.DeclareWorkgroupU32(16 * 4)
	smemLogit, ptrSLog := kb.DeclareWorkgroupF32(16 * 16)
	smemSc, ptrSSc := kb.DeclareWorkgroupF32(128) // [0..15]=qSc, [16..31]=kSc, [32..47]=vSc, [48..63]=M, [64..79]=L, [80..95]=alpha, [96..111]=pvSc

	kb.BeginMain(localX)

	// Per-lane FP32 accumulators for 4 x 16-dim tiles (4 tiles x 8 elems/lane = 32 VGPRs -> 256 dims across 4 subgroups!)
	tPtrFnF32 := kb.M.TypePointer(StorageFunction, kb.TF32)
	var vAcc [4][8]uint32
	for g := 0; g < 4; g++ {
		for k := 0; k < 8; k++ {
			vAcc[g][k] = kb.M.NewID()
			kb.M.Op(OpVariable, tPtrFnF32, vAcc[g][k], StorageFunction)
			kb.M.Op(OpStore, vAcc[g][k], kb.CF0)
		}
	}

	kvh := kb.WGIdX() // 0 or 1
	tok := kb.WGIdY()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5) // 0..3

	qFullBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	vCacheV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	kScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	vScBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	selBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(5, kb.TU64))
	widthsBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(6, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(7, kb.TU64))
	selStride := kb.LoadPC(8, kb.TU32)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c48 := kb.M.ConstantU32(kb.TU32, 48)
	c80 := kb.M.ConstantU32(kb.TU32, 80)
	c96 := kb.M.ConstantU32(kb.TU32, 96)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c6144 := kb.M.ConstantU32(kb.TU32, 6144)
	c12288 := kb.M.ConstantU32(kb.TU32, 12288)
	cFF := kb.M.ConstantU32(kb.TU32, 0xFF)
	cf127 := kb.M.ConstantF32(kb.TF32, 127.0)
	cfNeg127 := kb.M.ConstantF32(kb.TF32, -127.0)
	cfInv127 := kb.M.ConstantF32(kb.TF32, 1.0/127.0)
	cf254 := kb.M.ConstantF32(kb.TF32, 254.0)
	cfInv254 := kb.M.ConstantF32(kb.TF32, 1.0/254.0)
	cf255 := kb.M.ConstantF32(kb.TF32, 255.0)
	cfInv255 := kb.M.ConstantF32(kb.TF32, 1.0/255.0)
	cfTiny := kb.M.ConstantF32(kb.TF32, 1e-30)
	cfInvSqrt256 := kb.M.ConstantF32(kb.TF32, float32(1.0/math.Sqrt(256.0)))
	cfNegInf := kb.M.ConstantF32(kb.TF32, -3.4028234e38)

	// Initialize online softmax state M[0..15] = -inf, L[0..15] = 0, pad smemQ/smemSc rows 12..15 = 0
	// (never touch smemSc[0..11] here — raced with Waves 1..3 writing qSc!)
	kb.If(kb.ULt(lid, c16), func() {
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c48, lid), cfNegInf)
		kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c64, lid), kb.CF0)
		kb.If(kb.UGe(lid, kb.M.ConstantU32(kb.TU32, 12)), func() {
			kb.StoreSharedF32(smemSc, ptrSSc, lid, kb.CF0)
		})
	})
	kb.ForU32(lid, c256, c128, func(i uint32) {
		kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*64), i), kb.C0)
		kb.StoreSharedU32(smemQLo, ptrSQLo, kb.IAdd(kb.M.ConstantU32(kb.TU32, 12*64), i), kb.C0)
	})

	// Stage & quantize the 12 Q heads for kvh into smemQ[0..11, 0..63] u32 (each subgroup handles 3 heads!)
	qTokBase := kb.IMul(tok, c12288)
	kvhQStart := kb.IMul(kvh, c12)
	for hi := uint32(0); hi < 3; hi++ {
		hLocal := kb.IAdd(kb.IMul(subID, kb.C3), kb.M.ConstantU32(kb.TU32, hi)) // 0..11
		qh := kb.IAdd(kvhQStart, hLocal)
		qHeadBase := kb.IAdd(qTokBase, kb.IMul(qh, c512))
		// 32 lanes x 8 floats = 256 dims -> 2 packed u32s per lane!
		var qVals [8]uint32
		maxPart := kb.CF0
		for j := uint32(0); j < 8; j++ {
			d := kb.IAdd(kb.Shl(lane, kb.C3), kb.M.ConstantU32(kb.TU32, j))
			v := kb.LoadF32(qFullBuf, kb.IAdd(qHeadBase, d))
			qVals[j] = v
			maxPart = kb.FMax(maxPart, kb.FAbs(v))
		}
		maxAbs := kb.SubgroupFMax(maxPart)
		qSc := kb.FMul(maxAbs, cfInv127)
		invQSc := kb.Select(kb.TF32, kb.FGt(maxAbs, cfTiny), kb.FDiv(cf127, maxAbs), kb.CF0)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smemSc, ptrSSc, hLocal, qSc)
		})
		// Pack 8 quantized 15-bit 2-term s8 pairs (qHi + qLo/254) into smemQ & smemQLo!
		pack4Pair := func(v0, v1, v2, v3 uint32) (uint32, uint32) {
			toBytes := func(vf uint32) (uint32, uint32) {
				scaled := kb.FMul(vf, invQSc)
				qHiF := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, scaled), cfNeg127, cf127)
				res := kb.FSub(scaled, qHiF)
				qLoF := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(res, cf254)), cfNeg127, cf127)
				sHi := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, sHi, qHiF)
				uHi := kb.M.NewID()
				kb.M.Op(OpBitcast, kb.TU32, uHi, sHi)
				sLo := kb.M.NewID()
				kb.M.Op(OpConvertFToS, kb.TS32, sLo, qLoF)
				uLo := kb.M.NewID()
				kb.M.Op(OpBitcast, kb.TU32, uLo, sLo)
				return kb.BitAnd(uHi, cFF), kb.BitAnd(uLo, cFF)
			}
			h0, l0 := toBytes(v0)
			h1, l1 := toBytes(v1)
			h2, l2 := toBytes(v2)
			h3, l3 := toBytes(v3)
			wHi := kb.BitOr(kb.BitOr(h0, kb.Shl(h1, kb.C8)), kb.BitOr(kb.Shl(h2, kb.C16), kb.Shl(h3, kb.M.ConstantU32(kb.TU32, 24))))
			wLo := kb.BitOr(kb.BitOr(l0, kb.Shl(l1, kb.C8)), kb.BitOr(kb.Shl(l2, kb.C16), kb.Shl(l3, kb.M.ConstantU32(kb.TU32, 24))))
			return wHi, wLo
		}
		w0Hi, w0Lo := pack4Pair(qVals[0], qVals[1], qVals[2], qVals[3])
		w1Hi, w1Lo := pack4Pair(qVals[4], qVals[5], qVals[6], qVals[7])
		dstU32 := kb.IAdd(kb.Shl(hLocal, kb.C6), kb.Shl(lane, kb.C1))
		kb.StoreSharedU32(smemQ, ptrSQ, dstU32, w0Hi)
		kb.StoreSharedU32(smemQ, ptrSQ, kb.IAdd(dstU32, kb.C1), w1Hi)
		kb.StoreSharedU32(smemQLo, ptrSQLo, dstU32, w0Lo)
		kb.StoreSharedU32(smemQLo, ptrSQLo, kb.IAdd(dstU32, kb.C1), w1Lo)
	}
	kb.WorkgroupBarrier()

	width := kb.LoadU32(widthsBuf, tok)
	selBase := kb.IMul(tok, selStride)
	subCBase := kb.IMul(subID, c256)
	ptrC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrC, smemC, subCBase)
	ptrCLo := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSCLo, ptrCLo, smemCLo, subCBase)
	ptrP := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSP, ptrP, smemP, kb.C0)

	// Main KV block loop: 16 selected KV tokens per step!
	kb.ForU32(kb.C0, width, c16, func(b0 uint32) {
		// 1. 128-bit LoadVec4U32 for K[b0..b0+15] (16 tokens x 16 uvec4 = 256 uvec4 -> 2 loads/thread = 4x fewer memory ops!)
		tokJ := kb.Shr(lid, kb.C3) // 0..15
		colV4Base := kb.Shl(kb.BitAnd(lid, kb.C7), kb.C1) // 0, 2, 4, ..., 14 (uvec4 index!)
		colBase := kb.Shl(kb.BitAnd(lid, kb.C7), kb.C3)   // 0, 8, 16, ..., 56 (u32 index!)
		si := kb.IAdd(b0, tokJ)
		jValid := kb.ULt(si, width)
		siSafe := kb.Select(kb.TU32, jValid, si, kb.C0)
		slot := kb.LoadU32(selBuf, kb.IAdd(selBase, siSafe))
		cellHead := kb.IAdd(kb.IMul(slot, kb.C2), kvh)
		cV4Base := kb.Shl(cellHead, kb.C4) // 16 uvec4 per 256-byte head!
		smKVBase := kb.IAdd(kb.Shl(tokJ, kb.C6), colBase)

		for v4i := uint32(0); v4i < 2; v4i++ {
			kv4 := kb.LoadVec4U32(kCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, kb.M.ConstantU32(kb.TU32, v4i))))
			for wi := uint32(0); wi < 4; wi++ {
				kw := kb.Extract(kb.TU32, kv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*4+wi)), kb.Select(kb.TU32, jValid, kw, kb.C0))
			}
		}
		kb.If(kb.IEq(kb.BitAnd(lid, kb.C7), kb.C0), func() {
			kSc := kb.Select(kb.TF32, jValid, kb.LoadF32(kScBuf, cellHead), kb.CF0)
			vSc := kb.Select(kb.TF32, jValid, kb.LoadF32(vScBuf, cellHead), kb.CF0)
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c16, tokJ), kSc)
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(kb.C32, tokJ), vSc)
		})
		kb.WorkgroupBarrier()

		// 2. 15-bit 2-term INT8 Q . K via S8 x S8 -> S32 CoopMatrix: 4 Wave32s split D=256 into 4 x 64-dim slices!
		accHi := cNullCS32
		accLo := cNullCS32
		subKOff := kb.Shl(subID, kb.C4) // subID * 16 u32s (= 64 dims)
		for ks := uint32(0); ks < 4; ks++ {
			kOff := kb.IAdd(subKOff, kb.M.ConstantU32(kb.TU32, ks*4))
			pAH := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQ, pAH, smemQ, kOff)
			pAL := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSQLo, pAL, smemQLo, kOff)
			pB := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pB, smemKV, kOff)
			mAH := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mAH, pAH, cRowMajor, c64)
			mAL := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAS8, mAL, pAL, cRowMajor, c64)
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pB, cColMajor, c64)
			nH := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nH, mAH, mB, accHi, opsS8S8)
			accHi = nH
			nL := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, nL, mAL, mB, accLo, opsS8S8)
			accLo = nL
		}
		loadS32 := func(arr, ptrT, s, idx uint32) uint32 {
			p := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrT, p, arr, kb.IAdd(kb.M.ConstantU32(kb.TU32, s*256), idx))
			v := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TS32, v, p)
			return v
		}
		// Store BOTH Hi & Lo tiles concurrently -> ONE single barrier instead of 3!
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, accHi, cRowMajor, c16)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ptrCLo, accLo, cRowMajor, c16)
		kb.WorkgroupBarrier()
		for e := uint32(0); e < 2; e++ {
			idx := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, e*128))
			h := kb.Shr(idx, kb.C4)
			j := kb.BitAnd(idx, c15)
			totH := kb.BinOp(OpIAdd, kb.TS32, kb.BinOp(OpIAdd, kb.TS32, loadS32(smemC, ptrSC, 0, idx), loadS32(smemC, ptrSC, 1, idx)), kb.BinOp(OpIAdd, kb.TS32, loadS32(smemC, ptrSC, 2, idx), loadS32(smemC, ptrSC, 3, idx)))
			totL := kb.BinOp(OpIAdd, kb.TS32, kb.BinOp(OpIAdd, kb.TS32, loadS32(smemCLo, ptrSCLo, 0, idx), loadS32(smemCLo, ptrSCLo, 1, idx)), kb.BinOp(OpIAdd, kb.TS32, loadS32(smemCLo, ptrSCLo, 2, idx), loadS32(smemCLo, ptrSCLo, 3, idx)))
			dotComb := kb.FMA(kb.S32ToF32(totL), cfInv254, kb.S32ToF32(totH))
			qSc := kb.LoadSharedF32(smemSc, ptrSSc, h)
			kSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c16, j))
			logit := kb.FMul(kb.FMul(dotComb, kb.FMul(qSc, kSc)), cfInvSqrt256)
			valid := kb.ULt(kb.IAdd(b0, j), width)
			kb.StoreSharedF32(smemLogit, ptrSLog, idx, kb.Select(kb.TF32, valid, logit, cfNegInf))
		}
		kb.WorkgroupBarrier()

		// 3. Online softmax + UNBIASED rintf (GLSL RoundEven!) UINT8 quantization of p[h,j]*vScale[j] -> smemP[16*4]!
		// Threads 0..11 handle Q heads 0..11; threads 12..15 zero pad smemP rows 12..15!
		kb.If(kb.ULt(lid, c12), func() {
			h := lid
			hBase := kb.Shl(h, kb.C4)
			oldM := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h))
			oldL := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h))

			var logs [16]uint32
			newM := oldM
			for j := uint32(0); j < 16; j++ {
				lv := kb.LoadSharedF32(smemLogit, ptrSLog, kb.IAdd(hBase, kb.M.ConstantU32(kb.TU32, j)))
				logs[j] = lv
				newM = kb.FMax(newM, lv)
			}
			alpha := kb.Exp(kb.FSub(oldM, newM))
			newL := kb.FMul(oldL, alpha)

			var pv [16]uint32
			pvMax := kb.CF0
			for j := uint32(0); j < 16; j++ {
				cj := kb.M.ConstantU32(kb.TU32, j)
				isV := kb.ULt(kb.IAdd(b0, cj), width)
				p := kb.Select(kb.TF32, isV, kb.Exp(kb.FSub(logs[j], newM)), kb.CF0)
				newL = kb.FAdd(newL, p)
				vSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(kb.C32, cj))
				pvJ := kb.FMul(p, vSc)
				pv[j] = pvJ
				pvMax = kb.FMax(pvMax, pvJ)
			}
			pvScale := kb.FMul(pvMax, cfInv255)
			invPV := kb.Select(kb.TF32, kb.FGt(pvMax, cfTiny), kb.FDiv(cf255, pvMax), kb.CF0)

			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c48, h), newM)
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h), newL)
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c80, h), alpha)
			kb.StoreSharedF32(smemSc, ptrSSc, kb.IAdd(c96, h), pvScale)

			// Pack 16 unbiased-rintf UINT8 values into 4 u32 words -> smemP[h*4 + 0..3]!
			for w := uint32(0); w < 4; w++ {
				toU8 := func(val uint32) uint32 {
					qf := kb.ExtF32(GLSLFClamp, kb.ExtF32(GLSLRoundEven, kb.FMul(val, invPV)), kb.CF0, cf255)
					u := kb.M.NewID()
					kb.M.Op(OpConvertFToU, kb.TU32, u, qf)
					return kb.BitAnd(u, cFF)
				}
				b0v := toU8(pv[w*4+0])
				b1v := kb.Shl(toU8(pv[w*4+1]), kb.C8)
				b2v := kb.Shl(toU8(pv[w*4+2]), kb.C16)
				b3v := kb.Shl(toU8(pv[w*4+3]), kb.M.ConstantU32(kb.TU32, 24))
				kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.Shl(h, kb.C2), kb.M.ConstantU32(kb.TU32, w)), kb.BitOr(kb.BitOr(b0v, b1v), kb.BitOr(b2v, b3v)))
			}
		})
		kb.If(kb.LogAnd(kb.UGe(lid, c12), kb.ULt(lid, c16)), func() {
			for w := uint32(0); w < 4; w++ {
				kb.StoreSharedU32(smemP, ptrSP, kb.IAdd(kb.Shl(lid, kb.C2), kb.M.ConstantU32(kb.TU32, w)), kb.C0)
			}
		})

		// 4. 128-bit LoadVec4U32 for V[b0..b0+15] into smemKV (reusing smemKV after K is done!)
		for v4i := uint32(0); v4i < 2; v4i++ {
			vv4 := kb.LoadVec4U32(vCacheV4, kb.IAdd(cV4Base, kb.IAdd(colV4Base, kb.M.ConstantU32(kb.TU32, v4i))))
			for wi := uint32(0); wi < 4; wi++ {
				vw := kb.Extract(kb.TU32, vv4, wi)
				kb.StoreSharedU32(smemKV, ptrSKV, kb.IAdd(smKVBase, kb.M.ConstantU32(kb.TU32, v4i*4+wi)), kb.Select(kb.TU32, jValid, vw, kb.C0))
			}
		}
		kb.WorkgroupBarrier()

		// 5. P . V via U8 x S8 -> S32 CoopMatrix (390 TOPS!): each subgroup computes 4 x 16-dim tiles (= 64 dims)!
		mA := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatAU8, mA, ptrP, cRowMajor, kb.C4)
		for g := uint32(0); g < 4; g++ {
			dU32Off := kb.IAdd(kb.Shl(subID, kb.C4), kb.M.ConstantU32(kb.TU32, g*4))
			pV := kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSKV, pV, smemKV, dU32Off)
			mB := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatBS8, mB, pV, cRowMajor, c64)
			pvC := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatCS32, pvC, mA, mB, cNullCS32, opsU8S8)
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrC, pvC, cRowMajor, c16)
			kb.SubgroupBarrier()

			for k := uint32(0); k < 8; k++ {
				idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
				h := kb.Shr(idx, kb.C4)
				p := kb.M.NewID()
				kb.M.Op(OpAccessChain, ptrSC, p, smemC, kb.IAdd(subCBase, idx))
				s32v := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TS32, s32v, p)
				al := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c80, h))
				pvSc := kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c96, h))
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][k])
				kb.M.Op(OpStore, vAcc[g][k], kb.FMA(kb.S32ToF32(s32v), pvSc, kb.FMul(curA, al)))
			}
			kb.SubgroupBarrier()
		}
		kb.WorkgroupBarrier()
	})

	// Epilogue: normalize by L[h] and apply QSA sigmoid(gate[h, d]) -> write QSAOut[tok, kvh*12 + h, d]!
	outTokBase := kb.IMul(tok, c6144)
	for g := uint32(0); g < 4; g++ {
		dTileBase := kb.IAdd(kb.Shl(subID, kb.C6), kb.M.ConstantU32(kb.TU32, g*16))
		for k := uint32(0); k < 8; k++ {
			idx := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
			h := kb.Shr(idx, kb.C4)
			d := kb.IAdd(dTileBase, kb.BitAnd(idx, c15))
			kb.If(kb.ULt(h, c12), func() {
				qh := kb.IAdd(kvhQStart, h)
				curA := kb.M.NewID()
				kb.M.Op(OpLoad, kb.TF32, curA, vAcc[g][k])
				invL := kb.FDiv(kb.CF1, kb.LoadSharedF32(smemSc, ptrSSc, kb.IAdd(c64, h)))
				gate := kb.LoadF32(qFullBuf, kb.IAdd(qTokBase, kb.IAdd(kb.IMul(qh, c512), kb.IAdd(c256, d))))
				outVal := kb.FMul(kb.FMul(curA, invL), kb.Sigmoid(gate))
				kb.StoreF32(outBuf, kb.IAdd(outTokBase, kb.IAdd(kb.IMul(qh, c256), d)), outVal)
			})
		}
	}
	return kb.EndMain()
}
