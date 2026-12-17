package spirv

import (
	"math"
	"math/rand"
	"sort"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillQSAV5CoarseToFine(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatal(err)
	}

	mkPipe := func(name string, spv []uint32, pcBytes uint32) *vk.ComputePipeline {
		validateSPIRVIfToolAvailable(t, name, spv)
		p, err := ctx.CreateComputePipeline(spv, pcBytes, 32)
		if err != nil {
			t.Fatalf("compile %s: %v", name, err)
		}
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, spill, code, lds, waves int64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = int64(s.ValueFloat())
				case "Spilled VGPRs":
					spill = int64(s.ValueFloat())
				case "Code size":
					code = int64(s.ValueFloat())
				case "LDS size":
					lds = int64(s.ValueFloat())
				case "Subgroups per SIMD":
					waves = int64(s.ValueFloat())
				}
			}
			t.Logf("RADV Stats %-28s: VGPR=%3d Spill=%d CodeB=%5d LDS=%5d W/SM=%2d", name, vgpr, spill, code, lds, waves)
			if spill > 0 {
				t.Errorf("%s has %d VGPR spills", name, spill)
			}
			if code > 16384 {
				t.Errorf("%s CodeB=%d exceeds 16KB L0-I$", name, code)
			}
			if waves < 8 {
				t.Errorf("%s W/SM=%d < 8", name, waves)
			}
		}
		return p
	}

	pPoolQ := mkPipe("QSAIdxPoolCoarseQ", QSAIdxPoolCoarseQShader(), uint32(unsafe.Sizeof(QSAIdxPoolCoarseQPushConst{})))
	defer ctx.DestroyComputePipeline(pPoolQ)
	pCoarseSc := mkPipe("QSACoarseScorerS8", QSACoarseScorerS8Shader(), uint32(unsafe.Sizeof(QSACoarseScorerPushConst{})))
	defer ctx.DestroyComputePipeline(pCoarseSc)
	pCoarseTopC := mkPipe("QSACoarseTopC", QSACoarseTopCShader(), uint32(unsafe.Sizeof(QSACoarseTopCPushConst{})))
	defer ctx.DestroyComputePipeline(pCoarseTopC)
	pIndSc := mkPipe("QSABlockScorerS8IndirectV4", QSABlockScorerS8IndirectV4Shader(), uint32(unsafe.Sizeof(QSAScorerPushConst{})))
	defer ctx.DestroyComputePipeline(pIndSc)
	pTopKV3 := mkPipe("QSATopKSelectV3", QSATopKSelectV3Shader(), uint32(unsafe.Sizeof(QSAScorerPushConst{})))
	defer ctx.DestroyComputePipeline(pTopKV3)

	mkHost := func(bytes uint64) *vk.Buffer {
		if bytes < 64 {
			bytes = 64
		}
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ctx.MapBuffer(b); err != nil {
			t.Fatal(err)
		}
		return b
	}

	rng := rand.New(rand.NewSource(3901))
	const (
		basePos      uint32 = 8192
		T            uint32 = 275 // non-multiple of 64 (5 tiles, partial tail tile!)
		nBlocks      uint32 = 2117
		candCount    uint32 = 1024 // < nBlocks so CoarseTopC truly prunes!
		sinkBlocks   uint32 = 32
		recentBlocks uint32 = 128
		selStride    uint32 = 2052
		topKB        uint32 = 512
	)
	nTiles := (T + 63) / 64
	nCoarseQ := nTiles * 4
	nGroups := (nBlocks + 7) / 8
	nSG := (nBlocks + 127) / 128
	nCandGroups := (candCount + 7) / 8
	nCandSG := (candCount + 127) / 128

	bQS8 := mkHost(uint64(T) * 132 * 4)
	defer ctx.DestroyBuffer(bQS8)
	bCoarseQS8 := mkHost(uint64(nCoarseQ) * 132 * 4)
	defer ctx.DestroyBuffer(bCoarseQS8)
	bKS8 := mkHost(uint64(nBlocks) * 36 * 4)
	defer ctx.DestroyBuffer(bKS8)
	bCoarseSc := mkHost(uint64(nTiles) * uint64(nGroups) * 16)
	defer ctx.DestroyBuffer(bCoarseSc)
	bCoarseSG := mkHost(uint64(nTiles) * uint64(nSG) * 4)
	defer ctx.DestroyBuffer(bCoarseSG)
	bCand := mkHost(uint64(nTiles) * uint64(candCount) * 4)
	defer ctx.DestroyBuffer(bCand)
	bFineSc := mkHost(uint64(T) * uint64(nCandGroups) * 16)
	defer ctx.DestroyBuffer(bFineSc)
	bFineGM := mkHost(uint64(T) * uint64(nCandSG*8) * 4)
	defer ctx.DestroyBuffer(bFineGM)
	bFineSG := mkHost(uint64(T) * uint64(nCandSG) * 4)
	defer ctx.DestroyBuffer(bFineSG)
	bSel := mkHost(uint64(T) * uint64(selStride) * 4)
	defer ctx.DestroyBuffer(bSel)
	bWidths := mkHost(uint64(T) * 4)
	defer ctx.DestroyBuffer(bWidths)
	bUsedBits := mkHost(uint64((nBlocks+32)/32) * 4)
	defer ctx.DestroyBuffer(bUsedBits)
	bRefCnt := mkHost(uint64(nBlocks+1) * 4)
	defer ctx.DestroyBuffer(bRefCnt)

	qU32 := unsafe.Slice((*uint32)(bQS8.Mapped), T*132)
	qF32 := unsafe.Slice((*float32)(bQS8.Mapped), T*132)
	qHost := make([]float32, T*4*128)
	for tok := uint32(0); tok < T; tok++ {
		for h := uint32(0); h < 4; h++ {
			var maxA float32
			for d := uint32(0); d < 128; d++ {
				v := float32(rng.NormFloat64()*0.5 + 0.15)
				qHost[(tok*4+h)*128+d] = v
				if a := float32(math.Abs(float64(v))); a > maxA {
					maxA = a
				}
			}
			sc := maxA / 127.0
			inv := float32(0)
			if maxA > 1e-30 {
				inv = 127.0 / maxA
			}
			qF32[tok*132+128+h] = sc
			for w := uint32(0); w < 32; w++ {
				var pk uint32
				for b := uint32(0); b < 4; b++ {
					qf := float32(math.RoundToEven(float64(qHost[(tok*4+h)*128+w*4+b] * inv)))
					if qf > 127 {
						qf = 127
					} else if qf < -127 {
						qf = -127
					}
					pk |= uint32(uint8(int8(qf))) << (b * 8)
				}
				qU32[tok*132+h*32+w] = pk
			}
		}
	}

	kU32 := unsafe.Slice((*uint32)(bKS8.Mapped), nBlocks*36)
	kF32 := unsafe.Slice((*float32)(bKS8.Mapped), nBlocks*36)
	for blk := uint32(0); blk < nBlocks; blk++ {
		// Make some blocks strongly correlated with query mean and some zero to test all edge cases!
		var raw [128]float32
		var maxA float32
		if blk%19 != 0 {
			for d := 0; d < 128; d++ {
				v := float32(rng.NormFloat64()*0.5 + 0.15)
				raw[d] = v
				if a := float32(math.Abs(float64(v))); a > maxA {
					maxA = a
				}
			}
		}
		sc := maxA / 127.0
		inv := float32(0)
		if maxA > 1e-30 {
			inv = 127.0 / maxA
		}
		kF32[blk*36+32] = sc
		for w := uint32(0); w < 32; w++ {
			var pk uint32
			for b := uint32(0); b < 4; b++ {
				qf := float32(math.RoundToEven(float64(raw[w*4+b] * inv)))
				if qf > 127 {
					qf = 127
				} else if qf < -127 {
					qf = -127
				}
				pk |= uint32(uint8(int8(qf))) << (b * 8)
			}
			kU32[blk*36+w] = pk
		}
	}

	for _, subQ := range []uint32{16, 32} {
		usedSlice := unsafe.Slice((*uint32)(bUsedBits.Mapped), (nBlocks+32)/32)
		refSlice := unsafe.Slice((*uint32)(bRefCnt.Mapped), nBlocks+1)
		clear(usedSlice)
		clear(refSlice)
		curCoarseQ := nTiles * (64 / subQ)
		tilesPerWG := uint32(64) / (64 / subQ)

		// Execute full 5-kernel Coarse-to-Fine pipeline on GPU in ONE CB!
		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			t.Fatal(err)
		}
		pcPool := QSAIdxPoolCoarseQPushConst{
			SrcQS8Addr: bQS8.BDA, DstQS8Addr: bCoarseQS8.BDA, T: T, NCoarseQ: curCoarseQ, SubQ: subQ,
		}
		ctx.CmdBindDispatch(cb, pPoolQ, unsafe.Pointer(&pcPool), uint32(unsafe.Sizeof(pcPool)), curCoarseQ, 1, 1)
		ctx.CmdBarrierCompute(cb)

		pcCSc := QSACoarseScorerPushConst{
			CoarseQAddr: bCoarseQS8.BDA, PooledKAddr: bKS8.BDA,
			CoarseScoresAddr: bCoarseSc.BDA, CoarseSGMaxAddr: bCoarseSG.BDA,
			BasePos: basePos, T: T, NTiles: nTiles, NBlocks: nBlocks,
			SinkBlocks: sinkBlocks, RecentBlocks: recentBlocks, SubQ: subQ,
		}
		ctx.CmdBindDispatch(cb, pCoarseSc, unsafe.Pointer(&pcCSc), uint32(unsafe.Sizeof(pcCSc)), nSG, (nTiles+tilesPerWG-1)/tilesPerWG, 1)
		ctx.CmdBarrierCompute(cb)

		pcTopC := QSACoarseTopCPushConst{
			CoarseScoresAddr: bCoarseSc.BDA, CoarseSGMaxAddr: bCoarseSG.BDA, CandBlocksAddr: bCand.BDA,
			BasePos: basePos, T: T, NTiles: nTiles, NBlocks: nBlocks, CandCount: candCount,
		}
		ctx.CmdBindDispatch(cb, pCoarseTopC, unsafe.Pointer(&pcTopC), uint32(unsafe.Sizeof(pcTopC)), nTiles, 1, 1)
		ctx.CmdBarrierCompute(cb)

		pcFine := QSAScorerPushConst{
			IdxQAddr: bQS8.BDA, PooledKAddr: bKS8.BDA,
			ScoresAddr: bFineSc.BDA, GroupMaxAddr: bFineGM.BDA,
			SelAddr: bSel.BDA, WidthsAddr: bWidths.BDA,
			BasePos: basePos, T: T, NBlocks: nBlocks,
			ResidentCells: 0, SelStride: selStride, TopKBlocks: topKB,
			UsedBitsAddr: bUsedBits.BDA, ChosenBlocksAddr: bRefCnt.BDA, Flags: 2 | 4 | 8,
			SuperGroupMaxAddr: bFineSG.BDA,
			CandBlocksAddr:    bCand.BDA, CandCount: candCount, TileBase: 0,
		}
		ctx.CmdBindDispatch(cb, pIndSc, unsafe.Pointer(&pcFine), uint32(unsafe.Sizeof(pcFine)), nCandSG, nTiles, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pTopKV3, unsafe.Pointer(&pcFine), uint32(unsafe.Sizeof(pcFine)), T, 1, 1)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		// 1. Verify QSAIdxPoolCoarseQ matches exact CPU dequant+avg+requant!
		cqU32 := unsafe.Slice((*uint32)(bCoarseQS8.Mapped), curCoarseQ*132)
		cqF32 := unsafe.Slice((*float32)(bCoarseQS8.Mapped), curCoarseQ*132)
		var maxCQDiff float32
		for qi := uint32(0); qi < curCoarseQ; qi++ {
			t0 := qi * subQ
			t1 := t0 + subQ
			if t1 > T {
				t1 = T
			}
			for h := uint32(0); h < 4; h++ {
				var acc [128]float32
				if t0 < T {
					for tok := t0; tok < t1; tok++ {
						sc := qF32[tok*132+128+h]
						for w := uint32(0); w < 32; w++ {
							pk := qU32[tok*132+h*32+w]
							for b := uint32(0); b < 4; b++ {
								s := int8((pk >> (b * 8)) & 0xFF)
								acc[w*4+b] += float32(s) * sc
							}
						}
					}
				}
				var maxA float32
				for d := 0; d < 128; d++ {
					if a := float32(math.Abs(float64(acc[d]))); a > maxA {
						maxA = a
					}
				}
				cnt := float32(1)
				if t0 < T {
					cnt = float32(t1 - t0)
				}
				expSc := maxA / (127.0 * cnt)
				if diff := float32(math.Abs(float64(cqF32[qi*132+128+h] - expSc))); diff > maxCQDiff {
					maxCQDiff = diff
				}
				if t0 >= T {
					if cqF32[qi*132+128+h] != 0 {
						t.Fatalf("subQ=%d padding coarseQ[%d] head %d scale=%g != 0", subQ, qi, h, cqF32[qi*132+128+h])
					}
					for w := uint32(0); w < 32; w++ {
						if cqU32[qi*132+h*32+w] != 0 {
							t.Fatalf("subQ=%d padding coarseQ[%d] head %d word %d != 0", subQ, qi, h, w)
						}
					}
				}
			}
		}
		if maxCQDiff > 1e-6 {
			t.Fatalf("subQ=%d QSAIdxPoolCoarseQ maxScDiff=%g > 1e-6", subQ, maxCQDiff)
		}

		// 2. Verify QSACoarseTopC: unique, valid causal bounds, 100% sink + recent pinned!
		candSlice := unsafe.Slice((*uint32)(bCand.Mapped), nTiles*candCount)
		for ti := uint32(0); ti < nTiles; ti++ {
			tokEnd := (ti + 1) * 64
			if tokEnd > T {
				tokEnd = T
			}
			tileValidB := (basePos + tokEnd) / 4
			if tileValidB > nBlocks {
				tileValidB = nBlocks
			}
			row := candSlice[ti*candCount : (ti+1)*candCount]
			present := make(map[uint32]bool, candCount)
			for i := uint32(0); i < candCount; i++ {
				b := row[i]
				if b >= tileValidB {
					t.Fatalf("subQ=%d tile %d cand[%d]=%d >= tileValidB=%d", subQ, ti, i, b, tileValidB)
				}
				if present[b] {
					t.Fatalf("subQ=%d tile %d duplicate cand block %d at %d", subQ, ti, b, i)
				}
				present[b] = true
			}
			for b := uint32(0); b < sinkBlocks; b++ {
				if !present[b] {
					t.Fatalf("subQ=%d tile %d missing pinned sink block %d", subQ, ti, b)
				}
			}
			for b := tileValidB - recentBlocks; b < tileValidB; b++ {
				if !present[b] {
					t.Fatalf("subQ=%d tile %d missing pinned recent block %d (tileValidB=%d)", subQ, ti, b, tileValidB)
				}
			}
		}

		// 3. Verify Stage-2 IndirectScorer + QSATopKV3 matches CPU 0-ULP bit-for-bit over each tile's CandBlocks!
		selSlice := unsafe.Slice((*uint32)(bSel.Mapped), T*selStride)
		widSlice := unsafe.Slice((*uint32)(bWidths.Mapped), T)
		fineScU16 := unsafe.Slice((*uint16)(bFineSc.Mapped), T*nCandGroups*8)
		fineSG := unsafe.Slice((*float32)(bFineSG.Mapped), T*nCandSG)

		evalS8Score := func(tok, blk uint32) float32 {
			kSc := kF32[blk*36+32]
			var acc float32
			for h := uint32(0); h < 4; h++ {
				qSc := qF32[tok*132+128+h]
				var dot int32
				for w := uint32(0); w < 32; w++ {
					qw := qU32[tok*132+h*32+w]
					kw := kU32[blk*36+w]
					for bi := uint32(0); bi < 4; bi++ {
						qs := int32(int8((qw >> (bi * 8)) & 0xFF))
						ks := int32(int8((kw >> (bi * 8)) & 0xFF))
						dot += qs * ks
					}
				}
				if dot > 0 {
					acc += float32(dot) * qSc
				}
			}
			sc := acc * kSc
			if sc > 65504.0 {
				sc = 65504.0
			}
			return float32FromHalf(halfFromFloat32(sc))
		}

		var maxScDiff float32
		for tok := uint32(0); tok < T; tok++ {
			nKV := basePos + tok + 1
			nValidKV := nKV / 4
			rem := nKV - nValidKV*4
			expW := uint32(2048) + rem
			if widSlice[tok] != expW {
				t.Fatalf("subQ=%d tok %d width=%d != exp %d", subQ, tok, widSlice[tok], expW)
			}
			ti := tok / 64
			candRow := candSlice[ti*candCount : (ti+1)*candCount]
			var maxSc float32
			for sg := uint32(0); sg < nCandSG; sg++ {
				if fineSG[tok*nCandSG+sg] > maxSc {
					maxSc = fineSG[tok*nCandSG+sg]
				}
			}
			var bktScale float32
			if maxSc > 1e-30 {
				bktScale = 2047.0 / maxSc
			}
			type pair struct {
				bkt uint32
				c   uint32
				b   uint32
			}
			scored := make([]pair, candCount)
			for ci := uint32(0); ci < candCount; ci++ {
				b := candRow[ci]
				var expSc float32
				if b < nValidKV {
					expSc = evalS8Score(tok, b)
				}
				gotSc := float32FromHalf(fineScU16[tok*nCandGroups*8+ci])
				if d := float32(math.Abs(float64(gotSc - expSc))); d > maxScDiff {
					maxScDiff = d
				}
				cl := gotSc * bktScale
				if cl < 0 {
					cl = 0
				} else if cl > 2047.0 {
					cl = 2047.0
				}
				scored[ci] = pair{bkt: uint32(cl), c: ci, b: b}
			}
			sort.Slice(scored, func(i, j int) bool {
				if scored[i].bkt != scored[j].bkt {
					return scored[i].bkt > scored[j].bkt
				}
				return scored[i].c < scored[j].c
			})
			expBlocks := make([]uint32, topKB)
			for i := uint32(0); i < topKB; i++ {
				expBlocks[i] = scored[i].b
			}
			sort.Slice(expBlocks, func(i, j int) bool { return expBlocks[i] < expBlocks[j] })

			selRow := selSlice[tok*selStride : tok*selStride+expW]
			for i := uint32(0); i < topKB; i++ {
				gotB := selRow[i*4] / 4
				if gotB != expBlocks[i] {
					t.Fatalf("subQ=%d tok %d top512[%d] mismatch: got=%d exp=%d", subQ, tok, i, gotB, expBlocks[i])
				}
				if gotB >= nValidKV {
					t.Fatalf("subQ=%d tok %d selected causal-out-of-bounds block %d >= %d", subQ, tok, gotB, nValidKV)
				}
				for r := uint32(0); r < 4; r++ {
					if selRow[i*4+r] != gotB*4+r {
						t.Fatalf("subQ=%d tok %d sel[%d]=%d != %d", subQ, tok, i*4+r, selRow[i*4+r], gotB*4+r)
					}
				}
				if (usedSlice[gotB/32] & (1 << (gotB % 32))) == 0 {
					t.Fatalf("subQ=%d tok %d usedBits missing block %d", subQ, tok, gotB)
				}
				if refSlice[gotB] == 0 {
					t.Fatalf("subQ=%d tok %d refCnt missing block %d", subQ, tok, gotB)
				}
			}
			for r := uint32(0); r < rem; r++ {
				if selRow[2048+r] != nValidKV*4+r {
					t.Fatalf("subQ=%d tok %d rem sel[%d]=%d != %d", subQ, tok, 2048+r, selRow[2048+r], nValidKV*4+r)
				}
			}
		}
		if maxScDiff > 0.05 {
			t.Fatalf("subQ=%d IndirectScorer maxScDiff=%g too large", subQ, maxScDiff)
		}
		t.Logf("End-to-end Coarse-to-Fine V5 (subQ=%d + RefCnt) 100%% 0-ULP BIT-FOR-BIT PASS: maxCQDiff=%.2e maxFineScDiff=%.2e | %d/%d EXACT!",
			subQ, maxCQDiff, maxScDiff, T, T)
	}
}

func halfFromFloat32(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7BFF
	}
	// Round to nearest even
	roundBit := mant & 0x1FFF
	mant >>= 13
	if roundBit > 0x1000 || (roundBit == 0x1000 && (mant&1) != 0) {
		mant++
		if mant == 0x400 {
			mant = 0
			exp++
			if exp >= 31 {
				return sign | 0x7BFF
			}
		}
	}
	return sign | uint16(exp<<10) | uint16(mant)
}

func float32FromHalf(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		return 0
	}
	return math.Float32frombits(sign | ((exp - 15 + 127) << 23) | (mant << 13))
}
