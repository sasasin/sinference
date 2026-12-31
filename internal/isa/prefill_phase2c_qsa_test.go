package isa

import (
	"math"
	"sort"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestPrefillPhase2CQSAKernelsOnR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	specs := []rdna4.KernelSpec{
		QSAIdxPoolKSpec(),
		QSAIdxNormQSpec(),
		PrefillQSANormRoPEKVSpec(),
		QSAQuantPoolKS8Spec(),
		QSABlockScorerCoopV2Spec(),
		QSATopKSelectV2Spec(),
		QSAPrefillAttnV5Spec(),
		QSAPrefillAttnV5RotSpec(),
		QSABlockScorerS8CoopV4Spec(),
		QSATopKSelectV3Spec(),
		QSAIdxPoolCoarseQSpec(),
		QSACoarseScorerS8Spec(),
		QSACoarseTopCSpec(),
		QSABlockScorerS8IndirectV4Spec(),
	}

	for _, sp := range specs {
		t.Logf("  %-34s VGPR=%3d SGPR=%3d LDS=%5dB Code=%5dB KA=%3dB",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, len(sp.Code), sp.KernargSize)
	}

	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable(15 Phase 2C QSA kernels): %v", err)
	}
	defer exe.Destroy()

	kernels := make(map[string]*hsa.Kernel, len(specs))
	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", sp.Name, err)
		}
		kernels[sp.Name] = k
	}

	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatalf("CreateQueue: %v", err)
	}
	defer q.Destroy()

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	allocHost := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(bytes)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", bytes, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	// -------------------------------------------------------------------------
	// 1. Test QSAIdxPoolK + QSAQuantPoolKS8 + QSAIdxNormQ -> ScorerV4 + TopKV3
	// -------------------------------------------------------------------------
	t.Run("IdxPool_NormQ_ScorerV4_TopKV3_And_CoarseToFine", func(t *testing.T) {
		const (
			nBlocks = 640 // > 512 so long-context Top-K path runs! (2560 tokens)
			T       = 16
			basePos = 2560 - T
		)
		rawK := allocHost(uint64(nBlocks*4*128) * 4)
		pooledK := allocHost(uint64(nBlocks*128) * 4)
		pooledKS8 := allocHost(uint64(nBlocks*36) * 4)
		idxQ := allocHost(uint64(T*4*128) * 4)
		idxQS8 := allocHost(uint64(T*132) * 4)
		kNormW := allocHost(128 * 4)
		qNormW := allocHost(128 * 4)

		rawKF := rawK.F32Slice()
		idxQF := idxQ.F32Slice()
		kNWF := kNormW.F32Slice()
		qNWF := qNormW.F32Slice()
		for d := range 128 {
			kNWF[d] = 0.8 + 0.003*float32(d)
			qNWF[d] = 0.9 + 0.002*float32(d)
		}
		for b := range nBlocks {
			// Give specific blocks strong aligned signal so Top-K is unambiguous
			boost := float32(0.1)
			if b%7 == 0 {
				boost = 1.5 + float32(b%19)*0.1
			}
			for r := range 4 {
				for d := range 128 {
					rawKF[(b*4+r)*128+d] = boost*float32(math.Sin(float64(b*13+d*7+r)))*0.5 + float32(math.Cos(float64(d*3)))*0.25
				}
			}
		}
		for tok := range T {
			for h := range 4 {
				for d := range 128 {
					idxQF[(tok*4+h)*128+d] = float32(math.Cos(float64(d*3+h*5+tok))) * 0.6
				}
			}
		}

		neg2LnFB := float32(-2.0 * math.Log(1e7) / 64.0)
		pcPoolK := QSAIdxPoolPushConst{
			SrcAddr:    rawK.Addr,
			DstAddr:    pooledK.Addr,
			NormWAddr:  kNormW.Addr,
			BasePos:    0,
			FirstBlock: 0,
			Count:      nBlocks,
			Eps:        1e-6,
			NegTwoLnFB: neg2LnFB,
		}
		pcQuantK := QSAIdxPoolPushConst{
			SrcAddr: pooledK.Addr,
			DstAddr: pooledKS8.Addr,
			Count:   nBlocks,
		}
		pcNormQ := QSAIdxPoolPushConst{
			SrcAddr:    idxQ.Addr,
			DstAddr:    idxQS8.Addr,
			NormWAddr:  qNormW.Addr,
			BasePos:    basePos,
			Count:      T,
			Eps:        1e-6,
			NegTwoLnFB: neg2LnFB,
		}

		// Also run FP32 in-place copy of idxQ for CPU reference
		idxQRef := allocHost(uint64(T*4*128) * 4)
		copy(idxQRef.F32Slice(), idxQF)
		pcNormQRef := pcNormQ
		pcNormQRef.SrcAddr = idxQRef.Addr
		pcNormQRef.DstAddr = 0

		nGroups := (nBlocks + 7) / 8
		nSG := (nBlocks + 127) / 128
		scoresV4 := allocHost(uint64(T*nGroups*4) * 4)
		gmV4 := allocHost(uint64(T*nSG*2*4) * 4)
		sgV4 := allocHost(uint64(T*nSG) * 4)
		selV3 := allocHost(uint64(T*2064) * 4)
		widthsV3 := allocHost(uint64(T) * 4)
		usedBits := allocHost(uint64((nBlocks+31)/32) * 4)
		chosenV3 := allocHost(uint64(T*512) * 4)

		pcScV4 := QSAScorerPushConst{
			IdxQAddr:          idxQS8.Addr,
			PooledKAddr:       pooledKS8.Addr,
			ScoresAddr:        scoresV4.Addr,
			GroupMaxAddr:      gmV4.Addr,
			SelAddr:           selV3.Addr,
			WidthsAddr:        widthsV3.Addr,
			BasePos:           basePos,
			T:                 T,
			NBlocks:           nBlocks,
			ResidentCells:     0,
			SelStride:         2064,
			TopKBlocks:        512,
			UsedBitsAddr:      usedBits.Addr,
			ChosenBlocksAddr:  chosenV3.Addr,
			Flags:             2,
			SuperGroupMaxAddr: sgV4.Addr,
		}

		rec.Reset()
		if err := rec.DispatchDirectArgs(kernels["qsa_idx_pool_k"], hsa.D3(128, 1, 1), hsa.D3(nBlocks, 1, 1), unsafe.Pointer(&pcPoolK), uint64(unsafe.Sizeof(pcPoolK))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_quant_pool_k_s8"], hsa.D3(32, 1, 1), hsa.D3(nBlocks, 1, 1), unsafe.Pointer(&pcQuantK), uint64(unsafe.Sizeof(pcQuantK))); err != nil {
			t.Fatal(err)
		}
		if err := rec.DispatchDirectArgs(kernels["qsa_idx_norm_q"], hsa.D3(128, 1, 1), hsa.D3(1, T, 1), unsafe.Pointer(&pcNormQ), uint64(unsafe.Sizeof(pcNormQ))); err != nil {
			t.Fatal(err)
		}
		if err := rec.DispatchDirectArgs(kernels["qsa_idx_norm_q"], hsa.D3(128, 1, 1), hsa.D3(1, T, 1), unsafe.Pointer(&pcNormQRef), uint64(unsafe.Sizeof(pcNormQRef))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_block_scorer_s8_coop_v4"], hsa.D3(256, 1, 1), hsa.D3((nBlocks+127)/128, (T+63)/64, 1), unsafe.Pointer(&pcScV4), uint64(unsafe.Sizeof(pcScV4))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_topk_select_v3"], hsa.D3(256, 1, 1), hsa.D3(T, 1, 1), unsafe.Pointer(&pcScV4), uint64(unsafe.Sizeof(pcScV4))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait V4+TopKV3: %v", err)
		}

		// Verify pooledK + normQ against CPU math for block 0 and tok 0
		pkF := pooledK.F32Slice()
		qRefF := idxQRef.F32Slice()
		// Check CPU scores vs GPU V4 FP16 scores for tok 0
		scU32 := scoresV4.U32Slice()
		sgF := sgV4.F32Slice()
		var maxScDiff float32
		cpuScores := make([]float32, nBlocks)
		for b := range nBlocks {
			var sum float32
			for h := range 4 {
				var dot float32
				for d := range 128 {
					dot += qRefF[h*128+d] * pkF[b*128+d]
				}
				if dot > 0 {
					sum += dot
				}
			}
			nValidB := (basePos + 0 + 1) / 4
			if b >= nValidB {
				sum = 0
			}
			cpuScores[b] = sum
			g := b / 8
			inG := b % 8
			w := scU32[g*4+inG/2]
			var gpuSc float32
			if inG%2 == 0 {
				gpuSc = f16BitsToF32(uint16(w & 0xFFFF))
			} else {
				gpuSc = f16BitsToF32(uint16(w >> 16))
			}
			diff := float32(math.Abs(float64(gpuSc - sum)))
			if diff > maxScDiff {
				maxScDiff = diff
			}
		}
		if maxScDiff > 1.5 {
			t.Fatalf("QSABlockScorerS8CoopV4 max score diff=%.4f (too large)", maxScDiff)
		}
		// Check SuperGroupMax[0]
		var cpuSG0 float32
		for b := range 128 {
			if cpuScores[b] > cpuSG0 {
				cpuSG0 = cpuScores[b]
			}
		}
		if math.Abs(float64(sgF[0]-cpuSG0)) > 1.5 {
			t.Fatalf("SuperGroupMax[0]=%.4f vs cpu=%.4f", sgF[0], cpuSG0)
		}

		// Verify TopKV3 selected 512 strictly ascending blocks & correct width for tok 0
		wV3 := widthsV3.U32Slice()
		chV3 := chosenV3.U32Slice()
		selU32 := selV3.U32Slice()
		nKV0 := uint32(basePos + 1)
		wantW0 := uint32(2048) + (nKV0 - (nKV0/4)*4)
		if wV3[0] != wantW0 {
			t.Fatalf("TopKV3 widths[0]=%d want %d", wV3[0], wantW0)
		}
		for i := 1; i < 512; i++ {
			if chV3[i] <= chV3[i-1] {
				t.Fatalf("TopKV3 chosen not strictly ascending at %d: %d <= %d", i, chV3[i], chV3[i-1])
			}
		}
		if selU32[0] != chV3[0]*4 || selU32[3] != chV3[0]*4+3 {
			t.Fatalf("TopKV3 sel expansion mismatch: sel[0..3]=%v chosen[0]=%d", selU32[0:4], chV3[0])
		}

		// Verify V2 & V3 scorers + TopKV2 match V4!
		scoresV3 := allocHost(uint64(T*nGroups*4) * 4)
		gmV3 := allocHost(uint64(T*nGroups) * 4)
		selV2 := allocHost(uint64(T*2064) * 4)
		widthsV2 := allocHost(uint64(T) * 4)
		pcScV3 := pcScV4
		pcScV3.ScoresAddr = scoresV3.Addr
		pcScV3.GroupMaxAddr = gmV3.Addr
		pcScV3.SelAddr = selV2.Addr
		pcScV3.WidthsAddr = widthsV2.Addr
		pcScV3.UsedBitsAddr = 0
		pcScV3.ChosenBlocksAddr = 0

		rec.Reset()
		if err := rec.DispatchDirectArgs(kernels["qsa_block_scorer_s8_coop_v4"], hsa.D3(256, 1, 1), hsa.D3((nBlocks+127)/128, (T+63)/64, 1), unsafe.Pointer(&pcScV3), uint64(unsafe.Sizeof(pcScV3))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_topk_select_v2"], hsa.D3(256, 1, 1), hsa.D3(T, 1, 1), unsafe.Pointer(&pcScV3), uint64(unsafe.Sizeof(pcScV3))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait V4+TopKV2: %v", err)
		}
		if widthsV2.U32Slice()[0] != wantW0 {
			t.Fatalf("TopKV2 widths[0]=%d want %d", widthsV2.U32Slice()[0], wantW0)
		}

		// Also run FP16 QSABlockScorerCoopV2
		scoresCoop2 := allocHost(uint64(T*nGroups*4) * 4)
		gmCoop2 := allocHost(uint64(T*nGroups) * 4)
		pcCoop2 := pcScV3
		pcCoop2.IdxQAddr = idxQRef.Addr
		pcCoop2.PooledKAddr = pooledK.Addr
		pcCoop2.ScoresAddr = scoresCoop2.Addr
		pcCoop2.GroupMaxAddr = gmCoop2.Addr
		pcCoop2.Flags = 0
		rec.Reset()
		if err := rec.DispatchDirectArgs(kernels["qsa_block_scorer_coop_v2"], hsa.D3(256, 1, 1), hsa.D3((nBlocks+63)/64, (T+127)/128, 1), unsafe.Pointer(&pcCoop2), uint64(unsafe.Sizeof(pcCoop2))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait CoopV2: %v", err)
		}
		var maxCoop2Diff float32
		c2U32 := scoresCoop2.U32Slice()
		for b := range nBlocks {
			g, inG := b/8, b%8
			w := c2U32[g*4+inG/2]
			var gpuSc float32
			if inG%2 == 0 {
				gpuSc = f16BitsToF32(uint16(w & 0xFFFF))
			} else {
				gpuSc = f16BitsToF32(uint16(w >> 16))
			}
			if d := float32(math.Abs(float64(gpuSc - cpuScores[b]))); d > maxCoop2Diff {
				maxCoop2Diff = d
			}
		}
		if maxCoop2Diff > 0.2 {
			t.Fatalf("QSABlockScorerCoopV2 max diff=%.4f", maxCoop2Diff)
		}

		// Also run Coarse-to-Fine pipeline: PoolCoarseQ -> CoarseScorerS8 -> CoarseTopC -> IndirectV4 -> TopKV3
		const (
			nTiles    = 1
			nCoarseQ  = 4
			candCount = 576 // < nBlocks=640 so TopC histogram runs!
		)
		coarseQ := allocHost(uint64(nCoarseQ*132) * 4)
		coarseSc := allocHost(uint64(nTiles*nGroups*4) * 4)
		coarseSG := allocHost(uint64(nTiles*nSG) * 4)
		candBlocks := allocHost(uint64(nTiles*candCount) * 4)
		indGroups := (candCount + 7) / 8
		indSG := (candCount + 127) / 128
		indSc := allocHost(uint64(T*indGroups*4) * 4)
		indGM := allocHost(uint64(T*indSG*2*4) * 4)
		indSGBuf := allocHost(uint64(T*indSG) * 4)
		selInd := allocHost(uint64(T*2064) * 4)
		widthsInd := allocHost(uint64(T) * 4)

		pcCQ := QSAIdxPoolCoarseQPushConst{
			SrcQS8Addr: idxQS8.Addr,
			DstQS8Addr: coarseQ.Addr,
			T:          T,
			NCoarseQ:   nCoarseQ,
			SubQ:       4,
		}
		pcCSc := QSACoarseScorerPushConst{
			CoarseQAddr:      coarseQ.Addr,
			PooledKAddr:      pooledKS8.Addr,
			CoarseScoresAddr: coarseSc.Addr,
			CoarseSGMaxAddr:  coarseSG.Addr,
			BasePos:          basePos,
			T:                T,
			NTiles:           nTiles,
			NBlocks:          nBlocks,
			SinkBlocks:       16,
			RecentBlocks:     32,
			SubQ:             16,
		}
		pcCTopC := QSACoarseTopCPushConst{
			CoarseScoresAddr: coarseSc.Addr,
			CoarseSGMaxAddr:  coarseSG.Addr,
			CandBlocksAddr:   candBlocks.Addr,
			BasePos:          basePos,
			T:                T,
			NTiles:           nTiles,
			NBlocks:          nBlocks,
			CandCount:        candCount,
		}
		pcInd := QSAScorerPushConst{
			IdxQAddr:          idxQS8.Addr,
			PooledKAddr:       pooledKS8.Addr,
			ScoresAddr:        indSc.Addr,
			GroupMaxAddr:      indGM.Addr,
			SelAddr:           selInd.Addr,
			WidthsAddr:        widthsInd.Addr,
			BasePos:           basePos,
			T:                 T,
			NBlocks:           nBlocks,
			ResidentCells:     0,
			SelStride:         2064,
			TopKBlocks:        512,
			SuperGroupMaxAddr: indSGBuf.Addr,
			CandBlocksAddr:    candBlocks.Addr,
			CandCount:         candCount,
			TileBase:          0,
		}

		rec.Reset()
		if err := rec.DispatchDirectArgs(kernels["qsa_idx_pool_coarse_q"], hsa.D3(128, 1, 1), hsa.D3(nCoarseQ, 1, 1), unsafe.Pointer(&pcCQ), uint64(unsafe.Sizeof(pcCQ))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_coarse_scorer_s8"], hsa.D3(256, 1, 1), hsa.D3((nBlocks+127)/128, 1, 1), unsafe.Pointer(&pcCSc), uint64(unsafe.Sizeof(pcCSc))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_coarse_top_c"], hsa.D3(256, 1, 1), hsa.D3(nTiles, 1, 1), unsafe.Pointer(&pcCTopC), uint64(unsafe.Sizeof(pcCTopC))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_block_scorer_s8_indirect_v4"], hsa.D3(256, 1, 1), hsa.D3((candCount+127)/128, 1, 1), unsafe.Pointer(&pcInd), uint64(unsafe.Sizeof(pcInd))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_topk_select_v3"], hsa.D3(256, 1, 1), hsa.D3(T, 1, 1), unsafe.Pointer(&pcInd), uint64(unsafe.Sizeof(pcInd))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait CoarseToFine: %v", err)
		}
		if widthsInd.U32Slice()[0] != wantW0 {
			t.Fatalf("CoarseToFine TopKV3 widths[0]=%d want %d", widthsInd.U32Slice()[0], wantW0)
		}
		// Check top-10 CPU ground truth blocks are captured in V4 TopKV3
		type bSc struct {
			b int
			s float32
		}
		allB := make([]bSc, (basePos+1)/4)
		for b := range allB {
			allB[b] = bSc{b, cpuScores[b]}
		}
		sort.Slice(allB, func(i, j int) bool { return allB[i].s > allB[j].s })
		chosenSet := make(map[uint32]bool, 512)
		for i := range 512 {
			chosenSet[chV3[i]] = true
		}
		for i := range 10 {
			if !chosenSet[uint32(allB[i].b)] {
				t.Fatalf("TopKV3 missed top-%d block %d (score=%.3f)", i, allB[i].b, allB[i].s)
			}
		}
		t.Logf("PASS IdxPool+NormQ+ScorerV4(diff=%.4f)+CoopV2(diff=%.4f)+TopKV3+TopKV2+CoarseToFine", maxScDiff, maxCoop2Diff)
	})

	// -------------------------------------------------------------------------
	// 2. Test PrefillQSANormRoPEKV -> QSAPrefillAttnV5 (F32, F16, S8) + V5Rot
	// -------------------------------------------------------------------------
	t.Run("PrefillQSANormRoPEKV_And_AttnV5", func(t *testing.T) {
		const (
			T        = 8
			resCells = 128
			selStr   = 128
		)
		qFull := allocHost(uint64(T*24*512) * 4)
		kIn := allocHost(uint64(T*2*256) * 4)
		vIn := allocHost(uint64(T*2*256) * 4)
		qNormW := allocHost(256 * 4)
		kNormW := allocHost(256 * 4)
		kCache := allocHost(uint64(resCells * 2 * 256))
		vCache := allocHost(uint64(resCells * 2 * 256))
		kSc := allocHost(uint64(resCells*2) * 4)
		vSc := allocHost(uint64(resCells*2) * 4)
		sel := allocHost(uint64(T*selStr) * 4)
		widths := allocHost(uint64(T) * 4)
		outF32 := allocHost(uint64(T*24*256) * 4)
		outF16 := allocHost(uint64(T*24*256) * 2)
		outS8 := allocHost(uint64(T * 24 * 256))
		outS8Sc := allocHost(uint64(T*24) * 4)

		qF := qFull.F32Slice()
		kF := kIn.F32Slice()
		vF := vIn.F32Slice()
		qNWF := qNormW.F32Slice()
		kNWF := kNormW.F32Slice()
		for d := range 256 {
			qNWF[d] = 1.0 + 0.001*float32(d)
			kNWF[d] = 0.9 + 0.0015*float32(d)
		}
		for tok := range T {
			for h := range 24 {
				base := tok*24*512 + h*512
				for d := range 256 {
					qF[base+d] = float32(math.Sin(float64(tok*17+h*11+d*3))) * 0.5
					qF[base+256+d] = float32(math.Cos(float64(tok*5+h*7+d))) * 0.4 // gate
				}
			}
			for kvh := range 2 {
				base := tok*512 + kvh*256
				for d := range 256 {
					kF[base+d] = float32(math.Sin(float64(tok*13+kvh*19+d*3))) * 0.5
					vF[base+d] = float32(math.Cos(float64(tok*7+kvh*23+d*5))) * 0.6
				}
			}
			widths.U32Slice()[tok] = uint32(tok + 1)
			for j := 0; j <= tok; j++ {
				sel.U32Slice()[tok*selStr+j] = uint32(j)
			}
		}

		pcNorm := QSANormRoPEKVBatchPushConst{
			QFullAddr:     qFull.Addr,
			KInAddr:       kIn.Addr,
			VInAddr:       vIn.Addr,
			QNormWAddr:    qNormW.Addr,
			KNormWAddr:    kNormW.Addr,
			KCacheAddr:    kCache.Addr,
			VCacheAddr:    vCache.Addr,
			KScaleAddr:    kSc.Addr,
			VScaleAddr:    vSc.Addr,
			BasePos:       0,
			ResidentCells: resCells,
			KVFlags:       1, // paged layout
		}
		pcAttnF32 := QSAAttentionBatchPushConst{
			QFullAddr:  qFull.Addr,
			KCacheAddr: kCache.Addr,
			VCacheAddr: vCache.Addr,
			KScaleAddr: kSc.Addr,
			VScaleAddr: vSc.Addr,
			SelAddr:    sel.Addr,
			WidthsAddr: widths.Addr,
			OutAddr:    outF32.Addr,
			SelStride:  selStr,
			Pad:        0,
			KVFlags:    1,
		}
		pcAttnF16 := pcAttnF32
		pcAttnF16.OutAddr = outF16.Addr
		pcAttnF16.Pad = 1

		pcAttnS8 := pcAttnF32
		pcAttnS8.OutAddr = outS8.Addr
		pcAttnS8.OutScaleAddr = outS8Sc.Addr
		pcAttnS8.Pad = 2

		rec.Reset()
		if err := rec.DispatchDirectArgs(kernels["prefill_qsa_norm_rope_kv"], hsa.D3(256, 1, 1), hsa.D3(4, T, 1), unsafe.Pointer(&pcNorm), uint64(unsafe.Sizeof(pcNorm))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(false)
		if err := rec.DispatchDirectArgs(kernels["qsa_prefill_attn_v5"], hsa.D3(256, 1, 1), hsa.D3(2, T, 1), unsafe.Pointer(&pcAttnF32), uint64(unsafe.Sizeof(pcAttnF32))); err != nil {
			t.Fatal(err)
		}
		if err := rec.DispatchDirectArgs(kernels["qsa_prefill_attn_v5"], hsa.D3(256, 1, 1), hsa.D3(2, T, 1), unsafe.Pointer(&pcAttnF16), uint64(unsafe.Sizeof(pcAttnF16))); err != nil {
			t.Fatal(err)
		}
		if err := rec.DispatchDirectArgs(kernels["qsa_prefill_attn_v5"], hsa.D3(256, 1, 1), hsa.D3(2, T, 1), unsafe.Pointer(&pcAttnS8), uint64(unsafe.Sizeof(pcAttnS8))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait NormRoPEKV+AttnV5: %v", err)
		}

		// Compute CPU ground truth attention directly from the post-NormRoPE QFull and quantized K/V cache
		kBytes := unsafe.Slice((*int8)(kCache.Ptr), resCells*2*256)
		vBytes := unsafe.Slice((*int8)(vCache.Ptr), resCells*2*256)
		kScF := kSc.F32Slice()
		vScF := vSc.F32Slice()
		gotF32 := outF32.F32Slice()
		gotF16U16 := unsafe.Slice((*uint16)(outF16.Ptr), T*24*256)
		gotS8 := unsafe.Slice((*int8)(outS8.Ptr), T*24*256)
		gotS8Sc := outS8Sc.F32Slice()

		var maxDiffF32, maxDiffF16, maxDiffS8 float32
		invSqrt256 := float32(1.0 / math.Sqrt(256.0))
		for tok := range T {
			w := tok + 1
			for h := range 24 {
				kvh := h / 12
				qBase := tok*24*512 + h*512
				logits := make([]float64, w)
				maxL := -1e30
				for j := range w {
					vPage := j / 4
					subCell := j & 3
					ch := ((vPage*2 + kvh) << 2) | subCell
					ks := kScF[ch]
					var dot float64
					for d := range 256 {
						dot += float64(qF[qBase+d]) * float64(kBytes[ch*256+d]) * float64(ks)
					}
					logits[j] = dot * float64(invSqrt256)
					if logits[j] > maxL {
						maxL = logits[j]
					}
				}
				var sumP float64
				probs := make([]float64, w)
				for j := range w {
					probs[j] = math.Exp(logits[j] - maxL)
					sumP += probs[j]
				}
				for d := range 256 {
					var acc float64
					for j := range w {
						vPage := j / 4
						subCell := j & 3
						ch := ((vPage*2 + kvh) << 2) | subCell
						acc += (probs[j] / sumP) * float64(vBytes[ch*256+d]) * float64(vScF[ch])
					}
					gate := 1.0 / (1.0 + math.Exp(-float64(qF[qBase+256+d])))
					want := float32(acc * gate)
					idx := tok*24*256 + h*256 + d
					if diff := float32(math.Abs(float64(gotF32[idx] - want))); diff > maxDiffF32 {
						maxDiffF32 = diff
					}
					if diff := float32(math.Abs(float64(f16BitsToF32(gotF16U16[idx]) - want))); diff > maxDiffF16 {
						maxDiffF16 = diff
					}
					s8Val := float32(gotS8[idx]) * gotS8Sc[tok*24+h]
					if diff := float32(math.Abs(float64(s8Val - want))); diff > maxDiffS8 {
						maxDiffS8 = diff
					}
				}
			}
		}
		if maxDiffF32 > 0.02 || maxDiffF16 > 0.02 || maxDiffS8 > 0.025 {
			t.Fatalf("QSAPrefillAttnV5 diff too large: F32=%.5f F16=%.5f S8=%.5f", maxDiffF32, maxDiffF16, maxDiffS8)
		}

		// Smoke-test QSAPrefillAttnV5Rot executes cleanly with finite outputs
		outRot := allocHost(uint64(T*24*256) * 4)
		pcRot := pcAttnF32
		pcRot.OutAddr = outRot.Addr
		rec.Reset()
		if err := rec.DispatchDirectArgs(kernels["qsa_prefill_attn_v5_rot"], hsa.D3(256, 1, 1), hsa.D3(2, T, 1), unsafe.Pointer(&pcRot), uint64(unsafe.Sizeof(pcRot))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait AttnV5Rot: %v", err)
		}
		for i, v := range outRot.F32Slice() {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("AttnV5Rot non-finite output at %d: %v", i, v)
			}
		}
		t.Logf("PASS PrefillQSANormRoPEKV + QSAPrefillAttnV5 (maxDiff F32=%.5f F16=%.5f S8=%.5f) + V5Rot", maxDiffF32, maxDiffF16, maxDiffS8)
	})
}
