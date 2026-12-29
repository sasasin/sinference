package isa

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestFront1BDiffAndBenchOnR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	rawSpecs := []rdna4.KernelSpec{
		BuildQSATopKSelectV3RawSpec(),
		BuildSealKVBlockMeanRawSpec(),
		BuildSealStageToINT8RotRawSpec(4, 4),
		BuildSealStageToINT8RotRawSpec(4, 2),
		BuildSealStageToINT8RotRawSpec(2, 4),
		BuildSealStageToINT8RotRawSpec(2, 2),
	}
	irSpecs := []rdna4.KernelSpec{
		qsaTopKSelectV3IRSpec(),
		sealKVBlockMeanIRSpec(),
		sealStageToINT8RotIRSpec(4, 4),
		sealStageToINT8RotIRSpec(4, 2),
		sealStageToINT8RotIRSpec(2, 4),
		sealStageToINT8RotIRSpec(2, 2),
	}

	for i, sp := range rawSpecs {
		irSp := irSpecs[i]
		t.Logf("%-32s RAW: VGPR=%3d SGPR=%3d LDS=%5dB Code=%5dB | IR: VGPR=%3d SGPR=%3d LDS=%5dB Code=%5dB",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, len(sp.Code)*4,
			irSp.VGPRCount, irSp.SGPRCount, irSp.LDSBytes, len(irSp.Code)*4)
	}

	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	loadAll := func(specs []rdna4.KernelSpec, tag string) (*hsa.Executable, []*hsa.Kernel) {
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable(%s): %v", tag, err)
		}
		ks := make([]*hsa.Kernel, len(specs))
		for i, sp := range specs {
			k, err := exe.ResolveKernel(sp.Name)
			if err != nil {
				t.Fatalf("ResolveKernel(%s/%s): %v", tag, sp.Name, err)
			}
			ks[i] = k
		}
		return exe, ks
	}
	exeRaw, kRaw := loadAll(rawSpecs, "RAW")
	defer exeRaw.Destroy()
	exeIR, kIR := loadAll(irSpecs, "IR")
	defer exeIR.Destroy()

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
		clear(b.Bytes())
		t.Cleanup(func() { b.Free() })
		return b
	}
	allocVRAM := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(bytes)
		if err != nil {
			return allocHost(bytes)
		}
		if err := b.AllowCPUAccess(); err != nil {
			b.Free()
			return allocHost(bytes)
		}
		clear(b.Bytes())
		t.Cleanup(func() { b.Free() })
		return b
	}
	u16Slice := func(b *hsa.Buffer, n uint64) []uint16 {
		return unsafe.Slice((*uint16)(b.Ptr), n)
	}
	u64Slice := func(b *hsa.Buffer, n uint64) []uint64 {
		return unsafe.Slice((*uint64)(b.Ptr), n)
	}

	run3D := func(k *hsa.Kernel, lx, gx, gy, gz uint32, args unsafe.Pointer, argSz uint64) {
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, gz, args, argSz); err != nil {
			t.Fatalf("DispatchDirectArgs: %v", err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait: %v", err)
		}
	}

	bench3D := func(k *hsa.Kernel, lx, gx, gy, gz uint32, args unsafe.Pointer, argSz uint64, iters int) float64 {
		run3D(k, lx, gx, gy, gz, args, argSz)
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			rec.Reset()
			_ = rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, gz, args, argSz)
			_, _ = rec.SubmitAndWait(q)
		}
		return float64(time.Since(t0).Microseconds()) / float64(iters)
	}

	cmpU32 := func(t *testing.T, label string, got, want []uint32) {
		t.Helper()
		diffs := 0
		for i := range want {
			if got[i] != want[i] {
				if diffs < 8 {
					t.Errorf("%s[%d]: got 0x%08x want 0x%08x", label, i, got[i], want[i])
				}
				diffs++
			}
		}
		if diffs > 0 {
			t.Fatalf("%s: %d/%d u32 mismatches", label, diffs, len(want))
		}
	}

	cmpF32 := func(t *testing.T, label string, got, want []float32, maxAbsTol float64) {
		t.Helper()
		diffs := 0
		maxDiff := 0.0
		for i := range want {
			g, w := math.Float32bits(got[i]), math.Float32bits(want[i])
			if g != w {
				d := math.Abs(float64(got[i]) - float64(want[i]))
				if d > maxDiff {
					maxDiff = d
				}
				if d > maxAbsTol || math.IsNaN(float64(got[i])) {
					if diffs < 8 {
						t.Errorf("%s[%d]: got %.8g (0x%08x) want %.8g (0x%08x) diff=%.3e", label, i, got[i], g, want[i], w, d)
					}
					diffs++
				}
			}
		}
		if diffs > 0 {
			t.Fatalf("%s: %d/%d f32 mismatches (maxDiff=%.3e tol=%.3e)", label, diffs, len(want), maxDiff, maxAbsTol)
		}
		if maxDiff > 0 {
			t.Logf("%s: maxDiff=%.3e (within tol=%.3e)", label, maxDiff, maxAbsTol)
		}
	}

	f32ToF16 := func(f float32) uint16 {
		b := math.Float32bits(f)
		sign := uint16((b >> 16) & 0x8000)
		exp := int((b>>23)&0xFF) - 127 + 15
		mant := b & 0x7FFFFF
		if exp <= 0 {
			return sign
		}
		if exp >= 31 {
			return sign | 0x7BFF
		}
		return sign | uint16(exp<<10) | uint16(mant>>13)
	}
	f16ToF32 := func(h uint16) float32 {
		sign := uint32(h>>15) << 31
		exp := int((h >> 10) & 0x1F)
		mant := uint32(h & 0x3FF)
		if exp == 0 {
			return math.Float32frombits(sign)
		}
		if exp == 31 {
			return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
		}
		return math.Float32frombits(sign | uint32(exp-15+127)<<23 | (mant << 13))
	}

	rngState := uint64(0xCAFEBABE12345678)
	nextU32 := func() uint32 {
		rngState ^= rngState << 13
		rngState ^= rngState >> 7
		rngState ^= rngState << 17
		return uint32(rngState)
	}

	// =========================================================================
	// 1. QSATopKSelectV3 Differential Tests & Benchmark
	// =========================================================================
	t.Run("QSATopKSelectV3", func(t *testing.T) {
		type topKCase struct {
			name        string
			T           uint32
			basePos     uint32
			nBlocks     uint32
			resCells    uint32
			selStride   uint32
			topKB       uint32
			useLive     bool
			useCand     bool
			candCount   uint32
			tileBase    uint32
			flags       uint32
			forceZero   bool
			forceTie512 bool
		}
		cases := []topKCase{
			{name: "short_raw", T: 4, basePos: 496, nBlocks: 128, resCells: 0, selStride: 2052, topKB: 512, flags: 0},
			{name: "short_mod", T: 4, basePos: 496, nBlocks: 128, resCells: 333, selStride: 2052, topKB: 512, flags: 8},
			{name: "long_fasteq_4k", T: 8, basePos: 16380, nBlocks: 4098, resCells: 0, selStride: 2052, topKB: 512, flags: 0},
			{name: "long_fasteq_mod_rc", T: 4, basePos: 16380, nBlocks: 4098, resCells: 1021, selStride: 2052, topKB: 512, flags: 8},
			{name: "long_zero_fallback", T: 4, basePos: 16380, nBlocks: 4098, resCells: 0, selStride: 2052, topKB: 512, forceZero: true},
			{name: "long_tie_fallback", T: 4, basePos: 16380, nBlocks: 4098, resCells: 0, selStride: 2052, topKB: 512, forceTie512: true},
			{name: "long_indirect_live", T: 4, basePos: 32764, nBlocks: 8192, resCells: 0, selStride: 2052, topKB: 512, useLive: true, useCand: true, candCount: 2048, tileBase: 1},
		}

		for _, tc := range cases {
			nBlocksEff := tc.nBlocks
			if tc.useCand {
				nBlocksEff = tc.candCount
			}
			nGroups := (nBlocksEff + 7) >> 3
			nSG := (nBlocksEff + 127) >> 7
			scWords := uint64(tc.T) * uint64(nGroups) * 4
			gmWords := uint64(tc.T) * uint64(nSG*8)
			sgWords := uint64(tc.T) * uint64(nSG)
			selWords := uint64(tc.T) * uint64(tc.selStride)
			usedWords := uint64((tc.nBlocks + 32) / 32)
			if usedWords < 64 {
				usedWords = 64
			}
			chosWords := uint64(tc.T) * 512
			if tc.flags&8 != 0 {
				chosWords = uint64(tc.nBlocks + 16)
			}

			bSc := allocHost(scWords * 4)
			bGm := allocHost(gmWords * 4)
			bSg := allocHost(sgWords * 4)
			bSelR := allocHost(selWords * 4)
			bSelI := allocHost(selWords * 4)
			bWidR := allocHost(uint64(tc.T) * 4)
			bWidI := allocHost(uint64(tc.T) * 4)
			bUsedR := allocHost(usedWords * 4)
			bUsedI := allocHost(usedWords * 4)
			bChosR := allocHost(chosWords * 4)
			bChosI := allocHost(chosWords * 4)
			bLive := allocHost(16)
			bCand := allocHost(uint64(tc.tileBase+2) * uint64(max(tc.candCount, 1)) * 4)

			sc := u16Slice(bSc, scWords*2)
			gm := u16Slice(bGm, gmWords*2)
			sg := bSg.F32Slice()[:sgWords]

			for ti := uint32(0); ti < tc.T; ti++ {
				for g := uint32(0); g < nGroups; g++ {
					var gmax float32
					for bi := uint32(0); bi < 8; bi++ {
						idx := uint64(ti)*uint64(nGroups)*8 + uint64(g)*8 + uint64(bi)
						var v float32
						switch {
						case tc.forceZero:
							v = 0
						case tc.forceTie512:
							if (g*8+bi)%3 == 0 {
								v = 1.0
							} else {
								v = 0.25
							}
						default:
							v = float32(nextU32()%10000) / 100.0
						}
						h := f32ToF16(v)
						sc[idx] = h
						fv := f16ToF32(h)
						if fv > gmax {
							gmax = fv
						}
					}
					gm[uint64(ti)*uint64(nSG)*16+uint64(g)] = f32ToF16(gmax)
				}
				for sgi := uint32(0); sgi < nSG; sgi++ {
					var smax float32
					for gg := uint32(0); gg < 16; gg++ {
						g := sgi*16 + gg
						if g < nGroups {
							v := f16ToF32(gm[uint64(ti)*uint64(nSG)*16+uint64(g)])
							if v > smax {
								smax = v
							}
						}
					}
					sg[uint64(ti)*uint64(nSG)+uint64(sgi)] = smax
				}
			}
			bLive.U32Slice()[0] = tc.basePos
			if tc.useCand {
				cand := bCand.U32Slice()[:uint64(tc.tileBase+2)*uint64(tc.candCount)]
				for i := range cand {
					cand[i] = uint32(i) % tc.nBlocks
				}
			}

			clearSlice := func(b *hsa.Buffer) {
				s := b.U32Slice()
				for i := range s {
					s[i] = 0
				}
			}
			clearSlice(bSelR)
			clearSlice(bSelI)
			clearSlice(bWidR)
			clearSlice(bWidI)
			clearSlice(bUsedR)
			clearSlice(bUsedI)
			clearSlice(bChosR)
			clearSlice(bChosI)

			pcBase := QSAScorerPushConst{
				ScoresAddr:        bSc.Addr,
				GroupMaxAddr:      bGm.Addr,
				BasePos:           tc.basePos,
				T:                 tc.T,
				NBlocks:           tc.nBlocks,
				ResidentCells:     tc.resCells,
				SelStride:         tc.selStride,
				TopKBlocks:        tc.topKB,
				Flags:             tc.flags,
				SuperGroupMaxAddr: bSg.Addr,
				CandCount:         tc.candCount,
				TileBase:          tc.tileBase,
			}
			if tc.useLive {
				pcBase.LiveBasePosAddr = bLive.Addr
				pcBase.BasePos = 0
				pcBase.NBlocks = 0
			}
			if tc.useCand {
				pcBase.CandBlocksAddr = bCand.Addr
			}

			pcR := pcBase
			pcR.SelAddr = bSelR.Addr
			pcR.WidthsAddr = bWidR.Addr
			pcR.UsedBitsAddr = bUsedR.Addr
			pcR.ChosenBlocksAddr = bChosR.Addr

			pcI := pcBase
			pcI.SelAddr = bSelI.Addr
			pcI.WidthsAddr = bWidI.Addr
			pcI.UsedBitsAddr = bUsedI.Addr
			pcI.ChosenBlocksAddr = bChosI.Addr

			run3D(kIR[0], 256, tc.T, 1, 1, unsafe.Pointer(&pcI), uint64(unsafe.Sizeof(pcI)))
			run3D(kRaw[0], 256, tc.T, 1, 1, unsafe.Pointer(&pcR), uint64(unsafe.Sizeof(pcR)))

			cmpU32(t, tc.name+".widths", bWidR.U32Slice()[:tc.T], bWidI.U32Slice()[:tc.T])
			cmpU32(t, tc.name+".sel", bSelR.U32Slice()[:selWords], bSelI.U32Slice()[:selWords])
			cmpU32(t, tc.name+".usedBits", bUsedR.U32Slice()[:usedWords], bUsedI.U32Slice()[:usedWords])
			cmpU32(t, tc.name+".chosen", bChosR.U32Slice()[:chosWords], bChosI.U32Slice()[:chosWords])
			t.Logf("%s: BIT-EXACT PASS", tc.name)
		}

		// Benchmark 960K-like single tile (T=64, nBlocks=240000) in real GDDR6 VRAM
		const T, nBlocks, selStride = uint32(64), uint32(240000), uint32(2052)
		nGroups := (nBlocks + 7) >> 3
		nSG := (nBlocks + 127) >> 7
		bSc := allocVRAM(uint64(T) * uint64(nGroups) * 16)
		bGm := allocVRAM(uint64(T) * uint64(nSG*8) * 4)
		bSg := allocVRAM(uint64(T) * uint64(nSG) * 4)
		bSel := allocVRAM(uint64(T) * uint64(selStride) * 4)
		bWid := allocVRAM(uint64(T) * 4)
		bUsed := allocVRAM(uint64((nBlocks+32)/32) * 4)
		sc := u16Slice(bSc, uint64(T)*uint64(nGroups)*8)
		gm := u16Slice(bGm, uint64(T)*uint64(nSG)*16)
		sg := bSg.F32Slice()[:uint64(T)*uint64(nSG)]
		for ti := uint32(0); ti < T; ti++ {
			for g := uint32(0); g < nGroups; g++ {
				var gmax float32
				for bi := uint32(0); bi < 8; bi++ {
					v := float32(nextU32()%1000) / 100.0
					h := f32ToF16(v)
					sc[uint64(ti)*uint64(nGroups)*8+uint64(g)*8+uint64(bi)] = h
					if fv := f16ToF32(h); fv > gmax {
						gmax = fv
					}
				}
				gm[uint64(ti)*uint64(nSG)*16+uint64(g)] = f32ToF16(gmax)
			}
			for sgi := uint32(0); sgi < nSG; sgi++ {
				var smax float32
				for gg := uint32(0); gg < 16; gg++ {
					if g := sgi*16 + gg; g < nGroups {
						if fv := f16ToF32(gm[uint64(ti)*uint64(nSG)*16+uint64(g)]); fv > smax {
							smax = fv
						}
					}
				}
				sg[uint64(ti)*uint64(nSG)+uint64(sgi)] = smax
			}
		}
		pc := QSAScorerPushConst{
			ScoresAddr:        bSc.Addr,
			GroupMaxAddr:      bGm.Addr,
			SelAddr:           bSel.Addr,
			WidthsAddr:        bWid.Addr,
			BasePos:           nBlocks * 4,
			T:                 T,
			NBlocks:           nBlocks,
			SelStride:         selStride,
			TopKBlocks:        512,
			UsedBitsAddr:      bUsed.Addr,
			SuperGroupMaxAddr: bSg.Addr,
		}
		// Verify bit-exact parity at full 960K (1875 SGs > 1024, exercises Pass 0a + smemSurv overflow!)
		bSelRef := allocVRAM(uint64(T) * uint64(selStride) * 4)
		bWidRef := allocVRAM(uint64(T) * 4)
		bUsedRef := allocVRAM(uint64((nBlocks+32)/32) * 4)
		pcRef := pc
		pcRef.SelAddr, pcRef.WidthsAddr, pcRef.UsedBitsAddr = bSelRef.Addr, bWidRef.Addr, bUsedRef.Addr
		run3D(kIR[0], 256, T, 1, 1, unsafe.Pointer(&pcRef), uint64(unsafe.Sizeof(pcRef)))
		run3D(kRaw[0], 256, T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
		cmpU32(t, "960k_dense.widths", bWid.U32Slice()[:T], bWidRef.U32Slice()[:T])
		cmpU32(t, "960k_dense.sel", bSel.U32Slice()[:uint64(T)*uint64(selStride)], bSelRef.U32Slice()[:uint64(T)*uint64(selStride)])
		cmpU32(t, "960k_dense.usedBits", bUsed.U32Slice()[:(nBlocks+32)/32], bUsedRef.U32Slice()[:(nBlocks+32)/32])
		t.Logf("960k_dense (1875 SGs, Pass 0a + overflow): BIT-EXACT PASS")

		usIR := bench3D(kIR[0], 256, T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), 20)
		usRaw := bench3D(kRaw[0], 256, T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), 20)
		t.Logf("BENCH QSATopKSelectV3 (T=64, 960K dense, VRAM): IR=%.1f µs -> RAW=%.1f µs (%.2fx)", usIR, usRaw, usIR/usRaw)

		// Realistic sparse 960K workload (2% hot blocks, rest near-zero)
		for ti := uint32(0); ti < T; ti++ {
			for g := uint32(0); g < nGroups; g++ {
				var gmax float32
				hotGrp := (g*31+ti*17)%50 == 0
				for bi := uint32(0); bi < 8; bi++ {
					var v float32
					if hotGrp {
						v = 10.0 + float32(nextU32()%1000)/100.0
					} else {
						v = float32(nextU32()%50) / 1000.0
					}
					h := f32ToF16(v)
					sc[uint64(ti)*uint64(nGroups)*8+uint64(g)*8+uint64(bi)] = h
					if fv := f16ToF32(h); fv > gmax {
						gmax = fv
					}
				}
				gm[uint64(ti)*uint64(nSG)*16+uint64(g)] = f32ToF16(gmax)
			}
			for sgi := uint32(0); sgi < nSG; sgi++ {
				var smax float32
				for gg := uint32(0); gg < 16; gg++ {
					if g := sgi*16 + gg; g < nGroups {
						if fv := f16ToF32(gm[uint64(ti)*uint64(nSG)*16+uint64(g)]); fv > smax {
							smax = fv
						}
					}
				}
				sg[uint64(ti)*uint64(nSG)+uint64(sgi)] = smax
			}
		}
		usIRSp := bench3D(kIR[0], 256, T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), 20)
		usRawSp := bench3D(kRaw[0], 256, T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), 20)
		t.Logf("BENCH QSATopKSelectV3 (T=64, 960K sparse 2%%, VRAM): IR=%.1f µs -> RAW=%.1f µs (%.2fx)", usIRSp, usRawSp, usIRSp/usRawSp)
	})

	// =========================================================================
	// 2. SealKVBlockMean Differential Tests & Benchmark
	// =========================================================================
	t.Run("SealKVBlockMean", func(t *testing.T) {
		const numBlocks = uint32(4)
		const startBlk = uint32(31) // wraps across WinKV ring slot 511 -> 0!
		winElems := uint64(512 * 2 * 2 * 256)
		stageT := uint32(24) // covers part of block 32 & block 33
		stageBase := uint32(32*16 + 8)
		stageElems := uint64(stageT) * 2 * 2 * 256
		meanWords := uint64(64 * 2 * SealKVMeanU32PerH)
		resNormElems := uint64(numBlocks*16) * 2 * 2 * 256
		resScWords := uint64(numBlocks*16) * 2 * 2

		bWin := allocHost(winElems * 2)
		bStage := allocHost(stageElems * 2)
		bMeanR := allocHost(meanWords * 4)
		bMeanI := allocHost(meanWords * 4)
		bRNR := allocHost(resNormElems * 4)
		bRNI := allocHost(resNormElems * 4)
		bRSR := allocHost(resScWords * 4)
		bRSI := allocHost(resScWords * 4)

		win := u16Slice(bWin, winElems)
		for i := range win {
			v := (float32(int32(nextU32()%2000)-1000) / 100.0)
			win[i] = f32ToF16(v)
		}
		stage := u16Slice(bStage, stageElems)
		for i := range stage {
			v := (float32(int32(nextU32()%2000)-1000) / 100.0)
			stage[i] = f32ToF16(v)
		}

		for _, withStage := range []bool{false, true} {
			stAddr := uint64(0)
			stBase := uint32(0)
			stT := uint32(0)
			tag := "win_only"
			if withStage {
				stAddr = bStage.Addr
				stBase = stageBase
				stT = stageT
				tag = "win_plus_stage"
			}
			pcR := SealKVBlockMeanPushConst{
				WinKVAddr: bWin.Addr, StageKVAddr: stAddr,
				MeanAddr: bMeanR.Addr, ResNormAddr: bRNR.Addr, ResScaleAddr: bRSR.Addr,
				StartBlock: startBlk, StageBasePos: stBase, StageT: stT,
			}
			pcI := pcR
			pcI.MeanAddr = bMeanI.Addr
			pcI.ResNormAddr = bRNI.Addr
			pcI.ResScaleAddr = bRSI.Addr

			run3D(kIR[1], 256, numBlocks, 2, 2, unsafe.Pointer(&pcI), uint64(unsafe.Sizeof(pcI)))
			run3D(kRaw[1], 256, numBlocks, 2, 2, unsafe.Pointer(&pcR), uint64(unsafe.Sizeof(pcR)))

			cmpU32(t, tag+".mean", bMeanR.U32Slice()[:meanWords], bMeanI.U32Slice()[:meanWords])
			cmpF32(t, tag+".resNorm", bRNR.F32Slice()[:resNormElems], bRNI.F32Slice()[:resNormElems], 0)
			cmpU32(t, tag+".resScale", bRSR.U32Slice()[:resScWords], bRSI.U32Slice()[:resScWords])
			t.Logf("SealKVBlockMean(%s): BIT-EXACT PASS", tag)
		}

		pcBench := SealKVBlockMeanPushConst{
			WinKVAddr: bWin.Addr, StageKVAddr: bStage.Addr,
			MeanAddr: bMeanR.Addr, ResNormAddr: bRNR.Addr, ResScaleAddr: bRSR.Addr,
			StartBlock: startBlk, StageBasePos: stageBase, StageT: stageT,
		}
		usIR := bench3D(kIR[1], 256, numBlocks, 2, 2, unsafe.Pointer(&pcBench), uint64(unsafe.Sizeof(pcBench)), 20)
		usRaw := bench3D(kRaw[1], 256, numBlocks, 2, 2, unsafe.Pointer(&pcBench), uint64(unsafe.Sizeof(pcBench)), 20)
		t.Logf("BENCH SealKVBlockMean (4 blk): IR=%.1f µs -> RAW=%.1f µs (%.2fx)", usIR, usRaw, usIR/usRaw)

		const bigBlocks = uint32(64)
		bBigWin := allocVRAM(winElems * 2)
		bBigMean := allocVRAM(meanWords * 4)
		bBigRN := allocVRAM(uint64(bigBlocks*16) * 2 * 2 * 256 * 4)
		bBigRS := allocVRAM(uint64(bigBlocks*16) * 2 * 2 * 4)
		pcBig := SealKVBlockMeanPushConst{
			WinKVAddr: bBigWin.Addr, MeanAddr: bBigMean.Addr,
			ResNormAddr: bBigRN.Addr, ResScaleAddr: bBigRS.Addr,
			StartBlock: 0,
		}
		usIRBig := bench3D(kIR[1], 256, bigBlocks, 2, 2, unsafe.Pointer(&pcBig), uint64(unsafe.Sizeof(pcBig)), 20)
		usRawBig := bench3D(kRaw[1], 256, bigBlocks, 2, 2, unsafe.Pointer(&pcBig), uint64(unsafe.Sizeof(pcBig)), 20)
		t.Logf("BENCH SealKVBlockMean (64 blk, VRAM): IR=%.1f µs -> RAW=%.1f µs (%.2fx)", usIRBig, usRawBig, usIRBig/usRawBig)
	})

	// =========================================================================
	// 3. SealStageToINT8Rot Differential Tests & Benchmark (all 4 bit combos)
	// =========================================================================
	t.Run("SealStageToINT8Rot", func(t *testing.T) {
		const (
			numPages   = uint32(6)
			sealedEnd  = uint32(256)
			stage1CapP = uint32(4)
		)
		logPages := []uint32{0, 31, 32, 40, 64, 65}

		bKCache := allocHost(64 * 1024)
		bVCache := allocHost(64 * 1024)
		bKSc := allocHost(4 * 1024)
		bVSc := allocHost(4 * 1024)
		bSysK := allocHost(64 * 1024)
		bSysV := allocHost(64 * 1024)
		bSysKSc := allocHost(4 * 1024)
		bSysVSc := allocHost(4 * 1024)
		bP2S := allocHost(256 * 4)
		bSysDir := allocHost(4 * 8 * 4)
		bSink := allocHost(128 * 2 * 2 * 256 * 2)
		bWin := allocHost(512 * 2 * 2 * 256 * 2)
		bStageKV := allocHost(16 * 2 * 2 * 256 * 2)
		bMean := allocHost(64 * 2 * SealKVMeanU32PerH * 4)
		bCB := allocHost(1024 * 4)
		bLogPages := allocHost(uint64(numPages) * 4)
		bCntPtr := allocHost(16)

		fillU32 := func(b *hsa.Buffer) {
			s := b.U32Slice()
			for i := range s {
				s[i] = nextU32()
			}
		}
		fillU32(bKCache)
		fillU32(bVCache)
		fillU32(bSysK)
		fillU32(bSysV)

		fillF16 := func(b *hsa.Buffer, n uint64) {
			s := u16Slice(b, n)
			for i := range s {
				s[i] = f32ToF16(float32(int32(nextU32()%400)-200) / 100.0)
			}
		}
		fillF16(bKSc, 4*1024/2)
		fillF16(bVSc, 4*1024/2)
		fillF16(bSysKSc, 4*1024/2)
		fillF16(bSysVSc, 4*1024/2)
		fillF16(bSink, 128*2*2*256)
		fillF16(bWin, 512*2*2*256)
		fillF16(bStageKV, 16*2*2*256)

		cb := bCB.F32Slice()[:1024]
		for i := range cb {
			cb[i] = float32(int32(i)-512) / 256.0
		}
		meanU32 := bMean.U32Slice()[:64*2*SealKVMeanU32PerH]
		for i := range meanU32 {
			meanU32[i] = nextU32()
		}
		meanF32 := bMean.F32Slice()[:64*2*SealKVMeanU32PerH]
		for rec := 0; rec < 64*2; rec++ {
			meanF32[rec*SealKVMeanU32PerH+64] = 0.05
			meanF32[rec*SealKVMeanU32PerH+65] = 0.07
		}

		p2s := bP2S.U32Slice()[:256]
		for i := range p2s {
			p2s[i] = uint32(i & 63)
		}
		p2s[40] = 0xFFFFFFFF

		sysDir := u64Slice(bSysDir, 16)
		sysDir[0] = bSysK.Addr
		sysDir[1] = bSysV.Addr
		sysDir[2] = bSysKSc.Addr
		sysDir[3] = bSysVSc.Addr

		copy(bLogPages.U32Slice()[:numPages], logPages)
		bCntPtr.U32Slice()[3] = numPages

		combos := [][2]int{{4, 4}, {4, 2}, {2, 4}, {2, 2}}
		for ci, c := range combos {
			kIdx := 2 + ci
			bDstK1R := allocHost(uint64(stage1CapP) * 2 * 4 * 256)
			bDstV1R := allocHost(uint64(stage1CapP) * 2 * 4 * 256)
			bDstKSc1R := allocHost(uint64(stage1CapP) * 2 * 4 * 4)
			bDstVSc1R := allocHost(uint64(stage1CapP) * 2 * 4 * 4)
			bDstK2R := allocHost(uint64(numPages) * 2 * 4 * 256)
			bDstV2R := allocHost(uint64(numPages) * 2 * 4 * 256)
			bDstKSc2R := allocHost(uint64(numPages) * 2 * 4 * 4)
			bDstVSc2R := allocHost(uint64(numPages) * 2 * 4 * 4)
			bP2StgR := allocHost(256 * 4)

			bDstK1I := allocHost(uint64(stage1CapP) * 2 * 4 * 256)
			bDstV1I := allocHost(uint64(stage1CapP) * 2 * 4 * 256)
			bDstKSc1I := allocHost(uint64(stage1CapP) * 2 * 4 * 4)
			bDstVSc1I := allocHost(uint64(stage1CapP) * 2 * 4 * 4)
			bDstK2I := allocHost(uint64(numPages) * 2 * 4 * 256)
			bDstV2I := allocHost(uint64(numPages) * 2 * 4 * 256)
			bDstKSc2I := allocHost(uint64(numPages) * 2 * 4 * 4)
			bDstVSc2I := allocHost(uint64(numPages) * 2 * 4 * 4)
			bP2StgI := allocHost(256 * 4)

			bDescR := allocHost(10 * 8)
			bDescI := allocHost(10 * 8)
			meta := uint64(260) | (uint64(stage1CapP) << 32)
			descR := u64Slice(bDescR, 10)
			descR[0], descR[1], descR[2], descR[3] = bDstK1R.Addr, bDstV1R.Addr, bDstKSc1R.Addr, bDstVSc1R.Addr
			descR[4], descR[5], descR[6], descR[7] = bDstK2R.Addr, bDstV2R.Addr, bDstKSc2R.Addr, bDstVSc2R.Addr
			descR[8], descR[9] = bStageKV.Addr, meta
			descI := u64Slice(bDescI, 10)
			descI[0], descI[1], descI[2], descI[3] = bDstK1I.Addr, bDstV1I.Addr, bDstKSc1I.Addr, bDstVSc1I.Addr
			descI[4], descI[5], descI[6], descI[7] = bDstK2I.Addr, bDstV2I.Addr, bDstKSc2I.Addr, bDstVSc2I.Addr
			descI[8], descI[9] = bStageKV.Addr, meta

			pcR := SealStageToFP16RotPushConst{
				KCacheAddr: bKCache.Addr, VCacheAddr: bVCache.Addr,
				KScaleAddr: bKSc.Addr, VScaleAddr: bVSc.Addr,
				PageToSlotAddr: bP2S.Addr, SysDirAddr: bSysDir.Addr,
				SinkKVAddr: bSink.Addr, WinKVAddr: bWin.Addr,
				MeanAddr: bMean.Addr, CodebookAddr: bCB.Addr,
				DstDescAddr: bDescR.Addr, LogPagesAddr: bLogPages.Addr,
				PageToStageAddr: bP2StgR.Addr, CountPtrAddr: bCntPtr.Addr,
				StartPageOrDst: 0, PageCount: 0, SealedEnd: sealedEnd, Flags: 0,
			}
			pcI := pcR
			pcI.DstDescAddr = bDescI.Addr
			pcI.PageToStageAddr = bP2StgI.Addr

			run3D(kIR[kIdx], 256, numPages, 1, 1, unsafe.Pointer(&pcI), uint64(unsafe.Sizeof(pcI)))
			run3D(kRaw[kIdx], 256, numPages, 1, 1, unsafe.Pointer(&pcR), uint64(unsafe.Sizeof(pcR)))

			tag := rawSpecs[kIdx].Name
			cmpU32(t, tag+".p2Stg", bP2StgR.U32Slice()[:256], bP2StgI.U32Slice()[:256])
			cmpU32(t, tag+".K1", bDstK1R.U32Slice()[:stage1CapP*2*4*64], bDstK1I.U32Slice()[:stage1CapP*2*4*64])
			cmpU32(t, tag+".V1", bDstV1R.U32Slice()[:stage1CapP*2*4*64], bDstV1I.U32Slice()[:stage1CapP*2*4*64])
			cmpF32(t, tag+".KSc1", bDstKSc1R.F32Slice()[:stage1CapP*2*4], bDstKSc1I.F32Slice()[:stage1CapP*2*4], 0)
			cmpF32(t, tag+".VSc1", bDstVSc1R.F32Slice()[:stage1CapP*2*4], bDstVSc1I.F32Slice()[:stage1CapP*2*4], 0)
			cmpU32(t, tag+".K2", bDstK2R.U32Slice()[:2*2*4*64], bDstK2I.U32Slice()[:2*2*4*64])
			cmpU32(t, tag+".V2", bDstV2R.U32Slice()[:2*2*4*64], bDstV2I.U32Slice()[:2*2*4*64])
			cmpF32(t, tag+".KSc2", bDstKSc2R.F32Slice()[:2*2*4], bDstKSc2I.F32Slice()[:2*2*4], 0)
			cmpF32(t, tag+".VSc2", bDstVSc2R.F32Slice()[:2*2*4], bDstVSc2I.F32Slice()[:2*2*4], 0)
			t.Logf("%s k=%d v=%d: BIT-EXACT PASS", tag, c[0], c[1])

			if c[0] == 4 && c[1] == 2 {
				usIR := bench3D(kIR[kIdx], 256, numPages, 1, 1, unsafe.Pointer(&pcI), uint64(unsafe.Sizeof(pcI)), 20)
				usRaw := bench3D(kRaw[kIdx], 256, numPages, 1, 1, unsafe.Pointer(&pcR), uint64(unsafe.Sizeof(pcR)), 20)
				t.Logf("BENCH %s (6 pg): IR=%.1f µs -> RAW=%.1f µs (%.2fx)", tag, usIR, usRaw, usIR/usRaw)

				const bigPages = uint32(512)
				bKCV := allocVRAM(64 * 1024)
				bVCV := allocVRAM(64 * 1024)
				bKSV := allocVRAM(4 * 1024)
				bVSV := allocVRAM(4 * 1024)
				bP2SV := allocVRAM(256 * 4)
				bMeanV := allocVRAM(64 * 2 * SealKVMeanU32PerH * 4)
				bCBV := allocVRAM(1024 * 4)
				copy(bP2SV.U32Slice()[:256], bP2S.U32Slice()[:256])
				copy(bCBV.F32Slice()[:1024], bCB.F32Slice()[:1024])
				copy(bMeanV.U32Slice(), bMean.U32Slice())
				bLPBig := allocVRAM(uint64(bigPages) * 4)
				lpBig := bLPBig.U32Slice()[:bigPages]
				for i := range lpBig {
					lpBig[i] = 32 + uint32(i%16) // all sealed VRAM pages
				}
				bKBig := allocVRAM(uint64(bigPages) * 2 * 4 * 256)
				bVBig := allocVRAM(uint64(bigPages) * 2 * 4 * 256)
				bKScBig := allocVRAM(uint64(bigPages) * 2 * 4 * 4)
				bVScBig := allocVRAM(uint64(bigPages) * 2 * 4 * 4)
				bDescBig := allocVRAM(10 * 8)
				dBig := u64Slice(bDescBig, 10)
				dBig[0], dBig[1], dBig[2], dBig[3] = bKBig.Addr, bVBig.Addr, bKScBig.Addr, bVScBig.Addr
				pcBig := SealStageToFP16RotPushConst{
					KCacheAddr: bKCV.Addr, VCacheAddr: bVCV.Addr,
					KScaleAddr: bKSV.Addr, VScaleAddr: bVSV.Addr,
					PageToSlotAddr: bP2SV.Addr, SysDirAddr: bSysDir.Addr,
					SinkKVAddr: bSink.Addr, WinKVAddr: bWin.Addr,
					MeanAddr: bMeanV.Addr, CodebookAddr: bCBV.Addr,
					DstDescAddr: bDescBig.Addr, LogPagesAddr: bLPBig.Addr,
					PageCount: bigPages, SealedEnd: 65536,
				}
				usIRBig := bench3D(kIR[kIdx], 256, bigPages, 1, 1, unsafe.Pointer(&pcBig), uint64(unsafe.Sizeof(pcBig)), 20)
				usRawBig := bench3D(kRaw[kIdx], 256, bigPages, 1, 1, unsafe.Pointer(&pcBig), uint64(unsafe.Sizeof(pcBig)), 20)
				t.Logf("BENCH %s (512 sealed pg, VRAM): IR=%.1f µs -> RAW=%.1f µs (%.2fx)", tag, usIRBig, usRawBig, usIRBig/usRawBig)
			}
		}
	})
}
