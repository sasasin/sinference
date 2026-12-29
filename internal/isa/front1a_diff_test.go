package isa

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestFront1ADiffAndBenchOnR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	rawSpecs := []rdna4.KernelSpec{
		BuildQSAScorerS8RawSpec(QSAScorerModeCoarse),
		BuildQSAScorerS8RawSpec(QSAScorerModeFine),
		BuildQSAScorerS8RawSpec(QSAScorerModeIndirect),
		BuildKVPageTransferRawSpec(true),
		BuildKVPageTransferRawSpec(false),
		BuildDequantQ8FP16RawSpec(),
		BuildDequantQ8S8256RawSpec(),
		BuildDequantQ6S8256RawSpec(),
	}
	irSpecs := []rdna4.KernelSpec{
		qsaCoarseScorerS8IRSpec(),
		qsaBlockScorerS8CoopV4IRSpec(),
		qsaBlockScorerS8IndirectV4IRSpec(),
		kvPageTransferIRSpec(true),
		kvPageTransferIRSpec(false),
		dequantQ8_0SoAToFP16IRSpec(),
		dequantQ8_0SoAToInt8IRSpec(true),
		dequantQ6_KToInt8IRSpec(true),
	}

	for i, sp := range rawSpecs {
		irSp := irSpecs[i]
		t.Logf("%-32s RAW: VGPR=%3d SGPR=%2d LDS=%5dB Code=%5dB | IR: VGPR=%3d SGPR=%2d LDS=%5dB Code=%5dB",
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
		t.Cleanup(func() { b.Free() })
		return b
	}

	run := func(k *hsa.Kernel, lx, gx, gy uint32, args unsafe.Pointer, argSz uint64) {
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, 1, args, argSz); err != nil {
			t.Fatalf("DispatchDirectArgs: %v", err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("SubmitAndWait: %v", err)
		}
	}

	bench := func(k *hsa.Kernel, lx, gx, gy uint32, args unsafe.Pointer, argSz uint64, iters int) float64 {
		run(k, lx, gx, gy, args, argSz)
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			rec.Reset()
			_ = rec.DispatchDirectArgs(k, lx, 1, 1, gx, gy, 1, args, argSz)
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
			t.Fatalf("%s: %d/%d u32 diffs", label, diffs, len(want))
		}
	}

	// Deterministic pseudo-RNG
	seed := uint32(0x12345678)
	nextU32 := func() uint32 {
		seed ^= seed << 13
		seed ^= seed >> 17
		seed ^= seed << 5
		return seed
	}

	// Helper to build valid S8+scale Q and K buffers
	makeQK := func(nQ, nB int) (*hsa.Buffer, *hsa.Buffer) {
		qBuf := allocHost(uint64(nQ*132) * 4)
		kBuf := allocHost(uint64(nB*36) * 4)
		qU := qBuf.U32Slice()
		qF := qBuf.F32Slice()
		kU := kBuf.U32Slice()
		kF := kBuf.F32Slice()
		for i := 0; i < nQ; i++ {
			base := i * 132
			for j := 0; j < 128; j++ {
				qU[base+j] = nextU32() & 0x7F7F7F7F
			}
			for h := 0; h < 4; h++ {
				qF[base+128+h] = 0.01 + float32((i*7+h)%13)*0.004
			}
		}
		for i := 0; i < nB; i++ {
			base := i * 36
			for j := 0; j < 32; j++ {
				kU[base+j] = nextU32() & 0x7F7F7F7F
			}
			kF[base+32] = 0.02 + float32((i*5)%11)*0.005
		}
		return qBuf, kBuf
	}

	// 1. QSACoarseScorerS8 (SubQ=16 & SubQ=32)
	for _, subQ := range []uint32{16, 32} {
		label := "CoarseScorer_subQ16"
		tilesPerWG := uint32(16)
		qPerTile := uint32(4)
		if subQ == 32 {
			label = "CoarseScorer_subQ32"
			tilesPerWG = 32
			qPerTile = 2
		}
		t.Run(label, func(t *testing.T) {
			const (
				nTiles  = 40
				T       = nTiles*64 - 11
				nBlocks = 640
				basePos = 100
			)
			nCoarseQ := nTiles * int(qPerTile)
			qBuf, kBuf := makeQK(nCoarseQ, nBlocks)
			nGroups := (nBlocks + 7) / 8
			nSG := (nBlocks + 127) / 128

			scRaw := allocHost(uint64(nTiles*nGroups*4) * 4)
			sgRaw := allocHost(uint64(nTiles*nSG) * 4)
			scIR := allocHost(uint64(nTiles*nGroups*4) * 4)
			sgIR := allocHost(uint64(nTiles*nSG) * 4)

			pcRaw := QSACoarseScorerPushConst{
				CoarseQAddr: qBuf.Addr, PooledKAddr: kBuf.Addr,
				CoarseScoresAddr: scRaw.Addr, CoarseSGMaxAddr: sgRaw.Addr,
				BasePos: basePos, T: T, NTiles: nTiles, NBlocks: nBlocks,
				SinkBlocks: 8, RecentBlocks: 32, SubQ: subQ,
			}
			pcIR := pcRaw
			pcIR.CoarseScoresAddr, pcIR.CoarseSGMaxAddr = scIR.Addr, sgIR.Addr

			gx := uint32((nBlocks + 127) / 128)
			gy := uint32((nTiles + int(tilesPerWG) - 1) / int(tilesPerWG))
			run(kRaw[0], 256, gx, gy, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
			run(kIR[0], 256, gx, gy, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))

			cmpU32(t, label+".Scores", scRaw.U32Slice(), scIR.U32Slice())
			cmpU32(t, label+".SGMax", sgRaw.U32Slice(), sgIR.U32Slice())

			tRaw := bench(kRaw[0], 256, gx, gy, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 10)
			tIR := bench(kIR[0], 256, gx, gy, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 10)
			t.Logf("%s PASS (bit-exact): RAW=%.1f us vs IR=%.1f us (%.2fx)", label, tRaw, tIR, tIR/tRaw)
		})
	}

	// 2. QSABlockScorerS8CoopV4 (Fine)
	t.Run("FineScorerV4", func(t *testing.T) {
		const (
			T       = 130
			nBlocks = 640
			basePos = 512
		)
		qBuf, kBuf := makeQK(T, nBlocks)
		nGroups := (nBlocks + 7) / 8
		nSG := (nBlocks + 127) / 128

		scRaw := allocHost(uint64(T*nGroups*4) * 4)
		gmRaw := allocHost(uint64(T*nSG*2*4) * 4)
		sgRaw := allocHost(uint64(T*nSG) * 4)
		scIR := allocHost(uint64(T*nGroups*4) * 4)
		gmIR := allocHost(uint64(T*nSG*2*4) * 4)
		sgIR := allocHost(uint64(T*nSG) * 4)

		pcRaw := QSAScorerPushConst{
			IdxQAddr: qBuf.Addr, PooledKAddr: kBuf.Addr,
			ScoresAddr: scRaw.Addr, GroupMaxAddr: gmRaw.Addr, SuperGroupMaxAddr: sgRaw.Addr,
			BasePos: basePos, T: T, NBlocks: nBlocks,
		}
		pcIR := pcRaw
		pcIR.ScoresAddr, pcIR.GroupMaxAddr, pcIR.SuperGroupMaxAddr = scIR.Addr, gmIR.Addr, sgIR.Addr

		gx := uint32((nBlocks + 127) / 128)
		gy := uint32((T + 63) / 64)
		run(kRaw[1], 256, gx, gy, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
		run(kIR[1], 256, gx, gy, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))

		cmpU32(t, "FineV4.Scores", scRaw.U32Slice(), scIR.U32Slice())
		cmpU32(t, "FineV4.GM", gmRaw.U32Slice(), gmIR.U32Slice())
		cmpU32(t, "FineV4.SG", sgRaw.U32Slice(), sgIR.U32Slice())

		tRaw := bench(kRaw[1], 256, gx, gy, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 10)
		tIR := bench(kIR[1], 256, gx, gy, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 10)
		t.Logf("FineScorerV4 PASS (bit-exact): RAW=%.1f us vs IR=%.1f us (%.2fx)", tRaw, tIR, tIR/tRaw)
	})

	// 3. QSABlockScorerS8IndirectV4
	t.Run("IndirectScorerV4", func(t *testing.T) {
		const (
			T         = 130
			nBlocks   = 1024
			candCount = 384
			tileBase  = 2
			nTiles    = 6
			basePos   = 512
		)
		qBuf, kBuf := makeQK(T, nBlocks)
		candBuf := allocHost(uint64(nTiles*candCount) * 4)
		cU := candBuf.U32Slice()
		for i := range cU {
			if i%23 == 0 {
				cU[i] = 0xFFFFFFFF
			} else {
				cU[i] = nextU32() % nBlocks
			}
		}
		nGroups := (candCount + 7) / 8
		nSG := (candCount + 127) / 128

		scRaw := allocHost(uint64(T*nGroups*4) * 4)
		gmRaw := allocHost(uint64(T*nSG*2*4) * 4)
		sgRaw := allocHost(uint64(T*nSG) * 4)
		scIR := allocHost(uint64(T*nGroups*4) * 4)
		gmIR := allocHost(uint64(T*nSG*2*4) * 4)
		sgIR := allocHost(uint64(T*nSG) * 4)

		pcRaw := QSAScorerPushConst{
			IdxQAddr: qBuf.Addr, PooledKAddr: kBuf.Addr,
			ScoresAddr: scRaw.Addr, GroupMaxAddr: gmRaw.Addr, SuperGroupMaxAddr: sgRaw.Addr,
			CandBlocksAddr: candBuf.Addr, CandCount: candCount, TileBase: tileBase,
			BasePos: basePos, T: T, NBlocks: nBlocks,
		}
		pcIR := pcRaw
		pcIR.ScoresAddr, pcIR.GroupMaxAddr, pcIR.SuperGroupMaxAddr = scIR.Addr, gmIR.Addr, sgIR.Addr

		gx := uint32((candCount + 127) / 128)
		gy := uint32((T + 63) / 64)
		run(kRaw[2], 256, gx, gy, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
		run(kIR[2], 256, gx, gy, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))

		cmpU32(t, "IndV4.Scores", scRaw.U32Slice(), scIR.U32Slice())
		cmpU32(t, "IndV4.GM", gmRaw.U32Slice(), gmIR.U32Slice())
		cmpU32(t, "IndV4.SG", sgRaw.U32Slice(), sgIR.U32Slice())

		tRaw := bench(kRaw[2], 256, gx, gy, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 10)
		tIR := bench(kIR[2], 256, gx, gy, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 10)
		t.Logf("IndirectScorerV4 PASS (bit-exact): RAW=%.1f us vs IR=%.1f us (%.2fx)", tRaw, tIR, tIR/tRaw)
	})

	// 4. KVPageScatter & KVPageGather (fast 128/128 path + general + flags)
	t.Run("KVPageTransfer", func(t *testing.T) {
		const (
			nPages   = 32
			kV4      = 128
			vV4      = 128
			kScV4    = 8
			vScV4    = 8
			genKV4   = 320 // > 256 to exercise multi-iter loop
		)
		for _, tc := range []struct {
			name     string
			kv4, vv4 uint32
			flags    uint32
			useBP    bool
		}{
			{"fast_128_linear", kV4, vV4, KVTransferFlagLinearSlot, false},
			{"fast_128_slotmap", kV4, vV4, 0, false},
			{"fast_128_basepos", kV4, vV4, 0, true},
			{"gen_320_slotmap", genKV4, genKV4, KVTransferFlagStageSlotByLogPage, false},
		} {
			for isScIdx, isScatter := range []bool{true, false} {
				kIdx := 3 + isScIdx
				tag := tc.name + "_gather"
				if isScatter {
					tag = tc.name + "_scatter"
				}
				stK := allocHost(uint64(nPages*int(tc.kv4)*4) * 4)
				stV := allocHost(uint64(nPages*int(tc.vv4)*4) * 4)
				stKS := allocHost(uint64(nPages*kScV4*4) * 4)
				stVS := allocHost(uint64(nPages*vScV4*4) * 4)
				caKRaw := allocHost(uint64(nPages*int(tc.kv4)*4) * 4)
				caVRaw := allocHost(uint64(nPages*int(tc.vv4)*4) * 4)
				caKSRaw := allocHost(uint64(nPages*kScV4*4) * 4)
				caVSRaw := allocHost(uint64(nPages*vScV4*4) * 4)
				caKIR := allocHost(uint64(nPages*int(tc.kv4)*4) * 4)
				caVIR := allocHost(uint64(nPages*int(tc.vv4)*4) * 4)
				caKSIR := allocHost(uint64(nPages*kScV4*4) * 4)
				caVSIR := allocHost(uint64(nPages*vScV4*4) * 4)
				slotMap := allocHost(nPages * 4)
				bpBuf := allocHost(4)
				bpBuf.U32Slice()[0] = 8 // page 2
				for i := range stK.U32Slice() {
					stK.U32Slice()[i] = nextU32()
					caKRaw.U32Slice()[i] = nextU32()
					caKIR.U32Slice()[i] = caKRaw.U32Slice()[i]
				}
				for i := range stV.U32Slice() {
					stV.U32Slice()[i] = nextU32()
					caVRaw.U32Slice()[i] = nextU32()
					caVIR.U32Slice()[i] = caVRaw.U32Slice()[i]
				}
				for i := range stKS.U32Slice() {
					stKS.U32Slice()[i] = nextU32()
					stVS.U32Slice()[i] = nextU32()
				}
				for i := 0; i < nPages; i++ {
					slotMap.U32Slice()[i] = uint32((i*7 + 3) % nPages)
				}

				count := uint32(12)
				if tc.useBP {
					count = 16 // 4 pages starting at page 2
				}
				var bpAddr uint64
				if tc.useBP {
					bpAddr = bpBuf.Addr
				}
				pcRaw := KVPageTransferPushConst{
					StageKAddr: stK.Addr, StageVAddr: stV.Addr,
					StageKScAddr: stKS.Addr, StageVScAddr: stVS.Addr,
					CacheKAddr: caKRaw.Addr, CacheVAddr: caVRaw.Addr,
					CacheKScAddr: caKSRaw.Addr, CacheVScAddr: caVSRaw.Addr,
					SlotMapAddr: slotMap.Addr, Count: count,
					KU32PerPage: tc.kv4 * 4, VU32PerPage: tc.vv4 * 4,
					KScU32PerPage: kScV4 * 4, VScU32PerPage: vScV4 * 4,
					BasePosPtr: bpAddr, Flags: tc.flags,
				}
				pcIR := pcRaw
				if isScatter {
					pcIR.CacheKAddr, pcIR.CacheVAddr = caKIR.Addr, caVIR.Addr
					pcIR.CacheKScAddr, pcIR.CacheVScAddr = caKSIR.Addr, caVSIR.Addr
					run(kRaw[kIdx], 256, count, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
					run(kIR[kIdx], 256, count, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
					cmpU32(t, tag+".K", caKRaw.U32Slice(), caKIR.U32Slice())
					cmpU32(t, tag+".V", caVRaw.U32Slice(), caVIR.U32Slice())
					cmpU32(t, tag+".KS", caKSRaw.U32Slice(), caKSIR.U32Slice())
					cmpU32(t, tag+".VS", caVSRaw.U32Slice(), caVSIR.U32Slice())
				} else {
					stKRaw2 := allocHost(uint64(nPages*int(tc.kv4)*4) * 4)
					stVRaw2 := allocHost(uint64(nPages*int(tc.vv4)*4) * 4)
					stKSRaw2 := allocHost(uint64(nPages*kScV4*4) * 4)
					stVSRaw2 := allocHost(uint64(nPages*vScV4*4) * 4)
					stKIR2 := allocHost(uint64(nPages*int(tc.kv4)*4) * 4)
					stVIR2 := allocHost(uint64(nPages*int(tc.vv4)*4) * 4)
					stKSIR2 := allocHost(uint64(nPages*kScV4*4) * 4)
					stVSIR2 := allocHost(uint64(nPages*vScV4*4) * 4)
					pcRaw.StageKAddr, pcRaw.StageVAddr = stKRaw2.Addr, stVRaw2.Addr
					pcRaw.StageKScAddr, pcRaw.StageVScAddr = stKSRaw2.Addr, stVSRaw2.Addr
					pcIR.StageKAddr, pcIR.StageVAddr = stKIR2.Addr, stVIR2.Addr
					pcIR.StageKScAddr, pcIR.StageVScAddr = stKSIR2.Addr, stVSIR2.Addr
					run(kRaw[kIdx], 256, count, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
					run(kIR[kIdx], 256, count, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
					cmpU32(t, tag+".K", stKRaw2.U32Slice(), stKIR2.U32Slice())
					cmpU32(t, tag+".V", stVRaw2.U32Slice(), stVIR2.U32Slice())
					cmpU32(t, tag+".KS", stKSRaw2.U32Slice(), stKSIR2.U32Slice())
					cmpU32(t, tag+".VS", stVSRaw2.U32Slice(), stVSIR2.U32Slice())
				}
			}
		}
		t.Logf("KVPageTransfer (all 8 cases) PASS (bit-exact)")
	})

	// 5. DequantQ8_0SoAToFP16
	t.Run("DequantQ8FP16", func(t *testing.T) {
		const (
			rows = 256
			cols = 2560
		)
		nb32 := cols / 32
		rowBytes := nb32 * 34
		src := allocHost(uint64(rows * rowBytes))
		sBytes := src.Bytes()
		for r := 0; r < rows; r++ {
			rb := r * rowBytes
			for b := 0; b < nb32; b++ {
				// Valid positive small FP16 scale (~0.01..0.25)
				h := uint16(0x2800 + ((r*3 + b*7) % 0x0C00))
				sBytes[rb+b*2] = byte(h)
				sBytes[rb+b*2+1] = byte(h >> 8)
			}
			for j := nb32 * 2; j < rowBytes; j++ {
				sBytes[rb+j] = byte(nextU32())
			}
		}
		dstRaw := allocHost(uint64(rows * cols * 2))
		dstIR := allocHost(uint64(rows * cols * 2))
		pcRaw := QuantPushConst{SrcAddr: src.Addr, DstAddr: dstRaw.Addr, Rows: rows, Cols: cols}
		pcIR := QuantPushConst{SrcAddr: src.Addr, DstAddr: dstIR.Addr, Rows: rows, Cols: cols}
		run(kRaw[5], 256, rows, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
		run(kIR[5], 256, rows, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
		cmpU32(t, "DequantQ8FP16", dstRaw.U32Slice(), dstIR.U32Slice())
		tRaw := bench(kRaw[5], 256, rows, 1, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 20)
		tIR := bench(kIR[5], 256, rows, 1, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 20)
		t.Logf("DequantQ8FP16 PASS (bit-exact): RAW=%.1f us vs IR=%.1f us (%.2fx)", tRaw, tIR, tIR/tRaw)
	})

	// 6. DequantQ8_0SoAToInt8 (per256)
	t.Run("DequantQ8S8256", func(t *testing.T) {
		const (
			rows = 256
			cols = 2560
		)
		nb32 := cols / 32
		nb256 := cols / 256
		rowBytes := nb32 * 34
		src := allocHost(uint64(rows * rowBytes))
		sBytes := src.Bytes()
		for r := 0; r < rows; r++ {
			rb := r * rowBytes
			for b := 0; b < nb32; b++ {
				h := uint16(0x2800 + ((r*5 + b*11) % 0x0C00))
				sBytes[rb+b*2] = byte(h)
				sBytes[rb+b*2+1] = byte(h >> 8)
			}
			for j := nb32 * 2; j < rowBytes; j++ {
				sBytes[rb+j] = byte(nextU32())
			}
		}
		dstRaw := allocHost(uint64(rows * cols))
		scRaw := allocHost(uint64(rows*nb256) * 4)
		dstIR := allocHost(uint64(rows * cols))
		scIR := allocHost(uint64(rows*nb256) * 4)
		pcRaw := QuantPushConst{SrcAddr: src.Addr, DstAddr: dstRaw.Addr, ScaleAddr: scRaw.Addr, Rows: rows, Cols: cols}
		pcIR := QuantPushConst{SrcAddr: src.Addr, DstAddr: dstIR.Addr, ScaleAddr: scIR.Addr, Rows: rows, Cols: cols}
		run(kRaw[6], 32, uint32(nb256), rows, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
		run(kIR[6], 32, uint32(nb256), rows, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))
		cmpU32(t, "DequantQ8S8256.Sc", scRaw.U32Slice(), scIR.U32Slice())
		cmpU32(t, "DequantQ8S8256.Dst", dstRaw.U32Slice(), dstIR.U32Slice())
		tRaw := bench(kRaw[6], 32, uint32(nb256), rows, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 20)
		tIR := bench(kIR[6], 32, uint32(nb256), rows, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 20)
		t.Logf("DequantQ8S8256 PASS (bit-exact): RAW=%.1f us vs IR=%.1f us (%.2fx)", tRaw, tIR, tIR/tRaw)
	})

	// 7. DequantQ6_KToInt8 (per256)
	t.Run("DequantQ6S8256", func(t *testing.T) {
		const (
			rows = 256
			cols = 2560
		)
		nb256 := cols / 256
		rowBytes := nb256 * 210
		raw := make([]byte, rows*rowBytes)
		for r := 0; r < rows; r++ {
			for b := 0; b < nb256; b++ {
				off := r*rowBytes + b*210
				for j := 0; j < 208; j++ {
					raw[off+j] = byte(nextU32())
				}
				h := uint16(0x2800 + ((r*7 + b*13) % 0x0C00))
				raw[off+208] = byte(h)
				raw[off+209] = byte(h >> 8)
			}
		}
		soa, err := quant.RepackQ6_KToSoA(raw, rows, cols)
		if err != nil {
			t.Fatalf("RepackQ6_KToSoA: %v", err)
		}
		src := allocHost(uint64(len(soa)))
		copy(src.Bytes(), soa)
		dstRaw := allocHost(uint64(rows * cols))
		scRaw := allocHost(uint64(rows*nb256) * 4)
		dstIR := allocHost(uint64(rows * cols))
		scIR := allocHost(uint64(rows*nb256) * 4)
		pcRaw := QuantPushConst{SrcAddr: src.Addr, DstAddr: dstRaw.Addr, ScaleAddr: scRaw.Addr, Rows: rows, Cols: cols}
		pcIR := QuantPushConst{SrcAddr: src.Addr, DstAddr: dstIR.Addr, ScaleAddr: scIR.Addr, Rows: rows, Cols: cols}
		run(kRaw[7], 32, uint32(nb256), rows, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)))
		run(kIR[7], 32, uint32(nb256), rows, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)))

		maxScDiff := float32(0)
		for i := range scRaw.F32Slice() {
			d := float32(math.Abs(float64(scRaw.F32Slice()[i] - scIR.F32Slice()[i])))
			if d > maxScDiff {
				maxScDiff = d
			}
		}
		if maxScDiff > 0 {
			for i := 0; i < 8; i++ {
				t.Logf("  sc[%d]: got=%g want=%g", i, scRaw.F32Slice()[i], scIR.F32Slice()[i])
			}
			t.Fatalf("DequantQ6S8256.Sc maxDiff=%g", maxScDiff)
		}
		cmpU32(t, "DequantQ6S8256.Dst", dstRaw.U32Slice(), dstIR.U32Slice())
		tRaw := bench(kRaw[7], 32, uint32(nb256), rows, unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw)), 20)
		tIR := bench(kIR[7], 32, uint32(nb256), rows, unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR)), 20)
		t.Logf("DequantQ6S8256 PASS (bit-exact): RAW=%.1f us vs IR=%.1f us (%.2fx)", tRaw, tIR, tIR/tRaw)
	})
}
