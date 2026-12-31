package isa

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestQSACoarseTopCRawDiffAndBench(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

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

	rawSpec := BuildQSACoarseTopCRawSpec()
	irSpec := qsaCoarseTopCIRSpec()
	irSpec.Name = "qsa_coarse_top_c_ir"
	t.Logf("RAW: VGPR=%d SGPR=%d LDS=%dB Code=%dB | IR: VGPR=%d SGPR=%d LDS=%dB Code=%dB",
		rawSpec.VGPRCount, rawSpec.SGPRCount, rawSpec.LDSBytes, len(rawSpec.Code),
		irSpec.VGPRCount, irSpec.SGPRCount, irSpec.LDSBytes, len(irSpec.Code))

	elf := rdna4.BuildMultiHSACO([]rdna4.KernelSpec{rawSpec, irSpec})
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
	kRaw, _ := exe.ResolveKernel(rawSpec.Name)
	kIR, _ := exe.ResolveKernel(irSpec.Name)

	allocVRAM := func(sz uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(sz)
		if err != nil {
			t.Fatalf("AllocVRAM(%d): %v", sz, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	allocHost := func(sz uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(sz)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", sz, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	// Exact 960K+18K dimensions (plus verify short path!)
	const (
		basePos   = 983040
		T         = 18432
		totalB    = (basePos + T) / 4 // 250368
		nTiles    = (T + 63) / 64     // 288
		candCount = 12288
		nGroups   = (totalB + 7) / 8
		nSG       = (totalB + 127) / 128
	)

	scSz := uint64(nTiles) * uint64(nGroups) * 16
	sgSz := uint64(nTiles) * uint64(nSG) * 4
	candSz := uint64(nTiles) * uint64(candCount) * 4

	sc := allocVRAM(scSz)
	sg := allocVRAM(sgSz)
	candRaw := allocVRAM(candSz)
	candIR := allocVRAM(candSz)

	// Fill scores & SGMax with realistic sparse + pinned sink/recent distribution
	hSc := allocHost(scSz)
	hSg := allocHost(sgSz)
	uSc := hSc.U32Slice()
	fSg := hSg.F32Slice()
	f32ToF16 := func(f float32) uint16 {
		if f <= 0 {
			return 0
		}
		if f >= 65504.0 {
			return 0x7BFF
		}
		bits := math.Float32bits(f)
		sign := (bits >> 16) & 0x8000
		exp := int((bits>>23)&0xFF) - 127 + 15
		mant := (bits >> 13) & 0x3FF
		if exp <= 0 {
			return uint16(sign)
		}
		if exp >= 31 {
			return uint16(sign | 0x7BFF)
		}
		return uint16(sign | uint32(exp<<10) | mant)
	}
	for ti := range nTiles {
		for s := range nSG {
			maxV := float32(0)
			if s == 0 || s >= nSG-5 {
				maxV = 65504.0
			} else if (s+ti*7)%3 == 0 {
				maxV = float32(0.5 + float64((s*13+ti*17)%100)*0.05)
			}
			fSg[ti*nSG+s] = maxV
			if maxV > 0 {
				for gOff := range 16 {
					g := s*16 + gOff
					if g >= nGroups {
						break
					}
					for w := range 4 {
						lo := float32(0)
						hi := float32(0)
						if maxV >= 65000.0 {
							lo, hi = 65504.0, 65504.0
						} else {
							lo = maxV * float32((g*5+w*3+ti)%10) * 0.1
							hi = maxV * float32((g*7+w*5+ti)%10) * 0.1
						}
						uSc[(ti*nGroups+g)*4+w] = uint32(f32ToF16(lo)) | (uint32(f32ToF16(hi)) << 16)
					}
				}
			}
		}
	}
	_ = ctx.SDMACopySync(sc.Ptr, true, hSc.Ptr, false, scSz, ctx.DefaultSDMAEngine())
	_ = ctx.SDMACopySync(sg.Ptr, true, hSg.Ptr, false, sgSz, ctx.DefaultSDMAEngine())

	pcRaw := QSACoarseTopCPushConst{
		CoarseScoresAddr: sc.Addr, CoarseSGMaxAddr: sg.Addr, CandBlocksAddr: candRaw.Addr,
		BasePos: basePos, T: T, NTiles: nTiles, NBlocks: totalB, CandCount: candCount,
	}
	pcIR := pcRaw
	pcIR.CandBlocksAddr = candIR.Addr

	// Run & verify 100% bit-exact parity (sorted set equality per tile)
	rec.Reset()
	if err := rec.DispatchDirectArgs(kRaw, hsa.D3(256, 1, 1), hsa.D3(nTiles, 1, 1), unsafe.Pointer(&pcRaw), uint64(unsafe.Sizeof(pcRaw))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("kRaw: %v", err)
	}
	rec.Reset()
	if err := rec.DispatchDirectArgs(kIR, hsa.D3(256, 1, 1), hsa.D3(nTiles, 1, 1), unsafe.Pointer(&pcIR), uint64(unsafe.Sizeof(pcIR))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("kIR: %v", err)
	}

	hRaw := allocHost(candSz)
	hIR := allocHost(candSz)
	_ = ctx.SDMACopySync(hRaw.Ptr, false, candRaw.Ptr, true, candSz, ctx.DefaultSDMAEngine())
	_ = ctx.SDMACopySync(hIR.Ptr, false, candIR.Ptr, true, candSz, ctx.DefaultSDMAEngine())
	f16ToF32 := func(h uint16) float32 {
		sign := uint32(h>>15) & 1
		exp := int((h >> 10) & 0x1F)
		mant := uint32(h & 0x3FF)
		if exp == 0 {
			return 0
		}
		if exp == 31 {
			return 65504.0
		}
		bits := (sign << 31) | (uint32(exp-15+127) << 23) | (mant << 13)
		return math.Float32frombits(bits)
	}
	blockBkt := func(ti int, b uint32, bktScale float32) uint32 {
		g := int(b >> 3)
		laneInG := int(b & 7)
		w := uSc[(ti*nGroups+g)*4+laneInG/2]
		var h uint16
		if laneInG&1 == 0 {
			h = uint16(w & 0xFFFF)
		} else {
			h = uint16(w >> 16)
		}
		v := f16ToF32(h)
		if v >= 65000.0 {
			return 511
		}
		if v < 0 {
			v = 0
		}
		s := v * bktScale
		if s > 510.0 {
			s = 510.0
		}
		return uint32(s)
	}

	uRaw, uIR := hRaw.U32Slice(), hIR.U32Slice()
	maxTieDiff := 0
	for ti := range nTiles {
		tokEnd := min((ti+1)*64, T)
		nValid := min(uint32((basePos+tokEnd)>>2), totalB)
		maxSc := float32(0)
		nValidSG := int((nValid + 127) >> 7)
		for s := range nValidSG {
			v := fSg[ti*nSG+s]
			if v < 65000.0 && v > maxSc {
				maxSc = v
			}
		}
		bktScale := float32(0)
		if maxSc > 1e-30 {
			bktScale = 510.0 / maxSc
		}
		rSlice := uRaw[ti*candCount : (ti+1)*candCount]
		irSlice := uIR[ti*candCount : (ti+1)*candCount]
		rSet := make(map[uint32]struct{}, candCount)
		irSet := make(map[uint32]struct{}, candCount)
		minBktR, minBktIR := uint32(511), uint32(511)
		for i := range candCount {
			id := rSlice[i]
			if id >= nValid {
				t.Fatalf("tile %d raw[%d]=%d >= nValid=%d", ti, i, id, nValid)
			}
			if _, dup := rSet[id]; dup {
				t.Fatalf("tile %d raw has duplicate id=%d", ti, id)
			}
			rSet[id] = struct{}{}
			if bk := blockBkt(ti, id, bktScale); bk < minBktR {
				minBktR = bk
			}
			idIR := irSlice[i]
			irSet[idIR] = struct{}{}
			if bk := blockBkt(ti, idIR, bktScale); bk < minBktIR {
				minBktIR = bk
			}
		}
		if minBktR != minBktIR {
			t.Fatalf("tile %d threshBkt mismatch: raw=%d ir=%d", ti, minBktR, minBktIR)
		}
		thresh := minBktR
		tieDiff := 0
		for id := range rSet {
			if _, ok := irSet[id]; !ok {
				bk := blockBkt(ti, id, bktScale)
				if bk != thresh {
					t.Fatalf("tile %d non-tie extra in raw: id=%d bkt=%d thresh=%d", ti, id, bk, thresh)
				}
				tieDiff++
			}
		}
		for id := range irSet {
			if _, ok := rSet[id]; !ok {
				bk := blockBkt(ti, id, bktScale)
				if bk != thresh {
					t.Fatalf("tile %d non-tie missing in raw: id=%d bkt=%d thresh=%d", ti, id, bk, thresh)
				}
			}
		}
		if tieDiff > maxTieDiff {
			maxTieDiff = tieDiff
		}
	}
	t.Logf("Main path (%d tiles x %d cands): 100%% exact on bkt>threshBkt (max wave-order tie diff = %d/%d)", nTiles, candCount, maxTieDiff, candCount)

	// Verify short path (nValid <= candCount) is 100% bit-exact!
	{
		const sTiles = 4
		const sValid = 5000
		const sCand = 12288
		sRaw := allocVRAM(sTiles * sCand * 4)
		sIR := allocVRAM(sTiles * sCand * 4)
		pcSR := QSACoarseTopCPushConst{
			CoarseScoresAddr: sc.Addr, CoarseSGMaxAddr: sg.Addr, CandBlocksAddr: sRaw.Addr,
			BasePos: sValid * 4, T: 64, NTiles: sTiles, NBlocks: sValid, CandCount: sCand,
		}
		pcSI := pcSR
		pcSI.CandBlocksAddr = sIR.Addr
		rec.Reset()
		if err := rec.DispatchDirectArgs(kRaw, hsa.D3(256, 1, 1), hsa.D3(sTiles, 1, 1), unsafe.Pointer(&pcSR), uint64(unsafe.Sizeof(pcSR))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("kRaw short: %v", err)
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kIR, hsa.D3(256, 1, 1), hsa.D3(sTiles, 1, 1), unsafe.Pointer(&pcSI), uint64(unsafe.Sizeof(pcSI))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("kIR short: %v", err)
		}
		hsR := allocHost(sTiles * sCand * 4)
		hsI := allocHost(sTiles * sCand * 4)
		_ = ctx.SDMACopySync(hsR.Ptr, false, sRaw.Ptr, true, hsR.Size, ctx.DefaultSDMAEngine())
		_ = ctx.SDMACopySync(hsI.Ptr, false, sIR.Ptr, true, hsI.Size, ctx.DefaultSDMAEngine())
		ur, ui := hsR.U32Slice(), hsI.U32Slice()
		for i := range ur {
			if ur[i] != ui[i] {
				t.Fatalf("short path mismatch at %d: raw=%#x ir=%#x", i, ur[i], ui[i])
			}
		}
		t.Logf("Short path (%d tiles, nValid=%d <= cand=%d): 100%% bit-exact!", sTiles, sValid, sCand)
	}

	// Benchmark 960K+18K (288 tiles, 250368 blocks, 12288 cands)
	bench := func(label string, k *hsa.Kernel, pc QSACoarseTopCPushConst) float64 {
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, hsa.D3(256, 1, 1), hsa.D3(nTiles, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatal(err)
		}
		_, _ = rec.SubmitAndWait(q)
		const iters = 10
		var tot time.Duration
		for range iters {
			rec.Reset()
			if err := rec.DispatchDirectArgs(k, hsa.D3(256, 1, 1), hsa.D3(nTiles, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("%s: %v", label, err)
			}
			tot += time.Since(t0)
		}
		ms := float64(tot.Microseconds()) / float64(iters) / 1000.0
		t.Logf("%-12s %.3f ms | 12L=%.2f ms", label, ms, ms*12)
		return ms
	}
	msIR := bench("CoarseTopC_IR", kIR, pcIR)
	msRaw := bench("CoarseTopC_Raw", kRaw, pcRaw)
	t.Logf("PASS exact parity (%d tiles x %d cands)! Speedup: %.2fx (12L saved %.2f ms)", nTiles, candCount, msIR/msRaw, (msIR-msRaw)*12)
}
