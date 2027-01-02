package isa_test

import (
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

func TestBenchGroupedFusedMoE(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("no HSA: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		isa.GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_S, 32),
		isa.GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_S, 64),
		isa.GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_XXS, 64),
		isa.GroupedFusedMoEGateUpS8V2Spec(gguf.TypeIQ2_S, 32),
		isa.GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeIQ2_S, 32),
		isa.GroupedFusedMoEDownS8V2Spec(gguf.TypeIQ4_NL),
		isa.GroupedFusedMoEDownS8V2Spec(gguf.TypeQ2_0),
		isa.GroupedFusedMoEDownS8V2TailSpec(gguf.TypeIQ4_NL),
	}
	for _, sp := range specs {
		t.Logf("Spec %-46s VGPR=%3d SGPR=%3d LDS=%5dB Code=%5dB WGP0=%v",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, len(sp.Code), sp.WGPModeZero)
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatal(err)
	}
	defer exe.Destroy()
	q, err := ctx.CreateQueue(1024, true)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Destroy()
	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	allocVRAM := func(bytes uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(bytes)
		if err != nil {
			t.Fatalf("AllocVRAM(%d): %v", bytes, err)
		}
		if err := b.AllowCPUAccess(); err != nil {
			t.Fatalf("AllowCPUAccess(%d): %v", bytes, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	bLutS := allocVRAM(uint64(len(quant.IQ2SGrid()) * 8))
	copy(unsafe.Slice((*uint64)(bLutS.Ptr), len(quant.IQ2SGrid())), quant.IQ2SGrid()[:])
	bLutXXS := allocVRAM(uint64(len(quant.IQ2XXSGrid()) * 8))
	copy(unsafe.Slice((*uint64)(bLutXXS.Ptr), len(quant.IQ2XXSGrid())), quant.IQ2XXSGrid()[:])
	bLutSigns := allocVRAM(uint64(len(quant.KSignsIQ2XS())))
	copy(bLutSigns.Bytes(), quant.KSignsIQ2XS()[:])
	bLutIQ4 := allocVRAM(16)
	for i := range 16 {
		bLutIQ4.Bytes()[i] = byte(quant.KValuesIQ4NL()[i])
	}

	// Real Qwen3.8-Flash-Next shapes: K_gu=3072, N_gu=1024; K_dn=1024, N_dn=3072.
	const (
		nExp   = 32
		nExpT  = 64
		Kgu    = 3072
		Ngu    = 1024
		Kdn    = 1024
		Ndn    = 3072
		tokMax = 32768
	)

	// Shared activations & outputs in VRAM
	bX := allocVRAM(tokMax * Kgu)
	bXSc := allocVRAM(tokMax * (Kgu / 32) * 4)
	bBkt := allocVRAM(tokMax * 4)
	bOutS8 := allocVRAM(tokMax * Ngu)
	bOutSc := allocVRAM(tokMax * (Ngu / 32) * 4)
	bOutF16 := allocVRAM(tokMax * Ndn * 2)
	bJobs := allocVRAM(nExpT * 48)
	bTile := allocVRAM(256 * 8)

	bktU := bBkt.U32Slice()
	for i := range bktU {
		bktU[i] = uint32((i * 17) % 18432)
	}
	xScF := bXSc.F32Slice()
	for i := 0; i < len(xScF); i += 16 {
		xScF[i] = 0.02
	}

	// Allocate packed expert weights for each quant type in VRAM
	guMatSize := func(typ gguf.TensorType) uint64 {
		bs := uint64(82)
		if typ == gguf.TypeIQ2_XXS {
			bs = 66
		}
		return uint64(Ngu) * uint64(Kgu/256) * bs
	}
	dnMatSize := func(typ gguf.TensorType) uint64 {
		blk := uint64(32)
		if typ == gguf.TypeQ2_0 {
			blk = 64
		}
		return uint64(Ndn) * (uint64(Kdn) / blk) * 18
	}

	bGateS := allocVRAM(nExpT * guMatSize(gguf.TypeIQ2_S))
	bUpS := allocVRAM(nExpT * guMatSize(gguf.TypeIQ2_S))
	bGateXXS := allocVRAM(nExp * guMatSize(gguf.TypeIQ2_XXS))
	bUpXXS := allocVRAM(nExp * guMatSize(gguf.TypeIQ2_XXS))
	bDnIQ4 := allocVRAM(nExpT * dnMatSize(gguf.TypeIQ4_NL))
	bDnQ2 := allocVRAM(nExp * dnMatSize(gguf.TypeQ2_0))

	// Fill with non-zero realistic byte pattern so FP16 scales / dequant aren't trivial zeros
	fillPattern := func(b *hsa.Buffer) {
		bs := b.Bytes()
		for i := 0; i < len(bs); i += 64 {
			bs[i] = 0x3C
			bs[i+1] = 0x21
			if i+2 < len(bs) {
				bs[i+2] = byte((i >> 6) & 0xFF)
			}
		}
	}
	fillPattern(bGateS)
	fillPattern(bUpS)
	fillPattern(bGateXXS)
	fillPattern(bUpXXS)
	fillPattern(bDnIQ4)
	fillPattern(bDnQ2)

	benchCase := func(label, name string, wgX, gx uint32, nJobs, mPerJob, mTile int, isGU bool, typ gguf.TensorType, qBlk int) {
		k, err := exe.ResolveKernel(name)
		if err != nil {
			t.Fatalf("resolve %s: %v", name, err)
		}
		jobs := unsafe.Slice((*isa.MoEGroupJob)(bJobs.Ptr), nJobs)
		tmap := bTile.U32Slice()
		tilesPerJob := (mPerJob + mTile - 1) / mTile
		totalTiles := uint32(nJobs * tilesPerJob)
		for j := range nJobs {
			off := uint32(j * mPerJob)
			if isGU {
				ms := guMatSize(typ)
				gb, ub := bGateS.Addr, bUpS.Addr
				if typ == gguf.TypeIQ2_XXS {
					gb, ub = bGateXXS.Addr, bUpXXS.Addr
				}
				jobs[j] = isa.MoEGroupJob{
					BDAGate: gb + uint64(j)*ms,
					BDAUp:   ub + uint64(j)*ms,
					TokOff:  off,
					TokCnt:  uint32(mPerJob),
					OutOff:  off,
				}
			} else {
				ms := dnMatSize(typ)
				db := bDnIQ4.Addr
				if typ == gguf.TypeQ2_0 {
					db = bDnQ2.Addr
				}
				jobs[j] = isa.MoEGroupJob{
					BDADown: db + uint64(j)*ms,
					TokOff:  off,
					TokCnt:  uint32(mPerJob),
					OutOff:  off,
				}
			}
			for mt := range tilesPerJob {
				ti := (j*tilesPerJob + mt) * 2
				tmap[ti] = uint32(j)
				tmap[ti+1] = uint32(mt * mTile)
			}
		}

		var pc isa.GroupedFusedMoEV2PushConst
		if isGU {
			l1, l2 := bLutS.Addr, uint64(0)
			if typ == gguf.TypeIQ2_XXS {
				l1, l2 = bLutXXS.Addr, bLutSigns.Addr
			}
			pc = isa.GroupedFusedMoEV2PushConst{
				JobsAddr: bJobs.Addr, TileMapAddr: bTile.Addr,
				XS8Addr: bX.Addr, XScAddr: bXSc.Addr, BucketIdx: bBkt.Addr,
				OutAddr: bOutS8.Addr, OutScAddr: bOutSc.Addr, LUTAddr: l1, LUT2Addr: l2,
				N: Ngu, K: Kgu, TotalMTiles: totalTiles,
			}
		} else {
			l1 := uint64(0)
			if typ == gguf.TypeIQ4_NL {
				l1 = bLutIQ4.Addr
			}
			pc = isa.GroupedFusedMoEV2PushConst{
				JobsAddr: bJobs.Addr, TileMapAddr: bTile.Addr,
				XS8Addr: bX.Addr, XScAddr: bXSc.Addr,
				OutAddr: bOutF16.Addr, LUTAddr: l1,
				N: Ndn, K: Kdn, TotalMTiles: totalTiles,
			}
		}
		_ = qBlk

		// Warmup
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, hsa.D3(wgX, 1, 1), hsa.D3(gx, totalTiles, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatalf("dispatch %s: %v", label, err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("warmup %s: %v", label, err)
		}

		const iters = 10
		var sumMs, minMs float64 = 0, 1e9
		for range iters {
			rec.Reset()
			_ = rec.DispatchDirectArgs(k, hsa.D3(wgX, 1, 1), hsa.D3(gx, totalTiles, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("run %s: %v", label, err)
			}
			ms := float64(time.Since(t0).Nanoseconds()) / 1e6
			sumMs += ms
			if ms < minMs {
				minMs = ms
			}
		}
		avgMs := sumMs / float64(iters)
		var ops float64
		if isGU {
			// Gate + Up: 2 * nJobs * mPerJob * Ngu * Kgu * 2
			ops = 2.0 * float64(nJobs*mPerJob) * float64(Ngu*Kgu) * 2.0
		} else {
			ops = float64(nJobs*mPerJob) * float64(Ndn*Kdn) * 2.0
		}
		tops := (ops / (avgMs / 1000.0)) / 1e12
		t.Logf("[BENCH %-26s] avg=%6.3f ms  min=%6.3f ms  WGs=%4d  eff=%5.1f TOPS",
			label, avgMs, minMs, gx*totalTiles, tops)
	}

	benchCase("GateUp_M256_IQ2_S_q32", "GroupedFusedMoEGateUpS8V2_IQ2_S_q32_m256", 512, Ngu/64, 32, 384, 256, true, gguf.TypeIQ2_S, 32)
	benchCase("GateUp_M256_IQ2_S_q64", "GroupedFusedMoEGateUpS8V2_IQ2_S_q64_m256", 512, Ngu/64, 32, 384, 256, true, gguf.TypeIQ2_S, 64)
	benchCase("GateUp_M256_IQ2_XXS_q64", "GroupedFusedMoEGateUpS8V2_IQ2_XXS_q64_m256", 512, Ngu/64, 32, 384, 256, true, gguf.TypeIQ2_XXS, 64)
	benchCase("GateUp_M128_IQ2_S_q32", "GroupedFusedMoEGateUpS8V2_IQ2_S_q32_m128", 256, Ngu/64, 32, 128, 128, true, gguf.TypeIQ2_S, 32)
	benchCase("GateUp_Tail_IQ2_S_q32", "GroupedFusedMoEGateUpS8V2Tail_IQ2_S_q32", 256, Ngu/128, 64, 48, 64, true, gguf.TypeIQ2_S, 32)
	benchCase("Down_IQ4_NL", "GroupedFusedMoEDownS8V2_IQ4_NL", 256, Ndn/128, 32, 384, 128, false, gguf.TypeIQ4_NL, 32)
	benchCase("Down_Q2_0", "GroupedFusedMoEDownS8V2_Q2_0", 256, Ndn/128, 32, 384, 128, false, gguf.TypeQ2_0, 64)
	benchCase("Down_Tail_IQ4_NL", "GroupedFusedMoEDownS8V2Tail_IQ4_NL", 256, Ndn/128, 64, 48, 64, false, gguf.TypeIQ4_NL, 32)
}
