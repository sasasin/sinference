package isa_test

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestGroupedFusedMoERealisticDiff(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("no HSA: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		isa.GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeIQ2_S, 32),
		isa.GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeIQ2_S, 64),
		isa.GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeIQ2_XXS, 32),
		isa.GroupedFusedMoEGateUpS8V2TailSpec(gguf.TypeIQ2_XXS, 64),
		isa.GroupedFusedMoEGateUpS8V2Spec(gguf.TypeIQ2_S, 32),
		isa.GroupedFusedMoEGateUpS8V2Spec(gguf.TypeIQ2_S, 64),
		isa.GroupedFusedMoEGateUpS8V2Spec(gguf.TypeIQ2_XXS, 32),
		isa.GroupedFusedMoEGateUpS8V2Spec(gguf.TypeIQ2_XXS, 64),
		isa.GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_S, 32),
		isa.GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_S, 64),
		isa.GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_XXS, 32),
		isa.GroupedFusedMoEGateUpS8V2M256Spec(gguf.TypeIQ2_XXS, 64),
		isa.GroupedFusedMoEDownS8V2TailSpec(gguf.TypeIQ4_NL),
		isa.GroupedFusedMoEDownS8V2TailSpec(gguf.TypeQ2_0),
		isa.GroupedFusedMoEDownS8V2Spec(gguf.TypeIQ4_NL),
		isa.GroupedFusedMoEDownS8V2Spec(gguf.TypeQ2_0),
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

	dispatch := func(name string, wgX, gx, gy uint32, pc unsafe.Pointer, pcSz uint64) {
		k, err := exe.ResolveKernel(name)
		if err != nil {
			t.Fatalf("resolve %s: %v", name, err)
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, wgX, 1, 1, gx, gy, 1, pc, pcSz); err != nil {
			t.Fatal(err)
		}
		if err := rec.Upload(); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
	}

	rng := rand.New(rand.NewSource(12345))
	bLutS, _ := ctx.AllocHostFine(uint64(len(quant.IQ2SGrid()) * 8))
	defer bLutS.Free()
	copy(unsafe.Slice((*uint64)(bLutS.Ptr), len(quant.IQ2SGrid())), quant.IQ2SGrid()[:])

	bLutXXS, _ := ctx.AllocHostFine(uint64(len(quant.IQ2XXSGrid()) * 8))
	defer bLutXXS.Free()
	copy(unsafe.Slice((*uint64)(bLutXXS.Ptr), len(quant.IQ2XXSGrid())), quant.IQ2XXSGrid()[:])

	bLutSigns, _ := ctx.AllocHostFine(uint64(len(quant.KSignsIQ2XS())))
	defer bLutSigns.Free()
	copy(bLutSigns.Bytes(), quant.KSignsIQ2XS()[:])

	bLutIQ4, _ := ctx.AllocHostFine(16)
	defer bLutIQ4.Free()
	for i := 0; i < 16; i++ {
		bLutIQ4.Bytes()[i] = byte(quant.KValuesIQ4NL()[i])
	}

	makeMat := func(typ gguf.TensorType, rows, cols int) (*hsa.Buffer, []float32) {
		var bs, blkW int
		switch typ {
		case gguf.TypeIQ2_S:
			bs, blkW = 82, 256
		case gguf.TypeIQ2_XXS:
			bs, blkW = 66, 256
		case gguf.TypeQ2_0:
			bs, blkW = 18, 64
		case gguf.TypeIQ4_NL:
			bs, blkW = 18, 32
		}
		rb := (cols / blkW) * bs
		buf, _ := ctx.AllocHostFine(uint64(rows * rb))
		raw := buf.Bytes()[:rows*rb]
		for i := range raw {
			raw[i] = byte(rng.Intn(256))
		}
		// Varied per-block & per-row FP16 scales (including negative & different magnitudes!)
		for r := 0; r < rows; r++ {
			rowB := raw[r*rb : (r+1)*rb]
			for off := 0; off < rb; off += bs {
				sc := float32((rng.Float64()*2 - 1) * 0.05)
				if math.Abs(float64(sc)) < 0.005 {
					sc = 0.02
				}
				h := float32ToF16(sc)
				rowB[off] = byte(h)
				rowB[off+1] = byte(h >> 8)
			}
		}
		wf := make([]float32, rows*cols)
		for r := 0; r < rows; r++ {
			_ = quant.DequantizeRow(typ, raw[r*rb:(r+1)*rb], wf[r*cols:(r+1)*cols])
		}
		return buf, wf
	}

	// 1. Test GateUp with realistic 122B shapes: N=640, K=2560, non-zero TokOff=17, OutOff=23, jobIdx=2, random BucketIdx!
	{
		const (
			totalToks = 96
			K         = 2560
			N         = 640
			tokOff    = 17
			outOff    = 23
			jobIdx    = 2
		)
		bXS8, _ := ctx.AllocHostFine(totalToks * K)
		defer bXS8.Free()
		bXSc, _ := ctx.AllocHostFine(totalToks * (K / 256) * 4)
		defer bXSc.Free()
		bBucket, _ := ctx.AllocHostFine(256 * 4)
		defer bBucket.Free()
		bJobs, _ := ctx.AllocHostFine(48 * 8)
		defer bJobs.Free()
		bTile, _ := ctx.AllocHostFine(64 * 8)
		defer bTile.Free()
		bOutS8, _ := ctx.AllocHostFine(256 * N)
		defer bOutS8.Free()
		bOutSc, _ := ctx.AllocHostFine(256 * (N / 32) * 4)
		defer bOutSc.Free()

		xF := make([]float32, totalToks*K)
		xS8 := unsafe.Slice((*int8)(bXS8.Ptr), totalToks*K)
		xSc := bXSc.F32Slice()
		for m := 0; m < totalToks; m++ {
			for blk := 0; blk < K/256; blk++ {
				sc := float32(0.01 + 0.03*rng.Float64())
				xSc[m*(K/256)+blk] = sc
				for d := 0; d < 256; d++ {
					qv := int8(rng.Intn(255) - 127)
					xS8[m*K+blk*256+d] = qv
					xF[m*K+blk*256+d] = float32(qv) * sc
				}
			}
		}
		bkt := bBucket.U32Slice()
		for i := range bkt {
			bkt[i] = uint32(rng.Intn(totalToks))
		}

		cases := []struct {
			typ    gguf.TensorType
			qBlk   int
			mCnt   int
			mTile  int
			name   string
			wgX    uint32
			nTile  uint32
		}{
			{gguf.TypeIQ2_S, 32, 7, 64, "GroupedFusedMoEGateUpS8V2Tail_IQ2_S_q32", 256, 128},
			{gguf.TypeIQ2_S, 64, 7, 64, "GroupedFusedMoEGateUpS8V2Tail_IQ2_S_q64", 256, 128},
			{gguf.TypeIQ2_XXS, 32, 7, 64, "GroupedFusedMoEGateUpS8V2Tail_IQ2_XXS_q32", 256, 128},
			{gguf.TypeIQ2_XXS, 64, 7, 64, "GroupedFusedMoEGateUpS8V2Tail_IQ2_XXS_q64", 256, 128},
			{gguf.TypeIQ2_S, 32, 42, 64, "GroupedFusedMoEGateUpS8V2Tail_IQ2_S_q32", 256, 128},
			{gguf.TypeIQ2_S, 64, 42, 64, "GroupedFusedMoEGateUpS8V2Tail_IQ2_S_q64", 256, 128},
			{gguf.TypeIQ2_S, 32, 70, 128, "GroupedFusedMoEGateUpS8V2_IQ2_S_q32_m128", 256, 64},
			{gguf.TypeIQ2_S, 64, 70, 128, "GroupedFusedMoEGateUpS8V2_IQ2_S_q64_m128", 256, 64},
			{gguf.TypeIQ2_XXS, 32, 70, 128, "GroupedFusedMoEGateUpS8V2_IQ2_XXS_q32_m128", 256, 64},
			{gguf.TypeIQ2_XXS, 64, 70, 128, "GroupedFusedMoEGateUpS8V2_IQ2_XXS_q64_m128", 256, 64},
			{gguf.TypeIQ2_S, 32, 70, 256, "GroupedFusedMoEGateUpS8V2_IQ2_S_q32_m256", 512, 64},
			{gguf.TypeIQ2_S, 64, 70, 256, "GroupedFusedMoEGateUpS8V2_IQ2_S_q64_m256", 512, 64},
			{gguf.TypeIQ2_XXS, 32, 70, 256, "GroupedFusedMoEGateUpS8V2_IQ2_XXS_q32_m256", 512, 64},
			{gguf.TypeIQ2_XXS, 64, 70, 256, "GroupedFusedMoEGateUpS8V2_IQ2_XXS_q64_m256", 512, 64},
		}
		for _, tc := range cases {
			bG, wG := makeMat(tc.typ, N, K)
			bU, wU := makeMat(tc.typ, N, K)
			jobs := unsafe.Slice((*isa.MoEGroupJob)(bJobs.Ptr), 8)
			jobs[jobIdx] = isa.MoEGroupJob{BDAGate: bG.Addr, BDAUp: bU.Addr, TokOff: tokOff, TokCnt: uint32(tc.mCnt), OutOff: outOff}
			tmap := bTile.U32Slice()
			tmap[0] = jobIdx
			tmap[1] = 0
			var l1, l2 uint64
			if tc.typ == gguf.TypeIQ2_S {
				l1 = bLutS.Addr
			} else {
				l1, l2 = bLutXXS.Addr, bLutSigns.Addr
			}
			pc := isa.GroupedFusedMoEV2PushConst{
				JobsAddr: bJobs.Addr, TileMapAddr: bTile.Addr,
				XS8Addr: bXS8.Addr, XScAddr: bXSc.Addr, BucketIdx: bBucket.Addr,
				OutAddr: bOutS8.Addr, OutScAddr: bOutSc.Addr, LUTAddr: l1, LUT2Addr: l2,
				N: N, K: K, TotalMTiles: 1,
			}
			clear(bOutS8.Bytes())
			clear(bOutSc.Bytes())
			dispatch(tc.name, tc.wgX, N/tc.nTile, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
			gotS8 := unsafe.Slice((*int8)(bOutS8.Ptr), (outOff+tc.mCnt)*N)
			gotSc := bOutSc.F32Slice()
			var dot, na, nb float64
			nBlk := N / tc.qBlk
			for m := 0; m < tc.mCnt; m++ {
				srcTok := int(bkt[tokOff+m])
				oRow := outOff + m
				for n := 0; n < N; n++ {
					var g, u float64
					for k := 0; k < K; k++ {
						xv := float64(xF[srcTok*K+k])
						g += xv * float64(wG[n*K+k])
						u += xv * float64(wU[n*K+k])
					}
					want := (g / (1.0 + math.Exp(-g))) * u
					got := float64(gotS8[oRow*N+n]) * float64(gotSc[oRow*nBlk+n/tc.qBlk])
					dot += want * got
					na += want * want
					nb += got * got
				}
			}
			cos := dot / math.Sqrt(na*nb)
			bG.Free()
			bU.Free()
			t.Logf("[GateUp m=%2d] %-44s cos=%.6f refN=%.3f gotN=%.3f", tc.mCnt, tc.name, cos, math.Sqrt(na), math.Sqrt(nb))
			if math.IsNaN(cos) || cos < 0.999 {
				t.Errorf("%s (m=%d) cos=%.6f < 0.999", tc.name, tc.mCnt, cos)
			}
		}
	}

	// 2. Test Down with realistic 122B shapes: N=2560, K=640, OutOff=23, jobIdx=2!
	{
		const (
			K      = 640
			N      = 2560
			outOff = 23
			jobIdx = 2
		)
		bXS8, _ := ctx.AllocHostFine(256 * K)
		defer bXS8.Free()
		bXSc, _ := ctx.AllocHostFine(256 * (K / 32) * 4)
		defer bXSc.Free()
		bJobs, _ := ctx.AllocHostFine(48 * 8)
		defer bJobs.Free()
		bTile, _ := ctx.AllocHostFine(64 * 8)
		defer bTile.Free()
		bOutF16, _ := ctx.AllocHostFine(256 * N * 2)
		defer bOutF16.Free()

		cases := []struct {
			typ   gguf.TensorType
			qBlk  int
			mCnt  int
			name  string
			nTile uint32
		}{
			{gguf.TypeIQ4_NL, 32, 7, "GroupedFusedMoEDownS8V2Tail_IQ4_NL", 128},
			{gguf.TypeIQ4_NL, 32, 42, "GroupedFusedMoEDownS8V2Tail_IQ4_NL", 128},
			{gguf.TypeQ2_0, 64, 7, "GroupedFusedMoEDownS8V2Tail_Q2_0", 256},
			{gguf.TypeQ2_0, 64, 42, "GroupedFusedMoEDownS8V2Tail_Q2_0", 256},
			{gguf.TypeIQ4_NL, 32, 70, "GroupedFusedMoEDownS8V2_IQ4_NL", 128},
			{gguf.TypeQ2_0, 64, 70, "GroupedFusedMoEDownS8V2_Q2_0", 128},
		}
		for _, tc := range cases {
			xF := make([]float32, (outOff+tc.mCnt)*K)
			xS8 := unsafe.Slice((*int8)(bXS8.Ptr), (outOff+tc.mCnt)*K)
			xSc := bXSc.F32Slice()
			nBlkX := K / tc.qBlk
			for m := 0; m < outOff+tc.mCnt; m++ {
				for blk := 0; blk < nBlkX; blk++ {
					sc := float32(0.01 + 0.03*rng.Float64())
					xSc[m*nBlkX+blk] = sc
					for d := 0; d < tc.qBlk; d++ {
						qv := int8(rng.Intn(255) - 127)
						xS8[m*K+blk*tc.qBlk+d] = qv
						xF[m*K+blk*tc.qBlk+d] = float32(qv) * sc
					}
				}
			}
			bD, wD := makeMat(tc.typ, N, K)
			jobs := unsafe.Slice((*isa.MoEGroupJob)(bJobs.Ptr), 8)
			jobs[jobIdx] = isa.MoEGroupJob{BDADown: bD.Addr, TokCnt: uint32(tc.mCnt), OutOff: outOff}
			tmap := bTile.U32Slice()
			tmap[0] = jobIdx
			tmap[1] = 0
			var l1 uint64
			if tc.typ == gguf.TypeIQ4_NL {
				l1 = bLutIQ4.Addr
			}
			pc := isa.GroupedFusedMoEV2PushConst{
				JobsAddr: bJobs.Addr, TileMapAddr: bTile.Addr,
				XS8Addr: bXS8.Addr, XScAddr: bXSc.Addr,
				OutAddr: bOutF16.Addr, LUTAddr: l1,
				N: N, K: K, TotalMTiles: 1,
			}
			clear(bOutF16.Bytes())
			dispatch(tc.name, 256, N/tc.nTile, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
			gotU16 := unsafe.Slice((*uint16)(bOutF16.Ptr), (outOff+tc.mCnt)*N)
			var dot, na, nb float64
			for m := 0; m < tc.mCnt; m++ {
				oRow := outOff + m
				for n := 0; n < N; n++ {
					var sum float64
					for k := 0; k < K; k++ {
						sum += float64(xF[oRow*K+k]) * float64(wD[n*K+k])
					}
					got := float64(f16ToFloat32(gotU16[oRow*N+n]))
					dot += sum * got
					na += sum * sum
					nb += got * got
				}
			}
			cos := dot / math.Sqrt(na*nb)
			bD.Free()
			t.Logf("[Down   m=%2d] %-44s cos=%.6f refN=%.3f gotN=%.3f", tc.mCnt, tc.name, cos, math.Sqrt(na), math.Sqrt(nb))
			if math.IsNaN(cos) || cos < 0.9999 {
				t.Errorf("%s (m=%d) cos=%.6f < 0.9999", tc.name, tc.mCnt, cos)
			}
		}
	}
}
