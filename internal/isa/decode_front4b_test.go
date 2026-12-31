package isa

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestFront4BDecodeDiff(t *testing.T) {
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
		t.Fatal(err)
	}
	defer q.Destroy()

	rec, err := ctx.NewPM4Recorder(512*1024, 128*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		DecodeHCUpMixWMMADynSpec(false),
		DecodeHCUpMixWMMADynSpec(true),
		DecodeRouterShDotDynSpec(),
		MatVecQ8_0_SoA_CoopFP16V4Spec(),
		BuildMoEGateUpV2IQ2SRawSpec(false),
		BuildMoEUniqGateUpV2IQ2SVDotRawSpec(4),
		BuildMoEUniqDownV2IQ4NLRawSpec(),
		BuildMoEUniqDownV2IQ4NLFastRawSpec(8),
		BuildMoEUniqDownV2Q20RawSpec(),
		BuildMoEUniqDownV2Q20FastRawSpec(4, true),
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()

	kMap := make(map[string]*hsa.Kernel, len(specs))
	for _, sp := range specs {
		k, err := exe.ResolveKernel(sp.Name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", sp.Name, err)
		}
		kMap[sp.Name] = k
	}

	rng := rand.New(rand.NewSource(42))
	allocH := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	// Helper: build Q8_0 SoA matrix [rows, cols] -> (bytes, deqF32)
	makeQ8SoA := func(rows, cols int) ([]byte, []float32) {
		nb := cols / 32
		rowB := nb * 34
		raw := make([]byte, rows*rowB)
		deq := make([]float32, rows*cols)
		for r := range rows {
			base := r * rowB
			for b := range nb {
				sc := float32(0.01 + 0.02*rng.Float64())
				u16 := f32ToF16Bits(sc)
				raw[base+b*2] = byte(u16)
				raw[base+b*2+1] = byte(u16 >> 8)
				scF := f16BitsToF32(u16)
				for j := range 32 {
					qv := int8(rng.Intn(25) - 12)
					raw[base+nb*2+b*32+j] = byte(qv)
					deq[r*cols+b*32+j] = scF * float32(qv)
				}
			}
		}
		return raw, deq
	}

	// 1. DecodeHCUpMixWMMADynSpec(false/true): [10240 x 320] Q8_0 SoA across T=1, 4, 8, 10, 16
	{
		const (
			D = 2560
			K = 320
		)
		wRaw, wDeq := makeQ8SoA(4*D, K)
		bW := allocH(uint64(len(wRaw)))
		copy(bW.Bytes(), wRaw)
		bLo := allocH(16 * K * 4)
		lof := bLo.F32Slice()
		for i := range lof {
			lof[i] = float32(rng.NormFloat64() * 0.5)
		}
		bXN := allocH(16 * 4 * D * 4)
		xnf := bXN.F32Slice()
		for i := range xnf {
			xnf[i] = float32(rng.NormFloat64() * 0.5)
		}
		bX := allocH(16 * D * 4)
		bXHost := allocH(16 * D * 4)
		for _, wh := range []bool{false, true} {
			kName := "decode_hc_up_mix_wmma_dyn"
			if wh {
				kName += "_host"
			}
			for _, bt := range []uint32{1, 4, 8, 10, 16} {
				xf := bX.F32Slice()
				xhf := bXHost.F32Slice()
				for i := range xf {
					xf[i] = 0
					xhf[i] = 0
				}
				pc := DecodeHCUpMixDynPushConst{WUpAddr: bW.Addr, LoAddr: bLo.Addr, XNAddr: bXN.Addr, XAddr: bX.Addr, XHostAddr: bXHost.Addr, BatchT: bt}
				rec.Reset()
				_ = rec.DispatchDirectArgs(kMap[kName], hsa.D3(128, 1, 1), hsa.D3(D/16, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("%s T=%d: %v", kName, bt, err)
				}
				maxErr := 0.0
				for tok := 0; tok < int(bt); tok++ {
					for d := range D {
						var sum float64
						for c := range 4 {
							r := c*D + d
							var dot float64
							for k := range K {
								dot += float64(wDeq[r*K+k]) * float64(lof[tok*K+k])
							}
							sig := 1.0 / (1.0 + math.Exp(-dot))
							sum += sig * float64(xnf[tok*4*D+c*D+d])
						}
						want := 0.25 * sum
						got := float64(xf[tok*D+d])
						diff := math.Abs(got - want)
						if diff > maxErr {
							maxErr = diff
						}
						if wh && math.Float32bits(xhf[tok*D+d]) != math.Float32bits(xf[tok*D+d]) {
							t.Fatalf("%s T=%d XHost mismatch at (%d,%d): %g vs %g", kName, bt, tok, d, xhf[tok*D+d], xf[tok*D+d])
						}
					}
				}
				if maxErr > 0.02 {
					t.Fatalf("%s T=%d maxErr=%g > 0.02", kName, bt, maxErr)
				}
				t.Logf("PASS %-30s T=%2d maxErr=%.6f", kName, bt, maxErr)
			}
		}
	}

	// 3. DecodeRouterShDotDynSpec: [512 x 2560] F32 + ShDot [2560] across T=1, 4, 8, 10, 16
	{
		const (
			rows = 512
			cols = 2560
		)
		bX := allocH(16 * cols * 4)
		bWR := allocH(rows * cols * 4)
		bWSh := allocH(cols * 4)
		bOutR := allocH(16 * rows * 4)
		bOutSh := allocH(16 * 4)
		xf := bX.F32Slice()
		wrf := bWR.F32Slice()
		wshf := bWSh.F32Slice()
		for i := range xf {
			xf[i] = float32(rng.NormFloat64() * 0.25)
		}
		for i := range wrf {
			wrf[i] = float32(rng.NormFloat64() * 0.1)
		}
		for i := range wshf {
			wshf[i] = float32(rng.NormFloat64() * 0.1)
		}
		var refR, refSh []float32
		for _, bt := range []uint32{1, 4, 8, 10, 16} {
			orf := bOutR.F32Slice()
			oshf := bOutSh.F32Slice()
			for i := range orf {
				orf[i] = 0
			}
			for i := range oshf {
				oshf[i] = 0
			}
			pc := DecodeRouterShDotDynPushConst{XAddr: bX.Addr, WRouterAddr: bWR.Addr, RouterOutAddr: bOutR.Addr, WShDotAddr: bWSh.Addr, ShDotOutAddr: bOutSh.Addr, BatchT: bt}
			rec.Reset()
			_ = rec.DispatchDirectArgs(kMap["decode_router_shdot_dyn"], hsa.D3(256, 1, 1), hsa.D3(rows/4, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("RouterShDotDyn T=%d: %v", bt, err)
			}
			if bt == 1 {
				refR = append([]float32(nil), orf[:rows]...)
				refSh = append([]float32(nil), oshf[:1]...)
			} else {
				for r := range rows {
					if math.Float32bits(orf[r]) != math.Float32bits(refR[r]) {
						t.Fatalf("RouterShDotDyn T=%d tok0 row %d not bit-exact", bt, r)
					}
				}
				if math.Float32bits(oshf[0]) != math.Float32bits(refSh[0]) {
					t.Fatalf("RouterShDotDyn T=%d tok0 shDot not bit-exact", bt)
				}
			}
			maxErr := 0.0
			for tok := 0; tok < int(bt); tok++ {
				for r := range rows {
					var s float64
					for c := range cols {
						s += float64(wrf[r*cols+c]) * float64(xf[tok*cols+c])
					}
					if d := math.Abs(float64(orf[tok*rows+r]) - s); d > maxErr {
						maxErr = d
					}
				}
				var sh float64
				for c := range cols {
					sh += float64(wshf[c]) * float64(xf[tok*cols+c])
				}
				if d := math.Abs(float64(oshf[tok]) - sh); d > maxErr {
					maxErr = d
				}
			}
			if maxErr > 1e-3 {
				t.Fatalf("RouterShDotDyn T=%d maxErr=%g > 1e-3", bt, maxErr)
			}
			t.Logf("PASS RouterShDotDyn T=%2d maxErr=%.6f (tok0 bit-exact)", bt, maxErr)
		}
	}

	// 4. MatVecQ8SoA_CoopV4 (256-col) across T=1, 4, 10, 16
	{
		const (
			rows = 256
			cols = 512
		)
		wRaw, wDeq := makeQ8SoA(rows, cols)
		bW := allocH(uint64(len(wRaw)))
		copy(bW.Bytes(), wRaw)
		bX := allocH(16 * cols * 4)
		xf := bX.F32Slice()
		for i := range xf {
			xf[i] = float32(rng.NormFloat64() * 0.25)
		}
		bY := allocH(16 * rows * 4)
		for _, bt := range []uint32{1, 4, 10, 16} {
			yf := bY.F32Slice()
			for i := range yf {
				yf[i] = 0
			}
			pc := MatVecCoopPushConst{WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr, Rows: rows, Cols: cols, Scale: 0.75, BatchT: bt}
			rec.Reset()
			_ = rec.DispatchDirectArgs(kMap["MatVecQ8SoA_CoopV4"], hsa.D3(128, 1, 1), hsa.D3(rows/16, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)))
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatalf("CoopV4 T=%d: %v", bt, err)
			}
			maxErr := 0.0
			for tok := 0; tok < int(bt); tok++ {
				for r := range rows {
					var s float64
					for c := range cols {
						s += float64(wDeq[r*cols+c]) * float64(xf[tok*cols+c])
					}
					if d := math.Abs(float64(yf[tok*rows+r]) - 0.75*s); d > maxErr {
						maxErr = d
					}
				}
			}
			if maxErr > 0.05 {
				t.Fatalf("CoopV4 (256-col) T=%d maxErr=%g > 0.05", bt, maxErr)
			}
			t.Logf("PASS CoopV4 (256-col) T=%2d maxErr=%.6f", bt, maxErr)
		}
	}

	// 5. Adopted MoE Unique kernels bit-exactness vs baseline
	{
		type uniqPlan struct {
			G, U, D    uint64
			Count, Pad uint32
			Tok, Hid   [4]uint32
		}
		type multiPlan struct {
			G, U, D uint64
			WF32    float32
			TokIdx  uint32
		}
		const (
			ffnDim = 640
			modelD = 2560
		)
		// Random IQ2_S/IQ4_NL/Q2_0-safe bytes (valid f16 scales ~0.01)
		bG := allocH(uint64(ffnDim) * 10 * 82)
		bU := allocH(uint64(ffnDim) * 10 * 82)
		bD4 := allocH(uint64(modelD) * 20 * 18)
		bD2 := allocH(uint64(modelD) * 10 * 18)
		fillBlk := func(buf *hsa.Buffer, blkSz int) {
			bs := buf.Bytes()
			for i := 0; i < len(bs); i += blkSz {
				sc := f32ToF16Bits(float32(0.01 + 0.01*rng.Float64()))
				bs[i], bs[i+1] = byte(sc), byte(sc>>8)
				for j := 2; j < blkSz; j++ {
					bs[i+j] = byte(rng.Intn(256))
				}
			}
		}
		fillBlk(bG, 82)
		fillBlk(bU, 82)
		fillBlk(bD4, 18)
		fillBlk(bD2, 18)
		bX := allocH(4 * modelD * 4)
		for i := range bX.F32Slice() {
			bX.F32Slice()[i] = float32(rng.NormFloat64() * 0.25)
		}
		bLut1 := allocH(16384)
		for i := range 1024 * 8 {
			u16 := f32ToF16Bits(float32(rng.Float64() * 0.5))
			bLut1.Bytes()[i*2], bLut1.Bytes()[i*2+1] = byte(u16), byte(u16>>8)
		}
		bLut4 := allocH(16)
		for i := range 16 {
			bLut4.Bytes()[i] = byte(int8(i*8 - 64))
		}
		bHdr := allocH(128)
		bHdr.U32Slice()[0], bHdr.U32Slice()[1] = 4, 1
		bPlan := allocH(64)
		bOutA := allocH(4 * modelD * 4)
		bOutB := allocH(4 * modelD * 4)

		// 5a. IQ2_S_VX_16R vs MultiGateUpV2_22 (T=1 bit-exact!)
		up := unsafe.Slice((*uniqPlan)(bPlan.Ptr), 1)
		up[0] = uniqPlan{G: bG.Addr, U: bU.Addr, D: bD4.Addr, Count: 4, Tok: [4]uint32{0, 1, 2, 3}, Hid: [4]uint32{0, 1, 2, 3}}
		pcGU := BatchMultiExpertPushConst{PlanAddr: bPlan.Addr, RangesAddr: bHdr.Addr, XAddr: bX.Addr, OutAddr: bOutA.Addr, LutAddr: bLut1.Addr, TotalHits: 0xFFFFFFFF, Rows: ffnDim, Cols: modelD}
		rec.Reset()
		_ = rec.DispatchDirectArgs(kMap["MoE_UniqGateUpV2_22_VX_16R"], hsa.D3(128, 1, 1), hsa.D3(ffnDim/16, 1, 1), unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		mp := unsafe.Slice((*multiPlan)(bPlan.Ptr), 1)
		for tok := range uint32(4) {
			mp[0] = multiPlan{G: bG.Addr, U: bU.Addr, D: bD4.Addr, WF32: 1.0, TokIdx: tok}
			bHdr.U32Slice()[0] = 1
			pcM := BatchMultiExpertPushConst{PlanAddr: bPlan.Addr, RangesAddr: bHdr.Addr, XAddr: bX.Addr, OutAddr: bOutB.Addr + uint64(tok*ffnDim*4), LutAddr: bLut1.Addr, TotalHits: 0xFFFFFFFF, Rows: ffnDim, Cols: modelD}
			rec.Reset()
			_ = rec.DispatchDirectArgs(kMap["MoE_MultiGateUpV2_22"], hsa.D3(128, 1, 1), hsa.D3(ffnDim/4, 1, 1), unsafe.Pointer(&pcM), uint64(unsafe.Sizeof(pcM)))
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
		}
		for i := range 4 * ffnDim {
			if math.Float32bits(bOutA.F32Slice()[i]) != math.Float32bits(bOutB.F32Slice()[i]) {
				t.Fatalf("IQ2_S_VX_16R vs MultiGateUpV2_22 mismatch at %d: %g vs %g", i, bOutA.F32Slice()[i], bOutB.F32Slice()[i])
			}
		}
		t.Log("PASS MoE_UniqGateUpV2_22_VX_16R == MoE_MultiGateUpV2_22 (100% bit-exact, 4 tokens)")

		// 5b. IQ4_NL_64R vs IQ4_NL_16R (bit-exact!)
		bHdr.U32Slice()[0], bHdr.U32Slice()[1] = 4, 1
		up[0] = uniqPlan{G: bG.Addr, U: bU.Addr, D: bD4.Addr, Count: 4, Tok: [4]uint32{0, 1, 2, 3}, Hid: [4]uint32{0, 1, 2, 3}}
		pcDnA := BatchMultiExpertPushConst{PlanAddr: bPlan.Addr, RangesAddr: bHdr.Addr, XAddr: bX.Addr, OutAddr: bOutA.Addr, LutAddr: bLut4.Addr, TotalHits: 0xFFFFFFFF, Rows: modelD, Cols: ffnDim}
		pcDnB := pcDnA
		pcDnB.OutAddr = bOutB.Addr
		rec.Reset()
		_ = rec.DispatchDirectArgs(kMap["MoE_UniqDownV2_20"], hsa.D3(128, 1, 1), hsa.D3(modelD/16, 1, 1), unsafe.Pointer(&pcDnA), uint64(unsafe.Sizeof(pcDnA)))
		_ = rec.DispatchDirectArgs(kMap["MoE_UniqDownV2_20_64R"], hsa.D3(128, 1, 1), hsa.D3(modelD/64, 1, 1), unsafe.Pointer(&pcDnB), uint64(unsafe.Sizeof(pcDnB)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := range 4 * modelD {
			if math.Float32bits(bOutA.F32Slice()[i]) != math.Float32bits(bOutB.F32Slice()[i]) {
				t.Fatalf("IQ4_NL_64R mismatch at %d: %g vs %g", i, bOutA.F32Slice()[i], bOutB.F32Slice()[i])
			}
		}
		t.Log("PASS MoE_UniqDownV2_20_64R == MoE_UniqDownV2_20 (100% bit-exact)")

		// 5c. Q2_0_64R_VU vs Q2_0_16R (bit-exact!)
		up[0].D = bD2.Addr
		rec.Reset()
		_ = rec.DispatchDirectArgs(kMap["MoE_UniqDownV2_42"], hsa.D3(128, 1, 1), hsa.D3(modelD/16, 1, 1), unsafe.Pointer(&pcDnA), uint64(unsafe.Sizeof(pcDnA)))
		_ = rec.DispatchDirectArgs(kMap["MoE_UniqDownV2_42_64R_VU"], hsa.D3(128, 1, 1), hsa.D3(modelD/64, 1, 1), unsafe.Pointer(&pcDnB), uint64(unsafe.Sizeof(pcDnB)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := range 4 * modelD {
			if math.Float32bits(bOutA.F32Slice()[i]) != math.Float32bits(bOutB.F32Slice()[i]) {
				t.Fatalf("Q2_0_64R_VU mismatch at %d: %g vs %g", i, bOutA.F32Slice()[i], bOutB.F32Slice()[i])
			}
		}
		t.Log("PASS MoE_UniqDownV2_42_64R_VU == MoE_UniqDownV2_42 (100% bit-exact)")
	}
}
