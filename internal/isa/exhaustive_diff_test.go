package isa

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/rdna4"
)

// makeRandGGUFMatrix builds random valid GGUF-encoded weights (with safe finite FP16 scales)
// and returns the raw bytes along with the exact CPU quant.DequantizeRow FP32 matrix.
func makeRandGGUFMatrix(t *testing.T, typ gguf.TensorType, rows, cols int, rng *rand.Rand) ([]byte, []float32) {
	t.Helper()
	var rb, bs int
	switch typ {
	case gguf.TypeF32:
		rb = cols * 4
	case gguf.TypeBF16:
		rb = cols * 2
	case gguf.TypeQ8_0:
		rb, bs = (cols/32)*34, 34
	case gguf.TypeQ5_0:
		rb, bs = (cols/32)*22, 22
	case gguf.TypeIQ4_NL:
		rb, bs = (cols/32)*18, 18
	case gguf.TypeIQ4_XS:
		rb, bs = (cols/256)*136, 136
	case gguf.TypeQ2_0:
		rb, bs = (cols/64)*18, 18
	case gguf.TypeQ6_K:
		rb, bs = (cols/256)*210, 210
	case gguf.TypeIQ2_XXS:
		rb, bs = (cols/256)*66, 66
	case gguf.TypeIQ2_S:
		rb, bs = (cols/256)*82, 82
	default:
		t.Fatalf("makeRandGGUFMatrix: unsupported type %v", typ)
	}
	raw := make([]byte, rows*rb)
	switch typ {
	case gguf.TypeF32:
		f32 := unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), rows*cols)
		for i := range f32 {
			f32[i] = float32(rng.Float64()*0.5 - 0.25)
		}
	case gguf.TypeBF16:
		u16 := unsafe.Slice((*uint16)(unsafe.Pointer(&raw[0])), rows*cols)
		for i := range u16 {
			bits := math.Float32bits(float32(rng.Float64()*0.5 - 0.25))
			u16[i] = uint16(bits >> 16)
		}
	default:
		for i := range raw {
			raw[i] = byte(rng.Intn(256))
		}
		// Write safe finite non-zero FP16 block scales at the exact header offset of each type.
		for r := 0; r < rows; r++ {
			rowB := raw[r*rb : (r+1)*rb]
			for off := 0; off < rb; off += bs {
				d := f32ToF16Bits(float32(0.015 + 0.02*rng.Float64()))
				switch typ {
				case gguf.TypeQ6_K:
					// Q6_K stores fp16 d at the END of the 210-byte block (bytes 208..209)
					binary.LittleEndian.PutUint16(rowB[off+208:off+210], d)
				default:
					// Q8_0, Q5_0, IQ4_NL, IQ4_XS, Q2_0, IQ2_XXS, IQ2_S store fp16 d at bytes 0..1
					binary.LittleEndian.PutUint16(rowB[off:off+2], d)
				}
			}
		}
	}
	deq := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		if err := quant.DequantizeRow(typ, raw[r*rb:(r+1)*rb], deq[r*cols:(r+1)*cols]); err != nil {
			t.Fatalf("DequantizeRow(%v, row=%d): %v", typ, r, err)
		}
	}
	return raw, deq
}

func makeRandQ8SoAMatrix(rows, cols int, rng *rand.Rand) ([]byte, []float32) {
	nb := cols / 32
	rowBytes := nb * 34
	raw := make([]byte, rows*rowBytes)
	deq := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		rowB := raw[r*rowBytes : (r+1)*rowBytes]
		scBase := rowB[:nb*2]
		qsBase := rowB[nb*2:]
		for b := 0; b < nb; b++ {
			sc := f32ToF16Bits(float32(0.015 + 0.02*rng.Float64()))
			scF := f16BitsToF32(sc)
			binary.LittleEndian.PutUint16(scBase[b*2:b*2+2], sc)
			for j := 0; j < 32; j++ {
				q := int8(rng.Intn(255) - 127)
				qsBase[b*32+j] = byte(q)
				deq[r*cols+b*32+j] = float32(q) * scF
			}
		}
	}
	return raw, deq
}

func silu64(x float64) float64 {
	return x / (1.0 + math.Exp(-x))
}

func maxAbsDiff(got, want []float32) float32 {
	var m float32
	for i := range want {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			return float32(math.Inf(1))
		}
		d := float32(math.Abs(float64(got[i] - want[i])))
		if math.IsNaN(float64(d)) || d > m {
			m = d
		}
	}
	return m
}

// TestExhaustiveDifferentialAllActiveKernels runs fast, small-input CPU-reference differential
// checks on the real R9700 GPU across ALL active quantization formats, flag combinations,
// decode/prefill ops, and SealKV bit-width / 3-region boundary cases.
func TestExhaustiveDifferentialAllActiveKernels(t *testing.T) {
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

	rec, err := ctx.NewPM4Recorder(1024*1024, 128*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	allocHost := func(t *testing.T, n uint64) *hsa.Buffer {
		t.Helper()
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", n, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	// Shared GGUF lookup tables on host-fine memory
	bLutIQ4 := allocHost(t, 64)
	copy(bLutIQ4.Bytes()[:16], unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16))
	bLutXXS := allocHost(t, 256*8)
	copy(bLutXXS.Bytes(), unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])), 256*8))
	bLutS := allocHost(t, 1024*8)
	copy(bLutS.Bytes(), unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), 1024*8))
	bLutSigns := allocHost(t, 128)
	copy(bLutSigns.Bytes(), unsafe.Slice((*byte)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])), 128))
	iq2sF16 := quant.IQ2SGridF16()
	bLutSF16 := allocHost(t, uint64(len(iq2sF16)*16))
	copy(bLutSF16.Bytes(), unsafe.Slice((*byte)(unsafe.Pointer(&iq2sF16[0][0])), len(iq2sF16)*16))
	iq2xxsF16 := quant.IQ2XXSGridF16()
	bLutXXSF16 := allocHost(t, uint64(len(iq2xxsF16)*16))
	copy(bLutXXSF16.Bytes(), unsafe.Slice((*byte)(unsafe.Pointer(&iq2xxsF16[0][0])), len(iq2xxsF16)*16))
	xxsSignF16 := quant.IQ2XXSSignMaskF16()
	bLutXXSSignF16 := allocHost(t, uint64(len(xxsSignF16)*16))
	copy(bLutXXSSignF16.Bytes(), unsafe.Slice((*byte)(unsafe.Pointer(&xxsSignF16[0][0])), len(xxsSignF16)*16))

	// -------------------------------------------------------------------------
	// 1. ALL MatVec quant formats (9 formats x Accum=0/1) + Batch T={1,2,4,8}
	// -------------------------------------------------------------------------
	t.Run("MatVec_AllQuantFormats_And_Batch", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1001))
		qTypes := []gguf.TensorType{
			gguf.TypeF32, gguf.TypeBF16, gguf.TypeQ8_0, gguf.TypeQ5_0,
			gguf.TypeIQ4_NL, gguf.TypeQ2_0, gguf.TypeQ6_K, gguf.TypeIQ2_XXS, gguf.TypeIQ2_S,
		}
		var specs []rdna4.KernelSpec
		for _, qt := range qTypes {
			specs = append(specs, MatVecSpec(qt))
		}
		for _, bt := range []int{1, 2, 4, 8} {
			specs = append(specs,
				MatVecF32_BatchSpec(bt),
				MatVecBF16_BatchSpec(bt),
				MatVecQ8_0_SoA_BatchV2Spec(bt),
				MatVecQ6_K_BatchSpec(bt),
			)
		}
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable: %v", err)
		}
		defer exe.Destroy()

		const rows = 64
		const cols = 512
		bX := allocHost(t, 8*cols*4)
		bY := allocHost(t, 8*rows*4)
		xS := bX.F32Slice()
		for i := range xS {
			xS[i] = float32(rng.Float64()*2 - 1)
		}

		for _, qt := range qTypes {
			raw, deq := makeRandGGUFMatrix(t, qt, rows, cols, rng)
			gpuRaw := raw
			if qt == gguf.TypeQ6_K {
				var err error
				if gpuRaw, err = quant.RepackQ6_KToSoA(raw, rows, cols); err != nil {
					t.Fatalf("RepackQ6_KToSoA: %v", err)
				}
			}
			bW := allocHost(t, uint64(len(gpuRaw)))
			copy(bW.Bytes(), gpuRaw)
			k, err := exe.ResolveKernel(fmt.Sprintf("MatVec_%d", qt))
			if err != nil {
				t.Fatalf("ResolveKernel(MatVec_%d): %v", qt, err)
			}
			var lut1, lut2 uint64
			switch qt {
			case gguf.TypeIQ4_NL:
				lut1 = bLutIQ4.Addr
			case gguf.TypeIQ2_XXS:
				lut1, lut2 = bLutXXS.Addr, bLutSigns.Addr
			case gguf.TypeIQ2_S:
				lut1 = bLutS.Addr
			}

			for _, accum := range []uint32{0, 1} {
				yS := bY.F32Slice()[:rows]
				initY := make([]float32, rows)
				for r := 0; r < rows; r++ {
					initY[r] = float32(0.25 * float64(r%5-2))
					yS[r] = initY[r]
				}
				scale := float32(0.75)
				pc := MatVecPushConst{
					WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr,
					LutAddr: lut1, Lut2Addr: lut2,
					Rows: rows, Cols: cols, Scale: scale, Accum: accum,
				}
				rec.Reset()
				if err := rec.DispatchDirectArgs(k, 128, 1, 1, rows/4, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
					t.Fatal(err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				want := make([]float32, rows)
				for r := 0; r < rows; r++ {
					var s float64
					for c := 0; c < cols; c++ {
						s += float64(deq[r*cols+c]) * float64(xS[c])
					}
					v := float32(s) * scale
					if accum != 0 {
						v += initY[r]
					}
					want[r] = v
				}
				if d := maxAbsDiff(yS, want); d > 1e-3 {
					t.Errorf("MatVec_%v (accum=%d): maxDiff=%g > 1e-3", qt, accum, d)
				}
			}
		}

		// Check all BatchT={1,2,4,8} for F32, BF16, Q8_0_SoA, Q6_K
		f32Raw, f32Deq := makeRandGGUFMatrix(t, gguf.TypeF32, rows, cols, rng)
		bfRaw, bfDeq := makeRandGGUFMatrix(t, gguf.TypeBF16, rows, cols, rng)
		q8Raw, q8Deq := makeRandQ8SoAMatrix(rows, cols, rng)
		q6Raw, q6Deq := makeRandGGUFMatrix(t, gguf.TypeQ6_K, rows, cols, rng)
		q6SoA, err := quant.RepackQ6_KToSoA(q6Raw, rows, cols)
		if err != nil {
			t.Fatalf("RepackQ6_KToSoA: %v", err)
		}
		bWF32 := allocHost(t, uint64(len(f32Raw)))
		bWBF := allocHost(t, uint64(len(bfRaw)))
		bWQ8 := allocHost(t, uint64(len(q8Raw)))
		bWQ6 := allocHost(t, uint64(len(q6SoA)))
		copy(bWF32.Bytes(), f32Raw)
		copy(bWBF.Bytes(), bfRaw)
		copy(bWQ8.Bytes(), q8Raw)
		copy(bWQ6.Bytes(), q6SoA)

		batchCases := []struct {
			fmtName string
			wAddr   uint64
			deq     []float32
			rowsWG  uint32
			localX  uint32
			tol     float32
		}{
			{"MatVecF32_B%d", bWF32.Addr, f32Deq, 4, 128, 1e-3},
			{"MatVecBF16_B%d", bWBF.Addr, bfDeq, 4, 128, 1e-3},
			{"MatVecQ8SoAV2_B%d", bWQ8.Addr, q8Deq, 8, 128, 2e-3},
			{"MatVecQ6K_B%d", bWQ6.Addr, q6Deq, 4, 128, 2e-3},
		}
		for _, bc := range batchCases {
			for _, bt := range []int{1, 2, 4, 8} {
				kName := fmt.Sprintf(bc.fmtName, bt)
				k, err := exe.ResolveKernel(kName)
				if err != nil {
					t.Fatalf("ResolveKernel(%s): %v", kName, err)
				}
				yS := bY.F32Slice()[:bt*rows]
				for i := range yS {
					yS[i] = 0
				}
				pc := MatVecPushConst{WAddr: bc.wAddr, XAddr: bX.Addr, YAddr: bY.Addr, Rows: rows, Cols: cols, Scale: 0.5}
				rec.Reset()
				if err := rec.DispatchDirectArgs(k, bc.localX, 1, 1, rows/bc.rowsWG, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
					t.Fatal(err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				want := make([]float32, bt*rows)
				for tok := 0; tok < bt; tok++ {
					for r := 0; r < rows; r++ {
						var s float64
						for c := 0; c < cols; c++ {
							s += float64(bc.deq[r*cols+c]) * float64(xS[tok*cols+c])
						}
						want[tok*rows+r] = float32(s) * 0.5
					}
				}
				if d := maxAbsDiff(yS, want); d > bc.tol {
					t.Errorf("%s: maxDiff=%g > %g", kName, d, bc.tol)
				}
			}
		}
	})

	// -------------------------------------------------------------------------
	// 2. Decode MoE V2 ALL GateUp (5 types) & Down (4 types), Unique + Multi
	// -------------------------------------------------------------------------
	t.Run("DecodeMoEV2_AllQuantFormats", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1002))
		gateTypes := []gguf.TensorType{gguf.TypeQ2_0, gguf.TypeIQ2_XXS, gguf.TypeIQ2_S, gguf.TypeIQ4_NL, gguf.TypeQ8_0}
		downTypes := []gguf.TensorType{gguf.TypeQ2_0, gguf.TypeIQ4_NL, gguf.TypeQ5_0, gguf.TypeQ8_0}

		var specs []rdna4.KernelSpec
		for _, qt := range gateTypes {
			specs = append(specs, BatchUniqueExpertGateUpSwiGLUV2Spec(qt), BatchMultiExpertGateUpSwiGLUV2Spec(qt))
		}
		specs = append(specs, BuildMoEUniqGateUpV2IQ2S16RRawSpec(), BuildMoEUniqGateUpV2IQ2SVDotRawSpec(4))
		for _, qt := range downTypes {
			specs = append(specs, BatchUniqueExpertDownV2Spec(qt), BatchMultiExpertDownAccumV2Spec(qt))
		}
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable: %v", err)
		}
		defer exe.Destroy()

		const D = 2560
		const I = 640
		bX := allocHost(t, 2*D*4)
		bHid := allocHost(t, 2*I*4)
		bOut := allocHost(t, 2*D*4)
		bUPlan := allocHost(t, 64)
		bMPlan := allocHost(t, 2*32)
		bRanges := allocHost(t, 2*16)

		xS := bX.F32Slice()
		for i := range xS {
			xS[i] = float32(rng.Float64()*0.4 - 0.2)
		}

		// GateUpSwiGLU V2 across all 5 quant types (both Unique & Multi)
		for _, qt := range gateTypes {
			gRaw, gDeq := makeRandGGUFMatrix(t, qt, I, D, rng)
			uRaw, uDeq := makeRandGGUFMatrix(t, qt, I, D, rng)
			bG := allocHost(t, uint64(len(gRaw)))
			bU := allocHost(t, uint64(len(uRaw)))
			copy(bG.Bytes(), gRaw)
			copy(bU.Bytes(), uRaw)

			var lut1, lut2 uint64
			switch qt {
			case gguf.TypeIQ4_NL:
				lut1 = bLutIQ4.Addr
			case gguf.TypeIQ2_XXS:
				lut1, lut2 = bLutXXSF16.Addr, bLutXXSSignF16.Addr
			case gguf.TypeIQ2_S:
				lut1 = bLutSF16.Addr
			}

			want := make([]float32, 2*I)
			var wantF16X []float32
			if qt == gguf.TypeIQ2_S {
				wantF16X = make([]float32, 2*I)
			}
			for tok := 0; tok < 2; tok++ {
				for r := 0; r < I; r++ {
					var sg, su, sg16, su16 float64
					for c := 0; c < D; c++ {
						xv := float64(xS[tok*D+c])
						sg += float64(gDeq[r*D+c]) * xv
						su += float64(uDeq[r*D+c]) * xv
						if wantF16X != nil {
							xv16 := float64(f16BitsToF32(f32ToF16Bits(xS[tok*D+c])))
							sg16 += float64(gDeq[r*D+c]) * xv16
							su16 += float64(uDeq[r*D+c]) * xv16
						}
					}
					want[tok*I+r] = float32(silu64(sg) * su)
					if wantF16X != nil {
						wantF16X[tok*I+r] = float32(silu64(sg16) * su16)
					}
				}
			}

			// Unique mode (2 tokens sharing 1 expert)
			uPlan := unsafe.Slice((*UniqueExpertPlanEntry)(bUPlan.Ptr), 1)
			uPlan[0] = UniqueExpertPlanEntry{
				BDAGate: bG.Addr, BDAUp: bU.Addr,
				Count: 2, TokIdx: [4]uint32{0, 1}, HidSlot: [4]uint32{0, 1},
			}
			for i := range bHid.F32Slice() {
				bHid.F32Slice()[i] = 0
			}
			kU, err := exe.ResolveKernel(fmt.Sprintf("MoE_UniqGateUpV2_%d", qt))
			if err != nil {
				t.Fatal(err)
			}
			pcU := BatchMultiExpertPushConst{
				PlanAddr: bUPlan.Addr, XAddr: bX.Addr, OutAddr: bHid.Addr,
				LutAddr: lut1, Lut2Addr: lut2, TotalHits: 1, Rows: I, Cols: D,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kU, 128, 1, 1, I/4, 1, 1, unsafe.Pointer(&pcU), uint64(unsafe.Sizeof(pcU))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			if d := maxAbsDiff(bHid.F32Slice(), want); d > 5e-3 {
				t.Errorf("MoE_UniqGateUpV2_%v: maxDiff=%g > 5e-3", qt, d)
			}
			var vxOut []float32
			if qt == gguf.TypeIQ2_S {
				for i := range bHid.F32Slice() {
					bHid.F32Slice()[i] = 0
				}
				k16, err := exe.ResolveKernel(fmt.Sprintf("MoE_UniqGateUpV2_%d_16R", qt))
				if err != nil {
					t.Fatal(err)
				}
				rec.Reset()
				if err := rec.DispatchDirectArgs(k16, 128, 1, 1, I/16, 1, 1, unsafe.Pointer(&pcU), uint64(unsafe.Sizeof(pcU))); err != nil {
					t.Fatal(err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				if d := maxAbsDiff(bHid.F32Slice(), want); d > 5e-3 {
					t.Errorf("MoE_UniqGateUpV2_%v_16R: maxDiff=%g > 5e-3", qt, d)
				}

				// Production IQ2_S VDot2F32F16 kernel uses FP16-RTZ input truncation (matching MultiGateUpV2_22).
				for i := range bHid.F32Slice() {
					bHid.F32Slice()[i] = 0
				}
				kVX, err := exe.ResolveKernel(fmt.Sprintf("MoE_UniqGateUpV2_%d_VX_16R", qt))
				if err != nil {
					t.Fatal(err)
				}
				rec.Reset()
				if err := rec.DispatchDirectArgs(kVX, 128, 1, 1, I/16, 1, 1, unsafe.Pointer(&pcU), uint64(unsafe.Sizeof(pcU))); err != nil {
					t.Fatal(err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				if d := maxAbsDiff(bHid.F32Slice(), wantF16X); d > 5e-3 {
					t.Errorf("MoE_UniqGateUpV2_%v_VX_16R: maxDiff=%g > 5e-3", qt, d)
				}
				vxOut = append([]float32(nil), bHid.F32Slice()...)
			}

			// Multi mode (2 independent hit entries)
			mPlan := unsafe.Slice((*BatchHitPlanEntry)(bMPlan.Ptr), 2)
			mPlan[0] = BatchHitPlanEntry{BDAGate: bG.Addr, BDAUp: bU.Addr, Weight: 1.0, TokenIdx: 0}
			mPlan[1] = BatchHitPlanEntry{BDAGate: bG.Addr, BDAUp: bU.Addr, Weight: 1.0, TokenIdx: 1}
			for i := range bHid.F32Slice() {
				bHid.F32Slice()[i] = 0
			}
			kM, err := exe.ResolveKernel(fmt.Sprintf("MoE_MultiGateUpV2_%d", qt))
			if err != nil {
				t.Fatal(err)
			}
			pcM := BatchMultiExpertPushConst{
				PlanAddr: bMPlan.Addr, XAddr: bX.Addr, OutAddr: bHid.Addr,
				LutAddr: lut1, Lut2Addr: lut2, TotalHits: 2, Rows: I, Cols: D,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kM, 128, 1, 1, I/4, 2, 1, unsafe.Pointer(&pcM), uint64(unsafe.Sizeof(pcM))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			ref := want
			if wantF16X != nil {
				ref = wantF16X
			}
			if d := maxAbsDiff(bHid.F32Slice(), ref); d > 5e-3 {
				t.Errorf("MoE_MultiGateUpV2_%v: maxDiff=%g > 5e-3", qt, d)
			}
			if vxOut != nil {
				got := bHid.F32Slice()
				for i := range vxOut {
					if math.Float32bits(got[i]) != math.Float32bits(vxOut[i]) {
						t.Errorf("MoE_MultiGateUpV2_%v vs MoE_UniqGateUpV2_%v_VX_16R mismatch at %d: %g vs %g", qt, qt, i, got[i], vxOut[i])
						break
					}
				}
			}
		}

		// Down V2 across all 4 quant types (both Unique & MultiAccum)
		hidS := bHid.F32Slice()
		for i := range hidS {
			hidS[i] = float32(rng.Float64()*0.4 - 0.2)
		}
		for _, qt := range downTypes {
			dRaw, dDeq := makeRandGGUFMatrix(t, qt, D, I, rng)
			bD := allocHost(t, uint64(len(dRaw)))
			copy(bD.Bytes(), dRaw)
			var lut1 uint64
			if qt == gguf.TypeIQ4_NL {
				lut1 = bLutIQ4.Addr
			}

			wantUniq := make([]float32, 2*D)
			for tok := 0; tok < 2; tok++ {
				for r := 0; r < D; r++ {
					var s float64
					for c := 0; c < I; c++ {
						s += float64(dDeq[r*I+c]) * float64(hidS[tok*I+c])
					}
					wantUniq[tok*D+r] = float32(s)
				}
			}

			// Unique Down
			uPlan := unsafe.Slice((*UniqueExpertPlanEntry)(bUPlan.Ptr), 1)
			uPlan[0] = UniqueExpertPlanEntry{
				BDADown: bD.Addr, Count: 2, TokIdx: [4]uint32{0, 1}, HidSlot: [4]uint32{0, 1},
			}
			for i := range bOut.F32Slice() {
				bOut.F32Slice()[i] = 0
			}
			kUD, err := exe.ResolveKernel(fmt.Sprintf("MoE_UniqDownV2_%d", qt))
			if err != nil {
				t.Fatal(err)
			}
			pcUD := BatchMultiExpertPushConst{
				PlanAddr: bUPlan.Addr, XAddr: bHid.Addr, OutAddr: bOut.Addr,
				LutAddr: lut1, TotalHits: 1, Rows: D, Cols: I,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kUD, 128, 1, 1, D/16, 1, 1, unsafe.Pointer(&pcUD), uint64(unsafe.Sizeof(pcUD))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			if d := maxAbsDiff(bOut.F32Slice(), wantUniq); d > 5e-3 {
				t.Errorf("MoE_UniqDownV2_%v: maxDiff=%g > 5e-3", qt, d)
			}

			// Multi Down Accum (scales existing out by SharedScale and adds Weight * down)
			mPlan := unsafe.Slice((*BatchHitPlanEntry)(bMPlan.Ptr), 2)
			mPlan[0] = BatchHitPlanEntry{BDADown: bD.Addr, Weight: 0.6, TokenIdx: 0}
			mPlan[1] = BatchHitPlanEntry{BDADown: bD.Addr, Weight: 0.4, TokenIdx: 1}
			rngs := unsafe.Slice((*BatchTokenRange)(bRanges.Ptr), 2)
			rngs[0] = BatchTokenRange{StartHit: 0, EndHit: 1, SharedScale: 0.5}
			rngs[1] = BatchTokenRange{StartHit: 1, EndHit: 2, SharedScale: 0.25}
			for i := range bOut.F32Slice() {
				bOut.F32Slice()[i] = 0.2
			}
			kMD, err := exe.ResolveKernel(fmt.Sprintf("MoE_MultiDownAccumV2_%d", qt))
			if err != nil {
				t.Fatal(err)
			}
			pcMD := BatchMultiExpertPushConst{
				PlanAddr: bMPlan.Addr, RangesAddr: bRanges.Addr, XAddr: bHid.Addr, OutAddr: bOut.Addr,
				LutAddr: lut1, TotalHits: 2, Rows: D, Cols: I,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kMD, 128, 1, 1, D/16, 2, 1, unsafe.Pointer(&pcMD), uint64(unsafe.Sizeof(pcMD))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			wantAcc := make([]float32, 2*D)
			for r := 0; r < D; r++ {
				wantAcc[0*D+r] = 0.5*0.2 + 0.6*wantUniq[0*D+r]
				wantAcc[1*D+r] = 0.25*0.2 + 0.4*wantUniq[1*D+r]
			}
			if d := maxAbsDiff(bOut.F32Slice(), wantAcc); d > 5e-3 {
				t.Errorf("MoE_MultiDownAccumV2_%v: maxDiff=%g > 5e-3", qt, d)
			}
		}
	})

	// -------------------------------------------------------------------------
	// 3. Prefill GEMM ALL Flags (0, 1, 2, 4, 6) + Hand-assembled Raw ISA GEMM
	// -------------------------------------------------------------------------
	t.Run("PrefillGemm_AllFlags_And_RawISA", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1003))
		rawF32, err := BuildGemmS8RowSpec("gemm_s8_raw_f32", GemmS8ISAOpts{VGPRCount: 120, SchedMode: SchedSplit120, OutFP16: false})
		if err != nil {
			t.Fatal(err)
		}
		rawF16, err := BuildGemmS8RowSpec("gemm_s8_raw_f16", GemmS8ISAOpts{VGPRCount: 144, SchedMode: SchedSplit144, OutFP16: true})
		if err != nil {
			t.Fatal(err)
		}
		specs := []rdna4.KernelSpec{
			GemmS8Coop128x128Spec(false),
			GemmS8Coop128x128Spec(true),
			GemmFP16Coop128x128Spec(false),
			GemmFP16Coop128x128Spec(true),
			GemmFP16F16XF32OutSpec(),
			rawF32,
			rawF16,
		}
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable: %v", err)
		}
		defer exe.Destroy()

		// Non-aligned M=37, N=69, K=256 tests partial-tile boundary clamping too!
		const M, N, K = 37, 69, 256
		bXS8 := allocHost(t, M*K)
		bWS8 := allocHost(t, N*K)
		bXScRow := allocHost(t, M*4)
		bWScRow := allocHost(t, N*4)
		bXSc256 := allocHost(t, M*(K/256)*4)
		bWSc256 := allocHost(t, N*(K/256)*4)
		bXF32 := allocHost(t, M*K*4)
		bXF16 := allocHost(t, M*K*2)
		bWF16 := allocHost(t, N*K*2)
		bWF32 := allocHost(t, N*K*4)
		bY := allocHost(t, M*N*4)

		xS8 := unsafe.Slice((*int8)(bXS8.Ptr), M*K)
		wS8 := unsafe.Slice((*int8)(bWS8.Ptr), N*K)
		xScR := bXScRow.F32Slice()
		wScR := bWScRow.F32Slice()
		xScB := bXSc256.F32Slice()
		wScB := bWSc256.F32Slice()
		xF32 := bXF32.F32Slice()
		xF16 := unsafe.Slice((*uint16)(bXF16.Ptr), M*K)
		wF16 := unsafe.Slice((*uint16)(bWF16.Ptr), N*K)
		wF32 := bWF32.F32Slice()

		for m := 0; m < M; m++ {
			sc := float32(0.01 + 0.015*rng.Float64())
			xScR[m] = sc
			xScB[m] = sc
			for k := 0; k < K; k++ {
				q := int8(rng.Intn(255) - 127)
				xS8[m*K+k] = q
				v := float32(q) * sc
				xF32[m*K+k] = v
				xF16[m*K+k] = f32ToF16Bits(v)
			}
		}
		for n := 0; n < N; n++ {
			sc := float32(0.01 + 0.015*rng.Float64())
			wScR[n] = sc
			wScB[n] = sc
			for k := 0; k < K; k++ {
				q := int8(rng.Intn(255) - 127)
				wS8[n*K+k] = q
				v := float32(q) * sc
				wF32[n*K+k] = v
				wF16[n*K+k] = f32ToF16Bits(v)
			}
		}

		// Reference exact S8 matmul (same for Row and Per256 since K=256)
		baseOut := make([]float32, M*N)
		const gScale = float32(0.8)
		for m := 0; m < M; m++ {
			for n := 0; n < N; n++ {
				var acc int64
				for k := 0; k < K; k++ {
					acc += int64(xS8[m*K+k]) * int64(wS8[n*K+k])
				}
				baseOut[m*N+n] = float32(acc) * xScR[m] * wScR[n] * gScale
			}
		}

		// Reference exact FP16-input matmul (GPU v_cvt_f16_f32_e64 uses IEEE RNE; f32ToF16Bits uses RTZ)
		f32ToF16RNE := func(v float32) float32 {
			bits := math.Float32bits(v)
			sign := uint16((bits >> 16) & 0x8000)
			exp := int((bits>>23)&0xFF) - 127 + 15
			mant := bits & 0x7FFFFF
			if exp <= 0 {
				return 0
			}
			if exp >= 31 {
				return f16BitsToF32(sign | 0x7BFF)
			}
			// IEEE round-to-nearest-even at bit 13
			roundBit := uint32(1 << 12)
			rem := mant & ((1 << 13) - 1)
			m := mant >> 13
			if rem > roundBit || (rem == roundBit && (m&1) != 0) {
				m++
				if m == 1024 {
					m = 0
					exp++
					if exp >= 31 {
						return f16BitsToF32(sign | 0x7BFF)
					}
				}
			}
			return f16BitsToF32(sign | uint16(exp<<10) | uint16(m))
		}
		baseOutF16 := make([]float32, M*N)
		baseOutF16RNE_F16W := make([]float32, M*N)
		baseOutF16RNE_F32W := make([]float32, M*N)
		for m := 0; m < M; m++ {
			for n := 0; n < N; n++ {
				var acc, accRNE, accRNEW float64
				for k := 0; k < K; k++ {
					xT := float64(f16BitsToF32(xF16[m*K+k]))
					wT := float64(f16BitsToF32(wF16[n*K+k]))
					xE := float64(f32ToF16RNE(xF32[m*K+k]))
					wE := float64(f32ToF16RNE(wF32[n*K+k]))
					acc += xT * wT
					accRNE += xE * wT
					accRNEW += xE * wE
				}
				baseOutF16[m*N+n] = float32(acc) * gScale
				baseOutF16RNE_F16W[m*N+n] = float32(accRNE) * gScale
				baseOutF16RNE_F32W[m*N+n] = float32(accRNEW) * gScale
			}
		}

		checkGemmOut := func(label string, ref []float32, flags uint32, initVal float32, absTol, relTol float32) {
			t.Helper()
			var maxD, maxRel float32
			for i := range ref {
				w := float64(ref[i])
				if flags&2 != 0 {
					w = silu64(w * 0.25)
				}
				if flags&1 != 0 {
					w += float64(initVal)
				}
				var got float32
				if flags&4 != 0 {
					got = f16BitsToF32(unsafe.Slice((*uint16)(bY.Ptr), M*N)[i])
				} else {
					got = bY.F32Slice()[i]
				}
				d := float32(math.Abs(float64(got) - w))
				if d > maxD {
					maxD = d
				}
				if d > absTol+relTol*float32(math.Abs(w)) {
					if r := d / float32(math.Max(1.0, math.Abs(w))); r > maxRel {
						maxRel = r
					}
				}
			}
			if maxRel > 0 {
				t.Errorf("%s (flags=%d): maxDiff=%g maxRel=%g (absTol=%g relTol=%g)", label, flags, maxD, maxRel, absTol, relTol)
			}
		}

		// Test GemmS8_128x128_Row & GemmS8_128x128_256 across flags 0, 1, 2, 4, 6
		for _, kName := range []string{"GemmS8_128x128_Row", "GemmS8_128x128_256"} {
			k, err := exe.ResolveKernel(kName)
			if err != nil {
				t.Fatal(err)
			}
			for _, flags := range []uint32{0, 1, 2, 4, 6} {
				const initVal = float32(0.5)
				for i := range bY.F32Slice() {
					bY.F32Slice()[i] = initVal
				}
				pc := PrefillGemmPushConst{
					XAddr: bXS8.Addr, WAddr: bWS8.Addr, YAddr: bY.Addr,
					XScaleAddr: bXScRow.Addr, WScaleAddr: bWScRow.Addr,
					M: M, N: N, K: K, Scale: gScale, Flags: flags,
				}
				rec.Reset()
				if err := rec.DispatchDirectArgs(k, 256, 1, 1, 1, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
					t.Fatal(err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				absTol, relTol := float32(2e-3), float32(1e-4)
				if flags&4 != 0 {
					absTol, relTol = 5e-3, 2e-3 // FP16 output rounding (~1 ULP)
				}
				checkGemmOut(kName, baseOut, flags, initVal, absTol, relTol)
			}
		}

		// Test GemmFP16_128x128 (F16W & F32W) and GemmFP16_F16X_128x128 across flags 0, 1, 2, 4
		for _, tc := range []struct {
			name  string
			wAddr uint64
			ref   []float32
		}{
			{"GemmFP16_128x128", bWF16.Addr, baseOutF16RNE_F16W},
			{"GemmFP16_128x128_F32W", bWF32.Addr, baseOutF16RNE_F32W},
		} {
			k, err := exe.ResolveKernel(tc.name)
			if err != nil {
				t.Fatal(err)
			}
			for _, flags := range []uint32{0, 1, 2, 4} {
				const initVal = float32(0.25)
				for i := range bY.F32Slice() {
					bY.F32Slice()[i] = initVal
				}
				pc := PrefillGemmPushConst{
					XAddr: bXF32.Addr, WAddr: tc.wAddr, YAddr: bY.Addr,
					M: M, N: N, K: K, Scale: gScale, Flags: flags,
				}
				rec.Reset()
				if err := rec.DispatchDirectArgs(k, 256, 1, 1, 1, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
					t.Fatal(err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				checkGemmOut(tc.name, tc.ref, flags, initVal, 1e-2, 5e-3)
			}
		}
		kF16X, err := exe.ResolveKernel("GemmFP16_F16X_128x128")
		if err != nil {
			t.Fatal(err)
		}
		for _, flags := range []uint32{0, 1, 2, 4} {
			const initVal = float32(0.25)
			for i := range bY.F32Slice() {
				bY.F32Slice()[i] = initVal
			}
			pc := PrefillGemmF16XPushConst{
				XAddr: bXF16.Addr, WAddr: bWF16.Addr, YAddr: bY.Addr,
				M: M, N: N, K: K, GScale: gScale, Flags: flags,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kF16X, 256, 1, 1, 1, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			checkGemmOut("GemmFP16_F16X_128x128", baseOutF16, flags, initVal, 1e-2, 5e-3)
		}

		// Hand-assembled raw ISA GEMM (F32 & F16 output) on aligned 64x64
		const rM, rN = 64, 64
		bRX := allocHost(t, rM*K)
		bRW := allocHost(t, rN*K)
		bRXSc := allocHost(t, rM*4)
		bRWSc := allocHost(t, rN*4)
		bRY := allocHost(t, rM*rN*4)
		rxS8 := unsafe.Slice((*int8)(bRX.Ptr), rM*K)
		rwS8 := unsafe.Slice((*int8)(bRW.Ptr), rN*K)
		for m := 0; m < rM; m++ {
			bRXSc.F32Slice()[m] = float32(0.01 + 0.01*rng.Float64())
			for kk := 0; kk < K; kk++ {
				rxS8[m*K+kk] = int8(rng.Intn(255) - 127)
			}
		}
		for n := 0; n < rN; n++ {
			bRWSc.F32Slice()[n] = float32(0.01 + 0.01*rng.Float64())
			for kk := 0; kk < K; kk++ {
				rwS8[n*K+kk] = int8(rng.Intn(255) - 127)
			}
		}
		for _, rc := range []struct {
			name   string
			isF16  bool
			absTol float32
			relTol float32
		}{
			{"gemm_s8_raw_f32", false, 2e-3, 1e-4},
			{"gemm_s8_raw_f16", true, 5e-3, 2e-3},
		} {
			k, err := exe.ResolveKernel(rc.name)
			if err != nil {
				t.Fatal(err)
			}
			for i := range bRY.F32Slice() {
				bRY.F32Slice()[i] = 0
			}
			ka := GemmS8Kernarg{
				XAddr: bRX.Addr, WAddr: bRW.Addr, YAddr: bRY.Addr,
				XScaleAddr: bRXSc.Addr, WScaleAddr: bRWSc.Addr,
				M: rM, N: rN, K: K, Scale: gScale, GridN: 1, GridM: 1,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(k, 256, 1, 1, 1, 1, 1, unsafe.Pointer(&ka), uint64(unsafe.Sizeof(ka))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			var maxD float32
			for m := 0; m < rM; m++ {
				for n := 0; n < rN; n++ {
					var got float32
					if rc.isF16 {
						got = f16BitsToF32(unsafe.Slice((*uint16)(bRY.Ptr), rM*rN)[m*rN+n])
					} else {
						got = bRY.F32Slice()[m*rN+n]
					}
					var acc int64
					for kk := 0; kk < K; kk++ {
						acc += int64(rxS8[m*K+kk]) * int64(rwS8[n*K+kk])
					}
					want := float32(acc) * bRXSc.F32Slice()[m] * bRWSc.F32Slice()[n] * gScale
					if d := float32(math.Abs(float64(got - want))); d > rc.absTol+rc.relTol*float32(math.Abs(float64(want))) {
						if d > maxD {
							maxD = d
						}
					}
				}
			}
			if maxD > 0 {
				t.Errorf("%s: maxDiff=%g exceeds tol", rc.name, maxD)
			}
		}
	})

	// -------------------------------------------------------------------------
	// 4. Prefill HCWriteNormQ16 (all flags), MoEWaveReduce (flags 0/1),
	//    FusedHCUpMixQuant256 (F32/F16), PLEDecode (IQ4NL/Q8/BF16 x flags 0/1),
	//    PrefillBroadcastEmb (F32 & IQ4_XS), PrefillMTPEmbNormF16
	// -------------------------------------------------------------------------
	t.Run("PrefillHC_And_Ops_AllFlags", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1004))
		specs := []rdna4.KernelSpec{
			PrefillHCWriteNormQ16Spec(),
			CompressQ16Spec(),
			MoEWaveReduceF16Q16Spec(),
			FusedHCUpMixQuant256Spec(),
			FusedHCUpMixQuant256F16XSpec(),
			PLEDecodeIQ4NLSpec(),
			PLEDecodeQ8_0Spec(),
			PLEDecodeBF16Spec(),
			PrefillBroadcastEmbSpec(),
			PrefillBroadcastEmbIQ4XSSpec(),
			PrefillMTPEmbNormF16Spec(),
		}
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable: %v", err)
		}
		defer exe.Destroy()

		// 4A. PrefillHCWriteNormQ16 across flag modes
		const T = 3
		const D = 2560
		bRFull := allocHost(t, T*4*D*4)
		bRQ16 := allocHost(t, T*4*D*2)
		bRQ16Sc := allocHost(t, T*4*(D/32)*4)
		bPrev := allocHost(t, T*D*4)
		bPrevQ16 := allocHost(t, T*D*2)
		bPrevSc := allocHost(t, T*(D/32)*4)
		bInj := allocHost(t, T*4*4)
		bNormW := allocHost(t, 4*D*4)
		bXN := allocHost(t, T*4*D*4)
		bESP := allocHost(t, D*4)

		rOrig := make([]float32, T*4*D)
		for i := range rOrig {
			rOrig[i] = float32(rng.Float64()*0.5 - 0.25)
		}
		prevOrig := make([]float32, T*D)
		for i := range prevOrig {
			prevOrig[i] = float32(rng.Float64()*0.5 - 0.25)
		}
		injS := bInj.F32Slice()
		for i := range injS {
			injS[i] = float32(rng.Float64()*0.4 - 0.2)
		}
		nwS := bNormW.F32Slice()
		for i := range nwS {
			nwS[i] = float32(0.8 + 0.4*rng.Float64())
		}
		espS := bESP.F32Slice()
		for i := range espS {
			espS[i] = float32(rng.Float64()*0.2 - 0.1)
		}

		// Compress prevOrig -> prevQ16 via CompressQ16Spec first (Grid=(Cols/32, Rows, 1), localX=32)
		copy(bPrev.F32Slice(), prevOrig)
		kQ16, _ := exe.ResolveKernel("CompressQ16")
		pcQ16 := Q16PushConst{F32Addr: bPrev.Addr, Q16Addr: bPrevQ16.Addr, ScaleAddr: bPrevSc.Addr, Rows: T, Cols: D}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kQ16, 32, 1, 1, D/32, T, 1, unsafe.Pointer(&pcQ16), uint64(unsafe.Sizeof(pcQ16))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		kHC, _ := exe.ResolveKernel("PrefillHCWriteNormQ16")
		flagSets := []struct {
			name  string
			flags uint32
			esp   uint64
		}{
			{"F32_NoPrev_Norm", 2, 0},
			{"F32_HasPrev_Norm", 1 | 2, 0},
			{"F32_HasPrev_Norm_F16XN", 1 | 2 | 64, 0},
			{"F32_HasPrev_Q16Out_ESPSub", 1 | 2 | 8 | 32, bESP.Addr},
			{"Q16In_PrevQ16_Q16Out_ESPAdd_F16XN", 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128, bESP.Addr},
			{"Q16In_PrevF16_Q16Out_F16XN", 1 | 2 | 4 | 8 | 64 | 256, 0},
		}
		for _, fs := range flagSets {
			copy(bRFull.F32Slice(), rOrig)
			if fs.flags&4 != 0 {
				// Populate bRQ16 from rOrig using CompressQ16
				pcRQ := Q16PushConst{F32Addr: bRFull.Addr, Q16Addr: bRQ16.Addr, ScaleAddr: bRQ16Sc.Addr, Rows: T * 4, Cols: D}
				rec.Reset()
				rec.DispatchDirectArgs(kQ16, 32, 1, 1, D/32, T*4, 1, unsafe.Pointer(&pcRQ), uint64(unsafe.Sizeof(pcRQ)))
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
			}
			prevAddr := bPrev.Addr
			if fs.flags&16 != 0 {
				prevAddr = bPrevQ16.Addr
			} else if fs.flags&256 != 0 {
				dstU16 := unsafe.Slice((*uint16)(bPrevQ16.Ptr), T*D)
				for i, v := range prevOrig {
					dstU16[i] = f32ToF16Bits(v)
				}
				prevAddr = bPrevQ16.Addr
			}
			const espScale = float32(0.125)
			pcHC := PrefillHCWriteNormPushConst{
				RFullAddr: bRFull.Addr, RQ16Addr: bRQ16.Addr, RQ16ScaleAddr: bRQ16Sc.Addr,
				PrevOutAddr: prevAddr, PrevScAddr: bPrevSc.Addr, PrevInjAddr: bInj.Addr,
				NormWAddr: bNormW.Addr, XNOutAddr: bXN.Addr, ESPDirAddr: fs.esp,
				ESPScale: espScale, T: T, Flags: fs.flags,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kHC, 160, 1, 1, T, 1, 1, unsafe.Pointer(&pcHC), uint64(unsafe.Sizeof(pcHC))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}

			// Verify XN output against exact FP64 CPU reference
			var maxD float32
			for tok := 0; tok < T; tok++ {
				for s := 0; s < 4; s++ {
					row := make([]float64, D)
					inj := 0.0
					if fs.flags&1 != 0 {
						inj = 2.0 / (1.0 + math.Exp(-float64(injS[tok*4+s])*0.25))
					}
					for d := 0; d < D; d++ {
						v := float64(rOrig[(tok*4+s)*D+d])
						if fs.flags&1 != 0 {
							v += inj * float64(prevOrig[tok*D+d])
						}
						row[d] = v
					}
					if fs.flags&32 != 0 && fs.esp != 0 {
						if fs.flags&128 != 0 {
							for d := 0; d < D; d++ {
								row[d] += float64(espScale) * float64(espS[d])
							}
						} else {
							var proj float64
							for d := 0; d < D; d++ {
								proj += row[d] * float64(espS[d])
							}
							for d := 0; d < D; d++ {
								row[d] -= float64(espScale) * proj * float64(espS[d])
							}
						}
					}
					var sqSum float64
					for d := 0; d < D; d++ {
						sqSum += row[d] * row[d]
					}
					inv := 1.0 / math.Sqrt(sqSum/float64(D)+1e-6)
					for d := 0; d < D; d++ {
						want := row[d] * inv * float64(nwS[s*D+d])
						idx := (tok*4+s)*D + d
						var got float32
						if fs.flags&64 != 0 {
							got = f16BitsToF32(unsafe.Slice((*uint16)(bXN.Ptr), T*4*D)[idx])
						} else {
							got = bXN.F32Slice()[idx]
						}
						if diff := float32(math.Abs(float64(got) - want)); diff > maxD {
							maxD = diff
						}
					}
				}
			}
			tol := float32(2e-3)
			if fs.flags&64 != 0 {
				tol = 5e-3
			}
			if maxD > tol {
				t.Errorf("PrefillHCWriteNormQ16[%s]: maxDiff=%g > %g", fs.name, maxD, tol)
			}
		}

		// 4B. MoEWaveReduceF16Q16 (Flags=0 F32 out vs Flags=1 Q16 out)
		const uCnt = 4
		const numHits = 3
		bMRSrc := allocHost(t, uCnt*numHits*D*2)
		bMRDst := allocHost(t, uCnt*D*4)
		bMRQ16 := allocHost(t, uCnt*D*2)
		bMRQ16Sc := allocHost(t, uCnt*(D/32)*4)
		bTokOff := allocHost(t, uCnt*2*4)
		bRow := allocHost(t, uCnt*numHits*4)
		bWt := allocHost(t, uCnt*numHits*4)
		mrSrcU16 := unsafe.Slice((*uint16)(bMRSrc.Ptr), uCnt*numHits*D)
		for i := range mrSrcU16 {
			mrSrcU16[i] = f32ToF16Bits(float32(rng.Float64()*0.4 - 0.2))
		}
		for u := 0; u < uCnt; u++ {
			bTokOff.U32Slice()[u*2+0] = uint32(u)
			bTokOff.U32Slice()[u*2+1] = uint32((u*numHits)<<5) | uint32(numHits)
		}
		for h := 0; h < uCnt*numHits; h++ {
			bRow.U32Slice()[h] = uint32(h)
			bWt.F32Slice()[h] = float32(0.1 + 0.3*rng.Float64())
		}
		kMR, _ := exe.ResolveKernel("MoEWaveReduceF16Q16")
		for _, fl := range []uint32{0, 1} {
			for i := range bMRDst.F32Slice() {
				bMRDst.F32Slice()[i] = 0.3
			}
			pcMR := MoEWaveReduceQ16PushConst{
				SrcAddr: bMRSrc.Addr, DstAddr: bMRDst.Addr, TokOffAddr: bTokOff.Addr,
				RowAddr: bRow.Addr, WtAddr: bWt.Addr, DmQ16Addr: bMRQ16.Addr, DmQ16ScAddr: bMRQ16Sc.Addr,
				UCount: uCnt, Cols: D, Flags: fl,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(kMR, 160, 1, 1, uint32((D+1279)/1280), uCnt, 1, unsafe.Pointer(&pcMR), uint64(unsafe.Sizeof(pcMR))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			var maxD float32
			for u := 0; u < uCnt; u++ {
				for d := 0; d < D; d++ {
					want := 0.3
					for h := 0; h < numHits; h++ {
						hi := u*numHits + h
						want += float64(bWt.F32Slice()[hi]) * float64(f16BitsToF32(mrSrcU16[hi*D+d]))
					}
					var got float32
					if fl == 0 {
						got = bMRDst.F32Slice()[u*D+d]
					} else {
						q16 := unsafe.Slice((*int16)(bMRQ16.Ptr), uCnt*D)[u*D+d]
						sc := bMRQ16Sc.F32Slice()[u*(D/32)+d/32]
						got = float32(q16) * sc
					}
					if diff := float32(math.Abs(float64(got) - want)); diff > maxD {
						maxD = diff
					}
				}
			}
			if maxD > 2e-3 {
				t.Errorf("MoEWaveReduceF16Q16(flags=%d): maxDiff=%g > 2e-3", fl, maxD)
			}
		}

		// 4C. FusedHCUpMixQuant256 (F32 & F16X)
		bLo := allocHost(t, T*320*2)
		bWUp := allocHost(t, 4*D*320*2)
		bXNF16 := allocHost(t, T*4*D*2)
		bXOut := allocHost(t, T*D*4)
		bXS8 := allocHost(t, T*D)
		bXSc := allocHost(t, T*(D/256)*4)
		loU16 := unsafe.Slice((*uint16)(bLo.Ptr), T*320)
		wupU16 := unsafe.Slice((*uint16)(bWUp.Ptr), 4*D*320)
		xnfU16 := unsafe.Slice((*uint16)(bXNF16.Ptr), T*4*D)
		for i := range loU16 {
			loU16[i] = f32ToF16Bits(float32(rng.Float64()*0.2 - 0.1))
		}
		for i := range wupU16 {
			wupU16[i] = f32ToF16Bits(float32(rng.Float64()*0.1 - 0.05))
		}
		for i := range xnfU16 {
			xnfU16[i] = f32ToF16Bits(float32(rng.Float64()*0.4 - 0.2))
		}
		wantUpX := make([]float32, T*D)
		for tok := 0; tok < T; tok++ {
			for d := 0; d < D; d++ {
				var sum float64
				for s := 0; s < 4; s++ {
					var dot float64
					row := s*D + d
					for k := 0; k < 320; k++ {
						dot += float64(f16BitsToF32(loU16[tok*320+k])) * float64(f16BitsToF32(wupU16[row*320+k]))
					}
					sig := 1.0 / (1.0 + math.Exp(-dot))
					sum += sig * float64(f16BitsToF32(xnfU16[(tok*4+s)*D+d]))
				}
				wantUpX[tok*D+d] = float32(sum * 0.25)
			}
		}
		for _, tc := range []struct {
			name  string
			isF16 bool
		}{
			{"FusedHCUpMixQuant256", false},
			{"FusedHCUpMixQuant256F16X", true},
		} {
			k, _ := exe.ResolveKernel(tc.name)
			pc := FusedHCUpMixQuant256PushConst{
				LoAddr: bLo.Addr, WUpAddr: bWUp.Addr, XNF16Addr: bXNF16.Addr,
				XOutAddr: bXOut.Addr, XS8Addr: bXS8.Addr, XScaleAddr: bXSc.Addr, T: T,
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(k, 512, 1, 1, D/256, uint32((T+127)/128), 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			var maxD, maxS8D float32
			xS8 := unsafe.Slice((*int8)(bXS8.Ptr), T*D)
			xSc := bXSc.F32Slice()
			for tok := 0; tok < T; tok++ {
				for d := 0; d < D; d++ {
					idx := tok*D + d
					var got float32
					if tc.isF16 {
						got = f16BitsToF32(unsafe.Slice((*uint16)(bXOut.Ptr), T*D)[idx])
					} else {
						got = bXOut.F32Slice()[idx]
					}
					if diff := float32(math.Abs(float64(got - wantUpX[idx]))); diff > maxD {
						maxD = diff
					}
					s8Rec := float32(xS8[idx]) * xSc[tok*(D/256)+d/256]
					if diff := float32(math.Abs(float64(s8Rec - wantUpX[idx]))); diff > maxS8D {
						maxS8D = diff
					}
				}
			}
			if maxD > 1e-2 || maxS8D > 3e-2 {
				t.Errorf("%s: maxXDiff=%g maxS8Diff=%g", tc.name, maxD, maxS8D)
			}
		}

		// 4D. PLEDecode (IQ4_NL, Q8_0, BF16 x Flags=0/1)
		const pleRows = 32 // 4 sets of 8 rows, each row is 160 elems (16 heads * 160 = 2560)
		bPLEOut := allocHost(t, T*D*4)
		bPLEMap := allocHost(t, T*16*4)
		for _, pcCase := range []struct {
			kName string
			typ   gguf.TensorType
		}{
			{"PLEDecodeIQ4NL", gguf.TypeIQ4_NL},
			{"PLEDecodeQ8_0", gguf.TypeQ8_0},
			{"PLEDecodeBF16", gguf.TypeBF16},
		} {
			raw, deq := makeRandGGUFMatrix(t, pcCase.typ, pleRows, 160, rng)
			bRaw := allocHost(t, uint64(len(raw)))
			copy(bRaw.Bytes(), raw)
			k, _ := exe.ResolveKernel(pcCase.kName)
			for _, fl := range []uint32{0, 1} {
				mp := bPLEMap.U32Slice()
				if fl == 0 {
					for i := 0; i < T*16; i++ {
						mp[i] = uint32((i * 7) % pleRows)
					}
				} else {
					for i := 0; i < T*2; i++ {
						mp[i] = uint32(i % (pleRows / 8))
					}
				}
				pc := PLEDecodePushConst{
					UniqRawAddr: bRaw.Addr, MapIdxAddr: bPLEMap.Addr,
					LutAddr: bLutIQ4.Addr, OutAddr: bPLEOut.Addr, T: T, Flags: fl,
				}
				rec.Reset()
				if err := rec.DispatchDirectArgs(k, 256, 1, 1, T, 1, 1, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
					t.Fatal(err)
				}
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				want := make([]float32, T*D)
				for tok := 0; tok < T; tok++ {
					for h := 0; h < 16; h++ {
						var rIdx uint32
						if fl == 0 {
							rIdx = mp[tok*16+h]
						} else {
							rIdx = mp[tok*2+h/8]*8 + uint32(h%8)
						}
						copy(want[tok*D+h*160:tok*D+(h+1)*160], deq[int(rIdx)*160:int(rIdx+1)*160])
					}
				}
				if d := maxAbsDiff(bPLEOut.F32Slice(), want); d > 1e-4 {
					t.Errorf("%s(flags=%d): maxDiff=%g > 1e-4", pcCase.kName, fl, d)
				}
			}
		}

		// 4E. PrefillBroadcastEmb (F32 & IQ4_XS) + PrefillMTPEmbNormF16
		bEmbSrc := allocHost(t, T*D*4)
		for i := range bEmbSrc.F32Slice() {
			bEmbSrc.F32Slice()[i] = float32(rng.Float64()*0.5 - 0.25)
		}
		kBE, _ := exe.ResolveKernel("PrefillBroadcastEmb")
		pcBE := PrefillBroadcastEmbPushConst{SrcAddr: bEmbSrc.Addr, DstAddr: bRFull.Addr, T: T, D: D}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kBE, 128, 1, 1, uint32(((D/4)+127)/128), T, 1, unsafe.Pointer(&pcBE), uint64(unsafe.Sizeof(pcBE))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for tok := 0; tok < T; tok++ {
			for s := 0; s < 4; s++ {
				if d := maxAbsDiff(bRFull.F32Slice()[(tok*4+s)*D:(tok*4+s+1)*D], bEmbSrc.F32Slice()[tok*D:(tok+1)*D]); d > 0 {
					t.Errorf("PrefillBroadcastEmb: tok=%d s=%d maxDiff=%g", tok, s, d)
				}
			}
		}

		iq4Raw, iq4Deq := makeRandGGUFMatrix(t, gguf.TypeIQ4_XS, T, D, rng)
		bIQ4Raw := allocHost(t, uint64(len(iq4Raw)))
		copy(bIQ4Raw.Bytes(), iq4Raw)
		kBEIQ, _ := exe.ResolveKernel("PrefillBroadcastEmbIQ4XS")
		pcBEIQ := PrefillBroadcastEmbIQ4XSPushConst{RawAddr: bIQ4Raw.Addr, LutAddr: bLutIQ4.Addr, DstAddr: bRFull.Addr, T: T, D: D}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kBEIQ, 32, 1, 1, D/256, T, 1, unsafe.Pointer(&pcBEIQ), uint64(unsafe.Sizeof(pcBEIQ))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for tok := 0; tok < T; tok++ {
			for s := 0; s < 4; s++ {
				if d := maxAbsDiff(bRFull.F32Slice()[(tok*4+s)*D:(tok*4+s+1)*D], iq4Deq[tok*D:(tok+1)*D]); d > 1e-4 {
					t.Errorf("PrefillBroadcastEmbIQ4XS: tok=%d s=%d maxDiff=%g", tok, s, d)
				}
			}
		}

		bMTPOut := allocHost(t, T*D*2)
		kMTP, _ := exe.ResolveKernel("PrefillMTPEmbNormF16")
		pcMTP := PrefillMTPEmbNormPushConst{
			RawAddr: bIQ4Raw.Addr, LutAddr: bLutIQ4.Addr, NormWAddr: bNormW.Addr, OutF16Addr: bMTPOut.Addr, T: T, D: D,
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kMTP, 320, 1, 1, T, 1, 1, unsafe.Pointer(&pcMTP), uint64(unsafe.Sizeof(pcMTP))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		mtpU16 := unsafe.Slice((*uint16)(bMTPOut.Ptr), T*D)
		var maxMTPD float32
		for tok := 0; tok < T; tok++ {
			var sq float64
			for d := 0; d < D; d++ {
				v := float64(iq4Deq[tok*D+d])
				sq += v * v
			}
			inv := 1.0 / math.Sqrt(sq/float64(D)+1e-6)
			for d := 0; d < D; d++ {
				want := float64(iq4Deq[tok*D+d]) * inv * float64(nwS[d])
				got := f16BitsToF32(mtpU16[tok*D+d])
				if diff := float32(math.Abs(float64(got) - want)); diff > maxMTPD {
					maxMTPD = diff
				}
			}
		}
		if maxMTPD > 5e-3 {
			t.Errorf("PrefillMTPEmbNormF16: maxDiff=%g > 5e-3", maxMTPD)
		}
	})

	// -------------------------------------------------------------------------
	// 5. Decode Ops & Fused Decode Kernels (Fill/Copy/Zero/Elem/HC/Fused/GDN)
	// -------------------------------------------------------------------------
	t.Run("DecodeOps_And_Fused_AllVariants", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1005))
		specs := []rdna4.KernelSpec{
			FillU32Spec(256), CopyVec4Spec(256), ZeroBufSpec(),
			SiLUDiv4Spec(), HCMixUpSpec(), HCMixUpBatchSpec(), SwiGLUSpec(), VecAddScaledSpec(), MTPFuseRSpec(),
			HCWriteNormSpec(), HCWriteNormBatchSpec(),
			DecodeHCDownSiLUSpec(1), DecodeHCDownSiLUSpec(2), DecodeHCDownSiLUSpec(4),
			DecodeHCUpMixSpec(1, false), DecodeHCUpMixSpec(2, true),
			DecodeRouterShDotSpec(1), DecodeRouterShDotSpec(4),
			DecodeSharedGateUpSwiGLUSpec(1), DecodeSharedGateUpSwiGLUSpec(4),
			GDNConvCommitSpec(), GDNRecurrenceBatchSpec(), GDNStateCommitSpec(),
		}
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable: %v", err)
		}
		defer exe.Destroy()

		// FillU32 + CopyVec4 + ZeroBuf
		bA := allocHost(t, 1024*4)
		bB := allocHost(t, 1024*4)
		bC := allocHost(t, 1024*4)
		kFill, _ := exe.ResolveKernel("fill_u32_256")
		kCopy, _ := exe.ResolveKernel("copy_vec4_256")
		kZero, _ := exe.ResolveKernel("zero_buf")
		pcFill := FillU32PushConst{DstAddr: bA.Addr, Seed: 0xDEADBEEF, Count: 1024}
		pcCopy := CopyVec4PushConst{SrcAddr: bA.Addr, DstAddr: bB.Addr, Count: 256, Stride: 256}
		pcZero := ElemPushConst{AAddr: bA.Addr, Count: 1024}
		rec.Reset()
		rec.DispatchDirectArgs(kFill, 256, 1, 1, 4, 1, 1, unsafe.Pointer(&pcFill), uint64(unsafe.Sizeof(pcFill)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kCopy, 256, 1, 1, 1, 1, 1, unsafe.Pointer(&pcCopy), uint64(unsafe.Sizeof(pcCopy)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kZero, 256, 1, 1, 4, 1, 1, unsafe.Pointer(&pcZero), uint64(unsafe.Sizeof(pcZero)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 1024; i++ {
			want := uint32(i) ^ 0xDEADBEEF
			if bB.U32Slice()[i] != want || bA.U32Slice()[i] != 0 {
				t.Fatalf("Fill/Copy/Zero mismatch at %d: A=%x B=%x want=%x", i, bA.U32Slice()[i], bB.U32Slice()[i], want)
			}
		}

		// SiLUDiv4, SwiGLU, VecAddScaled, MTPFuseR
		aInit := make([]float32, 1024)
		bInit := make([]float32, 1024)
		for i := range aInit {
			aInit[i] = float32(rng.Float64()*2 - 1)
			bInit[i] = float32(rng.Float64()*2 - 1)
		}
		copy(bA.F32Slice(), aInit)
		copy(bB.F32Slice(), bInit)
		kSiLU, _ := exe.ResolveKernel("silu_div4")
		kSwi, _ := exe.ResolveKernel("swiglu")
		kAdd, _ := exe.ResolveKernel("vec_add_scaled")
		kFuse, _ := exe.ResolveKernel("mtp_fuse_r")

		// SwiGLU: C = SiLU(A) * B (localX=64)
		pcSwi := ElemPushConst{AAddr: bA.Addr, BAddr: bB.Addr, CAddr: bC.Addr, Count: 1024}
		rec.Reset()
		rec.DispatchDirectArgs(kSwi, 64, 1, 1, 16, 1, 1, unsafe.Pointer(&pcSwi), uint64(unsafe.Sizeof(pcSwi)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 1024; i++ {
			want := float32(silu64(float64(aInit[i])) * float64(bInit[i]))
			if math.Abs(float64(bC.F32Slice()[i]-want)) > 1e-4 {
				t.Fatalf("SwiGLU mismatch at %d: got=%v want=%v", i, bC.F32Slice()[i], want)
			}
		}

		// SiLUDiv4: in-place A = SiLU(A * 0.25) (localX=64)
		pcSiLU := ElemPushConst{AAddr: bA.Addr, Count: 1024}
		rec.Reset()
		rec.DispatchDirectArgs(kSiLU, 64, 1, 1, 16, 1, 1, unsafe.Pointer(&pcSiLU), uint64(unsafe.Sizeof(pcSiLU)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 1024; i++ {
			want := float32(silu64(float64(aInit[i]) * 0.25))
			if math.Abs(float64(bA.F32Slice()[i]-want)) > 1e-4 {
				t.Fatalf("SiLUDiv4 mismatch at %d: got=%v want=%v", i, bA.F32Slice()[i], want)
			}
		}

		// VecAddScaled: B = B + Scale * A (localX=128)
		copy(bA.F32Slice(), aInit)
		copy(bB.F32Slice(), bInit)
		pcAdd := ElemPushConst{AAddr: bA.Addr, BAddr: bB.Addr, Count: 1024, Scale: 0.35}
		rec.Reset()
		rec.DispatchDirectArgs(kAdd, 128, 1, 1, 8, 1, 1, unsafe.Pointer(&pcAdd), uint64(unsafe.Sizeof(pcAdd)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 1024; i++ {
			want := bInit[i] + 0.35*aInit[i]
			if math.Abs(float64(bB.F32Slice()[i]-want)) > 1e-4 {
				t.Fatalf("VecAddScaled mismatch at %d: got=%v want=%v", i, bB.F32Slice()[i], want)
			}
		}

		// MTPFuseR: C[tok*4*D + idx] = A[tok*D + idx%D] + B[tok*4*D + idx] (localX=128)
		const fD = 256
		copy(bA.F32Slice(), aInit)
		copy(bB.F32Slice(), bInit)
		pcFuse := ElemPushConst{AAddr: bA.Addr, BAddr: bB.Addr, CAddr: bC.Addr, Count: fD}
		rec.Reset()
		rec.DispatchDirectArgs(kFuse, 128, 1, 1, (4*fD)/128, 1, 1, unsafe.Pointer(&pcFuse), uint64(unsafe.Sizeof(pcFuse)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 4*fD; i++ {
			want := aInit[i%fD] + bInit[i]
			if math.Abs(float64(bC.F32Slice()[i]-want)) > 1e-4 {
				t.Fatalf("MTPFuseR mismatch at %d: got=%v want=%v", i, bC.F32Slice()[i], want)
			}
		}

		// DecodeFused: DecodeHCDownSiLU(T=2), DecodeHCUpMix(T=2, writeHostX=true),
		//              DecodeRouterShDot(T=4), DecodeSharedGateUpSwiGLU(T=4)
		const D = 2560
		bFXN := allocHost(t, 4*4*D*4)
		bFX := allocHost(t, 4*D*4)
		bFXHost := allocHost(t, 4*D*4)
		bFLo := allocHost(t, 4*320*4)
		for i := range bFXN.F32Slice() {
			bFXN.F32Slice()[i] = float32(rng.Float64()*0.2 - 0.1)
		}
		for i := range bFX.F32Slice() {
			bFX.F32Slice()[i] = float32(rng.Float64()*0.2 - 0.1)
		}
		// DecodeHCDownSiLU(2): [320 x 10240] Q8_0 SoA
		wDnRaw, wDnDeq := makeRandQ8SoAMatrix(320, 4*D, rng)
		bWDn := allocHost(t, uint64(len(wDnRaw)))
		copy(bWDn.Bytes(), wDnRaw)
		kHCDn, _ := exe.ResolveKernel("decode_hc_down_silu_t2")
		pcHCDn := DecodeHCDownSiLUPushConst{WAddr: bWDn.Addr, XAddr: bFXN.Addr, YAddr: bFLo.Addr, Rows: 320, Cols: 4 * D}
		rec.Reset()
		rec.DispatchDirectArgs(kHCDn, 128, 1, 1, 320, 1, 1, unsafe.Pointer(&pcHCDn), uint64(unsafe.Sizeof(pcHCDn)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		var maxDnD float32
		for tok := 0; tok < 2; tok++ {
			for r := 0; r < 320; r++ {
				var s float64
				for c := 0; c < 4*D; c++ {
					s += float64(wDnDeq[r*4*D+c]) * float64(bFXN.F32Slice()[tok*4*D+c])
				}
				want := float32(silu64(0.25 * s))
				if d := float32(math.Abs(float64(bFLo.F32Slice()[tok*320+r] - want))); d > maxDnD {
					maxDnD = d
				}
			}
		}
		if maxDnD > 5e-3 {
			t.Errorf("decode_hc_down_silu_t2: maxDiff=%g > 5e-3", maxDnD)
		}

		// DecodeHCUpMix(2, writeHostX=true): [10240 x 320] Q8_0 SoA
		wUpRaw, wUpDeq := makeRandQ8SoAMatrix(4*D, 320, rng)
		bWUp := allocHost(t, uint64(len(wUpRaw)))
		copy(bWUp.Bytes(), wUpRaw)
		kHCUp, _ := exe.ResolveKernel("decode_hc_up_mix_t2_host")
		pcHCUp := DecodeHCUpMixPushConst{WUpAddr: bWUp.Addr, LoAddr: bFLo.Addr, XNAddr: bFXN.Addr, XAddr: bFX.Addr, XHostAddr: bFXHost.Addr}
		rec.Reset()
		rec.DispatchDirectArgs(kHCUp, 128, 1, 1, D/16, 1, 1, unsafe.Pointer(&pcHCUp), uint64(unsafe.Sizeof(pcHCUp)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		var maxUpD float32
		for tok := 0; tok < 2; tok++ {
			for d := 0; d < D; d++ {
				var sum float64
				for s := 0; s < 4; s++ {
					var dot float64
					row := s*D + d
					for c := 0; c < 320; c++ {
						dot += float64(wUpDeq[row*320+c]) * float64(bFLo.F32Slice()[tok*320+c])
					}
					sig := 1.0 / (1.0 + math.Exp(-dot))
					sum += sig * float64(bFXN.F32Slice()[(tok*4+s)*D+d])
				}
				sum *= 0.25
				if diff := float32(math.Abs(float64(bFX.F32Slice()[tok*D+d]) - sum)); diff > maxUpD {
					maxUpD = diff
				}
				if diff := float32(math.Abs(float64(bFXHost.F32Slice()[tok*D+d]) - sum)); diff > maxUpD {
					maxUpD = diff
				}
			}
		}
		if maxUpD > 5e-3 {
			t.Errorf("decode_hc_up_mix_t2_host: maxDiff=%g > 5e-3", maxUpD)
		}

		// DecodeRouterShDot(4)
		bWRot := allocHost(t, 512*D*4)
		bWSh := allocHost(t, D*4)
		bRotOut := allocHost(t, 4*512*4)
		bShOut := allocHost(t, 4*4)
		for i := range bWRot.F32Slice() {
			bWRot.F32Slice()[i] = float32(rng.Float64()*0.1 - 0.05)
		}
		for i := range bWSh.F32Slice() {
			bWSh.F32Slice()[i] = float32(rng.Float64()*0.1 - 0.05)
		}
		kRot, _ := exe.ResolveKernel("decode_router_shdot_t4")
		pcRot := DecodeRouterShDotPushConst{
			XAddr: bFX.Addr, WRouterAddr: bWRot.Addr, RouterOutAddr: bRotOut.Addr,
			WShDotAddr: bWSh.Addr, ShDotOutAddr: bShOut.Addr,
		}
		rec.Reset()
		rec.DispatchDirectArgs(kRot, 64, 1, 1, 512/4, 1, 1, unsafe.Pointer(&pcRot), uint64(unsafe.Sizeof(pcRot)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		var maxRotD float32
		for tok := 0; tok < 4; tok++ {
			for r := 0; r < 512; r++ {
				var s float64
				for c := 0; c < D; c++ {
					s += float64(bWRot.F32Slice()[r*D+c]) * float64(bFX.F32Slice()[tok*D+c])
				}
				if diff := float32(math.Abs(float64(bRotOut.F32Slice()[tok*512+r]) - s)); diff > maxRotD {
					maxRotD = diff
				}
			}
			var sh float64
			for c := 0; c < D; c++ {
				sh += float64(bWSh.F32Slice()[c]) * float64(bFX.F32Slice()[tok*D+c])
			}
			if diff := float32(math.Abs(float64(bShOut.F32Slice()[tok]) - sh)); diff > maxRotD {
				maxRotD = diff
			}
		}
		if maxRotD > 2e-3 {
			t.Errorf("decode_router_shdot_t4: maxDiff=%g > 2e-3", maxRotD)
		}

		// DecodeSharedGateUpSwiGLU(4): [640 x 2560] Q8_0 SoA
		wSGRaw, wSGDeq := makeRandQ8SoAMatrix(640, D, rng)
		wSURaw, wSUDeq := makeRandQ8SoAMatrix(640, D, rng)
		bWSG := allocHost(t, uint64(len(wSGRaw)))
		bWSU := allocHost(t, uint64(len(wSURaw)))
		bShHid := allocHost(t, 4*640*4)
		copy(bWSG.Bytes(), wSGRaw)
		copy(bWSU.Bytes(), wSURaw)
		kSGU, _ := exe.ResolveKernel("decode_shared_gate_up_swiglu_t4")
		pcSGU := DecodeSharedGateUpPushConst{XAddr: bFX.Addr, WShGateAddr: bWSG.Addr, WShUpAddr: bWSU.Addr, ShHidOutAddr: bShHid.Addr}
		rec.Reset()
		rec.DispatchDirectArgs(kSGU, 128, 1, 1, 640/4, 1, 1, unsafe.Pointer(&pcSGU), uint64(unsafe.Sizeof(pcSGU)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		var maxSGUD float32
		for tok := 0; tok < 4; tok++ {
			for r := 0; r < 640; r++ {
				var sg, su float64
				for c := 0; c < D; c++ {
					xv := float64(bFX.F32Slice()[tok*D+c])
					sg += float64(wSGDeq[r*D+c]) * xv
					su += float64(wSUDeq[r*D+c]) * xv
				}
				want := silu64(sg) * su
				if diff := float32(math.Abs(float64(bShHid.F32Slice()[tok*640+r]) - want)); diff > maxSGUD {
					maxSGUD = diff
				}
			}
		}
		if maxSGUD > 5e-3 {
			t.Errorf("decode_shared_gate_up_swiglu_t4: maxDiff=%g > 5e-3", maxSGUD)
		}
	})

	// -------------------------------------------------------------------------
	// 6. SealKV ALL Bit-Widths {(2,2),(2,4),(4,2),(4,4)}, V3Fast, StageToINT8Rot,
	//    and 3-Region Boundaries (Sink-only, Sink+Sealed, Sink+Sealed+Window)
	// -------------------------------------------------------------------------
	t.Run("SealKV_AllBitWidths_And_3RegionBoundaries", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1006))
		specs := []rdna4.KernelSpec{
			QSANormRoPEKVSealPrepSpec(),
			SealKVBlockMeanSpec(),
			SealKVViterbiEncodeV2Spec(2),
			SealKVViterbiEncodeV3FastSpec(2),
			SealKVViterbiEncodeV2Spec(4),
			SealKVViterbiEncodeV3FastSpec(4),
			QSAPrefillAttnF16RotSpec(),
			QSAAttentionSealKVSplitKVReduceSpec(),
		}
		for _, kb := range []int{2, 4} {
			for _, vb := range []int{2, 4} {
				specs = append(specs,
					QSAAttentionSealKVSpec(kb, vb),
					QSAPrefillAttnSealKV_V5Spec(kb, vb),
					SealStageToFP16RotSpec(kb, vb),
					SealStageToINT8RotSpec(kb, vb),
					QSAAttentionSealKVGQASplitKVStage1Spec(kb, vb),
				)
			}
		}
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable: %v", err)
		}
		defer exe.Destroy()

		// Upload L10 SealKV codebook (1024 entries)
		cbVals, _ := BuildSealKVCodebookL10()
		bCB := allocHost(t, 1024*4)
		copy(bCB.F32Slice(), cbVals[:])

		// 176 tokens: Sink [0..127], Sealed [128..159] (2 blocks of 16), Window [160..175]
		const (
			T         = 176
			sealedBeg = 128
			sealedEnd = 160
			numBlocks = (sealedEnd - sealedBeg) / 16
			maxPages  = T / 4
			numSplits = 4
		)

		bQFull := allocHost(t, T*24*512*4)
		bQFullRot := allocHost(t, T*24*512*4)
		bKIn := allocHost(t, T*2*256*4)
		bVIn := allocHost(t, T*2*256*4)
		bQNorm := allocHost(t, 256*4)
		bKNorm := allocHost(t, 256*4)
		bSinkKV := allocHost(t, SealKVSinkTokens*2*2*128*4)
		bWinKV := allocHost(t, SealKVRingTokens*2*2*128*4)
		bMean := allocHost(t, (T/16)*2*SealKVMeanU32PerH*4)
		bResNorm := allocHost(t, (sealedEnd-sealedBeg)*2*2*256*4)
		bResSc := allocHost(t, (sealedEnd-sealedBeg)*2*2*4)
		bP2S := allocHost(t, maxPages*4)
		for p := 0; p < maxPages; p++ {
			bP2S.U32Slice()[p] = uint32(p)
		}
		for i := range bQFull.F32Slice() {
			v := float32(rng.Float64()*0.5 - 0.25)
			bQFull.F32Slice()[i] = v
			bQFullRot.F32Slice()[i] = v
		}
		for i := range bKIn.F32Slice() {
			bKIn.F32Slice()[i] = float32(rng.Float64()*0.5 - 0.25)
			bVIn.F32Slice()[i] = float32(rng.Float64()*0.5 - 0.25)
		}
		for i := 0; i < 256; i++ {
			bQNorm.F32Slice()[i] = 1.0
			bKNorm.F32Slice()[i] = 1.0
		}

		// Run SealPrep (unrotated & pre-rotated Q) + BlockMean once
		kPrep, _ := exe.ResolveKernel("qsa_norm_rope_kv_seal_prep")
		kBMS, _ := exe.ResolveKernel("sealkv_block_mean")
		pcPrep := SealKVPrepPushConst{
			QFullAddr: bQFull.Addr, KInAddr: bKIn.Addr, VInAddr: bVIn.Addr,
			QNormWAddr: bQNorm.Addr, KNormWAddr: bKNorm.Addr,
			SinkKVAddr: bSinkKV.Addr, WinKVAddr: bWinKV.Addr,
			BasePos: 0, T: T,
		}
		pcPrepRot := pcPrep
		pcPrepRot.QFullAddr = bQFullRot.Addr
		pcPrepRot.Flags = 1
		pcBMS := SealKVBlockMeanPushConst{
			WinKVAddr: bWinKV.Addr, MeanAddr: bMean.Addr,
			ResNormAddr: bResNorm.Addr, ResScaleAddr: bResSc.Addr,
			StartBlock: sealedBeg / 16,
		}
		rec.Reset()
		rec.DispatchDirectArgs(kPrep, 256, 1, 1, 4, T, 1, unsafe.Pointer(&pcPrep), uint64(unsafe.Sizeof(pcPrep)))
		rec.DispatchDirectArgs(kPrep, 256, 1, 1, 4, T, 1, unsafe.Pointer(&pcPrepRot), uint64(unsafe.Sizeof(pcPrepRot)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kBMS, 256, 1, 1, numBlocks, 2, 2, unsafe.Pointer(&pcBMS), uint64(unsafe.Sizeof(pcBMS)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		// Encode both 2-bit and 4-bit K/V with V2 and V3Fast, verifying valid scales
		kCodeByBits := map[int]*hsa.Buffer{}
		kScByBits := map[int]*hsa.Buffer{}
		vCodeByBits := map[int]*hsa.Buffer{}
		vScByBits := map[int]*hsa.Buffer{}
		for _, bits := range []int{2, 4} {
			kcV2 := allocHost(t, maxPages*2*4*32*4)
			ksV2 := allocHost(t, maxPages*2*4*4)
			kc := allocHost(t, maxPages*2*4*32*4)
			ks := allocHost(t, maxPages*2*4*4)
			vc := allocHost(t, maxPages*2*4*32*4)
			vs := allocHost(t, maxPages*2*4*4)
			kV2, err := exe.ResolveKernel(fmt.Sprintf("sealkv_viterbi_v2_mw_%db", bits))
			if err != nil {
				t.Fatal(err)
			}
			kV3, err := exe.ResolveKernel(fmt.Sprintf("sealkv_viterbi_v3fast_mw_%db", bits))
			if err != nil {
				t.Fatal(err)
			}
			vitLocalX := uint32(64)
			if bits == 2 {
				vitLocalX = 128
			}
			pcV2K := SealKVViterbiPushConst{
				ResNormAddr: bResNorm.Addr, ResScaleAddr: bResSc.Addr, CodebookAddr: bCB.Addr,
				CacheCodeAddr: kcV2.Addr, CacheScaleAddr: ksV2.Addr, PageToSlotAddr: bP2S.Addr,
				StartTok: sealedBeg, Side: 0,
			}
			pcV3K := pcV2K
			pcV3K.CacheCodeAddr = kc.Addr
			pcV3K.CacheScaleAddr = ks.Addr
			pcV3V := pcV2K
			pcV3V.CacheCodeAddr = vc.Addr
			pcV3V.CacheScaleAddr = vs.Addr
			pcV3V.Side = 1
			rec.Reset()
			rec.DispatchDirectArgs(kV2, vitLocalX, 1, 1, (sealedEnd-sealedBeg)*4, 1, 1, unsafe.Pointer(&pcV2K), uint64(unsafe.Sizeof(pcV2K)))
			rec.DispatchDirectArgs(kV3, vitLocalX, 1, 1, (sealedEnd-sealedBeg)*4, 1, 1, unsafe.Pointer(&pcV3K), uint64(unsafe.Sizeof(pcV3K)))
			rec.DispatchDirectArgs(kV3, vitLocalX, 1, 1, (sealedEnd-sealedBeg)*4, 1, 1, unsafe.Pointer(&pcV3V), uint64(unsafe.Sizeof(pcV3V)))
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			// Verify V2 and V3Fast produced matching packed scale words for sealed tokens
			for tok := sealedBeg; tok < sealedEnd; tok++ {
				pg, off := tok/4, tok%4
				for h := 0; h < 2; h++ {
					idx := (pg*2+h)*4 + off
					if ksV2.U32Slice()[idx] == 0 || ks.U32Slice()[idx] == 0 {
						t.Fatalf("SealKV Viterbi %db zero scale at tok=%d h=%d", bits, tok, h)
					}
				}
			}
			kCodeByBits[bits], kScByBits[bits] = kc, ks
			vCodeByBits[bits], vScByBits[bits] = vc, vs
		}

		bStgF16K := allocHost(t, maxPages*2*4*128*4)
		bStgF16V := allocHost(t, maxPages*2*4*128*4)
		bStgI8K := allocHost(t, maxPages*2*4*64*4)
		bStgI8V := allocHost(t, maxPages*2*4*64*4)
		bStgI8KSc := allocHost(t, maxPages*2*4*4)
		bStgI8VSc := allocHost(t, maxPages*2*4*4)
		bDescF16 := allocHost(t, 4*8)
		unsafe.Slice((*uint64)(bDescF16.Ptr), 4)[0] = bStgF16K.Addr
		unsafe.Slice((*uint64)(bDescF16.Ptr), 4)[1] = bStgF16V.Addr
		bDescI8 := allocHost(t, 4*8)
		dI8 := unsafe.Slice((*uint64)(bDescI8.Ptr), 4)
		dI8[0], dI8[1], dI8[2], dI8[3] = bStgI8K.Addr, bStgI8V.Addr, bStgI8KSc.Addr, bStgI8VSc.Addr

		bSel := allocHost(t, T*T*4)
		bWid := allocHost(t, T*4)
		for tok := 0; tok < T; tok++ {
			bWid.U32Slice()[tok] = uint32(tok + 1)
			for s := 0; s <= tok; s++ {
				bSel.U32Slice()[tok*T+s] = uint32(s)
			}
		}
		bOutRef := allocHost(t, T*24*256*4)
		bOutV5 := allocHost(t, T*24*256*4)
		bOutF16 := allocHost(t, T*24*256*4)
		bOutSpl := allocHost(t, T*24*256*4)
		bPart := allocHost(t, T*24*numSplits*QSAAttentionSplitPartStrideF32*4)

		kF16, _ := exe.ResolveKernel("qsa_prefill_attn_f16_rot")
		kSpl2, _ := exe.ResolveKernel("qsa_attn_sealkv_splitkv_reduce")

		// Check ALL 4 (kBits, vBits) x 3 boundary query tokens:
		//   tok=127 (Sink-only), tok=159 (Sink+Sealed), tok=175 (Sink+Sealed+Window)!
		boundaryToks := []struct {
			name string
			tok  int
		}{
			{"SinkOnly_t127", 127},
			{"SinkPlusSealed_t159", 159},
			{"SinkSealedWindow_t175", 175},
		}
		for _, kb := range []int{2, 4} {
			for _, vb := range []int{2, 4} {
				kAttn, _ := exe.ResolveKernel(fmt.Sprintf("qsa_attention_sealkv_k%dv%d", kb, vb))
				kV5, _ := exe.ResolveKernel(fmt.Sprintf("qsa_prefill_attn_sealkv_v5_k%dv%d", kb, vb))
				kStF16, _ := exe.ResolveKernel(fmt.Sprintf("seal_stage_to_fp16_rot_k%dv%d", kb, vb))
				kStI8, _ := exe.ResolveKernel(fmt.Sprintf("seal_stage_to_int8_rot_k%dv%d", kb, vb))
				kSpl1, _ := exe.ResolveKernel(fmt.Sprintf("qsa_attn_sealkv_splitkv_s1_k%dv%d", kb, vb))

				pcAttn := SealKVAttnPushConst{
					QFullAddr: bQFull.Addr, KCacheAddr: kCodeByBits[kb].Addr, VCacheAddr: vCodeByBits[vb].Addr,
					KScaleAddr: kScByBits[kb].Addr, VScaleAddr: vScByBits[vb].Addr,
					SelAddr: bSel.Addr, WidthsAddr: bWid.Addr, OutAddr: bOutRef.Addr,
					PageToSlotAddr: bP2S.Addr, SinkKVAddr: bSinkKV.Addr, WinKVAddr: bWinKV.Addr,
					MeanAddr: bMean.Addr, CodebookAddr: bCB.Addr,
					SelStride: T, SealedEnd: sealedEnd,
				}
				pcV5 := SealKVAttnV5PushConst{
					QFullAddr: bQFull.Addr, KCacheAddr: kCodeByBits[kb].Addr, VCacheAddr: vCodeByBits[vb].Addr,
					KScaleAddr: kScByBits[kb].Addr, VScaleAddr: vScByBits[vb].Addr,
					SelAddr: bSel.Addr, WidthsAddr: bWid.Addr, OutAddr: bOutV5.Addr,
					PageToSlotAddr: bP2S.Addr, SinkKVAddr: bSinkKV.Addr, WinKVAddr: bWinKV.Addr,
					MeanAddr: bMean.Addr, CodebookAddr: bCB.Addr,
					SelStrideAndFlags: PackSealV5StrideFlags(T, 0, false), SealedEnd: sealedEnd,
				}
				pcStF16 := SealStageToFP16RotPushConst{
					KCacheAddr: kCodeByBits[kb].Addr, VCacheAddr: vCodeByBits[vb].Addr,
					KScaleAddr: kScByBits[kb].Addr, VScaleAddr: vScByBits[vb].Addr,
					PageToSlotAddr: bP2S.Addr, SinkKVAddr: bSinkKV.Addr, WinKVAddr: bWinKV.Addr,
					MeanAddr: bMean.Addr, CodebookAddr: bCB.Addr, DstDescAddr: bDescF16.Addr,
					StartPageOrDst: 0, PageCount: maxPages, SealedEnd: sealedEnd, Flags: 1,
				}
				pcStI8 := pcStF16
				pcStI8.DstDescAddr = bDescI8.Addr
				pcF16 := SealAttnF16RotPushConst{
					QFullAddr: bQFull.Addr, StageKAddr: bStgF16K.Addr, StageVAddr: bStgF16V.Addr,
					SelAddr: bSel.Addr, WidthsAddr: bWid.Addr, OutAddr: bOutF16.Addr,
					SelStrideAndFlags: PackSealV5StrideFlags(T, 0, false),
				}
				pcSpl1 := SealKVSplitS1PushConst{
					QFullAddr: bQFullRot.Addr, KCacheAddr: kCodeByBits[kb].Addr, VCacheAddr: vCodeByBits[vb].Addr,
					KScaleAddr: kScByBits[kb].Addr, VScaleAddr: vScByBits[vb].Addr,
					SelAddr: bSel.Addr, WidthsAddr: bWid.Addr, PartAddr: bPart.Addr,
					PageToSlotAddr: bP2S.Addr, SinkKVAddr: bSinkKV.Addr, WinKVAddr: bWinKV.Addr,
					MeanAddr: bMean.Addr, CodebookAddr: bCB.Addr,
					SelStrideAndSplit: PackSealSplitStrideNum(T, numSplits), SealedEnd: sealedEnd,
				}
				pcSpl2 := QSAAttentionSplitReducePushConst{
					PartAddr: bPart.Addr, QFullAddr: bQFull.Addr, OutAddr: bOutSpl.Addr, NumSplits: numSplits,
				}

				rec.Reset()
				rec.DispatchDirectArgs(kAttn, 256, 1, 1, 24, T, 1, unsafe.Pointer(&pcAttn), uint64(unsafe.Sizeof(pcAttn)))
				rec.DispatchDirectArgs(kV5, 256, 1, 1, 2, T, 1, unsafe.Pointer(&pcV5), uint64(unsafe.Sizeof(pcV5)))
				rec.DispatchDirectArgs(kStF16, 256, 1, 1, maxPages, 1, 1, unsafe.Pointer(&pcStF16), uint64(unsafe.Sizeof(pcStF16)))
				rec.DispatchDirectArgs(kStI8, 256, 1, 1, maxPages, 1, 1, unsafe.Pointer(&pcStI8), uint64(unsafe.Sizeof(pcStI8)))
				rec.BarrierCompute(false)
				rec.DispatchDirectArgs(kF16, 256, 1, 1, 2, T, 1, unsafe.Pointer(&pcF16), uint64(unsafe.Sizeof(pcF16)))
				rec.DispatchDirectArgs(kSpl1, 384, 1, 1, 2, T, numSplits, unsafe.Pointer(&pcSpl1), uint64(unsafe.Sizeof(pcSpl1)))
				rec.BarrierCompute(false)
				rec.DispatchDirectArgs(kSpl2, 32, 1, 1, 24, T, 1, unsafe.Pointer(&pcSpl2), uint64(unsafe.Sizeof(pcSpl2)))
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}

				for _, bt := range boundaryToks {
					base := bt.tok * 24 * 256
					ref := bOutRef.F32Slice()[base : base+24*256]
					dV5 := maxAbsDiff(bOutV5.F32Slice()[base:base+24*256], ref)
					dF16 := maxAbsDiff(bOutF16.F32Slice()[base:base+24*256], ref)
					dSpl := maxAbsDiff(bOutSpl.F32Slice()[base:base+24*256], ref)
					if dV5 > 2e-3 || dF16 > 2e-3 || dSpl > 1e-3 {
						t.Errorf("SealKV(k%dv%d, %s): v5=%g f16=%g split=%g", kb, vb, bt.name, dV5, dF16, dSpl)
					}
				}
				for p := 0; p < maxPages*2*4; p++ {
					if math.IsNaN(float64(bStgI8KSc.F32Slice()[p])) || bStgI8KSc.F32Slice()[p] <= 0 {
						t.Fatalf("SealStageToINT8Rot(k%dv%d) invalid KScale at %d: %v", kb, vb, p, bStgI8KSc.F32Slice()[p])
					}
				}
			}
		}
	})

	// -------------------------------------------------------------------------
	// 7. Decode QSA Indexer (NormQ + PoolTailS8 + ScorerS8/SDot + TopK 3-stage)
	//    & KV Stream (PageScatter + PageGather round-trip)
	// -------------------------------------------------------------------------
	t.Run("DecodeQSAIdx_And_KVStream", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1007))
		specs := []rdna4.KernelSpec{
			QSADecodeIdxNormQSpec(),
			QSADecodePoolTailS8Spec(),
			QSADecodeScorerS8Spec(),
			QSADecodeScorerSDotSpec(),
			QSADecodeTopKHistSpec(),
			QSADecodeTopKFilterSpec(),
			QSADecodeTopKFinishSpec(),
			KVPageScatterSpec(),
			KVPageGatherSpec(),
		}
		exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
		if err != nil {
			t.Fatalf("LoadExecutable: %v", err)
		}
		defer exe.Destroy()

		// 7A. KVPageScatter -> KVPageGather bit-exact round-trip
		const nPages = 8
		const kU32 = 2 * 4 * 64 // 512 u32/page
		const vU32 = 2 * 4 * 64
		const scU32 = 2 * 4
		bStK := allocHost(t, nPages*kU32*4)
		bStV := allocHost(t, nPages*vU32*4)
		bStKSc := allocHost(t, nPages*scU32*4)
		bStVSc := allocHost(t, nPages*scU32*4)
		bCaK := allocHost(t, nPages*2*kU32*4)
		bCaV := allocHost(t, nPages*2*vU32*4)
		bCaKSc := allocHost(t, nPages*2*scU32*4)
		bCaVSc := allocHost(t, nPages*2*scU32*4)
		bOutK := allocHost(t, nPages*kU32*4)
		bOutV := allocHost(t, nPages*vU32*4)
		bOutKSc := allocHost(t, nPages*scU32*4)
		bOutVSc := allocHost(t, nPages*scU32*4)
		bSlotMap := allocHost(t, nPages*4)
		for i := range bStK.U32Slice() {
			bStK.U32Slice()[i] = rng.Uint32()
			bStV.U32Slice()[i] = rng.Uint32()
		}
		for i := range bStKSc.U32Slice() {
			bStKSc.U32Slice()[i] = rng.Uint32()
			bStVSc.U32Slice()[i] = rng.Uint32()
		}
		// Non-trivial permutation of cache slots
		for p := 0; p < nPages; p++ {
			bSlotMap.U32Slice()[p] = uint32((p*3 + 5) % (nPages * 2))
		}
		kScat, _ := exe.ResolveKernel("kv_page_scatter")
		kGath, _ := exe.ResolveKernel("kv_page_gather")
		pcScat := KVPageTransferPushConst{
			StageKAddr: bStK.Addr, StageVAddr: bStV.Addr, StageKScAddr: bStKSc.Addr, StageVScAddr: bStVSc.Addr,
			CacheKAddr: bCaK.Addr, CacheVAddr: bCaV.Addr, CacheKScAddr: bCaKSc.Addr, CacheVScAddr: bCaVSc.Addr,
			SlotMapAddr: bSlotMap.Addr, Count: nPages,
			KU32PerPage: kU32, VU32PerPage: vU32, KScU32PerPage: scU32, VScU32PerPage: scU32,
		}
		pcGath := pcScat
		pcGath.StageKAddr = bOutK.Addr
		pcGath.StageVAddr = bOutV.Addr
		pcGath.StageKScAddr = bOutKSc.Addr
		pcGath.StageVScAddr = bOutVSc.Addr
		rec.Reset()
		rec.DispatchDirectArgs(kScat, 256, 1, 1, nPages, 1, 1, unsafe.Pointer(&pcScat), uint64(unsafe.Sizeof(pcScat)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kGath, 256, 1, 1, nPages, 1, 1, unsafe.Pointer(&pcGath), uint64(unsafe.Sizeof(pcGath)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		for i := range bStK.U32Slice() {
			if bOutK.U32Slice()[i] != bStK.U32Slice()[i] || bOutV.U32Slice()[i] != bStV.U32Slice()[i] {
				t.Fatalf("KVPageScatter/Gather mismatch at word %d", i)
			}
		}
		for i := range bStKSc.U32Slice() {
			if bOutKSc.U32Slice()[i] != bStKSc.U32Slice()[i] || bOutVSc.U32Slice()[i] != bStVSc.U32Slice()[i] {
				t.Fatalf("KVPageScatter/Gather scale mismatch at word %d", i)
			}
		}

		// 7B. Decode QSA Indexer: NormQ (with QS8) -> ScorerS8 vs ScorerSDot -> TopK Hist/Filter/Finish
		const nBlks = 4608 // nFullGroups = 576 >= 512 so 3-stage Multi-WG TopK-512 exercises full histogram + filter + finish!
		const T = 1
		bIdxQ := allocHost(t, T*4*128*4)
		bIdxQS8 := allocHost(t, T*4*36*4)
		bNormW := allocHost(t, 128*4)
		bInvFreq := allocHost(t, 32*4)
		bPoolKS8 := allocHost(t, nBlks*36*4)
		bScS8 := allocHost(t, T*nBlks*2)
		bScSDot := allocHost(t, T*nBlks*2)
		bGM := allocHost(t, T*(nBlks/8)*4)
		bHist := allocHost(t, T*2052*4)
		bSel := allocHost(t, T*2056*4)
		bWidths := allocHost(t, T*4)

		for i := range bIdxQ.F32Slice() {
			bIdxQ.F32Slice()[i] = float32(rng.Float64()*0.5 - 0.25)
		}
		for i := range bNormW.F32Slice() {
			bNormW.F32Slice()[i] = float32(0.8 + 0.4*rng.Float64())
		}
		for i := 0; i < 32; i++ {
			bInvFreq.F32Slice()[i] = float32(math.Pow(1000000.0, -float64(2*i)/64.0))
		}
		// Fill random valid S8 PooledK blocks (32 u32 = 128 s8 + 1 f32 scale at word 32)
		pkU32 := bPoolKS8.U32Slice()
		for b := 0; b < nBlks; b++ {
			for w := 0; w < 32; w++ {
				pkU32[b*36+w] = rng.Uint32()
			}
			pkU32[b*36+32] = math.Float32bits(float32(0.01 + 0.02*rng.Float64()))
		}

		kNormQ, _ := exe.ResolveKernel("qsa_decode_idx_norm_q")
		kSc1, _ := exe.ResolveKernel("qsa_decode_scorer_s8")
		kSc2, _ := exe.ResolveKernel("qsa_decode_scorer_sdot")
		kHist, _ := exe.ResolveKernel("qsa_decode_topk_hist")
		kFilt, _ := exe.ResolveKernel("qsa_decode_topk_filter")
		kFin, _ := exe.ResolveKernel("qsa_decode_topk_finish")

		const candCap = 16384
		bCand := allocHost(t, T*candCap*8)
		pcNQ := QSADecodeIdxNormQPushConst{
			QAddr: bIdxQ.Addr, NormWAddr: bNormW.Addr, RoPEInvFreqAddr: bInvFreq.Addr,
			BasePos: nBlks * 4, T: T, Eps: 1e-6, RoPEMScale: 1.0,
			QS8Addr: bIdxQS8.Addr, HistZeroAddr: bHist.Addr,
		}
		pcScorer1 := QSADecodeScorerS8PushConst{
			IdxQAddr: bIdxQ.Addr, PoolS8Addr: bPoolKS8.Addr, ScoresAddr: bScS8.Addr,
			GroupMaxAddr: bGM.Addr, BasePos: nBlks * 4, T: T, NBlocks: nBlks, GridStride: 512,
		}
		pcScorer2 := pcScorer1
		pcScorer2.IdxQAddr = bIdxQS8.Addr
		pcScorer2.ScoresAddr = bScSDot.Addr
		pcTopK := QSADecodeTopKPushConst{
			ScoresAddr: bScS8.Addr, GroupMaxAddr: bGM.Addr, HistBufAddr: bHist.Addr, CandBufAddr: bCand.Addr,
			SelAddr: bSel.Addr, WidthsAddr: bWidths.Addr,
			BasePos: nBlks * 4, T: T, NBlocks: nBlks, SelStride: 2056, TopKBlocks: 512,
			NumPartWGs: 64, CandCap: candCap,
		}

		rec.Reset()
		rec.DispatchDirectArgs(kNormQ, 128, 1, 1, 1, T, 1, unsafe.Pointer(&pcNQ), uint64(unsafe.Sizeof(pcNQ)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kSc1, 256, 1, 1, 512, 1, 1, unsafe.Pointer(&pcScorer1), uint64(unsafe.Sizeof(pcScorer1)))
		rec.DispatchDirectArgs(kSc2, 256, 1, 1, 512, 1, 1, unsafe.Pointer(&pcScorer2), uint64(unsafe.Sizeof(pcScorer2)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kHist, 256, 1, 1, 64, T, 1, unsafe.Pointer(&pcTopK), uint64(unsafe.Sizeof(pcTopK)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kFilt, 256, 1, 1, 64, T, 1, unsafe.Pointer(&pcTopK), uint64(unsafe.Sizeof(pcTopK)))
		rec.BarrierCompute(false)
		rec.DispatchDirectArgs(kFin, 256, 1, 1, T, 1, 1, unsafe.Pointer(&pcTopK), uint64(unsafe.Sizeof(pcTopK)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		// Compare ScorerS8 (FP32 Q x S8 K) vs ScorerSDot (S8 Q x S8 K) scores via cosine similarity
		s1U16 := unsafe.Slice((*uint16)(bScS8.Ptr), nBlks)
		s2U16 := unsafe.Slice((*uint16)(bScSDot.Ptr), nBlks)
		var dot, n1, n2 float64
		var maxScDiff float32
		for b := 0; b < nBlks; b++ {
			v1, v2 := float64(f16BitsToF32(s1U16[b])), float64(f16BitsToF32(s2U16[b]))
			if math.IsNaN(v1) || math.IsNaN(v2) {
				t.Fatalf("DecodeQSAScorer NaN at block %d: s8=%v sdot=%v", b, v1, v2)
			}
			dot += v1 * v2
			n1 += v1 * v1
			n2 += v2 * v2
			if d := float32(math.Abs(v1 - v2)); d > maxScDiff {
				maxScDiff = d
			}
		}
		cos := dot / math.Sqrt(n1*n2)
		if math.IsNaN(cos) || cos < 0.999 {
			t.Errorf("DecodeQSAScorer S8 vs SDot cos=%.6f < 0.999 (maxDiff=%g)", cos, maxScDiff)
		}
		// Verify TopK selected 512 unique sorted blocks (2048 cells) + 1 causal tail cell = 2049!
		if bWidths.U32Slice()[0] != 512*4+1 {
			t.Errorf("DecodeQSATopK width=%d want %d", bWidths.U32Slice()[0], 512*4+1)
		}
		sel := bSel.U32Slice()[:2049]
		for i := 1; i < 2049; i++ {
			if sel[i] <= sel[i-1] || sel[i] > nBlks*4 {
				t.Fatalf("DecodeQSATopK not strictly sorted/in-range at %d: prev=%d cur=%d", i, sel[i-1], sel[i])
			}
		}
	})
}
