package isa_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

func float32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := (bits >> 16) & 0x8000
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		return uint16(sign)
	}
	if exp >= 31 {
		return uint16(sign | 0x7C00)
	}
	return uint16(sign | uint32(exp)<<10 | (mant >> 13))
}

func f16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		mant &= 0x3FF
		return math.Float32frombits(sign | ((exp + 127 - 14) << 23) | (mant << 13))
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

func float32ToBF16(f float32) uint16 {
	return uint16(math.Float32bits(f) >> 16)
}

func bf16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func buildQ8_0_SoA(rows, cols int, rng *rand.Rand) ([]byte, []float32) {
	nb := cols / 32
	rowBytes := nb * 34
	raw := make([]byte, rows*rowBytes)
	deq := make([]float32, rows*cols)
	for r := range rows {
		rb := raw[r*rowBytes:]
		qsOff := nb * 2
		for b := range nb {
			dh := float32ToF16(float32(0.02 + rng.Float64()*0.05))
			dExact := f16ToFloat32(dh)
			binary.LittleEndian.PutUint16(rb[b*2:], dh)
			for j := range 32 {
				q := int8(rng.Intn(25) - 12)
				rb[qsOff+b*32+j] = byte(q)
				deq[r*cols+b*32+j] = dExact * float32(q)
			}
		}
	}
	return raw, deq
}

func buildQ4_0_SoA(rows, cols int, rng *rand.Rand) ([]byte, []float32) {
	nb := cols / 32
	rowBytes := nb * 18
	raw := make([]byte, rows*rowBytes)
	deq := make([]float32, rows*cols)
	for r := range rows {
		rb := raw[r*rowBytes:]
		qsOff := nb * 2
		for b := range nb {
			dh := float32ToF16(float32(0.03 + rng.Float64()*0.05))
			dExact := f16ToFloat32(dh)
			binary.LittleEndian.PutUint16(rb[b*2:], dh)
			for j := range 16 {
				q0 := uint8(rng.Intn(16))
				q1 := uint8(rng.Intn(16))
				rb[qsOff+b*16+j] = q0 | (q1 << 4)
				deq[r*cols+b*32+j*2+0] = dExact * float32(int(q0)-8)
				deq[r*cols+b*32+j*2+1] = dExact * float32(int(q1)-8)
			}
		}
	}
	return raw, deq
}

func buildQ2_0(rows, cols int, rng *rand.Rand) ([]byte, []float32) {
	nb := cols / 64
	rowBytes := nb * 18
	raw := make([]byte, rows*rowBytes)
	deq := make([]float32, rows*cols)
	for r := range rows {
		for b := range nb {
			off := r*rowBytes + b*18
			dh := float32ToF16(float32(0.05 + rng.Float64()*0.1))
			dExact := f16ToFloat32(dh)
			binary.LittleEndian.PutUint16(raw[off:], dh)
			for j := range 16 {
				q0 := uint8(rng.Intn(4))
				q1 := uint8(rng.Intn(4))
				q2 := uint8(rng.Intn(4))
				q3 := uint8(rng.Intn(4))
				raw[off+2+j] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)
				base := r*cols + b*64 + j*4
				deq[base+0] = dExact * float32(int(q0)-1)
				deq[base+1] = dExact * float32(int(q1)-1)
				deq[base+2] = dExact * float32(int(q2)-1)
				deq[base+3] = dExact * float32(int(q3)-1)
			}
		}
	}
	return raw, deq
}

func buildQ6_K(rows, cols int, rng *rand.Rand) ([]byte, []float32) {
	nb := cols / 256
	rowBytes := nb * 210
	raw := make([]byte, rows*rowBytes)
	deq := make([]float32, rows*cols)
	for r := range rows {
		for b := range nb {
			off := r*rowBytes + b*210
			dh := float32ToF16(float32(0.01 + rng.Float64()*0.03))
			dExact := f16ToFloat32(dh)
			binary.LittleEndian.PutUint16(raw[off+208:], dh)
			for s := range 16 {
				raw[off+192+s] = byte(int8(rng.Intn(17) - 8))
			}
			for i := range 128 {
				raw[off+i] = byte(rng.Intn(256))
			}
			for i := range 64 {
				raw[off+128+i] = byte(rng.Intn(256))
			}
			for half := range 2 {
				qlOff := off + half*64
				qhOff := off + 128 + half*32
				scOff := off + 192 + half*8
				xH := r*cols + b*256 + half*128
				for l := range 32 {
					is := l / 16
					ql0 := raw[qlOff+l]
					ql32 := raw[qlOff+l+32]
					qh := raw[qhOff+l]
					q1 := float32(int((ql0&0xF)|((qh&3)<<4)) - 32)
					q2 := float32(int((ql32&0xF)|(((qh>>2)&3)<<4)) - 32)
					q3 := float32(int((ql0>>4)|(((qh>>4)&3)<<4)) - 32)
					q4 := float32(int((ql32>>4)|(((qh>>6)&3)<<4)) - 32)
					deq[xH+l+0] = dExact * float32(int8(raw[scOff+is+0])) * q1
					deq[xH+l+32] = dExact * float32(int8(raw[scOff+is+2])) * q2
					deq[xH+l+64] = dExact * float32(int8(raw[scOff+is+4])) * q3
					deq[xH+l+96] = dExact * float32(int8(raw[scOff+is+6])) * q4
				}
			}
		}
	}
	return raw, deq
}

func siluF32(x float32) float32 {
	return x / (1.0 + float32(math.Exp(float64(-x))))
}

func TestPhase3A_DecodeCoreCompileAndLoadAll(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		// Ops & utilities
		isa.NoopComputeSpec(64),
		isa.FillU32Spec(256),
		isa.CopyVec4Spec(256),
		isa.HCWriteNormSpec(),
		isa.SiLUDiv4Spec(),
		isa.HCMixUpSpec(),
		isa.SwiGLUSpec(),
		isa.VecAddScaledSpec(),
		isa.ZeroBufSpec(),
		isa.MTPFuseRSpec(),
		isa.GDNConvSpec(),
		isa.GDNL2NormSpec(),
		isa.GDNRecurrenceSpec(),
		isa.MTPRouterTop10Spec(),
		isa.ArgmaxTop1ProbSpec(),
		isa.ArgmaxTop1ProbStage1Spec(),
		isa.ArgmaxTop1ProbStage2Spec(),
		isa.ArgmaxTop1ProbStage2GateSpec(),
		// Decode fused
		isa.DecodeHCDownSiLUSpec(1),
		isa.DecodeHCDownSiLUSpec(4),
		isa.DecodeHCUpMixSpec(1, false),
		isa.DecodeHCUpMixSpec(4, true),
		isa.DecodeRouterShDotSpec(1),
		isa.DecodeRouterShDotSpec(4),
		isa.DecodeSharedGateUpSwiGLUSpec(1),
		isa.DecodeSharedGateUpSwiGLUSpec(4),
		// Batch decode
		isa.HCWriteNormBatchSpec(),
		isa.HCMixUpBatchSpec(),
		isa.GDNConvBatchSpec(),
		isa.GDNConvCommitSpec(),
		isa.GDNConvL2BatchSpec(),
		isa.GDNL2NormBatchSpec(),
		isa.GDNRecurrenceBatchSpec(),
		isa.GDNStateCommitSpec(),
		isa.ReduceExpertDownSpec(),
		isa.PLEApplyBatchSpec(),
		isa.PLECommitSpec(),
		isa.MTPEmbLookupNormSpec(),
		// MatVec
		isa.MatVecSpec(gguf.TypeF32),
		isa.MatVecSpec(gguf.TypeBF16),
		isa.MatVecSpec(gguf.TypeQ8_0),
		isa.MatVecSpec(gguf.TypeQ5_0),
		isa.MatVecSpec(gguf.TypeIQ4_NL),
		isa.MatVecSpec(gguf.TypeQ2_0),
		isa.MatVecSpec(gguf.TypeQ6_K),
		isa.MatVecSpec(gguf.TypeIQ2_XXS),
		isa.MatVecSpec(gguf.TypeIQ2_S),
		isa.MatVecF32_BatchSpec(4),
		isa.MatVecBF16_BatchSpec(4),
		isa.MatVecBF16_SmallRowsBatchSpec(4),
		isa.MatVecQ8_0_SoA_BatchV2Spec(1),
		isa.MatVecQ8_0_SoA_BatchV2Spec(4),
		isa.MatVecQ8_0_SoA_SmallRowsBatchSpec(4),
		isa.MatVecQ6_K_BatchSpec(1),
		isa.MatVecQ6_K_BatchSpec(4),
		isa.MatVecQ4_0_SoA_T1Spec(),
		// Coop MMVQ
		isa.MatVecQ6_K_CoopFP16V2_32RSpec(),
		isa.MatVecQ6_K_CoopWMMA16Spec(),
		isa.MatVecQ6_K_CoopWMMA64Spec(),
		isa.BuildMatVecQ6KT1FastSpec(4),
		isa.BuildMatVecQ6KT1FastSpec(8),
		isa.MatVecQ8_0_SoA_CoopFP16V3Spec(),
		isa.MatVecQ8_0_SoA_CoopFP16V4Spec(),
		// MoE V2
		isa.BatchUniqueExpertGateUpSwiGLUV2Spec(gguf.TypeIQ2_S),
		isa.BatchUniqueExpertGateUpSwiGLUV2Spec(gguf.TypeIQ2_XXS),
		isa.BatchUniqueExpertGateUpSwiGLUV2Spec(gguf.TypeQ2_0),
		isa.BatchUniqueExpertGateUpSwiGLUV2Spec(gguf.TypeIQ4_NL),
		isa.BatchUniqueExpertGateUpSwiGLUV2Spec(gguf.TypeQ8_0),
		isa.BatchMultiExpertGateUpSwiGLUV2Spec(gguf.TypeIQ2_S),
		isa.BatchMultiExpertGateUpSwiGLUV2Spec(gguf.TypeQ2_0),
		isa.BatchUniqueExpertDownV2Spec(gguf.TypeIQ4_NL),
		isa.BatchUniqueExpertDownV2Spec(gguf.TypeQ2_0),
		isa.BatchUniqueExpertDownV2Spec(gguf.TypeQ5_0),
		isa.BatchUniqueExpertDownV2Spec(gguf.TypeQ8_0),
		isa.BatchMultiExpertDownAccumV2Spec(gguf.TypeIQ4_NL),
		isa.BatchMultiExpertDownAccumV2Spec(gguf.TypeQ2_0),
		isa.BatchMultiExpertDownAccumV2Spec(gguf.TypeQ5_0),
		isa.BatchMultiExpertDownAccumV2Spec(gguf.TypeQ8_0),
		// Mega Router & QSAHC
		isa.GPURouterPlanSpec(1),
		isa.GPURouterPlanSpec(4),
		isa.GPURouterPlanSpec(5),
		isa.GPURouterPlanSpec(0),
		isa.WaitCPUMissSpec(),
		isa.MegaQSAHCSpec(1, false),
		isa.MegaQSAHCSpec(1, true),
		isa.MegaQSAHCSpec(4, false),
	}

	var maxVGPR uint32
	for _, sp := range specs {
		if sp.VGPRCount > maxVGPR {
			maxVGPR = sp.VGPRCount
		}
		if sp.VGPRCount > 256 {
			t.Errorf("kernel %s exceeded 256 VGPRs (%d)", sp.Name, sp.VGPRCount)
		}
	}

	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable (%d kernels, %d bytes) failed: %v", len(specs), len(elf), err)
	}
	defer exe.Destroy()

	for _, sp := range specs {
		if _, err := exe.ResolveKernel(sp.Name); err != nil {
			t.Errorf("Kernel(%s) lookup failed: %v", sp.Name, err)
		}
	}
	t.Logf("ALL %d Phase 3A Decode Core kernels compiled (maxVGPR=%d, 0 spills) and loaded in 1 .hsaco (%d bytes)!", len(specs), maxVGPR, len(elf))
}

func TestPhase3A_MatVecAndCoopAccuracy(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		isa.MatVecSpec(gguf.TypeF32),
		isa.MatVecSpec(gguf.TypeBF16),
		isa.MatVecSpec(gguf.TypeQ8_0),
		isa.MatVecSpec(gguf.TypeQ6_K),
		isa.MatVecSpec(gguf.TypeQ2_0),
		isa.MatVecF32_BatchSpec(4),
		isa.MatVecBF16_BatchSpec(4),
		isa.MatVecBF16_SmallRowsBatchSpec(4),
		isa.MatVecQ8_0_SoA_BatchV2Spec(4),
		isa.MatVecQ8_0_SoA_SmallRowsBatchSpec(4),
		isa.MatVecQ6_K_BatchSpec(4),
		isa.MatVecQ4_0_SoA_T1Spec(),
		isa.MatVecQ6_K_CoopFP16V2_32RSpec(),
		isa.MatVecQ6_K_CoopWMMA16Spec(),
		isa.MatVecQ6_K_CoopWMMA64Spec(),
		isa.BuildMatVecQ6KT1FastSpec(4),
		isa.BuildMatVecQ6KT1FastSpec(8),
		isa.MatVecQ8_0_SoA_CoopFP16V3Spec(),
		isa.MatVecQ8_0_SoA_CoopFP16V4Spec(),
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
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

	allocHost := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", n, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	rng := rand.New(rand.NewSource(42))
	const rows = 128
	const cols = 512
	const batchT = 4

	x := make([]float32, batchT*cols)
	for i := range x {
		x[i] = float32(rng.Float64()*2 - 1)
	}
	xBuf := allocHost(uint64(len(x) * 4))
	copy(xBuf.F32Slice(), x)
	yBuf := allocHost(uint64(batchT * rows * 4))

	refMatVec := func(deq []float32, T int, scale float32) []float32 {
		out := make([]float32, T*rows)
		for tok := range T {
			for r := range rows {
				var sum float64
				for c := range cols {
					sum += float64(deq[r*cols+c]) * float64(x[tok*cols+c])
				}
				out[tok*rows+r] = float32(sum) * scale
			}
		}
		return out
	}

	checkErr := func(name string, got, want []float32, tol float32) {
		var maxDiff float32
		for i := range want {
			d := float32(math.Abs(float64(got[i] - want[i])))
			if d > maxDiff {
				maxDiff = d
			}
		}
		t.Logf("%-28s maxDiff = %.6f (tol %.4f)", name, maxDiff, tol)
		if maxDiff > tol || math.IsNaN(float64(maxDiff)) {
			t.Errorf("%s failed: maxDiff=%.6f > tol=%.6f (got[0]=%v want[0]=%v)", name, maxDiff, tol, got[0], want[0])
		}
	}

	runMV := func(kName string, gx, localX uint32, pc isa.MatVecPushConst) []float32 {
		ys := yBuf.F32Slice()
		for i := range ys {
			ys[i] = 0
		}
		k, err := exe.ResolveKernel(kName)
		if err != nil {
			t.Fatalf("Kernel(%s): %v", kName, err)
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, hsa.D3(localX, 1, 1), hsa.D3(gx, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		out := make([]float32, len(ys))
		copy(out, ys)
		return out
	}

	runCoop := func(kName string, gx, localX uint32, pc isa.MatVecCoopPushConst) []float32 {
		ys := yBuf.F32Slice()
		for i := range ys {
			ys[i] = 0
		}
		k, err := exe.ResolveKernel(kName)
		if err != nil {
			t.Fatalf("Kernel(%s): %v", kName, err)
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(k, hsa.D3(localX, 1, 1), hsa.D3(gx, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		out := make([]float32, len(ys))
		copy(out, ys)
		return out
	}

	// 1. Q8_0 SoA: BatchV2, SmallRows, CoopFP16V3, CoopFP16V4
	q8Raw, q8Deq := buildQ8_0_SoA(rows, cols, rng)
	wQ8 := allocHost(uint64(len(q8Raw)))
	copy(wQ8.Bytes(), q8Raw)
	wantQ8 := refMatVec(q8Deq, batchT, 0.75)

	pcMV := isa.MatVecPushConst{WAddr: wQ8.Addr, XAddr: xBuf.Addr, YAddr: yBuf.Addr, Rows: rows, Cols: cols, Scale: 0.75}
	checkErr("MatVecQ8SoAV2_B4", runMV("MatVecQ8SoAV2_B4", rows/8, 128, pcMV), wantQ8, 1e-3)
	checkErr("MatVecQ8SoASmall_B4", runMV("MatVecQ8SoASmall_B4", rows, 256, pcMV), wantQ8, 1e-3)
	pcCoop := isa.MatVecCoopPushConst{WAddr: wQ8.Addr, XAddr: xBuf.Addr, YAddr: yBuf.Addr, Rows: rows, Cols: cols, Scale: 0.75, BatchT: batchT}
	checkErr("MatVecQ8SoA_CoopV3", runCoop("MatVecQ8SoA_CoopV3", rows/16, 128, pcCoop), wantQ8, 0.05)
	checkErr("MatVecQ8SoA_CoopV4", runCoop("MatVecQ8SoA_CoopV4", rows/16, 128, pcCoop), wantQ8, 0.05)

	// 2. Q6_K: MatVec, Batch4, CoopFP16V2 (4W), CoopFP16V2_32R (2W)
	q6Raw, q6Deq := buildQ6_K(rows, cols, rng)
	q6SoA, err := quant.RepackQ6_KToSoA(q6Raw, rows, cols)
	if err != nil {
		t.Fatalf("RepackQ6_KToSoA: %v", err)
	}
	wQ6 := allocHost(uint64(len(q6SoA)))
	copy(wQ6.Bytes(), q6SoA)
	wantQ6T1 := refMatVec(q6Deq, 1, 1.0)
	wantQ6T4 := refMatVec(q6Deq, batchT, 1.0)
	pcMV.WAddr = wQ6.Addr
	pcMV.Scale = 1.0
	checkErr("MatVec_Q6K", runMV("MatVec_14", rows/4, 128, pcMV)[:rows], wantQ6T1, 2e-3)
	checkErr("MatVecQ6K_B4", runMV("MatVecQ6K_B4", rows/4, 128, pcMV), wantQ6T4, 2e-3)
	pcCoop.WAddr = wQ6.Addr
	pcCoop.Scale = 1.0
	checkErr("MatVecQ6K_CoopV2_4W_2R", runCoop("MatVecQ6K_CoopV2_4W_2R", rows/8, 128, pcCoop), wantQ6T4, 0.15)
	checkErr("MatVecQ6K_T1_16R", runMV("MatVecQ6K_T1_16R", rows/16, 128, pcMV)[:rows], wantQ6T1, 2e-3)
	checkErr("MatVecQ6K_T1_32R", runMV("MatVecQ6K_T1_32R", rows/32, 128, pcMV)[:rows], wantQ6T1, 2e-3)
	checkErr("MatVecQ6K_CoopWMMA_16R", runCoop("MatVecQ6K_CoopWMMA_16R", rows/16, 128, pcCoop), wantQ6T4, 0.15)
	checkErr("MatVecQ6K_CoopWMMA_64R", runCoop("MatVecQ6K_CoopWMMA_64R", rows/64, 128, pcCoop), wantQ6T4, 0.15)

	// 2b. Q6_K odd rows=65 (partial 16-row Tile-SoA tail check!)
	const oddRows = 65
	q6OddRaw, q6OddDeq := buildQ6_K(oddRows, cols, rng)
	q6OddSoA, err := quant.RepackQ6_KToSoA(q6OddRaw, oddRows, cols)
	if err != nil {
		t.Fatalf("RepackQ6_KToSoA(odd): %v", err)
	}
	wQ6Odd := allocHost(uint64(len(q6OddSoA)))
	copy(wQ6Odd.Bytes(), q6OddSoA)
	refOdd := func(T int) []float32 {
		out := make([]float32, T*oddRows)
		for tok := range T {
			for r := range oddRows {
				var sum float64
				for c := range cols {
					sum += float64(q6OddDeq[r*cols+c]) * float64(x[tok*cols+c])
				}
				out[tok*oddRows+r] = float32(sum)
			}
		}
		return out
	}
	wantOddT1 := refOdd(1)
	wantOddT4 := refOdd(batchT)
	pcMVOdd := isa.MatVecPushConst{WAddr: wQ6Odd.Addr, XAddr: xBuf.Addr, YAddr: yBuf.Addr, Rows: oddRows, Cols: cols, Scale: 1.0}
	pcCoopOdd := isa.MatVecCoopPushConst{WAddr: wQ6Odd.Addr, XAddr: xBuf.Addr, YAddr: yBuf.Addr, Rows: oddRows, Cols: cols, Scale: 1.0, BatchT: batchT}
	checkErr("MatVecQ6K_T1_16R_odd65", runMV("MatVecQ6K_T1_16R", (oddRows+15)/16, 128, pcMVOdd)[:oddRows], wantOddT1, 2e-3)
	checkErr("MatVecQ6K_T1_32R_odd65", runMV("MatVecQ6K_T1_32R", (oddRows+31)/32, 128, pcMVOdd)[:oddRows], wantOddT1, 2e-3)
	checkErr("MatVecQ6K_CoopV2_2R_odd65", runCoop("MatVecQ6K_CoopV2_4W_2R", (oddRows+7)/8, 128, pcCoopOdd)[:batchT*oddRows], wantOddT4, 0.15)
	checkErr("MatVecQ6K_CoopWMMA16_odd65", runCoop("MatVecQ6K_CoopWMMA_16R", (oddRows+15)/16, 128, pcCoopOdd)[:batchT*oddRows], wantOddT4, 0.15)
	checkErr("MatVecQ6K_CoopWMMA64_odd65", runCoop("MatVecQ6K_CoopWMMA_64R", (oddRows+63)/64, 128, pcCoopOdd)[:batchT*oddRows], wantOddT4, 0.15)

	// 3. BF16: MatVec, Batch4, SmallRows
	bfRaw := make([]uint16, rows*cols)
	bfDeq := make([]float32, rows*cols)
	for i := range bfRaw {
		bfRaw[i] = float32ToBF16(float32(rng.Float64()*2 - 1))
		bfDeq[i] = bf16ToFloat32(bfRaw[i])
	}
	wBF := allocHost(uint64(len(bfRaw) * 2))
	copy(unsafe.Slice((*uint16)(wBF.Ptr), len(bfRaw)), bfRaw)
	wantBFT4 := refMatVec(bfDeq, batchT, 1.0)
	pcMV.WAddr = wBF.Addr
	checkErr("MatVecBF16_B4", runMV("MatVecBF16_B4", rows/4, 128, pcMV), wantBFT4, 1e-3)
	checkErr("MatVecBF16Small_B4", runMV("MatVecBF16Small_B4", rows, 256, pcMV), wantBFT4, 1e-3)

	// 4. Q4_0 SoA T1
	q4Raw, q4Deq := buildQ4_0_SoA(rows, cols, rng)
	wQ4 := allocHost(uint64(len(q4Raw)))
	copy(wQ4.Bytes(), q4Raw)
	wantQ4 := refMatVec(q4Deq, 1, 1.0)
	pcMV.WAddr = wQ4.Addr
	checkErr("MatVecQ4_0_SoA_T1", runMV("MatVecQ4_0_SoA_T1", rows/8, 128, pcMV)[:rows], wantQ4, 1e-3)
}

func TestPhase3A_OpsGDNArgmaxRouterMoE(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		isa.GDNConvBatchSpec(),
		isa.GDNL2NormBatchSpec(),
		isa.GDNConvL2BatchSpec(),
		isa.ArgmaxTop1ProbSpec(),
		isa.ArgmaxTop1ProbStage1Spec(),
		isa.ArgmaxTop1ProbStage2Spec(),
		isa.BatchUniqueExpertGateUpSwiGLUV2Spec(gguf.TypeQ2_0),
		isa.BatchUniqueExpertDownV2Spec(gguf.TypeQ2_0),
		isa.ReduceExpertDownSpec(),
		isa.GPURouterPlanSpec(4),
		isa.WaitCPUMissSpec(),
		isa.DecodeSharedGateUpSwiGLUSpec(4),
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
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

	allocHost := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", n, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	rng := rand.New(rand.NewSource(123))

	// 1. ArgmaxTop1Prob vs Stage1+Stage2
	const V = 58625
	logits := make([]float32, V)
	bestIdx := 31415
	for i := range logits {
		logits[i] = float32(rng.Float64()*4 - 2)
	}
	logits[bestIdx] = 9.5
	bLog := allocHost(uint64(V * 4))
	copy(bLog.F32Slice(), logits)
	bOut1 := allocHost(64)
	bOut2 := allocHost(64)
	bTmp := allocHost(256 * 16)

	kArg, _ := exe.ResolveKernel("argmax_top1_prob")
	kS1, _ := exe.ResolveKernel("argmax_top1_prob_stage1")
	kS2, _ := exe.ResolveKernel("argmax_top1_prob_stage2")
	pcA1 := isa.ArgmaxTop1ProbPushConst{LogitsAddr: bLog.Addr, OutAddr: bOut1.Addr, Count: V}
	pcAS1 := isa.ArgmaxTop1ProbPushConst{LogitsAddr: bLog.Addr, OutAddr: bTmp.Addr, Count: V}
	pcAS2 := isa.ArgmaxTop1ProbPushConst{LogitsAddr: bTmp.Addr, OutAddr: bOut2.Addr, Count: 64}
	rec.Reset()
	if err := rec.DispatchDirectArgs(kArg, hsa.D3(256, 1, 1), hsa.D3(1, 1, 1), unsafe.Pointer(&pcA1), uint64(unsafe.Sizeof(pcA1))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kS1, hsa.D3(256, 1, 1), hsa.D3(64, 1, 1), unsafe.Pointer(&pcAS1), uint64(unsafe.Sizeof(pcAS1))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kS2, hsa.D3(64, 1, 1), hsa.D3(1, 1, 1), unsafe.Pointer(&pcAS2), uint64(unsafe.Sizeof(pcAS2))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}
	o1 := bOut1.U32Slice()
	o2 := bOut2.U32Slice()
	p1 := math.Float32frombits(o1[1])
	p2 := math.Float32frombits(o2[1])
	if int(o1[0]) != bestIdx || int(o2[0]) != bestIdx || math.Abs(float64(p1-p2)) > 1e-5 {
		t.Fatalf("Argmax mismatch: single=(%d, %.6f) 2stage=(%d, %.6f) want=%d", o1[0], p1, o2[0], p2, bestIdx)
	}
	t.Logf("ArgmaxTop1Prob & 2-stage PASS: idx=%d prob=%.6f", o1[0], p1)

	// 2. GDNConvBatch + GDNL2NormBatch vs GDNConvL2Batch
	const convT = 2
	const convCh = 10240
	bIn := allocHost(uint64(convT * convCh * 4))
	bHist1 := allocHost(uint64(3 * convCh * 4))
	bHist2 := allocHost(uint64(3 * convCh * 4))
	bCW := allocHost(uint64(4 * convCh * 4))
	bOutA := allocHost(uint64(convT * convCh * 4))
	bOutB := allocHost(uint64(convT * convCh * 4))

	for i := range bIn.F32Slice() {
		bIn.F32Slice()[i] = float32(rng.Float64()*2 - 1)
	}
	for i := range bHist1.F32Slice() {
		v := float32(rng.Float64()*2 - 1)
		bHist1.F32Slice()[i], bHist2.F32Slice()[i] = v, v
	}
	for i := range bCW.F32Slice() {
		bCW.F32Slice()[i] = float32(rng.Float64()*0.5 - 0.25)
	}

	kConv, _ := exe.ResolveKernel("gdn_conv_batch")
	kL2, _ := exe.ResolveKernel("gdn_l2_norm_batch")
	kConvL2, _ := exe.ResolveKernel("gdn_conv_l2_batch")
	pcC := isa.GDNConvBatchPushConst{QKVInAddr: bIn.Addr, QKVOutAddr: bOutA.Addr, HistAddr: bHist1.Addr, WeightAddr: bCW.Addr, Channels: convCh, BatchT: convT, UpdateHist: 1}
	pcL2 := struct {
		Buf uint64
		P0  uint32
		P1  uint32
	}{Buf: bOutA.Addr}
	pcCL2 := isa.GDNConvBatchPushConst{QKVInAddr: bIn.Addr, QKVOutAddr: bOutB.Addr, HistAddr: bHist2.Addr, WeightAddr: bCW.Addr, Channels: convCh, BatchT: convT, UpdateHist: 1}
	rec.Reset()
	if err := rec.DispatchDirectArgs(kConv, hsa.D3(128, 1, 1), hsa.D3(convCh/128, 1, 1), unsafe.Pointer(&pcC), uint64(unsafe.Sizeof(pcC))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kL2, hsa.D3(128, 1, 1), hsa.D3(32, convT, 1), unsafe.Pointer(&pcL2), uint64(unsafe.Sizeof(pcL2))); err != nil {
		t.Fatal(err)
	}
	if err := rec.DispatchDirectArgs(kConvL2, hsa.D3(128, 1, 1), hsa.D3(convCh/128, 1, 1), unsafe.Pointer(&pcCL2), uint64(unsafe.Sizeof(pcCL2))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}
	outA := bOutA.F32Slice()
	outB := bOutB.F32Slice()
	var maxGDNDiff float32
	for i := range outA {
		d := float32(math.Abs(float64(outA[i] - outB[i])))
		if d > maxGDNDiff {
			maxGDNDiff = d
		}
	}
	if maxGDNDiff > 1e-5 {
		t.Fatalf("GDNConvL2Batch vs Conv+L2 mismatch: maxDiff=%v", maxGDNDiff)
	}
	t.Logf("GDNConvL2Batch vs GDNConvBatch+GDNL2NormBatch PASS: maxDiff=%.7f", maxGDNDiff)

	// 3. GPURouterPlanSpec(4) + WaitCPUMissSpec
	const T = 4
	bRLog := allocHost(uint64(T * 512 * 4))
	bShDot := allocHost(uint64(T * 4))
	bExpTab := allocHost(uint64(512 * unsafe.Sizeof(isa.ExpertTableEntry{})))
	bPlan := allocHost(uint64(T * 10 * int(unsafe.Sizeof(isa.UniqueExpertPlanEntry{}))))
	bRed := allocHost(uint64(T * 10 * int(unsafe.Sizeof(isa.HitReduceEntry{}))))
	bRange := allocHost(uint64(T * int(unsafe.Sizeof(isa.BatchTokenRange{}))))
	bHdr := allocHost(uint64(unsafe.Sizeof(isa.MegaMoEHeader{})))
	bRouteOut := allocHost(uint64(unsafe.Sizeof(isa.MegaRouteOut{})))
	bDoneSeq := allocHost(128)

	rLog := bRLog.F32Slice()
	for i := range rLog {
		rLog[i] = -10.0
	}
	for tok := range T {
		for k := range 10 {
			rLog[tok*512+k] = float32(10 - k)
		}
		bShDot.F32Slice()[tok] = 0.5
	}
	expTab := unsafe.Slice((*isa.ExpertTableEntry)(bExpTab.Ptr), 512)
	for e := range 8 {
		expTab[e] = isa.ExpertTableEntry{BDAGate: 0x1000 + uint64(e)*0x100, BDAUp: 0x2000 + uint64(e)*0x100, BDADown: 0x3000 + uint64(e)*0x100}
	}
	bDoneSeq.U32Slice()[0] = 1

	kRouter, _ := exe.ResolveKernel("GPURouterPlan_B4")
	kWait, _ := exe.ResolveKernel("WaitCPUMiss")
	pcR := isa.GPURouterPushConst{
		RouterAddr:    bRLog.Addr,
		ShGateDotAddr: bShDot.Addr,
		ExpTableAddr:  bExpTab.Addr,
		HitPlanAddr:   bPlan.Addr,
		HitReduceAddr: bRed.Addr,
		HitRangeAddr:  bRange.Addr,
		MoEHeaderAddr: bHdr.Addr,
		RouteOutAddr:  bRouteOut.Addr,
		BatchT:        T,
	}
	pcW := isa.WaitCPUMissPushConst{DoneSeqAddr: bDoneSeq.Addr, MoEHdrAddr: bHdr.Addr}
	rec.Reset()
	if err := rec.DispatchDirectArgs(kRouter, hsa.D3(128, 1, 1), hsa.D3(1, 1, 1), unsafe.Pointer(&pcR), uint64(unsafe.Sizeof(pcR))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kWait, hsa.D3(1, 1, 1), hsa.D3(1, 1, 1), unsafe.Pointer(&pcW), uint64(unsafe.Sizeof(pcW))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}

	hdr := (*isa.MegaMoEHeader)(bHdr.Ptr)
	ro := (*isa.MegaRouteOut)(bRouteOut.Ptr)
	if hdr.TotalHits != 32 || hdr.NumUnique != 8 || hdr.MissCount != 8 || ro.ReadySeq != 1 || ro.MissCount != 8 || hdr.IndirectWait[0] != 1 {
		t.Fatalf("GPURouterPlan_B4 unexpected counts: hdr=%+v ro.ReadySeq=%d ro.MissCount=%d", *hdr, ro.ReadySeq, ro.MissCount)
	}
	if bDoneSeq.U32Slice()[16] != 1 {
		t.Fatalf("WaitCPUMiss did not ack doneSeq[16]=1 (got %d)", bDoneSeq.U32Slice()[16])
	}
	t.Logf("GPURouterPlan_B4 + WaitCPUMiss PASS: hits=%d uniq=%d misses=%d readySeq=%d", hdr.TotalHits, hdr.NumUnique, hdr.MissCount, ro.ReadySeq)

	// 3b. WaitCPUMiss delayed wakeup (verifies s_sleep backoff loop stalls until CPU publishes wantSeq)
	bDoneSeq.U32Slice()[0] = 0
	bDoneSeq.U32Slice()[16] = 0
	rec.Reset()
	if err := rec.DispatchDirectArgs(kWait, hsa.D3(1, 1, 1), hsa.D3(1, 1, 1), unsafe.Pointer(&pcW), uint64(unsafe.Sizeof(pcW))); err != nil {
		t.Fatal(err)
	}
	if err := rec.Upload(); err != nil {
		t.Fatalf("Upload WaitCPUMiss delayed: %v", err)
	}
	waitSig, err := ctx.CreateSignal(1)
	if err != nil {
		t.Fatalf("CreateSignal: %v", err)
	}
	defer waitSig.Destroy()
	if err := rec.SubmitAsync(q, true, hsa.FenceSystem, hsa.FenceSystem, waitSig); err != nil {
		t.Fatalf("SubmitAsync WaitCPUMiss delayed: %v", err)
	}
	time.Sleep(2 * time.Millisecond)
	if got := atomic.LoadUint32(&bDoneSeq.U32Slice()[16]); got != 0 {
		atomic.StoreUint32(&bDoneSeq.U32Slice()[0], 1)
		t.Fatalf("WaitCPUMiss did not stall before doneSeq reached wantSeq: ack=%d", got)
	}
	atomic.StoreUint32(&bDoneSeq.U32Slice()[0], 1)
	if err := waitSig.WaitZero(ctx.TimeoutTicks(5), true); err != nil {
		t.Fatalf("WaitCPUMiss delayed wakeup timed out: %v", err)
	}
	if got := atomic.LoadUint32(&bDoneSeq.U32Slice()[16]); got != 1 {
		t.Fatalf("WaitCPUMiss delayed wakeup ack mismatch: got %d want 1", got)
	}
	t.Log("WaitCPUMiss delayed wakeup PASS")

	// 4. MoE V2 Q2_0 GateUpSwiGLU + Down + ReduceExpertDown (real model dims D=2560, I=640)
	const D = 2560
	const I = 640
	gRaw, gDeq := buildQ2_0(I, D, rng)
	uRaw, uDeq := buildQ2_0(I, D, rng)
	dRaw, dDeq := buildQ2_0(D, I, rng)
	bWG := allocHost(uint64(len(gRaw)))
	bWU := allocHost(uint64(len(uRaw)))
	bWD := allocHost(uint64(len(dRaw)))
	copy(bWG.Bytes(), gRaw)
	copy(bWU.Bytes(), uRaw)
	copy(bWD.Bytes(), dRaw)

	bMX := allocHost(uint64(2 * D * 4))
	bHid := allocHost(uint64(2 * I * 4))
	bDnTmp := allocHost(uint64(2 * D * 4))
	bOutMoE := allocHost(uint64(2 * D * 4))

	mxS := bMX.F32Slice()
	for i := range mxS {
		mxS[i] = float32(rng.Float64()*2 - 1)
	}
	outMoES := bOutMoE.F32Slice()
	for i := range outMoES {
		outMoES[i] = 0.25
	}

	uPlan := unsafe.Slice((*isa.UniqueExpertPlanEntry)(bPlan.Ptr), 1)
	uPlan[0] = isa.UniqueExpertPlanEntry{
		BDAGate: bWG.Addr, BDAUp: bWU.Addr, BDADown: bWD.Addr,
		Count: 2, TokIdx: [4]uint32{0, 1, 0, 0}, HidSlot: [4]uint32{0, 1, 0, 0},
	}
	hRed := unsafe.Slice((*isa.HitReduceEntry)(bRed.Ptr), 2)
	hRed[0] = isa.HitReduceEntry{HidSlot: 0, Weight: 0.6}
	hRed[1] = isa.HitReduceEntry{HidSlot: 1, Weight: 0.4}
	rngs := unsafe.Slice((*isa.BatchTokenRange)(bRange.Ptr), 2)
	rngs[0] = isa.BatchTokenRange{StartHit: 0, EndHit: 1, SharedScale: 0.5}
	rngs[1] = isa.BatchTokenRange{StartHit: 1, EndHit: 2, SharedScale: 0.5}

	kGU, err := exe.ResolveKernel(fmt.Sprintf("MoE_UniqGateUpV2_%d", gguf.TypeQ2_0))
	if err != nil {
		t.Fatal(err)
	}
	kDn, err := exe.ResolveKernel(fmt.Sprintf("MoE_UniqDownV2_%d", gguf.TypeQ2_0))
	if err != nil {
		t.Fatal(err)
	}
	kRed, err := exe.ResolveKernel("reduce_expert_down")
	if err != nil {
		t.Fatal(err)
	}
	pcGU := isa.BatchMultiExpertPushConst{PlanAddr: bPlan.Addr, XAddr: bMX.Addr, OutAddr: bHid.Addr, TotalHits: 1, Rows: I, Cols: D}
	pcDn := isa.BatchMultiExpertPushConst{PlanAddr: bPlan.Addr, XAddr: bHid.Addr, OutAddr: bDnTmp.Addr, TotalHits: 1, Rows: D, Cols: I}
	pcRd := isa.BatchMultiExpertPushConst{PlanAddr: bRed.Addr, RangesAddr: bRange.Addr, XAddr: bDnTmp.Addr, OutAddr: bOutMoE.Addr, TotalHits: 2, Rows: D}
	rec.Reset()
	if err := rec.DispatchDirectArgs(kGU, hsa.D3(128, 1, 1), hsa.D3(I/4, 1, 1), unsafe.Pointer(&pcGU), uint64(unsafe.Sizeof(pcGU))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kDn, hsa.D3(128, 1, 1), hsa.D3(D/16, 1, 1), unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn))); err != nil {
		t.Fatal(err)
	}
	rec.BarrierCompute(false)
	if err := rec.DispatchDirectArgs(kRed, hsa.D3(128, 1, 1), hsa.D3(D/128, 2, 1), unsafe.Pointer(&pcRd), uint64(unsafe.Sizeof(pcRd))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}

	var maxMoEDiff float32
	for tok := range 2 {
		hid := make([]float32, I)
		for r := range I {
			var sg, su float64
			for c := range D {
				sg += float64(gDeq[r*D+c]) * float64(mxS[tok*D+c])
				su += float64(uDeq[r*D+c]) * float64(mxS[tok*D+c])
			}
			hid[r] = siluF32(float32(sg)) * float32(su)
		}
		wt := hRed[tok].Weight
		for r := range D {
			var sd float64
			for c := range I {
				sd += float64(dDeq[r*I+c]) * float64(hid[c])
			}
			want := float32(0.5*0.25) + wt*float32(sd)
			diff := float32(math.Abs(float64(outMoES[tok*D+r] - want)))
			if diff > maxMoEDiff {
				maxMoEDiff = diff
			}
		}
	}
	if maxMoEDiff > 1e-2 {
		t.Fatalf("MoE V2 Q2_0 pipeline mismatch: maxDiff=%.6f", maxMoEDiff)
	}
	t.Logf("MoE V2 Q2_0 (UniqGateUpV2 + UniqDownV2 + ReduceExpertDown) PASS: maxDiff=%.6f", maxMoEDiff)
}

func TestFront4AQ6KRealisticAccuracy(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()

	specs := []rdna4.KernelSpec{
		isa.DequantQ6_KToFP16Spec(),
		isa.BuildMatVecQ6KT1FastSpec(4),
		isa.BuildMatVecQ6KT1FastSpec(8),
		isa.MatVecQ6_K_CoopFP16V2_32RSpec(),
		isa.MatVecQ6_K_CoopWMMA16Spec(),
		isa.MatVecQ6_K_CoopWMMA64Spec(),
	}
	elf := rdna4.BuildMultiHSACO(specs)
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exe.Destroy()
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

	allocHost := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatalf("AllocHostFine(%d): %v", n, err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}

	const (
		rows = 257
		cols = 2560 // sNPairs = 5 (multi-iteration pair_loop!)
		maxT = 12
	)
	rng := rand.New(rand.NewSource(20260401))
	q6Raw, q6Deq := buildQ6_K(rows, cols, rng)
	q6SoA, err := quant.RepackQ6_KToSoA(q6Raw, rows, cols)
	if err != nil {
		t.Fatalf("RepackQ6_KToSoA: %v", err)
	}
	wBuf := allocHost(uint64(len(q6SoA)))
	copy(wBuf.Bytes(), q6SoA)

	// 1. DequantQ6FP16 CPU-ref check
	f16Out := allocHost(uint64(rows * cols * 2))
	pcDQ := isa.QuantPushConst{SrcAddr: wBuf.Addr, DstAddr: f16Out.Addr, Rows: rows, Cols: cols}
	kDQ, err := exe.ResolveKernel("DequantQ6FP16")
	if err != nil {
		t.Fatalf("ResolveKernel(DequantQ6FP16): %v", err)
	}
	rec.Reset()
	if err := rec.DispatchDirectArgs(kDQ, hsa.D3(256, 1, 1), hsa.D3(cols/256, rows, 1), unsafe.Pointer(&pcDQ), uint64(unsafe.Sizeof(pcDQ))); err != nil {
		t.Fatal(err)
	}
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatal(err)
	}
	f16Slice := unsafe.Slice((*uint16)(f16Out.Ptr), rows*cols)
	var maxDQDiff float32
	for i := range q6Deq {
		got := quant.FP16ToF32(f16Slice[i])
		d := float32(math.Abs(float64(got - q6Deq[i])))
		if d > maxDQDiff {
			maxDQDiff = d
		}
	}
	t.Logf("%-28s maxDiff = %.6f (tol 0.0100)", "DequantQ6FP16_257x2560", maxDQDiff)
	if maxDQDiff > 1e-2 || math.IsNaN(float64(maxDQDiff)) {
		t.Fatalf("DequantQ6FP16 failed: maxDiff=%.6f", maxDQDiff)
	}

	// 2. MatVec & Coop multi-pair (cols=2560), odd rows (257), Accum=0 & Accum=1
	x := make([]float32, maxT*cols)
	for i := range x {
		x[i] = float32(rng.Float64()*2 - 1)
	}
	xBuf := allocHost(uint64(len(x) * 4))
	copy(xBuf.F32Slice(), x)
	yInit := make([]float32, maxT*rows)
	for i := range yInit {
		yInit[i] = float32(rng.Float64()*4 - 2)
	}
	yBuf := allocHost(uint64(maxT * rows * 4))

	ref := func(T int, scale float32, accum uint32) []float32 {
		out := make([]float32, T*rows)
		for tok := range T {
			for r := range rows {
				var sum float64
				for c := range cols {
					sum += float64(q6Deq[r*cols+c]) * float64(x[tok*cols+c])
				}
				v := float32(sum) * scale
				if accum != 0 {
					v += yInit[tok*rows+r]
				}
				out[tok*rows+r] = v
			}
		}
		return out
	}

	check := func(name string, got, want []float32, tol float32) {
		var maxDiff float32
		worstIdx := 0
		for i := range want {
			d := float32(math.Abs(float64(got[i] - want[i])))
			if d > maxDiff {
				maxDiff = d
				worstIdx = i
			}
		}
		t.Logf("%-28s maxDiff = %.6f (tol %.4f) worstIdx=%d got=%v want=%v", name, maxDiff, tol, worstIdx, got[worstIdx], want[worstIdx])
		if maxDiff > tol || math.IsNaN(float64(maxDiff)) {
			t.Errorf("%s failed: maxDiff=%.6f > tol=%.6f (idx=%d got=%v want=%v)", name, maxDiff, tol, worstIdx, got[worstIdx], want[worstIdx])
		}
	}

	for _, accum := range []uint32{0, 1} {
		const scale = float32(0.75)
		wantT1 := ref(1, scale, accum)
		wantT4 := ref(4, scale, accum)
		wantT12 := ref(12, scale, accum)

		runMV := func(kName string, gx uint32) []float32 {
			copy(yBuf.F32Slice(), yInit)
			pc := isa.MatVecPushConst{WAddr: wBuf.Addr, XAddr: xBuf.Addr, YAddr: yBuf.Addr, Rows: rows, Cols: cols, Scale: scale, Accum: accum}
			k, err := exe.ResolveKernel(kName)
			if err != nil {
				t.Fatalf("ResolveKernel(%s): %v", kName, err)
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(k, hsa.D3(128, 1, 1), hsa.D3(gx, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			out := make([]float32, rows)
			copy(out, yBuf.F32Slice()[:rows])
			return out
		}
		runCoop := func(kName string, gx, batchT uint32) []float32 {
			copy(yBuf.F32Slice(), yInit)
			pc := isa.MatVecCoopPushConst{WAddr: wBuf.Addr, XAddr: xBuf.Addr, YAddr: yBuf.Addr, Rows: rows, Cols: cols, Scale: scale, Accum: accum, BatchT: batchT}
			k, err := exe.ResolveKernel(kName)
			if err != nil {
				t.Fatalf("ResolveKernel(%s): %v", kName, err)
			}
			rec.Reset()
			if err := rec.DispatchDirectArgs(k, hsa.D3(128, 1, 1), hsa.D3(gx, 1, 1), unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc))); err != nil {
				t.Fatal(err)
			}
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			out := make([]float32, batchT*rows)
			copy(out, yBuf.F32Slice()[:batchT*rows])
			return out
		}

		sfx := fmt.Sprintf("_acc%d", accum)
		check("T1_16R"+sfx, runMV("MatVecQ6K_T1_16R", (rows+15)/16), wantT1, 5e-3)
		check("T1_32R"+sfx, runMV("MatVecQ6K_T1_32R", (rows+31)/32), wantT1, 5e-3)
		check("CoopV2_2R_T4"+sfx, runCoop("MatVecQ6K_CoopV2_4W_2R", (rows+7)/8, 4), wantT4, 0.25)
		check("CoopWMMA_16R_T12"+sfx, runCoop("MatVecQ6K_CoopWMMA_16R", (rows+15)/16, 12), wantT12, 0.25)
		check("CoopWMMA_64R_T12"+sfx, runCoop("MatVecQ6K_CoopWMMA_64R", (rows+63)/64, 12), wantT12, 0.25)
	}
}
