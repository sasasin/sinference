package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

func TestStructuralGPUKernels(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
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

	makeF32Buf := func(data []float32) (*vk.Buffer, []float32) {
		b, err := ctx.CreateBuffer(uint64(len(data)*4), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, _ := ctx.MapBuffer(b)
		sl := unsafe.Slice((*float32)(p), len(data))
		copy(sl, data)
		return b, sl
	}

	// 1. Test HCWriteNormShader (with prevOut + ESP + RMSNorm)
	t.Run("HCWriteNorm+ESP", func(t *testing.T) {
		pipe, err := ctx.CreateComputePipeline(HCWriteNormShader(), uint32(unsafe.Sizeof(HCWriteNormPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pipe)

		const D = 2560
		R := make([]float32, 4*D)
		normW := make([]float32, 4*D)
		prevOut := make([]float32, D)
		prevInj := []float32{0.5, -0.3, 1.2, -0.8}
		espDir := make([]float32, D)
		var normSq float64
		for i := range espDir {
			espDir[i] = float32(((i*7)%11)-5) * 0.1
			normSq += float64(espDir[i]) * float64(espDir[i])
		}
		invN := float32(1.0 / math.Sqrt(normSq))
		for i := range espDir {
			espDir[i] *= invN
			prevOut[i] = float32(((i*13)%17)-8) * 0.05
		}
		for i := range R {
			R[i] = float32(((i*19)%23)-11) * 0.03
			normW[i] = 1.0 + float32((i%9)-4)*0.02
		}

		// CPU ref
		refR := append([]float32(nil), R...)
		refXN := make([]float32, 4*D)
		for c := 0; c < 4; c++ {
			sc := float32(2.0 / (1.0 + math.Exp(-float64(prevInj[c])/4.0)))
			off := c * D
			var dot float64
			for d := 0; d < D; d++ {
				refR[off+d] += prevOut[d] * sc
				dot += float64(refR[off+d]) * float64(espDir[d])
			}
			var sq float64
			for d := 0; d < D; d++ {
				refR[off+d] -= float32(dot) * espDir[d]
				sq += float64(refR[off+d]) * float64(refR[off+d])
			}
			rs := float32(1.0 / math.Sqrt(sq/float64(D)+1e-6))
			for d := 0; d < D; d++ {
				refXN[off+d] = refR[off+d] * normW[off+d] * rs
			}
		}

		bR, slR := makeF32Buf(R)
		defer ctx.DestroyBuffer(bR)
		bXN, slXN := makeF32Buf(make([]float32, 4*D))
		defer ctx.DestroyBuffer(bXN)
		bNW, _ := makeF32Buf(normW)
		defer ctx.DestroyBuffer(bNW)
		bPO, _ := makeF32Buf(prevOut)
		defer ctx.DestroyBuffer(bPO)
		bPI, _ := makeF32Buf(prevInj)
		defer ctx.DestroyBuffer(bPI)
		bESP, _ := makeF32Buf(espDir)
		defer ctx.DestroyBuffer(bESP)

		pc := HCWriteNormPushConst{
			RAddr: bR.BDA, XNAddr: bXN.BDA, NormWAddr: bNW.BDA,
			PrevOutAddr: bPO.BDA, PrevInjAddr: bPI.BDA, ESPDirAddr: bESP.BDA,
			D: D, HasPrev: 1, DoNorm: 1, ESPScale: 1.0,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 4, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		maxDiff := 0.0
		for i := range refXN {
			if d := math.Abs(float64(slXN[i] - refXN[i])); d > maxDiff {
				maxDiff = d
			}
			if d := math.Abs(float64(slR[i] - refR[i])); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-4 {
			t.Fatalf("HCWriteNorm+ESP maxDiff=%v", maxDiff)
		}
		t.Logf("HCWriteNorm+ESP maxDiff=%.2e OK", maxDiff)
	})

	// 2. Test SiLUDiv4, HCMixUp, SwiGLU, VecAddScaled, GDNConv, GDNL2Norm, GDNRecurrence, QSANormRoPEKV, QSAAttention compile cleanly!
	pipes := []struct {
		name string
		code []uint32
		pcSz uint32
	}{
		{"SiLUDiv4", SiLUDiv4Shader(), uint32(unsafe.Sizeof(ElemPushConst{}))},
		{"HCMixUp", HCMixUpShader(), uint32(unsafe.Sizeof(ElemPushConst{}))},
		{"SwiGLU", SwiGLUShader(), uint32(unsafe.Sizeof(ElemPushConst{}))},
		{"VecAddScaled", VecAddScaledShader(), uint32(unsafe.Sizeof(ElemPushConst{}))},
		{"GDNConv", GDNConvShader(), uint32(unsafe.Sizeof(GDNConvPushConst{}))},
		{"GDNL2Norm", GDNL2NormShader(), 16},
		{"GDNRecurrence", GDNRecurrenceShader(), uint32(unsafe.Sizeof(GDNRecurrencePushConst{}))},
		{"QSANormRoPEKV", QSANormRoPEKVShader(), uint32(unsafe.Sizeof(QSANormRoPEKVPushConst{}))},
		{"QSAAttention", QSAAttentionShader(), uint32(unsafe.Sizeof(QSAAttentionPushConst{}))},
	}
	for _, p := range pipes {
		t.Run("Compile_"+p.name, func(t *testing.T) {
			cp, err := ctx.CreateComputePipeline(p.code, p.pcSz, 32)
			if err != nil {
				t.Fatalf("CreateComputePipeline(%s): %v", p.name, err)
			}
			ctx.DestroyComputePipeline(cp)
		})
	}
}
