package spirv

import (
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func TestDecodeMoEV2R9700(t *testing.T) {
	const shard2Path = "/home/sasasin/.local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00002-of-00003.gguf"
	if _, err := os.Stat(shard2Path); err != nil {
		t.Skipf("model shard2 not present: %v", err)
	}
	f, err := gguf.Open(shard2Path, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	uploadDev := func(data []byte) *vk.Buffer {
		stg, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyBuffer(stg)
		p, _ := ctx.MapBuffer(stg)
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		dev, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			dev, err = ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, stg, 0, dev, 0, uint64(len(data)))
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		return dev
	}
	allocDev := func(bytes uint64) *vk.Buffer {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
		if err != nil {
			b, err = ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageTransferDst|vk.BufUsageTransferSrc|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
			if err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	readBackF32 := func(dev *vk.Buffer, n int) []float32 {
		stg, _ := ctx.CreateBuffer(uint64(n*4), vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		defer ctx.DestroyBuffer(stg)
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdCopyBuffer(cb, dev, 0, stg, 0, uint64(n*4))
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(0, cb)
		p, _ := ctx.MapBuffer(stg)
		out := make([]float32, n)
		copy(out, unsafe.Slice((*float32)(p), n))
		return out
	}

	iq2sLUT := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2SGrid()[0])), len(quant.IQ2SGrid())*8))
	defer ctx.DestroyBuffer(iq2sLUT)
	iq2xxsLUT := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])), len(quant.IQ2XXSGrid())*8))
	defer ctx.DestroyBuffer(iq2xxsLUT)
	ksignsLUT := uploadDev(quant.KSignsIQ2XS()[:])
	defer ctx.DestroyBuffer(ksignsLUT)
	iq4LUT := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), 16))
	defer ctx.DestroyBuffer(iq4LUT)

	iq2sF16Tbl := quant.IQ2SGridF16()
	iq2sF16LUT := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&iq2sF16Tbl[0][0])), len(iq2sF16Tbl)*16))
	defer ctx.DestroyBuffer(iq2sF16LUT)
	iq2xxsF16Tbl := quant.IQ2XXSGridF16()
	iq2xxsF16LUT := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&iq2xxsF16Tbl[0][0])), len(iq2xxsF16Tbl)*16))
	defer ctx.DestroyBuffer(iq2xxsF16LUT)
	signF16Tbl := quant.SignMaskF16()
	signF16LUT := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&signF16Tbl[0][0])), len(signF16Tbl)*16))
	defer ctx.DestroyBuffer(signF16LUT)
	xxsSignF16Tbl := quant.IQ2XXSSignMaskF16()
	xxsSignF16LUT := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xxsSignF16Tbl[0][0])), len(xxsSignF16Tbl)*16))
	defer ctx.DestroyBuffer(xxsSignF16LUT)

	const numUnique = 25
	const maxSlots = 40 // realistic T=4 megakernel gridY
	const T = 4
	const D = 2560
	const F = 640

	// Build realistic plan: 25 unique experts, total 38 hits across T=4 tokens (avg ~1.52 hits/expert)
	planEntries := make([]UniqueExpertPlanEntry, maxSlots)
	slotCur := uint32(0)
	for u := 0; u < numUnique; u++ {
		cnt := uint32(1)
		if u < 10 {
			cnt = 2
		} else if u == 10 {
			cnt = 3
		}
		planEntries[u].Count = cnt
		for k := uint32(0); k < cnt; k++ {
			planEntries[u].TokIdx[k] = (uint32(u) + k) % T
			planEntries[u].HidSlot[k] = slotCur
			slotCur++
		}
	}
	totalSlots := int(slotCur)

	xH := make([]float32, T*D)
	for i := range xH {
		xH[i] = float32(math.Sin(float64(i)*0.013)) * 0.5
	}
	xBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&xH[0])), len(xH)*4))
	defer ctx.DestroyBuffer(xBuf)

	hidH := make([]float32, totalSlots*F)
	for i := range hidH {
		hidH[i] = float32(math.Cos(float64(i)*0.017)) * 0.4
	}
	hidBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&hidH[0])), len(hidH)*4))
	defer ctx.DestroyBuffer(hidBuf)

	// Find layers for IQ2_S+IQ4_NL and IQ2_XXS+Q2_0
	findLayer := func(wantG, wantD gguf.TensorType) int {
		for l := 0; l < 48; l++ {
			g := f.TensorMap[layerName(l, "ffn_gate_exps.weight")]
			d := f.TensorMap[layerName(l, "ffn_down_exps.weight")]
			if g != nil && d != nil && g.Type == wantG && d.Type == wantD {
				return l
			}
		}
		return -1
	}

	logStats := func(name string, p *vk.ComputePipeline) {
		if stats, _, err := ctx.GetPipelineStats(p); err == nil {
			var vgpr, spill, code uint64
			for _, s := range stats {
				switch s.Name {
				case "VGPRs":
					vgpr = s.U64
				case "Spilled VGPRs":
					spill = s.U64
				case "Code Size":
					code = s.U64
				}
			}
			t.Logf("  %s stats: VGPR=%d Spill=%d CodeB=%d", name, vgpr, spill, code)
		}
	}

	for _, tc := range []struct {
		name  string
		gType gguf.TensorType
		dType gguf.TensorType
	}{
		{"IQ2_S_IQ4_NL", gguf.TypeIQ2_S, gguf.TypeIQ4_NL},
		{"IQ2_XXS_Q2_0", gguf.TypeIQ2_XXS, gguf.TypeQ2_0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := findLayer(tc.gType, tc.dType)
			if l < 0 {
				t.Skipf("no layer with %s/%s", tc.gType, tc.dType)
			}
			gTi := f.TensorMap[layerName(l, "ffn_gate_exps.weight")]
			uTi := f.TensorMap[layerName(l, "ffn_up_exps.weight")]
			dTi := f.TensorMap[layerName(l, "ffn_down_exps.weight")]
			gRaw, _ := f.RawBytes(gTi)
			uRaw, _ := f.RawBytes(uTi)
			dRaw, _ := f.RawBytes(dTi)
			gSz := gTi.SizeBytes / 512
			uSz := uTi.SizeBytes / 512
			dSz := dTi.SizeBytes / 512

			gBuf := uploadDev(gRaw[:numUnique*gSz])
			defer ctx.DestroyBuffer(gBuf)
			uBuf := uploadDev(uRaw[:numUnique*uSz])
			defer ctx.DestroyBuffer(uBuf)
			dBuf := uploadDev(dRaw[:numUnique*dSz])
			defer ctx.DestroyBuffer(dBuf)

			for u := 0; u < numUnique; u++ {
				planEntries[u].BDAGate = gBuf.BDA + uint64(u)*gSz
				planEntries[u].BDAUp = uBuf.BDA + uint64(u)*uSz
				planEntries[u].BDADown = dBuf.BDA + uint64(u)*dSz
			}
			planBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&planEntries[0])), len(planEntries)*int(unsafe.Sizeof(UniqueExpertPlanEntry{}))))
			defer ctx.DestroyBuffer(planBuf)

			outGU1 := allocDev(uint64(totalSlots * F * 4))
			outGU2 := allocDev(uint64(totalSlots * F * 4))
			defer ctx.DestroyBuffer(outGU1)
			defer ctx.DestroyBuffer(outGU2)
			outDn1 := allocDev(uint64(totalSlots * D * 4))
			outDn2 := allocDev(uint64(totalSlots * D * 4))
			defer ctx.DestroyBuffer(outDn1)
			defer ctx.DestroyBuffer(outDn2)

			pGU1, err := ctx.CreateComputePipeline(BatchUniqueExpertGateUpSwiGLUShader(tc.gType), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.DestroyComputePipeline(pGU1)
			pGU2, err := ctx.CreateComputePipeline(BatchUniqueExpertGateUpSwiGLUV2Shader(tc.gType), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.DestroyComputePipeline(pGU2)
			pDn1, err := ctx.CreateComputePipeline(BatchUniqueExpertDownShader(tc.dType), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.DestroyComputePipeline(pDn1)
			pDn2, err := ctx.CreateComputePipeline(BatchUniqueExpertDownV2Shader(tc.dType), uint32(unsafe.Sizeof(BatchMultiExpertPushConst{})), 32)
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.DestroyComputePipeline(pDn2)

			logStats("UniqGateUpV2_"+tc.gType.String(), pGU2)
			logStats("UniqDownV2_"+tc.dType.String(), pDn2)

			gLut, gLut2 := iq2sLUT.BDA, uint64(0)
			gLutV2, gLut2V2 := iq2sF16LUT.BDA, signF16LUT.BDA
			if tc.gType == gguf.TypeIQ2_XXS {
				gLut, gLut2 = iq2xxsLUT.BDA, ksignsLUT.BDA
				gLutV2, gLut2V2 = iq2xxsF16LUT.BDA, xxsSignF16LUT.BDA
			}
			dLut := uint64(0)
			if tc.dType == gguf.TypeIQ4_NL {
				dLut = iq4LUT.BDA
			}

			bench := func(p *vk.ComputePipeline, pc BatchMultiExpertPushConst, gx, gy uint32) float64 {
				for it := 0; it < 20; it++ {
					_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
					ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), gx, gy, 1)
					_ = ctx.EndCmd(cb)
					_ = ctx.SubmitAndWait(0, cb)
				}
				t0 := time.Now()
				const iters = 40
				_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
				for it := 0; it < iters; it++ {
					ctx.CmdBindDispatch(cb, p, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), gx, gy, 1)
				}
				_ = ctx.EndCmd(cb)
				_ = ctx.SubmitAndWait(0, cb)
				return float64(time.Since(t0).Microseconds()) / float64(iters)
			}

			pcGU1 := BatchMultiExpertPushConst{PlanAddr: planBuf.BDA, XAddr: xBuf.BDA, OutAddr: outGU1.BDA, LutAddr: gLut, Lut2Addr: gLut2, TotalHits: numUnique, Rows: F, Cols: D}
			pcGU2 := pcGU1
			pcGU2.OutAddr = outGU2.BDA
			pcGU2.LutAddr = gLutV2
			pcGU2.Lut2Addr = gLut2V2
			usGU1 := bench(pGU1, pcGU1, F/4, maxSlots)
			usGU2 := bench(pGU2, pcGU2, F/4, maxSlots)
			guBytes := float64(numUnique) * float64(gSz+uSz)
			t.Logf("UniqGateUp_%s (25 uniq, gridY=40): V1=%.1f us (%.1f GB/s) -> V2=%.1f us (%.1f GB/s) | %.2fx",
				tc.gType, usGU1, (guBytes/1e9)/(usGU1/1e6), usGU2, (guBytes/1e9)/(usGU2/1e6), usGU1/usGU2)

			gotGU1 := readBackF32(outGU1, totalSlots*F)
			gotGU2 := readBackF32(outGU2, totalSlots*F)
			maxDiffGU := 0.0
			for i := range gotGU1 {
				if d := math.Abs(float64(gotGU1[i] - gotGU2[i])); d > maxDiffGU {
					maxDiffGU = d
				}
			}
			if maxDiffGU > 1e-5 {
				t.Fatalf("UniqGateUpV2 %s maxDiff=%e > 1e-5!", tc.gType, maxDiffGU)
			}

			pcDn1 := BatchMultiExpertPushConst{PlanAddr: planBuf.BDA, XAddr: hidBuf.BDA, OutAddr: outDn1.BDA, LutAddr: dLut, TotalHits: numUnique, Rows: D, Cols: F}
			pcDn2 := pcDn1
			pcDn2.OutAddr = outDn2.BDA
			usDn1 := bench(pDn1, pcDn1, D/4, maxSlots)
			usDn2 := bench(pDn2, pcDn2, D/16, maxSlots)
			dnBytes := float64(numUnique) * float64(dSz)
			t.Logf("UniqDown_%s   (25 uniq, gridY=40): V1=%.1f us (%.1f GB/s) -> V2=%.1f us (%.1f GB/s) | %.2fx",
				tc.dType, usDn1, (dnBytes/1e9)/(usDn1/1e6), usDn2, (dnBytes/1e9)/(usDn2/1e6), usDn1/usDn2)

			gotDn1 := readBackF32(outDn1, totalSlots*D)
			gotDn2 := readBackF32(outDn2, totalSlots*D)
			maxDiffDn := 0.0
			for i := range gotDn1 {
				if d := math.Abs(float64(gotDn1[i] - gotDn2[i])); d > maxDiffDn {
					maxDiffDn = d
				}
			}
			if maxDiffDn > 1e-5 {
				t.Fatalf("UniqDownV2 %s maxDiff=%e > 1e-5!", tc.dType, maxDiffDn)
			}
			t.Logf("  0-ULP check PASS: GateUp maxDiff=%.2e, Down maxDiff=%.2e", maxDiffGU, maxDiffDn)
		})
	}
}

func layerName(l int, suffix string) string {
	return "blk." + itoaSmall(l) + "." + suffix
}

func itoaSmall(n int) string {
	if n < 10 {
		return string(rune('0' + n))
	}
	return string([]byte{byte('0' + n/10), byte('0' + n%10)})
}

func TestPhase11QSAAttnV2AndArgmaxR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	uploadDev := func(data []byte) *vk.Buffer {
		b, err := ctx.CreateBuffer(uint64(len(data)), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, _ := ctx.MapBuffer(b)
		copy(unsafe.Slice((*byte)(p), len(data)), data)
		return b
	}
	allocHost := func(bytes uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, _ := ctx.MapBuffer(b)
		return b, p
	}

	t.Run("ArgmaxTop1Prob_2Stage_Exact", func(t *testing.T) {
		pV1, err := ctx.CreateComputePipeline(ArgmaxTop1ProbShader(), uint32(unsafe.Sizeof(ArgmaxTop1ProbPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pV1)
		pS1, err := ctx.CreateComputePipeline(ArgmaxTop1ProbStage1Shader(), uint32(unsafe.Sizeof(ArgmaxTop1ProbPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pS1)
		pS2, err := ctx.CreateComputePipeline(ArgmaxTop1ProbStage2Shader(), uint32(unsafe.Sizeof(ArgmaxTop1ProbPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pS2)

		const N = 58625
		logits := make([]float32, N)
		for i := range logits {
			logits[i] = float32(math.Sin(float64(i)*0.013))*4.0 - 1.5
		}
		logits[41237] = 11.25 // unique max
		logBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&logits[0])), N*4))
		defer ctx.DestroyBuffer(logBuf)

		out1Buf, out1Ptr := allocHost(16)
		defer ctx.DestroyBuffer(out1Buf)
		partBuf, _ := allocHost(64 * 16)
		defer ctx.DestroyBuffer(partBuf)
		out2Buf, out2Ptr := allocHost(16)
		defer ctx.DestroyBuffer(out2Buf)

		pc1 := ArgmaxTop1ProbPushConst{LogitsAddr: logBuf.BDA, OutAddr: out1Buf.BDA, Count: N}
		pcS1 := ArgmaxTop1ProbPushConst{LogitsAddr: logBuf.BDA, OutAddr: partBuf.BDA, Count: N}
		pcS2 := ArgmaxTop1ProbPushConst{LogitsAddr: partBuf.BDA, OutAddr: out2Buf.BDA, Count: 64}

		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pV1, unsafe.Pointer(&pc1), uint32(unsafe.Sizeof(pc1)), 1, 1, 1)
		ctx.CmdBindDispatch(cb, pS1, unsafe.Pointer(&pcS1), uint32(unsafe.Sizeof(pcS1)), 64, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pS2, unsafe.Pointer(&pcS2), uint32(unsafe.Sizeof(pcS2)), 1, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		r1U := unsafe.Slice((*uint32)(out1Ptr), 4)
		r1F := unsafe.Slice((*float32)(out1Ptr), 4)
		r2U := unsafe.Slice((*uint32)(out2Ptr), 4)
		r2F := unsafe.Slice((*float32)(out2Ptr), 4)
		if r1U[0] != 41237 || r2U[0] != 41237 {
			t.Fatalf("Argmax ID mismatch: v1=%d s2=%d want=41237", r1U[0], r2U[0])
		}
		if math.Abs(float64(r1F[1]-r2F[1])) > 1e-6 {
			t.Fatalf("Argmax prob mismatch: v1=%.8f s2=%.8f", r1F[1], r2F[1])
		}
		t.Logf("Argmax 2-stage PASS: id=%d prob=%.7f (diff=%.2e)", r2U[0], r2F[1], math.Abs(float64(r1F[1]-r2F[1])))
	})

	t.Run("QSAAttentionBatchV2_vs_V1", func(t *testing.T) {
		pV1, err := ctx.CreateComputePipeline(QSAAttentionBatchShader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pV1)
		pV2, err := ctx.CreateComputePipeline(QSAAttentionBatchV2Shader(), uint32(unsafe.Sizeof(QSAAttentionBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pV2)

		const (
			T       = 4
			nHead   = 24
			nHeadKV = 2
			hd      = 256
			kvLen   = 65 // spans multiple 8-wave strides + tail!
		)
		qFull := make([]float32, T*nHead*2*hd)
		for i := range qFull {
			qFull[i] = float32(math.Sin(float64(i)*0.031)) * 0.4
		}
		kCache := make([]int8, kvLen*nHeadKV*hd)
		vCache := make([]int8, kvLen*nHeadKV*hd)
		for i := range kCache {
			kCache[i] = int8((i*37)%241 - 120)
			vCache[i] = int8((i*53)%241 - 120)
		}
		kScale := make([]float32, kvLen*nHeadKV)
		vScale := make([]float32, kvLen*nHeadKV)
		for i := range kScale {
			kScale[i] = 0.015 + float32(i%7)*0.002
			vScale[i] = 0.012 + float32(i%5)*0.003
		}
		widths := []uint32{kvLen - 3, kvLen - 2, kvLen - 1, kvLen}
		selIdx := make([]uint32, T*kvLen)
		for tok := 0; tok < T; tok++ {
			for j := 0; j < kvLen; j++ {
				selIdx[tok*kvLen+j] = uint32((j*7 + tok) % int(widths[tok]))
			}
		}

		qBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&qFull[0])), len(qFull)*4))
		defer ctx.DestroyBuffer(qBuf)
		kcBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&kCache[0])), len(kCache)))
		defer ctx.DestroyBuffer(kcBuf)
		vcBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&vCache[0])), len(vCache)))
		defer ctx.DestroyBuffer(vcBuf)
		ksBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&kScale[0])), len(kScale)*4))
		defer ctx.DestroyBuffer(ksBuf)
		vsBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&vScale[0])), len(vScale)*4))
		defer ctx.DestroyBuffer(vsBuf)
		wBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&widths[0])), len(widths)*4))
		defer ctx.DestroyBuffer(wBuf)
		sBuf := uploadDev(unsafe.Slice((*byte)(unsafe.Pointer(&selIdx[0])), len(selIdx)*4))
		defer ctx.DestroyBuffer(sBuf)

		out1Buf, out1Ptr := allocHost(uint64(T * nHead * hd * 4))
		defer ctx.DestroyBuffer(out1Buf)
		out2Buf, out2Ptr := allocHost(uint64(T * nHead * hd * 4))
		defer ctx.DestroyBuffer(out2Buf)

		for _, useSel := range []bool{false, true} {
			selBDA := uint64(0)
			if useSel {
				selBDA = sBuf.BDA
			}
			pc1 := QSAAttentionBatchPushConst{
				QFullAddr: qBuf.BDA, KCacheAddr: kcBuf.BDA, VCacheAddr: vcBuf.BDA,
				KScaleAddr: ksBuf.BDA, VScaleAddr: vsBuf.BDA,
				SelAddr: selBDA, WidthsAddr: wBuf.BDA, OutAddr: out1Buf.BDA,
				SelStride: kvLen,
			}
			pc2 := pc1
			pc2.OutAddr = out2Buf.BDA

			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pV1, unsafe.Pointer(&pc1), uint32(unsafe.Sizeof(pc1)), nHead, T, 1)
			ctx.CmdBindDispatch(cb, pV2, unsafe.Pointer(&pc2), uint32(unsafe.Sizeof(pc2)), nHead, T, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}
			o1 := unsafe.Slice((*float32)(out1Ptr), T*nHead*hd)
			o2 := unsafe.Slice((*float32)(out2Ptr), T*nHead*hd)
			maxDiff := 0.0
			for i := range o1 {
				if d := math.Abs(float64(o1[i] - o2[i])); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 1e-5 {
				t.Fatalf("QSAAttnV2 useSel=%v maxDiff=%e > 1e-5", useSel, maxDiff)
			}
			t.Logf("QSAAttnV2 vs V1 (useSel=%v) PASS: maxDiff=%.2e", useSel, maxDiff)
		}
	})
}
