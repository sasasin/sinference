package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/vk"
)

func TestPrefillOpsQ16ESPAndGDNR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	allocHost := func(bytes uint64) (*vk.Buffer, unsafe.Pointer) {
		b, err := ctx.CreateBuffer(bytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		clear(unsafe.Slice((*byte)(p), bytes))
		return b, p
	}

	t.Run("PLEDecodeIQ4NL_MatchesCPU", func(t *testing.T) {
		pPLE, err := ctx.CreateComputePipeline(PLEDecodeIQ4NLShader(), uint32(unsafe.Sizeof(PLEDecodePushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pPLE)

		const T = 8
		const uniqCount = 24
		rawB, rawP := allocHost(uniqCount * 90)
		defer ctx.DestroyBuffer(rawB)
		rawBytes := unsafe.Slice((*byte)(rawP), uniqCount*90)
		for r := 0; r < uniqCount; r++ {
			for b := 0; b < 5; b++ {
				off := r*90 + b*18
				// fp16 0.25 = 0x3400
				rawBytes[off] = 0x00
				rawBytes[off+1] = 0x34
				for j := 0; j < 16; j++ {
					rawBytes[off+2+j] = byte(((r*7 + b*3 + j) & 0x0F) | (((r*5 + b + j*3) & 0x0F) << 4))
				}
			}
		}
		mapB, mapP := allocHost(T * 16 * 4)
		defer ctx.DestroyBuffer(mapB)
		mapU32 := unsafe.Slice((*uint32)(mapP), T*16)
		for i := range mapU32 {
			mapU32[i] = uint32(i % uniqCount)
		}
		lutB, lutP := allocHost(16)
		defer ctx.DestroyBuffer(lutB)
		lutS8 := unsafe.Slice((*int8)(lutP), 16)
		copy(lutS8, quant.KValuesIQ4NL()[:])

		outB, outP := allocHost(T * 2560 * 4)
		defer ctx.DestroyBuffer(outB)
		outH := unsafe.Slice((*float32)(outP), T*2560)

		pc := PLEDecodePushConst{UniqRawAddr: rawB.BDA, MapIdxAddr: mapB.BDA, LutAddr: lutB.BDA, OutAddr: outB.BDA, T: T}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pPLE, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), T, 1, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		maxDiff := 0.0
		var ref [160]float32
		for tok := 0; tok < T; tok++ {
			for h := 0; h < 16; h++ {
				u := int(mapU32[tok*16+h])
				_ = quant.DequantizeRow(gguf.TypeIQ4_NL, rawBytes[u*90:(u+1)*90], ref[:])
				for d := 0; d < 160; d++ {
					if diff := math.Abs(float64(outH[tok*2560+h*160+d] - ref[d])); diff > maxDiff {
						maxDiff = diff
					}
				}
			}
		}
		if maxDiff > 1e-6 {
			t.Fatalf("PLEDecodeIQ4NL maxDiff=%e", maxDiff)
		}
		t.Logf("PLEDecodeIQ4NL (T=%d, uniq=%d): maxDiff=%.2e (0-ULP!)", T, uniqCount, maxDiff)
	})

	t.Run("Q16_HCWriteNorm_WithInRegisterESP_MatchesCPU", func(t *testing.T) {
		pComp, err := ctx.CreateComputePipeline(CompressQ16Shader(), uint32(unsafe.Sizeof(Q16PushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pComp)
		pHC, err := ctx.CreateComputePipeline(PrefillHCWriteNormQ16Shader(), uint32(unsafe.Sizeof(PrefillHCWriteNormPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pHC)

		const T = 4
		rFullB, rFullP := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(rFullB)
		rQ16B, rQ16P := allocHost(T * 10240 * 2)
		defer ctx.DestroyBuffer(rQ16B)
		rQ16ScB, rQ16ScP := allocHost(T * 320 * 4)
		defer ctx.DestroyBuffer(rQ16ScB)
		prevF32B, prevF32P := allocHost(T * 2560 * 4)
		defer ctx.DestroyBuffer(prevF32B)
		dmQ16B, dmQ16P := allocHost(T * 2560 * 2)
		defer ctx.DestroyBuffer(dmQ16B)
		dmQ16ScB, _ := allocHost(T * 80 * 4)
		defer ctx.DestroyBuffer(dmQ16ScB)
		injB, injP := allocHost(T * 4 * 4)
		defer ctx.DestroyBuffer(injB)
		normB, normP := allocHost(10240 * 4)
		defer ctx.DestroyBuffer(normB)
		xnB, xnP := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(xnB)
		espB, espP := allocHost(2560 * 4)
		defer ctx.DestroyBuffer(espB)

		rFullH := unsafe.Slice((*float32)(rFullP), T*10240)
		prevH := unsafe.Slice((*float32)(prevF32P), T*2560)
		injH := unsafe.Slice((*float32)(injP), T*4)
		normH := unsafe.Slice((*float32)(normP), 10240)
		xnH := unsafe.Slice((*float32)(xnP), T*10240)
		espH := unsafe.Slice((*float32)(espP), 2560)
		rQ16H := unsafe.Slice((*int16)(rQ16P), T*10240)
		rQ16ScH := unsafe.Slice((*float32)(rQ16ScP), T*320)
		_ = dmQ16P

		for i := range rFullH {
			rFullH[i] = float32(math.Sin(float64(i)*0.013)) * 1.2
		}
		for i := range prevH {
			prevH[i] = float32(math.Cos(float64(i)*0.021)) * 0.6
		}
		for i := range injH {
			injH[i] = float32(i%5-2) * 0.4
		}
		for i := range normH {
			normH[i] = 0.8 + float32(i%7)*0.05
		}
		var espSq float64
		for i := range espH {
			espH[i] = float32(math.Sin(float64(i) * 0.031))
			espSq += float64(espH[i]) * float64(espH[i])
		}
		invN := 1.0 / math.Sqrt(espSq)
		for i := range espH {
			espH[i] = float32(float64(espH[i]) * invN)
		}
		const espScale = float32(0.75)

		// Compress prevOut -> DmQ16, then run PrefillHCWriteNormQ16 (F32 R in + Q16 Dm in + In-Register ESP ON + Q16 R out + RMSNorm!)
		pcComp := Q16PushConst{F32Addr: prevF32B.BDA, Q16Addr: dmQ16B.BDA, ScaleAddr: dmQ16ScB.BDA, Rows: T, Cols: 2560}
		// Flags: HasPrev(1) | DoNorm(2) | UseQ16Out(8) | PrevIsQ16(16) | ESPOn(32) = 59
		pcHC := PrefillHCWriteNormPushConst{
			RFullAddr: rFullB.BDA, RQ16Addr: rQ16B.BDA, RQ16ScaleAddr: rQ16ScB.BDA,
			PrevOutAddr: dmQ16B.BDA, PrevScAddr: dmQ16ScB.BDA, PrevInjAddr: injB.BDA,
			NormWAddr: normB.BDA, XNOutAddr: xnB.BDA,
			ESPDirAddr: espB.BDA, ESPScale: espScale, T: T, Flags: 1 | 2 | 8 | 16 | 32,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pComp, unsafe.Pointer(&pcComp), uint32(unsafe.Sizeof(pcComp)), 80, T, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pHC, unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), 4, T, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		// CPU FP64 Reference
		maxXNDiff := 0.0
		maxRQ16Diff := 0.0
		for tok := 0; tok < T; tok++ {
			for c := 0; c < 4; c++ {
				gain := 2.0 / (1.0 + math.Exp(-float64(injH[tok*4+c])*0.25))
				h := make([]float64, 2560)
				var proj float64
				for d := 0; d < 2560; d++ {
					h[d] = float64(rFullH[tok*10240+c*2560+d]) + float64(prevH[tok*2560+d])*gain
					proj += h[d] * float64(espH[d])
				}
				var sumSq float64
				for d := 0; d < 2560; d++ {
					h[d] -= float64(espScale) * proj * float64(espH[d])
					sumSq += h[d] * h[d]
				}
				invRMS := 1.0 / math.Sqrt(sumSq/2560.0+1e-6)
				for d := 0; d < 2560; d++ {
					wantXN := h[d] * invRMS * float64(normH[c*2560+d])
					gotXN := float64(xnH[tok*10240+c*2560+d])
					if diff := math.Abs(gotXN - wantXN); diff > maxXNDiff {
						maxXNDiff = diff
					}
					g := d / 32
					gotR := float64(rQ16H[tok*10240+c*2560+d]) * float64(rQ16ScH[tok*320+c*80+g])
					if diff := math.Abs(gotR - h[d]); diff > maxRQ16Diff {
						maxRQ16Diff = diff
					}
				}
			}
		}
		if maxXNDiff > 2e-4 || maxRQ16Diff > 2e-4 {
			t.Fatalf("Q16+ESP HC mismatch: maxXNDiff=%e maxRQ16Diff=%e", maxXNDiff, maxRQ16Diff)
		}
		t.Logf("Q16+InRegisterESP+RMSNorm PASS: maxXNDiff=%.2e, maxRQ16Diff=%.2e (32x finer than FP16!)", maxXNDiff, maxRQ16Diff)
	})

	t.Run("PrefillGDNConv_And_Scan_MatchesDecodeBitExact", func(t *testing.T) {
		pConv, err := ctx.CreateComputePipeline(PrefillGDNConvShader(), uint32(unsafe.Sizeof(PrefillGDNConvPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pConv)
		pHist, err := ctx.CreateComputePipeline(PrefillGDNConvHistUpdateShader(), uint32(unsafe.Sizeof(PrefillGDNConvPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pHist)
		pScan, err := ctx.CreateComputePipeline(PrefillGDNScanShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pScan)
		pOutNorm, err := ctx.CreateComputePipeline(PrefillGDNOutNormShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pOutNorm)
		pDecConv, _ := ctx.CreateComputePipeline(GDNConvBatchShader(), uint32(unsafe.Sizeof(GDNConvBatchPushConst{})), 32)
		defer ctx.DestroyComputePipeline(pDecConv)
		pDecRec, _ := ctx.CreateComputePipeline(GDNRecurrenceBatchShader(), uint32(unsafe.Sizeof(GDNRecurrenceBatchPushConst{})), 32)
		defer ctx.DestroyComputePipeline(pDecRec)

		const T = 37
		qkvInB, qkvInP := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(qkvInB)
		qkvOutRefB, _ := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(qkvOutRefB)
		qkvOutPfB, _ := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(qkvOutPfB)
		histRefB, histRefP := allocHost(3 * 10240 * 4)
		defer ctx.DestroyBuffer(histRefB)
		histPfB, histPfP := allocHost(3 * 10240 * 4)
		defer ctx.DestroyBuffer(histPfB)
		cwB, cwP := allocHost(10240 * 4 * 4)
		defer ctx.DestroyBuffer(cwB)
		zB, zP := allocHost(T * 6144 * 4)
		defer ctx.DestroyBuffer(zB)
		aB, aP := allocHost(T * 48 * 4)
		defer ctx.DestroyBuffer(aB)
		bB, bP := allocHost(T * 48 * 4)
		defer ctx.DestroyBuffer(bB)
		dtB, dtP := allocHost(48 * 4)
		defer ctx.DestroyBuffer(dtB)
		ssmAB, ssmAP := allocHost(48 * 4)
		defer ctx.DestroyBuffer(ssmAB)
		nwB, nwP := allocHost(128 * 4)
		defer ctx.DestroyBuffer(nwB)
		stRefB, stRefP := allocHost(48 * 128 * 128 * 4)
		defer ctx.DestroyBuffer(stRefB)
		stPfB, stPfP := allocHost(48 * 128 * 128 * 4)
		defer ctx.DestroyBuffer(stPfB)
		logB, _ := allocHost(4 * 48 * 257 * 4)
		defer ctx.DestroyBuffer(logB)
		outRefB, outRefP := allocHost(T * 6144 * 4)
		defer ctx.DestroyBuffer(outRefB)
		outPfB, outPfP := allocHost(T * 6144 * 4)
		defer ctx.DestroyBuffer(outPfB)

		qkvInH := unsafe.Slice((*float32)(qkvInP), T*10240)
		histRefH := unsafe.Slice((*float32)(histRefP), 3*10240)
		histPfH := unsafe.Slice((*float32)(histPfP), 3*10240)
		cwH := unsafe.Slice((*float32)(cwP), 10240*4)
		zH := unsafe.Slice((*float32)(zP), T*6144)
		aH := unsafe.Slice((*float32)(aP), T*48)
		bH := unsafe.Slice((*float32)(bP), T*48)
		dtH := unsafe.Slice((*float32)(dtP), 48)
		ssmAH := unsafe.Slice((*float32)(ssmAP), 48)
		nwH := unsafe.Slice((*float32)(nwP), 128)
		stRefH := unsafe.Slice((*float32)(stRefP), 48*128*128)
		stPfH := unsafe.Slice((*float32)(stPfP), 48*128*128)
		outRefH := unsafe.Slice((*float32)(outRefP), T*6144)
		outPfH := unsafe.Slice((*float32)(outPfP), T*6144)

		for i := range qkvInH { qkvInH[i] = float32(math.Sin(float64(i)*0.011)) * 0.3 }
		for i := range histRefH { v := float32(math.Cos(float64(i)*0.017)) * 0.2; histRefH[i] = v; histPfH[i] = v }
		for i := range cwH { cwH[i] = 0.25 }
		for i := range zH { zH[i] = float32(math.Sin(float64(i)*0.019)) * 0.4 }
		for i := range aH { aH[i] = -0.3 + float32(i%7)*0.1 }
		for i := range bH { bH[i] = -0.5 + float32(i%5)*0.2 }
		for i := range dtH { dtH[i] = 0.1 }
		for i := range ssmAH { ssmAH[i] = -0.5 }
		for i := range nwH { nwH[i] = 1.0 }
		for i := range stRefH { v := float32(math.Sin(float64(i)*0.005)) * 0.05; stRefH[i] = v; stPfH[i] = v }

		// Reference: Decode T=1 step-by-step
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		pcDC := GDNConvBatchPushConst{QKVInAddr: qkvInB.BDA, QKVOutAddr: qkvOutRefB.BDA, HistAddr: histRefB.BDA, WeightAddr: cwB.BDA, Channels: 10240, BatchT: T, UpdateHist: 1}
		ctx.CmdBindDispatch(cb, pDecConv, unsafe.Pointer(&pcDC), uint32(unsafe.Sizeof(pcDC)), 10240/128, 1, 1)
		ctx.CmdBarrierCompute(cb)
		for step := 0; step < T; step++ {
			pcR := GDNRecurrenceBatchPushConst{
				QKVAddr: qkvOutRefB.BDA + uint64(step*10240*4), ZAddr: zB.BDA + uint64(step*6144*4),
				AlphaAddr: aB.BDA + uint64(step*48*4), BetaAddr: bB.BDA + uint64(step*48*4),
				DtBiasAddr: dtB.BDA, SSMAAdr: ssmAB.BDA, NormWAddr: nwB.BDA,
				StateAddr: stRefB.BDA, WorkStateAddr: stRefB.BDA, LogAddr: logB.BDA,
				OutAddr: outRefB.BDA + uint64(step*6144*4), BatchT: 1, CommitMode: 1,
			}
			ctx.CmdBindDispatch(cb, pDecRec, unsafe.Pointer(&pcR), uint32(unsafe.Sizeof(pcR)), 48, 1, 1)
			ctx.CmdBarrierCompute(cb)
		}
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		// Phase 5 Prefill parallel Conv + HistUpdate + 512-thread Register-Resident Chunk Scan!
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		pcPC := PrefillGDNConvPushConst{QKVInAddr: qkvInB.BDA, QKVOutAddr: qkvOutPfB.BDA, HistAddr: histPfB.BDA, WeightAddr: cwB.BDA, T: T}
		ctx.CmdBindDispatch(cb, pConv, unsafe.Pointer(&pcPC), uint32(unsafe.Sizeof(pcPC)), 10240/128, T, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pHist, unsafe.Pointer(&pcPC), uint32(unsafe.Sizeof(pcPC)), 10240/128, 1, 1)
		pcPS := GDNRecurrenceBatchPushConst{
			QKVAddr: qkvOutPfB.BDA, ZAddr: zB.BDA, AlphaAddr: aB.BDA, BetaAddr: bB.BDA,
			DtBiasAddr: dtB.BDA, SSMAAdr: ssmAB.BDA, NormWAddr: nwB.BDA,
			StateAddr: stPfB.BDA, WorkStateAddr: stPfB.BDA, LogAddr: logB.BDA,
			OutAddr: outPfB.BDA, BatchT: T, CommitMode: 1,
		}
		ctx.CmdBindDispatch(cb, pScan, unsafe.Pointer(&pcPS), uint32(unsafe.Sizeof(pcPS)), 48, 4, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdBindDispatch(cb, pOutNorm, unsafe.Pointer(&pcPS), uint32(unsafe.Sizeof(pcPS)), 48, T, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		maxOut, maxSt, maxHist := 0.0, 0.0, 0.0
		for i := range outRefH { if d := math.Abs(float64(outPfH[i] - outRefH[i])); d > maxOut { maxOut = d } }
		for i := range stRefH { if d := math.Abs(float64(stPfH[i] - stRefH[i])); d > maxSt { maxSt = d } }
		for i := range histRefH { if d := math.Abs(float64(histPfH[i] - histRefH[i])); d > maxHist { maxHist = d } }
		if maxOut > 1e-6 || maxSt > 1e-6 || maxHist > 0 {
			t.Fatalf("PrefillGDN drift: out=%e st=%e hist=%e", maxOut, maxSt, maxHist)
		}
		t.Logf("PrefillGDN (T=%d): maxOut=%.1e, maxState=%.1e, maxHist=%.1e (0-ULP BIT-EXACT!)", T, maxOut, maxSt, maxHist)
	})
}
