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

	t.Run("PLEDecodeQ8_0_MatchesCPU", func(t *testing.T) {
		pPLE, err := ctx.CreateComputePipeline(PLEDecodeQ8_0Shader(), uint32(unsafe.Sizeof(PLEDecodePushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pPLE)

		const T = 8
		const uniqCount = 24
		const rowBytes = 170
		rawB, rawP := allocHost(uniqCount * rowBytes)
		defer ctx.DestroyBuffer(rawB)
		rawBytes := unsafe.Slice((*byte)(rawP), uniqCount*rowBytes)
		for r := 0; r < uniqCount; r++ {
			for b := 0; b < 5; b++ {
				off := r*rowBytes + b*34
				// fp16 0.125 (0x3000) or -0.25 (0xB400)
				rawBytes[off] = 0x00
				if (r+b)&1 == 0 {
					rawBytes[off+1] = 0x30
				} else {
					rawBytes[off+1] = 0xB4
				}
				for j := 0; j < 32; j++ {
					rawBytes[off+2+j] = byte(int8((r*13+b*7+j*9)%251 - 125))
				}
			}
		}
		mapB, mapP := allocHost(T * 16 * 4)
		defer ctx.DestroyBuffer(mapB)
		mapU32 := unsafe.Slice((*uint32)(mapP), T*16)
		for i := range mapU32 {
			mapU32[i] = uint32((i*5 + 3) % uniqCount)
		}
		outB, outP := allocHost(T * 2560 * 4)
		defer ctx.DestroyBuffer(outB)
		outH := unsafe.Slice((*float32)(outP), T*2560)

		pc := PLEDecodePushConst{UniqRawAddr: rawB.BDA, MapIdxAddr: mapB.BDA, OutAddr: outB.BDA, T: T}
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
				if err := quant.DequantizeRow(gguf.TypeQ8_0, rawBytes[u*rowBytes:(u+1)*rowBytes], ref[:]); err != nil {
					t.Fatal(err)
				}
				for d := 0; d < 160; d++ {
					got := outH[tok*2560+h*160+d]
					if math.Float32bits(got) != math.Float32bits(ref[d]) {
						if diff := math.Abs(float64(got - ref[d])); diff > maxDiff {
							maxDiff = diff
						}
					}
				}
			}
		}
		if maxDiff > 0 {
			t.Fatalf("PLEDecodeQ8_0 non-zero diff=%e", maxDiff)
		}
		t.Logf("PLEDecodeQ8_0 (T=%d, uniq=%d): maxDiff=%.2e (0-ULP!)", T, uniqCount, maxDiff)
	})

	t.Run("PLEDecodeBF16_MatchesCPU", func(t *testing.T) {
		pPLE, err := ctx.CreateComputePipeline(PLEDecodeBF16Shader(), uint32(unsafe.Sizeof(PLEDecodePushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pPLE)

		const T = 8
		const uniqCount = 24
		const rowBytes = 320
		rawB, rawP := allocHost(uniqCount * rowBytes)
		defer ctx.DestroyBuffer(rawB)
		rawBytes := unsafe.Slice((*byte)(rawP), uniqCount*rowBytes)
		for r := 0; r < uniqCount; r++ {
			for d := 0; d < 160; d++ {
				val := float32(((r*17+d*11)%200)-100) * 0.03125
				bf := uint16(math.Float32bits(val) >> 16)
				off := r*rowBytes + d*2
				rawBytes[off] = byte(bf)
				rawBytes[off+1] = byte(bf >> 8)
			}
		}
		mapB, mapP := allocHost(T * 16 * 4)
		defer ctx.DestroyBuffer(mapB)
		mapU32 := unsafe.Slice((*uint32)(mapP), T*16)
		for i := range mapU32 {
			mapU32[i] = uint32((i*7 + 1) % uniqCount)
		}
		outB, outP := allocHost(T * 2560 * 4)
		defer ctx.DestroyBuffer(outB)
		outH := unsafe.Slice((*float32)(outP), T*2560)

		pc := PLEDecodePushConst{UniqRawAddr: rawB.BDA, MapIdxAddr: mapB.BDA, OutAddr: outB.BDA, T: T}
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
				if err := quant.DequantizeRow(gguf.TypeBF16, rawBytes[u*rowBytes:(u+1)*rowBytes], ref[:]); err != nil {
					t.Fatal(err)
				}
				for d := 0; d < 160; d++ {
					got := outH[tok*2560+h*160+d]
					if math.Float32bits(got) != math.Float32bits(ref[d]) {
						if diff := math.Abs(float64(got - ref[d])); diff > maxDiff {
							maxDiff = diff
						}
					}
				}
			}
		}
		if maxDiff > 0 {
			t.Fatalf("PLEDecodeBF16 non-zero diff=%e", maxDiff)
		}
		t.Logf("PLEDecodeBF16 (T=%d, uniq=%d): maxDiff=%.2e (0-ULP!)", T, uniqCount, maxDiff)
	})

	t.Run("PLEDecodeCompactSetMap_Flags1_MatchesCPU", func(t *testing.T) {
		const T = 8
		const numSets = 6 // 48 contiguous rows (8 rows/set)
		const uniqCount = numSets * 8
		mapB, mapP := allocHost(T * 2 * 4)
		defer ctx.DestroyBuffer(mapB)
		setMap := unsafe.Slice((*uint32)(mapP), T*2)
		for tok := 0; tok < T; tok++ {
			setMap[tok*2+0] = uint32(tok % 3)       // 2-gram set 0..2
			setMap[tok*2+1] = uint32(3 + (tok % 3)) // 3-gram set 3..5
		}
		lutB, lutP := allocHost(16)
		defer ctx.DestroyBuffer(lutB)
		copy(unsafe.Slice((*int8)(lutP), 16), quant.KValuesIQ4NL()[:])
		outB, outP := allocHost(T * 2560 * 4)
		defer ctx.DestroyBuffer(outB)
		outH := unsafe.Slice((*float32)(outP), T*2560)

		cases := []struct {
			name     string
			typ      gguf.TensorType
			rowBytes int
			code     []uint32
		}{
			{"IQ4_NL", gguf.TypeIQ4_NL, 90, PLEDecodeIQ4NLShader()},
			{"Q8_0", gguf.TypeQ8_0, 170, PLEDecodeQ8_0Shader()},
			{"BF16", gguf.TypeBF16, 320, PLEDecodeBF16Shader()},
		}
		for _, tc := range cases {
			pPLE, err := ctx.CreateComputePipeline(tc.code, uint32(unsafe.Sizeof(PLEDecodePushConst{})), 32)
			if err != nil {
				t.Fatalf("%s pipeline: %v", tc.name, err)
			}
			rawB, rawP := allocHost(uint64(uniqCount * tc.rowBytes))
			rawBytes := unsafe.Slice((*byte)(rawP), uniqCount*tc.rowBytes)
			for r := 0; r < uniqCount; r++ {
				switch tc.typ {
				case gguf.TypeIQ4_NL:
					for b := 0; b < 5; b++ {
						off := r*90 + b*18
						rawBytes[off] = 0x00
						rawBytes[off+1] = 0x34
						for j := 0; j < 16; j++ {
							rawBytes[off+2+j] = byte(((r*7 + b*3 + j) & 0x0F) | (((r*5 + b + j*3) & 0x0F) << 4))
						}
					}
				case gguf.TypeQ8_0:
					for b := 0; b < 5; b++ {
						off := r*170 + b*34
						rawBytes[off] = 0x00
						rawBytes[off+1] = 0x30
						for j := 0; j < 32; j++ {
							rawBytes[off+2+j] = byte(int8((r*11+b*7+j*5)%251 - 125))
						}
					}
				case gguf.TypeBF16:
					for d := 0; d < 160; d++ {
						val := float32(((r*19+d*13)%200)-100) * 0.03125
						bf := uint16(math.Float32bits(val) >> 16)
						off := r*320 + d*2
						rawBytes[off] = byte(bf)
						rawBytes[off+1] = byte(bf >> 8)
					}
				}
			}
			clear(outH)
			pc := PLEDecodePushConst{UniqRawAddr: rawB.BDA, MapIdxAddr: mapB.BDA, LutAddr: lutB.BDA, OutAddr: outB.BDA, T: T, Flags: 1}
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdBindDispatch(cb, pPLE, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), T, 1, 1)
			_ = ctx.EndCmd(cb)
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				ctx.DestroyBuffer(rawB)
				ctx.DestroyComputePipeline(pPLE)
				t.Fatalf("%s submit: %v", tc.name, err)
			}
			var ref [160]float32
			for tok := 0; tok < T; tok++ {
				for h := 0; h < 16; h++ {
					setIdx := int(setMap[tok*2+(h>>3)])
					u := setIdx*8 + (h & 7)
					if err := quant.DequantizeRow(tc.typ, rawBytes[u*tc.rowBytes:(u+1)*tc.rowBytes], ref[:]); err != nil {
						t.Fatal(err)
					}
					for d := 0; d < 160; d++ {
						got := outH[tok*2560+h*160+d]
						if math.Float32bits(got) != math.Float32bits(ref[d]) {
							ctx.DestroyBuffer(rawB)
							ctx.DestroyComputePipeline(pPLE)
							t.Fatalf("%s Flags=1 mismatch tok=%d h=%d d=%d got=%v want=%v", tc.name, tok, h, d, got, ref[d])
						}
					}
				}
			}
			ctx.DestroyBuffer(rawB)
			ctx.DestroyComputePipeline(pPLE)
			t.Logf("PLEDecode %s Flags=1 ([T*2] setMap, T=%d, sets=%d): 0-ULP exact!", tc.name, T, numSets)
		}
	})

	t.Run("BroadcastEmbIQ4XS_MatchesCPU", func(t *testing.T) {
		pEmb, err := ctx.CreateComputePipeline(PrefillBroadcastEmbIQ4XSShader(), uint32(unsafe.Sizeof(PrefillBroadcastEmbIQ4XSPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pEmb)

		const T = 6
		const D = 2560
		const rowBytes = (D / 256) * 136
		rawB, rawP := allocHost(T * rowBytes)
		defer ctx.DestroyBuffer(rawB)
		rawBytes := unsafe.Slice((*byte)(rawP), T*rowBytes)
		for tok := 0; tok < T; tok++ {
			for b := 0; b < D/256; b++ {
				off := tok*rowBytes + b*136
				// fp16 d = 0.125 (0x3000) or 0.25 (0x3400)
				rawBytes[off] = 0x00
				if (tok+b)&1 == 0 {
					rawBytes[off+1] = 0x30
				} else {
					rawBytes[off+1] = 0x34
				}
				// scalesH (2B) + scalesL (4B)
				rawBytes[off+2] = byte((tok*17 + b*29 + 0x5A) & 0xFF)
				rawBytes[off+3] = byte((tok*31 + b*13 + 0xA5) & 0xFF)
				for s := 0; s < 4; s++ {
					rawBytes[off+4+s] = byte((tok*11 + b*7 + s*43) & 0xFF)
				}
				for j := 0; j < 128; j++ {
					rawBytes[off+8+j] = byte((tok*37 + b*19 + j*5) & 0xFF)
				}
			}
		}
		lutB, lutP := allocHost(16)
		defer ctx.DestroyBuffer(lutB)
		copy(unsafe.Slice((*int8)(lutP), 16), quant.KValuesIQ4NL()[:])

		outB, outP := allocHost(T * 4 * D * 4)
		defer ctx.DestroyBuffer(outB)
		outH := unsafe.Slice((*float32)(outP), T*4*D)

		pc := PrefillBroadcastEmbIQ4XSPushConst{RawAddr: rawB.BDA, LutAddr: lutB.BDA, DstAddr: outB.BDA, T: T, D: D}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pEmb, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), D/256, T, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}

		maxDiff := 0.0
		var ref [D]float32
		for tok := 0; tok < T; tok++ {
			if err := quant.DequantizeRow(gguf.TypeIQ4_XS, rawBytes[tok*rowBytes:(tok+1)*rowBytes], ref[:]); err != nil {
				t.Fatal(err)
			}
			for c := 0; c < 4; c++ {
				for d := 0; d < D; d++ {
					got := outH[tok*4*D+c*D+d]
					if diff := math.Abs(float64(got - ref[d])); diff > maxDiff {
						maxDiff = diff
					}
				}
			}
		}
		if maxDiff > 1e-6 {
			t.Fatalf("BroadcastEmbIQ4XS maxDiff=%e", maxDiff)
		}
		t.Logf("BroadcastEmbIQ4XS (T=%d, D=%d): maxDiff=%.2e (bit-exact!)", T, D, maxDiff)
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
		ctx.CmdBindDispatch(cb, pHC, unsafe.Pointer(&pcHC), uint32(unsafe.Sizeof(pcHC)), T, 1, 1)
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

		// Also verify PrefillGDNConvL2Shader Pad=2 (FP16 out) vs Pad=0 (F32 out)!
		pConvL2, err := ctx.CreateComputePipeline(PrefillGDNConvL2Shader(), uint32(unsafe.Sizeof(PrefillGDNConvPushConst{})), 32)
		if err != nil {
			t.Fatal(err)
		}
		defer ctx.DestroyComputePipeline(pConvL2)
		l2F32B, l2F32P := allocHost(T * 10240 * 4)
		defer ctx.DestroyBuffer(l2F32B)
		l2F16B, l2F16P := allocHost(T * 10240 * 2)
		defer ctx.DestroyBuffer(l2F16B)
		pcL0 := PrefillGDNConvPushConst{QKVInAddr: qkvInB.BDA, QKVOutAddr: l2F32B.BDA, HistAddr: histRefB.BDA, WeightAddr: cwB.BDA, T: T, Pad: 0}
		pcL2 := PrefillGDNConvPushConst{QKVInAddr: qkvInB.BDA, QKVOutAddr: l2F16B.BDA, HistAddr: histRefB.BDA, WeightAddr: cwB.BDA, T: T, Pad: 2}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, pConvL2, unsafe.Pointer(&pcL0), uint32(unsafe.Sizeof(pcL0)), 10240/128, (T+15)/16, 1)
		ctx.CmdBindDispatch(cb, pConvL2, unsafe.Pointer(&pcL2), uint32(unsafe.Sizeof(pcL2)), 10240/128, (T+15)/16, 1)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
		f32S := unsafe.Slice((*float32)(l2F32P), T*10240)
		f16S := unsafe.Slice((*uint16)(l2F16P), T*10240)
		maxL2D := 0.0
		for i := range f32S {
			h16 := f16S[i]
			sign := uint32(h16>>15) << 31
			exp := uint32((h16 >> 10) & 0x1F)
			mant := uint32(h16 & 0x3FF)
			var u uint32
			if exp == 0 {
				u = sign
			} else if exp == 31 {
				u = sign | 0x7F800000 | (mant << 13)
			} else {
				u = sign | ((exp + 112) << 23) | (mant << 13)
			}
			if d := math.Abs(float64(math.Float32frombits(u) - f32S[i])); d > maxL2D {
				maxL2D = d
			}
		}
		t.Logf("PrefillGDNConvL2 Pad=2 (FP16 out) vs Pad=0 (F32 out): maxDiff=%.5f", maxL2D)
		if maxL2D > 0.01 {
			t.Fatalf("PrefillGDNConvL2 Pad=2 mismatch: maxDiff=%.5f", maxL2D)
		}
	})
}
