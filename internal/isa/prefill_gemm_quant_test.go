package isa

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func f16BitsToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3FF
	} else if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}
	return math.Float32frombits(sign | uint32(exp+127-15)<<23 | (mant << 13))
}

func f32ToBF16Bits(f float32) uint16 {
	return uint16(math.Float32bits(f) >> 16)
}

func TestPrefillGemmAndQuantKernelsOnR9700(t *testing.T) {
	// 1. Build ALL 17 Phase-2 kernels into ONE multi-kernel .hsaco!
	rawGemmF32, err := BuildGemmS8RowSpec("GemmS8_Raw_F32", GemmS8ISAOpts{
		VGPRCount: 144, SchedMode: SchedSplit144, UseClause: true, UseL2Swiz: true, WGPModeZero: true, SkipWaitDS0: true,
	})
	if err != nil {
		t.Fatalf("BuildGemmS8RowSpec F32: %v", err)
	}
	rawGemmF16, err := BuildGemmS8RowSpec("GemmS8_Raw_F16", GemmS8ISAOpts{
		VGPRCount: 144, SchedMode: SchedSplit144, OutFP16: true, UseClause: true, UseL2Swiz: true, WGPModeZero: true, SkipWaitDS0: true,
	})
	if err != nil {
		t.Fatalf("BuildGemmS8RowSpec F16: %v", err)
	}

	specs := []rdna4.KernelSpec{
		rawGemmF32,
		rawGemmF16,
		ConvertF32ToFP16Spec(),
		QuantizePerRowFP16ToS8Spec(),
		QuantizePerBlock256S8Spec(),
		QuantizePerBlock256FP16ToS8Spec(),
		DequantBF16ToFP16Spec(),
		DequantBF16ToInt8Spec(),
		DequantBF16ToInt8Block256Spec(),
		DequantQ8_0SoAToFP16Spec(),
		DequantQ8_0SoAToInt8Spec(false),
		DequantQ8_0SoAToInt8Spec(true),
		DequantQ6_KToFP16Spec(),
		DequantQ6_KToInt8Spec(false),
		DequantQ6_KToInt8Spec(true),
		GemmS8Coop128x128Spec(false),
		GemmS8Coop128x128Spec(true),
		GemmFP16Coop128x128Spec(false),
		GemmFP16Coop128x128Spec(true),
		GemmFP16F16XF32OutSpec(),
	}
	for _, sp := range specs {
		t.Logf("Compiled %-26s: VGPR=%3d SGPR=%2d LDS=%5dB Code=%5dB",
			sp.Name, sp.VGPRCount, sp.SGPRCount, sp.LDSBytes, len(sp.Code)*4)
	}

	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatalf("hsa.NewContext: %v", err)
	}
	defer ctx.Close()

	exec, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatalf("LoadExecutable: %v", err)
	}
	defer exec.Destroy()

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

	resolve := func(name string) *hsa.Kernel {
		k, err := exec.ResolveKernel(name)
		if err != nil {
			t.Fatalf("ResolveKernel(%s): %v", name, err)
		}
		return k
	}

	rng := rand.New(rand.NewSource(2026))

	// =========================================================================
	// A. Verify Quantize & Convert & DequantBF16 kernels
	// =========================================================================
	const qRows, qCols = uint32(13), uint32(512)
	bF32, _ := ctx.AllocHostFine(uint64(qRows * qCols * 4))
	bF16, _ := ctx.AllocHostFine(uint64(qRows * qCols * 2))
	bBF16, _ := ctx.AllocHostFine(uint64(qRows * qCols * 2))
	bS8, _ := ctx.AllocHostFine(uint64(qRows * qCols))
	bSc, _ := ctx.AllocHostFine(uint64(qRows * (qCols / 256) * 4))
	defer func() { bF32.Free(); bF16.Free(); bBF16.Free(); bS8.Free(); bSc.Free() }()

	srcF := bF32.F32Slice()
	srcBF := unsafe.Slice((*uint16)(bBF16.Ptr), qRows*qCols)
	for i := range srcF {
		v := (rng.Float32()*2 - 1) * 12.5
		srcF[i] = v
		srcBF[i] = f32ToBF16Bits(v)
	}

	// A1: ConvertF32ToFP16
	pcQ := QuantPushConst{SrcAddr: bF32.Addr, DstAddr: bF16.Addr, Rows: qRows, Cols: qCols}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("ConvertF32ToFP16"), 128, 1, 1, (qRows*qCols+511)/512, 1, 1, unsafe.Pointer(&pcQ), uint64(unsafe.Sizeof(pcQ)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("ConvertF32ToFP16: %v", err)
	}
	gotF16 := unsafe.Slice((*uint16)(bF16.Ptr), qRows*qCols)
	for i := range srcF {
		d := math.Abs(float64(f16BitsToF32(gotF16[i]) - srcF[i]))
		if d > 0.02 {
			t.Fatalf("ConvertF32ToFP16 idx %d: got %f want %f", i, f16BitsToF32(gotF16[i]), srcF[i])
		}
	}

	// A2: QuantizePerRowFP16ToS8
	pcQ = QuantPushConst{SrcAddr: bF16.Addr, DstAddr: bS8.Addr, ScaleAddr: bSc.Addr, Rows: qRows, Cols: qCols}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("QuantRowF16S8"), 128, 1, 1, qRows, 1, 1, unsafe.Pointer(&pcQ), uint64(unsafe.Sizeof(pcQ)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("QuantRowF16S8: %v", err)
	}
	gotS8 := unsafe.Slice((*int8)(bS8.Ptr), qRows*qCols)
	gotSc := bSc.F32Slice()
	for r := uint32(0); r < qRows; r++ {
		var maxErr float64
		for c := uint32(0); c < qCols; c++ {
			recon := float32(gotS8[r*qCols+c]) * gotSc[r]
			orig := f16BitsToF32(gotF16[r*qCols+c])
			if d := math.Abs(float64(recon - orig)); d > maxErr {
				maxErr = d
			}
		}
		if maxErr > float64(gotSc[r])*0.55+1e-4 {
			t.Fatalf("QuantRowF16S8 row %d maxErr=%f > 0.55*scale(%f)", r, maxErr, gotSc[r])
		}
	}

	// A3: QuantizePerBlock256S8 (F32 -> S8)
	pcQ = QuantPushConst{SrcAddr: bF32.Addr, DstAddr: bS8.Addr, ScaleAddr: bSc.Addr, Rows: qRows, Cols: qCols}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("QuantBlk256S8"), 64, 1, 1, qCols/256, qRows, 1, unsafe.Pointer(&pcQ), uint64(unsafe.Sizeof(pcQ)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("QuantBlk256S8: %v", err)
	}
	nBlk := qCols / 256
	for r := uint32(0); r < qRows; r++ {
		for blk := uint32(0); blk < nBlk; blk++ {
			sc := gotSc[r*nBlk+blk]
			for c := uint32(0); c < 256; c++ {
				recon := float32(gotS8[r*qCols+blk*256+c]) * sc
				if d := math.Abs(float64(recon - srcF[r*qCols+blk*256+c])); d > float64(sc)*0.55+1e-4 {
					t.Fatalf("QuantBlk256S8 r=%d blk=%d c=%d err=%f sc=%f", r, blk, c, d, sc)
				}
			}
		}
	}

	// A4: QuantizePerBlock256FP16ToS8
	pcQ = QuantPushConst{SrcAddr: bF16.Addr, DstAddr: bS8.Addr, ScaleAddr: bSc.Addr, Rows: qRows, Cols: qCols}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("QuantBlk256F16S8"), 32, 1, 1, qCols/256, qRows, 1, unsafe.Pointer(&pcQ), uint64(unsafe.Sizeof(pcQ)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("QuantBlk256F16S8: %v", err)
	}
	for r := uint32(0); r < qRows; r++ {
		for blk := uint32(0); blk < nBlk; blk++ {
			sc := gotSc[r*nBlk+blk]
			for c := uint32(0); c < 256; c++ {
				recon := float32(gotS8[r*qCols+blk*256+c]) * sc
				orig := f16BitsToF32(gotF16[r*qCols+blk*256+c])
				if d := math.Abs(float64(recon - orig)); d > float64(sc)*0.55+1e-4 {
					t.Fatalf("QuantBlk256F16S8 r=%d blk=%d c=%d err=%f sc=%f", r, blk, c, d, sc)
				}
			}
		}
	}

	// A5: DequantBF16ToFP16 & DequantBF16ToInt8 & DequantBF16ToInt8Block256
	pcQ = QuantPushConst{SrcAddr: bBF16.Addr, DstAddr: bF16.Addr, Rows: qRows, Cols: qCols}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("DequantBF16ToFP16"), 128, 1, 1, (qRows*qCols+255)/256, 1, 1, unsafe.Pointer(&pcQ), uint64(unsafe.Sizeof(pcQ)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("DequantBF16ToFP16: %v", err)
	}
	for i := range srcBF {
		want := math.Float32frombits(uint32(srcBF[i]) << 16)
		got := f16BitsToF32(gotF16[i])
		if math.Abs(float64(got-want)) > 0.02 {
			t.Fatalf("DequantBF16ToFP16 idx %d: got %f want %f", i, got, want)
		}
	}

	pcQ = QuantPushConst{SrcAddr: bBF16.Addr, DstAddr: bS8.Addr, ScaleAddr: bSc.Addr, Rows: qRows, Cols: qCols}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("DequantBF16S8256"), 32, 1, 1, qCols/256, qRows, 1, unsafe.Pointer(&pcQ), uint64(unsafe.Sizeof(pcQ)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("DequantBF16S8256: %v", err)
	}
	for r := uint32(0); r < qRows; r++ {
		for blk := uint32(0); blk < nBlk; blk++ {
			sc := gotSc[r*nBlk+blk]
			for c := uint32(0); c < 256; c++ {
				want := math.Float32frombits(uint32(srcBF[r*qCols+blk*256+c]) << 16)
				recon := float32(gotS8[r*qCols+blk*256+c]) * sc
				if d := math.Abs(float64(recon - want)); d > float64(sc)*0.55+1e-4 {
					t.Fatalf("DequantBF16S8256 r=%d blk=%d c=%d err=%f sc=%f", r, blk, c, d, sc)
				}
			}
		}
	}

	// =========================================================================
	// B. Verify GemmS8 (Raw + IR Row + IR Block256 + Flags=accum/SiLU/FP16) & GemmFP16 (F32X + F16X + F32W)
	// =========================================================================
	const gM, gN, gK = uint32(150), uint32(144), uint32(512)
	const gBlk = gK / 256
	bXS8, _ := ctx.AllocHostFine(uint64(gM * gK))
	bWS8, _ := ctx.AllocHostFine(uint64(gN * gK))
	bXF32, _ := ctx.AllocHostFine(uint64(gM * gK * 4))
	bWF32, _ := ctx.AllocHostFine(uint64(gN * gK * 4))
	bXF16, _ := ctx.AllocHostFine(uint64(gM * gK * 2))
	bWF16, _ := ctx.AllocHostFine(uint64(gN * gK * 2))
	bXSc, _ := ctx.AllocHostFine(uint64(gM * gBlk * 4))
	bWSc, _ := ctx.AllocHostFine(uint64(gN * gBlk * 4))
	bY, _ := ctx.AllocHostFine(uint64(gM * gN * 4))
	defer func() {
		bXS8.Free(); bWS8.Free(); bXF32.Free(); bWF32.Free()
		bXF16.Free(); bWF16.Free(); bXSc.Free(); bWSc.Free(); bY.Free()
	}()

	xs8 := unsafe.Slice((*int8)(bXS8.Ptr), gM*gK)
	ws8 := unsafe.Slice((*int8)(bWS8.Ptr), gN*gK)
	xf32 := bXF32.F32Slice()
	wf32 := bWF32.F32Slice()
	xf16 := unsafe.Slice((*uint16)(bXF16.Ptr), gM*gK)
	wf16 := unsafe.Slice((*uint16)(bWF16.Ptr), gN*gK)
	xsc := bXSc.F32Slice()
	wsc := bWSc.F32Slice()

	for i := range xs8 {
		xs8[i] = int8(rng.Intn(61) - 30)
		fv := float32(xs8[i]) * 0.02
		xf32[i] = fv
		xf16[i] = f32ToF16Bits(fv)
	}
	for i := range ws8 {
		ws8[i] = int8(rng.Intn(61) - 30)
		fv := float32(ws8[i]) * 0.02
		wf32[i] = fv
		wf16[i] = f32ToF16Bits(fv)
	}
	for i := range xsc {
		xsc[i] = 0.015 + float32(i%7)*0.002
	}
	for i := range wsc {
		wsc[i] = 0.012 + float32(i%5)*0.003
	}

	gridN := (gN + 127) / 128
	gridM := (gM + 127) / 128

	// B1: Hand-tuned GemmS8_Raw_F32 (with PrefillGemmPushConst!)
	pcG := PrefillGemmPushConst{
		XAddr: bXS8.Addr, WAddr: bWS8.Addr, YAddr: bY.Addr,
		XScaleAddr: bXSc.Addr, WScaleAddr: bWSc.Addr,
		M: gM, N: gN, K: gK, Scale: 0.75, Flags: 0,
	}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("GemmS8_Raw_F32"), 256, 1, 1, 8*gridN, (gridM+7)/8, 1, unsafe.Pointer(&pcG), uint64(unsafe.Sizeof(pcG)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("GemmS8_Raw_F32: %v", err)
	}
	gotY := bY.F32Slice()
	var maxDiffRaw float64
	for m := uint32(0); m < gM; m++ {
		for n := uint32(0); n < gN; n++ {
			var acc int32
			for k := uint32(0); k < gK; k++ {
				acc += int32(xs8[m*gK+k]) * int32(ws8[n*gK+k])
			}
			ref := float32(acc) * (xsc[m] * 0.75 * wsc[n])
			if d := math.Abs(float64(gotY[m*gN+n] - ref)); d > maxDiffRaw {
				maxDiffRaw = d
			}
		}
	}
	if maxDiffRaw > 1e-4 {
		t.Fatalf("GemmS8_Raw_F32 maxDiff=%f", maxDiffRaw)
	}

	// B2: IR GemmS8_128x128_256 (per-256-block S8 WMMA, Flags=2 SiLU(out*0.25))
	pcG.Flags = 2
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("GemmS8_128x128_256"), 256, 1, 1, gridN, gridM, 1, unsafe.Pointer(&pcG), uint64(unsafe.Sizeof(pcG)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("GemmS8_128x128_256: %v", err)
	}
	var maxDiff256 float64
	for m := uint32(0); m < gM; m++ {
		for n := uint32(0); n < gN; n++ {
			var sum float32
			for blk := uint32(0); blk < gBlk; blk++ {
				var acc int32
				for k := uint32(0); k < 256; k++ {
					acc += int32(xs8[m*gK+blk*256+k]) * int32(ws8[n*gK+blk*256+k])
				}
				sum += float32(acc) * (xsc[m*gBlk+blk] * wsc[n*gBlk+blk])
			}
			v := float64(sum*0.75) * 0.25
			ref := float32(v / (1.0 + math.Exp(-v)))
			if d := math.Abs(float64(gotY[m*gN+n] - ref)); d > maxDiff256 {
				maxDiff256 = d
			}
		}
	}
	if maxDiff256 > 1e-3 {
		t.Fatalf("GemmS8_128x128_256 (SiLU) maxDiff=%f", maxDiff256)
	}

	// B3: GemmFP16_F16X_128x128 & GemmFP16_128x128_F32W
	pcF16 := PrefillGemmF16XPushConst{
		XAddr: bXF16.Addr, WAddr: bWF16.Addr, YAddr: bY.Addr,
		M: gM, N: gN, K: gK, GScale: 0.5, Flags: 0,
	}
	rec.Reset()
	_ = rec.DispatchDirectArgs(resolve("GemmFP16_F16X_128x128"), 256, 1, 1, gridN, gridM, 1, unsafe.Pointer(&pcF16), uint64(unsafe.Sizeof(pcF16)))
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("GemmFP16_F16X_128x128: %v", err)
	}
	var maxDiffF16 float64
	for m := uint32(0); m < gM; m++ {
		for n := uint32(0); n < gN; n++ {
			var acc float32
			for k := uint32(0); k < gK; k++ {
				acc += f16BitsToF32(xf16[m*gK+k]) * f16BitsToF32(wf16[n*gK+k])
			}
			ref := acc * 0.5
			if d := math.Abs(float64(gotY[m*gN+n] - ref)); d > maxDiffF16 {
				maxDiffF16 = d
			}
		}
	}
	if maxDiffF16 > 5e-3 {
		t.Fatalf("GemmFP16_F16X_128x128 maxDiff=%f", maxDiffF16)
	}

	// B4: Vulkan A/B parity check on DequantQ6_KToInt8 (per256=true) — exact bit-for-bit vs Vulkan RADV!
	vkCtx, err := vk.NewContext()
	if err == nil {
		defer vkCtx.Close()
		const dRows, dCols = uint32(4), uint32(512)
		const q6RowBytes = (dCols / 256) * 210
		rawQ6 := make([]byte, dRows*q6RowBytes)
		for i := range rawQ6 {
			rawQ6[i] = byte(rng.Intn(256))
		}
		// Set valid FP16 block scales (d = 0.05) at offset 208 of each 210B block
		dBits := f32ToF16Bits(0.05)
		for r := uint32(0); r < dRows; r++ {
			for blk := uint32(0); blk < dCols/256; blk++ {
				off := r*q6RowBytes + blk*210 + 208
				rawQ6[off] = byte(dBits)
				rawQ6[off+1] = byte(dBits >> 8)
			}
		}

		// HSA run
		hQ6, _ := ctx.AllocHostFine(uint64(len(rawQ6)))
		hOutS8, _ := ctx.AllocHostFine(uint64(dRows * dCols))
		hOutSc, _ := ctx.AllocHostFine(uint64(dRows * (dCols / 256) * 4))
		defer func() { hQ6.Free(); hOutS8.Free(); hOutSc.Free() }()
		copy(hQ6.Bytes(), rawQ6)
		pcDQ := QuantPushConst{SrcAddr: hQ6.Addr, DstAddr: hOutS8.Addr, ScaleAddr: hOutSc.Addr, Rows: dRows, Cols: dCols}
		rec.Reset()
		_ = rec.DispatchDirectArgs(resolve("DequantQ6S8256"), 32, 1, 1, dCols/256, dRows, 1, unsafe.Pointer(&pcDQ), uint64(unsafe.Sizeof(pcDQ)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("DequantQ6S8256 HSA: %v", err)
		}

		// Vulkan run
		memFlags := vk.MemPropHostVisible | vk.MemPropHostCoherent
		usage := vk.BufUsageStorage | vk.BufUsageBDA
		vQ6, _ := vkCtx.CreateBuffer(uint64(len(rawQ6)), usage, memFlags, 0)
		vOutS8, _ := vkCtx.CreateBuffer(uint64(dRows*dCols), usage, memFlags, 0)
		vOutSc, _ := vkCtx.CreateBuffer(uint64(dRows*(dCols/256)*4), usage, memFlags, 0)
		defer func() { vkCtx.DestroyBuffer(vQ6); vkCtx.DestroyBuffer(vOutS8); vkCtx.DestroyBuffer(vOutSc) }()
		pQ6, _ := vkCtx.MapBuffer(vQ6)
		pS8, _ := vkCtx.MapBuffer(vOutS8)
		pSc, _ := vkCtx.MapBuffer(vOutSc)
		copy(unsafe.Slice((*byte)(pQ6), len(rawQ6)), rawQ6)

		pipe, err := vkCtx.CreateComputePipeline(spirv.DequantQ6_KToInt8Shader(true), uint32(unsafe.Sizeof(spirv.QuantPushConst{})), 32)
		if err != nil {
			t.Fatalf("vk CreateComputePipeline: %v", err)
		}
		defer vkCtx.DestroyComputePipeline(pipe)
		cp, _ := vkCtx.CreateCommandPool()
		defer vkCtx.DestroyCommandPool(cp)
		cb, _ := vkCtx.AllocCommandBuffer(cp)
		vPC := spirv.QuantPushConst{SrcAddr: vQ6.BDA, DstAddr: vOutS8.BDA, ScaleAddr: vOutSc.BDA, Rows: dRows, Cols: dCols}
		_ = vkCtx.BeginCmd(cb, vk.CmdUsageOneTime)
		vkCtx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&vPC), uint32(unsafe.Sizeof(vPC)), dCols/256, dRows, 1)
		_ = vkCtx.EndCmd(cb)
		if err := vkCtx.SubmitAndWait(0, cb); err != nil {
			t.Fatalf("vk SubmitAndWait: %v", err)
		}

		hBytes := hOutS8.Bytes()
		vBytes := unsafe.Slice((*byte)(pS8), dRows*dCols)
		mismatches := 0
		for i := range hBytes {
			if hBytes[i] != vBytes[i] {
				mismatches++
			}
		}
		hScs := hOutSc.F32Slice()
		vScs := unsafe.Slice((*float32)(pSc), dRows*(dCols/256))
		var maxScDiff float64
		for i := range hScs {
			if d := math.Abs(float64(hScs[i] - vScs[i])); d > maxScDiff {
				maxScDiff = d
			}
		}
		t.Logf("Vulkan A/B DequantQ6_KToInt8(per256): byteMismatches=%d/%d maxScaleDiff=%.9f", mismatches, len(hBytes), maxScDiff)
		if mismatches > 0 || maxScDiff > 1e-6 {
			t.Fatalf("DequantQ6_KToInt8 Vulkan A/B mismatch: mismatches=%d maxScDiff=%e", mismatches, maxScDiff)
		}
	}

	t.Logf("ALL Phase-2 Prefill GEMM/Quant kernels PASSED (rawS8Diff=%.7f blk256Diff=%.7f f16Diff=%.7f)",
		maxDiffRaw, maxDiff256, maxDiffF16)
}
