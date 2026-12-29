package isa

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func TestIssue123GDNConvRecDiffAndBench(t *testing.T) {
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
	rec, err := ctx.NewPM4Recorder(4*1024*1024, 512*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		GDNConvL2BatchSpec(),
		GDNRecurrenceBatchSpec(),
		GDNConvRecurrenceBatchSpec(),
	}
	for _, s := range specs {
		t.Logf("Spec %-30s VGPR=%3d SGPR=%3d LDS=%5dB WGP0=%v WG=%d Code=%5dB",
			s.Name, s.VGPRCount, s.SGPRCount, s.LDSBytes, s.WGPModeZero, s.MaxWGSize, len(s.Code)*4)
	}
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatal(err)
	}
	defer exe.Destroy()
	kConvL2, err := exe.ResolveKernel("gdn_conv_l2_batch")
	if err != nil {
		t.Fatal(err)
	}
	kRec, err := exe.ResolveKernel("gdn_recurrence_batch")
	if err != nil {
		t.Fatal(err)
	}
	kFused, err := exe.ResolveKernel("gdn_conv_recurrence_batch")
	if err != nil {
		t.Fatal(err)
	}

	const (
		maxT    = 12
		C       = 10240
		nHeads  = 48
		zDim    = 6144
		headDim = 128
		logStr  = 257
	)
	alloc := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	rng := rand.New(rand.NewSource(123))
	fill := func(b *hsa.Buffer, scale float64) {
		s := b.F32Slice()
		for i := range s {
			s[i] = float32((rng.Float64()*2 - 1) * scale)
		}
	}

	bQKVIn := alloc(maxT * C * 4)
	bQKVOut := alloc(maxT * C * 4)
	bHist0 := alloc(3 * C * 4)
	bHist1 := alloc(3 * C * 4)
	bConvW := alloc(C * 4 * 4)
	bZ := alloc(maxT * zDim * 4)
	bAlpha := alloc(maxT * nHeads * 4)
	bBeta := alloc(maxT * nHeads * 4)
	bDtBias := alloc(nHeads * 4)
	bSSMA := alloc(nHeads * 4)
	bNormW := alloc(headDim * 4)
	bStateInit := alloc(nHeads * headDim * headDim * 4)
	bState0 := alloc(nHeads * headDim * headDim * 4)
	bState1 := alloc(nHeads * headDim * headDim * 4)
	bLog0 := alloc(maxT * nHeads * logStr * 4)
	bLog1 := alloc(maxT * nHeads * logStr * 4)
	bOut0 := alloc(maxT * zDim * 4)
	bOut1 := alloc(maxT * zDim * 4)

	fill(bQKVIn, 0.5)
	fill(bHist0, 0.3)
	fill(bConvW, 0.25)
	fill(bZ, 1.0)
	fill(bAlpha, 0.5)
	fill(bBeta, 0.5)
	fill(bDtBias, 0.2)
	fill(bSSMA, 0.5)
	fill(bNormW, 1.0)
	fill(bStateInit, 0.05)
	// Make SSMA negative as in real GDN
	for i := range bSSMA.F32Slice() {
		bSSMA.F32Slice()[i] = -float32(rng.Float64()*0.5 + 0.05)
	}
	copy(bHist1.F32Slice(), bHist0.F32Slice())

	for _, tc := range []struct {
		T          uint32
		commitMode uint32
	}{
		{1, 1}, {1, 0}, {4, 0}, {4, 1}, {8, 0}, {12, 0},
	} {
		copy(bState0.F32Slice(), bStateInit.F32Slice())
		copy(bState1.F32Slice(), bStateInit.F32Slice())
		copy(bHist1.F32Slice(), bHist0.F32Slice())
		clear(bOut0.F32Slice())
		clear(bOut1.F32Slice())
		clear(bLog0.F32Slice())
		clear(bLog1.F32Slice())

		pcConv := GDNConvBatchPushConst{
			QKVInAddr: bQKVIn.Addr, QKVOutAddr: bQKVOut.Addr,
			HistAddr: bHist0.Addr, WeightAddr: bConvW.Addr,
			Channels: C, BatchT: tc.T, UpdateHist: 0,
		}
		pcRec := GDNRecurrenceBatchPushConst{
			QKVAddr: bQKVOut.Addr, ZAddr: bZ.Addr,
			AlphaAddr: bAlpha.Addr, BetaAddr: bBeta.Addr,
			DtBiasAddr: bDtBias.Addr, SSMAAdr: bSSMA.Addr,
			NormWAddr: bNormW.Addr, StateAddr: bState0.Addr,
			WorkStateAddr: bState0.Addr, LogAddr: bLog0.Addr,
			OutAddr: bOut0.Addr, BatchT: tc.T, CommitMode: tc.commitMode,
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kConvL2, 128, 1, 1, C/128, 1, 1, unsafe.Pointer(&pcConv), uint64(unsafe.Sizeof(pcConv))); err != nil {
			t.Fatal(err)
		}
		rec.BarrierCompute(true)
		if err := rec.DispatchDirectArgs(kRec, 512, 1, 1, nHeads, 1, 1, unsafe.Pointer(&pcRec), uint64(unsafe.Sizeof(pcRec))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("ref failed T=%d commit=%d: %v", tc.T, tc.commitMode, err)
		}

		pcFused := GDNConvRecurrenceBatchPushConst{
			QKVInAddr: bQKVIn.Addr, ZAddr: bZ.Addr,
			AlphaAddr: bAlpha.Addr, BetaAddr: bBeta.Addr,
			DtBiasAddr: bDtBias.Addr, SSMAAdr: bSSMA.Addr,
			NormWAddr: bNormW.Addr, StateAddr: bState1.Addr,
			HistAddr: bHist1.Addr, ConvWAddr: bConvW.Addr,
			LogAddr: bLog1.Addr, OutAddr: bOut1.Addr,
			BatchT: tc.T, CommitMode: tc.commitMode,
		}
		rec.Reset()
		if err := rec.DispatchDirectArgs(kFused, 512, 1, 1, nHeads, 1, 1, unsafe.Pointer(&pcFused), uint64(unsafe.Sizeof(pcFused))); err != nil {
			t.Fatal(err)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("fused failed T=%d commit=%d: %v", tc.T, tc.commitMode, err)
		}

		var maxOut, maxState, maxLog float64
		for i := 0; i < int(tc.T)*zDim; i++ {
			if d := math.Abs(float64(bOut0.F32Slice()[i] - bOut1.F32Slice()[i])); d > maxOut {
				maxOut = d
			}
		}
		for i := range bState0.F32Slice() {
			if d := math.Abs(float64(bState0.F32Slice()[i] - bState1.F32Slice()[i])); d > maxState {
				maxState = d
			}
		}
		for i := 0; i < int(tc.T)*nHeads*logStr; i++ {
			if d := math.Abs(float64(bLog0.F32Slice()[i] - bLog1.F32Slice()[i])); d > maxLog {
				maxLog = d
			}
		}
		t.Logf("GDNConvRec T=%2d commit=%d: maxOut=%g maxState=%g maxLog=%g", tc.T, tc.commitMode, maxOut, maxState, maxLog)
		if maxOut > 1e-5 || maxState > 1e-5 || maxLog > 1e-5 {
			t.Fatalf("mismatch T=%d commit=%d: maxOut=%g maxState=%g maxLog=%g", tc.T, tc.commitMode, maxOut, maxState, maxLog)
		}
	}

	// Standalone microbenchmark (Device-local VRAM buffers for realistic GDDR6 latency!)
	allocV := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	vQKVIn := allocV(maxT * C * 4)
	vQKVOut := allocV(maxT * C * 4)
	vHist := allocV(3 * C * 4)
	vConvW := allocV(C * 4 * 4)
	vZ := allocV(maxT * zDim * 4)
	vAlpha := allocV(maxT * nHeads * 4)
	vBeta := allocV(maxT * nHeads * 4)
	vDtBias := allocV(nHeads * 4)
	vSSMA := allocV(nHeads * 4)
	vNormW := allocV(headDim * 4)
	vState := allocV(nHeads * headDim * headDim * 4)
	vLog := allocV(maxT * nHeads * logStr * 4)
	vOut := allocV(maxT * zDim * 4)

	const iters = 100
	for _, bt := range []uint32{1, 4, 6, 8, 12} {
		cm := uint32(0)
		if bt == 1 {
			cm = 1
		}
		pcConv := GDNConvBatchPushConst{
			QKVInAddr: vQKVIn.Addr, QKVOutAddr: vQKVOut.Addr,
			HistAddr: vHist.Addr, WeightAddr: vConvW.Addr,
			Channels: C, BatchT: bt, UpdateHist: cm,
		}
		pcRec := GDNRecurrenceBatchPushConst{
			QKVAddr: vQKVOut.Addr, ZAddr: vZ.Addr,
			AlphaAddr: vAlpha.Addr, BetaAddr: vBeta.Addr,
			DtBiasAddr: vDtBias.Addr, SSMAAdr: vSSMA.Addr,
			NormWAddr: vNormW.Addr, StateAddr: vState.Addr,
			WorkStateAddr: vState.Addr, LogAddr: vLog.Addr,
			OutAddr: vOut.Addr, BatchT: bt, CommitMode: cm,
		}
		pcFused := GDNConvRecurrenceBatchPushConst{
			QKVInAddr: vQKVIn.Addr, ZAddr: vZ.Addr,
			AlphaAddr: vAlpha.Addr, BetaAddr: vBeta.Addr,
			DtBiasAddr: vDtBias.Addr, SSMAAdr: vSSMA.Addr,
			NormWAddr: vNormW.Addr, StateAddr: vState.Addr,
			HistAddr: vHist.Addr, ConvWAddr: vConvW.Addr,
			LogAddr: vLog.Addr, OutAddr: vOut.Addr,
			BatchT: bt, CommitMode: cm,
		}

		// Warmup & time unfused
		rec.Reset()
		for i := 0; i < 10; i++ {
			_ = rec.DispatchDirectArgs(kConvL2, 128, 1, 1, C/128, 1, 1, unsafe.Pointer(&pcConv), uint64(unsafe.Sizeof(pcConv)))
			rec.BarrierCompute(true)
			_ = rec.DispatchDirectArgs(kRec, 512, 1, 1, nHeads, 1, 1, unsafe.Pointer(&pcRec), uint64(unsafe.Sizeof(pcRec)))
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		for i := 0; i < iters; i++ {
			_ = rec.DispatchDirectArgs(kConvL2, 128, 1, 1, C/128, 1, 1, unsafe.Pointer(&pcConv), uint64(unsafe.Sizeof(pcConv)))
			rec.BarrierCompute(true)
			_ = rec.DispatchDirectArgs(kRec, 512, 1, 1, nHeads, 1, 1, unsafe.Pointer(&pcRec), uint64(unsafe.Sizeof(pcRec)))
			rec.BarrierCompute(true)
		}
		t0 := time.Now()
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		unfusedUS := float64(time.Since(t0).Microseconds()) / float64(iters)

		// Warmup & time fused
		rec.Reset()
		for i := 0; i < 10; i++ {
			_ = rec.DispatchDirectArgs(kFused, 512, 1, 1, nHeads, 1, 1, unsafe.Pointer(&pcFused), uint64(unsafe.Sizeof(pcFused)))
			rec.BarrierCompute(true)
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		rec.Reset()
		for i := 0; i < iters; i++ {
			_ = rec.DispatchDirectArgs(kFused, 512, 1, 1, nHeads, 1, 1, unsafe.Pointer(&pcFused), uint64(unsafe.Sizeof(pcFused)))
			rec.BarrierCompute(true)
		}
		t0 = time.Now()
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		fusedUS := float64(time.Since(t0).Microseconds()) / float64(iters)
		t.Logf("BENCH GDN T=%2d cm=%d: unfused=%6.2f us | fused=%6.2f us | delta=%+.2f us (%.2fx)",
			bt, cm, unfusedUS, fusedUS, fusedUS-unfusedUS, unfusedUS/fusedUS)
	}
}

func makeQ8SoABuf(ctx *hsa.Context, t *testing.T, rows, cols int, rng *rand.Rand) (*hsa.Buffer, []float32) {
	nb := cols / 32
	rowB := nb * 34
	raw := make([]byte, rows*rowB)
	wF32 := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		scBase := r * rowB
		qsBase := scBase + nb*2
		for b := 0; b < nb; b++ {
			sc := float32(rng.Float64()*0.04 + 0.005)
			h := float32ToFP16Bits(sc)
			raw[scBase+b*2] = byte(h)
			raw[scBase+b*2+1] = byte(h >> 8)
			d := fp16BitsToFloat32(h)
			for k := 0; k < 32; k++ {
				q := int8(rng.Intn(61) - 30)
				raw[qsBase+b*32+k] = byte(q)
				wF32[r*cols+b*32+k] = d * float32(q)
			}
		}
	}
	buf, err := ctx.AllocVRAM(uint64(len(raw)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { buf.Free() })
	host, err := ctx.AllocHostFine(uint64(len(raw)))
	if err != nil {
		t.Fatal(err)
	}
	copy(unsafe.Slice((*byte)(host.Ptr), len(raw)), raw)
	if err := ctx.SDMACopySync(buf.Ptr, true, host.Ptr, false, uint64(len(raw)), 0); err != nil {
		t.Fatal(err)
	}
	host.Free()
	return buf, wF32
}

func makeBF16Buf(ctx *hsa.Context, t *testing.T, rows, cols int, rng *rand.Rand) (*hsa.Buffer, []float32) {
	raw := make([]uint16, rows*cols)
	wF32 := make([]float32, rows*cols)
	for i := range raw {
		v := float32((rng.Float64()*2 - 1) * 0.1)
		u := math.Float32bits(v)
		h := uint16(u >> 16)
		raw[i] = h
		wF32[i] = math.Float32frombits(uint32(h) << 16)
	}
	nBytes := uint64(len(raw) * 2)
	buf, err := ctx.AllocVRAM(nBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { buf.Free() })
	host, err := ctx.AllocHostFine(nBytes)
	if err != nil {
		t.Fatal(err)
	}
	copy(unsafe.Slice((*byte)(host.Ptr), int(nBytes)), unsafe.Slice((*byte)(unsafe.Pointer(&raw[0])), len(raw)*2))
	if err := ctx.SDMACopySync(buf.Ptr, true, host.Ptr, false, nBytes, 0); err != nil {
		t.Fatal(err)
	}
	host.Free()
	return buf, wF32
}

func TestIssue123HCWriteNormDownDiffAndBench(t *testing.T) {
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
	rec, err := ctx.NewPM4Recorder(4*1024*1024, 512*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		HCWriteNormBatchSpec(),
		DecodeHCDownSiLUSpec(1),
		DecodeHCDownSiLUSpec(4),
		DecodeHCDownSiLUSpec(6),
		DecodeHCDownSiLUInjDynSpec(),
		DecodeHCWriteNormDownInjDynSpec(),
	}
	for _, s := range specs {
		t.Logf("Spec %-34s VGPR=%3d SGPR=%3d LDS=%5dB WGP0=%v WG=%d Code=%5dB",
			s.Name, s.VGPRCount, s.SGPRCount, s.LDSBytes, s.WGPModeZero, s.MaxWGSize, len(s.Code)*4)
	}
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatal(err)
	}
	defer exe.Destroy()
	kHC, _ := exe.ResolveKernel("hc_write_norm_batch")
	kDn1, _ := exe.ResolveKernel("decode_hc_down_silu_t1")
	kDn4, _ := exe.ResolveKernel("decode_hc_down_silu_t4")
	kDn6, _ := exe.ResolveKernel("decode_hc_down_silu_t6")
	kSep, _ := exe.ResolveKernel("decode_hc_down_silu_inj_dyn")
	kFus, _ := exe.ResolveKernel("decode_hc_writenorm_down_inj_dyn")

	const (
		maxT = 16
		D    = 2560
		HCD  = 10240
		HCLR = 320
	)
	rng := rand.New(rand.NewSource(1234))
	allocH := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	allocV := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	fill := func(b *hsa.Buffer, sc float64) {
		s := b.F32Slice()
		for i := range s {
			s[i] = float32((rng.Float64()*2 - 1) * sc)
		}
	}

	bWDown, _ := makeQ8SoABuf(ctx, t, HCLR, HCD, rng)
	bWInj, wInjF32 := makeBF16Buf(ctx, t, 4, HCD, rng)
	bBar := allocV(64)
	zero64 := allocH(64)
	clear(unsafe.Slice((*byte)(zero64.Ptr), 64))
	if err := ctx.SDMACopySync(bBar.Ptr, true, zero64.Ptr, false, 64, 0); err != nil {
		t.Fatal(err)
	}

	bRInit := allocH(maxT * HCD * 4)
	bR0 := allocH(maxT * HCD * 4)
	bR1 := allocH(maxT * HCD * 4)
	bXN0 := allocH(maxT * HCD * 4)
	bXN1 := allocH(maxT * HCD * 4)
	bNW := allocH(HCD * 4)
	bPrev := allocH(maxT * D * 4)
	bPrevInj := allocH(maxT * 4 * 4)
	bEspDir := allocH(D * 4)
	bEspFlg := allocH(64)
	bMiss := allocH(maxT * D * 4)
	bHdr := allocH(64)
	bYDown0 := allocH(maxT * HCLR * 4)
	bYDown1 := allocH(maxT * HCLR * 4)
	bYDown2 := allocH(maxT * HCLR * 4)
	bYInj1 := allocH(maxT * 4 * 4)
	bYInj2 := allocH(maxT * 4 * 4)

	fill(bRInit, 0.5)
	fill(bNW, 1.0)
	fill(bPrev, 0.5)
	fill(bPrevInj, 1.0)
	fill(bEspDir, 0.1)
	fill(bMiss, 0.25)

	for _, tc := range []struct {
		T        uint32
		hasPrev  uint32
		espScale float32
		espFlag  uint32
		hdrMiss  uint32
	}{
		{1, 0, 0, 0, 0},
		{1, 1, 0, 0, 0},
		{4, 1, 0, 0, 0},
		{4, 3, 0, 0, 0},
		{4, 5, 0, 0, 2},
		{4, 1, 0.02, 1, 0},
		{6, 1, 0.02, 2, 0},
		{8, 1, 0, 0, 0},
		{10, 1, 0, 0, 0},
		{12, 1, 0, 0, 0},
		{16, 1, 0, 0, 0},
	} {
		copy(bR0.F32Slice(), bRInit.F32Slice())
		copy(bR1.F32Slice(), bRInit.F32Slice())
		clear(bXN0.F32Slice())
		clear(bXN1.F32Slice())
		clear(bYDown0.F32Slice())
		clear(bYDown1.F32Slice())
		clear(bYDown2.F32Slice())
		clear(bYInj1.F32Slice())
		clear(bYInj2.F32Slice())
		bEspFlg.U32Slice()[0] = tc.espFlag
		bHdr.U32Slice()[3] = tc.hdrMiss

		// Reference: HCWriteNormBatch + old DecodeHCDownSiLU (chunked by 6)
		pcHC := HCWriteNormBatchPushConst{
			RAddr: bR0.Addr, XNAddr: bXN0.Addr, NormWAddr: bNW.Addr,
			PrevOutAddr: bPrev.Addr, PrevInjAddr: bPrevInj.Addr,
			ESPDirAddr: bEspDir.Addr, ESPFlagAddr: bEspFlg.Addr,
			D: D, HasPrev: tc.hasPrev, DoNorm: 1, ESPScale: tc.espScale,
			CPUMissAddr: bMiss.Addr, MoEHdrAddr: bHdr.Addr,
		}
		rec.Reset()
		_ = rec.DispatchDirectArgs(kHC, 256, 1, 1, 4, tc.T, 1, unsafe.Pointer(&pcHC), uint64(unsafe.Sizeof(pcHC)))
		rec.BarrierCompute(true)
		for t0 := uint32(0); t0 < tc.T; t0 += 6 {
			bt := tc.T - t0
			if bt > 6 {
				bt = 6
			}
			kDn := kDn6
			if bt == 1 {
				kDn = kDn1
			} else if bt <= 4 {
				kDn = kDn4
			}
			if bt == 2 || bt == 3 || bt == 5 {
				bt = 4
				if tc.T-t0 == 5 {
					bt = 6
				}
			}
			pcDn := DecodeHCDownSiLUPushConst{
				WAddr: bWDown.Addr,
				XAddr: bXN0.Addr + uint64(t0)*HCD*4,
				YAddr: bYDown0.Addr + uint64(t0)*HCLR*4,
				Rows:  HCLR, Cols: HCD,
			}
			_ = rec.DispatchDirectArgs(kDn, 128, 1, 1, HCLR, 1, 1, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)))
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("ref failed T=%d: %v", tc.T, err)
		}

		// Separate new kernel (64 WGs x 320 threads)
		pcSep := DecodeHCWriteNormDownDynPushConst{
			XNAddr: bXN0.Addr, WDownAddr: bWDown.Addr, YDownAddr: bYDown1.Addr,
			WInjAddr: bWInj.Addr, YInjAddr: bYInj1.Addr, BatchT: tc.T,
		}
		rec.Reset()
		_ = rec.DispatchDirectArgs(kSep, 320, 1, 1, 64, 1, 1, unsafe.Pointer(&pcSep), uint64(unsafe.Sizeof(pcSep)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("sep failed T=%d: %v", tc.T, err)
		}

		// Fused new kernel (64 WGs x 320 threads)
		pcFus := DecodeHCWriteNormDownDynPushConst{
			RAddr: bR1.Addr, XNAddr: bXN1.Addr, NormWAddr: bNW.Addr,
			PrevOutAddr: bPrev.Addr, PrevInjAddr: bPrevInj.Addr,
			ESPDirAddr: bEspDir.Addr, ESPFlagAddr: bEspFlg.Addr,
			CPUMissAddr: bMiss.Addr, MoEHdrAddr: bHdr.Addr,
			WDownAddr: bWDown.Addr, YDownAddr: bYDown2.Addr,
			WInjAddr: bWInj.Addr, YInjAddr: bYInj2.Addr,
			BarAddr: bBar.Addr,
			BatchT:  tc.T, HasPrev: tc.hasPrev, ESPScale: tc.espScale,
		}
		rec.Reset()
		_ = rec.DispatchDirectArgs(kFus, 320, 1, 1, 64, 1, 1, unsafe.Pointer(&pcFus), uint64(unsafe.Sizeof(pcFus)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("fused failed T=%d: %v", tc.T, err)
		}

		// CPU reference for HCInject
		var maxR, maxXN, maxSepD, maxFusD, maxSepI, maxFusI float64
		for i := 0; i < int(tc.T)*HCD; i++ {
			if d := math.Abs(float64(bR0.F32Slice()[i] - bR1.F32Slice()[i])); d > maxR {
				maxR = d
			}
			if d := math.Abs(float64(bXN0.F32Slice()[i] - bXN1.F32Slice()[i])); d > maxXN {
				maxXN = d
			}
		}
		for i := 0; i < int(tc.T)*HCLR; i++ {
			if d := math.Abs(float64(bYDown0.F32Slice()[i] - bYDown1.F32Slice()[i])); d > maxSepD {
				maxSepD = d
			}
			if d := math.Abs(float64(bYDown0.F32Slice()[i] - bYDown2.F32Slice()[i])); d > maxFusD {
				maxFusD = d
			}
		}
		for tok := 0; tok < int(tc.T); tok++ {
			for r := 0; r < 4; r++ {
				var sum float64
				for c := 0; c < HCD; c++ {
					sum += float64(wInjF32[r*HCD+c]) * float64(bXN0.F32Slice()[tok*HCD+c])
				}
				if d := math.Abs(sum - float64(bYInj1.F32Slice()[tok*4+r])); d > maxSepI {
					maxSepI = d
				}
				if d := math.Abs(sum - float64(bYInj2.F32Slice()[tok*4+r])); d > maxFusI {
					maxFusI = d
				}
			}
		}
		t.Logf("HC T=%2d hp=%d esp=%d: maxR=%g maxXN=%g sepD=%g fusD=%g sepI=%g fusI=%g",
			tc.T, tc.hasPrev, tc.espFlag, maxR, maxXN, maxSepD, maxFusD, maxSepI, maxFusI)
		if maxR > 1e-5 || maxXN > 1e-5 || maxSepD > 1e-4 || maxFusD > 1e-4 || maxSepI > 1e-4 || maxFusI > 1e-4 {
			t.Fatalf("mismatch T=%d hp=%d esp=%d", tc.T, tc.hasPrev, tc.espFlag)
		}
	}

	// Stress-test GlobalBarrier determinism with 100 back-to-back fused dispatches
	vR := allocV(maxT * HCD * 4)
	vXN := allocV(maxT * HCD * 4)
	vNW := allocV(HCD * 4)
	vPrev := allocV(maxT * D * 4)
	vPrevInj := allocV(maxT * 4 * 4)
	vEspDir := allocV(D * 4)
	vEspFlg := allocV(64)
	vMiss := allocV(maxT * D * 4)
	vHdr := allocV(64)
	vYDown := allocV(maxT * HCLR * 4)
	vYInj := allocV(maxT * 4 * 4)

	const iters = 100
	for _, bt := range []uint32{1, 4, 6, 8, 10, 12, 16} {
		pcHC := HCWriteNormBatchPushConst{
			RAddr: vR.Addr, XNAddr: vXN.Addr, NormWAddr: vNW.Addr,
			PrevOutAddr: vPrev.Addr, PrevInjAddr: vPrevInj.Addr,
			ESPDirAddr: vEspDir.Addr, ESPFlagAddr: vEspFlg.Addr,
			D: D, HasPrev: 1, DoNorm: 1, ESPScale: 0,
			CPUMissAddr: vMiss.Addr, MoEHdrAddr: vHdr.Addr,
		}
		pcSep := DecodeHCWriteNormDownDynPushConst{
			XNAddr: vXN.Addr, WDownAddr: bWDown.Addr, YDownAddr: vYDown.Addr,
			WInjAddr: bWInj.Addr, YInjAddr: vYInj.Addr, BatchT: bt,
		}
		pcFus := DecodeHCWriteNormDownDynPushConst{
			RAddr: vR.Addr, XNAddr: vXN.Addr, NormWAddr: vNW.Addr,
			PrevOutAddr: vPrev.Addr, PrevInjAddr: vPrevInj.Addr,
			ESPDirAddr: vEspDir.Addr, ESPFlagAddr: vEspFlg.Addr,
			CPUMissAddr: vMiss.Addr, MoEHdrAddr: vHdr.Addr,
			WDownAddr: bWDown.Addr, YDownAddr: vYDown.Addr,
			WInjAddr: bWInj.Addr, YInjAddr: vYInj.Addr,
			BarAddr: bBar.Addr, BatchT: bt, HasPrev: 1, ESPScale: 0,
		}

		// Old: HCWriteNormBatch + Barrier + DecodeHCDownSiLU (chunked by 6)
		runOld := func(n int) float64 {
			rec.Reset()
			for i := 0; i < n; i++ {
				_ = rec.DispatchDirectArgs(kHC, 256, 1, 1, 4, bt, 1, unsafe.Pointer(&pcHC), uint64(unsafe.Sizeof(pcHC)))
				rec.BarrierCompute(true)
				for t0 := uint32(0); t0 < bt; t0 += 6 {
					rem := bt - t0
					kDn := kDn6
					if rem == 1 {
						kDn = kDn1
					} else if rem <= 4 {
						kDn = kDn4
					}
					pcDn := DecodeHCDownSiLUPushConst{
						WAddr: bWDown.Addr, XAddr: vXN.Addr + uint64(t0)*HCD*4,
						YAddr: vYDown.Addr + uint64(t0)*HCLR*4, Rows: HCLR, Cols: HCD,
					}
					_ = rec.DispatchDirectArgs(kDn, 128, 1, 1, HCLR, 1, 1, unsafe.Pointer(&pcDn), uint64(unsafe.Sizeof(pcDn)))
				}
				rec.BarrierCompute(true)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			return float64(time.Since(t0).Microseconds()) / float64(n)
		}
		runSep := func(n int) float64 {
			rec.Reset()
			for i := 0; i < n; i++ {
				_ = rec.DispatchDirectArgs(kHC, 256, 1, 1, 4, bt, 1, unsafe.Pointer(&pcHC), uint64(unsafe.Sizeof(pcHC)))
				rec.BarrierCompute(true)
				_ = rec.DispatchDirectArgs(kSep, 320, 1, 1, 64, 1, 1, unsafe.Pointer(&pcSep), uint64(unsafe.Sizeof(pcSep)))
				rec.BarrierCompute(true)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			return float64(time.Since(t0).Microseconds()) / float64(n)
		}
		runFus := func(n int) float64 {
			rec.Reset()
			for i := 0; i < n; i++ {
				_ = rec.DispatchDirectArgs(kFus, 320, 1, 1, 64, 1, 1, unsafe.Pointer(&pcFus), uint64(unsafe.Sizeof(pcFus)))
				rec.BarrierCompute(true)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			return float64(time.Since(t0).Microseconds()) / float64(n)
		}
		_ = runOld(10)
		oldUS := runOld(iters)
		_ = runSep(10)
		sepUS := runSep(iters)
		_ = runFus(10)
		fusUS := runFus(iters)
		t.Logf("BENCH HC+Dn+Inj T=%2d: old=%6.2f us | sep=%6.2f us | fus=%6.2f us (vs old: %.2fx)",
			bt, oldUS, sepUS, fusUS, oldUS/fusUS)
	}
}

func float32ToFP16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	sign := (u >> 16) & 0x8000
	exp := int((u>>23)&0xFF) - 127 + 15
	mant := u & 0x7FFFFF
	if exp <= 0 {
		return uint16(sign)
	}
	if exp >= 31 {
		return uint16(sign | 0x7C00)
	}
	return uint16(sign | uint32(exp<<10) | (mant >> 13))
}

func fp16BitsToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := (h >> 10) & 0x1F
	mant := uint32(h & 0x3FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		return float32(math.Ldexp(float64(mant), -24)) * func() float32 {
			if sign != 0 {
				return -1
			}
			return 1
		}()
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}
	return math.Float32frombits(sign | (uint32(exp-15+127) << 23) | (mant << 13))
}

func TestIssue123Step3DiffAndBench(t *testing.T) {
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
	rec, err := ctx.NewPM4Recorder(4*1024*1024, 512*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	specs := []rdna4.KernelSpec{
		DecodeHCUpMixWMMADynSpec(true),
		DecodeRouterShDotSpec(1),
		DecodeRouterShDotSpec(4),
		DecodeRouterShDotSpec(8),
		DecodeRouterShDotDynSpec(),
		DecodeSharedGateUpSwiGLUSpec(1),
		DecodeSharedGateUpSwiGLUSpec(4),
		DecodeSharedGateUpSwiGLUSpec(6),
		DecodeSharedGateUpSwiGLUDynSpec(),
	}
	for _, s := range specs {
		t.Logf("Spec %-36s VGPR=%3d SGPR=%3d LDS=%5dB WGP0=%v WG=%d Code=%5dB",
			s.Name, s.VGPRCount, s.SGPRCount, s.LDSBytes, s.WGPModeZero, s.MaxWGSize, len(s.Code)*4)
	}
	exe, err := ctx.LoadExecutable(rdna4.BuildMultiHSACO(specs))
	if err != nil {
		t.Fatal(err)
	}
	defer exe.Destroy()
	kUpDyn, _ := exe.ResolveKernel("decode_hc_up_mix_wmma_dyn_host")
	kRtr1, _ := exe.ResolveKernel("decode_router_shdot_t1")
	kRtr4, _ := exe.ResolveKernel("decode_router_shdot_t4")
	kRtr8, _ := exe.ResolveKernel("decode_router_shdot_t8")
	kRtrDyn, _ := exe.ResolveKernel("decode_router_shdot_dyn")
	kSG1, _ := exe.ResolveKernel("decode_shared_gate_up_swiglu_t1")
	kSG4, _ := exe.ResolveKernel("decode_shared_gate_up_swiglu_t4")
	kSG6, _ := exe.ResolveKernel("decode_shared_gate_up_swiglu_t6")
	kSGDyn, _ := exe.ResolveKernel("decode_shared_gate_up_swiglu_dyn")

	const (
		maxT   = 16
		D      = 2560
		HCD    = 10240
		HCLR   = 320
		nRtr   = 512
		shDim  = 640
	)
	rng := rand.New(rand.NewSource(9876))
	allocH := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocHostFine(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	allocV := func(n uint64) *hsa.Buffer {
		b, err := ctx.AllocVRAM(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Free() })
		return b
	}
	fill := func(b *hsa.Buffer, sc float64) {
		s := b.F32Slice()
		for i := range s {
			s[i] = float32((rng.Float64()*2 - 1) * sc)
		}
	}

	bWUp, _ := makeQ8SoABuf(ctx, t, HCD, HCLR, rng)
	bWShGate, _ := makeQ8SoABuf(ctx, t, shDim, D, rng)
	bWShUp, _ := makeQ8SoABuf(ctx, t, shDim, D, rng)
	bBar := allocV(64)
	z64 := allocH(64)
	clear(unsafe.Slice((*byte)(z64.Ptr), 64))
	if err := ctx.SDMACopySync(bBar.Ptr, true, z64.Ptr, false, 64, 0); err != nil {
		t.Fatal(err)
	}

	bLo := allocH(maxT * HCLR * 4)
	bXN := allocH(maxT * HCD * 4)
	bWRtr := allocH(nRtr * D * 4)
	bWShDot := allocH(D * 4)
	fill(bLo, 0.5)
	fill(bXN, 0.5)
	fill(bWRtr, 0.05)
	fill(bWShDot, 0.05)

	bX0 := allocH(maxT * D * 4)
	bXH0 := allocH(maxT * D * 4)
	bRtr0 := allocH(maxT * nRtr * 4)
	bShD0 := allocH(maxT * 4)
	bShH0 := allocH(maxT * shDim * 4)

	bShH1 := allocH(maxT * shDim * 4)

	for _, bt := range []uint32{1, 2, 4, 6, 8, 9, 10, 12, 16} {
		clear(bX0.F32Slice())
		clear(bXH0.F32Slice())
		clear(bRtr0.F32Slice())
		clear(bShD0.F32Slice())
		clear(bShH0.F32Slice())
		clear(bShH1.F32Slice())

		// Reference: HCUpMixWMMAHost_Dyn + Barrier + (RouterShDot_Dyn || old SharedGateUpSwiGLU)
		pcUp := DecodeHCUpMixDynPushConst{
			WUpAddr: bWUp.Addr, LoAddr: bLo.Addr, XNAddr: bXN.Addr,
			XAddr: bX0.Addr, XHostAddr: bXH0.Addr, BatchT: bt,
		}
		pcRt := DecodeRouterShDotDynPushConst{
			XAddr: bX0.Addr, WRouterAddr: bWRtr.Addr, RouterOutAddr: bRtr0.Addr,
			WShDotAddr: bWShDot.Addr, ShDotOutAddr: bShD0.Addr, BatchT: bt,
		}
		rec.Reset()
		_ = rec.DispatchDirectArgs(kUpDyn, 128, 1, 1, D/16, 1, 1, unsafe.Pointer(&pcUp), uint64(unsafe.Sizeof(pcUp)))
		rec.BarrierCompute(true)
		_ = rec.DispatchDirectArgs(kRtrDyn, 256, 1, 1, nRtr/4, 1, 1, unsafe.Pointer(&pcRt), uint64(unsafe.Sizeof(pcRt)))
		for t0 := uint32(0); t0 < bt; t0 += 6 {
			rem := bt - t0
			kSG := kSG6
			if rem == 1 {
				kSG = kSG1
			} else if rem <= 4 {
				kSG = kSG4
			}
			pcSG := DecodeSharedGateUpPushConst{
				XAddr: bX0.Addr + uint64(t0)*D*4, WShGateAddr: bWShGate.Addr,
				WShUpAddr: bWShUp.Addr, ShHidOutAddr: bShH0.Addr + uint64(t0)*shDim*4,
			}
			_ = rec.DispatchDirectArgs(kSG, 128, 1, 1, shDim/4, 1, 1, unsafe.Pointer(&pcSG), uint64(unsafe.Sizeof(pcSG)))
		}
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("ref failed T=%d: %v", bt, err)
		}

		// Candidate A standalone: DecodeSharedGateUpSwiGLU_Dyn
		pcSGD := DecodeSharedGateUpDynPushConst{
			XAddr: bX0.Addr, WShGateAddr: bWShGate.Addr,
			WShUpAddr: bWShUp.Addr, ShHidOutAddr: bShH1.Addr, BatchT: bt,
		}
		rec.Reset()
		_ = rec.DispatchDirectArgs(kSGDyn, 128, 1, 1, shDim/4, 1, 1, unsafe.Pointer(&pcSGD), uint64(unsafe.Sizeof(pcSGD)))
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatalf("sgDyn failed T=%d: %v", bt, err)
		}

		var maxSG1 float64
		for i := 0; i < int(bt)*shDim; i++ {
			if d := math.Abs(float64(bShH0.F32Slice()[i] - bShH1.F32Slice()[i])); d > maxSG1 {
				maxSG1 = d
			}
		}
		t.Logf("Step3 T=%2d: sgDyn maxDiff=%g", bt, maxSG1)
		if maxSG1 > 1e-4 {
			t.Fatalf("mismatch T=%d: maxDiff=%g", bt, maxSG1)
		}
	}

	// Standalone A/B Benchmark (VRAM buffers)
	_ = bBar
	vLo := allocV(maxT * HCLR * 4)
	vXN := allocV(maxT * HCD * 4)
	vX := allocV(maxT * D * 4)
	vXH := allocH(maxT * D * 4)
	vWRtr := allocV(nRtr * D * 4)
	vRtrOut := allocV(maxT * nRtr * 4)
	vWShDot := allocV(D * 4)
	vShDotOut := allocV(maxT * 4)
	vShHidOut := allocV(maxT * shDim * 4)

	const iters = 100
	for _, bt := range []uint32{1, 4, 6, 8, 9, 10, 12, 16} {
		pcUp := DecodeHCUpMixDynPushConst{
			WUpAddr: bWUp.Addr, LoAddr: vLo.Addr, XNAddr: vXN.Addr,
			XAddr: vX.Addr, XHostAddr: vXH.Addr, BatchT: bt,
		}
		pcRtD := DecodeRouterShDotDynPushConst{
			XAddr: vX.Addr, WRouterAddr: vWRtr.Addr, RouterOutAddr: vRtrOut.Addr,
			WShDotAddr: vWShDot.Addr, ShDotOutAddr: vShDotOut.Addr, BatchT: bt,
		}
		pcSGD := DecodeSharedGateUpDynPushConst{
			XAddr: vX.Addr, WShGateAddr: bWShGate.Addr,
			WShUpAddr: bWShUp.Addr, ShHidOutAddr: vShHidOut.Addr, BatchT: bt,
		}

		// Old: HCUpMixWMMAHost_Dyn + Bar + (RouterShDot_old || SharedGateUp_old)
		runOld := func(n int) float64 {
			rec.Reset()
			for i := 0; i < n; i++ {
				_ = rec.DispatchDirectArgs(kUpDyn, 128, 1, 1, D/16, 1, 1, unsafe.Pointer(&pcUp), uint64(unsafe.Sizeof(pcUp)))
				rec.BarrierCompute(true)
				if bt >= 9 {
					_ = rec.DispatchDirectArgs(kRtrDyn, 256, 1, 1, nRtr/4, 1, 1, unsafe.Pointer(&pcRtD), uint64(unsafe.Sizeof(pcRtD)))
				} else {
					kR := kRtr8
					if bt == 1 {
						kR = kRtr1
					} else if bt <= 4 {
						kR = kRtr4
					}
					pcRt := DecodeRouterShDotPushConst{
						XAddr: vX.Addr, WRouterAddr: vWRtr.Addr, RouterOutAddr: vRtrOut.Addr,
						WShDotAddr: vWShDot.Addr, ShDotOutAddr: vShDotOut.Addr,
					}
					_ = rec.DispatchDirectArgs(kR, 64, 1, 1, nRtr/4, 1, 1, unsafe.Pointer(&pcRt), uint64(unsafe.Sizeof(pcRt)))
				}
				for t0 := uint32(0); t0 < bt; t0 += 6 {
					rem := bt - t0
					kSG := kSG6
					if rem == 1 {
						kSG = kSG1
					} else if rem <= 4 {
						kSG = kSG4
					}
					pcSG := DecodeSharedGateUpPushConst{
						XAddr: vX.Addr + uint64(t0)*D*4, WShGateAddr: bWShGate.Addr,
						WShUpAddr: bWShUp.Addr, ShHidOutAddr: vShHidOut.Addr + uint64(t0)*shDim*4,
					}
					_ = rec.DispatchDirectArgs(kSG, 128, 1, 1, shDim/4, 1, 1, unsafe.Pointer(&pcSG), uint64(unsafe.Sizeof(pcSG)))
				}
				rec.BarrierCompute(true)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			return float64(time.Since(t0).Microseconds()) / float64(n)
		}
		// Candidate A: HCUpMixWMMAHost_Dyn + Bar + (RouterShDot_Dyn || SharedGateUp_Dyn)
		runCandA := func(n int) float64 {
			rec.Reset()
			for i := 0; i < n; i++ {
				_ = rec.DispatchDirectArgs(kUpDyn, 128, 1, 1, D/16, 1, 1, unsafe.Pointer(&pcUp), uint64(unsafe.Sizeof(pcUp)))
				rec.BarrierCompute(true)
				_ = rec.DispatchDirectArgs(kRtrDyn, 256, 1, 1, nRtr/4, 1, 1, unsafe.Pointer(&pcRtD), uint64(unsafe.Sizeof(pcRtD)))
				_ = rec.DispatchDirectArgs(kSGDyn, 128, 1, 1, shDim/4, 1, 1, unsafe.Pointer(&pcSGD), uint64(unsafe.Sizeof(pcSGD)))
				rec.BarrierCompute(true)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			return float64(time.Since(t0).Microseconds()) / float64(n)
		}
		runSGOld := func(n int) float64 {
			rec.Reset()
			for i := 0; i < n; i++ {
				for t0 := uint32(0); t0 < bt; t0 += 6 {
					rem := bt - t0
					kSG := kSG6
					if rem == 1 {
						kSG = kSG1
					} else if rem <= 4 {
						kSG = kSG4
					}
					pcSG := DecodeSharedGateUpPushConst{
						XAddr: vX.Addr + uint64(t0)*D*4, WShGateAddr: bWShGate.Addr,
						WShUpAddr: bWShUp.Addr, ShHidOutAddr: vShHidOut.Addr + uint64(t0)*shDim*4,
					}
					_ = rec.DispatchDirectArgs(kSG, 128, 1, 1, shDim/4, 1, 1, unsafe.Pointer(&pcSG), uint64(unsafe.Sizeof(pcSG)))
				}
				rec.BarrierCompute(true)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			return float64(time.Since(t0).Microseconds()) / float64(n)
		}
		runSGDyn := func(n int) float64 {
			rec.Reset()
			for i := 0; i < n; i++ {
				_ = rec.DispatchDirectArgs(kSGDyn, 128, 1, 1, shDim/4, 1, 1, unsafe.Pointer(&pcSGD), uint64(unsafe.Sizeof(pcSGD)))
				rec.BarrierCompute(true)
			}
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			return float64(time.Since(t0).Microseconds()) / float64(n)
		}
		_ = runSGOld(10)
		sgOldUS := runSGOld(iters)
		_ = runSGDyn(10)
		sgDynUS := runSGDyn(iters)
		_ = runOld(10)
		oldUS := runOld(iters)
		_ = runCandA(10)
		aUS := runCandA(iters)
		t.Logf("BENCH ShGU   T=%2d: old=%6.2f us | dyn=%6.2f us (%.2fx)", bt, sgOldUS, sgDynUS, sgOldUS/sgDynUS)
		t.Logf("BENCH Up+RtS T=%2d: old=%6.2f us | A(unfus)=%6.2f us (vs old: %.2fx)",
			bt, oldUS, aUS, oldUS/aUS)
	}
}
