package isa

import (
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestMoEWaveReduceHCWriteNormDiffAndBenchR9700(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatal(err)
	}

	kGemm, err := ctx.LoadSpec(BuildGemmFP16F16X128x128RawSpec())
	if err != nil {
		t.Fatalf("LoadSpec GemmFP16: %v", err)
	}
	kWR, err := ctx.LoadSpec(MoEWaveReduceF16Q16Spec())
	if err != nil {
		t.Fatalf("LoadSpec MoEWaveReduce: %v", err)
	}
	kHC, err := ctx.LoadSpec(PrefillHCWriteNormQ16Spec())
	if err != nil {
		t.Fatalf("LoadSpec HCWriteNorm: %v", err)
	}
	kFused, err := ctx.LoadSpec(MoEWaveReduceHCWriteNormSpec())
	if err != nil {
		t.Fatalf("LoadSpec MoEWaveReduceHCWriteNorm: %v", err)
	}
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	fp16Bits := func(h uint16) float32 {
		s := uint32(h>>15) & 1
		e := uint32(h>>10) & 0x1f
		m := uint32(h) & 0x3ff
		if e == 0 {
			if m == 0 {
				return math.Float32frombits(s << 31)
			}
			return float32(math.Ldexp(float64(m), -24)) * float32(1-2*int(s))
		}
		if e == 31 {
			return math.Float32frombits((s << 31) | 0x7f800000 | (m << 13))
		}
		return math.Float32frombits((s << 31) | ((e + 112) << 23) | (m << 13))
	}
	f32ToF16 := func(f float32) uint16 {
		b := math.Float32bits(f)
		s := uint16((b >> 16) & 0x8000)
		e := int((b>>23)&0xff) - 127 + 15
		m := (b & 0x7fffff) + 0x1000
		if m >= 0x800000 {
			m = 0
			e++
		}
		if e <= 0 {
			return s
		}
		if e >= 31 {
			return s | 0x7bff
		}
		return s | uint16(e<<10) | uint16(m>>13)
	}
	quantQ16 := func(src []float32, dstQ []int16, dstSc []float32) {
		for blk := 0; blk < len(src)/32; blk++ {
			var ma float32
			for i := range 32 {
				v := float32(math.Abs(float64(src[blk*32+i])))
				if v > ma {
					ma = v
				}
			}
			dstSc[blk] = ma / 32767.0
			var inv float32
			if ma > 1e-30 {
				inv = 32767.0 / ma
			}
			for i := range 32 {
				qv := int(math.RoundToEven(float64(src[blk*32+i] * inv)))
				if qv > 32767 {
					qv = 32767
				} else if qv < -32767 {
					qv = -32767
				}
				dstQ[blk*32+i] = int16(qv)
			}
		}
	}

	rng := rand.New(rand.NewSource(1223))

	// 1. Verify GemmFP16F16X128x128 Flags=20 (RowSc + OutF16) vs Flags=16 (RowSc F32)
	t.Run("GemmFP16_RowScF16_Flags20", func(t *testing.T) {
		const M, N, K = uint32(131), uint32(2560), uint32(64)
		bX, _ := ctx.AllocVRAM(uint64(M) * uint64(K) * 2)
		defer bX.Free()
		bW, _ := ctx.AllocVRAM(uint64(N) * uint64(K) * 2)
		defer bW.Free()
		bSc, _ := ctx.AllocVRAM(uint64(M) * 4)
		defer bSc.Free()
		bYF32, _ := ctx.AllocVRAM(uint64(M) * uint64(N) * 4)
		defer bYF32.Free()
		bYF16, _ := ctx.AllocVRAM(uint64(M) * uint64(N) * 2)
		defer bYF16.Free()

		xu := unsafe.Slice((*uint16)(bX.Ptr), M*K)
		for i := range xu {
			xu[i] = f32ToF16(float32(rng.NormFloat64() * 0.3))
		}
		wu := unsafe.Slice((*uint16)(bW.Ptr), N*K)
		for i := range wu {
			wu[i] = f32ToF16(float32(rng.NormFloat64() * 0.3))
		}
		for i := range bSc.F32Slice() {
			bSc.F32Slice()[i] = float32(rng.NormFloat64() * 0.8)
		}
		pc16 := PrefillGemmF16XPushConst{
			XAddr: bX.Addr, WAddr: bW.Addr, YAddr: bYF32.Addr, Y2Addr: bSc.Addr,
			M: M, N: N, K: K, GScale: 1.0, Flags: 16,
		}
		pc20 := pc16
		pc20.YAddr = bYF16.Addr
		pc20.Flags = 20

		rec.Reset()
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, kGemm, unsafe.Pointer(&pc16), uint64(unsafe.Sizeof(pc16)), hsa.D3((N+127)/128, (M+127)/128, 1)); err != nil {
			t.Fatal(err)
		}
		if err := ctx.RecordDispatch(rec, kGemm, unsafe.Pointer(&pc20), uint64(unsafe.Sizeof(pc20)), hsa.D3((N+127)/128, (M+127)/128, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		f32 := bYF32.F32Slice()
		f16 := unsafe.Slice((*uint16)(bYF16.Ptr), M*N)
		var maxD float64
		maxI := -1
		for i := range f32 {
			d := math.Abs(float64(fp16Bits(f32ToF16(f32[i])) - fp16Bits(f16[i])))
			if d > maxD {
				maxD = d
				maxI = i
			}
		}
		if maxD > 1e-2 {
			t.Fatalf("GemmFP16 Flags=20 mismatch maxD=%g at i=%d (r=%d c=%d): refF32=%g refF16=%g gotF16=%g (bits=0x%04x)",
				maxD, maxI, maxI/int(N), maxI%int(N), f32[maxI], fp16Bits(f32ToF16(f32[maxI])), fp16Bits(f16[maxI]), f16[maxI])
		}
		t.Logf("GemmFP16 Flags=20 PASS maxD=%g", maxD)
	})

	// 2. Verify MoEWaveReduceF16Q16(Flags=2|1) & MoEWaveReduceHCWriteNorm across cnt=0,1,2,3,10, F32/F16, Q16/F32, ESP
	const D = uint32(2560)
	bNormW, _ := ctx.AllocVRAM(4 * uint64(D) * 4)
	defer bNormW.Free()
	for i := range bNormW.F32Slice() {
		bNormW.F32Slice()[i] = 0.5 + rng.Float32()
	}
	bESP, _ := ctx.AllocVRAM(uint64(D) * 4)
	defer bESP.Free()
	var nrm float64
	for i := range bESP.F32Slice() {
		v := rng.NormFloat64()
		bESP.F32Slice()[i] = float32(v)
		nrm += v * v
	}
	invNrm := float32(1.0 / math.Sqrt(nrm))
	for i := range bESP.F32Slice() {
		bESP.F32Slice()[i] *= invNrm
	}

	cnts := []uint32{0, 1, 2, 3, 10, 2, 10, 1}
	T := uint32(len(cnts))
	perm := []uint32{5, 2, 7, 0, 4, 6, 1, 3} // permuted tok != wgIdX!

	var totRows uint32
	for _, c := range cnts {
		totRows += c
	}
	bSrc, _ := ctx.AllocVRAM(uint64(totRows) * uint64(D) * 2)
	defer bSrc.Free()
	srcU16 := unsafe.Slice((*uint16)(bSrc.Ptr), totRows*D)
	for i := range srcU16 {
		srcU16[i] = f32ToF16(float32(rng.NormFloat64() * 0.4))
	}
	bTokOff, _ := ctx.AllocVRAM(uint64(T) * 8)
	defer bTokOff.Free()
	bRow, _ := ctx.AllocVRAM(uint64(totRows) * 4)
	defer bRow.Free()
	bWt, _ := ctx.AllocVRAM(uint64(totRows) * 4)
	defer bWt.Free()
	tokOffU32 := unsafe.Slice((*uint32)(bTokOff.Ptr), T*2)
	rowU32 := unsafe.Slice((*uint32)(bRow.Ptr), totRows)
	wtF32 := bWt.F32Slice()
	var off uint32
	for u, c := range cnts {
		tokOffU32[u*2+0] = perm[u]
		tokOffU32[u*2+1] = (off << 5) | c
		for k := range c {
			rowU32[off+k] = off + k
			wtF32[off+k] = 0.05 + rng.Float32()*0.2
		}
		off += c
	}

	bPrevF32, _ := ctx.AllocVRAM(uint64(T) * uint64(D) * 4)
	defer bPrevF32.Free()
	bPrevF16, _ := ctx.AllocVRAM(uint64(T) * uint64(D) * 2)
	defer bPrevF16.Free()
	pF16U := unsafe.Slice((*uint16)(bPrevF16.Ptr), T*D)
	for i := range bPrevF32.F32Slice() {
		v := fp16Bits(f32ToF16(float32(rng.NormFloat64() * 0.5)))
		bPrevF32.F32Slice()[i] = v
		pF16U[i] = f32ToF16(v)
	}
	bInj, _ := ctx.AllocVRAM(uint64(T) * 4 * 4)
	defer bInj.Free()
	for i := range bInj.F32Slice() {
		bInj.F32Slice()[i] = float32(rng.NormFloat64() * 1.2)
	}

	type fc struct {
		name     string
		shExpF16 bool
		useQ16   bool
		espMode  int // 0=off, 1=proj-sub, 2=add
	}
	for _, tc := range []fc{
		{"F32_Q16_NoESP", false, true, 0},
		{"F16_Q16_NoESP", true, true, 0},
		{"F16_Q16_ESPProj", true, true, 1},
		{"F16_Q16_ESPAdd", true, true, 2},
		{"F16_F32_NoESP", true, false, 0},
	} {
		bPrevTmp, _ := ctx.AllocVRAM(uint64(T) * uint64(D) * 4)
		bRFull1, _ := ctx.AllocVRAM(uint64(T) * 4 * uint64(D) * 4)
		bRFull2, _ := ctx.AllocVRAM(uint64(T) * 4 * uint64(D) * 4)
		bRQ16_1, _ := ctx.AllocVRAM(uint64(T) * 4 * uint64(D) * 2)
		bRQ16_2, _ := ctx.AllocVRAM(uint64(T) * 4 * uint64(D) * 2)
		bRSc1, _ := ctx.AllocVRAM(uint64(T) * 4 * 80 * 4)
		bRSc2, _ := ctx.AllocVRAM(uint64(T) * 4 * 80 * 4)
		bXN1, _ := ctx.AllocVRAM(uint64(T) * 4 * uint64(D) * 2)
		bXN2, _ := ctx.AllocVRAM(uint64(T) * 4 * uint64(D) * 2)

		rInit := make([]float32, T*4*D)
		for i := range rInit {
			rInit[i] = float32(rng.NormFloat64() * 1.8)
		}
		copy(bRFull1.F32Slice(), rInit)
		copy(bRFull2.F32Slice(), rInit)
		quantQ16(rInit, unsafe.Slice((*int16)(bRQ16_1.Ptr), T*4*D), bRSc1.F32Slice())
		copy(bRQ16_2.Bytes(), bRQ16_1.Bytes())
		copy(bRSc2.Bytes(), bRSc1.Bytes())
		copy(bPrevTmp.Bytes(), bPrevF32.Bytes())

		var wrFlags, hcFlags, fusFlags uint32
		var dstAddr = bPrevTmp.Addr
		hcFlags = 1 | 2 | 64
		fusFlags = 2 | 64
		if tc.shExpF16 {
			wrFlags = 2
			fusFlags |= 512
			dstAddr = bPrevF16.Addr
		}
		if tc.useQ16 {
			hcFlags |= 4 | 8
			fusFlags |= 4 | 8
		}
		var espAddr uint64
		var espSc float32
		if tc.espMode != 0 {
			espAddr = bESP.Addr
			espSc = 0.25
			hcFlags |= 32
			fusFlags |= 32
			if tc.espMode == 2 {
				hcFlags |= 128
				fusFlags |= 128
			}
		}

		// Reference: MoEWaveReduce(Flags=0/2, writes F32 to bPrevTmp) -> HCWriteNormQ16(PrevIsF32)
		bWRDst, _ := ctx.AllocVRAM(uint64(T) * uint64(D) * 4)
		copy(bWRDst.Bytes(), bPrevF32.Bytes())
		pcWR := MoEWaveReduceQ16PushConst{
			SrcAddr: bSrc.Addr, DstAddr: bWRDst.Addr,
			TokOffAddr: bTokOff.Addr, RowAddr: bRow.Addr, WtAddr: bWt.Addr,
			UCount: T, Cols: D, Flags: wrFlags,
		}
		if tc.shExpF16 {
			// For ref F16->F32: pass bPrevF16 as DstAddr -> WAIT: Flags=0 writes F32 into DstAddr!
			// So run WR(Flags=2) into separate F32? Wait: WR(Flags=2) writes F32 to DstAddr which aliases F16!
			// Here test WR(Flags=0) on exact FP16-rounded bWRDst (identical math!), AND separately test WR(Flags=2|1)!
			pcWR.Flags = 0
		}
		pcHC := PrefillHCWriteNormPushConst{
			RFullAddr: bRFull1.Addr, RQ16Addr: bRQ16_1.Addr, RQ16ScaleAddr: bRSc1.Addr,
			PrevOutAddr: bWRDst.Addr, PrevInjAddr: bInj.Addr, NormWAddr: bNormW.Addr,
			XNOutAddr: bXN1.Addr, ESPDirAddr: espAddr, ESPScale: espSc, T: T, Flags: hcFlags,
		}
		pcFus := MoEWaveReduceHCWriteNormPushConst{
			SrcAddr: bSrc.Addr, DstAddr: dstAddr,
			TokOffAddr: bTokOff.Addr, RowAddr: bRow.Addr, WtAddr: bWt.Addr,
			RFullAddr: bRFull2.Addr, RQ16Addr: bRQ16_2.Addr, RQ16ScaleAddr: bRSc2.Addr,
			PrevInjAddr: bInj.Addr, NormWAddr: bNormW.Addr, XNOutAddr: bXN2.Addr,
			ESPDirAddr: espAddr, ESPScale: espSc, UCount: T, Flags: fusFlags,
		}

		rec.Reset()
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, kWR, unsafe.Pointer(&pcWR), uint64(unsafe.Sizeof(pcWR)), hsa.D3(2, T, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if err := ctx.RecordDispatch(rec, kHC, unsafe.Pointer(&pcHC), uint64(unsafe.Sizeof(pcHC)), hsa.D3(T, 1, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if err := ctx.RecordDispatch(rec, kFused, unsafe.Pointer(&pcFus), uint64(unsafe.Sizeof(pcFus)), hsa.D3(T, 1, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}

		xn1 := unsafe.Slice((*uint16)(bXN1.Ptr), T*4*D)
		xn2 := unsafe.Slice((*uint16)(bXN2.Ptr), T*4*D)
		var maxXN float64
		for i := range xn1 {
			d := math.Abs(float64(fp16Bits(xn1[i]) - fp16Bits(xn2[i])))
			if d > maxXN {
				maxXN = d
			}
		}
		var maxR float64
		if tc.useQ16 {
			q1 := unsafe.Slice((*int16)(bRQ16_1.Ptr), T*4*D)
			q2 := unsafe.Slice((*int16)(bRQ16_2.Ptr), T*4*D)
			for i := range q1 {
				d := math.Abs(float64(int(q1[i]) - int(q2[i])))
				if d > maxR {
					maxR = d
				}
			}
		} else {
			r1, r2 := bRFull1.F32Slice(), bRFull2.F32Slice()
			for i := range r1 {
				d := math.Abs(float64(r1[i] - r2[i]))
				if d > maxR {
					maxR = d
				}
			}
		}

		bWRDst.Free()
		bPrevTmp.Free()
		bRFull1.Free()
		bRFull2.Free()
		bRQ16_1.Free()
		bRQ16_2.Free()
		bRSc1.Free()
		bRSc2.Free()
		bXN1.Free()
		bXN2.Free()

		if maxXN > 2e-3 || (tc.useQ16 && maxR > 1) || (!tc.useQ16 && maxR > 1e-4) {
			t.Fatalf("[%s] FAIL maxXN=%g maxR=%g", tc.name, maxXN, maxR)
		}
		t.Logf("[%s] PASS maxXN=%g maxR=%g", tc.name, maxXN, maxR)
	}

	// Verify MoEWaveReduceF16Q16(Flags=2|1) writes identical Q16 vs Flags=1 on FP16-rounded PrevOut
	t.Run("MoEWaveReduce_Flags2_1", func(t *testing.T) {
		bQ1, _ := ctx.AllocVRAM(uint64(T) * uint64(D) * 2)
		defer bQ1.Free()
		bSc1, _ := ctx.AllocVRAM(uint64(T) * 80 * 4)
		defer bSc1.Free()
		bQ2, _ := ctx.AllocVRAM(uint64(T) * uint64(D) * 2)
		defer bQ2.Free()
		bSc2, _ := ctx.AllocVRAM(uint64(T) * 80 * 4)
		defer bSc2.Free()
		pc1 := MoEWaveReduceQ16PushConst{
			SrcAddr: bSrc.Addr, DstAddr: bPrevF32.Addr,
			TokOffAddr: bTokOff.Addr, RowAddr: bRow.Addr, WtAddr: bWt.Addr,
			DmQ16Addr: bQ1.Addr, DmQ16ScAddr: bSc1.Addr, UCount: T, Cols: D, Flags: 1,
		}
		pc2 := pc1
		pc2.DstAddr = bPrevF16.Addr
		pc2.DmQ16Addr = bQ2.Addr
		pc2.DmQ16ScAddr = bSc2.Addr
		pc2.Flags = 2 | 1
		rec.Reset()
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, kWR, unsafe.Pointer(&pc1), uint64(unsafe.Sizeof(pc1)), hsa.D3(2, T, 1)); err != nil {
			t.Fatal(err)
		}
		if err := ctx.RecordDispatch(rec, kWR, unsafe.Pointer(&pc2), uint64(unsafe.Sizeof(pc2)), hsa.D3(2, T, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		q1 := unsafe.Slice((*int16)(bQ1.Ptr), T*D)
		q2 := unsafe.Slice((*int16)(bQ2.Ptr), T*D)
		var maxD int
		for i := range q1 {
			d := int(q1[i]) - int(q2[i])
			if d < 0 {
				d = -d
			}
			if d > maxD {
				maxD = d
			}
		}
		if maxD > 0 {
			t.Fatalf("MoEWaveReduce Flags=2|1 mismatch maxD=%d", maxD)
		}
		t.Logf("MoEWaveReduce Flags=2|1 PASS maxD=%d (bit-exact!)", maxD)
	})

	// 3. Benchmark at T=18,432 (10 experts/tok, x45 steady-state layers)
	const BT = uint32(18432)
	const BRows = BT * 10
	bBSrc, _ := ctx.AllocVRAM(uint64(BRows) * uint64(D) * 2)
	defer bBSrc.Free()
	bBPrevF32, _ := ctx.AllocVRAM(uint64(BT) * uint64(D) * 4)
	defer bBPrevF32.Free()
	bBPrevF16, _ := ctx.AllocVRAM(uint64(BT) * uint64(D) * 2)
	defer bBPrevF16.Free()
	bBTokOff, _ := ctx.AllocVRAM(uint64(BT) * 8)
	defer bBTokOff.Free()
	bBRow, _ := ctx.AllocVRAM(uint64(BRows) * 4)
	defer bBRow.Free()
	bBWt, _ := ctx.AllocVRAM(uint64(BRows) * 4)
	defer bBWt.Free()
	bBDmQ, _ := ctx.AllocVRAM(uint64(BT) * uint64(D) * 2)
	defer bBDmQ.Free()
	bBDmSc, _ := ctx.AllocVRAM(uint64(BT) * 80 * 4)
	defer bBDmSc.Free()
	bBRQ, _ := ctx.AllocVRAM(uint64(BT) * 4 * uint64(D) * 2)
	defer bBRQ.Free()
	bBRSc, _ := ctx.AllocVRAM(uint64(BT) * 4 * 80 * 4)
	defer bBRSc.Free()
	bBInj, _ := ctx.AllocVRAM(uint64(BT) * 4 * 4)
	defer bBInj.Free()
	bBXN, _ := ctx.AllocVRAM(uint64(BT) * 4 * uint64(D) * 2)
	defer bBXN.Free()

	btu := unsafe.Slice((*uint32)(bBTokOff.Ptr), BT*2)
	bru := unsafe.Slice((*uint32)(bBRow.Ptr), BRows)
	bwf := bBWt.F32Slice()
	for tok := range BT {
		btu[tok*2+0] = tok
		btu[tok*2+1] = ((tok * 10) << 5) | 10
		for k := range uint32(10) {
			idx := tok*10 + k
			bru[idx] = idx
			bwf[idx] = 0.1
		}
	}

	pcBWR := MoEWaveReduceQ16PushConst{
		SrcAddr: bBSrc.Addr, DstAddr: bBPrevF32.Addr,
		TokOffAddr: bBTokOff.Addr, RowAddr: bBRow.Addr, WtAddr: bBWt.Addr,
		DmQ16Addr: bBDmQ.Addr, DmQ16ScAddr: bBDmSc.Addr, UCount: BT, Cols: D, Flags: 1,
	}
	pcBHC := PrefillHCWriteNormPushConst{
		RQ16Addr: bBRQ.Addr, RQ16ScaleAddr: bBRSc.Addr,
		PrevOutAddr: bBDmQ.Addr, PrevScAddr: bBDmSc.Addr, PrevInjAddr: bBInj.Addr,
		NormWAddr: bNormW.Addr, XNOutAddr: bBXN.Addr, T: BT, Flags: 1 | 2 | 4 | 8 | 16 | 64,
	}
	pcBFus := MoEWaveReduceHCWriteNormPushConst{
		SrcAddr: bBSrc.Addr, DstAddr: bBPrevF16.Addr,
		TokOffAddr: bBTokOff.Addr, RowAddr: bBRow.Addr, WtAddr: bBWt.Addr,
		RQ16Addr: bBRQ.Addr, RQ16ScaleAddr: bBRSc.Addr,
		PrevInjAddr: bBInj.Addr, NormWAddr: bNormW.Addr, XNOutAddr: bBXN.Addr,
		UCount: BT, Flags: 2 | 4 | 8 | 64 | 512,
	}

	timeRec := func(fn func()) float64 {
		rec.Reset()
		fn()
		_, _ = rec.SubmitAndWait(q)
		_, _ = rec.SubmitAndWait(q)
		const reps = 8
		var sum time.Duration
		for range reps {
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			sum += time.Since(t0)
		}
		return float64(sum.Microseconds()) / float64(reps) / 1000.0
	}
	msRef := timeRec(func() {
		if err := ctx.RecordDispatch(rec, kWR, unsafe.Pointer(&pcBWR), uint64(unsafe.Sizeof(pcBWR)), hsa.D3(2, BT, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if err := ctx.RecordDispatch(rec, kHC, unsafe.Pointer(&pcBHC), uint64(unsafe.Sizeof(pcBHC)), hsa.D3(BT, 1, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
	})
	msFus := timeRec(func() {
		if err := ctx.RecordDispatch(rec, kFused, unsafe.Pointer(&pcBFus), uint64(unsafe.Sizeof(pcBFus)), hsa.D3(BT, 1, 1)); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
	})
	t.Logf("[BENCH T=18432] WR(F32in->Q16)+HC(PrevQ16)=%.3f ms (x45=%.1f ms) -> Fused(F16in)=%.3f ms (x45=%.1f ms) | saved %.1f ms/45L (%.2fx!)",
		msRef, msRef*45, msFus, msFus*45, (msRef-msFus)*45, msRef/msFus)
}
