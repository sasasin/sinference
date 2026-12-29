package isa

import (
	"bytes"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestSealKVViterbiMWBitExactAndBenchR9700(t *testing.T) {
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

	cbData, _ := BuildSealKVCodebookL10()
	cbBuf, err := ctx.AllocVRAM(uint64(len(cbData) * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer cbBuf.Free()
	copy(cbBuf.F32Slice(), cbData[:])

	const nTok = 4096
	const nPages = nTok / 4
	const nRows = nTok * 2 * 2

	rng := rand.New(rand.NewSource(42))
	bResNorm, err := ctx.AllocVRAM(uint64(nRows * 256 * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer bResNorm.Free()
	rnSlice := bResNorm.F32Slice()
	for i := range rnSlice {
		rnSlice[i] = float32(rng.NormFloat64())
	}

	bResSc, err := ctx.AllocVRAM(uint64(nRows * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer bResSc.Free()
	rsSlice := bResSc.U32Slice()
	for i := range rsSlice {
		rsSlice[i] = math.Float32bits(0.25 + rng.Float32()*2.0)
	}

	bP2S, err := ctx.AllocVRAM(uint64(nPages * 4))
	if err != nil {
		t.Fatal(err)
	}
	defer bP2S.Free()
	p2sSlice := bP2S.U32Slice()
	for i := range p2sSlice {
		p2sSlice[i] = uint32(i)
	}

	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	for _, bits := range []int{4, 2} {
		for _, fast := range []bool{false, true} {
			mode := "V2"
			spec1W := BuildSealKVViterbiEncodeV2RawSpec(bits)
			specMW := BuildSealKVViterbiEncodeV2MWRawSpec(bits)
			if fast {
				mode = "V3Fast"
				spec1W = BuildSealKVViterbiEncodeV3FastRawSpec(bits)
				specMW = BuildSealKVViterbiEncodeV3FastMWRawSpec(bits)
			}
			t.Logf("[bits=%d %s] 1W: VGPR=%d SGPR=%d LDS=%dB LocalX=%d Code=%dB", bits, mode, spec1W.VGPRCount, spec1W.SGPRCount, spec1W.LDSBytes, spec1W.MaxWGSize, len(spec1W.Code)*4)
			t.Logf("[bits=%d %s] MW: VGPR=%d SGPR=%d LDS=%dB LocalX=%d Code=%dB", bits, mode, specMW.VGPRCount, specMW.SGPRCount, specMW.LDSBytes, specMW.MaxWGSize, len(specMW.Code)*4)

			k1W, err := ctx.LoadSpec(spec1W)
			if err != nil {
				t.Fatalf("LoadSpec 1W(%d,%s): %v", bits, mode, err)
			}
			kMW, err := ctx.LoadSpec(specMW)
			if err != nil {
				t.Fatalf("LoadSpec MW(%d,%s): %v", bits, mode, err)
			}

			wordsPerCell := uint64(8 * bits)
			codeBytes := uint64(nTok*2) * wordsPerCell * 4
			scBytes := uint64(nTok*2) * 4

			bCode1W, _ := ctx.AllocVRAM(codeBytes)
			defer bCode1W.Free()
			bSc1W, _ := ctx.AllocVRAM(scBytes)
			defer bSc1W.Free()
			bCodeMW, _ := ctx.AllocVRAM(codeBytes)
			defer bCodeMW.Free()
			bScMW, _ := ctx.AllocVRAM(scBytes)
			defer bScMW.Free()

			runOne := func(k *hsa.Kernel, bCode, bSc *hsa.Buffer, side, totJobs, stride uint32) time.Duration {
				grid := uint32(nTok * 4)
				if totJobs > 0 {
					grid = stride
				}
				pc := SealKVViterbiPushConst{
					ResNormAddr:    bResNorm.Addr,
					ResScaleAddr:   bResSc.Addr,
					CodebookAddr:   cbBuf.Addr,
					CacheCodeAddr:  bCode.Addr,
					CacheScaleAddr: bSc.Addr,
					PageToSlotAddr: bP2S.Addr,
					SysDirAddr:     0,
					StartTok:       0,
					Side:           side,
					TotalJobs:      totJobs,
					GridStride:     stride,
				}
				rec.Reset()
				ctx.RecordBarrierHostToCompute(rec)
				if err := ctx.RecordDispatch(rec, k, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), grid, 1, 1); err != nil {
					t.Fatal(err)
				}
				ctx.RecordBarrierCompute(rec)
				t0 := time.Now()
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatal(err)
				}
				return time.Since(t0)
			}

			for _, pers := range []struct {
				name   string
				tot    uint32
				stride uint32
			}{
				{"direct", 0, 0},
				{"persistent256", uint32(nTok * 4), 256},
			} {
				side := uint32(0)
				if bits == 2 {
					side = 1
				}
				clear(bCode1W.Bytes())
				clear(bSc1W.Bytes())
				clear(bCodeMW.Bytes())
				clear(bScMW.Bytes())
				runOne(k1W, bCode1W, bSc1W, side, pers.tot, pers.stride)
				runOne(kMW, bCodeMW, bScMW, side, pers.tot, pers.stride)
				if !bytes.Equal(bCode1W.Bytes(), bCodeMW.Bytes()) {
					g1, g2 := bCode1W.Bytes(), bCodeMW.Bytes()
					diffCnt, first := 0, -1
					for i := range g1 {
						if g1[i] != g2[i] {
							if first < 0 {
								first = i
							}
							diffCnt++
						}
					}
					t.Fatalf("bits=%d %s (%s) MW CODE MISMATCH: %d/%d bytes (first=%d: 1W=0x%02x MW=0x%02x)",
						bits, mode, pers.name, diffCnt, len(g1), first, g1[first], g2[first])
				}
				if !bytes.Equal(bSc1W.Bytes(), bScMW.Bytes()) {
					t.Fatalf("bits=%d %s (%s) MW SCALE MISMATCH", bits, mode, pers.name)
				}
				t.Logf("[bits=%d %s %s] MW BIT-EXACT PASS (0 bit diffs!)", bits, mode, pers.name)
			}

			// Warmup + 8 reps
			runOne(k1W, bCode1W, bSc1W, 0, 0, 0)
			runOne(kMW, bCodeMW, bScMW, 0, 0, 0)
			const reps = 8
			var sum1W, sumMW time.Duration
			for r := 0; r < reps; r++ {
				sum1W += runOne(k1W, bCode1W, bSc1W, 0, 0, 0)
				sumMW += runOne(kMW, bCodeMW, bScMW, 0, 0, 0)
			}
			avg1W := float64(sum1W.Microseconds()) / float64(reps) / 1000.0
			avgMW := float64(sumMW.Microseconds()) / float64(reps) / 1000.0
			t.Logf("[BENCH bits=%d %s, 4096 tok] 1W=%.3f ms -> MW=%.3f ms (%.2fx!)", bits, mode, avg1W, avgMW, avg1W/avgMW)
		}
	}
}

func TestSealKVViterbiSEMaskScalingR9700(t *testing.T) {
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
	cbData, _ := BuildSealKVCodebookL10()
	cbBuf, _ := ctx.AllocVRAM(uint64(len(cbData) * 4))
	defer cbBuf.Free()
	copy(cbBuf.F32Slice(), cbData[:])

	const nTok = 4096
	const nRows = nTok * 2 * 2
	bResNorm, _ := ctx.AllocVRAM(uint64(nRows * 256 * 4))
	defer bResNorm.Free()
	bResSc, _ := ctx.AllocVRAM(uint64(nRows * 4))
	defer bResSc.Free()
	for i := range bResSc.U32Slice() {
		bResSc.U32Slice()[i] = math.Float32bits(1.0)
	}
	bP2S, _ := ctx.AllocVRAM(uint64(nTok / 4 * 4))
	defer bP2S.Free()
	for i := range bP2S.U32Slice() {
		bP2S.U32Slice()[i] = uint32(i)
	}
	bRef, _ := ctx.AllocVRAM(uint64(nTok*2) * 32 * 4)
	defer bRef.Free()
	bCode, _ := ctx.AllocVRAM(uint64(nTok*2) * 32 * 4)
	defer bCode.Free()
	bSc, _ := ctx.AllocVRAM(uint64(nTok*2) * 4)
	defer bSc.Free()

	k, err := ctx.LoadSpec(BuildSealKVViterbiEncodeV3FastMWRawSpec(4))
	if err != nil {
		t.Fatal(err)
	}
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()

	pc := SealKVViterbiPushConst{
		ResNormAddr: bResNorm.Addr, ResScaleAddr: bResSc.Addr, CodebookAddr: cbBuf.Addr,
		CacheCodeAddr: bCode.Addr, CacheScaleAddr: bSc.Addr, PageToSlotAddr: bP2S.Addr,
	}
	cases := []struct {
		name string
		se   [4]uint32
	}{
		{"all64_FFFFFFFF", [4]uint32{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF}},
		{"32cu_000F000F", [4]uint32{0x000F000F, 0x000F000F, 0x000F000F, 0x000F000F}},
		{"16cu_00030003", [4]uint32{0x00030003, 0x00030003, 0x00030003, 0x00030003}},
		{"8cu_00000003", [4]uint32{0x00000003, 0x00000003, 0x00000003, 0x00000003}},
		{"16cu_SE0only", [4]uint32{0x00FF00FF, 0, 0, 0}},
		{"8cu_SE0only", [4]uint32{0x000F000F, 0, 0, 0}},
	}
	var baseMS float64
	for ci, tc := range cases {
		clear(bCode.Bytes())
		pc.CacheCodeAddr = bCode.Addr
		rec.Reset()
		rec.SetSEMask(tc.se[0], tc.se[1], tc.se[2], tc.se[3])
		ctx.RecordBarrierHostToCompute(rec)
		if err := ctx.RecordDispatch(rec, k, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), uint32(nTok*4), 1, 1); err != nil {
			t.Fatal(err)
		}
		ctx.RecordBarrierCompute(rec)
		if _, err := rec.SubmitAndWait(q); err != nil {
			t.Fatal(err)
		}
		if ci == 0 {
			copy(bRef.Bytes(), bCode.Bytes())
		} else if !bytes.Equal(bRef.Bytes(), bCode.Bytes()) {
			t.Fatalf("[%s] output mismatch vs all64!", tc.name)
		}
		const reps = 4
		var sum time.Duration
		for r := 0; r < reps; r++ {
			t0 := time.Now()
			if _, err := rec.SubmitAndWait(q); err != nil {
				t.Fatal(err)
			}
			sum += time.Since(t0)
		}
		ms := float64(sum.Microseconds()) / float64(reps) / 1000.0
		if ci == 0 {
			baseMS = ms
		}
		t.Logf("[SEMask %-16s] %.3f ms (%.2fx vs 64 CU, bit-exact!)", tc.name, ms, ms/baseMS)
	}
}
