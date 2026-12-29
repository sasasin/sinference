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

func TestSealKVViterbiRawBitExactAndBenchR9700(t *testing.T) {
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

	const nTok = 4096 // exact maxBatchToks in cmdSealEncodeRange!
	const nPages = nTok / 4
	const nRows = nTok * 2 * 2 // tok * kvh(2) * side(2)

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
			specIR := sealKVViterbiEncodeV2(bits, fast)
			specRaw := BuildSealKVViterbiEncodeV2RawSpec(bits)
			if fast {
				mode = "V3Fast"
				specRaw = BuildSealKVViterbiEncodeV3FastRawSpec(bits)
			}
			t.Logf("[bits=%d %s] IR:  VGPR=%d SGPR=%d LDS=%dB Code=%dB", bits, mode, specIR.VGPRCount, specIR.SGPRCount, specIR.LDSBytes, len(specIR.Code)*4)
			t.Logf("[bits=%d %s] Raw: VGPR=%d SGPR=%d LDS=%dB Code=%dB", bits, mode, specRaw.VGPRCount, specRaw.SGPRCount, specRaw.LDSBytes, len(specRaw.Code)*4)

			kIR, err := ctx.LoadSpec(specIR)
			if err != nil {
				t.Fatalf("LoadSpec IR(%d,%s): %v", bits, mode, err)
			}
			kRaw, err := ctx.LoadSpec(specRaw)
			if err != nil {
				t.Fatalf("LoadSpec Raw(%d,%s): %v", bits, mode, err)
			}

			wordsPerCell := uint64(8 * bits) // 2 halves * 4*bits u32
			codeBytes := uint64(nTok*2) * wordsPerCell * 4
			scBytes := uint64(nTok*2) * 4

			bCodeIR, _ := ctx.AllocVRAM(codeBytes)
			defer bCodeIR.Free()
			bScIR, _ := ctx.AllocVRAM(scBytes)
			defer bScIR.Free()
			bCodeRaw, _ := ctx.AllocVRAM(codeBytes)
			defer bCodeRaw.Free()
			bScRaw, _ := ctx.AllocVRAM(scBytes)
			defer bScRaw.Free()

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

			// 1. Bit-exactness check (normal + persistent grid-stride mode!)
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
				clear(bCodeIR.Bytes())
				clear(bScIR.Bytes())
				clear(bCodeRaw.Bytes())
				clear(bScRaw.Bytes())

				runOne(kIR, bCodeIR, bScIR, side, pers.tot, pers.stride)
				runOne(kRaw, bCodeRaw, bScRaw, side, pers.tot, pers.stride)

				gotIR := bCodeIR.Bytes()
				gotRaw := bCodeRaw.Bytes()
				if !bytes.Equal(gotIR, gotRaw) {
					diffCnt := 0
					firstIdx := -1
					for i := range gotIR {
						if gotIR[i] != gotRaw[i] {
							if firstIdx < 0 {
								firstIdx = i
							}
							diffCnt++
						}
					}
					t.Fatalf("bits=%d %s (%s) CODE MISMATCH: %d/%d bytes differ (first at byte %d: ir=0x%02x raw=0x%02x)",
						bits, mode, pers.name, diffCnt, len(gotIR), firstIdx, gotIR[firstIdx], gotRaw[firstIdx])
				}
				if !bytes.Equal(bScIR.Bytes(), bScRaw.Bytes()) {
					t.Fatalf("bits=%d %s (%s) SCALE MISMATCH", bits, mode, pers.name)
				}
				t.Logf("[bits=%d %s %s] BIT-EXACT PASS (%d bytes code + %d bytes scale = 0 bit diffs!)", bits, mode, pers.name, codeBytes, scBytes)
			}

			// 2. Benchmark 4096 tok (16,384 jobs) — 5 warm runs average
			const reps = 5
			var sumIR, sumRaw time.Duration
			for r := 0; r < reps; r++ {
				sumIR += runOne(kIR, bCodeIR, bScIR, 0, 0, 0)
				sumRaw += runOne(kRaw, bCodeRaw, bScRaw, 0, 0, 0)
			}
			avgIR := float64(sumIR.Microseconds()) / float64(reps) / 1000.0
			avgRaw := float64(sumRaw.Microseconds()) / float64(reps) / 1000.0
			t.Logf("[BENCH bits=%d %s, 4096 tok / 16384 jobs] IR=%.3f ms -> Raw=%.3f ms (%.2fx speedup! 18K*12L est: %.1f ms -> %.1f ms)",
				bits, mode, avgIR, avgRaw, avgIR/avgRaw, avgIR*4.5*12, avgRaw*4.5*12)
		}
	}
}
