package isa_test

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/testutil"
)

// encodeFP8E4M3 encodes float32 into IEEE/OCP FP8 E4M3FN (max=448.0, bias=7, no inf, 0x7F/0xFF=NaN).
func encodeFP8E4M3(x float32) uint8 {
	if math.IsNaN(float64(x)) {
		return 0x7F
	}
	sign := uint8(0)
	if math.Signbit(float64(x)) {
		sign = 0x80
		x = -x
	}
	if x > 448.0 {
		x = 448.0
	}
	if x == 0 {
		return sign
	}
	bits := math.Float32bits(x)
	exp := int((bits>>23)&0xFF) - 127
	mant := bits & 0x7FFFFF
	if exp < -6 {
		// Subnormal E4M3: value = (m / 8) * 2^-6 = m * 2^-9
		m := int(math.Round(float64(x) * 512.0))
		if m <= 0 {
			return sign
		}
		if m >= 8 {
			return sign | 0x08 // smallest normal 2^-6
		}
		return sign | uint8(m)
	}
	e := exp + 7
	if e > 15 {
		return sign | 0x7E // 448.0
	}
	// Round-to-nearest-even top 3 mantissa bits
	m3 := (mant + (1 << 19)) >> 20
	if m3 >= 8 {
		m3 = 0
		e++
	}
	if e > 15 || (e == 15 && m3 == 7) {
		return sign | 0x7E // clamp max finite 448.0
	}
	return sign | uint8(e<<3) | uint8(m3)
}

func decodeFP8E4M3(b uint8) float32 {
	sign := float32(1.0)
	if b&0x80 != 0 {
		sign = -1.0
	}
	e := int((b >> 3) & 0x0F)
	m := int(b & 0x07)
	if e == 15 && m == 7 {
		return float32(math.NaN())
	}
	if e == 0 {
		return sign * float32(math.Ldexp(float64(m), -9))
	}
	return sign * float32(math.Ldexp(1.0+float64(m)/8.0, e-7))
}

// buildFP8Tiny16x16Spec verifies gfx1201 VWmmaFP8F32 (v_wmma_f32_16x16x16_fp8_fp8) opcode & lane layout.
// A[16x16] row-major FP8, B[16x16] row-major FP8 (N x K), C[16x16] row-major F32.
func buildFP8Tiny16x16Spec() rdna4.KernelSpec {
	a := rdna4.NewAsm()
	a.SLoadB64(4, 0, 0)  // A
	a.SLoadB64(6, 0, 8)  // B
	a.SLoadB64(8, 0, 16) // C
	a.SWaitKMCnt(0)

	// lane = v0 (0..31); row/col = lane & 15, half = (lane >> 4) & 1 (each lane loads 8 FP8 = 2 dwords!)
	a.VAndB32(1, rdna4.SImm(15), 0)       // v1 = row/col (0..15)
	a.VLshrrevB32(2, rdna4.SImm(4), 0)    // v2 = half (0..1)
	a.VLshlrevB32(3, rdna4.SImm(4), 1)    // v3 = row * 16
	a.VLshlrevB32(4, rdna4.SImm(3), 2)    // v4 = half * 8
	a.VAddNcU32(5, rdna4.VReg(3), 4)      // v5 = offset
	a.GlobalLoadB64(10, 5, 4, 0)          // A -> v[10:11]
	a.GlobalLoadB64(12, 5, 6, 0)          // B -> v[12:13]
	for i := uint32(0); i < 8; i++ {
		a.VMovB32(20+i, rdna4.SImm(0))
	}
	a.SWaitLoadCnt(0)
	a.VWmmaFP8F32(20, 10, 12, 20)
	// Store 8 output F32 values per lane: row = half*8 + e, col = lane & 15
	a.VLshlrevB32(6, rdna4.SImm(3), 2) // half*8
	for e := uint32(0); e < 8; e++ {
		a.VAddNcU32(7, rdna4.SImm(e), 6)  // row
		a.VLshlrevB32(7, rdna4.SImm(4), 7) // row*16
		a.VAddNcU32(7, rdna4.VReg(1), 7)   // row*16 + col
		a.VLshlrevB32(7, rdna4.SImm(2), 7) // byte off
		a.GlobalStoreB32(7, 20+e, 8, 0)
	}
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        "probe_fp8_wmma_16x16",
		VGPRCount:   32,
		SGPRCount:   16,
		KernargSize: 24,
		MaxWGSize:   32,
		Code:        code,
	}
}

// buildGemmFP8128x128ProbeSpec emits a pure-Go RDNA4 gfx1201 128x128 8-wave FP8_E4M3 WMMA GEMM
// matching BuildGemmS8ProdSpec(false)'s exact double-buffered LDS + 4x GlobalLoadB128 + split-barrier schedule.
// (Omits per-256 scale loop inside K to measure peak upper-bound FP8 WMMA throughput at 275 W!)
func buildGemmFP8128x128ProbeSpec() rdna4.KernelSpec {
	const (
		sXLo, sXHi = 4, 5
		sWLo, sWHi = 6, 7
		sYLo, sYHi = 8, 9
		sM         = 14
		sN         = 15
		sK         = 16
		sTileM     = 20
		sTileN     = 21
		sKNext     = 24
		sTmp0      = 27
		sTmp1      = 28
	)
	const (
		vPrefA0, vPrefA1, vPrefB0, vPrefB1 = 64, 68, 72, 76
		vPing, vPong                       = 80, 88
		vLid, vSmWrA, vSmRdA, vSmRdB       = 96, 97, 98, 99
		vXOff0, vXOff1, vWOff0, vWOff1     = 100, 101, 102, 103
		vT0, vT1, vT2, vT3, vT4            = 104, 105, 106, 107, 108
	)
	const (
		ldsA0    uint16 = 0
		ldsA1    uint16 = 5120
		ldsB0    uint16 = 10240
		ldsB1    uint16 = 15360
		ldsBytes uint32 = 20480
	)

	a := rdna4.NewAsm()
	a.VMovB32(vLid, rdna4.VReg(0))
	a.SMovB32(2, rdna4.RegTTmp9) // wgIdX
	a.SMovB32(3, rdna4.RegTTmp7) // wgIdY
	a.SLoadB64(sXLo, 0, 0)
	a.SLoadB64(sWLo, 0, 8)
	a.SLoadB64(sYLo, 0, 16)
	a.SLoadB32(sM, 0, 24)
	a.SLoadB32(sN, 0, 28)
	a.SLoadB32(sK, 0, 32)
	a.SWaitKMCnt(0)

	a.SLshlB32(sTileN, 2, rdna4.SImm(7)) // wgIdX * 128
	a.SLshlB32(sTileM, 3, rdna4.SImm(7)) // wgIdY * 128

	// Advance base pointers X += tileM*K, W += tileN*K
	a.SMulI32(sTmp0, sTileM, sK)
	a.SMulHiU32(sTmp1, sTileM, sK)
	a.SAddCoU32(sXLo, sXLo, sTmp0)
	a.SAddCoCiU32(sXHi, sXHi, sTmp1)
	a.SMulI32(sTmp0, sTileN, sK)
	a.SMulHiU32(sTmp1, sTileN, sK)
	a.SAddCoU32(sWLo, sWLo, sTmp0)
	a.SAddCoCiU32(sWHi, sWHi, sTmp1)

	// Global load offsets: each thread loads 16B from 2 rows (64 rows total across 256 threads x 4 cols)
	a.VLshrrevB32(vT0, rdna4.SImm(2), vLid) // row0 (0..63)
	a.VAndB32(vT1, rdna4.SImm(3), vLid)    // col16 (0..3)
	a.VLshlrevB32(vT1, rdna4.SImm(4), vT1) // col byte (0,16,32,48)
	a.VMulLoU32(vXOff0, rdna4.VReg(vT0), sK)
	a.VAddNcU32(vXOff0, rdna4.VReg(vT1), vXOff0)
	a.SLshlB32(sTmp0, sK, rdna4.SImm(6)) // 64*K
	a.VAddNcU32(vXOff1, sTmp0, vXOff0)
	a.VMovB32(vWOff0, rdna4.VReg(vXOff0))
	a.VMovB32(vWOff1, rdna4.VReg(vXOff1))

	// LDS write offset (80B padded stride: row*80 + col16)
	a.SMovB32Lit(sTmp1, 80)
	a.VMulLoU32(vSmWrA, rdna4.VReg(vT0), sTmp1)
	a.VAddNcU32(vSmWrA, rdna4.VReg(vT1), vSmWrA)

	// LDS read offsets for 8 waves (4M x 2N = 64x32 per wave, 16x16x16 WMMA)
	a.VLshrrevB32(vT2, rdna4.SImm(5), vLid) // waveId (0..7)
	// Match BuildGemmS8ProdSpec: subM = (waveId>>2)*64, subN = (waveId&3)*32
	a.VLshrrevB32(vT3, rdna4.SImm(2), vT2)  // 0..1
	a.VLshlrevB32(vT3, rdna4.SImm(6), vT3)  // 0 or 64
	a.VAndB32(vT4, rdna4.SImm(3), vT2)      // 0..3
	a.VLshlrevB32(vT4, rdna4.SImm(5), vT4)  // 0,32,64,96
	a.VAndB32(vT0, rdna4.SImm(15), vLid)    // row/col 0..15
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLid) // half 0..1
	a.VLshlrevB32(vT1, rdna4.SImm(3), vT1)  // half*8
	a.VAddNcU32(vT3, rdna4.VReg(vT0), vT3)
	a.VMulLoU32(vSmRdA, rdna4.VReg(vT3), sTmp1)
	a.VAddNcU32(vSmRdA, rdna4.VReg(vT1), vSmRdA)
	a.VAddNcU32(vT4, rdna4.VReg(vT0), vT4)
	a.VMulLoU32(vSmRdB, rdna4.VReg(vT4), sTmp1)
	a.VAddNcU32(vSmRdB, rdna4.VReg(vT1), vSmRdB)

	// Zero accumulators v[0:63]
	for i := uint32(0); i < 64; i++ {
		a.VMovB32(i, rdna4.SImm(0))
	}

	// Prologue tile ki=0
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB1, vWOff1, sWLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(vSmWrA, vPrefA0, ldsA0)
	a.DSStoreB128(vSmWrA, vPrefA1, ldsA1)
	a.DSStoreB128(vSmWrA, vPrefB0, ldsB0)
	a.DSStoreB128(vSmWrA, vPrefB1, ldsB1)
	a.SWaitDSCnt(0)
	a.SBarrier()

	emit32WMMA := func() {
		for ks := uint32(0); ks < 4; ks++ {
			kOff := uint16(ks * 16)
			base := uint32(vPing)
			if ks&1 == 1 {
				base = uint32(vPong)
			}
			curA0, curA1, curB0, curB1 := base, base+2, base+4, base+6
			a.DSLoadB64(curA0, vSmRdA, kOff)
			a.DSLoadB64(curA1, vSmRdA, 1280+kOff)
			a.DSLoadB64(curB0, vSmRdB, ldsB0+kOff)
			a.DSLoadB64(curB1, vSmRdB, ldsB0+1280+kOff)
			a.SWaitDSCnt(0)
			a.VWmmaFP8F32(0, curA0, curB0, 0)
			a.VWmmaFP8F32(8, curA0, curB1, 8)
			a.DSLoadB64(curA0, vSmRdA, 2560+kOff)
			a.SWaitDSCnt(1)
			a.VWmmaFP8F32(16, curA1, curB0, 16)
			a.VWmmaFP8F32(24, curA1, curB1, 24)
			a.DSLoadB64(curA1, vSmRdA, 3840+kOff)
			a.SWaitDSCnt(1)
			a.VWmmaFP8F32(32, curA0, curB0, 32)
			a.VWmmaFP8F32(40, curA0, curB1, 40)
			a.SWaitDSCnt(0)
			if ks == 3 {
				a.SBarrierSignal()
			}
			a.VWmmaFP8F32(48, curA1, curB0, 48)
			a.VWmmaFP8F32(56, curA1, curB1, 56)
			if ks == 3 {
				a.SBarrierWait()
			}
		}
	}

	a.SMovB32(sKNext, rdna4.SImm(64))
	a.SCmpGeU32(sKNext, sK)
	a.SCBranchSCC1("fp8_k_done")
	a.Label("fp8_k_loop")
	a.SAddCoU32(sXLo, sXLo, rdna4.SImm(64))
	a.SAddCoCiU32(sXHi, sXHi, rdna4.SImm(0))
	a.SAddCoU32(sWLo, sWLo, rdna4.SImm(64))
	a.SAddCoCiU32(sWHi, sWHi, rdna4.SImm(0))
	a.SClause(3)
	a.GlobalLoadB128Ex(vPrefA0, vXOff0, sXLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefA1, vXOff1, sXLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB0, vWOff0, sWLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	a.GlobalLoadB128Ex(vPrefB1, vWOff1, sWLo, 0, rdna4.THDefault, rdna4.ScopeCU)
	emit32WMMA()
	a.SWaitLoadCnt(0)
	a.SClause(3)
	a.DSStoreB128(vSmWrA, vPrefA0, ldsA0)
	a.DSStoreB128(vSmWrA, vPrefA1, ldsA1)
	a.DSStoreB128(vSmWrA, vPrefB0, ldsB0)
	a.DSStoreB128(vSmWrA, vPrefB1, ldsB1)
	a.SWaitDSCnt(0)
	a.SBarrier()
	a.SAddCoU32(sKNext, sKNext, rdna4.SImm(64))
	a.SCmpLtU32(sKNext, sK)
	a.SCBranchSCC1("fp8_k_loop")
	a.Label("fp8_k_done")
	emit32WMMA()

	// Simple F32 epilogue store (coalesced per-lane writes across all 64 output floats)
	a.VLshrrevB32(vT2, rdna4.SImm(5), vLid)
	a.VLshrrevB32(vT3, rdna4.SImm(2), vT2)
	a.VLshlrevB32(vT3, rdna4.SImm(6), vT3)
	a.VAndB32(vT4, rdna4.SImm(3), vT2)
	a.VLshlrevB32(vT4, rdna4.SImm(5), vT4)
	a.VAndB32(vT0, rdna4.SImm(15), vLid)
	a.VLshrrevB32(vT1, rdna4.SImm(4), vLid)
	a.VAndB32(vT1, rdna4.SImm(1), vT1)
	a.VLshlrevB32(vT1, rdna4.SImm(3), vT1)

	a.VAddNcU32(vT3, rdna4.VReg(vT1), vT3)
	a.VAddNcU32(vT3, sTileM, vT3) // row base
	a.VAddNcU32(vT4, rdna4.VReg(vT0), vT4)
	a.VAddNcU32(vT4, sTileN, vT4) // col base

	for hm := uint32(0); hm < 4; hm++ {
		for hn := uint32(0); hn < 2; hn++ {
			ci := hm*2 + hn
			for e := uint32(0); e < 8; e++ {
				a.VAddNcU32(vT0, rdna4.SImm(hm*16+e), vT3)
				a.VMulLoU32(vT0, rdna4.VReg(vT0), sN)
				a.VAddNcU32(vT0, rdna4.VReg(vT4), vT0)
				if hn == 1 {
					a.VAddNcU32(vT0, rdna4.SImm(16), vT0)
				}
				a.VLshlrevB32(vT0, rdna4.SImm(2), vT0)
				a.GlobalStoreB32(vT0, ci*8+e, sYLo, 0)
			}
		}
	}
	a.SWaitStoreCnt(0)
	a.SEndPgm()

	code, err := a.Finalize()
	if err != nil {
		panic(err)
	}
	return rdna4.KernelSpec{
		Name:        "probe_gemm_fp8_128x128",
		VGPRCount:   120,
		SGPRCount:   40,
		LDSBytes:    ldsBytes,
		KernargSize: 48,
		MaxWGSize:   256,
		EnableWGIdY: true,
		WGPModeZero: true,
		Code:        code,
	}
}

func readPowerWatts(sysfsDir string) float64 {
	if sysfsDir == "" {
		return 0
	}
	matches, _ := filepath.Glob(filepath.Join(sysfsDir, "hwmon/hwmon*/power1_average"))
	for _, m := range matches {
		if b, err := os.ReadFile(m); err == nil {
			if uw, err := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64); err == nil {
				return float64(uw) / 1e6
			}
		}
	}
	return 0
}

func TestProbeROCm10_FP8WMMA(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping R9700 FP8 WMMA probe in -short")
	}
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Skipf("HSA unavailable: %v", err)
	}
	defer ctx.Close()
	q, err := ctx.Queue(0)
	if err != nil {
		t.Fatalf("Queue(0): %v", err)
	}
	tsPool, err := ctx.NewTimestampPool(16)
	if err != nil {
		t.Fatalf("NewTimestampPool: %v", err)
	}
	defer tsPool.Destroy()
	rec, err := ctx.NewPM4Recorder(64*1024, 64*1024)
	if err != nil {
		t.Fatalf("NewPM4Recorder: %v", err)
	}
	defer rec.Free()

	// 1. Verify VWmmaFP8F32 correctness on 16x16x16
	kTiny, err := ctx.LoadSpec(buildFP8Tiny16x16Spec())
	if err != nil {
		t.Fatalf("LoadSpec tiny fp8: %v", err)
	}
	defer kTiny.Destroy()
	hA, _ := ctx.AllocHostFine(256)
	hB, _ := ctx.AllocHostFine(256)
	hC, _ := ctx.AllocHostFine(1024)
	defer hA.Free()
	defer hB.Free()
	defer hC.Free()
	fA := make([]float32, 256)
	fB := make([]float32, 256)
	for i := 0; i < 256; i++ {
		va := float32(((i*7+3)%17)-8) * 0.25
		vb := float32(((i*11+5)%13)-6) * 0.25
		ea := encodeFP8E4M3(va)
		eb := encodeFP8E4M3(vb)
		hA.Bytes()[i] = ea
		hB.Bytes()[i] = eb
		fA[i] = decodeFP8E4M3(ea)
		fB[i] = decodeFP8E4M3(eb)
	}
	var tinyArgs struct{ A, B, C uint64 }
	tinyArgs.A, tinyArgs.B, tinyArgs.C = hA.Addr, hB.Addr, hC.Addr
	rec.Reset()
	_ = ctx.RecordDispatch(rec, kTiny, unsafe.Pointer(&tinyArgs), uint64(unsafe.Sizeof(tinyArgs)), 1, 1, 1)
	if _, err := rec.SubmitAndWait(q); err != nil {
		t.Fatalf("tiny fp8 submit: %v", err)
	}
	maxErr := 0.0
	for m := 0; m < 16; m++ {
		for n := 0; n < 16; n++ {
			ref := 0.0
			for k := 0; k < 16; k++ {
				ref += float64(fA[m*16+k]) * float64(fB[n*16+k])
			}
			got := float64(hC.F32Slice()[m*16+n])
			if d := math.Abs(got - ref); d > maxErr {
				maxErr = d
			}
		}
	}
	t.Logf("[Probe 5B-3 FP8 Verify] 16x16x16 VWmmaFP8F32 maxErr=%.3e (PASS=%v)", maxErr, maxErr < 1e-2)

	// 2. Benchmark 128x128 FP8 WMMA vs BuildGemmS8ProdSpec(true) (INT8 block-256) at 275 W
	kFP8, err := ctx.LoadSpec(buildGemmFP8128x128ProbeSpec())
	if err != nil {
		t.Fatalf("LoadSpec fp8 128x128: %v", err)
	}
	defer kFP8.Destroy()
	kS8Row, err := ctx.LoadSpec(isa.BuildGemmS8ProdSpec(false))
	if err != nil {
		t.Fatalf("LoadSpec s8 row 128x128: %v", err)
	}
	defer kS8Row.Destroy()
	kS8, err := ctx.LoadSpec(isa.BuildGemmS8ProdSpec(true))
	if err != nil {
		t.Fatalf("LoadSpec s8 128x128: %v", err)
	}
	defer kS8.Destroy()

	type shape struct {
		name    string
		M, N, K uint32
	}
	shapes := []shape{
		{"4096x10240x2560", 4096, 10240, 2560},
		{"18432x2560x2560", 18432, 2560, 2560},
	}
	for _, sh := range shapes {
		szX := uint64(sh.M) * uint64(sh.K)
		szW := uint64(sh.N) * uint64(sh.K)
		szY := uint64(sh.M) * uint64(sh.N) * 4
		szXS := uint64(sh.M) * uint64(sh.K/256) * 4
		szWS := uint64(sh.N) * uint64(sh.K/256) * 4
		dX, _ := ctx.AllocVRAM(szX)
		dW, _ := ctx.AllocVRAM(szW)
		dY, _ := ctx.AllocVRAM(szY)
		dXS, _ := ctx.AllocVRAM(szXS)
		dWS, _ := ctx.AllocVRAM(szWS)
		if dX == nil || dW == nil || dY == nil || dXS == nil || dWS == nil {
			t.Fatalf("VRAM alloc failed for %s", sh.name)
		}
		gx, gy := (sh.N+127)/128, (sh.M+127)/128
		ops := 2.0 * float64(sh.M) * float64(sh.N) * float64(sh.K)

		// Sustained burst (12 reps) to read steady-state 275 W power!
		bench := func(label string, k *hsa.Kernel, args unsafe.Pointer, argSz uint64) (avgMS, bestMS, watts float64) {
			rec.Reset()
			ctx.RecordWriteTimestamp(rec, tsPool, 0)
			_ = ctx.RecordDispatch(rec, k, args, argSz, gx, gy, 1)
			ctx.RecordWriteTimestamp(rec, tsPool, 1)
			_, _ = rec.SubmitAndWait(q)
			_, _ = rec.SubmitAndWait(q)
			bestMS = 1e9
			var sumMS float64
			var sumW float64
			const reps = 40
			for r := 0; r < reps; r++ {
				if _, err := rec.SubmitAndWait(q); err != nil {
					t.Fatalf("%s %s rep %d: %v", label, sh.name, r, err)
				}
				ms := hsa.PM4TicksToUS(tsPool.Read(0, 2)[1]-tsPool.Read(0, 2)[0]) / 1000.0
				sumMS += ms
				if ms < bestMS {
					bestMS = ms
				}
				if r >= 20 && r%4 == 0 {
					sumW += readPowerWatts(ctx.Info.DRMCardSysfsDir)
				}
			}
			return sumMS / reps, bestMS, sumW / 5.0
		}

		var s8Args isa.PrefillGemmPushConst
		s8Args.XAddr, s8Args.WAddr, s8Args.YAddr = dX.Addr, dW.Addr, dY.Addr
		s8Args.XScaleAddr, s8Args.WScaleAddr = dXS.Addr, dWS.Addr
		s8Args.M, s8Args.N, s8Args.K, s8Args.Scale = sh.M, sh.N, sh.K, 1.0

		var fp8Args struct {
			X, W, Y uint64
			M, N, K uint32
			Pad     uint32
		}
		fp8Args.X, fp8Args.W, fp8Args.Y = dX.Addr, dW.Addr, dY.Addr
		fp8Args.M, fp8Args.N, fp8Args.K = sh.M, sh.N, sh.K

		s8RowAvg, s8RowBest, s8RowW := bench("INT8_Row", kS8Row, unsafe.Pointer(&s8Args), uint64(unsafe.Sizeof(s8Args)))
		s8Avg, s8Best, s8W := bench("INT8_256", kS8, unsafe.Pointer(&s8Args), uint64(unsafe.Sizeof(s8Args)))
		fp8Avg, fp8Best, fp8W := bench("FP8_Raw", kFP8, unsafe.Pointer(&fp8Args), uint64(unsafe.Sizeof(fp8Args)))

		s8RowTOPS := (ops / 1e12) / (s8RowBest / 1e3)
		s8TOPS := (ops / 1e12) / (s8Best / 1e3)
		fp8TFLOPS := (ops / 1e12) / (fp8Best / 1e3)
		t.Logf("[Probe 5B-3 %-15s] INT8_Row(no-blk256): %.3f ms (avg %.3f, %.1f TOPS, %.1f W, %.2f TOPS/W) | INT8_256: %.3f ms (avg %.3f, %.1f TOPS, %.1f W, %.2f TOPS/W) | FP8_Raw(no-scale): %.3f ms (avg %.3f, %.1f TFLOPS, %.1f W, %.2f TFLOPS/W) | FP8/INT8_Row=%.2fx | FP8/INT8_256=%.2fx",
			sh.name,
			s8RowBest, s8RowAvg, s8RowTOPS, s8RowW, s8RowTOPS/math.Max(s8RowW, 1),
			s8Best, s8Avg, s8TOPS, s8W, s8TOPS/math.Max(s8W, 1),
			fp8Best, fp8Avg, fp8TFLOPS, fp8W, fp8TFLOPS/math.Max(fp8W, 1),
			s8RowBest/fp8Best, s8Best/fp8Best)

		dX.Free()
		dW.Free()
		dY.Free()
		dXS.Free()
		dWS.Free()
	}

	// 3. Real-model block-256 quantization error: INT8 symmetric vs FP8_E4M3 on Shard 2 real weights
	s1 := testutil.Shard2()
	if _, err := os.Stat(s1); err != nil {
		t.Logf("[Probe 5B-3 Quant] Shard1 missing, skipping real-weight accuracy check")
		return
	}
	f, err := gguf.Open(s1, gguf.OpenOptions{SkipLargeArrays: true, Mmap: true})
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()
	var ti *gguf.TensorInfo
	for _, cand := range f.TensorMap {
		if len(cand.Dims) >= 2 && cand.Dims[0] >= 2560 && cand.Dims[0]%256 == 0 && (cand.Type == gguf.TypeQ8_0 || cand.Type == gguf.TypeQ6_K) {
			if ti == nil || cand.Name < ti.Name {
				ti = cand
			}
		}
	}
	if ti == nil {
		for _, cand := range f.TensorMap {
			if len(cand.Dims) >= 2 && cand.Dims[0] >= 256 && cand.Dims[0]%256 == 0 {
				if ti == nil || cand.Name < ti.Name {
					ti = cand
				}
			}
		}
	}
	if ti == nil {
		t.Logf("[Probe 5B-3 Quant] no suitable tensor found in Shard1 (map=%d)", len(f.TensorMap))
		return
	}
	raw, err := f.RawBytes(ti)
	if err != nil {
		t.Fatalf("RawBytes: %v", err)
	}
	cols := int(ti.Dims[0])
	rows := int(ti.Dims[1])
	if rows > 256 {
		rows = 256
	}
	rowBytes := len(raw) / int(ti.Dims[1])
	wF32 := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		_ = quant.DequantizeRow(ti.Type, raw[r*rowBytes:(r+1)*rowBytes], wF32[r*cols:(r+1)*cols])
	}
	// Evaluate block-256 quantization error (weight only + X @ W^T with 16 heavy-tailed rows)
	evalErr := func(label string, qfn func(src, dst []float32)) (cosW, rmseW, maxW, cosY, rmseY float64) {
		wq := make([]float32, len(wF32))
		for i := 0; i < len(wF32); i += 256 {
			qfn(wF32[i:i+256], wq[i:i+256])
		}
		var dot, na, nb, se, mx float64
		for i := range wF32 {
			a, b := float64(wF32[i]), float64(wq[i])
			dot += a * b
			na += a * a
			nb += b * b
			d := a - b
			se += d * d
			if ad := math.Abs(d); ad > mx {
				mx = ad
			}
		}
		cosW = dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
		rmseW = math.Sqrt(se / float64(len(wF32)))
		maxW = mx

		// Synthetic heavy-tailed activations X[16, cols] quantized per-256
		const M = 16
		xF := make([]float32, M*cols)
		xQ := make([]float32, M*cols)
		for i := range xF {
			v := float32(math.Sin(float64(i)*0.173) * 1.5)
			if i%97 == 0 {
				v *= 8.0 // outlier channel!
			}
			xF[i] = v
		}
		for i := 0; i < len(xF); i += 256 {
			qfn(xF[i:i+256], xQ[i:i+256])
		}
		var dY, nY1, nY2, seY float64
		for m := 0; m < M; m++ {
			for r := 0; r < rows; r++ {
				var rRef, rGot float64
				for k := 0; k < cols; k++ {
					rRef += float64(xF[m*cols+k]) * float64(wF32[r*cols+k])
					rGot += float64(xQ[m*cols+k]) * float64(wq[r*cols+k])
				}
				dY += rRef * rGot
				nY1 += rRef * rRef
				nY2 += rGot * rGot
				diff := rRef - rGot
				seY += diff * diff
			}
		}
		cosY = dY / (math.Sqrt(nY1)*math.Sqrt(nY2) + 1e-12)
		rmseY = math.Sqrt(seY / float64(M*rows))
		t.Logf("[Probe 5B-3 Quant %-9s] %s [%dx%d]: W cos=%.6f rmse=%.5e max=%.5e | X@W^T(outliers) cos=%.6f rmse=%.5e",
			label, ti.Name, rows, cols, cosW, rmseW, maxW, cosY, rmseY)
		return
	}
	evalErr("INT8_256", func(src, dst []float32) {
		mx := float32(0)
		for _, v := range src {
			if a := float32(math.Abs(float64(v))); a > mx {
				mx = a
			}
		}
		sc := mx / 127.0
		if sc == 0 {
			clear(dst)
			return
		}
		for i, v := range src {
			q := math.Round(float64(v / sc))
			if q > 127 {
				q = 127
			}
			if q < -127 {
				q = -127
			}
			dst[i] = float32(q) * sc
		}
	})
	evalErr("FP8_E4M3", func(src, dst []float32) {
		mx := float32(0)
		for _, v := range src {
			if a := float32(math.Abs(float64(v))); a > mx {
				mx = a
			}
		}
		sc := mx / 448.0
		if sc == 0 {
			clear(dst)
			return
		}
		for i, v := range src {
			dst[i] = decodeFP8E4M3(encodeFP8E4M3(v/sc)) * sc
		}
	})
	t.Logf("%s", fmt.Sprintf("[Probe 5B-3 Quant Note] tensor type=%s", ti.Type))
}
