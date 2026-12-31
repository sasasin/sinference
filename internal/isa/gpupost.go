package isa

import (
	"encoding/binary"
	"fmt"
	"math"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/quant"
	"github.com/sasasin/sinference/internal/rdna4"
)

// GPUPOSTOptions controls startup GPU POST and extended doctor behavior probes.
type GPUPOSTOptions struct {
	Full          bool   // false = startup checks (1..5); true = add compute_sdma_overlap & vram_free_reclaim
	InjectFailure string // test-only hook to corrupt one check's expectation and verify failure detection
}

// GPUPOSTCheck records the outcome of a single GPU POST check.
type GPUPOSTCheck struct {
	Name     string        `json:"name"`
	Passed   bool          `json:"passed"`
	Skipped  bool          `json:"skipped,omitempty"`
	Detail   string        `json:"detail"`
	Duration time.Duration `json:"duration_ns"`
}

// GPUPOSTReport aggregates all GPU POST check outcomes.
type GPUPOSTReport struct {
	Passed   bool           `json:"passed"`
	Checks   []GPUPOSTCheck `json:"checks"`
	Duration time.Duration  `json:"duration_ns"`
}

// SummaryLines formats the GPU POST report for startup logs and doctor output.
func (r GPUPOSTReport) SummaryLines() []string {
	status := "PASS"
	if !r.Passed {
		status = "FAIL"
	}
	lines := []string{
		fmt.Sprintf("[gpupost] %s (%d checks) | %.2fms", status, len(r.Checks), float64(r.Duration.Microseconds())/1000.0),
	}
	for _, c := range r.Checks {
		st := "PASS"
		if c.Skipped {
			st = "SKIP"
		} else if !c.Passed {
			st = "FAIL"
		}
		lines = append(lines, fmt.Sprintf("[gpupost] %-24s %s | %s (%.2fms)",
			c.Name, st, c.Detail, float64(c.Duration.Microseconds())/1000.0))
	}
	return lines
}

func makePOSTSynthQuant(typ gguf.TensorType, rows, cols int, seed uint64) []byte {
	var elems, bbytes int
	switch typ {
	case gguf.TypeIQ2_S:
		elems, bbytes = 256, 82
	case gguf.TypeIQ4_NL:
		elems, bbytes = 32, 18
	default:
		panic("unsupported POST quant type")
	}
	nblk := (rows * cols) / elems
	out := make([]byte, nblk*bbytes)
	st := seed
	next := func() uint64 {
		st ^= st << 13
		st ^= st >> 7
		st ^= st << 17
		return st
	}
	scales := [4]uint16{0x2000, 0x2400, 0x2800, 0x2C00}
	for b := range nblk {
		off := b * bbytes
		binary.LittleEndian.PutUint16(out[off:off+2], scales[next()%4])
		for i := 2; i < bbytes; i++ {
			out[off+i] = byte(next())
		}
	}
	return out
}

func f32CosMaxDiff(got, want []float32) (cos, maxDiff float64) {
	var dot, na, nb float64
	for i := range want {
		a, b := float64(got[i]), float64(want[i])
		if math.IsNaN(a) || math.IsInf(a, 0) {
			return -1, math.Inf(1)
		}
		dot += a * b
		na += a * a
		nb += b * b
		if d := math.Abs(a - b); d > maxDiff {
			maxDiff = d
		}
	}
	cos = dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
	return cos, maxDiff
}

// RunGPUPOST executes model-free hardware self-tests against Raw HSA / PM4_IB / RDNA4 (gfx1201).
// Lightweight startup mode (Full=false) checks PM4 DirectUserSGPR, ACQUIRE_MEM coherence,
// PM4 timestamp frequency, AQL queue ring wrap, and 4 production canary kernels.
// Extended mode (Full=true) additionally checks Compute/SDMA overlap and VRAM free reclaim.
func RunGPUPOST(ctx *hsa.Context, opts GPUPOSTOptions) GPUPOSTReport {
	tStart := time.Now()
	rep := GPUPOSTReport{Passed: true}
	add := func(c GPUPOSTCheck) {
		if !c.Passed && !c.Skipped {
			rep.Passed = false
		}
		rep.Checks = append(rep.Checks, c)
	}

	if ctx == nil {
		add(GPUPOSTCheck{Name: "init", Passed: false, Detail: "nil hsa.Context"})
		rep.Duration = time.Since(tStart)
		return rep
	}

	specs := []rdna4.KernelSpec{
		NoopComputeSpec(32),
		FillU32Spec(64),
		FillU32Spec(256),
		CopyVec4Spec(256),
		MatVecSpec(gguf.TypeIQ2_S),
		MatVecSpec(gguf.TypeIQ4_NL),
		GemmS8Coop128x128Spec(false),
		SealKVBlockMeanSpec(),
	}
	elf, err := rdna4.BuildMultiHSACOSafe(specs)
	if err != nil {
		add(GPUPOSTCheck{Name: "bundle_build", Passed: false, Detail: err.Error(), Duration: time.Since(tStart)})
		rep.Duration = time.Since(tStart)
		return rep
	}
	exe, err := ctx.LoadExecutable(elf)
	if err != nil {
		add(GPUPOSTCheck{Name: "bundle_load", Passed: false, Detail: err.Error(), Duration: time.Since(tStart)})
		rep.Duration = time.Since(tStart)
		return rep
	}
	defer exe.Destroy()

	resolve := func(name string) (*hsa.Kernel, error) {
		return exe.ResolveKernel(name)
	}
	kNoop, err := resolve(specs[0].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	kFill64, err := resolve(specs[1].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	kFill256, err := resolve(specs[2].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	kCopy256, err := resolve(specs[3].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	kIQ2S, err := resolve(specs[4].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	kIQ4NL, err := resolve(specs[5].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	kGemmS8, err := resolve(specs[6].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	kSealMean, err := resolve(specs[7].Name)
	if err != nil {
		add(GPUPOSTCheck{Name: "resolve", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		add(GPUPOSTCheck{Name: "pm4_recorder", Passed: false, Detail: err.Error()})
		rep.Duration = time.Since(tStart)
		return rep
	}
	defer rec.Free()

	// 1. PM4_IB + DirectUserSGPR smoke check
	add(postCheckPM4DirectSGPR(ctx, rec, kFill64, opts.InjectFailure == "pm4_direct_sgpr"))

	// 2. ACQUIRE_MEM cache coherence check across back-to-back dispatches
	add(postCheckAcquireMemCoherence(ctx, rec, kFill256, kCopy256, opts.InjectFailure == "acquire_mem_coherence"))

	// 3. PM4 timestamp frequency sanity check vs CPU monotonic clock
	add(postCheckPM4TimestampFreq(ctx, rec, kNoop, opts.InjectFailure == "pm4_timestamp_freq"))

	// 4. AQL queue ring wrap check (minimum queue size wrapped >2x)
	add(postCheckQueueRingWrap(ctx, kNoop, kFill64, opts.InjectFailure == "queue_ring_wrap"))

	// 5. Canary kernels (IQ2_S, IQ4_NL, GemmS8 WMMA, SealKV BlockMean)
	add(postCheckCanaryKernels(ctx, rec, kIQ2S, kIQ4NL, kGemmS8, kSealMean, opts.InjectFailure == "canary_kernels"))

	if opts.Full {
		// 6. Compute x SDMA concurrent overlap probe
		add(postCheckComputeSDMAOverlap(ctx, kCopy256, opts.InjectFailure == "compute_sdma_overlap"))

		// 7. VRAM free reclaim side-effect check
		add(postCheckVRAMFreeReclaim(ctx, rec, kFill256, opts.InjectFailure == "vram_free_reclaim"))
	}

	rep.Duration = time.Since(tStart)
	return rep
}

func postCheckPM4DirectSGPR(ctx *hsa.Context, rec *hsa.PM4Recorder, kFill64 *hsa.Kernel, injectFail bool) GPUPOSTCheck {
	t0 := time.Now()
	const n = 64
	outBuf, err := ctx.AllocHostFine(n * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "pm4_direct_sgpr", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer outBuf.Free()
	clear(outBuf.Bytes())

	const seed uint32 = 0x5A3C961E
	pc := FillU32PushConst{DstAddr: outBuf.Addr, Seed: seed, Count: n}
	ctx.BeginCmd(rec)
	if err := ctx.RecordDispatch(rec, kFill64, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), hsa.D3(1, 1, 1)); err != nil {
		return GPUPOSTCheck{Name: "pm4_direct_sgpr", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	if err := ctx.EndCmd(rec); err != nil {
		return GPUPOSTCheck{Name: "pm4_direct_sgpr", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		return GPUPOSTCheck{Name: "pm4_direct_sgpr", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}

	wantSeed := seed
	if injectFail {
		wantSeed ^= 1
	}
	got := outBuf.U32Slice()
	for i := range n {
		want := uint32(i) ^ wantSeed
		if got[i] != want {
			return GPUPOSTCheck{
				Name:     "pm4_direct_sgpr",
				Passed:   false,
				Detail:   fmt.Sprintf("mismatch at idx=%d got=0x%x want=0x%x", i, got[i], want),
				Duration: time.Since(t0),
			}
		}
	}
	return GPUPOSTCheck{
		Name:     "pm4_direct_sgpr",
		Passed:   true,
		Detail:   fmt.Sprintf("%d/%d exact u32 match", n, n),
		Duration: time.Since(t0),
	}
}

func postCheckAcquireMemCoherence(ctx *hsa.Context, rec *hsa.PM4Recorder, kFill256, kCopy256 *hsa.Kernel, injectFail bool) GPUPOSTCheck {
	t0 := time.Now()
	const (
		nU32  = 65536
		nVec4 = nU32 / 4
		bytes = nU32 * 4
		wgs   = nU32 / 256
		seed1 = uint32(0x11223344)
		seed2 = uint32(0xCCBBAA55)
	)
	bufA, err := ctx.AllocVRAM(bytes)
	if err != nil {
		return GPUPOSTCheck{Name: "acquire_mem_coherence", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bufA.Free()
	bufB, err := ctx.AllocHostFine(bytes)
	if err != nil {
		return GPUPOSTCheck{Name: "acquire_mem_coherence", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bufB.Free()
	clear(bufB.Bytes())

	pcF1 := FillU32PushConst{DstAddr: bufA.Addr, Seed: seed1, Count: nU32}
	pcF2 := FillU32PushConst{DstAddr: bufA.Addr, Seed: seed2, Count: nU32}
	pcC := CopyVec4PushConst{SrcAddr: bufA.Addr, DstAddr: bufB.Addr, Count: nVec4, Stride: wgs * 256}

	ctx.BeginCmd(rec)
	_ = ctx.RecordDispatch(rec, kFill256, unsafe.Pointer(&pcF1), uint64(unsafe.Sizeof(pcF1)), hsa.D3(wgs, 1, 1))
	ctx.RecordBarrierCompute(rec)
	_ = ctx.RecordDispatch(rec, kCopy256, unsafe.Pointer(&pcC), uint64(unsafe.Sizeof(pcC)), hsa.D3(wgs, 1, 1))
	ctx.RecordBarrierCompute(rec)
	_ = ctx.RecordDispatch(rec, kFill256, unsafe.Pointer(&pcF2), uint64(unsafe.Sizeof(pcF2)), hsa.D3(wgs, 1, 1))
	ctx.RecordBarrierCompute(rec)
	_ = ctx.RecordDispatch(rec, kCopy256, unsafe.Pointer(&pcC), uint64(unsafe.Sizeof(pcC)), hsa.D3(wgs, 1, 1))
	ctx.RecordBarrierCompute(rec)
	if err := ctx.EndCmd(rec); err != nil {
		return GPUPOSTCheck{Name: "acquire_mem_coherence", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		return GPUPOSTCheck{Name: "acquire_mem_coherence", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}

	wantSeed := seed2
	if injectFail {
		wantSeed = seed1
	}
	got := bufB.U32Slice()
	for i := range nU32 {
		want := uint32(i) ^ wantSeed
		if got[i] != want {
			return GPUPOSTCheck{
				Name:     "acquire_mem_coherence",
				Passed:   false,
				Detail:   fmt.Sprintf("stale/corrupt data at idx=%d got=0x%x want=0x%x", i, got[i], want),
				Duration: time.Since(t0),
			}
		}
	}
	return GPUPOSTCheck{
		Name:     "acquire_mem_coherence",
		Passed:   true,
		Detail:   fmt.Sprintf("%d KiB overwrite+copy 100%% coherent", bytes>>10),
		Duration: time.Since(t0),
	}
}

func postCheckPM4TimestampFreq(ctx *hsa.Context, rec *hsa.PM4Recorder, kNoop *hsa.Kernel, injectFail bool) GPUPOSTCheck {
	t0All := time.Now()
	ts, err := ctx.NewTimestampPool(2)
	if err != nil {
		return GPUPOSTCheck{Name: "pm4_timestamp_freq", Passed: false, Detail: err.Error(), Duration: time.Since(t0All)}
	}
	defer ts.Destroy()

	rec1, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		return GPUPOSTCheck{Name: "pm4_timestamp_freq", Passed: false, Detail: err.Error(), Duration: time.Since(t0All)}
	}
	defer rec1.Free()
	rec2, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		return GPUPOSTCheck{Name: "pm4_timestamp_freq", Passed: false, Detail: err.Error(), Duration: time.Since(t0All)}
	}
	defer rec2.Free()

	var dummy uint64
	ctx.BeginCmd(rec1)
	_ = ctx.RecordDispatch(rec1, kNoop, unsafe.Pointer(&dummy), 8, hsa.D3(1, 1, 1))
	ctx.RecordWriteTimestamp(rec1, ts, 0)
	_ = ctx.EndCmd(rec1)

	ctx.BeginCmd(rec2)
	_ = ctx.RecordDispatch(rec2, kNoop, unsafe.Pointer(&dummy), 8, hsa.D3(1, 1, 1))
	ctx.RecordWriteTimestamp(rec2, ts, 1)
	_ = ctx.EndCmd(rec2)

	// Warmup
	if err := ctx.SubmitAndWait(0, rec1); err != nil {
		return GPUPOSTCheck{Name: "pm4_timestamp_freq", Passed: false, Detail: err.Error(), Duration: time.Since(t0All)}
	}
	if err := ctx.SubmitAndWait(0, rec1); err != nil {
		return GPUPOSTCheck{Name: "pm4_timestamp_freq", Passed: false, Detail: err.Error(), Duration: time.Since(t0All)}
	}
	t0 := time.Now()
	time.Sleep(5 * time.Millisecond)
	if err := ctx.SubmitAndWait(0, rec2); err != nil {
		return GPUPOSTCheck{Name: "pm4_timestamp_freq", Passed: false, Detail: err.Error(), Duration: time.Since(t0All)}
	}
	wallUS := float64(time.Since(t0).Microseconds())
	vals := ts.Read(0, 2)
	if vals[1] <= vals[0] || wallUS <= 0 {
		return GPUPOSTCheck{
			Name:     "pm4_timestamp_freq",
			Passed:   false,
			Detail:   fmt.Sprintf("invalid timestamp delta ts0=%d ts1=%d wall=%.0fus", vals[0], vals[1], wallUS),
			Duration: time.Since(t0All),
		}
	}
	gpuUS := hsa.PM4TicksToUS(vals[1] - vals[0])
	if injectFail {
		gpuUS *= 4.0
	}
	ratio := gpuUS / wallUS
	if ratio < 0.75 || ratio > 1.30 {
		return GPUPOSTCheck{
			Name:     "pm4_timestamp_freq",
			Passed:   false,
			Detail:   fmt.Sprintf("GPU clock drift gpu=%.1fus wall=%.1fus ratio=%.3f (want 0.75..1.30)", gpuUS, wallUS, ratio),
			Duration: time.Since(t0All),
		}
	}
	return GPUPOSTCheck{
		Name:     "pm4_timestamp_freq",
		Passed:   true,
		Detail:   fmt.Sprintf("gpu=%.1fus wall=%.1fus ratio=%.3f (100 MHz OK)", gpuUS, wallUS, ratio),
		Duration: time.Since(t0All),
	}
}

func postCheckQueueRingWrap(ctx *hsa.Context, kNoop, kFill64 *hsa.Kernel, injectFail bool) GPUPOSTCheck {
	t0 := time.Now()
	qSize := uint32(64)
	q, err := ctx.CreateQueue(qSize, false)
	if err != nil {
		qSize = 256
		q, err = ctx.CreateQueue(qSize, false)
		if err != nil {
			return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
		}
	}
	defer q.Destroy()

	recNoop, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer recNoop.Free()

	var dummy uint64
	ctx.BeginCmd(recNoop)
	_ = ctx.RecordDispatch(recNoop, kNoop, unsafe.Pointer(&dummy), 8, hsa.D3(1, 1, 1))
	if err := ctx.EndCmd(recNoop); err != nil {
		return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}

	total := int(qSize)*2 + 32
	for i := range total {
		if (i+1)%32 == 0 || i == total-1 {
			if _, err := recNoop.SubmitAndWait(q); err != nil {
				return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: fmt.Sprintf("submit %d/%d: %v", i+1, total, err), Duration: time.Since(t0)}
			}
		} else {
			if err := recNoop.SubmitAsync(q, false, hsa.FenceNone, hsa.FenceNone, nil); err != nil {
				return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: fmt.Sprintf("async %d/%d: %v", i+1, total, err), Duration: time.Since(t0)}
			}
		}
	}

	outBuf, err := ctx.AllocHostFine(64 * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer outBuf.Free()
	recFill, err := ctx.NewPM4Recorder(4096, 4096)
	if err != nil {
		return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer recFill.Free()
	const seed uint32 = 0x2468ACE1
	pc := FillU32PushConst{DstAddr: outBuf.Addr, Seed: seed, Count: 64}
	ctx.BeginCmd(recFill)
	_ = ctx.RecordDispatch(recFill, kFill64, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), hsa.D3(1, 1, 1))
	if err := ctx.EndCmd(recFill); err != nil {
		return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	if _, err := recFill.SubmitAndWait(q); err != nil {
		return GPUPOSTCheck{Name: "queue_ring_wrap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	wantSeed := seed
	if injectFail {
		wantSeed ^= 0xFF
	}
	for i, v := range outBuf.U32Slice() {
		if v != uint32(i)^wantSeed {
			return GPUPOSTCheck{
				Name:     "queue_ring_wrap",
				Passed:   false,
				Detail:   fmt.Sprintf("post-wrap mismatch idx=%d got=0x%x want=0x%x", i, v, uint32(i)^wantSeed),
				Duration: time.Since(t0),
			}
		}
	}
	return GPUPOSTCheck{
		Name:     "queue_ring_wrap",
		Passed:   true,
		Detail:   fmt.Sprintf("ring=%d wrapped %d dispatches (>2x) + sentinel OK", qSize, total),
		Duration: time.Since(t0),
	}
}

func postCheckCanaryKernels(ctx *hsa.Context, rec *hsa.PM4Recorder, kIQ2S, kIQ4NL, kGemmS8, kSealMean *hsa.Kernel, injectFail bool) GPUPOSTCheck {
	t0 := time.Now()
	const (
		mvRows = 64
		mvCols = 256
	)
	x := make([]float32, mvCols)
	for i := range x {
		x[i] = float32(((i*31+7)%41)-20) * 0.05
	}
	bX, err := ctx.AllocHostFine(uint64(len(x) * 4))
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bX.Free()
	copy(bX.F32Slice(), x)

	bY, err := ctx.AllocHostFine(uint64(mvRows * 4))
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bY.Free()

	bLutS, err := ctx.AllocHostFine(uint64(len(quant.IQ2SGrid()) * 8))
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bLutS.Free()
	copy(unsafe.Slice((*uint64)(bLutS.Ptr), len(quant.IQ2SGrid())), quant.IQ2SGrid()[:])

	bLut4, err := ctx.AllocHostFine(uint64(len(quant.KValuesIQ4NL())))
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bLut4.Free()
	copy(bLut4.Bytes(), unsafe.Slice((*byte)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])), len(quant.KValuesIQ4NL())))

	// 5a. IQ2_S & 5b. IQ4_NL MatVec
	var iq2Cos, iq4Cos float64
	for _, tc := range []struct {
		name   string
		typ    gguf.TensorType
		k      *hsa.Kernel
		lut    uint64
		seed   uint64
		cosOut *float64
	}{
		{"IQ2_S", gguf.TypeIQ2_S, kIQ2S, bLutS.Addr, 0x13579BDF2468ACE0, &iq2Cos},
		{"IQ4_NL", gguf.TypeIQ4_NL, kIQ4NL, bLut4.Addr, 0xFEDCBA9876543210, &iq4Cos},
	} {
		w := makePOSTSynthQuant(tc.typ, mvRows, mvCols, tc.seed)
		bW, err := ctx.AllocHostFine(uint64(len(w)))
		if err != nil {
			return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
		}
		copy(bW.Bytes(), w)
		clear(bY.Bytes())

		pc := MatVecPushConst{
			WAddr: bW.Addr, XAddr: bX.Addr, YAddr: bY.Addr,
			LutAddr: tc.lut, Rows: mvRows, Cols: mvCols, Scale: 1.0,
		}
		ctx.BeginCmd(rec)
		_ = ctx.RecordDispatch(rec, tc.k, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), hsa.D3(mvRows/4, 1, 1))
		_ = ctx.EndCmd(rec)
		err = ctx.SubmitAndWait(0, rec)
		bW.Free()
		if err != nil {
			return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: fmt.Sprintf("%s submit: %v", tc.name, err), Duration: time.Since(t0)}
		}

		ref := make([]float32, mvRows)
		quant.MatVecF32(tc.typ, w, mvRows, mvCols, x, ref)
		if injectFail && tc.typ == gguf.TypeIQ2_S {
			ref[0] += 10.0
		}
		cos, maxDiff := f32CosMaxDiff(bY.F32Slice(), ref)
		*tc.cosOut = cos
		if cos < 0.9999 || maxDiff > 1e-4 {
			return GPUPOSTCheck{
				Name:     "canary_kernels",
				Passed:   false,
				Detail:   fmt.Sprintf("%s canary mismatch cos=%.6f maxDiff=%.2e", tc.name, cos, maxDiff),
				Duration: time.Since(t0),
			}
		}
	}

	// 5c. GemmS8Coop128x128 (per-row, M=128, N=128, K=128)
	const gM, gN, gK = 128, 128, 128
	bXS8, err := ctx.AllocHostFine(gM * gK)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bXS8.Free()
	bWS8, err := ctx.AllocHostFine(gN * gK)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bWS8.Free()
	bXSc, err := ctx.AllocHostFine(gM * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bXSc.Free()
	bWSc, err := ctx.AllocHostFine(gN * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bWSc.Free()
	bYG, err := ctx.AllocHostFine(gM * gN * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bYG.Free()

	xs8 := unsafe.Slice((*int8)(bXS8.Ptr), gM*gK)
	ws8 := unsafe.Slice((*int8)(bWS8.Ptr), gN*gK)
	xsc := bXSc.F32Slice()
	wsc := bWSc.F32Slice()
	for i := range xs8 {
		xs8[i] = int8(((i*17 + 3) % 19) - 9)
	}
	for i := range ws8 {
		ws8[i] = int8(((i*23 + 5) % 17) - 8)
	}
	for m := range gM {
		xsc[m] = 0.01 * float32(1+(m%5))
	}
	for n := range gN {
		wsc[n] = 0.02 * float32(1+(n%4))
	}
	pcG := PrefillGemmPushConst{
		XAddr: bXS8.Addr, WAddr: bWS8.Addr, YAddr: bYG.Addr,
		XScaleAddr: bXSc.Addr, WScaleAddr: bWSc.Addr,
		M: gM, N: gN, K: gK, Scale: 0.5, Flags: 0,
	}
	ctx.BeginCmd(rec)
	_ = ctx.RecordDispatch(rec, kGemmS8, unsafe.Pointer(&pcG), uint64(unsafe.Sizeof(pcG)), hsa.D3(1, 1, 1))
	_ = ctx.EndCmd(rec)
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: fmt.Sprintf("GemmS8 submit: %v", err), Duration: time.Since(t0)}
	}
	gotYG := bYG.F32Slice()
	var maxGemmDiff float64
	for m := range gM {
		for n := range gN {
			var acc int32
			for k := range gK {
				acc += int32(xs8[m*gK+k]) * int32(ws8[n*gK+k])
			}
			ref := float32(acc) * (xsc[m] * wsc[n]) * 0.5
			if d := math.Abs(float64(gotYG[m*gN+n] - ref)); d > maxGemmDiff {
				maxGemmDiff = d
			}
		}
	}
	if maxGemmDiff > 1e-3 {
		return GPUPOSTCheck{
			Name:     "canary_kernels",
			Passed:   false,
			Detail:   fmt.Sprintf("GemmS8 canary mismatch maxDiff=%.3e", maxGemmDiff),
			Duration: time.Since(t0),
		}
	}

	// 5d. SealKV BlockMean (1 block = 16 tokens, 2 kvh, 2 sides, 256 dim)
	bWin, err := ctx.AllocHostFine(512 * 2 * 2 * 128 * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bWin.Free()
	bMean, err := ctx.AllocHostFine(1 * 2 * 68 * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bMean.Free()
	bResNorm, err := ctx.AllocHostFine(16 * 2 * 2 * 256 * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bResNorm.Free()
	bResSc, err := ctx.AllocHostFine(16 * 2 * 2 * 4)
	if err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer bResSc.Free()

	winU16 := unsafe.Slice((*uint16)(bWin.Ptr), 16*2*2*256)
	fp16Vals := [8]uint16{0x3800, 0xBC00, 0x3C00, 0xB800, 0x3400, 0xB400, 0x4000, 0xC000}
	for i := range winU16 {
		winU16[i] = fp16Vals[(i*7+3)%8]
	}
	clear(bMean.Bytes())
	clear(bResNorm.Bytes())
	clear(bResSc.Bytes())

	pcBMS := SealKVBlockMeanPushConst{
		WinKVAddr: bWin.Addr, MeanAddr: bMean.Addr,
		ResNormAddr: bResNorm.Addr, ResScaleAddr: bResSc.Addr,
		StartBlock: 0,
	}
	ctx.BeginCmd(rec)
	_ = ctx.RecordDispatch(rec, kSealMean, unsafe.Pointer(&pcBMS), uint64(unsafe.Sizeof(pcBMS)), hsa.D3(1, 2, 2))
	_ = ctx.EndCmd(rec)
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		return GPUPOSTCheck{Name: "canary_kernels", Passed: false, Detail: fmt.Sprintf("SealKVBlockMean submit: %v", err), Duration: time.Since(t0)}
	}
	rn := bResNorm.F32Slice()
	nonZero := 0
	for i, v := range rn {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return GPUPOSTCheck{
				Name:     "canary_kernels",
				Passed:   false,
				Detail:   fmt.Sprintf("SealKVBlockMean NaN/Inf at idx=%d", i),
				Duration: time.Since(t0),
			}
		}
		if v != 0 {
			nonZero++
		}
	}
	if nonZero == 0 {
		return GPUPOSTCheck{
			Name:     "canary_kernels",
			Passed:   false,
			Detail:   "SealKVBlockMean produced all zeros",
			Duration: time.Since(t0),
		}
	}

	return GPUPOSTCheck{
		Name:     "canary_kernels",
		Passed:   true,
		Detail:   fmt.Sprintf("IQ2_S(cos=%.6f) IQ4_NL(cos=%.6f) GemmS8(diff=%.1e) SealKV(%d/%d nz)", iq2Cos, iq4Cos, maxGemmDiff, nonZero, len(rn)),
		Duration: time.Since(t0),
	}
}

func postCheckComputeSDMAOverlap(ctx *hsa.Context, kCopy256 *hsa.Kernel, injectFail bool) GPUPOSTCheck {
	t0 := time.Now()
	const (
		sdmaBytes = 64 << 20
		compBytes = 16 << 20
		compReps  = 8
		vec4Count = compBytes / 16
		compWGs   = 1024
	)
	hostBuf, err := ctx.AllocHostFine(sdmaBytes)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer hostBuf.Free()
	dstSDMA, err := ctx.AllocVRAM(sdmaBytes)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer dstSDMA.Free()
	compA, err := ctx.AllocVRAM(compBytes)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer compA.Free()
	compB, err := ctx.AllocVRAM(compBytes)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer compB.Free()

	rec, err := ctx.NewPM4Recorder(32*1024, 16*1024)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer rec.Free()

	pc := CopyVec4PushConst{SrcAddr: compA.Addr, DstAddr: compB.Addr, Count: vec4Count, Stride: compWGs * 256}
	ctx.BeginCmd(rec)
	for range compReps {
		_ = ctx.RecordDispatch(rec, kCopy256, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), hsa.D3(compWGs, 1, 1))
		ctx.RecordBarrierCompute(rec)
	}
	if err := ctx.EndCmd(rec); err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}

	q, err := ctx.CreateQueue(64, false)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer q.Destroy()
	sigC, err := ctx.CreateSignal(1)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer sigC.Destroy()
	sigS, err := ctx.CreateSignal(1)
	if err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	defer sigS.Destroy()

	// Warmup
	_, _ = rec.SubmitAndWait(q)
	_ = ctx.SDMACopySync(dstSDMA.Ptr, true, hostBuf.Ptr, false, sdmaBytes, 0)

	tc := time.Now()
	if _, err := rec.SubmitAndWait(q); err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	durC := time.Since(tc)

	ts := time.Now()
	if err := ctx.SDMACopySync(dstSDMA.Ptr, true, hostBuf.Ptr, false, sdmaBytes, 0); err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	durS := time.Since(ts)

	sigC.StoreRelease(1)
	sigS.StoreRelease(1)
	tb := time.Now()
	if err := rec.SubmitAsync(q, false, hsa.FenceNone, hsa.FenceSystem, sigC); err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	if err := ctx.SDMACopyAsync(dstSDMA.Ptr, hostBuf.Ptr, sdmaBytes, hsa.SDMACopyOpts{DstIsGPU: true, CompSig: sigS}); err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	if err := sigC.WaitZero(ctx.TimeoutTicks(5), true); err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	if err := sigS.WaitZero(ctx.TimeoutTicks(5), true); err != nil {
		return GPUPOSTCheck{Name: "compute_sdma_overlap", Passed: false, Detail: err.Error(), Duration: time.Since(t0)}
	}
	durBoth := time.Since(tb)

	ratio := float64(durBoth) / float64(durC+durS)
	if injectFail {
		ratio = 1.05
	}
	passed := ratio < 0.92
	return GPUPOSTCheck{
		Name:     "compute_sdma_overlap",
		Passed:   passed,
		Detail:   fmt.Sprintf("Tc=%.2fms Ts=%.2fms Tboth=%.2fms ratio=%.3f (want <0.92)", durC.Seconds()*1000, durS.Seconds()*1000, durBoth.Seconds()*1000, ratio),
		Duration: time.Since(t0),
	}
}

func postCheckVRAMFreeReclaim(ctx *hsa.Context, rec *hsa.PM4Recorder, kFill256 *hsa.Kernel, injectFail bool) GPUPOSTCheck {
	t0 := time.Now()
	const (
		allocBytes   uint64 = 128 << 20
		iters               = 4
		maxNetGrowth uint64 = 160 << 20 // 1 chunk + 32 MiB margin (handles ROCr pool caching/reuse)
		maxWait             = 500 * time.Millisecond
		pollStep            = 10 * time.Millisecond
	)
	b0, err := ctx.QueryVRAMBudget()
	if err != nil {
		return GPUPOSTCheck{Name: "vram_free_reclaim", Passed: true, Skipped: true, Detail: err.Error(), Duration: time.Since(t0)}
	}
	peakUsed := b0.UsedBytes
	seenAddrs := make(map[uint64]bool, iters)
	var addrs [iters]uint64
	for i := range iters {
		buf, err := ctx.AllocVRAM(allocBytes)
		if err != nil {
			return GPUPOSTCheck{Name: "vram_free_reclaim", Passed: false, Detail: fmt.Sprintf("iter %d alloc: %v", i, err), Duration: time.Since(t0)}
		}
		addrs[i] = buf.Addr
		seenAddrs[buf.Addr] = true
		pc := FillU32PushConst{DstAddr: buf.Addr, Seed: 0xDEADBEEF ^ uint32(i), Count: 256}
		ctx.BeginCmd(rec)
		_ = ctx.RecordDispatch(rec, kFill256, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), hsa.D3(1, 1, 1))
		_ = ctx.EndCmd(rec)
		_ = ctx.SubmitAndWait(0, rec)
		if bi, err := ctx.QueryVRAMBudget(); err == nil && bi.UsedBytes > peakUsed {
			peakUsed = bi.UsedBytes
		}
		if err := buf.FreeErr(); err != nil {
			return GPUPOSTCheck{Name: "vram_free_reclaim", Passed: false, Detail: fmt.Sprintf("iter %d free: %v", i, err), Duration: time.Since(t0)}
		}
	}

	var bAfter hsa.VRAMBudget
	var netGrowth uint64
	waitStart := time.Now()
	for {
		bAfter, err = ctx.QueryVRAMBudget()
		if err != nil {
			return GPUPOSTCheck{Name: "vram_free_reclaim", Passed: true, Skipped: true, Detail: err.Error(), Duration: time.Since(t0)}
		}
		if bAfter.UsedBytes > b0.UsedBytes {
			netGrowth = bAfter.UsedBytes - b0.UsedBytes
		} else {
			netGrowth = 0
		}
		if netGrowth <= maxNetGrowth || time.Since(waitStart) >= maxWait {
			break
		}
		time.Sleep(pollStep)
	}
	waitedMS := time.Since(waitStart).Milliseconds()
	if injectFail {
		netGrowth = allocBytes * iters
	}
	passed := netGrowth <= maxNetGrowth
	return GPUPOSTCheck{
		Name:   "vram_free_reclaim",
		Passed: passed,
		Detail: fmt.Sprintf("4x%dMiB uniqueVA=%d before=%dMiB peak=%dMiB after=%dMiB net_growth=%dMiB waited=%dms (want <=%dMiB) vas=[0x%x,0x%x,0x%x,0x%x]",
			allocBytes>>20, len(seenAddrs), b0.UsedBytes>>20, peakUsed>>20, bAfter.UsedBytes>>20, netGrowth>>20, waitedMS, maxNetGrowth>>20,
			addrs[0], addrs[1], addrs[2], addrs[3]),
		Duration: time.Since(t0),
	}
}
