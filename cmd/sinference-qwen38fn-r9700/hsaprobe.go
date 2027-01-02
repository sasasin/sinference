package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"time"
	"unsafe"

	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
	"github.com/sasasin/sinference-rdna4/rdna4"
)

func runHSAProbe(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference-qwen38fn-r9700 hsaprobe", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(errOut, "Usage: sinference-qwen38fn-r9700 hsaprobe [flags]\n\n")
		_, _ = fmt.Fprintf(errOut, "Run Raw HSA / RDNA4 (gfx1201) PM4_IB, SDMA, and VRAM budget microprobes.\n\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	ctx, err := hsa.NewContext()
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "HSA init failed: %v\n", err)
		return 1
	}
	defer ctx.Close()

	fmt.Printf("HSA Runtime: %s\n", ctx.Info.HSASoPath)
	fmt.Printf("GPU: %s | CUs=%d | Wave=%d | MaxQueues=%d | VRAM=%.2f GiB | SDMA=0x%x | DRM=%s\n",
		ctx.Info.GPUName, ctx.Info.CUCount, ctx.Info.WaveSize, ctx.Info.MaxQueues,
		float64(ctx.Info.VRAMBytes)/(1<<30), ctx.Info.SDMAEngineMask, ctx.Info.DRMCardSysfsDir)

	if b, err := ctx.QueryVRAMBudget(); err == nil {
		fmt.Printf("VRAM Budget (DRM sysfs): total=%.2f GiB | used=%.2f GiB | free=%.2f GiB\n",
			float64(b.TotalBytes)/(1<<30), float64(b.UsedBytes)/(1<<30), float64(b.FreeBytes)/(1<<30))
	}

	// 1. PM4_IB dispatch latency probe (1000 Noop + BarrierCompute)
	if err := probePM4Dispatch(ctx); err != nil {
		_, _ = fmt.Fprintf(errOut, "%v\n", err)
		return 1
	}

	// 2. SDMA H2D & D2H bandwidth probe (64 MiB)
	if err := probeSDMABandwidth(ctx); err != nil {
		_, _ = fmt.Fprintf(errOut, "%v\n", err)
		return 1
	}

	// 3. Confirm pure-Go RDNA4 .hsaco bundle build
	_ = rdna4.BuildHSACO(isa.NoopComputeSpec(32))
	fmt.Printf("HSAPROBE PASS\n")
	return 0
}

func probePM4Dispatch(ctx *hsa.Context) error {
	noopK, err := ctx.LoadSpec(isa.NoopComputeSpec(32))
	if err != nil {
		return fmt.Errorf("load NoopComputeSpec: %w", err)
	}
	defer noopK.Destroy()

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		return fmt.Errorf("NewPM4Recorder: %w", err)
	}
	defer rec.Free()

	ts, err := ctx.NewTimestampPool(2)
	if err != nil {
		return fmt.Errorf("NewTimestampPool: %w", err)
	}
	defer ts.Destroy()

	const nDisps = 1000
	ctx.BeginCmd(rec)
	ctx.RecordWriteTimestamp(rec, ts, 0)
	var dummy uint64
	for i := range nDisps {
		if err := ctx.RecordDispatch(rec, noopK, unsafe.Pointer(&dummy), 8, hsa.D3(1, 1, 1)); err != nil {
			return fmt.Errorf("dispatch %d: %w", i, err)
		}
		ctx.RecordBarrierCompute(rec)
	}
	ctx.RecordWriteTimestamp(rec, ts, 1)
	if err := ctx.EndCmd(rec); err != nil {
		return fmt.Errorf("EndCmd: %w", err)
	}
	// Warmup + measure
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		return fmt.Errorf("warmup submit: %w", err)
	}
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		return fmt.Errorf("measure submit: %w", err)
	}
	tvals := ts.Read(0, 2)
	us := hsa.PM4TicksToUS(tvals[1] - tvals[0])
	fmt.Printf("PM4_IB %d Noop+Barrier dispatches: %.2f us total (%.4f us/disp)\n", nDisps, us, us/nDisps)
	return nil
}

func probeSDMABandwidth(ctx *hsa.Context) error {
	const copyBytes = 64 << 20
	hostBuf, err := ctx.AllocHostFine(copyBytes)
	if err != nil {
		return fmt.Errorf("AllocHostFine: %w", err)
	}
	defer hostBuf.Free()
	devBuf, err := ctx.AllocVRAM(copyBytes)
	if err != nil {
		return fmt.Errorf("AllocVRAM: %w", err)
	}
	defer devBuf.Free()

	_ = ctx.SDMACopySync(devBuf.Ptr, true, hostBuf.Ptr, false, copyBytes, 0)
	t0 := time.Now()
	for range 4 {
		if err := ctx.SDMACopySync(devBuf.Ptr, true, hostBuf.Ptr, false, copyBytes, 0); err != nil {
			return fmt.Errorf("SDMA H2D: %w", err)
		}
	}
	dtH2D := time.Since(t0).Seconds()
	t0 = time.Now()
	for range 4 {
		if err := ctx.SDMACopySync(hostBuf.Ptr, false, devBuf.Ptr, true, copyBytes, 0); err != nil {
			return fmt.Errorf("SDMA D2H: %w", err)
		}
	}
	dtD2H := time.Since(t0).Seconds()
	fmt.Printf("SDMA 64 MiB: H2D=%.2f GB/s | D2H=%.2f GB/s\n",
		(4.0*float64(copyBytes)/1e9)/dtH2D, (4.0*float64(copyBytes)/1e9)/dtD2H)
	return nil
}
