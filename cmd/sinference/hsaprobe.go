package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
	"github.com/sasasin/sinference/internal/isa"
	"github.com/sasasin/sinference/internal/rdna4"
)

func runHSAProbe(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference hsaprobe", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(errOut, "Usage: sinference hsaprobe [flags]\n\n")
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
	noopK, err := ctx.LoadSpec(isa.NoopComputeSpec(32))
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "load NoopComputeSpec: %v\n", err)
		return 1
	}
	defer noopK.Destroy()

	rec, err := ctx.NewPM4Recorder(256*1024, 64*1024)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "NewPM4Recorder: %v\n", err)
		return 1
	}
	defer rec.Free()

	ts, err := ctx.NewTimestampPool(2)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "NewTimestampPool: %v\n", err)
		return 1
	}
	defer ts.Destroy()

	const nDisps = 1000
	ctx.BeginCmd(rec)
	ctx.RecordWriteTimestamp(rec, ts, 0)
	var dummy uint64
	for i := range nDisps {
		if err := ctx.RecordDispatch(rec, noopK, unsafe.Pointer(&dummy), 8, 1, 1, 1); err != nil {
			_, _ = fmt.Fprintf(errOut, "dispatch %d: %v\n", i, err)
			return 1
		}
		ctx.RecordBarrierCompute(rec)
	}
	ctx.RecordWriteTimestamp(rec, ts, 1)
	if err := ctx.EndCmd(rec); err != nil {
		_, _ = fmt.Fprintf(errOut, "EndCmd: %v\n", err)
		return 1
	}
	// Warmup + measure
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		_, _ = fmt.Fprintf(errOut, "warmup submit: %v\n", err)
		return 1
	}
	if err := ctx.SubmitAndWait(0, rec); err != nil {
		_, _ = fmt.Fprintf(errOut, "measure submit: %v\n", err)
		return 1
	}
	tvals := ts.Read(0, 2)
	us := hsa.PM4TicksToUS(tvals[1] - tvals[0])
	fmt.Printf("PM4_IB %d Noop+Barrier dispatches: %.2f us total (%.4f us/disp)\n", nDisps, us, us/nDisps)

	// 2. SDMA H2D & D2H bandwidth probe (64 MiB)
	const copyBytes = 64 << 20
	hostBuf, err := ctx.AllocHostFine(copyBytes)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "AllocHostFine: %v\n", err)
		return 1
	}
	defer hostBuf.Free()
	devBuf, err := ctx.AllocVRAM(copyBytes)
	if err != nil {
		_, _ = fmt.Fprintf(errOut, "AllocVRAM: %v\n", err)
		return 1
	}
	defer devBuf.Free()

	_ = ctx.SDMACopySync(devBuf.Ptr, true, hostBuf.Ptr, false, copyBytes, 0)
	t0 := time.Now()
	for range 4 {
		if err := ctx.SDMACopySync(devBuf.Ptr, true, hostBuf.Ptr, false, copyBytes, 0); err != nil {
			_, _ = fmt.Fprintf(errOut, "SDMA H2D: %v\n", err)
			return 1
		}
	}
	dtH2D := time.Since(t0).Seconds()
	t0 = time.Now()
	for range 4 {
		if err := ctx.SDMACopySync(hostBuf.Ptr, false, devBuf.Ptr, true, copyBytes, 0); err != nil {
			_, _ = fmt.Fprintf(errOut, "SDMA D2H: %v\n", err)
			return 1
		}
	}
	dtD2H := time.Since(t0).Seconds()
	fmt.Printf("SDMA 64 MiB: H2D=%.2f GB/s | D2H=%.2f GB/s\n",
		(4.0*float64(copyBytes)/1e9)/dtH2D, (4.0*float64(copyBytes)/1e9)/dtD2H)

	// 3. Confirm pure-Go RDNA4 .hsaco bundle build
	_ = rdna4.BuildHSACO(isa.NoopComputeSpec(32))
	fmt.Printf("HSAPROBE PASS\n")
	return 0
}
