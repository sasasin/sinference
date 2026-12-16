package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/spirv"
	"github.com/sasasin/sinference/internal/vk"
)

const (
	madvHugePage   = 14 // MADV_HUGEPAGE
	madvNoHugePage = 15 // MADV_NOHUGEPAGE
	segSize        = 512 * 1024 * 1024
)

func mmapAnon(size int, hugepage bool) ([]byte, error) {
	b, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, err
	}
	adv := madvNoHugePage
	if hugepage {
		adv = madvHugePage
	}
	_, _, errno := syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&b[0])), uintptr(size), uintptr(adv))
	if errno != 0 {
		// Non-fatal on kernels without THP
		_ = errno
	}
	return b, nil
}

func parallelTouch(b []byte, workers int) {
	if workers < 1 {
		workers = 1
	}
	const page = 4096
	chunk := ((len(b) / workers) + page - 1) &^ (page - 1)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * chunk
		if start >= len(b) {
			break
		}
		end := start + chunk
		if end > len(b) {
			end = len(b)
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			for i := s; i < e; i += page {
				b[i] = byte(i >> 12)
			}
		}(start, end)
	}
	wg.Wait()
}

func readSysfsVRAMUsed() (uint64, string) {
	for i := 0; i < 4; i++ {
		p := fmt.Sprintf("/sys/class/drm/card%d/device/mem_info_vram_used", i)
		data, err := os.ReadFile(p)
		if err == nil {
			v, err := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64)
			if err == nil {
				return v, p
			}
		}
	}
	return 0, ""
}

func readMemAvailableMiB() float64 {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "MemAvailable:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				kb, err := strconv.ParseFloat(fields[1], 64)
				if err == nil {
					return kb / 1024.0
				}
			}
		}
	}
	return 0
}

func median(xs []float64) float64 {
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	n := len(cp)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return cp[n/2]
	}
	return 0.5 * (cp[n/2-1] + cp[n/2])
}

func runVKProbe(args []string, errOut io.Writer) int {
	fs := flag.NewFlagSet("sinference vkprobe", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.Usage = func() {
		fmt.Fprintf(errOut, "Usage: sinference vkprobe [flags]\n\n")
		fmt.Fprintf(errOut, "Runs Vulkan 1.4 / RADV GPU microprobes.\n\n")
		fs.PrintDefaults()
	}
	probeSel := fs.String("probe", "all", "which probe to run: all, 1, 2, 2b, 3, 3e, 4, 4b, 4c, 5")
	maxPinGiB := fs.Int("max-pin-gib", 40, "max GiB to probe for Probe 3D GTT pin ceiling")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	ctx, err := vk.NewContext()
	if err != nil {
		fmt.Fprintf(errOut, "FATAL: %v\n", err)
		return 1
	}
	defer ctx.Close()

	fmt.Printf("=== sinference Vulkan RADV Microprobe ===\n")
	fmt.Printf("GPU: %s (vendor=0x%x device=0x%x)\n", ctx.Info.Name, ctx.Info.VendorID, ctx.Info.DeviceID)
	fmt.Printf("QueueFamily=%d QueueCount=%d TimestampPeriod=%.2f ns MaxSharedMem=%d MinHostAlign=0x%x\n",
		ctx.Info.QueueFamily, ctx.Info.QueueCount, ctx.Info.TimestampPeriodNS,
		ctx.Info.MaxComputeSharedMemorySize, ctx.Info.MinImportedHostPointerAlign)
	fmt.Printf("Features: CoopMat=%v FP8=%v FP8Coop=%v BF16=%v BF16Coop=%v MemBudget=%v ExtHost=%v SparseRes=%v SubgroupCtrl=%v DGC=%v(pipeBind=%v maxPipes=%d maxSeq=%d maxTok=%d stride=%d)\n",
		ctx.Info.HasCoopMatrix, ctx.Info.HasFloat8, ctx.Info.HasFloat8CoopMatrix,
		ctx.Info.HasBFloat16, ctx.Info.HasBFloat16CoopMatrix,
		ctx.Info.HasMemoryBudget, ctx.Info.HasExtMemHost,
		ctx.Info.HasSparseResidency, ctx.Info.HasSubgroupSizeControl,
		ctx.Info.HasDeviceGeneratedCommands, ctx.Info.DGCPipelineBindCompute,
		ctx.Info.DGCMaxIndirectPipelines, ctx.Info.DGCMaxIndirectSequences,
		ctx.Info.DGCMaxIndirectTokens, ctx.Info.DGCMaxIndirectStride)
	fmt.Printf("System MemAvailable: %.0f MiB\n\n", readMemAvailableMiB())

	run := func(id string) bool {
		return *probeSel == "all" || *probeSel == id
	}

	if run("1") {
		if err := runProbe1(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 1 ERROR: %v\n", err)
			return 1
		}
	}
	if run("2") {
		if err := runProbe2(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 2 ERROR: %v\n", err)
			return 1
		}
	}
	if run("2b") {
		if err := runProbe2B(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 2B ERROR: %v\n", err)
			return 1
		}
	}
	if run("3") {
		if err := runProbe3(ctx, *maxPinGiB); err != nil {
			fmt.Fprintf(errOut, "Probe 3 ERROR: %v\n", err)
			return 1
		}
	}
	if run("3e") {
		if err := runProbe3E(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 3E ERROR: %v\n", err)
			return 1
		}
	}
	if run("4") {
		if err := runProbe4(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 4 ERROR: %v\n", err)
			return 1
		}
	}
	if run("4b") {
		if err := runProbe4B(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 4B ERROR: %v\n", err)
			return 1
		}
	}
	if run("4c") {
		if err := runProbe4C(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 4C ERROR: %v\n", err)
			return 1
		}
	}
	if run("5") {
		if err := runProbe5(ctx); err != nil {
			fmt.Fprintf(errOut, "Probe 5 ERROR: %v\n", err)
			return 1
		}
	}
	return 0
}

// Probe 1: Cooperative Matrix properties & peak throughput
func runProbe1(ctx *vk.Context) error {
	fmt.Println("--- Probe 1: VK_KHR_cooperative_matrix Properties & Peak Throughput ---")
	props, err := ctx.QueryCoopMatrixProps()
	if err != nil {
		return err
	}
	fmt.Printf("Supported Cooperative Matrix configurations (%d total):\n", len(props))
	for i, p := range props {
		fmt.Printf("  [%2d] %2dx%2dx%2d A=%-8s B=%-8s C=%-4s R=%-4s sat=%-5v scope=%s\n",
			i, p.M, p.N, p.K,
			vk.ComponentTypeName(p.AType), vk.ComponentTypeName(p.BType),
			vk.ComponentTypeName(p.CType), vk.ComponentTypeName(p.ResultType),
			p.SaturatingAccumulation, vk.ScopeName(p.Scope))
	}

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		return err
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		return err
	}
	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		return err
	}
	defer ctx.DestroyQueryPool(qp)

	const workgroups = uint32(4096)
	const iters = uint32(4096)
	// Output buffer needs workgroups * 256 * 4 bytes = 4 MiB
	bufA, err := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(bufA)
	bufB, err := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(bufB)
	bufC, err := ctx.CreateBuffer(uint64(workgroups)*256*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(bufC)

	pA, _ := ctx.MapBuffer(bufA)
	pB, _ := ctx.MapBuffer(bufB)
	sA := unsafe.Slice((*byte)(pA), 4096)
	sB := unsafe.Slice((*byte)(pB), 4096)

	modes := []spirv.CoopMatMode{
		spirv.CoopFP16toFP32,
		spirv.CoopFP16toFP16,
		spirv.CoopBF16toFP32,
		spirv.CoopS8toS32,
		spirv.CoopU8xS8toS32,
		spirv.CoopFP8E4M3toFP32,
		spirv.CoopFP8E5M2toFP32,
	}

	fmt.Println("\nPeak Register-Resident 16x16x16 CoopMatrix Throughput (Wave32 forced, 2x2 tiles/subgroup, 4096 WGs x 4096 iters):")
	for _, localX := range []uint32{128, 256} {
		subgroupsPerWG := localX / 32
		totalOps := float64(workgroups) * float64(subgroupsPerWG) * 4.0 * float64(iters) * (2.0 * 16.0 * 16.0 * 16.0)
		fmt.Printf("  [local_size_x = %d (%d Wave32 subgroups/WG), %.2f TOPs/dispatch]\n", localX, subgroupsPerWG, totalOps/1e12)
		for _, mode := range modes {
			// Populate valid non-zero inputs so GPU doesn't optimize zero-multiplies
			switch mode {
			case spirv.CoopFP16toFP32, spirv.CoopFP16toFP16:
				for i := 0; i < 512; i++ {
					binary.LittleEndian.PutUint16(sA[i*2:], 0x3800) // 0.5
					binary.LittleEndian.PutUint16(sB[i*2:], 0x3800)
				}
			case spirv.CoopBF16toFP32:
				for i := 0; i < 512; i++ {
					binary.LittleEndian.PutUint16(sA[i*2:], 0x3F00) // 0.5
					binary.LittleEndian.PutUint16(sB[i*2:], 0x3F00)
				}
			case spirv.CoopS8toS32, spirv.CoopU8xS8toS32:
				for i := 0; i < 512; i++ {
					sA[i] = 1
					sB[i] = 1
				}
			case spirv.CoopFP8E4M3toFP32:
				for i := 0; i < 512; i++ {
					sA[i] = 0x30 // 0.5
					sB[i] = 0x30
				}
			case spirv.CoopFP8E5M2toFP32:
				for i := 0; i < 512; i++ {
					sA[i] = 0x38 // 0.5
					sB[i] = 0x38
				}
			}

			code, err := spirv.CoopMatBenchShader(mode, localX)
			if err != nil {
				return err
			}
			pipe, err := ctx.CreateComputePipeline(code, uint32(unsafe.Sizeof(spirv.CoopMatBenchPushConst{})), 32)
			if err != nil {
				fmt.Printf("    %-25s FAILED pipeline creation: %v\n", mode.String(), err)
				continue
			}

			pc := spirv.CoopMatBenchPushConst{AddrA: bufA.BDA, AddrB: bufB.BDA, AddrC: bufC.BDA, Iters: iters}
			if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
				ctx.DestroyComputePipeline(pipe)
				return err
			}
			ctx.CmdResetQueries(cb, qp, 0, 2)
			ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), workgroups, 1, 1)
			ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
			if err := ctx.EndCmd(cb); err != nil {
				ctx.DestroyComputePipeline(pipe)
				return err
			}

			// 2 warmups + 5 measured
			for w := 0; w < 2; w++ {
				if err := ctx.SubmitAndWait(0, cb); err != nil {
					ctx.DestroyComputePipeline(pipe)
					return err
				}
			}
			var gpuMS []float64
			for r := 0; r < 5; r++ {
				if err := ctx.SubmitAndWait(0, cb); err != nil {
					ctx.DestroyComputePipeline(pipe)
					return err
				}
				ts, err := ctx.GetTimestamps(qp, 0, 2)
				if err != nil {
					ctx.DestroyComputePipeline(pipe)
					return err
				}
				ms := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
				gpuMS = append(gpuMS, ms)
			}
			medMS := median(gpuMS)
			tops := (totalOps / (medMS / 1e3)) / 1e12
			unit := "TFLOPS"
			if mode == spirv.CoopS8toS32 || mode == spirv.CoopU8xS8toS32 {
				unit = "TOPS"
			}
			fmt.Printf("    %-25s median=%6.2f ms -> %6.1f %s\n", mode.String(), medMS, tops, unit)
			ctx.DestroyComputePipeline(pipe)
		}
	}
	fmt.Println()
	return nil
}

// Probe 2: Sparse Buffer Binding (512 MiB VMM Segments)
func runProbe2(ctx *vk.Context) error {
	fmt.Println("--- Probe 2: Vulkan Sparse Buffer Binding (16 GiB VA, 512 MiB VMM Segments, 5 Cycles) ---")
	const vaSize = uint64(16) << 30 // 16 GiB virtual reservation
	const numSegs = 4               // 4 x 512 MiB = 2 GiB per cycle

	getVRAM := func() (budgetUsedMiB float64, sysfsUsedMiB float64) {
		b, _ := ctx.QueryMemoryBudget()
		if len(b) > 1 {
			budgetUsedMiB = float64(b[1].Usage) / (1 << 20)
		}
		sv, _ := readSysfsVRAMUsed()
		sysfsUsedMiB = float64(sv) / (1 << 20)
		return
	}

	baseBud, baseSys := getVRAM()
	tVA := time.Now()
	sparseBuf, err := ctx.CreateSparseBuffer(vaSize, vk.BufUsageStorage|vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageBDA, true)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(sparseBuf)
	vaDur := time.Since(tVA)
	afterVABud, afterVASys := getVRAM()
	fmt.Printf("16 GiB Sparse VA reserved in %.3f ms (align=%d B, BDA=0x%x); VRAM delta: budget=%+.1f MiB, sysfs=%+.1f MiB\n",
		float64(vaDur.Microseconds())/1000.0, sparseBuf.Alignment, sparseBuf.BDA,
		afterVABud-baseBud, afterVASys-baseSys)

	// Prepare GPU write verification shader + host readback buffer
	fillPipe, err := ctx.CreateComputePipeline(spirv.FillU32Shader(64), uint32(unsafe.Sizeof(spirv.FillU32PushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(fillPipe)
	readback, err := ctx.CreateBuffer(4096, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(readback)
	rbPtr, err := ctx.MapBuffer(readback)
	if err != nil {
		return err
	}
	rbSlice := unsafe.Slice((*uint32)(rbPtr), 1024)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		return err
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		return err
	}

	var bindTimes, unbindTimes []float64
	for cycle := 1; cycle <= 5; cycle++ {
		var mems [numSegs]uint64
		tBind := time.Now()
		for i := 0; i < numSegs; i++ {
			m, _, err := ctx.AllocDeviceMemory(segSize, sparseBuf.MemTypeBit, vk.MemPropDeviceLocal, vk.MemPropHostVisible, true)
			if err != nil {
				// Fallback to any DEVICE_LOCAL
				m, _, err = ctx.AllocDeviceMemory(segSize, sparseBuf.MemTypeBit, vk.MemPropDeviceLocal, 0, true)
				if err != nil {
					return err
				}
			}
			mems[i] = m
			off := uint64(i) * segSize
			if err := ctx.BindSparse(ctx.Info.QueueCount-1, sparseBuf, off, segSize, m, 0); err != nil {
				return err
			}
		}
		bindMS := float64(time.Since(tBind).Microseconds()) / 1000.0
		bindTimes = append(bindTimes, bindMS)

		// Verify GPU write + readback at offset 1536 MiB (segment 3)
		testOff := uint64(3) * segSize
		seed := uint32(0xA5A50000 + cycle)
		pc := spirv.FillU32PushConst{DstAddr: sparseBuf.BDA + testOff, Seed: seed, Count: 1024}
		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			return err
		}
		ctx.CmdBindDispatch(cb, fillPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 16, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdCopyBuffer(cb, sparseBuf, testOff, readback, 0, 4096)
		if err := ctx.EndCmd(cb); err != nil {
			return err
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			return err
		}
		for i := uint32(0); i < 1024; i++ {
			if rbSlice[i] != (i ^ seed) {
				return fmt.Errorf("sparse verify mismatch cycle %d idx %d: got 0x%x want 0x%x", cycle, i, rbSlice[i], i^seed)
			}
		}

		mappedBud, mappedSys := getVRAM()

		tUnbind := time.Now()
		for i := numSegs - 1; i >= 0; i-- {
			off := uint64(i) * segSize
			if err := ctx.BindSparse(ctx.Info.QueueCount-1, sparseBuf, off, segSize, 0, 0); err != nil {
				return err
			}
			ctx.FreeDeviceMemory(mems[i])
		}
		unbindMS := float64(time.Since(tUnbind).Microseconds()) / 1000.0
		unbindTimes = append(unbindTimes, unbindMS)

		afterBud, afterSys := getVRAM()
		fmt.Printf("  Cycle %d: alloc+bind(2GiB)=%6.2f ms (delta bud=%+.0f MiB, sysfs=%+.0f MiB) | unbind+free=%5.2f ms (residual bud=%+.0f MiB, sysfs=%+.0f MiB) [GPU R/W OK]\n",
			cycle, bindMS, mappedBud-baseBud, mappedSys-baseSys, unbindMS, afterBud-baseBud, afterSys-baseSys)
	}
	fmt.Printf("  Summary: median alloc+bind(2 GiB)=%.2f ms, median unbind+free(2 GiB)=%.2f ms\n\n",
		median(bindTimes), median(unbindTimes))
	return nil
}

// Probe 2B: Compare SPARSE_BINDING-only (no residency PRT) vs Discrete 512 MiB BDA Segments
func runProbe2B(ctx *vk.Context) error {
	fmt.Println("--- Probe 2B: SPARSE_BINDING-only (no PRT) vs Discrete 512 MiB BDA Segments (5 Cycles) ---")
	const vaSize = uint64(16) << 30
	const numSegs = 4

	getVRAM := func() (float64, float64) {
		b, _ := ctx.QueryMemoryBudget()
		bud := 0.0
		if len(b) > 1 {
			bud = float64(b[1].Usage) / (1 << 20)
		}
		sv, _ := readSysfsVRAMUsed()
		return bud, float64(sv) / (1 << 20)
	}

	fillPipe, err := ctx.CreateComputePipeline(spirv.FillU32Shader(64), uint32(unsafe.Sizeof(spirv.FillU32PushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(fillPipe)
	readback, err := ctx.CreateBuffer(4096, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(readback)
	rbPtr, _ := ctx.MapBuffer(readback)
	rbSlice := unsafe.Slice((*uint32)(rbPtr), 1024)
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)

	// 2B-1: SPARSE_BINDING without SPARSE_RESIDENCY
	baseBud, baseSys := getVRAM()
	tVA := time.Now()
	spBuf, err := ctx.CreateSparseBuffer(vaSize, vk.BufUsageStorage|vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageBDA, false)
	if err != nil {
		return err
	}
	vaMS := float64(time.Since(tVA).Microseconds()) / 1000.0
	afterBud, afterSys := getVRAM()
	fmt.Printf("  [SPARSE_BINDING only] 16 GiB VA reserved in %.3f ms (BDA=0x%x); VRAM delta bud=%+.1f MiB, sysfs=%+.1f MiB\n",
		vaMS, spBuf.BDA, afterBud-baseBud, afterSys-baseSys)
	var bT, uT []float64
	for cycle := 1; cycle <= 5; cycle++ {
		var mems [numSegs]uint64
		tB := time.Now()
		for i := 0; i < numSegs; i++ {
			m, _, err := ctx.AllocDeviceMemory(segSize, spBuf.MemTypeBit, vk.MemPropDeviceLocal, vk.MemPropHostVisible, true)
			if err != nil {
				m, _, err = ctx.AllocDeviceMemory(segSize, spBuf.MemTypeBit, vk.MemPropDeviceLocal, 0, true)
				if err != nil {
					ctx.DestroyBuffer(spBuf)
					return err
				}
			}
			mems[i] = m
			if err := ctx.BindSparse(ctx.Info.QueueCount-1, spBuf, uint64(i)*segSize, segSize, m, 0); err != nil {
				ctx.DestroyBuffer(spBuf)
				return err
			}
		}
		bMS := float64(time.Since(tB).Microseconds()) / 1000.0
		bT = append(bT, bMS)

		testOff := uint64(3) * segSize
		seed := uint32(0xB6B60000 + cycle)
		pc := spirv.FillU32PushConst{DstAddr: spBuf.BDA + testOff, Seed: seed, Count: 1024}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, fillPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 16, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdCopyBuffer(cb, spBuf, testOff, readback, 0, 4096)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			ctx.DestroyBuffer(spBuf)
			return err
		}
		for i := uint32(0); i < 1024; i++ {
			if rbSlice[i] != (i ^ seed) {
				ctx.DestroyBuffer(spBuf)
				return fmt.Errorf("sparse-only verify mismatch")
			}
		}
		mBud, mSys := getVRAM()
		tU := time.Now()
		for i := numSegs - 1; i >= 0; i-- {
			if err := ctx.BindSparse(ctx.Info.QueueCount-1, spBuf, uint64(i)*segSize, segSize, 0, 0); err != nil {
				ctx.DestroyBuffer(spBuf)
				return err
			}
			ctx.FreeDeviceMemory(mems[i])
		}
		uMS := float64(time.Since(tU).Microseconds()) / 1000.0
		uT = append(uT, uMS)
		aBud, aSys := getVRAM()
		fmt.Printf("    Cycle %d: alloc+bind(2GiB)=%5.2f ms (bud=%+.0f, sys=%+.0f MiB) | unbind+free=%5.2f ms (res bud=%+.0f, sys=%+.0f MiB)\n",
			cycle, bMS, mBud-baseBud, mSys-baseSys, uMS, aBud-baseBud, aSys-baseSys)
	}
	ctx.DestroyBuffer(spBuf)
	_ = ctx.DeviceWaitIdle()
	time.Sleep(100 * time.Millisecond)
	sBud, sSys := getVRAM()
	fmt.Printf("    Summary [SPARSE_BINDING only]: median bind=%.2f ms, median unbind+free=%.2f ms | after 100ms settle: bud=%+.0f MiB, sys=%+.0f MiB\n",
		median(bT), median(uT), sBud-baseBud, sSys-baseSys)

	// 2B-2: Discrete 512 MiB BDA VkBuffer segments
	baseBud, baseSys = getVRAM()
	fmt.Printf("  [Discrete 512 MiB BDA VkBuffer Segments] 5 cycles of 4 x 512 MiB (2 GiB):\n")
	var dAlloc, dFree []float64
	for cycle := 1; cycle <= 5; cycle++ {
		var segs [numSegs]*vk.Buffer
		tA := time.Now()
		for i := 0; i < numSegs; i++ {
			b, err := ctx.CreateBuffer(segSize, vk.BufUsageStorage|vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
			if err != nil {
				b, err = ctx.CreateBuffer(segSize, vk.BufUsageStorage|vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
				if err != nil {
					return err
				}
			}
			segs[i] = b
		}
		aMS := float64(time.Since(tA).Microseconds()) / 1000.0
		dAlloc = append(dAlloc, aMS)

		seed := uint32(0xC7C70000 + cycle)
		pc := spirv.FillU32PushConst{DstAddr: segs[3].BDA, Seed: seed, Count: 1024}
		_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
		ctx.CmdBindDispatch(cb, fillPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 16, 1, 1)
		ctx.CmdBarrierCompute(cb)
		ctx.CmdCopyBuffer(cb, segs[3], 0, readback, 0, 4096)
		_ = ctx.EndCmd(cb)
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			return err
		}
		for i := uint32(0); i < 1024; i++ {
			if rbSlice[i] != (i ^ seed) {
				return fmt.Errorf("discrete verify mismatch")
			}
		}
		mBud, mSys := getVRAM()
		tF := time.Now()
		for i := numSegs - 1; i >= 0; i-- {
			ctx.DestroyBuffer(segs[i])
		}
		fMS := float64(time.Since(tF).Microseconds()) / 1000.0
		dFree = append(dFree, fMS)
		aBud, aSys := getVRAM()
		fmt.Printf("    Cycle %d: alloc(2GiB)=%5.2f ms (bud=%+.0f, sys=%+.0f MiB) | free=%5.2f ms (res bud=%+.0f, sys=%+.0f MiB)\n",
			cycle, aMS, mBud-baseBud, mSys-baseSys, fMS, aBud-baseBud, aSys-baseSys)
	}
	_ = ctx.DeviceWaitIdle()
	time.Sleep(100 * time.Millisecond)
	dBud, dSys := getVRAM()
	fmt.Printf("    Summary [Discrete 512 MiB BDA]: median alloc=%.2f ms, median free=%.2f ms | after 100ms settle: bud=%+.0f MiB, sys=%+.0f MiB\n\n",
		median(dAlloc), median(dFree), dBud-baseBud, dSys-baseSys)
	return nil
}

// Probe 3E: Deep dive into PCIe H2D/D2H bandwidth & GDDR6 VRAM bandwidth
func runProbe3E(ctx *vk.Context) error {
	fmt.Println("--- Probe 3E: PCIe H2D/D2H & GDDR6 Bandwidth Deep Dive (512 MiB) ---")
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cb, _ := ctx.AllocCommandBuffer(pool)
	qp, _ := ctx.CreateTimestampPool(2)
	defer ctx.DestroyQueryPool(qp)

	copyPipe, err := ctx.CreateComputePipeline(spirv.CopyVec4Shader(256), uint32(unsafe.Sizeof(spirv.CopyVec4PushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(copyPipe)

	vramA, err := ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(vramA)
	vramB, err := ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(vramB)

	rebarBuf, err := ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(rebarBuf)
	rebarPtr, _ := ctx.MapBuffer(rebarBuf)

	gttWC, err := ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, vk.MemPropHostCached|vk.MemPropDeviceLocal)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(gttWC)
	gttWCPtr, _ := ctx.MapBuffer(gttWC)
	parallelTouch(unsafe.Slice((*byte)(gttWCPtr), segSize), 12)

	gttCached, err := ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, vk.MemPropDeviceLocal)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(gttCached)
	gttCPtr, _ := ctx.MapBuffer(gttCached)
	parallelTouch(unsafe.Slice((*byte)(gttCPtr), segSize), 12)

	hostMem, err := mmapAnon(segSize, true)
	if err != nil {
		return err
	}
	defer syscall.Munmap(hostMem)
	parallelTouch(hostMem, 12)
	extHost, err := ctx.CreateHostImportedBuffer(unsafe.Pointer(&hostMem[0]), segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(extHost)

	benchCmdCopy := func(src, dst *vk.Buffer) float64 {
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdCopyBuffer(cb, src, 0, dst, 0, segSize)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(1, cb)
		var gbps []float64
		for i := 0; i < 5; i++ {
			_ = ctx.SubmitAndWait(1, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			sec := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e9
			gbps = append(gbps, (float64(segSize)/1e9)/sec)
		}
		return median(gbps)
	}

	benchShaderCopy := func(src, dst *vk.Buffer, wgs uint32) float64 {
		pc := spirv.CopyVec4PushConst{
			SrcAddr: src.BDA,
			DstAddr: dst.BDA,
			Count:   uint32(segSize / 16),
			Stride:  wgs * 256,
		}
		_ = ctx.BeginCmd(cb, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdBindDispatch(cb, copyPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), wgs, 1, 1)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		_ = ctx.EndCmd(cb)
		_ = ctx.SubmitAndWait(1, cb)
		var gbps []float64
		for i := 0; i < 5; i++ {
			_ = ctx.SubmitAndWait(1, cb)
			ts, _ := ctx.GetTimestamps(qp, 0, 2)
			sec := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e9
			gbps = append(gbps, (float64(segSize)/1e9)/sec)
		}
		return median(gbps)
	}

	// VRAM <-> VRAM (effective R+W = 2 * segSize)
	vramCmd := benchCmdCopy(vramA, vramB)
	vramSh := benchShaderCopy(vramA, vramB, 2048)
	fmt.Printf("  VRAM->VRAM (512 MiB): vkCmdCopyBuffer=%.1f GB/s (R+W %.1f GB/s) | BDA Vec4 Shader=%.1f GB/s (R+W %.1f GB/s)\n",
		vramCmd, vramCmd*2, vramSh, vramSh*2)

	fmt.Printf("  H2D (512 MiB) [memType=%d GTT WC]:       vkCmdCopy=%.2f GB/s | BDA Shader(256 WG)=%.2f GB/s | BDA Shader(2048 WG)=%.2f GB/s\n",
		gttWC.MemTypeIdx, benchCmdCopy(gttWC, vramA), benchShaderCopy(gttWC, vramA, 256), benchShaderCopy(gttWC, vramA, 2048))
	fmt.Printf("  H2D (512 MiB) [memType=%d GTT Cached]:   vkCmdCopy=%.2f GB/s | BDA Shader(256 WG)=%.2f GB/s | BDA Shader(2048 WG)=%.2f GB/s\n",
		gttCached.MemTypeIdx, benchCmdCopy(gttCached, vramA), benchShaderCopy(gttCached, vramA, 256), benchShaderCopy(gttCached, vramA, 2048))
	fmt.Printf("  H2D (512 MiB) [memType=%d ExtHost THP]:  vkCmdCopy=%.2f GB/s | BDA Shader(256 WG)=%.2f GB/s | BDA Shader(2048 WG)=%.2f GB/s\n",
		extHost.MemTypeIdx, benchCmdCopy(extHost, vramA), benchShaderCopy(extHost, vramA, 256), benchShaderCopy(extHost, vramA, 2048))

	fmt.Printf("  D2H (512 MiB) [memType=%d GTT WC]:       vkCmdCopy=%.2f GB/s | BDA Shader(256 WG)=%.2f GB/s | BDA Shader(2048 WG)=%.2f GB/s\n",
		gttWC.MemTypeIdx, benchCmdCopy(vramA, gttWC), benchShaderCopy(vramA, gttWC, 256), benchShaderCopy(vramA, gttWC, 2048))
	fmt.Printf("  D2H (512 MiB) [memType=%d GTT Cached]:   vkCmdCopy=%.2f GB/s | BDA Shader(256 WG)=%.2f GB/s | BDA Shader(2048 WG)=%.2f GB/s\n",
		gttCached.MemTypeIdx, benchCmdCopy(vramA, gttCached), benchShaderCopy(vramA, gttCached, 256), benchShaderCopy(vramA, gttCached, 2048))
	fmt.Printf("  D2H (512 MiB) [memType=%d ExtHost THP]:  vkCmdCopy=%.2f GB/s | BDA Shader(256 WG)=%.2f GB/s | BDA Shader(2048 WG)=%.2f GB/s\n",
		extHost.MemTypeIdx, benchCmdCopy(vramA, extHost), benchShaderCopy(vramA, extHost, 256), benchShaderCopy(vramA, extHost, 2048))

	// CPU multi-thread memcpy to ReBAR
	rebarSlice := unsafe.Slice((*byte)(rebarPtr), segSize)
	for _, threads := range []int{1, 4, 12} {
		var gbps []float64
		for r := 0; r < 5; r++ {
			t0 := time.Now()
			var wg sync.WaitGroup
			chunk := segSize / threads
			for t := 0; t < threads; t++ {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					s := idx * chunk
					copy(rebarSlice[s:s+chunk], hostMem[s:s+chunk])
				}(t)
			}
			wg.Wait()
			gbps = append(gbps, (float64(segSize)/1e9)/time.Since(t0).Seconds())
		}
		fmt.Printf("  CPU %2d-thread memcpy -> ReBAR (memType=%d): %.2f GB/s\n", threads, rebarBuf.MemTypeIdx, median(gbps))
	}
	fmt.Println()
	return nil
}

// Probe 3: VK_EXT_external_memory_host & memoryTypes[5] bandwidth + GTT pin ceiling + bounce D2H
func runProbe3(ctx *vk.Context, maxPinGiB int) error {
	fmt.Println("--- Probe 3: External Host Memory, GTT Bandwidth, Bounce Spill & Pin Ceiling ---")
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		return err
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		return err
	}
	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		return err
	}
	defer ctx.DestroyQueryPool(qp)

	vramBuf, err := ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		vramBuf, err = ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage, vk.MemPropDeviceLocal, 0)
		if err != nil {
			return err
		}
	}
	defer ctx.DestroyBuffer(vramBuf)

	benchCopy := func(src, dst *vk.Buffer, sz uint64, qIdx uint32) (float64, error) {
		if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
			return 0, err
		}
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		ctx.CmdCopyBuffer(cb, src, 0, dst, 0, sz)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		if err := ctx.EndCmd(cb); err != nil {
			return 0, err
		}
		if err := ctx.SubmitAndWait(qIdx, cb); err != nil {
			return 0, err
		}
		var gbps []float64
		for i := 0; i < 5; i++ {
			if err := ctx.SubmitAndWait(qIdx, cb); err != nil {
				return 0, err
			}
			ts, err := ctx.GetTimestamps(qp, 0, 2)
			if err != nil {
				return 0, err
			}
			sec := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e9
			gbps = append(gbps, (float64(sz)/1e9)/sec)
		}
		return median(gbps), nil
	}

	// 3A: mmap(MADV_HUGEPAGE) + 12-thread touch + VK_EXT_external_memory_host
	t0 := time.Now()
	hostSlice, err := mmapAnon(segSize, true)
	if err != nil {
		return err
	}
	parallelTouch(hostSlice, 12)
	touchMS := float64(time.Since(t0).Microseconds()) / 1000.0

	tImp := time.Now()
	extBuf, err := ctx.CreateHostImportedBuffer(unsafe.Pointer(&hostSlice[0]), segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage)
	if err != nil {
		_ = syscall.Munmap(hostSlice)
		return err
	}
	impMS := float64(time.Since(tImp).Microseconds()) / 1000.0

	h2dExt, err := benchCopy(extBuf, vramBuf, segSize, 1)
	if err != nil {
		return err
	}
	d2hExt, err := benchCopy(vramBuf, extBuf, segSize, 1)
	if err != nil {
		return err
	}

	tFree := time.Now()
	ctx.DestroyBuffer(extBuf)
	_ = syscall.Munmap(hostSlice)
	freeMS := float64(time.Since(tFree).Microseconds()) / 1000.0
	fmt.Printf("  3A [VK_EXT_external_memory_host 512 MiB THP]: touch(12t)=%.1f ms, import=%.2f ms (memType=%d), H2D=%.2f GB/s, D2H=%.2f GB/s, free+munmap=%.2f ms\n",
		touchMS, impMS, extBuf.MemTypeIdx, h2dExt, d2hExt, freeMS)

	// 3B: Native memoryTypes[5] (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED)
	tGTT := time.Now()
	gttBuf, err := ctx.CreateBuffer(segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return err
	}
	gttPtr, err := ctx.MapBuffer(gttBuf)
	if err != nil {
		ctx.DestroyBuffer(gttBuf)
		return err
	}
	parallelTouch(unsafe.Slice((*byte)(gttPtr), segSize), 12)
	gttAllocMS := float64(time.Since(tGTT).Microseconds()) / 1000.0

	h2dGTT, err := benchCopy(gttBuf, vramBuf, segSize, 1)
	if err != nil {
		ctx.DestroyBuffer(gttBuf)
		return err
	}
	d2hGTT, err := benchCopy(vramBuf, gttBuf, segSize, 1)
	if err != nil {
		ctx.DestroyBuffer(gttBuf)
		return err
	}
	tGTTFree := time.Now()
	ctx.DestroyBuffer(gttBuf)
	gttFreeMS := float64(time.Since(tGTTFree).Microseconds()) / 1000.0
	fmt.Printf("  3B [Native HOST_CACHED GTT 512 MiB, memType=%d]: alloc+touch=%.1f ms, H2D=%.2f GB/s, D2H=%.2f GB/s, free=%.2f ms\n",
		gttBuf.MemTypeIdx, gttAllocMS, h2dGTT, d2hGTT, gttFreeMS)

	// 3C: Unpinned 4 KiB mmap + 16 MiB pinned bounce buffer D2H (2 GiB total spill simulation)
	const bounceSz = 16 * 1024 * 1024
	const spillTotal = 2 * 1024 * 1024 * 1024
	bounceBuf, err := ctx.CreateBuffer(bounceSz, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(bounceBuf)
	bPtr, err := ctx.MapBuffer(bounceBuf)
	if err != nil {
		return err
	}
	bounceSlice := unsafe.Slice((*byte)(bPtr), bounceSz)

	spillSlice, err := mmapAnon(spillTotal, false)
	if err != nil {
		return err
	}
	tSpill := time.Now()
	chunks := spillTotal / bounceSz
	for c := 0; c < chunks; c++ {
		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			_ = syscall.Munmap(spillSlice)
			return err
		}
		ctx.CmdCopyBuffer(cb, vramBuf, uint64((c*bounceSz)%segSize), bounceBuf, 0, bounceSz)
		if err := ctx.EndCmd(cb); err != nil {
			_ = syscall.Munmap(spillSlice)
			return err
		}
		if err := ctx.SubmitAndWait(1, cb); err != nil {
			_ = syscall.Munmap(spillSlice)
			return err
		}
		copy(spillSlice[c*bounceSz:(c+1)*bounceSz], bounceSlice)
	}
	spillSec := time.Since(tSpill).Seconds()
	tSpillFree := time.Now()
	_ = syscall.Munmap(spillSlice)
	spillFreeMS := float64(time.Since(tSpillFree).Microseconds()) / 1000.0
	fmt.Printf("  3C [Unpinned 4KiB Spill + 16MiB Bounce D2H 2 GiB]: %.2f s -> %.2f GB/s, munmap(2GiB)=%.2f ms\n",
		spillSec, (float64(spillTotal)/1e9)/spillSec, spillFreeMS)

	// 3D: GTT / Host-Import Pin Ceiling Probe (512 MiB increments, safe MemAvailable >= 8 GiB stop)
	fmt.Printf("  3D [GTT Host-Import Pin Ceiling Probe, up to %d GiB, safety floor MemAvailable >= 8192 MiB]:\n", maxPinGiB)
	type importedSeg struct {
		mem []byte
		buf *vk.Buffer
	}
	var segs []importedSeg
	defer func() {
		tRel := time.Now()
		for i := len(segs) - 1; i >= 0; i-- {
			ctx.DestroyBuffer(segs[i].buf)
			_ = syscall.Munmap(segs[i].mem)
		}
		if len(segs) > 0 {
			fmt.Printf("     Released %d segments (%.1f GiB) in %.1f ms; MemAvailable now %.0f MiB\n\n",
				len(segs), float64(len(segs))*0.5, float64(time.Since(tRel).Microseconds())/1000.0, readMemAvailableMiB())
		}
	}()

	maxSegs := maxPinGiB * 2
	for i := 0; i < maxSegs; i++ {
		avail := readMemAvailableMiB()
		if avail < 8192 {
			fmt.Printf("     Stopped safely at %.1f GiB imported (MemAvailable=%.0f MiB < 8192 MiB floor)\n", float64(i)*0.5, avail)
			break
		}
		sl, err := mmapAnon(segSize, true)
		if err != nil {
			fmt.Printf("     mmap failed at %.1f GiB: %v\n", float64(i)*0.5, err)
			break
		}
		parallelTouch(sl, 12)
		tI := time.Now()
		eb, err := ctx.CreateHostImportedBuffer(unsafe.Pointer(&sl[0]), segSize, vk.BufUsageTransferSrc|vk.BufUsageTransferDst)
		impMs := float64(time.Since(tI).Microseconds()) / 1000.0
		if err != nil {
			_ = syscall.Munmap(sl)
			fmt.Printf("     IMPORT CEILING HIT at %.1f GiB (seg %d): err=%v (took %.1f ms, MemAvail=%.0f MiB)\n",
				float64(i)*0.5, i, err, impMs, readMemAvailableMiB())
			break
		}
		segs = append(segs, importedSeg{mem: sl, buf: eb})

		// Every 4 GiB (8 segments) or if import took > 50 ms, log and test a 64 MiB D2H copy
		if (i+1)%8 == 0 || impMs > 50.0 {
			const testSz = 64 * 1024 * 1024
			tC := time.Now()
			_ = ctx.BeginCmd(cb, vk.CmdUsageOneTime)
			ctx.CmdCopyBuffer(cb, vramBuf, 0, eb, 0, testSz)
			_ = ctx.EndCmd(cb)
			cErr := ctx.SubmitAndWait(1, cb)
			cMs := float64(time.Since(tC).Microseconds()) / 1000.0
			cGBs := (float64(testSz) / 1e9) / (cMs / 1e3)
			budgets, _ := ctx.QueryMemoryBudget()
			gttUsedGiB := 0.0
			if len(budgets) > 0 {
				gttUsedGiB = float64(budgets[0].Usage) / (1 << 30)
			}
			fmt.Printf("     %5.1f GiB imported: import=%6.2f ms, 64MiB D2H=%6.2f ms (%5.1f GB/s, err=%v), GTT usage=%.1f GiB, MemAvail=%.0f MiB\n",
				float64(i+1)*0.5, impMs, cMs, cGBs, cErr, gttUsedGiB, readMemAvailableMiB())
			if cErr != nil || cMs > 500.0 {
				fmt.Printf("     Detected TTM/GTT stall or error at %.1f GiB; stopping ceiling probe.\n", float64(i+1)*0.5)
				break
			}
		}
	}
	return nil
}

// Probe 4: Async Compute (Q0) + Transfer (Q1/Q2/Q3) Overlap
func runProbe4(ctx *vk.Context) error {
	fmt.Println("--- Probe 4: Async Compute (Q0) + H2D Transfer (Q1..Q3) Overlap ---")
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		return err
	}
	defer ctx.DestroyCommandPool(pool)

	cbComp, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		return err
	}
	cbXfer, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		return err
	}
	qpComp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		return err
	}
	defer ctx.DestroyQueryPool(qpComp)
	qpXfer, err := ctx.CreateTimestampPool(2)
	if err != nil {
		return err
	}
	defer ctx.DestroyQueryPool(qpXfer)

	// Heavy FP8 CoopMat compute workload (~150 ms)
	const workgroups = uint32(4096)
	const iters = uint32(32768)
	code, err := spirv.CoopMatBenchShader(spirv.CoopFP8E4M3toFP32, 128)
	if err != nil {
		return err
	}
	pipe, err := ctx.CreateComputePipeline(code, uint32(unsafe.Sizeof(spirv.CoopMatBenchPushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(pipe)

	bufA, _ := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	defer ctx.DestroyBuffer(bufA)
	bufB, _ := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	defer ctx.DestroyBuffer(bufB)
	bufC, _ := ctx.CreateBuffer(uint64(workgroups)*256*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bufC)
	pA, _ := ctx.MapBuffer(bufA)
	pB, _ := ctx.MapBuffer(bufB)
	for i := 0; i < 512; i++ {
		unsafe.Slice((*byte)(pA), 4096)[i] = 0x30
		unsafe.Slice((*byte)(pB), 4096)[i] = 0x30
	}

	pc := spirv.CoopMatBenchPushConst{AddrA: bufA.BDA, AddrB: bufB.BDA, AddrC: bufC.BDA, Iters: iters}
	if err := ctx.BeginCmd(cbComp, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	ctx.CmdResetQueries(cbComp, qpComp, 0, 2)
	ctx.CmdWriteTimestamp(cbComp, vk.StageTopOfPipe, qpComp, 0)
	ctx.CmdBindDispatch(cbComp, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), workgroups, 1, 1)
	ctx.CmdWriteTimestamp(cbComp, vk.StageBottomOfPipe, qpComp, 1)
	if err := ctx.EndCmd(cbComp); err != nil {
		return err
	}

	// Transfer buffers: 128 x 32 MiB = 4 GiB H2D
	const chunkSz = uint64(32 << 20)
	const numChunks = 128
	const ringSlots = 8
	hostMem, err := mmapAnon(int(chunkSz*ringSlots), true)
	if err != nil {
		return err
	}
	defer syscall.Munmap(hostMem)
	parallelTouch(hostMem, 12)
	srcBuf, err := ctx.CreateHostImportedBuffer(unsafe.Pointer(&hostMem[0]), chunkSz*ringSlots, vk.BufUsageTransferSrc)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(srcBuf)
	dstBuf, err := ctx.CreateBuffer(chunkSz*ringSlots, vk.BufUsageTransferDst, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		dstBuf, err = ctx.CreateBuffer(chunkSz*ringSlots, vk.BufUsageTransferDst, vk.MemPropDeviceLocal, 0)
		if err != nil {
			return err
		}
	}
	defer ctx.DestroyBuffer(dstBuf)

	if err := ctx.BeginCmd(cbXfer, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	ctx.CmdResetQueries(cbXfer, qpXfer, 0, 2)
	ctx.CmdWriteTimestamp(cbXfer, vk.StageTopOfPipe, qpXfer, 0)
	for i := 0; i < numChunks; i++ {
		off := uint64(i%ringSlots) * chunkSz
		ctx.CmdCopyBuffer(cbXfer, srcBuf, off, dstBuf, off, chunkSz)
	}
	ctx.CmdWriteTimestamp(cbXfer, vk.StageBottomOfPipe, qpXfer, 1)
	if err := ctx.EndCmd(cbXfer); err != nil {
		return err
	}

	// Warmup
	_ = ctx.SubmitAndWait(0, cbComp)
	_ = ctx.SubmitAndWait(1, cbXfer)

	// Standalone Compute on Q0
	if err := ctx.SubmitAndWait(0, cbComp); err != nil {
		return err
	}
	tsC, _ := ctx.GetTimestamps(qpComp, 0, 2)
	soloCompMS := float64(tsC[1]-tsC[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6

	// Standalone H2D on Q1
	if err := ctx.SubmitAndWait(1, cbXfer); err != nil {
		return err
	}
	tsX, _ := ctx.GetTimestamps(qpXfer, 0, 2)
	soloXferMS := float64(tsX[1]-tsX[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
	totalBytes := float64(chunkSz * numChunks)
	fmt.Printf("  Standalone Compute (Q0): %.2f ms\n", soloCompMS)
	fmt.Printf("  Standalone H2D 4GiB (Q1): %.2f ms (%.2f GB/s)\n", soloXferMS, (totalBytes/1e9)/(soloXferMS/1e3))

	semComp, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		return err
	}
	defer ctx.DestroySemaphore(semComp)
	semXfer, err := ctx.CreateTimelineSemaphore(0)
	if err != nil {
		return err
	}
	defer ctx.DestroySemaphore(semXfer)

	for xferQ := uint32(1); xferQ < ctx.Info.QueueCount; xferQ++ {
		sigVal := uint64(xferQ)
		tWall := time.Now()
		if err := ctx.SubmitTimeline(0, cbComp, nil, 0, 0, semComp, sigVal, vk.StageAllCommands); err != nil {
			return err
		}
		if err := ctx.SubmitTimeline(xferQ, cbXfer, nil, 0, 0, semXfer, sigVal, vk.StageAllCommands); err != nil {
			return err
		}
		if err := ctx.WaitTimeline(semComp, sigVal, math.MaxUint64); err != nil {
			return err
		}
		if err := ctx.WaitTimeline(semXfer, sigVal, math.MaxUint64); err != nil {
			return err
		}
		wallMS := float64(time.Since(tWall).Microseconds()) / 1000.0
		tsC, _ = ctx.GetTimestamps(qpComp, 0, 2)
		tsX, _ = ctx.GetTimestamps(qpXfer, 0, 2)
		compMS := float64(tsC[1]-tsC[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		xferMS := float64(tsX[1]-tsX[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		xferGBs := (totalBytes / 1e9) / (xferMS / 1e3)
		// Compute overlap window from raw GPU timestamps
		ovStart := tsC[0]
		if tsX[0] > ovStart {
			ovStart = tsX[0]
		}
		ovEnd := tsC[1]
		if tsX[1] < ovEnd {
			ovEnd = tsX[1]
		}
		ovMS := 0.0
		if ovEnd > ovStart {
			ovMS = float64(ovEnd-ovStart) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		}
		fmt.Printf("  Concurrent Q0(Compute) + Q%d(H2D 4GiB): wall=%.2f ms (serial=%.2f ms) | Compute=%.2f ms (%+.1f%%) | H2D=%.2f ms (%.2f GB/s) | GPU overlap=%.2f ms\n",
			xferQ, wallMS, soloCompMS+soloXferMS, compMS, 100.0*(compMS-soloCompMS)/soloCompMS, xferMS, xferGBs, ovMS)
	}
	fmt.Println()
	return nil
}

// Probe 4B: Concurrent CoopMat Compute (Q0) + BDA Vec4 H2D Shader (Q1) at various WG counts
func runProbe4B(ctx *vk.Context) error {
	fmt.Println("--- Probe 4B: Concurrent Compute (Q0) + BDA Vec4 H2D 4GiB (Q1) ---")
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cbComp, _ := ctx.AllocCommandBuffer(pool)
	cbXfer, _ := ctx.AllocCommandBuffer(pool)
	qpComp, _ := ctx.CreateTimestampPool(2)
	defer ctx.DestroyQueryPool(qpComp)
	qpXfer, _ := ctx.CreateTimestampPool(2)
	defer ctx.DestroyQueryPool(qpXfer)

	// Heavy FP8 CoopMat compute (~150 ms)
	const workgroups = uint32(4096)
	const iters = uint32(98304)
	compCode, err := spirv.CoopMatBenchShader(spirv.CoopFP8E4M3toFP32, 128)
	if err != nil {
		return err
	}
	compPipe, err := ctx.CreateComputePipeline(compCode, uint32(unsafe.Sizeof(spirv.CoopMatBenchPushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(compPipe)

	copyPipe, err := ctx.CreateComputePipeline(spirv.CopyVec4Shader(256), uint32(unsafe.Sizeof(spirv.CopyVec4PushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(copyPipe)

	bufA, _ := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	defer ctx.DestroyBuffer(bufA)
	bufB, _ := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	defer ctx.DestroyBuffer(bufB)
	bufC, _ := ctx.CreateBuffer(uint64(workgroups)*256*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bufC)
	pA, _ := ctx.MapBuffer(bufA)
	pB, _ := ctx.MapBuffer(bufB)
	for i := 0; i < 512; i++ {
		unsafe.Slice((*byte)(pA), 4096)[i] = 0x30
		unsafe.Slice((*byte)(pB), 4096)[i] = 0x30
	}

	pcComp := spirv.CoopMatBenchPushConst{AddrA: bufA.BDA, AddrB: bufB.BDA, AddrC: bufC.BDA, Iters: iters}
	_ = ctx.BeginCmd(cbComp, vk.CmdUsageSimultaneous)
	ctx.CmdResetQueries(cbComp, qpComp, 0, 2)
	ctx.CmdWriteTimestamp(cbComp, vk.StageTopOfPipe, qpComp, 0)
	ctx.CmdBindDispatch(cbComp, compPipe, unsafe.Pointer(&pcComp), uint32(unsafe.Sizeof(pcComp)), workgroups, 1, 1)
	ctx.CmdWriteTimestamp(cbComp, vk.StageBottomOfPipe, qpComp, 1)
	_ = ctx.EndCmd(cbComp)

	const chunkSz = uint64(32 << 20)
	const numChunks = 128
	const ringSlots = 8
	hostMem, err := mmapAnon(int(chunkSz*ringSlots), true)
	if err != nil {
		return err
	}
	defer syscall.Munmap(hostMem)
	parallelTouch(hostMem, 12)
	srcBuf, err := ctx.CreateHostImportedBuffer(unsafe.Pointer(&hostMem[0]), chunkSz*ringSlots, vk.BufUsageTransferSrc|vk.BufUsageStorage|vk.BufUsageBDA)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(srcBuf)
	dstBuf, err := ctx.CreateBuffer(chunkSz*ringSlots, vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, vk.MemPropHostVisible)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(dstBuf)

	_ = ctx.SubmitAndWait(0, cbComp)
	_ = ctx.SubmitAndWait(0, cbComp)
	tsC, _ := ctx.GetTimestamps(qpComp, 0, 2)
	soloCompMS := float64(tsC[1]-tsC[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
	fmt.Printf("  Standalone Compute (Q0): %.2f ms\n", soloCompMS)

	semComp, _ := ctx.CreateTimelineSemaphore(0)
	defer ctx.DestroySemaphore(semComp)
	semXfer, _ := ctx.CreateTimelineSemaphore(0)
	defer ctx.DestroySemaphore(semXfer)
	totalBytes := float64(chunkSz * numChunks)

	for idx, wgs := range []uint32{8, 16, 32, 64, 256} {
		_ = ctx.BeginCmd(cbXfer, vk.CmdUsageSimultaneous)
		ctx.CmdResetQueries(cbXfer, qpXfer, 0, 2)
		ctx.CmdWriteTimestamp(cbXfer, vk.StageTopOfPipe, qpXfer, 0)
		for i := 0; i < numChunks; i++ {
			off := uint64(i%ringSlots) * chunkSz
			pcCopy := spirv.CopyVec4PushConst{
				SrcAddr: srcBuf.BDA + off,
				DstAddr: dstBuf.BDA + off,
				Count:   uint32(chunkSz / 16),
				Stride:  wgs * 256,
			}
			ctx.CmdBindDispatch(cbXfer, copyPipe, unsafe.Pointer(&pcCopy), uint32(unsafe.Sizeof(pcCopy)), wgs, 1, 1)
		}
		ctx.CmdWriteTimestamp(cbXfer, vk.StageBottomOfPipe, qpXfer, 1)
		_ = ctx.EndCmd(cbXfer)

		_ = ctx.SubmitAndWait(1, cbXfer)
		tsX, _ := ctx.GetTimestamps(qpXfer, 0, 2)
		soloXferMS := float64(tsX[1]-tsX[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6

		sigVal := uint64(idx + 1)
		tWall := time.Now()
		_ = ctx.SubmitTimeline(0, cbComp, nil, 0, 0, semComp, sigVal, vk.StageAllCommands)
		_ = ctx.SubmitTimeline(1, cbXfer, nil, 0, 0, semXfer, sigVal, vk.StageAllCommands)
		_ = ctx.WaitTimeline(semComp, sigVal, math.MaxUint64)
		_ = ctx.WaitTimeline(semXfer, sigVal, math.MaxUint64)
		wallMS := float64(time.Since(tWall).Microseconds()) / 1000.0
		tsC, _ = ctx.GetTimestamps(qpComp, 0, 2)
		tsX, _ = ctx.GetTimestamps(qpXfer, 0, 2)
		compMS := float64(tsC[1]-tsC[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		xferMS := float64(tsX[1]-tsX[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		ovStart := tsC[0]
		if tsX[0] > ovStart {
			ovStart = tsX[0]
		}
		ovEnd := tsC[1]
		if tsX[1] < ovEnd {
			ovEnd = tsX[1]
		}
		ovMS := 0.0
		if ovEnd > ovStart {
			ovMS = float64(ovEnd-ovStart) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		}
		fmt.Printf("  [H2D WGs=%3d] Solo H2D=%.1f ms (%5.2f GB/s) | Concurrent wall=%.1f ms (serial=%.1f ms) | Comp=%.1f ms (%+5.1f%%) | H2D=%.1f ms (%5.2f GB/s) | overlap=%.1f ms\n",
			wgs, soloXferMS, (totalBytes/1e9)/(soloXferMS/1e3),
			wallMS, soloCompMS+soloXferMS,
			compMS, 100.0*(compMS-soloCompMS)/soloCompMS,
			xferMS, (totalBytes/1e9)/(xferMS/1e3), ovMS)
	}
	fmt.Println()
	return nil
}

// Probe 4C: True hardware overlap — GPU FP8 CoopMat Compute (Q0) + CPU multi-thread H2D into ReBAR VRAM!
func runProbe4C(ctx *vk.Context) error {
	fmt.Println("--- Probe 4C: Concurrent GPU Compute (Q0) + CPU->ReBAR VRAM H2D (4 GiB) ---")
	pool, _ := ctx.CreateCommandPool()
	defer ctx.DestroyCommandPool(pool)
	cbComp, _ := ctx.AllocCommandBuffer(pool)
	qpComp, _ := ctx.CreateTimestampPool(2)
	defer ctx.DestroyQueryPool(qpComp)

	const workgroups = uint32(4096)
	const iters = uint32(98304)
	compCode, err := spirv.CoopMatBenchShader(spirv.CoopFP8E4M3toFP32, 128)
	if err != nil {
		return err
	}
	compPipe, err := ctx.CreateComputePipeline(compCode, uint32(unsafe.Sizeof(spirv.CoopMatBenchPushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(compPipe)

	bufA, _ := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	defer ctx.DestroyBuffer(bufA)
	bufB, _ := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	defer ctx.DestroyBuffer(bufB)
	bufC, _ := ctx.CreateBuffer(uint64(workgroups)*256*4, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	defer ctx.DestroyBuffer(bufC)
	pA, _ := ctx.MapBuffer(bufA)
	pB, _ := ctx.MapBuffer(bufB)
	for i := 0; i < 512; i++ {
		unsafe.Slice((*byte)(pA), 4096)[i] = 0x30
		unsafe.Slice((*byte)(pB), 4096)[i] = 0x30
	}

	pcComp := spirv.CoopMatBenchPushConst{AddrA: bufA.BDA, AddrB: bufB.BDA, AddrC: bufC.BDA, Iters: iters}
	_ = ctx.BeginCmd(cbComp, vk.CmdUsageSimultaneous)
	ctx.CmdResetQueries(cbComp, qpComp, 0, 2)
	ctx.CmdWriteTimestamp(cbComp, vk.StageTopOfPipe, qpComp, 0)
	ctx.CmdBindDispatch(cbComp, compPipe, unsafe.Pointer(&pcComp), uint32(unsafe.Sizeof(pcComp)), workgroups, 1, 1)
	ctx.CmdWriteTimestamp(cbComp, vk.StageBottomOfPipe, qpComp, 1)
	_ = ctx.EndCmd(cbComp)

	const ringBytes = 256 * 1024 * 1024 // 256 MiB ReBAR ring
	const totalBytes = 4 * 1024 * 1024 * 1024
	const reps = totalBytes / ringBytes

	hostMem, err := mmapAnon(ringBytes, true)
	if err != nil {
		return err
	}
	defer syscall.Munmap(hostMem)
	parallelTouch(hostMem, 12)

	rebarBuf, err := ctx.CreateBuffer(ringBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal|vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(rebarBuf)
	rebarPtr, err := ctx.MapBuffer(rebarBuf)
	if err != nil {
		return err
	}
	rebarSlice := unsafe.Slice((*byte)(rebarPtr), ringBytes)

	// Warmup GPU
	_ = ctx.SubmitAndWait(0, cbComp)
	_ = ctx.SubmitAndWait(0, cbComp)
	tsC, _ := ctx.GetTimestamps(qpComp, 0, 2)
	soloCompMS := float64(tsC[1]-tsC[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6

	runRebarH2D := func(threads int) float64 {
		t0 := time.Now()
		chunk := ringBytes / threads
		for r := 0; r < reps; r++ {
			var wg sync.WaitGroup
			for t := 0; t < threads; t++ {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					s := idx * chunk
					copy(rebarSlice[s:s+chunk], hostMem[s:s+chunk])
				}(t)
			}
			wg.Wait()
		}
		return float64(time.Since(t0).Microseconds()) / 1000.0
	}

	_ = runRebarH2D(8) // warmup
	soloH2DMS := runRebarH2D(8)
	fmt.Printf("  Standalone Compute (Q0): %.2f ms\n", soloCompMS)
	fmt.Printf("  Standalone CPU->ReBAR 4GiB (8t): %.2f ms (%.2f GB/s)\n", soloH2DMS, (float64(totalBytes)/1e9)/(soloH2DMS/1e3))

	semComp, _ := ctx.CreateTimelineSemaphore(0)
	defer ctx.DestroySemaphore(semComp)

	for idx, threads := range []int{4, 8, 12} {
		sigVal := uint64(idx + 1)
		tWall := time.Now()
		_ = ctx.SubmitTimeline(0, cbComp, nil, 0, 0, semComp, sigVal, vk.StageAllCommands)
		h2dMS := runRebarH2D(threads)
		_ = ctx.WaitTimeline(semComp, sigVal, math.MaxUint64)
		wallMS := float64(time.Since(tWall).Microseconds()) / 1000.0
		tsC, _ = ctx.GetTimestamps(qpComp, 0, 2)
		compMS := float64(tsC[1]-tsC[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e6
		fmt.Printf("  Concurrent Q0(Compute) + CPU(%2dt)->ReBAR 4GiB: wall=%6.1f ms (serial=%6.1f ms, saved=%5.1f ms!) | Comp=%6.1f ms (%+5.1f%%) | H2D=%6.1f ms (%5.2f GB/s)\n",
			threads, wallMS, soloCompMS+soloH2DMS, (soloCompMS+soloH2DMS)-wallMS,
			compMS, 100.0*(compMS-soloCompMS)/soloCompMS, h2dMS, (float64(totalBytes)/1e9)/(h2dMS/1e3))
	}
	fmt.Println()
	return nil
}

// Probe 5: Pre-recorded VkCommandBuffer dispatch-to-dispatch gap
func runProbe5(ctx *vk.Context) error {
	fmt.Println("--- Probe 5: Pre-recorded VkCommandBuffer Dispatch-to-Dispatch Gap (1,000 Dispatches) ---")
	const numDispatches = 1000
	const warmups = 5
	const runs = 30

	noopPipe, err := ctx.CreateComputePipeline(spirv.NoopComputeShader(32), 0, 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(noopPipe)

	fillPipe, err := ctx.CreateComputePipeline(spirv.FillU32Shader(32), uint32(unsafe.Sizeof(spirv.FillU32PushConst{})), 32)
	if err != nil {
		return err
	}
	defer ctx.DestroyComputePipeline(fillPipe)

	smallBuf, err := ctx.CreateBuffer(4096, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return err
	}
	defer ctx.DestroyBuffer(smallBuf)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		return err
	}
	defer ctx.DestroyCommandPool(pool)
	qp, err := ctx.CreateTimestampPool(2)
	if err != nil {
		return err
	}
	defer ctx.DestroyQueryPool(qp)

	measureCB := func(name string, record func(cb *vk.CommandBuffer)) error {
		cb, err := ctx.AllocCommandBuffer(pool)
		if err != nil {
			return err
		}
		if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
			return err
		}
		ctx.CmdResetQueries(cb, qp, 0, 2)
		ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, qp, 0)
		record(cb)
		ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, qp, 1)
		if err := ctx.EndCmd(cb); err != nil {
			return err
		}
		for w := 0; w < warmups; w++ {
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				return err
			}
		}
		var gpuUS, wallUS []float64
		for r := 0; r < runs; r++ {
			t0 := time.Now()
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				return err
			}
			wUS := float64(time.Since(t0).Nanoseconds()) / 1e3
			ts, err := ctx.GetTimestamps(qp, 0, 2)
			if err != nil {
				return err
			}
			gUS := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNS) / 1e3
			gpuUS = append(gpuUS, gUS)
			wallUS = append(wallUS, wUS)
		}
		medGPU := median(gpuUS)
		medWall := median(wallUS)
		fmt.Printf("  %-42s GPU=%7.1f us (%5.3f us/disp) | Wall=%7.1f us (%5.3f us/disp)\n",
			name, medGPU, medGPU/numDispatches, medWall, medWall/numDispatches)
		return nil
	}

	if err := measureCB("5A: 1000 Noop + Compute MemoryBarrier2", func(cb *vk.CommandBuffer) {
		for i := 0; i < numDispatches; i++ {
			ctx.CmdBindDispatch(cb, noopPipe, nil, 0, 1, 1, 1)
			if i+1 < numDispatches {
				ctx.CmdBarrierCompute(cb)
			}
		}
	}); err != nil {
		return err
	}

	if err := measureCB("5B: 1000 Noop (NO barriers)", func(cb *vk.CommandBuffer) {
		for i := 0; i < numDispatches; i++ {
			ctx.CmdBindDispatch(cb, noopPipe, nil, 0, 1, 1, 1)
		}
	}); err != nil {
		return err
	}

	pc := spirv.FillU32PushConst{DstAddr: smallBuf.BDA, Seed: 0x55AA, Count: 32}
	if err := measureCB("5C: 1000 Small BDA Store(32u) + Barrier2", func(cb *vk.CommandBuffer) {
		for i := 0; i < numDispatches; i++ {
			ctx.CmdBindDispatch(cb, fillPipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
			if i+1 < numDispatches {
				ctx.CmdBarrierCompute(cb)
			}
		}
	}); err != nil {
		return err
	}

	fmt.Println()
	return nil
}
