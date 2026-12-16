package spirv

import (
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/vk"
)

// TestZeroWGDispatchIndirectR9700 verifies on R9700 / Mesa RADV that:
//  1. vkCmdDispatchIndirect with {0, 0, 0} (and {0, 1, 1}) safely executes zero invocations without corrupting memory.
//  2. The per-skipped-step overhead (22 indirect dispatches + 12 compute barriers, mirroring 1 MTP step) is measured.
func TestZeroWGDispatchIndirectR9700(t *testing.T) {
	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)

	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	// Use CopyVec4Shader as a simple compute kernel that writes DstAddr when executed.
	spv := CopyVec4Shader(256)
	validateSPIRV(t, "CopyVec4", spv)
	pipe, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(CopyVec4PushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	srcBuf, err := ctx.CreateBuffer(256, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer src: %v", err)
	}
	defer ctx.DestroyBuffer(srcBuf)
	dstBuf, err := ctx.CreateBuffer(256, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer dst: %v", err)
	}
	defer ctx.DestroyBuffer(dstBuf)
	indBuf, err := ctx.CreateBuffer(256, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer ind: %v", err)
	}
	defer ctx.DestroyBuffer(indBuf)

	pSrc, err := ctx.MapBuffer(srcBuf)
	if err != nil {
		t.Fatalf("MapBuffer src: %v", err)
	}
	pDst, err := ctx.MapBuffer(dstBuf)
	if err != nil {
		t.Fatalf("MapBuffer dst: %v", err)
	}
	pInd, err := ctx.MapBuffer(indBuf)
	if err != nil {
		t.Fatalf("MapBuffer ind: %v", err)
	}
	srcU32 := unsafe.Slice((*uint32)(pSrc), 64)
	dstU32 := unsafe.Slice((*uint32)(pDst), 64)
	indU32 := unsafe.Slice((*uint32)(pInd), 64)

	for i := 0; i < 64; i++ {
		srcU32[i] = 0x12340000 | uint32(i)
		dstU32[i] = 0xDEADBEEF
	}
	// Slot 0: {0, 0, 0}, Slot 1: {0, 1, 1}, Slot 2: {1, 1, 1}
	indU32[0], indU32[1], indU32[2] = 0, 0, 0
	indU32[3], indU32[4], indU32[5] = 0, 1, 1
	indU32[6], indU32[7], indU32[8] = 1, 1, 1

	pc := CopyVec4PushConst{
		SrcAddr: srcBuf.BDA,
		DstAddr: dstBuf.BDA,
		Count:   16,
		Stride:  256,
	}

	// 1. Verify {0, 0, 0} and {0, 1, 1} write nothing.
	for _, tc := range []struct {
		name string
		off  uint64
	}{
		{"zero_0_0_0", 0},
		{"zero_0_1_1", 12},
	} {
		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			t.Fatalf("BeginCmd: %v", err)
		}
		ctx.CmdBindDispatchIndirect(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), indBuf, tc.off, 1, 1, 1)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatalf("EndCmd: %v", err)
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatalf("SubmitAndWait(%s): %v", tc.name, err)
		}
		for i := 0; i < 64; i++ {
			if dstU32[i] != 0xDEADBEEF {
				t.Fatalf("%s modified dst[%d]=0x%08x (want 0xDEADBEEF)", tc.name, i, dstU32[i])
			}
		}
	}

	// 2. Verify {1, 1, 1} writes all 64 u32s (16 vec4s).
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		t.Fatalf("BeginCmd: %v", err)
	}
	ctx.CmdBindDispatchIndirect(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), indBuf, 24, 1, 1, 1)
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatalf("EndCmd: %v", err)
	}
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatalf("SubmitAndWait(1,1,1): %v", err)
	}
	for i := 0; i < 64; i++ {
		if dstU32[i] != srcU32[i] {
			t.Fatalf("active dispatch dst[%d]=0x%08x want 0x%08x", i, dstU32[i], srcU32[i])
		}
	}

	// 3. Benchmark overhead of 1 skipped MTP step (22 indirect dispatches + 12 barriers), repeated N steps in 1 CB.
	const stepsPerCB = 100
	const iters = 20
	for _, tc := range []struct {
		name string
		off  uint64
	}{
		{"0_0_0", 0},
		{"0_1_1", 12},
	} {
		// Record once as SIMULTANEOUS_USE CB (just like cbDraftGPU).
		if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
			t.Fatalf("BeginCmd bench: %v", err)
		}
		for s := 0; s < stepsPerCB; s++ {
			// Mirror MTP step barrier cadence (12 barriers, 22 dispatches):
			// [1] | [1] | [2] | [1] | [1] | [2] | [1] | [3] | [1] | [1] | [1] | [1] | [2] | [1] | [2] | [1]
			groups := []int{1, 1, 2, 1, 1, 2, 1, 3, 1, 1, 1, 1, 2, 1, 1, 1}
			for _, g := range groups {
				for d := 0; d < g; d++ {
					ctx.CmdBindDispatchIndirect(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), indBuf, tc.off, 1, 1, 1)
				}
				ctx.CmdBarrierCompute(cb)
			}
		}
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatalf("EndCmd bench: %v", err)
		}
		// Warmup
		for w := 0; w < 3; w++ {
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatalf("warmup: %v", err)
			}
		}
		t0 := time.Now()
		for it := 0; it < iters; it++ {
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatalf("bench iter: %v", err)
			}
		}
		el := time.Since(t0)
		usPerStep := float64(el.Microseconds()) / float64(iters*stepsPerCB)
		t.Logf("RADV 0-WG Indirect {%s}: %.2f us / skipped MTP step (22 dispatches + 16 barriers; %d steps/CB)",
			tc.name, usPerStep, stepsPerCB)
	}
}

// TestArgmaxTop1Stage2GateR9700 validates ArgmaxTop1ProbStage2GateShader with spirv-val and tests
// multi-step GPU early-stop gating via vkCmdDispatchIndirect across thresholds 0.0..0.99 on R9700.
func TestArgmaxTop1Stage2GateR9700(t *testing.T) {
	spvGate := ArgmaxTop1ProbStage2GateShader()
	validateSPIRV(t, "ArgmaxTop1ProbStage2Gate", spvGate)

	ctx, err := vk.NewContext()
	if err != nil {
		t.Skipf("Vulkan unavailable: %v", err)
	}
	defer ctx.Close()

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	pipeGate, err := ctx.CreateComputePipeline(spvGate, uint32(unsafe.Sizeof(ArgmaxTop1GatePushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(Gate): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeGate)

	spvCopy := CopyVec4Shader(256)
	pipeCopy, err := ctx.CreateComputePipeline(spvCopy, uint32(unsafe.Sizeof(CopyVec4PushConst{})), 32)
	if err != nil {
		t.Fatalf("CreateComputePipeline(Copy): %v", err)
	}
	defer ctx.DestroyComputePipeline(pipeCopy)

	const maxSteps = 5
	partBuf, err := ctx.CreateBuffer(uint64(maxSteps*64*16), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(partBuf)
	pPart, _ := ctx.MapBuffer(partBuf)
	hPartF32 := unsafe.Slice((*float32)(pPart), maxSteps*64*4)
	hPartU32 := unsafe.Slice((*uint32)(pPart), maxSteps*64*4)

	top1Buf, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(top1Buf)
	pTop1, _ := ctx.MapBuffer(top1Buf)
	hTop1U32 := unsafe.Slice((*uint32)(pTop1), 16)
	hTop1F32 := unsafe.Slice((*float32)(pTop1), 16)

	ctrlBuf, err := ctx.CreateBuffer(1024, vk.BufUsageStorage|vk.BufUsageIndirect|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(ctrlBuf)

	cfgBuf, err := ctx.CreateBuffer(1024, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(cfgBuf)
	pCfg, _ := ctx.MapBuffer(cfgBuf)
	hCfgU32 := unsafe.Slice((*uint32)(pCfg), 256)
	hCfgF32 := unsafe.Slice((*float32)(pCfg), 256)

	// Side-effect witness buffer: step s writes srcBuf -> dstBuf[s] via gated indirect CopyVec4!
	srcBuf, err := ctx.CreateBuffer(64, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(srcBuf)
	dstBuf, err := ctx.CreateBuffer(uint64(maxSteps*64), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyBuffer(dstBuf)
	pSrc, _ := ctx.MapBuffer(srcBuf)
	pDst, _ := ctx.MapBuffer(dstBuf)
	srcU32 := unsafe.Slice((*uint32)(pSrc), 16)
	dstU32 := unsafe.Slice((*uint32)(pDst), maxSteps*16)
	for i := range srcU32 {
		srcU32[i] = 0xCAFE0000 | uint32(i)
	}

	// Construct 5 steps with known exact top-1 probabilities:
	// step 0: p = 0.80, step 1: p = 0.50 (cum=0.40), step 2: p = 0.40 (cum=0.16),
	// step 3: p = 0.40 (cum=0.064), step 4: p = 0.90 (cum=0.0576).
	stepProbs := []float32{0.80, 0.50, 0.40, 0.40, 0.90}
	stepToks := []uint32{101, 202, 303, 404, 505}
	for s := 0; s < maxSteps; s++ {
		base := s * 64 * 4
		for w := 0; w < 64; w++ {
			if w == 0 {
				hPartF32[base+w*4+0] = 0.0
				hPartU32[base+w*4+1] = stepToks[s]
				hPartF32[base+w*4+2] = 1.0 / stepProbs[s]
			} else {
				hPartF32[base+w*4+0] = -100.0
				hPartU32[base+w*4+1] = uint32(w)
				hPartF32[base+w*4+2] = 0.0
			}
		}
	}

	// Slot 0 = {1, 1, 1}
	hCfgU32[1] = 1
	hCfgU32[4], hCfgU32[5], hCfgU32[6] = 1, 1, 1

	// Record one reusable 5-step CB (Step 0 direct, Steps 1..4 indirect-gated on ctrlBuf slot 0).
	if err := ctx.BeginCmd(cb, vk.CmdUsageSimultaneous); err != nil {
		t.Fatal(err)
	}
	for s := 0; s < maxSteps; s++ {
		pcCopy := CopyVec4PushConst{
			SrcAddr: srcBuf.BDA,
			DstAddr: dstBuf.BDA + uint64(s*64),
			Count:   4,
			Stride:  256,
		}
		var isLast uint32
		if s == maxSteps-1 {
			isLast = 1
		}
		pcGate := ArgmaxTop1GatePushConst{
			PartAddr:   partBuf.BDA + uint64(s*64*16),
			OutAddr:    top1Buf.BDA + uint64(s*8),
			OutHdrAddr: top1Buf.BDA + 56,
			CtrlAddr:   ctrlBuf.BDA,
			CfgAddr:    cfgBuf.BDA,
			StepIdx:    uint32(s),
			IsLast:     isLast,
		}
		if s == 0 {
			ctx.CmdBindDispatch(cb, pipeCopy, unsafe.Pointer(&pcCopy), uint32(unsafe.Sizeof(pcCopy)), 1, 1, 1)
			ctx.CmdBindDispatch(cb, pipeGate, unsafe.Pointer(&pcGate), uint32(unsafe.Sizeof(pcGate)), 1, 1, 1)
		} else {
			ctx.CmdBarrierComputeIndirect(cb)
			ctx.CmdBindDispatchIndirect(cb, pipeCopy, unsafe.Pointer(&pcCopy), uint32(unsafe.Sizeof(pcCopy)), ctrlBuf, 16, 1, 1, 1)
			ctx.CmdBindDispatchIndirect(cb, pipeGate, unsafe.Pointer(&pcGate), uint32(unsafe.Sizeof(pcGate)), ctrlBuf, 16, 1, 1, 1)
		}
	}
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		minCum     float32
		wantActive int
	}{
		{0.0, 5},
		{0.08, 4},  // cum: 0.80, 0.40, 0.16, 0.064 < 0.08 -> stop after step 3 (4 active)
		{0.20, 3},  // cum: 0.80, 0.40, 0.16 < 0.20 -> stop after step 2 (3 active)
		{0.50, 2},  // cum: 0.80, 0.40 < 0.50 -> stop after step 1 (2 active)
		{0.99, 1},  // cum: 0.80 < 0.99 -> stop after step 0 (1 active)
	}
	for _, tc := range cases {
		for i := range hTop1U32 {
			hTop1U32[i] = 0xBAD00000
		}
		for i := range dstU32 {
			dstU32[i] = 0xDEADBEEF
		}
		hCfgF32[0] = tc.minCum
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatalf("SubmitAndWait(minCum=%.2f): %v", tc.minCum, err)
		}
		gotActive := int(hTop1U32[14])
		if gotActive != tc.wantActive {
			t.Fatalf("minCum=%.2f: activeSteps=%d want %d (cum=%.4f)", tc.minCum, gotActive, tc.wantActive, hTop1F32[15])
		}
		var wantCum float32 = 1.0
		for s := 0; s < maxSteps; s++ {
			if s < tc.wantActive {
				wantCum *= stepProbs[s]
				if hTop1U32[2*s] != stepToks[s] {
					t.Fatalf("minCum=%.2f step %d: tok=%d want %d", tc.minCum, s, hTop1U32[2*s], stepToks[s])
				}
				if dstU32[s*16] != 0xCAFE0000 {
					t.Fatalf("minCum=%.2f step %d: expected active copy, got 0x%08x", tc.minCum, s, dstU32[s*16])
				}
			} else {
				if hTop1U32[2*s] != 0xBAD00000 {
					t.Fatalf("minCum=%.2f step %d: skipped step modified top1Out=0x%08x", tc.minCum, s, hTop1U32[2*s])
				}
				if dstU32[s*16] != 0xDEADBEEF {
					t.Fatalf("minCum=%.2f step %d: skipped step modified dst=0x%08x", tc.minCum, s, dstU32[s*16])
				}
			}
		}
		if math.Abs(float64(hTop1F32[15]-wantCum)) > 1e-6 {
			t.Fatalf("minCum=%.2f: finalCum=%g want %g", tc.minCum, hTop1F32[15], wantCum)
		}
		t.Logf("minCum=%.2f -> activeSteps=%d/%d, finalCum=%.4f (skipped steps untouched)", tc.minCum, gotActive, maxSteps, hTop1F32[15])
	}
}
