package vk

import (
	"testing"
)

func TestInitAndLimits(t *testing.T) {
	ctx, err := NewContext()
	if err != nil {
		t.Fatalf("NewContext failed: %v", err)
	}
	defer ctx.Close()

	t.Logf("GPU: %s (vendor=0x%x device=0x%x api=0x%x)", ctx.Info.Name, ctx.Info.VendorID, ctx.Info.DeviceID, ctx.Info.APIVersion)
	t.Logf("QueueFamily=%d QueueCount=%d TimestampPeriod=%.2f ns MaxPushConst=%d MaxSharedMem=%d MinHostAlign=0x%x",
		ctx.Info.QueueFamily, ctx.Info.QueueCount, ctx.Info.TimestampPeriodNS,
		ctx.Info.MaxPushConstantsSize, ctx.Info.MaxComputeSharedMemorySize, ctx.Info.MinImportedHostPointerAlign)
	t.Logf("Features: CoopMat=%v FP8=%v FP8Coop=%v BF16=%v BF16Coop=%v MemBudget=%v ExtHost=%v SparseRes=%v SubgroupCtrl=%v DebugUtils=%v PipeExecProps=%v",
		ctx.Info.HasCoopMatrix, ctx.Info.HasFloat8, ctx.Info.HasFloat8CoopMatrix,
		ctx.Info.HasBFloat16, ctx.Info.HasBFloat16CoopMatrix,
		ctx.Info.HasMemoryBudget, ctx.Info.HasExtMemHost,
		ctx.Info.HasSparseResidency, ctx.Info.HasSubgroupSizeControl,
		ctx.Info.HasDebugUtils, ctx.Info.HasPipelineExecProps)

	if ctx.Info.TimestampPeriodNS <= 0 {
		t.Fatalf("unexpected TimestampPeriodNS: %v", ctx.Info.TimestampPeriodNS)
	}
	if ctx.Info.MaxPushConstantsSize < 128 {
		t.Fatalf("unexpected MaxPushConstantsSize: %d", ctx.Info.MaxPushConstantsSize)
	}
	if ctx.Info.MaxComputeSharedMemorySize < 32768 {
		t.Fatalf("unexpected MaxComputeSharedMemorySize: %d", ctx.Info.MaxComputeSharedMemorySize)
	}

	budgets, err := ctx.QueryMemoryBudget()
	if err != nil {
		t.Fatalf("QueryMemoryBudget: %v", err)
	}
	for _, b := range budgets {
		t.Logf("Heap[%d]: size=%.2f GiB budget=%.2f GiB usage=%.2f GiB",
			b.HeapIndex, float64(b.Size)/(1<<30), float64(b.Budget)/(1<<30), float64(b.Usage)/(1<<30))
	}

	props, err := ctx.QueryCoopMatrixProps()
	if err != nil {
		t.Fatalf("QueryCoopMatrixProps: %v", err)
	}
	t.Logf("CooperativeMatrixProperties count = %d", len(props))
	for i, p := range props {
		t.Logf("  [%2d] %dx%dx%d A=%s B=%s C=%s R=%s sat=%v scope=%s",
			i, p.M, p.N, p.K,
			ComponentTypeName(p.AType), ComponentTypeName(p.BType),
			ComponentTypeName(p.CType), ComponentTypeName(p.ResultType),
			p.SaturatingAccumulation, ScopeName(p.Scope))
	}
}
