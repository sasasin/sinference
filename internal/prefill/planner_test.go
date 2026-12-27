package prefill

import (
	"testing"
	"time"
	"unsafe"

	"github.com/sasasin/sinference/internal/hsa"
)

func TestPlanChunks(t *testing.T) {
	// 18K fits in ONE single chunk (avoids 2x PCIe pass!)
	c18 := PlanChunks(18432, DefaultChunkTokens)
	if len(c18) != 1 || c18[0].Start != 0 || c18[0].End != 18432 {
		t.Fatalf("18K chunks mismatch: %+v", c18)
	}
	// 128K splits into 7 balanced chunks (~18,725 each)
	c128 := PlanChunks(131072, DefaultChunkTokens)
	if len(c128) != 7 {
		t.Fatalf("128K chunks len=%d want 7: %+v", len(c128), c128)
	}
	if c128[0].Start != 0 || c128[len(c128)-1].End != 131072 {
		t.Fatalf("128K boundary mismatch: %+v", c128)
	}
	for _, sp := range c128 {
		if sp.End-sp.Start > DefaultChunkTokens {
			t.Fatalf("chunk exceeds max: %+v", sp)
		}
	}
}

func TestReBARExpertRingStreamR9700(t *testing.T) {
	ctx, err := hsa.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()

	ring, err := NewReBARExpertRing(ctx, 64) // 192 MiB test ring
	if err != nil {
		t.Fatal(err)
	}
	defer ring.Close()

	// Stream 64 synthetic 1.8 MiB experts across 12 CPU threads and measure CPU->ReBAR throughput!
	const nExp = 64
	const gSz, uSz, dSz = 530 * 1024, 530 * 1024, 780 * 1024
	blob := make([]byte, gSz+uSz+dSz)
	for i := 0; i < len(blob); i += 4096 {
		blob[i] = byte(i)
	}
	srcs := make([]ExpertSource, nExp)
	for i := 0; i < nExp; i++ {
		srcs[i] = ExpertSource{
			ExpertID: i,
			GatePtr:  unsafe.Pointer(&blob[0]),
			UpPtr:    unsafe.Pointer(&blob[gSz]),
			DownPtr:  unsafe.Pointer(&blob[gSz+uSz]),
			GateSize: gSz,
			UpSize:   uSz,
			DownSize: dSz,
		}
	}
	// Warmup + measure
	_ = ring.StreamBatchParallel(srcs, 0, 12)
	t0 := time.Now()
	slots := ring.StreamBatchParallel(srcs, 0, 12)
	dt := time.Since(t0).Seconds()
	if len(slots) != nExp || slots[0].BDAGate == 0 {
		t.Fatalf("invalid slots: %+v", slots[:2])
	}
	gbps := (float64(nExp*(gSz+uSz+dSz)) / 1e9) / dt
	t.Logf("ReBARExpertRing 12t stream (%d experts, %.1f MB): %.2f ms -> %.2f GB/s (0 GPU CU contention!)",
		nExp, float64(nExp*(gSz+uSz+dSz))/1e6, dt*1000, gbps)
}
