package engine

import (
	"github.com/sasasin/sinference/internal/hsa"
)

// allocReBAR allocates CPU-accessible VRAM (ReBAR) with automatic HostFine fallback.
// Use ONLY for CPU-written / GPU-read descriptor & streaming buffers — NEVER for hot compute VRAM tensors.
func allocReBAR(ctx *hsa.Context, sz uint64) (*hsa.Buffer, error) {
	if sz == 0 {
		sz = 64
	}
	if b, err := ctx.AllocVRAM(sz); err == nil {
		if err := b.AllowCPUAccess(); err == nil {
			return b, nil
		}
		b.Free()
	}
	return ctx.AllocHostFine(sz)
}
