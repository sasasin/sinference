package cpuexec

/*
#cgo CFLAGS: -O3
#cgo LDFLAGS: -lm -lpthread
#include "cpu_kernels.h"
*/
import "C"

import (
	"runtime"
	"unsafe"

	"github.com/sasasin/sinference/internal/gguf"
	"github.com/sasasin/sinference/internal/quant"
)

// MissExpert describes one VRAM-miss routed expert to evaluate on Tier 2 SysRAM.
type MissExpert struct {
	GatePtr  unsafe.Pointer
	UpPtr    unsafe.Pointer
	DownPtr  unsafe.Pointer
	GateType gguf.TensorType
	DownType gguf.TensorType
	Weight   float32
}

// Pool manages physical-core-pinned AVX2/FMA worker threads for MoE VRAM-miss execution.
type Pool struct {
	c          *C.sinf_cpu_pool
	numWorkers int
}

// NewPool creates a physical-core-pinned worker pool (reserving core 0 for GPU host orchestration).
func NewPool(numWorkers int) *Pool {
	if numWorkers <= 0 {
		ncpu := runtime.NumCPU()
		// On 12-core/24-thread Ryzen 9 3900XT, physical cores are 0..11; use cores 1..11 (11 workers).
		phys := ncpu / 2
		if phys < 2 {
			phys = ncpu
		}
		numWorkers = phys - 1
		if numWorkers < 1 {
			numWorkers = 1
		}
		if numWorkers > 11 {
			numWorkers = 11
		}
	}
	cores := make([]C.int, numWorkers)
	for i := 0; i < numWorkers; i++ {
		cores[i] = C.int(i + 1)
	}
	tbl := C.sinf_cpu_tables{
		iq2xxs_grid:   (*C.uint64_t)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])),
		iq2s_grid:     (*C.uint64_t)(unsafe.Pointer(&quant.IQ2SGrid()[0])),
		ksigns_iq2xs:  (*C.uint8_t)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])),
		kvalues_iq4nl: (*C.int8_t)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])),
	}
	return &Pool{
		c:          C.sinf_cpu_pool_create(C.int(numWorkers), &cores[0], &tbl),
		numWorkers: numWorkers,
	}
}

func (p *Pool) Close() {
	if p != nil && p.c != nil {
		C.sinf_cpu_pool_destroy(p.c)
		p.c = nil
	}
}

func (p *Pool) Workers() int {
	return p.numWorkers
}

// RunExperts evaluates all miss experts in parallel and writes their weighted sum into out[dModel].
func (p *Pool) RunExperts(experts []MissExpert, x []float32, out []float32, dModel, ffnDim int) {
	if len(experts) == 0 {
		for i := range out[:dModel] {
			out[i] = 0
		}
		return
	}
	var cExps [16]C.sinf_miss_expert
	n := len(experts)
	if n > len(cExps) {
		n = len(cExps)
	}
	for i := 0; i < n; i++ {
		cExps[i] = C.sinf_miss_expert{
			gate_ptr:  (*C.uint8_t)(experts[i].GatePtr),
			up_ptr:    (*C.uint8_t)(experts[i].UpPtr),
			down_ptr:  (*C.uint8_t)(experts[i].DownPtr),
			gate_type: C.uint32_t(experts[i].GateType),
			down_type: C.uint32_t(experts[i].DownType),
			weight:    C.float(experts[i].Weight),
		}
	}
	C.sinf_cpu_pool_run_experts(
		p.c,
		&cExps[0],
		C.int(n),
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(dModel),
		C.int(ffnDim),
	)
}
