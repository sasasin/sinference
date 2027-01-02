package cpuexec

/*
#cgo CFLAGS: -O3 -fno-strict-aliasing
#cgo LDFLAGS: -lm -lpthread
#include "cpu_kernels.h"
*/
import "C"

import (
	"runtime"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-core/osenv"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/quant"
)

// MissExpert describes one VRAM-miss routed expert to evaluate on Tier 2 SysRAM.
type MissExpert struct {
	GatePtr  unsafe.Pointer
	UpPtr    unsafe.Pointer
	DownPtr  unsafe.Pointer
	GateType gguf.TensorType
	DownType gguf.TensorType
	Weight   float32
	TokenIdx uint32
}

// Pool manages physical-core-pinned AVX2/FMA worker threads for MoE VRAM-miss execution.
type Pool struct {
	c          *C.sinf_cpu_pool
	numWorkers int
	coreIDs    []int
}

// NewPool creates a physical-core-pinned worker pool (reserving physical core 0 for GPU host orchestration).
func NewPool(numWorkers int) *Pool {
	topo := DetectCPUTopology()
	selected := osenv.SelectWorkerCores(topo, numWorkers, runtime.NumCPU())
	numWorkers = len(selected)
	cores := make([]C.int, numWorkers)
	for i, cid := range selected {
		cores[i] = C.int(cid)
	}
	tbl := buildCTables()
	return &Pool{
		c:          C.sinf_cpu_pool_create(C.int(numWorkers), &cores[0], &tbl),
		numWorkers: numWorkers,
		coreIDs:    selected,
	}
}

func buildCTables() C.sinf_cpu_tables {
	return C.sinf_cpu_tables{
		iq2xxs_grid:   (*C.uint64_t)(unsafe.Pointer(&quant.IQ2XXSGrid()[0])),
		iq2s_grid:     (*C.uint64_t)(unsafe.Pointer(&quant.IQ2SGrid()[0])),
		ksigns_iq2xs:  (*C.uint8_t)(unsafe.Pointer(&quant.KSignsIQ2XS()[0])),
		kvalues_iq4nl: (*C.int8_t)(unsafe.Pointer(&quant.KValuesIQ4NL()[0])),
	}
}

// CoreIDs returns a copy of the logical CPU IDs assigned to worker threads.
func (p *Pool) CoreIDs() []int {
	if p == nil || len(p.coreIDs) == 0 {
		return nil
	}
	out := make([]int, len(p.coreIDs))
	copy(out, p.coreIDs)
	return out
}

func (p *Pool) tablesOwned() bool {
	if p == nil || p.c == nil {
		return false
	}
	tbl := buildCTables()
	return C.sinf_cpu_pool_tables_owned(p.c, &tbl) == 1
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

// SetActive keeps workers spinning with sub-microsecond wakeup latency during active generation,
// and lets them sleep with 0% CPU usage when idle.
func (p *Pool) SetActive(active bool) {
	if p == nil || p.c == nil {
		return
	}
	v := C.int(0)
	if active {
		v = 1
	}
	C.sinf_cpu_pool_set_active(p.c, v)
}

// RunExperts evaluates all miss experts in parallel for T=1 and writes their weighted sum into out[dModel].
func (p *Pool) RunExperts(experts []MissExpert, x []float32, out []float32, dModel, ffnDim int) {
	p.RunExpertsBatch(experts, x, out, 1, dModel, ffnDim)
}

// RunExpertsBatch evaluates miss experts across batchT tokens in ONE lock-free spin-wait batch call!
func (p *Pool) RunExpertsBatch(experts []MissExpert, x []float32, out []float32, batchT, dModel, ffnDim int) {
	if batchT < 1 {
		batchT = 1
	}
	if len(experts) == 0 {
		clear(out[:batchT*dModel])
		return
	}
	var cExpsStack [160]C.sinf_miss_expert
	var cExps []C.sinf_miss_expert
	if len(experts) > len(cExpsStack) {
		cExps = make([]C.sinf_miss_expert, len(experts))
	} else {
		cExps = cExpsStack[:len(experts)]
	}
	for i := range experts {
		cExps[i] = C.sinf_miss_expert{
			gate_ptr:  (*C.uint8_t)(experts[i].GatePtr),
			up_ptr:    (*C.uint8_t)(experts[i].UpPtr),
			down_ptr:  (*C.uint8_t)(experts[i].DownPtr),
			gate_type: C.uint32_t(experts[i].GateType),
			down_type: C.uint32_t(experts[i].DownType),
			weight:    C.float(experts[i].Weight),
			token_idx: C.uint32_t(experts[i].TokenIdx),
		}
	}
	C.sinf_cpu_pool_run_experts_batch(
		p.c,
		&cExps[0],
		C.int(len(cExps)),
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(batchT),
		C.int(dModel),
		C.int(ffnDim),
	)
}

// QSAIndexDims holds the shared shape dimensions for QSA block indexer scoring.
type QSAIndexDims struct {
	BatchT  int
	NHeads  int
	KeyDim  int
	NBlocks int
}

// ScoreQSABlocks computes ReLU-summed multi-head block indexer scores across all batchT tokens
// and nBlocks contiguous pooled keys in parallel across all physical cores using AVX2+FMA.
//
//	q:         [batchT * nHeads * keyDim]
//	kPooled:   [nBlocks * keyDim]
//	outScores: [batchT * nBlocks]
func (p *Pool) ScoreQSABlocks(q, kPooled, outScores []float32, d QSAIndexDims) {
	if p == nil || p.c == nil || d.BatchT <= 0 || d.NHeads <= 0 || d.KeyDim <= 0 || d.NBlocks <= 0 {
		return
	}
	C.sinf_cpu_pool_score_qsa_blocks(
		p.c,
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.float)(unsafe.Pointer(&kPooled[0])),
		(*C.float)(unsafe.Pointer(&outScores[0])),
		C.int(d.BatchT),
		C.int(d.NHeads),
		C.int(d.KeyDim),
		C.int(d.NBlocks),
	)
}

// ScoreQSABlocksS8 computes ReLU-summed multi-head block indexer scores across all batchT tokens
// and nBlocks INT8-quantized pooled keys in parallel across all physical cores using AVX2 INT8.
//
//	q:         [batchT * nHeads * keyDim]
//	kS8:       [nBlocks * keyDim]
//	kScales:   [nBlocks]
//	outScores: [batchT * nBlocks]
func (p *Pool) ScoreQSABlocksS8(q []float32, kS8 []int8, kScales []float32, outScores []float32, d QSAIndexDims) {
	if p == nil || p.c == nil || d.BatchT <= 0 || d.NHeads <= 0 || d.KeyDim <= 0 || d.NBlocks <= 0 {
		return
	}
	C.sinf_cpu_pool_score_qsa_blocks_s8(
		p.c,
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.int8_t)(unsafe.Pointer(&kS8[0])),
		(*C.float)(unsafe.Pointer(&kScales[0])),
		(*C.float)(unsafe.Pointer(&outScores[0])),
		C.int(d.BatchT),
		C.int(d.NHeads),
		C.int(d.KeyDim),
		C.int(d.NBlocks),
	)
}

// QuantizeBlocksS8 quantizes nBlocks contiguous F32 vectors of length keyDim into symmetric int8 [-127..127] + F32 scales using AVX2.
func QuantizeBlocksS8(src []float32, dstS8 []int8, dstSc []float32, nBlocks, keyDim int) {
	if nBlocks <= 0 || keyDim <= 0 {
		return
	}
	C.sinf_quantize_blocks_s8(
		(*C.float)(unsafe.Pointer(&src[0])),
		(*C.int8_t)(unsafe.Pointer(&dstS8[0])),
		(*C.float)(unsafe.Pointer(&dstSc[0])),
		C.int(nBlocks),
		C.int(keyDim),
	)
}

// TopKBatchArgs configures parallel C O(N) Top-K block selection.
type TopKBatchArgs struct {
	ScoreStride int
	BlockOffset int
	TopK        int
	BatchT      int
}

// SelectTopKBatch runs parallel C O(N) Top-K block selection across all batchT tokens
// (1 pinned physical core per token), returning ascending block IDs in outChosen[t*topK : t*topK+outCounts[t]].
func (p *Pool) SelectTopKBatch(scores []float32, nBlocksPerTok []int32, outChosen, outCounts []int32, a TopKBatchArgs) {
	if p == nil || p.c == nil || a.BatchT <= 0 || a.TopK <= 0 || len(scores) == 0 {
		return
	}
	C.sinf_cpu_pool_select_topk_batch(
		p.c,
		(*C.float)(unsafe.Pointer(&scores[0])),
		C.int(a.ScoreStride),
		(*C.int32_t)(unsafe.Pointer(&nBlocksPerTok[0])),
		C.int(a.BlockOffset),
		C.int(a.TopK),
		C.int(a.BatchT),
		(*C.int32_t)(unsafe.Pointer(&outChosen[0])),
		(*C.int32_t)(unsafe.Pointer(&outCounts[0])),
	)
}
