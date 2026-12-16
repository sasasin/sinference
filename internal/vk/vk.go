package vk

/*
#cgo LDFLAGS: -ldl
#include "vk_loader.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// Constants re-exported for Go callers.
const (
	MemPropDeviceLocal  uint32 = C.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
	MemPropHostVisible  uint32 = C.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
	MemPropHostCoherent uint32 = C.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
	MemPropHostCached   uint32 = C.VK_MEMORY_PROPERTY_HOST_CACHED_BIT

	BufUsageTransferSrc uint32 = C.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
	BufUsageTransferDst uint32 = C.VK_BUFFER_USAGE_TRANSFER_DST_BIT
	BufUsageStorage     uint32 = C.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
	BufUsageIndirect    uint32 = C.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
	BufUsageBDA         uint32 = C.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
	BufUsagePreprocess  uint32 = 0x80000000 // VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT

	DGCUsageExplicitPreprocess uint32 = C.VK_INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT
	DGCUsageUnorderedSequences uint32 = C.VK_INDIRECT_COMMANDS_LAYOUT_USAGE_UNORDERED_SEQUENCES_BIT_EXT

	DGCTokenExecutionSet  uint32 = C.VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT
	DGCTokenPushConstant  uint32 = C.VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT
	DGCTokenSequenceIndex uint32 = C.VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT
	DGCTokenDispatch      uint32 = C.VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT

	BufCreateSparseBinding   uint32 = C.VK_BUFFER_CREATE_SPARSE_BINDING_BIT
	BufCreateSparseResidency uint32 = C.VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT

	CmdUsageOneTime      uint32 = C.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
	CmdUsageSimultaneous uint32 = C.VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT

	StageTopOfPipe    uint64 = C.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
	StageCompute      uint64 = C.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
	StageAllTransfer  uint64 = C.VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
	StageCopy         uint64 = C.VK_PIPELINE_STAGE_2_COPY_BIT
	StageBottomOfPipe uint64 = C.VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT
	StageAllCommands  uint64 = C.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT

	CompFloat16    uint32 = C.VK_COMPONENT_TYPE_FLOAT16_KHR
	CompFloat32    uint32 = C.VK_COMPONENT_TYPE_FLOAT32_KHR
	CompFloat64    uint32 = C.VK_COMPONENT_TYPE_FLOAT64_KHR
	CompSInt8      uint32 = C.VK_COMPONENT_TYPE_SINT8_KHR
	CompSInt16     uint32 = C.VK_COMPONENT_TYPE_SINT16_KHR
	CompSInt32     uint32 = C.VK_COMPONENT_TYPE_SINT32_KHR
	CompSInt64     uint32 = C.VK_COMPONENT_TYPE_SINT64_KHR
	CompUInt8      uint32 = C.VK_COMPONENT_TYPE_UINT8_KHR
	CompUInt16     uint32 = C.VK_COMPONENT_TYPE_UINT16_KHR
	CompUInt32     uint32 = C.VK_COMPONENT_TYPE_UINT32_KHR
	CompUInt64     uint32 = C.VK_COMPONENT_TYPE_UINT64_KHR
	CompBFloat16   uint32 = C.VK_COMPONENT_TYPE_BFLOAT16_KHR
	CompFloat8E4M3 uint32 = C.VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
	CompFloat8E5M2 uint32 = C.VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT

	ScopeDevice      uint32 = C.VK_SCOPE_DEVICE_KHR
	ScopeWorkgroup   uint32 = C.VK_SCOPE_WORKGROUP_KHR
	ScopeSubgroup    uint32 = C.VK_SCOPE_SUBGROUP_KHR
	ScopeQueueFamily uint32 = C.VK_SCOPE_QUEUE_FAMILY_KHR
)

// ComponentTypeName returns a human-readable name for VkComponentTypeKHR.
func ComponentTypeName(t uint32) string {
	switch t {
	case CompFloat16:
		return "F16"
	case CompFloat32:
		return "F32"
	case CompFloat64:
		return "F64"
	case CompSInt8:
		return "S8"
	case CompSInt16:
		return "S16"
	case CompSInt32:
		return "S32"
	case CompSInt64:
		return "S64"
	case CompUInt8:
		return "U8"
	case CompUInt16:
		return "U16"
	case CompUInt32:
		return "U32"
	case CompUInt64:
		return "U64"
	case CompBFloat16:
		return "BF16"
	case CompFloat8E4M3:
		return "FP8_E4M3"
	case CompFloat8E5M2:
		return "FP8_E5M2"
	default:
		return fmt.Sprintf("UNKNOWN(%d)", t)
	}
}

// ScopeName returns a human-readable name for VkScopeKHR.
func ScopeName(s uint32) string {
	switch s {
	case ScopeDevice:
		return "Device"
	case ScopeWorkgroup:
		return "Workgroup"
	case ScopeSubgroup:
		return "Subgroup"
	case ScopeQueueFamily:
		return "QueueFamily"
	default:
		return fmt.Sprintf("Scope(%d)", s)
	}
}

// DeviceInfo summarizes physical device capabilities and limits.
type DeviceInfo struct {
	Name                         string
	APIVersion                   uint32
	DriverVersion                uint32
	VendorID                     uint32
	DeviceID                     uint32
	QueueFamily                  uint32
	QueueCount                   uint32
	TimestampPeriodNS            float32
	MaxPushConstantsSize         uint32
	MaxComputeSharedMemorySize   uint32
	MaxComputeWorkGroupInvocs    uint32
	MinImportedHostPointerAlign  uint64
	HasCoopMatrix                bool
	HasFloat8                    bool
	HasFloat8CoopMatrix          bool
	HasBFloat16                  bool
	HasBFloat16CoopMatrix        bool
	HasMemoryBudget              bool
	HasExtMemHost                bool
	HasSparseResidency           bool
	HasSubgroupSizeControl       bool
	HasDebugUtils                  bool
	HasPipelineExecProps           bool
	HasDeviceGeneratedCommands     bool
	HasDynamicGeneratedPipeLayout  bool
	DGCMaxIndirectPipelines        uint32
	DGCMaxIndirectSequences        uint32
	DGCMaxIndirectTokens           uint32
	DGCMaxIndirectStride           uint32
	DGCPipelineBindCompute         bool
	MemoryTypes                    []MemoryTypeInfo
	MemoryHeaps                  []MemoryHeapInfo
}

type MemoryTypeInfo struct {
	Index         uint32
	HeapIndex     uint32
	PropertyFlags uint32
}

type MemoryHeapInfo struct {
	Index uint32
	Size  uint64
	Flags uint32
}

type HeapBudget struct {
	HeapIndex uint32
	Size      uint64
	Budget    uint64
	Usage     uint64
}

type CoopMatrixProps struct {
	M                      uint32
	N                      uint32
	K                      uint32
	AType                  uint32
	BType                  uint32
	CType                  uint32
	ResultType             uint32
	SaturatingAccumulation bool
	Scope                  uint32
}

// DispatchHook receives zero-overhead callbacks when attached to Context for GPU profiling.
type DispatchHook interface {
	BeforeDispatch(cb *CommandBuffer, pipe *ComputePipeline, gx, gy, gz uint32)
	AfterDispatch(cb *CommandBuffer, pipe *ComputePipeline, gx, gy, gz uint32)
	OnBarrier(cb *CommandBuffer)
	OnCopyBuffer(cb *CommandBuffer, size uint64)
}

type Context struct {
	c                 *C.sinf_vk_ctx
	Info              DeviceInfo
	Hook              DispatchHook
	indirectGateBuf   *Buffer
	indirectGateAlloc func(gx, gy, gz uint32) uint64
}

// SetIndirectGate temporarily redirects CmdBindDispatch calls during command-buffer recording
// to CmdBindDispatchIndirect using buf and the byte offset returned by alloc(gx, gy, gz).
// Pass nil to restore direct dispatching.
func (ctx *Context) SetIndirectGate(buf *Buffer, alloc func(gx, gy, gz uint32) uint64) {
	ctx.indirectGateBuf = buf
	ctx.indirectGateAlloc = alloc
}

func NewContext() (*Context, error) {
	c := (*C.sinf_vk_ctx)(C.calloc(1, C.sizeof_sinf_vk_ctx))
	var errbuf [512]C.char
	r := C.sinf_vk_init(c, &errbuf[0], C.size_t(len(errbuf)))
	if r != C.VK_SUCCESS {
		C.sinf_vk_destroy(c)
		C.free(unsafe.Pointer(c))
		return nil, fmt.Errorf("vk init failed (VkResult=%d): %s", int32(r), C.GoString(&errbuf[0]))
	}

	info := DeviceInfo{
		Name:                        C.GoString(&c.props.deviceName[0]),
		APIVersion:                  uint32(c.props.apiVersion),
		DriverVersion:               uint32(c.props.driverVersion),
		VendorID:                    uint32(c.props.vendorID),
		DeviceID:                    uint32(c.props.deviceID),
		QueueFamily:                 uint32(c.queue_family),
		QueueCount:                  uint32(c.queue_count),
		TimestampPeriodNS:           float32(c.props.limits.timestampPeriod),
		MaxPushConstantsSize:        uint32(c.props.limits.maxPushConstantsSize),
		MaxComputeSharedMemorySize:  uint32(c.props.limits.maxComputeSharedMemorySize),
		MaxComputeWorkGroupInvocs:   uint32(c.props.limits.maxComputeWorkGroupInvocations),
		MinImportedHostPointerAlign: uint64(c.min_host_ptr_align),
		HasCoopMatrix:               c.has_coop_matrix != 0,
		HasFloat8:                   c.has_float8 != 0,
		HasFloat8CoopMatrix:         c.has_float8_coop_matrix != 0,
		HasBFloat16:                 c.has_bfloat16 != 0,
		HasBFloat16CoopMatrix:       c.has_bfloat16_coop_matrix != 0,
		HasMemoryBudget:             c.has_memory_budget != 0,
		HasExtMemHost:               c.has_ext_mem_host != 0,
		HasSparseResidency:          c.has_sparse_residency != 0,
		HasSubgroupSizeControl:      c.has_subgroup_size_control != 0,
		HasDebugUtils:                 c.has_debug_utils != 0,
		HasPipelineExecProps:          c.has_pipeline_exec_props != 0,
		HasDeviceGeneratedCommands:    c.has_dgc != 0,
		HasDynamicGeneratedPipeLayout: c.has_dgc_dynamic_layout != 0,
		DGCMaxIndirectPipelines:       uint32(c.dgc_max_indirect_pipelines),
		DGCMaxIndirectSequences:       uint32(c.dgc_max_indirect_sequences),
		DGCMaxIndirectTokens:          uint32(c.dgc_max_indirect_tokens),
		DGCMaxIndirectStride:          uint32(c.dgc_max_indirect_stride),
		DGCPipelineBindCompute:        c.dgc_pipeline_bind_compute != 0,
	}
	for i := uint32(0); i < uint32(c.mem_props.memoryTypeCount); i++ {
		mt := c.mem_props.memoryTypes[i]
		info.MemoryTypes = append(info.MemoryTypes, MemoryTypeInfo{
			Index:         i,
			HeapIndex:     uint32(mt.heapIndex),
			PropertyFlags: uint32(mt.propertyFlags),
		})
	}
	for i := uint32(0); i < uint32(c.mem_props.memoryHeapCount); i++ {
		mh := c.mem_props.memoryHeaps[i]
		info.MemoryHeaps = append(info.MemoryHeaps, MemoryHeapInfo{
			Index: i,
			Size:  uint64(mh.size),
			Flags: uint32(mh.flags),
		})
	}
	return &Context{c: c, Info: info}, nil
}

func (ctx *Context) Close() {
	if ctx == nil || ctx.c == nil {
		return
	}
	C.sinf_vk_destroy(ctx.c)
	C.free(unsafe.Pointer(ctx.c))
	ctx.c = nil
}

func (ctx *Context) FindMemoryType(typeBits uint32, required uint32, forbidden uint32) (uint32, error) {
	for _, mt := range ctx.Info.MemoryTypes {
		if (typeBits & (1 << mt.Index)) == 0 {
			continue
		}
		if (mt.PropertyFlags&required) == required && (mt.PropertyFlags&forbidden) == 0 {
			return mt.Index, nil
		}
	}
	return 0, fmt.Errorf("no matching memory type (bits=0x%x req=0x%x forbid=0x%x)", typeBits, required, forbidden)
}

func (ctx *Context) QueryMemoryBudget() ([]HeapBudget, error) {
	var budgets [C.VK_MAX_MEMORY_HEAPS]C.VkDeviceSize
	var usages [C.VK_MAX_MEMORY_HEAPS]C.VkDeviceSize
	var count C.uint32_t
	r := C.sinf_vk_query_memory_budget(ctx.c, &budgets[0], &usages[0], &count)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("query memory budget failed: %d", int32(r))
	}
	out := make([]HeapBudget, int(count))
	for i := 0; i < int(count); i++ {
		out[i] = HeapBudget{
			HeapIndex: uint32(i),
			Size:      ctx.Info.MemoryHeaps[i].Size,
			Budget:    uint64(budgets[i]),
			Usage:     uint64(usages[i]),
		}
	}
	return out, nil
}

func (ctx *Context) QueryCoopMatrixProps() ([]CoopMatrixProps, error) {
	var count C.uint32_t
	r := C.sinf_vk_query_coop_matrix_props(ctx.c, nil, &count)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("query coop matrix count failed: %d", int32(r))
	}
	if count == 0 {
		return nil, nil
	}
	raw := make([]C.VkCooperativeMatrixPropertiesKHR, int(count))
	r = C.sinf_vk_query_coop_matrix_props(ctx.c, &raw[0], &count)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("query coop matrix props failed: %d", int32(r))
	}
	out := make([]CoopMatrixProps, int(count))
	for i := 0; i < int(count); i++ {
		out[i] = CoopMatrixProps{
			M:                      uint32(raw[i].MSize),
			N:                      uint32(raw[i].NSize),
			K:                      uint32(raw[i].KSize),
			AType:                  uint32(raw[i].AType),
			BType:                  uint32(raw[i].BType),
			CType:                  uint32(raw[i].CType),
			ResultType:             uint32(raw[i].ResultType),
			SaturatingAccumulation: raw[i].saturatingAccumulation != 0,
			Scope:                  uint32(raw[i].scope),
		}
	}
	return out, nil
}

type Buffer struct {
	Handle     uint64
	Memory     uint64
	Size       uint64
	BDA        uint64
	Alignment  uint64
	MemTypeBit uint32
	MemTypeIdx uint32
	Mapped     unsafe.Pointer
	Sparse     bool
	External   bool
}

func (ctx *Context) CreateBuffer(size uint64, usage uint32, memRequired uint32, memForbidden uint32) (*Buffer, error) {
	var buf C.VkBuffer
	var req C.VkMemoryRequirements
	r := C.sinf_vk_create_buffer(ctx.c, C.VkDeviceSize(size), C.VkFlags(usage), 0, 0, &buf, &req)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateBuffer(%d) failed: %d", size, int32(r))
	}
	mt, err := ctx.FindMemoryType(uint32(req.memoryTypeBits), memRequired, memForbidden)
	if err != nil {
		C.sinf_vk_destroy_buffer(ctx.c, buf)
		return nil, err
	}
	bdaFlag := uint32(0)
	if (usage & BufUsageBDA) != 0 {
		bdaFlag = 1
	}
	var mem C.VkDeviceMemory
	r = C.sinf_vk_alloc_memory(ctx.c, req.size, C.uint32_t(mt), C.uint32_t(bdaFlag), &mem)
	if r != C.VK_SUCCESS {
		C.sinf_vk_destroy_buffer(ctx.c, buf)
		return nil, fmt.Errorf("vkAllocateMemory(%d, type=%d) failed: %d", uint64(req.size), mt, int32(r))
	}
	r = C.sinf_vk_bind_buffer_memory(ctx.c, buf, mem, 0)
	if r != C.VK_SUCCESS {
		C.sinf_vk_free_memory(ctx.c, mem)
		C.sinf_vk_destroy_buffer(ctx.c, buf)
		return nil, fmt.Errorf("vkBindBufferMemory failed: %d", int32(r))
	}
	var bda uint64
	if bdaFlag != 0 {
		bda = uint64(C.sinf_vk_buffer_bda(ctx.c, buf))
	}
	return &Buffer{
		Handle:     uint64(buf),
		Memory:     uint64(mem),
		Size:       size,
		BDA:        bda,
		Alignment:  uint64(req.alignment),
		MemTypeBit: uint32(req.memoryTypeBits),
		MemTypeIdx: mt,
	}, nil
}

// CreateHostImportedBuffer wraps a page-aligned host allocation (e.g. mmap) via VK_EXT_external_memory_host.
func (ctx *Context) CreateHostImportedBuffer(hostPtr unsafe.Pointer, size uint64, usage uint32) (*Buffer, error) {
	var buf C.VkBuffer
	var req C.VkMemoryRequirements
	r := C.sinf_vk_create_buffer(ctx.c, C.VkDeviceSize(size), C.VkFlags(usage), 0, 1, &buf, &req)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateBuffer(ext_host, %d) failed: %d", size, int32(r))
	}
	bdaFlag := uint32(0)
	if (usage & BufUsageBDA) != 0 {
		bdaFlag = 1
	}
	var mem C.VkDeviceMemory
	var mt C.uint32_t
	r = C.sinf_vk_import_host_memory(ctx.c, hostPtr, C.VkDeviceSize(size), req.memoryTypeBits, C.uint32_t(bdaFlag), &mem, &mt)
	if r != C.VK_SUCCESS {
		C.sinf_vk_destroy_buffer(ctx.c, buf)
		return nil, fmt.Errorf("import host memory(%d) failed: %d", size, int32(r))
	}
	r = C.sinf_vk_bind_buffer_memory(ctx.c, buf, mem, 0)
	if r != C.VK_SUCCESS {
		C.sinf_vk_free_memory(ctx.c, mem)
		C.sinf_vk_destroy_buffer(ctx.c, buf)
		return nil, fmt.Errorf("bind host imported buffer failed: %d", int32(r))
	}
	var bda uint64
	if bdaFlag != 0 {
		bda = uint64(C.sinf_vk_buffer_bda(ctx.c, buf))
	}
	return &Buffer{
		Handle:     uint64(buf),
		Memory:     uint64(mem),
		Size:       size,
		BDA:        bda,
		Alignment:  uint64(req.alignment),
		MemTypeBit: uint32(req.memoryTypeBits),
		MemTypeIdx: uint32(mt),
		Mapped:     hostPtr,
		External:   true,
	}, nil
}

// CreateSparseBuffer reserves GPU virtual address space without backing physical VRAM.
func (ctx *Context) CreateSparseBuffer(size uint64, usage uint32, residency bool) (*Buffer, error) {
	var buf C.VkBuffer
	var req C.VkMemoryRequirements
	flags := BufCreateSparseBinding
	if residency {
		flags |= BufCreateSparseResidency
	}
	r := C.sinf_vk_create_buffer(ctx.c, C.VkDeviceSize(size), C.VkFlags(usage), C.VkFlags(flags), 0, &buf, &req)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateBuffer(sparse, %d) failed: %d", size, int32(r))
	}
	var bda uint64
	if (usage & BufUsageBDA) != 0 {
		bda = uint64(C.sinf_vk_buffer_bda(ctx.c, buf))
	}
	return &Buffer{
		Handle:     uint64(buf),
		Size:       size,
		BDA:        bda,
		Alignment:  uint64(req.alignment),
		MemTypeBit: uint32(req.memoryTypeBits),
		Sparse:     true,
	}, nil
}

func (ctx *Context) AllocDeviceMemory(size uint64, typeBits uint32, required uint32, forbidden uint32, bda bool) (uint64, uint32, error) {
	mt, err := ctx.FindMemoryType(typeBits, required, forbidden)
	if err != nil {
		return 0, 0, err
	}
	var mem C.VkDeviceMemory
	bdaFlag := C.uint32_t(0)
	if bda {
		bdaFlag = 1
	}
	r := C.sinf_vk_alloc_memory(ctx.c, C.VkDeviceSize(size), C.uint32_t(mt), bdaFlag, &mem)
	if r != C.VK_SUCCESS {
		return 0, 0, fmt.Errorf("vkAllocateMemory(%d, type=%d) failed: %d", size, mt, int32(r))
	}
	return uint64(mem), mt, nil
}

func (ctx *Context) FreeDeviceMemory(mem uint64) {
	if mem != 0 {
		C.sinf_vk_free_memory(ctx.c, C.VkDeviceMemory(mem))
	}
}

func (ctx *Context) BindSparse(queueIdx uint32, buf *Buffer, resOffset uint64, size uint64, mem uint64, memOffset uint64) error {
	r := C.sinf_vk_bind_sparse_buffer(ctx.c, C.uint32_t(queueIdx), C.VkBuffer(buf.Handle),
		C.VkDeviceSize(resOffset), C.VkDeviceSize(size), C.VkDeviceMemory(mem), C.VkDeviceSize(memOffset))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueBindSparse failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) MapBuffer(b *Buffer) (unsafe.Pointer, error) {
	if b.Mapped != nil {
		return b.Mapped, nil
	}
	var ptr unsafe.Pointer
	r := C.sinf_vk_map_memory(ctx.c, C.VkDeviceMemory(b.Memory), 0, C.VkDeviceSize(b.Size), &ptr)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkMapMemory failed: %d", int32(r))
	}
	b.Mapped = ptr
	return ptr, nil
}

func (ctx *Context) DestroyBuffer(b *Buffer) {
	if b == nil {
		return
	}
	if b.Mapped != nil && !b.External && b.Memory != 0 {
		C.sinf_vk_unmap_memory(ctx.c, C.VkDeviceMemory(b.Memory))
		b.Mapped = nil
	}
	if b.Handle != 0 {
		C.sinf_vk_destroy_buffer(ctx.c, C.VkBuffer(b.Handle))
		b.Handle = 0
	}
	if b.Memory != 0 {
		C.sinf_vk_free_memory(ctx.c, C.VkDeviceMemory(b.Memory))
		b.Memory = 0
	}
}

type ComputePipeline struct {
	Module uint64
	Layout uint64
	Handle uint64
	Name   string
}

type PipelineStat struct {
	Name   string
	Format uint32 // 0=bool, 1=i64, 2=u64, 3=f64
	I64    int64
	U64    uint64
	F64    float64
}

func (s PipelineStat) ValueFloat() float64 {
	switch s.Format {
	case 1:
		return float64(s.I64)
	case 2, 0:
		return float64(s.U64)
	case 3:
		return s.F64
	default:
		return 0
	}
}

func (ctx *Context) SetCapturePipelineStats(enable bool) {
	var v C.uint32_t
	if enable {
		v = 1
	}
	C.sinf_vk_set_capture_pipe_stats(ctx.c, v)
}

func (ctx *Context) SetPipelineName(p *ComputePipeline, name string) {
	if p == nil || p.Handle == 0 || name == "" {
		return
	}
	p.Name = name
	if !ctx.Info.HasDebugUtils {
		return
	}
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	C.sinf_vk_set_pipeline_name(ctx.c, C.VkPipeline(p.Handle), cs)
}

func (ctx *Context) GetPipelineStats(p *ComputePipeline) ([]PipelineStat, uint32, error) {
	if p == nil || p.Handle == 0 {
		return nil, 0, fmt.Errorf("nil pipeline")
	}
	if !ctx.Info.HasPipelineExecProps {
		return nil, 0, fmt.Errorf("VK_KHR_pipeline_executable_properties not supported")
	}
	var raw [64]C.sinf_pipe_stat
	count := C.uint32_t(len(raw))
	var sgSize C.uint32_t
	r := C.sinf_vk_get_pipeline_stats(ctx.c, C.VkPipeline(p.Handle), &sgSize, &raw[0], &count)
	if r != C.VK_SUCCESS {
		return nil, 0, fmt.Errorf("vkGetPipelineExecutableStatisticsKHR failed: %d", int32(r))
	}
	out := make([]PipelineStat, int(count))
	for i := 0; i < int(count); i++ {
		out[i] = PipelineStat{
			Name:   C.GoString(&raw[i].name[0]),
			Format: uint32(raw[i].format),
			I64:    int64(raw[i].i64),
			U64:    uint64(raw[i].u64),
			F64:    float64(raw[i].f64),
		}
	}
	return out, uint32(sgSize), nil
}

func (ctx *Context) CmdBeginLabel(cb *CommandBuffer, name string, r, g, b float32) {
	if !ctx.Info.HasDebugUtils || cb == nil || name == "" {
		return
	}
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	C.sinf_vk_cmd_begin_label(ctx.c, cb.Handle, cs, C.float(r), C.float(g), C.float(b))
}

func (ctx *Context) CmdEndLabel(cb *CommandBuffer) {
	if !ctx.Info.HasDebugUtils || cb == nil {
		return
	}
	C.sinf_vk_cmd_end_label(ctx.c, cb.Handle)
}

func (ctx *Context) CreateComputePipeline(spirv []uint32, pushConstSize uint32, reqSubgroupSize uint32) (*ComputePipeline, error) {
	if len(spirv) == 0 {
		return nil, fmt.Errorf("empty SPIR-V module")
	}
	var mod C.VkShaderModule
	var layout C.VkPipelineLayout
	var pipe C.VkPipeline
	r := C.sinf_vk_create_compute_pipeline(
		ctx.c, (*C.uint32_t)(unsafe.Pointer(&spirv[0])), C.size_t(len(spirv)*4),
		C.uint32_t(pushConstSize), C.uint32_t(reqSubgroupSize),
		&mod, &layout, &pipe)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateComputePipelines failed: %d", int32(r))
	}
	return &ComputePipeline{
		Module: uint64(mod),
		Layout: uint64(layout),
		Handle: uint64(pipe),
	}, nil
}

func (ctx *Context) DestroyComputePipeline(p *ComputePipeline) {
	if p == nil {
		return
	}
	C.sinf_vk_destroy_compute_pipeline(ctx.c, C.VkShaderModule(p.Module), C.VkPipelineLayout(p.Layout), C.VkPipeline(p.Handle))
	p.Module, p.Layout, p.Handle = 0, 0, 0
}

type CommandPool struct {
	Handle uint64
}

type CommandBuffer struct {
	Handle C.VkCommandBuffer
	Pool   uint64
}

func (ctx *Context) CreateCommandPool() (*CommandPool, error) {
	var pool C.VkCommandPool
	r := C.sinf_vk_create_command_pool(ctx.c, &pool)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateCommandPool failed: %d", int32(r))
	}
	return &CommandPool{Handle: uint64(pool)}, nil
}

func (ctx *Context) DestroyCommandPool(p *CommandPool) {
	if p != nil && p.Handle != 0 {
		C.sinf_vk_destroy_command_pool(ctx.c, C.VkCommandPool(p.Handle))
		p.Handle = 0
	}
}

func (ctx *Context) AllocCommandBuffer(p *CommandPool) (*CommandBuffer, error) {
	var cb C.VkCommandBuffer
	r := C.sinf_vk_alloc_command_buffer(ctx.c, C.VkCommandPool(p.Handle), &cb)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkAllocateCommandBuffers failed: %d", int32(r))
	}
	return &CommandBuffer{Handle: cb, Pool: p.Handle}, nil
}

func (ctx *Context) BeginCmd(cb *CommandBuffer, flags uint32) error {
	r := C.sinf_vk_begin_cmd(ctx.c, cb.Handle, C.VkFlags(flags))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkBeginCommandBuffer failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) EndCmd(cb *CommandBuffer) error {
	r := C.sinf_vk_end_cmd(ctx.c, cb.Handle)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkEndCommandBuffer failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) CmdBindDispatch(cb *CommandBuffer, pipe *ComputePipeline, pushData unsafe.Pointer, pushSize uint32, gx, gy, gz uint32) {
	if ctx.indirectGateBuf != nil {
		off := ctx.indirectGateAlloc(gx, gy, gz)
		ctx.CmdBindDispatchIndirect(cb, pipe, pushData, pushSize, ctx.indirectGateBuf, off, gx, gy, gz)
		return
	}
	if ctx.Hook != nil {
		ctx.Hook.BeforeDispatch(cb, pipe, gx, gy, gz)
	}
	C.sinf_vk_cmd_bind_dispatch(ctx.c, cb.Handle, C.VkPipeline(pipe.Handle), C.VkPipelineLayout(pipe.Layout),
		pushData, C.uint32_t(pushSize), C.uint32_t(gx), C.uint32_t(gy), C.uint32_t(gz))
	if ctx.Hook != nil {
		ctx.Hook.AfterDispatch(cb, pipe, gx, gy, gz)
	}
}

func (ctx *Context) CmdBindDispatchIndirect(cb *CommandBuffer, pipe *ComputePipeline, pushData unsafe.Pointer, pushSize uint32, indirectBuf *Buffer, offset uint64, approxGX, approxGY, approxGZ uint32) {
	if ctx.Hook != nil {
		ctx.Hook.BeforeDispatch(cb, pipe, approxGX, approxGY, approxGZ)
	}
	C.sinf_vk_cmd_bind_dispatch_indirect(ctx.c, cb.Handle, C.VkPipeline(pipe.Handle), C.VkPipelineLayout(pipe.Layout),
		pushData, C.uint32_t(pushSize), C.VkBuffer(indirectBuf.Handle), C.VkDeviceSize(offset))
	if ctx.Hook != nil {
		ctx.Hook.AfterDispatch(cb, pipe, approxGX, approxGY, approxGZ)
	}
}

func (ctx *Context) CmdBarrierCompute(cb *CommandBuffer) {
	C.sinf_vk_cmd_barrier_compute(ctx.c, cb.Handle)
	if ctx.Hook != nil {
		ctx.Hook.OnBarrier(cb)
	}
}

func (ctx *Context) CmdBarrierComputeIndirect(cb *CommandBuffer) {
	C.sinf_vk_cmd_barrier_compute_indirect(ctx.c, cb.Handle)
	if ctx.Hook != nil {
		ctx.Hook.OnBarrier(cb)
	}
}

func (ctx *Context) CmdBarrierHostToCompute(cb *CommandBuffer) {
	C.sinf_vk_cmd_barrier_host_to_compute(ctx.c, cb.Handle)
	if ctx.Hook != nil {
		ctx.Hook.OnBarrier(cb)
	}
}

type Event struct {
	Handle uint64
}

func (ctx *Context) CreateEvent() (*Event, error) {
	var ev C.VkEvent
	r := C.sinf_vk_create_event(ctx.c, &ev)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateEvent failed: %d", int32(r))
	}
	return &Event{Handle: uint64(ev)}, nil
}

func (ctx *Context) DestroyEvent(ev *Event) {
	if ev != nil && ev.Handle != 0 {
		C.sinf_vk_destroy_event(ctx.c, C.VkEvent(ev.Handle))
		ev.Handle = 0
	}
}

func (ctx *Context) SetEvent(ev *Event) error {
	r := C.sinf_vk_set_event(ctx.c, C.VkEvent(ev.Handle))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkSetEvent failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) ResetEvent(ev *Event) error {
	r := C.sinf_vk_reset_event(ctx.c, C.VkEvent(ev.Handle))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkResetEvent failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) CmdWaitEventHost(cb *CommandBuffer, ev *Event) {
	C.sinf_vk_cmd_wait_event_host(ctx.c, cb.Handle, C.VkEvent(ev.Handle))
}

func (ctx *Context) CmdWaitEventHostNoFlush(cb *CommandBuffer, ev *Event) {
	C.sinf_vk_cmd_wait_event_host_noflush(ctx.c, cb.Handle, C.VkEvent(ev.Handle))
}

func (ctx *Context) CmdCopyBuffer(cb *CommandBuffer, src *Buffer, srcOff uint64, dst *Buffer, dstOff uint64, size uint64) {
	C.sinf_vk_cmd_copy_buffer(ctx.c, cb.Handle, C.VkBuffer(src.Handle), C.VkDeviceSize(srcOff),
		C.VkBuffer(dst.Handle), C.VkDeviceSize(dstOff), C.VkDeviceSize(size))
	if ctx.Hook != nil {
		ctx.Hook.OnCopyBuffer(cb, size)
	}
}

type QueryPool struct {
	Handle uint64
	Count  uint32
}

func (ctx *Context) CreateTimestampPool(count uint32) (*QueryPool, error) {
	var qp C.VkQueryPool
	r := C.sinf_vk_create_timestamp_pool(ctx.c, C.uint32_t(count), &qp)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateQueryPool failed: %d", int32(r))
	}
	return &QueryPool{Handle: uint64(qp), Count: count}, nil
}

func (ctx *Context) DestroyQueryPool(qp *QueryPool) {
	if qp != nil && qp.Handle != 0 {
		C.sinf_vk_destroy_query_pool(ctx.c, C.VkQueryPool(qp.Handle))
		qp.Handle = 0
	}
}

func (ctx *Context) CmdResetQueries(cb *CommandBuffer, qp *QueryPool, first, count uint32) {
	C.sinf_vk_cmd_reset_queries(ctx.c, cb.Handle, C.VkQueryPool(qp.Handle), C.uint32_t(first), C.uint32_t(count))
}

func (ctx *Context) CmdWriteTimestamp(cb *CommandBuffer, stage uint64, qp *QueryPool, query uint32) {
	C.sinf_vk_cmd_write_timestamp(ctx.c, cb.Handle, C.VkFlags64(stage), C.VkQueryPool(qp.Handle), C.uint32_t(query))
}

func (ctx *Context) GetTimestamps(qp *QueryPool, first, count uint32) ([]uint64, error) {
	out := make([]uint64, count)
	r := C.sinf_vk_get_timestamps(ctx.c, C.VkQueryPool(qp.Handle), C.uint32_t(first), C.uint32_t(count), (*C.uint64_t)(unsafe.Pointer(&out[0])))
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkGetQueryPoolResults failed: %d", int32(r))
	}
	return out, nil
}

type TimelineSemaphore struct {
	Handle uint64
}

func (ctx *Context) CreateTimelineSemaphore(initial uint64) (*TimelineSemaphore, error) {
	var sem C.VkSemaphore
	r := C.sinf_vk_create_timeline_semaphore(ctx.c, C.uint64_t(initial), &sem)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateSemaphore(timeline) failed: %d", int32(r))
	}
	return &TimelineSemaphore{Handle: uint64(sem)}, nil
}

func (ctx *Context) DestroySemaphore(s *TimelineSemaphore) {
	if s != nil && s.Handle != 0 {
		C.sinf_vk_destroy_semaphore(ctx.c, C.VkSemaphore(s.Handle))
		s.Handle = 0
	}
}

func (ctx *Context) WaitTimeline(s *TimelineSemaphore, value uint64, timeoutNS uint64) error {
	r := C.sinf_vk_wait_timeline_semaphore(ctx.c, C.VkSemaphore(s.Handle), C.uint64_t(value), C.uint64_t(timeoutNS))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkWaitSemaphores(val=%d) failed: %d", value, int32(r))
	}
	return nil
}

func (ctx *Context) SubmitAndWait(queueIdx uint32, cb *CommandBuffer) error {
	r := C.sinf_vk_submit_and_wait(ctx.c, C.uint32_t(queueIdx), cb.Handle)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit2 failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) SubmitPairAndWait(queueIdx uint32, cb1, cb2 *CommandBuffer) error {
	r := C.sinf_vk_submit_pair_and_wait(ctx.c, C.uint32_t(queueIdx), cb1.Handle, cb2.Handle)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit2(pair) failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) SubmitTimeline(queueIdx uint32, cb *CommandBuffer,
	waitSem *TimelineSemaphore, waitVal uint64, waitStage uint64,
	sigSem *TimelineSemaphore, sigVal uint64, sigStage uint64) error {
	var ws, ss C.VkSemaphore
	if waitSem != nil {
		ws = C.VkSemaphore(waitSem.Handle)
	}
	if sigSem != nil {
		ss = C.VkSemaphore(sigSem.Handle)
	}
	r := C.sinf_vk_submit_timeline(ctx.c, C.uint32_t(queueIdx), cb.Handle,
		ws, C.uint64_t(waitVal), C.VkFlags64(waitStage),
		ss, C.uint64_t(sigVal), C.VkFlags64(sigStage))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueSubmit2(timeline) failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) QueueWaitIdle(queueIdx uint32) error {
	r := C.sinf_vk_queue_wait_idle(ctx.c, C.uint32_t(queueIdx))
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkQueueWaitIdle failed: %d", int32(r))
	}
	return nil
}

func (ctx *Context) DeviceWaitIdle() error {
	r := C.sinf_vk_device_wait_idle(ctx.c)
	if r != C.VK_SUCCESS {
		return fmt.Errorf("vkDeviceWaitIdle failed: %d", int32(r))
	}
	return nil
}

// CreateComputePipelineIndirectBindable creates a compute pipeline marked with
// VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT so it can be bound via VK_EXT_device_generated_commands.
func (ctx *Context) CreateComputePipelineIndirectBindable(spirv []uint32, pushConstSize uint32, reqSubgroupSize uint32) (*ComputePipeline, error) {
	if len(spirv) == 0 {
		return nil, fmt.Errorf("empty SPIR-V module")
	}
	var mod C.VkShaderModule
	var layout C.VkPipelineLayout
	var pipe C.VkPipeline
	r := C.sinf_vk_create_compute_pipeline_ex(ctx.c, (*C.uint32_t)(unsafe.Pointer(&spirv[0])), C.size_t(len(spirv)*4),
		C.uint32_t(pushConstSize), C.uint32_t(reqSubgroupSize), 1, &mod, &layout, &pipe)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("CreateComputePipelineIndirectBindable failed: %d", int32(r))
	}
	return &ComputePipeline{
		Module: uint64(mod),
		Layout: uint64(layout),
		Handle: uint64(pipe),
	}, nil
}

type IndirectExecutionSet struct {
	Handle uint64
}

type IndirectCommandsLayout struct {
	Handle uint64
	Stride uint32
}

type IndirectCommandsToken struct {
	Type     uint32 // DGCTokenExecutionSet, DGCTokenPushConstant, DGCTokenSequenceIndex, DGCTokenDispatch
	Offset   uint32 // Byte offset inside each sequence stride
	PCOffset uint32 // Push constant byte offset (for PushConstant/SequenceIndex)
	PCSize   uint32 // Push constant byte size (for PushConstant/SequenceIndex)
}

type GeneratedCommandsInfo struct {
	ExecSet            *IndirectExecutionSet // nil if using FixedPipe
	FixedPipe          *ComputePipeline      // used when ExecSet == nil
	Layout             *IndirectCommandsLayout
	IndirectAddr       uint64
	IndirectSize       uint64
	PreprocessAddr     uint64
	PreprocessSize     uint64
	MaxSequenceCount   uint32
	SequenceCountAddr  uint64 // 0 for fixed MaxSequenceCount
}

func (ctx *Context) CreateIndirectExecutionSet(initialPipe *ComputePipeline, maxPipelines uint32) (*IndirectExecutionSet, error) {
	if !ctx.Info.HasDeviceGeneratedCommands {
		return nil, fmt.Errorf("VK_EXT_device_generated_commands not supported")
	}
	var set C.VkIndirectExecutionSetEXT
	r := C.sinf_vk_create_indirect_execution_set(ctx.c, C.VkPipeline(initialPipe.Handle), C.uint32_t(maxPipelines), &set)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateIndirectExecutionSetEXT failed: %d", int32(r))
	}
	return &IndirectExecutionSet{Handle: uint64(set)}, nil
}

func (ctx *Context) UpdateIndirectExecutionSetPipelines(set *IndirectExecutionSet, indices []uint32, pipes []*ComputePipeline) {
	if set == nil || len(indices) == 0 || len(indices) != len(pipes) {
		return
	}
	cIdx := make([]C.uint32_t, len(indices))
	cPipes := make([]C.VkPipeline, len(pipes))
	for i := range indices {
		cIdx[i] = C.uint32_t(indices[i])
		cPipes[i] = C.VkPipeline(pipes[i].Handle)
	}
	C.sinf_vk_update_indirect_execution_set_pipelines(ctx.c, C.VkIndirectExecutionSetEXT(set.Handle), C.uint32_t(len(indices)), &cIdx[0], &cPipes[0])
}

func (ctx *Context) DestroyIndirectExecutionSet(set *IndirectExecutionSet) {
	if set != nil && set.Handle != 0 {
		C.sinf_vk_destroy_indirect_execution_set(ctx.c, C.VkIndirectExecutionSetEXT(set.Handle))
		set.Handle = 0
	}
}

func (ctx *Context) CreateIndirectCommandsLayout(usageFlags uint32, stride uint32, pipeLayout *ComputePipeline, tokens []IndirectCommandsToken) (*IndirectCommandsLayout, error) {
	if !ctx.Info.HasDeviceGeneratedCommands {
		return nil, fmt.Errorf("VK_EXT_device_generated_commands not supported")
	}
	if len(tokens) == 0 || len(tokens) > 16 {
		return nil, fmt.Errorf("invalid DGC token count: %d", len(tokens))
	}
	cToks := make([]C.sinf_dgc_token_desc, len(tokens))
	for i, tk := range tokens {
		cToks[i] = C.sinf_dgc_token_desc{
			_type:     C.uint32_t(tk.Type),
			offset:    C.uint32_t(tk.Offset),
			pc_offset: C.uint32_t(tk.PCOffset),
			pc_size:   C.uint32_t(tk.PCSize),
		}
	}
	var pl C.VkPipelineLayout
	if pipeLayout != nil {
		pl = C.VkPipelineLayout(pipeLayout.Layout)
	}
	var out C.VkIndirectCommandsLayoutEXT
	r := C.sinf_vk_create_indirect_commands_layout(ctx.c, C.VkFlags(usageFlags), C.uint32_t(stride), pl, C.uint32_t(len(tokens)), &cToks[0], &out)
	if r != C.VK_SUCCESS {
		return nil, fmt.Errorf("vkCreateIndirectCommandsLayoutEXT failed: %d", int32(r))
	}
	return &IndirectCommandsLayout{Handle: uint64(out), Stride: stride}, nil
}

func (ctx *Context) DestroyIndirectCommandsLayout(layout *IndirectCommandsLayout) {
	if layout != nil && layout.Handle != 0 {
		C.sinf_vk_destroy_indirect_commands_layout(ctx.c, C.VkIndirectCommandsLayoutEXT(layout.Handle))
		layout.Handle = 0
	}
}

func (ctx *Context) GetGeneratedCommandsMemoryRequirements(execSet *IndirectExecutionSet, fixedPipe *ComputePipeline, layout *IndirectCommandsLayout, maxSeqCount uint32) (size uint64, alignment uint64) {
	var es C.VkIndirectExecutionSetEXT
	var fp C.VkPipeline
	if execSet != nil {
		es = C.VkIndirectExecutionSetEXT(execSet.Handle)
	}
	if fixedPipe != nil {
		fp = C.VkPipeline(fixedPipe.Handle)
	}
	var req C.VkMemoryRequirements
	C.sinf_vk_get_generated_commands_mem_req(ctx.c, es, fp, C.VkIndirectCommandsLayoutEXT(layout.Handle), C.uint32_t(maxSeqCount), &req)
	return uint64(req.size), uint64(req.alignment)
}

func (ctx *Context) CmdPreprocessGeneratedCommands(cb *CommandBuffer, stateCB *CommandBuffer, info GeneratedCommandsInfo) {
	var es C.VkIndirectExecutionSetEXT
	var fp C.VkPipeline
	if info.ExecSet != nil {
		es = C.VkIndirectExecutionSetEXT(info.ExecSet.Handle)
	}
	if info.FixedPipe != nil {
		fp = C.VkPipeline(info.FixedPipe.Handle)
	}
	C.sinf_vk_cmd_preprocess_generated_commands(ctx.c, cb.Handle, stateCB.Handle, es, fp, C.VkIndirectCommandsLayoutEXT(info.Layout.Handle),
		C.VkDeviceAddress(info.IndirectAddr), C.VkDeviceSize(info.IndirectSize),
		C.VkDeviceAddress(info.PreprocessAddr), C.VkDeviceSize(info.PreprocessSize),
		C.uint32_t(info.MaxSequenceCount), C.VkDeviceAddress(info.SequenceCountAddr))
}

func (ctx *Context) CmdExecuteGeneratedCommands(cb *CommandBuffer, isPreprocessed bool, info GeneratedCommandsInfo) {
	var es C.VkIndirectExecutionSetEXT
	var fp C.VkPipeline
	if info.ExecSet != nil {
		es = C.VkIndirectExecutionSetEXT(info.ExecSet.Handle)
	}
	if info.FixedPipe != nil {
		fp = C.VkPipeline(info.FixedPipe.Handle)
	}
	var pre C.uint32_t
	if isPreprocessed {
		pre = 1
	}
	C.sinf_vk_cmd_execute_generated_commands(ctx.c, cb.Handle, pre, es, fp, C.VkIndirectCommandsLayoutEXT(info.Layout.Handle),
		C.VkDeviceAddress(info.IndirectAddr), C.VkDeviceSize(info.IndirectSize),
		C.VkDeviceAddress(info.PreprocessAddr), C.VkDeviceSize(info.PreprocessSize),
		C.uint32_t(info.MaxSequenceCount), C.VkDeviceAddress(info.SequenceCountAddr))
}

func (ctx *Context) CmdBarrierComputeToDGC(cb *CommandBuffer) {
	C.sinf_vk_cmd_barrier_compute_to_dgc(ctx.c, cb.Handle)
}

func (ctx *Context) CmdBarrierDGCPreprocessToExecute(cb *CommandBuffer) {
	C.sinf_vk_cmd_barrier_dgc_preprocess_to_execute(ctx.c, cb.Handle)
}
