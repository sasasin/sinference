package spirv

import "fmt"

// NoopComputeShader builds a minimal empty compute shader (for dispatch-gap benchmarking).
func NoopComputeShader(localX uint32) []uint32 {
	m := NewModule()
	m.Capability(CapShader)
	m.Capability(CapVulkanMemoryModel)
	m.Capability(CapPhysicalStorageBufferAddresses)
	m.MemoryModel(AddressingPhysicalStorageBuffer64, MemoryModelVulkan)

	tVoid := m.TypeVoid()
	tFn := m.TypeFunction(tVoid)

	fn := m.NewID()
	m.EntryPoint(ExecModelGLCompute, fn, "main")
	m.ExecutionMode(fn, ExecModeLocalSize, localX, 1, 1)

	lbl := m.NewID()
	m.Op(OpFunction, tVoid, fn, FuncControlNone, tFn)
	m.Op(OpLabel, lbl)
	m.Op(OpReturn)
	m.Op(OpFunctionEnd)
	return m.Build()
}

// FillU32PushConst matches the push constant layout of FillU32Shader.
type FillU32PushConst struct {
	DstAddr uint64
	Seed    uint32
	Count   uint32
}

// FillU32Shader writes dst[gid] = gid ^ seed for gid < count (for sparse buffer read/write verification).
func FillU32Shader(localX uint32) []uint32 {
	m := NewModule()
	m.Capability(CapShader)
	m.Capability(CapInt64)
	m.Capability(CapVulkanMemoryModel)
	m.Capability(CapPhysicalStorageBufferAddresses)
	m.MemoryModel(AddressingPhysicalStorageBuffer64, MemoryModelVulkan)

	tVoid := m.TypeVoid()
	tBool := m.TypeBool()
	tU32 := m.TypeInt(32, 0)
	tU64 := m.TypeInt(64, 0)
	tVec3U32 := m.TypeVector(tU32, 3)
	tFn := m.TypeFunction(tVoid)

	// Push constants struct: { uint64 dstAddr; uint32 seed; uint32 count; }
	tPC := m.TypeStruct(tU64, tU32, tU32)
	m.Decorate(tPC, DecBlock)
	m.MemberDecorate(tPC, 0, DecOffset, 0)
	m.MemberDecorate(tPC, 1, DecOffset, 8)
	m.MemberDecorate(tPC, 2, DecOffset, 12)
	tPtrPC := m.TypePointer(StoragePushConstant, tPC)
	tPtrPCU64 := m.TypePointer(StoragePushConstant, tU64)
	tPtrPCU32 := m.TypePointer(StoragePushConstant, tU32)
	vPC := m.GlobalVar(tPtrPC, StoragePushConstant)

	// BuiltIn GlobalInvocationId
	tPtrInVec3 := m.TypePointer(StorageInput, tVec3U32)
	vGID := m.GlobalVar(tPtrInVec3, StorageInput)
	m.Decorate(vGID, DecBuiltIn, BuiltInGlobalInvocationId)

	// PhysicalStorageBuffer runtime array of uint32
	tArrU32 := m.TypeRuntimeArray(tU32, 4)
	tBufU32 := m.TypeStruct(tArrU32)
	m.Decorate(tBufU32, DecBlock)
	m.MemberDecorate(tBufU32, 0, DecOffset, 0)
	tPtrBuf := m.TypePointer(StoragePhysicalStorageBuffer, tBufU32)
	tPtrElem := m.TypePointer(StoragePhysicalStorageBuffer, tU32)

	c0 := m.ConstantU32(tU32, 0)
	c1 := m.ConstantU32(tU32, 1)
	c2 := m.ConstantU32(tU32, 2)

	fn := m.NewID()
	m.EntryPoint(ExecModelGLCompute, fn, "main", vPC, vGID)
	m.ExecutionMode(fn, ExecModeLocalSize, localX, 1, 1)

	lblEntry := m.NewID()
	lblBody := m.NewID()
	lblEnd := m.NewID()

	m.Op(OpFunction, tVoid, fn, FuncControlNone, tFn)
	m.Op(OpLabel, lblEntry)

	gidVec := m.NewID()
	m.Op(OpLoad, tVec3U32, gidVec, vGID)
	gid := m.NewID()
	m.Op(OpCompositeExtract, tU32, gid, gidVec, 0)

	pCount := m.NewID()
	m.Op(OpAccessChain, tPtrPCU32, pCount, vPC, c2)
	count := m.NewID()
	m.Op(OpLoad, tU32, count, pCount)

	cmp := m.NewID()
	m.Op(OpULessThan, tBool, cmp, gid, count)
	m.Op(OpSelectionMerge, lblEnd, 0)
	m.Op(OpBranchConditional, cmp, lblBody, lblEnd)

	m.Op(OpLabel, lblBody)
	pAddr := m.NewID()
	m.Op(OpAccessChain, tPtrPCU64, pAddr, vPC, c0)
	addr := m.NewID()
	m.Op(OpLoad, tU64, addr, pAddr)

	pSeed := m.NewID()
	m.Op(OpAccessChain, tPtrPCU32, pSeed, vPC, c1)
	seed := m.NewID()
	m.Op(OpLoad, tU32, seed, pSeed)

	bufPtr := m.NewID()
	m.Op(OpConvertUToPtr, tPtrBuf, bufPtr, addr)
	elemPtr := m.NewID()
	m.Op(OpAccessChain, tPtrElem, elemPtr, bufPtr, c0, gid)

	val := m.NewID()
	m.Op(OpBitwiseXor, tU32, val, gid, seed)
	m.Op(OpStore, elemPtr, val, MemAccessAligned, 4)
	m.Op(OpBranch, lblEnd)

	m.Op(OpLabel, lblEnd)
	m.Op(OpReturn)
	m.Op(OpFunctionEnd)
	return m.Build()
}

// CopyVec4PushConst matches the push constant layout of CopyVec4Shader.
type CopyVec4PushConst struct {
	SrcAddr uint64
	DstAddr uint64
	Count   uint32 // number of uvec4 (16-byte) elements
	Stride  uint32 // total grid threads (gridX * localX)
}

// CopyVec4Shader copies Count 16-byte uvec4 elements from SrcAddr to DstAddr using a grid-stride loop.
func CopyVec4Shader(localX uint32) []uint32 {
	m := NewModule()
	m.Capability(CapShader)
	m.Capability(CapInt64)
	m.Capability(CapVulkanMemoryModel)
	m.Capability(CapPhysicalStorageBufferAddresses)
	m.MemoryModel(AddressingPhysicalStorageBuffer64, MemoryModelVulkan)

	tVoid := m.TypeVoid()
	tBool := m.TypeBool()
	tU32 := m.TypeInt(32, 0)
	tU64 := m.TypeInt(64, 0)
	tVec3U32 := m.TypeVector(tU32, 3)
	tVec4U32 := m.TypeVector(tU32, 4)
	tFn := m.TypeFunction(tVoid)

	// Push constants: { u64 src, u64 dst, u32 count, u32 stride }
	tPC := m.TypeStruct(tU64, tU64, tU32, tU32)
	m.Decorate(tPC, DecBlock)
	m.MemberDecorate(tPC, 0, DecOffset, 0)
	m.MemberDecorate(tPC, 1, DecOffset, 8)
	m.MemberDecorate(tPC, 2, DecOffset, 16)
	m.MemberDecorate(tPC, 3, DecOffset, 20)
	tPtrPC := m.TypePointer(StoragePushConstant, tPC)
	tPtrPCU64 := m.TypePointer(StoragePushConstant, tU64)
	tPtrPCU32 := m.TypePointer(StoragePushConstant, tU32)
	vPC := m.GlobalVar(tPtrPC, StoragePushConstant)

	tPtrInVec3 := m.TypePointer(StorageInput, tVec3U32)
	vGID := m.GlobalVar(tPtrInVec3, StorageInput)
	m.Decorate(vGID, DecBuiltIn, BuiltInGlobalInvocationId)

	tArr := m.TypeRuntimeArray(tVec4U32, 16)
	tBuf := m.TypeStruct(tArr)
	m.Decorate(tBuf, DecBlock)
	m.MemberDecorate(tBuf, 0, DecOffset, 0)
	tPtrBuf := m.TypePointer(StoragePhysicalStorageBuffer, tBuf)
	tPtrElem := m.TypePointer(StoragePhysicalStorageBuffer, tVec4U32)

	c0 := m.ConstantU32(tU32, 0)
	c1 := m.ConstantU32(tU32, 1)
	c2 := m.ConstantU32(tU32, 2)
	c3 := m.ConstantU32(tU32, 3)

	fn := m.NewID()
	m.EntryPoint(ExecModelGLCompute, fn, "main", vPC, vGID)
	m.ExecutionMode(fn, ExecModeLocalSize, localX, 1, 1)

	lblEntry := m.NewID()
	lblHdr := m.NewID()
	lblBody := m.NewID()
	lblCont := m.NewID()
	lblExit := m.NewID()

	m.Op(OpFunction, tVoid, fn, FuncControlNone, tFn)
	m.Op(OpLabel, lblEntry)

	gidVec := m.NewID()
	m.Op(OpLoad, tVec3U32, gidVec, vGID)
	gid := m.NewID()
	m.Op(OpCompositeExtract, tU32, gid, gidVec, 0)

	pSrc := m.NewID()
	m.Op(OpAccessChain, tPtrPCU64, pSrc, vPC, c0)
	srcAddr := m.NewID()
	m.Op(OpLoad, tU64, srcAddr, pSrc)

	pDst := m.NewID()
	m.Op(OpAccessChain, tPtrPCU64, pDst, vPC, c1)
	dstAddr := m.NewID()
	m.Op(OpLoad, tU64, dstAddr, pDst)

	pCnt := m.NewID()
	m.Op(OpAccessChain, tPtrPCU32, pCnt, vPC, c2)
	count := m.NewID()
	m.Op(OpLoad, tU32, count, pCnt)

	pStr := m.NewID()
	m.Op(OpAccessChain, tPtrPCU32, pStr, vPC, c3)
	stride := m.NewID()
	m.Op(OpLoad, tU32, stride, pStr)

	srcBuf := m.NewID()
	m.Op(OpConvertUToPtr, tPtrBuf, srcBuf, srcAddr)
	dstBuf := m.NewID()
	m.Op(OpConvertUToPtr, tPtrBuf, dstBuf, dstAddr)
	m.Op(OpBranch, lblHdr)

	m.Op(OpLabel, lblHdr)
	phiI := m.NewID()
	nextI := m.NewID()
	m.Op(OpPhi, tU32, phiI, gid, lblEntry, nextI, lblCont)
	cond := m.NewID()
	m.Op(OpULessThan, tBool, cond, phiI, count)
	m.Op(OpLoopMerge, lblExit, lblCont, LoopControlNone)
	m.Op(OpBranchConditional, cond, lblBody, lblExit)

	m.Op(OpLabel, lblBody)
	peSrc := m.NewID()
	m.Op(OpAccessChain, tPtrElem, peSrc, srcBuf, c0, phiI)
	val := m.NewID()
	m.Op(OpLoad, tVec4U32, val, peSrc, MemAccessAligned|MemAccessNontemporal, 16)
	peDst := m.NewID()
	m.Op(OpAccessChain, tPtrElem, peDst, dstBuf, c0, phiI)
	m.Op(OpStore, peDst, val, MemAccessAligned|MemAccessNontemporal, 16)
	m.Op(OpBranch, lblCont)

	m.Op(OpLabel, lblCont)
	m.Op(OpIAdd, tU32, nextI, phiI, stride)
	m.Op(OpBranch, lblHdr)

	m.Op(OpLabel, lblExit)
	m.Op(OpReturn)
	m.Op(OpFunctionEnd)
	return m.Build()
}

// CoopMatMode identifies a 16x16x16 Cooperative Matrix precision mode to benchmark.
type CoopMatMode int

const (
	CoopFP16toFP32 CoopMatMode = iota
	CoopFP16toFP16
	CoopBF16toFP32
	CoopS8toS32
	CoopU8xS8toS32
	CoopFP8E4M3toFP32
	CoopFP8E5M2toFP32
)

func (c CoopMatMode) String() string {
	switch c {
	case CoopFP16toFP32:
		return "FP16xFP16->FP32"
	case CoopFP16toFP16:
		return "FP16xFP16->FP16"
	case CoopBF16toFP32:
		return "BF16xBF16->FP32"
	case CoopS8toS32:
		return "S8xS8->S32"
	case CoopU8xS8toS32:
		return "U8xS8->S32"
	case CoopFP8E4M3toFP32:
		return "FP8_E4M3xFP8_E4M3->FP32"
	case CoopFP8E5M2toFP32:
		return "FP8_E5M2xFP8_E5M2->FP32"
	default:
		return fmt.Sprintf("CoopMatMode(%d)", int(c))
	}
}

// CoopMatBenchPushConst matches the push constant layout of CoopMatBenchShader.
type CoopMatBenchPushConst struct {
	AddrA uint64
	AddrB uint64
	AddrC uint64
	Iters uint32
	Pad   uint32
}

// CoopMatBenchShader generates a register-resident 16x16x16 Cooperative Matrix throughput benchmark shader.
// Each workgroup has 4 subgroups (local_size_x = 128, Wave32 required).
// Each subgroup executes 4 independent 16x16x16 WMMA operations per loop iteration (2x2 register tiles)
// to saturate the RDNA4 WMMA pipelines, then stores C0+C1+C2+C3 to AddrC[wgId * 256] (only wg0 writes or per-wg offset).
// Total ops per dispatch = workgroups * 4(subgroups) * 4(tiles) * iters * (2 * 16 * 16 * 16).
func CoopMatBenchShader(mode CoopMatMode, localX uint32) ([]uint32, error) {
	if localX == 0 || localX%32 != 0 {
		return nil, fmt.Errorf("localX must be a positive multiple of 32, got %d", localX)
	}
	m := NewModule()
	m.Capability(CapShader)
	m.Capability(CapInt64)
	m.Capability(CapVulkanMemoryModel)
	m.Capability(CapPhysicalStorageBufferAddresses)
	m.Capability(CapCooperativeMatrixKHR)

	switch mode {
	case CoopFP16toFP32, CoopFP16toFP16:
		m.Capability(CapFloat16)
		m.Capability(CapStorageBuffer16BitAccess)
	case CoopBF16toFP32:
		m.Capability(CapBFloat16TypeKHR)
		m.Capability(CapBFloat16CooperativeMatrixKHR)
		m.Capability(CapStorageBuffer16BitAccess)
		m.Extension("SPV_KHR_bfloat16")
	case CoopS8toS32, CoopU8xS8toS32:
		m.Capability(CapInt8)
		m.Capability(CapStorageBuffer8BitAccess)
	case CoopFP8E4M3toFP32, CoopFP8E5M2toFP32:
		m.Capability(CapFloat8EXT)
		m.Capability(CapFloat8CooperativeMatrixEXT)
		m.Capability(CapStorageBuffer8BitAccess)
		m.Extension("SPV_EXT_float8")
	default:
		return nil, fmt.Errorf("unsupported CoopMatMode %v", mode)
	}
	m.Extension("SPV_KHR_cooperative_matrix")
	m.MemoryModel(AddressingPhysicalStorageBuffer64, MemoryModelVulkan)

	tVoid := m.TypeVoid()
	tBool := m.TypeBool()
	tU32 := m.TypeInt(32, 0)
	tU64 := m.TypeInt(64, 0)
	tVec3U32 := m.TypeVector(tU32, 3)
	tFn := m.TypeFunction(tVoid)

	var tA, tB, tC uint32
	var strideA, strideB, strideC uint32
	var matOps uint32
	var isIntAcc bool

	switch mode {
	case CoopFP16toFP32:
		tF16 := m.TypeFloat(16)
		tF32 := m.TypeFloat(32)
		tA, tB, tC = tF16, tF16, tF32
		strideA, strideB, strideC = 2, 2, 4
	case CoopFP16toFP16:
		tF16 := m.TypeFloat(16)
		tA, tB, tC = tF16, tF16, tF16
		strideA, strideB, strideC = 2, 2, 2
	case CoopBF16toFP32:
		tBF16 := m.TypeFloatEncoded(16, FPEncodingBFloat16KHR)
		tF32 := m.TypeFloat(32)
		tA, tB, tC = tBF16, tBF16, tF32
		strideA, strideB, strideC = 2, 2, 4
	case CoopS8toS32:
		tS8 := m.TypeInt(8, 1)
		tS32 := m.TypeInt(32, 1)
		tA, tB, tC = tS8, tS8, tS32
		strideA, strideB, strideC = 1, 1, 4
		matOps = CoopOpASigned | CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
		isIntAcc = true
	case CoopU8xS8toS32:
		tU8 := m.TypeInt(8, 0)
		tS8 := m.TypeInt(8, 1)
		tS32 := m.TypeInt(32, 1)
		tA, tB, tC = tU8, tS8, tS32
		strideA, strideB, strideC = 1, 1, 4
		matOps = CoopOpBSigned | CoopOpCSigned | CoopOpRSigned
		isIntAcc = true
	case CoopFP8E4M3toFP32:
		tFP8 := m.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
		tF32 := m.TypeFloat(32)
		tA, tB, tC = tFP8, tFP8, tF32
		strideA, strideB, strideC = 1, 1, 4
	case CoopFP8E5M2toFP32:
		tFP8 := m.TypeFloatEncoded(8, FPEncodingFloat8E5M2EXT)
		tF32 := m.TypeFloat(32)
		tA, tB, tC = tFP8, tFP8, tF32
		strideA, strideB, strideC = 1, 1, 4
	}

	c0 := m.ConstantU32(tU32, 0)
	c1 := m.ConstantU32(tU32, 1)
	c2 := m.ConstantU32(tU32, 2)
	c3 := m.ConstantU32(tU32, 3)
	c16 := m.ConstantU32(tU32, 16)
	c256 := m.ConstantU32(tU32, 256)
	cScopeSub := m.ConstantU32(tU32, ScopeSubgroup)
	cUseA := m.ConstantU32(tU32, CoopUseMatrixA)
	cUseB := m.ConstantU32(tU32, CoopUseMatrixB)
	cUseC := m.ConstantU32(tU32, CoopUseAccumulator)
	cRowMajor := m.ConstantU32(tU32, CoopLayoutRowMajor)

	tMatA := m.TypeCoopMatrix(tA, cScopeSub, c16, c16, cUseA)
	tMatB := m.TypeCoopMatrix(tB, cScopeSub, c16, c16, cUseB)
	tMatC := m.TypeCoopMatrix(tC, cScopeSub, c16, c16, cUseC)
	cNullC := m.ConstantNull(tMatC)

	// Push constants: { u64 addrA, u64 addrB, u64 addrC, u32 iters, u32 pad }
	tPC := m.TypeStruct(tU64, tU64, tU64, tU32, tU32)
	m.Decorate(tPC, DecBlock)
	m.MemberDecorate(tPC, 0, DecOffset, 0)
	m.MemberDecorate(tPC, 1, DecOffset, 8)
	m.MemberDecorate(tPC, 2, DecOffset, 16)
	m.MemberDecorate(tPC, 3, DecOffset, 24)
	m.MemberDecorate(tPC, 4, DecOffset, 28)
	tPtrPC := m.TypePointer(StoragePushConstant, tPC)
	tPtrPCU64 := m.TypePointer(StoragePushConstant, tU64)
	tPtrPCU32 := m.TypePointer(StoragePushConstant, tU32)
	vPC := m.GlobalVar(tPtrPC, StoragePushConstant)

	// BuiltIn WorkgroupId
	tPtrInVec3 := m.TypePointer(StorageInput, tVec3U32)
	vWGID := m.GlobalVar(tPtrInVec3, StorageInput)
	m.Decorate(vWGID, DecBuiltIn, BuiltInWorkgroupId)

	// Buffer pointer types for A, B, C
	makeBufTypes := func(elemT uint32, stride uint32) (uint32, uint32) {
		arr := m.TypeRuntimeArray(elemT, stride)
		st := m.TypeStruct(arr)
		m.Decorate(st, DecBlock)
		m.MemberDecorate(st, 0, DecOffset, 0)
		return m.TypePointer(StoragePhysicalStorageBuffer, st), m.TypePointer(StoragePhysicalStorageBuffer, elemT)
	}
	tPtrBufA, tPtrElemA := makeBufTypes(tA, strideA)
	tPtrBufB, tPtrElemB := makeBufTypes(tB, strideB)
	tPtrBufC, tPtrElemC := makeBufTypes(tC, strideC)

	fn := m.NewID()
	m.EntryPoint(ExecModelGLCompute, fn, "main", vPC, vWGID)
	m.ExecutionMode(fn, ExecModeLocalSize, localX, 1, 1)

	lblEntry := m.NewID()
	lblLoopHdr := m.NewID()
	lblLoopBody := m.NewID()
	lblLoopCont := m.NewID()
	lblExit := m.NewID()

	m.Op(OpFunction, tVoid, fn, FuncControlNone, tFn)
	m.Op(OpLabel, lblEntry)

	// Load push constants
	pAddrA := m.NewID()
	m.Op(OpAccessChain, tPtrPCU64, pAddrA, vPC, c0)
	addrA := m.NewID()
	m.Op(OpLoad, tU64, addrA, pAddrA)

	pAddrB := m.NewID()
	m.Op(OpAccessChain, tPtrPCU64, pAddrB, vPC, c1)
	addrB := m.NewID()
	m.Op(OpLoad, tU64, addrB, pAddrB)

	pAddrC := m.NewID()
	m.Op(OpAccessChain, tPtrPCU64, pAddrC, vPC, c2)
	addrC := m.NewID()
	m.Op(OpLoad, tU64, addrC, pAddrC)

	pIters := m.NewID()
	m.Op(OpAccessChain, tPtrPCU32, pIters, vPC, c3)
	iters := m.NewID()
	m.Op(OpLoad, tU32, iters, pIters)

	// Convert BDA to pointers and load A0, A1 (offset 0 and 256), B0, B1 (offset 0 and 256)
	bufA := m.NewID()
	m.Op(OpConvertUToPtr, tPtrBufA, bufA, addrA)
	ptrA0 := m.NewID()
	m.Op(OpAccessChain, tPtrElemA, ptrA0, bufA, c0, c0)
	ptrA1 := m.NewID()
	m.Op(OpAccessChain, tPtrElemA, ptrA1, bufA, c0, c256)

	bufB := m.NewID()
	m.Op(OpConvertUToPtr, tPtrBufB, bufB, addrB)
	ptrB0 := m.NewID()
	m.Op(OpAccessChain, tPtrElemB, ptrB0, bufB, c0, c0)
	ptrB1 := m.NewID()
	m.Op(OpAccessChain, tPtrElemB, ptrB1, bufB, c0, c256)

	matA0 := m.NewID()
	m.Op(OpCooperativeMatrixLoadKHR, tMatA, matA0, ptrA0, cRowMajor, c16, MemAccessAligned, 16)
	matA1 := m.NewID()
	m.Op(OpCooperativeMatrixLoadKHR, tMatA, matA1, ptrA1, cRowMajor, c16, MemAccessAligned, 16)
	matB0 := m.NewID()
	m.Op(OpCooperativeMatrixLoadKHR, tMatB, matB0, ptrB0, cRowMajor, c16, MemAccessAligned, 16)
	matB1 := m.NewID()
	m.Op(OpCooperativeMatrixLoadKHR, tMatB, matB1, ptrB1, cRowMajor, c16, MemAccessAligned, 16)

	m.Op(OpBranch, lblLoopHdr)

	// Loop header with Phi nodes for i, acc0..acc3
	m.Op(OpLabel, lblLoopHdr)
	phiI := m.NewID()
	phiC0 := m.NewID()
	phiC1 := m.NewID()
	phiC2 := m.NewID()
	phiC3 := m.NewID()
	nextI := m.NewID()
	nextC0 := m.NewID()
	nextC1 := m.NewID()
	nextC2 := m.NewID()
	nextC3 := m.NewID()

	m.Op(OpPhi, tU32, phiI, c0, lblEntry, nextI, lblLoopCont)
	m.Op(OpPhi, tMatC, phiC0, cNullC, lblEntry, nextC0, lblLoopCont)
	m.Op(OpPhi, tMatC, phiC1, cNullC, lblEntry, nextC1, lblLoopCont)
	m.Op(OpPhi, tMatC, phiC2, cNullC, lblEntry, nextC2, lblLoopCont)
	m.Op(OpPhi, tMatC, phiC3, cNullC, lblEntry, nextC3, lblLoopCont)

	cond := m.NewID()
	m.Op(OpULessThan, tBool, cond, phiI, iters)
	m.Op(OpLoopMerge, lblExit, lblLoopCont, LoopControlNone)
	m.Op(OpBranchConditional, cond, lblLoopBody, lblExit)

	// Loop body: 4 independent 16x16x16 WMMA ops (2x2 tile)
	m.Op(OpLabel, lblLoopBody)
	emitMMA := func(dst, a, b, c uint32) {
		if matOps != 0 {
			m.Op(OpCooperativeMatrixMulAddKHR, tMatC, dst, a, b, c, matOps)
		} else {
			m.Op(OpCooperativeMatrixMulAddKHR, tMatC, dst, a, b, c)
		}
	}
	emitMMA(nextC0, matA0, matB0, phiC0)
	emitMMA(nextC1, matA0, matB1, phiC1)
	emitMMA(nextC2, matA1, matB0, phiC2)
	emitMMA(nextC3, matA1, matB1, phiC3)
	m.Op(OpBranch, lblLoopCont)

	// Continue block
	m.Op(OpLabel, lblLoopCont)
	m.Op(OpIAdd, tU32, nextI, phiI, c1)
	m.Op(OpBranch, lblLoopHdr)

	// Exit: combine acc0+acc1+acc2+acc3 and store to AddrC[wgId.x * 256]
	m.Op(OpLabel, lblExit)
	addOp := OpFAdd
	if isIntAcc {
		addOp = OpIAdd
	}
	sum01 := m.NewID()
	m.Op(addOp, tMatC, sum01, phiC0, phiC1)
	sum23 := m.NewID()
	m.Op(addOp, tMatC, sum23, phiC2, phiC3)
	sumAll := m.NewID()
	m.Op(addOp, tMatC, sumAll, sum01, sum23)

	wgVec := m.NewID()
	m.Op(OpLoad, tVec3U32, wgVec, vWGID)
	wgX := m.NewID()
	m.Op(OpCompositeExtract, tU32, wgX, wgVec, 0)
	outOff := m.NewID()
	m.Op(OpIMul, tU32, outOff, wgX, c256)

	bufC := m.NewID()
	m.Op(OpConvertUToPtr, tPtrBufC, bufC, addrC)
	ptrC := m.NewID()
	m.Op(OpAccessChain, tPtrElemC, ptrC, bufC, c0, outOff)
	m.Op(OpCooperativeMatrixStoreKHR, ptrC, sumAll, cRowMajor, c16, MemAccessAligned, 16)

	m.Op(OpReturn)
	m.Op(OpFunctionEnd)
	return m.Build(), nil
}
