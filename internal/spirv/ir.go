package spirv

import "math"

// Additional SPIR-V 1.6 opcodes, capabilities, builtins, and GLSL.std.450 instructions.
const (
	OpTypeArray             uint16 = 28
	OpConstantComposite     uint16 = 44
	OpCompositeConstruct    uint16 = 80
	OpConvertFToS           uint16 = 110
	OpConvertSToF           uint16 = 111
	OpConvertUToF           uint16 = 112
	OpUConvert              uint16 = 113
	OpSConvert              uint16 = 114
	OpBitcast               uint16 = 124
	OpSNegate               uint16 = 126
	OpFNegate               uint16 = 127
	OpISub                  uint16 = 130
	OpFSub                  uint16 = 131
	OpUDiv                  uint16 = 134
	OpSDiv                  uint16 = 135
	OpFDiv                  uint16 = 136
	OpUMod                  uint16 = 137
	OpLogicalOr             uint16 = 166
	OpLogicalAnd            uint16 = 167
	OpLogicalNot            uint16 = 168
	OpSelect                uint16 = 169
	OpIEqual                uint16 = 170
	OpINotEqual             uint16 = 171
	OpUGreaterThan          uint16 = 172
	OpSGreaterThan          uint16 = 173
	OpUGreaterThanEqual     uint16 = 174
	OpSLessThan             uint16 = 177
	OpFOrdEqual             uint16 = 180
	OpFOrdNotEqual          uint16 = 182
	OpFOrdLessThan          uint16 = 184
	OpFOrdGreaterThan       uint16 = 186
	OpFOrdLessThanEqual     uint16 = 188
	OpFOrdGreaterThanEqual  uint16 = 190
	OpShiftRightLogical     uint16 = 194
	OpShiftRightArithmetic  uint16 = 195
	OpShiftLeftLogical      uint16 = 196
	OpBitwiseOr             uint16 = 197
	OpBitwiseAnd            uint16 = 199
	OpBitFieldSExtract      uint16 = 202
	OpBitFieldUExtract      uint16 = 203
	OpControlBarrier        uint16 = 224
	OpAtomicIAdd            uint16 = 234
	OpAtomicOr              uint16 = 241
	OpGroupNonUniformShuffle    uint16 = 345
	OpGroupNonUniformShuffleXor uint16 = 346
	OpGroupNonUniformIAdd       uint16 = 349
	OpGroupNonUniformFAdd       uint16 = 350
	OpGroupNonUniformUMin       uint16 = 354
	OpGroupNonUniformFMax       uint16 = 358
	OpSDot                      uint16 = 4450

	CapFloat64                   uint32 = 10
	CapGroupNonUniform           uint32 = 61
	CapGroupNonUniformArithmetic uint32 = 63
	CapGroupNonUniformBallot     uint32 = 64
	CapGroupNonUniformShuffle    uint32 = 65
	CapDotProduct                uint32 = 6019
	CapDotProductInput4x8Packed  uint32 = 6018

	PackedVectorFormat4x8Bit uint32 = 0

	StorageWorkgroup uint32 = 4

	BuiltInLocalInvocationId         uint32 = 27
	BuiltInLocalInvocationIndex      uint32 = 29
	BuiltInSubgroupLocalInvocationId uint32 = 41

	ScopeWorkgroup uint32 = 2

	MemSemAcquireRelease uint32 = 0x8
	MemSemWorkgroupMem   uint32 = 0x100

	GroupOpReduce        uint32 = 0
	GroupOpInclusiveScan uint32 = 1
	GroupOpExclusiveScan uint32 = 2

	// GLSL.std.450 instruction numbers
	GLSLFAbs           uint32 = 4
	GLSLSin            uint32 = 13
	GLSLCos            uint32 = 14
	GLSLExp            uint32 = 27
	GLSLExp2           uint32 = 29
	GLSLLog            uint32 = 28
	GLSLSqrt           uint32 = 31
	GLSLUMin           uint32 = 38
	GLSLFMax           uint32 = 40
	GLSLFma            uint32 = 50
	GLSLPackHalf2x16   uint32 = 58
	GLSLUnpackHalf2x16 uint32 = 62
)

// ExtInstImport adds an OpExtInstImport in the module header (emitted strictly after all OpExtension).
func (m *Module) ExtInstImport(name string) uint32 {
	id := m.NewID()
	w := append([]uint32{id}, encodeString(name)...)
	emit(&m.extImports, OpExtInstImport, w...)
	return id
}

func (m *Module) TypeArray(elemType, lenConstID uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeArray, id, elemType, lenConstID)
	return id
}

func (m *Module) ConstantF32(typeID uint32, val float32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpConstant, typeID, id, math.Float32bits(val))
	return id
}

func (m *Module) ConstantS32(typeID uint32, val int32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpConstant, typeID, id, uint32(val))
	return id
}

func (m *Module) ConstantU64(typeID uint32, val uint64) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpConstant, typeID, id, uint32(val), uint32(val>>32))
	return id
}

func (m *Module) ConstantF64(typeID uint32, val float64) uint32 {
	bits := math.Float64bits(val)
	id := m.NewID()
	emit(&m.typesConsts, OpConstant, typeID, id, uint32(bits), uint32(bits>>32))
	return id
}

// KernelBuilder provides ergonomic SSA construction for Wave32 BDA compute shaders.
type KernelBuilder struct {
	M    *Module
	GLSL uint32

	TVoid, TBool             uint32
	TU32, TS32, TU64         uint32
	TU8, TS8, TU16           uint32
	TF32, TF64, TVec2F32, TVec3U32, TVec4F32, TVec4U32 uint32

	C0, C1, C2, C3, C4, C5, C6, C7, C8, C16, C32 uint32
	CF0, CF1, CFHalf, CFQuarter                  uint32
	CScopeSub, CScopeWG, CSemWG                  uint32

	// BDA runtime-array buffer pointer types
	PtrBufF32, PtrF32   uint32
	PtrBufVec4F32, PtrVec4F32 uint32
	PtrBufU32, PtrU32   uint32
	PtrBufVec4U32, PtrVec4U32 uint32
	PtrBufU16, PtrU16   uint32
	PtrBufU8, PtrU8     uint32
	PtrBufS8, PtrS8     uint32
	PtrBufU64, PtrU64   uint32
	PtrBufF64, PtrF64   uint32

	// Push constants
	VPC       uint32
	PCFields  []uint32 // pointer type for each push-constant struct member
	IfaceVars []uint32

	VWGID, VLID, VGID, VLIdx, VSubLane uint32
	curBlock                           uint32
}

// NewKernelBuilder creates a Wave32 BDA compute module with common types, constants, and builtins.
func NewKernelBuilder(localX uint32, pcFieldTypes []uint32, pcOffsets []uint32, useSubgroup bool) *KernelBuilder {
	m := NewModule()
	m.Capability(CapShader)
	m.Capability(CapInt64)
	m.Capability(CapInt16)
	m.Capability(CapInt8)
	m.Capability(CapStorageBuffer8BitAccess)
	m.Capability(CapStorageBuffer16BitAccess)
	m.Capability(CapVulkanMemoryModel)
	m.Capability(CapPhysicalStorageBufferAddresses)
	if useSubgroup {
		m.Capability(CapGroupNonUniform)
		m.Capability(CapGroupNonUniformArithmetic)
		m.Capability(CapGroupNonUniformShuffle)
	}
	glsl := m.ExtInstImport("GLSL.std.450")
	m.MemoryModel(AddressingPhysicalStorageBuffer64, MemoryModelVulkan)

	kb := &KernelBuilder{M: m, GLSL: glsl}
	kb.TVoid = m.TypeVoid()
	kb.TBool = m.TypeBool()
	kb.TU32 = m.TypeInt(32, 0)
	kb.TS32 = m.TypeInt(32, 1)
	kb.TU64 = m.TypeInt(64, 0)
	kb.TU8 = m.TypeInt(8, 0)
	kb.TS8 = m.TypeInt(8, 1)
	kb.TU16 = m.TypeInt(16, 0)
	kb.TF32 = m.TypeFloat(32)
	kb.TVec2F32 = m.TypeVector(kb.TF32, 2)
	kb.TVec3U32 = m.TypeVector(kb.TU32, 3)
	kb.TVec4F32 = m.TypeVector(kb.TF32, 4)
	kb.TVec4U32 = m.TypeVector(kb.TU32, 4)

	kb.C0 = m.ConstantU32(kb.TU32, 0)
	kb.C1 = m.ConstantU32(kb.TU32, 1)
	kb.C2 = m.ConstantU32(kb.TU32, 2)
	kb.C3 = m.ConstantU32(kb.TU32, 3)
	kb.C4 = m.ConstantU32(kb.TU32, 4)
	kb.C5 = m.ConstantU32(kb.TU32, 5)
	kb.C6 = m.ConstantU32(kb.TU32, 6)
	kb.C7 = m.ConstantU32(kb.TU32, 7)
	kb.C8 = m.ConstantU32(kb.TU32, 8)
	kb.C16 = m.ConstantU32(kb.TU32, 16)
	kb.C32 = m.ConstantU32(kb.TU32, 32)
	kb.CF0 = m.ConstantF32(kb.TF32, 0.0)
	kb.CF1 = m.ConstantF32(kb.TF32, 1.0)
	kb.CFHalf = m.ConstantF32(kb.TF32, 0.5)
	kb.CFQuarter = m.ConstantF32(kb.TF32, 0.25)
	kb.CScopeSub = m.ConstantU32(kb.TU32, ScopeSubgroup)
	kb.CScopeWG = m.ConstantU32(kb.TU32, ScopeWorkgroup)
	kb.CSemWG = m.ConstantU32(kb.TU32, MemSemAcquireRelease|MemSemWorkgroupMem)

	makeBDA := func(elemT uint32, stride uint32) (uint32, uint32) {
		arr := m.TypeRuntimeArray(elemT, stride)
		st := m.TypeStruct(arr)
		m.Decorate(st, DecBlock)
		m.MemberDecorate(st, 0, DecOffset, 0)
		return m.TypePointer(StoragePhysicalStorageBuffer, st), m.TypePointer(StoragePhysicalStorageBuffer, elemT)
	}
	kb.PtrBufF32, kb.PtrF32 = makeBDA(kb.TF32, 4)
	kb.PtrBufVec4F32, kb.PtrVec4F32 = makeBDA(kb.TVec4F32, 16)
	kb.PtrBufU32, kb.PtrU32 = makeBDA(kb.TU32, 4)
	kb.PtrBufVec4U32, kb.PtrVec4U32 = makeBDA(kb.TVec4U32, 16)
	kb.PtrBufU16, kb.PtrU16 = makeBDA(kb.TU16, 2)
	kb.PtrBufU8, kb.PtrU8 = makeBDA(kb.TU8, 1)
	kb.PtrBufS8, kb.PtrS8 = makeBDA(kb.TS8, 1)
	kb.PtrBufU64, kb.PtrU64 = makeBDA(kb.TU64, 8)

	// BuiltIn input vars
	tPtrInVec3 := m.TypePointer(StorageInput, kb.TVec3U32)
	tPtrInU32 := m.TypePointer(StorageInput, kb.TU32)
	kb.VWGID = m.GlobalVar(tPtrInVec3, StorageInput)
	m.Decorate(kb.VWGID, DecBuiltIn, BuiltInWorkgroupId)
	kb.VLID = m.GlobalVar(tPtrInVec3, StorageInput)
	m.Decorate(kb.VLID, DecBuiltIn, BuiltInLocalInvocationId)
	kb.VGID = m.GlobalVar(tPtrInVec3, StorageInput)
	m.Decorate(kb.VGID, DecBuiltIn, BuiltInGlobalInvocationId)
	kb.VLIdx = m.GlobalVar(tPtrInU32, StorageInput)
	m.Decorate(kb.VLIdx, DecBuiltIn, BuiltInLocalInvocationIndex)
	kb.IfaceVars = append(kb.IfaceVars, kb.VWGID, kb.VLID, kb.VGID, kb.VLIdx)
	if useSubgroup {
		kb.VSubLane = m.GlobalVar(tPtrInU32, StorageInput)
		m.Decorate(kb.VSubLane, DecBuiltIn, BuiltInSubgroupLocalInvocationId)
		kb.IfaceVars = append(kb.IfaceVars, kb.VSubLane)
	}

	if len(pcFieldTypes) > 0 {
		// Map symbolic type tags (-1=u64, -2=u32, -3=f32, or actual type IDs)
		resolved := make([]uint32, len(pcFieldTypes))
		for i, ft := range pcFieldTypes {
			switch ft {
			case PCTypeU64:
				resolved[i] = kb.TU64
			case PCTypeU32:
				resolved[i] = kb.TU32
			case PCTypeF32:
				resolved[i] = kb.TF32
			default:
				resolved[i] = ft
			}
		}
		tPC := m.TypeStruct(resolved...)
		m.Decorate(tPC, DecBlock)
		for i, off := range pcOffsets {
			m.MemberDecorate(tPC, uint32(i), DecOffset, off)
		}
		tPtrPC := m.TypePointer(StoragePushConstant, tPC)
		kb.VPC = m.GlobalVar(tPtrPC, StoragePushConstant)
		kb.IfaceVars = append(kb.IfaceVars, kb.VPC)
		kb.PCFields = make([]uint32, len(resolved))
		for i, rt := range resolved {
			kb.PCFields[i] = m.TypePointer(StoragePushConstant, rt)
		}
	}

	_ = localX
	return kb
}

// Symbolic push-constant field type tags for NewKernelBuilder.
const (
	PCTypeU64 uint32 = 0xFFFFFF01
	PCTypeU32 uint32 = 0xFFFFFF02
	PCTypeF32 uint32 = 0xFFFFFF03
)

func (kb *KernelBuilder) BeginMain(localX uint32) {
	tFn := kb.M.TypeFunction(kb.TVoid)
	fn := kb.M.NewID()
	kb.M.EntryPoint(ExecModelGLCompute, fn, "main", kb.IfaceVars...)
	kb.M.ExecutionMode(fn, ExecModeLocalSize, localX, 1, 1)
	entry := kb.M.NewID()
	kb.M.Op(OpFunction, kb.TVoid, fn, FuncControlNone, tFn)
	kb.Label(entry)
}

func (kb *KernelBuilder) EndMain() []uint32 {
	kb.M.Op(OpReturn)
	kb.M.Op(OpFunctionEnd)
	return kb.M.Build()
}

func (kb *KernelBuilder) Label(lbl uint32) {
	kb.M.Op(OpLabel, lbl)
	kb.curBlock = lbl
}

func (kb *KernelBuilder) CurBlock() uint32 {
	return kb.curBlock
}

func (kb *KernelBuilder) LoadPC(memberIdx uint32, resType uint32) uint32 {
	cIdx := kb.M.ConstantU32(kb.TU32, memberIdx)
	ptr := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PCFields[memberIdx], ptr, kb.VPC, cIdx)
	val := kb.M.NewID()
	kb.M.Op(OpLoad, resType, val, ptr)
	return val
}

func (kb *KernelBuilder) WGIdX() uint32 {
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec3U32, v, kb.VWGID)
	r := kb.M.NewID()
	kb.M.Op(OpCompositeExtract, kb.TU32, r, v, 0)
	return r
}

func (kb *KernelBuilder) WGIdY() uint32 {
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec3U32, v, kb.VWGID)
	r := kb.M.NewID()
	kb.M.Op(OpCompositeExtract, kb.TU32, r, v, 1)
	return r
}

func (kb *KernelBuilder) WGIdZ() uint32 {
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec3U32, v, kb.VWGID)
	r := kb.M.NewID()
	kb.M.Op(OpCompositeExtract, kb.TU32, r, v, 2)
	return r
}

func (kb *KernelBuilder) LoadVec4F32(bufV4, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4F32, v, p, MemAccessAligned, 16)
	return v
}

func (kb *KernelBuilder) StoreVec4F32(bufV4, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned, 16)
}

func (kb *KernelBuilder) StoreVec4U32(bufV4, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4U32, p, bufV4, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned, 16)
}

func (kb *KernelBuilder) PackHalf2x16(a, b uint32) uint32 {
	v2 := kb.M.NewID()
	kb.M.Op(OpCompositeConstruct, kb.TVec2F32, v2, a, b)
	r := kb.M.NewID()
	kb.M.Op(OpExtInst, kb.TU32, r, kb.GLSL, GLSLPackHalf2x16, v2)
	return r
}

func (kb *KernelBuilder) LoadVec4U32(bufV4, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4U32, p, bufV4, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4U32, v, p, MemAccessAligned, 16)
	return v
}

func (kb *KernelBuilder) Extract(resType, vec, comp uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpCompositeExtract, resType, r, vec, comp)
	return r
}

func (kb *KernelBuilder) BitFieldSExtract(baseU32, offset, count uint32) uint32 {
	s := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TS32, s, baseU32)
	r := kb.M.NewID()
	kb.M.Op(OpBitFieldSExtract, kb.TS32, r, s, offset, count)
	return r
}

func (kb *KernelBuilder) BitFieldUExtract(baseU32, offset, count uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitFieldUExtract, kb.TU32, r, baseU32, offset, count)
	return r
}

func (kb *KernelBuilder) GIdX() uint32 {
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec3U32, v, kb.VGID)
	r := kb.M.NewID()
	kb.M.Op(OpCompositeExtract, kb.TU32, r, v, 0)
	return r
}

func (kb *KernelBuilder) LocalIdx() uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, r, kb.VLIdx)
	return r
}

func (kb *KernelBuilder) SubLane() uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, r, kb.VSubLane)
	return r
}

func (kb *KernelBuilder) U64ToBuf(ptrBufType, addrU64 uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertUToPtr, ptrBufType, r, addrU64)
	return r
}

func (kb *KernelBuilder) LoadF32(bufF32, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, v, p, MemAccessAligned, 4)
	return v
}

func (kb *KernelBuilder) StoreF32(bufF32, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned, 4)
}

func (kb *KernelBuilder) LoadU32(bufU32, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, v, p, MemAccessAligned, 4)
	return v
}

func (kb *KernelBuilder) LoadU64(bufU64, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU64, p, bufU64, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, v, p, MemAccessAligned, 8)
	return v
}

func (kb *KernelBuilder) LoadU16AsU32(bufU16, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU16, p, bufU16, kb.C0, idx)
	v16 := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU16, v16, p, MemAccessAligned, 2)
	v32 := kb.M.NewID()
	kb.M.Op(OpUConvert, kb.TU32, v32, v16)
	return v32
}

func (kb *KernelBuilder) LoadU16(bufU16, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU16, p, bufU16, kb.C0, idx)
	v16 := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU16, v16, p, MemAccessAligned, 2)
	return v16
}

func (kb *KernelBuilder) StoreU16(bufU16, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU16, p, bufU16, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned, 2)
}

func (kb *KernelBuilder) LoadU8AsU32(bufU8, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU8, p, bufU8, kb.C0, idx)
	v8 := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU8, v8, p, MemAccessAligned, 1)
	v32 := kb.M.NewID()
	kb.M.Op(OpUConvert, kb.TU32, v32, v8)
	return v32
}

func (kb *KernelBuilder) LoadS8(bufS8, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrS8, p, bufS8, kb.C0, idx)
	v8 := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TS8, v8, p, MemAccessAligned, 1)
	return v8
}

func (kb *KernelBuilder) LoadS8AsF32(bufS8, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrS8, p, bufS8, kb.C0, idx)
	v8 := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TS8, v8, p, MemAccessAligned, 1)
	v32 := kb.M.NewID()
	kb.M.Op(OpSConvert, kb.TS32, v32, v8)
	vf := kb.M.NewID()
	kb.M.Op(OpConvertSToF, kb.TF32, vf, v32)
	return vf
}

func (kb *KernelBuilder) StoreS8(bufS8, idx, valS8 uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrS8, p, bufS8, kb.C0, idx)
	kb.M.Op(OpStore, p, valS8, MemAccessAligned, 1)
}

// LoadUnalignedU16AsU32 reads 2 bytes from a uint8 BDA buffer at byteOffset.
func (kb *KernelBuilder) LoadUnalignedU16AsU32(bufU8, byteOff uint32) uint32 {
	b0 := kb.LoadU8AsU32(bufU8, byteOff)
	b1 := kb.LoadU8AsU32(bufU8, kb.IAdd(byteOff, kb.C1))
	return kb.BitOr(b0, kb.Shl(b1, kb.C8))
}

// LoadUnalignedU32 reads 4 bytes from a uint8 BDA buffer at byteOffset.
func (kb *KernelBuilder) LoadUnalignedU32(bufU8, byteOff uint32) uint32 {
	lo := kb.LoadUnalignedU16AsU32(bufU8, byteOff)
	hi := kb.LoadUnalignedU16AsU32(bufU8, kb.IAdd(byteOff, kb.C2))
	return kb.BitOr(lo, kb.Shl(hi, kb.C16))
}

// UnpackFP16Low converts the low 16 bits of u32 (IEEE FP16) into F32 via GLSL.std.450 UnpackHalf2x16.
func (kb *KernelBuilder) UnpackFP16Low(u32Bits uint32) uint32 {
	v2 := kb.M.NewID()
	kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, u32Bits)
	r := kb.M.NewID()
	kb.M.Op(OpCompositeExtract, kb.TF32, r, v2, 0)
	return r
}

// UnpackBF16Low converts the low 16 bits of u32 (BF16) into F32 via (u32 << 16) bitcast.
func (kb *KernelBuilder) UnpackBF16Low(u32Bits uint32) uint32 {
	sh := kb.Shl(u32Bits, kb.C16)
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TF32, r, sh)
	return r
}

func (kb *KernelBuilder) BinOp(op uint16, resType, a, b uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(op, resType, r, a, b)
	return r
}

func (kb *KernelBuilder) IAdd(a, b uint32) uint32 { return kb.BinOp(OpIAdd, kb.TU32, a, b) }
func (kb *KernelBuilder) ISub(a, b uint32) uint32 { return kb.BinOp(OpISub, kb.TU32, a, b) }
func (kb *KernelBuilder) IMul(a, b uint32) uint32 { return kb.BinOp(OpIMul, kb.TU32, a, b) }
func (kb *KernelBuilder) UDiv(a, b uint32) uint32 { return kb.BinOp(OpUDiv, kb.TU32, a, b) }
func (kb *KernelBuilder) UMod(a, b uint32) uint32 { return kb.BinOp(OpUMod, kb.TU32, a, b) }
func (kb *KernelBuilder) IAddU64(a, b uint32) uint32 { return kb.BinOp(OpIAdd, kb.TU64, a, b) }
func (kb *KernelBuilder) IMulU64(a, b uint32) uint32 { return kb.BinOp(OpIMul, kb.TU64, a, b) }
func (kb *KernelBuilder) U32ToU64(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpUConvert, kb.TU64, r, a)
	return r
}
func (kb *KernelBuilder) U64ToU32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpUConvert, kb.TU32, r, a)
	return r
}

func (kb *KernelBuilder) Shl(a, b uint32) uint32     { return kb.BinOp(OpShiftLeftLogical, kb.TU32, a, b) }
func (kb *KernelBuilder) Shr(a, b uint32) uint32     { return kb.BinOp(OpShiftRightLogical, kb.TU32, a, b) }
func (kb *KernelBuilder) ShlU64(a, b uint32) uint32  { return kb.BinOp(OpShiftLeftLogical, kb.TU64, a, b) }
func (kb *KernelBuilder) ShrU64(a, b uint32) uint32  { return kb.BinOp(OpShiftRightLogical, kb.TU64, a, b) }
func (kb *KernelBuilder) BitXorU64(a, b uint32) uint32 { return kb.BinOp(OpBitwiseXor, kb.TU64, a, b) }
func (kb *KernelBuilder) BitAnd(a, b uint32) uint32  { return kb.BinOp(OpBitwiseAnd, kb.TU32, a, b) }
func (kb *KernelBuilder) BitOr(a, b uint32) uint32   { return kb.BinOp(OpBitwiseOr, kb.TU32, a, b) }
func (kb *KernelBuilder) BitXor(a, b uint32) uint32  { return kb.BinOp(OpBitwiseXor, kb.TU32, a, b) }

func (kb *KernelBuilder) F32ToU32Bits(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TU32, r, a)
	return r
}

func (kb *KernelBuilder) U32BitsToF32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TF32, r, a)
	return r
}

func (kb *KernelBuilder) BitcastU32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TU32, r, a)
	return r
}

func (kb *KernelBuilder) BitcastS32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TS32, r, a)
	return r
}

func (kb *KernelBuilder) FAdd(a, b uint32) uint32 { return kb.BinOp(OpFAdd, kb.TF32, a, b) }
func (kb *KernelBuilder) FSub(a, b uint32) uint32 { return kb.BinOp(OpFSub, kb.TF32, a, b) }
func (kb *KernelBuilder) FMul(a, b uint32) uint32 { return kb.BinOp(OpFMul, kb.TF32, a, b) }
func (kb *KernelBuilder) FDiv(a, b uint32) uint32 { return kb.BinOp(OpFDiv, kb.TF32, a, b) }
func (kb *KernelBuilder) FNeg(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpFNegate, kb.TF32, r, a)
	return r
}

func (kb *KernelBuilder) U32ToF32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertUToF, kb.TF32, r, a)
	return r
}

func (kb *KernelBuilder) S32ToF32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertSToF, kb.TF32, r, a)
	return r
}

func (kb *KernelBuilder) U32AsS32ToF32(a uint32) uint32 {
	s := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TS32, s, a)
	return kb.S32ToF32(s)
}

func (kb *KernelBuilder) ExtF32(inst uint32, args ...uint32) uint32 {
	r := kb.M.NewID()
	w := append([]uint32{kb.TF32, r, kb.GLSL, inst}, args...)
	kb.M.Op(OpExtInst, w...)
	return r
}

func (kb *KernelBuilder) ExtU32(inst uint32, args ...uint32) uint32 {
	r := kb.M.NewID()
	w := append([]uint32{kb.TU32, r, kb.GLSL, inst}, args...)
	kb.M.Op(OpExtInst, w...)
	return r
}

func (kb *KernelBuilder) UMin(a, b uint32) uint32 { return kb.ExtU32(GLSLUMin, a, b) }

func (kb *KernelBuilder) Exp(a uint32) uint32     { return kb.ExtF32(GLSLExp, a) }
func (kb *KernelBuilder) Exp2(a uint32) uint32    { return kb.ExtF32(GLSLExp2, a) }
func (kb *KernelBuilder) Log(a uint32) uint32     { return kb.ExtF32(GLSLLog, a) }
func (kb *KernelBuilder) Sqrt(a uint32) uint32    { return kb.ExtF32(GLSLSqrt, a) }
func (kb *KernelBuilder) FAbs(a uint32) uint32    { return kb.ExtF32(GLSLFAbs, a) }
func (kb *KernelBuilder) FMax(a, b uint32) uint32 { return kb.ExtF32(GLSLFMax, a, b) }
func (kb *KernelBuilder) Sin(a uint32) uint32     { return kb.ExtF32(GLSLSin, a) }
func (kb *KernelBuilder) Cos(a uint32) uint32     { return kb.ExtF32(GLSLCos, a) }
func (kb *KernelBuilder) FMA(a, b, c uint32) uint32 { return kb.ExtF32(GLSLFma, a, b, c) }

func (kb *KernelBuilder) Sigmoid(x uint32) uint32 {
	return kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.Exp(kb.FNeg(x))))
}

func (kb *KernelBuilder) SiLU(x uint32) uint32 {
	return kb.FMul(x, kb.Sigmoid(x))
}

func (kb *KernelBuilder) SubgroupUAdd(v uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformIAdd, kb.TU32, r, kb.CScopeSub, GroupOpReduce, v)
	return r
}

func (kb *KernelBuilder) SubgroupSAdd(v uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformIAdd, kb.TS32, r, kb.CScopeSub, GroupOpReduce, v)
	return r
}

// SDotPacked4x8 computes the signed 4x8-bit packed integer dot product of two u32 words -> s32 (hardware v_dot4_i32_i8 on RDNA4).
// Caller must declare CapDotProduct and CapDotProductInput4x8Packed on kb.M.
func (kb *KernelBuilder) SDotPacked4x8(aU32, bU32 uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpSDot, kb.TS32, r, aU32, bU32, PackedVectorFormat4x8Bit)
	return r
}

func (kb *KernelBuilder) SubgroupExclusiveAddU32(v uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformIAdd, kb.TU32, r, kb.CScopeSub, GroupOpExclusiveScan, v)
	return r
}

func (kb *KernelBuilder) SubgroupFAdd(v uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformFAdd, kb.TF32, r, kb.CScopeSub, GroupOpReduce, v)
	return r
}

func (kb *KernelBuilder) SubgroupInclusiveAddF32(v uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformFAdd, kb.TF32, r, kb.CScopeSub, uint32(1), v) // GroupOperationInclusiveScan
	return r
}

func (kb *KernelBuilder) SubgroupFMax(v uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformFMax, kb.TF32, r, kb.CScopeSub, GroupOpReduce, v)
	return r
}

func (kb *KernelBuilder) SubgroupUMin(v uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformUMin, kb.TU32, r, kb.CScopeSub, GroupOpReduce, v)
	return r
}
func (kb *KernelBuilder) SubgroupShuffleXorF32(v, mask uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformShuffleXor, kb.TF32, r, kb.CScopeSub, v, mask)
	return r
}

func (kb *KernelBuilder) SubgroupShuffleF32(v, laneIdx uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformShuffle, kb.TF32, r, kb.CScopeSub, v, laneIdx)
	return r
}

func (kb *KernelBuilder) SubgroupShuffleU32(v, laneIdx uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformShuffle, kb.TU32, r, kb.CScopeSub, v, laneIdx)
	return r
}

func (kb *KernelBuilder) SubgroupShuffleXorU32(v, mask uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpGroupNonUniformShuffleXor, kb.TU32, r, kb.CScopeSub, v, mask)
	return r
}

func (kb *KernelBuilder) WorkgroupBarrier() {
	kb.M.Op(OpControlBarrier, kb.CScopeWG, kb.CScopeWG, kb.CSemWG)
}

func (kb *KernelBuilder) SubgroupBarrier() {
	kb.M.Op(OpControlBarrier, kb.CScopeSub, kb.CScopeSub, kb.CSemWG)
}

func (kb *KernelBuilder) StoreU32(bufU32, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned, 4)
}

func (kb *KernelBuilder) StoreU64(bufU64, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU64, p, bufU64, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned, 8)
}

func (kb *KernelBuilder) Select(resType, cond, trueVal, falseVal uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpSelect, resType, r, cond, trueVal, falseVal)
	return r
}

func (kb *KernelBuilder) ULt(a, b uint32) uint32    { return kb.BinOp(OpULessThan, kb.TBool, a, b) }
func (kb *KernelBuilder) UGt(a, b uint32) uint32    { return kb.BinOp(OpUGreaterThan, kb.TBool, a, b) }
func (kb *KernelBuilder) UGe(a, b uint32) uint32    { return kb.BinOp(OpUGreaterThanEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) IEq(a, b uint32) uint32    { return kb.BinOp(OpIEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) INe(a, b uint32) uint32    { return kb.BinOp(OpINotEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) INeU64(a, b uint32) uint32 { return kb.BinOp(OpINotEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) FEq(a, b uint32) uint32    { return kb.BinOp(OpFOrdEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) FNe(a, b uint32) uint32    { return kb.BinOp(OpFOrdNotEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) FGt(a, b uint32) uint32    { return kb.BinOp(OpFOrdGreaterThan, kb.TBool, a, b) }
func (kb *KernelBuilder) FGe(a, b uint32) uint32    { return kb.BinOp(OpFOrdGreaterThanEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) FLt(a, b uint32) uint32    { return kb.BinOp(OpFOrdLessThan, kb.TBool, a, b) }
func (kb *KernelBuilder) FLe(a, b uint32) uint32    { return kb.BinOp(OpFOrdLessThanEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) LogOr(a, b uint32) uint32  { return kb.BinOp(OpLogicalOr, kb.TBool, a, b) }
func (kb *KernelBuilder) LogAnd(a, b uint32) uint32 { return kb.BinOp(OpLogicalAnd, kb.TBool, a, b) }
func (kb *KernelBuilder) LogNot(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpLogicalNot, kb.TBool, r, a)
	return r
}

// EnableFloat64 enables OpCapability Float64 and registers F64 / BDA pointer types on this KernelBuilder.
func (kb *KernelBuilder) EnableFloat64() {
	if kb.TF64 != 0 {
		return
	}
	kb.M.Capability(CapFloat64)
	kb.TF64 = kb.M.TypeFloat(64)
	arr := kb.M.TypeRuntimeArray(kb.TF64, 8)
	st := kb.M.TypeStruct(arr)
	kb.M.Decorate(st, DecBlock)
	kb.M.MemberDecorate(st, 0, DecOffset, 0)
	kb.PtrBufF64 = kb.M.TypePointer(StoragePhysicalStorageBuffer, st)
	kb.PtrF64 = kb.M.TypePointer(StoragePhysicalStorageBuffer, kb.TF64)
}

func (kb *KernelBuilder) LoadF64(bufF64, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF64, p, bufF64, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF64, v, p, MemAccessAligned, 8)
	return v
}

func (kb *KernelBuilder) StoreF64(bufF64, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF64, p, bufF64, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned, 8)
}

func (kb *KernelBuilder) DeclareWorkgroupF64(n uint32) (uint32, uint32) {
	cLen := kb.M.ConstantU32(kb.TU32, n)
	tArr := kb.M.TypeArray(kb.TF64, cLen)
	tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
	tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TF64)
	v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
	kb.IfaceVars = append(kb.IfaceVars, v)
	return v, tPtrElem
}

func (kb *KernelBuilder) StoreSharedF64(smemVar, ptrElemT, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	kb.M.Op(OpStore, p, val)
}

func (kb *KernelBuilder) LoadSharedF64(smemVar, ptrElemT, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF64, v, p)
	return v
}

func (kb *KernelBuilder) F32ToF64(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpFConvert, kb.TF64, r, a)
	return r
}

func (kb *KernelBuilder) F64ToF32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpFConvert, kb.TF32, r, a)
	return r
}

func (kb *KernelBuilder) U64ToF64(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertUToF, kb.TF64, r, a)
	return r
}

func (kb *KernelBuilder) U32ToF64(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertUToF, kb.TF64, r, a)
	return r
}

func (kb *KernelBuilder) S32ToF64(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertSToF, kb.TF64, r, a)
	return r
}

func (kb *KernelBuilder) F64ToS32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertFToS, kb.TS32, r, a)
	return r
}

func (kb *KernelBuilder) U64BitsToF64(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TF64, r, a)
	return r
}

func (kb *KernelBuilder) FAdd64(a, b uint32) uint32 { return kb.BinOp(OpFAdd, kb.TF64, a, b) }
func (kb *KernelBuilder) FSub64(a, b uint32) uint32 { return kb.BinOp(OpFSub, kb.TF64, a, b) }
func (kb *KernelBuilder) FMul64(a, b uint32) uint32 { return kb.BinOp(OpFMul, kb.TF64, a, b) }
func (kb *KernelBuilder) FDiv64(a, b uint32) uint32 { return kb.BinOp(OpFDiv, kb.TF64, a, b) }
func (kb *KernelBuilder) FGt64(a, b uint32) uint32  { return kb.BinOp(OpFOrdGreaterThan, kb.TBool, a, b) }
func (kb *KernelBuilder) FGe64(a, b uint32) uint32  { return kb.BinOp(OpFOrdGreaterThanEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) FLt64(a, b uint32) uint32  { return kb.BinOp(OpFOrdLessThan, kb.TBool, a, b) }
func (kb *KernelBuilder) FLe64(a, b uint32) uint32  { return kb.BinOp(OpFOrdLessThanEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) FEq64(a, b uint32) uint32  { return kb.BinOp(OpFOrdEqual, kb.TBool, a, b) }
func (kb *KernelBuilder) FNe64(a, b uint32) uint32  { return kb.BinOp(OpFOrdNotEqual, kb.TBool, a, b) }

// DeclareLocal declares a StorageFunction local variable (MUST be called at the start of the entry block right after BeginMain).
func (kb *KernelBuilder) DeclareLocal(elemType uint32) uint32 {
	ptrT := kb.M.TypePointer(StorageFunction, elemType)
	id := kb.M.NewID()
	kb.M.Op(OpVariable, ptrT, id, StorageFunction)
	return id
}

func (kb *KernelBuilder) LoadLocal(elemType, varID uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpLoad, elemType, r, varID)
	return r
}

func (kb *KernelBuilder) StoreLocal(varID, val uint32) {
	kb.M.Op(OpStore, varID, val)
}

// If emits structured if (cond) { body() } endif.
func (kb *KernelBuilder) If(cond uint32, body func()) {
	lblThen := kb.M.NewID()
	lblEnd := kb.M.NewID()
	kb.M.Op(OpSelectionMerge, lblEnd, 0)
	kb.M.Op(OpBranchConditional, cond, lblThen, lblEnd)
	kb.Label(lblThen)
	body()
	kb.M.Op(OpBranch, lblEnd)
	kb.Label(lblEnd)
}

// ForU32Accum emits a structured for (i = start; i < end; i += step) loop with one F32 accumulator.
func (kb *KernelBuilder) ForU32Accum(start, end, step, initAcc uint32, body func(i, acc uint32) uint32) uint32 {
	preBlock := kb.CurBlock()
	lblHdr := kb.M.NewID()
	lblBody := kb.M.NewID()
	lblCont := kb.M.NewID()
	lblExit := kb.M.NewID()

	kb.M.Op(OpBranch, lblHdr)
	kb.Label(lblHdr)
	phiI := kb.M.NewID()
	phiAcc := kb.M.NewID()
	nextI := kb.M.NewID()
	nextAcc := kb.M.NewID()

	kb.M.Op(OpPhi, kb.TU32, phiI, start, preBlock, nextI, lblCont)
	kb.M.Op(OpPhi, kb.TF32, phiAcc, initAcc, preBlock, nextAcc, lblCont)

	cond := kb.ULt(phiI, end)
	kb.M.Op(OpLoopMerge, lblExit, lblCont, LoopControlNone)
	kb.M.Op(OpBranchConditional, cond, lblBody, lblExit)

	kb.Label(lblBody)
	newAcc := body(phiI, phiAcc)
	// Copy newAcc into nextAcc via FAdd(newAcc, 0) or bind directly in continue block
	kb.M.Op(OpBranch, lblCont)

	kb.Label(lblCont)
	kb.M.Op(OpIAdd, kb.TU32, nextI, phiI, step)
	kb.M.Op(OpFAdd, kb.TF32, nextAcc, newAcc, kb.CF0)
	kb.M.Op(OpBranch, lblHdr)

	kb.Label(lblExit)
	return phiAcc
}

// ForU32 emits a structured for (i = start; i < end; i += step) loop without accumulator.
// ForU32DontUnroll emits a counted u32 loop with LoopControlDontUnroll (0x2) to keep CodeB compact inside RDNA4 32 KB L0 I$!
func (kb *KernelBuilder) ForU32DontUnroll(start, end, step uint32, body func(i uint32)) {
	preBlock := kb.CurBlock()
	lblHdr := kb.M.NewID()
	lblBody := kb.M.NewID()
	lblCont := kb.M.NewID()
	lblExit := kb.M.NewID()

	kb.M.Op(OpBranch, lblHdr)
	kb.Label(lblHdr)
	phiI := kb.M.NewID()
	nextI := kb.M.NewID()
	kb.M.Op(OpPhi, kb.TU32, phiI, start, preBlock, nextI, lblCont)

	cond := kb.ULt(phiI, end)
	kb.M.Op(OpLoopMerge, lblExit, lblCont, uint32(2)) // LoopControlDontUnroll
	kb.M.Op(OpBranchConditional, cond, lblBody, lblExit)

	kb.Label(lblBody)
	body(phiI)
	kb.M.Op(OpBranch, lblCont)

	kb.Label(lblCont)
	kb.M.Op(OpIAdd, kb.TU32, nextI, phiI, step)
	kb.M.Op(OpBranch, lblHdr)

	kb.Label(lblExit)
}

func (kb *KernelBuilder) ForU32(start, end, step uint32, body func(i uint32)) {
	preBlock := kb.CurBlock()
	lblHdr := kb.M.NewID()
	lblBody := kb.M.NewID()
	lblCont := kb.M.NewID()
	lblExit := kb.M.NewID()

	kb.M.Op(OpBranch, lblHdr)
	kb.Label(lblHdr)
	phiI := kb.M.NewID()
	nextI := kb.M.NewID()
	kb.M.Op(OpPhi, kb.TU32, phiI, start, preBlock, nextI, lblCont)

	cond := kb.ULt(phiI, end)
	kb.M.Op(OpLoopMerge, lblExit, lblCont, LoopControlNone)
	kb.M.Op(OpBranchConditional, cond, lblBody, lblExit)

	kb.Label(lblBody)
	body(phiI)
	kb.M.Op(OpBranch, lblCont)

	kb.Label(lblCont)
	kb.M.Op(OpIAdd, kb.TU32, nextI, phiI, step)
	kb.M.Op(OpBranch, lblHdr)

	kb.Label(lblExit)
}

// DeclareWorkgroupF32 declares a workgroup-shared float32 array of length n and returns (varID, ptrElemType).
func (kb *KernelBuilder) DeclareWorkgroupF32(n uint32) (uint32, uint32) {
	cLen := kb.M.ConstantU32(kb.TU32, n)
	tArr := kb.M.TypeArray(kb.TF32, cLen)
	tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
	tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TF32)
	v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
	kb.IfaceVars = append(kb.IfaceVars, v)
	return v, tPtrElem
}

func (kb *KernelBuilder) StoreSharedF32(smemVar, ptrElemT, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	kb.M.Op(OpStore, p, val)
}

func (kb *KernelBuilder) LoadSharedF32(smemVar, ptrElemT, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, v, p)
	return v
}

// DeclareWorkgroupU32 declares a workgroup-shared uint32 array of length n and returns (varID, ptrElemType).
func (kb *KernelBuilder) DeclareWorkgroupU32(n uint32) (uint32, uint32) {
	cLen := kb.M.ConstantU32(kb.TU32, n)
	tArr := kb.M.TypeArray(kb.TU32, cLen)
	tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
	tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TU32)
	v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
	kb.IfaceVars = append(kb.IfaceVars, v)
	return v, tPtrElem
}

func (kb *KernelBuilder) StoreSharedU32(smemVar, ptrElemT, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	kb.M.Op(OpStore, p, val)
}

func (kb *KernelBuilder) LoadSharedU32(smemVar, ptrElemT, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, v, p)
	return v
}

// DeclareWorkgroupVec2U32 declares a workgroup-shared uvec2 array (for 64-bit ds_read_b64 / ds_write_b64!).
func (kb *KernelBuilder) DeclareWorkgroupVec2U32(n uint32) (uint32, uint32, uint32) {
	tV2 := kb.M.TypeVector(kb.TU32, 2)
	cLen := kb.M.ConstantU32(kb.TU32, n)
	tArr := kb.M.TypeArray(tV2, cLen)
	tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
	tPtrElem := kb.M.TypePointer(StorageWorkgroup, tV2)
	v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
	kb.IfaceVars = append(kb.IfaceVars, v)
	return v, tPtrElem, tV2
}

func (kb *KernelBuilder) StoreSharedVec2U32(smemVar, ptrElemT, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	kb.M.Op(OpStore, p, val)
}

func (kb *KernelBuilder) LoadSharedVec2U32(smemVar, ptrElemT, tV2, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, tV2, v, p)
	return v
}

// DeclareWorkgroupU64 declares a workgroup-shared uint64 array of length n and returns (varID, ptrElemType).
func (kb *KernelBuilder) DeclareWorkgroupU64(n uint32) (uint32, uint32) {
	cLen := kb.M.ConstantU32(kb.TU32, n)
	tArr := kb.M.TypeArray(kb.TU64, cLen)
	tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
	tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TU64)
	v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
	kb.IfaceVars = append(kb.IfaceVars, v)
	return v, tPtrElem
}

func (kb *KernelBuilder) StoreSharedU64(smemVar, ptrElemT, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	kb.M.Op(OpStore, p, val)
}

func (kb *KernelBuilder) LoadSharedU64(smemVar, ptrElemT, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, v, p)
	return v
}

// DeclareWorkgroupVec4F32 declares a workgroup-shared vec4<float32> array (128-bit ds_read_b128 / ds_write_b128!).
func (kb *KernelBuilder) DeclareWorkgroupVec4F32(n uint32) (uint32, uint32) {
	cLen := kb.M.ConstantU32(kb.TU32, n)
	tArr := kb.M.TypeArray(kb.TVec4F32, cLen)
	tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
	tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TVec4F32)
	v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
	kb.IfaceVars = append(kb.IfaceVars, v)
	return v, tPtrElem
}

func (kb *KernelBuilder) StoreSharedVec4F32(smemVar, ptrElemT, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	kb.M.Op(OpStore, p, val)
}

func (kb *KernelBuilder) LoadSharedVec4F32(smemVar, ptrElemT, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4F32, v, p)
	return v
}

func (kb *KernelBuilder) DeclareWorkgroupVec4U32(n uint32) (uint32, uint32) {
	cLen := kb.M.ConstantU32(kb.TU32, n)
	tArr := kb.M.TypeArray(kb.TVec4U32, cLen)
	tPtrArr := kb.M.TypePointer(StorageWorkgroup, tArr)
	tPtrElem := kb.M.TypePointer(StorageWorkgroup, kb.TVec4U32)
	v := kb.M.GlobalVar(tPtrArr, StorageWorkgroup)
	kb.IfaceVars = append(kb.IfaceVars, v)
	return v, tPtrElem
}

func (kb *KernelBuilder) StoreSharedVec4U32(smemVar, ptrElemT, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	kb.M.Op(OpStore, p, val)
}

func (kb *KernelBuilder) LoadSharedVec4U32(smemVar, ptrElemT, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4U32, v, p)
	return v
}

func (kb *KernelBuilder) AtomicAddSharedU32(smemVar, ptrElemT, idx, val uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrElemT, p, smemVar, idx)
	r := kb.M.NewID()
	kb.M.Op(OpAtomicIAdd, kb.TU32, r, p, kb.CScopeWG, kb.C0, val)
	return r
}

func (kb *KernelBuilder) AtomicOrGlobalU32(bufU32, idx, val uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	cScopeDev := kb.M.ConstantU32(kb.TU32, 1) // ScopeDevice
	r := kb.M.NewID()
	kb.M.Op(OpAtomicOr, kb.TU32, r, p, cScopeDev, kb.C0, val)
	return r
}

func (kb *KernelBuilder) AtomicAddGlobalU32(bufU32, idx, val uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	cScopeDev := kb.M.ConstantU32(kb.TU32, 1) // ScopeDevice
	r := kb.M.NewID()
	kb.M.Op(OpAtomicIAdd, kb.TU32, r, p, cScopeDev, kb.C0, val)
	return r
}

// ForU32AccumN emits a structured for (i = start; i < end; i += step) loop with N F32 accumulators.
func (kb *KernelBuilder) ForU32AccumN(start, end, step uint32, initAccs []uint32, body func(i uint32, accs []uint32) []uint32) []uint32 {
	return kb.forU32AccumNControl(start, end, step, initAccs, LoopControlNone, body)
}

func (kb *KernelBuilder) ForU32AccumNDontUnroll(start, end, step uint32, initAccs []uint32, body func(i uint32, accs []uint32) []uint32) []uint32 {
	return kb.forU32AccumNControl(start, end, step, initAccs, uint32(2), body)
}

func (kb *KernelBuilder) forU32AccumNControl(start, end, step uint32, initAccs []uint32, loopCtrl uint32, body func(i uint32, accs []uint32) []uint32) []uint32 {
	preBlock := kb.CurBlock()
	lblHdr := kb.M.NewID()
	lblBody := kb.M.NewID()
	lblCont := kb.M.NewID()
	lblExit := kb.M.NewID()

	n := len(initAccs)
	kb.M.Op(OpBranch, lblHdr)
	kb.Label(lblHdr)
	phiI := kb.M.NewID()
	nextI := kb.M.NewID()
	kb.M.Op(OpPhi, kb.TU32, phiI, start, preBlock, nextI, lblCont)

	phiAccs := make([]uint32, n)
	nextAccs := make([]uint32, n)
	for k := 0; k < n; k++ {
		phiAccs[k] = kb.M.NewID()
		nextAccs[k] = kb.M.NewID()
		kb.M.Op(OpPhi, kb.TF32, phiAccs[k], initAccs[k], preBlock, nextAccs[k], lblCont)
	}

	cond := kb.ULt(phiI, end)
	kb.M.Op(OpLoopMerge, lblExit, lblCont, loopCtrl)
	kb.M.Op(OpBranchConditional, cond, lblBody, lblExit)

	kb.Label(lblBody)
	newAccs := body(phiI, phiAccs)
	kb.M.Op(OpBranch, lblCont)

	kb.Label(lblCont)
	kb.M.Op(OpIAdd, kb.TU32, nextI, phiI, step)
	for k := 0; k < n; k++ {
		kb.M.Op(OpFAdd, kb.TF32, nextAccs[k], newAccs[k], kb.CF0)
	}
	kb.M.Op(OpBranch, lblHdr)

	kb.Label(lblExit)
	return phiAccs
}

// ForU32AccumPairF32U32 emits a structured loop carrying one F32 accumulator and one U32 accumulator (e.g. argmax).
func (kb *KernelBuilder) ForU32AccumPairF32U32(start, end, step, initF, initU uint32, body func(i, accF, accU uint32) (uint32, uint32)) (uint32, uint32) {
	preBlock := kb.CurBlock()
	lblHdr := kb.M.NewID()
	lblBody := kb.M.NewID()
	lblCont := kb.M.NewID()
	lblExit := kb.M.NewID()

	kb.M.Op(OpBranch, lblHdr)
	kb.Label(lblHdr)
	phiI := kb.M.NewID()
	nextI := kb.M.NewID()
	phiF := kb.M.NewID()
	nextF := kb.M.NewID()
	phiU := kb.M.NewID()
	nextU := kb.M.NewID()
	kb.M.Op(OpPhi, kb.TU32, phiI, start, preBlock, nextI, lblCont)
	kb.M.Op(OpPhi, kb.TF32, phiF, initF, preBlock, nextF, lblCont)
	kb.M.Op(OpPhi, kb.TU32, phiU, initU, preBlock, nextU, lblCont)

	cond := kb.ULt(phiI, end)
	kb.M.Op(OpLoopMerge, lblExit, lblCont, LoopControlNone)
	kb.M.Op(OpBranchConditional, cond, lblBody, lblExit)

	kb.Label(lblBody)
	newF, newU := body(phiI, phiF, phiU)
	kb.M.Op(OpBranch, lblCont)

	kb.Label(lblCont)
	kb.M.Op(OpIAdd, kb.TU32, nextI, phiI, step)
	kb.M.Op(OpFAdd, kb.TF32, nextF, newF, kb.CF0)
	kb.M.Op(OpIAdd, kb.TU32, nextU, newU, kb.C0)
	kb.M.Op(OpBranch, lblHdr)

	kb.Label(lblExit)
	return phiF, phiU
}
