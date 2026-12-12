package spirv

import "encoding/binary"

// SPIR-V 1.6 constants and opcodes.
const (
	MagicNumber = 0x07230203
	Version1_6  = 0x00010600

	// Opcodes
	OpNop                        uint16 = 0
	OpUndef                      uint16 = 1
	OpExtension                  uint16 = 10
	OpExtInstImport              uint16 = 11
	OpExtInst                    uint16 = 12
	OpMemoryModel                uint16 = 14
	OpEntryPoint                 uint16 = 15
	OpExecutionMode              uint16 = 16
	OpCapability                 uint16 = 17
	OpTypeVoid                   uint16 = 19
	OpTypeBool                   uint16 = 20
	OpTypeInt                    uint16 = 21
	OpTypeFloat                  uint16 = 22
	OpTypeVector                 uint16 = 23
	OpTypeRuntimeArray           uint16 = 29
	OpTypeStruct                 uint16 = 30
	OpTypePointer                uint16 = 32
	OpTypeFunction               uint16 = 33
	OpConstantTrue               uint16 = 41
	OpConstantFalse              uint16 = 42
	OpConstant                   uint16 = 43
	OpConstantNull               uint16 = 46
	OpFunction                   uint16 = 54
	OpFunctionEnd                uint16 = 56
	OpVariable                   uint16 = 59
	OpLoad                       uint16 = 61
	OpStore                      uint16 = 62
	OpAccessChain                uint16 = 65
	OpDecorate                   uint16 = 71
	OpMemberDecorate             uint16 = 72
	OpCompositeExtract           uint16 = 81
	OpConvertUToPtr              uint16 = 120
	OpIAdd                       uint16 = 128
	OpFAdd                       uint16 = 129
	OpIMul                       uint16 = 132
	OpFMul                       uint16 = 133
	OpBitwiseXor                 uint16 = 198
	OpULessThan                  uint16 = 176
	OpPhi                        uint16 = 245
	OpLoopMerge                  uint16 = 246
	OpSelectionMerge             uint16 = 247
	OpLabel                      uint16 = 248
	OpBranch                     uint16 = 249
	OpBranchConditional          uint16 = 250
	OpReturn                     uint16 = 253
	OpTypeCooperativeMatrixKHR   uint16 = 4456
	OpCooperativeMatrixLoadKHR   uint16 = 4457
	OpCooperativeMatrixStoreKHR  uint16 = 4458
	OpCooperativeMatrixMulAddKHR uint16 = 4459
	OpCooperativeMatrixLengthKHR uint16 = 4460

	// Capabilities
	CapShader                        uint32 = 1
	CapFloat16                       uint32 = 9
	CapInt64                         uint32 = 11
	CapInt16                         uint32 = 22
	CapInt8                          uint32 = 39
	CapFloat8EXT                     uint32 = 4212
	CapFloat8CooperativeMatrixEXT    uint32 = 4213
	CapStorageBuffer16BitAccess      uint32 = 4433
	CapStorageBuffer8BitAccess       uint32 = 4448
	CapBFloat16TypeKHR               uint32 = 5116
	CapBFloat16CooperativeMatrixKHR  uint32 = 5118
	CapVulkanMemoryModel             uint32 = 5345
	CapVulkanMemoryModelDeviceScope  uint32 = 5346
	CapPhysicalStorageBufferAddresses uint32 = 5347
	CapCooperativeMatrixKHR          uint32 = 6022

	// Addressing & Memory Models
	AddressingPhysicalStorageBuffer64 uint32 = 5348
	MemoryModelVulkan                 uint32 = 3

	// Execution Models & Modes
	ExecModelGLCompute uint32 = 5
	ExecModeLocalSize  uint32 = 17

	// Storage Classes
	StorageInput                 uint32 = 1
	StorageFunction              uint32 = 7
	StoragePushConstant          uint32 = 9
	StoragePhysicalStorageBuffer uint32 = 5349

	// Decorations
	DecBlock       uint32 = 2
	DecArrayStride uint32 = 6
	DecBuiltIn     uint32 = 11
	DecOffset      uint32 = 35

	// BuiltIns
	BuiltInWorkgroupId        uint32 = 26
	BuiltInGlobalInvocationId uint32 = 28

	// FunctionControl
	FuncControlNone uint32 = 0

	// LoopControl
	LoopControlNone uint32 = 0

	// MemoryAccess
	MemAccessAligned uint32 = 0x2

	// Scope
	ScopeSubgroup uint32 = 3

	// Cooperative Matrix Use
	CoopUseMatrixA     uint32 = 0
	CoopUseMatrixB     uint32 = 1
	CoopUseAccumulator uint32 = 2

	// Cooperative Matrix Layout
	CoopLayoutRowMajor uint32 = 0
	CoopLayoutColMajor uint32 = 1

	// Cooperative Matrix Operands
	CoopOpASigned uint32 = 0x1
	CoopOpBSigned uint32 = 0x2
	CoopOpCSigned uint32 = 0x4
	CoopOpRSigned uint32 = 0x8

	// FPEncoding
	FPEncodingBFloat16KHR   uint32 = 0
	FPEncodingFloat8E4M3EXT uint32 = 4214
	FPEncodingFloat8E5M2EXT uint32 = 4215
)

// Module builds a valid SPIR-V 1.6 binary module section by section.
type Module struct {
	nextID       uint32
	caps         []uint32
	exts         []uint32
	extImports   []uint32
	memModel     []uint32
	entryPoints  []uint32
	execModes    []uint32
	decorations  []uint32
	typesConsts  []uint32
	globals      []uint32
	functions    []uint32
}

func NewModule() *Module {
	return &Module{nextID: 1}
}

func (m *Module) NewID() uint32 {
	id := m.nextID
	m.nextID++
	return id
}

func emit(dst *[]uint32, op uint16, words ...uint32) {
	wc := uint32(1 + len(words))
	*dst = append(*dst, (wc<<16)|uint32(op))
	*dst = append(*dst, words...)
}

func encodeString(s string) []uint32 {
	b := append([]byte(s), 0)
	for len(b)%4 != 0 {
		b = append(b, 0)
	}
	words := make([]uint32, len(b)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(b[i*4 : i*4+4])
	}
	return words
}

func (m *Module) Capability(cap uint32) {
	emit(&m.caps, OpCapability, cap)
}

func (m *Module) Extension(name string) {
	emit(&m.exts, OpExtension, encodeString(name)...)
}

func (m *Module) MemoryModel(addr, model uint32) {
	emit(&m.memModel, OpMemoryModel, addr, model)
}

func (m *Module) EntryPoint(execModel uint32, fnID uint32, name string, iface ...uint32) {
	w := []uint32{execModel, fnID}
	w = append(w, encodeString(name)...)
	w = append(w, iface...)
	emit(&m.entryPoints, OpEntryPoint, w...)
}

func (m *Module) ExecutionMode(fnID uint32, mode uint32, literals ...uint32) {
	w := append([]uint32{fnID, mode}, literals...)
	emit(&m.execModes, OpExecutionMode, w...)
}

func (m *Module) Decorate(target uint32, dec uint32, literals ...uint32) {
	w := append([]uint32{target, dec}, literals...)
	emit(&m.decorations, OpDecorate, w...)
}

func (m *Module) MemberDecorate(structID uint32, member uint32, dec uint32, literals ...uint32) {
	w := append([]uint32{structID, member, dec}, literals...)
	emit(&m.decorations, OpMemberDecorate, w...)
}

func (m *Module) TypeVoid() uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeVoid, id)
	return id
}

func (m *Module) TypeBool() uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeBool, id)
	return id
}

func (m *Module) TypeInt(width, signed uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeInt, id, width, signed)
	return id
}

func (m *Module) TypeFloat(width uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeFloat, id, width)
	return id
}

func (m *Module) TypeFloatEncoded(width, encoding uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeFloat, id, width, encoding)
	return id
}

func (m *Module) TypeVector(compType, count uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeVector, id, compType, count)
	return id
}

func (m *Module) TypeRuntimeArray(elemType uint32, stride uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeRuntimeArray, id, elemType)
	m.Decorate(id, DecArrayStride, stride)
	return id
}

func (m *Module) TypeStruct(members ...uint32) uint32 {
	id := m.NewID()
	w := append([]uint32{id}, members...)
	emit(&m.typesConsts, OpTypeStruct, w...)
	return id
}

func (m *Module) TypePointer(storageClass, pointeeType uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypePointer, id, storageClass, pointeeType)
	return id
}

func (m *Module) TypeFunction(retType uint32, params ...uint32) uint32 {
	id := m.NewID()
	w := append([]uint32{id, retType}, params...)
	emit(&m.typesConsts, OpTypeFunction, w...)
	return id
}

func (m *Module) TypeCoopMatrix(compType, scopeID, rowsID, colsID, useID uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpTypeCooperativeMatrixKHR, id, compType, scopeID, rowsID, colsID, useID)
	return id
}

func (m *Module) ConstantU32(typeID, val uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpConstant, typeID, id, val)
	return id
}

func (m *Module) ConstantNull(typeID uint32) uint32 {
	id := m.NewID()
	emit(&m.typesConsts, OpConstantNull, typeID, id)
	return id
}

func (m *Module) GlobalVar(ptrType, storageClass uint32) uint32 {
	id := m.NewID()
	emit(&m.globals, OpVariable, ptrType, id, storageClass)
	return id
}

func (m *Module) Op(op uint16, words ...uint32) {
	emit(&m.functions, op, words...)
}

func (m *Module) Build() []uint32 {
	out := make([]uint32, 0, 5+len(m.caps)+len(m.exts)+len(m.extImports)+len(m.memModel)+
		len(m.entryPoints)+len(m.execModes)+len(m.decorations)+
		len(m.typesConsts)+len(m.globals)+len(m.functions))
	out = append(out,
		MagicNumber,
		Version1_6,
		0,
		m.nextID,
		0,
	)
	out = append(out, m.caps...)
	out = append(out, m.exts...)
	out = append(out, m.extImports...)
	out = append(out, m.memModel...)
	out = append(out, m.entryPoints...)
	out = append(out, m.execModes...)
	out = append(out, m.decorations...)
	out = append(out, m.typesConsts...)
	out = append(out, m.globals...)
	out = append(out, m.functions...)
	return out
}
