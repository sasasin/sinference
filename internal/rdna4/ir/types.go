package ir

import "fmt"

// Type identifies the machine representation of an SSA value in the RDNA4 IR.
type Type uint8

const (
	TVoid    Type = iota
	TBool         // 1 SGPR (32-bit Wave32 lane bitmask)
	TU16          // 1 VGPR (low 16 bits, 2 bytes in shared/global memory)
	TU32          // 1 VGPR
	TS32          // 1 VGPR
	TU64          // 2 VGPRs (lo, hi)
	TF32          // 1 VGPR
	TF64          // 2 VGPRs (lo, hi)
	TVec2F32      // 2 VGPRs
	TVec2U32      // 2 VGPRs
	TVec4F32      // 4 VGPRs
	TVec4U32      // 4 VGPRs

	// RDNA4 (gfx1201) Wave32 16x16x16 WMMA tile types:
	TMatA_S8   // 2 VGPRs (8 int8/lane)
	TMatB_S8   // 2 VGPRs (8 int8/lane)
	TMatA_U8   // 2 VGPRs (8 uint8/lane)
	TMatC_S32  // 8 VGPRs (8 int32/lane)
	TMatA_F16  // 4 VGPRs (8 fp16/lane)
	TMatB_F16  // 4 VGPRs (8 fp16/lane)
	TMatC_F32  // 8 VGPRs (8 fp32/lane)
	TMatC_F16  // 4 VGPRs (8 fp16/lane)
	TMatA_BF16 // 4 VGPRs (8 bf16/lane)
	TMatB_BF16 // 4 VGPRs (8 bf16/lane)
	TMatA_FP8  // 2 VGPRs (8 fp8/lane)
	TMatB_FP8  // 2 VGPRs (8 fp8/lane)
)

// VGPRWidth returns the number of 32-bit VGPRs occupied by a value of type t.
// TBool values live in 1 SGPR (returns 0 VGPRs).
func (t Type) VGPRWidth() int {
	switch t {
	case TVoid, TBool:
		return 0
	case TU16, TU32, TS32, TF32:
		return 1
	case TU64, TF64, TVec2F32, TVec2U32, TMatA_S8, TMatB_S8, TMatA_U8, TMatA_FP8, TMatB_FP8:
		return 2
	case TVec4F32, TVec4U32, TMatA_F16, TMatB_F16, TMatC_F16, TMatA_BF16, TMatB_BF16:
		return 4
	case TMatC_S32, TMatC_F32:
		return 8
	default:
		panic(fmt.Sprintf("ir.Type.VGPRWidth: unknown type %d", t))
	}
}

// ByteSize returns the memory storage size in bytes for scalar/vector types.
func (t Type) ByteSize() uint32 {
	switch t {
	case TU16:
		return 2
	case TU32, TS32, TF32:
		return 4
	case TU64, TF64, TVec2F32, TVec2U32:
		return 8
	case TVec4F32, TVec4U32:
		return 16
	default:
		panic(fmt.Sprintf("ir.Type.ByteSize: unsupported memory type %d", t))
	}
}

// Val is a typed SSA value index (1-based; 0 means invalid/void).
type Val uint32

// SharedArray refers to a statically allocated workgroup LDS array.
type SharedArray struct {
	BaseOff   uint32
	ElemBytes uint32
	ElemType  Type
	Len       uint32
}

// LocalVar refers to a mutable per-lane register variable (equivalent to function-scope local).
type LocalVar struct {
	ID   uint32
	Type Type
}

// MemFlags configures cache temporal hints and memory scopes for global memory ops.
type MemFlags uint8

const (
	MemDefault     MemFlags = 0
	MemNT          MemFlags = 1 << 0 // Non-temporal (TH_LOAD_NT / TH_STORE_NT)
	MemDeviceScope MemFlags = 1 << 1 // SCOPE_DEV (cross-CU coherent / L2 visible)
	MemSystemScope MemFlags = 1 << 2 // SCOPE_SYS (PCIe/host coherent)
)

// WMMALayout specifies row-major vs column-major memory layout for 16x16 WMMA tiles.
type WMMALayout uint8

const (
	WMMARowMajor WMMALayout = 0
	WMMAColMajor WMMALayout = 1
)

// Op enumerates all IR operations lowered by the pure-Go RDNA4 compiler.
type Op uint16

const (
	OpNop Op = iota
	OpConst
	OpArgLoad // load kernarg scalar (32 or 64 bit) from s[0:1] + ImmU32
	OpBuiltin // ImmU32 = BuiltinKind

	// Local variable ops
	OpLocalLoad
	OpLocalStore

	// Integer 32-bit
	OpIAdd
	OpISub
	OpIMul
	OpUDiv
	OpUMod
	OpSDiv
	OpShl
	OpShr
	OpAShr
	OpBitAnd
	OpBitOr
	OpBitXor
	OpBitNot
	OpSNeg
	OpUMin
	OpUMax
	OpSMin
	OpSMax
	OpBitFieldUExtract
	OpBitFieldSExtract

	// Integer 64-bit
	OpIAddU64
	OpISubU64
	OpIMulU64
	OpShlU64
	OpShrU64
	OpBitXorU64
	OpU32ToU64
	OpU64ToU32

	// FP32
	OpFAdd
	OpFSub
	OpFMul
	OpFDiv
	OpFMA
	OpFNeg
	OpFAbs
	OpFMin
	OpFMax
	OpSqrt
	OpRsq
	OpRcp
	OpExp
	OpExp2
	OpLog
	OpSin
	OpCos
	OpFloor
	OpTrunc
	OpRndne

	// FP64
	OpFAdd64
	OpFSub64
	OpFMul64
	OpFDiv64
	OpF32ToF64
	OpF64ToF32
	OpS32ToF64
	OpU32ToF64
	OpU64ToF64
	OpF64ToS32
	OpU64BitsToF64

	// Conversions & packing
	OpS32ToF32
	OpU32ToF32
	OpF32ToS32
	OpF32ToU32
	OpBitcast
	OpPackHalf2x16
	OpF32ToFP16Bits
	OpUnpackFP16Low
	OpUnpackFP16High
	OpUnpackBF16Low
	OpUnpackBF16High
	OpSDotPacked4x8

	// Vectors
	OpVecConstruct
	OpVecExtract

	// Comparisons (all produce TBool in 1 SGPR)
	OpIEq
	OpINe
	OpULt
	OpULe
	OpUGt
	OpUGe
	OpSLt
	OpSLe
	OpSGt
	OpSGe
	OpIEqU64
	OpINeU64
	OpFEq
	OpFNe
	OpFLt
	OpFLe
	OpFGt
	OpFGe
	OpFEq64
	OpFNe64
	OpFLt64
	OpFLe64
	OpFGt64
	OpFGe64

	// Boolean & Select
	OpLogAnd
	OpLogOr
	OpLogNot
	OpSelect

	// Global memory (baseU64, byteOffsetU32)
	OpGlobalLoad // ImmU32 = load width/sign kind, Flags = MemFlags
	OpGlobalStore
	OpGlobalAtomic // ImmU32 = AtomicKind, Flags = MemFlags

	// Shared (LDS) memory
	OpSharedLoad   // ImmU32 = baseOff, Args[0] = byteOffsetU32
	OpSharedStore  // ImmU32 = baseOff, Args[0] = byteOffsetU32, Args[1] = val
	OpSharedAtomic // ImmU32 = baseOff, Args[0] = byteOffsetU32, Args[1] = val (add)
	OpWorkgroupBarrier
	OpMemoryBarrier

	// Wave32 subgroup ops
	OpSubgroupFAdd
	OpSubgroupFMax
	OpSubgroupUAdd
	OpSubgroupUMin
	OpSubgroupShuffle
	OpSubgroupShuffleXor
	OpSubgroupExclusiveAddU32
	OpSubgroupInclusiveAddF32
	OpSubgroupBarrier

	// RDNA4 16x16x16 WMMA ops
	OpWMMALoadShared  // ImmU32 = baseOff | (layout<<24), Args = [elemOffset, strideElems]
	OpWMMALoadGlobal  // ImmU32 = layout, Args = [baseU64, elemOffset, strideElems]
	OpWMMAMulAdd      // Args = [matA, matB, matC]
	OpWMMAStoreShared // ImmU32 = baseOff | (layout<<24), Args = [elemOffset, strideElems, matC]
	OpWMMAStoreGlobal // ImmU32 = layout, Args = [baseU64, elemOffset, strideElems, matC]
	OpWMMAExtract     // ImmU32 = elemIdx (0..7), Args = [matC]
	OpWMMAInsert      // ImmU32 = elemIdx (0..7), Args = [matC, scalarVal]
	OpWMMAZero        // zero-initialized accumulator

	// Structured Control Flow
	OpIf   // Args[0] = cond(TBool), Then = []Inst, Else = []Inst
	OpLoop // Cond = []Inst (produces CondVal), Body = []Inst, Step = []Inst
	OpBreak
	OpContinue
	OpReturn
)

// BuiltinKind identifies hardware thread/workgroup IDs.
const (
	BuiltinWGIdX    uint32 = 0
	BuiltinWGIdY    uint32 = 1
	BuiltinWGIdZ    uint32 = 2
	BuiltinLocalIdx uint32 = 3
	BuiltinGIdX     uint32 = 4
	BuiltinSubLane  uint32 = 5
	BuiltinWaveId   uint32 = 6
)

// GlobalMemKind identifies element width & signedness for OpGlobalLoad/Store.
const (
	MemU8 uint32 = iota
	MemS8
	MemU16
	MemS16
	MemB32
	MemB64
	MemB128
)

// AtomicKind identifies global atomic operations.
const (
	AtomicAddU32 uint32 = iota
	AtomicAddF32
	AtomicOrU32
	AtomicMaxU32
	AtomicExchangeU32
	AtomicCmpSwapU32
)

// Inst represents a single structured IR instruction.
type Inst struct {
	Op      Op
	Dst     Val
	Type    Type
	Args    []Val
	ImmU32  uint32
	ImmU64  uint64
	Flags   MemFlags
	LocalID uint32

	// Structured region sub-blocks (only used for OpIf and OpLoop)
	Then    []Inst
	Else    []Inst
	Cond    []Inst
	CondVal Val
	Body    []Inst
	Step    []Inst
}

type valMeta struct {
	typ       Type
	isConst   bool
	constBits uint64
	isArg     bool
	argOff    uint32
}
