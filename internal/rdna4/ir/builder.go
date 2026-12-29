package ir

import (
	"fmt"
	"math"
)

// Builder constructs a structured SSA IR kernel ready to be compiled directly
// to RDNA4 (gfx1201) machine code (.hsaco).
type Builder struct {
	Name        string
	LocalX      uint32
	KernargSize uint32
	EnableWGIdY            bool
	EnableWGIdZ            bool
	WGPModeZero            bool
	DirectUserSGPR         bool // pass <=64 B kernargs directly in COMPUTE_USER_DATA_0..15 (PM4_IB only)
	AllowNonUniformBarrier bool // explicit escape hatch if a kernel proves uniformity externally

	vals       []valMeta // 1-based (index 0 unused)
	locals     []Type    // 0-based LocalVar.ID -> Type
	ldsBytes   uint32
	argCache   map[uint64]Val // key = (off<<8)|uint64(typ)
	constCache map[uint64]Val // key for 32-bit/bool constants

	bodyStack []*[]Inst
	root      []Inst
}

// NewBuilder creates a new RDNA4 kernel IR builder.
// Defaults to WGPModeZero=true (CU mode, matching RADV ACO for single-CU LDS speed).
func NewBuilder(name string, localX, kernargSize uint32) *Builder {
	b := &Builder{
		Name:        name,
		LocalX:      localX,
		KernargSize: kernargSize,
		WGPModeZero: true,
		vals:        make([]valMeta, 1, 256),
		argCache:    make(map[uint64]Val),
		constCache:  make(map[uint64]Val),
	}
	b.bodyStack = []*[]Inst{&b.root}
	return b
}

func (b *Builder) cur() *[]Inst { return b.bodyStack[len(b.bodyStack)-1] }

func (b *Builder) newVal(t Type) Val {
	id := Val(len(b.vals))
	b.vals = append(b.vals, valMeta{typ: t})
	return id
}

func (b *Builder) TypeOf(v Val) Type { return b.vals[v].typ }

func (b *Builder) emit(inst Inst) Val {
	*b.cur() = append(*b.cur(), inst)
	return inst.Dst
}

func (b *Builder) emitOp(op Op, t Type, args ...Val) Val {
	dst := Val(0)
	if t != TVoid {
		dst = b.newVal(t)
	}
	return b.emit(Inst{Op: op, Dst: dst, Type: t, Args: args})
}

func combineFlags(fs []MemFlags) MemFlags {
	var out MemFlags
	for _, f := range fs {
		out |= f
	}
	return out
}

// =========================================================================
// Constants, Builtins & Kernargs
// =========================================================================

func (b *Builder) ConstU32(v uint32) Val {
	dst := b.newVal(TU32)
	b.vals[dst].isConst = true
	b.vals[dst].constBits = uint64(v)
	return b.emit(Inst{Op: OpConst, Dst: dst, Type: TU32, ImmU64: uint64(v)})
}

func (b *Builder) ConstS32(v int32) Val {
	dst := b.newVal(TS32)
	b.vals[dst].isConst = true
	b.vals[dst].constBits = uint64(uint32(v))
	return b.emit(Inst{Op: OpConst, Dst: dst, Type: TS32, ImmU64: uint64(uint32(v))})
}

func (b *Builder) ConstU64(v uint64) Val {
	dst := b.newVal(TU64)
	b.vals[dst].isConst = true
	b.vals[dst].constBits = v
	return b.emit(Inst{Op: OpConst, Dst: dst, Type: TU64, ImmU64: v})
}

func (b *Builder) ConstF32(v float32) Val {
	bits := uint64(math.Float32bits(v))
	dst := b.newVal(TF32)
	b.vals[dst].isConst = true
	b.vals[dst].constBits = bits
	return b.emit(Inst{Op: OpConst, Dst: dst, Type: TF32, ImmU64: bits})
}

func (b *Builder) ConstF64(v float64) Val {
	bits := math.Float64bits(v)
	dst := b.newVal(TF64)
	b.vals[dst].isConst = true
	b.vals[dst].constBits = bits
	return b.emit(Inst{Op: OpConst, Dst: dst, Type: TF64, ImmU64: bits})
}

func (b *Builder) ConstBool(v bool) Val {
	bits := uint64(0)
	if v {
		bits = 0xFFFFFFFF
	}
	dst := b.newVal(TBool)
	b.vals[dst].isConst = true
	b.vals[dst].constBits = bits
	return b.emit(Inst{Op: OpConst, Dst: dst, Type: TBool, ImmU64: bits})
}

func (b *Builder) ArgU32(off uint32) Val {
	dst := b.newVal(TU32)
	b.vals[dst].isArg = true
	b.vals[dst].argOff = off
	return b.emit(Inst{Op: OpArgLoad, Dst: dst, Type: TU32, ImmU32: off})
}

func (b *Builder) ArgS32(off uint32) Val {
	dst := b.newVal(TS32)
	b.vals[dst].isArg = true
	b.vals[dst].argOff = off
	return b.emit(Inst{Op: OpArgLoad, Dst: dst, Type: TS32, ImmU32: off})
}

func (b *Builder) ArgF32(off uint32) Val {
	dst := b.newVal(TF32)
	b.vals[dst].isArg = true
	b.vals[dst].argOff = off
	return b.emit(Inst{Op: OpArgLoad, Dst: dst, Type: TF32, ImmU32: off})
}

func (b *Builder) ArgU64(off uint32) Val {
	dst := b.newVal(TU64)
	b.vals[dst].isArg = true
	b.vals[dst].argOff = off
	return b.emit(Inst{Op: OpArgLoad, Dst: dst, Type: TU64, ImmU32: off})
}

func (b *Builder) WGIdX() Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpBuiltin, Dst: dst, Type: TU32, ImmU32: BuiltinWGIdX})
}
func (b *Builder) WGIdY() Val {
	b.EnableWGIdY = true
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpBuiltin, Dst: dst, Type: TU32, ImmU32: BuiltinWGIdY})
}
func (b *Builder) WGIdZ() Val {
	b.EnableWGIdY = true
	b.EnableWGIdZ = true
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpBuiltin, Dst: dst, Type: TU32, ImmU32: BuiltinWGIdZ})
}
func (b *Builder) LocalIdx() Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpBuiltin, Dst: dst, Type: TU32, ImmU32: BuiltinLocalIdx})
}
func (b *Builder) GIdX() Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpBuiltin, Dst: dst, Type: TU32, ImmU32: BuiltinGIdX})
}
func (b *Builder) SubLane() Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpBuiltin, Dst: dst, Type: TU32, ImmU32: BuiltinSubLane})
}
func (b *Builder) WaveId() Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpBuiltin, Dst: dst, Type: TU32, ImmU32: BuiltinWaveId})
}

// =========================================================================
// Mutable Local Variables
// =========================================================================

func (b *Builder) DeclareLocal(t Type, initVal Val) LocalVar {
	id := uint32(len(b.locals))
	b.locals = append(b.locals, t)
	lv := LocalVar{ID: id, Type: t}
	if initVal != 0 {
		b.StoreLocal(lv, initVal)
	}
	return lv
}

func (b *Builder) LoadLocal(lv LocalVar) Val {
	dst := b.newVal(lv.Type)
	return b.emit(Inst{Op: OpLocalLoad, Dst: dst, Type: lv.Type, LocalID: lv.ID})
}

func (b *Builder) StoreLocal(lv LocalVar, v Val) {
	b.emit(Inst{Op: OpLocalStore, Type: TVoid, Args: []Val{v}, LocalID: lv.ID})
}

// =========================================================================
// Integer & Bitwise Arithmetic
// =========================================================================

func (b *Builder) IAdd(x, y Val) Val  { return b.emitOp(OpIAdd, b.TypeOf(x), x, y) }
func (b *Builder) ISub(x, y Val) Val  { return b.emitOp(OpISub, b.TypeOf(x), x, y) }
func (b *Builder) IMul(x, y Val) Val  { return b.emitOp(OpIMul, b.TypeOf(x), x, y) }
func (b *Builder) UDiv(x, y Val) Val  { return b.emitOp(OpUDiv, TU32, x, y) }
func (b *Builder) UMod(x, y Val) Val  { return b.emitOp(OpUMod, TU32, x, y) }
func (b *Builder) SDiv(x, y Val) Val  { return b.emitOp(OpSDiv, TS32, x, y) }
func (b *Builder) Shl(x, s Val) Val   { return b.emitOp(OpShl, b.TypeOf(x), x, s) }
func (b *Builder) Shr(x, s Val) Val   { return b.emitOp(OpShr, b.TypeOf(x), x, s) }
func (b *Builder) AShr(x, s Val) Val  { return b.emitOp(OpAShr, TS32, x, s) }
func (b *Builder) BitAnd(x, y Val) Val { return b.emitOp(OpBitAnd, b.TypeOf(x), x, y) }
func (b *Builder) BitOr(x, y Val) Val  { return b.emitOp(OpBitOr, b.TypeOf(x), x, y) }
func (b *Builder) BitXor(x, y Val) Val { return b.emitOp(OpBitXor, b.TypeOf(x), x, y) }
func (b *Builder) BitNot(x Val) Val    { return b.emitOp(OpBitNot, b.TypeOf(x), x) }
func (b *Builder) SNeg(x Val) Val      { return b.emitOp(OpSNeg, TS32, x) }
func (b *Builder) UMin(x, y Val) Val   { return b.emitOp(OpUMin, TU32, x, y) }
func (b *Builder) UMax(x, y Val) Val   { return b.emitOp(OpUMax, TU32, x, y) }
func (b *Builder) SMin(x, y Val) Val   { return b.emitOp(OpSMin, TS32, x, y) }
func (b *Builder) SMax(x, y Val) Val   { return b.emitOp(OpSMax, TS32, x, y) }
func (b *Builder) BitFieldUExtract(base, offset, count Val) Val {
	return b.emitOp(OpBitFieldUExtract, TU32, base, offset, count)
}
func (b *Builder) BitFieldSExtract(base, offset, count Val) Val {
	return b.emitOp(OpBitFieldSExtract, TS32, base, offset, count)
}

func (b *Builder) IAddU64(x, y Val) Val   { return b.emitOp(OpIAddU64, TU64, x, y) }
func (b *Builder) ISubU64(x, y Val) Val   { return b.emitOp(OpISubU64, TU64, x, y) }
func (b *Builder) IMulU64(x, y Val) Val   { return b.emitOp(OpIMulU64, TU64, x, y) }
func (b *Builder) ShlU64(x, s Val) Val    { return b.emitOp(OpShlU64, TU64, x, s) }
func (b *Builder) ShrU64(x, s Val) Val    { return b.emitOp(OpShrU64, TU64, x, s) }
func (b *Builder) BitXorU64(x, y Val) Val { return b.emitOp(OpBitXorU64, TU64, x, y) }
func (b *Builder) U32ToU64(x Val) Val     { return b.emitOp(OpU32ToU64, TU64, x) }
func (b *Builder) U64ToU32(x Val) Val     { return b.emitOp(OpU64ToU32, TU32, x) }

// =========================================================================
// FP32 & FP64 Math
// =========================================================================

func (b *Builder) FAdd(x, y Val) Val      { return b.emitOp(OpFAdd, TF32, x, y) }
func (b *Builder) FSub(x, y Val) Val      { return b.emitOp(OpFSub, TF32, x, y) }
func (b *Builder) FMul(x, y Val) Val      { return b.emitOp(OpFMul, TF32, x, y) }
func (b *Builder) FDiv(x, y Val) Val      { return b.emitOp(OpFDiv, TF32, x, y) }
func (b *Builder) FMA(x, y, z Val) Val    { return b.emitOp(OpFMA, TF32, x, y, z) }
func (b *Builder) FNeg(x Val) Val         { return b.emitOp(OpFNeg, TF32, x) }
func (b *Builder) FAbs(x Val) Val         { return b.emitOp(OpFAbs, TF32, x) }
func (b *Builder) FMin(x, y Val) Val      { return b.emitOp(OpFMin, TF32, x, y) }
func (b *Builder) FMax(x, y Val) Val      { return b.emitOp(OpFMax, TF32, x, y) }
func (b *Builder) FClamp(x, lo, hi Val) Val { return b.FMin(b.FMax(x, lo), hi) }
func (b *Builder) Sqrt(x Val) Val         { return b.emitOp(OpSqrt, TF32, x) }
func (b *Builder) Rsq(x Val) Val          { return b.emitOp(OpRsq, TF32, x) }
func (b *Builder) Rcp(x Val) Val          { return b.emitOp(OpRcp, TF32, x) }
func (b *Builder) Exp(x Val) Val          { return b.emitOp(OpExp, TF32, x) }
func (b *Builder) Exp2(x Val) Val         { return b.emitOp(OpExp2, TF32, x) }
func (b *Builder) Log(x Val) Val          { return b.emitOp(OpLog, TF32, x) }
func (b *Builder) Sin(x Val) Val          { return b.emitOp(OpSin, TF32, x) }
func (b *Builder) Cos(x Val) Val          { return b.emitOp(OpCos, TF32, x) }
func (b *Builder) Floor(x Val) Val        { return b.emitOp(OpFloor, TF32, x) }
func (b *Builder) Trunc(x Val) Val        { return b.emitOp(OpTrunc, TF32, x) }
func (b *Builder) Rndne(x Val) Val        { return b.emitOp(OpRndne, TF32, x) }
func (b *Builder) Sigmoid(x Val) Val      { return b.Rcp(b.FAdd(b.ConstF32(1.0), b.Exp(b.FNeg(x)))) }
func (b *Builder) SiLU(x Val) Val         { return b.FMul(x, b.Sigmoid(x)) }

func (b *Builder) FAdd64(x, y Val) Val    { return b.emitOp(OpFAdd64, TF64, x, y) }
func (b *Builder) FSub64(x, y Val) Val    { return b.emitOp(OpFSub64, TF64, x, y) }
func (b *Builder) FMul64(x, y Val) Val    { return b.emitOp(OpFMul64, TF64, x, y) }
func (b *Builder) FDiv64(x, y Val) Val    { return b.emitOp(OpFDiv64, TF64, x, y) }
func (b *Builder) F32ToF64(x Val) Val     { return b.emitOp(OpF32ToF64, TF64, x) }
func (b *Builder) F64ToF32(x Val) Val     { return b.emitOp(OpF64ToF32, TF32, x) }
func (b *Builder) S32ToF64(x Val) Val     { return b.emitOp(OpS32ToF64, TF64, x) }
func (b *Builder) U32ToF64(x Val) Val     { return b.emitOp(OpU32ToF64, TF64, x) }
func (b *Builder) U64ToF64(x Val) Val     { return b.emitOp(OpU64ToF64, TF64, x) }
func (b *Builder) F64ToS32(x Val) Val     { return b.emitOp(OpF64ToS32, TS32, x) }
func (b *Builder) U64BitsToF64(x Val) Val { return b.emitOp(OpU64BitsToF64, TF64, x) }

// =========================================================================
// Conversions, Packing & Vectors
// =========================================================================

func (b *Builder) S32ToF32(x Val) Val            { return b.emitOp(OpS32ToF32, TF32, x) }
func (b *Builder) U32ToF32(x Val) Val            { return b.emitOp(OpU32ToF32, TF32, x) }
func (b *Builder) F32ToS32(x Val) Val            { return b.emitOp(OpF32ToS32, TS32, x) }
func (b *Builder) F32ToU32(x Val) Val            { return b.emitOp(OpF32ToU32, TU32, x) }
func (b *Builder) U32BitsToF32(x Val) Val        { return b.emitOp(OpBitcast, TF32, x) }
func (b *Builder) F32ToU32Bits(x Val) Val        { return b.emitOp(OpBitcast, TU32, x) }
func (b *Builder) BitcastS32(x Val) Val          { return b.emitOp(OpBitcast, TS32, x) }
func (b *Builder) BitcastU32(x Val) Val          { return b.emitOp(OpBitcast, TU32, x) }
func (b *Builder) PackHalf2x16(lo, hi Val) Val   { return b.emitOp(OpPackHalf2x16, TU32, lo, hi) }
func (b *Builder) F32ToFP16Bits(x Val) Val       { return b.emitOp(OpF32ToFP16Bits, TU32, x) }
func (b *Builder) UnpackFP16Low(u Val) Val       { return b.emitOp(OpUnpackFP16Low, TF32, u) }
func (b *Builder) UnpackFP16High(u Val) Val      { return b.emitOp(OpUnpackFP16High, TF32, u) }
func (b *Builder) UnpackBF16Low(u Val) Val       { return b.emitOp(OpUnpackBF16Low, TF32, u) }
func (b *Builder) UnpackBF16High(u Val) Val      { return b.emitOp(OpUnpackBF16High, TF32, u) }
func (b *Builder) SDotPacked4x8(a, c, acc Val) Val { return b.emitOp(OpSDotPacked4x8, TS32, a, c, acc) }

func (b *Builder) ConstructVec2F32(x, y Val) Val       { return b.emitOp(OpVecConstruct, TVec2F32, x, y) }
func (b *Builder) ConstructVec2U32(x, y Val) Val       { return b.emitOp(OpVecConstruct, TVec2U32, x, y) }
func (b *Builder) ConstructVec4F32(x, y, z, w Val) Val { return b.emitOp(OpVecConstruct, TVec4F32, x, y, z, w) }
func (b *Builder) ConstructVec4U32(x, y, z, w Val) Val { return b.emitOp(OpVecConstruct, TVec4U32, x, y, z, w) }

func (b *Builder) Extract(vec Val, lane uint32) Val {
	vt := b.TypeOf(vec)
	var elemT Type
	switch vt {
	case TVec2F32, TVec4F32:
		elemT = TF32
	case TVec2U32, TVec4U32:
		elemT = TU32
	default:
		panic(fmt.Sprintf("ir.Extract: non-vector type %d", vt))
	}
	dst := b.newVal(elemT)
	return b.emit(Inst{Op: OpVecExtract, Dst: dst, Type: elemT, Args: []Val{vec}, ImmU32: lane})
}

// =========================================================================
// Comparisons & Select
// =========================================================================

func (b *Builder) IEq(x, y Val) Val    { return b.emitOp(OpIEq, TBool, x, y) }
func (b *Builder) INe(x, y Val) Val    { return b.emitOp(OpINe, TBool, x, y) }
func (b *Builder) ULt(x, y Val) Val    { return b.emitOp(OpULt, TBool, x, y) }
func (b *Builder) ULe(x, y Val) Val    { return b.emitOp(OpULe, TBool, x, y) }
func (b *Builder) UGt(x, y Val) Val    { return b.emitOp(OpUGt, TBool, x, y) }
func (b *Builder) UGe(x, y Val) Val    { return b.emitOp(OpUGe, TBool, x, y) }
func (b *Builder) SLt(x, y Val) Val    { return b.emitOp(OpSLt, TBool, x, y) }
func (b *Builder) SLe(x, y Val) Val    { return b.emitOp(OpSLe, TBool, x, y) }
func (b *Builder) SGt(x, y Val) Val    { return b.emitOp(OpSGt, TBool, x, y) }
func (b *Builder) SGe(x, y Val) Val    { return b.emitOp(OpSGe, TBool, x, y) }
func (b *Builder) IEqU64(x, y Val) Val { return b.emitOp(OpIEqU64, TBool, x, y) }
func (b *Builder) INeU64(x, y Val) Val { return b.emitOp(OpINeU64, TBool, x, y) }

func (b *Builder) FEq(x, y Val) Val   { return b.emitOp(OpFEq, TBool, x, y) }
func (b *Builder) FNe(x, y Val) Val   { return b.emitOp(OpFNe, TBool, x, y) }
func (b *Builder) FLt(x, y Val) Val   { return b.emitOp(OpFLt, TBool, x, y) }
func (b *Builder) FLe(x, y Val) Val   { return b.emitOp(OpFLe, TBool, x, y) }
func (b *Builder) FGt(x, y Val) Val   { return b.emitOp(OpFGt, TBool, x, y) }
func (b *Builder) FGe(x, y Val) Val   { return b.emitOp(OpFGe, TBool, x, y) }
func (b *Builder) FEq64(x, y Val) Val { return b.emitOp(OpFEq64, TBool, x, y) }
func (b *Builder) FNe64(x, y Val) Val { return b.emitOp(OpFNe64, TBool, x, y) }
func (b *Builder) FLt64(x, y Val) Val { return b.emitOp(OpFLt64, TBool, x, y) }
func (b *Builder) FLe64(x, y Val) Val { return b.emitOp(OpFLe64, TBool, x, y) }
func (b *Builder) FGt64(x, y Val) Val { return b.emitOp(OpFGt64, TBool, x, y) }
func (b *Builder) FGe64(x, y Val) Val { return b.emitOp(OpFGe64, TBool, x, y) }

func (b *Builder) LogAnd(x, y Val) Val { return b.emitOp(OpLogAnd, TBool, x, y) }
func (b *Builder) LogOr(x, y Val) Val  { return b.emitOp(OpLogOr, TBool, x, y) }
func (b *Builder) LogNot(x Val) Val    { return b.emitOp(OpLogNot, TBool, x) }
func (b *Builder) Select(cond, trueVal, falseVal Val) Val {
	return b.emitOp(OpSelect, b.TypeOf(trueVal), cond, trueVal, falseVal)
}

// =========================================================================
// Global Memory (flat 64-bit GPU VA + element index)
// =========================================================================

func (b *Builder) loadGlobalByteOff(t Type, kind uint32, baseU64, byteOffU32 Val, flags ...MemFlags) Val {
	dst := b.newVal(t)
	return b.emit(Inst{Op: OpGlobalLoad, Dst: dst, Type: t, Args: []Val{baseU64, byteOffU32}, ImmU32: kind, Flags: combineFlags(flags)})
}

func (b *Builder) storeGlobalByteOff(kind uint32, baseU64, byteOffU32, val Val, flags ...MemFlags) {
	b.emit(Inst{Op: OpGlobalStore, Type: TVoid, Args: []Val{baseU64, byteOffU32, val}, ImmU32: kind, Flags: combineFlags(flags)})
}

func (b *Builder) LoadByteOffU8(baseU64, byteOff Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TU32, MemU8, baseU64, byteOff, flags...)
}
func (b *Builder) LoadByteOffS8(baseU64, byteOff Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TS32, MemS8, baseU64, byteOff, flags...)
}
func (b *Builder) LoadByteOffU16(baseU64, byteOff Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TU32, MemU16, baseU64, byteOff, flags...)
}
func (b *Builder) LoadByteOffU32(baseU64, byteOff Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TU32, MemB32, baseU64, byteOff, flags...)
}
func (b *Builder) LoadByteOffF32(baseU64, byteOff Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TF32, MemB32, baseU64, byteOff, flags...)
}
func (b *Builder) LoadByteOffVec4U32(baseU64, byteOff Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TVec4U32, MemB128, baseU64, byteOff, flags...)
}
func (b *Builder) LoadByteOffVec4F32(baseU64, byteOff Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TVec4F32, MemB128, baseU64, byteOff, flags...)
}
func (b *Builder) StoreByteOffU8(baseU64, byteOff, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemU8, baseU64, byteOff, val, flags...)
}
func (b *Builder) StoreByteOffU16(baseU64, byteOff, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemU16, baseU64, byteOff, val, flags...)
}
func (b *Builder) StoreByteOffU32(baseU64, byteOff, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB32, baseU64, byteOff, val, flags...)
}
func (b *Builder) StoreByteOffF32(baseU64, byteOff, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB32, baseU64, byteOff, val, flags...)
}
func (b *Builder) StoreByteOffVec4U32(baseU64, byteOff, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB128, baseU64, byteOff, val, flags...)
}
func (b *Builder) StoreByteOffVec4F32(baseU64, byteOff, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB128, baseU64, byteOff, val, flags...)
}

func (b *Builder) LoadUnalignedU16(baseU64, byteOff Val, flags ...MemFlags) Val {
	b0 := b.LoadByteOffU8(baseU64, byteOff, flags...)
	b1 := b.LoadByteOffU8(baseU64, b.IAdd(byteOff, b.ConstU32(1)), flags...)
	return b.BitOr(b0, b.Shl(b1, b.ConstU32(8)))
}
func (b *Builder) LoadUnalignedU32(baseU64, byteOff Val, flags ...MemFlags) Val {
	lo := b.LoadUnalignedU16(baseU64, byteOff, flags...)
	hi := b.LoadUnalignedU16(baseU64, b.IAdd(byteOff, b.ConstU32(2)), flags...)
	return b.BitOr(lo, b.Shl(hi, b.ConstU32(16)))
}

func (b *Builder) LoadU8(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TU32, MemU8, baseU64, idx, flags...)
}
func (b *Builder) LoadS8(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TS32, MemS8, baseU64, idx, flags...)
}
func (b *Builder) LoadU16(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TU32, MemU16, baseU64, b.Shl(idx, b.ConstU32(1)), flags...)
}
func (b *Builder) LoadS16(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TS32, MemS16, baseU64, b.Shl(idx, b.ConstU32(1)), flags...)
}
func (b *Builder) LoadU32(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TU32, MemB32, baseU64, b.Shl(idx, b.ConstU32(2)), flags...)
}
func (b *Builder) LoadF32(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TF32, MemB32, baseU64, b.Shl(idx, b.ConstU32(2)), flags...)
}
func (b *Builder) LoadU64(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TU64, MemB64, baseU64, b.Shl(idx, b.ConstU32(3)), flags...)
}
func (b *Builder) LoadF64(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TF64, MemB64, baseU64, b.Shl(idx, b.ConstU32(3)), flags...)
}
func (b *Builder) LoadVec2U32(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TVec2U32, MemB64, baseU64, b.Shl(idx, b.ConstU32(3)), flags...)
}
func (b *Builder) LoadVec4U32(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TVec4U32, MemB128, baseU64, b.Shl(idx, b.ConstU32(4)), flags...)
}
func (b *Builder) LoadVec4F32(baseU64, idx Val, flags ...MemFlags) Val {
	return b.loadGlobalByteOff(TVec4F32, MemB128, baseU64, b.Shl(idx, b.ConstU32(4)), flags...)
}

func (b *Builder) StoreU8(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemU8, baseU64, idx, val, flags...)
}
func (b *Builder) StoreU16(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemU16, baseU64, b.Shl(idx, b.ConstU32(1)), val, flags...)
}
func (b *Builder) StoreU32(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB32, baseU64, b.Shl(idx, b.ConstU32(2)), val, flags...)
}
func (b *Builder) StoreF32(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB32, baseU64, b.Shl(idx, b.ConstU32(2)), val, flags...)
}
func (b *Builder) StoreU64(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB64, baseU64, b.Shl(idx, b.ConstU32(3)), val, flags...)
}
func (b *Builder) StoreF64(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB64, baseU64, b.Shl(idx, b.ConstU32(3)), val, flags...)
}
func (b *Builder) StoreVec2U32(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB64, baseU64, b.Shl(idx, b.ConstU32(3)), val, flags...)
}
func (b *Builder) StoreVec4U32(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB128, baseU64, b.Shl(idx, b.ConstU32(4)), val, flags...)
}
func (b *Builder) StoreVec4F32(baseU64, idx, val Val, flags ...MemFlags) {
	b.storeGlobalByteOff(MemB128, baseU64, b.Shl(idx, b.ConstU32(4)), val, flags...)
}

func (b *Builder) AtomicAddGlobalU32(baseU64, idx, val Val, flags ...MemFlags) Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpGlobalAtomic, Dst: dst, Type: TU32, Args: []Val{baseU64, b.Shl(idx, b.ConstU32(2)), val}, ImmU32: AtomicAddU32, Flags: combineFlags(flags)})
}
func (b *Builder) AtomicAddGlobalF32(baseU64, idx, val Val, flags ...MemFlags) {
	b.emit(Inst{Op: OpGlobalAtomic, Type: TVoid, Args: []Val{baseU64, b.Shl(idx, b.ConstU32(2)), val}, ImmU32: AtomicAddF32, Flags: combineFlags(flags)})
}
func (b *Builder) AtomicOrGlobalU32(baseU64, idx, val Val, flags ...MemFlags) Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpGlobalAtomic, Dst: dst, Type: TU32, Args: []Val{baseU64, b.Shl(idx, b.ConstU32(2)), val}, ImmU32: AtomicOrU32, Flags: combineFlags(flags)})
}
func (b *Builder) AtomicMaxGlobalU32(baseU64, idx, val Val, flags ...MemFlags) Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpGlobalAtomic, Dst: dst, Type: TU32, Args: []Val{baseU64, b.Shl(idx, b.ConstU32(2)), val}, ImmU32: AtomicMaxU32, Flags: combineFlags(flags)})
}
func (b *Builder) AtomicExchangeGlobalU32(baseU64, idx, val Val, flags ...MemFlags) Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpGlobalAtomic, Dst: dst, Type: TU32, Args: []Val{baseU64, b.Shl(idx, b.ConstU32(2)), val}, ImmU32: AtomicExchangeU32, Flags: combineFlags(flags)})
}
func (b *Builder) AtomicCmpSwapGlobalU32(baseU64, idx, cmpVal, swapVal Val, flags ...MemFlags) Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpGlobalAtomic, Dst: dst, Type: TU32, Args: []Val{baseU64, b.Shl(idx, b.ConstU32(2)), swapVal, cmpVal}, ImmU32: AtomicCmpSwapU32, Flags: combineFlags(flags)})
}

// =========================================================================
// Shared Memory (LDS)
// =========================================================================

func (b *Builder) DeclareShared(elemType Type, length uint32) SharedArray {
	eb := elemType.ByteSize()
	align := eb
	if align < 16 {
		align = 16
	}
	base := (b.ldsBytes + align - 1) &^ (align - 1)
	b.ldsBytes = base + length*eb
	return SharedArray{BaseOff: base, ElemBytes: eb, ElemType: elemType, Len: length}
}

func (b *Builder) sharedByteOff(arr SharedArray, idx Val) Val {
	switch arr.ElemBytes {
	case 2:
		return b.Shl(idx, b.ConstU32(1))
	case 4:
		return b.Shl(idx, b.ConstU32(2))
	case 8:
		return b.Shl(idx, b.ConstU32(3))
	case 16:
		return b.Shl(idx, b.ConstU32(4))
	default:
		return b.IMul(idx, b.ConstU32(arr.ElemBytes))
	}
}

func (b *Builder) LoadShared(arr SharedArray, idx Val) Val {
	dst := b.newVal(arr.ElemType)
	return b.emit(Inst{Op: OpSharedLoad, Dst: dst, Type: arr.ElemType, Args: []Val{b.sharedByteOff(arr, idx)}, ImmU32: arr.BaseOff})
}

func (b *Builder) StoreShared(arr SharedArray, idx, val Val) {
	b.emit(Inst{Op: OpSharedStore, Type: TVoid, Args: []Val{b.sharedByteOff(arr, idx), val}, ImmU32: arr.BaseOff})
}

func (b *Builder) AtomicAddSharedU32(arr SharedArray, idx, val Val) Val {
	dst := b.newVal(TU32)
	return b.emit(Inst{Op: OpSharedAtomic, Dst: dst, Type: TU32, Args: []Val{b.sharedByteOff(arr, idx), val}, ImmU32: arr.BaseOff})
}

func (b *Builder) WorkgroupBarrier() { b.emitOp(OpWorkgroupBarrier, TVoid) }
func (b *Builder) MemoryBarrier()    { b.emitOp(OpMemoryBarrier, TVoid) }

// =========================================================================
// Wave32 Subgroup Ops
// =========================================================================

func (b *Builder) SubgroupFAdd(v Val) Val                { return b.emitOp(OpSubgroupFAdd, TF32, v) }
func (b *Builder) SubgroupFMax(v Val) Val                { return b.emitOp(OpSubgroupFMax, TF32, v) }
func (b *Builder) SubgroupUAdd(v Val) Val                { return b.emitOp(OpSubgroupUAdd, TU32, v) }
func (b *Builder) SubgroupUMin(v Val) Val                { return b.emitOp(OpSubgroupUMin, TU32, v) }
func (b *Builder) SubgroupShuffle(v, lane Val) Val       { return b.emitOp(OpSubgroupShuffle, b.TypeOf(v), v, lane) }
func (b *Builder) SubgroupShuffleXor(v, mask Val) Val    { return b.emitOp(OpSubgroupShuffleXor, b.TypeOf(v), v, mask) }
func (b *Builder) SubgroupExclusiveAddU32(v Val) Val     { return b.emitOp(OpSubgroupExclusiveAddU32, TU32, v) }
func (b *Builder) SubgroupInclusiveAddF32(v Val) Val     { return b.emitOp(OpSubgroupInclusiveAddF32, TF32, v) }
func (b *Builder) SubgroupBarrier()                      { b.emitOp(OpSubgroupBarrier, TVoid) }

// =========================================================================
// RDNA4 16x16x16 WMMA Ops
// =========================================================================

func (b *Builder) WMMAZero(matType Type) Val {
	return b.emitOp(OpWMMAZero, matType)
}

func (b *Builder) WMMALoadShared(matType Type, arr SharedArray, elemOff, strideElems Val, layout WMMALayout) Val {
	dst := b.newVal(matType)
	imm := (arr.BaseOff & 0xFFFFFF) | (uint32(layout) << 24)
	return b.emit(Inst{Op: OpWMMALoadShared, Dst: dst, Type: matType, Args: []Val{elemOff, strideElems}, ImmU32: imm})
}

func (b *Builder) WMMALoadGlobal(matType Type, baseU64, elemOff, strideElems Val, layout WMMALayout) Val {
	dst := b.newVal(matType)
	return b.emit(Inst{Op: OpWMMALoadGlobal, Dst: dst, Type: matType, Args: []Val{baseU64, elemOff, strideElems}, ImmU32: uint32(layout)})
}

func (b *Builder) WMMAMulAdd(matA, matB, matC Val) Val {
	return b.emitOp(OpWMMAMulAdd, b.TypeOf(matC), matA, matB, matC)
}

func (b *Builder) WMMAStoreShared(arr SharedArray, elemOff, strideElems, matC Val, layout WMMALayout) {
	imm := (arr.BaseOff & 0xFFFFFF) | (uint32(layout) << 24)
	b.emit(Inst{Op: OpWMMAStoreShared, Type: TVoid, Args: []Val{elemOff, strideElems, matC}, ImmU32: imm})
}

func (b *Builder) WMMAStoreGlobal(baseU64, elemOff, strideElems, matC Val, layout WMMALayout) {
	b.emit(Inst{Op: OpWMMAStoreGlobal, Type: TVoid, Args: []Val{baseU64, elemOff, strideElems, matC}, ImmU32: uint32(layout)})
}

func (b *Builder) WMMAExtract(matC Val, elemIdx uint32) Val {
	var et Type
	switch b.TypeOf(matC) {
	case TMatC_F32:
		et = TF32
	case TMatC_S32:
		et = TS32
	default:
		panic(fmt.Sprintf("ir.WMMAExtract: unsupported type %d", b.TypeOf(matC)))
	}
	dst := b.newVal(et)
	return b.emit(Inst{Op: OpWMMAExtract, Dst: dst, Type: et, Args: []Val{matC}, ImmU32: elemIdx})
}

func (b *Builder) WMMAInsert(matC Val, elemIdx uint32, scalarVal Val) Val {
	t := b.TypeOf(matC)
	dst := b.newVal(t)
	return b.emit(Inst{Op: OpWMMAInsert, Dst: dst, Type: t, Args: []Val{matC, scalarVal}, ImmU32: elemIdx})
}

// =========================================================================
// Structured Control Flow
// =========================================================================

func (b *Builder) If(cond Val, thenFn func()) {
	b.IfElse(cond, thenFn, nil)
}

func (b *Builder) IfElse(cond Val, thenFn, elseFn func()) {
	var thenInsts, elseInsts []Inst
	b.bodyStack = append(b.bodyStack, &thenInsts)
	thenFn()
	b.bodyStack = b.bodyStack[:len(b.bodyStack)-1]

	if elseFn != nil {
		b.bodyStack = append(b.bodyStack, &elseInsts)
		elseFn()
		b.bodyStack = b.bodyStack[:len(b.bodyStack)-1]
	}
	b.emit(Inst{Op: OpIf, Type: TVoid, Args: []Val{cond}, Then: thenInsts, Else: elseInsts})
}

func (b *Builder) While(condFn func() Val, bodyFn func()) {
	var condInsts, bodyInsts []Inst
	b.bodyStack = append(b.bodyStack, &condInsts)
	condVal := condFn()
	b.bodyStack = b.bodyStack[:len(b.bodyStack)-1]

	b.bodyStack = append(b.bodyStack, &bodyInsts)
	bodyFn()
	b.bodyStack = b.bodyStack[:len(b.bodyStack)-1]

	b.emit(Inst{Op: OpLoop, Type: TVoid, Cond: condInsts, CondVal: condVal, Body: bodyInsts})
}

// ForU32 emits a structured loop `for i := start; i < end; i += step { bodyFn(i) }`.
func (b *Builder) ForU32(start, end, step Val, bodyFn func(i Val)) {
	iv := b.DeclareLocal(TU32, start)
	var condInsts, bodyInsts, stepInsts []Inst

	b.bodyStack = append(b.bodyStack, &condInsts)
	curI := b.LoadLocal(iv)
	condVal := b.ULt(curI, end)
	b.bodyStack = b.bodyStack[:len(b.bodyStack)-1]

	b.bodyStack = append(b.bodyStack, &bodyInsts)
	bodyFn(curI)
	b.bodyStack = b.bodyStack[:len(b.bodyStack)-1]

	b.bodyStack = append(b.bodyStack, &stepInsts)
	b.StoreLocal(iv, b.IAdd(b.LoadLocal(iv), step))
	b.bodyStack = b.bodyStack[:len(b.bodyStack)-1]

	b.emit(Inst{Op: OpLoop, Type: TVoid, Cond: condInsts, CondVal: condVal, Body: bodyInsts, Step: stepInsts})
}

// ForU32Accum emits `for i := start; i < end; i += step` carrying one F32 accumulator.
func (b *Builder) ForU32Accum(start, end, step, initAcc Val, bodyFn func(i, acc Val) Val) Val {
	acc := b.DeclareLocal(TF32, initAcc)
	b.ForU32(start, end, step, func(i Val) {
		b.StoreLocal(acc, bodyFn(i, b.LoadLocal(acc)))
	})
	return b.LoadLocal(acc)
}

// ForU32AccumN emits `for i := start; i < end; i += step` carrying N F32 accumulators.
func (b *Builder) ForU32AccumN(start, end, step Val, initAccs []Val, bodyFn func(i Val, accs []Val) []Val) []Val {
	lvs := make([]LocalVar, len(initAccs))
	for k, v := range initAccs {
		lvs[k] = b.DeclareLocal(TF32, v)
	}
	b.ForU32(start, end, step, func(i Val) {
		cur := make([]Val, len(lvs))
		for k, lv := range lvs {
			cur[k] = b.LoadLocal(lv)
		}
		next := bodyFn(i, cur)
		for k, lv := range lvs {
			b.StoreLocal(lv, next[k])
		}
	})
	out := make([]Val, len(lvs))
	for k, lv := range lvs {
		out[k] = b.LoadLocal(lv)
	}
	return out
}

// ForU32AccumPairF32U32 emits a counted loop carrying one F32 and one U32 accumulator.
func (b *Builder) ForU32AccumPairF32U32(start, end, step, initF, initU Val, bodyFn func(i, accF, accU Val) (Val, Val)) (Val, Val) {
	lvF := b.DeclareLocal(TF32, initF)
	lvU := b.DeclareLocal(TU32, initU)
	b.ForU32(start, end, step, func(i Val) {
		nf, nu := bodyFn(i, b.LoadLocal(lvF), b.LoadLocal(lvU))
		b.StoreLocal(lvF, nf)
		b.StoreLocal(lvU, nu)
	})
	return b.LoadLocal(lvF), b.LoadLocal(lvU)
}

func (b *Builder) Break()    { b.emitOp(OpBreak, TVoid) }
func (b *Builder) Continue() { b.emitOp(OpContinue, TVoid) }
func (b *Builder) Return()   { b.emitOp(OpReturn, TVoid) }
