package isa

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
	"github.com/sasasin/sinference/internal/rdna4/ir"
)

// Kernarg field type tags for NewKB.
const (
	ArgTypeU64 uint32 = 1
	ArgTypeU32 uint32 = 2
	ArgTypeF32 uint32 = 3
	ArgTypeS32 uint32 = 4
)

// KB is a pure-Go RDNA4 (gfx1201) ergonomic kernel builder wrapping internal/rdna4/ir.
// Compiles directly to RDNA4 machine code (rdna4.KernelSpec) without external shader compilers.
type KB struct {
	B       *ir.Builder
	pcTypes []uint32
	pcOffs  []uint32

	// Common zero-VGPR rematerialized constants
	C0, C1, C2, C3, C4, C5, C6, C7, C8, C16, C32 ir.Val
	CF0, CF1, CFHalf, CFQuarter                  ir.Val
}

// NewKB creates a new pure-Go RDNA4 kernel builder with the given workgroup size and kernarg layout.
func NewKB(name string, localX uint32, pcTypes, pcOffs []uint32) *KB {
	var kaSize uint32
	for i, off := range pcOffs {
		sz := uint32(4)
		if i < len(pcTypes) && pcTypes[i] == ArgTypeU64 {
			sz = 8
		}
		if off+sz > kaSize {
			kaSize = off + sz
		}
	}
	kaSize = (kaSize + 7) &^ 7
	if kaSize < 16 {
		kaSize = 16
	}
	b := ir.NewBuilder(name, localX, kaSize)
	kb := &KB{
		B:         b,
		pcTypes:   pcTypes,
		pcOffs:    pcOffs,
		C0:        b.ConstU32(0),
		C1:        b.ConstU32(1),
		C2:        b.ConstU32(2),
		C3:        b.ConstU32(3),
		C4:        b.ConstU32(4),
		C5:        b.ConstU32(5),
		C6:        b.ConstU32(6),
		C7:        b.ConstU32(7),
		C8:        b.ConstU32(8),
		C16:       b.ConstU32(16),
		C32:       b.ConstU32(32),
		CF0:       b.ConstF32(0),
		CF1:       b.ConstF32(1),
		CFHalf:    b.ConstF32(0.5),
		CFQuarter: b.ConstF32(0.25),
	}
	return kb
}

// EnableDirectUserSGPR opts this kernel into passing <= 64 B kernargs directly via
// COMPUTE_USER_DATA_0..15 (PM4_IB only), eliminating the initial s_load + s_wait_kmcnt(0).
func (kb *KB) EnableDirectUserSGPR() {
	if kb.B.KernargSize == 0 || kb.B.KernargSize > 64 {
		panic(fmt.Sprintf("isa.KB.EnableDirectUserSGPR(%s): KernargSize=%d exceeds 64 B", kb.B.Name, kb.B.KernargSize))
	}
	kb.B.DirectUserSGPR = true
}

func (kb *KB) Build() rdna4.KernelSpec {
	if len(kb.pcTypes) != len(kb.pcOffs) {
		panic(fmt.Sprintf("isa.KB.Build(%s): pcTypes len %d != pcOffs len %d", kb.B.Name, len(kb.pcTypes), len(kb.pcOffs)))
	}
	// Validate declared pcOffs / pcTypes alignment and non-overlap.
	declared := make(map[uint32]rdna4.KernargField, len(kb.pcOffs))
	for i, off := range kb.pcOffs {
		kind := uint8(kb.pcTypes[i])
		sz := uint32(4)
		align := uint32(4)
		if kb.pcTypes[i] == ArgTypeU64 {
			sz = 8
			align = 8
		}
		if off%align != 0 {
			panic(fmt.Sprintf("isa.KB.Build(%s): arg %d offset %d not %d-byte aligned", kb.B.Name, i, off, align))
		}
		if prev, dup := declared[off]; dup {
			panic(fmt.Sprintf("isa.KB.Build(%s): duplicate arg offset %d (sizes %d and %d)", kb.B.Name, off, prev.Size, sz))
		}
		declared[off] = rdna4.KernargField{Offset: off, Size: sz, Kind: kind}
	}
	sp, err := kb.B.Compile()
	if err != nil {
		panic(fmt.Sprintf("isa.KB.Build(%s): %v", kb.B.Name, err))
	}
	// Verify every actual OpArgLoad in the IR matches a declared field's offset and size.
	for _, f := range sp.KernargFields {
		decl, ok := declared[f.Offset]
		if !ok {
			panic(fmt.Sprintf("isa.KB.Build(%s): IR loads undeclared kernarg offset %d (size %d)", kb.B.Name, f.Offset, f.Size))
		}
		if decl.Size != f.Size {
			panic(fmt.Sprintf("isa.KB.Build(%s): IR loads offset %d with size %d, declared size %d", kb.B.Name, f.Offset, f.Size, decl.Size))
		}
	}
	return sp
}

// Kernarg loaders
func (kb *KB) ArgU64(idx int) ir.Val { return kb.B.ArgU64(kb.pcOffs[idx]) }
func (kb *KB) ArgU32(idx int) ir.Val { return kb.B.ArgU32(kb.pcOffs[idx]) }
func (kb *KB) ArgS32(idx int) ir.Val { return kb.B.ArgS32(kb.pcOffs[idx]) }
func (kb *KB) ArgF32(idx int) ir.Val { return kb.B.ArgF32(kb.pcOffs[idx]) }

// Constants
func (kb *KB) U32(v uint32) ir.Val  { return kb.B.ConstU32(v) }
func (kb *KB) S32(v int32) ir.Val   { return kb.B.ConstS32(v) }
func (kb *KB) U64(v uint64) ir.Val  { return kb.B.ConstU64(v) }
func (kb *KB) F32(v float32) ir.Val { return kb.B.ConstF32(v) }
func (kb *KB) F64(v float64) ir.Val { return kb.B.ConstF64(v) }
func (kb *KB) Bool(v bool) ir.Val   { return kb.B.ConstBool(v) }

// Builtins
func (kb *KB) WGIdX() ir.Val    { return kb.B.WGIdX() }
func (kb *KB) WGIdY() ir.Val    { return kb.B.WGIdY() }
func (kb *KB) WGIdZ() ir.Val    { return kb.B.WGIdZ() }
func (kb *KB) LocalIdx() ir.Val { return kb.B.LocalIdx() }
func (kb *KB) GIdX() ir.Val     { return kb.B.GIdX() }
func (kb *KB) SubLane() ir.Val  { return kb.B.SubLane() }
func (kb *KB) WaveId() ir.Val   { return kb.B.WaveId() }

// Locals
func (kb *KB) DeclareLocal(t ir.Type, initVal ir.Val) ir.LocalVar { return kb.B.DeclareLocal(t, initVal) }
func (kb *KB) LoadLocal(lv ir.LocalVar) ir.Val                    { return kb.B.LoadLocal(lv) }
func (kb *KB) StoreLocal(lv ir.LocalVar, v ir.Val)                { kb.B.StoreLocal(lv, v) }

// Shared (LDS)
func (kb *KB) DeclareSharedF32(n uint32) ir.SharedArray     { return kb.B.DeclareShared(ir.TF32, n) }
func (kb *KB) DeclareSharedU32(n uint32) ir.SharedArray     { return kb.B.DeclareShared(ir.TU32, n) }
func (kb *KB) DeclareSharedU16(n uint32) ir.SharedArray     { return kb.B.DeclareShared(ir.TU16, n) }
func (kb *KB) DeclareSharedU64(n uint32) ir.SharedArray     { return kb.B.DeclareShared(ir.TU64, n) }
func (kb *KB) DeclareSharedF64(n uint32) ir.SharedArray     { return kb.B.DeclareShared(ir.TF64, n) }
func (kb *KB) DeclareSharedVec2U32(n uint32) ir.SharedArray { return kb.B.DeclareShared(ir.TVec2U32, n) }
func (kb *KB) DeclareSharedVec4F32(n uint32) ir.SharedArray { return kb.B.DeclareShared(ir.TVec4F32, n) }
func (kb *KB) DeclareSharedVec4U32(n uint32) ir.SharedArray { return kb.B.DeclareShared(ir.TVec4U32, n) }

func (kb *KB) LoadShared(arr ir.SharedArray, idx ir.Val) ir.Val { return kb.B.LoadShared(arr, idx) }
func (kb *KB) StoreShared(arr ir.SharedArray, idx, val ir.Val)  { kb.B.StoreShared(arr, idx, val) }
func (kb *KB) AtomicAddSharedU32(arr ir.SharedArray, idx, val ir.Val) ir.Val {
	return kb.B.AtomicAddSharedU32(arr, idx, val)
}
func (kb *KB) WorkgroupBarrier() { kb.B.WorkgroupBarrier() }
func (kb *KB) SubgroupBarrier()  { kb.B.SubgroupBarrier() }
func (kb *KB) MemoryBarrier()    { kb.B.MemoryBarrier() }

// Global memory (normal & non-temporal)
func (kb *KB) LoadF32(base, idx ir.Val, f ...ir.MemFlags) ir.Val        { return kb.B.LoadF32(base, idx, f...) }
func (kb *KB) LoadF32NT(base, idx ir.Val) ir.Val                        { return kb.B.LoadF32(base, idx, ir.MemNT) }
func (kb *KB) StoreF32(base, idx, v ir.Val, f ...ir.MemFlags)           { kb.B.StoreF32(base, idx, v, f...) }
func (kb *KB) StoreF32NT(base, idx, v ir.Val)                           { kb.B.StoreF32(base, idx, v, ir.MemNT) }
func (kb *KB) LoadU32(base, idx ir.Val, f ...ir.MemFlags) ir.Val        { return kb.B.LoadU32(base, idx, f...) }
func (kb *KB) LoadU32NT(base, idx ir.Val) ir.Val                        { return kb.B.LoadU32(base, idx, ir.MemNT) }
func (kb *KB) StoreU32(base, idx, v ir.Val, f ...ir.MemFlags)           { kb.B.StoreU32(base, idx, v, f...) }
func (kb *KB) StoreU32NT(base, idx, v ir.Val)                           { kb.B.StoreU32(base, idx, v, ir.MemNT) }
func (kb *KB) LoadU16(base, idx ir.Val, f ...ir.MemFlags) ir.Val        { return kb.B.LoadU16(base, idx, f...) }
func (kb *KB) LoadS16(base, idx ir.Val, f ...ir.MemFlags) ir.Val        { return kb.B.LoadS16(base, idx, f...) }
func (kb *KB) StoreU16(base, idx, v ir.Val, f ...ir.MemFlags)           { kb.B.StoreU16(base, idx, v, f...) }
func (kb *KB) LoadU8(base, idx ir.Val, f ...ir.MemFlags) ir.Val         { return kb.B.LoadU8(base, idx, f...) }
func (kb *KB) LoadS8(base, idx ir.Val, f ...ir.MemFlags) ir.Val         { return kb.B.LoadS8(base, idx, f...) }
func (kb *KB) LoadS8AsF32(base, idx ir.Val, f ...ir.MemFlags) ir.Val    { return kb.B.S32ToF32(kb.B.LoadS8(base, idx, f...)) }
func (kb *KB) StoreU8(base, idx, v ir.Val, f ...ir.MemFlags)            { kb.B.StoreU8(base, idx, v, f...) }
func (kb *KB) StoreS8(base, idx, v ir.Val, f ...ir.MemFlags)            { kb.B.StoreU8(base, idx, kb.B.BitcastU32(v), f...) }
func (kb *KB) LoadU64(base, idx ir.Val, f ...ir.MemFlags) ir.Val        { return kb.B.LoadU64(base, idx, f...) }
func (kb *KB) StoreU64(base, idx, v ir.Val, f ...ir.MemFlags)           { kb.B.StoreU64(base, idx, v, f...) }
func (kb *KB) LoadF64(base, idx ir.Val, f ...ir.MemFlags) ir.Val        { return kb.B.LoadF64(base, idx, f...) }
func (kb *KB) StoreF64(base, idx, v ir.Val, f ...ir.MemFlags)           { kb.B.StoreF64(base, idx, v, f...) }
func (kb *KB) LoadVec2U32(base, idx ir.Val, f ...ir.MemFlags) ir.Val    { return kb.B.LoadVec2U32(base, idx, f...) }
func (kb *KB) StoreVec2U32(base, idx, v ir.Val, f ...ir.MemFlags)       { kb.B.StoreVec2U32(base, idx, v, f...) }
func (kb *KB) LoadVec4F32(base, idx ir.Val, f ...ir.MemFlags) ir.Val    { return kb.B.LoadVec4F32(base, idx, f...) }
func (kb *KB) LoadVec4F32NT(base, idx ir.Val) ir.Val                    { return kb.B.LoadVec4F32(base, idx, ir.MemNT) }
func (kb *KB) StoreVec4F32(base, idx, v ir.Val, f ...ir.MemFlags)       { kb.B.StoreVec4F32(base, idx, v, f...) }
func (kb *KB) StoreVec4F32NT(base, idx, v ir.Val)                       { kb.B.StoreVec4F32(base, idx, v, ir.MemNT) }
func (kb *KB) LoadVec4U32(base, idx ir.Val, f ...ir.MemFlags) ir.Val    { return kb.B.LoadVec4U32(base, idx, f...) }
func (kb *KB) LoadVec4U32NT(base, idx ir.Val) ir.Val                    { return kb.B.LoadVec4U32(base, idx, ir.MemNT) }
func (kb *KB) StoreVec4U32(base, idx, v ir.Val, f ...ir.MemFlags)       { kb.B.StoreVec4U32(base, idx, v, f...) }
func (kb *KB) StoreVec4U32NT(base, idx, v ir.Val)                       { kb.B.StoreVec4U32(base, idx, v, ir.MemNT) }
func (kb *KB) LoadUnalignedU16(base, byteOff ir.Val) ir.Val             { return kb.B.LoadUnalignedU16(base, byteOff) }
func (kb *KB) LoadUnalignedU32(base, byteOff ir.Val) ir.Val             { return kb.B.LoadUnalignedU32(base, byteOff) }
func (kb *KB) LoadByteOffU8(base, off ir.Val, f ...ir.MemFlags) ir.Val  { return kb.B.LoadByteOffU8(base, off, f...) }
func (kb *KB) LoadByteOffS8(base, off ir.Val, f ...ir.MemFlags) ir.Val  { return kb.B.LoadByteOffS8(base, off, f...) }
func (kb *KB) LoadByteOffU16(base, off ir.Val, f ...ir.MemFlags) ir.Val { return kb.B.LoadByteOffU16(base, off, f...) }
func (kb *KB) LoadByteOffU32(base, off ir.Val, f ...ir.MemFlags) ir.Val { return kb.B.LoadByteOffU32(base, off, f...) }
func (kb *KB) LoadByteOffF32(base, off ir.Val, f ...ir.MemFlags) ir.Val { return kb.B.LoadByteOffF32(base, off, f...) }
func (kb *KB) StoreByteOffU32(base, off, v ir.Val, f ...ir.MemFlags)    { kb.B.StoreByteOffU32(base, off, v, f...) }
func (kb *KB) StoreByteOffF32(base, off, v ir.Val, f ...ir.MemFlags)    { kb.B.StoreByteOffF32(base, off, v, f...) }

func (kb *KB) AtomicAddGlobalU32(base, idx, v ir.Val, f ...ir.MemFlags) ir.Val {
	return kb.B.AtomicAddGlobalU32(base, idx, v, f...)
}
func (kb *KB) AtomicAddGlobalF32(base, idx, v ir.Val, f ...ir.MemFlags) {
	kb.B.AtomicAddGlobalF32(base, idx, v, f...)
}
func (kb *KB) AtomicOrGlobalU32(base, idx, v ir.Val, f ...ir.MemFlags) ir.Val {
	return kb.B.AtomicOrGlobalU32(base, idx, v, f...)
}
func (kb *KB) AtomicMaxGlobalU32(base, idx, v ir.Val, f ...ir.MemFlags) ir.Val {
	return kb.B.AtomicMaxGlobalU32(base, idx, v, f...)
}
func (kb *KB) AtomicExchangeGlobalU32(base, idx, v ir.Val, f ...ir.MemFlags) ir.Val {
	return kb.B.AtomicExchangeGlobalU32(base, idx, v, f...)
}
func (kb *KB) AtomicCmpSwapGlobalU32(base, idx, cmp, swp ir.Val, f ...ir.MemFlags) ir.Val {
	return kb.B.AtomicCmpSwapGlobalU32(base, idx, cmp, swp, f...)
}

// Integer / Bitwise / 64-bit Arithmetic
func (kb *KB) IAdd(a, b ir.Val) ir.Val                { return kb.B.IAdd(a, b) }
func (kb *KB) ISub(a, b ir.Val) ir.Val                { return kb.B.ISub(a, b) }
func (kb *KB) IMul(a, b ir.Val) ir.Val                { return kb.B.IMul(a, b) }
func (kb *KB) UDiv(a, b ir.Val) ir.Val                { return kb.B.UDiv(a, b) }
func (kb *KB) UMod(a, b ir.Val) ir.Val                { return kb.B.UMod(a, b) }
func (kb *KB) SDiv(a, b ir.Val) ir.Val                { return kb.B.SDiv(a, b) }
func (kb *KB) Shl(a, b ir.Val) ir.Val                 { return kb.B.Shl(a, b) }
func (kb *KB) Shr(a, b ir.Val) ir.Val                 { return kb.B.Shr(a, b) }
func (kb *KB) AShr(a, b ir.Val) ir.Val                { return kb.B.AShr(a, b) }
func (kb *KB) BitAnd(a, b ir.Val) ir.Val              { return kb.B.BitAnd(a, b) }
func (kb *KB) BitOr(a, b ir.Val) ir.Val               { return kb.B.BitOr(a, b) }
func (kb *KB) BitXor(a, b ir.Val) ir.Val              { return kb.B.BitXor(a, b) }
func (kb *KB) BitNot(a ir.Val) ir.Val                 { return kb.B.BitNot(a) }
func (kb *KB) SNeg(a ir.Val) ir.Val                   { return kb.B.SNeg(a) }
func (kb *KB) UMin(a, b ir.Val) ir.Val                { return kb.B.UMin(a, b) }
func (kb *KB) UMax(a, b ir.Val) ir.Val                { return kb.B.UMax(a, b) }
func (kb *KB) SMin(a, b ir.Val) ir.Val                { return kb.B.SMin(a, b) }
func (kb *KB) SMax(a, b ir.Val) ir.Val                { return kb.B.SMax(a, b) }
func (kb *KB) BitFieldUExtract(x, o, c ir.Val) ir.Val { return kb.B.BitFieldUExtract(x, o, c) }
func (kb *KB) BitFieldSExtract(x, o, c ir.Val) ir.Val { return kb.B.BitFieldSExtract(x, o, c) }

func (kb *KB) IAddU64(a, b ir.Val) ir.Val   { return kb.B.IAddU64(a, b) }
func (kb *KB) ISubU64(a, b ir.Val) ir.Val   { return kb.B.ISubU64(a, b) }
func (kb *KB) IMulU64(a, b ir.Val) ir.Val   { return kb.B.IMulU64(a, b) }
func (kb *KB) ShlU64(a, b ir.Val) ir.Val    { return kb.B.ShlU64(a, b) }
func (kb *KB) ShrU64(a, b ir.Val) ir.Val    { return kb.B.ShrU64(a, b) }
func (kb *KB) BitXorU64(a, b ir.Val) ir.Val { return kb.B.BitXorU64(a, b) }
func (kb *KB) U32ToU64(a ir.Val) ir.Val     { return kb.B.U32ToU64(a) }
func (kb *KB) U64ToU32(a ir.Val) ir.Val     { return kb.B.U64ToU32(a) }

// FP32 & FP64 Math
func (kb *KB) FAdd(a, b ir.Val) ir.Val        { return kb.B.FAdd(a, b) }
func (kb *KB) FSub(a, b ir.Val) ir.Val        { return kb.B.FSub(a, b) }
func (kb *KB) FMul(a, b ir.Val) ir.Val        { return kb.B.FMul(a, b) }
func (kb *KB) FDiv(a, b ir.Val) ir.Val        { return kb.B.FDiv(a, b) }
func (kb *KB) FMA(a, b, c ir.Val) ir.Val      { return kb.B.FMA(a, b, c) }
func (kb *KB) FNeg(a ir.Val) ir.Val           { return kb.B.FNeg(a) }
func (kb *KB) FAbs(a ir.Val) ir.Val           { return kb.B.FAbs(a) }
func (kb *KB) FMin(a, b ir.Val) ir.Val        { return kb.B.FMin(a, b) }
func (kb *KB) FMax(a, b ir.Val) ir.Val        { return kb.B.FMax(a, b) }
func (kb *KB) FClamp(x, lo, hi ir.Val) ir.Val { return kb.B.FClamp(x, lo, hi) }
func (kb *KB) Floor(x ir.Val) ir.Val          { return kb.B.Floor(x) }
func (kb *KB) Trunc(x ir.Val) ir.Val          { return kb.B.Trunc(x) }
func (kb *KB) Rndne(x ir.Val) ir.Val          { return kb.B.Rndne(x) }
func (kb *KB) Sqrt(a ir.Val) ir.Val           { return kb.B.Sqrt(a) }
func (kb *KB) Rsq(a ir.Val) ir.Val            { return kb.B.Rsq(a) }
func (kb *KB) Rcp(a ir.Val) ir.Val            { return kb.B.Rcp(a) }
func (kb *KB) Exp(a ir.Val) ir.Val            { return kb.B.Exp(a) }
func (kb *KB) Exp2(a ir.Val) ir.Val           { return kb.B.Exp2(a) }
func (kb *KB) Log(a ir.Val) ir.Val            { return kb.B.Log(a) }
func (kb *KB) Sin(a ir.Val) ir.Val            { return kb.B.Sin(a) }
func (kb *KB) Cos(a ir.Val) ir.Val            { return kb.B.Cos(a) }
func (kb *KB) Sigmoid(a ir.Val) ir.Val        { return kb.B.Sigmoid(a) }
func (kb *KB) SiLU(a ir.Val) ir.Val           { return kb.B.SiLU(a) }

func (kb *KB) FAdd64(a, b ir.Val) ir.Val { return kb.B.FAdd64(a, b) }
func (kb *KB) FSub64(a, b ir.Val) ir.Val { return kb.B.FSub64(a, b) }
func (kb *KB) FMul64(a, b ir.Val) ir.Val { return kb.B.FMul64(a, b) }
func (kb *KB) FDiv64(a, b ir.Val) ir.Val { return kb.B.FDiv64(a, b) }
func (kb *KB) F32ToF64(a ir.Val) ir.Val  { return kb.B.F32ToF64(a) }
func (kb *KB) F64ToF32(a ir.Val) ir.Val  { return kb.B.F64ToF32(a) }
func (kb *KB) S32ToF64(a ir.Val) ir.Val  { return kb.B.S32ToF64(a) }
func (kb *KB) U32ToF64(a ir.Val) ir.Val  { return kb.B.U32ToF64(a) }
func (kb *KB) U64ToF64(a ir.Val) ir.Val  { return kb.B.U64ToF64(a) }
func (kb *KB) F64ToS32(a ir.Val) ir.Val  { return kb.B.F64ToS32(a) }
func (kb *KB) U64BitsToF64(a ir.Val) ir.Val {
	return kb.B.U64BitsToF64(a)
}

// Conversions, Packing & Vectors
func (kb *KB) S32ToF32(a ir.Val) ir.Val                   { return kb.B.S32ToF32(a) }
func (kb *KB) U32ToF32(a ir.Val) ir.Val                   { return kb.B.U32ToF32(a) }
func (kb *KB) F32ToS32(a ir.Val) ir.Val                   { return kb.B.F32ToS32(a) }
func (kb *KB) F32ToU32(a ir.Val) ir.Val                   { return kb.B.F32ToU32(a) }
func (kb *KB) U32BitsToF32(a ir.Val) ir.Val               { return kb.B.U32BitsToF32(a) }
func (kb *KB) F32ToU32Bits(a ir.Val) ir.Val               { return kb.B.F32ToU32Bits(a) }
func (kb *KB) BitcastU32(a ir.Val) ir.Val                 { return kb.B.BitcastU32(a) }
func (kb *KB) BitcastS32(a ir.Val) ir.Val                 { return kb.B.BitcastS32(a) }
func (kb *KB) F32ToFP16Bits(a ir.Val) ir.Val              { return kb.B.F32ToFP16Bits(a) }
func (kb *KB) PackHalf2x16(lo, hi ir.Val) ir.Val          { return kb.B.PackHalf2x16(lo, hi) }
func (kb *KB) UnpackFP16Low(u ir.Val) ir.Val              { return kb.B.UnpackFP16Low(u) }
func (kb *KB) UnpackFP16High(u ir.Val) ir.Val             { return kb.B.UnpackFP16High(u) }
func (kb *KB) UnpackBF16Low(u ir.Val) ir.Val              { return kb.B.UnpackBF16Low(u) }
func (kb *KB) UnpackBF16High(u ir.Val) ir.Val             { return kb.B.UnpackBF16High(u) }
func (kb *KB) SDotPacked4x8(a, b ir.Val) ir.Val           { return kb.B.SDotPacked4x8(a, b, kb.S32(0)) }
func (kb *KB) SDotPacked4x8Acc(a, b, acc ir.Val) ir.Val   { return kb.B.SDotPacked4x8(a, b, acc) }
func (kb *KB) ConstructVec2F32(x, y ir.Val) ir.Val        { return kb.B.ConstructVec2F32(x, y) }
func (kb *KB) ConstructVec2U32(x, y ir.Val) ir.Val        { return kb.B.ConstructVec2U32(x, y) }
func (kb *KB) ConstructVec4F32(x, y, z, w ir.Val) ir.Val  { return kb.B.ConstructVec4F32(x, y, z, w) }
func (kb *KB) ConstructVec4U32(x, y, z, w ir.Val) ir.Val  { return kb.B.ConstructVec4U32(x, y, z, w) }
func (kb *KB) Extract(v ir.Val, i uint32) ir.Val          { return kb.B.Extract(v, i) }

// ClampF16 clamps v to finite FP16 range [-65504, +65504].
func (kb *KB) ClampF16(v ir.Val) ir.Val {
	return kb.FClamp(v, kb.F32(-65504.0), kb.F32(65504.0))
}

// F32ToClampedS8 rounds v to nearest-even and clamps to [neg127, pos127], returning S32.
func (kb *KB) F32ToClampedS8(v, neg127, pos127 ir.Val) ir.Val {
	return f32ToClampedS8(kb.B, v, neg127, pos127)
}

// Pack4S32ToS8U32 packs 4 S32 values (in [-128,127]) into little-endian 4xS8 u32.
func (kb *KB) Pack4S32ToS8U32(s0, s1, s2, s3 ir.Val) ir.Val {
	return pack4S32ToS8U32(kb.B, s0, s1, s2, s3)
}

// Comparisons & Select
func (kb *KB) IEq(a, b ir.Val) ir.Val       { return kb.B.IEq(a, b) }
func (kb *KB) INe(a, b ir.Val) ir.Val       { return kb.B.INe(a, b) }
func (kb *KB) ULt(a, b ir.Val) ir.Val       { return kb.B.ULt(a, b) }
func (kb *KB) ULe(a, b ir.Val) ir.Val       { return kb.B.ULe(a, b) }
func (kb *KB) UGt(a, b ir.Val) ir.Val       { return kb.B.UGt(a, b) }
func (kb *KB) UGe(a, b ir.Val) ir.Val       { return kb.B.UGe(a, b) }
func (kb *KB) SLt(a, b ir.Val) ir.Val       { return kb.B.SLt(a, b) }
func (kb *KB) SLe(a, b ir.Val) ir.Val       { return kb.B.SLe(a, b) }
func (kb *KB) SGt(a, b ir.Val) ir.Val       { return kb.B.SGt(a, b) }
func (kb *KB) SGe(a, b ir.Val) ir.Val       { return kb.B.SGe(a, b) }
func (kb *KB) IEqU64(a, b ir.Val) ir.Val    { return kb.B.IEqU64(a, b) }
func (kb *KB) INeU64(a, b ir.Val) ir.Val    { return kb.B.INeU64(a, b) }
func (kb *KB) FEq(a, b ir.Val) ir.Val       { return kb.B.FEq(a, b) }
func (kb *KB) FNe(a, b ir.Val) ir.Val       { return kb.B.FNe(a, b) }
func (kb *KB) FLt(a, b ir.Val) ir.Val       { return kb.B.FLt(a, b) }
func (kb *KB) FLe(a, b ir.Val) ir.Val       { return kb.B.FLe(a, b) }
func (kb *KB) FGt(a, b ir.Val) ir.Val       { return kb.B.FGt(a, b) }
func (kb *KB) FGe(a, b ir.Val) ir.Val       { return kb.B.FGe(a, b) }
func (kb *KB) FEq64(a, b ir.Val) ir.Val     { return kb.B.FEq64(a, b) }
func (kb *KB) FNe64(a, b ir.Val) ir.Val     { return kb.B.FNe64(a, b) }
func (kb *KB) FLt64(a, b ir.Val) ir.Val     { return kb.B.FLt64(a, b) }
func (kb *KB) FLe64(a, b ir.Val) ir.Val     { return kb.B.FLe64(a, b) }
func (kb *KB) FGt64(a, b ir.Val) ir.Val     { return kb.B.FGt64(a, b) }
func (kb *KB) FGe64(a, b ir.Val) ir.Val     { return kb.B.FGe64(a, b) }
func (kb *KB) LogAnd(a, b ir.Val) ir.Val    { return kb.B.LogAnd(a, b) }
func (kb *KB) LogOr(a, b ir.Val) ir.Val     { return kb.B.LogOr(a, b) }
func (kb *KB) LogNot(a ir.Val) ir.Val       { return kb.B.LogNot(a) }
func (kb *KB) Select(c, t, f ir.Val) ir.Val { return kb.B.Select(c, t, f) }

// Subgroup
func (kb *KB) SubgroupFAdd(v ir.Val) ir.Val            { return kb.B.SubgroupFAdd(v) }
func (kb *KB) SubgroupFMax(v ir.Val) ir.Val            { return kb.B.SubgroupFMax(v) }
func (kb *KB) SubgroupUAdd(v ir.Val) ir.Val            { return kb.B.SubgroupUAdd(v) }
func (kb *KB) SubgroupUMin(v ir.Val) ir.Val            { return kb.B.SubgroupUMin(v) }
func (kb *KB) SubgroupShuffle(v, l ir.Val) ir.Val      { return kb.B.SubgroupShuffle(v, l) }
func (kb *KB) SubgroupShuffleXor(v, m ir.Val) ir.Val   { return kb.B.SubgroupShuffleXor(v, m) }
func (kb *KB) SubgroupExclusiveAddU32(v ir.Val) ir.Val { return kb.B.SubgroupExclusiveAddU32(v) }
func (kb *KB) SubgroupInclusiveAddF32(v ir.Val) ir.Val { return kb.B.SubgroupInclusiveAddF32(v) }

// WMMA
func (kb *KB) WMMAZero(matType ir.Type) ir.Val { return kb.B.WMMAZero(matType) }
func (kb *KB) WMMALoadShared(matType ir.Type, arr ir.SharedArray, elemOff, strideElems ir.Val, layout ir.WMMALayout) ir.Val {
	return kb.B.WMMALoadShared(matType, arr, elemOff, strideElems, layout)
}
// WMMALoadSharedU32AsF16 loads a 16x16 FP16 WMMA tile from a u32-packed SharedArray where u32Off and strideU32 are in u32 units.
func (kb *KB) WMMALoadSharedU32AsF16(matType ir.Type, arr ir.SharedArray, u32Off, strideU32 ir.Val, layout ir.WMMALayout) ir.Val {
	return kb.B.WMMALoadShared(matType, arr, kb.Shl(u32Off, kb.C1), kb.Shl(strideU32, kb.C1), layout)
}
// WMMALoadSharedU32AsS8 loads a 16x16 S8 WMMA tile from a u32-packed SharedArray where u32Off and strideU32 are in u32 units.
func (kb *KB) WMMALoadSharedU32AsS8(matType ir.Type, arr ir.SharedArray, u32Off, strideU32 ir.Val, layout ir.WMMALayout) ir.Val {
	return kb.B.WMMALoadShared(matType, arr, kb.Shl(u32Off, kb.C2), kb.Shl(strideU32, kb.C2), layout)
}
func (kb *KB) WMMALoadGlobal(matType ir.Type, baseU64, elemOff, strideElems ir.Val, layout ir.WMMALayout) ir.Val {
	return kb.B.WMMALoadGlobal(matType, baseU64, elemOff, strideElems, layout)
}
func (kb *KB) WMMAMulAdd(a, b, c ir.Val) ir.Val { return kb.B.WMMAMulAdd(a, b, c) }
func (kb *KB) WMMAStoreShared(arr ir.SharedArray, elemOff, strideElems, matC ir.Val, layout ir.WMMALayout) {
	kb.B.WMMAStoreShared(arr, elemOff, strideElems, matC, layout)
}
func (kb *KB) WMMAStoreGlobal(baseU64, elemOff, strideElems, matC ir.Val, layout ir.WMMALayout) {
	kb.B.WMMAStoreGlobal(baseU64, elemOff, strideElems, matC, layout)
}
func (kb *KB) WMMAExtract(matC ir.Val, elemIdx uint32) ir.Val { return kb.B.WMMAExtract(matC, elemIdx) }
func (kb *KB) WMMAInsert(matC ir.Val, elemIdx uint32, v ir.Val) ir.Val {
	return kb.B.WMMAInsert(matC, elemIdx, v)
}

// Structured Control Flow
func (kb *KB) If(c ir.Val, fn func())           { kb.B.If(c, fn) }
func (kb *KB) IfElse(c ir.Val, tFn, eFn func()) { kb.B.IfElse(c, tFn, eFn) }
func (kb *KB) While(cFn func() ir.Val, bFn func()) {
	kb.B.While(cFn, bFn)
}
func (kb *KB) ForU32(s, e, st ir.Val, fn func(i ir.Val)) { kb.B.ForU32(s, e, st, fn) }
func (kb *KB) ForU32Accum(s, e, st, init ir.Val, fn func(i, a ir.Val) ir.Val) ir.Val {
	return kb.B.ForU32Accum(s, e, st, init, fn)
}
func (kb *KB) ForU32AccumN(s, e, st ir.Val, init []ir.Val, fn func(i ir.Val, a []ir.Val) []ir.Val) []ir.Val {
	return kb.B.ForU32AccumN(s, e, st, init, fn)
}
func (kb *KB) ForU32AccumPairF32U32(s, e, st, initF, initU ir.Val, fn func(i, f, u ir.Val) (ir.Val, ir.Val)) (ir.Val, ir.Val) {
	return kb.B.ForU32AccumPairF32U32(s, e, st, initF, initU, fn)
}
func (kb *KB) Break()    { kb.B.Break() }
func (kb *KB) Continue() { kb.B.Continue() }
func (kb *KB) Return()   { kb.B.Return() }
