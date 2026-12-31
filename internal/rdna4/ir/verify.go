package ir

import (
	"fmt"
	"sort"

	"github.com/sasasin/sinference/internal/rdna4"
)

// Verify performs static safety, type, scoping, local-initialization, and
// workgroup-uniformity checks on the structured SSA IR before code generation.
//
// In particular, Verify rejects:
//   - Unclosed control-flow scopes (bodyStack depth != 1)
//   - Undefined or out-of-scope SSA Val references
//   - Type mismatches across arithmetic, comparisons, selects, memory, and WMMA ops
//   - Invalid or uninitialized LocalVar reads
//   - Out-of-bounds OpArgLoad offsets (> KernargSize)
//   - Out-of-bounds OpSharedLoad/Store/Atomic base offsets (> ldsBytes)
//   - OpBreak / OpContinue outside an enclosing OpLoop
//   - OpWorkgroupBarrier inside a thread-dependent (non-uniform) branch or loop
//     (which causes permanent GPU hardware deadlocks on RDNA4)
func (b *Builder) Verify() error {
	if len(b.bodyStack) != 1 {
		return fmt.Errorf("ir.Verify(%s): unclosed control-flow block (stack depth=%d)", b.Name, len(b.bodyStack))
	}
	if b.LocalX == 0 || b.LocalX > rdna4.MaxWorkgroupSize {
		return fmt.Errorf("ir.Verify(%s): invalid LocalX=%d (must be 1..%d)", b.Name, b.LocalX, rdna4.MaxWorkgroupSize)
	}
	if b.KernargSize%4 != 0 || b.KernargSize > rdna4.MaxKernargBytes {
		return fmt.Errorf("ir.Verify(%s): invalid KernargSize=%d", b.Name, b.KernargSize)
	}
	if b.DirectUserSGPR {
		if b.KernargSize == 0 || b.KernargSize > 64 {
			return fmt.Errorf("ir.Verify(%s): DirectUserSGPR requires 0 < KernargSize <= 64, got %d", b.Name, b.KernargSize)
		}
	}

	v := &verifier{
		b:          b,
		defined:    make([]bool, len(b.vals)),
		nonUniform: make([]bool, len(b.vals)),
		localInit:  make([]bool, len(b.locals)),
		localNonU:  make([]bool, len(b.locals)),
	}
	if err := v.verifySeq(b.root, 0, 0, false); err != nil {
		return err
	}
	return nil
}

type verifier struct {
	b          *Builder
	defined    []bool
	nonUniform []bool
	localInit  []bool
	localNonU  []bool
}

func (v *verifier) cloneBool(src []bool) []bool {
	dst := make([]bool, len(src))
	copy(dst, src)
	return dst
}

func (v *verifier) checkArg(val Val, op Op) error {
	if val == 0 || int(val) >= len(v.b.vals) {
		return fmt.Errorf("ir.Verify(%s): op %d references out-of-range Val %d", v.b.Name, op, val)
	}
	if !v.defined[val] {
		return fmt.Errorf("ir.Verify(%s): op %d uses undefined or out-of-scope Val %d", v.b.Name, op, val)
	}
	return nil
}

func (v *verifier) anyNonUniform(args []Val) bool {
	for _, a := range args {
		if v.nonUniform[a] {
			return true
		}
	}
	return false
}

func isInt32Type(t Type) bool { return t == TU32 || t == TS32 || t == TU16 }
func isFloat32(t Type) bool   { return t == TF32 }
func isFloat64(t Type) bool   { return t == TF64 }

func (v *verifier) verifySeq(seq []Inst, nonUniformDepth, loopDepth int, dryRun bool) error {
	for i := range seq {
		if err := v.verifyInst(&seq[i], nonUniformDepth, loopDepth, dryRun); err != nil {
			return err
		}
	}
	return nil
}

func (v *verifier) verifyInst(in *Inst, nonUniformDepth, loopDepth int, dryRun bool) error {
	if err := v.validateInstOperands(in, dryRun); err != nil {
		return err
	}
	if handled, err := v.verifyControlFlow(in, nonUniformDepth, loopDepth, dryRun); handled {
		return err
	}

	dstNU, err := v.verifyNonControlInst(in, nonUniformDepth)
	if err != nil {
		return err
	}
	if in.Dst != 0 {
		v.defined[in.Dst] = true
		v.nonUniform[in.Dst] = dstNU
	}
	return nil
}

func (v *verifier) validateInstOperands(in *Inst, dryRun bool) error {
	for _, a := range in.Args {
		if err := v.checkArg(a, in.Op); err != nil {
			return err
		}
	}
	if in.Dst == 0 {
		return nil
	}
	if int(in.Dst) >= len(v.b.vals) {
		return fmt.Errorf("ir.Verify(%s): op %d has out-of-range Dst %d", v.b.Name, in.Op, in.Dst)
	}
	if v.defined[in.Dst] && !dryRun {
		return fmt.Errorf("ir.Verify(%s): SSA Val %d redefined", v.b.Name, in.Dst)
	}
	return nil
}

func (v *verifier) verifyControlFlow(in *Inst, nonUniformDepth, loopDepth int, dryRun bool) (bool, error) {
	switch in.Op {
	case OpIf:
		return true, v.verifyIf(in, nonUniformDepth, loopDepth, dryRun)
	case OpLoop:
		return true, v.verifyLoop(in, nonUniformDepth, loopDepth, dryRun)
	case OpBreak, OpContinue:
		if loopDepth == 0 {
			return true, fmt.Errorf("ir.Verify(%s): OpBreak/OpContinue outside loop", v.b.Name)
		}
		return true, nil
	case OpReturn:
		return true, nil
	default:
		return false, nil
	}
}

func (v *verifier) verifyIf(in *Inst, nonUniformDepth, loopDepth int, dryRun bool) error {
	if len(in.Args) != 1 || v.b.TypeOf(in.Args[0]) != TBool {
		return fmt.Errorf("ir.Verify(%s): OpIf condition must be TBool", v.b.Name)
	}
	branchNU := nonUniformDepth
	if v.nonUniform[in.Args[0]] {
		branchNU++
	}
	savedDef := v.cloneBool(v.defined)
	savedInit := v.cloneBool(v.localInit)
	if err := v.verifySeq(in.Then, branchNU, loopDepth, dryRun); err != nil {
		return err
	}
	thenInit := v.cloneBool(v.localInit)
	v.defined = v.cloneBool(savedDef)
	v.localInit = v.cloneBool(savedInit)
	if err := v.verifySeq(in.Else, branchNU, loopDepth, dryRun); err != nil {
		return err
	}
	elseInit := v.localInit
	// Restore outer SSA scope; a local is definitely initialized after IfElse only if initialized on both paths.
	v.defined = savedDef
	v.localInit = savedInit
	for li := range v.localInit {
		if thenInit[li] && elseInit[li] {
			v.localInit[li] = true
		}
	}
	return nil
}

func (v *verifier) verifyLoop(in *Inst, nonUniformDepth, loopDepth int, dryRun bool) error {
	savedDef := v.cloneBool(v.defined)
	savedInit := v.cloneBool(v.localInit)
	// Pass 1: discover whether Body or Step taints any local used in Cond.
	if err := v.verifySeq(in.Cond, nonUniformDepth, loopDepth+1, true); err != nil {
		return err
	}
	if err := v.checkArg(in.CondVal, OpLoop); err != nil {
		return err
	}
	if v.b.TypeOf(in.CondVal) != TBool {
		return fmt.Errorf("ir.Verify(%s): OpLoop CondVal must be TBool", v.b.Name)
	}
	loopNU := nonUniformDepth
	if v.nonUniform[in.CondVal] {
		loopNU++
	}
	if err := v.verifySeq(in.Body, loopNU, loopDepth+1, true); err != nil {
		return err
	}
	if err := v.verifySeq(in.Step, loopNU, loopDepth+1, true); err != nil {
		return err
	}
	// Pass 2: re-verify Cond/Body/Step with propagated local non-uniformity!
	v.defined = v.cloneBool(savedDef)
	v.localInit = v.cloneBool(savedInit)
	if err := v.verifySeq(in.Cond, nonUniformDepth, loopDepth+1, dryRun); err != nil {
		return err
	}
	loopNU = nonUniformDepth
	if v.nonUniform[in.CondVal] {
		loopNU++
	}
	if err := v.verifySeq(in.Body, loopNU, loopDepth+1, dryRun); err != nil {
		return err
	}
	if err := v.verifySeq(in.Step, loopNU, loopDepth+1, dryRun); err != nil {
		return err
	}
	v.defined = savedDef
	v.localInit = savedInit
	return nil
}

func (v *verifier) verifyNonControlInst(in *Inst, nonUniformDepth int) (bool, error) {
	if nu, ok, err := v.verifyCoreOp(in, nonUniformDepth); ok {
		return nu, err
	}
	if nu, ok, err := v.verifyIntOp(in); ok {
		return nu, err
	}
	if nu, ok, err := v.verifyFloatOp(in); ok {
		return nu, err
	}
	if nu, ok, err := v.verifyConvVecOp(in); ok {
		return nu, err
	}
	if nu, ok, err := v.verifyCmpBoolOp(in); ok {
		return nu, err
	}
	if nu, ok, err := v.verifyMemoryOp(in, nonUniformDepth); ok {
		return nu, err
	}
	if nu, ok, err := v.verifySubgroupOp(in, nonUniformDepth); ok {
		return nu, err
	}
	if nu, ok, err := v.verifyWMMAOp(in); ok {
		return nu, err
	}
	return false, fmt.Errorf("ir.Verify(%s): unknown op %d", v.b.Name, in.Op)
}

func (v *verifier) verifyCoreOp(in *Inst, nonUniformDepth int) (bool, bool, error) {
	switch in.Op {
	case OpNop, OpConst:
		return false, true, nil
	case OpArgLoad:
		return false, true, v.verifyArgLoad(in)
	case OpBuiltin:
		nu, err := v.verifyBuiltin(in)
		return nu, true, err
	case OpLocalLoad:
		nu, err := v.verifyLocalLoad(in)
		return nu, true, err
	case OpLocalStore:
		return false, true, v.verifyLocalStore(in, nonUniformDepth)
	default:
		return false, false, nil
	}
}

func (v *verifier) verifyArgLoad(in *Inst) error {
	b := v.b
	sz := uint32(4)
	if in.Type == TU64 || in.Type == TF64 {
		sz = 8
	}
	if b.KernargSize > 0 && in.ImmU32+sz > b.KernargSize {
		return fmt.Errorf("ir.Verify(%s): OpArgLoad offset=%d size=%d exceeds KernargSize=%d", b.Name, in.ImmU32, sz, b.KernargSize)
	}
	if !b.DirectUserSGPR {
		return nil
	}
	if in.ImmU32%4 != 0 {
		return fmt.Errorf("ir.Verify(%s): DirectUserSGPR OpArgLoad offset=%d not 4-byte aligned", b.Name, in.ImmU32)
	}
	if sz == 8 && in.ImmU32%8 != 0 {
		return fmt.Errorf("ir.Verify(%s): DirectUserSGPR 64-bit OpArgLoad offset=%d not 8-byte aligned", b.Name, in.ImmU32)
	}
	return nil
}

func (v *verifier) verifyBuiltin(in *Inst) (bool, error) {
	switch in.ImmU32 {
	case BuiltinWGIdX, BuiltinWGIdY, BuiltinWGIdZ:
		return false, nil
	case BuiltinLocalIdx, BuiltinGIdX, BuiltinSubLane, BuiltinWaveId:
		return true, nil
	default:
		return false, fmt.Errorf("ir.Verify(%s): unknown BuiltinKind %d", v.b.Name, in.ImmU32)
	}
}

func (v *verifier) verifyLocalLoad(in *Inst) (bool, error) {
	b := v.b
	if int(in.LocalID) >= len(b.locals) {
		return false, fmt.Errorf("ir.Verify(%s): OpLocalLoad invalid LocalID %d", b.Name, in.LocalID)
	}
	if !v.localInit[in.LocalID] {
		return false, fmt.Errorf("ir.Verify(%s): OpLocalLoad of uninitialized LocalID %d", b.Name, in.LocalID)
	}
	if in.Type != b.locals[in.LocalID] {
		return false, fmt.Errorf("ir.Verify(%s): OpLocalLoad type %d != local type %d", b.Name, in.Type, b.locals[in.LocalID])
	}
	return v.localNonU[in.LocalID], nil
}

func (v *verifier) verifyLocalStore(in *Inst, nonUniformDepth int) error {
	b := v.b
	if int(in.LocalID) >= len(b.locals) {
		return fmt.Errorf("ir.Verify(%s): OpLocalStore invalid LocalID %d", b.Name, in.LocalID)
	}
	if len(in.Args) != 1 {
		return fmt.Errorf("ir.Verify(%s): OpLocalStore expects 1 arg, got %d", b.Name, len(in.Args))
	}
	if b.TypeOf(in.Args[0]) != b.locals[in.LocalID] {
		return fmt.Errorf("ir.Verify(%s): OpLocalStore arg type %d != local type %d", b.Name, b.TypeOf(in.Args[0]), b.locals[in.LocalID])
	}
	v.localInit[in.LocalID] = true
	if nonUniformDepth > 0 || v.nonUniform[in.Args[0]] {
		v.localNonU[in.LocalID] = true
	}
	return nil
}

func (v *verifier) allArgsPred(args []Val, count int, pred func(Type) bool) bool {
	if len(args) != count {
		return false
	}
	for _, a := range args {
		if !pred(v.b.TypeOf(a)) {
			return false
		}
	}
	return true
}

func (v *verifier) verifyIntOp(in *Inst) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpIAdd, OpISub, OpIMul, OpUDiv, OpUMod, OpSDiv,
		OpShl, OpShr, OpAShr, OpBitAnd, OpBitOr, OpBitXor,
		OpUMin, OpUMax, OpSMin, OpSMax:
		if !v.allArgsPred(in.Args, 2, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): integer op %d type mismatch", b.Name, in.Op)
		}
	case OpBitNot, OpSNeg:
		if !v.allArgsPred(in.Args, 1, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): unary integer op %d type mismatch", b.Name, in.Op)
		}
	case OpBitFieldUExtract, OpBitFieldSExtract:
		if !v.allArgsPred(in.Args, 3, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): bitfield extract op %d type mismatch", b.Name, in.Op)
		}
	case OpIAddU64, OpISubU64, OpIMulU64, OpBitXorU64:
		if len(in.Args) != 2 || b.TypeOf(in.Args[0]) != TU64 || b.TypeOf(in.Args[1]) != TU64 {
			return false, true, fmt.Errorf("ir.Verify(%s): u64 op %d requires (TU64, TU64)", b.Name, in.Op)
		}
	case OpShlU64, OpShrU64:
		if len(in.Args) != 2 || b.TypeOf(in.Args[0]) != TU64 || (!isInt32Type(b.TypeOf(in.Args[1])) && b.TypeOf(in.Args[1]) != TU64) {
			return false, true, fmt.Errorf("ir.Verify(%s): u64 shift op %d requires (TU64, int32|TU64)", b.Name, in.Op)
		}
	case OpU32ToU64:
		if !v.allArgsPred(in.Args, 1, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpU32ToU64 requires int32 arg", b.Name)
		}
	case OpU64ToU32:
		if len(in.Args) != 1 || b.TypeOf(in.Args[0]) != TU64 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpU64ToU32 requires TU64 arg", b.Name)
		}
	default:
		return false, false, nil
	}
	return v.anyNonUniform(in.Args), true, nil
}

func (v *verifier) verifyFloatOp(in *Inst) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpFAdd, OpFSub, OpFMul, OpFDiv, OpFMin, OpFMax:
		if !v.allArgsPred(in.Args, 2, isFloat32) {
			return false, true, fmt.Errorf("ir.Verify(%s): fp32 binary op %d requires (TF32, TF32)", b.Name, in.Op)
		}
	case OpFMA:
		if !v.allArgsPred(in.Args, 3, isFloat32) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpFMA requires 3 TF32 args", b.Name)
		}
	case OpFNeg, OpFAbs, OpSqrt, OpRsq, OpRcp, OpExp, OpExp2, OpLog, OpSin, OpCos, OpFloor, OpTrunc, OpRndne:
		if !v.allArgsPred(in.Args, 1, isFloat32) {
			return false, true, fmt.Errorf("ir.Verify(%s): fp32 unary op %d requires TF32", b.Name, in.Op)
		}
	case OpFAdd64, OpFSub64, OpFMul64, OpFDiv64:
		if !v.allArgsPred(in.Args, 2, isFloat64) {
			return false, true, fmt.Errorf("ir.Verify(%s): fp64 op %d requires (TF64, TF64)", b.Name, in.Op)
		}
	case OpF32ToF64:
		if !v.allArgsPred(in.Args, 1, isFloat32) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpF32ToF64 requires TF32", b.Name)
		}
	case OpF64ToF32, OpF64ToS32:
		if !v.allArgsPred(in.Args, 1, isFloat64) {
			return false, true, fmt.Errorf("ir.Verify(%s): op %d requires TF64", b.Name, in.Op)
		}
	case OpS32ToF64, OpU32ToF64:
		if !v.allArgsPred(in.Args, 1, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): op %d requires int32", b.Name, in.Op)
		}
	case OpU64ToF64, OpU64BitsToF64:
		if len(in.Args) != 1 || b.TypeOf(in.Args[0]) != TU64 {
			return false, true, fmt.Errorf("ir.Verify(%s): op %d requires TU64", b.Name, in.Op)
		}
	default:
		return false, false, nil
	}
	return v.anyNonUniform(in.Args), true, nil
}

func (v *verifier) verifyConvVecOp(in *Inst) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpS32ToF32, OpU32ToF32, OpUnpackFP16Low, OpUnpackFP16High, OpUnpackBF16Low, OpUnpackBF16High:
		if !v.allArgsPred(in.Args, 1, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): conversion op %d requires int32", b.Name, in.Op)
		}
	case OpF32ToS32, OpF32ToU32, OpF32ToFP16Bits:
		if !v.allArgsPred(in.Args, 1, isFloat32) {
			return false, true, fmt.Errorf("ir.Verify(%s): conversion op %d requires TF32", b.Name, in.Op)
		}
	case OpPackHalf2x16:
		if !v.allArgsPred(in.Args, 2, isFloat32) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpPackHalf2x16 requires (TF32, TF32)", b.Name)
		}
	case OpBitcast:
		if len(in.Args) != 1 || b.TypeOf(in.Args[0]).VGPRWidth() != in.Type.VGPRWidth() {
			return false, true, fmt.Errorf("ir.Verify(%s): OpBitcast width mismatch (%d vs %d)", b.Name, b.TypeOf(in.Args[0]).VGPRWidth(), in.Type.VGPRWidth())
		}
	case OpSDotPacked4x8:
		if !v.allArgsPred(in.Args, 3, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSDotPacked4x8 requires 3 int32 args", b.Name)
		}
	case OpVecConstruct:
		if len(in.Args) != in.Type.VGPRWidth() {
			return false, true, fmt.Errorf("ir.Verify(%s): OpVecConstruct arg count %d != width %d", b.Name, len(in.Args), in.Type.VGPRWidth())
		}
	case OpVecExtract:
		if len(in.Args) != 1 || int(in.ImmU32) >= b.TypeOf(in.Args[0]).VGPRWidth() {
			return false, true, fmt.Errorf("ir.Verify(%s): OpVecExtract lane %d out of range", b.Name, in.ImmU32)
		}
	default:
		return false, false, nil
	}
	return v.anyNonUniform(in.Args), true, nil
}

func (v *verifier) verifyCmpBoolOp(in *Inst) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpIEq, OpINe, OpULt, OpULe, OpUGt, OpUGe, OpSLt, OpSLe, OpSGt, OpSGe:
		if !v.allArgsPred(in.Args, 2, isInt32Type) {
			return false, true, fmt.Errorf("ir.Verify(%s): int comparison op %d requires int32 args", b.Name, in.Op)
		}
	case OpIEqU64, OpINeU64:
		if len(in.Args) != 2 || b.TypeOf(in.Args[0]) != TU64 || b.TypeOf(in.Args[1]) != TU64 {
			return false, true, fmt.Errorf("ir.Verify(%s): u64 comparison op %d requires TU64 args", b.Name, in.Op)
		}
	case OpFEq, OpFNe, OpFLt, OpFLe, OpFGt, OpFGe:
		if !v.allArgsPred(in.Args, 2, isFloat32) {
			return false, true, fmt.Errorf("ir.Verify(%s): fp32 comparison op %d requires TF32 args", b.Name, in.Op)
		}
	case OpFEq64, OpFNe64, OpFLt64, OpFLe64, OpFGt64, OpFGe64:
		if !v.allArgsPred(in.Args, 2, isFloat64) {
			return false, true, fmt.Errorf("ir.Verify(%s): fp64 comparison op %d requires TF64 args", b.Name, in.Op)
		}
	case OpLogAnd, OpLogOr:
		if len(in.Args) != 2 || b.TypeOf(in.Args[0]) != TBool || b.TypeOf(in.Args[1]) != TBool {
			return false, true, fmt.Errorf("ir.Verify(%s): boolean op %d requires TBool args", b.Name, in.Op)
		}
	case OpLogNot:
		if len(in.Args) != 1 || b.TypeOf(in.Args[0]) != TBool {
			return false, true, fmt.Errorf("ir.Verify(%s): OpLogNot requires TBool arg", b.Name)
		}
	case OpSelect:
		if len(in.Args) != 3 || b.TypeOf(in.Args[0]) != TBool {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSelect requires (TBool, T, T)", b.Name)
		}
		if b.TypeOf(in.Args[1]) != in.Type || b.TypeOf(in.Args[2]) != in.Type {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSelect branch types (%d, %d) != dst type %d", b.Name, b.TypeOf(in.Args[1]), b.TypeOf(in.Args[2]), in.Type)
		}
	default:
		return false, false, nil
	}
	return v.anyNonUniform(in.Args), true, nil
}

func (v *verifier) verifyMemoryOp(in *Inst, nonUniformDepth int) (bool, bool, error) {
	if nu, ok, err := v.verifyGlobalMemoryOp(in, nonUniformDepth); ok {
		return nu, true, err
	}
	return v.verifySharedMemoryOp(in, nonUniformDepth)
}

func (v *verifier) verifyGlobalMemoryOp(in *Inst, nonUniformDepth int) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpGlobalLoad:
		if len(in.Args) != 2 || b.TypeOf(in.Args[0]) != TU64 || !isInt32Type(b.TypeOf(in.Args[1])) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpGlobalLoad requires (TU64, uint32)", b.Name)
		}
		return nonUniformDepth > 0 || v.anyNonUniform(in.Args), true, nil
	case OpGlobalStore:
		if len(in.Args) != 3 || b.TypeOf(in.Args[0]) != TU64 || !isInt32Type(b.TypeOf(in.Args[1])) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpGlobalStore requires (TU64, uint32, val)", b.Name)
		}
		return false, true, nil
	case OpGlobalAtomic:
		minArgs := 3
		if in.ImmU32 == AtomicCmpSwapU32 {
			minArgs = 4
		}
		if len(in.Args) < minArgs || b.TypeOf(in.Args[0]) != TU64 || !isInt32Type(b.TypeOf(in.Args[1])) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpGlobalAtomic invalid args", b.Name)
		}
		return true, true, nil
	default:
		return false, false, nil
	}
}

func (v *verifier) verifySharedMemoryOp(in *Inst, nonUniformDepth int) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpSharedLoad:
		if len(in.Args) != 1 || !isInt32Type(b.TypeOf(in.Args[0])) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSharedLoad requires uint32 offset", b.Name)
		}
		if in.ImmU32 >= b.ldsBytes {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSharedLoad base offset %d >= LDSBytes %d", b.Name, in.ImmU32, b.ldsBytes)
		}
		return nonUniformDepth > 0 || v.anyNonUniform(in.Args), true, nil
	case OpSharedStore:
		if len(in.Args) != 2 || !isInt32Type(b.TypeOf(in.Args[0])) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSharedStore requires (uint32 offset, val)", b.Name)
		}
		if in.ImmU32 >= b.ldsBytes {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSharedStore base offset %d >= LDSBytes %d", b.Name, in.ImmU32, b.ldsBytes)
		}
		return false, true, nil
	case OpSharedAtomic:
		if len(in.Args) != 2 || !isInt32Type(b.TypeOf(in.Args[0])) {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSharedAtomic requires (uint32 offset, val)", b.Name)
		}
		if in.ImmU32 >= b.ldsBytes {
			return false, true, fmt.Errorf("ir.Verify(%s): OpSharedAtomic base offset %d >= LDSBytes %d", b.Name, in.ImmU32, b.ldsBytes)
		}
		return true, true, nil
	default:
		return false, false, nil
	}
}

func (v *verifier) verifySubgroupOp(in *Inst, nonUniformDepth int) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpWorkgroupBarrier:
		if nonUniformDepth > 0 && !b.AllowNonUniformBarrier {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWorkgroupBarrier inside non-uniform (thread-dependent) branch or loop (causes gfx1201 hardware deadlock)", b.Name)
		}
		return false, true, nil
	case OpMemoryBarrier, OpSubgroupBarrier:
		return false, true, nil
	case OpSubgroupFAdd, OpSubgroupFMax, OpSubgroupUAdd, OpSubgroupUMin:
		if len(in.Args) != 1 {
			return false, true, fmt.Errorf("ir.Verify(%s): subgroup reduce op %d expects 1 arg", b.Name, in.Op)
		}
		// Uniform across the workgroup only when the workgroup has a single Wave32.
		return b.LocalX > 32, true, nil
	case OpSubgroupShuffle, OpSubgroupShuffleXor:
		if len(in.Args) != 2 || !isInt32Type(b.TypeOf(in.Args[1])) {
			return false, true, fmt.Errorf("ir.Verify(%s): subgroup shuffle op %d invalid args", b.Name, in.Op)
		}
		return true, true, nil
	case OpSubgroupExclusiveAddU32, OpSubgroupInclusiveAddF32:
		if len(in.Args) != 1 {
			return false, true, fmt.Errorf("ir.Verify(%s): subgroup scan op %d expects 1 arg", b.Name, in.Op)
		}
		return true, true, nil
	default:
		return false, false, nil
	}
}

func (v *verifier) verifyWMMAOp(in *Inst) (bool, bool, error) {
	b := v.b
	switch in.Op {
	case OpWMMAZero:
		return false, true, nil
	case OpWMMALoadShared:
		if len(in.Args) != 2 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWMMALoadShared expects 2 args", b.Name)
		}
		return true, true, nil
	case OpWMMALoadGlobal:
		if len(in.Args) != 3 || b.TypeOf(in.Args[0]) != TU64 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWMMALoadGlobal expects (TU64, offset, stride)", b.Name)
		}
		return true, true, nil
	case OpWMMAMulAdd:
		if len(in.Args) != 3 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWMMAMulAdd expects 3 args", b.Name)
		}
		return true, true, nil
	case OpWMMAStoreShared:
		if len(in.Args) != 3 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWMMAStoreShared expects 3 args", b.Name)
		}
		return false, true, nil
	case OpWMMAStoreGlobal:
		if len(in.Args) != 4 || b.TypeOf(in.Args[0]) != TU64 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWMMAStoreGlobal expects 4 args", b.Name)
		}
		return false, true, nil
	case OpWMMAExtract:
		if len(in.Args) != 1 || in.ImmU32 >= 8 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWMMAExtract invalid elem %d", b.Name, in.ImmU32)
		}
		return true, true, nil
	case OpWMMAInsert:
		if len(in.Args) != 2 || in.ImmU32 >= 8 {
			return false, true, fmt.Errorf("ir.Verify(%s): OpWMMAInsert invalid elem %d", b.Name, in.ImmU32)
		}
		return true, true, nil
	default:
		return false, false, nil
	}
}

// collectKernargFields extracts sorted unique (Offset, Size, Kind) entries from all OpArgLoad ops.
func (b *Builder) collectKernargFields() []rdna4.KernargField {
	byOff := make(map[uint32]rdna4.KernargField)
	var walk func(seq []Inst)
	walk = func(seq []Inst) {
		for i := range seq {
			in := &seq[i]
			switch in.Op {
			case OpArgLoad:
				var sz uint32 = 4
				var kind uint8 = 2 // U32
				switch in.Type {
				case TU64, TF64:
					sz, kind = 8, 1
				case TF32:
					sz, kind = 4, 3
				case TS32:
					sz, kind = 4, 4
				}
				if _, exists := byOff[in.ImmU32]; !exists {
					byOff[in.ImmU32] = rdna4.KernargField{Offset: in.ImmU32, Size: sz, Kind: kind}
				}
			case OpIf:
				walk(in.Then)
				walk(in.Else)
			case OpLoop:
				walk(in.Cond)
				walk(in.Body)
				walk(in.Step)
			}
		}
	}
	walk(b.root)
	out := make([]rdna4.KernargField, 0, len(byOff))
	for _, f := range byOff {
		out = append(out, f)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Offset < out[j].Offset })
	return out
}
