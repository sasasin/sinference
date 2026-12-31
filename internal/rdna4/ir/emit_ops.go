package ir

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

func (c *compiler) emitInst(in *Inst) error {
	c.waitBeforeInst(in)
	if handled, err := c.emitCoreOrMathOp(in); handled || err != nil {
		return err
	}
	if handled, err := c.emitMemOrWaveOp(in); handled || err != nil {
		return err
	}
	if handled, err := c.emitWMMAOrControlOp(in); handled || err != nil {
		return err
	}
	return fmt.Errorf("rdna4/ir: unhandled op %d", in.Op)
}

func (c *compiler) emitCoreOrMathOp(in *Inst) (bool, error) {
	if handled, err := c.emitSpecialOp(in); handled || err != nil {
		return handled, err
	}
	if c.emitInt32Op(in) || c.emitInt64Op(in) || c.emitFloat32Op(in) || c.emitFloat64Op(in) {
		return true, nil
	}
	if c.emitConvertOp(in) || c.emitVecOp(in) || c.emitCompareOp(in) || c.emitBoolSelectOp(in) {
		return true, nil
	}
	return false, nil
}

func (c *compiler) emitMemOrWaveOp(in *Inst) (bool, error) {
	if c.emitGlobalMemOp(in) {
		return true, nil
	}
	if handled, err := c.emitSharedMemOp(in); handled || err != nil {
		return handled, err
	}
	if c.emitWaveOp(in) {
		return true, nil
	}
	return false, nil
}

func (c *compiler) emitWMMAOrControlOp(in *Inst) (bool, error) {
	if handled, err := c.emitWMMAOp(in); handled || err != nil {
		return handled, err
	}
	return c.emitControlFlowOp(in)
}

func (c *compiler) emitSpecialOp(in *Inst) (bool, error) {
	a := c.a
	switch in.Op {
	case OpNop:
		return true, nil
	case OpConst:
		if in.Type == TBool {
			if in.ImmU64 != 0 {
				a.SMovB32(c.sr(in.Dst), rdna4.SNeg(-1))
			} else {
				a.SMovB32(c.sr(in.Dst), rdna4.SImm(0))
			}
		}
		return true, nil
	case OpArgLoad:
		c.emitArgLoad(in)
		return true, nil
	case OpBuiltin:
		return true, c.emitBuiltin(in)
	case OpLocalLoad:
		lr := uint32(c.localReg[in.LocalID])
		if in.Type == TBool {
			a.SMovB32(c.sr(in.Dst), lr)
		} else {
			c.emitCopyVal(c.vr(in.Dst), lr, in.Type)
		}
		return true, nil
	case OpLocalStore:
		c.emitLocalStore(in)
		return true, nil
	}
	return false, nil
}

func (c *compiler) emitArgLoad(in *Inst) {
	if c.argSReg[in.Dst] >= 0 {
		return
	}
	a, d, st0 := c.a, c.vr(in.Dst), c.st(0)
	if in.Type == TU64 || in.Type == TF64 {
		st1 := c.st(1)
		a.SLoadB64(st0, 0, in.ImmU32)
		a.SWaitKMCnt(0)
		a.VMovB32(d, st0)
		a.VMovB32(d+1, st1)
		return
	}
	a.SLoadB32(st0, 0, in.ImmU32)
	a.SWaitKMCnt(0)
	a.VMovB32(d, st0)
}

func (c *compiler) emitBuiltin(in *Inst) error {
	a, d := c.a, c.vr(in.Dst)
	switch in.ImmU32 {
	case BuiltinWGIdX:
		a.VMovB32(d, c.wgSBase)
	case BuiltinWGIdY:
		a.VMovB32(d, c.wgSBase+1)
	case BuiltinWGIdZ:
		a.VMovB32(d, c.wgSBase+2)
	case BuiltinLocalIdx:
		a.VMovB32(d, rdna4.VReg(0))
	case BuiltinGIdX:
		a.VMulLoU32Lit(d, c.wgSBase, c.b.LocalX)
		a.VAddNcU32(d, rdna4.VReg(d), 0)
	case BuiltinSubLane:
		a.VAndB32(d, rdna4.SImm(31), 0)
	case BuiltinWaveId:
		a.VLshrrevB32(d, rdna4.SImm(5), 0)
	default:
		return fmt.Errorf("unknown builtin %d", in.ImmU32)
	}
	return nil
}

func (c *compiler) emitLocalStore(in *Inst) {
	a := c.a
	lr := uint32(c.localReg[in.LocalID])
	t := c.b.locals[in.LocalID]
	switch {
	case t == TBool:
		st0, st1 := c.st(0), c.st(1)
		a.SAndB32(st0, c.sr(in.Args[0]), rdna4.RegExecLo)
		a.SAndNot1B32(st1, lr, rdna4.RegExecLo)
		a.SOrB32(lr, st0, st1)
	case t.VGPRWidth() == 1:
		if enc, ok := c.tryInlineOrSGPR(in.Args[0]); ok {
			a.VMovB32(lr, enc)
		} else if lit, ok := c.tryConst32(in.Args[0]); ok {
			c.emitMovLitV(lr, lit)
		} else {
			c.emitCopyVal(lr, c.valV(in.Args[0], 0), t)
		}
	default:
		c.emitCopyVal(lr, c.valV(in.Args[0], 0), t)
	}
}

func pow2Shift(k uint32) uint32 {
	sh := uint32(0)
	for (uint32(1) << sh) != k {
		sh++
	}
	return sh
}

func (c *compiler) emitIMul(d uint32, lhs, rhs Val) {
	a := c.a
	if k, ok := c.tryConst32(rhs); ok && k > 0 && (k&(k-1)) == 0 {
		if k == 1 {
			a.VMovB32(d, c.valSrc0(lhs, 0))
		} else {
			a.VLshlrevB32(d, rdna4.SImm(pow2Shift(k)), c.valV(lhs, 0))
		}
		return
	}
	if k, ok := c.tryConst32(lhs); ok && k > 0 && (k&(k-1)) == 0 {
		if k == 1 {
			a.VMovB32(d, c.valSrc0(rhs, 0))
		} else {
			a.VLshlrevB32(d, rdna4.SImm(pow2Shift(k)), c.valV(rhs, 0))
		}
		return
	}
	switch {
	case c.hasInlineOrSGPR(rhs):
		enc, _ := c.tryInlineOrSGPR(rhs)
		a.VMulLoU32(d, enc, rdna4.VReg(c.valV(lhs, 0)))
	case c.hasInlineOrSGPR(lhs):
		enc, _ := c.tryInlineOrSGPR(lhs)
		a.VMulLoU32(d, enc, rdna4.VReg(c.valV(rhs, 0)))
	case c.hasConst32(rhs):
		lit, _ := c.tryConst32(rhs)
		a.VMulLoU32Lit(d, rdna4.VReg(c.valV(lhs, 0)), lit)
	case c.hasConst32(lhs):
		lit, _ := c.tryConst32(lhs)
		a.VMulLoU32Lit(d, rdna4.VReg(c.valV(rhs, 0)), lit)
	default:
		a.VMulLoU32(d, rdna4.VReg(c.valV(lhs, 0)), rdna4.VReg(c.valV(rhs, 2)))
	}
}

func (c *compiler) hasInlineOrSGPR(v Val) bool {
	_, ok := c.tryInlineOrSGPR(v)
	return ok
}

func (c *compiler) hasConst32(v Val) bool {
	_, ok := c.tryConst32(v)
	return ok
}

func (c *compiler) emitInt32Op(in *Inst) bool {
	a := c.a
	switch in.Op {
	case OpIAdd:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VAddNcU32, a.VAddNcU32Lit)
	case OpISub:
		c.emitISub(c.vr(in.Dst), in.Args[0], in.Args[1])
	case OpIMul:
		c.emitIMul(c.vr(in.Dst), in.Args[0], in.Args[1])
	case OpUDiv:
		c.emitUDivMod(c.vr(in.Dst), c.vt(8), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpUMod:
		c.emitUDivMod(c.vt(8), c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpSDiv:
		c.emitSDiv(c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpShl:
		a.VLshlrevB32(c.vr(in.Dst), c.valSrc0(in.Args[1], 2), c.valV(in.Args[0], 0))
	case OpShr:
		a.VLshrrevB32(c.vr(in.Dst), c.valSrc0(in.Args[1], 2), c.valV(in.Args[0], 0))
	case OpAShr:
		a.VAshrrevI32(c.vr(in.Dst), c.valSrc0(in.Args[1], 2), c.valV(in.Args[0], 0))
	case OpBitAnd, OpBitOr, OpBitXor, OpBitNot, OpSNeg, OpUMin, OpUMax, OpSMin, OpSMax,
		OpBitFieldUExtract, OpBitFieldSExtract:
		c.emitInt32BitMinMaxOp(in)
	default:
		return false
	}
	return true
}

func (c *compiler) emitISub(d uint32, lhs, rhs Val) {
	a := c.a
	if enc, ok := c.tryInlineOrSGPR(lhs); ok {
		a.VSubNcU32(d, enc, c.valV(rhs, 0))
	} else if enc, ok := c.tryInlineOrSGPR(rhs); ok {
		a.VSubRevNcU32(d, enc, c.valV(lhs, 0))
	} else {
		a.VSubNcU32(d, rdna4.VReg(c.valV(lhs, 0)), c.valV(rhs, 2))
	}
}

func (c *compiler) emitInt32BitMinMaxOp(in *Inst) {
	a := c.a
	switch in.Op {
	case OpBitAnd:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VAndB32, a.VAndB32Lit)
	case OpBitOr:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VOrB32, a.VOrB32Lit)
	case OpBitXor:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VXorB32, nil)
	case OpBitNot:
		a.VNotB32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpSNeg:
		a.VSubNcU32(c.vr(in.Dst), rdna4.SImm(0), c.valV(in.Args[0], 0))
	case OpUMin:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VMinU32, nil)
	case OpUMax:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VMaxU32, nil)
	case OpSMin:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VMinI32, nil)
	case OpSMax:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VMaxI32, nil)
	case OpBitFieldUExtract:
		a.VBfeU32(c.vr(in.Dst), c.valInlineOrV(in.Args[0], 0), c.valInlineOrV(in.Args[1], 2), c.valInlineOrV(in.Args[2], 4))
	case OpBitFieldSExtract:
		a.VBfeI32(c.vr(in.Dst), c.valInlineOrV(in.Args[0], 0), c.valInlineOrV(in.Args[1], 2), c.valInlineOrV(in.Args[2], 4))
	}
}

func (c *compiler) emitInt64Op(in *Inst) bool {
	a := c.a
	switch in.Op {
	case OpIAddU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 0), c.valV(in.Args[1], 2)
		a.VAddCoU32(d, rdna4.RegVccLo, rdna4.VReg(x), rdna4.VReg(y))
		a.VAddCoCiU32(d+1, rdna4.RegVccLo, rdna4.VReg(x+1), rdna4.VReg(y+1), rdna4.RegVccLo)
	case OpISubU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 0), c.valV(in.Args[1], 2)
		a.VSubCoU32(d, rdna4.RegVccLo, rdna4.VReg(x), rdna4.VReg(y))
		a.VSubCoCiU32(d+1, rdna4.RegVccLo, rdna4.VReg(x+1), rdna4.VReg(y+1), rdna4.RegVccLo)
	case OpIMulU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 4), c.valV(in.Args[1], 6)
		vt0, vt1, vt2 := c.vt(0), c.vt(1), c.vt(2)
		a.VMulLoU32(vt0, rdna4.VReg(x), rdna4.VReg(y))
		a.VMulHiU32(vt1, rdna4.VReg(x), rdna4.VReg(y))
		a.VMulLoU32(vt2, rdna4.VReg(x), rdna4.VReg(y+1))
		a.VAddNcU32(vt1, rdna4.VReg(vt1), vt2)
		a.VMulLoU32(vt2, rdna4.VReg(x+1), rdna4.VReg(y))
		a.VAddNcU32(d+1, rdna4.VReg(vt1), vt2)
		a.VMovB32(d, rdna4.VReg(vt0))
	case OpShlU64:
		a.VLshlrevB64(c.vr(in.Dst), c.valSrc0(in.Args[1], 2), c.valV(in.Args[0], 0))
	case OpShrU64:
		a.VLshrrevB64(c.vr(in.Dst), c.valSrc0(in.Args[1], 2), rdna4.VReg(c.valV(in.Args[0], 0)))
	case OpBitXorU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 0), c.valV(in.Args[1], 2)
		a.VXorB32(d, rdna4.VReg(x), y)
		a.VXorB32(d+1, rdna4.VReg(x+1), y+1)
	case OpU32ToU64:
		d := c.vr(in.Dst)
		a.VMovB32(d, c.valSrc0(in.Args[0], 0))
		a.VMovB32(d+1, rdna4.SImm(0))
	case OpU64ToU32:
		a.VMovB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)))
	default:
		return false
	}
	return true
}

func (c *compiler) emitFloat32Op(in *Inst) bool {
	a := c.a
	switch in.Op {
	case OpFAdd:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VAddF32, a.VAddF32Lit)
	case OpFSub:
		d := c.vr(in.Dst)
		if enc, ok := c.tryInlineOrSGPR(in.Args[0]); ok {
			a.VSubF32(d, enc, c.valV(in.Args[1], 0))
		} else if enc, ok := c.tryInlineOrSGPR(in.Args[1]); ok {
			a.VSubRevF32(d, enc, c.valV(in.Args[0], 0))
		} else {
			a.VSubF32(d, rdna4.VReg(c.valV(in.Args[0], 0)), c.valV(in.Args[1], 2))
		}
	case OpFMul:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VMulF32, a.VMulF32Lit)
	case OpFDiv:
		c.emitFDiv32(c.vr(in.Dst), c.valV(in.Args[0], 4), c.valV(in.Args[1], 6))
	case OpFMA:
		d := c.vr(in.Dst)
		if c.vReg[in.Args[2]] == int(d) {
			c.emitCommVOP2(d, in.Args[0], in.Args[1], a.VFmacF32, a.VFmacF32Lit)
		} else {
			a.VFmaF32(d, c.valInlineOrV(in.Args[0], 0), c.valInlineOrV(in.Args[1], 2), c.valInlineOrV(in.Args[2], 4))
		}
	case OpFNeg:
		a.VAddF32Mod(c.vr(in.Dst), rdna4.SImm(0), c.valInlineOrV(in.Args[0], 0), rdna4.NegSrc1)
	case OpFAbs:
		a.VAddF32Mod(c.vr(in.Dst), rdna4.SImm(0), c.valInlineOrV(in.Args[0], 0), rdna4.AbsSrc1)
	case OpFMin:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VMinNumF32, nil)
	case OpFMax:
		c.emitCommVOP2(c.vr(in.Dst), in.Args[0], in.Args[1], a.VMaxNumF32, nil)
	case OpSqrt, OpRsq, OpRcp, OpExp, OpExp2, OpLog, OpSin, OpCos, OpFloor, OpTrunc, OpRndne:
		c.emitFloat32UnaryOp(in)
	default:
		return false
	}
	return true
}

func (c *compiler) emitFloat32UnaryOp(in *Inst) {
	a := c.a
	switch in.Op {
	case OpSqrt:
		a.VSqrtF32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpRsq:
		a.VRsqF32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpRcp:
		a.VRcpF32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpExp:
		vt0 := c.vt(0)
		a.VMulF32Lit(vt0, math.Float32bits(float32(math.Log2E)), c.valV(in.Args[0], 2))
		a.VExpF32(c.vr(in.Dst), rdna4.VReg(vt0))
	case OpExp2:
		a.VExpF32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpLog:
		vt0 := c.vt(0)
		a.VLogF32(vt0, c.valSrc0(in.Args[0], 2))
		a.VMulF32Lit(c.vr(in.Dst), math.Float32bits(float32(math.Ln2)), vt0)
	case OpSin:
		vt0 := c.vt(0)
		a.VMulF32Lit(vt0, math.Float32bits(float32(1.0/(2.0*math.Pi))), c.valV(in.Args[0], 2))
		a.VSinF32(c.vr(in.Dst), rdna4.VReg(vt0))
	case OpCos:
		vt0 := c.vt(0)
		a.VMulF32Lit(vt0, math.Float32bits(float32(1.0/(2.0*math.Pi))), c.valV(in.Args[0], 2))
		a.VCosF32(c.vr(in.Dst), rdna4.VReg(vt0))
	case OpFloor:
		a.VFloorF32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpTrunc:
		a.VTruncF32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpRndne:
		a.VRndneF32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	}
}

func (c *compiler) emitFloat64Op(in *Inst) bool {
	a := c.a
	switch in.Op {
	case OpFAdd64:
		a.VAddF64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)), c.valV(in.Args[1], 2))
	case OpFSub64:
		a.VAddF64Mod(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)), rdna4.VReg(c.valV(in.Args[1], 2)), rdna4.NegSrc1)
	case OpFMul64:
		a.VMulF64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)), c.valV(in.Args[1], 2))
	case OpFDiv64:
		c.emitFDiv64(c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpF32ToF64:
		a.VCvtF64F32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpF64ToF32:
		a.VCvtF32F64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)))
	case OpS32ToF64:
		a.VCvtF64I32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpU32ToF64:
		a.VCvtF64U32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpU64ToF64:
		d, x := c.vr(in.Dst), c.valV(in.Args[0], 6)
		vt0, vt2, vt4 := c.vt(0), c.vt(2), c.vt(4)
		a.VCvtF64U32(vt0, rdna4.VReg(x+1))
		a.VMovB32(vt4, rdna4.SImm(0))
		a.VMovB32Lit(vt4+1, 0x41F00000)
		a.VMulF64(vt0, rdna4.VReg(vt0), vt4)
		a.VCvtF64U32(vt2, rdna4.VReg(x))
		a.VAddF64(d, rdna4.VReg(vt0), vt2)
	case OpF64ToS32:
		a.VCvtI32F64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)))
	case OpU64BitsToF64:
		c.emitCopyVal(c.vr(in.Dst), c.valV(in.Args[0], 0), TF64)
	default:
		return false
	}
	return true
}

func (c *compiler) emitConvertOp(in *Inst) bool {
	a := c.a
	switch in.Op {
	case OpS32ToF32:
		a.VCvtF32I32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpU32ToF32:
		a.VCvtF32U32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpF32ToS32:
		a.VCvtI32F32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpF32ToU32:
		a.VCvtU32F32(c.vr(in.Dst), c.valSrc0(in.Args[0], 0))
	case OpBitcast:
		c.emitCopyVal(c.vr(in.Dst), c.valV(in.Args[0], 0), in.Type)
	case OpPackHalf2x16:
		d, lo, hi := c.vr(in.Dst), c.valInlineOrV(in.Args[0], 2), c.valInlineOrV(in.Args[1], 4)
		vt0, vt1 := c.vt(0), c.vt(1)
		a.VCvtF16F32E64(vt0, lo)
		a.VCvtF16F32E64(vt1, hi)
		a.VPackB32F16(d, rdna4.VReg(vt0), rdna4.VReg(vt1))
	case OpF32ToFP16Bits:
		a.VCvtF16F32E64(c.vr(in.Dst), c.valInlineOrV(in.Args[0], 0))
	case OpUnpackFP16Low:
		a.VCvtF32F16E64(c.vr(in.Dst), c.valInlineOrV(in.Args[0], 0), false)
	case OpUnpackFP16High:
		a.VCvtF32F16E64(c.vr(in.Dst), c.valInlineOrV(in.Args[0], 0), true)
	case OpUnpackBF16Low:
		a.VLshlrevB32(c.vr(in.Dst), rdna4.SImm(16), c.valV(in.Args[0], 0))
	case OpUnpackBF16High:
		a.VAndB32Lit(c.vr(in.Dst), 0xFFFF0000, c.valV(in.Args[0], 0))
	case OpSDotPacked4x8:
		a.VDot4I32I8(c.vr(in.Dst), c.valInlineOrV(in.Args[0], 0), c.valInlineOrV(in.Args[1], 2), c.valInlineOrV(in.Args[2], 4))
	default:
		return false
	}
	return true
}

func (c *compiler) emitVecOp(in *Inst) bool {
	switch in.Op {
	case OpVecConstruct:
		d := c.vr(in.Dst)
		for i, arg := range in.Args {
			c.a.VMovB32(d+uint32(i), c.valSrc0(arg, 0))
		}
		return true
	case OpVecExtract:
		c.a.VMovB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)+in.ImmU32))
		return true
	}
	return false
}

var cmpIntOpcodes = map[Op]uint32{
	OpIEq: 0x4A, OpINe: 0x4D,
	OpULt: 0x49, OpULe: 0x4B, OpUGt: 0x4C, OpUGe: 0x4E,
	OpSLt: 0x41, OpSLe: 0x43, OpSGt: 0x44, OpSGe: 0x46,
}

var cmpF32Opcodes = map[Op]uint32{
	OpFEq: 0x12, OpFNe: 0x1D, OpFLt: 0x11, OpFLe: 0x13, OpFGt: 0x14, OpFGe: 0x16,
}

var cmpF64Opcodes = map[Op]uint32{
	OpFEq64: 0x22, OpFNe64: 0x2D, OpFLt64: 0x21, OpFLe64: 0x23, OpFGt64: 0x24, OpFGe64: 0x26,
}

func (c *compiler) emitCompareOp(in *Inst) bool {
	a := c.a
	if opc, ok := cmpIntOpcodes[in.Op]; ok {
		a.VCmpE64(opc, c.sr(in.Dst), c.valSrc0(in.Args[0], 0), c.valInlineOrV(in.Args[1], 2))
		return true
	}
	if opc, ok := cmpF32Opcodes[in.Op]; ok {
		a.VCmpE64(opc, c.sr(in.Dst), c.valSrc0(in.Args[0], 0), c.valInlineOrV(in.Args[1], 2))
		return true
	}
	if opc, ok := cmpF64Opcodes[in.Op]; ok {
		a.VCmpE64(opc, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)), rdna4.VReg(c.valV(in.Args[1], 2)))
		return true
	}
	switch in.Op {
	case OpIEqU64:
		x, y := c.valV(in.Args[0], 0), c.valV(in.Args[1], 2)
		st0, st1 := c.st(0), c.st(1)
		a.VCmpE64(0x4A, st0, rdna4.VReg(x), rdna4.VReg(y))
		a.VCmpE64(0x4A, st1, rdna4.VReg(x+1), rdna4.VReg(y+1))
		a.SAndB32(c.sr(in.Dst), st0, st1)
		return true
	case OpINeU64:
		x, y := c.valV(in.Args[0], 0), c.valV(in.Args[1], 2)
		st0, st1 := c.st(0), c.st(1)
		a.VCmpE64(0x4D, st0, rdna4.VReg(x), rdna4.VReg(y))
		a.VCmpE64(0x4D, st1, rdna4.VReg(x+1), rdna4.VReg(y+1))
		a.SOrB32(c.sr(in.Dst), st0, st1)
		return true
	}
	return false
}

func (c *compiler) emitBoolSelectOp(in *Inst) bool {
	a := c.a
	switch in.Op {
	case OpLogAnd:
		a.SAndB32(c.sr(in.Dst), c.sr(in.Args[0]), c.sr(in.Args[1]))
	case OpLogOr:
		a.SOrB32(c.sr(in.Dst), c.sr(in.Args[0]), c.sr(in.Args[1]))
	case OpLogNot:
		a.SNotB32(c.sr(in.Dst), c.sr(in.Args[0]))
	case OpSelect:
		c.emitSelectOp(in)
	default:
		return false
	}
	return true
}

func (c *compiler) emitSelectOp(in *Inst) {
	a, condS := c.a, c.sr(in.Args[0])
	if in.Type == TBool {
		st0, st1 := c.st(0), c.st(1)
		a.SAndB32(st0, condS, c.sr(in.Args[1]))
		a.SAndNot1B32(st1, c.sr(in.Args[2]), condS)
		a.SOrB32(c.sr(in.Dst), st0, st1)
		return
	}
	d, w := c.vr(in.Dst), in.Type.VGPRWidth()
	if w == 1 {
		a.VCndMaskB32E64(d, c.valInlineOrV(in.Args[2], 0), c.valInlineOrV(in.Args[1], 2), condS)
		return
	}
	tR, fR := c.valV(in.Args[1], 0), c.valV(in.Args[2], 2)
	for i := range w {
		a.VCndMaskB32E64(d+uint32(i), rdna4.VReg(fR+uint32(i)), rdna4.VReg(tR+uint32(i)), condS)
	}
}
