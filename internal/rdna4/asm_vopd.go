package rdna4

import "fmt"

// RDNA4 (gfx1201) VOPD Dual-Issue opcodes (64-bit encoding: 0xC8000000).
// Verified via llvm-mc -arch=amdgcn -mcpu=gfx1201 -show-encoding.
const (
	VOPDOpFmacF32        uint32 = 0  // vdst = vdst + src0 * vsrc1
	VOPDOpMulF32         uint32 = 3  // vdst = src0 * vsrc1
	VOPDOpAddF32         uint32 = 4  // vdst = src0 + vsrc1
	VOPDOpSubF32         uint32 = 5  // vdst = src0 - vsrc1
	VOPDOpSubrevF32      uint32 = 6  // vdst = vsrc1 - src0
	VOPDOpMovB32         uint32 = 8  // vdst = src0 (vsrc1 = 0)
	VOPDOpCndMaskB32     uint32 = 9  // vdst = vcc ? vsrc1 : src0
	VOPDOpMaxNumF32      uint32 = 10 // vdst = max_num(src0, vsrc1)
	VOPDOpMinNumF32      uint32 = 11 // vdst = min_num(src0, vsrc1)
	VOPDOpDot2AccF32F16  uint32 = 12 // vdst += dot2_f16(src0, vsrc1)
	VOPDOpDot2AccF32BF16 uint32 = 13 // vdst += dot2_bf16(src0, vsrc1)
	VOPDOpAddNcU32       uint32 = 16 // opY-only on gfx1201: vdst = src0 + vsrc1
	VOPDOpLshlrevB32     uint32 = 17 // opY-only on gfx1201: vdst = vsrc1 << src0
	VOPDOpAndB32         uint32 = 18 // opY-only on gfx1201: vdst = src0 & vsrc1
)

// VOPDOp describes one lane (opX or opY) of a 64-bit VOPD dual-issue instruction.
type VOPDOp struct {
	Op    uint32
	Dst   uint32
	Src0  uint32
	VSrc1 uint32
}

// VOPD emits a 64-bit RDNA4 Dual-Issue instruction:
//
//	x.Op(x.Dst, x.Src0, x.VSrc1) :: y.Op(y.Dst, y.Src0, y.VSrc1)
//
// Hardware requirements verified against llvm-mc -arch=amdgcn -mcpu=gfx1201:
//   - x.Op must be in [0, 15] (opY-only opcodes >= 16 are invalid for opX)
//   - 32-bit literal operand (255) is unsupported in 64-bit VOPD encoding
//   - (x.Dst & 1) != (y.Dst & 1)
//   - src0 VGPR bank conflict: when both x.Src0 and y.Src0 are VGPRs (>= 256) and
//     not (mov::mov), they must be identical or differ in (reg & 3)
//   - src1 VGPR bank conflict: when neither op is mov, x.VSrc1 and y.VSrc1 must
//     be identical or differ in (reg & 3)
func (a *Asm) VOPD(x, y VOPDOp) {
	if x.Op > 15 {
		panic(fmt.Sprintf("VOPD: opY-only opcode %d cannot be used as opX", x.Op))
	}
	if x.Src0 == 255 || y.Src0 == 255 {
		panic(fmt.Sprintf("VOPD: 32-bit literal (255) is not supported in VOPD encoding (srcX0=%d, srcY0=%d)", x.Src0, y.Src0))
	}
	if (x.Dst & 1) == (y.Dst & 1) {
		panic(fmt.Sprintf("VOPD: dst registers must have opposite parity (vdstX=v%d, vdstY=v%d)", x.Dst, y.Dst))
	}
	if x.Src0 >= 256 && y.Src0 >= 256 && (x.Op != VOPDOpMovB32 || y.Op != VOPDOpMovB32) {
		vX0 := x.Src0 - 256
		vY0 := y.Src0 - 256
		if vX0 != vY0 && (vX0&3) == (vY0&3) {
			panic(fmt.Sprintf("VOPD: src0 operands must use different VGPR banks or be identical (srcX0=v%d, srcY0=v%d)", vX0, vY0))
		}
	}
	if x.Op != VOPDOpMovB32 && y.Op != VOPDOpMovB32 {
		if x.VSrc1 != y.VSrc1 && (x.VSrc1&3) == (y.VSrc1&3) {
			panic(fmt.Sprintf("VOPD: src1 operands must use different VGPR banks or be identical (vsrcX1=v%d, vsrcY1=v%d)", x.VSrc1, y.VSrc1))
		}
	}
	w0 := uint32(0xC8000000) | (x.Op << 22) | (y.Op << 17) | ((x.VSrc1 & 0xFF) << 9) | (x.Src0 & 0x1FF)
	w1 := ((x.Dst & 0xFF) << 24) | (((y.Dst >> 1) & 0x7F) << 17) | ((y.VSrc1 & 0xFF) << 9) | (y.Src0 & 0x1FF)
	a.emit(w0)
	a.emit(w1)
}

func (a *Asm) VDualMulF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpMulF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpMulF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualAddF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpAddF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpAddF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualAddSubF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpAddF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpSubF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualSubF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpSubF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpSubF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualSubrevF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpSubrevF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpSubrevF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualFmacF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpFmacF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpFmacF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualFmacSubF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpFmacF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpSubF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualMovB32(vdstX, srcX0, vdstY, srcY0 uint32) {
	a.VOPD(VOPDOp{VOPDOpMovB32, vdstX, srcX0, 0}, VOPDOp{VOPDOpMovB32, vdstY, srcY0, 0})
}

func (a *Asm) VDualCndMaskB32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpCndMaskB32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpCndMaskB32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualMaxNumF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpMaxNumF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpMaxNumF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualMinNumF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpMinNumF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpMinNumF32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualDot2AccF32F16(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpDot2AccF32F16, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpDot2AccF32F16, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualDot2AccF32BF16(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpDot2AccF32BF16, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpDot2AccF32BF16, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualFmacAddNcU32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpFmacF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpAddNcU32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualFmacLshlrevB32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpFmacF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpLshlrevB32, vdstY, srcY0, vsrcY1})
}

func (a *Asm) VDualFmacAndB32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOp{VOPDOpFmacF32, vdstX, srcX0, vsrcX1}, VOPDOp{VOPDOpAndB32, vdstY, srcY0, vsrcY1})
}
