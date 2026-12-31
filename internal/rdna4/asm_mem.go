package rdna4

// VFmaMixF32Lo16 computes f32(src0.lo_f16) * f32(src1) + f32(src2).
func (a *Asm) VFmaMixF32Lo16(vdst, src0, src1, src2 uint32) {
	a.VFmaMixF32(vdst, src0, src1, src2, 0, 1)
}

// VFmaMixF32Hi16 computes f32(src0.hi_f16) * f32(src1) + f32(src2).
func (a *Asm) VFmaMixF32Hi16(vdst, src0, src1, src2 uint32) {
	a.VFmaMixF32(vdst, src0, src1, src2, 1, 1)
}

// VFmaMixF32PairLo16 computes f32(src0.lo_f16) * f32(src1.lo_f16) + f32(src2).
func (a *Asm) VFmaMixF32PairLo16(vdst, src0, src1, src2 uint32) {
	a.VFmaMixF32(vdst, src0, src1, src2, 0, 3)
}

// VFmaMixF32PairHi16 computes f32(src0.hi_f16) * f32(src1.hi_f16) + f32(src2).
func (a *Asm) VFmaMixF32PairHi16(vdst, src0, src1, src2 uint32) {
	a.VFmaMixF32(vdst, src0, src1, src2, 3, 3)
}

func (a *Asm) VDot2F32F16(vdst, src0, src1, src2 uint32) {
	a.vop3p(vop3pArgs{op7: 0x13, vdst: vdst, src0: src0, src1: src1, src2: src2, opSelHi: 7})
}
func (a *Asm) VDot4I32I8(vdst, src0, src1, src2 uint32) {
	a.vop3p(vop3pArgs{op7: 0x16, vdst: vdst, src0: src0, src1: src1, src2: src2, opSelHi: 7, negLo: 3}) // neg_lo:[1,1,0]
}
func (a *Asm) VDot4U32U8(vdst, src0, src1, src2 uint32) {
	a.vop3p(vop3pArgs{op7: 0x17, vdst: vdst, src0: src0, src1: src1, src2: src2, opSelHi: 7})
}
func (a *Asm) VDot8I32IU4(vdst, src0, src1, src2 uint32) {
	a.vop3p(vop3pArgs{op7: 0x18, vdst: vdst, src0: src0, src1: src1, src2: src2, opSelHi: 7})
}
func (a *Asm) VDot2F32BF16(vdst, src0, src1, src2 uint32) {
	a.vop3p(vop3pArgs{op7: 0x1A, vdst: vdst, src0: src0, src1: src1, src2: src2, opSelHi: 7})
}

// RDNA4 (gfx1201) Wave32 WMMA instructions (16x16x16):
//   - VWmmaS8:   v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0] (S8 x S8 -> S32; A/B = 2 VGPRs, C/D = 8 VGPRs)
//   - VWmmaU8S8: v_wmma_i32_16x16x16_iu8 neg_lo:[0,1,0] (U8 x S8 -> S32)
//   - VWmmaF16F32: v_wmma_f32_16x16x16_f16 (FP16 x FP16 -> F32; A/B = 4 VGPRs, C/D = 8 VGPRs)
//   - VWmmaF16F16: v_wmma_f16_16x16x16_f16 (FP16 x FP16 -> FP16; A/B = 4 VGPRs, C/D = 4 VGPRs)
//   - VWmmaBF16F32: v_wmma_f32_16x16x16_bf16 (BF16 x BF16 -> F32; A/B = 4 VGPRs, C/D = 8 VGPRs)
//   - VWmmaFP8F32: v_wmma_f32_16x16x16_fp8_fp8 (FP8 x FP8 -> F32; A/B = 2 VGPRs, C/D = 8 VGPRs)
func (a *Asm) VWmmaS8(vdst, va, vb, vc uint32) {
	a.vop3p(vop3pArgs{op7: 0x44, vdst: vdst, src0: VReg(va), src1: VReg(vb), src2: VReg(vc), opSelHi: 7, negLo: 3})
}
func (a *Asm) VWmmaU8S8(vdst, va, vb, vc uint32) {
	a.vop3p(vop3pArgs{op7: 0x44, vdst: vdst, src0: VReg(va), src1: VReg(vb), src2: VReg(vc), opSelHi: 7, negLo: 2})
}
func (a *Asm) VWmmaF16F32(vdst, va, vb, vc uint32) {
	a.vop3p(vop3pArgs{op7: 0x40, vdst: vdst, src0: VReg(va), src1: VReg(vb), src2: VReg(vc), opSelHi: 7})
}
func (a *Asm) VWmmaBF16F32(vdst, va, vb, vc uint32) {
	a.vop3p(vop3pArgs{op7: 0x41, vdst: vdst, src0: VReg(va), src1: VReg(vb), src2: VReg(vc), opSelHi: 7})
}
func (a *Asm) VWmmaF16F16(vdst, va, vb, vc uint32) {
	a.vop3p(vop3pArgs{op7: 0x42, vdst: vdst, src0: VReg(va), src1: VReg(vb), src2: VReg(vc), opSelHi: 7})
}
func (a *Asm) VWmmaFP8F32(vdst, va, vb, vc uint32) {
	a.vop3p(vop3pArgs{op7: 0x46, vdst: vdst, src0: VReg(va), src1: VReg(vb), src2: VReg(vc), opSelHi: 7})
}

// =========================================================================
// Vector DPP16 (Data-Parallel Primitives for zero-LDS Wave32 shuffles)
// =========================================================================

// DPP control constants (9-bit dpp_ctrl field).
const (
	DPPRowShl1 uint32 = 0x101
	DPPRowShl2 uint32 = 0x102
	DPPRowShl4 uint32 = 0x104
	DPPRowShl8 uint32 = 0x108
	DPPRowShr1 uint32 = 0x111
	DPPRowShr2 uint32 = 0x112
	DPPRowShr4 uint32 = 0x114
	DPPRowShr8 uint32 = 0x118
)

// DPPQuadPerm encodes quad_perm:[p0, p1, p2, p3] (each 0..3).
func DPPQuadPerm(p0, p1, p2, p3 uint32) uint32 {
	return (p0 & 3) | ((p1 & 3) << 2) | ((p2 & 3) << 4) | ((p3 & 3) << 6)
}

func (a *Asm) vop1DPP(op, vdst, vsrc0, dppCtrl uint32) {
	w0 := 0x7E0000FA | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9)
	w1 := 0xFF000000 | ((dppCtrl & 0x1FF) << 8) | (vsrc0 & 0xFF)
	a.emit(w0, w1)
}

func (a *Asm) vop2DPP(op, vdst, vsrc0, vsrc1, dppCtrl uint32) {
	w0 := ((op & 0x3F) << 25) | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | 0xFA
	w1 := 0xFF000000 | ((dppCtrl & 0x1FF) << 8) | (vsrc0 & 0xFF)
	a.emit(w0, w1)
}

func (a *Asm) VMovB32DPP(vdst, vsrc0, dppCtrl uint32) { a.vop1DPP(0x01, vdst, vsrc0, dppCtrl) }
func (a *Asm) VAddF32DPP(vdst, vsrc0, vsrc1, dppCtrl uint32) {
	a.vop2DPP(0x03, vdst, vsrc0, vsrc1, dppCtrl)
}
func (a *Asm) VMinNumF32DPP(vdst, vsrc0, vsrc1, dppCtrl uint32) {
	a.vop2DPP(0x15, vdst, vsrc0, vsrc1, dppCtrl)
}
func (a *Asm) VMaxNumF32DPP(vdst, vsrc0, vsrc1, dppCtrl uint32) {
	a.vop2DPP(0x16, vdst, vsrc0, vsrc1, dppCtrl)
}
func (a *Asm) VOrB32DPP(vdst, vsrc0, vsrc1, dppCtrl uint32) {
	a.vop2DPP(0x1C, vdst, vsrc0, vsrc1, dppCtrl)
}
func (a *Asm) VAddNcU32DPP(vdst, vsrc0, vsrc1, dppCtrl uint32) {
	a.vop2DPP(0x25, vdst, vsrc0, vsrc1, dppCtrl)
}

// =========================================================================
// VGLOBAL (RDNA4 96-bit Global Memory Load / Store / Atomic)
// Pass sbase = even SGPR pair (64-bit base + 32-bit vaddr offset), OR
//      sbase = VGlobalSAddrOff (0x7C) with 64-bit VGPR pair vaddr[0:1].
// =========================================================================

// AtomicOpts configures offset, return-old-value, and memory scope for VGLOBAL atomics.
type AtomicOpts struct {
	Off   int32
	Ret   bool
	Scope uint32
}

func (o AtomicOpts) th() uint32 {
	if o.Ret {
		return THAtomicReturn
	}
	return THDefault
}

type vglobalArgs struct {
	op    uint32
	vdst  uint32
	vaddr uint32
	vdata uint32
	sbase uint32
	off   int32
	th    uint32
	scope uint32
}

func (a *Asm) vglobalLoad(g vglobalArgs) {
	w0 := 0xEE000000 | ((g.op & 0xFF) << 14) | (g.sbase & 0x7F)
	w1 := (g.vdst & 0xFF) | ((g.th & 7) << 20) | ((g.scope & 3) << 18)
	w2 := ((uint32(g.off) & 0xFFFFFF) << 8) | (g.vaddr & 0xFF)
	a.emit(w0, w1, w2)
}

func (a *Asm) vglobalStore(g vglobalArgs) {
	w0 := 0xEE000000 | ((g.op & 0xFF) << 14) | (g.sbase & 0x7F)
	w1 := ((g.vdata & 0xFF) << 23) | ((g.th & 7) << 20) | ((g.scope & 3) << 18)
	w2 := ((uint32(g.off) & 0xFFFFFF) << 8) | (g.vaddr & 0xFF)
	a.emit(w0, w1, w2)
}

func (a *Asm) vglobalAtomic(g vglobalArgs) {
	w0 := 0xEE000000 | ((g.op & 0xFF) << 14) | (g.sbase & 0x7F)
	w1 := (g.vdst & 0xFF) | ((g.vdata & 0xFF) << 23) | ((g.th & 7) << 20) | ((g.scope & 3) << 18)
	w2 := ((uint32(g.off) & 0xFFFFFF) << 8) | (g.vaddr & 0xFF)
	a.emit(w0, w1, w2)
}

func (a *Asm) GlobalLoadU8(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x10, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadI8(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x11, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadU16(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x12, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadU16Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(vglobalArgs{op: 0x12, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: th, scope: scope})
}
func (a *Asm) GlobalLoadI16(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x13, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadB32(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x14, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadB32Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(vglobalArgs{op: 0x14, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: th, scope: scope})
}
func (a *Asm) GlobalLoadB64(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x15, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadB64Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(vglobalArgs{op: 0x15, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: th, scope: scope})
}
func (a *Asm) GlobalLoadB96(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x16, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadB128(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x17, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadB128Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(vglobalArgs{op: 0x17, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: th, scope: scope})
}

// Hardware-transposed global loads for WMMA fragments (gfx1201).
func (a *Asm) GlobalLoadTrB128(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x57, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalLoadTrB64(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(vglobalArgs{op: 0x58, vdst: vdst, vaddr: vaddr, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}

// VBUFFER (96-bit) buffer_load_* with offen=1 and soffset=null (0x7C) for hardware OOB zero-fill (gfx1201).
func (a *Asm) vbufferLoad(op uint32, vdst, vaddr, rsrc uint32, off int32) {
	w0 := 0xC405007C | ((op & 0x3) << 14)
	w1 := 0x40800000 | ((rsrc & 0x7F) << 9) | (vdst & 0xFF)
	w2 := ((uint32(off) & 0xFFFFFF) << 8) | (vaddr & 0xFF)
	a.emit(w0, w1, w2)
}
func (a *Asm) BufferLoadB32(vdst, vaddr, rsrc uint32, off int32) {
	a.vbufferLoad(0, vdst, vaddr, rsrc, off)
}
func (a *Asm) BufferLoadB64(vdst, vaddr, rsrc uint32, off int32) {
	a.vbufferLoad(1, vdst, vaddr, rsrc, off)
}
func (a *Asm) BufferLoadB128(vdst, vaddr, rsrc uint32, off int32) {
	a.vbufferLoad(3, vdst, vaddr, rsrc, off)
}

func (a *Asm) GlobalStoreB8(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(vglobalArgs{op: 0x18, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalStoreB16(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(vglobalArgs{op: 0x19, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalStoreB32(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(vglobalArgs{op: 0x1A, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalStoreB32Ex(vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	a.vglobalStore(vglobalArgs{op: 0x1A, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: th, scope: scope})
}
func (a *Asm) GlobalStoreB32NT(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(vglobalArgs{op: 0x1A, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: THStoreNT, scope: ScopeCU})
}
func (a *Asm) GlobalStoreB64(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(vglobalArgs{op: 0x1B, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalStoreB64Ex(vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	a.vglobalStore(vglobalArgs{op: 0x1B, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: th, scope: scope})
}
func (a *Asm) GlobalStoreB128(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(vglobalArgs{op: 0x1D, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: THDefault, scope: ScopeCU})
}
func (a *Asm) GlobalStoreB128Ex(vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	a.vglobalStore(vglobalArgs{op: 0x1D, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: th, scope: scope})
}
func (a *Asm) GlobalStoreB128NT(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(vglobalArgs{op: 0x1D, vaddr: vaddr, vdata: vdata, sbase: sbase, off: off, th: THStoreNT, scope: ScopeCU})
}

// VGLOBAL Atomics
func (a *Asm) GlobalAtomicSwapB32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x33, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicCmpSwapB32(vdst, vaddr, vdataPair, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x34, vdst: vdst, vaddr: vaddr, vdata: vdataPair, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicAddU32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x35, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicSubU32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x36, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicMinU32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x39, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicMaxI32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x3A, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicMaxU32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x3B, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicAndB32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x3C, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicOrB32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x3D, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}
func (a *Asm) GlobalAtomicAddF32(vdst, vaddr, vdata, sbase uint32, opt AtomicOpts) {
	a.vglobalAtomic(vglobalArgs{op: 0x56, vdst: vdst, vaddr: vaddr, vdata: vdata, sbase: sbase, off: opt.Off, th: opt.th(), scope: opt.Scope})
}

// =========================================================================
// DS / LDS (64-bit instructions with 16-bit unsigned byte offset)
// =========================================================================

func (a *Asm) ds(op8, vdst, vaddr, vdata0, vdata1 uint32, off uint16) {
	w0 := 0xD8000000 | ((op8 & 0xFF) << 18) | uint32(off)
	w1 := ((vdst & 0xFF) << 24) | ((vdata1 & 0xFF) << 16) | ((vdata0 & 0xFF) << 8) | (vaddr & 0xFF)
	a.emit(w0, w1)
}

func (a *Asm) DSAddU32(vaddr, vdata uint32, off uint16) { a.ds(0x00, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSAddRtnU32(vdst, vaddr, vdata uint32, off uint16) {
	a.ds(0x20, vdst, vaddr, vdata, 0, off)
}
func (a *Asm) DSMinU32(vaddr, vdata uint32, off uint16)    { a.ds(0x07, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSMaxU32(vaddr, vdata uint32, off uint16)    { a.ds(0x08, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSOrB32(vaddr, vdata uint32, off uint16)     { a.ds(0x0A, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSStoreB32(vaddr, vdata uint32, off uint16)  { a.ds(0x0D, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSStoreB8(vaddr, vdata uint32, off uint16)   { a.ds(0x1E, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSStoreB16(vaddr, vdata uint32, off uint16)  { a.ds(0x1F, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSStoreB64(vaddr, vdata uint32, off uint16)  { a.ds(0x4D, 0, vaddr, vdata, 0, off) }
func (a *Asm) DSStoreB128(vaddr, vdata uint32, off uint16) { a.ds(0xDF, 0, vaddr, vdata, 0, off) }

func (a *Asm) DSLoadB32(vdst, vaddr uint32, off uint16)  { a.ds(0x36, vdst, vaddr, 0, 0, off) }
func (a *Asm) DSLoadI8(vdst, vaddr uint32, off uint16)   { a.ds(0x39, vdst, vaddr, 0, 0, off) }
func (a *Asm) DSLoadU8(vdst, vaddr uint32, off uint16)   { a.ds(0x3A, vdst, vaddr, 0, 0, off) }
func (a *Asm) DSLoadI16(vdst, vaddr uint32, off uint16)  { a.ds(0x3B, vdst, vaddr, 0, 0, off) }
func (a *Asm) DSLoadU16(vdst, vaddr uint32, off uint16)  { a.ds(0x3C, vdst, vaddr, 0, 0, off) }
func (a *Asm) DSLoadB64(vdst, vaddr uint32, off uint16)  { a.ds(0x76, vdst, vaddr, 0, 0, off) }
func (a *Asm) DSLoadB128(vdst, vaddr uint32, off uint16) { a.ds(0xFF, vdst, vaddr, 0, 0, off) }

// 2-address LDS ops (gfx1201). off0/off1 are scaled by element size (B32: 4B, Stride64 B32: 256B, B64: 8B, Stride64 B64: 512B).
func (a *Asm) DSLoad2AddrB32(vdst, vaddr uint32, off0, off1 uint8) {
	a.ds(0x37, vdst, vaddr, 0, 0, uint16(off0)|(uint16(off1)<<8))
}
func (a *Asm) DSLoad2AddrStride64B32(vdst, vaddr uint32, off0, off1 uint8) {
	a.ds(0x38, vdst, vaddr, 0, 0, uint16(off0)|(uint16(off1)<<8))
}
func (a *Asm) DSLoad2AddrB64(vdst, vaddr uint32, off0, off1 uint8) {
	a.ds(0x77, vdst, vaddr, 0, 0, uint16(off0)|(uint16(off1)<<8))
}
func (a *Asm) DSLoad2AddrStride64B64(vdst, vaddr uint32, off0, off1 uint8) {
	a.ds(0x78, vdst, vaddr, 0, 0, uint16(off0)|(uint16(off1)<<8))
}
func (a *Asm) DSStore2AddrB32(vaddr, vdata0, vdata1 uint32, off0, off1 uint8) {
	a.ds(0x0E, 0, vaddr, vdata0, vdata1, uint16(off0)|(uint16(off1)<<8))
}
func (a *Asm) DSStore2AddrStride64B32(vaddr, vdata0, vdata1 uint32, off0, off1 uint8) {
	a.ds(0x0F, 0, vaddr, vdata0, vdata1, uint16(off0)|(uint16(off1)<<8))
}
func (a *Asm) DSStore2AddrB64(vaddr, vdata0, vdata1 uint32, off0, off1 uint8) {
	a.ds(0x4E, 0, vaddr, vdata0, vdata1, uint16(off0)|(uint16(off1)<<8))
}
func (a *Asm) DSStore2AddrStride64B64(vaddr, vdata0, vdata1 uint32, off0, off1 uint8) {
	a.ds(0x4F, 0, vaddr, vdata0, vdata1, uint16(off0)|(uint16(off1)<<8))
}

func (a *Asm) DSBpermuteB32(vdst, vaddr, vdata uint32) { a.ds(0xB3, vdst, vaddr, vdata, 0, 0) }
func (a *Asm) DSSwizzleB32(vdst, vaddr uint32, swizzleMask uint16) {
	a.ds(0x35, vdst, vaddr, 0, 0, swizzleMask)
}
