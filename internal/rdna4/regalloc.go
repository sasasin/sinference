package rdna4

import "fmt"

// RegPool is an optional lightweight allocator for general-purpose kernels.
// Hotspot kernels can ignore RegPool and pin exact SGPR/VGPR indices directly.
type RegPool struct {
	nextS uint32
	nextV uint32
	maxS  uint32
	maxV  uint32
}

// NewRegPool initializes a register pool reserving s[0:startS-1] and v[0:startV-1].
// Typical defaults: startS=2 (s[0:1] = kernarg ptr), startV=1 (v0 = workitem_id_x).
func NewRegPool(startS, startV uint32) *RegPool {
	return &RegPool{
		nextS: startS,
		nextV: startV,
		maxS:  startS,
		maxV:  startV,
	}
}

func (p *RegPool) AllocS(n uint32) uint32 {
	align := uint32(1)
	if n >= 4 {
		align = 4
	} else if n == 2 {
		align = 2
	}
	base := (p.nextS + align - 1) &^ (align - 1)
	if base+n > 106 {
		panic(fmt.Sprintf("rdna4.RegPool: SGPR overflow (%d+%d > 106)", base, n))
	}
	p.nextS = base + n
	if p.nextS > p.maxS {
		p.maxS = p.nextS
	}
	return base
}

func (p *RegPool) AllocV(n uint32) uint32 {
	base := p.nextV
	if base+n > 256 {
		panic(fmt.Sprintf("rdna4.RegPool: VGPR overflow (%d+%d > 256)", base, n))
	}
	p.nextV = base + n
	if p.nextV > p.maxV {
		p.maxV = p.nextV
	}
	return base
}

func (p *RegPool) AllocVAligned(n, align uint32) uint32 {
	base := (p.nextV + align - 1) &^ (align - 1)
	if base+n > 256 {
		panic(fmt.Sprintf("rdna4.RegPool: VGPR overflow (%d+%d > 256)", base, n))
	}
	p.nextV = base + n
	if p.nextV > p.maxV {
		p.maxV = p.nextV
	}
	return base
}

// SGPRCount returns the hardware SGPR count needed (rounded up to 8, min 16).
func (p *RegPool) SGPRCount() uint32 {
	c := (p.maxS + 7) &^ 7
	if c < 16 {
		return 16
	}
	return c
}

// VGPRCount returns the hardware VGPR count needed (rounded up to 8, min 8).
func (p *RegPool) VGPRCount() uint32 {
	c := (p.maxV + 7) &^ 7
	if c < 8 {
		return 8
	}
	return c
}

// KernargField tracks a single field inside a C-layout kernarg struct.
type KernargField struct {
	Offset uint32
	Size   uint32 // 4 or 8
	Kind   uint8  // optional: 0=unspecified, 1=U64, 2=U32, 3=F32, 4=S32
}

// KernargLayout builds deterministic C-aligned offsets matching Go structs passed
// as kernarg buffers, eliminating manual offset mismatches between Go and ISA.
type KernargLayout struct {
	off uint32
}

func (k *KernargLayout) AddU64() KernargField {
	k.off = (k.off + 7) &^ 7
	f := KernargField{Offset: k.off, Size: 8, Kind: 1}
	k.off += 8
	return f
}

func (k *KernargLayout) AddU32() KernargField {
	k.off = (k.off + 3) &^ 3
	f := KernargField{Offset: k.off, Size: 4, Kind: 2}
	k.off += 4
	return f
}

func (k *KernargLayout) AddF32() KernargField {
	k.off = (k.off + 3) &^ 3
	f := KernargField{Offset: k.off, Size: 4, Kind: 3}
	k.off += 4
	return f
}

// Size returns the 8-byte aligned total kernarg struct size.
func (k *KernargLayout) Size() uint32 {
	if k.off == 0 {
		return 8
	}
	return (k.off + 7) &^ 7
}

// EmitWave32ReduceSumF32 reduces vVal across all 32 lanes of a Wave32 using
// zero-LDS hardware DPP + v_permlanex16_b32. On return, every lane holds the
// full wave sum in vVal (clobbers vTmp).
func EmitWave32ReduceSumF32(a *Asm, vVal, vTmp uint32) {
	// Butterfly within each 16-lane half via DPP (quad + row_shr/row_shl, or
	// simple quad_perm + row_shr:4 + row_shr:8 + permlanex16 broadcast).
	// Butterfly ensures every lane gets the exact same sum!
	a.VMovB32DPP(vTmp, vVal, DPPQuadPerm(1, 0, 3, 2))
	a.VAddF32(vVal, VReg(vVal), vTmp)
	a.VMovB32DPP(vTmp, vVal, DPPQuadPerm(2, 3, 0, 1))
	a.VAddF32(vVal, VReg(vVal), vTmp)
	// Swap 4-lane halves within 8-lane groups (swizzle XOR 4 = 0x101F)
	a.DSSwizzleB32(vTmp, vVal, 0x101F)
	a.SWaitDSCnt(0)
	a.VAddF32(vVal, VReg(vVal), vTmp)
	// Swap 8-lane halves within 16-lane groups (swizzle XOR 8 = 0x201F)
	a.DSSwizzleB32(vTmp, vVal, 0x201F)
	a.SWaitDSCnt(0)
	a.VAddF32(vVal, VReg(vVal), vTmp)
	// Swap 16-lane halves across the 32-lane wave (v_permlanex16_b32 with identity lane map)
	a.VPermLaneX16B32(vTmp, vVal, SImm(0), SImm(0))
	a.VAddF32(vVal, VReg(vVal), vTmp)
}

// EmitWave32ReduceMaxF32 reduces vVal (max) across all 32 lanes of a Wave32.
// On return, every lane holds the full wave maximum in vVal (clobbers vTmp).
func EmitWave32ReduceMaxF32(a *Asm, vVal, vTmp uint32) {
	a.VMovB32DPP(vTmp, vVal, DPPQuadPerm(1, 0, 3, 2))
	a.VMaxNumF32(vVal, VReg(vVal), vTmp)
	a.VMovB32DPP(vTmp, vVal, DPPQuadPerm(2, 3, 0, 1))
	a.VMaxNumF32(vVal, VReg(vVal), vTmp)
	a.DSSwizzleB32(vTmp, vVal, 0x101F)
	a.SWaitDSCnt(0)
	a.VMaxNumF32(vVal, VReg(vVal), vTmp)
	a.DSSwizzleB32(vTmp, vVal, 0x201F)
	a.SWaitDSCnt(0)
	a.VMaxNumF32(vVal, VReg(vVal), vTmp)
	a.VPermLaneX16B32(vTmp, vVal, SImm(0), SImm(0))
	a.VMaxNumF32(vVal, VReg(vVal), vTmp)
}
