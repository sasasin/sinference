package ir

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

// Compile lowers the structured SSA IR in Builder directly into an RDNA4 (gfx1201)
// KernelSpec ready for rdna4.BuildHSACO / BuildMultiHSACO.
func (b *Builder) Compile() (rdna4.KernelSpec, error) {
	if err := b.Verify(); err != nil {
		return rdna4.KernelSpec{}, err
	}
	c := &compiler{
		b:          b,
		a:          rdna4.NewAsm(),
		vReg:       make([]int, len(b.vals)),
		sReg:       make([]int, len(b.vals)),
		argSReg:    make([]int, len(b.vals)),
		localAlias: make([]int, len(b.vals)),
		localReg:   make([]int, len(b.locals)),
	}
	for i := range c.vReg {
		c.vReg[i] = -1
		c.sReg[i] = -1
		c.argSReg[i] = -1
		c.localAlias[i] = -1
	}
	for i := range c.localReg {
		c.localReg[i] = -1
	}

	if err := c.allocateRegisters(); err != nil {
		return rdna4.KernelSpec{}, err
	}
	if err := c.emitKernel(); err != nil {
		return rdna4.KernelSpec{}, err
	}
	code, err := c.a.Finalize()
	if err != nil {
		return rdna4.KernelSpec{}, err
	}

	vgpr := uint32(c.maxVGPR + 1)
	if vgpr < 8 {
		vgpr = 8
	}
	vgpr = (vgpr + 7) &^ 7

	sgpr := uint32(c.maxSGPR + 1)
	if sgpr < 16 {
		sgpr = 16
	}
	sgpr = (sgpr + 7) &^ 7

	// In CU mode (WGPModeZero=true, 2 SIMDs/CU, 1536 VGPRs/SIMD on gfx1201), a single workgroup
	// needs ceil(waves/2) * vgpr VGPRs per SIMD. If that exceeds 1536 (e.g. localX=512 with >192 VGPRs),
	// CU scheduling deadlocks permanently; automatically switch to WGP mode (4 SIMDs/WGP).
	wgpModeZero := b.WGPModeZero
	waves := (b.LocalX + 31) / 32
	if wgpModeZero && ((waves+1)/2)*vgpr > 1536 {
		wgpModeZero = false
	}

	var directN uint32
	if b.DirectUserSGPR {
		directN = b.KernargSize / 4
		if sgpr < directN {
			sgpr = (directN + 7) &^ 7
		}
	}

	spec := rdna4.KernelSpec{
		Name:           b.Name,
		VGPRCount:      vgpr,
		SGPRCount:      sgpr,
		LDSBytes:       b.ldsBytes,
		KernargSize:    b.KernargSize,
		MaxWGSize:      b.LocalX,
		EnableWGIdY:    b.EnableWGIdY,
		EnableWGIdZ:    b.EnableWGIdZ,
		WGPModeZero:    wgpModeZero,
		DirectUserSGPR: directN,
		Code:           code,
		KernargFields:  b.collectKernargFields(),
	}
	if err := rdna4.ValidateKernelSpec(spec); err != nil {
		return rdna4.KernelSpec{}, err
	}
	return spec, nil
}

type liveRange struct {
	id    int // >0 for Val, <0 for -(LocalID+1)
	width int
	isS   bool // true for TBool (SGPR)
	start int
	end   int
}

type cfFrame struct {
	execSaveSGPR uint32
	isLoop       bool
	breakSGPR    uint32
	contSGPR     uint32
	loopExitLbl  string
	loopStepLbl  string
}

type argLoadEntry struct {
	off  uint32
	is64 bool
	sreg uint32
}

type compiler struct {
	b          *Builder
	a          *rdna4.Asm
	vReg       []int // Val -> base VGPR (or -1)
	sReg       []int // Val -> SGPR (for TBool, or -1)
	argSReg    []int // Val -> prologue-cached SGPR for OpArgLoad (or -1)
	localAlias []int // Val -> LocalID when coalesced directly into localReg (or -1)
	localReg   []int // LocalID -> base VGPR (or SGPR if TBool)
	argLoads   []argLoadEntry
	wgSBase    uint32 // base SGPR for wgIdX/Y/Z (2 in standard mode, KernargSize/4 in DirectUserSGPR mode)

	hasWMMA    bool   // true if kernel uses WMMALoad/Store (caches laneIdx & halfK in prologue)
	wmmaLaneV  uint32 // cached v0 & 15
	wmmaHalfKV uint32 // cached ((v0 >> 4) & 1) << 3

	vtBase  uint32 // start of compiler scratch VGPRs
	stBase  uint32 // start of compiler scratch SGPRs (8 regs: st0..st7)
	cfSBase uint32 // start of control-flow SGPR stack
	cfSTop  uint32
	maxVGPR int
	maxSGPR int

	cfStack []cfFrame
	lblSeq  int

	// Deferred waitcnt tracking (FIFO hardware counters for loadcnt and dscnt).
	loadSeq            uint64
	loadWaitedSeq      uint64
	dsSeq              uint64
	dsWaitedSeq        uint64
	pendingScopedStore bool
	vgprLoadSeq        [256]uint64
	vgprDSSeq          [256]uint64
}

func (c *compiler) flushScopedStore() {
	if c.pendingScopedStore {
		c.a.SWaitStoreCnt(0)
		c.pendingScopedStore = false
	}
}

func (c *compiler) markLoadDst(base, width uint32) {
	c.loadSeq++
	for i := range width {
		if base+i < 256 {
			c.vgprLoadSeq[base+i] = c.loadSeq
		}
	}
}

func (c *compiler) markDSDst(base, width uint32) {
	c.dsSeq++
	for i := range width {
		if base+i < 256 {
			c.vgprDSSeq[base+i] = c.dsSeq
		}
	}
}

func (c *compiler) recordDSOp() {
	c.dsSeq++
}

func (c *compiler) waitVGPRRange(base, width uint32) {
	var needLoad, needDS uint64
	for i := range width {
		r := base + i
		if r >= 256 {
			continue
		}
		if s := c.vgprLoadSeq[r]; s > needLoad {
			needLoad = s
		}
		if s := c.vgprDSSeq[r]; s > needDS {
			needDS = s
		}
	}
	if needLoad > c.loadWaitedSeq {
		rem := c.loadSeq - needLoad
		if rem > 62 {
			rem = 0
		}
		c.a.SWaitLoadCnt(uint16(rem))
		c.loadWaitedSeq = c.loadSeq - rem
	}
	if needDS > c.dsWaitedSeq {
		rem := c.dsSeq - needDS
		if rem > 62 {
			rem = 0
		}
		c.a.SWaitDSCnt(uint16(rem))
		c.dsWaitedSeq = c.dsSeq - rem
	}
}

func (c *compiler) flushLoadWait() {
	if c.loadSeq > c.loadWaitedSeq {
		c.a.SWaitLoadCnt(0)
		c.loadWaitedSeq = c.loadSeq
	}
}

func (c *compiler) flushDSWait() {
	if c.dsSeq > c.dsWaitedSeq {
		c.a.SWaitDSCnt(0)
		c.dsWaitedSeq = c.dsSeq
	}
}

func (c *compiler) flushAllWaits() {
	c.flushLoadWait()
	c.flushDSWait()
}

func (c *compiler) waitBeforeInst(in *Inst) {
	// Wait for all source VGPR operands to be ready (RAW hazard).
	for _, arg := range in.Args {
		if arg != 0 && c.vReg[arg] >= 0 {
			c.waitVGPRRange(uint32(c.vReg[arg]), uint32(c.b.vals[arg].typ.VGPRWidth()))
		}
	}
	if in.Op == OpLocalLoad && c.b.locals[in.LocalID] != TBool {
		c.waitVGPRRange(uint32(c.localReg[in.LocalID]), uint32(c.b.locals[in.LocalID].VGPRWidth()))
	}
	// Wait for destination VGPRs to avoid WAW hazard with an older in-flight load.
	if in.Dst != 0 && c.vReg[in.Dst] >= 0 {
		c.waitVGPRRange(uint32(c.vReg[in.Dst]), uint32(c.b.vals[in.Dst].typ.VGPRWidth()))
	}
	if in.Op == OpLocalStore && c.b.locals[in.LocalID] != TBool {
		c.waitVGPRRange(uint32(c.localReg[in.LocalID]), uint32(c.b.locals[in.LocalID].VGPRWidth()))
	}
	// Flush before control-flow changes, atomics, or DS-using subgroup ops.
	switch in.Op {
	case OpIf, OpLoop, OpBreak, OpContinue, OpReturn, OpGlobalAtomic, OpSharedAtomic:
		c.flushAllWaits()
	case OpSubgroupFAdd, OpSubgroupFMax, OpSubgroupUAdd, OpSubgroupUMin,
		OpSubgroupShuffle, OpSubgroupShuffleXor, OpSubgroupExclusiveAddU32, OpSubgroupInclusiveAddF32:
		c.flushDSWait()
	}
}

func (c *compiler) nextLabel(prefix string) string {
	c.lblSeq++
	return fmt.Sprintf(".L%s_%d", prefix, c.lblSeq)
}

func (c *compiler) useV(r uint32) uint32 {
	if int(r) > c.maxVGPR {
		c.maxVGPR = int(r)
	}
	return r
}

func (c *compiler) useS(r uint32) uint32 {
	if r < 106 && int(r) > c.maxSGPR {
		c.maxSGPR = int(r)
	}
	return r
}

func (c *compiler) vt(i uint32) uint32 { return c.useV(c.vtBase + i) }
func (c *compiler) st(i uint32) uint32 { return c.useS(c.stBase + i) }

func (c *compiler) pushCFSGPR() uint32 {
	r := c.cfSTop
	c.cfSTop++
	if r >= 104 {
		panic("rdna4/ir: SGPR overflow in control-flow stack")
	}
	return c.useS(r)
}

func (c *compiler) popCFSGPR() { c.cfSTop-- }

func (c *compiler) emitKernel() error {
	a := c.a
	// Hardware workgroup IDs on gfx1201: ttmp9 -> wgSBase (wgIdX), ttmp7 -> wgSBase+1 (wgIdY), wgSBase+2 (wgIdZ)
	if c.b.DirectUserSGPR && c.b.KernargSize >= 4 {
		c.useS(c.b.KernargSize/4 - 1)
	}
	a.SMovB32(c.wgSBase, rdna4.RegTTmp9)
	c.useS(c.wgSBase)
	if c.b.EnableWGIdY {
		if c.b.EnableWGIdZ {
			a.SAndB32Lit(c.wgSBase+1, rdna4.RegTTmp7, 0xFFFF)
			a.SLshrB32(c.wgSBase+2, rdna4.RegTTmp7, rdna4.SImm(16))
			c.useS(c.wgSBase + 2)
		} else {
			a.SMovB32(c.wgSBase+1, rdna4.RegTTmp7)
			c.useS(c.wgSBase + 1)
		}
	}
	if len(c.argLoads) > 0 {
		for _, al := range c.argLoads {
			if al.is64 {
				a.SLoadB64(al.sreg, 0, al.off)
				c.useS(al.sreg + 1)
			} else {
				a.SLoadB32(al.sreg, 0, al.off)
				c.useS(al.sreg)
			}
		}
		a.SWaitKMCnt(0)
	}
	if c.hasWMMA {
		a.VAndB32(c.wmmaLaneV, rdna4.SImm(15), 0)
		a.VLshrrevB32(c.wmmaHalfKV, rdna4.SImm(4), 0)
		a.VAndB32(c.wmmaHalfKV, rdna4.SImm(1), c.wmmaHalfKV)
		a.VLshlrevB32(c.wmmaHalfKV, rdna4.SImm(3), c.wmmaHalfKV)
		c.useV(c.wmmaHalfKV)
	}

	if err := c.emitBlock(c.b.root); err != nil {
		return err
	}
	c.flushAllWaits()
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	return nil
}

// valV returns a VGPR holding v. If v is a rematerialized OpConst or SGPR-cached OpArgLoad,
// it materializes v into scratch slot (14..21) on demand so constants/kernargs cost 0 persistent VGPRs.
func (c *compiler) valV(v Val, scratchSlot uint32) uint32 {
	if r := c.vReg[v]; r >= 0 {
		return uint32(r)
	}
	if sr := c.argSReg[v]; sr >= 0 {
		dst := c.vt(scratchSlot)
		c.a.VMovB32(dst, uint32(sr))
		if c.b.vals[v].typ.VGPRWidth() == 2 {
			c.useV(dst + 1)
			c.a.VMovB32(dst+1, uint32(sr+1))
		}
		return dst
	}
	if c.b.vals[v].isConst {
		dst := c.vt(scratchSlot)
		bits := c.b.vals[v].constBits
		c.emitMovLitV(dst, uint32(bits))
		if c.b.vals[v].typ.VGPRWidth() == 2 {
			c.useV(dst + 1)
			c.emitMovLitV(dst+1, uint32(bits>>32))
		}
		return dst
	}
	panic(fmt.Sprintf("rdna4/ir: Val %d has no VGPR/SGPR/Const", v))
}

func (c *compiler) vr(v Val) uint32 {
	if r := c.vReg[v]; r >= 0 {
		return uint32(r)
	}
	panic(fmt.Sprintf("rdna4/ir: dst Val %d has no VGPR", v))
}

func (c *compiler) sr(v Val) uint32 {
	r := c.sReg[v]
	if r < 0 {
		panic(fmt.Sprintf("rdna4/ir: Val %d has no SGPR", v))
	}
	return uint32(r)
}

func (c *compiler) emitMovLitV(dst, val uint32) {
	switch {
	case val <= 64:
		c.a.VMovB32(dst, rdna4.SImm(val))
	case int32(val) >= -16 && int32(val) <= -1:
		c.a.VMovB32(dst, rdna4.SNeg(int32(val)))
	default:
		c.a.VMovB32Lit(dst, val)
	}
}

// tryInlineOnly returns (encodedSrc, true) if 32-bit Val v is an RDNA4 inline constant
// (consumes ZERO Constant Bus slots, legal in any VOP1/VOP2/VOP3/VOPC operand).
func (c *compiler) tryInlineOnly(v Val) (uint32, bool) {
	info := c.b.vals[v]
	if !info.isConst {
		return 0, false
	}
	b := uint32(info.constBits)
	if info.typ == TF32 {
		switch b {
		case 0x00000000:
			return rdna4.SImm(0), true
		case 0x3F000000:
			return rdna4.SFltPos05, true
		case 0xBF000000:
			return rdna4.SFltNeg05, true
		case 0x3F800000:
			return rdna4.SFltPos1, true
		case 0xBF800000:
			return rdna4.SFltNeg1, true
		case 0x40000000:
			return rdna4.SFltPos2, true
		case 0xC0000000:
			return rdna4.SFltNeg2, true
		case 0x40800000:
			return rdna4.SFltPos4, true
		case 0xC0800000:
			return rdna4.SFltNeg4, true
		}
		return 0, false
	}
	if b <= 64 {
		return rdna4.SImm(b), true
	}
	if int32(b) >= -16 && int32(b) <= -1 {
		return rdna4.SNeg(int32(b)), true
	}
	return 0, false
}

// tryInlineOrSGPR returns (encodedSrc0, true) if 32-bit Val v can be encoded directly as
// an inline constant or prologue SGPR without materializing into a VGPR.
func (c *compiler) tryInlineOrSGPR(v Val) (uint32, bool) {
	if sr := c.argSReg[v]; sr >= 0 {
		return uint32(sr), true
	}
	return c.tryInlineOnly(v)
}

func (c *compiler) tryConst32(v Val) (uint32, bool) {
	info := c.b.vals[v]
	if !info.isConst || info.typ.VGPRWidth() != 1 {
		return 0, false
	}
	return uint32(info.constBits), true
}

func (c *compiler) valSrc0(v Val, scratchSlot uint32) uint32 {
	if enc, ok := c.tryInlineOrSGPR(v); ok {
		return enc
	}
	return rdna4.VReg(c.valV(v, scratchSlot))
}

func (c *compiler) valInlineOrV(v Val, scratchSlot uint32) uint32 {
	if enc, ok := c.tryInlineOnly(v); ok {
		return enc
	}
	return rdna4.VReg(c.valV(v, scratchSlot))
}

// emitCommVOP2 emits a commutative 32-bit VOP2 instruction, encoding an inline constant,
// SGPR, or 32-bit literal directly into src0 whenever possible.
func (c *compiler) emitCommVOP2(dst uint32, a, b Val, vop2fn func(vdst, src0, vsrc1 uint32), litfn func(vdst, lit, vsrc1 uint32)) {
	if enc, ok := c.tryInlineOrSGPR(a); ok {
		vop2fn(dst, enc, c.valV(b, 0))
		return
	}
	if enc, ok := c.tryInlineOrSGPR(b); ok {
		vop2fn(dst, enc, c.valV(a, 0))
		return
	}
	if litfn != nil {
		if lit, ok := c.tryConst32(a); ok {
			litfn(dst, lit, c.valV(b, 0))
			return
		}
		if lit, ok := c.tryConst32(b); ok {
			litfn(dst, lit, c.valV(a, 0))
			return
		}
	}
	vop2fn(dst, rdna4.VReg(c.valV(a, 0)), c.valV(b, 2))
}

func (c *compiler) emitCopyVal(dstBase, srcBase uint32, t Type) {
	w := t.VGPRWidth()
	for i := range w {
		if dstBase+uint32(i) != srcBase+uint32(i) {
			c.a.VMovB32(dstBase+uint32(i), rdna4.VReg(srcBase+uint32(i)))
		}
	}
}

func (c *compiler) emitBlock(insts []Inst) error {
	for i := range insts {
		if err := c.emitInst(&insts[i]); err != nil {
			return err
		}
	}
	return nil
}

func memFlagsToTHScope(f MemFlags, isStore bool) (uint32, uint32) {
	th := rdna4.THDefault
	if (f & MemNT) != 0 {
		if isStore {
			th = rdna4.THStoreNT
		} else {
			th = rdna4.THLoadNT
		}
	}
	scope := rdna4.ScopeCU
	if (f & MemSystemScope) != 0 {
		scope = rdna4.ScopeSYS
	} else if (f & MemDeviceScope) != 0 {
		scope = rdna4.ScopeDEV
	}
	return th, scope
}
