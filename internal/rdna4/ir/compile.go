package ir

import (
	"fmt"
	"math"

	"github.com/sasasin/sinference/internal/rdna4"
)

// Compile lowers the structured SSA IR in Builder directly into an RDNA4 (gfx1201)
// KernelSpec ready for rdna4.BuildHSACO / BuildMultiHSACO.
func (b *Builder) Compile() (rdna4.KernelSpec, error) {
	if err := b.Verify(); err != nil {
		return rdna4.KernelSpec{}, err
	}
	c := &compiler{
		b:        b,
		a:        rdna4.NewAsm(),
		vReg:     make([]int, len(b.vals)),
		sReg:     make([]int, len(b.vals)),
		argSReg:  make([]int, len(b.vals)),
		localReg: make([]int, len(b.locals)),
	}
	for i := range c.vReg {
		c.vReg[i] = -1
		c.sReg[i] = -1
		c.argSReg[i] = -1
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

	spec := rdna4.KernelSpec{
		Name:          b.Name,
		VGPRCount:     vgpr,
		SGPRCount:     sgpr,
		LDSBytes:      b.ldsBytes,
		KernargSize:   b.KernargSize,
		MaxWGSize:     b.LocalX,
		EnableWGIdY:   b.EnableWGIdY,
		EnableWGIdZ:   b.EnableWGIdZ,
		WGPModeZero:   wgpModeZero,
		Code:          code,
		KernargFields: b.collectKernargFields(),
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
	b        *Builder
	a        *rdna4.Asm
	vReg     []int // Val -> base VGPR (or -1)
	sReg     []int // Val(TBool) -> SGPR (or -1)
	argSReg  []int // Val(OpArgLoad) -> prologue SGPR (or -1)
	argLoads []argLoadEntry
	localReg []int // LocalID -> base VGPR (or SGPR if TBool)

	vtBase  uint32 // start of compiler scratch VGPRs (12 regs: vt0..vt11)
	stBase  uint32 // start of compiler scratch SGPRs (8 regs: st0..st7)
	cfSBase uint32 // start of control-flow SGPR stack
	cfSTop  uint32
	maxVGPR int
	maxSGPR int

	cfStack []cfFrame
	lblSeq  int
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

// =========================================================================
// Liveness Analysis & Linear-Scan Register Allocation
// =========================================================================

func (c *compiler) allocateRegisters() error {
	nVals := len(c.b.vals)
	nLocals := len(c.b.locals)

	valStart := make([]int, nVals)
	valEnd := make([]int, nVals)
	for i := range valStart {
		valStart[i] = -1
		valEnd[i] = -1
	}
	locStart := make([]int, nLocals)
	locEnd := make([]int, nLocals)
	for i := range locStart {
		locStart[i] = -1
		locEnd[i] = -1
	}

	pos := 0
	var walk func(insts []Inst) (int, int)
	walk = func(insts []Inst) (int, int) {
		first := pos
		for i := range insts {
			in := &insts[i]
			p := pos
			pos++
			if in.Dst != 0 && valStart[in.Dst] < 0 {
				valStart[in.Dst] = p
				valEnd[in.Dst] = p
			}
			for _, arg := range in.Args {
				if arg != 0 && p > valEnd[arg] {
					valEnd[arg] = p
				}
			}
			if in.Op == OpLocalLoad || in.Op == OpLocalStore {
				lid := int(in.LocalID)
				if locStart[lid] < 0 {
					locStart[lid] = p
				}
				if p > locEnd[lid] {
					locEnd[lid] = p
				}
			}
			switch in.Op {
			case OpIf:
				walk(in.Then)
				walk(in.Else)
			case OpLoop:
				loopStart := p
				walk(in.Cond)
				if in.CondVal != 0 && pos > valEnd[in.CondVal] {
					valEnd[in.CondVal] = pos
				}
				walk(in.Body)
				walk(in.Step)
				loopEnd := pos
				// Any value or local defined before loopStart and used inside [loopStart, loopEnd]
				// must stay live across the entire loop!
				for v := 1; v < nVals; v++ {
					if valStart[v] >= 0 && valStart[v] < loopStart && valEnd[v] >= loopStart && valEnd[v] < loopEnd {
						valEnd[v] = loopEnd
					}
				}
				for l := 0; l < nLocals; l++ {
					if locStart[l] >= 0 && locStart[l] < loopStart && locEnd[l] >= loopStart && locEnd[l] < loopEnd {
						locEnd[l] = loopEnd
					}
				}
			}
		}
		return first, pos
	}
	walk(c.b.root)

	// Assign persistent prologue SGPRs (starting at s6) for all unique OpArgLoad offsets
	// so kernarg pointers & scalars consume ZERO VGPRs!
	nextArgS := uint32(6)
	argMap := make(map[uint64]uint32) // key = (off<<1) | is64
	for v := 1; v < nVals; v++ {
		if !c.b.vals[v].isArg || valStart[v] < 0 {
			continue
		}
		is64 := c.b.vals[v].typ == TU64 || c.b.vals[v].typ == TF64
		key := uint64(c.b.vals[v].argOff)<<1 | map[bool]uint64{false: 0, true: 1}[is64]
		if sr, ok := argMap[key]; ok {
			c.argSReg[v] = int(sr)
			continue
		}
		width := uint32(1)
		if is64 {
			width = 2
			nextArgS = (nextArgS + 1) &^ 1 // 2-aligned for s_load_b64 & VGLOBAL sbase!
		}
		if nextArgS+width <= 42 {
			sr := nextArgS
			nextArgS += width
			argMap[key] = sr
			c.argSReg[v] = int(sr)
			c.argLoads = append(c.argLoads, argLoadEntry{off: c.b.vals[v].argOff, is64: is64, sreg: sr})
		}
	}

	// Build VGPR and SGPR live intervals (skip rematerialized OpConst & SGPR-cached OpArgLoad!)
	var vRanges, sRanges []liveRange
	for v := 1; v < nVals; v++ {
		if valStart[v] < 0 {
			continue
		}
		t := c.b.vals[v].typ
		if t == TVoid {
			continue
		}
		if t == TBool {
			sRanges = append(sRanges, liveRange{id: v, width: 1, isS: true, start: valStart[v], end: valEnd[v]})
		} else if c.b.vals[v].isConst || c.argSReg[v] >= 0 {
			continue // rematerialized on demand -> 0 persistent VGPRs!
		} else {
			vRanges = append(vRanges, liveRange{id: v, width: t.VGPRWidth(), start: valStart[v], end: valEnd[v]})
		}
	}
	for l := 0; l < nLocals; l++ {
		if locStart[l] < 0 {
			continue
		}
		t := c.b.locals[l]
		if t == TBool {
			sRanges = append(sRanges, liveRange{id: -(l + 1), width: 1, isS: true, start: locStart[l], end: locEnd[l]})
		} else {
			vRanges = append(vRanges, liveRange{id: -(l + 1), width: t.VGPRWidth(), start: locStart[l], end: locEnd[l]})
		}
	}

	// Linear-scan allocator helper (first-fit contiguous block with free-list expiration)
	allocLinear := func(ranges []liveRange, startReg, limitReg int) (int, error) {
		// Sort by start ascending (insertion sort is plenty fast & zero imports)
		for i := 1; i < len(ranges); i++ {
			k := ranges[i]
			j := i - 1
			for j >= 0 && ranges[j].start > k.start {
				ranges[j+1] = ranges[j]
				j--
			}
			ranges[j+1] = k
		}
		type activeItem struct {
			base  int
			width int
			end   int
		}
		var active []activeItem
		used := make([]bool, limitReg)
		maxReg := startReg - 1

		for _, r := range ranges {
			// Expire finished intervals strictly before r.start
			n := 0
			for _, act := range active {
				if act.end < r.start {
					for k := 0; k < act.width; k++ {
						used[act.base+k] = false
					}
				} else {
					active[n] = act
					n++
				}
			}
			active = active[:n]

			// Find first contiguous free block of length r.width
			align := 1
			if r.width >= 2 {
				align = 2
			}
			base := -1
			for cand := ((startReg + align - 1) &^ (align - 1)); cand+r.width <= limitReg; cand += align {
				ok := true
				for k := 0; k < r.width; k++ {
					if used[cand+k] {
						ok = false
						break
					}
				}
				if ok {
					base = cand
					break
				}
			}
			if base < 0 {
				return 0, fmt.Errorf("rdna4/ir(%s): register overflow (need width=%d, limit=%d)", c.b.Name, r.width, limitReg)
			}
			for k := 0; k < r.width; k++ {
				used[base+k] = true
			}
			if base+r.width-1 > maxReg {
				maxReg = base + r.width - 1
			}
			active = append(active, activeItem{base: base, width: r.width, end: r.end})

			if r.id > 0 {
				if r.isS {
					c.sReg[r.id] = base
				} else {
					c.vReg[r.id] = base
				}
			} else {
				c.localReg[-(r.id + 1)] = base
			}
		}
		return maxReg, nil
	}

	// Reserve v0 for workitem_id_x; leave 22 VGPRs above maxAllocV for scratch + const remat!
	maxV, err := allocLinear(vRanges, 1, 232)
	if err != nil {
		return err
	}
	// Reserve s[0:1] kernarg, s2..s4 wgIdX/Y/Z, s6..nextArgS-1 cached kernargs
	sStart := int(nextArgS)
	if sStart < 6 {
		sStart = 6
	}
	maxS, err := allocLinear(sRanges, sStart, 76)
	if err != nil {
		return err
	}

	// Scratch VGPRs placed cleanly right above live VGPRs (2-aligned for 64-bit pairs!)
	c.vtBase = uint32((maxV + 2) &^ 1)
	if c.vtBase+22 > 256 {
		return fmt.Errorf("rdna4/ir(%s): VGPR scratch overflow (maxV=%d)", c.b.Name, maxV)
	}
	c.maxVGPR = maxV

	// Scratch SGPRs: 8 regs (2-aligned) right above maxS, followed by control-flow SGPR stack
	c.stBase = uint32((maxS + 2) &^ 1)
	c.cfSBase = c.stBase + 8
	c.cfSTop = c.cfSBase
	c.maxSGPR = int(c.stBase)
	return nil
}

// =========================================================================
// Kernel Emission
// =========================================================================

func (c *compiler) emitKernel() error {
	a := c.a
	// Hardware workgroup IDs on gfx1201: ttmp9 -> s2 (wgIdX), ttmp7 -> s3 (wgIdY), s4 (wgIdZ)
	a.SMovB32(2, rdna4.RegTTmp9)
	c.useS(2)
	if c.b.EnableWGIdY {
		if c.b.EnableWGIdZ {
			a.SAndB32Lit(3, rdna4.RegTTmp7, 0xFFFF)
			a.SLshrB32(4, rdna4.RegTTmp7, rdna4.SImm(16))
			c.useS(4)
		} else {
			a.SMovB32(3, rdna4.RegTTmp7)
			c.useS(3)
		}
	}
	// Load all cached kernarg pointers & scalars once in prologue!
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

	if err := c.emitBlock(c.b.root); err != nil {
		return err
	}
	a.SWaitStoreCnt(0)
	a.SEndPgm()
	return nil
}

// valV returns a VGPR holding v. If v is a rematerialized OpConst or SGPR-cached OpArgLoad,
// it materializes v into scratch slot (14..21) on demand so constants/kernargs cost 0 persistent VGPRs!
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
	if val <= 64 {
		c.a.VMovB32(dst, rdna4.SImm(val))
	} else if int32(val) >= -16 && int32(val) <= -1 {
		c.a.VMovB32(dst, rdna4.SNeg(int32(val)))
	} else {
		c.a.VMovB32Lit(dst, val)
	}
}

func (c *compiler) emitCopyVal(dstBase, srcBase uint32, t Type) {
	w := t.VGPRWidth()
	for i := 0; i < w; i++ {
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

func (c *compiler) emitInst(in *Inst) error {
	a := c.a
	switch in.Op {
	case OpNop:
		return nil

	case OpConst:
		if in.Type == TBool {
			if in.ImmU64 != 0 {
				a.SMovB32(c.sr(in.Dst), rdna4.SNeg(-1))
			} else {
				a.SMovB32(c.sr(in.Dst), rdna4.SImm(0))
			}
		}
		return nil

	case OpArgLoad:
		if c.argSReg[in.Dst] >= 0 {
			return nil
		}
		d := c.vr(in.Dst)
		st0 := c.st(0)
		if in.Type == TU64 || in.Type == TF64 {
			st1 := c.st(1)
			a.SLoadB64(st0, 0, in.ImmU32)
			a.SWaitKMCnt(0)
			a.VMovB32(d, st0)
			a.VMovB32(d+1, st1)
		} else {
			a.SLoadB32(st0, 0, in.ImmU32)
			a.SWaitKMCnt(0)
			a.VMovB32(d, st0)
		}
		return nil

	case OpBuiltin:
		d := c.vr(in.Dst)
		switch in.ImmU32 {
		case BuiltinWGIdX:
			a.VMovB32(d, 2)
		case BuiltinWGIdY:
			a.VMovB32(d, 3)
		case BuiltinWGIdZ:
			a.VMovB32(d, 4)
		case BuiltinLocalIdx:
			a.VMovB32(d, rdna4.VReg(0))
		case BuiltinGIdX:
			a.VMulLoU32Lit(d, 2, c.b.LocalX)
			a.VAddNcU32(d, rdna4.VReg(d), 0)
		case BuiltinSubLane:
			a.VAndB32(d, rdna4.SImm(31), 0)
		case BuiltinWaveId:
			a.VLshrrevB32(d, rdna4.SImm(5), 0)
		default:
			return fmt.Errorf("unknown builtin %d", in.ImmU32)
		}
		return nil

	case OpLocalLoad:
		lr := uint32(c.localReg[in.LocalID])
		if in.Type == TBool {
			a.SMovB32(c.sr(in.Dst), lr)
		} else {
			c.emitCopyVal(c.vr(in.Dst), lr, in.Type)
		}
		return nil

	case OpLocalStore:
		lr := uint32(c.localReg[in.LocalID])
		t := c.b.locals[in.LocalID]
		if t == TBool {
			// Respect exec_lo so inactive lanes do not overwrite their lane bit in lr!
			st0 := c.st(0)
			st1 := c.st(1)
			a.SAndB32(st0, c.sr(in.Args[0]), rdna4.RegExecLo)
			a.SAndNot1B32(st1, lr, rdna4.RegExecLo)
			a.SOrB32(lr, st0, st1)
		} else {
			c.emitCopyVal(lr, c.valV(in.Args[0], 14), t)
		}
		return nil

	// --- Integer 32-bit ---
	case OpIAdd:
		a.VAddNcU32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpISub:
		a.VSubNcU32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpIMul:
		a.VMulLoU32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpUDiv:
		c.emitUDivMod(c.vr(in.Dst), c.vt(8), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpUMod:
		c.emitUDivMod(c.vt(8), c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpSDiv:
		c.emitSDiv(c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpShl:
		a.VLshlrevB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[1], 16)), c.valV(in.Args[0], 14))
	case OpShr:
		a.VLshrrevB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[1], 16)), c.valV(in.Args[0], 14))
	case OpAShr:
		a.VAshrrevI32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[1], 16)), c.valV(in.Args[0], 14))
	case OpBitAnd:
		a.VAndB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpBitOr:
		a.VOrB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpBitXor:
		a.VXorB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpBitNot:
		a.VNotB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpSNeg:
		a.VSubNcU32(c.vr(in.Dst), rdna4.SImm(0), c.valV(in.Args[0], 14))
	case OpUMin:
		a.VMinU32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpUMax:
		a.VMaxU32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpSMin:
		a.VMinI32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpSMax:
		a.VMaxI32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpBitFieldUExtract:
		a.VBfeU32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)), rdna4.VReg(c.valV(in.Args[2], 18)))
	case OpBitFieldSExtract:
		a.VBfeI32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)), rdna4.VReg(c.valV(in.Args[2], 18)))

	// --- Integer 64-bit ---
	case OpIAddU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		a.VAddCoU32(d, rdna4.RegVccLo, rdna4.VReg(x), rdna4.VReg(y))
		a.VAddCoCiU32(d+1, rdna4.RegVccLo, rdna4.VReg(x+1), rdna4.VReg(y+1), rdna4.RegVccLo)
	case OpISubU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		a.VSubCoU32(d, rdna4.RegVccLo, rdna4.VReg(x), rdna4.VReg(y))
		a.VSubCoCiU32(d+1, rdna4.RegVccLo, rdna4.VReg(x+1), rdna4.VReg(y+1), rdna4.RegVccLo)
	case OpIMulU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		vt0, vt1, vt2 := c.vt(0), c.vt(1), c.vt(2)
		a.VMulLoU32(vt0, rdna4.VReg(x), rdna4.VReg(y))
		a.VMulHiU32(vt1, rdna4.VReg(x), rdna4.VReg(y))
		a.VMulLoU32(vt2, rdna4.VReg(x), rdna4.VReg(y+1))
		a.VAddNcU32(vt1, rdna4.VReg(vt1), vt2)
		a.VMulLoU32(vt2, rdna4.VReg(x+1), rdna4.VReg(y))
		a.VAddNcU32(d+1, rdna4.VReg(vt1), vt2)
		a.VMovB32(d, rdna4.VReg(vt0))
	case OpShlU64:
		d, x, s := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		a.VLshlrevB64(d, rdna4.VReg(s), x)
	case OpShrU64:
		d, x, s := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		a.VLshrrevB64(d, rdna4.VReg(s), rdna4.VReg(x))
	case OpBitXorU64:
		d, x, y := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		a.VXorB32(d, rdna4.VReg(x), y)
		a.VXorB32(d+1, rdna4.VReg(x+1), y+1)
	case OpU32ToU64:
		d, x := c.vr(in.Dst), c.valV(in.Args[0], 14)
		a.VMovB32(d, rdna4.VReg(x))
		a.VMovB32(d+1, rdna4.SImm(0))
	case OpU64ToU32:
		a.VMovB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))

	// --- FP32 ---
	case OpFAdd:
		a.VAddF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpFSub:
		a.VSubF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpFMul:
		a.VMulF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpFDiv:
		c.emitFDiv32(c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpFMA:
		a.VFmaF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)), rdna4.VReg(c.valV(in.Args[2], 18)))
	case OpFNeg:
		a.VAddF32Mod(c.vr(in.Dst), rdna4.SImm(0), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.NegSrc1)
	case OpFAbs:
		a.VAddF32Mod(c.vr(in.Dst), rdna4.SImm(0), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.AbsSrc1)
	case OpFMin:
		a.VMinNumF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpFMax:
		a.VMaxNumF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpSqrt:
		a.VSqrtF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpRsq:
		a.VRsqF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpRcp:
		a.VRcpF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpExp:
		// RDNA4 v_exp_f32 computes 2^x -> multiply by log2(e) = 1.4426950408889634 (0x3FB8AA3B)
		vt0 := c.vt(0)
		a.VMulF32Lit(vt0, math.Float32bits(float32(math.Log2E)), c.valV(in.Args[0], 14))
		a.VExpF32(c.vr(in.Dst), rdna4.VReg(vt0))
	case OpExp2:
		a.VExpF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpLog:
		// RDNA4 v_log_f32 computes log2(x) -> multiply by ln(2) = 0.6931471805599453 (0x3F317218)
		vt0 := c.vt(0)
		a.VLogF32(vt0, rdna4.VReg(c.valV(in.Args[0], 14)))
		a.VMulF32Lit(c.vr(in.Dst), math.Float32bits(float32(math.Ln2)), vt0)
	case OpSin:
		// RDNA4 v_sin_f32 takes turns (x / 2pi)
		vt0 := c.vt(0)
		a.VMulF32Lit(vt0, math.Float32bits(float32(1.0/(2.0*math.Pi))), c.valV(in.Args[0], 14))
		a.VSinF32(c.vr(in.Dst), rdna4.VReg(vt0))
	case OpCos:
		vt0 := c.vt(0)
		a.VMulF32Lit(vt0, math.Float32bits(float32(1.0/(2.0*math.Pi))), c.valV(in.Args[0], 14))
		a.VCosF32(c.vr(in.Dst), rdna4.VReg(vt0))
	case OpFloor:
		a.VFloorF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpTrunc:
		a.VTruncF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpRndne:
		a.VRndneF32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))

	// --- FP64 ---
	case OpFAdd64:
		a.VAddF64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpFSub64:
		a.VAddF64Mod(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)), rdna4.NegSrc1)
	case OpFMul64:
		a.VMulF64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), c.valV(in.Args[1], 16))
	case OpFDiv64:
		c.emitFDiv64(c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16))
	case OpF32ToF64:
		a.VCvtF64F32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpF64ToF32:
		a.VCvtF32F64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpS32ToF64:
		a.VCvtF64I32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpU32ToF64:
		a.VCvtF64U32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpU64ToF64:
		d, x := c.vr(in.Dst), c.valV(in.Args[0], 14)
		vt0, vt2, vt4 := c.vt(0), c.vt(2), c.vt(4)
		a.VCvtF64U32(vt0, rdna4.VReg(x+1))
		// multiply hi by 2^32 (0x41F00000_00000000)
		a.VMovB32(vt4, rdna4.SImm(0))
		a.VMovB32Lit(vt4+1, 0x41F00000)
		a.VMulF64(vt0, rdna4.VReg(vt0), vt4)
		a.VCvtF64U32(vt2, rdna4.VReg(x))
		a.VAddF64(d, rdna4.VReg(vt0), vt2)
	case OpF64ToS32:
		a.VCvtI32F64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpU64BitsToF64:
		c.emitCopyVal(c.vr(in.Dst), c.valV(in.Args[0], 14), TF64)

	// --- Conversions & Packing ---
	case OpS32ToF32:
		a.VCvtF32I32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpU32ToF32:
		a.VCvtF32U32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpF32ToS32:
		a.VCvtI32F32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpF32ToU32:
		a.VCvtU32F32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpBitcast:
		c.emitCopyVal(c.vr(in.Dst), c.valV(in.Args[0], 14), in.Type)
	case OpPackHalf2x16:
		d, lo, hi := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		vt0, vt1 := c.vt(0), c.vt(1)
		a.VCvtF16F32E64(vt0, rdna4.VReg(lo))
		a.VCvtF16F32E64(vt1, rdna4.VReg(hi))
		a.VPackB32F16(d, rdna4.VReg(vt0), rdna4.VReg(vt1))
	case OpF32ToFP16Bits:
		a.VCvtF16F32E64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)))
	case OpUnpackFP16Low:
		a.VCvtF32F16E64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), false)
	case OpUnpackFP16High:
		a.VCvtF32F16E64(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), true)
	case OpUnpackBF16Low:
		a.VLshlrevB32(c.vr(in.Dst), rdna4.SImm(16), c.valV(in.Args[0], 14))
	case OpUnpackBF16High:
		a.VAndB32Lit(c.vr(in.Dst), 0xFFFF0000, c.valV(in.Args[0], 14))
	case OpSDotPacked4x8:
		a.VDot4I32I8(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)), rdna4.VReg(c.valV(in.Args[2], 18)))

	// --- Vectors ---
	case OpVecConstruct:
		d := c.vr(in.Dst)
		for i, arg := range in.Args {
			a.VMovB32(d+uint32(i), rdna4.VReg(c.valV(arg, 14)))
		}
	case OpVecExtract:
		a.VMovB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)+in.ImmU32))

	// --- Comparisons (all write directly into SGPR sdst via VOPC_E64!) ---
	case OpIEq:
		a.VCmpE64(0x4A, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpINe:
		a.VCmpE64(0x4D, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpULt:
		a.VCmpE64(0x49, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpULe:
		a.VCmpE64(0x4B, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpUGt:
		a.VCmpE64(0x4C, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpUGe:
		a.VCmpE64(0x4E, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpSLt:
		a.VCmpE64(0x41, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpSLe:
		a.VCmpE64(0x43, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpSGt:
		a.VCmpE64(0x44, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpSGe:
		a.VCmpE64(0x46, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpIEqU64:
		x, y := c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		st0, st1 := c.st(0), c.st(1)
		a.VCmpE64(0x4A, st0, rdna4.VReg(x), rdna4.VReg(y))
		a.VCmpE64(0x4A, st1, rdna4.VReg(x+1), rdna4.VReg(y+1))
		a.SAndB32(c.sr(in.Dst), st0, st1)
	case OpINeU64:
		x, y := c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		st0, st1 := c.st(0), c.st(1)
		a.VCmpE64(0x4D, st0, rdna4.VReg(x), rdna4.VReg(y))
		a.VCmpE64(0x4D, st1, rdna4.VReg(x+1), rdna4.VReg(y+1))
		a.SOrB32(c.sr(in.Dst), st0, st1)
	case OpFEq:
		a.VCmpE64(0x12, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFNe:
		a.VCmpE64(0x1D, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFLt:
		a.VCmpE64(0x11, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFLe:
		a.VCmpE64(0x13, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFGt:
		a.VCmpE64(0x14, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFGe:
		a.VCmpE64(0x16, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFEq64:
		a.VCmpE64(0x22, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFNe64:
		a.VCmpE64(0x2D, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFLt64:
		a.VCmpE64(0x21, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFLe64:
		a.VCmpE64(0x23, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFGt64:
		a.VCmpE64(0x24, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))
	case OpFGe64:
		a.VCmpE64(0x26, c.sr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)), rdna4.VReg(c.valV(in.Args[1], 16)))

	// --- Boolean & Select ---
	case OpLogAnd:
		a.SAndB32(c.sr(in.Dst), c.sr(in.Args[0]), c.sr(in.Args[1]))
	case OpLogOr:
		a.SOrB32(c.sr(in.Dst), c.sr(in.Args[0]), c.sr(in.Args[1]))
	case OpLogNot:
		a.SNotB32(c.sr(in.Dst), c.sr(in.Args[0]))
	case OpSelect:
		condS := c.sr(in.Args[0])
		if in.Type == TBool {
			st0, st1 := c.st(0), c.st(1)
			a.SAndB32(st0, condS, c.sr(in.Args[1]))
			a.SAndNot1B32(st1, c.sr(in.Args[2]), condS)
			a.SOrB32(c.sr(in.Dst), st0, st1)
		} else {
			d, tR, fR := c.vr(in.Dst), c.valV(in.Args[1], 16), c.valV(in.Args[2], 18)
			w := in.Type.VGPRWidth()
			for i := 0; i < w; i++ {
				// v_cndmask_b32_e64 dst, src0(false), src1(true), ssrc2(cond)
				a.VCndMaskB32E64(d+uint32(i), rdna4.VReg(fR+uint32(i)), rdna4.VReg(tR+uint32(i)), condS)
			}
		}

	// --- Global Memory (64-bit VGPR address = baseU64 + uint64(byteOffU32)) ---
	case OpGlobalLoad:
		d := c.vr(in.Dst)
		offR := c.valV(in.Args[1], 16)
		var vAddr, sBase uint32
		if sr := c.argSReg[in.Args[0]]; sr >= 0 {
			vAddr, sBase = offR, uint32(sr)
		} else {
			baseR := c.valV(in.Args[0], 14)
			vt0 := c.vt(0)
			a.VAddCoU32(vt0, rdna4.RegVccLo, rdna4.VReg(baseR), rdna4.VReg(offR))
			a.VAddCoCiU32(vt0+1, rdna4.RegVccLo, rdna4.VReg(baseR+1), rdna4.SImm(0), rdna4.RegVccLo)
			vAddr, sBase = vt0, rdna4.VGlobalSAddrOff
		}
		th, scope := memFlagsToTHScope(in.Flags, false)
		switch in.ImmU32 {
		case MemU8:
			a.GlobalLoadU8(d, vAddr, sBase, 0)
		case MemS8:
			a.GlobalLoadI8(d, vAddr, sBase, 0)
		case MemU16:
			a.GlobalLoadU16(d, vAddr, sBase, 0)
		case MemS16:
			a.GlobalLoadI16(d, vAddr, sBase, 0)
		case MemB32:
			a.GlobalLoadB32Ex(d, vAddr, sBase, 0, th, scope)
		case MemB64:
			a.GlobalLoadB64(d, vAddr, sBase, 0)
		case MemB128:
			a.GlobalLoadB128Ex(d, vAddr, sBase, 0, th, scope)
		}
		a.SWaitLoadCnt(0)

	case OpGlobalStore:
		offR, valR := c.valV(in.Args[1], 16), c.valV(in.Args[2], 18)
		var vAddr, sBase uint32
		if sr := c.argSReg[in.Args[0]]; sr >= 0 {
			vAddr, sBase = offR, uint32(sr)
		} else {
			baseR := c.valV(in.Args[0], 14)
			vt0 := c.vt(0)
			a.VAddCoU32(vt0, rdna4.RegVccLo, rdna4.VReg(baseR), rdna4.VReg(offR))
			a.VAddCoCiU32(vt0+1, rdna4.RegVccLo, rdna4.VReg(baseR+1), rdna4.SImm(0), rdna4.RegVccLo)
			vAddr, sBase = vt0, rdna4.VGlobalSAddrOff
		}
		th, scope := memFlagsToTHScope(in.Flags, true)
		switch in.ImmU32 {
		case MemU8, MemS8:
			a.GlobalStoreB8(vAddr, valR, sBase, 0)
		case MemU16, MemS16:
			a.GlobalStoreB16(vAddr, valR, sBase, 0)
		case MemB32:
			a.GlobalStoreB32Ex(vAddr, valR, sBase, 0, th, scope)
		case MemB64:
			a.GlobalStoreB64(vAddr, valR, sBase, 0)
		case MemB128:
			a.GlobalStoreB128Ex(vAddr, valR, sBase, 0, th, scope)
		}
		if (in.Flags & (MemDeviceScope | MemSystemScope)) != 0 {
			a.SWaitStoreCnt(0)
		}

	case OpGlobalAtomic:
		baseR, offR, valR := c.valV(in.Args[0], 14), c.valV(in.Args[1], 16), c.valV(in.Args[2], 18)
		vt0 := c.vt(0)
		a.VAddCoU32(vt0, rdna4.RegVccLo, rdna4.VReg(baseR), rdna4.VReg(offR))
		a.VAddCoCiU32(vt0+1, rdna4.RegVccLo, rdna4.VReg(baseR+1), rdna4.SImm(0), rdna4.RegVccLo)
		_, scope := memFlagsToTHScope(in.Flags, true)
		if scope == rdna4.ScopeCU {
			scope = rdna4.ScopeDEV
		}
		switch in.ImmU32 {
		case AtomicAddU32:
			a.GlobalAtomicAddU32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, 0, true, scope)
			a.SWaitLoadCnt(0)
		case AtomicAddF32:
			a.GlobalAtomicAddF32(0, vt0, valR, rdna4.VGlobalSAddrOff, 0, false, scope)
			a.SWaitStoreCnt(0)
		case AtomicOrU32:
			a.GlobalAtomicOrB32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, 0, true, scope)
			a.SWaitLoadCnt(0)
		case AtomicMaxU32:
			a.GlobalAtomicMaxU32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, 0, true, scope)
			a.SWaitLoadCnt(0)
		case AtomicExchangeU32:
			a.GlobalAtomicSwapB32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, 0, true, scope)
			a.SWaitLoadCnt(0)
		case AtomicCmpSwapU32:
			// RDNA4 global_atomic_cmpswap_b32 takes vdata[0]=swap, vdata[1]=cmp
			vt2 := c.vt(2)
			a.VMovB32(vt2, rdna4.VReg(valR))
			a.VMovB32(vt2+1, rdna4.VReg(c.valV(in.Args[3], 20)))
			a.GlobalAtomicCmpSwapB32(c.vr(in.Dst), vt0, vt2, rdna4.VGlobalSAddrOff, 0, true, scope)
			a.SWaitLoadCnt(0)
		}

	// --- Shared (LDS) ---
	case OpSharedLoad:
		d := c.vr(in.Dst)
		offR := c.valV(in.Args[0], 14)
		baseOff := in.ImmU32
		if baseOff > 0xFFFF {
			vt0 := c.vt(0)
			a.VAddNcU32Lit(vt0, baseOff, offR)
			offR = vt0
			baseOff = 0
		}
		if in.Type == TU16 {
			a.DSLoadU16(d, offR, uint16(baseOff))
		} else {
			switch in.Type.VGPRWidth() {
			case 1:
				a.DSLoadB32(d, offR, uint16(baseOff))
			case 2:
				a.DSLoadB64(d, offR, uint16(baseOff))
			case 4:
				a.DSLoadB128(d, offR, uint16(baseOff))
			default:
				return fmt.Errorf("unsupported OpSharedLoad width %d", in.Type.VGPRWidth())
			}
		}
		a.SWaitDSCnt(0)

	case OpSharedStore:
		offR, valR := c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		baseOff := in.ImmU32
		if baseOff > 0xFFFF {
			vt0 := c.vt(0)
			a.VAddNcU32Lit(vt0, baseOff, offR)
			offR = vt0
			baseOff = 0
		}
		if c.b.TypeOf(in.Args[1]) == TU16 {
			a.DSStoreB16(offR, valR, uint16(baseOff))
		} else {
			switch c.b.TypeOf(in.Args[1]).VGPRWidth() {
			case 1:
				a.DSStoreB32(offR, valR, uint16(baseOff))
			case 2:
				a.DSStoreB64(offR, valR, uint16(baseOff))
			case 4:
				a.DSStoreB128(offR, valR, uint16(baseOff))
			default:
				return fmt.Errorf("unsupported OpSharedStore width")
			}
		}

	case OpSharedAtomic:
		d := c.vr(in.Dst)
		offR, valR := c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
		baseOff := in.ImmU32
		if baseOff > 0xFFFF {
			vt0 := c.vt(0)
			a.VAddNcU32Lit(vt0, baseOff, offR)
			offR = vt0
			baseOff = 0
		}
		a.DSAddRtnU32(d, offR, valR, uint16(baseOff))
		a.SWaitDSCnt(0)

	case OpWorkgroupBarrier:
		a.SWaitDSCnt(0)
		a.SBarrier()

	case OpMemoryBarrier:
		a.SWaitStoreCnt(0)
		a.SWaitLoadCnt(0)
		a.SWaitDSCnt(0)

	// --- Wave32 Subgroup Ops ---
	case OpSubgroupFAdd:
		d := c.vr(in.Dst)
		a.VMovB32(d, rdna4.VReg(c.valV(in.Args[0], 14)))
		rdna4.EmitWave32ReduceSumF32(a, d, c.vt(0))

	case OpSubgroupFMax:
		d := c.vr(in.Dst)
		a.VMovB32(d, rdna4.VReg(c.valV(in.Args[0], 14)))
		rdna4.EmitWave32ReduceMaxF32(a, d, c.vt(0))

	case OpSubgroupUAdd:
		d, vt0 := c.vr(in.Dst), c.vt(0)
		a.VMovB32(d, rdna4.VReg(c.valV(in.Args[0], 14)))
		a.VMovB32DPP(vt0, d, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VAddNcU32(d, rdna4.VReg(d), vt0)
		a.VMovB32DPP(vt0, d, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VAddNcU32(d, rdna4.VReg(d), vt0)
		a.DSSwizzleB32(vt0, d, 0x101F)
		a.SWaitDSCnt(0)
		a.VAddNcU32(d, rdna4.VReg(d), vt0)
		a.DSSwizzleB32(vt0, d, 0x201F)
		a.SWaitDSCnt(0)
		a.VAddNcU32(d, rdna4.VReg(d), vt0)
		a.VPermLaneX16B32(vt0, d, rdna4.SImm(0), rdna4.SImm(0))
		a.VAddNcU32(d, rdna4.VReg(d), vt0)

	case OpSubgroupUMin:
		d, vt0 := c.vr(in.Dst), c.vt(0)
		a.VMovB32(d, rdna4.VReg(c.valV(in.Args[0], 14)))
		a.VMovB32DPP(vt0, d, rdna4.DPPQuadPerm(1, 0, 3, 2))
		a.VMinU32(d, rdna4.VReg(d), vt0)
		a.VMovB32DPP(vt0, d, rdna4.DPPQuadPerm(2, 3, 0, 1))
		a.VMinU32(d, rdna4.VReg(d), vt0)
		a.DSSwizzleB32(vt0, d, 0x101F)
		a.SWaitDSCnt(0)
		a.VMinU32(d, rdna4.VReg(d), vt0)
		a.DSSwizzleB32(vt0, d, 0x201F)
		a.SWaitDSCnt(0)
		a.VMinU32(d, rdna4.VReg(d), vt0)
		a.VPermLaneX16B32(vt0, d, rdna4.SImm(0), rdna4.SImm(0))
		a.VMinU32(d, rdna4.VReg(d), vt0)

	case OpSubgroupShuffle:
		d, vt0 := c.vr(in.Dst), c.vt(0)
		a.VLshlrevB32(vt0, rdna4.SImm(2), c.valV(in.Args[1], 16))
		a.DSBpermuteB32(d, vt0, c.valV(in.Args[0], 14))
		a.SWaitDSCnt(0)

	case OpSubgroupShuffleXor:
		d, vt0 := c.vr(in.Dst), c.vt(0)
		a.VAndB32(vt0, rdna4.SImm(31), 0)
		a.VXorB32(vt0, rdna4.VReg(c.valV(in.Args[1], 16)), vt0)
		a.VLshlrevB32(vt0, rdna4.SImm(2), vt0)
		a.DSBpermuteB32(d, vt0, c.valV(in.Args[0], 14))
		a.SWaitDSCnt(0)

	case OpSubgroupExclusiveAddU32:
		c.emitWave32Scan(c.vr(in.Dst), c.valV(in.Args[0], 14), false, true)

	case OpSubgroupInclusiveAddF32:
		c.emitWave32Scan(c.vr(in.Dst), c.valV(in.Args[0], 14), true, false)

	case OpSubgroupBarrier:
		a.SWaitDSCnt(0)

	// --- RDNA4 16x16x16 WMMA ---
	case OpWMMAZero:
		d := c.vr(in.Dst)
		w := in.Type.VGPRWidth()
		for i := 0; i < w; i++ {
			a.VMovB32(d+uint32(i), rdna4.SImm(0))
		}
	case OpWMMALoadShared:
		c.emitWMMALoad(in, true)
	case OpWMMALoadGlobal:
		c.emitWMMALoad(in, false)
	case OpWMMAMulAdd:
		d, ma, mb, mc := c.vr(in.Dst), c.valV(in.Args[0], 14), c.valV(in.Args[1], 16), c.valV(in.Args[2], 18)
		switch c.b.TypeOf(in.Args[0]) {
		case TMatA_S8:
			a.VWmmaS8(d, ma, mb, mc)
		case TMatA_U8:
			a.VWmmaU8S8(d, ma, mb, mc)
		case TMatA_F16:
			if in.Type == TMatC_F16 {
				a.VWmmaF16F16(d, ma, mb, mc)
			} else {
				a.VWmmaF16F32(d, ma, mb, mc)
			}
		case TMatA_BF16:
			a.VWmmaBF16F32(d, ma, mb, mc)
		case TMatA_FP8:
			a.VWmmaFP8F32(d, ma, mb, mc)
		default:
			return fmt.Errorf("unsupported WMMA A type %d", c.b.TypeOf(in.Args[0]))
		}
	case OpWMMAStoreShared:
		c.emitWMMAStore(in, true)
	case OpWMMAStoreGlobal:
		c.emitWMMAStore(in, false)
	case OpWMMAExtract:
		a.VMovB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 14)+in.ImmU32))
	case OpWMMAInsert:
		d, src := c.vr(in.Dst), c.valV(in.Args[0], 14)
		c.emitCopyVal(d, src, in.Type)
		a.VMovB32(d+in.ImmU32, rdna4.VReg(c.valV(in.Args[1], 16)))

	// --- Structured Control Flow ---
	case OpIf:
		sSave := c.pushCFSGPR()
		hasElse := len(in.Else) > 0
		var sElse uint32
		if hasElse {
			sElse = c.pushCFSGPR()
		}
		elseLbl := c.nextLabel("else")
		mergeLbl := c.nextLabel("endif")

		condS := c.sr(in.Args[0])
		a.SAndSaveExecB32(sSave, condS)
		if hasElse {
			// Compute exact else mask BEFORE Then runs (safe even if lanes Return/Break inside Then!)
			a.SAndNot1B32(sElse, sSave, condS)
			a.SCBranchExecZ(elseLbl)
		} else {
			a.SCBranchExecZ(mergeLbl)
		}

		c.cfStack = append(c.cfStack, cfFrame{execSaveSGPR: sSave})
		if err := c.emitBlock(in.Then); err != nil {
			return err
		}

		if hasElse {
			a.Label(elseLbl)
			a.SMovB32(rdna4.RegExecLo, sElse)
			a.SCBranchExecZ(mergeLbl)
			if err := c.emitBlock(in.Else); err != nil {
				return err
			}
		}

		a.Label(mergeLbl)
		a.SMovB32(rdna4.RegExecLo, sSave)
		c.cfStack = c.cfStack[:len(c.cfStack)-1]
		if hasElse {
			c.popCFSGPR()
		}
		c.popCFSGPR()

	case OpLoop:
		sLoopSave := c.pushCFSGPR()
		sBreak := c.pushCFSGPR()
		sCont := c.pushCFSGPR()
		headLbl := c.nextLabel("loop_head")
		stepLbl := c.nextLabel("loop_step")
		exitLbl := c.nextLabel("loop_exit")

		a.SMovB32(sLoopSave, rdna4.RegExecLo)
		a.SMovB32(sBreak, rdna4.SImm(0))

		a.Label(headLbl)
		a.SMovB32(sCont, rdna4.SImm(0))
		if err := c.emitBlock(in.Cond); err != nil {
			return err
		}
		a.SAndB32(rdna4.RegExecLo, rdna4.RegExecLo, c.sr(in.CondVal))
		a.SCBranchExecZ(exitLbl)

		c.cfStack = append(c.cfStack, cfFrame{
			execSaveSGPR: sLoopSave,
			isLoop:       true,
			breakSGPR:    sBreak,
			contSGPR:     sCont,
			loopExitLbl:  exitLbl,
			loopStepLbl:  stepLbl,
		})

		if err := c.emitBlock(in.Body); err != nil {
			return err
		}

		a.Label(stepLbl)
		// Re-enable lanes that executed Continue (excluding lanes that broke/returned)
		a.SOrB32(rdna4.RegExecLo, rdna4.RegExecLo, sCont)
		a.SAndNot1B32(rdna4.RegExecLo, rdna4.RegExecLo, sBreak)
		a.SAndB32(rdna4.RegExecLo, rdna4.RegExecLo, sLoopSave)
		a.SCBranchExecZ(exitLbl)

		if len(in.Step) > 0 {
			if err := c.emitBlock(in.Step); err != nil {
				return err
			}
		}
		a.SBranch(headLbl)

		a.Label(exitLbl)
		a.SMovB32(rdna4.RegExecLo, sLoopSave)

		c.cfStack = c.cfStack[:len(c.cfStack)-1]
		c.popCFSGPR()
		c.popCFSGPR()
		c.popCFSGPR()

	case OpBreak:
		// Find innermost loop frame
		idx := -1
		for i := len(c.cfStack) - 1; i >= 0; i-- {
			if c.cfStack[i].isLoop {
				idx = i
				break
			}
		}
		if idx < 0 {
			return fmt.Errorf("rdna4/ir: Break outside loop")
		}
		// Mark currently active lanes as broken and clear them from inner If exec saves
		a.SOrB32(c.cfStack[idx].breakSGPR, c.cfStack[idx].breakSGPR, rdna4.RegExecLo)
		for i := len(c.cfStack) - 1; i > idx; i-- {
			a.SAndNot1B32(c.cfStack[i].execSaveSGPR, c.cfStack[i].execSaveSGPR, rdna4.RegExecLo)
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(0))

	case OpContinue:
		idx := -1
		for i := len(c.cfStack) - 1; i >= 0; i-- {
			if c.cfStack[i].isLoop {
				idx = i
				break
			}
		}
		if idx < 0 {
			return fmt.Errorf("rdna4/ir: Continue outside loop")
		}
		a.SOrB32(c.cfStack[idx].contSGPR, c.cfStack[idx].contSGPR, rdna4.RegExecLo)
		for i := len(c.cfStack) - 1; i > idx; i-- {
			a.SAndNot1B32(c.cfStack[i].execSaveSGPR, c.cfStack[i].execSaveSGPR, rdna4.RegExecLo)
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(0))

	case OpReturn:
		if len(c.cfStack) == 0 {
			a.SWaitStoreCnt(0)
			a.SEndPgm()
			return nil
		}
		// Turn off returning lanes in every enclosing saved exec mask so they never resurrect!
		for i := len(c.cfStack) - 1; i >= 0; i-- {
			a.SAndNot1B32(c.cfStack[i].execSaveSGPR, c.cfStack[i].execSaveSGPR, rdna4.RegExecLo)
		}
		a.SMovB32(rdna4.RegExecLo, rdna4.SImm(0))

	default:
		return fmt.Errorf("rdna4/ir: unhandled op %d", in.Op)
	}
	return nil
}

// =========================================================================
// Exact Math Helpers (UDiv/UMod, SDiv, FDiv32, FDiv64, Wave32 Scan, WMMA)
// =========================================================================

// emitUDivMod computes exact 32-bit unsigned q = a / b and r = a % b via FP64
// reciprocal + 1-step integer exactness correction (100% exact for all u32).
func (c *compiler) emitUDivMod(dstQ, dstR, va, vb uint32) {
	a := c.a
	da := c.vt(0)  // [0:1] f64(a)
	db := c.vt(2)  // [2:3] f64(b)
	rb := c.vt(4)  // [4:5] rcp(db)
	tmp := c.vt(6) // [6:7] scratch f64 / u32
	one := c.vt(10) // [10:11] 1.0 f64

	a.VMovB32(one, rdna4.SImm(0))
	a.VMovB32Lit(one+1, 0x3FF00000) // 1.0 in IEEE f64
	a.VCvtF64U32(da, rdna4.VReg(va))
	a.VCvtF64U32(db, rdna4.VReg(vb))
	a.VRcpF64(rb, rdna4.VReg(db))
	// 1 Newton-Raphson step: rb = fma(fma(-db, rb, 1.0), rb, rb)
	a.VFmaF64Mod(tmp, rdna4.VReg(db), rdna4.VReg(rb), rdna4.VReg(one), rdna4.NegSrc0)
	a.VFmaF64(rb, rdna4.VReg(tmp), rdna4.VReg(rb), rdna4.VReg(rb))
	a.VMulF64(tmp, rdna4.VReg(da), rb)
	// q0 = uint32(tmp)
	q := c.vt(9)
	a.VCvtU32F64(q, rdna4.VReg(tmp))

	// prodLo = q * b, prodHi = mul_hi(q, b)
	pLo, pHi := c.vt(0), c.vt(1)
	a.VMulLoU32(pLo, rdna4.VReg(q), rdna4.VReg(vb))
	a.VMulHiU32(pHi, rdna4.VReg(q), rdna4.VReg(vb))

	// If (pHi != 0) || (pLo > va), q was 1 too high -> q--, pLo -= b
	st0, st1 := c.st(0), c.st(1)
	a.VCmpE64(0x4D, st0, rdna4.VReg(pHi), rdna4.SImm(0)) // pHi != 0
	a.VCmpE64(0x4C, st1, rdna4.VReg(pLo), rdna4.VReg(va)) // pLo > va
	a.SOrB32(st0, st0, st1)
	qDec, pDec := c.vt(2), c.vt(3)
	a.VSubRevNcU32(qDec, rdna4.SImm(1), q)
	a.VSubNcU32(pDec, rdna4.VReg(pLo), vb)
	a.VCndMaskB32E64(q, rdna4.VReg(q), rdna4.VReg(qDec), st0)
	a.VCndMaskB32E64(pLo, rdna4.VReg(pLo), rdna4.VReg(pDec), st0)

	// rem = va - pLo
	rem := c.vt(4)
	a.VSubNcU32(rem, rdna4.VReg(va), pLo)

	// If rem >= vb, q was 1 too low -> q++, rem -= vb
	a.VCmpE64(0x4E, st0, rdna4.VReg(rem), rdna4.VReg(vb))
	qInc, rDec := c.vt(2), c.vt(3)
	a.VAddNcU32(qInc, rdna4.SImm(1), q)
	a.VSubNcU32(rDec, rdna4.VReg(rem), vb)
	a.VCndMaskB32E64(dstQ, rdna4.VReg(q), rdna4.VReg(qInc), st0)
	a.VCndMaskB32E64(dstR, rdna4.VReg(rem), rdna4.VReg(rDec), st0)
}

func (c *compiler) emitSDiv(dst, va, vb uint32) {
	a := c.a
	signS := c.st(2)
	vtA, vtB, vtQ, vtR := c.vt(12), c.vt(13), c.vt(8), c.vt(7)
	// sign = (a ^ b) < 0
	a.VXorB32(vtA, rdna4.VReg(va), vb)
	a.VCmpE64(0x41, signS, rdna4.VReg(vtA), rdna4.SImm(0))
	// abs(a)
	st0 := c.st(0)
	a.VCmpE64(0x41, st0, rdna4.VReg(va), rdna4.SImm(0))
	a.VSubNcU32(vtB, rdna4.SImm(0), va)
	a.VCndMaskB32E64(vtA, rdna4.VReg(va), rdna4.VReg(vtB), st0)
	// abs(b)
	a.VCmpE64(0x41, st0, rdna4.VReg(vb), rdna4.SImm(0))
	a.VSubNcU32(vtR, rdna4.SImm(0), vb)
	a.VCndMaskB32E64(vtB, rdna4.VReg(vb), rdna4.VReg(vtR), st0)

	c.emitUDivMod(vtQ, vtR, vtA, vtB)
	a.VSubNcU32(vtR, rdna4.SImm(0), vtQ)
	a.VCndMaskB32E64(dst, rdna4.VReg(vtQ), rdna4.VReg(vtR), signS)
}

func (c *compiler) emitFDiv32(dst, va, vb uint32) {
	a := c.a
	r, errV, q := c.vt(0), c.vt(1), c.vt(2)
	a.VRcpF32(r, rdna4.VReg(vb))
	a.VFmaF32Mod(errV, rdna4.VReg(vb), rdna4.VReg(r), rdna4.SFltPos1, rdna4.NegSrc0)
	a.VFmaF32(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
	a.VMulF32(q, rdna4.VReg(va), r)
	a.VFmaF32Mod(errV, rdna4.VReg(vb), rdna4.VReg(q), rdna4.VReg(va), rdna4.NegSrc0)
	a.VFmaF32(dst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
}

func (c *compiler) emitFDiv64(dst, va, vb uint32) {
	a := c.a
	r, errV, q, one := c.vt(0), c.vt(2), c.vt(4), c.vt(6)
	a.VMovB32(one, rdna4.SImm(0))
	a.VMovB32Lit(one+1, 0x3FF00000)
	a.VRcpF64(r, rdna4.VReg(vb))
	// 2 Newton-Raphson steps -> full 53-bit IEEE precision
	for i := 0; i < 2; i++ {
		a.VFmaF64Mod(errV, rdna4.VReg(vb), rdna4.VReg(r), rdna4.VReg(one), rdna4.NegSrc0)
		a.VFmaF64(r, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(r))
	}
	a.VMulF64(q, rdna4.VReg(va), r)
	a.VFmaF64Mod(errV, rdna4.VReg(vb), rdna4.VReg(q), rdna4.VReg(va), rdna4.NegSrc0)
	a.VFmaF64(dst, rdna4.VReg(errV), rdna4.VReg(r), rdna4.VReg(q))
}

// emitWave32Scan computes a Wave32 prefix sum via 5-step Hillis-Steele ds_bpermute_b32.
func (c *compiler) emitWave32Scan(dst, src uint32, isF32, exclusive bool) {
	a := c.a
	lane, peerLane, peerVal, cur := c.vt(0), c.vt(1), c.vt(2), c.vt(3)
	st0 := c.st(0)
	a.VAndB32(lane, rdna4.SImm(31), 0)
	a.VMovB32(cur, rdna4.VReg(src))

	for _, d := range []uint32{1, 2, 4, 8, 16} {
		a.VSubRevNcU32(peerLane, rdna4.SImm(d), lane)
		a.VLshlrevB32(peerLane, rdna4.SImm(2), peerLane)
		a.DSBpermuteB32(peerVal, peerLane, cur)
		a.SWaitDSCnt(0)
		a.VCmpE64(0x4E, st0, rdna4.VReg(lane), rdna4.SImm(d)) // lane >= d
		sumV := c.vt(4)
		if isF32 {
			a.VAddF32(sumV, rdna4.VReg(cur), peerVal)
		} else {
			a.VAddNcU32(sumV, rdna4.VReg(cur), peerVal)
		}
		a.VCndMaskB32E64(cur, rdna4.VReg(cur), rdna4.VReg(sumV), st0)
	}

	if exclusive {
		if isF32 {
			a.VSubF32(dst, rdna4.VReg(cur), src)
		} else {
			a.VSubNcU32(dst, rdna4.VReg(cur), src)
		}
	} else {
		a.VMovB32(dst, rdna4.VReg(cur))
	}
}

// =========================================================================
// RDNA4 (gfx1201) Wave32 16x16x16 WMMA Load / Store Lowering
// =========================================================================

func (c *compiler) emitWMMALoad(in *Inst, isShared bool) {
	a := c.a
	dst := c.vr(in.Dst)
	var baseU64R, elemOffR, strideR uint32
	var ldsBase uint32
	var layout WMMALayout
	if isShared {
		ldsBase = in.ImmU32 & 0xFFFFFF
		layout = WMMALayout(in.ImmU32 >> 24)
		elemOffR, strideR = c.valV(in.Args[0], 14), c.valV(in.Args[1], 16)
	} else {
		layout = WMMALayout(in.ImmU32)
		baseU64R, elemOffR, strideR = c.valV(in.Args[0], 14), c.valV(in.Args[1], 16), c.valV(in.Args[2], 18)
	}

	// Determine element byte size and whether contiguous along k (8 elems/lane)
	isB := in.Type == TMatB_S8 || in.Type == TMatB_F16 || in.Type == TMatB_BF16 || in.Type == TMatB_FP8
	elemBytes := uint32(2)
	if in.Type == TMatA_S8 || in.Type == TMatB_S8 || in.Type == TMatA_U8 || in.Type == TMatA_FP8 || in.Type == TMatB_FP8 {
		elemBytes = 1
	}
	// Contiguous along k when: A is RowMajor OR B is ColMajor
	contiguous := (!isB && layout == WMMARowMajor) || (isB && layout == WMMAColMajor)

	// laneIdx = v0 & 15, halfK = ((v0 >> 4) & 1) << 3 (0 or 8)
	laneIdx, halfK, offE, byteOff := c.vt(0), c.vt(1), c.vt(2), c.vt(3)
	a.VAndB32(laneIdx, rdna4.SImm(15), 0)
	a.VLshrrevB32(halfK, rdna4.SImm(4), 0)
	a.VAndB32(halfK, rdna4.SImm(1), halfK)
	a.VLshlrevB32(halfK, rdna4.SImm(3), halfK)

	if contiguous {
		// elemIdx = elemOff + laneIdx * stride + halfK
		a.VMulLoU32(offE, rdna4.VReg(laneIdx), rdna4.VReg(strideR))
		a.VAddNcU32(offE, rdna4.VReg(offE), elemOffR)
		a.VAddNcU32(offE, rdna4.VReg(offE), halfK)
		if elemBytes == 2 {
			a.VLshlrevB32(byteOff, rdna4.SImm(1), offE)
		} else {
			a.VMovB32(byteOff, rdna4.VReg(offE))
		}
		if isShared {
			if ldsBase > 0xFFFF {
				a.VAddNcU32Lit(byteOff, ldsBase, byteOff)
				ldsBase = 0
			}
			if elemBytes == 1 {
				a.DSLoadB64(dst, byteOff, uint16(ldsBase))
			} else {
				a.DSLoadB128(dst, byteOff, uint16(ldsBase))
			}
			a.SWaitDSCnt(0)
		} else {
			addr := c.vt(4)
			a.VAddCoU32(addr, rdna4.RegVccLo, rdna4.VReg(baseU64R), rdna4.VReg(byteOff))
			a.VAddCoCiU32(addr+1, rdna4.RegVccLo, rdna4.VReg(baseU64R+1), rdna4.SImm(0), rdna4.RegVccLo)
			if elemBytes == 1 {
				a.GlobalLoadB64(dst, addr, rdna4.VGlobalSAddrOff, 0)
			} else {
				a.GlobalLoadB128(dst, addr, rdna4.VGlobalSAddrOff, 0)
			}
			a.SWaitLoadCnt(0)
		}
		return
	}

	// Non-contiguous (transposed) load: gather 8 elements along stride and pack!
	// For i = 0..7: elemIdx = elemOff + (halfK + i) * stride + laneIdx
	tmpE, tmpVal := c.vt(4), c.vt(5)
	if elemBytes == 1 {
		// Pack 4 bytes into dst+0, 4 bytes into dst+1
		for w := uint32(0); w < 2; w++ {
			a.VMovB32(dst+w, rdna4.SImm(0))
			for bIdx := uint32(0); bIdx < 4; bIdx++ {
				ki := w*4 + bIdx
				a.VAddNcU32(tmpE, rdna4.SImm(ki), halfK)
				a.VMulLoU32(offE, rdna4.VReg(tmpE), rdna4.VReg(strideR))
				a.VAddNcU32(offE, rdna4.VReg(offE), elemOffR)
				a.VAddNcU32(byteOff, rdna4.VReg(offE), laneIdx)
				if isShared {
					lb := ldsBase
					if lb > 0xFFFF {
						a.VAddNcU32Lit(byteOff, lb, byteOff)
						lb = 0
					}
					a.DSLoadU8(tmpVal, byteOff, uint16(lb))
					a.SWaitDSCnt(0)
				} else {
					addr := c.vt(6)
					a.VAddCoU32(addr, rdna4.RegVccLo, rdna4.VReg(baseU64R), rdna4.VReg(byteOff))
					a.VAddCoCiU32(addr+1, rdna4.RegVccLo, rdna4.VReg(baseU64R+1), rdna4.SImm(0), rdna4.RegVccLo)
					a.GlobalLoadU8(tmpVal, addr, rdna4.VGlobalSAddrOff, 0)
					a.SWaitLoadCnt(0)
				}
				if bIdx > 0 {
					a.VLshlrevB32(tmpVal, rdna4.SImm(bIdx*8), tmpVal)
				}
				a.VOrB32(dst+w, rdna4.VReg(dst+w), tmpVal)
			}
		}
	} else {
		// Pack 2x16-bit into dst+w (w=0..3)
		for w := uint32(0); w < 4; w++ {
			a.VMovB32(dst+w, rdna4.SImm(0))
			for hIdx := uint32(0); hIdx < 2; hIdx++ {
				ki := w*2 + hIdx
				a.VAddNcU32(tmpE, rdna4.SImm(ki), halfK)
				a.VMulLoU32(offE, rdna4.VReg(tmpE), rdna4.VReg(strideR))
				a.VAddNcU32(offE, rdna4.VReg(offE), elemOffR)
				a.VAddNcU32(offE, rdna4.VReg(offE), laneIdx)
				a.VLshlrevB32(byteOff, rdna4.SImm(1), offE)
				if isShared {
					lb := ldsBase
					if lb > 0xFFFF {
						a.VAddNcU32Lit(byteOff, lb, byteOff)
						lb = 0
					}
					a.DSLoadU16(tmpVal, byteOff, uint16(lb))
					a.SWaitDSCnt(0)
				} else {
					addr := c.vt(6)
					a.VAddCoU32(addr, rdna4.RegVccLo, rdna4.VReg(baseU64R), rdna4.VReg(byteOff))
					a.VAddCoCiU32(addr+1, rdna4.RegVccLo, rdna4.VReg(baseU64R+1), rdna4.SImm(0), rdna4.RegVccLo)
					a.GlobalLoadU16(tmpVal, addr, rdna4.VGlobalSAddrOff, 0)
					a.SWaitLoadCnt(0)
				}
				if hIdx == 1 {
					a.VLshlrevB32(tmpVal, rdna4.SImm(16), tmpVal)
				}
				a.VOrB32(dst+w, rdna4.VReg(dst+w), tmpVal)
			}
		}
	}
}

func (c *compiler) emitWMMAStore(in *Inst, isShared bool) {
	a := c.a
	var baseU64R, elemOffR, strideR, matR uint32
	var matT Type
	var ldsBase uint32
	var layout WMMALayout
	if isShared {
		ldsBase = in.ImmU32 & 0xFFFFFF
		layout = WMMALayout(in.ImmU32 >> 24)
		elemOffR, strideR, matR = c.valV(in.Args[0], 14), c.valV(in.Args[1], 16), c.valV(in.Args[2], 18)
		matT = c.b.TypeOf(in.Args[2])
	} else {
		layout = WMMALayout(in.ImmU32)
		baseU64R, elemOffR, strideR, matR = c.valV(in.Args[0], 14), c.valV(in.Args[1], 16), c.valV(in.Args[2], 18), c.valV(in.Args[3], 20)
		matT = c.b.TypeOf(in.Args[3])
	}

	// On gfx1201 Wave32: col = v0 & 15, rowBase = ((v0 >> 4) & 1) << 3, e = 0..7 -> (rowBase + e, col)
	col, rowBase, row, offE, byteOff := c.vt(0), c.vt(1), c.vt(2), c.vt(3), c.vt(4)
	a.VAndB32(col, rdna4.SImm(15), 0)
	a.VLshrrevB32(rowBase, rdna4.SImm(4), 0)
	a.VAndB32(rowBase, rdna4.SImm(1), rowBase)
	a.VLshlrevB32(rowBase, rdna4.SImm(3), rowBase)

	isF16 := matT == TMatC_F16
	for e := uint32(0); e < 8; e++ {
		if e == 0 {
			a.VMovB32(row, rdna4.VReg(rowBase))
		} else {
			a.VAddNcU32(row, rdna4.SImm(e), rowBase)
		}
		if layout == WMMARowMajor {
			a.VMulLoU32(offE, rdna4.VReg(row), rdna4.VReg(strideR))
			a.VAddNcU32(offE, rdna4.VReg(offE), elemOffR)
			a.VAddNcU32(offE, rdna4.VReg(offE), col)
		} else {
			a.VMulLoU32(offE, rdna4.VReg(col), rdna4.VReg(strideR))
			a.VAddNcU32(offE, rdna4.VReg(offE), elemOffR)
			a.VAddNcU32(offE, rdna4.VReg(offE), row)
		}

		valR := matR + e
		if isF16 {
			a.VLshlrevB32(byteOff, rdna4.SImm(1), offE)
			valR = c.vt(5)
			if (e & 1) == 0 {
				a.VMovB32(valR, rdna4.VReg(matR+(e>>1)))
			} else {
				a.VLshrrevB32(valR, rdna4.SImm(16), matR+(e>>1))
			}
		} else {
			a.VLshlrevB32(byteOff, rdna4.SImm(2), offE)
		}

		if isShared {
			lb := ldsBase
			if lb > 0xFFFF {
				a.VAddNcU32Lit(byteOff, lb, byteOff)
				lb = 0
			}
			if isF16 {
				a.DSStoreB16(byteOff, valR, uint16(lb))
			} else {
				a.DSStoreB32(byteOff, valR, uint16(lb))
			}
		} else {
			addr := c.vt(6)
			a.VAddCoU32(addr, rdna4.RegVccLo, rdna4.VReg(baseU64R), rdna4.VReg(byteOff))
			a.VAddCoCiU32(addr+1, rdna4.RegVccLo, rdna4.VReg(baseU64R+1), rdna4.SImm(0), rdna4.RegVccLo)
			if isF16 {
				a.GlobalStoreB16(addr, valR, rdna4.VGlobalSAddrOff, 0)
			} else {
				a.GlobalStoreB32(addr, valR, rdna4.VGlobalSAddrOff, 0)
			}
		}
	}
}
