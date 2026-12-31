package ir

import "fmt"

type livenessInfo struct {
	valStart []int
	valEnd   []int
	locStart []int
	locEnd   []int
	pos      int
}

func newLivenessInfo(nVals, nLocals int) *livenessInfo {
	lv := &livenessInfo{
		valStart: make([]int, nVals),
		valEnd:   make([]int, nVals),
		locStart: make([]int, nLocals),
		locEnd:   make([]int, nLocals),
	}
	for i := range lv.valStart {
		lv.valStart[i] = -1
		lv.valEnd[i] = -1
	}
	for i := range lv.locStart {
		lv.locStart[i] = -1
		lv.locEnd[i] = -1
	}
	return lv
}

func (lv *livenessInfo) touchLocal(lid, p int) {
	if lv.locStart[lid] < 0 {
		lv.locStart[lid] = p
	}
	if p > lv.locEnd[lid] {
		lv.locEnd[lid] = p
	}
}

func (c *compiler) allocateRegisters() error {
	nVals := len(c.b.vals)
	nLocals := len(c.b.locals)

	useCount := make([]int, nVals)
	hasHeavyScratch := c.scanFeatures(c.b.root, useCount)
	c.coalesceBlock(c.b.root, useCount)

	lv := newLivenessInfo(nVals, nLocals)
	c.walkLiveness(c.b.root, lv)

	nextArgS := c.assignArgSGPRs(lv.valStart, nVals)
	vRanges, sRanges := c.buildLiveRanges(lv, nVals, nLocals)
	return c.assignPhysicalRegs(vRanges, sRanges, nextArgS, hasHeavyScratch)
}

func (c *compiler) scanFeatures(insts []Inst, useCount []int) bool {
	heavy := false
	for i := range insts {
		in := &insts[i]
		for _, arg := range in.Args {
			if arg != 0 {
				useCount[arg]++
			}
		}
		if c.scanOpFeature(in, useCount) {
			heavy = true
		}
	}
	return heavy
}

func (c *compiler) scanOpFeature(in *Inst, useCount []int) bool {
	switch in.Op {
	case OpWMMALoadShared, OpWMMALoadGlobal, OpWMMAStoreShared, OpWMMAStoreGlobal:
		c.hasWMMA = true
	case OpUDiv, OpUMod, OpSDiv, OpFDiv64:
		return true
	case OpIf:
		h1 := c.scanFeatures(in.Then, useCount)
		h2 := c.scanFeatures(in.Else, useCount)
		return h1 || h2
	case OpLoop:
		h1 := c.scanFeatures(in.Cond, useCount)
		if in.CondVal != 0 {
			useCount[in.CondVal]++
		}
		h2 := c.scanFeatures(in.Body, useCount)
		h3 := c.scanFeatures(in.Step, useCount)
		return h1 || h2 || h3
	}
	return false
}

func storesLocalIn(insts []Inst, lid uint32) bool {
	for i := range insts {
		in := &insts[i]
		if in.Op == OpLocalStore && in.LocalID == lid {
			return true
		}
		if in.Op == OpIf && (storesLocalIn(in.Then, lid) || storesLocalIn(in.Else, lid)) {
			return true
		}
		if in.Op == OpLoop && (storesLocalIn(in.Cond, lid) || storesLocalIn(in.Body, lid) || storesLocalIn(in.Step, lid)) {
			return true
		}
	}
	return false
}

func countUsesIn(insts []Inst, v Val) int {
	cnt := 0
	for i := range insts {
		in := &insts[i]
		for _, arg := range in.Args {
			if arg == v {
				cnt++
			}
		}
		switch in.Op {
		case OpIf:
			cnt += countUsesIn(in.Then, v) + countUsesIn(in.Else, v)
		case OpLoop:
			cnt += countUsesIn(in.Cond, v) + countUsesIn(in.Body, v) + countUsesIn(in.Step, v)
			if in.CondVal == v {
				cnt++
			}
		}
	}
	return cnt
}

func (c *compiler) isInPlaceSafeOp(in *Inst, lid uint32) bool {
	switch in.Op {
	case OpWMMAMulAdd:
		return c.localAlias[in.Args[0]] != int(lid) && c.localAlias[in.Args[1]] != int(lid)
	case OpWMMAZero,
		OpIAdd, OpISub, OpIMul, OpShl, OpShr, OpAShr,
		OpBitAnd, OpBitOr, OpBitXor, OpBitNot, OpSNeg,
		OpUMin, OpUMax, OpSMin, OpSMax,
		OpBitFieldUExtract, OpBitFieldSExtract,
		OpFAdd, OpFSub, OpFMul, OpFDiv, OpFMA, OpFNeg, OpFAbs,
		OpFMin, OpFMax, OpSqrt, OpRsq, OpRcp, OpExp, OpExp2, OpLog, OpSin, OpCos,
		OpFloor, OpTrunc, OpRndne,
		OpS32ToF32, OpU32ToF32, OpF32ToS32, OpF32ToU32,
		OpPackHalf2x16, OpF32ToFP16Bits, OpUnpackFP16Low, OpUnpackFP16High,
		OpUnpackBF16Low, OpUnpackBF16High, OpSDotPacked4x8,
		OpIAddU64, OpISubU64, OpFAdd64, OpFSub64, OpFMul64, OpBitXorU64:
		return true
	case OpSelect:
		return in.Type != TBool
	}
	return false
}

// coalesceBlock applies Rule A (OpLocalLoad aliasing) and Rule B (single-use OpLocalStore in-place).
func (c *compiler) coalesceBlock(insts []Inst, useCount []int) {
	c.coalesceLocalLoads(insts, useCount)
	c.coalesceLocalStores(insts, useCount)
	for i := range insts {
		in := &insts[i]
		switch in.Op {
		case OpIf:
			c.coalesceBlock(in.Then, useCount)
			c.coalesceBlock(in.Else, useCount)
		case OpLoop:
			c.coalesceBlock(in.Cond, useCount)
			c.coalesceBlock(in.Body, useCount)
			c.coalesceBlock(in.Step, useCount)
		}
	}
}

func (c *compiler) coalesceLocalLoads(insts []Inst, useCount []int) {
	for i := range insts {
		in := &insts[i]
		if in.Op != OpLocalLoad || in.Dst == 0 || in.Type == TBool {
			continue
		}
		if c.canAliasLocalLoad(insts[i+1:], in.Dst, in.LocalID, useCount[in.Dst]) {
			c.localAlias[in.Dst] = int(in.LocalID)
		}
	}
}

func (c *compiler) canAliasLocalLoad(tail []Inst, v Val, lid uint32, total int) bool {
	if total == 0 {
		return true
	}
	found := 0
	for j := 0; j < len(tail) && found < total; j++ {
		u := countUsesIn(tail[j:j+1], v)
		if storesLocalIn(tail[j:j+1], lid) {
			if tail[j].Op == OpLocalStore && tail[j].LocalID == lid && u > 0 {
				return found+u == total
			}
			return false
		}
		found += u
	}
	return found == total
}

func (c *compiler) coalesceLocalStores(insts []Inst, useCount []int) {
	for i := 0; i+1 < len(insts); i++ {
		def := &insts[i]
		st := &insts[i+1]
		if st.Op != OpLocalStore || def.Dst == 0 || st.Args[0] != def.Dst {
			continue
		}
		v := def.Dst
		lid := st.LocalID
		if c.b.locals[lid] == TBool || def.Type == TBool || c.b.vals[v].isConst || c.b.vals[v].isArg || c.localAlias[v] >= 0 {
			continue
		}
		if useCount[v] == 1 && c.isInPlaceSafeOp(def, lid) {
			c.localAlias[v] = int(lid)
		}
	}
}

func (c *compiler) walkLiveness(insts []Inst, lv *livenessInfo) {
	for i := range insts {
		in := &insts[i]
		p := lv.pos
		lv.pos++
		c.recordInstLiveness(in, p, lv)
		switch in.Op {
		case OpIf:
			c.walkLiveness(in.Then, lv)
			c.walkLiveness(in.Else, lv)
		case OpLoop:
			c.walkLoopLiveness(in, p, lv)
		}
	}
}

func (c *compiler) recordInstLiveness(in *Inst, p int, lv *livenessInfo) {
	if in.Dst != 0 {
		if lv.valStart[in.Dst] < 0 {
			lv.valStart[in.Dst] = p
			lv.valEnd[in.Dst] = p
		}
		if lid := c.localAlias[in.Dst]; lid >= 0 {
			lv.touchLocal(lid, p)
		}
	}
	for _, arg := range in.Args {
		if arg == 0 {
			continue
		}
		if p > lv.valEnd[arg] {
			lv.valEnd[arg] = p
		}
		if lid := c.localAlias[arg]; lid >= 0 {
			lv.touchLocal(lid, p)
		}
	}
	if in.Op == OpLocalLoad || in.Op == OpLocalStore {
		lv.touchLocal(int(in.LocalID), p)
	}
}

func (c *compiler) walkLoopLiveness(in *Inst, loopStart int, lv *livenessInfo) {
	c.walkLiveness(in.Cond, lv)
	if in.CondVal != 0 && lv.pos > lv.valEnd[in.CondVal] {
		lv.valEnd[in.CondVal] = lv.pos
	}
	c.walkLiveness(in.Body, lv)
	c.walkLiveness(in.Step, lv)
	loopEnd := lv.pos
	for v := 1; v < len(lv.valStart); v++ {
		if lv.valStart[v] >= 0 && lv.valStart[v] < loopStart && lv.valEnd[v] >= loopStart && lv.valEnd[v] < loopEnd {
			lv.valEnd[v] = loopEnd
		}
	}
	for l := range lv.locStart {
		if lv.locStart[l] >= 0 && lv.locStart[l] < loopStart && lv.locEnd[l] >= loopStart && lv.locEnd[l] < loopEnd {
			lv.locEnd[l] = loopEnd
		}
	}
}

func (c *compiler) assignArgSGPRs(valStart []int, nVals int) uint32 {
	if c.b.DirectUserSGPR {
		directN := c.b.KernargSize / 4
		c.wgSBase = directN
		for v := 1; v < nVals; v++ {
			if c.b.vals[v].isArg && valStart[v] >= 0 {
				c.argSReg[v] = int(c.b.vals[v].argOff / 4)
			}
		}
		return (directN + 3 + 1) &^ 1
	}

	c.wgSBase = 2
	nextArgS := uint32(6)
	argMap := make(map[uint64]uint32)
	for v := 1; v < nVals; v++ {
		if !c.b.vals[v].isArg || valStart[v] < 0 {
			continue
		}
		is64 := c.b.vals[v].typ == TU64 || c.b.vals[v].typ == TF64
		key := uint64(c.b.vals[v].argOff) << 1
		if is64 {
			key |= 1
		}
		if sr, ok := argMap[key]; ok {
			c.argSReg[v] = int(sr)
			continue
		}
		width := uint32(1)
		if is64 {
			width = 2
			nextArgS = (nextArgS + 1) &^ 1
		}
		if nextArgS+width <= 42 {
			sr := nextArgS
			nextArgS += width
			argMap[key] = sr
			c.argSReg[v] = int(sr)
			c.argLoads = append(c.argLoads, argLoadEntry{off: c.b.vals[v].argOff, is64: is64, sreg: sr})
		}
	}
	return nextArgS
}

func (c *compiler) buildLiveRanges(lv *livenessInfo, nVals, nLocals int) (vRanges, sRanges []liveRange) {
	for v := 1; v < nVals; v++ {
		if lv.valStart[v] < 0 {
			continue
		}
		t := c.b.vals[v].typ
		if t == TVoid {
			continue
		}
		switch {
		case t == TBool:
			sRanges = append(sRanges, liveRange{id: v, width: 1, isS: true, start: lv.valStart[v], end: lv.valEnd[v]})
		case c.b.vals[v].isConst || c.argSReg[v] >= 0 || c.localAlias[v] >= 0:
			continue
		default:
			vRanges = append(vRanges, liveRange{id: v, width: t.VGPRWidth(), start: lv.valStart[v], end: lv.valEnd[v]})
		}
	}
	for l := range nLocals {
		if lv.locStart[l] < 0 {
			continue
		}
		t := c.b.locals[l]
		if t == TBool {
			sRanges = append(sRanges, liveRange{id: -(l + 1), width: 1, isS: true, start: lv.locStart[l], end: lv.locEnd[l]})
		} else {
			vRanges = append(vRanges, liveRange{id: -(l + 1), width: t.VGPRWidth(), start: lv.locStart[l], end: lv.locEnd[l]})
		}
	}
	return vRanges, sRanges
}

type activeRegItem struct {
	base  int
	width int
	end   int
}

func sortRangesByStart(ranges []liveRange) {
	for i := 1; i < len(ranges); i++ {
		k := ranges[i]
		j := i - 1
		for j >= 0 && ranges[j].start > k.start {
			ranges[j+1] = ranges[j]
			j--
		}
		ranges[j+1] = k
	}
}

func findFreeRegSlot(used []bool, startReg, limitReg, width int) int {
	align := 1
	if width >= 2 {
		align = 2
	}
	for cand := (startReg + align - 1) &^ (align - 1); cand+width <= limitReg; cand += align {
		ok := true
		for k := range width {
			if used[cand+k] {
				ok = false
				break
			}
		}
		if ok {
			return cand
		}
	}
	return -1
}

func (c *compiler) allocLinear(ranges []liveRange, startReg, limitReg int) (int, error) {
	sortRangesByStart(ranges)
	var active []activeRegItem
	used := make([]bool, limitReg)
	maxReg := startReg - 1

	for _, r := range ranges {
		n := 0
		for _, act := range active {
			if act.end < r.start {
				for k := range act.width {
					used[act.base+k] = false
				}
			} else {
				active[n] = act
				n++
			}
		}
		active = active[:n]

		base := findFreeRegSlot(used, startReg, limitReg, r.width)
		if base < 0 {
			return 0, fmt.Errorf("rdna4/ir(%s): register overflow (need width=%d, limit=%d)", c.b.Name, r.width, limitReg)
		}
		for k := range r.width {
			used[base+k] = true
		}
		if base+r.width-1 > maxReg {
			maxReg = base + r.width - 1
		}
		active = append(active, activeRegItem{base: base, width: r.width, end: r.end})
		c.recordAssignedReg(r, base)
	}
	return maxReg, nil
}

func (c *compiler) recordAssignedReg(r liveRange, base int) {
	if r.id > 0 {
		if r.isS {
			c.sReg[r.id] = base
		} else {
			c.vReg[r.id] = base
		}
		return
	}
	c.localReg[-(r.id + 1)] = base
}

func (c *compiler) assignPhysicalRegs(vRanges, sRanges []liveRange, nextArgS uint32, hasHeavyScratch bool) error {
	vStart := 1
	if c.hasWMMA {
		c.wmmaLaneV = 1
		c.wmmaHalfKV = 2
		vStart = 3
	}
	scratchReserve := 14
	if hasHeavyScratch {
		scratchReserve = 22
	}
	maxV, err := c.allocLinear(vRanges, vStart, 256-scratchReserve)
	if err != nil {
		return err
	}
	for v := 1; v < len(c.b.vals); v++ {
		if lid := c.localAlias[v]; lid >= 0 {
			c.vReg[v] = c.localReg[lid]
		}
	}
	sStart := max(int(nextArgS), 6)
	maxS, err := c.allocLinear(sRanges, sStart, 76)
	if err != nil {
		return err
	}

	c.vtBase = uint32((maxV + 2) &^ 1)
	if int(c.vtBase)+scratchReserve > 256 {
		return fmt.Errorf("rdna4/ir(%s): VGPR scratch overflow (maxV=%d, need=%d)", c.b.Name, maxV, scratchReserve)
	}
	c.maxVGPR = maxV
	if c.hasWMMA && c.maxVGPR < 2 {
		c.maxVGPR = 2
	}

	c.stBase = uint32((maxS + 2) &^ 1)
	c.cfSBase = c.stBase + 8
	c.cfSTop = c.cfSBase
	c.maxSGPR = int(c.stBase)
	return nil
}
