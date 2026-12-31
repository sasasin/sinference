package ir

import (
	"fmt"

	"github.com/sasasin/sinference/internal/rdna4"
)

func (c *compiler) globalAddr(baseVal, offVal Val, baseScratch, offScratch uint32) (vAddr, sBase uint32) {
	offR := c.valV(offVal, offScratch)
	if sr := c.argSReg[baseVal]; sr >= 0 {
		return offR, uint32(sr)
	}
	baseR := c.valV(baseVal, baseScratch)
	vt0 := c.vt(0)
	c.a.VAddCoU32(vt0, rdna4.RegVccLo, rdna4.VReg(baseR), rdna4.VReg(offR))
	c.a.VAddCoCiU32(vt0+1, rdna4.RegVccLo, rdna4.VReg(baseR+1), rdna4.SImm(0), rdna4.RegVccLo)
	return vt0, rdna4.VGlobalSAddrOff
}

func (c *compiler) emitGlobalMemOp(in *Inst) bool {
	switch in.Op {
	case OpGlobalLoad:
		c.emitGlobalLoad(in)
	case OpGlobalStore:
		c.emitGlobalStore(in)
	case OpGlobalAtomic:
		c.emitGlobalAtomic(in)
	default:
		return false
	}
	return true
}

func (c *compiler) emitGlobalLoad(in *Inst) {
	if (in.Flags & (MemDeviceScope | MemSystemScope)) != 0 {
		c.flushScopedStore()
	}
	a, d := c.a, c.vr(in.Dst)
	vAddr, sBase := c.globalAddr(in.Args[0], in.Args[1], 4, 2)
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
	c.markLoadDst(d, uint32(in.Type.VGPRWidth()))
}

func (c *compiler) emitGlobalStore(in *Inst) {
	a := c.a
	valR := c.valV(in.Args[2], 4)
	vAddr, sBase := c.globalAddr(in.Args[0], in.Args[1], 6, 2)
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
		c.pendingScopedStore = true
	}
}

func (c *compiler) emitGlobalAtomic(in *Inst) {
	a := c.a
	c.flushScopedStore()
	baseR, offR, valR := c.valV(in.Args[0], 4), c.valV(in.Args[1], 6), c.valV(in.Args[2], 8)
	vt0 := c.vt(0)
	a.VAddCoU32(vt0, rdna4.RegVccLo, rdna4.VReg(baseR), rdna4.VReg(offR))
	a.VAddCoCiU32(vt0+1, rdna4.RegVccLo, rdna4.VReg(baseR+1), rdna4.SImm(0), rdna4.RegVccLo)
	_, scope := memFlagsToTHScope(in.Flags, true)
	if scope == rdna4.ScopeCU {
		scope = rdna4.ScopeDEV
	}
	switch in.ImmU32 {
	case AtomicAddU32:
		a.GlobalAtomicAddU32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: scope})
		a.SWaitLoadCnt(0)
	case AtomicAddF32:
		a.GlobalAtomicAddF32(0, vt0, valR, rdna4.VGlobalSAddrOff, rdna4.AtomicOpts{Off: 0, Ret: false, Scope: scope})
		a.SWaitStoreCnt(0)
	case AtomicOrU32:
		a.GlobalAtomicOrB32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: scope})
		a.SWaitLoadCnt(0)
	case AtomicMaxU32:
		a.GlobalAtomicMaxU32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: scope})
		a.SWaitLoadCnt(0)
	case AtomicExchangeU32:
		a.GlobalAtomicSwapB32(c.vr(in.Dst), vt0, valR, rdna4.VGlobalSAddrOff, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: scope})
		a.SWaitLoadCnt(0)
	case AtomicCmpSwapU32:
		vt2 := c.vt(2)
		a.VMovB32(vt2, rdna4.VReg(valR))
		a.VMovB32(vt2+1, rdna4.VReg(c.valV(in.Args[3], 10)))
		a.GlobalAtomicCmpSwapB32(c.vr(in.Dst), vt0, vt2, rdna4.VGlobalSAddrOff, rdna4.AtomicOpts{Off: 0, Ret: true, Scope: scope})
		a.SWaitLoadCnt(0)
	}
}

func (c *compiler) adjustSharedOffset(offR, baseOff uint32) (uint32, uint16) {
	if baseOff > 0xFFFF {
		vt0 := c.vt(0)
		c.a.VAddNcU32Lit(vt0, baseOff, offR)
		return vt0, 0
	}
	return offR, uint16(baseOff)
}

func (c *compiler) emitSharedMemOp(in *Inst) (bool, error) {
	switch in.Op {
	case OpSharedLoad:
		return true, c.emitSharedLoad(in)
	case OpSharedStore:
		return true, c.emitSharedStore(in)
	case OpSharedAtomic:
		offR, off16 := c.adjustSharedOffset(c.valV(in.Args[0], 2), in.ImmU32)
		c.a.DSAddRtnU32(c.vr(in.Dst), offR, c.valV(in.Args[1], 4), off16)
		c.a.SWaitDSCnt(0)
		return true, nil
	case OpWorkgroupBarrier:
		c.flushScopedStore()
		c.a.SWaitDSCnt(0)
		c.dsWaitedSeq = c.dsSeq
		c.a.SBarrier()
		return true, nil
	case OpMemoryBarrier:
		c.a.SWaitStoreCnt(0)
		c.pendingScopedStore = false
		c.a.SWaitLoadCntDSCnt(0, 0)
		c.loadWaitedSeq = c.loadSeq
		c.dsWaitedSeq = c.dsSeq
		return true, nil
	}
	return false, nil
}

func (c *compiler) emitSharedLoad(in *Inst) error {
	a, d := c.a, c.vr(in.Dst)
	offR, off16 := c.adjustSharedOffset(c.valV(in.Args[0], 2), in.ImmU32)
	if in.Type == TU16 {
		a.DSLoadU16(d, offR, off16)
	} else {
		switch in.Type.VGPRWidth() {
		case 1:
			a.DSLoadB32(d, offR, off16)
		case 2:
			a.DSLoadB64(d, offR, off16)
		case 4:
			a.DSLoadB128(d, offR, off16)
		default:
			return fmt.Errorf("unsupported OpSharedLoad width %d", in.Type.VGPRWidth())
		}
	}
	c.markDSDst(d, uint32(in.Type.VGPRWidth()))
	return nil
}

func (c *compiler) emitSharedStore(in *Inst) error {
	a := c.a
	offR, off16 := c.adjustSharedOffset(c.valV(in.Args[0], 2), in.ImmU32)
	valR := c.valV(in.Args[1], 4)
	if c.b.TypeOf(in.Args[1]) == TU16 {
		a.DSStoreB16(offR, valR, off16)
	} else {
		switch c.b.TypeOf(in.Args[1]).VGPRWidth() {
		case 1:
			a.DSStoreB32(offR, valR, off16)
		case 2:
			a.DSStoreB64(offR, valR, off16)
		case 4:
			a.DSStoreB128(offR, valR, off16)
		default:
			return fmt.Errorf("unsupported OpSharedStore width")
		}
	}
	c.recordDSOp()
	return nil
}

func (c *compiler) emitWaveReduceU32(d, src uint32, opFn func(vdst, src0, vsrc1 uint32)) {
	a, vt0 := c.a, c.vt(0)
	a.VMovB32(d, src)
	a.VMovB32DPP(vt0, d, rdna4.DPPQuadPerm(1, 0, 3, 2))
	opFn(d, rdna4.VReg(d), vt0)
	a.VMovB32DPP(vt0, d, rdna4.DPPQuadPerm(2, 3, 0, 1))
	opFn(d, rdna4.VReg(d), vt0)
	a.DSSwizzleB32(vt0, d, 0x101F)
	a.SWaitDSCnt(0)
	opFn(d, rdna4.VReg(d), vt0)
	a.DSSwizzleB32(vt0, d, 0x201F)
	a.SWaitDSCnt(0)
	opFn(d, rdna4.VReg(d), vt0)
	a.VPermLaneX16B32(vt0, d, rdna4.SImm(0), rdna4.SImm(0))
	opFn(d, rdna4.VReg(d), vt0)
}

func (c *compiler) emitWaveOp(in *Inst) bool {
	a := c.a
	switch in.Op {
	case OpSubgroupFAdd:
		d := c.vr(in.Dst)
		a.VMovB32(d, c.valSrc0(in.Args[0], 2))
		rdna4.EmitWave32ReduceSumF32(a, d, c.vt(0))
	case OpSubgroupFMax:
		d := c.vr(in.Dst)
		a.VMovB32(d, c.valSrc0(in.Args[0], 2))
		rdna4.EmitWave32ReduceMaxF32(a, d, c.vt(0))
	case OpSubgroupUAdd:
		c.emitWaveReduceU32(c.vr(in.Dst), c.valSrc0(in.Args[0], 2), a.VAddNcU32)
	case OpSubgroupUMin:
		c.emitWaveReduceU32(c.vr(in.Dst), c.valSrc0(in.Args[0], 2), a.VMinU32)
	case OpSubgroupShuffle:
		d, vt0 := c.vr(in.Dst), c.vt(0)
		a.VLshlrevB32(vt0, rdna4.SImm(2), c.valV(in.Args[1], 4))
		a.DSBpermuteB32(d, vt0, c.valV(in.Args[0], 2))
		a.SWaitDSCnt(0)
	case OpSubgroupShuffleXor:
		d, vt0 := c.vr(in.Dst), c.vt(0)
		a.VAndB32(vt0, rdna4.SImm(31), 0)
		a.VXorB32(vt0, c.valSrc0(in.Args[1], 4), vt0)
		a.VLshlrevB32(vt0, rdna4.SImm(2), vt0)
		a.DSBpermuteB32(d, vt0, c.valV(in.Args[0], 2))
		a.SWaitDSCnt(0)
	case OpSubgroupExclusiveAddU32:
		c.emitWave32Scan(c.vr(in.Dst), c.valV(in.Args[0], 6), false, true)
	case OpSubgroupInclusiveAddF32:
		c.emitWave32Scan(c.vr(in.Dst), c.valV(in.Args[0], 6), true, false)
	case OpSubgroupBarrier:
		a.SWaitDSCnt(0)
		c.dsWaitedSeq = c.dsSeq
	default:
		return false
	}
	return true
}

func (c *compiler) emitWMMAOp(in *Inst) (bool, error) {
	a := c.a
	switch in.Op {
	case OpWMMAZero:
		d := c.vr(in.Dst)
		for i := range in.Type.VGPRWidth() {
			a.VMovB32(d+uint32(i), rdna4.SImm(0))
		}
	case OpWMMALoadShared:
		c.emitWMMALoad(in, true)
	case OpWMMALoadGlobal:
		c.emitWMMALoad(in, false)
	case OpWMMAMulAdd:
		return true, c.emitWMMAMulAdd(in)
	case OpWMMAStoreShared:
		c.emitWMMAStore(in, true)
	case OpWMMAStoreGlobal:
		c.emitWMMAStore(in, false)
	case OpWMMAExtract:
		a.VMovB32(c.vr(in.Dst), rdna4.VReg(c.valV(in.Args[0], 0)+in.ImmU32))
	case OpWMMAInsert:
		d, src := c.vr(in.Dst), c.valV(in.Args[0], 0)
		c.emitCopyVal(d, src, in.Type)
		a.VMovB32(d+in.ImmU32, c.valSrc0(in.Args[1], 2))
	default:
		return false, nil
	}
	return true, nil
}

func (c *compiler) emitWMMAMulAdd(in *Inst) error {
	a := c.a
	d, ma, mb, mc := c.vr(in.Dst), c.valV(in.Args[0], 0), c.valV(in.Args[1], 2), c.valV(in.Args[2], 4)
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
	return nil
}

func (c *compiler) emitControlFlowOp(in *Inst) (bool, error) {
	switch in.Op {
	case OpIf:
		return true, c.emitIf(in)
	case OpLoop:
		return true, c.emitLoop(in)
	case OpBreak:
		return true, c.emitLoopJump(true)
	case OpContinue:
		return true, c.emitLoopJump(false)
	case OpReturn:
		c.emitReturn()
		return true, nil
	}
	return false, nil
}

func (c *compiler) emitIf(in *Inst) error {
	a := c.a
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
		a.SAndNot1B32(sElse, sSave, condS)
		a.SCBranchExecZ(elseLbl)
	} else {
		a.SCBranchExecZ(mergeLbl)
	}

	c.cfStack = append(c.cfStack, cfFrame{execSaveSGPR: sSave})
	if err := c.emitBlock(in.Then); err != nil {
		return err
	}
	c.flushAllWaits()

	if hasElse {
		a.Label(elseLbl)
		a.SMovB32(rdna4.RegExecLo, sElse)
		a.SCBranchExecZ(mergeLbl)
		if err := c.emitBlock(in.Else); err != nil {
			return err
		}
		c.flushAllWaits()
	}

	a.Label(mergeLbl)
	a.SMovB32(rdna4.RegExecLo, sSave)
	c.cfStack = c.cfStack[:len(c.cfStack)-1]
	if hasElse {
		c.popCFSGPR()
	}
	c.popCFSGPR()
	return nil
}

func (c *compiler) emitLoop(in *Inst) error {
	a := c.a
	c.flushScopedStore()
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
	c.flushAllWaits()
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
	c.flushAllWaits()

	a.Label(stepLbl)
	a.SOrB32(rdna4.RegExecLo, rdna4.RegExecLo, sCont)
	a.SAndNot1B32(rdna4.RegExecLo, rdna4.RegExecLo, sBreak)
	a.SAndB32(rdna4.RegExecLo, rdna4.RegExecLo, sLoopSave)
	a.SCBranchExecZ(exitLbl)

	if len(in.Step) > 0 {
		if err := c.emitBlock(in.Step); err != nil {
			return err
		}
		c.flushAllWaits()
	}
	a.SBranch(headLbl)

	a.Label(exitLbl)
	a.SMovB32(rdna4.RegExecLo, sLoopSave)

	c.cfStack = c.cfStack[:len(c.cfStack)-1]
	c.popCFSGPR()
	c.popCFSGPR()
	c.popCFSGPR()
	return nil
}

func (c *compiler) emitLoopJump(isBreak bool) error {
	idx := -1
	for i := len(c.cfStack) - 1; i >= 0; i-- {
		if c.cfStack[i].isLoop {
			idx = i
			break
		}
	}
	if idx < 0 {
		if isBreak {
			return fmt.Errorf("rdna4/ir: Break outside loop")
		}
		return fmt.Errorf("rdna4/ir: Continue outside loop")
	}
	maskSGPR := c.cfStack[idx].contSGPR
	if isBreak {
		maskSGPR = c.cfStack[idx].breakSGPR
	}
	c.a.SOrB32(maskSGPR, maskSGPR, rdna4.RegExecLo)
	for i := len(c.cfStack) - 1; i > idx; i-- {
		c.a.SAndNot1B32(c.cfStack[i].execSaveSGPR, c.cfStack[i].execSaveSGPR, rdna4.RegExecLo)
	}
	c.a.SMovB32(rdna4.RegExecLo, rdna4.SImm(0))
	return nil
}

func (c *compiler) emitReturn() {
	if len(c.cfStack) == 0 {
		c.a.SWaitStoreCnt(0)
		c.a.SEndPgm()
		return
	}
	for i := len(c.cfStack) - 1; i >= 0; i-- {
		c.a.SAndNot1B32(c.cfStack[i].execSaveSGPR, c.cfStack[i].execSaveSGPR, rdna4.RegExecLo)
	}
	c.a.SMovB32(rdna4.RegExecLo, rdna4.SImm(0))
}
