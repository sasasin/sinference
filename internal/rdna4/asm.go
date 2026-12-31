package rdna4

import "fmt"

// Pure-Go RDNA4 (gfx1201) Wave32 machine code assembler.
// Every opcode and bitfield is verified against ROCm llvm-mc / llvm-objdump --mcpu=gfx1201.

// Asm accumulates 32-bit RDNA4 instruction words and resolves symbolic branch labels.
type Asm struct {
	code   []uint32
	labels map[string]int
	fixups []branchFixup
}

type branchFixup struct {
	wordIdx int
	label   string
}

func NewAsm() *Asm {
	return &Asm{labels: make(map[string]int)}
}

func (a *Asm) emit(w ...uint32) { a.code = append(a.code, w...) }

// Len returns the number of 32-bit instruction words emitted so far.
func (a *Asm) Len() int { return len(a.code) }

// Label binds a symbolic branch target to the current instruction offset.
func (a *Asm) Label(name string) {
	if _, exists := a.labels[name]; exists {
		panic(fmt.Sprintf("rdna4.Asm: duplicate label %q", name))
	}
	a.labels[name] = len(a.code)
}

// Finalize patches all relative branch displacements and returns the machine code slice.
func (a *Asm) Finalize() ([]uint32, error) {
	for _, fx := range a.fixups {
		target, ok := a.labels[fx.label]
		if !ok {
			return nil, fmt.Errorf("rdna4.Asm: undefined label %q", fx.label)
		}
		rel := target - (fx.wordIdx + 1)
		if rel < -32768 || rel > 32767 {
			return nil, fmt.Errorf("rdna4.Asm: branch out of range to %q: %d", fx.label, rel)
		}
		a.code[fx.wordIdx] = (a.code[fx.wordIdx] & 0xFFFF0000) | uint32(uint16(int16(rel)))
	}
	return a.code, nil
}

// Special register and operand encodings.
const (
	RegVccLo        uint32 = 0x6A
	RegTTmp7        uint32 = 0x73 // gfx1201 hardware workgroup_id_y (low 16/32-bit) & workgroup_id_z (high 16-bit when Z enabled)
	RegTTmp9        uint32 = 0x75 // gfx1201 hardware workgroup_id_x (32-bit)
	RegNull         uint32 = 0x7C // s_null / VGLOBAL saddr=off (64-bit VGPR address mode)
	RegExecLo       uint32 = 0x7E
	SrcLit          uint32 = 0xFF
	VGlobalSAddrOff uint32 = 0x7C
)

// Inline integer constants (0..64 -> 0x80..0xC0).
func SImm(v uint32) uint32 {
	if v <= 64 {
		return 0x80 + v
	}
	panic(fmt.Sprintf("rdna4.SImm: out of inline range 0..64: %d", v))
}

// Inline negative integer constants (-1..-16 -> 0xC1..0xD0).
func SNeg(v int32) uint32 {
	if v >= -16 && v <= -1 {
		return 0xC0 + uint32(-v)
	}
	panic(fmt.Sprintf("rdna4.SNeg: out of inline range -16..-1: %d", v))
}

// Inline float constants.
const (
	SFltPos05 uint32 = 0xF0 //  0.5
	SFltNeg05 uint32 = 0xF1 // -0.5
	SFltPos1  uint32 = 0xF2 //  1.0
	SFltNeg1  uint32 = 0xF3 // -1.0
	SFltPos2  uint32 = 0xF4 //  2.0
	SFltNeg2  uint32 = 0xF5 // -2.0
	SFltPos4  uint32 = 0xF6 //  4.0
	SFltNeg4  uint32 = 0xF7 // -4.0
)

// VReg encodes VGPR index v (0..255) for 9-bit src operands (VOP1/VOP2/VOPC/VOP3/VOP3P).
func VReg(v uint32) uint32 { return 256 + (v & 0xFF) }

// RDNA4 VGLOBAL temporal hints (TH field, bits [22:20] of word 1).
const (
	THDefault      uint32 = 0 // TH_LOAD_RT / TH_STORE_RT
	THLoadNT       uint32 = 1 // TH_LOAD_NT (non-temporal streaming load)
	THLoadHT       uint32 = 2 // TH_LOAD_HT (high-temporal)
	THLoadLU       uint32 = 3 // TH_LOAD_LU (last-use)
	THLoadNTRT     uint32 = 4 // TH_LOAD_NT_RT (L0/L1 non-temporal, L2 regular)
	THLoadRTNT     uint32 = 5 // TH_LOAD_RT_NT (L0/L1 regular, L2 non-temporal)
	THLoadNTHT     uint32 = 6 // TH_LOAD_NT_HT (L0/L1 non-temporal, L2 high-temporal)
	THStoreNT      uint32 = 1 // TH_STORE_NT (non-temporal streaming store)
	THStoreHT      uint32 = 2 // TH_STORE_HT
	THStoreNTRT    uint32 = 4 // TH_STORE_NT_RT (L0/L1 non-temporal, L2 regular)
	THStoreRTNT    uint32 = 5 // TH_STORE_RT_NT (L0/L1 regular, L2 non-temporal)
	THStoreNTHT    uint32 = 6 // TH_STORE_NT_HT (L0/L1 non-temporal, L2 high-temporal)
	THAtomicReturn uint32 = 1 // TH_ATOMIC_RETURN (returns old value into vdst)
)

// RDNA4 VGLOBAL memory scopes (SCOPE field, bits [19:18] of word 1).
const (
	ScopeCU  uint32 = 0 // SCOPE_CU
	ScopeSE  uint32 = 1 // SCOPE_SE
	ScopeDEV uint32 = 2 // SCOPE_DEV
	ScopeSYS uint32 = 3 // SCOPE_SYS
)

// =========================================================================
// Scalar Memory (SMEM, 64-bit)
// =========================================================================

func (a *Asm) smemLoad(opBits, sdst, sbase, off uint32) {
	a.emit(opBits|((sdst&0x7F)<<6)|((sbase>>1)&0x3F), 0xF8000000|(off&0xFFFFFF))
}

func (a *Asm) SLoadB32(sdst, sbase, off uint32)  { a.smemLoad(0xF4000000, sdst, sbase, off) }
func (a *Asm) SLoadB64(sdst, sbase, off uint32)  { a.smemLoad(0xF4002000, sdst, sbase, off) }
func (a *Asm) SLoadB128(sdst, sbase, off uint32) { a.smemLoad(0xF4004000, sdst, sbase, off) }
func (a *Asm) SLoadB256(sdst, sbase, off uint32) { a.smemLoad(0xF4006000, sdst, sbase, off) }
func (a *Asm) SLoadB512(sdst, sbase, off uint32) { a.smemLoad(0xF4008000, sdst, sbase, off) }

// =========================================================================
// Scalar ALU (SOP1 / SOP2 / SOPC / SOPP)
// =========================================================================

func (a *Asm) sop1(op, sdst, src0 uint32) {
	a.emit(0xBE800000 | ((sdst & 0x7F) << 16) | ((op & 0xFF) << 8) | (src0 & 0xFF))
}

func (a *Asm) SMovB32(sdst, src0 uint32)         { a.sop1(0x00, sdst, src0) }
func (a *Asm) SMovB32Lit(sdst, lit uint32)       { a.sop1(0x00, sdst, SrcLit); a.emit(lit) }
func (a *Asm) SNotB32(sdst, src0 uint32)         { a.sop1(0x1E, sdst, src0) }
func (a *Asm) SAndSaveExecB32(sdst, src0 uint32) { a.sop1(0x20, sdst, src0) }
func (a *Asm) SOrSaveExecB32(sdst, src0 uint32)  { a.sop1(0x22, sdst, src0) }

// RDNA4 SALU Float conversion instructions (SOP1, gfx1201).
func (a *Asm) SCvtF32I32(sdst, src0 uint32) { a.sop1(0x64, sdst, src0) }
func (a *Asm) SCvtF32U32(sdst, src0 uint32) { a.sop1(0x65, sdst, src0) }
func (a *Asm) SCvtI32F32(sdst, src0 uint32) { a.sop1(0x66, sdst, src0) }
func (a *Asm) SCvtU32F32(sdst, src0 uint32) { a.sop1(0x67, sdst, src0) }
func (a *Asm) SCvtF16F32(sdst, src0 uint32) { a.sop1(0x68, sdst, src0) }
func (a *Asm) SCvtF32F16(sdst, src0 uint32) { a.sop1(0x69, sdst, src0) }

func (a *Asm) sop2(op, sdst, src0, src1 uint32) {
	a.emit(0x80000000 | ((op & 0x7F) << 23) | ((sdst & 0x7F) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF))
}

func (a *Asm) SAddCoU32(sdst, src0, src1 uint32)   { a.sop2(0x00, sdst, src0, src1) }
func (a *Asm) SSubCoU32(sdst, src0, src1 uint32)   { a.sop2(0x01, sdst, src0, src1) }
func (a *Asm) SAddCoI32(sdst, src0, src1 uint32)   { a.sop2(0x02, sdst, src0, src1) }
func (a *Asm) SSubCoI32(sdst, src0, src1 uint32)   { a.sop2(0x03, sdst, src0, src1) }
func (a *Asm) SAddCoCiU32(sdst, src0, src1 uint32) { a.sop2(0x04, sdst, src0, src1) }
func (a *Asm) SSubCoCiU32(sdst, src0, src1 uint32) { a.sop2(0x05, sdst, src0, src1) }
func (a *Asm) SLshlB32(sdst, src0, src1 uint32)    { a.sop2(0x08, sdst, src0, src1) }
func (a *Asm) SLshrB32(sdst, src0, src1 uint32)    { a.sop2(0x0A, sdst, src0, src1) }
func (a *Asm) SAshrI32(sdst, src0, src1 uint32)    { a.sop2(0x0C, sdst, src0, src1) }
func (a *Asm) SMinI32(sdst, src0, src1 uint32)     { a.sop2(0x12, sdst, src0, src1) }
func (a *Asm) SMinU32(sdst, src0, src1 uint32)     { a.sop2(0x13, sdst, src0, src1) }
func (a *Asm) SMaxI32(sdst, src0, src1 uint32)     { a.sop2(0x14, sdst, src0, src1) }
func (a *Asm) SMaxU32(sdst, src0, src1 uint32)     { a.sop2(0x15, sdst, src0, src1) }
func (a *Asm) SAndB32(sdst, src0, src1 uint32)     { a.sop2(0x16, sdst, src0, src1) }
func (a *Asm) SOrB32(sdst, src0, src1 uint32)      { a.sop2(0x18, sdst, src0, src1) }
func (a *Asm) SXorB32(sdst, src0, src1 uint32)     { a.sop2(0x1A, sdst, src0, src1) }
func (a *Asm) SAndNot1B32(sdst, src0, src1 uint32) { a.sop2(0x22, sdst, src0, src1) } // sdst = src0 & ~src1
func (a *Asm) SMulI32(sdst, src0, src1 uint32)     { a.sop2(0x2C, sdst, src0, src1) }
func (a *Asm) SMulHiU32(sdst, src0, src1 uint32)   { a.sop2(0x2D, sdst, src0, src1) }
func (a *Asm) SMulHiI32(sdst, src0, src1 uint32)   { a.sop2(0x2E, sdst, src0, src1) }
func (a *Asm) SCSelectB32(sdst, src0, src1 uint32) { a.sop2(0x30, sdst, src0, src1) }

// RDNA4 SALU Float ALU instructions (SOP2, gfx1201).
func (a *Asm) SAddF32(sdst, src0, src1 uint32)    { a.sop2(0x40, sdst, src0, src1) }
func (a *Asm) SSubF32(sdst, src0, src1 uint32)    { a.sop2(0x41, sdst, src0, src1) }
func (a *Asm) SMinNumF32(sdst, src0, src1 uint32) { a.sop2(0x42, sdst, src0, src1) }
func (a *Asm) SMaxNumF32(sdst, src0, src1 uint32) { a.sop2(0x43, sdst, src0, src1) }
func (a *Asm) SMulF32(sdst, src0, src1 uint32)    { a.sop2(0x44, sdst, src0, src1) }
func (a *Asm) SFmacF32(sdst, src0, src1 uint32)   { a.sop2(0x47, sdst, src0, src1) }

func (a *Asm) SAddCoU32Lit(sdst, src0, lit uint32) { a.sop2(0x00, sdst, src0, SrcLit); a.emit(lit) }
func (a *Asm) SSubCoU32Lit(sdst, src0, lit uint32) { a.sop2(0x01, sdst, src0, SrcLit); a.emit(lit) }
func (a *Asm) SMulI32Lit(sdst, src0, lit uint32)   { a.sop2(0x2C, sdst, src0, SrcLit); a.emit(lit) }
func (a *Asm) SAndB32Lit(sdst, src0, lit uint32)   { a.sop2(0x16, sdst, src0, SrcLit); a.emit(lit) }

func (a *Asm) sopc(op, src0, src1 uint32) {
	a.emit(0xBF000000 | ((op & 0x7F) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF))
}

func (a *Asm) SCmpEqI32(src0, src1 uint32) { a.sopc(0x00, src0, src1) }
func (a *Asm) SCmpLgI32(src0, src1 uint32) { a.sopc(0x01, src0, src1) }
func (a *Asm) SCmpGtI32(src0, src1 uint32) { a.sopc(0x02, src0, src1) }
func (a *Asm) SCmpGeI32(src0, src1 uint32) { a.sopc(0x03, src0, src1) }
func (a *Asm) SCmpLtI32(src0, src1 uint32) { a.sopc(0x04, src0, src1) }
func (a *Asm) SCmpLeI32(src0, src1 uint32) { a.sopc(0x05, src0, src1) }
func (a *Asm) SCmpEqU32(src0, src1 uint32) { a.sopc(0x06, src0, src1) }
func (a *Asm) SCmpLgU32(src0, src1 uint32) { a.sopc(0x07, src0, src1) }
func (a *Asm) SCmpGtU32(src0, src1 uint32) { a.sopc(0x08, src0, src1) }
func (a *Asm) SCmpGeU32(src0, src1 uint32) { a.sopc(0x09, src0, src1) }
func (a *Asm) SCmpLtU32(src0, src1 uint32) { a.sopc(0x0A, src0, src1) }
func (a *Asm) SCmpLeU32(src0, src1 uint32) { a.sopc(0x0B, src0, src1) }
func (a *Asm) SCmpLtF32(src0, src1 uint32) { a.sopc(0x41, src0, src1) }
func (a *Asm) SCmpGtF32(src0, src1 uint32) { a.sopc(0x44, src0, src1) }
func (a *Asm) SCmpLtU32Lit(src0, lit uint32) {
	a.sopc(0x0A, src0, SrcLit)
	a.emit(lit)
}
func (a *Asm) SCmpGeU32Lit(src0, lit uint32) {
	a.sopc(0x09, src0, SrcLit)
	a.emit(lit)
}

func (a *Asm) branch(op uint32, label string) {
	a.fixups = append(a.fixups, branchFixup{wordIdx: len(a.code), label: label})
	a.emit(op)
}

func (a *Asm) SBranch(label string)        { a.branch(0xBFA00000, label) }
func (a *Asm) SCBranchSCC0(label string)   { a.branch(0xBFA10000, label) }
func (a *Asm) SCBranchSCC1(label string)   { a.branch(0xBFA20000, label) }
func (a *Asm) SCBranchVccZ(label string)   { a.branch(0xBFA30000, label) }
func (a *Asm) SCBranchVccNZ(label string)  { a.branch(0xBFA40000, label) }
func (a *Asm) SCBranchExecZ(label string)  { a.branch(0xBFA50000, label) }
func (a *Asm) SCBranchExecNZ(label string) { a.branch(0xBFA60000, label) }

// =========================================================================
// RDNA4 Synchronization, Wait Counters, Clauses & Control
// =========================================================================

// s_delay_alu instid / instskip constants (gfx1201).
const (
	DelayNone        uint16 = 0
	DelayVALUDep1    uint16 = 1
	DelayVALUDep2    uint16 = 2
	DelayVALUDep3    uint16 = 3
	DelayVALUDep4    uint16 = 4
	DelayTrans32Dep1 uint16 = 5
	DelayTrans32Dep2 uint16 = 6
	DelayTrans32Dep3 uint16 = 7
	DelaySALUCycle1  uint16 = 9
	DelaySALUCycle2  uint16 = 10
	DelaySALUCycle3  uint16 = 11

	DelaySkipSame uint16 = 0
	DelaySkipNext uint16 = 1
	DelaySkip1    uint16 = 2
	DelaySkip2    uint16 = 3
	DelaySkip3    uint16 = 4
	DelaySkip4    uint16 = 5
)

// MakeDelayAlu packs instid0, instskip, and instid1 for s_delay_alu (0xBF87).
func MakeDelayAlu(instID0, instSkip, instID1 uint16) uint16 {
	return (instID0 & 0xF) | ((instSkip & 0x7) << 4) | ((instID1 & 0xF) << 7)
}

// s_wait_alu depctr masks and s_sendmsg constants (gfx1201).
const (
	WaitAluNoWait        uint16 = 0xFF9F
	WaitAluDepCtrSASDst0 uint16 = 0xFF9E // depctr_sa_sdst(0)
	WaitAluDepCtrVMVSrc0 uint16 = 0xFF83 // depctr_vm_vsrc(0)

	MsgDeallocVGPRs uint16 = 3
)

// MakeWaitAlu packs depctr_va_vdst (0..15), depctr_vm_vsrc (0..7), and depctr_sa_sdst (0..1)
// for s_wait_alu (0xBF88), keeping all other dependency counters at max (no-wait).
func MakeWaitAlu(vaVdst, vmVsrc, saSdst uint16) uint16 {
	v := WaitAluNoWait &^ (0xF000 | 0x001C | 0x0001)
	v |= (vaVdst & 0xF) << 12
	v |= (vmVsrc & 0x7) << 2
	v |= saSdst & 0x1
	return v
}

func (a *Asm) SNop(n uint16)          { a.emit(0xBF800000 | uint32(n&0xF)) }
func (a *Asm) SSleep(n uint16)        { a.emit(0xBF830000 | uint32(n&0x7F)) }
func (a *Asm) SClause(nMinus1 uint16) { a.emit(0xBF850000 | uint32(nMinus1&0x3F)) }
func (a *Asm) SDelayAlu(simm uint16)  { a.emit(0xBF870000 | uint32(simm)) }
func (a *Asm) SWaitAlu(simm uint16)   { a.emit(0xBF880000 | uint32(simm)) }
func (a *Asm) SBarrierSignal()        { a.emit(0xBE804EC1) } // s_barrier_signal -1
func (a *Asm) SBarrierWait()          { a.emit(0xBF94FFFF) } // s_barrier_wait -1
func (a *Asm) SBarrier() {
	a.SBarrierSignal()
	a.SBarrierWait()
}
func (a *Asm) SEndPgm()               { a.emit(0xBFB00000) }
func (a *Asm) SSetPrio(p uint16)      { a.emit(0xBFB50000 | uint32(p&3)) }
func (a *Asm) SSendMsg(msg uint16)    { a.emit(0xBFB60000 | uint32(msg)) }
func (a *Asm) SWaitLoadCnt(n uint16)  { a.emit(0xBFC00000 | uint32(n)) }
func (a *Asm) SWaitStoreCnt(n uint16) { a.emit(0xBFC10000 | uint32(n)) }
func (a *Asm) SWaitDSCnt(n uint16)    { a.emit(0xBFC60000 | uint32(n)) }
func (a *Asm) SWaitKMCnt(n uint16)    { a.emit(0xBFC70000 | uint32(n)) }
func (a *Asm) SWaitLoadCntDSCnt(loadCnt, dsCnt uint16) {
	a.emit(0xBFC80000 | ((uint32(loadCnt) & 0x3F) << 8) | (uint32(dsCnt) & 0x3F))
}
func (a *Asm) SWaitStoreCntDSCnt(storeCnt, dsCnt uint16) {
	a.emit(0xBFC90000 | ((uint32(storeCnt) & 0x3F) << 8) | (uint32(dsCnt) & 0x3F))
}

// EmitDeallocVGPRsEpilogue releases VGPRs before waiting on stores and exiting.
// No VGPR may be read or written after SSendMsg(MsgDeallocVGPRs).
func EmitDeallocVGPRsEpilogue(a *Asm, hasDS bool) {
	if hasDS {
		a.SWaitDSCnt(0)
	}
	a.SWaitAlu(WaitAluDepCtrVMVSrc0)
	a.SSendMsg(MsgDeallocVGPRs)
	a.SWaitStoreCnt(0)
	a.SEndPgm()
}

// =========================================================================
// Vector ALU: VOP1 (32-bit, or 64-bit with literal)
// =========================================================================

func (a *Asm) vop1(op, vdst, src0 uint32) {
	a.emit(0x7E000000 | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF))
}

func (a *Asm) VMovB32(vdst, src0 uint32)           { a.vop1(0x01, vdst, src0) }
func (a *Asm) VMovB32Lit(vdst, lit uint32)         { a.vop1(0x01, vdst, SrcLit); a.emit(lit) }
func (a *Asm) VReadFirstLaneB32(sdst, vsrc uint32) { a.vop1(0x02, sdst, VReg(vsrc)) }
func (a *Asm) VCvtF32I32(vdst, src0 uint32)        { a.vop1(0x05, vdst, src0) }
func (a *Asm) VCvtF32U32(vdst, src0 uint32)        { a.vop1(0x06, vdst, src0) }
func (a *Asm) VCvtU32F32(vdst, src0 uint32)        { a.vop1(0x07, vdst, src0) }
func (a *Asm) VCvtI32F32(vdst, src0 uint32)        { a.vop1(0x08, vdst, src0) }
func (a *Asm) VCvtF16F32(vdst, src0 uint32)        { a.vop1(0x0A, vdst, src0) }
func (a *Asm) VCvtF32F16(vdst, src0 uint32)        { a.vop1(0x0B, vdst, src0) }
func (a *Asm) VCvtI32F64(vdst, src0 uint32)        { a.vop1(0x03, vdst, src0) }
func (a *Asm) VCvtF64I32(vdst, src0 uint32)        { a.vop1(0x04, vdst, src0) }
func (a *Asm) VCvtF32F64(vdst, src0 uint32)        { a.vop1(0x0F, vdst, src0) }
func (a *Asm) VCvtF64F32(vdst, src0 uint32)        { a.vop1(0x10, vdst, src0) }
func (a *Asm) VCvtU32F64(vdst, src0 uint32)        { a.vop1(0x15, vdst, src0) }
func (a *Asm) VCvtF64U32(vdst, src0 uint32)        { a.vop1(0x16, vdst, src0) }
func (a *Asm) VTruncF32(vdst, src0 uint32)         { a.vop1(0x21, vdst, src0) }
func (a *Asm) VRndneF32(vdst, src0 uint32)         { a.vop1(0x23, vdst, src0) }
func (a *Asm) VFloorF32(vdst, src0 uint32)         { a.vop1(0x24, vdst, src0) }
func (a *Asm) VExpF32(vdst, src0 uint32)           { a.vop1(0x25, vdst, src0) }
func (a *Asm) VLogF32(vdst, src0 uint32)           { a.vop1(0x27, vdst, src0) }
func (a *Asm) VRcpF32(vdst, src0 uint32)           { a.vop1(0x2A, vdst, src0) }
func (a *Asm) VRsqF32(vdst, src0 uint32)           { a.vop1(0x2E, vdst, src0) }
func (a *Asm) VRcpF64(vdst, src0 uint32)           { a.vop1(0x2F, vdst, src0) }
func (a *Asm) VSqrtF32(vdst, src0 uint32)          { a.vop1(0x33, vdst, src0) }
func (a *Asm) VSqrtF64(vdst, src0 uint32)          { a.vop1(0x34, vdst, src0) }
func (a *Asm) VSinF32(vdst, src0 uint32)           { a.vop1(0x35, vdst, src0) }
func (a *Asm) VCosF32(vdst, src0 uint32)           { a.vop1(0x36, vdst, src0) }
func (a *Asm) VNotB32(vdst, src0 uint32)           { a.vop1(0x37, vdst, src0) }

// =========================================================================
// Vector ALU: VOP2 (32-bit, or 64-bit with literal)
// =========================================================================

func (a *Asm) vop2(op, vdst, src0, vsrc1 uint32) {
	a.emit(((op & 0x3F) << 25) | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF))
}

func (a *Asm) VCndMaskB32(vdst, src0, vsrc1 uint32)     { a.vop2(0x01, vdst, src0, vsrc1) }
func (a *Asm) VAddF32(vdst, src0, vsrc1 uint32)         { a.vop2(0x03, vdst, src0, vsrc1) }
func (a *Asm) VAddF32Lit(vdst, lit, vsrc1 uint32)       { a.vop2(0x03, vdst, SrcLit, vsrc1); a.emit(lit) }
func (a *Asm) VSubF32(vdst, src0, vsrc1 uint32)         { a.vop2(0x04, vdst, src0, vsrc1) }
func (a *Asm) VSubRevF32(vdst, src0, vsrc1 uint32)      { a.vop2(0x05, vdst, src0, vsrc1) }
func (a *Asm) VMulF32(vdst, src0, vsrc1 uint32)         { a.vop2(0x08, vdst, src0, vsrc1) }
func (a *Asm) VMulF32Lit(vdst, lit, vsrc1 uint32)       { a.vop2(0x08, vdst, SrcLit, vsrc1); a.emit(lit) }
func (a *Asm) VMulI32I24(vdst, src0, vsrc1 uint32)      { a.vop2(0x09, vdst, src0, vsrc1) }
func (a *Asm) VMulU32U24(vdst, src0, vsrc1 uint32)      { a.vop2(0x0B, vdst, src0, vsrc1) }
func (a *Asm) VAddF64(vdst, src0, vsrc1 uint32)         { a.vop2(0x02, vdst, src0, vsrc1) }
func (a *Asm) VMulF64(vdst, src0, vsrc1 uint32)         { a.vop2(0x06, vdst, src0, vsrc1) }
func (a *Asm) VMinNumF64(vdst, src0, vsrc1 uint32)      { a.vop2(0x0D, vdst, src0, vsrc1) }
func (a *Asm) VMaxNumF64(vdst, src0, vsrc1 uint32)      { a.vop2(0x0E, vdst, src0, vsrc1) }
func (a *Asm) VLshlrevB64(vdst, shift, vsrc1 uint32)    { a.vop2(0x1F, vdst, shift, vsrc1) }
func (a *Asm) VMinI32(vdst, src0, vsrc1 uint32)         { a.vop2(0x11, vdst, src0, vsrc1) }
func (a *Asm) VMaxI32(vdst, src0, vsrc1 uint32)         { a.vop2(0x12, vdst, src0, vsrc1) }
func (a *Asm) VMinU32(vdst, src0, vsrc1 uint32)         { a.vop2(0x13, vdst, src0, vsrc1) }
func (a *Asm) VMaxU32(vdst, src0, vsrc1 uint32)         { a.vop2(0x14, vdst, src0, vsrc1) }
func (a *Asm) VMinNumF32(vdst, src0, vsrc1 uint32)      { a.vop2(0x15, vdst, src0, vsrc1) }
func (a *Asm) VMaxNumF32(vdst, src0, vsrc1 uint32)      { a.vop2(0x16, vdst, src0, vsrc1) }
func (a *Asm) VLshlrevB32(vdst, shift, vsrc1 uint32)    { a.vop2(0x18, vdst, shift, vsrc1) }
func (a *Asm) VLshrrevB32(vdst, shift, vsrc1 uint32)    { a.vop2(0x19, vdst, shift, vsrc1) }
func (a *Asm) VAshrrevI32(vdst, shift, vsrc1 uint32)    { a.vop2(0x1A, vdst, shift, vsrc1) }
func (a *Asm) VAndB32(vdst, src0, vsrc1 uint32)         { a.vop2(0x1B, vdst, src0, vsrc1) }
func (a *Asm) VAndB32Lit(vdst, lit, vsrc1 uint32)       { a.vop2(0x1B, vdst, SrcLit, vsrc1); a.emit(lit) }
func (a *Asm) VOrB32(vdst, src0, vsrc1 uint32)          { a.vop2(0x1C, vdst, src0, vsrc1) }
func (a *Asm) VOrB32Lit(vdst, lit, vsrc1 uint32)        { a.vop2(0x1C, vdst, SrcLit, vsrc1); a.emit(lit) }
func (a *Asm) VXorB32(vdst, src0, vsrc1 uint32)         { a.vop2(0x1D, vdst, src0, vsrc1) }
func (a *Asm) VAddNcU32(vdst, src0, vsrc1 uint32)       { a.vop2(0x25, vdst, src0, vsrc1) }
func (a *Asm) VAddNcU32Lit(vdst, lit, vsrc1 uint32)     { a.vop2(0x25, vdst, SrcLit, vsrc1); a.emit(lit) }
func (a *Asm) VSubNcU32(vdst, src0, vsrc1 uint32)       { a.vop2(0x26, vdst, src0, vsrc1) }
func (a *Asm) VSubRevNcU32(vdst, src0, vsrc1 uint32)    { a.vop2(0x27, vdst, src0, vsrc1) }
func (a *Asm) VFmacF32(vdst, src0, vsrc1 uint32)        { a.vop2(0x2B, vdst, src0, vsrc1) }
func (a *Asm) VFmacF32Lit(vdst, lit, vsrc1 uint32)      { a.vop2(0x2B, vdst, SrcLit, vsrc1); a.emit(lit) }
func (a *Asm) VCvtPkRtzF16F32(vdst, src0, vsrc1 uint32) { a.vop2(0x2F, vdst, src0, vsrc1) }

// =========================================================================
// Vector Compare: VOPC (32-bit, writes vcc_lo)
// Note: v_cmp_OP src0, vsrc1 evaluates (src0 OP vsrc1).
// =========================================================================

func (a *Asm) vopc(op, src0, vsrc1 uint32) {
	a.emit(0x7C000000 | ((op & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF))
}

func (a *Asm) VCmpLtF32(src0, vsrc1 uint32)  { a.vopc(0x11, src0, vsrc1) }
func (a *Asm) VCmpEqF32(src0, vsrc1 uint32)  { a.vopc(0x12, src0, vsrc1) }
func (a *Asm) VCmpLeF32(src0, vsrc1 uint32)  { a.vopc(0x13, src0, vsrc1) }
func (a *Asm) VCmpGtF32(src0, vsrc1 uint32)  { a.vopc(0x14, src0, vsrc1) }
func (a *Asm) VCmpGeF32(src0, vsrc1 uint32)  { a.vopc(0x16, src0, vsrc1) }
func (a *Asm) VCmpNeqF32(src0, vsrc1 uint32) { a.vopc(0x1D, src0, vsrc1) }

func (a *Asm) VCmpLtI32(src0, vsrc1 uint32) { a.vopc(0x41, src0, vsrc1) }
func (a *Asm) VCmpEqI32(src0, vsrc1 uint32) { a.vopc(0x42, src0, vsrc1) }
func (a *Asm) VCmpLeI32(src0, vsrc1 uint32) { a.vopc(0x43, src0, vsrc1) }
func (a *Asm) VCmpGtI32(src0, vsrc1 uint32) { a.vopc(0x44, src0, vsrc1) }
func (a *Asm) VCmpNeI32(src0, vsrc1 uint32) { a.vopc(0x45, src0, vsrc1) }
func (a *Asm) VCmpGeI32(src0, vsrc1 uint32) { a.vopc(0x46, src0, vsrc1) }

func (a *Asm) VCmpLtU32(src0, vsrc1 uint32) { a.vopc(0x49, src0, vsrc1) }
func (a *Asm) VCmpEqU32(src0, vsrc1 uint32) { a.vopc(0x4A, src0, vsrc1) }
func (a *Asm) VCmpLeU32(src0, vsrc1 uint32) { a.vopc(0x4B, src0, vsrc1) }
func (a *Asm) VCmpGtU32(src0, vsrc1 uint32) { a.vopc(0x4C, src0, vsrc1) }
func (a *Asm) VCmpNeU32(src0, vsrc1 uint32) { a.vopc(0x4D, src0, vsrc1) }
func (a *Asm) VCmpGeU32(src0, vsrc1 uint32) { a.vopc(0x4E, src0, vsrc1) }

func (a *Asm) VCmpLtF64(src0, vsrc1 uint32)  { a.vopc(0x21, src0, vsrc1) }
func (a *Asm) VCmpEqF64(src0, vsrc1 uint32)  { a.vopc(0x22, src0, vsrc1) }
func (a *Asm) VCmpLeF64(src0, vsrc1 uint32)  { a.vopc(0x23, src0, vsrc1) }
func (a *Asm) VCmpGtF64(src0, vsrc1 uint32)  { a.vopc(0x24, src0, vsrc1) }
func (a *Asm) VCmpGeF64(src0, vsrc1 uint32)  { a.vopc(0x26, src0, vsrc1) }
func (a *Asm) VCmpNeqF64(src0, vsrc1 uint32) { a.vopc(0x2D, src0, vsrc1) }

// VOPC_E64 writes the Wave32 comparison mask directly into any SGPR sdst.
func (a *Asm) VCmpE64(vopcOp, sdst, src0, src1 uint32) {
	a.vop3(vopcOp&0xFF, sdst, src0, src1, 0x80, 0)
}

// =========================================================================
// Vector ALU: VOP3 (64-bit, or 96-bit with literal)
// =========================================================================

// VOP3Mod encodes abs (bits 0..2) and neg (bits 3..5) modifiers for src0/src1/src2.
type VOP3Mod uint8

const (
	AbsSrc0 VOP3Mod = 1 << 0
	AbsSrc1 VOP3Mod = 1 << 1
	AbsSrc2 VOP3Mod = 1 << 2
	NegSrc0 VOP3Mod = 1 << 3
	NegSrc1 VOP3Mod = 1 << 4
	NegSrc2 VOP3Mod = 1 << 5
)

func (a *Asm) vop3(op10, vdst, src0, src1, src2 uint32, mod VOP3Mod) {
	absBits := uint32(mod & 0x7)
	negBits := uint32((mod >> 3) & 0x7)
	w0 := 0xD4000000 | ((op10 & 0x3FF) << 16) | (absBits << 8) | (vdst & 0xFF)
	w1 := (negBits << 29) | ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF)
	a.emit(w0, w1)
}

func (a *Asm) vop3b(op10, vdst, sdst, src0, src1, src2 uint32) {
	w0 := 0xD4000000 | ((op10 & 0x3FF) << 16) | ((sdst & 0x7F) << 8) | (vdst & 0xFF)
	w1 := ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF)
	a.emit(w0, w1)
}

func (a *Asm) VFmaF32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x213, vdst, src0, src1, src2, 0)
}
func (a *Asm) VFmaF32Mod(vdst, src0, src1, src2 uint32, mod VOP3Mod) {
	a.vop3(0x213, vdst, src0, src1, src2, mod)
}
func (a *Asm) VAddF32Mod(vdst, src0, src1 uint32, mod VOP3Mod) {
	a.vop3(0x103, vdst, src0, src1, 0x80, mod)
}
func (a *Asm) VSubF32Mod(vdst, src0, src1 uint32, mod VOP3Mod) {
	a.vop3(0x104, vdst, src0, src1, 0x80, mod)
}
func (a *Asm) VAddF64Mod(vdst, src0, src1 uint32, mod VOP3Mod) {
	a.vop3(0x102, vdst, src0, src1, 0x80, mod)
}
func (a *Asm) VMulF64Mod(vdst, src0, src1 uint32, mod VOP3Mod) {
	a.vop3(0x106, vdst, src0, src1, 0x80, mod)
}
func (a *Asm) VFmaF64(vdst, src0, src1, src2 uint32) {
	a.vop3(0x214, vdst, src0, src1, src2, 0)
}
func (a *Asm) VFmaF64Mod(vdst, src0, src1, src2 uint32, mod VOP3Mod) {
	a.vop3(0x214, vdst, src0, src1, src2, mod)
}
func (a *Asm) VMaxNumF32Mod(vdst, src0, src1 uint32, mod VOP3Mod) {
	a.vop3(0x116, vdst, src0, src1, 0x80, mod)
}
func (a *Asm) VLshrrevB64(vdst, shift, vsrc1 uint32) {
	a.vop3(0x33D, vdst, shift, vsrc1, 0x80, 0)
}
func (a *Asm) VAshrrevI64(vdst, shift, vsrc1 uint32) {
	a.vop3(0x33E, vdst, shift, vsrc1, 0x80, 0)
}
func (a *Asm) VCvtF16F32E64(vdst, src0 uint32) {
	a.vop3(0x18A, vdst, src0, 0x80, 0x80, 0)
}
func (a *Asm) VPackB32F16(vdst, src0, src1 uint32) {
	a.vop3(0x311, vdst, src0, src1, 0x80, 0)
}
func (a *Asm) VCvtF32F16E64(vdst, src0 uint32, high bool) {
	w0 := 0xD4000000 | (0x18B << 16) | (vdst & 0xFF)
	if high {
		w0 |= 1 << 11 // op_sel[0] = 1 (.h)
	}
	w1 := (0x80 << 18) | (0x80 << 9) | (src0 & 0x1FF)
	a.emit(w0, w1)
}
func (a *Asm) VCndMaskB32E64(vdst, src0, src1, ssrc2 uint32) {
	a.vop3(0x101, vdst, src0, src1, ssrc2, 0)
}
func (a *Asm) VCmpLtF32E64(sdst, src0, src1 uint32) {
	a.vop3(0x011, sdst, src0, src1, 0x80, 0)
}
func (a *Asm) VMed3NumF32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x231, vdst, src0, src1, src2, 0)
}
func (a *Asm) VMin3U32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x21B, vdst, src0, src1, src2, 0)
}
func (a *Asm) VMax3U32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x21E, vdst, src0, src1, src2, 0)
}
func (a *Asm) VMin3NumF32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x229, vdst, src0, src1, src2, 0)
}
func (a *Asm) VMax3NumF32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x22A, vdst, src0, src1, src2, 0)
}
func (a *Asm) VAdd3U32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x255, vdst, src0, src1, src2, 0)
}
func (a *Asm) VLshlOrB32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x256, vdst, src0, src1, src2, 0)
}
func (a *Asm) VAndOrB32Lit(vdst, src0, lit, src2 uint32) {
	a.vop3(0x257, vdst, src0, SrcLit, src2, 0)
	a.emit(lit)
}
func (a *Asm) VMadCoU64U32(vdst, sdst, src0, src1, src2 uint32) {
	a.vop3b(0x2FE, vdst, sdst, src0, src1, src2)
}

func (a *Asm) VMulLoU32(vdst, src0, src1 uint32) { a.vop3(0x32C, vdst, src0, src1, 0x80, 0) }
func (a *Asm) VMulLoU32Lit(vdst, src0, lit uint32) {
	a.vop3(0x32C, vdst, src0, SrcLit, 0x80, 0)
	a.emit(lit)
}
func (a *Asm) VMulHiU32(vdst, src0, src1 uint32) { a.vop3(0x32D, vdst, src0, src1, 0x80, 0) }
func (a *Asm) VMulHiI32(vdst, src0, src1 uint32) { a.vop3(0x32E, vdst, src0, src1, 0x80, 0) }
func (a *Asm) VMadU32U24(vdst, src0, src1, src2 uint32) {
	a.vop3(0x20B, vdst, src0, src1, src2, 0)
}
func (a *Asm) VMadU32U24Lit(vdst, src0, lit, src2 uint32) {
	a.vop3(0x20B, vdst, src0, SrcLit, src2, 0)
	a.emit(lit)
}
func (a *Asm) VAddCoU32(vdst, sdst, src0, src1 uint32) {
	a.vop3b(0x300, vdst, sdst, src0, src1, 0x80)
}
func (a *Asm) VSubCoU32(vdst, sdst, src0, src1 uint32) {
	a.vop3b(0x301, vdst, sdst, src0, src1, 0x80)
}
func (a *Asm) VAddCoCiU32(vdst, sdst, src0, src1, ssrc2 uint32) {
	a.vop3b(0x120, vdst, sdst, src0, src1, ssrc2)
}
func (a *Asm) VSubCoCiU32(vdst, sdst, src0, src1, ssrc2 uint32) {
	a.vop3b(0x121, vdst, sdst, src0, src1, ssrc2)
}

func (a *Asm) VBfeU32(vdst, src0, src1, src2 uint32)      { a.vop3(0x210, vdst, src0, src1, src2, 0) }
func (a *Asm) VBfeI32(vdst, src0, src1, src2 uint32)      { a.vop3(0x211, vdst, src0, src1, src2, 0) }
func (a *Asm) VBfiB32(vdst, src0, src1, src2 uint32)      { a.vop3(0x212, vdst, src0, src1, src2, 0) }
func (a *Asm) VAlignBitB32(vdst, src0, src1, src2 uint32) { a.vop3(0x216, vdst, src0, src1, src2, 0) }
func (a *Asm) VPermB32(vdst, src0, src1, src2 uint32)     { a.vop3(0x244, vdst, src0, src1, src2, 0) }
func (a *Asm) VLshlAddU32(vdst, src0, shift, src2 uint32) {
	a.vop3(0x246, vdst, src0, shift, src2, 0)
}
func (a *Asm) VAddLshlU32(vdst, src0, src1, shift uint32) {
	a.vop3(0x247, vdst, src0, src1, shift, 0)
}
func (a *Asm) VAndOrB32(vdst, src0, src1, src2 uint32) {
	a.vop3(0x257, vdst, src0, src1, src2, 0)
}
func (a *Asm) VMbcntLoU32B32(vdst, src0, src1 uint32) {
	a.vop3(0x31F, vdst, src0, src1, 0x80, 0)
}
func (a *Asm) VReadLaneB32(sdst, vsrc, lane uint32) {
	a.vop3(0x360, sdst, VReg(vsrc), lane, 0x80, 0)
}
func (a *Asm) VWriteLaneB32(vdst, ssrc, lane uint32) {
	a.vop3(0x361, vdst, ssrc, lane, 0x80, 0)
}
func (a *Asm) VPermLane16B32(vdst, vsrc0, ssrc1, ssrc2 uint32) {
	a.vop3(0x25B, vdst, VReg(vsrc0), ssrc1, ssrc2, 0)
}
func (a *Asm) VPermLaneX16B32(vdst, vsrc0, ssrc1, ssrc2 uint32) {
	a.vop3(0x25C, vdst, VReg(vsrc0), ssrc1, ssrc2, 0)
}

// =========================================================================
// VOP3P (Packed FP16, Dot-Products, and RDNA4 WMMA)
// =========================================================================

func (a *Asm) vop3p(op7, vdst, src0, src1, src2, opselHi, negLo uint32) {
	// VOP3P encoding (gfx1201):
	//   w0 = 0xCC000000 | ((op7&0x7F)<<16) | ((opselHi2)<<14) | (vdst&0xFF)
	//   w1 = ((negLo&7)<<29) | ((opselHi&3)<<27) | ((src2&0x1FF)<<18) | ((src1&0x1FF)<<9) | (src0&0x1FF)
	w0 := 0xCC000000 | ((op7 & 0x7F) << 16) | (((opselHi >> 2) & 1) << 14) | (vdst & 0xFF)
	w1 := ((negLo & 7) << 29) | ((opselHi & 3) << 27) | ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF)
	a.emit(w0, w1)
}

func (a *Asm) vop3pSel(op7, vdst, src0, src1, src2, opSel, opSelHi, negLo uint32) {
	// VOP3P encoding with op_sel bits [13:11] (gfx1201).
	w0 := 0xCC000000 | ((op7 & 0x7F) << 16) | (((opSelHi >> 2) & 1) << 14) | ((opSel & 7) << 11) | (vdst & 0xFF)
	w1 := ((negLo & 7) << 29) | ((opSelHi & 3) << 27) | ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF)
	a.emit(w0, w1)
}

func (a *Asm) VPkFmaF16(vdst, src0, src1, src2 uint32) { a.vop3p(0x0E, vdst, src0, src1, src2, 7, 0) }
func (a *Asm) VPkAddF16(vdst, src0, src1 uint32)       { a.vop3p(0x0F, vdst, src0, src1, 0x80, 7, 0) }
func (a *Asm) VPkMulF16(vdst, src0, src1 uint32)       { a.vop3p(0x10, vdst, src0, src1, 0x80, 7, 0) }
func (a *Asm) VPkMaxNumF16(vdst, src0, src1 uint32)    { a.vop3p(0x1C, vdst, src0, src1, 0x80, 7, 0) }

// Mixed-precision FMA (VOP3P, gfx1201).
// opSelHi bit i=1 marks operand i as FP16 (opSel bit i chooses hi=1/lo=0); bit i=0 marks operand i as FP32.
func (a *Asm) VFmaMixF32(vdst, src0, src1, src2, opSel, opSelHi uint32) {
	a.vop3pSel(0x20, vdst, src0, src1, src2, opSel, opSelHi, 0)
}
func (a *Asm) VFmaMixLoF16(vdst, src0, src1, src2, opSel, opSelHi uint32) {
	a.vop3pSel(0x21, vdst, src0, src1, src2, opSel, opSelHi, 0)
}
func (a *Asm) VFmaMixHiF16(vdst, src0, src1, src2, opSel, opSelHi uint32) {
	a.vop3pSel(0x22, vdst, src0, src1, src2, opSel, opSelHi, 0)
}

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
	a.vop3p(0x13, vdst, src0, src1, src2, 7, 0)
}
func (a *Asm) VDot4I32I8(vdst, src0, src1, src2 uint32) {
	a.vop3p(0x16, vdst, src0, src1, src2, 7, 3) // neg_lo:[1,1,0]
}
func (a *Asm) VDot4U32U8(vdst, src0, src1, src2 uint32) {
	a.vop3p(0x17, vdst, src0, src1, src2, 7, 0)
}
func (a *Asm) VDot8I32IU4(vdst, src0, src1, src2 uint32) {
	a.vop3p(0x18, vdst, src0, src1, src2, 7, 0)
}
func (a *Asm) VDot2F32BF16(vdst, src0, src1, src2 uint32) {
	a.vop3p(0x1A, vdst, src0, src1, src2, 7, 0)
}

// RDNA4 (gfx1201) Wave32 WMMA instructions (16x16x16):
//   - VWmmaS8:   v_wmma_i32_16x16x16_iu8 neg_lo:[1,1,0] (S8 x S8 -> S32; A/B = 2 VGPRs, C/D = 8 VGPRs)
//   - VWmmaU8S8: v_wmma_i32_16x16x16_iu8 neg_lo:[0,1,0] (U8 x S8 -> S32)
//   - VWmmaF16F32: v_wmma_f32_16x16x16_f16 (FP16 x FP16 -> F32; A/B = 4 VGPRs, C/D = 8 VGPRs)
//   - VWmmaF16F16: v_wmma_f16_16x16x16_f16 (FP16 x FP16 -> FP16; A/B = 4 VGPRs, C/D = 4 VGPRs)
//   - VWmmaBF16F32: v_wmma_f32_16x16x16_bf16 (BF16 x BF16 -> F32; A/B = 4 VGPRs, C/D = 8 VGPRs)
//   - VWmmaFP8F32: v_wmma_f32_16x16x16_fp8_fp8 (FP8 x FP8 -> F32; A/B = 2 VGPRs, C/D = 8 VGPRs)
func (a *Asm) VWmmaS8(vdst, va, vb, vc uint32) {
	a.vop3p(0x44, vdst, VReg(va), VReg(vb), VReg(vc), 7, 3)
}
func (a *Asm) VWmmaU8S8(vdst, va, vb, vc uint32) {
	a.vop3p(0x44, vdst, VReg(va), VReg(vb), VReg(vc), 7, 2)
}
func (a *Asm) VWmmaF16F32(vdst, va, vb, vc uint32) {
	a.vop3p(0x40, vdst, VReg(va), VReg(vb), VReg(vc), 7, 0)
}
func (a *Asm) VWmmaBF16F32(vdst, va, vb, vc uint32) {
	a.vop3p(0x41, vdst, VReg(va), VReg(vb), VReg(vc), 7, 0)
}
func (a *Asm) VWmmaF16F16(vdst, va, vb, vc uint32) {
	a.vop3p(0x42, vdst, VReg(va), VReg(vb), VReg(vc), 7, 0)
}
func (a *Asm) VWmmaFP8F32(vdst, va, vb, vc uint32) {
	a.vop3p(0x46, vdst, VReg(va), VReg(vb), VReg(vc), 7, 0)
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

func (a *Asm) vglobalLoad(op, vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	w0 := 0xEE000000 | ((op & 0xFF) << 14) | (sbase & 0x7F)
	w1 := (vdst & 0xFF) | ((th & 7) << 20) | ((scope & 3) << 18)
	w2 := ((uint32(off) & 0xFFFFFF) << 8) | (vaddr & 0xFF)
	a.emit(w0, w1, w2)
}

func (a *Asm) vglobalStore(op, vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	w0 := 0xEE000000 | ((op & 0xFF) << 14) | (sbase & 0x7F)
	w1 := ((vdata & 0xFF) << 23) | ((th & 7) << 20) | ((scope & 3) << 18)
	w2 := ((uint32(off) & 0xFFFFFF) << 8) | (vaddr & 0xFF)
	a.emit(w0, w1, w2)
}

func (a *Asm) vglobalAtomic(op, vdst, vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	w0 := 0xEE000000 | ((op & 0xFF) << 14) | (sbase & 0x7F)
	w1 := (vdst & 0xFF) | ((vdata & 0xFF) << 23) | ((th & 7) << 20) | ((scope & 3) << 18)
	w2 := ((uint32(off) & 0xFFFFFF) << 8) | (vaddr & 0xFF)
	a.emit(w0, w1, w2)
}

func (a *Asm) GlobalLoadU8(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x10, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadI8(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x11, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadU16(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x12, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadU16Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(0x12, vdst, vaddr, sbase, off, th, scope)
}
func (a *Asm) GlobalLoadI16(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x13, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadB32(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x14, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadB32Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(0x14, vdst, vaddr, sbase, off, th, scope)
}
func (a *Asm) GlobalLoadB64(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x15, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadB64Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(0x15, vdst, vaddr, sbase, off, th, scope)
}
func (a *Asm) GlobalLoadB96(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x16, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadB128(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x17, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadB128Ex(vdst, vaddr, sbase uint32, off int32, th, scope uint32) {
	a.vglobalLoad(0x17, vdst, vaddr, sbase, off, th, scope)
}

// Hardware-transposed global loads for WMMA fragments (gfx1201).
func (a *Asm) GlobalLoadTrB128(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x57, vdst, vaddr, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalLoadTrB64(vdst, vaddr, sbase uint32, off int32) {
	a.vglobalLoad(0x58, vdst, vaddr, sbase, off, THDefault, ScopeCU)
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
	a.vglobalStore(0x18, vaddr, vdata, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalStoreB16(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(0x19, vaddr, vdata, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalStoreB32(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(0x1A, vaddr, vdata, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalStoreB32Ex(vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	a.vglobalStore(0x1A, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalStoreB32NT(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(0x1A, vaddr, vdata, sbase, off, THStoreNT, ScopeCU)
}
func (a *Asm) GlobalStoreB64(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(0x1B, vaddr, vdata, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalStoreB64Ex(vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	a.vglobalStore(0x1B, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalStoreB128(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(0x1D, vaddr, vdata, sbase, off, THDefault, ScopeCU)
}
func (a *Asm) GlobalStoreB128Ex(vaddr, vdata, sbase uint32, off int32, th, scope uint32) {
	a.vglobalStore(0x1D, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalStoreB128NT(vaddr, vdata, sbase uint32, off int32) {
	a.vglobalStore(0x1D, vaddr, vdata, sbase, off, THStoreNT, ScopeCU)
}

// VGLOBAL Atomics
func (a *Asm) GlobalAtomicSwapB32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x33, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicCmpSwapB32(vdst, vaddr, vdataPair, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x34, vdst, vaddr, vdataPair, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicAddU32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x35, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicSubU32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x36, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicMinU32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x39, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicMaxI32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x3A, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicMaxU32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x3B, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicAndB32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x3C, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicOrB32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x3D, vdst, vaddr, vdata, sbase, off, th, scope)
}
func (a *Asm) GlobalAtomicAddF32(vdst, vaddr, vdata, sbase uint32, off int32, ret bool, scope uint32) {
	th := THDefault
	if ret {
		th = THAtomicReturn
	}
	a.vglobalAtomic(0x56, vdst, vaddr, vdata, sbase, off, th, scope)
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

// VOPD emits a 64-bit RDNA4 Dual-Issue instruction:
//
//	opX(vdstX, srcX0, vsrcX1) :: opY(vdstY, srcY0, vsrcY1)
//
// Hardware requirements verified against llvm-mc -arch=amdgcn -mcpu=gfx1201:
//   - opX must be in [0, 15] (opY-only opcodes >= 16 are invalid for opX)
//   - 32-bit literal operand (255) is unsupported in 64-bit VOPD encoding
//   - (vdstX & 1) != (vdstY & 1)
//   - src0 VGPR bank conflict: when both srcX0 and srcY0 are VGPRs (>= 256) and
//     not (mov::mov), they must be identical or differ in (reg & 3)
//   - src1 VGPR bank conflict: when neither op is mov, vsrcX1 and vsrcY1 must
//     be identical or differ in (reg & 3)
func (a *Asm) VOPD(opX, vdstX, srcX0, vsrcX1, opY, vdstY, srcY0, vsrcY1 uint32) {
	if opX > 15 {
		panic(fmt.Sprintf("VOPD: opY-only opcode %d cannot be used as opX", opX))
	}
	if srcX0 == 255 || srcY0 == 255 {
		panic(fmt.Sprintf("VOPD: 32-bit literal (255) is not supported in VOPD encoding (srcX0=%d, srcY0=%d)", srcX0, srcY0))
	}
	if (vdstX & 1) == (vdstY & 1) {
		panic(fmt.Sprintf("VOPD: dst registers must have opposite parity (vdstX=v%d, vdstY=v%d)", vdstX, vdstY))
	}
	if srcX0 >= 256 && srcY0 >= 256 && !(opX == VOPDOpMovB32 && opY == VOPDOpMovB32) {
		vX0 := srcX0 - 256
		vY0 := srcY0 - 256
		if vX0 != vY0 && (vX0&3) == (vY0&3) {
			panic(fmt.Sprintf("VOPD: src0 operands must use different VGPR banks or be identical (srcX0=v%d, srcY0=v%d)", vX0, vY0))
		}
	}
	if opX != VOPDOpMovB32 && opY != VOPDOpMovB32 {
		if vsrcX1 != vsrcY1 && (vsrcX1&3) == (vsrcY1&3) {
			panic(fmt.Sprintf("VOPD: src1 operands must use different VGPR banks or be identical (vsrcX1=v%d, vsrcY1=v%d)", vsrcX1, vsrcY1))
		}
	}
	w0 := uint32(0xC8000000) | (opX << 22) | (opY << 17) | ((vsrcX1 & 0xFF) << 9) | (srcX0 & 0x1FF)
	w1 := ((vdstX & 0xFF) << 24) | (((vdstY >> 1) & 0x7F) << 17) | ((vsrcY1 & 0xFF) << 9) | (srcY0 & 0x1FF)
	a.emit(w0)
	a.emit(w1)
}

func (a *Asm) VDualMulF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpMulF32, vdstX, srcX0, vsrcX1, VOPDOpMulF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualAddF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpAddF32, vdstX, srcX0, vsrcX1, VOPDOpAddF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualAddSubF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpAddF32, vdstX, srcX0, vsrcX1, VOPDOpSubF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualSubF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpSubF32, vdstX, srcX0, vsrcX1, VOPDOpSubF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualSubrevF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpSubrevF32, vdstX, srcX0, vsrcX1, VOPDOpSubrevF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualFmacF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpFmacF32, vdstX, srcX0, vsrcX1, VOPDOpFmacF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualFmacSubF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpFmacF32, vdstX, srcX0, vsrcX1, VOPDOpSubF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualMovB32(vdstX, srcX0, vdstY, srcY0 uint32) {
	a.VOPD(VOPDOpMovB32, vdstX, srcX0, 0, VOPDOpMovB32, vdstY, srcY0, 0)
}

func (a *Asm) VDualCndMaskB32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpCndMaskB32, vdstX, srcX0, vsrcX1, VOPDOpCndMaskB32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualMaxNumF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpMaxNumF32, vdstX, srcX0, vsrcX1, VOPDOpMaxNumF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualMinNumF32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpMinNumF32, vdstX, srcX0, vsrcX1, VOPDOpMinNumF32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualDot2AccF32F16(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpDot2AccF32F16, vdstX, srcX0, vsrcX1, VOPDOpDot2AccF32F16, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualDot2AccF32BF16(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpDot2AccF32BF16, vdstX, srcX0, vsrcX1, VOPDOpDot2AccF32BF16, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualFmacAddNcU32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpFmacF32, vdstX, srcX0, vsrcX1, VOPDOpAddNcU32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualFmacLshlrevB32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpFmacF32, vdstX, srcX0, vsrcX1, VOPDOpLshlrevB32, vdstY, srcY0, vsrcY1)
}

func (a *Asm) VDualFmacAndB32(vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1 uint32) {
	a.VOPD(VOPDOpFmacF32, vdstX, srcX0, vsrcX1, VOPDOpAndB32, vdstY, srcY0, vsrcY1)
}
