package spirv

// SPIR-V 1.6 Vulkan Memory Model constants for GPU-side resident workgroup barriers.
const (
	OpMemoryBarrier  uint16 = 225
	OpAtomicLoad     uint16 = 227
	OpAtomicStore    uint16 = 228
	OpAtomicExchange        uint16 = 229
	OpAtomicCompareExchange uint16 = 230

	ScopeCrossDevice uint32 = 0
	ScopeDevice      uint32 = 1

	MemSemAcquire       uint32 = 0x2
	MemSemRelease       uint32 = 0x4
	MemSemUniformMemory uint32 = 0x40
	MemSemMakeAvailable uint32 = 0x2000
	MemSemMakeVisible   uint32 = 0x4000

	MemAccessVolatile             uint32 = 0x1
	MemAccessNontemporal          uint32 = 0x4
	MemAccessMakePointerAvailable uint32 = 0x8
	MemAccessMakePointerVisible   uint32 = 0x10
	MemAccessNonPrivatePointer    uint32 = 0x20
)

// IfElse emits a structured if (cond) { thenBody() } else { elseBody() }.
func (kb *KernelBuilder) IfElse(cond uint32, thenBody, elseBody func()) {
	lblThen := kb.M.NewID()
	lblElse := kb.M.NewID()
	lblMerge := kb.M.NewID()
	kb.M.Op(OpSelectionMerge, lblMerge, 0)
	kb.M.Op(OpBranchConditional, cond, lblThen, lblElse)
	kb.Label(lblThen)
	thenBody()
	kb.M.Op(OpBranch, lblMerge)
	kb.Label(lblElse)
	elseBody()
	kb.M.Op(OpBranch, lblMerge)
	kb.Label(lblMerge)
}

// LoadF32NP loads a float32 with Aligned(4) | NonPrivatePointer so Vulkan Memory Model
// OpMemoryBarrier(Device, MakeVisible) makes cross-workgroup writes visible cleanly at L0/L1 speed.
func (kb *KernelBuilder) LoadF32NP(bufF32, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, v, p, MemAccessAligned|MemAccessNonPrivatePointer, 4)
	return v
}

// LoadF32MakeVis loads a float32 with Aligned(4) | MakePointerVisible(scope) | NonPrivatePointer
// so RDNA4 reads bypass stale GL0/GL1 cache lines when reading mid-submit CPU-written HOST_COHERENT SysRAM!
func (kb *KernelBuilder) LoadF32MakeVis(bufF32, idx, scopeID uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, v, p, MemAccessAligned|MemAccessMakePointerVisible|MemAccessNonPrivatePointer, 4, scopeID)
	return v
}

// StoreF32NP stores a float32 with Aligned(4) | NonPrivatePointer.
func (kb *KernelBuilder) StoreF32NP(bufF32, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessNonPrivatePointer, 4)
}

// LoadVec4F32NP loads a vec4<f32> with Aligned(16) | NonPrivatePointer.
func (kb *KernelBuilder) LoadVec4F32NP(bufV4, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4F32, v, p, MemAccessAligned|MemAccessNonPrivatePointer, 16)
	return v
}

// LoadVec4F32MakeVis loads a vec4<f32> with Aligned(16) | MakePointerVisible(scope) | NonPrivatePointer.
func (kb *KernelBuilder) LoadVec4F32MakeVis(bufV4, idx, scopeID uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4F32, v, p, MemAccessVolatile|MemAccessAligned|MemAccessMakePointerVisible|MemAccessNonPrivatePointer, 16, scopeID)
	return v
}

// StoreVec4F32NP stores a vec4<f32> with Aligned(16) | NonPrivatePointer.
func (kb *KernelBuilder) StoreVec4F32NP(bufV4, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessNonPrivatePointer, 16)
}

// StoreVec4F32MakeAvail stores a vec4<f32> with Aligned(16) | MakePointerAvailable(scope) | NonPrivatePointer
// so RDNA4 writes bypass GL2 straight to PCIe-coherent host memory before a subsequent atomic doorbell!
func (kb *KernelBuilder) StoreVec4F32MakeAvail(bufV4, idx, val, scopeID uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessMakePointerAvailable|MemAccessNonPrivatePointer, 16, scopeID)
}

// LoadU32NP loads a uint32 with Aligned(4) | NonPrivatePointer.
func (kb *KernelBuilder) LoadU32NP(bufU32, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, v, p, MemAccessAligned|MemAccessNonPrivatePointer, 4)
	return v
}

// LoadU32NT loads a uint32 with Aligned(4) | Nontemporal (RDNA4 TH_LOAD_NT: streams weights without evicting LUT/X from L0$!).
func (kb *KernelBuilder) LoadU32NT(bufU32, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, v, p, MemAccessAligned|MemAccessNontemporal, 4)
	return v
}

// LoadVec4U32NT loads a vec4<u32> with Aligned(16) | Nontemporal (RDNA4 TH_LOAD_NT 128-bit streaming burst!).
func (kb *KernelBuilder) LoadVec4U32NT(bufV4, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4U32, p, bufV4, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4U32, v, p, MemAccessAligned|MemAccessNontemporal, 16)
	return v
}

// StoreVec4U32NT stores a vec4<u32> with Aligned(16) | Nontemporal (RDNA4 TH_STORE_NT 128-bit streaming write!).
func (kb *KernelBuilder) StoreVec4U32NT(bufV4, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4U32, p, bufV4, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessNontemporal, 16)
}

// LoadVec4F32NT loads a vec4<f32> with Aligned(16) | Nontemporal (RDNA4 TH_LOAD_NT 128-bit streaming burst!).
func (kb *KernelBuilder) LoadVec4F32NT(bufV4, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TVec4F32, v, p, MemAccessAligned|MemAccessNontemporal, 16)
	return v
}

// StoreVec4F32NT stores a vec4<f32> with Aligned(16) | Nontemporal (RDNA4 TH_STORE_NT 128-bit streaming write!).
func (kb *KernelBuilder) StoreVec4F32NT(bufV4, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrVec4F32, p, bufV4, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessNontemporal, 16)
}

// LoadF32NT loads a float32 with Aligned(4) | Nontemporal (RDNA4 TH_LOAD_NT streaming load!).
func (kb *KernelBuilder) LoadF32NT(bufF32, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TF32, v, p, MemAccessAligned|MemAccessNontemporal, 4)
	return v
}

// StoreF32NT stores a float32 with Aligned(4) | Nontemporal (RDNA4 TH_STORE_NT streaming write!).
func (kb *KernelBuilder) StoreF32NT(bufF32, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessNontemporal, 4)
}

// StoreU32NT stores a uint32 with Aligned(4) | Nontemporal (RDNA4 TH_STORE_NT streaming write!).
func (kb *KernelBuilder) StoreU32NT(bufU32, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessNontemporal, 4)
}

// StoreU32NP stores a uint32 with Aligned(4) | NonPrivatePointer.
func (kb *KernelBuilder) StoreU32NP(bufU32, idx, val uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessNonPrivatePointer, 4)
}

// StoreU32MakeAvail stores a uint32 with Aligned(4) | MakePointerAvailable(scope) | NonPrivatePointer.
func (kb *KernelBuilder) StoreU32MakeAvail(bufU32, idx, val, scopeID uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessMakePointerAvailable|MemAccessNonPrivatePointer, 4, scopeID)
}

// StoreF32MakeAvail stores a float32 with Aligned(4) | MakePointerAvailable(scope) | NonPrivatePointer.
func (kb *KernelBuilder) StoreF32MakeAvail(bufF32, idx, val, scopeID uint32) {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrF32, p, bufF32, kb.C0, idx)
	kb.M.Op(OpStore, p, val, MemAccessAligned|MemAccessMakePointerAvailable|MemAccessNonPrivatePointer, 4, scopeID)
}

// LoadU64NP loads a uint64 with Aligned(8) | NonPrivatePointer.
func (kb *KernelBuilder) LoadU64NP(bufU64, idx uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU64, p, bufU64, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, v, p, MemAccessAligned|MemAccessNonPrivatePointer, 8)
	return v
}

// LoadU64MakeVis loads a uint64 with Aligned(8) | MakePointerVisible(scope) | NonPrivatePointer
// so CPU-written HOST_CACHED tables (e.g. ExpertTable) never read stale L0/L1/L2 cache lines.
func (kb *KernelBuilder) LoadU64MakeVis(bufU64, idx, scopeID uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU64, p, bufU64, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU64, v, p, MemAccessAligned|MemAccessMakePointerVisible|MemAccessNonPrivatePointer, 8, scopeID)
	return v
}

// LoadU32MakeVis loads a uint32 with Volatile | Aligned(4) | MakePointerVisible(scope) | NonPrivatePointer
// for read-only GPU spin-polling on CPU-written HOST_CACHED flags without LICM hoisting or RMW clobbering.
func (kb *KernelBuilder) LoadU32MakeVis(bufU32, idx, scopeID uint32) uint32 {
	p := kb.M.NewID()
	kb.M.Op(OpAccessChain, kb.PtrU32, p, bufU32, kb.C0, idx)
	v := kb.M.NewID()
	kb.M.Op(OpLoad, kb.TU32, v, p, MemAccessVolatile|MemAccessAligned|MemAccessNontemporal|MemAccessMakePointerVisible|MemAccessNonPrivatePointer, 4, scopeID)
	return v
}

// GlobalBarrierState holds SPIR-V IDs needed for lock-free sense-reversing GPU global barriers
// across a resident cooperative grid of NumWGs workgroups.
//
// Barrier buffer layout (in DEVICE_LOCAL BDA memory, zero-initialized once at startup):
//   barBuf[0]: arrival counter (u32, resets to 0 by last arriving WG)
//   barBuf[1]: monotonically increasing generation counter (u32, read at dispatch entry by each WG)
type GlobalBarrierState struct {
	KB          *KernelBuilder
	BarBufU32   uint32 // BDA ptr to u32[2]
	NumWGs      uint32 // SSA u32 value: resident workgroup count (must fit simultaneously on GPU!)
	LIdx        uint32 // LocalInvocationIndex (0..localX-1)
	GenShared   uint32 // workgroup-shared u32[1] holding next expected generation
	GenPtrElem  uint32
	CScopeDev   uint32
	CSemRelMake uint32
	CSemAcqVis  uint32
	CSemAcqRel  uint32
	CSemAcq     uint32
	CSemRel     uint32
}

// DeclareGlobalBarrier MUST be called BEFORE kb.BeginMain() so the workgroup-shared generation slot
// is included in OpEntryPoint and CapVulkanMemoryModelDeviceScope is enabled.
func DeclareGlobalBarrier(kb *KernelBuilder) *GlobalBarrierState {
	kb.M.Capability(CapVulkanMemoryModelDeviceScope)
	genSh, genPtrT := kb.DeclareWorkgroupU32(1)
	return &GlobalBarrierState{
		KB:          kb,
		GenShared:   genSh,
		GenPtrElem:  genPtrT,
		CScopeDev:   kb.M.ConstantU32(kb.TU32, ScopeDevice),
		CSemRelMake: kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory|MemSemMakeAvailable),
		CSemAcqVis:  kb.M.ConstantU32(kb.TU32, MemSemAcquire|MemSemUniformMemory|MemSemMakeVisible),
		CSemAcqRel:  kb.M.ConstantU32(kb.TU32, MemSemAcquireRelease|MemSemUniformMemory),
		CSemAcq:     kb.M.ConstantU32(kb.TU32, MemSemAcquire|MemSemUniformMemory),
		CSemRel:     kb.M.ConstantU32(kb.TU32, MemSemRelease|MemSemUniformMemory),
	}
}

// Init reads barBuf[1] once at dispatch entry so repeated dispatches reuse barBuf with ZERO host reset!
func (g *GlobalBarrierState) Init(barBufU32, numWGs, lIdx uint32) {
	kb := g.KB
	g.BarBufU32 = barBufU32
	g.NumWGs = numWGs
	g.LIdx = lIdx

	kb.If(kb.IEq(lIdx, kb.C0), func() {
		pGen := kb.M.NewID()
		kb.M.Op(OpAccessChain, kb.PtrU32, pGen, barBufU32, kb.C0, kb.C1)
		initGen := kb.M.NewID()
		kb.M.Op(OpAtomicLoad, kb.TU32, initGen, pGen, g.CScopeDev, g.CSemAcq)
		kb.StoreSharedU32(g.GenShared, g.GenPtrElem, kb.C0, initGen)
	})
	kb.WorkgroupBarrier()
}

// Sync emits a full device-wide workgroup barrier with Vulkan Memory Model MakeAvailable/MakeVisible semantics.
// Every thread in every resident workgroup MUST reach Sync uniformly.
func (g *GlobalBarrierState) Sync() {
	kb := g.KB
	// 1. Flush all prior NonPrivatePointer writes in this workgroup to Device scope (L2)
	kb.M.Op(OpMemoryBarrier, g.CScopeDev, g.CSemRelMake)
	kb.WorkgroupBarrier()

	// 2. Thread 0 performs atomic arrival & sense-reversing generation wait
	kb.If(kb.IEq(g.LIdx, kb.C0), func() {
		curGen := kb.LoadSharedU32(g.GenShared, g.GenPtrElem, kb.C0)
		nextGen := kb.IAdd(curGen, kb.C1)
		kb.StoreSharedU32(g.GenShared, g.GenPtrElem, kb.C0, nextGen)

		pCnt := kb.M.NewID()
		kb.M.Op(OpAccessChain, kb.PtrU32, pCnt, g.BarBufU32, kb.C0, kb.C0)
		pGen := kb.M.NewID()
		kb.M.Op(OpAccessChain, kb.PtrU32, pGen, g.BarBufU32, kb.C0, kb.C1)

		old := kb.M.NewID()
		kb.M.Op(OpAtomicIAdd, kb.TU32, old, pCnt, g.CScopeDev, g.CSemAcqRel, kb.C1)
		lastIdx := kb.ISub(g.NumWGs, kb.C1)

		kb.IfElse(kb.IEq(old, lastIdx), func() {
			// Last arriving workgroup: reset counter to 0, then release nextGen!
			kb.M.Op(OpAtomicStore, pCnt, g.CScopeDev, kb.C0, kb.C0)
			kb.M.Op(OpAtomicStore, pGen, g.CScopeDev, g.CSemRel, nextGen)
		}, func() {
			// Spin-wait until barBuf[1] == nextGen (with lightweight ALU backoff so idle WGs don't saturate L2 atomics)
			lblHdr := kb.M.NewID()
			lblBody := kb.M.NewID()
			lblCont := kb.M.NewID()
			lblExit := kb.M.NewID()
			kb.M.Op(OpBranch, lblHdr)
			kb.Label(lblHdr)
			seen := kb.M.NewID()
			kb.M.Op(OpAtomicLoad, kb.TU32, seen, pGen, g.CScopeDev, g.CSemAcq)
			stillWaiting := kb.INe(seen, nextGen)
			kb.M.Op(OpLoopMerge, lblExit, lblCont, LoopControlNone)
			kb.M.Op(OpBranchConditional, stillWaiting, lblBody, lblExit)
			kb.Label(lblBody)
			// ~32-cycle scalar backoff before next L2 atomic poll
			kb.ForU32(kb.C0, kb.C16, kb.C1, func(_ uint32) {})
			kb.M.Op(OpBranch, lblCont)
			kb.Label(lblCont)
			kb.M.Op(OpBranch, lblHdr)
			kb.Label(lblExit)
		})
	})

	// 3. Synchronize all threads in this workgroup and invalidate L0/L1 cache (MakeVisible)
	kb.WorkgroupBarrier()
	kb.M.Op(OpMemoryBarrier, g.CScopeDev, g.CSemAcqVis)
}

// MegaBarrierProbePushConst is the push constant for the R9700 global barrier probe shader.
type MegaBarrierProbePushConst struct {
	BarAddr  uint64
	DataAddr uint64
	NumWGs   uint32
	Stages   uint32
}

// MegaBarrierProbeShader tests cross-workgroup memory visibility & barrier latency across Stages chained stages.
// In each stage s (0..Stages-1), WG w reads Data[(w + s*17) % NumWGs] (written by a DIFFERENT WG in stage s-1!),
// adds 1, writes Data[(w + (s+1)*17) % NumWGs], and calls GlobalBarrier.Sync().
func MegaBarrierProbeShader() []uint32 {
	kb := NewKernelBuilder(128,
		[]uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32},
		[]uint32{0, 8, 16, 20},
		true,
	)
	gbar := DeclareGlobalBarrier(kb)
	kb.BeginMain(128)

	barBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	dataBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	numWGs := kb.LoadPC(2, kb.TU32)
	stages := kb.LoadPC(3, kb.TU32)

	wg := kb.WGIdX()
	lIdx := kb.LocalIdx()
	gbar.Init(barBuf, numWGs, lIdx)

	c17 := kb.M.ConstantU32(kb.TU32, 17)

	// Stage loop: alternating ping-pong slots [0..numWGs-1] and [numWGs..2*numWGs-1]
	kb.ForU32(kb.C0, stages, kb.C1, func(s uint32) {
		kb.If(kb.IEq(lIdx, kb.C0), func() {
			srcBank := kb.IMul(kb.BitAnd(s, kb.C1), numWGs)
			dstBank := kb.IMul(kb.BitAnd(kb.IAdd(s, kb.C1), kb.C1), numWGs)
			srcIdx := kb.IAdd(srcBank, kb.UMod(kb.IAdd(wg, kb.IMul(s, c17)), numWGs))
			dstIdx := kb.IAdd(dstBank, kb.UMod(kb.IAdd(wg, kb.IMul(kb.IAdd(s, kb.C1), c17)), numWGs))
			v := kb.LoadU32NP(dataBuf, srcIdx)
			kb.StoreU32NP(dataBuf, dstIdx, kb.IAdd(v, kb.C1))
		})
		gbar.Sync()
	})

	return kb.EndMain()
}
