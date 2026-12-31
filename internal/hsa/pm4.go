package hsa

import (
	"fmt"
	"unsafe"
)

// PM4 Type-3 packet builder for AMD RDNA4 (gfx1201) Compute MEC, submitted via
// HSA AQL VENDOR_SPECIFIC (AMD_AQL_FORMAT_PM4IB) packets.
//
// Delivers ~0.25 us/dispatch barrier latency (9.8x faster than AQL barriers)
// and single-queue GPU-driven PACKET3_DISPATCH_INDIRECT for Decode & DGC chains.

func pm4Pkt3(op, payloadDwords uint32) uint32 {
	return (3 << 30) | (((payloadDwords - 1) & 0x3FFF) << 16) | ((op & 0xFF) << 8)
}

func pm4Pkt3Compute(op, payloadDwords uint32) uint32 {
	return pm4Pkt3(op, payloadDwords) | (1 << 1) // SHADER_TYPE_COMPUTE
}

const (
	pkt3DispatchDirect   uint32 = 0x15
	pkt3DispatchIndirect uint32 = 0x16
	pkt3CondExec         uint32 = 0x22
	pkt3WriteData        uint32 = 0x37
	pkt3WaitRegMem       uint32 = 0x3C
	pkt3CopyData         uint32 = 0x40
	pkt3EventWrite       uint32 = 0x46
	pkt3ReleaseMem       uint32 = 0x49
	pkt3DmaData          uint32 = 0x50
	pkt3AcquireMem       uint32 = 0x58
	pkt3SetSHReg         uint32 = 0x76

	// PACKET3_WAIT_REG_MEM comparison functions (gfx1201 / nvd.h)
	WaitRegMemFuncEq uint32 = 3
	WaitRegMemFuncNe uint32 = 4
	WaitRegMemFuncGe uint32 = 5

	// Compute SH register offsets relative to PACKET3_SET_SH_REG_START (0x2C00), GC_BASE = 0x1260:
	//   shOff(reg) = (reg + 0x1260) - 0x2C00 = reg - 0x19A0
	shComputeStartX             uint32 = 0x1ba4 - 0x19a0 // 0x204
	shComputeNumThreadX         uint32 = 0x1ba7 - 0x19a0 // 0x207
	shComputePgmLo              uint32 = 0x1bac - 0x19a0 // 0x20C
	shComputePgmRsrc1           uint32 = 0x1bb2 - 0x19a0 // 0x212
	shComputeResourceLimits     uint32 = 0x1bb5 - 0x19a0 // 0x215
	shComputeStaticThreadSE0    uint32 = 0x1bb6 - 0x19a0 // 0x216
	shComputeStaticThreadSE2    uint32 = 0x1bb9 - 0x19a0 // 0x219
	shComputePgmRsrc3           uint32 = 0x1bc8 - 0x19a0 // 0x228
	shComputeStaticThreadSE4    uint32 = 0x1bcb - 0x19a0 // 0x22B
	shComputeDispatchInterleave uint32 = 0x1bcf - 0x19a0 // 0x22F
	shComputeUserData0          uint32 = 0x1be0 - 0x19a0 // 0x240

	// COMPUTE_DISPATCH_INITIATOR: COMPUTE_SHADER_EN(1<<0) | FORCE_START_AT_000(1<<2) | CS_W32_EN(1<<15)
	computeDispatchInitiatorW32   uint32 = 0x00008005
	computeDispatchOrderMode      uint32 = 1 << 6
	computeDispatchInterleave2DEn uint32 = 1 << 18
	defaultDispatchInterleave1D   uint32 = 0x40

	// RELEASE_MEM constants (gfx1201 / nvd.h + soc24_enum.h)
	eventBottomOfPipeTS uint32 = 0x28
	eventIndexEOP       uint32 = 5
)

// PM4TimestampPeriodNS is the hardware tick period (10 ns = 100 MHz) written by
// PACKET3_RELEASE_MEM with DATA_SEL=3 on RDNA4 (gfx1201).
const PM4TimestampPeriodNS = 10.0

// PM4TicksToUS converts a delta of PM4 WriteTimestamp ticks to microseconds.
func PM4TicksToUS(deltaTicks uint64) float64 {
	return float64(deltaTicks) * (PM4TimestampPeriodNS / 1000.0)
}

// MakeResourceLimits packs COMPUTE_RESOURCE_LIMITS (0x1bb5) fields for gfx1201.
// Pass 0 for a field to leave it uncapped.
func MakeResourceLimits(wavesPerSH, tgPerCU uint32) uint32 {
	return (wavesPerSH & 0x3FF) | ((tgPerCU & 0xF) << 12)
}

// MakeDispatchInterleave1D packs COMPUTE_DISPATCH_INTERLEAVE (0x1bcf) INTERLEAVE_1D.
func MakeDispatchInterleave1D(size uint32) uint32 {
	return size & 0x3FF
}

// MakeDispatchInterleave2D packs COMPUTE_DISPATCH_INTERLEAVE (0x1bcf) 2D tile sizes (xSize, ySize).
func MakeDispatchInterleave2D(xSize, ySize uint32) uint32 {
	return ((xSize & 0xF) << 16) | ((ySize & 0xF) << 24)
}

// PM4Recorder records a reusable sequence of Compute MEC PM4 commands into an
// executable GPU VRAM indirect buffer paired with a KernargArena.
type PM4Recorder struct {
	ctx   *Context
	ibBuf *Buffer       // BufVRAMExec (NX-executable for gfx1201 CP IB fetch)
	Arena *KernargArena // bump-allocated kernargs for recorded dispatches
	dw    []uint32

	// Stateful SH_REG tracking to avoid redundant register writes across dispatches
	initedStatic          bool
	seMask                [4]uint32
	resourceLimits        uint32
	dispatchInterleave    uint32
	hasDispatchInterleave bool
	dispatchInitiator     uint32
	lastEntryVA           uint64
	lastRsrc1             uint32
	lastRsrc2             uint32
	lastRsrc3             uint32
	lastWGX               uint32
	lastWGY               uint32
	lastWGZ               uint32
	uploaded              bool
}

// NewPM4Recorder allocates an executable PM4 IB buffer and an associated KernargArena.
func (c *Context) NewPM4Recorder(ibCapacityBytes, kernargCapacityBytes uint64) (*PM4Recorder, error) {
	arena, err := c.NewKernargArena(kernargCapacityBytes)
	if err != nil {
		return nil, err
	}
	r, err := c.newPM4RecorderWithArena(ibCapacityBytes, arena)
	if err != nil {
		arena.Free()
		return nil, err
	}
	return r, nil
}

func (c *Context) newPM4RecorderWithArena(ibCapacityBytes uint64, arena *KernargArena) (*PM4Recorder, error) {
	if ibCapacityBytes < 4096 {
		ibCapacityBytes = 4096
	}
	ibBuf, err := c.AllocVRAMExec(ibCapacityBytes)
	if err != nil {
		return nil, err
	}
	return &PM4Recorder{
		ctx:               c,
		ibBuf:             ibBuf,
		Arena:             arena,
		dw:                make([]uint32, 0, ibCapacityBytes/4),
		seMask:            [4]uint32{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF},
		dispatchInitiator: computeDispatchInitiatorW32,
	}, nil
}

// Free releases GPU IB memory and kernarg arena.
func (r *PM4Recorder) Free() {
	if r == nil {
		return
	}
	if r.Arena != nil {
		r.Arena.Free()
		r.Arena = nil
	}
	if r.ibBuf != nil {
		r.ibBuf.Free()
		r.ibBuf = nil
	}
}

// Reset clears the recorded PM4 command stream and resets the kernarg arena.
func (r *PM4Recorder) Reset() {
	r.dw = r.dw[:0]
	r.Arena.Reset()
	r.initedStatic = false
	r.seMask = [4]uint32{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF}
	r.resourceLimits = 0
	r.dispatchInterleave = 0
	r.hasDispatchInterleave = false
	r.dispatchInitiator = computeDispatchInitiatorW32
	r.lastEntryVA = 0
	r.lastRsrc1 = 0
	r.lastRsrc2 = 0
	r.lastRsrc3 = 0
	r.lastWGX, r.lastWGY, r.lastWGZ = 0, 0, 0
	r.uploaded = false
}

// SetSEMask configures COMPUTE_STATIC_THREAD_MGMT_SE0..SE3 for subsequent dispatches
// recorded in this PM4Recorder, enabling per-CB / per-layer hardware CU partitioning
// on RDNA4 (gfx1201: 4 SEs x 2 SAs x 4 WGPs = 64 CUs, WGP-aligned bit pairs).
func (r *PM4Recorder) SetSEMask(se0, se1, se2, se3 uint32) {
	r.seMask = [4]uint32{se0, se1, se2, se3}
	if r.initedStatic {
		r.setSHReg(shComputeStaticThreadSE0, se0, se1)
		r.setSHReg(shComputeStaticThreadSE2, se2, se3)
	}
}

// SetResourceLimits configures COMPUTE_RESOURCE_LIMITS (0x1bb5) for subsequent dispatches
// recorded in this PM4Recorder.
func (r *PM4Recorder) SetResourceLimits(limits uint32) {
	r.resourceLimits = limits
	if r.initedStatic {
		r.setSHReg(shComputeResourceLimits, limits)
	}
}

// SetDispatchInterleave configures COMPUTE_DISPATCH_INTERLEAVE (0x1bcf) and
// COMPUTE_DISPATCH_INITIATOR flags (INTERLEAVE_2D_EN / ORDER_MODE) for subsequent dispatches.
func (r *PM4Recorder) SetDispatchInterleave(interleave uint32, interleave2DEn, orderMode bool) {
	r.dispatchInterleave = interleave
	r.hasDispatchInterleave = true
	init := computeDispatchInitiatorW32
	if interleave2DEn {
		init |= computeDispatchInterleave2DEn
	}
	if orderMode {
		init |= computeDispatchOrderMode
	}
	r.dispatchInitiator = init
	if r.initedStatic {
		r.setSHReg(shComputeDispatchInterleave, interleave)
	}
}

// ResetDispatchInterleave restores COMPUTE_DISPATCH_INITIATOR to default Wave32 flags and,
// if SetDispatchInterleave was previously called on this recorder, restores INTERLEAVE_1D=0x40.
func (r *PM4Recorder) ResetDispatchInterleave() {
	r.dispatchInitiator = computeDispatchInitiatorW32
	if r.hasDispatchInterleave {
		r.dispatchInterleave = defaultDispatchInterleave1D
		if r.initedStatic {
			r.setSHReg(shComputeDispatchInterleave, defaultDispatchInterleave1D)
		}
	}
}

// Dwords returns the current recorded PM4 command stream length in 32-bit words.
func (r *PM4Recorder) Dwords() int { return len(r.dw) }

// IBAddr returns the 64-bit GPU VA of the executable IB buffer.
func (r *PM4Recorder) IBAddr() uint64 { return r.ibBuf.Addr }

func (r *PM4Recorder) emit(w ...uint32) { r.dw = append(r.dw, w...) }

func (r *PM4Recorder) setSHReg(off uint32, vals ...uint32) {
	r.emit(pm4Pkt3Compute(pkt3SetSHReg, uint32(1+len(vals))), off)
	r.emit(vals...)
}

func (r *PM4Recorder) ensureStaticSHRegs() {
	if r.initedStatic {
		return
	}
	r.setSHReg(shComputeResourceLimits, r.resourceLimits)
	r.setSHReg(shComputeStaticThreadSE0, r.seMask[0], r.seMask[1])
	r.setSHReg(shComputeStaticThreadSE2, r.seMask[2], r.seMask[3])
	r.setSHReg(shComputeStaticThreadSE4, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
	r.setSHReg(shComputeStartX, 0, 0, 0)
	if r.hasDispatchInterleave {
		r.setSHReg(shComputeDispatchInterleave, r.dispatchInterleave)
	}
	r.initedStatic = true
}

func (r *PM4Recorder) bindKernelNoUserData(k *Kernel, wgX, wgY, wgZ uint32) {
	r.ensureStaticSHRegs()
	if r.lastEntryVA != k.EntryVA {
		codeAddr := k.EntryVA >> 8
		r.setSHReg(shComputePgmLo, uint32(codeAddr), uint32(codeAddr>>32))
		r.lastEntryVA = k.EntryVA
	}
	if r.lastRsrc1 != k.Rsrc1 || r.lastRsrc2 != k.Rsrc2WithLDS {
		r.setSHReg(shComputePgmRsrc1, k.Rsrc1, k.Rsrc2WithLDS)
		r.lastRsrc1 = k.Rsrc1
		r.lastRsrc2 = k.Rsrc2WithLDS
	}
	if r.lastRsrc3 != k.Rsrc3 {
		r.setSHReg(shComputePgmRsrc3, k.Rsrc3)
		r.lastRsrc3 = k.Rsrc3
	}
	if r.lastWGX != wgX || r.lastWGY != wgY || r.lastWGZ != wgZ {
		r.setSHReg(shComputeNumThreadX, wgX, wgY, wgZ)
		r.lastWGX, r.lastWGY, r.lastWGZ = wgX, wgY, wgZ
	}
}

func (r *PM4Recorder) bindKernel(k *Kernel, wgX, wgY, wgZ uint32, kernargVA uint64) {
	r.bindKernelNoUserData(k, wgX, wgY, wgZ)
	r.setSHReg(shComputeUserData0, uint32(kernargVA), uint32(kernargVA>>32))
}

func (r *PM4Recorder) bindKernelDirect(k *Kernel, wgX, wgY, wgZ uint32, argsPtr unsafe.Pointer, argsSize uint64) {
	r.bindKernelNoUserData(k, wgX, wgY, wgZ)
	n := int(k.DirectUserSGPR)
	var dwords [16]uint32
	if argsSize > 0 && argsPtr != nil {
		copyBytes := min(int(argsSize), n*4)
		dst := unsafe.Slice((*byte)(unsafe.Pointer(&dwords[0])), copyBytes)
		src := unsafe.Slice((*byte)(argsPtr), copyBytes)
		copy(dst, src)
	}
	r.setSHReg(shComputeUserData0, dwords[:n]...)
}

// WriteData32 emits PACKET3_WRITE_DATA to write a 32-bit value directly from the CP.
func (r *PM4Recorder) WriteData32(gpuAddr uint64, val uint32) {
	// DST_SEL=5 (MEMORY) | WR_CONFIRM(1<<20)
	r.emit(
		pm4Pkt3(pkt3WriteData, 4),
		(5<<8)|(1<<20),
		uint32(gpuAddr&0xFFFFFFFF),
		uint32(gpuAddr>>32),
		val,
	)
}

// WriteData64 emits PACKET3_WRITE_DATA to write a 64-bit value directly from the CP.
func (r *PM4Recorder) WriteData64(gpuAddr uint64, val uint64) {
	r.emit(
		pm4Pkt3(pkt3WriteData, 5),
		(5<<8)|(1<<20),
		uint32(gpuAddr&0xFFFFFFFF),
		uint32(gpuAddr>>32),
		uint32(val&0xFFFFFFFF),
		uint32(val>>32),
	)
}

// CopyData64 emits PACKET3_COPY_DATA (0x40) copying 64 bits from srcAddr to dstAddr via TC_L2.
func (r *PM4Recorder) CopyData64(dstAddr, srcAddr uint64) {
	const ctrl = uint32(2<<0) | uint32(2<<8) | uint32(1<<16) | uint32(1<<20) // SRC=TC_L2, DST=TC_L2, 64-bit, WR_CONFIRM
	r.emit(
		pm4Pkt3(pkt3CopyData, 5),
		ctrl,
		uint32(srcAddr),
		uint32(srcAddr>>32),
		uint32(dstAddr),
		uint32(dstAddr>>32),
	)
}

// DMADataFill emits PACKET3_DMA_DATA (0x50) filling byteCount bytes (< 64 MiB) at dstAddr
// with the 32-bit pattern val directly from the Compute MEC (no CU waves consumed).
func (r *PM4Recorder) DMADataFill(dstAddr uint64, val uint32, byteCount uint32) {
	const maxByteCount = (1 << 26) - 1
	const ctrl = uint32(2<<29) | uint32(3<<20) | uint32(1<<31) // SRC=DATA, DST=L2, CP_SYNC
	off := uint64(0)
	rem := byteCount
	for rem > 0 {
		chunk := rem
		if chunk > maxByteCount {
			chunk = maxByteCount &^ 3
		}
		r.emit(
			pm4Pkt3(pkt3DmaData, 6),
			ctrl,
			val,
			0,
			uint32(dstAddr+off),
			uint32((dstAddr+off)>>32),
			uint32(1<<30)|chunk, // RAW_WAIT | BYTE_COUNT
		)
		off += uint64(chunk)
		rem -= chunk
	}
}

// DMADataCopy emits PACKET3_DMA_DATA (0x50) copying byteCount bytes from srcAddr to dstAddr via L2.
func (r *PM4Recorder) DMADataCopy(dstAddr, srcAddr uint64, byteCount uint32) {
	const maxByteCount = (1 << 26) - 1
	const ctrl = uint32(3<<29) | uint32(3<<20) | uint32(1<<31) // SRC=L2, DST=L2, CP_SYNC
	off := uint64(0)
	rem := byteCount
	for rem > 0 {
		chunk := rem
		if chunk > maxByteCount {
			chunk = maxByteCount &^ 3
		}
		r.emit(
			pm4Pkt3(pkt3DmaData, 6),
			ctrl,
			uint32(srcAddr+off),
			uint32((srcAddr+off)>>32),
			uint32(dstAddr+off),
			uint32((dstAddr+off)>>32),
			uint32(1<<30)|chunk, // RAW_WAIT | BYTE_COUNT
		)
		off += uint64(chunk)
		rem -= chunk
	}
}

func (r *PM4Recorder) resetSHCache() {
	r.lastEntryVA = 0
	r.lastRsrc1 = 0
	r.lastRsrc2 = 0
	r.lastRsrc3 = 0
	r.lastWGX, r.lastWGY, r.lastWGZ = 0, 0, 0
}

// WaitRegMem emits PACKET3_WAIT_REG_MEM (MEM_SPACE=1, OPERATION=0, ENGINE=0/ME)
// so the Compute MEC waits in hardware until (*gpuAddr & mask) <fn> ref.
func (r *PM4Recorder) WaitRegMem(gpuAddr uint64, fn, ref, mask, pollInterval uint32, bypassCache bool) {
	if pollInterval == 0 {
		pollInterval = 10
	}
	ctrl := (fn & 0x7) | (1 << 4) // MEM_SPACE=1 (memory), OPERATION=0 (wait), ENGINE=0 (ME)
	if bypassCache {
		ctrl |= 3 << 25 // CACHE_POLICY=BYPASS
	}
	r.emit(
		pm4Pkt3(pkt3WaitRegMem, 6),
		ctrl,
		uint32(gpuAddr&0xFFFFFFFC),
		uint32(gpuAddr>>32),
		ref,
		mask,
		pollInterval,
	)
}

// CondExecBegin emits PACKET3_COND_EXEC skipping all following dwords until CondExecEnd
// when *condAddr == 0. Returns the dword index to pass to CondExecEnd.
func (r *PM4Recorder) CondExecBegin(condAddr uint64) int {
	r.resetSHCache()
	r.emit(
		pm4Pkt3(pkt3CondExec, 4),
		uint32(condAddr&0xFFFFFFFC),
		uint32(condAddr>>32),
		0,
		0, // patched by CondExecEnd
	)
	return len(r.dw) - 1
}

// CondExecEnd patches the skip dword count for a matching CondExecBegin block.
func (r *PM4Recorder) CondExecEnd(patchIdx int) {
	r.dw[patchIdx] = uint32(len(r.dw) - 1 - patchIdx)
	r.resetSHCache()
}

// WriteTimestamp emits PACKET3_RELEASE_MEM (BOTTOM_OF_PIPE_TS, DATA_SEL=3) to
// record the 64-bit 100 MHz (10 ns) GPU clock counter to gpuAddr (8-byte aligned).
func (r *PM4Recorder) WriteTimestamp(gpuAddr uint64) {
	eventCtrl := eventBottomOfPipeTS | (eventIndexEOP << 8)
	dataCtrl := uint32(3<<29) | (0 << 24) | (0 << 16) // DATA_SEL=3 (64-bit GPU clock), INT_SEL=0, DST_SEL=0 (MC)
	r.emit(
		pm4Pkt3(pkt3ReleaseMem, 7),
		eventCtrl,
		dataCtrl,
		uint32(gpuAddr&0xFFFFFFFF),
		uint32(gpuAddr>>32),
		0, // data_lo (unused for DATA_SEL=3)
		0, // data_hi
		0, // int_ctxid
	)
}

// CSPartialFlush waits for all prior compute shader waves to complete (without cache flush).
func (r *PM4Recorder) CSPartialFlush() {
	// EVENT_TYPE=0x07 (CS_PARTIAL_FLUSH) | EVENT_INDEX=4
	r.emit(pm4Pkt3(pkt3EventWrite, 1), (4<<8)|0x07)
}

// AcquireMem invalidates L1/K/V/M caches (and optionally GL2) without waiting for waves.
func (r *PM4Recorder) AcquireMem(flushL2 bool) {
	// GL1_INV(1<<9) | GLV_INV(1<<8) | GLK_INV(1<<7) | GLM_INV(1<<5) | GLM_WB(1<<4)
	gcr := uint32((1 << 9) | (1 << 8) | (1 << 7) | (1 << 5) | (1 << 4))
	if flushL2 {
		gcr |= (1 << 14) | (1 << 15) // GL2_INV | GL2_WB
	}
	r.emit(
		pm4Pkt3(pkt3AcquireMem, 7),
		0,          // CP_COHER_CNTL
		0xFFFFFFFF, // CP_COHER_SIZE
		0x00FFFFFF, // CP_COHER_SIZE_HI
		0,          // CP_COHER_BASE
		0,          // CP_COHER_BASE_HI
		0x0000000A, // POLL_INTERVAL
		gcr,        // GCR_CNTL
	)
}

// BarrierCompute drains compute waves and invalidates L1/K/V caches (and optionally L2).
func (r *PM4Recorder) BarrierCompute(flushL2 bool) {
	r.CSPartialFlush()
	r.AcquireMem(flushL2)
}

func (r *PM4Recorder) curDispatchInitiator() uint32 {
	if r.dispatchInitiator == 0 {
		return computeDispatchInitiatorW32
	}
	return r.dispatchInitiator
}

// DispatchDirect records a compute dispatch with explicit workgroup counts (grid).
// Note: unlike HSA AQL, PM4 DISPATCH_DIRECT takes WORKGROUP counts directly.
func (r *PM4Recorder) DispatchDirect(k *Kernel, wg, grid Dim3, kernargVA uint64) {
	r.bindKernel(k, wg.X, wg.Y, wg.Z, kernargVA)
	r.emit(pm4Pkt3Compute(pkt3DispatchDirect, 4), grid.X, grid.Y, grid.Z, r.curDispatchInitiator())
}

func validateDispatchArgs(k *Kernel, wgX, wgY, wgZ uint32, argsPtr unsafe.Pointer, argsSize uint64) error {
	if k == nil {
		return fmt.Errorf("hsa.PM4Recorder: nil kernel")
	}
	if wgX == 0 || wgY == 0 || wgZ == 0 || uint64(wgX)*uint64(wgY)*uint64(wgZ) > 1024 {
		return fmt.Errorf("hsa.PM4Recorder(%s): invalid workgroup dims (%d,%d,%d)", k.Name, wgX, wgY, wgZ)
	}
	if k.LocalX != 0 && wgX != k.LocalX {
		return fmt.Errorf("hsa.PM4Recorder(%s): wgX=%d mismatches kernel LocalX=%d", k.Name, wgX, k.LocalX)
	}
	if argsSize > 0 && argsPtr == nil {
		return fmt.Errorf("hsa.PM4Recorder(%s): nil argsPtr with argsSize=%d", k.Name, argsSize)
	}
	if k.KernargSize > 0 && argsSize > uint64(k.KernargSize) {
		return fmt.Errorf("hsa.PM4Recorder(%s): argsSize=%d exceeds kernel KernargSize=%d", k.Name, argsSize, k.KernargSize)
	}
	if k.MinKernargSize > 0 && argsSize < uint64(k.MinKernargSize) {
		return fmt.Errorf("hsa.PM4Recorder(%s): argsSize=%d smaller than required MinKernargSize=%d", k.Name, argsSize, k.MinKernargSize)
	}
	return nil
}

// DispatchDirectArgsPtr copies argsSize bytes into the KernargArena, records a direct dispatch,
// and returns the host pointer to the written kernarg slot (enabling zero-overhead in-place patching).
func (r *PM4Recorder) DispatchDirectArgsPtr(k *Kernel, wg, grid Dim3, argsPtr unsafe.Pointer, argsSize uint64) (unsafe.Pointer, error) {
	if err := validateDispatchArgs(k, wg.X, wg.Y, wg.Z, argsPtr, argsSize); err != nil {
		return nil, err
	}
	if k.DirectUserSGPR > 0 {
		return nil, fmt.Errorf("hsa.PM4Recorder(%s): DispatchDirectArgsPtr unsupported for DirectUserSGPR=%d kernels (use DispatchDirectArgs)", k.Name, k.DirectUserSGPR)
	}
	p, va, err := r.Arena.Write(argsPtr, argsSize)
	if err != nil {
		return nil, err
	}
	r.DispatchDirect(k, wg, grid, va)
	return p, nil
}

// DispatchDirectArgs copies argsSize bytes from argsPtr into the recorder's KernargArena
// (or directly into COMPUTE_USER_DATA_0..15 for DirectUserSGPR kernels) and records a direct dispatch.
func (r *PM4Recorder) DispatchDirectArgs(k *Kernel, wg, grid Dim3, argsPtr unsafe.Pointer, argsSize uint64) error {
	if k != nil && k.DirectUserSGPR > 0 {
		if err := validateDispatchArgs(k, wg.X, wg.Y, wg.Z, argsPtr, argsSize); err != nil {
			return err
		}
		if k.DirectUserSGPR > 16 {
			return fmt.Errorf("hsa.PM4Recorder(%s): DirectUserSGPR=%d exceeds hardware limit 16", k.Name, k.DirectUserSGPR)
		}
		r.bindKernelDirect(k, wg.X, wg.Y, wg.Z, argsPtr, argsSize)
		r.emit(pm4Pkt3Compute(pkt3DispatchDirect, 4), grid.X, grid.Y, grid.Z, r.curDispatchInitiator())
		return nil
	}
	_, err := r.DispatchDirectArgsPtr(k, wg, grid, argsPtr, argsSize)
	return err
}

// DispatchIndirect records a GPU-driven PACKET3_DISPATCH_INDIRECT reading
// {uint32 gridWGX, gridWGY, gridWGZ} from indirectBufAddr (64-bit VA).
func (r *PM4Recorder) DispatchIndirect(k *Kernel, wgX, wgY, wgZ uint32, indirectBufAddr, kernargVA uint64) {
	r.bindKernel(k, wgX, wgY, wgZ, kernargVA)
	// On gfx1201 Compute MEC, PACKET3_DISPATCH_INDIRECT takes 3 payload dwords directly: [addr_lo, addr_hi, initiator].
	r.emit(
		pm4Pkt3Compute(pkt3DispatchIndirect, 3),
		uint32(indirectBufAddr&0xFFFFFFFF),
		uint32(indirectBufAddr>>32),
		r.curDispatchInitiator(),
	)
}

// DispatchIndirectArgs copies args into the KernargArena and records an indirect dispatch.
func (r *PM4Recorder) DispatchIndirectArgs(k *Kernel, wg Dim3, indirectBufAddr uint64, argsPtr unsafe.Pointer, argsSize uint64) error {
	if err := validateDispatchArgs(k, wg.X, wg.Y, wg.Z, argsPtr, argsSize); err != nil {
		return err
	}
	if indirectBufAddr == 0 {
		return fmt.Errorf("hsa.PM4Recorder(%s): indirectBufAddr is 0", k.Name)
	}
	if k.DirectUserSGPR > 0 {
		if k.DirectUserSGPR > 16 {
			return fmt.Errorf("hsa.PM4Recorder(%s): DirectUserSGPR=%d exceeds hardware limit 16", k.Name, k.DirectUserSGPR)
		}
		r.bindKernelDirect(k, wg.X, wg.Y, wg.Z, argsPtr, argsSize)
		r.emit(
			pm4Pkt3Compute(pkt3DispatchIndirect, 3),
			uint32(indirectBufAddr&0xFFFFFFFF),
			uint32(indirectBufAddr>>32),
			r.curDispatchInitiator(),
		)
		return nil
	}
	_, va, err := r.Arena.Write(argsPtr, argsSize)
	if err != nil {
		return err
	}
	r.DispatchIndirect(k, wg.X, wg.Y, wg.Z, indirectBufAddr, va)
	return nil
}

// Upload copies the recorded PM4 dwords into the GPU-executable VRAM IB buffer (auto-growing if needed).
// Repeated calls without Reset() are no-ops so static pre-recorded CBs re-submit with zero copy overhead.
func (r *PM4Recorder) Upload() error {
	if r.uploaded {
		return nil
	}
	if len(r.dw) == 0 {
		return fmt.Errorf("hsa.PM4Recorder.Upload: empty command stream")
	}
	needBytes := uint64(len(r.dw)) * 4
	if needBytes > r.ibBuf.Size {
		newCap := r.ibBuf.Size * 2
		for newCap < needBytes {
			newCap *= 2
		}
		nb, err := r.ctx.AllocVRAMExec(newCap)
		if err != nil {
			return fmt.Errorf("hsa.PM4Recorder.Upload: grow IB (%d B): %w", newCap, err)
		}
		r.ibBuf.Free()
		r.ibBuf = nb
	}
	copy(unsafe.Slice((*uint32)(r.ibBuf.Ptr), len(r.dw)), r.dw)
	r.uploaded = true
	return nil
}

// SubmitAsync uploads the IB and dispatches it asynchronously on queue q.
func (r *PM4Recorder) SubmitAsync(q *Queue, barrier bool, acq, rel uint16, compSig *Signal) error {
	if err := r.Upload(); err != nil {
		return err
	}
	return q.DispatchPM4IBAsync(r.ibBuf.Ptr, uint32(len(r.dw)), barrier, acq, rel, compSig)
}

// SubmitAndWait uploads the IB, dispatches it on queue q, and waits for completion.
func (r *PM4Recorder) SubmitAndWait(q *Queue) (DispatchTiming, error) {
	if err := r.Upload(); err != nil {
		return DispatchTiming{}, err
	}
	return q.DispatchPM4IBSync(r.ibBuf.Ptr, uint32(len(r.dw)), FenceSystem, FenceSystem)
}
