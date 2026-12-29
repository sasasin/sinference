package hsa

/*
#cgo LDFLAGS: -ldl
#include "hsa_loader.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/sasasin/sinference/internal/rdna4"
)

// Fence scope constants for AQL and PM4_IB packets.
const (
	FenceNone   uint16 = 0
	FenceAgent  uint16 = 1
	FenceSystem uint16 = 2
)

// Hardware AQL queue priority levels (matching hsa_amd_queue_priority_t).
const (
	QueuePriorityLow    = 0
	QueuePriorityNormal = 1
	QueuePriorityHigh   = 2
)

// DefaultTimeoutSeconds is the default GPU synchronization timeout.
const DefaultTimeoutSeconds uint64 = 5

// TimeoutTicks converts seconds to HSA system timestamp ticks.
const (
	// MaxWaitTimeoutSeconds caps all GPU hardware signal waits so a GPU hang or
	// deadlock can never block the host forever.
	MaxWaitTimeoutSeconds uint64 = 60
)

// TimeoutTicks converts seconds to HSA system-clock ticks for Signal.WaitZero,
// clamping 0 or values exceeding MaxWaitTimeoutSeconds to MaxWaitTimeoutSeconds.
func (c *Context) TimeoutTicks(seconds uint64) uint64 {
	if seconds == 0 || seconds > MaxWaitTimeoutSeconds {
		seconds = MaxWaitTimeoutSeconds
	}
	freq := c.Info.TimestampFreq
	if freq == 0 {
		freq = 1_000_000_000
	}
	return seconds * freq
}

// TimeoutTicksNS converts nanoseconds to bounded finite HSA system-clock ticks
// (clamped to [1ms, MaxWaitTimeoutSeconds]; 0 defaults to MaxWaitTimeoutSeconds).
func (c *Context) TimeoutTicksNS(ns uint64) uint64 {
	const maxNS = MaxWaitTimeoutSeconds * 1_000_000_000
	if ns == 0 || ns > maxNS {
		ns = maxNS
	}
	freq := c.Info.TimestampFreq
	if freq == 0 {
		freq = 1_000_000_000
	}
	// Avoid uint64 overflow: split whole seconds and sub-second nanoseconds.
	secs := ns / 1_000_000_000
	remNS := ns % 1_000_000_000
	ticks := secs*freq + (remNS*freq)/1_000_000_000
	if ticks == 0 {
		ticks = 1
	}
	return ticks
}

// DefaultSDMAEngine returns a single valid SDMA engine bit (lowest set bit of SDMAEngineMask),
// or 0 to let ROCr pick automatically.
func (c *Context) DefaultSDMAEngine() uint32 {
	m := c.Info.SDMAEngineMask
	if m == 0 {
		return 0
	}
	return m & -m
}

// Info describes the discovered AMD HSA GPU environment.
type Info struct {
	HSASoPath            string
	GPUName              string
	CUCount              uint32
	WaveSize             uint32
	MaxQueues            uint32
	PCIDomain            uint32
	PCIBDFID             uint32
	VRAMBytes            uint64
	TimestampFreq        uint64
	HasFineVRAM          bool
	SDMAEngineMask       uint32
	VRAMAccessFromCPU    uint64
	DRMCardSysfsDir      string // e.g. /sys/class/drm/card1/device
}

// VRAMBudget reports live VRAM usage from Linux AMDGPU DRM sysfs.
type VRAMBudget struct {
	TotalBytes uint64
	UsedBytes  uint64
	FreeBytes  uint64
}

// DispatchTiming holds hardware 10 ns GPU dispatch timestamps.
type DispatchTiming struct {
	StartTicks uint64
	EndTicks   uint64
	ElapsedUS  float64
}

// Context manages a live Raw HSA session and GPU resources.
type Context struct {
	Info   Info
	Hook   DispatchHook
	mu     sync.Mutex
	closed bool

	queues  [8]*Queue
	queueMu [8]sync.Mutex

	indirectGateBuf   *Buffer
	indirectGateAlloc func(gx, gy, gz uint32) uint64
}

var hsaRuntimeMu sync.Mutex

// NewContext initializes libhsa-runtime64.so.1 via dlopen once per process and discovers the gfx1201 GPU.
// The HSA runtime stays initialized for the process lifetime; Context.Close releases Context-owned resources.
func NewContext() (*Context, error) {
	hsaRuntimeMu.Lock()
	var env C.HsaEnv
	rc := C.hsa_rt_init(&env)
	hsaRuntimeMu.Unlock()
	if rc != 0 {
		return nil, fmt.Errorf("hsa.NewContext: %s", C.GoString(&env.err[0]))
	}
	info := Info{
		HSASoPath:         C.GoString(&env.hsa_so_path[0]),
		GPUName:           C.GoString(&env.gpu_name[0]),
		CUCount:           uint32(env.gpu_cu_count),
		WaveSize:          uint32(env.gpu_wave_size),
		MaxQueues:         uint32(env.gpu_max_queues),
		PCIDomain:         uint32(env.gpu_pci_domain),
		PCIBDFID:          uint32(env.gpu_pci_bdfid),
		VRAMBytes:         uint64(env.gpu_vram_bytes),
		TimestampFreq:     uint64(env.timestamp_freq),
		HasFineVRAM:       env.gpu_has_fine_pool != 0,
		SDMAEngineMask:    uint32(env.sdma_engine_mask),
		VRAMAccessFromCPU: uint64(env.gpu_pool_access_from_cpu),
	}
	info.DRMCardSysfsDir = findDRMCardDir(info.PCIDomain, info.PCIBDFID)
	return &Context{Info: info}, nil
}

// Close drains active queues (best-effort, bounded) and destroys Context-owned queues.
// The underlying HSA runtime stays initialized for the process lifetime to avoid unstable repeated init/shutdown.
func (c *Context) Close() {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return
	}
	c.closed = true
	var qs [len(c.queues)]*Queue
	for i := range c.queues {
		qs[i] = c.queues[i]
		c.queues[i] = nil
	}
	c.mu.Unlock()

	// Best-effort drain of each active queue before destroying it so MES/CP
	// does not receive REMOVE_QUEUE while waves or PM4 IBs are still in flight.
	for i, q := range qs {
		if q == nil {
			continue
		}
		if sig, err := c.CreateSignal(1); err == nil {
			c.queueMu[i].Lock()
			err = q.EnqueueBarrierAND(nil, sig)
			c.queueMu[i].Unlock()
			if err == nil {
				_ = sig.WaitZero(c.TimeoutTicks(5), true)
			}
			sig.Destroy()
		}
		c.queueMu[i].Lock()
		q.Destroy()
		c.queueMu[i].Unlock()
	}
}

func findDRMCardDir(domain, bdfid uint32) string {
	bus := (bdfid >> 8) & 0xFF
	dev := (bdfid >> 3) & 0x1F
	fn := bdfid & 0x7
	wantSlot := fmt.Sprintf("PCI_SLOT_NAME=%04x:%02x:%02x.%x", domain, bus, dev, fn)

	matches, err := filepath.Glob("/sys/class/drm/card*/device/uevent")
	if err != nil {
		return ""
	}
	for _, uev := range matches {
		b, err := os.ReadFile(uev)
		if err != nil {
			continue
		}
		for _, line := range strings.Split(string(b), "\n") {
			if strings.TrimSpace(line) == wantSlot {
				return filepath.Dir(uev)
			}
		}
	}
	return ""
}

// QueryVRAMBudget reads live total/used VRAM from Linux AMDGPU DRM sysfs.
func (c *Context) QueryVRAMBudget() (VRAMBudget, error) {
	if c.Info.DRMCardSysfsDir == "" {
		return VRAMBudget{}, fmt.Errorf("hsa.QueryVRAMBudget: DRM sysfs device directory not found")
	}
	readU64 := func(name string) (uint64, error) {
		b, err := os.ReadFile(filepath.Join(c.Info.DRMCardSysfsDir, name))
		if err != nil {
			return 0, err
		}
		return strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
	}
	total, err := readU64("mem_info_vram_total")
	if err != nil {
		return VRAMBudget{}, err
	}
	used, err := readU64("mem_info_vram_used")
	if err != nil {
		return VRAMBudget{}, err
	}
	var free uint64
	if total > used {
		free = total - used
	}
	return VRAMBudget{TotalBytes: total, UsedBytes: used, FreeBytes: free}, nil
}

// =========================================================================
// Executables & Kernels
// =========================================================================

// Executable represents a frozen AMDHSA code object loaded on the GPU.
type Executable struct {
	handle   uint64
	LoadBase uint64
	LoadSize uint64
	elf      []byte // retained for InspectKD lookup
}

// Kernel is a resolved GPU compute kernel runnable via both AQL and PM4_IB.
type Kernel struct {
	Name         string
	KernelObject uint64 // 64-byte Kernel Descriptor VA (for AQL)
	EntryVA      uint64 // .text entry VA (for PM4_IB SET_SH_REG)
	Rsrc1        uint32 // COMPUTE_PGM_RSRC1
	Rsrc2        uint32 // COMPUTE_PGM_RSRC2 (without LDS_SIZE)
	Rsrc2WithLDS uint32 // COMPUTE_PGM_RSRC2 with static LDS_SIZE bits [23:15] populated for PM4_IB
	Rsrc3        uint32 // COMPUTE_PGM_RSRC3
	LDSBytes       uint32
	KernargSize    uint32
	MinKernargSize uint32 // max(Offset+Size) across KernelSpec.KernargFields (0 if unknown)
	PrivateSize    uint32
	CodeSize       uint32
	LocalX         uint32 // workgroup local_size_x (from rdna4.KernelSpec.MaxWGSize)
	VGPRCount      uint32
	SGPRCount      uint32
	DirectUserSGPR uint32      // 0 = standard kernarg ptr; 1..16 = direct COMPUTE_USER_DATA_0..15 (PM4_IB only)
	exec           *Executable // non-nil when owned by LoadSpec
}

// Destroy unloads the backing executable if this Kernel was created via Context.LoadSpec.
func (k *Kernel) Destroy() {
	if k != nil && k.exec != nil {
		k.exec.Destroy()
		k.exec = nil
	}
}

// LoadSpec compiles a single rdna4.KernelSpec into an AMDHSA v6 .hsaco, loads it onto the GPU,
// and resolves the Kernel with its exact LocalX / VGPRCount / SGPRCount metadata.
func (c *Context) LoadSpec(spec rdna4.KernelSpec) (*Kernel, error) {
	elf, err := rdna4.BuildHSACOSafe(spec)
	if err != nil {
		return nil, err
	}
	ex, k, err := c.LoadKernel(elf, spec.Name)
	if err != nil {
		return nil, err
	}
	lx := spec.MaxWGSize
	if lx == 0 {
		lx = 256
	}
	var minKA uint32
	for _, f := range spec.KernargFields {
		if end := f.Offset + f.Size; end > minKA {
			minKA = end
		}
	}
	k.LocalX = lx
	k.MinKernargSize = minKA
	k.VGPRCount = spec.VGPRCount
	k.SGPRCount = spec.SGPRCount
	k.DirectUserSGPR = spec.DirectUserSGPR
	k.exec = ex
	return k, nil
}

// LoadExecutable loads a single- or multi-kernel .hsaco ELF binary onto the GPU.
func (c *Context) LoadExecutable(elf []byte) (*Executable, error) {
	if len(elf) == 0 {
		return nil, fmt.Errorf("hsa.LoadExecutable: empty ELF")
	}
	var out C.HsaExecutable
	var errBuf [256]C.char
	if C.hsa_rt_load_executable(unsafe.Pointer(&elf[0]), C.size_t(len(elf)), &out, &errBuf[0], 256) != 0 {
		return nil, fmt.Errorf("hsa.LoadExecutable: %s", C.GoString(&errBuf[0]))
	}
	elfCopy := make([]byte, len(elf))
	copy(elfCopy, elf)
	return &Executable{
		handle:   uint64(out.executable),
		LoadBase: uint64(out.load_base),
		LoadSize: uint64(out.load_size),
		elf:      elfCopy,
	}, nil
}

// ResolveKernel resolves kernel name (without ".kd" suffix, e.g. "gemm_s8") from
// the loaded executable and populates both AQL and PM4_IB dispatch descriptors.
func (e *Executable) ResolveKernel(name string) (*Kernel, error) {
	symName := name
	if !strings.HasSuffix(symName, ".kd") {
		symName += ".kd"
	}
	var sym C.HsaKernelSymbol
	var errBuf [256]C.char
	cs := C.CString(symName)
	defer C.free(unsafe.Pointer(cs))
	if C.hsa_rt_resolve_symbol(C.uint64_t(e.handle), cs, &sym, &errBuf[0], 256) != 0 {
		return nil, fmt.Errorf("hsa.ResolveKernel(%s): %s", symName, C.GoString(&errBuf[0]))
	}
	kd, err := rdna4.InspectKD(e.elf, symName)
	if err != nil {
		return nil, fmt.Errorf("hsa.ResolveKernel(%s): %w", symName, err)
	}
	ldsBlocks := (kd.LDSBytes + 511) / 512
	return &Kernel{
		Name:         strings.TrimSuffix(symName, ".kd"),
		KernelObject: uint64(sym.kernel_object),
		EntryVA:      uint64(int64(sym.kernel_object) + kd.EntryOffset),
		Rsrc1:        kd.Rsrc1,
		Rsrc2:        kd.Rsrc2,
		Rsrc2WithLDS: kd.Rsrc2 | ((ldsBlocks & 0x1FF) << 15),
		Rsrc3:        kd.Rsrc3,
		LDSBytes:       uint32(sym.group_size),
		KernargSize:    uint32(sym.kernarg_size),
		PrivateSize:    uint32(sym.private_size),
		CodeSize:       kd.CodeSize,
		DirectUserSGPR: kd.DirectUserSGPR,
	}, nil
}

// Destroy unloads the executable from the GPU.
func (e *Executable) Destroy() {
	if e != nil && e.handle != 0 {
		C.hsa_rt_unload_executable(C.uint64_t(e.handle))
		e.handle = 0
		e.elf = nil
	}
}

// LoadKernel is a convenience wrapper for single-kernel .hsaco binaries.
func (c *Context) LoadKernel(elf []byte, name string) (*Executable, *Kernel, error) {
	ex, err := c.LoadExecutable(elf)
	if err != nil {
		return nil, nil, err
	}
	k, err := ex.ResolveKernel(name)
	if err != nil {
		ex.Destroy()
		return nil, nil, err
	}
	return ex, k, nil
}

// =========================================================================
// Memory Buffers & Kernarg Arena
// =========================================================================

type BufferKind int

const (
	BufVRAM BufferKind = iota
	BufVRAMExec
	BufHostFine
	BufKernarg
	BufLockedHost
)

// Buffer represents a GPU-accessible memory allocation with a flat 64-bit VA.
type Buffer struct {
	Ptr      unsafe.Pointer
	Addr     uint64
	Size     uint64
	Kind     BufferKind
	hostOrig unsafe.Pointer // non-nil only for BufLockedHost
}

func (c *Context) AllocVRAM(bytes uint64) (*Buffer, error) {
	p := C.hsa_rt_alloc_vram(C.size_t(bytes))
	if p == nil {
		return nil, fmt.Errorf("hsa.AllocVRAM(%d): allocation failed", bytes)
	}
	return &Buffer{Ptr: p, Addr: uint64(uintptr(p)), Size: bytes, Kind: BufVRAM}, nil
}

// AllocVRAMExec allocates executable GPU VRAM required for gfx1201 PM4 Indirect Buffers.
// Enables CPU access so Go can copy PM4 command words directly into the IB.
func (c *Context) AllocVRAMExec(bytes uint64) (*Buffer, error) {
	p := C.hsa_rt_alloc_vram_exec(C.size_t(bytes))
	if p == nil {
		return nil, fmt.Errorf("hsa.AllocVRAMExec(%d): allocation failed", bytes)
	}
	if rc := C.hsa_rt_allow_cpu_access(p); rc != 0 {
		C.hsa_rt_free(p)
		return nil, fmt.Errorf("hsa.AllocVRAMExec: allow_cpu_access failed: 0x%x", uint32(rc))
	}
	return &Buffer{Ptr: p, Addr: uint64(uintptr(p)), Size: bytes, Kind: BufVRAMExec}, nil
}

func (c *Context) AllocHostFine(bytes uint64) (*Buffer, error) {
	p := C.hsa_rt_alloc_host_fine(C.size_t(bytes))
	if p == nil {
		return nil, fmt.Errorf("hsa.AllocHostFine(%d): allocation failed", bytes)
	}
	return &Buffer{Ptr: p, Addr: uint64(uintptr(p)), Size: bytes, Kind: BufHostFine}, nil
}

func (c *Context) AllocKernarg(bytes uint64) (*Buffer, error) {
	p := C.hsa_rt_alloc_kernarg(C.size_t(bytes))
	if p == nil {
		return nil, fmt.Errorf("hsa.AllocKernarg(%d): allocation failed", bytes)
	}
	return &Buffer{Ptr: p, Addr: uint64(uintptr(p)), Size: bytes, Kind: BufKernarg}, nil
}

// LockHostMemory pins an existing host memory range (e.g. mmap HugePage) for zero-copy GPU DMA/access.
func (c *Context) LockHostMemory(hostPtr unsafe.Pointer, bytes uint64) (*Buffer, error) {
	var dev unsafe.Pointer
	if rc := C.hsa_rt_memory_lock(hostPtr, C.size_t(bytes), &dev); rc != 0 {
		return nil, fmt.Errorf("hsa.LockHostMemory(%d): rc=0x%x", bytes, uint32(rc))
	}
	return &Buffer{Ptr: dev, Addr: uint64(uintptr(dev)), Size: bytes, Kind: BufLockedHost, hostOrig: hostPtr}, nil
}

// AllowCPUAccess grants CPU ReBAR access to a BufVRAM allocation.
// WARNING: Do not call on hot compute VRAM tensors; KFD downgrades MTYPE to coherent.
func (b *Buffer) AllowCPUAccess() error {
	if rc := C.hsa_rt_allow_cpu_access(b.Ptr); rc != 0 {
		return fmt.Errorf("hsa.AllowCPUAccess: rc=0x%x", uint32(rc))
	}
	return nil
}

func (b *Buffer) Bytes() []byte {
	return unsafe.Slice((*byte)(b.Ptr), b.Size)
}

func (b *Buffer) U32Slice() []uint32 {
	return unsafe.Slice((*uint32)(b.Ptr), b.Size/4)
}

func (b *Buffer) U64Slice() []uint64 {
	return unsafe.Slice((*uint64)(b.Ptr), b.Size/8)
}

func (b *Buffer) F32Slice() []float32 {
	return unsafe.Slice((*float32)(b.Ptr), b.Size/4)
}

func (b *Buffer) Free() {
	_ = b.FreeErr()
}

// FreeErr releases the buffer and returns any HSA runtime error code.
func (b *Buffer) FreeErr() error {
	if b == nil || b.Ptr == nil {
		return nil
	}
	var rc C.int
	if b.Kind == BufLockedHost {
		rc = C.hsa_rt_memory_unlock(b.hostOrig)
	} else {
		rc = C.hsa_rt_free(b.Ptr)
	}
	b.Ptr = nil
	b.Addr = 0
	if rc != 0 {
		return fmt.Errorf("hsa.Buffer.Free: rc=0x%x", uint32(rc))
	}
	return nil
}

// KernargArena is a 64-byte-aligned bump allocator over chunked BufKernarg slabs.
// Auto-grows by chaining new chunks so earlier recorded kernarg VAs remain valid forever until Free().
type KernargArena struct {
	ctx       *Context
	chunks    []*Buffer
	curIdx    int
	off       uint64
	chunkSize uint64
}

func (c *Context) NewKernargArena(capacityBytes uint64) (*KernargArena, error) {
	if capacityBytes < 4096 {
		capacityBytes = 4096
	}
	b, err := c.AllocKernarg(capacityBytes)
	if err != nil {
		return nil, err
	}
	return &KernargArena{ctx: c, chunks: []*Buffer{b}, chunkSize: capacityBytes}, nil
}

func (a *KernargArena) Reset() {
	a.curIdx = 0
	a.off = 0
}

func (a *KernargArena) Free() {
	if a == nil {
		return
	}
	for _, b := range a.chunks {
		b.Free()
	}
	a.chunks = nil
	a.curIdx = 0
	a.off = 0
}

// Alloc reserves n bytes (64-byte aligned) and returns the host/GPU pointer and VA.
func (a *KernargArena) Alloc(n uint64) (unsafe.Pointer, uint64, error) {
	aligned := (n + 63) &^ 63
	if aligned == 0 {
		aligned = 64
	}
	for {
		cur := a.chunks[a.curIdx]
		if a.off+aligned <= cur.Size {
			p := unsafe.Add(cur.Ptr, a.off)
			va := cur.Addr + a.off
			a.off += aligned
			return p, va, nil
		}
		if a.curIdx+1 < len(a.chunks) {
			a.curIdx++
			a.off = 0
			continue
		}
		nextCap := cur.Size * 2
		if nextCap < aligned {
			nextCap = (aligned + 4095) &^ 4095
		}
		if nextCap < a.chunkSize {
			nextCap = a.chunkSize
		}
		nb, err := a.ctx.AllocKernarg(nextCap)
		if err != nil {
			return nil, 0, fmt.Errorf("hsa.KernargArena: grow(%d): %w", nextCap, err)
		}
		a.chunks = append(a.chunks, nb)
		a.curIdx = len(a.chunks) - 1
		a.off = 0
	}
}

// Write copies size bytes from src into a fresh 64-byte-aligned kernarg slot.
func (a *KernargArena) Write(src unsafe.Pointer, size uint64) (unsafe.Pointer, uint64, error) {
	p, va, err := a.Alloc(size)
	if err != nil {
		return nil, 0, err
	}
	copy(unsafe.Slice((*byte)(p), size), unsafe.Slice((*byte)(src), size))
	return p, va, nil
}

// =========================================================================
// Signals, Queues & SDMA
// =========================================================================

// Signal wraps an HSA completion/synchronization signal.
type Signal struct {
	handle uint64
}

func (c *Context) CreateSignal(initial int64) (*Signal, error) {
	h := uint64(C.hsa_rt_signal_create(C.int64_t(initial)))
	if h == 0 {
		return nil, fmt.Errorf("hsa.CreateSignal failed")
	}
	return &Signal{handle: h}, nil
}

func (s *Signal) Destroy() {
	if s != nil && s.handle != 0 {
		C.hsa_rt_signal_destroy(C.uint64_t(s.handle))
		s.handle = 0
	}
}

func (s *Signal) StoreRelease(val int64) {
	C.hsa_rt_signal_store_release(C.uint64_t(s.handle), C.int64_t(val))
}

func (s *Signal) LoadAcquire() int64 {
	return int64(C.hsa_rt_signal_load_acquire(C.uint64_t(s.handle)))
}

// WaitZero spins or blocks until the signal reaches 0, returning an error on timeout.
func (s *Signal) WaitZero(timeoutTicks uint64, activeSpin bool) error {
	if s == nil || s.handle == 0 {
		return fmt.Errorf("hsa.Signal.WaitZero: nil or destroyed signal")
	}
	// Never allow unlimited (~uint64(0)) or zero timeout waits on GPU signals.
	const maxSafeTicks = uint64(60) * 1_000_000_000
	if timeoutTicks == 0 || timeoutTicks == ^uint64(0) {
		timeoutTicks = maxSafeTicks
	}
	spin := 0
	if activeSpin {
		spin = 1
	}
	v := int64(C.hsa_rt_signal_wait_eq(C.uint64_t(s.handle), 0, C.uint64_t(timeoutTicks), C.int(spin)))
	if v != 0 {
		return fmt.Errorf("hsa.Signal.WaitZero: timed out (remaining=%d)", v)
	}
	return nil
}

func (s *Signal) DispatchTime() (DispatchTiming, error) {
	var tm C.HsaDispatchTiming
	if C.hsa_rt_signal_dispatch_time(C.uint64_t(s.handle), &tm) != 0 {
		return DispatchTiming{}, fmt.Errorf("hsa.Signal.DispatchTime: unavailable")
	}
	return DispatchTiming{
		StartTicks: uint64(tm.start_ticks),
		EndTicks:   uint64(tm.end_ticks),
		ElapsedUS:  float64(tm.elapsed_us),
	}, nil
}

// Queue wraps an HSA AQL user-mode hardware queue.
type Queue struct {
	ctx *Context
	ptr unsafe.Pointer
	sig *Signal // reusable sync signal
}

// QueueRingInfo exposes raw AQL ring and doorbell metadata for low-level GPU scheduling probes.
type QueueRingInfo struct {
	BaseAddress         uint64
	Size                uint32
	WriteDispatchIDAddr uint64
	ReadDispatchIDAddr  uint64
	DoorbellSignal      uint64
	DoorbellKind        int64
	DoorbellPtr         uint64
}

func (q *Queue) RingInfo() (QueueRingInfo, error) {
	if q == nil || q.ptr == nil {
		return QueueRingInfo{}, fmt.Errorf("hsa.Queue.RingInfo: nil queue")
	}
	var ri C.HsaQueueRingInfo
	if C.hsa_rt_queue_get_ring_info(q.ptr, &ri) != 0 {
		return QueueRingInfo{}, fmt.Errorf("hsa.Queue.RingInfo failed")
	}
	if ri.base_address == 0 {
		return QueueRingInfo{}, fmt.Errorf("hsa.Queue.RingInfo: invalid base_address=0")
	}
	if ri.size == 0 || (ri.size&(ri.size-1)) != 0 {
		return QueueRingInfo{}, fmt.Errorf("hsa.Queue.RingInfo: invalid non-power-of-two size=%d", ri.size)
	}
	if ri.write_dispatch_id_addr == 0 || ri.read_dispatch_id_addr == 0 {
		return QueueRingInfo{}, fmt.Errorf("hsa.Queue.RingInfo: invalid dispatch id pointers (w=0x%x r=0x%x)", ri.write_dispatch_id_addr, ri.read_dispatch_id_addr)
	}
	if ri.doorbell_signal_handle == 0 {
		return QueueRingInfo{}, fmt.Errorf("hsa.Queue.RingInfo: invalid doorbell_signal_handle=0")
	}
	return QueueRingInfo{
		BaseAddress:         uint64(ri.base_address),
		Size:                uint32(ri.size),
		WriteDispatchIDAddr: uint64(ri.write_dispatch_id_addr),
		ReadDispatchIDAddr:  uint64(ri.read_dispatch_id_addr),
		DoorbellSignal:      uint64(ri.doorbell_signal_handle),
		DoorbellKind:        int64(ri.doorbell_kind),
		DoorbellPtr:         uint64(ri.doorbell_ptr),
	}, nil
}

func (c *Context) CreateQueue(size uint32, profiling bool) (*Queue, error) {
	en := 0
	if profiling {
		en = 1
	}
	p := C.hsa_rt_queue_create(C.uint32_t(size), C.int(en))
	if p == nil {
		return nil, fmt.Errorf("hsa.CreateQueue(%d) failed", size)
	}
	sig, err := c.CreateSignal(1)
	if err != nil {
		C.hsa_rt_queue_destroy(p)
		return nil, err
	}
	return &Queue{ctx: c, ptr: p, sig: sig}, nil
}

func (q *Queue) Destroy() {
	if q == nil {
		return
	}
	if q.sig != nil {
		q.sig.Destroy()
		q.sig = nil
	}
	if q.ptr != nil {
		C.hsa_rt_queue_destroy(q.ptr)
		q.ptr = nil
	}
}

// SetPriority configures hardware queue scheduling priority (QueuePriorityLow/Normal/High).
func (q *Queue) SetPriority(prio int) error {
	if q == nil || q.ptr == nil {
		return fmt.Errorf("hsa.Queue.SetPriority: nil queue")
	}
	if rc := C.hsa_rt_queue_set_priority(q.ptr, C.int(prio)); rc != 0 {
		return fmt.Errorf("hsa.Queue.SetPriority(%d) failed: rc=0x%x", prio, uint32(rc))
	}
	return nil
}

// SetCUMask sets the hardware CU affinity mask for this queue.
// Passing an empty slice clears the mask (allows all CUs).
func (q *Queue) SetCUMask(cuMask []uint32) error {
	if q == nil || q.ptr == nil {
		return fmt.Errorf("hsa.Queue.SetCUMask: nil queue")
	}
	if len(cuMask) == 0 {
		if rc := C.hsa_rt_queue_cu_set_mask(q.ptr, 0, nil); rc != 0 {
			return fmt.Errorf("hsa.Queue.SetCUMask(clear) failed: rc=0x%x", uint32(rc))
		}
		return nil
	}
	numBits := uint32(len(cuMask) * 32)
	if rc := C.hsa_rt_queue_cu_set_mask(q.ptr, C.uint32_t(numBits), (*C.uint32_t)(unsafe.Pointer(&cuMask[0]))); rc != 0 {
		return fmt.Errorf("hsa.Queue.SetCUMask(bits=%d) failed: rc=0x%x", numBits, uint32(rc))
	}
	return nil
}

// DispatchAQLAsync enqueues a single AQL kernel dispatch packet and rings the doorbell.
// Note: gridX/Y/Z are TOTAL WORK-ITEMS (workgroups * wgSize), matching HSA AQL convention.
func (q *Queue) DispatchAQLAsync(
	k *Kernel,
	gridX, gridY, gridZ uint32,
	wgX, wgY, wgZ uint16,
	ldsBytes uint32,
	kernarg unsafe.Pointer,
	barrier bool,
	acq, rel uint16,
	compSig *Signal,
) error {
	if k.DirectUserSGPR > 0 {
		return fmt.Errorf("hsa.DispatchAQLAsync(%s): DirectUserSGPR=%d kernels require PM4_IB (PM4Recorder)", k.Name, k.DirectUserSGPR)
	}
	b := 0
	if barrier {
		b = 1
	}
	var sh uint64
	if compSig != nil {
		sh = compSig.handle
	}
	if C.hsa_rt_dispatch_aql_async(
		q.ptr, C.uint64_t(k.KernelObject),
		C.uint32_t(gridX), C.uint32_t(gridY), C.uint32_t(gridZ),
		C.uint16_t(wgX), C.uint16_t(wgY), C.uint16_t(wgZ),
		C.uint32_t(ldsBytes), kernarg, C.int(b), C.uint16_t(acq), C.uint16_t(rel),
		C.uint64_t(sh),
	) != 0 {
		return fmt.Errorf("hsa.DispatchAQLAsync failed")
	}
	return nil
}

// DispatchAQLSync enqueues an AQL kernel dispatch and waits for completion.
func (q *Queue) DispatchAQLSync(
	k *Kernel,
	gridX, gridY, gridZ uint32,
	wgX, wgY, wgZ uint16,
	ldsBytes uint32,
	kernarg unsafe.Pointer,
	acq, rel uint16,
) (DispatchTiming, error) {
	q.sig.StoreRelease(1)
	if err := q.DispatchAQLAsync(k, gridX, gridY, gridZ, wgX, wgY, wgZ, ldsBytes, kernarg, true, acq, rel, q.sig); err != nil {
		return DispatchTiming{}, err
	}
	if err := q.sig.WaitZero(q.ctx.TimeoutTicks(DefaultTimeoutSeconds), true); err != nil {
		return DispatchTiming{}, fmt.Errorf("hsa.DispatchAQLSync(%s): %w", k.Name, err)
	}
	tm, _ := q.sig.DispatchTime()
	return tm, nil
}

// EnqueueBarrierAND inserts an AQL BARRIER_AND packet waiting on up to 5 HSA signals.
func (q *Queue) EnqueueBarrierAND(deps []*Signal, compSig *Signal) error {
	if len(deps) > 5 {
		return fmt.Errorf("hsa.EnqueueBarrierAND: max 5 dep signals, got %d", len(deps))
	}
	var dh [5]C.uint64_t
	for i, s := range deps {
		dh[i] = C.uint64_t(s.handle)
	}
	var sh uint64
	if compSig != nil {
		sh = compSig.handle
	}
	var depPtr *C.uint64_t
	if len(deps) > 0 {
		depPtr = &dh[0]
	}
	if C.hsa_rt_queue_barrier_and(q.ptr, depPtr, C.int(len(deps)), C.uint64_t(sh)) != 0 {
		return fmt.Errorf("hsa.EnqueueBarrierAND failed")
	}
	return nil
}

// DispatchPM4IBAsync submits a pre-recorded PM4 Indirect Buffer packet to this AQL queue.
func (q *Queue) DispatchPM4IBAsync(ibPtr unsafe.Pointer, ibDwords uint32, barrier bool, acq, rel uint16, compSig *Signal) error {
	b := 0
	if barrier {
		b = 1
	}
	var sh uint64
	if compSig != nil {
		sh = compSig.handle
	}
	if C.hsa_rt_dispatch_pm4_ib_async(q.ptr, ibPtr, C.uint32_t(ibDwords), C.int(b), C.uint16_t(acq), C.uint16_t(rel), C.uint64_t(sh)) != 0 {
		return fmt.Errorf("hsa.DispatchPM4IBAsync failed (dwords=%d)", ibDwords)
	}
	return nil
}

// DispatchPM4IBSync submits a PM4 Indirect Buffer and waits for completion.
func (q *Queue) DispatchPM4IBSync(ibPtr unsafe.Pointer, ibDwords uint32, acq, rel uint16) (DispatchTiming, error) {
	q.sig.StoreRelease(1)
	if err := q.DispatchPM4IBAsync(ibPtr, ibDwords, true, acq, rel, q.sig); err != nil {
		return DispatchTiming{}, err
	}
	if err := q.sig.WaitZero(q.ctx.TimeoutTicks(DefaultTimeoutSeconds), true); err != nil {
		return DispatchTiming{}, fmt.Errorf("hsa.DispatchPM4IBSync: %w", err)
	}
	tm, _ := q.sig.DispatchTime()
	return tm, nil
}

// SDMACopyAsync launches an asynchronous SDMA engine transfer (H2D, D2H, or D2D)
// that overlaps concurrently with compute queues.
func (c *Context) SDMACopyAsync(
	dst unsafe.Pointer, dstIsGPU bool,
	src unsafe.Pointer, srcIsGPU bool,
	bytes uint64,
	engineMask uint32,
	deps []*Signal,
	compSig *Signal,
) error {
	dg, sg := 0, 0
	if dstIsGPU {
		dg = 1
	}
	if srcIsGPU {
		sg = 1
	}
	var dh [8]C.uint64_t
	if len(deps) > len(dh) {
		return fmt.Errorf("hsa.SDMACopyAsync: max %d dep signals", len(dh))
	}
	for i, s := range deps {
		dh[i] = C.uint64_t(s.handle)
	}
	var depPtr *C.uint64_t
	if len(deps) > 0 {
		depPtr = &dh[0]
	}
	rc := C.hsa_rt_sdma_copy_async(
		dst, C.int(dg), src, C.int(sg), C.size_t(bytes),
		C.uint32_t(engineMask), depPtr, C.int(len(deps)), C.uint64_t(compSig.handle),
	)
	if rc != 0 {
		return fmt.Errorf("hsa.SDMACopyAsync: rc=0x%x", uint32(rc))
	}
	return nil
}

// SDMACopySync performs a blocking SDMA transfer.
func (c *Context) SDMACopySync(dst unsafe.Pointer, dstIsGPU bool, src unsafe.Pointer, srcIsGPU bool, bytes uint64, engineMask uint32) error {
	sig, err := c.CreateSignal(1)
	if err != nil {
		return err
	}
	defer sig.Destroy()
	if err := c.SDMACopyAsync(dst, dstIsGPU, src, srcIsGPU, bytes, engineMask, nil, sig); err != nil {
		return err
	}
	if err := sig.WaitZero(c.TimeoutTicks(DefaultTimeoutSeconds), true); err != nil {
		return err
	}
	return nil
}

// QueryPersistingL2CacheSize returns the currently requested and maximum HW-supported
// persisting L2/GL2 cache size in bytes (HSA Ext 1.33).
func (c *Context) QueryPersistingL2CacheSize() (cur, max uint64, err error) {
	var cc, mm C.uint64_t
	rc := C.hsa_rt_query_persisting_l2_cache(&cc, &mm)
	cur = uint64(cc)
	max = uint64(mm)
	if rc != 0 {
		return cur, max, fmt.Errorf("hsa.QueryPersistingL2CacheSize: rc=0x%x", uint32(rc))
	}
	return cur, max, nil
}

// SetPersistingL2CacheSize requests a persisting L2/GL2 cache size in bytes (HSA Ext 1.33).
func (c *Context) SetPersistingL2CacheSize(bytes uint64) error {
	if rc := C.hsa_rt_set_persisting_l2_cache(C.uint64_t(bytes)); rc != 0 {
		return fmt.Errorf("hsa.SetPersistingL2CacheSize(%d): rc=0x%x", bytes, uint32(rc))
	}
	return nil
}

// AISFileRead invokes experimental hsa_amd_ais_file_read (GPU Direct Storage) to read from
// open file descriptor fd at fileOffset directly into GPU-accessible devicePtr.
func (c *Context) AISFileRead(fd int, devicePtr unsafe.Pointer, size uint64, fileOffset int64) (copied uint64, status int32, err error) {
	var cp C.uint64_t
	var st C.int32_t
	rc := C.hsa_rt_ais_file_read(C.int(fd), devicePtr, C.uint64_t(size), C.int64_t(fileOffset), &cp, &st)
	copied = uint64(cp)
	status = int32(st)
	if rc != 0 {
		return copied, status, fmt.Errorf("hsa.AISFileRead(fd=%d, sz=%d, off=%d): rc=0x%x ais_status=%d", fd, size, fileOffset, uint32(rc), status)
	}
	return copied, status, nil
}

// MemoryFill invokes hsa_amd_memory_fill to fill countDwords uint32 values at dst.
func (c *Context) MemoryFill(dst unsafe.Pointer, value uint32, countDwords uint64) error {
	if rc := C.hsa_rt_memory_fill(dst, C.uint32_t(value), C.size_t(countDwords)); rc != 0 {
		return fmt.Errorf("hsa.MemoryFill(cnt=%d): rc=0x%x", countDwords, uint32(rc))
	}
	return nil
}

// MemoryAsyncBatchCopyLinear submits up to 256 linear async copies in a single
// hsa_amd_memory_async_batch_copy call. compSig must be initialized to len(sizes).
func (c *Context) MemoryAsyncBatchCopyLinear(
	dsts []unsafe.Pointer, dstIsGPU bool,
	srcs []unsafe.Pointer, srcIsGPU bool,
	sizes []uint64,
	compSig *Signal,
) error {
	n := len(sizes)
	if n == 0 || len(dsts) != n || len(srcs) != n || n > 256 {
		return fmt.Errorf("hsa.MemoryAsyncBatchCopyLinear: invalid len (dsts=%d srcs=%d sizes=%d)", len(dsts), len(srcs), n)
	}
	var cSizes [256]C.size_t
	for i, s := range sizes {
		cSizes[i] = C.size_t(s)
	}
	dg, sg := 0, 0
	if dstIsGPU {
		dg = 1
	}
	if srcIsGPU {
		sg = 1
	}
	rc := C.hsa_rt_memory_async_batch_copy_linear(
		(*unsafe.Pointer)(&dsts[0]), C.int(dg),
		(*unsafe.Pointer)(&srcs[0]), C.int(sg),
		&cSizes[0], C.int(n), C.uint64_t(compSig.handle),
	)
	if rc != 0 {
		return fmt.Errorf("hsa.MemoryAsyncBatchCopyLinear(n=%d): rc=0x%x", n, uint32(rc))
	}
	return nil
}
