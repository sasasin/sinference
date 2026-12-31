package hsa

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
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

const (
	// MaxWaitTimeoutSeconds caps all GPU hardware signal waits so a GPU hang or
	// deadlock can never block the host forever.
	MaxWaitTimeoutSeconds uint64 = 60
)

// Dim3 represents a 3D workgroup or dispatch grid extent.
type Dim3 struct {
	X, Y, Z uint32
}

// D3 constructs a Dim3 value.
func D3(x, y, z uint32) Dim3 {
	return Dim3{X: x, Y: y, Z: z}
}

// IndirectTarget identifies the buffer and byte offset holding {gx, gy, gz} for indirect dispatch.
type IndirectTarget struct {
	Buf *Buffer
	Off uint64
}

// AQLDispatchOpts groups optional AQL dispatch packet parameters.
type AQLDispatchOpts struct {
	LDSBytes uint32
	Barrier  bool
	Acq      uint16
	Rel      uint16
	CompSig  *Signal
}

// SDMACopyOpts groups transfer direction, engine selection, and synchronization parameters for SDMACopyAsync.
type SDMACopyOpts struct {
	DstIsGPU   bool
	SrcIsGPU   bool
	EngineMask uint32
	Deps       []*Signal
	CompSig    *Signal
}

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
	HSASoPath         string
	GPUName           string
	CUCount           uint32
	WaveSize          uint32
	MaxQueues         uint32
	PCIDomain         uint32
	PCIBDFID          uint32
	VRAMBytes         uint64
	TimestampFreq     uint64
	HasFineVRAM       bool
	SDMAEngineMask    uint32
	VRAMAccessFromCPU uint64
	DRMCardSysfsDir   string // e.g. /sys/class/drm/card1/device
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
