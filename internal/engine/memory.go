package engine

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"sync"
	"syscall"
	"unsafe"

	"github.com/sasasin/sinference-core/gguf"
	"github.com/sasasin/sinference-qwen38fn-r9700/internal/isa"
	"github.com/sasasin/sinference-rdna4/hsa"
)

const (
	SegmentBytes = 512 * 1024 * 1024 // 512 MiB discrete BDA / off-heap mmap segment
	madvHugePage = 14
)

type ExpertTier uint8

const (
	TierSSD   ExpertTier = 0 // Tier 3 fallback Shard 2 mmap / SSD demand-paging
	TierRAM   ExpertTier = 1 // Tier 2 off-heap 512 MiB HugePage mmap complement pool
	TierSpill ExpertTier = 2 // Tier 2b unpinned 4 KiB anon mmap D2H spill pool (hotter than regular RAM)
	TierVRAM  ExpertTier = 3 // Tier 1 discrete 512 MiB BDA VkBuffer segment
)

// ExpertLoc tracks O(1) location of a single (layer, expert) blob across the 3 tiers.
type ExpertLoc struct {
	Tier     ExpertTier
	SegIdx   int
	Offset   uint64
	GateType gguf.TensorType
	DownType gguf.TensorType
	GateSize uint64
	UpSize   uint64
	DownSize uint64

	// Tier 1 VRAM BDA addresses (valid when Tier == TierVRAM)
	BDAGate uint64
	BDAUp   uint64
	BDADown uint64

	// Tier 2 GTT-pinned BDA addresses (valid when Tier == TierRAM && RAMSegment.GTTBuf != nil)
	GTTBDAGate uint64
	GTTBDAUp   uint64
	GTTBDADown uint64

	// Tier 2 / fallback host pointers (valid when Tier != TierVRAM)
	PtrGate unsafe.Pointer
	PtrUp   unsafe.Pointer
	PtrDown unsafe.Pointer
}

// ExpertProfileEntry is a single (layer, expert) hotness rank from expert-profile.bin.
type ExpertProfileEntry struct {
	Layer  uint16
	Expert uint16
}

// LoadExpertProfile reads the 24,576-entry hotness order from expert-profile.bin (or generates layer-order fallback).
func LoadExpertProfile(path string, numLayers, numExperts int) ([]ExpertProfileEntry, error) {
	total := numLayers * numExperts
	if path != "" {
		data, err := os.ReadFile(path)
		if err == nil && len(data) >= 24+total*4 && string(data[0:4]) == "STRP" {
			out := make([]ExpertProfileEntry, total)
			for i := range total {
				off := 24 + i*4
				out[i] = ExpertProfileEntry{
					Layer:  binary.LittleEndian.Uint16(data[off : off+2]),
					Expert: binary.LittleEndian.Uint16(data[off+2 : off+4]),
				}
			}
			return out, nil
		}
	}
	// Fallback deterministic order
	out := make([]ExpertProfileEntry, 0, total)
	for l := range numLayers {
		for e := range numExperts {
			out = append(out, ExpertProfileEntry{Layer: uint16(l), Expert: uint16(e)})
		}
	}
	return out, nil
}

// SaveExpertProfile atomically writes a hotness-ranked expert profile in the exact "STRP" binary format
// accepted by LoadExpertProfile (enabling --adapt-profile-save reload on next startup).
func SaveExpertProfile(path string, entries []ExpertProfileEntry, numLayers, numExperts int) error {
	if path == "" {
		return nil
	}
	buf := make([]byte, 24+len(entries)*4)
	copy(buf[0:4], "STRP")
	binary.LittleEndian.PutUint32(buf[4:8], 1) // version
	binary.LittleEndian.PutUint32(buf[8:12], uint32(numLayers))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(numExperts))
	binary.LittleEndian.PutUint32(buf[16:20], uint32(len(entries)))
	binary.LittleEndian.PutUint32(buf[20:24], 0)
	for i, ent := range entries {
		off := 24 + i*4
		binary.LittleEndian.PutUint16(buf[off:off+2], ent.Layer)
		binary.LittleEndian.PutUint16(buf[off+2:off+4], ent.Expert)
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// VRAMSegment is one independent 512 MiB GDDR6 VRAM segment.
type VRAMSegment struct {
	Buf  *hsa.Buffer
	Used uint64
}

// RAMSegment is one independent 512 MiB off-heap anonymous mmap segment (zero Go GC heap pressure).
// When shrunk to Tier 3 SSD under SysRAM pressure, Mem is nil while Plan preserves its profile-ordered
// complement experts for O_DIRECT FASTLOAD recovery on grow_ram.
type RAMSegment struct {
	Mem    []byte
	GTTBuf *hsa.Buffer
	Used   uint64
	Plan   []expertPlanEntry
}

// LockGTT pins the backing anonymous mmap segment for zero-copy GPU PCIe access.
func (s *RAMSegment) LockGTT(ctx *hsa.Context) error {
	if s == nil || len(s.Mem) == 0 || s.GTTBuf != nil || ctx == nil {
		return nil
	}
	lb, err := ctx.LockHostMemory(unsafe.Pointer(&s.Mem[0]), uint64(len(s.Mem)))
	if err != nil {
		return err
	}
	s.GTTBuf = lb
	return nil
}

// UnlockGTT releases the GPU GTT pin for this segment without unmapping host memory.
func (s *RAMSegment) UnlockGTT() {
	if s != nil && s.GTTBuf != nil {
		s.GTTBuf.Free()
		s.GTTBuf = nil
	}
}

// GTTAddrOf translates a host pointer within s.Mem into its GPU-visible GTT address.
func (s *RAMSegment) GTTAddrOf(ptr unsafe.Pointer) uint64 {
	if s == nil || s.GTTBuf == nil || len(s.Mem) == 0 || ptr == nil {
		return 0
	}
	base := uintptr(unsafe.Pointer(&s.Mem[0]))
	p := uintptr(ptr)
	if p < base {
		return 0
	}
	off := p - base
	if off >= uintptr(len(s.Mem)) {
		return 0
	}
	return s.GTTBuf.Addr + uint64(off)
}

// GTTPtrOf translates a host pointer within s.Mem into its GPU-visible GTT unsafe.Pointer.
func (s *RAMSegment) GTTPtrOf(ptr unsafe.Pointer) unsafe.Pointer {
	if s == nil || s.GTTBuf == nil || len(s.Mem) == 0 || ptr == nil {
		return nil
	}
	base := uintptr(unsafe.Pointer(&s.Mem[0]))
	p := uintptr(ptr)
	if p < base {
		return nil
	}
	off := p - base
	if off >= uintptr(len(s.Mem)) {
		return nil
	}
	return unsafe.Add(s.GTTBuf.Ptr, off)
}

// spillExpertItem records one expert's verbatim offset inside a contiguous SpillSegment
// so reclaimAutoSpilledPrefillVRAM can stream the entire 512 MiB segment back to VRAM in one shot.
type spillExpertItem struct {
	flat int
	off  uint64
	aG   uint64
	aU   uint64
}

// SpillSegment is one unpinned 4 KiB anonymous mmap segment holding D2H-evicted hot VRAM experts
// (no MADV_HUGEPAGE and no GPU host import -> 0 ms AMDGPU/KFD eviction stall).
type SpillSegment struct {
	ID         int
	Mem        []byte
	Cap        uint64
	Used       uint64
	LiveCount  int
	TotalCount int
	Contiguous bool
	Items      []spillExpertItem
}

// AllocUnpinnedSpillSegment allocates an unpinned 4 KiB anonymous mmap segment of sizeBytes (rounded up to 4 KiB).
func AllocUnpinnedSpillSegment(id int, sizeBytes uint64) (*SpillSegment, error) {
	if sizeBytes == 0 {
		sizeBytes = 4096
	}
	aligned := (sizeBytes + 4095) &^ 4095
	b, err := syscall.Mmap(-1, 0, int(aligned), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, err
	}
	return &SpillSegment{
		ID:  id,
		Mem: b,
		Cap: aligned,
	}, nil
}

func (s *SpillSegment) Free() {
	if s != nil && s.Mem != nil {
		_ = syscall.Munmap(s.Mem)
		s.Mem = nil
	}
}

// StagingUploader uploads data to pure GDDR6 VRAM using a reusable 64 MiB HostFine staging buffer + CopyVec4Spec.
type StagingUploader struct {
	ctx      *hsa.Context
	cb       *hsa.PM4Recorder
	copyKern *hsa.Kernel
	stageBuf *hsa.Buffer
	stageMem []byte
}

func NewStagingUploader(ctx *hsa.Context) (*StagingUploader, error) {
	const stageSz = 64 * 1024 * 1024
	cb, err := ctx.NewPM4Recorder(16*1024, 4096)
	if err != nil {
		return nil, err
	}
	copyKern, err := ctx.LoadSpec(isa.CopyVec4Spec(256))
	if err != nil {
		cb.Free()
		return nil, err
	}
	stageBuf, err := ctx.AllocHostFine(stageSz)
	if err != nil {
		copyKern.Destroy()
		cb.Free()
		return nil, err
	}
	return &StagingUploader{
		ctx:      ctx,
		cb:       cb,
		copyKern: copyKern,
		stageBuf: stageBuf,
		stageMem: stageBuf.Bytes(),
	}, nil
}

func (u *StagingUploader) Close() {
	if u == nil {
		return
	}
	if u.stageBuf != nil {
		u.stageBuf.Free()
		u.stageBuf = nil
		u.stageMem = nil
	}
	if u.copyKern != nil {
		u.copyKern.Destroy()
		u.copyKern = nil
	}
	if u.cb != nil {
		u.cb.Free()
		u.cb = nil
	}
}

// Upload copies src bytes to dstBuf at dstOff (dstOff and len(src) padded to 16 bytes when copying via CopyVec4).
func (u *StagingUploader) Upload(dstBuf *hsa.Buffer, dstOff uint64, src []byte) error {
	chunkMax := len(u.stageMem)
	for off := 0; off < len(src); off += chunkMax {
		end := min(off+chunkMax, len(src))
		n := end - off
		copy(u.stageMem[:n], src[off:end])
		aligned := (n + 15) &^ 15
		if aligned > n {
			for i := n; i < aligned; i++ {
				u.stageMem[i] = 0
			}
		}
		pc := isa.CopyVec4PushConst{
			SrcAddr: u.stageBuf.Addr,
			DstAddr: dstBuf.Addr + dstOff + uint64(off),
			Count:   uint32(aligned / 16),
			Stride:  512 * 256,
		}
		u.ctx.BeginCmd(u.cb)
		if err := u.ctx.RecordDispatch(u.cb, u.copyKern, unsafe.Pointer(&pc), uint64(unsafe.Sizeof(pc)), hsa.D3(512, 1, 1)); err != nil {
			return err
		}
		if err := u.ctx.EndCmd(u.cb); err != nil {
			return err
		}
		if err := u.ctx.SubmitAndWait(0, u.cb); err != nil {
			return err
		}
	}
	return nil
}

// UploadNewBuffer allocates a pure GDDR6 VRAM buffer and uploads src into it.
func (u *StagingUploader) UploadNewBuffer(src []byte) (*hsa.Buffer, error) {
	sz := uint64((len(src) + 63) &^ 63)
	if sz == 0 {
		sz = 64
	}
	buf, err := u.ctx.AllocVRAM(sz)
	if err != nil {
		return nil, err
	}
	if err := u.Upload(buf, 0, src); err != nil {
		buf.Free()
		return nil, err
	}
	return buf, nil
}

// AllocRAMSegment allocates one 512 MiB off-heap anonymous mmap segment with MADV_HUGEPAGE and touches pages in parallel.
func AllocRAMSegment(touchWorkers int) (*RAMSegment, error) {
	b, err := syscall.Mmap(-1, 0, SegmentBytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANONYMOUS)
	if err != nil {
		return nil, err
	}
	_, _, _ = syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&b[0])), uintptr(SegmentBytes), uintptr(madvHugePage))
	if touchWorkers > 0 {
		const page = 4096
		chunk := ((SegmentBytes / touchWorkers) + page - 1) &^ (page - 1)
		var wg sync.WaitGroup
		for w := range touchWorkers {
			s := w * chunk
			if s >= SegmentBytes {
				break
			}
			e := min(s+chunk, SegmentBytes)
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				for i := start; i < end; i += page {
					b[i] = 0
				}
			}(s, e)
		}
		wg.Wait()
	}
	return &RAMSegment{Mem: b}, nil
}

func (s *RAMSegment) Free() {
	if s != nil {
		s.UnlockGTT()
		if s.Mem != nil {
			_ = syscall.Munmap(s.Mem)
			s.Mem = nil
		}
	}
}

func align64(n uint64) uint64 {
	return (n + 63) &^ 63
}
